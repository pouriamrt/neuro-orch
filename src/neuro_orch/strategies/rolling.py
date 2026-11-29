"""``ortools-rolling``: follow a CP-SAT plan; re-solve (warm-started, running tasks pinned) when
reality drifts: a duration off by more than ``deviation``, a failure, or spawned subtasks."""

from __future__ import annotations

import copy
import logging
import math

from neuro_orch.core.models import Assignment, Event, EventType, Plan, SchedulerError, TaskStatus
from neuro_orch.core.state import EngineState, RateWindow
from neuro_orch.scheduling import ScheduleRequest, SolverConfig, eligible_agents, solve
from neuro_orch.strategies.base import Dispatch

log = logging.getLogger(__name__)

_REPLAN_ON = {EventType.FAIL: "failure", EventType.OOM: "failure", EventType.SPAWN: "spawn"}


class OrtoolsRolling:
    def __init__(
        self,
        cfg: SolverConfig | None = None,
        deviation: float = 0.25,
        name: str = "ortools-rolling",
    ) -> None:
        self.cfg = cfg or SolverConfig()
        self.deviation, self.name = deviation, name
        self.plan: Plan | None = None

    def start(self, state: EngineState) -> list[Event]:
        return self._resolve(state, "initial")

    def choose(self, state: EngineState) -> list[Dispatch]:
        planned = self.plan.assignments if self.plan is not None else {}
        slots = {a.id: state.free_slots(a.id) for a in state.fleet.agents}
        windows: dict[str, RateWindow] = {}
        out: list[Dispatch] = []

        def admit(task_id: str, agent_id: str, tokens: int) -> bool:
            agent = state.fleet.agent(agent_id)
            # Copy-on-use so several dispatches in one call see each other's requests.
            if agent.provider not in windows:
                windows[agent.provider] = copy.deepcopy(state.shadow[agent.provider])
            win = windows[agent.provider]
            if slots[agent_id] > 0 and win.admits(state.now, tokens):
                win.record(state.now, tokens)
                slots[agent_id] -= 1
                out.append((task_id, agent_id))
                return True
            return False

        ready = state.ready()
        for task in sorted(
            (t for t in ready if t.id in planned), key=lambda t: (planned[t.id].start, t.id)
        ):
            admit(task.id, planned[task.id].agent_id, task.est_tokens)
        # Tasks no plan covers (spawned after a failed or skipped re-solve): cheapest that fits.
        for task in (t for t in ready if t.id not in planned):
            for agent in sorted(
                eligible_agents(task, state.fleet), key=lambda a: (a.est_cost_micro(task), a.id)
            ):
                if admit(task.id, agent.id, task.est_tokens):
                    break
        return out

    def on_event(self, event: Event, state: EngineState) -> list[Event]:
        if event.type is EventType.FINISH and self._deviated(event, state):
            return self._resolve(state, "deviation")
        if event.type in _REPLAN_ON:
            return self._resolve(state, _REPLAN_ON[event.type])
        return []

    def _deviated(self, event: Event, state: EngineState) -> bool:
        assert event.task is not None and event.agent is not None
        task = state.workflow.task(event.task)
        planned = state.fleet.agent(event.agent).est_duration_s(task)
        actual = float(event.data["duration"])
        return abs(actual - planned) / planned > self.deviation

    def _resolve(self, state: EngineState, reason: str) -> list[Event]:
        req = self._request(state)
        if not req.tasks:
            return []
        try:
            plan = solve(req, self.cfg)
        except SchedulerError as exc:
            if self.plan is None:
                raise
            # Keep dispatching from the last good plan rather than aborting the run.
            log.warning("re-solve failed (%s); keeping previous plan", exc)
            data = {"reason": reason, "status": "FAILED", "error": str(exc)}
            return [Event(t=state.now, type=EventType.RESOLVE, data=data)]
        self.plan = plan
        events: list[Event] = []
        if plan.relaxation is not None:
            events.append(
                Event(
                    t=state.now,
                    type=EventType.RELAXATION,
                    data={
                        "conflicts": list(plan.relaxation.conflicts),
                        "slack": plan.relaxation.slack_used,
                    },
                )
            )
        snapshot = {k: [a.agent_id, a.start, a.end] for k, a in plan.assignments.items()}
        events.append(
            Event(
                t=state.now,
                type=EventType.RESOLVE,
                solve_ms=plan.solve_ms,
                data={
                    "reason": reason,
                    "status": plan.status,
                    "n_pending": len(req.tasks),
                    "det_time": round(plan.deterministic_time, 6),
                    "snapshot": snapshot,
                },
            )
        )
        return events

    def _request(self, state: EngineState) -> ScheduleRequest:
        now = math.ceil(state.now)
        # A task sleeping out a 429 is not running (its slot is free and may be reused), so it is
        # re-planned like a pending task; pinning it to its agent could exceed max_concurrent.
        pending = tuple(
            t
            for t in state.workflow.tasks
            if state.status[t.id] is TaskStatus.PENDING
            or (state.status[t.id] is TaskStatus.RUNNING and t.id not in state.running)
        )
        pinned = {
            r.task_id: Assignment(
                task_id=r.task_id,
                agent_id=r.agent_id,
                start=math.floor(r.start),
                end=max(math.ceil(r.est_end), math.floor(r.start) + 1),
            )
            for r in state.running.values()
        }
        finished = {tid: math.ceil(t) for tid, t in state.finished_end.items()}
        # Ceil request starts: a window that expires later is the conservative choice.
        carried = {
            pid: tuple((math.ceil(s), k) for s, k in win.recent(state.now))
            for pid, win in sorted(state.shadow.items())
        }
        budget = state.remaining_budget_micro()
        if budget is not None:
            # Running work is charged on completion; reserve its estimate now (spec §5).
            budget -= sum(
                state.fleet.agent(a.agent_id).est_cost_micro(state.workflow.task(a.task_id))
                for a in pinned.values()
            )
        return ScheduleRequest(
            tasks=pending,
            fleet=state.fleet,
            now=now,
            finished_end=finished,
            pinned=pinned,
            carried=carried,
            budget_micro=budget,
            deadline_s=state.workflow.deadline_s,
            hint=self.plan,
        )
