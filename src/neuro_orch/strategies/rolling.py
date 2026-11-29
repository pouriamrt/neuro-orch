"""``ortools-rolling``: follow a CP-SAT plan; re-solve (warm-started, running tasks pinned) when
reality drifts: a duration off by more than ``deviation``, a failure, or spawned subtasks."""

from __future__ import annotations

import copy
import logging
import math

from neuro_orch.core.models import Assignment, Event, EventType, Plan, SchedulerError, TaskStatus
from neuro_orch.core.state import EngineState, RateWindow
from neuro_orch.scheduling import ScheduleRequest, SolverConfig, solve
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
        if self.plan is None:
            return []
        planned = self.plan.assignments
        ready = sorted(
            (t for t in state.ready() if t.id in planned),
            key=lambda t: (planned[t.id].start, t.id),
        )
        slots = {a.id: state.free_slots(a.id) for a in state.fleet.agents}
        windows: dict[str, RateWindow] = {}
        out: list[Dispatch] = []
        for task in ready:
            agent = state.fleet.agent(planned[task.id].agent_id)
            # Copy-on-use so several dispatches in one call see each other's requests.
            if agent.provider not in windows:
                windows[agent.provider] = copy.deepcopy(state.shadow[agent.provider])
            win = windows[agent.provider]
            if slots[agent.id] > 0 and win.admits(state.now, task.est_tokens):
                win.record(state.now, task.est_tokens)
                slots[agent.id] -= 1
                out.append((task.id, agent.id))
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
        pending = tuple(t for t in state.workflow.tasks if state.status[t.id] is TaskStatus.PENDING)
        pinned = {
            r.task_id: Assignment(
                task_id=r.task_id,
                agent_id=r.agent_id,
                start=math.floor(r.start),
                end=max(math.ceil(r.est_end), math.floor(r.start) + 1),
            )
            for r in state.running.values()
        }
        pinned.update(self._backoff_pins(state, now, pinned))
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

    def _backoff_pins(
        self, state: EngineState, now: int, pinned: dict[str, Assignment]
    ) -> dict[str, Assignment]:
        """Tasks sleeping out a 429 hold their agent until they rerun; pin them at ``now``."""
        out: dict[str, Assignment] = {}
        for tid, status in state.status.items():
            if status is not TaskStatus.RUNNING or tid in pinned or self.plan is None:
                continue
            prev = self.plan.assignments.get(tid)
            if prev is None:
                continue
            dur = state.fleet.agent(prev.agent_id).est_duration_s(state.workflow.task(tid))
            out[tid] = Assignment(task_id=tid, agent_id=prev.agent_id, start=now, end=now + dur)
        return out
