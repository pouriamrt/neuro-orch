"""``greedy-heft`` baseline: upward-rank list scheduling that respects slots, windows and budget."""

from __future__ import annotations

from neuro_orch.core.models import AgentProfile, Event, EventType, TaskNode, TaskStatus
from neuro_orch.core.state import EngineState
from neuro_orch.scheduling import eligible_agents
from neuro_orch.strategies.base import Dispatch


class GreedyHEFT:
    """The baseline that matters: capacity-aware, so it only loses where planning ahead pays."""

    name = "greedy-heft"

    def __init__(self) -> None:
        self._rank: dict[str, float] = {}

    def _compute_ranks(self, state: EngineState) -> None:
        wf = state.workflow
        self._rank = {}
        for tid in reversed(wf.topo_order()):
            task = wf.task(tid)
            durs = [a.est_duration_s(task) for a in eligible_agents(task, state.fleet)]
            mean = sum(durs) / len(durs) if durs else 0.0
            self._rank[tid] = mean + max((self._rank[c] for c in wf.children(tid)), default=0.0)

    def start(self, state: EngineState) -> list[Event]:
        self._compute_ranks(state)
        return []

    @staticmethod
    def _cheapest(state: EngineState, task: TaskNode) -> int:
        return min((a.est_cost_micro(task) for a in eligible_agents(task, state.fleet)), default=0)

    def choose(self, state: EngineState) -> list[Dispatch]:
        if len(self._rank) != len(state.workflow.tasks):  # a spawn landed since the last ranking
            self._compute_ranks(state)
        wf = state.workflow
        reserve = {
            t: self._cheapest(state, wf.task(t))
            for t, s in state.status.items()
            if s is TaskStatus.PENDING
        }
        remaining = state.remaining_budget_micro()
        if remaining is not None:
            # Running work is billed on completion; reserve its estimate now, as rolling does.
            remaining -= sum(
                state.fleet.agent(r.agent_id).est_cost_micro(wf.task(r.task_id))
                for r in state.running.values()
            )
        slots: dict[str, int] = {}
        win_tok: dict[str, int] = {}
        win_n: dict[str, int] = {}
        out: list[Dispatch] = []
        budget_blocked: list[tuple[TaskNode, list[AgentProfile]]] = []
        for task in sorted(state.ready(), key=lambda t: (-self._rank[t.id], t.id)):
            others = sum(c for t, c in reserve.items() if t != task.id)
            fits: list[AgentProfile] = []
            over_budget: list[AgentProfile] = []
            for a in eligible_agents(task, state.fleet):
                if state.free_slots(a.id) - slots.get(a.id, 0) <= 0:
                    continue
                win = state.shadow[a.provider]
                tokens = task.est_tokens + win_tok.get(a.provider, 0)
                # admits() gates tpm and rpm on the window; the extra count covers this call's picks
                if not win.admits(state.now, tokens):
                    continue
                if len(win.recent(state.now)) + win_n.get(a.provider, 0) + 1 > win.rpm:
                    continue
                if remaining is not None and a.est_cost_micro(task) > remaining - others:
                    over_budget.append(a)
                    continue
                fits.append(a)
            if not fits:
                if over_budget:
                    budget_blocked.append((task, over_budget))
                continue
            best = min(fits, key=lambda a: (state.now + a.est_duration_s(task), a.id))
            slots[best.id] = slots.get(best.id, 0) + 1
            win_tok[best.provider] = win_tok.get(best.provider, 0) + task.est_tokens
            win_n[best.provider] = win_n.get(best.provider, 0) + 1
            reserve.pop(task.id, None)
            if remaining is not None:
                remaining -= best.est_cost_micro(task)
            out.append((task.id, best.id))
        if not out and budget_blocked and not self._anything_in_flight(state):
            # The reserve is a soft goal: realized costs and spawned tasks can make it unmeetable,
            # and waiting would stall forever. Run the top task on its cheapest agent; the overrun
            # is reported, not hidden.
            task, agents = budget_blocked[0]
            cheapest = min(agents, key=lambda a: (a.est_cost_micro(task), a.id))
            out.append((task.id, cheapest.id))
        return out

    @staticmethod
    def _anything_in_flight(state: EngineState) -> bool:
        return any(s is TaskStatus.RUNNING for s in state.status.values())

    def on_event(self, event: Event, state: EngineState) -> list[Event]:
        if event.type is EventType.SPAWN:
            self._compute_ranks(state)
        return []
