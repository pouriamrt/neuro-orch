"""``ortools-static`` ablation: the same CP-SAT model, solved once at t=0 and never re-solved.

It isolates what rolling re-planning buys. Dispatch follows the plan with the same shadow-window
gate as ``ortools-rolling``. Spawned subtasks are not in the plan, so they fall back to the cheapest
eligible agent with a free slot (``n_unplanned`` in the metrics counts them).
"""

from __future__ import annotations

import copy

from neuro_orch.core.models import Event
from neuro_orch.core.state import EngineState, RateWindow
from neuro_orch.scheduling import eligible_agents
from neuro_orch.strategies.base import Dispatch
from neuro_orch.strategies.rolling import OrtoolsRolling


class OrtoolsStatic(OrtoolsRolling):
    def __init__(self) -> None:
        super().__init__(name="ortools-static")

    def on_event(self, event: Event, state: EngineState) -> list[Event]:
        return []  # never re-plan: that is the point of the ablation

    def choose(self, state: EngineState) -> list[Dispatch]:
        picks = super().choose(state)
        planned = self.plan.assignments if self.plan is not None else {}
        taken = {t for t, _ in picks}
        slots = {a.id: state.free_slots(a.id) for a in state.fleet.agents}
        windows: dict[str, RateWindow] = {}
        for task_id, agent_id in picks:
            slots[agent_id] -= 1
            agent = state.fleet.agent(agent_id)
            win = windows.setdefault(agent.provider, copy.deepcopy(state.shadow[agent.provider]))
            win.record(state.now, state.workflow.task(task_id).est_tokens)
        for task in state.ready():
            if task.id in planned or task.id in taken:
                continue
            for agent in sorted(
                eligible_agents(task, state.fleet), key=lambda a: (a.est_cost_micro(task), a.id)
            ):
                if agent.provider not in windows:
                    windows[agent.provider] = copy.deepcopy(state.shadow[agent.provider])
                win = windows[agent.provider]
                if slots[agent.id] > 0 and win.admits(state.now, task.est_tokens):
                    win.record(state.now, task.est_tokens)
                    slots[agent.id] -= 1
                    picks.append((task.id, agent.id))
                    break
        return picks
