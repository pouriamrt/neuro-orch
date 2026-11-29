"""``greedy-cheapest`` baseline: cheapest eligible agent with a free slot; blind to rate limits."""

from __future__ import annotations

from neuro_orch.core.models import Event
from neuro_orch.core.state import EngineState
from neuro_orch.scheduling import eligible_agents
from neuro_orch.strategies.base import Dispatch


class GreedyCheapest:
    """Respects concurrency and context; ignores rate windows and budget (as specified)."""

    name = "greedy-cheapest"

    def start(self, state: EngineState) -> list[Event]:
        return []

    def choose(self, state: EngineState) -> list[Dispatch]:
        used: dict[str, int] = {}
        out: list[Dispatch] = []
        for task in state.ready():
            options = [
                a
                for a in eligible_agents(task, state.fleet)
                if state.free_slots(a.id) - used.get(a.id, 0) > 0
            ]
            if not options:
                continue
            best = min(options, key=lambda a: (a.est_cost_micro(task), a.id))
            used[best.id] = used.get(best.id, 0) + 1
            out.append((task.id, best.id))
        return out

    def on_event(self, event: Event, state: EngineState) -> list[Event]:
        return []
