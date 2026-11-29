"""``llm-router-mock`` baseline: static skill/reliability routing, no capacity awareness."""

from __future__ import annotations

from neuro_orch.core.models import Event, EventType
from neuro_orch.core.state import EngineState
from neuro_orch.strategies.base import Dispatch


class LLMRouterMock:
    """Maps each task once to its most reliable skill-matching agent, ignoring context and slots.

    A failed task is retried on the same agent: the static assignment is its defining weakness.
    """

    name = "llm-router-mock"

    def __init__(self) -> None:
        self._route: dict[str, str] = {}

    def _map_new(self, state: EngineState) -> None:
        for task in state.workflow.tasks:
            if task.id in self._route:
                continue
            matches = [a for a in state.fleet.agents if task.skills <= a.skills]
            if matches:
                # highest reliability; ties go to the smallest id
                best = min(matches, key=lambda a: (-a.rel_for(task), a.id))
                self._route[task.id] = best.id

    def start(self, state: EngineState) -> list[Event]:
        self._map_new(state)
        return []

    def choose(self, state: EngineState) -> list[Dispatch]:
        self._map_new(state)  # safety net if a spawn event was missed
        return [(t.id, self._route[t.id]) for t in state.ready() if t.id in self._route]

    def on_event(self, event: Event, state: EngineState) -> list[Event]:
        if event.type is EventType.SPAWN:
            self._map_new(state)
        return []
