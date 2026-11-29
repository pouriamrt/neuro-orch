"""The ``Strategy`` protocol: the decision policy the engine consults. Frozen in phase 1."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from neuro_orch.core.models import Event
from neuro_orch.core.state import EngineState

Dispatch = tuple[str, str]  # (task_id, agent_id)


@runtime_checkable
class Strategy(Protocol):
    """A scheduling policy.

    The engine never filters ``choose``: capacity, rate-window and budget awareness are the
    strategy's job, so naive strategies can overload agents and collect 429s.
    """

    name: str

    def start(self, state: EngineState) -> list[Event]:
        """Called once before the first dispatch. Returned events are appended to the log."""
        ...

    def choose(self, state: EngineState) -> list[Dispatch]:
        """Tasks to start now, at most one entry per task, each from ``state.ready()``."""
        ...

    def on_event(self, event: Event, state: EngineState) -> list[Event]:
        """Observe every logged event (e.g. to re-plan). Returned events are appended to the log."""
        ...
