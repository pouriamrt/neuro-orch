"""``ortools-static`` ablation: the same CP-SAT model, solved once at t=0 and never re-solved.

It isolates what rolling re-planning buys. Dispatch follows the plan with the same shadow-window
gate as ``ortools-rolling``. Spawned subtasks are not in the plan, so they fall back to the cheapest
eligible agent with a free slot, through the fallback shared with ``ortools-rolling``
(``n_unplanned`` in the metrics counts them).
"""

from __future__ import annotations

from neuro_orch.core.models import Event
from neuro_orch.core.state import EngineState
from neuro_orch.strategies.rolling import OrtoolsRolling


class OrtoolsStatic(OrtoolsRolling):
    def __init__(self) -> None:
        super().__init__(name="ortools-static")

    def on_event(self, event: Event, state: EngineState) -> list[Event]:
        return []  # never re-plan: that is the point of the ablation
