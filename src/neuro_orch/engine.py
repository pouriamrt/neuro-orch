"""Discrete-event async execution engine. Signature frozen in phase 1; implemented in Task 17."""

from __future__ import annotations

from neuro_orch.models import Event, Fleet, Workflow
from neuro_orch.runners import BaseAgentRunner
from neuro_orch.state import Clock
from neuro_orch.strategies.base import Strategy

MAX_ATTEMPTS = 3


async def run_workflow(
    workflow: Workflow,
    fleet: Fleet,
    strategy: Strategy,
    runner: BaseAgentRunner,
    clock: Clock,
    *,
    seed: int,
    max_attempts: int = MAX_ATTEMPTS,
) -> list[Event]:
    """Execute ``workflow`` under ``strategy`` and return the full event log.

    The first event is always an engine ``plan`` event with ``data["n_tasks"]`` and
    ``data["strategy"]``. Spawned task ids follow ``f"{parent_id}.fc{k}"``.
    """
    raise NotImplementedError
