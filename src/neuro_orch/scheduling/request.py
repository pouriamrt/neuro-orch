"""Solver inputs: the request snapshot and solver settings."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from neuro_orch.core.models import (
    Assignment,
    Fleet,
    Plan,
    TaskNode,
)


@dataclass(frozen=True)
class SolverConfig:
    # (makespan, cost, risk); tuned on seeds 1000-1019 only, never on the reporting seeds 0-19.
    weights: tuple[float, float, float] = (0.45, 0.45, 0.1)
    context_margin: float = 0.2
    # One worker + a deterministic-time budget is the only reproducible *and* fast setup measured:
    # the 8-worker portfolio returns different (equally optimal) plans run to run, and
    # interleave_search is deterministic but ~10x slower. See spec §14 spike results.
    max_deterministic_time: float = 0.5
    num_workers: int = 1
    interleave_search: bool = False
    random_seed: int = 0


@dataclass(frozen=True)
class ScheduleRequest:
    """Snapshot handed to the solver. ``tasks`` are the pending ones only."""

    tasks: tuple[TaskNode, ...]
    fleet: Fleet
    now: int = 0
    finished_end: Mapping[str, int] = field(default_factory=dict)
    pinned: Mapping[str, Assignment] = field(default_factory=dict)
    # provider -> (start, tokens) of requests already sent, incl. running tasks' (window carry-over)
    carried: Mapping[str, tuple[tuple[int, int], ...]] = field(default_factory=dict)
    budget_micro: int | None = None
    deadline_s: int | None = None
    hint: Plan | None = None
