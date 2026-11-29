"""Solver inputs: the request snapshot and solver settings."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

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
    # Reference that normalizes the cost term. "lb": cost of the cheapest plan, which collapses to
    # 1 micro-USD once only free work is left, so cost then outweighs makespan. "paid": at least the
    # cheapest plan over paid agents. v0.1 results use "lb".
    cost_ref: Literal["lb", "paid"] = "lb"
    # When budget/deadline cannot be met. None: lexicographic (least slack first, then the
    # objective). A number λ: one solve where each unit of slack is charged λ x the cost (budget)
    # or makespan (deadline) coefficient on top of what the objective already charges, so an
    # overspent micro-USD weighs (1 + λ) x a budgeted one and overspending is traded against time.
    overspend_penalty: float | None = None

    def __post_init__(self) -> None:
        p = self.overspend_penalty
        if p is not None and not (math.isfinite(p) and p >= 0):
            raise ValueError("overspend_penalty must be a finite number >= 0")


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
