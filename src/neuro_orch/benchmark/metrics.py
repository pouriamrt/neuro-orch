"""Per-run metrics from an event log, and the paired bootstrap CI."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from neuro_orch.core.models import MICRO_PER_USD, Event, EventType

# Metrics shown in the table and bootstrapped, in display order.
METRICS = (
    "makespan",
    "cost_usd",
    "cost_per_completed_usd",
    "n_429",
    "n_oom",
    "budget_overrun_usd",
    "budget_violations",
    "success_rate",
    "n_resolves",
)


@dataclass(frozen=True)
class RunMetrics:
    makespan: float
    cost_usd: float
    cost_per_completed_usd: float | None  # None when nothing completed: never a "cheap" win
    n_429: int
    n_oom: int
    budget_overrun_usd: float
    budget_violations: int
    success_rate: float
    n_resolves: int
    solver_ms: tuple[float, ...]
    solver_det_time: float
    # Tasks started before any CP-SAT plan covered them (None for strategies that never plan).
    n_unplanned: int | None = None
    # Re-solves whose budget had to be relaxed (spend already past what the plan could meet).
    n_budget_relaxations: int = 0


def _n_spawned(event: Event) -> int:
    # Engine contract: a spawn event lists the new task ids in data["children"].
    return len(event.data.get("children", ()))


def metrics_from_events(events: Sequence[Event], budget_usd: float | None) -> RunMetrics:
    if not events:
        raise ValueError("empty event log")
    total = int(events[0].data["n_tasks"]) + sum(
        _n_spawned(e) for e in events if e.type is EventType.SPAWN
    )
    finished = [e for e in events if e.type is EventType.FINISH]
    ends = [e.t for e in events if e.type in (EventType.FINISH, EventType.FAIL, EventType.OOM)]
    resolves = [e for e in events if e.type is EventType.RESOLVE]
    spent_micro = sum(e.cost_micro for e in events)  # failed attempts are billed too
    cost = spent_micro / MICRO_PER_USD
    # Integer micro-USD comparison, matching the engine's own budget accounting.
    budget_micro = None if budget_usd is None else round(budget_usd * MICRO_PER_USD)
    over_micro = 0 if budget_micro is None else max(0, spent_micro - budget_micro)
    planned: set[str] = set()
    unplanned: set[str] = set()
    for e in events:
        if e.type is EventType.RESOLVE:
            planned.update(e.data.get("snapshot", {}))
        elif e.type is EventType.START and e.task is not None and e.task not in planned:
            unplanned.add(e.task)
    return RunMetrics(
        makespan=max(ends, default=0.0),
        cost_usd=cost,
        cost_per_completed_usd=cost / len(finished) if finished else None,
        n_429=sum(1 for e in events if e.type is EventType.RATE_LIMITED),
        n_oom=sum(1 for e in events if e.type is EventType.OOM),
        budget_overrun_usd=over_micro / MICRO_PER_USD,
        budget_violations=int(over_micro > 0),
        success_rate=len(finished) / total if total else 0.0,
        n_resolves=len(resolves),
        solver_ms=tuple(e.solve_ms for e in resolves if e.solve_ms is not None),
        solver_det_time=sum(float(e.data.get("det_time", 0.0)) for e in resolves),
        n_unplanned=len(unplanned) if resolves else None,
        n_budget_relaxations=sum(
            1
            for e in events
            if e.type is EventType.RELAXATION and "budget" in e.data.get("conflicts", [])
        ),
    )


def paired_bootstrap_ci(
    diffs: Sequence[float], *, n: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of ``diffs`` with a percentile bootstrap 95% CI (lo, hi)."""
    if not diffs:
        raise ValueError("no differences to bootstrap")
    rng = random.Random(seed)
    k = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=k)) / k for _ in range(n))
    return sum(diffs) / k, means[int(0.025 * (n - 1))], means[math.ceil(0.975 * (n - 1))]
