"""Benchmark driver: per-run metrics from event logs, paired bootstrap CIs, results files.

Planner and fleet are injected (``workflow_factory``, ``fleet``, ``runner_factory``) so this module
never imports them. Only deterministic metrics go to ``benchmark-<seed>.json``; wall-clock solver
time goes to ``timing-<seed>.json`` so the former is byte-identical across reruns.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import random
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rich.table import Table

from neuro_orch.engine import run_workflow
from neuro_orch.models import MICRO_PER_USD, Event, EventType, Fleet, Workflow
from neuro_orch.runners import BaseAgentRunner
from neuro_orch.scheduler import eligible_agents
from neuro_orch.state import VirtualClock
from neuro_orch.strategies.base import Strategy

log = logging.getLogger(__name__)

REFERENCE = "ortools-rolling"
BUDGET_FACTOR = 1.25
ROUND_DP = 6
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


@dataclass(frozen=True)
class BenchmarkConfig:
    base_seed: int = 0
    n_dags: int = 20
    n_realizations: int = 3


@dataclass
class BenchmarkResult:
    cfg: BenchmarkConfig
    # strategy -> metrics ordered by (dag, realization); same order across strategies (paired)
    runs: dict[str, list[RunMetrics]] = field(default_factory=dict)


def blake_seed(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def budget_for(workflow: Workflow, fleet: Fleet) -> float:
    """1.25 x the cheapest *paid* eligible assignment; free-only tasks contribute nothing."""
    total = 0
    for task in workflow.tasks:
        paid = [c for a in eligible_agents(task, fleet) if (c := a.est_cost_micro(task)) > 0]
        total += min(paid, default=0)
    return BUDGET_FACTOR * total / MICRO_PER_USD


def run_benchmark(
    cfg: BenchmarkConfig,
    strategy_factories: Mapping[str, Callable[[], Strategy]],
    *,
    workflow_factory: Callable[[int], Workflow],
    fleet: Fleet,
    runner_factory: Callable[[int, Fleet], BaseAgentRunner],
) -> BenchmarkResult:
    """Run every strategy on every (dag, realization) pair with a shared env seed."""
    result = BenchmarkResult(cfg=cfg, runs={name: [] for name in sorted(strategy_factories)})
    for i in range(cfg.n_dags):
        dag_seed = cfg.base_seed + i
        base = workflow_factory(dag_seed)
        wf = base.model_copy(update={"budget_usd": budget_for(base, fleet)})
        for r in range(cfg.n_realizations):
            env_seed = blake_seed(f"{dag_seed}:{r}")
            for name in sorted(strategy_factories):
                events = asyncio.run(
                    run_workflow(
                        wf,
                        fleet,
                        strategy_factories[name](),
                        runner_factory(env_seed, fleet),
                        VirtualClock(),
                        seed=env_seed,
                    )
                )
                result.runs[name].append(metrics_from_events(events, wf.budget_usd))
                log.info("dag=%d r=%d strategy=%s done", dag_seed, r, name)
    return result


def _round(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, ROUND_DP)
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_round(v) for v in obj]
    return obj


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def write_results(result: BenchmarkResult, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = result.cfg.base_seed
    bench: dict[str, Any] = {"config": asdict(result.cfg), "strategies": {}}
    timing: dict[str, Any] = {}
    for name, runs in sorted(result.runs.items()):
        rows = []
        for m in runs:
            row = asdict(m)
            del row["solver_ms"]  # wall-clock: timing file only
            rows.append(row)
        bench["strategies"][name] = rows
        if name != REFERENCE:
            bench.setdefault("paired_ci_vs_reference", {})[name] = _paired_cis(result, name)
        ms = sorted(x for m in runs for x in m.solver_ms)
        timing[name] = {
            "solver_ms_p50": _percentile(ms, 0.5),
            "solver_ms_p95": _percentile(ms, 0.95),
        }
    bench_path = out_dir / f"benchmark-{seed}.json"
    timing_path = out_dir / f"timing-{seed}.json"
    # write_bytes: no newline translation, so the file is byte-identical on Windows and Linux
    bench_path.write_bytes((json.dumps(_round(bench), sort_keys=True, indent=2) + "\n").encode())
    timing_path.write_bytes((json.dumps(_round(timing), sort_keys=True, indent=2) + "\n").encode())
    return bench_path, timing_path


def _paired(result: BenchmarkResult, name: str, metric: str) -> list[float]:
    """Per-run (strategy - reference) differences, skipping pairs where either side is None."""
    ref = result.runs.get(REFERENCE, [])
    runs = result.runs[name]
    if len(ref) != len(runs):
        return []
    pairs = ((getattr(m, metric), getattr(r, metric)) for m, r in zip(runs, ref, strict=True))
    return [float(a) - float(b) for a, b in pairs if a is not None and b is not None]


def _paired_cis(result: BenchmarkResult, name: str) -> dict[str, list[float] | None]:
    out: dict[str, list[float] | None] = {}
    for metric in METRICS:
        diffs = _paired(result, name, metric)
        out[metric] = list(paired_bootstrap_ci(diffs)) if diffs else None
    return out


def render_table(result: BenchmarkResult) -> Table:
    """Mean +/- std per metric; a second line gives the paired 95% CI of (strategy - reference)."""
    table = Table(title="neuro-orch benchmark (mean ± std; Δ vs ortools-rolling [95% CI])")
    table.add_column("strategy")
    for metric in METRICS:
        table.add_column(metric, justify="right")
    ref = result.runs.get(REFERENCE)
    for name, runs in sorted(result.runs.items()):
        cells = [name]
        for metric in METRICS:
            vals = [float(v) for m in runs if (v := getattr(m, metric)) is not None]
            if not vals:
                cells.append("n/a")
                continue
            std = statistics.stdev(vals) if len(vals) > 1 else 0.0
            text = f"{statistics.fmean(vals):.4g} ± {std:.3g}"
            diffs = _paired(result, name, metric) if ref is not None and name != REFERENCE else []
            if diffs:
                mean, lo, hi = paired_bootstrap_ci(diffs)
                text += f"\nΔ {mean:.3g} [{lo:.3g}, {hi:.3g}]"
            cells.append(text)
        table.add_row(*cells)
    return table
