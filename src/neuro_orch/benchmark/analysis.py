"""Paired statistics against the reference strategy, and solver-overhead summaries.

Runs of the same DAG share that DAG, so every comparison first averages a DAG's realizations and
then treats DAGs as the independent units (cluster bootstrap, per-DAG win/loss/tie).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from typing import Any

from neuro_orch.benchmark.metrics import METRICS, RunMetrics, paired_bootstrap_ci
from neuro_orch.benchmark.runner import BenchmarkResult

REFERENCE = "ortools-rolling"
TIE_TOLERANCE = 0.005  # |diff| <= 0.5% of the reference value counts as a tie
WLT_METRICS = ("makespan", "cost_usd")  # lower is better for both


def _chunks(result: BenchmarkResult, name: str, metric: str) -> list[list[tuple[float, float]]]:
    """Per DAG: the (strategy, reference) pairs of one metric, skipping pairs with a None side."""
    ref = result.runs.get(REFERENCE, [])
    runs = result.runs[name]
    if len(ref) != len(runs):
        raise ValueError(f"{name} and {REFERENCE} must have the same number of paired runs")
    k = max(1, result.cfg.n_realizations)
    out = []
    for i in range(0, len(runs), k):
        pairs = [
            (float(a), float(b))
            for m, r in zip(runs[i : i + k], ref[i : i + k], strict=True)
            if (a := getattr(m, metric)) is not None and (b := getattr(r, metric)) is not None
        ]
        if pairs:
            out.append(pairs)
    return out


def per_dag_diffs(result: BenchmarkResult, name: str, metric: str) -> list[float]:
    """Per-DAG mean of (strategy - reference) over its realizations."""
    return [statistics.fmean(a - b for a, b in c) for c in _chunks(result, name, metric)]


def paired_cis(result: BenchmarkResult, name: str) -> dict[str, list[float] | None]:
    out: dict[str, list[float] | None] = {}
    for metric in METRICS:
        diffs = per_dag_diffs(result, name, metric)
        out[metric] = list(paired_bootstrap_ci(diffs)) if diffs else None
    return out


def win_loss_tie(result: BenchmarkResult, name: str, metric: str) -> dict[str, int]:
    """Per-DAG counts from the reference's side; lower values are better."""
    counts = {"reference_better": 0, "baseline_better": 0, "ties": 0}
    for chunk in _chunks(result, name, metric):
        base = statistics.fmean(a for a, _ in chunk)
        ref = statistics.fmean(b for _, b in chunk)
        if abs(base - ref) <= TIE_TOLERANCE * abs(ref):
            counts["ties"] += 1
        elif ref < base:
            counts["reference_better"] += 1
        else:
            counts["baseline_better"] += 1
    return counts


def budget_panic(result: BenchmarkResult, static: str = "ortools-static") -> dict[str, Any] | None:
    """How the static-vs-rolling makespan gap is associated with budget relaxations, per run.

    A correlation, not a causal test.
    """
    ref, other = result.runs.get(REFERENCE), result.runs.get(static)
    if not ref or not other or len(ref) != len(other):
        return None
    pairs = [
        (r.n_budget_relaxations, s.makespan - r.makespan) for r, s in zip(ref, other, strict=True)
    ]
    relaxed = [gap for n, gap in pairs if n > 0]
    clean = [gap for n, gap in pairs if n == 0]
    xs, ys = [float(n) for n, _ in pairs], [gap for _, gap in pairs]
    varied = len(set(xs)) > 1 and len(set(ys)) > 1
    return {
        "gap_definition": f"{static} makespan - {REFERENCE} makespan, per paired run (seconds)",
        "runs_with_budget_relaxation": len(relaxed),
        "runs_without_budget_relaxation": len(clean),
        "mean_gap_with_relaxation_s": statistics.fmean(relaxed) if relaxed else None,
        "mean_gap_without_relaxation_s": statistics.fmean(clean) if clean else None,
        "pearson_r_relaxations_vs_gap": statistics.correlation(xs, ys) if varied else None,
        "mean_budget_relaxations_per_run": statistics.fmean(xs),
    }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def solver_overhead(runs: Sequence[RunMetrics]) -> dict[str, Any]:
    """Wall-clock solver cost: per solve, and per run as a pessimistic makespan bound."""
    per_solve = sorted(x for m in runs for x in m.solver_ms)
    per_run = [
        {
            "n_resolves": m.n_resolves,
            "solve_s_total": sum(m.solver_ms) / 1000,
            # Pessimistic: as if every solve blocked all dispatching while it ran.
            "makespan_plus_solve_s": m.makespan + sum(m.solver_ms) / 1000,
        }
        for m in runs
    ]
    totals = [r["solve_s_total"] for r in per_run]
    return {
        "per_solve_ms": {
            "p50": _percentile(per_solve, 0.50),
            "p95": _percentile(per_solve, 0.95),
            "p99": _percentile(per_solve, 0.99),
            "max": per_solve[-1] if per_solve else 0.0,
            "n": len(per_solve),
        },
        "per_run_solve_s": {"mean": statistics.fmean(totals), "max": max(totals)} if totals else {},
        "runs": per_run,
    }
