"""Benchmark: metrics, driver and reporting for the strategy comparison."""

from neuro_orch.benchmark.analysis import REFERENCE, per_dag_diffs, solver_overhead, win_loss_tie
from neuro_orch.benchmark.metrics import (
    METRICS,
    RunMetrics,
    metrics_from_events,
    paired_bootstrap_ci,
)
from neuro_orch.benchmark.report import markdown_summary, write_results
from neuro_orch.benchmark.runner import (
    BenchmarkConfig,
    BenchmarkResult,
    blake_seed,
    budget_for,
    run_benchmark,
)

__all__ = [
    "METRICS",
    "REFERENCE",
    "BenchmarkConfig",
    "BenchmarkResult",
    "RunMetrics",
    "blake_seed",
    "budget_for",
    "markdown_summary",
    "metrics_from_events",
    "paired_bootstrap_ci",
    "per_dag_diffs",
    "run_benchmark",
    "solver_overhead",
    "win_loss_tie",
    "write_results",
]
