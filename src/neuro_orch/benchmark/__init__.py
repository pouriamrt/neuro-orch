"""Benchmark: metrics, driver and reporting for the strategy comparison."""

from neuro_orch.benchmark import metrics, report, runner
from neuro_orch.benchmark.metrics import (
    METRICS,
    RunMetrics,
    metrics_from_events,
    paired_bootstrap_ci,
)
from neuro_orch.benchmark.report import REFERENCE, markdown_summary, render_table, write_results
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
    "metrics",
    "metrics_from_events",
    "paired_bootstrap_ci",
    "render_table",
    "report",
    "run_benchmark",
    "runner",
    "write_results",
]
