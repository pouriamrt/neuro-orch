"""Results files and the markdown report.

Only deterministic metrics go to ``benchmark-<seed>.json`` (byte-identical on rerun);
wall-clock solver time goes to ``timing-<seed>.json``.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from neuro_orch.benchmark.metrics import METRICS, paired_bootstrap_ci
from neuro_orch.benchmark.runner import BenchmarkResult

REFERENCE = "ortools-rolling"


ROUND_DP = 6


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
        bench["paired_ci_method"] = "percentile bootstrap over DAGs; realizations averaged per DAG"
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
    """Per-DAG mean of (strategy - reference) over its realizations.

    The realizations of one DAG share that DAG, so they are not independent samples; the
    bootstrap resamples DAGs (a cluster bootstrap), not runs. Pairs with a None side are skipped.
    """
    ref = result.runs.get(REFERENCE, [])
    runs = result.runs[name]
    if len(ref) != len(runs):
        return []
    k = max(1, result.cfg.n_realizations)
    out: list[float] = []
    for i in range(0, len(runs), k):
        pairs = [
            (getattr(m, metric), getattr(r, metric))
            for m, r in zip(runs[i : i + k], ref[i : i + k], strict=True)
        ]
        diffs = [float(a) - float(b) for a, b in pairs if a is not None and b is not None]
        if diffs:
            out.append(statistics.fmean(diffs))
    return out


def _paired_cis(result: BenchmarkResult, name: str) -> dict[str, list[float] | None]:
    out: dict[str, list[float] | None] = {}
    for metric in METRICS:
        diffs = _paired(result, name, metric)
        out[metric] = list(paired_bootstrap_ci(diffs)) if diffs else None
    return out


_MD_METRICS = (
    ("makespan", "makespan (s)", "{:.1f}"),
    ("cost_usd", "cost ($)", "{:.4f}"),
    ("cost_per_completed_usd", "$ per completed task", "{:.5f}"),
    ("n_429", "429s", "{:.2f}"),
    ("n_oom", "OOMs", "{:.2f}"),
    ("budget_violations", "budget violations", "{:.2f}"),
    ("success_rate", "success rate", "{:.3f}"),
)


def markdown_summary(bench_json: dict[str, Any]) -> str:
    """README tables built from ``benchmark-<seed>.json``, so numbers are never hand-typed."""
    strategies = bench_json["strategies"]
    order = [REFERENCE, *sorted(n for n in strategies if n != REFERENCE)]
    head = "| strategy | " + " | ".join(label for _, label, _ in _MD_METRICS) + " |"
    lines = [head, "|" + "---|" * (len(_MD_METRICS) + 1)]
    for name in order:
        rows = strategies[name]
        cells = []
        for key, _, fmt in _MD_METRICS:
            vals = [r[key] for r in rows if r[key] is not None]
            cells.append(fmt.format(statistics.fmean(vals)) if vals else "n/a")
        label = f"**{name}**" if name == REFERENCE else name
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Paired difference (baseline - {REFERENCE}), mean [95% CI, resampling DAGs]:",
        "",
    ]
    lines += [head.replace("strategy", "baseline"), lines[1]]
    for name in order[1:]:
        cis = bench_json["paired_ci_vs_reference"][name]
        cells = [
            "n/a"
            if cis[k] is None
            else f"{fmt.format(cis[k][0])} [{fmt.format(cis[k][1])}, {fmt.format(cis[k][2])}]"
            for k, _, fmt in _MD_METRICS
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
