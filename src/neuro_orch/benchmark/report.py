"""Results files and the markdown report.

Only deterministic metrics go to ``benchmark-<seed>.json`` (byte-identical on rerun);
wall-clock solver time goes to ``timing-<seed>.json``. Ablation strategies are kept in their own
block so the main comparison is never mixed with them.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Collection
from dataclasses import asdict
from pathlib import Path
from typing import Any

from neuro_orch.benchmark.analysis import (
    REFERENCE,
    TIE_TOLERANCE,
    WLT_METRICS,
    budget_panic,
    paired_cis,
    solver_overhead,
    win_loss_tie,
)
from neuro_orch.benchmark.runner import BenchmarkResult
from neuro_orch.core.models import Fleet

ROUND_DP = 6
CI_METHOD = "percentile bootstrap over DAGs; realizations averaged per DAG"
Rows = list[dict[str, Any]]


def _round(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, ROUND_DP)
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_round(v) for v in obj]
    return obj


def _rows(result: BenchmarkResult, name: str) -> Rows:
    rows = []
    for m in result.runs[name]:
        row = asdict(m)
        del row["solver_ms"]  # wall-clock: timing file only
        rows.append(row)
    return rows


def _fleet_block(fleet: Fleet | None, calibration_sha256: str | None) -> dict[str, Any] | None:
    """The exact speeds and caps the run used, so results stay traceable to their calibration."""
    if fleet is None:
        return None
    return {
        "calibration_sha256": calibration_sha256,
        "agents": {
            a.id: {
                "base_latency_s": a.base_latency_s,
                "tokens_per_sec": a.tokens_per_sec,
                "max_concurrent": a.max_concurrent,
            }
            for a in sorted(fleet.agents, key=lambda a: a.id)
        },
    }


def write_results(
    result: BenchmarkResult,
    out_dir: Path,
    ablations: Collection[str] = (),
    *,
    fleet: Fleet | None = None,
    calibration_sha256: str | None = None,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = result.cfg.base_seed
    names = sorted(result.runs)
    others = [n for n in names if n != REFERENCE]
    bench: dict[str, Any] = {
        "config": asdict(result.cfg),
        "strategies": {n: _rows(result, n) for n in names if n not in ablations},
        "ablations": {n: _rows(result, n) for n in names if n in ablations},
        "paired_ci_method": CI_METHOD,
        "paired_ci_vs_reference": {n: paired_cis(result, n) for n in others},
        "per_dag_vs_reference": {
            "tie_tolerance": TIE_TOLERANCE,
            "metrics": {n: {m: win_loss_tie(result, n, m) for m in WLT_METRICS} for n in others},
        },
        "analysis": {"budget_panic": budget_panic(result)},
        "fleet": _fleet_block(fleet, calibration_sha256),
    }
    timing = {n: solver_overhead(result.runs[n]) for n in names}
    bench_path = out_dir / f"benchmark-{seed}.json"
    timing_path = out_dir / f"timing-{seed}.json"
    # write_bytes: no newline translation, so the file is byte-identical on Windows and Linux
    bench_path.write_bytes((json.dumps(_round(bench), sort_keys=True, indent=2) + "\n").encode())
    timing_path.write_bytes((json.dumps(_round(timing), sort_keys=True, indent=2) + "\n").encode())
    return bench_path, timing_path


_MD_METRICS = (
    ("makespan", "makespan (s)", "{:.1f}"),
    ("cost_usd", "cost ($)", "{:.4f}"),
    ("cost_per_completed_usd", "$ per completed task", "{:.5f}"),
    ("n_429", "429s", "{:.2f}"),
    ("n_oom", "OOMs", "{:.2f}"),
    ("budget_violations", "budget violations", "{:.2f}"),
    ("success_rate", "success rate", "{:.3f}"),
)
_SEP = "|" + "---|" * (len(_MD_METRICS) + 1)


def _mean(rows: Rows, key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return statistics.fmean(vals) if vals else None


def _means_table(block: dict[str, Rows], bold_reference: bool) -> list[str]:
    lines = ["| strategy | " + " | ".join(label for _, label, _ in _MD_METRICS) + " |", _SEP]
    for name in sorted(block, key=lambda n: (n != REFERENCE, n)):
        cells = [
            "n/a" if (v := _mean(block[name], k)) is None else fmt.format(v)
            for k, _, fmt in _MD_METRICS
        ]
        label = f"**{name}**" if bold_reference and name == REFERENCE else name
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def _ci_cell(ci: list[float] | None, fmt: str) -> str:
    return (
        "n/a" if ci is None else f"{fmt.format(ci[0])} [{fmt.format(ci[1])}, {fmt.format(ci[2])}]"
    )


def _ci_table(bench: dict[str, Any], names: list[str]) -> list[str]:
    lines = ["| vs reference | " + " | ".join(label for _, label, _ in _MD_METRICS) + " |", _SEP]
    for name in names:
        cis = bench["paired_ci_vs_reference"][name]
        cells = [_ci_cell(cis[k], fmt) for k, _, fmt in _MD_METRICS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def _wlt_table(bench: dict[str, Any], names: list[str]) -> list[str]:
    per_dag = bench["per_dag_vs_reference"]["metrics"]
    header = " | ".join(f"{m} (rolling better / other better / tie)" for m in WLT_METRICS)
    lines = [f"| vs reference | {header} |", "|" + "---|" * (len(WLT_METRICS) + 1)]
    for name in names:
        cells = [
            f"{c['reference_better']} / {c['baseline_better']} / {c['ties']}"
            for c in (per_dag[name][m] for m in WLT_METRICS)
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def _ablation_lines(bench: dict[str, Any]) -> list[str]:
    ablations: dict[str, Rows] = bench.get("ablations", {})
    if not ablations:
        return []
    names = sorted(ablations)
    lines = [
        "",
        "Ablations (same seeds and random numbers, reported apart from the comparison):",
        "",
    ]
    lines += _means_table(ablations, bold_reference=False)
    unplanned = [
        f"{n} {v:.2f}" for n in names if (v := _mean(ablations[n], "n_unplanned")) is not None
    ]
    if unplanned:
        lines += [
            "",
            "Tasks per run dispatched without a CP-SAT plan: " + ", ".join(unplanned) + ".",
        ]
    return [*lines, "", *_ci_table(bench, names), "", *_wlt_table(bench, names)]


def markdown_summary(bench_json: dict[str, Any]) -> str:
    """README tables built from ``benchmark-<seed>.json``, so numbers are never hand-typed."""
    baselines = sorted(n for n in bench_json["strategies"] if n != REFERENCE)
    tol = bench_json["per_dag_vs_reference"]["tie_tolerance"]
    lines = _means_table(bench_json["strategies"], bold_reference=True)
    lines += [
        "",
        f"Paired difference (strategy - {REFERENCE}), mean [95% CI, resampling DAGs]:",
        "",
    ]
    lines += _ci_table(bench_json, baselines)
    lines += ["", f"Per-DAG outcomes (DAG mean over realizations; tie = within {tol:.1%}):", ""]
    lines += _wlt_table(bench_json, baselines)
    lines += _ablation_lines(bench_json)
    return "\n".join(lines) + "\n"
