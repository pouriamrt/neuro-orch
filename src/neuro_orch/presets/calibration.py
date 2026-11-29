"""Measure each model's latency and throughput from a few real calls, so plans use real speeds.

``duration = base_latency_s + tokens_out / tokens_per_sec`` is fitted by least squares on probes of
different output lengths. Results live in the packaged ``calibration.json``, which the fleet
presets apply at import time.
"""

from __future__ import annotations

import json
import logging
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from neuro_orch.core.models import AgentProfile, RunStatus, TaskNode
from neuro_orch.execution.runners.base import BaseAgentRunner

log = logging.getLogger(__name__)

PROBE_LENGTHS = (64, 256, 768)  # output tokens requested per probe; spread them for a good fit
PROBE_TOPIC = "Explain how lithium-ion batteries store energy."
Calibration = dict[str, dict[str, float]]  # model -> {"base_latency_s", "tokens_per_sec"}


@dataclass(frozen=True)
class Sample:
    tokens_out: int
    duration_s: float


def fit(samples: Sequence[Sample]) -> tuple[float, float]:
    """(base_latency_s, tokens_per_sec). Falls back to pure throughput if the fit is degenerate."""
    if not samples:
        raise ValueError("no samples to fit")
    xs = [float(s.tokens_out) for s in samples]
    ys = [s.duration_s for s in samples]
    if len(set(xs)) >= 2:
        slope, intercept = statistics.linear_regression(xs, ys)
        if slope > 0 and intercept >= 0:
            return intercept, 1.0 / slope
    # Noise made the line meaningless: assume no fixed latency, use the median throughput.
    return 0.0, statistics.median(x / y for x, y in zip(xs, ys, strict=True) if y > 0)


async def probe(
    runner: BaseAgentRunner, agent: AgentProfile, lengths: Sequence[int] = PROBE_LENGTHS
) -> list[Sample]:
    """One call per requested length; failed calls are logged and skipped."""
    samples: list[Sample] = []
    skill = sorted(agent.skills)[0]
    for n in lengths:
        task = TaskNode(
            id=f"probe-{n}", name=PROBE_TOPIC, skills=frozenset({skill}), est_in=50, est_out=n
        )
        result = await runner.run(task, agent, 0, 0.0)
        if result.status is RunStatus.OK and result.tokens_out > 0:
            samples.append(Sample(result.tokens_out, result.duration_s))
        else:
            log.warning("probe %s/%d failed: %s", agent.model, n, result.status)
    return samples


def apply_calibration(
    agents: Sequence[AgentProfile], calibration: Mapping[str, Mapping[str, float]]
) -> tuple[AgentProfile, ...]:
    """Agents with measured speeds swapped in; uncalibrated models keep their assumed values."""
    out = []
    for a in agents:
        m = calibration.get(a.model)
        if m is not None:
            a = a.model_copy(
                update={
                    "base_latency_s": m["base_latency_s"],
                    "tokens_per_sec": m["tokens_per_sec"],
                }
            )
        out.append(a)
    return tuple(out)


def packaged_path() -> Path:
    return Path(str(resources.files("neuro_orch.presets") / "calibration.json"))


def load_calibration(path: Path | None = None) -> Calibration:
    """Model speeds from ``path`` (default: the packaged file); empty if it does not exist."""
    path = path or packaged_path()
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))["models"]
    return {
        model: {k: float(v[k]) for k in ("base_latency_s", "tokens_per_sec")}
        for model, v in sorted(raw.items())
    }


def write_calibration(
    path: Path, fitted: Mapping[str, tuple[float, float, int]], date: str
) -> None:
    """``fitted``: model -> (base_latency_s, tokens_per_sec, n_samples)."""
    doc = {
        "measured": date,
        "method": "least-squares fit of duration = latency + tokens_out / tokens_per_sec",
        "probe_lengths": list(PROBE_LENGTHS),
        "models": {
            m: {"base_latency_s": round(lat, 3), "tokens_per_sec": round(tps, 1), "n_samples": n}
            for m, (lat, tps, n) in sorted(fitted.items())
        },
    }
    path.write_bytes((json.dumps(doc, indent=2, sort_keys=True) + "\n").encode())
