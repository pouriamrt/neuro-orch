"""Latency/throughput calibration: fit, probe, apply, load."""

import json
from pathlib import Path

import pytest
from factories import mk_agent
from fakes import ScriptedRunner

from neuro_orch.core.models import AgentProfile, RunResult, RunStatus, TaskNode
from neuro_orch.presets.calibration import (
    Sample,
    apply_calibration,
    fit,
    load_calibration,
    probe,
    rmse,
)


def test_fit_recovers_latency_and_speed() -> None:
    samples = [Sample(n, 1.0 + n / 50.0) for n in (100, 300, 600)]
    latency, tps = fit(samples)
    assert latency == pytest.approx(1.0)
    assert tps == pytest.approx(50.0)


def test_fit_falls_back_when_slope_is_not_positive() -> None:
    # Noise can make longer answers look faster; never return a negative speed.
    latency, tps = fit([Sample(100, 3.0), Sample(400, 2.5)])
    assert latency >= 0.0 and tps > 0.0


def test_fit_single_sample_uses_throughput_only() -> None:
    latency, tps = fit([Sample(200, 4.0)])
    assert (latency, tps) == (0.0, 50.0)


def test_fit_needs_samples() -> None:
    with pytest.raises(ValueError, match="no samples"):
        fit([])


async def test_probe_runs_each_length_and_fits() -> None:
    def script(t: TaskNode, a: AgentProfile, attempt: int, n: int) -> RunResult | None:
        return RunResult(
            tokens_in=20, tokens_out=t.est_out, duration_s=0.5 + t.est_out / 40, status=RunStatus.OK
        )

    agent = mk_agent("m", skills=("writing",))
    samples = await probe(
        ScriptedRunner(script), agent, lengths=(64, 256, 768), repeats=1, warmup=False
    )
    assert [s.tokens_out for s in samples] == [64, 256, 768]
    latency, tps = fit(samples)
    assert latency == pytest.approx(0.5) and tps == pytest.approx(40.0)


async def test_probe_skips_failed_calls() -> None:
    def script(t: TaskNode, a: AgentProfile, attempt: int, n: int) -> RunResult | None:
        if t.est_out == 256:
            return RunResult(tokens_in=0, tokens_out=0, duration_s=1.0, status=RunStatus.FAILED)
        return None

    samples = await probe(
        ScriptedRunner(script), mk_agent("m"), lengths=(64, 256), repeats=1, warmup=False
    )
    assert [s.tokens_out for s in samples] == [64]


def test_apply_overrides_only_calibrated_models() -> None:
    a, b = mk_agent("a"), mk_agent("b")
    cal = {"mock/a": {"base_latency_s": 0.4, "tokens_per_sec": 120.0}}
    out = {x.id: x for x in apply_calibration((a, b), cal)}
    assert (out["a"].base_latency_s, out["a"].tokens_per_sec) == (0.4, 120.0)
    assert out["b"] == b


def test_load_calibration_roundtrip_and_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "cal.json"
    path.write_text(json.dumps({"models": {"x": {"base_latency_s": 1, "tokens_per_sec": 9}}}))
    assert load_calibration(path) == {"x": {"base_latency_s": 1.0, "tokens_per_sec": 9.0}}
    assert load_calibration(tmp_path / "absent.json") == {}


async def test_probe_discards_warmup_and_repeats_each_length() -> None:
    runner = ScriptedRunner()
    samples = await probe(runner, mk_agent("m"), lengths=(64, 256), repeats=2, warmup=True)
    assert len(runner.calls) == 1 + 2 * 2  # warm-up is called but not sampled
    assert [s.tokens_out for s in samples] == [64, 64, 256, 256]


def test_rmse_is_zero_on_exact_fit() -> None:
    samples = [Sample(n, 1.0 + n / 50.0) for n in (100, 300)]
    assert rmse(samples, 1.0, 50.0) == pytest.approx(0.0)
    assert rmse([Sample(100, 4.0)], 1.0, 50.0) == pytest.approx(1.0)


def test_fit_rejects_unusable_samples_cleanly() -> None:
    from neuro_orch.core.models import NeuroOrchError

    with pytest.raises(NeuroOrchError, match="cannot fit"):
        fit([Sample(100, 0.0), Sample(200, 0.0)])
