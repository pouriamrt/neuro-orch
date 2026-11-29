"""Benchmark metrics, stats and results files, on synthetic event lists."""

import json
from pathlib import Path
from typing import Any

import pytest
from factories import mk_agent, mk_fleet, mk_task

from neuro_orch import benchmark
from neuro_orch.benchmark import (
    BenchmarkConfig,
    BenchmarkResult,
    RunMetrics,
    budget_for,
    metrics_from_events,
    paired_bootstrap_ci,
    run_benchmark,
    write_results,
)
from neuro_orch.core.models import Event, EventType, Workflow
from neuro_orch.core.state import Clock


def ev(t: float, type_: EventType, **kw: Any) -> Event:
    return Event(t=t, type=type_, **kw)


def plan(n: int) -> Event:
    return ev(0.0, EventType.PLAN, data={"n_tasks": n, "strategy": "s"})


def test_metrics_counts_429_oom() -> None:
    events = [
        plan(2),
        ev(1.0, EventType.RATE_LIMITED, task="a"),
        ev(2.0, EventType.RATE_LIMITED, task="a"),
        ev(3.0, EventType.OOM, task="b"),
        ev(4.0, EventType.FINISH, task="a", cost_micro=2_000_000),
        ev(9.0, EventType.FAIL, task="b", cost_micro=1_000_000),
        ev(5.0, EventType.RESOLVE, solve_ms=12.5, data={"det_time": 0.25}),
    ]
    m = metrics_from_events(events, None)
    assert (m.n_429, m.n_oom, m.n_resolves) == (2, 1, 1)
    assert m.makespan == 9.0
    assert m.cost_usd == 3.0
    assert m.cost_per_completed_usd == 3.0
    assert m.solver_ms == (12.5,)
    assert m.solver_det_time == 0.25


def test_success_rate_counts_spawned() -> None:
    events = [
        plan(2),
        ev(1.0, EventType.SPAWN, task="a", data={"children": ["a.fc0", "a.fc1"]}),
        ev(2.0, EventType.FINISH, task="a"),
        ev(3.0, EventType.FINISH, task="a.fc0"),
    ]
    assert metrics_from_events(events, None).success_rate == 0.5  # 2 of 4


def test_budget_overrun() -> None:
    events = [plan(1), ev(1.0, EventType.FINISH, task="a", cost_micro=1_500_000)]
    assert metrics_from_events(events, 1.0).budget_overrun_usd == pytest.approx(0.5)
    assert metrics_from_events(events, 2.0).budget_overrun_usd == 0.0
    assert metrics_from_events(events, None).budget_overrun_usd == 0.0


def test_bootstrap_ci_seeded_and_brackets_mean() -> None:
    diffs = [1.0, 2.0, 3.0, 4.0, 5.0, 2.5, 3.5]
    a = paired_bootstrap_ci(diffs, n=500, seed=7)
    assert a == paired_bootstrap_ci(diffs, n=500, seed=7)
    mean, lo, hi = a
    assert lo <= mean <= hi
    assert mean == pytest.approx(sum(diffs) / len(diffs))


def test_budget_for_ignores_free_agents() -> None:
    free = mk_agent("free", cin=0.0, cout=0.0)
    paid = mk_agent("paid", cin=0.001, cout=0.001)  # 200 tokens -> 0.0002 USD
    wf = Workflow(id="w", tasks=(mk_task("a"), mk_task("b", skills=["y"])))
    fleet = mk_fleet(free, paid, mk_agent("only_free", skills=["y"], cin=0.0, cout=0.0))
    assert budget_for(wf, fleet) == pytest.approx(1.25 * 0.0002)


def _result() -> BenchmarkResult:
    m = RunMetrics(10.123456789, 1.5, 0.75, 2, 1, 0.0, 0, 1.0, 3, (5.0, 9.0), 0.5)
    return BenchmarkResult(
        cfg=BenchmarkConfig(base_seed=42),
        runs={"ortools-rolling": [m, m], "greedy-heft": [m, m]},
    )


def test_write_results_excludes_timing(tmp_path: Path) -> None:
    bench_path, timing_path = write_results(_result(), tmp_path)
    assert bench_path.name == "benchmark-42.json" and timing_path.name == "timing-42.json"
    text = bench_path.read_text("utf-8")
    assert "solver_ms" not in text
    assert "10.123457" in text  # rounded to 6 dp
    timing = json.loads(timing_path.read_text("utf-8"))
    assert timing["greedy-heft"]["per_solve_ms"]["p50"] == 7.0
    write_results(_result(), tmp_path / "again")
    assert (tmp_path / "again" / "benchmark-42.json").read_text("utf-8") == text


def test_cis_resample_dags_not_runs() -> None:
    # 2 DAGs x 3 realizations: the CI is over the 2 per-DAG means, not the 6 runs.
    def m(mk: float) -> RunMetrics:
        return RunMetrics(mk, 1.0, 0.5, 0, 0, 0.0, 0, 1.0, 0, (), 0.0)

    ref = [m(10.0)] * 6
    other = [m(11.0), m(12.0), m(13.0), m(20.0), m(20.0), m(20.0)]
    res = BenchmarkResult(
        cfg=BenchmarkConfig(n_dags=2, n_realizations=3),
        runs={"ortools-rolling": ref, "greedy-heft": other},
    )
    assert benchmark.per_dag_diffs(res, "greedy-heft", "makespan") == [2.0, 10.0]


def test_run_benchmark_with_fake_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    seeds: list[int] = []

    async def fake_run(
        workflow: Workflow, fleet: Any, strategy: Any, runner: Any, clock: Clock, *, seed: int
    ) -> list[Event]:
        seeds.append(seed)
        return [plan(1), ev(2.0, EventType.FINISH, task="a", cost_micro=100)]

    monkeypatch.setattr(benchmark.runner, "run_workflow", fake_run)
    fleet = mk_fleet(mk_agent("m"))

    class Dummy:
        name = "d"

    res = run_benchmark(
        BenchmarkConfig(n_dags=2, n_realizations=2),
        {"a": Dummy, "b": Dummy},  # type: ignore[dict-item]
        workflow_factory=lambda s: Workflow(id=f"w{s}", tasks=(mk_task("a"),)),
        fleet=fleet,
        runner_factory=lambda s, f: None,  # type: ignore[arg-type,return-value]
    )
    assert {k: len(v) for k, v in res.runs.items()} == {"a": 4, "b": 4}
    assert seeds[0] == seeds[1]  # strategies share the env seed within a (dag, r) pair


def test_cost_per_completed_is_none_when_nothing_finished() -> None:
    # Regression: 0.0 here made a run that failed everything look like the cheapest.
    events = [plan(1), ev(1.0, EventType.FAIL, task="a", cost_micro=500)]
    assert metrics_from_events(events, None).cost_per_completed_usd is None


def test_budget_violation_counted_in_integer_micro() -> None:
    events = [plan(1), ev(1.0, EventType.FINISH, task="a", cost_micro=300_001)]
    assert metrics_from_events(events, 0.3).budget_violations == 1
    assert metrics_from_events(events, 0.300001).budget_violations == 0


def test_results_json_uses_lf_and_carries_cis(tmp_path: Path) -> None:
    bench_path, _ = write_results(_result(), tmp_path)
    raw = bench_path.read_bytes()
    assert b"\r\n" not in raw
    cis = json.loads(raw)["paired_ci_vs_reference"]["greedy-heft"]
    assert cis["makespan"] == [0.0, 0.0, 0.0]
    assert "ortools-rolling" not in json.loads(raw)["paired_ci_vs_reference"]


def test_markdown_summary_puts_reference_first_with_cis(tmp_path: Path) -> None:
    bench_path, _ = write_results(_result(), tmp_path)
    md = benchmark.markdown_summary(json.loads(bench_path.read_text("utf-8")))
    rows = [line for line in md.splitlines() if line.startswith("| ")]
    assert rows[1].startswith("| **ortools-rolling** |")
    assert "| greedy-heft | 0.0 [0.0, 0.0]" in md


def _m(makespan: float, cost: float, solver_ms: tuple[float, ...] = ()) -> RunMetrics:
    return RunMetrics(makespan, cost, cost, 0, 0, 0.0, 0, 1.0, len(solver_ms), solver_ms, 0.0)


def test_win_loss_tie_per_dag_with_tolerance() -> None:
    # 3 DAGs x 2 realizations. DAG means: ref 100/100/100; other 110 (ref better), 90, 100.3 (tie).
    ref = [_m(100, 1)] * 6
    other = [_m(105, 1), _m(115, 1), _m(90, 1), _m(90, 1), _m(100.3, 1), _m(100.3, 1)]
    res = BenchmarkResult(
        cfg=BenchmarkConfig(n_dags=3, n_realizations=2),
        runs={"ortools-rolling": ref, "greedy-heft": other},
    )
    assert benchmark.win_loss_tie(res, "greedy-heft", "makespan") == {
        "reference_better": 1,
        "baseline_better": 1,
        "ties": 1,
    }


def test_solver_overhead_percentiles_and_pessimistic_makespan() -> None:
    runs = [_m(10.0, 1, (100.0, 300.0)), _m(20.0, 1, (200.0,))]
    out = benchmark.solver_overhead(runs)
    assert out["per_solve_ms"]["max"] == 300.0 and out["per_solve_ms"]["n"] == 3
    assert out["runs"][0]["makespan_plus_solve_s"] == pytest.approx(10.4)
    assert out["per_run_solve_s"]["max"] == pytest.approx(0.4)


def test_ablations_written_apart_and_rendered(tmp_path: Path) -> None:
    res = BenchmarkResult(
        cfg=BenchmarkConfig(n_dags=1, n_realizations=2),
        runs={
            "ortools-rolling": [_m(10, 1)] * 2,
            "greedy-heft": [_m(12, 1)] * 2,
            "ortools-static": [_m(11, 1)] * 2,
        },
    )
    bench_path, _ = write_results(res, tmp_path, ablations={"ortools-static"})
    doc = json.loads(bench_path.read_text("utf-8"))
    assert set(doc["strategies"]) == {"ortools-rolling", "greedy-heft"}
    assert set(doc["ablations"]) == {"ortools-static"}
    md = benchmark.markdown_summary(doc)
    assert "Ablations" in md and "| ortools-static |" in md


def test_n_unplanned_counts_starts_outside_any_plan() -> None:
    events = [
        plan(2),
        ev(0.0, EventType.RESOLVE, solve_ms=1.0, data={"snapshot": {"a": ["A", 0, 3]}}),
        ev(0.0, EventType.START, task="a"),
        ev(3.0, EventType.FINISH, task="a"),
        ev(3.0, EventType.START, task="a.fc0"),
        ev(5.0, EventType.FINISH, task="a.fc0"),
    ]
    assert metrics_from_events(events, None).n_unplanned == 1
    assert (
        metrics_from_events([plan(1), ev(1.0, EventType.FINISH, task="x")], None).n_unplanned
        is None
    )


def test_budget_relaxations_counted() -> None:
    events = [
        plan(1),
        ev(1.0, EventType.RELAXATION, data={"conflicts": ["budget"], "slack": {"budget": 5}}),
        ev(2.0, EventType.RELAXATION, data={"conflicts": ["deadline"], "slack": {"deadline": 3}}),
        ev(3.0, EventType.FINISH, task="a"),
    ]
    assert metrics_from_events(events, None).n_budget_relaxations == 1


def test_budget_panic_analysis_written_to_json(tmp_path: Path) -> None:
    def m(mk: float, relax: int) -> RunMetrics:
        return RunMetrics(mk, 1.0, 1.0, 0, 0, 0.0, 0, 1.0, 1, (1.0,), 0.0, 0, relax)

    res = BenchmarkResult(
        cfg=BenchmarkConfig(n_dags=1, n_realizations=4),
        runs={
            "ortools-rolling": [m(100, 2), m(100, 0), m(120, 3), m(100, 0)],
            "ortools-static": [m(60, 0), m(98, 0), m(70, 0), m(96, 0)],
        },
    )
    bench_path, _ = write_results(res, tmp_path, ablations={"ortools-static"})
    panic = json.loads(bench_path.read_text("utf-8"))["analysis"]["budget_panic"]
    assert panic["runs_with_budget_relaxation"] == 2
    assert panic["mean_gap_with_relaxation_s"] == -45.0
    assert panic["mean_gap_without_relaxation_s"] == -3.0
    assert panic["pearson_r_relaxations_vs_gap"] < 0


def test_results_record_fleet_and_calibration_provenance(tmp_path: Path) -> None:
    from neuro_orch.benchmark import BenchmarkResult as BR

    res = BR(cfg=BenchmarkConfig(n_dags=1, n_realizations=1), runs={"ortools-rolling": [_m(1, 1)]})
    fleet = mk_fleet(mk_agent("A", tps=77.0, lat=0.5, conc=2))
    bench_path, _ = write_results(res, tmp_path, fleet=fleet, calibration_sha256="abc123")
    doc = json.loads(bench_path.read_text("utf-8"))
    assert doc["fleet"]["calibration_sha256"] == "abc123"
    assert doc["fleet"]["agents"]["A"] == {
        "base_latency_s": 0.5,
        "max_concurrent": 2,
        "tokens_per_sec": 77.0,
    }


def test_mismatched_run_counts_raise() -> None:
    res = BenchmarkResult(
        cfg=BenchmarkConfig(n_dags=1, n_realizations=2),
        runs={"ortools-rolling": [_m(1, 1)] * 2, "greedy-heft": [_m(1, 1)]},
    )
    with pytest.raises(ValueError, match="paired"):
        benchmark.win_loss_tie(res, "greedy-heft", "makespan")
