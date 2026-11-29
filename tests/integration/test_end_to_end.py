"""End-to-end: real planner + fleet + mock environment + engine + every strategy."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path

from neuro_orch.benchmark import BenchmarkConfig, blake_seed, run_benchmark, write_results
from neuro_orch.core.models import Event, EventType, Fleet
from neuro_orch.core.state import VirtualClock
from neuro_orch.execution.engine import run_workflow
from neuro_orch.execution.runners import MockEnvironment, MockStochasticRunner
from neuro_orch.planning import random_workflow
from neuro_orch.presets.fleets import benchmark_fleet
from neuro_orch.strategies import STRATEGIES

SMALL = BenchmarkConfig(base_seed=1000, n_dags=2, n_realizations=2)

_SCRIPT = """
import sys
from pathlib import Path
from neuro_orch.benchmark import BenchmarkConfig, run_benchmark, write_results
from neuro_orch.presets.fleets import benchmark_fleet
from neuro_orch.planning import random_workflow
from neuro_orch.execution.runners import MockEnvironment, MockStochasticRunner
from neuro_orch.strategies import STRATEGIES
res = run_benchmark(BenchmarkConfig(base_seed=1000, n_dags=2, n_realizations=2), STRATEGIES,
    workflow_factory=random_workflow, fleet=benchmark_fleet(),
    runner_factory=lambda s, f: MockStochasticRunner(MockEnvironment(s, f)))
write_results(res, Path(sys.argv[1]))
"""


def _mock(seed: int, fleet: Fleet) -> MockStochasticRunner:
    return MockStochasticRunner(MockEnvironment(seed, fleet))


def test_benchmark_byte_identical_across_processes(tmp_path: Path) -> None:
    # Separate interpreters with different hash seeds: catches any hash()/set-order dependence.
    outs = []
    for i, hashseed in enumerate(("1", "4242")):
        out = tmp_path / f"run{i}"
        env = {**os.environ, "PYTHONHASHSEED": hashseed}
        subprocess.run([sys.executable, "-c", _SCRIPT, str(out)], check=True, env=env)
        outs.append((out / "benchmark-1000.json").read_bytes())
    assert outs[0] == outs[1]


def test_all_strategies_complete_small_run(tmp_path: Path) -> None:
    res = run_benchmark(
        SMALL,
        STRATEGIES,
        workflow_factory=random_workflow,
        fleet=benchmark_fleet(),
        runner_factory=_mock,
    )
    assert set(res.runs) == set(STRATEGIES)
    for runs in res.runs.values():
        assert len(runs) == SMALL.n_dags * SMALL.n_realizations
        assert all(0.0 < m.success_rate <= 1.0 for m in runs)
    assert all(m.n_resolves > 0 for m in res.runs["ortools-rolling"])
    bench, timing = write_results(res, tmp_path)
    assert bench.exists() and timing.exists()


def _realized(events: list[Event]) -> dict[tuple[str, int], int]:
    """(task, attempt) -> realized input tokens, for attempts the environment accepted."""
    kinds = (EventType.FINISH, EventType.FAIL)
    return {(e.task or "", int(e.data["attempt"])): e.tokens_in for e in events if e.type in kinds}


def test_crn_paired_across_strategies() -> None:
    wf = random_workflow(1003)
    fleet = benchmark_fleet()
    env_seed = blake_seed("1003:0")
    logs = {
        name: asyncio.run(
            run_workflow(
                wf,
                fleet,
                factory(),
                MockStochasticRunner(MockEnvironment(env_seed, fleet)),
                VirtualClock(),
                seed=env_seed,
            )
        )
        for name, factory in sorted(STRATEGIES.items())
    }
    realized = {name: _realized(ev) for name, ev in logs.items()}
    a, b = realized["ortools-rolling"], realized["greedy-heft"]
    shared = sorted(set(a) & set(b))
    assert len(shared) >= 10
    assert all(a[k] == b[k] for k in shared)
