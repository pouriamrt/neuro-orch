"""Pre-registered λ sweep (results/preregistration-0.2.md), tuning seeds 1000-1019 only.

Usage: uv run python scripts/v0.2/sweep_lambda.py > results/sweep-0.2-1000.json
"""

import json
import statistics as st
from functools import partial

from neuro_orch.benchmark.runner import BenchmarkConfig, run_benchmark
from neuro_orch.execution.runners import MockEnvironment, MockStochasticRunner
from neuro_orch.planning import random_workflow
from neuro_orch.presets.fleets import benchmark_fleet
from neuro_orch.scheduling import SolverConfig
from neuro_orch.strategies import OrtoolsRolling, OrtoolsStatic

GRID = (0, 0.25, 0.5, 1, 2, 4, 8)
f = {"rolling": OrtoolsRolling, "static": OrtoolsStatic}
for lam in GRID:
    f[f"priced-{lam}"] = partial(
        OrtoolsRolling, SolverConfig(overspend_penalty=float(lam)), name=f"priced-{lam}"
    )
res = run_benchmark(
    BenchmarkConfig(base_seed=1000, n_dags=20, n_realizations=3),
    f,
    workflow_factory=random_workflow,
    fleet=benchmark_fleet(),
    runner_factory=lambda s, fl: MockStochasticRunner(MockEnvironment(s, fl)),
)
out = {
    k: {
        "makespan": round(st.mean(m.makespan for m in v), 3),
        "overrun": round(st.mean(m.budget_overrun_usd for m in v), 6),
        "cost": round(st.mean(m.cost_usd for m in v), 6),
        "success": round(st.mean(m.success_rate for m in v), 4),
    }
    for k, v in res.runs.items()
}
print(json.dumps(out, indent=1))
