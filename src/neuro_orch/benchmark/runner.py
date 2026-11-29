"""Benchmark driver: every strategy on every (DAG, realization) pair with a shared seed.

Planner and fleet are injected, so this module never imports them.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from neuro_orch.benchmark.metrics import RunMetrics, metrics_from_events
from neuro_orch.core.models import MICRO_PER_USD, Fleet, Workflow
from neuro_orch.core.state import VirtualClock
from neuro_orch.execution.engine import run_workflow
from neuro_orch.execution.runners import BaseAgentRunner
from neuro_orch.scheduling import eligible_agents
from neuro_orch.strategies.base import Strategy

log = logging.getLogger(__name__)


BUDGET_FACTOR = 1.25


@dataclass(frozen=True)
class BenchmarkConfig:
    base_seed: int = 0
    n_dags: int = 20
    n_realizations: int = 3


@dataclass
class BenchmarkResult:
    cfg: BenchmarkConfig
    # strategy -> metrics ordered by (dag, realization); same order across strategies (paired)
    runs: dict[str, list[RunMetrics]] = field(default_factory=dict)


def blake_seed(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def budget_for(workflow: Workflow, fleet: Fleet) -> float:
    """1.25 x the cheapest *paid* eligible assignment; free-only tasks contribute nothing."""
    total = 0
    for task in workflow.tasks:
        paid = [c for a in eligible_agents(task, fleet) if (c := a.est_cost_micro(task)) > 0]
        total += min(paid, default=0)
    return BUDGET_FACTOR * total / MICRO_PER_USD


def run_benchmark(
    cfg: BenchmarkConfig,
    strategy_factories: Mapping[str, Callable[[], Strategy]],
    *,
    workflow_factory: Callable[[int], Workflow],
    fleet: Fleet,
    runner_factory: Callable[[int, Fleet], BaseAgentRunner],
) -> BenchmarkResult:
    """Run every strategy on every (dag, realization) pair with a shared env seed."""
    result = BenchmarkResult(cfg=cfg, runs={name: [] for name in sorted(strategy_factories)})
    for i in range(cfg.n_dags):
        dag_seed = cfg.base_seed + i
        base = workflow_factory(dag_seed)
        wf = base.model_copy(update={"budget_usd": budget_for(base, fleet)})
        for r in range(cfg.n_realizations):
            env_seed = blake_seed(f"{dag_seed}:{r}")
            for name in sorted(strategy_factories):
                events = asyncio.run(
                    run_workflow(
                        wf,
                        fleet,
                        strategy_factories[name](),
                        runner_factory(env_seed, fleet),
                        VirtualClock(),
                        seed=env_seed,
                    )
                )
                result.runs[name].append(metrics_from_events(events, wf.budget_usd))
                log.info("dag=%d r=%d strategy=%s done", dag_seed, r, name)
    return result
