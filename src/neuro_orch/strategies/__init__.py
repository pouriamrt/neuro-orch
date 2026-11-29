"""Scheduling strategies compared by the benchmark."""

from collections.abc import Callable
from functools import partial

from neuro_orch.scheduling import SolverConfig
from neuro_orch.strategies.base import Dispatch, Strategy
from neuro_orch.strategies.greedy import GreedyCheapest
from neuro_orch.strategies.heft import GreedyHEFT
from neuro_orch.strategies.rolling import OrtoolsRolling
from neuro_orch.strategies.router import LLMRouterMock
from neuro_orch.strategies.static import OrtoolsStatic

# Benchmark order: the CP-SAT reference first, then the baselines from strongest to weakest.
STRATEGIES: dict[str, Callable[[], Strategy]] = {
    "ortools-rolling": OrtoolsRolling,
    "greedy-heft": GreedyHEFT,
    "greedy-cheapest": GreedyCheapest,
    "llm-router-mock": LLMRouterMock,
}

# Ablations share the benchmark's seeds but are reported apart from the main comparison.
ABLATIONS: dict[str, Callable[[], Strategy]] = {
    "ortools-static": OrtoolsStatic,  # solve once, never re-plan
    # Post-hoc sensitivity: the tuned (0.45, 0.45, 0.1) with the risk term removed.
    "ortools-rolling-risk0": partial(
        OrtoolsRolling, SolverConfig(weights=(0.5, 0.5, 0.0)), name="ortools-rolling-risk0"
    ),
    # v0.2 candidate: cost term normalized by at least the cheapest paid plan (pre-registered).
    "ortools-rolling-paidref": partial(
        OrtoolsRolling, SolverConfig(cost_ref="paid"), name="ortools-rolling-paidref"
    ),
    # Opt-in: once the budget is infeasible, an overspent micro-USD weighs 3x a budgeted one
    # (λ=2 on top of the cost term). λ was picked on seeds 1000-1019 by the rule in
    # results/preregistration-0.2.md.
    "ortools-rolling-priced": partial(
        OrtoolsRolling, SolverConfig(overspend_penalty=2.0), name="ortools-rolling-priced"
    ),
}

__all__ = [
    "ABLATIONS",
    "STRATEGIES",
    "Dispatch",
    "GreedyCheapest",
    "GreedyHEFT",
    "LLMRouterMock",
    "OrtoolsRolling",
    "OrtoolsStatic",
    "Strategy",
]
