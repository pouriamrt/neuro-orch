"""Scheduling strategies compared by the benchmark."""

from collections.abc import Callable

from neuro_orch.strategies.base import Dispatch, Strategy
from neuro_orch.strategies.greedy import GreedyCheapest
from neuro_orch.strategies.heft import GreedyHEFT
from neuro_orch.strategies.rolling import OrtoolsRolling
from neuro_orch.strategies.router import LLMRouterMock

# Benchmark order: the CP-SAT reference first, then the baselines from strongest to weakest.
STRATEGIES: dict[str, Callable[[], Strategy]] = {
    "ortools-rolling": OrtoolsRolling,
    "greedy-heft": GreedyHEFT,
    "greedy-cheapest": GreedyCheapest,
    "llm-router-mock": LLMRouterMock,
}

__all__ = [
    "STRATEGIES",
    "Dispatch",
    "GreedyCheapest",
    "GreedyHEFT",
    "LLMRouterMock",
    "OrtoolsRolling",
    "Strategy",
]
