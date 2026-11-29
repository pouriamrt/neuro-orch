"""Execution backends behind the frozen ``BaseAgentRunner`` contract."""

from neuro_orch.execution.runners.base import BaseAgentRunner
from neuro_orch.execution.runners.litellm_runner import LiteLLMRunner
from neuro_orch.execution.runners.mock import MockEnvironment, MockStochasticRunner

__all__ = ["BaseAgentRunner", "LiteLLMRunner", "MockEnvironment", "MockStochasticRunner"]
