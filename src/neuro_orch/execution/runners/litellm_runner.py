"""Real LLM execution through LiteLLM (imported lazily)."""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable

from neuro_orch.core.models import (
    AgentProfile,
    Fleet,
    NeuroOrchError,
    RunResult,
    RunStatus,
    TaskNode,
)
from neuro_orch.execution.runners.base import BaseAgentRunner

log = logging.getLogger(__name__)


_KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
MIN_MAX_TOKENS = 256
MAX_TOKENS_MARGIN = 2.0


def _default_prompt(task: TaskNode) -> str:
    skills = ", ".join(sorted(task.skills))
    return f"Task: {task.name}\nSkills: {skills}\nComplete it concisely."


class LiteLLMRunner(BaseAgentRunner):
    """Real calls through LiteLLM; ``duration_s`` is measured wall time."""

    def __init__(
        self,
        *,
        timeout_s: float = 120.0,
        prompt_builder: Callable[[TaskNode], str] | None = None,
    ) -> None:
        self.timeout_s = timeout_s
        self.prompt_builder = prompt_builder or _default_prompt

    @staticmethod
    def preflight(fleet: Fleet) -> None:
        """Fail before the first call: the engine would turn each auth error into retries."""
        missing = sorted(
            {v for a in fleet.agents if (v := _KEY_ENV.get(a.provider)) and not os.environ.get(v)}
        )
        if missing:
            raise NeuroOrchError(f"--runner litellm needs {', '.join(missing)} set")

    async def run(self, task: TaskNode, agent: AgentProfile, attempt: int, now: float) -> RunResult:
        import litellm.exceptions  # lazy: heavy import, only needed for real runs

        var = _KEY_ENV.get(agent.provider)
        if var and not os.environ.get(var):
            raise NeuroOrchError(f"set {var} to run agent {agent.id!r} (provider {agent.provider})")
        t0 = time.monotonic()
        try:
            resp = await litellm.acompletion(
                model=agent.model,
                messages=[{"role": "user", "content": self.prompt_builder(task)}],
                # Headroom over the estimate: thinking counts toward max_tokens on some models.
                max_tokens=max(MIN_MAX_TOKENS, math.ceil(task.est_out * MAX_TOKENS_MARGIN)),
                timeout=self.timeout_s,
            )
        except litellm.exceptions.RateLimitError:
            return self._fail(RunStatus.RATE_LIMITED, t0)
        except litellm.exceptions.ContextWindowExceededError:
            return self._fail(RunStatus.CONTEXT_OVERFLOW, t0)
        except Exception:
            log.exception("litellm call failed for task %s on %s", task.id, agent.id)
            return self._fail(RunStatus.FAILED, t0)
        usage = resp.usage
        return RunResult(
            tokens_in=int(usage.prompt_tokens),
            tokens_out=int(usage.completion_tokens),
            duration_s=time.monotonic() - t0,
            status=RunStatus.OK,
        )

    @staticmethod
    def _fail(status: RunStatus, t0: float) -> RunResult:
        return RunResult(tokens_in=0, tokens_out=0, duration_s=time.monotonic() - t0, status=status)
