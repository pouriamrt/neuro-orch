"""Real LLM execution through LiteLLM (imported lazily)."""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable, Mapping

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
WORDS_PER_TOKEN = 0.75  # rough English average
MAX_CONTEXT_CHARS = 16_000  # upstream text budget per prompt, split across parents
# Workflow steps need answers, not long hidden reasoning. Measured on claude-haiku-5-5: default
# thinking used ~45% of the output budget, and on long prompts even effort="low" spent the whole
# max_tokens on reasoning and returned nothing. So thinking is turned off where the model allows.
REASONING_EFFORT = "low"
THINKING_HEADROOM = 1024  # extra max_tokens where thinking cannot be turned off


# Claude 5.x models whose thinking cannot be turned off: low effort plus token headroom.
_ALWAYS_THINKING = ("claude-opus-5-5", "claude-fable-5")


def needs_thinking_headroom(model: str) -> bool:
    return any(m in model for m in _ALWAYS_THINKING)


def thinking_params(model: str) -> dict[str, object]:
    """Least-thinking setting each model accepts, matched on exact Claude 5.x model ids."""
    if "claude-haiku-5-5" in model:
        return {"thinking": {"type": "disabled"}}
    if "claude-sonnet-5-5" in model:
        return {"thinking": {"type": "between_tools"}}  # "disabled" is rejected on Sonnet 5.5
    if needs_thinking_headroom(model):
        return {"reasoning_effort": REASONING_EFFORT}
    if "claude" in model:
        return {}  # older Claude: thinking is off unless requested; effort would turn it on
    return {"reasoning_effort": REASONING_EFFORT}  # reasoning models obey it; others drop it


MIN_MAX_TOKENS = 256
MAX_TOKENS_MARGIN = 3.0  # live runs wrote 1.5-2x their token estimate; never cut a step short


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + " [truncated]"


def _default_prompt(task: TaskNode, context: Mapping[str, str], goal: str | None = None) -> str:
    """One workflow step: what to do, the upstream results to build on, and a length budget."""
    skills = ", ".join(sorted(task.skills))
    words = round(task.est_out * WORDS_PER_TOKEN)  # the planner's token budget, in words
    parts = [
        "You are one step in a multi-step workflow.",
        *([f"Overall goal: {goal}"] if goal else []),
        f"Your task: {task.name}",
        f"Skills needed: {skills}",
    ]
    if context:
        per_parent = MAX_CONTEXT_CHARS // len(context)  # a true cap, however many parents
        parts.append("Results from the steps this one depends on:")
        parts += [f"### {dep}\n{_clip(text, per_parent)}" for dep, text in sorted(context.items())]
    parts.append(f"Respond with the result of your task only. Keep it under {words} words.")
    return "\n\n".join(parts)


class LiteLLMRunner(BaseAgentRunner):
    """Real calls through LiteLLM; ``duration_s`` is measured wall time."""

    def __init__(
        self,
        *,
        timeout_s: float = 120.0,
        prompt_builder: Callable[[TaskNode, Mapping[str, str]], str] | None = None,
        goal: str | None = None,
    ) -> None:
        """``goal`` is only used by the default prompt; a custom ``prompt_builder`` gets none."""
        self.timeout_s = timeout_s
        self.prompt_builder = prompt_builder or (lambda t, c: _default_prompt(t, c, goal))

    @staticmethod
    def preflight(fleet: Fleet) -> None:
        """Fail before the first call: the engine would turn each auth error into retries."""
        missing = sorted(
            {v for a in fleet.agents if (v := _KEY_ENV.get(a.provider)) and not os.environ.get(v)}
        )
        if missing:
            raise NeuroOrchError(f"--runner litellm needs {', '.join(missing)} set")

    async def run(
        self,
        task: TaskNode,
        agent: AgentProfile,
        attempt: int,
        now: float,
        *,
        context: Mapping[str, str] | None = None,
    ) -> RunResult:
        import litellm.exceptions  # lazy: heavy import, only needed for real runs

        var = _KEY_ENV.get(agent.provider)
        if var and not os.environ.get(var):
            raise NeuroOrchError(f"set {var} to run agent {agent.id!r} (provider {agent.provider})")
        t0 = time.monotonic()
        try:
            resp = await litellm.acompletion(
                model=agent.model,
                messages=[{"role": "user", "content": self.prompt_builder(task, context or {})}],
                # Headroom over the estimate: thinking counts toward max_tokens on some models.
                max_tokens=max(MIN_MAX_TOKENS, math.ceil(task.est_out * MAX_TOKENS_MARGIN))
                + (THINKING_HEADROOM if needs_thinking_headroom(agent.model) else 0),
                timeout=self.timeout_s,
                drop_params=True,  # models without these settings simply ignore them
                **thinking_params(agent.model),
            )
        except litellm.exceptions.RateLimitError:
            return self._fail(RunStatus.RATE_LIMITED, t0)
        except litellm.exceptions.ContextWindowExceededError:
            return self._fail(RunStatus.CONTEXT_OVERFLOW, t0)
        except Exception:
            log.exception("litellm call failed for task %s on %s", task.id, agent.id)
            return self._fail(RunStatus.FAILED, t0)
        usage = resp.usage
        details = getattr(usage, "completion_tokens_details", None)
        reasoning = int(getattr(details, "reasoning_tokens", 0) or 0)
        choices = getattr(resp, "choices", None) or ()
        first = choices[0] if choices else None
        text = first.message.content if first is not None else None
        truncated = first is not None and getattr(first, "finish_reason", None) == "length"
        return RunResult(
            tokens_in=int(usage.prompt_tokens),
            tokens_out=int(usage.completion_tokens),
            duration_s=time.monotonic() - t0,
            status=RunStatus.OK,
            output=text,
            truncated=truncated,
            reasoning_tokens=reasoning,
        )

    @staticmethod
    def _fail(status: RunStatus, t0: float) -> RunResult:
        return RunResult(tokens_in=0, tokens_out=0, duration_s=time.monotonic() - t0, status=status)
