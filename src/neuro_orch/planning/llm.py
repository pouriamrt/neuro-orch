"""LLM goal decomposition into a validated workflow (LiteLLM)."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from pydantic import BaseModel, ValidationError

from neuro_orch.core.models import TaskNode, Workflow, WorkflowValidationError
from neuro_orch.presets.fleets import SKILLS

log = logging.getLogger(__name__)


class PlanDraft(BaseModel):
    tasks: list[TaskNode]


MAX_TASKS = 60
LLM_TIMEOUT_S = 120.0


def _validate(draft: PlanDraft, skills: Sequence[str], goal: str) -> Workflow:
    if not 1 <= len(draft.tasks) <= MAX_TASKS:
        raise WorkflowValidationError(
            f"plan must have 1..{MAX_TASKS} tasks, got {len(draft.tasks)}"
        )
    unknown = sorted({s for t in draft.tasks for s in t.skills} - set(skills))
    if unknown:
        raise WorkflowValidationError(f"unknown skills {unknown}; allowed: {sorted(skills)}")
    return Workflow(id="llm-plan", tasks=tuple(draft.tasks), goal=goal)


async def llm_plan(
    goal: str, *, model: str = "claude-sonnet-5-5", skills: Sequence[str] = SKILLS
) -> Workflow:
    import litellm  # lazy: only needed when planning with a real model

    prompt = (
        f"Decompose this goal into a DAG of tasks: {goal}\n"
        f"Each task needs id, name, skills (subset of {list(skills)}), est_in, est_out "
        "(token estimates), deps (ids of earlier tasks), priority 1-5, min_reliability 0-1."
    )
    messages = [{"role": "user", "content": prompt}]
    error: Exception | None = None
    for _ in range(2):
        resp = await litellm.acompletion(
            model=model, messages=messages, response_format=PlanDraft, timeout=LLM_TIMEOUT_S
        )
        content = resp.choices[0].message.content or ""
        try:
            return _validate(PlanDraft.model_validate_json(content), skills, goal)
        except (ValidationError, WorkflowValidationError) as exc:
            error = exc
            log.warning("llm plan rejected: %s", exc)
            messages = [
                *messages,
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": f"That plan was invalid: {exc}. Fix it and reply again.",
                },
            ]
    raise WorkflowValidationError(f"LLM plan invalid after retry: {error}")
