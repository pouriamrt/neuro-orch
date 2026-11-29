"""Workflow sources: hand-written templates, a seeded random DAG generator, and an LLM planner."""

from __future__ import annotations

import hashlib
import logging
import math
import random
from collections.abc import Callable, Sequence

from pydantic import BaseModel, ValidationError

from neuro_orch.fleet import SKILLS
from neuro_orch.models import NeuroOrchError, TaskNode, Workflow, WorkflowValidationError

log = logging.getLogger(__name__)


def _t(
    id: str,
    skill: str,
    est_in: int,
    est_out: int,
    *deps: str,
    priority: int = 1,
    min_rel: float = 0.0,
) -> TaskNode:
    return TaskNode(
        id=id,
        name=id.replace("_", " "),
        skills=frozenset({skill}),
        est_in=est_in,
        est_out=est_out,
        deps=deps,
        priority=priority,
        min_reliability=min_rel,
    )


def research_report() -> Workflow:
    return Workflow(
        id="research_report",
        tasks=(
            _t("scope", "writing", 400, 300),
            _t("search_a", "research", 1500, 1200, "scope", priority=3),
            _t("search_b", "research", 1500, 1200, "scope", priority=3),
            _t("search_c", "research", 1500, 1200, "scope", priority=3),
            _t("summ_a", "summarize", 1500, 400, "search_a"),
            _t("summ_b", "summarize", 1500, 400, "search_b"),
            _t("summ_c", "summarize", 1500, 400, "search_c"),
            _t("stats", "math", 1000, 600, "search_a", "search_b", min_rel=0.9),
            _t("draft", "writing", 3000, 2000, "summ_a", "summ_b", "summ_c", "stats", priority=4),
            _t("check", "factcheck", 2500, 500, "draft", min_rel=0.85),
            _t("polish", "writing", 2500, 2000, "check", priority=2),
        ),
    )


def codebase_audit() -> Workflow:
    return Workflow(
        id="codebase_audit",
        tasks=(
            _t("inventory", "summarize", 2000, 600),
            _t("deps_review", "research", 1500, 900, "inventory"),
            _t("static_core", "code", 4000, 1500, "inventory", priority=3, min_rel=0.9),
            _t("static_api", "code", 4000, 1500, "inventory", priority=3, min_rel=0.9),
            _t("static_cli", "code", 3000, 1200, "inventory"),
            _t("complexity", "math", 1200, 700, "static_core", "static_api"),
            _t(
                "security", "code", 4500, 1800, "static_core", "static_api", priority=5, min_rel=0.9
            ),
            _t("findings", "summarize", 3500, 1200, "complexity", "security", "static_cli"),
            _t("verify", "factcheck", 2500, 600, "findings", "deps_review", min_rel=0.85),
            _t("report", "writing", 3000, 2500, "verify", priority=4),
        ),
    )


def data_pipeline() -> Workflow:
    return Workflow(
        id="data_pipeline",
        tasks=(
            _t("schema", "summarize", 1200, 500),
            _t("clean_a", "code", 2500, 1500, "schema"),
            _t("clean_b", "code", 2500, 1500, "schema"),
            _t("clean_c", "code", 2500, 1500, "schema"),
            _t("join", "code", 3500, 1800, "clean_a", "clean_b", "clean_c", priority=3),
            _t("stats", "math", 1800, 900, "join", min_rel=0.9),
            _t("model", "math", 2200, 1100, "join", priority=3),
            _t("explain", "writing", 2200, 1500, "stats", "model"),
            _t("validate", "factcheck", 2500, 500, "explain", min_rel=0.85),
            _t("summary", "summarize", 2500, 700, "validate"),
        ),
    )


TEMPLATES: dict[str, Callable[[], Workflow]] = {
    "research_report": research_report,
    "codebase_audit": codebase_audit,
    "data_pipeline": data_pipeline,
}


def template(name: str) -> Workflow:
    if name not in TEMPLATES:
        raise NeuroOrchError(f"unknown template {name!r}; valid: {', '.join(sorted(TEMPLATES))}")
    return TEMPLATES[name]()


def _loguniform(rng: random.Random, lo: int, hi: int) -> int:
    return round(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def random_workflow(seed: int, n_tasks: int | None = None) -> Workflow:
    """Layered DAG, fully determined by ``seed`` (blake2b-derived, never ``hash()``)."""
    digest = hashlib.blake2b(f"planner:{seed}".encode(), digest_size=8).digest()
    rng = random.Random(int.from_bytes(digest))
    n = rng.randint(15, 40) if n_tasks is None else n_tasks
    layers: list[list[str]] = []
    count = 0
    while count < n:
        width = min(rng.randint(2, 5), n - count)
        layers.append([f"t{count + i:02d}" for i in range(width)])
        count += width
    skills = [rng.choice(SKILLS) for _ in range(n)]
    if "research" not in skills:
        skills[rng.randrange(n)] = "research"
    tasks: list[TaskNode] = []
    earlier: list[str] = []
    k = 0
    for layer in layers:
        for tid in layer:
            deps = tuple(sorted(rng.sample(earlier, min(rng.randint(1, 3), len(earlier)))))
            tasks.append(
                TaskNode(
                    id=tid,
                    name=f"task {tid}",
                    skills=frozenset({skills[k]}),
                    est_in=_loguniform(rng, 200, 6000),
                    est_out=_loguniform(rng, 100, 3000),
                    deps=deps,
                    priority=rng.randint(1, 5),
                    min_reliability=round(rng.uniform(0.6, 0.9), 2),
                )
            )
            k += 1
        earlier.extend(layer)
    return Workflow(id=f"random-{seed}", tasks=tuple(tasks))


class PlanDraft(BaseModel):
    tasks: list[TaskNode]


def _validate(draft: PlanDraft, skills: Sequence[str]) -> Workflow:
    unknown = sorted({s for t in draft.tasks for s in t.skills} - set(skills))
    if unknown:
        raise WorkflowValidationError(f"unknown skills {unknown}; allowed: {sorted(skills)}")
    return Workflow(id="llm-plan", tasks=tuple(draft.tasks))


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
        resp = await litellm.acompletion(model=model, messages=messages, response_format=PlanDraft)
        content = resp.choices[0].message.content
        try:
            return _validate(PlanDraft.model_validate_json(content), skills)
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
