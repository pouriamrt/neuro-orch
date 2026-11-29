"""Hand-written workflow templates for demos."""

from __future__ import annotations

from collections.abc import Callable

from neuro_orch.core.models import NeuroOrchError, TaskNode, Workflow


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
