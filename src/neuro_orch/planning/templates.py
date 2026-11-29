"""Hand-written workflow templates for demos.

Each template carries a default goal (``--goal`` replaces it) and task names written as
instructions, because a real model only sees the goal, its task name and its parents' outputs.
"""

from __future__ import annotations

from collections.abc import Callable

from neuro_orch.core.models import NeuroOrchError, TaskNode, Workflow


def _t(
    id: str,
    name: str,
    skill: str,
    est_in: int,
    est_out: int,
    *deps: str,
    priority: int = 1,
    min_rel: float = 0.0,
) -> TaskNode:
    return TaskNode(
        id=id,
        name=name,
        skills=frozenset({skill}),
        est_in=est_in,
        est_out=est_out,
        deps=deps,
        priority=priority,
        min_reliability=min_rel,
    )


def research_report() -> Workflow:
    angles = {
        "a": "the technology: how it works and where it stands today",
        "b": "the market: main players, adoption and costs",
        "c": "the risks: open problems, safety and regulation",
    }
    research = tuple(
        _t(f"search_{k}", f"Research {v}", "research", 1500, 1200, "scope", priority=3)
        for k, v in angles.items()
    )
    summaries = tuple(
        _t(f"summ_{k}", f"Summarize the research on {v.split(':')[0]} into key points",
           "summarize", 1500, 400, f"search_{k}")
        for k, v in angles.items()
    )  # fmt: skip
    return Workflow(
        id="research_report",
        goal="Write a short research report on solid-state batteries for electric vehicles.",
        tasks=(
            _t("scope", "Define the report's scope, audience and section outline", "writing",
               400, 300),
            *research,
            *summaries,
            _t("stats", "Extract and sanity-check the key numbers from the technology and market "
               "research", "math", 1000, 600, "search_a", "search_b", min_rel=0.9),
            _t("draft", "Write the full report draft from the summaries and the numbers", "writing",
               3000, 2000, "scope", "summ_a", "summ_b", "summ_c", "stats", priority=4),
            _t("check", "Fact-check the draft against the summaries and numbers and list every "
               "correction", "factcheck", 4500, 500, "draft", "summ_a", "summ_b", "summ_c", "stats",
               min_rel=0.85),
            _t("polish", "Apply the fact-check corrections and polish the final report", "writing",
               4500, 2000, "draft", "check", priority=2),
        ),
    )  # fmt: skip


def codebase_audit() -> Workflow:
    return Workflow(
        id="codebase_audit",
        goal="Audit a mid-sized Python web service for code quality and security risks.",
        tasks=(
            _t("inventory", "List the modules, entry points and third-party dependencies",
               "summarize", 2000, 600),
            _t("deps_review", "Review the dependencies for known risks and outdated versions",
               "research", 1500, 900, "inventory"),
            _t("static_core", "Review the core business logic for bugs and design problems",
               "code", 4000, 1500, "inventory", priority=3, min_rel=0.9),
            _t("static_api", "Review the HTTP API layer for bugs and input validation gaps",
               "code", 4000, 1500, "inventory", priority=3, min_rel=0.9),
            _t("static_cli", "Review the command-line tools for bugs and error handling",
               "code", 3000, 1200, "inventory"),
            _t("complexity", "Estimate complexity and test-coverage hot spots in core and API",
               "math", 1200, 700, "static_core", "static_api"),
            _t("security", "Identify security vulnerabilities in the core logic and the API",
               "code", 4500, 1800, "static_core", "static_api", priority=5, min_rel=0.9),
            _t("findings", "Merge all review results into a ranked list of findings",
               "summarize", 3500, 1200, "complexity", "security", "static_cli"),
            _t("verify", "Check each finding for evidence and remove false positives",
               "factcheck", 2500, 600, "findings", "deps_review", min_rel=0.85),
            _t("report", "Write the final audit report with prioritized recommendations",
               "writing", 3000, 2500, "findings", "verify", priority=4),
        ),
    )  # fmt: skip


def data_pipeline() -> Workflow:
    return Workflow(
        id="data_pipeline",
        goal="Design a pipeline that cleans and joins three sales datasets and reports trends.",
        tasks=(
            _t("schema", "Describe the expected schema of the three sales datasets",
               "summarize", 1200, 500),
            *(
                _t(f"clean_{k}", f"Write the cleaning step for sales dataset {k.upper()}",
                   "code", 2500, 1500, "schema")
                for k in ("a", "b", "c")
            ),
            _t("join", "Write the step that joins the three cleaned datasets", "code",
               3500, 1800, "clean_a", "clean_b", "clean_c", priority=3),
            _t("stats", "Compute the summary statistics of the joined data", "math",
               1800, 900, "join", min_rel=0.9),
            _t("model", "Fit a simple trend model to the joined sales data", "math",
               2200, 1100, "join", priority=3),
            _t("explain", "Explain the statistics and the trend model in plain language",
               "writing", 2200, 1500, "stats", "model"),
            _t("validate", "Check the explanation against the statistics and the model output",
               "factcheck", 2500, 500, "explain", "stats", "model", min_rel=0.85),
            _t("summary", "Write the final summary with the validated conclusions",
               "summarize", 2500, 700, "explain", "validate"),
        ),
    )  # fmt: skip


TEMPLATES: dict[str, Callable[[], Workflow]] = {
    "research_report": research_report,
    "codebase_audit": codebase_audit,
    "data_pipeline": data_pipeline,
}


def template(name: str) -> Workflow:
    if name not in TEMPLATES:
        raise NeuroOrchError(f"unknown template {name!r}; valid: {', '.join(sorted(TEMPLATES))}")
    return TEMPLATES[name]()
