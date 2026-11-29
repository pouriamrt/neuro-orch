"""Template, random and LLM planners."""

import json
from types import SimpleNamespace

import litellm
import pytest

from neuro_orch.core.models import NeuroOrchError, WorkflowValidationError
from neuro_orch.planning import TEMPLATES, llm_plan, random_workflow, template
from neuro_orch.presets.fleets import benchmark_fleet, default_fleet
from neuro_orch.scheduling import ScheduleRequest, eligible_agents, solve


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_templates_valid_and_schedulable(name: str) -> None:
    wf = template(name)
    assert 8 <= len(wf.tasks) <= 15
    plan = solve(ScheduleRequest(tasks=wf.tasks, fleet=default_fleet()))
    assert plan.status in {"OPTIMAL", "FEASIBLE"}
    assert set(plan.assignments) == {t.id for t in wf.tasks}


def test_unknown_template_lists_names() -> None:
    with pytest.raises(NeuroOrchError, match="research_report"):
        template("nope")


def test_random_workflow_seeded() -> None:
    assert random_workflow(3) == random_workflow(3)
    assert random_workflow(3) != random_workflow(4)


def test_random_sizes_in_range() -> None:
    for seed in range(50):
        assert 15 <= len(random_workflow(seed).tasks) <= 40


def test_random_always_has_research() -> None:
    for seed in range(50):
        assert any("research" in t.skills for t in random_workflow(seed).tasks)


def test_random_schedulable_on_benchmark_fleet() -> None:
    fleet = benchmark_fleet()
    for seed in range(20):
        for task in random_workflow(seed).tasks:
            assert eligible_agents(task, fleet), (seed, task.id)


def _draft(*tasks: dict[str, object]) -> str:
    return json.dumps({"tasks": list(tasks)})


def _t(id: str, skill: str, *deps: str) -> dict[str, object]:
    return {"id": id, "name": id, "skills": [skill], "est_in": 100, "est_out": 100, "deps": deps}


def _patch(monkeypatch: pytest.MonkeyPatch, replies: list[str]) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    async def fake(**kw: object) -> SimpleNamespace:
        calls.append(kw)
        content = replies.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    monkeypatch.setattr(litellm, "acompletion", fake)
    return calls


async def test_llm_plan_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, [_draft(_t("a", "research"), _t("b", "writing", "a"))])
    wf = await llm_plan("write a report")
    assert [t.id for t in wf.tasks] == ["a", "b"]


async def test_llm_plan_retries_once_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch(monkeypatch, [_draft(_t("a", "research", "a")), _draft(_t("a", "research"))])
    wf = await llm_plan("g")
    assert len(wf.tasks) == 1
    assert "invalid" in str(calls[1]["messages"])


async def test_llm_plan_unknown_skill_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    bad = _draft(_t("a", "vision"))
    _patch(monkeypatch, [bad, bad])
    with pytest.raises(WorkflowValidationError, match="vision"):
        await llm_plan("g")


async def test_llm_plan_rejects_empty_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, ['{"tasks": []}', '{"tasks": []}'])
    with pytest.raises(WorkflowValidationError, match=r"1..60"):
        await llm_plan("nothing")


def test_random_workflow_rejects_nonpositive_size() -> None:
    with pytest.raises(ValueError, match=">= 1"):
        random_workflow(0, n_tasks=0)


def test_templates_have_goal_and_descriptive_names() -> None:
    for name in TEMPLATES:
        wf = template(name)
        assert wf.goal
        assert all(len(t.name.split()) >= 4 for t in wf.tasks), name


def test_research_report_polish_sees_draft_and_check() -> None:
    wf = template("research_report")
    assert {"draft", "check"} <= set(wf.task("polish").deps)
    assert {"draft", "summ_a", "summ_b", "summ_c", "stats"} <= set(wf.task("check").deps)
