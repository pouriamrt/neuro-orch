"""Template, random and LLM planners."""

import pytest

from neuro_orch.fleet import benchmark_fleet, default_fleet
from neuro_orch.models import NeuroOrchError
from neuro_orch.planner import TEMPLATES, random_workflow, template
from neuro_orch.scheduler import ScheduleRequest, eligible_agents, solve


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
