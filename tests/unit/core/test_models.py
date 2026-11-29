import pytest
from factories import mk_agent, mk_fleet, mk_task
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from neuro_orch.core.models import (
    Event,
    EventType,
    Fleet,
    Provider,
    Workflow,
    WorkflowValidationError,
)


def test_workflow_rejects_cycle() -> None:
    with pytest.raises(WorkflowValidationError, match="cycle"):
        Workflow(id="w", tasks=(mk_task("a", deps=("b",)), mk_task("b", deps=("a",))))


def test_workflow_rejects_unknown_dep() -> None:
    with pytest.raises(WorkflowValidationError, match="unknown"):
        Workflow(id="w", tasks=(mk_task("a", deps=("ghost",)),))


def test_workflow_rejects_duplicate_ids() -> None:
    with pytest.raises(WorkflowValidationError, match="duplicate"):
        Workflow(id="w", tasks=(mk_task("a"), mk_task("a")))


def test_topo_order_breaks_ties_by_id() -> None:
    wf = Workflow(id="w", tasks=(mk_task("c"), mk_task("b"), mk_task("a", deps=("c",))))
    assert wf.topo_order() == ("b", "c", "a")


def test_with_spawned_rewires_children() -> None:
    wf = Workflow(id="w", tasks=(mk_task("r"), mk_task("c", deps=("r",))))
    new = wf.with_spawned("r", (mk_task("r.fc0"), mk_task("r.fc1")))
    assert set(new.task("c").deps) == {"r", "r.fc0", "r.fc1"}
    assert new.task("r.fc0").deps == ("r",)
    assert new.task("r.fc1").deps == ("r",)
    assert wf.task("c").deps == ("r",)  # original untouched


def test_rel_for_is_min_over_skills() -> None:
    agent = mk_agent("A", skills=("a", "b"), rel={"a": 0.9, "b": 0.7})
    assert agent.rel_for(mk_task("t", skills=("a", "b"))) == 0.7
    assert agent.rel_for(mk_task("t", skills=("a", "z"))) == 0.0


def test_est_duration_ceil() -> None:
    assert mk_agent("A", lat=1.0, tps=30.0).est_duration_s(mk_task("t", est_out=100)) == 5


def test_est_cost_micro() -> None:
    agent = mk_agent("A", cin=0.001, cout=0.002)
    assert agent.est_cost_micro(mk_task("t", est_in=1000, est_out=500)) == 2000


def test_event_json_roundtrip_sorted_keys() -> None:
    ev = Event(t=1.5, type=EventType.FINISH, task="a", agent="A", data={"z": 1, "a": 2})
    line = ev.to_json()
    assert Event.from_json(line) == ev
    assert line.index('"agent"') < line.index('"t"')


def test_fleet_rejects_unknown_provider() -> None:
    with pytest.raises(ValidationError, match="unknown provider"):
        Fleet(
            agents=(mk_agent("A", provider="nope"),),
            providers={"p": Provider(id="p", tpm=1, rpm=1)},
        )


def test_fleet_rejects_duplicate_agents() -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        mk_fleet(mk_agent("A"), mk_agent("A"))


def test_task_requires_skills() -> None:
    with pytest.raises(ValidationError):
        mk_task("t", skills=())


@given(
    t=st.floats(min_value=0, max_value=1e6, allow_nan=False),
    kind=st.sampled_from(list(EventType)),
    tokens=st.integers(min_value=0, max_value=10**7),
    task=st.none() | st.text(min_size=1, max_size=12),
)
def test_event_roundtrip_property(t: float, kind: EventType, tokens: int, task: str | None) -> None:
    ev = Event(t=t, type=kind, task=task, tokens_in=tokens)
    assert Event.from_json(ev.to_json()) == ev


def test_with_spawned_keeps_goal() -> None:
    wf = Workflow(id="w", tasks=(mk_task("r"),), goal="report on X")
    assert wf.with_spawned("r", (mk_task("r.fc0"),)).goal == "report on X"
