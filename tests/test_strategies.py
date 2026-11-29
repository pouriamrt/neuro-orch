"""Tests for the baseline strategies on hand-built engine states."""

from collections.abc import Iterable

from factories import mk_agent, mk_fleet, mk_task

from neuro_orch.models import AgentProfile, Event, EventType, TaskNode, TaskStatus, Workflow
from neuro_orch.state import EngineState, RunningTask
from neuro_orch.strategies.greedy import GreedyCheapest
from neuro_orch.strategies.router import LLMRouterMock


def _state(
    tasks: Iterable[TaskNode],
    agents: Iterable[AgentProfile],
    *,
    budget: float | None = None,
    tpm: int = 10**9,
    rpm: int = 10**6,
) -> EngineState:
    wf = Workflow(id="w", tasks=tuple(tasks), budget_usd=budget)
    return EngineState.initial(wf, mk_fleet(*agents, tpm=tpm, rpm=rpm))


def test_cheapest_picks_cheapest_eligible() -> None:
    st = _state(
        [mk_task("a")],
        [mk_agent("pricey", cin=0.01, cout=0.01), mk_agent("cheap", cin=0.0001, cout=0.0001)],
    )
    assert GreedyCheapest().choose(st) == [("a", "cheap")]


def test_cheapest_waits_when_full() -> None:
    st = _state([mk_task("a"), mk_task("b")], [mk_agent("only", conc=1)])
    assert GreedyCheapest().choose(st) == [("a", "only")]  # b waits: slot used within this call
    st.status["a"] = TaskStatus.RUNNING
    st.running["a"] = RunningTask("a", "only", 0.0, 1, 5.0)
    assert GreedyCheapest().choose(st) == []


def test_router_ignores_capacity() -> None:
    st = _state([mk_task("a"), mk_task("b"), mk_task("c")], [mk_agent("only", conc=1)])
    router = LLMRouterMock()
    router.start(st)
    assert router.choose(st) == [("a", "only"), ("b", "only"), ("c", "only")]


def test_router_picks_reliable_ignoring_context() -> None:
    st = _state(
        [mk_task("a", est_in=50_000)],
        [mk_agent("small", rel=0.99, ctx=100), mk_agent("big", rel=0.9)],
    )
    router = LLMRouterMock()
    router.start(st)
    assert router.choose(st) == [("a", "small")]


def test_router_maps_spawned() -> None:
    st = _state([mk_task("a")], [mk_agent("m")])
    router = LLMRouterMock()
    router.start(st)
    st.workflow = st.workflow.with_spawned("a", [mk_task("a.fc0")])
    st.status["a.fc0"] = TaskStatus.PENDING
    st.status["a"] = TaskStatus.DONE
    assert router.on_event(Event(t=1.0, type=EventType.SPAWN, task="a"), st) == []
    assert router.choose(st) == [("a.fc0", "m")]
