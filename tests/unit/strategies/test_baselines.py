"""Tests for the baseline strategies on hand-built engine states."""

from collections.abc import Iterable

from factories import mk_agent, mk_fleet, mk_task

from neuro_orch.core.models import AgentProfile, Event, EventType, TaskNode, TaskStatus, Workflow
from neuro_orch.core.state import EngineState, RunningTask
from neuro_orch.strategies.greedy import GreedyCheapest
from neuro_orch.strategies.heft import GreedyHEFT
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


def test_heft_prefers_critical_path_task() -> None:
    # "short" and "long" are both ready with one slot; "long" has a heavy child so it ranks higher.
    st = _state(
        [mk_task("short"), mk_task("long"), mk_task("kid", deps=["long"], est_out=5000)],
        [mk_agent("m", conc=1)],
    )
    heft = GreedyHEFT()
    heft.start(st)
    assert heft.choose(st) == [("long", "m")]


def test_heft_respects_shadow_window() -> None:
    st = _state([mk_task("a", est_in=30, est_out=30)], [mk_agent("m")], tpm=100)
    st.shadow["p"].record(0.0, 60)  # 60 + 60 > 100 until the entry expires
    heft = GreedyHEFT()
    heft.start(st)
    assert heft.choose(st) == []
    st.now = 61.0
    assert heft.choose(st) == [("a", "m")]


def test_heft_respects_budget_reserve() -> None:
    agents = [
        mk_agent("pricey", cin=0.1, cout=0.1, tps=500),  # 0.02 USD per task
        mk_agent("cheap", cin=0.001, cout=0.001),  # 0.0002 USD per task
    ]
    st = _state([mk_task("a"), mk_task("b")], agents, budget=0.1)
    heft = GreedyHEFT()
    heft.start(st)
    assert dict(heft.choose(st))["a"] == "pricey"  # 20000 fits within 100000 - 200
    st.budget_micro = 20_100  # pricey (20000) > 20100 - 200 reserved for b
    assert dict(heft.choose(st)) == {"a": "cheap", "b": "cheap"}


def test_heft_picks_earliest_finish() -> None:
    st = _state(
        [mk_task("a", est_out=1000)],
        [mk_agent("slow", tps=10.0), mk_agent("fast", tps=1000.0)],
    )
    heft = GreedyHEFT()
    heft.start(st)
    assert heft.choose(st) == [("a", "fast")]


def test_heft_does_not_stall_when_budget_reserve_unmeetable() -> None:
    # Regression: with nothing in flight, an unmeetable reserve made HEFT wait forever.
    st = _state([mk_task("a"), mk_task("b")], [mk_agent("m", cin=0.01, cout=0.01)], budget=0.001)
    heft = GreedyHEFT()
    heft.start(st)
    assert heft.choose(st) == [("a", "m")]


def test_heft_waits_on_budget_while_work_in_flight() -> None:
    st = _state(
        [mk_task("a"), mk_task("b"), mk_task("c")],
        [mk_agent("m", cin=0.01, cout=0.01)],
        budget=0.001,
    )
    st.status["c"] = TaskStatus.RUNNING
    st.running["c"] = RunningTask("c", "m", 0.0, 0, 5.0)
    heft = GreedyHEFT()
    heft.start(st)
    assert heft.choose(st) == []


def test_heft_reserves_running_work_like_rolling() -> None:
    # Regression: HEFT ignored the cost of tasks already running; rolling reserves it.
    agents = [
        mk_agent("pricey", cin=0.1, cout=0.1, tps=500),
        mk_agent("cheap", cin=0.001, cout=0.001),
    ]
    st = _state([mk_task("a"), mk_task("r")], agents, budget=0.03)  # 30_000 micro
    st.status["r"] = TaskStatus.RUNNING
    st.running["r"] = RunningTask("r", "pricey", 0.0, 0, 5.0)  # 20_000 micro still to be billed
    heft = GreedyHEFT()
    heft.start(st)
    assert (
        dict(heft.choose(st))["a"] == "cheap"
    )  # 30_000 - 20_000 left: pricey (20_000) no longer fits
