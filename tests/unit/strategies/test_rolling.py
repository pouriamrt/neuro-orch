"""ortools-rolling: follows the CP-SAT plan and re-solves on deviation, failure and spawning."""

import asyncio

import pytest
from factories import mk_agent, mk_fleet, mk_task
from fakes import ScriptedRunner

from neuro_orch.core.models import (
    AgentProfile,
    Event,
    EventType,
    Fleet,
    RunResult,
    RunStatus,
    TaskNode,
    Workflow,
)
from neuro_orch.core.state import VirtualClock
from neuro_orch.execution.engine import run_workflow
from neuro_orch.execution.runners import BaseAgentRunner
from neuro_orch.strategies.rolling import OrtoolsRolling


def _run(wf: Workflow, fleet: Fleet, runner: BaseAgentRunner | None = None) -> list[Event]:
    return asyncio.run(
        run_workflow(
            wf, fleet, OrtoolsRolling(), runner or ScriptedRunner(), VirtualClock(), seed=0
        )
    )


def _of(events: list[Event], kind: EventType) -> list[Event]:
    return [e for e in events if e.type is kind]


def _fleet() -> Fleet:
    return mk_fleet(mk_agent("A", conc=2), mk_agent("B", conc=2, tps=20.0, cin=0.0001))


def test_rolling_follows_plan() -> None:
    wf = Workflow(id="w", tasks=tuple(mk_task(f"t{i}") for i in range(4)))
    events = _run(wf, _fleet())
    snapshot = _of(events, EventType.RESOLVE)[0].data["snapshot"]
    for ev in _of(events, EventType.START):
        assert ev.agent == snapshot[ev.task][0]
    assert len(_of(events, EventType.FINISH)) == 4


def test_rolling_no_resolve_within_threshold() -> None:
    wf = Workflow(id="w", tasks=(mk_task("a"), mk_task("b", deps=("a",))))
    assert len(_of(_run(wf, _fleet()), EventType.RESOLVE)) == 1


def test_rolling_resolves_on_deviation() -> None:
    def slow_a(t: TaskNode, a: AgentProfile, attempt: int, n: int) -> RunResult | None:
        if t.id != "a":
            return None
        dur = 3.0 * a.est_duration_s(t)
        return RunResult(tokens_in=100, tokens_out=100, duration_s=dur, status=RunStatus.OK)

    wf = Workflow(id="w", tasks=(mk_task("a"), mk_task("b", deps=("a",))))
    events = _run(wf, _fleet(), ScriptedRunner(slow_a))
    resolves = _of(events, EventType.RESOLVE)
    assert len(resolves) == 2
    assert resolves[1].data["reason"] == "deviation"


def test_rolling_resolves_on_spawn_and_schedules_children() -> None:
    def spawn(t: TaskNode, a: AgentProfile, attempt: int, n: int) -> RunResult | None:
        if t.id != "r":
            return None
        kids = tuple(mk_task(f"r.fc{k}") for k in range(2))
        dur = float(a.est_duration_s(t))
        return RunResult(
            tokens_in=100, tokens_out=100, duration_s=dur, status=RunStatus.OK, spawned=kids
        )

    wf = Workflow(id="w", tasks=(mk_task("r"), mk_task("c", deps=("r",))))
    events = _run(wf, _fleet(), ScriptedRunner(spawn))
    assert any(e.data.get("reason") == "spawn" for e in _of(events, EventType.RESOLVE))
    ends = {e.task: e.t for e in _of(events, EventType.FINISH)}
    starts = {e.task: e.t for e in _of(events, EventType.START)}
    assert starts["c"] >= max(ends["r.fc0"], ends["r.fc1"])


def test_rolling_relaxes_when_budget_spent() -> None:
    def fail_a_once(t: TaskNode, a: AgentProfile, attempt: int, n: int) -> RunResult | None:
        if t.id == "a" and attempt == 0:
            return RunResult(tokens_in=100, tokens_out=100, duration_s=2.0, status=RunStatus.FAILED)
        return None

    cheap = mk_fleet(mk_agent("C", cin=0.001, cout=0.002))  # 300 micro per task
    wf = Workflow(id="w", tasks=(mk_task("a"), mk_task("b")), budget_usd=0.0007)
    events = _run(wf, cheap, ScriptedRunner(fail_a_once))
    relax = _of(events, EventType.RELAXATION)
    assert relax and relax[0].data["conflicts"] == ["budget"]
    assert {e.task for e in _of(events, EventType.FINISH)} == {"a", "b"}


def test_rolling_gated_by_shadow_window() -> None:
    fleet = mk_fleet(mk_agent("A"), mk_agent("B"), tpm=1000)
    wf = Workflow(
        id="w", tasks=(mk_task("a", est_in=300, est_out=300), mk_task("b", est_in=300, est_out=300))
    )
    starts = sorted(e.t for e in _of(_run(wf, fleet), EventType.START))
    assert starts[1] - starts[0] >= 60


def test_rolling_deterministic() -> None:
    wf = Workflow(
        id="w", tasks=tuple(mk_task(f"t{i}", deps=(f"t{i - 1}",) if i else ()) for i in range(5))
    )
    a = [e.model_dump(exclude={"solve_ms"}) for e in _run(wf, _fleet())]
    b = [e.model_dump(exclude={"solve_ms"}) for e in _run(wf, _fleet())]
    assert a == b


def test_backoff_task_is_replanned_not_pinned() -> None:
    # Regression: pinning a task that sleeps out a 429 to its agent, while its freed slot was
    # reused, made the re-solve exceed max_concurrent and come back INFEASIBLE.
    # t=0 a->A, c->B · t=0.5 a 429s, b takes A's freed slot · t=1 c fails -> re-solve during backoff
    def script(t: TaskNode, a: AgentProfile, attempt: int, n: int) -> RunResult | None:
        if t.id == "a" and n == 0:
            return RunResult(
                tokens_in=0, tokens_out=0, duration_s=0.5, status=RunStatus.RATE_LIMITED
            )
        if t.id == "c" and attempt == 0:
            return RunResult(tokens_in=1, tokens_out=1, duration_s=1.0, status=RunStatus.FAILED)
        if t.id == "b":
            return RunResult(tokens_in=1, tokens_out=1, duration_s=30.0, status=RunStatus.OK)
        return None

    fleet = mk_fleet(mk_agent("A", conc=1), mk_agent("B", skills=("y",)))
    wf = Workflow(id="w", tasks=(mk_task("a"), mk_task("b"), mk_task("c", skills=("y",))))
    events = _run(wf, fleet, ScriptedRunner(script))
    assert not [e for e in _of(events, EventType.RESOLVE) if e.data.get("status") == "FAILED"]
    assert {e.task for e in _of(events, EventType.FINISH)} == {"a", "b", "c"}


def test_static_solves_once_and_greedily_dispatches_spawned_tasks() -> None:
    from neuro_orch.strategies import OrtoolsStatic

    def spawn_and_drift(t: TaskNode, a: AgentProfile, attempt: int, n: int) -> RunResult | None:
        dur = 3.0 * a.est_duration_s(t)  # big deviation: rolling would re-solve, static must not
        kids = tuple(mk_task(f"r.fc{k}") for k in range(2)) if t.id == "r" else ()
        return RunResult(
            tokens_in=1, tokens_out=1, duration_s=dur, status=RunStatus.OK, spawned=kids
        )

    wf = Workflow(id="w", tasks=(mk_task("r"), mk_task("c", deps=("r",))))
    events = asyncio.run(
        run_workflow(
            wf, _fleet(), OrtoolsStatic(), ScriptedRunner(spawn_and_drift), VirtualClock(), seed=0
        )
    )
    assert len(_of(events, EventType.RESOLVE)) == 1
    assert {e.task for e in _of(events, EventType.FINISH)} == {"r", "c", "r.fc0", "r.fc1"}


def test_unplanned_tasks_still_dispatch_after_failed_resolve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: after a failed re-solve, spawned tasks missing from the old plan never ran.
    import neuro_orch.strategies.rolling as rolling_mod
    from neuro_orch.core.models import SchedulerError

    real_solve = rolling_mod.solve
    calls = {"n": 0}

    def flaky_solve(*args: object, **kwargs: object) -> object:
        calls["n"] += 1
        if calls["n"] > 1:
            raise SchedulerError("forced")
        return real_solve(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(rolling_mod, "solve", flaky_solve)

    def spawn(t: TaskNode, a: AgentProfile, attempt: int, n: int) -> RunResult | None:
        kids = tuple(mk_task(f"r.fc{k}") for k in range(2)) if t.id == "r" else ()
        return RunResult(
            tokens_in=1, tokens_out=1, duration_s=2.0, status=RunStatus.OK, spawned=kids
        )

    wf = Workflow(id="w", tasks=(mk_task("r"), mk_task("c", deps=("r",))))
    events = _run(wf, _fleet(), ScriptedRunner(spawn))
    assert {e.task for e in _of(events, EventType.FINISH)} == {"r", "r.fc0", "r.fc1", "c"}
