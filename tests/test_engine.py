"""Discrete-event engine: ordering, virtual time, retries, 429 backoff, spawning, determinism."""

import asyncio
import time
from collections.abc import Callable

import pytest
from factories import mk_agent, mk_fleet, mk_task

from neuro_orch.engine import run_workflow
from neuro_orch.models import (
    AgentProfile,
    Event,
    EventType,
    Fleet,
    NeuroOrchError,
    RunResult,
    RunStatus,
    TaskNode,
    Workflow,
)
from neuro_orch.runners import BaseAgentRunner
from neuro_orch.state import EngineState, RealClock, VirtualClock
from neuro_orch.strategies import Dispatch

Script = Callable[[TaskNode, AgentProfile, int, int], RunResult | None]


class FirstFit:
    """Test strategy: each ready task goes to the first agent (by id) with a free slot."""

    name = "first-fit"

    def start(self, state: EngineState) -> list[Event]:
        return []

    def choose(self, state: EngineState) -> list[Dispatch]:
        out, used = [], {a.id: 0 for a in state.fleet.agents}
        for t in state.ready():
            for a in sorted(state.fleet.agents, key=lambda a: a.id):
                if t.skills <= a.skills and state.free_slots(a.id) - used[a.id] > 0:
                    out.append((t.id, a.id))
                    used[a.id] += 1
                    break
        return out

    def on_event(self, event: Event, state: EngineState) -> list[Event]:
        return []


class Idle(FirstFit):
    name = "idle"

    def choose(self, state: EngineState) -> list[Dispatch]:
        return []


class ScriptedRunner(BaseAgentRunner):
    """OK with estimated duration unless ``script`` returns a result. Records every call."""

    def __init__(self, script: Script | None = None, sleep_s: float = 0.0) -> None:
        self.script = script
        self.sleep_s = sleep_s
        self.calls: list[tuple[str, int, float]] = []
        self._n: dict[str, int] = {}

    async def run(self, task: TaskNode, agent: AgentProfile, attempt: int, now: float) -> RunResult:
        self.calls.append((task.id, attempt, now))
        n = self._n[task.id] = self._n.get(task.id, -1) + 1
        if self.sleep_s:
            await asyncio.sleep(self.sleep_s)
        res = self.script(task, agent, attempt, n) if self.script else None
        return res or RunResult(
            tokens_in=task.est_in,
            tokens_out=task.est_out,
            duration_s=float(agent.est_duration_s(task)),
            status=RunStatus.OK,
        )


def _run(
    wf: Workflow,
    fleet: Fleet | None = None,
    runner: BaseAgentRunner | None = None,
    strategy: object | None = None,
) -> list[Event]:
    return asyncio.run(
        run_workflow(
            wf,
            fleet or mk_fleet(mk_agent("A", conc=4)),
            strategy or FirstFit(),  # type: ignore[arg-type]
            runner or ScriptedRunner(),
            VirtualClock(),
            seed=1,
        )
    )


def _of(events: list[Event], kind: EventType) -> list[Event]:
    return [e for e in events if e.type is kind]


def _chain() -> Workflow:
    return Workflow(
        id="w", tasks=(mk_task("a"), mk_task("b", deps=("a",)), mk_task("c", deps=("b",)))
    )


def test_first_event_is_engine_plan() -> None:
    ev = _run(_chain())[0]
    assert ev.type is EventType.PLAN
    assert ev.data == {"n_tasks": 3, "strategy": "first-fit"}


def test_engine_runs_chain_in_order() -> None:
    events = _run(_chain())
    assert [e.task for e in _of(events, EventType.FINISH)] == ["a", "b", "c"]
    starts = {e.task: e.t for e in _of(events, EventType.START)}
    ends = {e.task: e.t for e in _of(events, EventType.FINISH)}
    assert starts["b"] >= ends["a"] and starts["c"] >= ends["b"]


def test_events_time_nondecreasing() -> None:
    times = [e.t for e in _run(_chain())]
    assert times == sorted(times)


def test_virtual_clock_no_wall_sleep() -> None:
    wf = Workflow(id="w", tasks=tuple(mk_task(f"t{i:03d}", est_out=5000) for i in range(100)))
    t0 = time.perf_counter()
    events = _run(wf)
    assert time.perf_counter() - t0 < 2.0
    assert len(_of(events, EventType.FINISH)) == 100
    assert events[-1].t > 1000  # 100 tasks of ~100 s each, 4 at a time


def test_retry_then_fail_skips_descendants() -> None:
    def fail_a(t: TaskNode, a: AgentProfile, attempt: int, n: int) -> RunResult | None:
        if t.id == "a":
            return RunResult(tokens_in=10, tokens_out=10, duration_s=2.0, status=RunStatus.FAILED)
        return None

    wf = Workflow(id="w", tasks=(mk_task("a"), mk_task("b", deps=("a",)), mk_task("z")))
    events = _run(wf, runner=ScriptedRunner(fail_a))
    assert len(_of(events, EventType.FAIL)) == 3
    assert len(_of(events, EventType.RETRY)) == 2
    assert "b" not in {e.task for e in _of(events, EventType.START)}
    assert _of(events, EventType.FAIL)[-1].data["skipped"] == ["b"]
    assert [e.task for e in _of(events, EventType.FINISH)] == ["z"]


def test_context_overflow_logged_as_oom() -> None:
    def overflow(t: TaskNode, a: AgentProfile, attempt: int, n: int) -> RunResult | None:
        status = RunStatus.CONTEXT_OVERFLOW if attempt == 0 else RunStatus.OK
        return RunResult(tokens_in=9, tokens_out=0, duration_s=1.0, status=status)

    events = _run(Workflow(id="w", tasks=(mk_task("a"),)), runner=ScriptedRunner(overflow))
    assert len(_of(events, EventType.OOM)) == 1
    assert len(_of(events, EventType.FINISH)) == 1


def test_429_backoff_keeps_attempt() -> None:
    def limit_once(t: TaskNode, a: AgentProfile, attempt: int, n: int) -> RunResult | None:
        if n == 0:
            return RunResult(
                tokens_in=0, tokens_out=0, duration_s=0.5, status=RunStatus.RATE_LIMITED
            )
        return None

    runner = ScriptedRunner(limit_once)
    events = _run(Workflow(id="w", tasks=(mk_task("a"),)), runner=runner)
    assert [(c[0], c[1]) for c in runner.calls] == [("a", 0), ("a", 0)]
    assert runner.calls[1][2] >= 0.5 + 2.0  # back off at least 2 s after the 429 returns
    assert len(_of(events, EventType.RATE_LIMITED)) == 1
    assert _of(events, EventType.RATE_LIMITED)[0].cost_micro == 0


def test_spawn_blocks_children_until_factchecks_done() -> None:
    def spawn(t: TaskNode, a: AgentProfile, attempt: int, n: int) -> RunResult | None:
        if t.id != "r":
            return None
        kids = tuple(mk_task(f"r.fc{k}", est_out=400) for k in range(2))
        return RunResult(
            tokens_in=1, tokens_out=1, duration_s=3.0, status=RunStatus.OK, spawned=kids
        )

    wf = Workflow(
        id="w", tasks=(mk_task("r"), mk_task("c", deps=("r",)), mk_task("d", deps=("r",)))
    )
    events = _run(wf, runner=ScriptedRunner(spawn))
    spawn_ev = _of(events, EventType.SPAWN)
    assert spawn_ev and spawn_ev[0].data["children"] == ["r.fc0", "r.fc1"]
    ends = {e.task: e.t for e in _of(events, EventType.FINISH)}
    starts = {e.task: e.t for e in _of(events, EventType.START)}
    for child in ("c", "d"):
        assert starts[child] >= max(ends["r.fc0"], ends["r.fc1"])


def test_cost_accounting_uses_realized_tokens() -> None:
    events = _run(Workflow(id="w", tasks=(mk_task("a", est_in=1000, est_out=500),)))
    finish = _of(events, EventType.FINISH)[0]
    assert finish.cost_micro == 2000  # 1000*0.001 + 500*0.002 per 1k, in micro-USD


def test_engine_deterministic() -> None:
    def flaky(t: TaskNode, a: AgentProfile, attempt: int, n: int) -> RunResult | None:
        if n == 0 and t.id.endswith("3"):
            return RunResult(
                tokens_in=0, tokens_out=0, duration_s=0.5, status=RunStatus.RATE_LIMITED
            )
        return None

    wf = Workflow(id="w", tasks=tuple(mk_task(f"t{i}") for i in range(8)))
    a = [e.to_json() for e in _run(wf, runner=ScriptedRunner(flaky))]
    b = [e.to_json() for e in _run(wf, runner=ScriptedRunner(flaky))]
    assert a == b


def test_stalled_strategy_raises() -> None:
    with pytest.raises(NeuroOrchError, match="no progress"):
        _run(_chain(), strategy=Idle())


def test_dispatching_non_ready_task_raises() -> None:
    class Eager(FirstFit):
        def choose(self, state: EngineState) -> list[Dispatch]:
            return [("c", "A")]

    with pytest.raises(NeuroOrchError, match="not ready"):
        _run(_chain(), strategy=Eager())


def test_real_clock_path() -> None:
    wf = Workflow(id="w", tasks=(mk_task("a"), mk_task("b", deps=("a",))))
    events = asyncio.run(
        run_workflow(
            wf,
            mk_fleet(mk_agent("A")),
            FirstFit(),
            ScriptedRunner(sleep_s=0.01),
            RealClock(),
            seed=0,
        )
    )
    assert [e.task for e in _of(events, EventType.FINISH)] == ["a", "b"]


def test_wake_on_window_expiry_of_other_provider_does_not_stall() -> None:
    # Regression: the stall check considered agents a task cannot use, so a free unrelated
    # provider made the engine declare "no progress" while the needed provider was blocked.
    from neuro_orch.strategies.rolling import OrtoolsRolling

    fleet = mk_fleet(
        mk_agent("a", provider="p1"), mk_agent("b", provider="p2", skills=("y",)), tpm=300
    )
    wf = Workflow(id="w", tasks=(mk_task("A"), mk_task("B", deps=("A",))))
    events = _run(wf, fleet=fleet, strategy=OrtoolsRolling())
    assert [e.task for e in _of(events, EventType.FINISH)] == ["A", "B"]
    starts = {e.task: e.t for e in _of(events, EventType.START)}
    assert starts["B"] >= 60.0


def test_fractional_start_window_does_not_stall() -> None:
    def quick(t: TaskNode, a: AgentProfile, attempt: int, n: int) -> RunResult | None:
        return RunResult(tokens_in=100, tokens_out=100, duration_s=0.01, status=RunStatus.OK)

    from neuro_orch.strategies.rolling import OrtoolsRolling

    wf = Workflow(
        id="w", tasks=(mk_task("a"), mk_task("b", deps=("a",)), mk_task("c", deps=("b",)))
    )
    fleet = mk_fleet(mk_agent("A"), tpm=500)
    events = _run(wf, fleet=fleet, runner=ScriptedRunner(quick), strategy=OrtoolsRolling())
    assert len(_of(events, EventType.FINISH)) == 3


def test_same_instant_completions_handled_before_dispatch() -> None:
    seen: list[tuple[float, int]] = []

    class Spy(FirstFit):
        def choose(self, state: EngineState) -> list[Dispatch]:
            seen.append((state.now, len(state.running)))
            return super().choose(state)

    wf = Workflow(id="w", tasks=(mk_task("a"), mk_task("b"), mk_task("c", deps=("a", "b"))))
    _run(wf, strategy=Spy())
    # a and b finish at the same instant: the next choose() must already see both done.
    after = [(t, n) for t, n in seen if t > 0]
    assert after[0][1] == 0


def test_real_mode_runner_exception_becomes_failure() -> None:
    class Boom(BaseAgentRunner):
        async def run(
            self, task: TaskNode, agent: AgentProfile, attempt: int, now: float
        ) -> RunResult:
            raise RuntimeError("provider exploded")

    wf = Workflow(id="w", tasks=(mk_task("a"),))
    events = asyncio.run(
        run_workflow(wf, mk_fleet(mk_agent("A")), FirstFit(), Boom(), RealClock(), seed=0)
    )
    fails = _of(events, EventType.FAIL)
    assert len(fails) == 3 and "provider exploded" in fails[0].data["error"]
