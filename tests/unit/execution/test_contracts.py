"""Frozen phase-1 contracts that phase-2 teammates build against."""

import inspect

from factories import mk_agent, mk_fleet, mk_task

from neuro_orch.core.models import AgentProfile, Event, RunResult, RunStatus, TaskNode, Workflow
from neuro_orch.core.state import EngineState
from neuro_orch.execution.engine import run_workflow
from neuro_orch.execution.runners import BaseAgentRunner
from neuro_orch.strategies import Dispatch, Strategy


class _FakeStrategy:
    name = "fake"

    def start(self, state: EngineState) -> list[Event]:
        return []

    def choose(self, state: EngineState) -> list[Dispatch]:
        return [(t.id, state.fleet.agents[0].id) for t in state.ready()]

    def on_event(self, event: Event, state: EngineState) -> list[Event]:
        return []


class _FakeRunner(BaseAgentRunner):
    async def run(
        self, task: TaskNode, agent: AgentProfile, attempt: int, now: float, **_: object
    ) -> RunResult:
        return RunResult(tokens_in=1, tokens_out=1, duration_s=1.0, status=RunStatus.OK)


def test_fake_strategy_satisfies_protocol() -> None:
    assert isinstance(_FakeStrategy(), Strategy)


async def test_fake_runner_subclass_runs() -> None:
    res = await _FakeRunner().run(mk_task("t"), mk_agent("A"), 0, 0.0)
    assert res.status is RunStatus.OK


def test_fake_strategy_chooses_ready() -> None:
    wf = Workflow(id="w", tasks=(mk_task("a"), mk_task("b", deps=("a",))))
    state = EngineState.initial(wf, mk_fleet(mk_agent("A")))
    assert _FakeStrategy().choose(state) == [("a", "A")]


def test_event_log_schema_fields() -> None:
    assert set(Event.model_fields) == {
        "t", "type", "task", "agent", "tokens_in", "tokens_out", "cost_micro", "solve_ms", "data",
    }  # fmt: skip


def test_run_workflow_signature_frozen() -> None:
    params = inspect.signature(run_workflow).parameters
    assert list(params) == [
        "workflow", "fleet", "strategy", "runner", "clock", "seed", "max_attempts",
    ]  # fmt: skip
    assert params["seed"].kind is inspect.Parameter.KEYWORD_ONLY
