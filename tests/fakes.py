"""Test doubles shared across suites: a scripted runner and a first-fit strategy."""

import asyncio
from collections.abc import Callable, Mapping

from neuro_orch.core.models import (
    AgentProfile,
    Event,
    RunResult,
    RunStatus,
    TaskNode,
)
from neuro_orch.core.state import EngineState
from neuro_orch.execution.runners import BaseAgentRunner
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


class ScriptedRunner(BaseAgentRunner):
    """OK with estimated duration unless ``script`` returns a result. Records every call."""

    def __init__(self, script: Script | None = None, sleep_s: float = 0.0) -> None:
        self.script = script
        self.sleep_s = sleep_s
        self.calls: list[tuple[str, int, float]] = []
        self.contexts: dict[str, dict[str, str]] = {}
        self._n: dict[str, int] = {}

    async def run(
        self,
        task: TaskNode,
        agent: AgentProfile,
        attempt: int,
        now: float,
        *,
        context: Mapping[str, str] | None = None,
    ) -> RunResult:
        self.calls.append((task.id, attempt, now))
        self.contexts[task.id] = dict(context or {})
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
