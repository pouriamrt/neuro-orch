"""Execution backends. ``BaseAgentRunner`` is the frozen contract between the engine and a backend.

Mock contract: ``run`` returns immediately and ``RunResult.duration_s`` is *virtual* time.
Real contract: ``run`` awaits the actual API call and ``duration_s`` is measured.
"""

from __future__ import annotations

import hashlib
import logging
import random
from abc import ABC, abstractmethod

from neuro_orch.models import (
    AgentProfile,
    Fleet,
    RunResult,
    RunStatus,
    TaskNode,
)
from neuro_orch.state import RateWindow

log = logging.getLogger(__name__)


class BaseAgentRunner(ABC):
    @abstractmethod
    async def run(self, task: TaskNode, agent: AgentProfile, attempt: int, now: float) -> RunResult:
        """Execute one attempt of ``task`` on ``agent`` starting at engine time ``now``.

        Called in nondecreasing ``now`` order. ``attempt`` counts failures only: a 429 retry reuses
        the same attempt number, so seeded realizations stay paired across strategies.
        """


RATE_LIMIT_S = 0.5  # virtual time a 429 costs the caller
SPAWN_CHILDREN = 2
SPAWN_EST_OUT = 200


class MockEnvironment:
    """Seeded provider simulator shared by all strategies (common random numbers).

    Keeps its own record of accepted intervals and per-provider windows by time, so it needs no
    engine callbacks; ``request`` must be called in nondecreasing ``now`` order.
    """

    def __init__(
        self,
        seed: int,
        fleet: Fleet,
        *,
        sigma: float = 0.35,
        spawn_p: float = 0.3,
        latency_sigma: float = 0.15,
    ) -> None:
        self.seed = seed
        self.fleet = fleet
        self.sigma = sigma
        self.spawn_p = spawn_p
        self.latency_sigma = latency_sigma
        self._windows = {
            pid: RateWindow(p.tpm, p.rpm) for pid, p in sorted(fleet.providers.items())
        }
        self._inflight: dict[str, list[tuple[float, float]]] = {}

    def _rng(self, task_id: str, attempt: int) -> random.Random:
        digest = hashlib.blake2b(f"{self.seed}:{task_id}:{attempt}".encode(), digest_size=8)
        return random.Random(int.from_bytes(digest.digest()))

    def _in_flight(self, agent_id: str, now: float) -> int:
        return sum(1 for s, e in self._inflight.get(agent_id, ()) if s <= now < e)

    def request(self, task: TaskNode, agent: AgentProfile, attempt: int, now: float) -> RunResult:
        rng = self._rng(task.id, attempt)
        # Fixed draw order keeps realizations identical across agents and strategies.
        k_in = rng.lognormvariate(0, self.sigma)
        k_out = rng.lognormvariate(0, self.sigma)
        u_fail = rng.random()
        jitter = rng.lognormvariate(0, self.latency_sigma)
        u_spawn = rng.random()
        t_in = max(1, round(task.est_in * k_in))
        t_out = max(1, round(task.est_out * k_out))

        def result(status: RunStatus, dur: float, spawned: tuple[TaskNode, ...] = ()) -> RunResult:
            return RunResult(
                tokens_in=t_in, tokens_out=t_out, duration_s=dur, status=status, spawned=spawned
            )

        if t_in + t_out > agent.max_context:
            return result(RunStatus.CONTEXT_OVERFLOW, agent.base_latency_s)
        window = self._windows[agent.provider]
        if (
            not window.admits(now, t_in + t_out)
            or self._in_flight(agent.id, now) >= agent.max_concurrent
        ):
            return result(RunStatus.RATE_LIMITED, RATE_LIMIT_S)
        duration = (agent.base_latency_s + t_out / agent.tokens_per_sec) * jitter
        window.record(now, t_in + t_out)
        self._inflight.setdefault(agent.id, []).append((now, now + duration))
        if u_fail < 1 - agent.rel_for(task):
            return result(RunStatus.FAILED, duration)
        spawned: tuple[TaskNode, ...] = ()
        if "research" in task.skills and u_spawn < self.spawn_p:
            spawned = tuple(
                TaskNode(
                    id=f"{task.id}.fc{k}",
                    name=f"factcheck {task.name} #{k}",
                    skills=frozenset({"factcheck"}),
                    est_in=task.est_out,
                    est_out=SPAWN_EST_OUT,
                    deps=(task.id,),
                    priority=task.priority,
                )
                for k in range(SPAWN_CHILDREN)
            )
        return result(RunStatus.OK, duration, spawned)


class MockStochasticRunner(BaseAgentRunner):
    def __init__(self, env: MockEnvironment) -> None:
        self.env = env

    async def run(self, task: TaskNode, agent: AgentProfile, attempt: int, now: float) -> RunResult:
        return self.env.request(task, agent, attempt, now)
