"""Execution backends. ``BaseAgentRunner`` is the frozen contract between the engine and a backend.

Mock contract: ``run`` returns immediately and ``RunResult.duration_s`` is *virtual* time.
Real contract: ``run`` awaits the actual API call and ``duration_s`` is measured.
"""

from __future__ import annotations

import hashlib
import logging
import os
import random
import time
from abc import ABC, abstractmethod
from collections.abc import Callable

from neuro_orch.models import (
    AgentProfile,
    Fleet,
    NeuroOrchError,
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


_KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


def _default_prompt(task: TaskNode) -> str:
    skills = ", ".join(sorted(task.skills))
    return f"Task: {task.name}\nSkills: {skills}\nComplete it concisely."


class LiteLLMRunner(BaseAgentRunner):
    """Real calls through LiteLLM; ``duration_s`` is measured wall time."""

    def __init__(
        self,
        *,
        timeout_s: float = 120.0,
        prompt_builder: Callable[[TaskNode], str] | None = None,
    ) -> None:
        self.timeout_s = timeout_s
        self.prompt_builder = prompt_builder or _default_prompt

    async def run(self, task: TaskNode, agent: AgentProfile, attempt: int, now: float) -> RunResult:
        import litellm.exceptions  # lazy: heavy import, only needed for real runs

        var = _KEY_ENV.get(agent.provider)
        if var and not os.environ.get(var):
            raise NeuroOrchError(f"set {var} to run agent {agent.id!r} (provider {agent.provider})")
        t0 = time.monotonic()
        try:
            resp = await litellm.acompletion(
                model=agent.model,
                messages=[{"role": "user", "content": self.prompt_builder(task)}],
                max_tokens=task.est_out,
                timeout=self.timeout_s,
            )
        except litellm.exceptions.RateLimitError:
            return self._fail(RunStatus.RATE_LIMITED, t0)
        except litellm.exceptions.ContextWindowExceededError:
            return self._fail(RunStatus.CONTEXT_OVERFLOW, t0)
        except Exception:
            log.exception("litellm call failed for task %s on %s", task.id, agent.id)
            return self._fail(RunStatus.FAILED, t0)
        usage = resp.usage
        return RunResult(
            tokens_in=int(usage.prompt_tokens),
            tokens_out=int(usage.completion_tokens),
            duration_s=time.monotonic() - t0,
            status=RunStatus.OK,
        )

    @staticmethod
    def _fail(status: RunStatus, t0: float) -> RunResult:
        return RunResult(tokens_in=0, tokens_out=0, duration_s=time.monotonic() - t0, status=status)
