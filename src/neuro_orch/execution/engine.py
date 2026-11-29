"""Discrete-event async execution engine.

One loop for both time sources. With a ``VirtualClock`` the runner returns at once and its
``duration_s`` schedules the completion; nothing sleeps, so a 40-task workflow runs in milliseconds.
With a ``RealClock`` runner calls are real asyncio tasks awaited alongside timed wake-ups.

Every state change becomes an ``Event``; the log is the only output (metrics, dashboard).
"""

from __future__ import annotations

import asyncio
import hashlib
import heapq
import itertools
import math
import random
from dataclasses import dataclass, field
from typing import Literal

from neuro_orch.core.models import (
    MICRO_PER_USD,
    AgentProfile,
    Event,
    EventType,
    Fleet,
    NeuroOrchError,
    RunResult,
    RunStatus,
    TaskNode,
    TaskStatus,
    Workflow,
)
from neuro_orch.core.state import Clock, EngineState, RunningTask, VirtualClock
from neuro_orch.execution.runners import BaseAgentRunner
from neuro_orch.strategies.base import Strategy

MAX_ATTEMPTS = 3
BACKOFF_BASE_S = 2.0
BACKOFF_CAP_S = 60.0
BACKOFF_JITTER = 0.25
# Backstop: past this many consecutive 429s a task counts one failed attempt (e.g. quota gone).
MAX_CONSECUTIVE_429 = 12
_Kind = Literal["complete", "retry", "wake"]
_TERMINAL = frozenset({TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.SKIPPED})


@dataclass(order=True)
class _Timed:
    """A heap entry: a finished attempt (virtual mode) or a 429 retry wake-up."""

    t: float
    seq: int
    kind: _Kind = field(compare=False)
    run: _Attempt | None = field(compare=False, default=None)
    result: RunResult | None = field(compare=False, default=None)


@dataclass(frozen=True)
class _Attempt:
    task: TaskNode
    agent: AgentProfile
    attempt: int
    start: float
    context: dict[str, str] = field(default_factory=dict)


def _realized_cost_micro(agent: AgentProfile, result: RunResult) -> int:
    if result.status is RunStatus.RATE_LIMITED:
        return 0
    usd = (result.tokens_in * agent.usd_per_1k_in + result.tokens_out * agent.usd_per_1k_out) / 1000
    return round(usd * MICRO_PER_USD)


def _jitter(seed: int, task_id: str, k: int) -> float:
    digest = hashlib.blake2b(f"{seed}:{task_id}:{k}".encode(), digest_size=8).digest()
    return random.Random(int.from_bytes(digest)).random()


class _Engine:
    def __init__(
        self,
        workflow: Workflow,
        fleet: Fleet,
        strategy: Strategy,
        runner: BaseAgentRunner,
        clock: Clock,
        seed: int,
        max_attempts: int,
    ) -> None:
        self.strategy, self.runner, self.clock = strategy, runner, clock
        self.seed, self.max_attempts = seed, max_attempts
        self.state = EngineState.initial(workflow, fleet, now=clock.now())
        self.events: list[Event] = []
        self.heap: list[_Timed] = []
        self.seq = itertools.count()
        self.backoffs: dict[str, int] = {}  # consecutive 429s per task
        self.waiting: set[str] = set()  # tasks sleeping out a 429 backoff
        self.inflight: dict[asyncio.Task[RunResult], _Attempt] = {}
        self.errors: dict[str, str] = {}  # runner exceptions, attached to the next fail event

    def emit(self, ev: Event) -> None:
        self.events.append(ev)
        self.events.extend(self.strategy.on_event(ev, self.state))

    def ev(self, kind: EventType, **kw: object) -> Event:
        return Event(t=self.state.now, type=kind, **kw)

    async def run(self) -> list[Event]:
        wf = self.state.workflow
        self.events.append(
            self.ev(EventType.PLAN, data={"n_tasks": len(wf.tasks), "strategy": self.strategy.name})
        )
        self.events.extend(self.strategy.start(self.state))
        try:
            while not self.done():
                dispatched = await self.dispatch()
                if self.done():
                    break
                if not dispatched and not self.heap and not self.inflight:
                    self.schedule_wake()
                await self.advance()
        finally:
            for fut in self.inflight:
                fut.cancel()
        return self.events

    def done(self) -> bool:
        return not self.waiting and all(s in _TERMINAL for s in self.state.status.values())

    async def dispatch(self) -> int:
        ready = {t.id for t in self.state.ready()}
        picks = self.strategy.choose(self.state)
        for task_id, agent_id in picks:
            if task_id not in ready:
                raise NeuroOrchError(f"strategy {self.strategy.name!r}: task {task_id!r} not ready")
            ready.discard(task_id)
            task = self.state.workflow.task(task_id)
            await self.start(task, self.state.fleet.agent(agent_id))
        return len(picks)

    async def start(self, task: TaskNode, agent: AgentProfile) -> None:
        s, now = self.state, self.state.now
        attempt = s.attempts[task.id]
        s.shadow[agent.provider].record(now, task.est_tokens)
        s.status[task.id] = TaskStatus.RUNNING
        s.running[task.id] = RunningTask(
            task.id, agent.id, now, attempt, now + agent.est_duration_s(task)
        )
        self.emit(self.ev(EventType.START, task=task.id, agent=agent.id, data={"attempt": attempt}))
        # Parents' generated text, so real backends build on upstream work (sorted: deterministic).
        context = {d: s.outputs[d] for d in sorted(task.deps) if d in s.outputs}
        run = _Attempt(task, agent, attempt, now, context)
        if self.clock.virtual:
            result = await self.runner.run(task, agent, attempt, now, context=context)
            self.push(now + result.duration_s, "complete", run, result)
        else:
            self.inflight[asyncio.create_task(self.guarded(run))] = run

    async def guarded(self, run: _Attempt) -> RunResult:
        """Real backends can raise (network, SDK bugs); treat that as a failed attempt."""
        t0 = self.clock.now()
        try:
            return await self.runner.run(
                run.task, run.agent, run.attempt, run.start, context=run.context
            )
        except Exception as exc:  # any backend error counts as one failed attempt
            self.errors[run.task.id] = f"{type(exc).__name__}: {exc}"
            duration = self.clock.now() - t0
            return RunResult(
                tokens_in=0, tokens_out=0, duration_s=duration, status=RunStatus.FAILED
            )

    def push(
        self, t: float, kind: _Kind, run: _Attempt | None = None, result: RunResult | None = None
    ) -> None:
        heapq.heappush(self.heap, _Timed(t, next(self.seq), kind, run, result))

    def schedule_wake(self) -> None:
        """Nothing is running or due and the strategy waits: wake at the next window expiry.

        Only an expiry can change what a window admits, so if no window holds a live entry the
        strategy is waiting on something that will never change.
        """
        s = self.state
        when = min((w.next_expiry(s.now) for w in s.shadow.values()), default=math.inf)
        if math.isinf(when):
            raise NeuroOrchError(
                f"strategy {self.strategy.name!r} made no progress at t={s.now:.1f} "
                f"with {len(s.ready())} ready task(s)"
            )
        self.push(when, "wake")

    async def advance(self) -> None:
        if self.clock.virtual:
            item = heapq.heappop(self.heap)
            assert isinstance(self.clock, VirtualClock)
            self.clock.advance_to(item.t)
            self.state.now = item.t
            self.handle(item)
            # Drain same-instant events so the next choose() sees every simultaneous completion.
            while self.heap and self.heap[0].t == item.t:
                self.handle(heapq.heappop(self.heap))
            return
        await self.advance_real()

    async def advance_real(self) -> None:
        timeout = max(0.0, self.heap[0].t - self.clock.now()) if self.heap else None
        if self.inflight:
            done, _ = await asyncio.wait(
                self.inflight, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
        else:
            await asyncio.sleep(timeout or 0.0)
            done = set()
        self.state.now = self.clock.now()
        for fut in sorted(done, key=lambda f: self.inflight[f].task.id):
            run = self.inflight.pop(fut)
            self.handle(_Timed(self.state.now, next(self.seq), "complete", run, fut.result()))
        while self.heap and self.heap[0].t <= self.state.now:
            self.handle(heapq.heappop(self.heap))

    def handle(self, item: _Timed) -> None:
        if item.kind == "wake":
            return
        assert item.run is not None
        if item.kind == "retry":
            self.waiting.discard(item.run.task.id)
            self.state.status[item.run.task.id] = TaskStatus.PENDING
            return
        assert item.result is not None
        self.complete(item.run, item.result)

    def complete(self, run: _Attempt, result: RunResult) -> None:
        s, tid = self.state, run.task.id
        del s.running[tid]
        cost = _realized_cost_micro(run.agent, result)
        s.spent_micro += cost
        common = {"task": tid, "agent": run.agent.id, "tokens_in": result.tokens_in,
                  "tokens_out": result.tokens_out, "cost_micro": cost}  # fmt: skip
        if result.status is RunStatus.OK:
            self.finish(run, result, common)
        elif result.status is RunStatus.RATE_LIMITED:
            self.rate_limited(run, common)
        else:
            self.fail(run, result, common)

    def finish(self, run: _Attempt, result: RunResult, common: dict[str, object]) -> None:
        s, tid = self.state, run.task.id
        s.status[tid] = TaskStatus.DONE
        s.finished_end[tid] = s.now
        self.backoffs.pop(tid, None)
        data: dict[str, object] = {"attempt": run.attempt, "duration": s.now - run.start}
        if result.output is not None:
            s.outputs[tid] = result.output
            data["output"] = result.output  # only real runs produce text; simulated logs unchanged
        if result.truncated:
            data["truncated"] = True
        if result.reasoning_tokens:
            data["reasoning_tokens"] = result.reasoning_tokens
        self.emit(self.ev(EventType.FINISH, **common, data=data))
        if result.spawned:
            s.workflow = s.workflow.with_spawned(tid, result.spawned)
            for child in result.spawned:
                s.status[child.id] = TaskStatus.PENDING
                s.attempts[child.id] = 0
            children = sorted(c.id for c in result.spawned)
            self.emit(self.ev(EventType.SPAWN, task=tid, data={"children": children}))

    def rate_limited(self, run: _Attempt, common: dict[str, object]) -> None:
        tid = run.task.id
        k = self.backoffs[tid] = self.backoffs.get(tid, -1) + 1
        if k >= MAX_CONSECUTIVE_429:
            self.backoffs.pop(tid)
            self.emit(self.ev(EventType.RATE_LIMITED, **common, data={"gave_up": True}))
            self.errors[tid] = f"gave up after {MAX_CONSECUTIVE_429} consecutive 429s"
            failed = RunResult(tokens_in=0, tokens_out=0, duration_s=0.0, status=RunStatus.FAILED)
            self.fail(run, failed, {**common, "tokens_in": 0, "tokens_out": 0, "cost_micro": 0})
            return
        # Cap after jitter, so the cap really bounds the wait.
        jitter = 1 + BACKOFF_JITTER * _jitter(self.seed, tid, k)
        delay = min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2**k * jitter)
        # Attempt number is unchanged; the same agent is retried after the backoff.
        self.state.status[tid] = TaskStatus.RUNNING
        self.waiting.add(tid)
        self.emit(self.ev(EventType.RATE_LIMITED, **common, data={"backoff_s": round(delay, 6)}))
        self.push(self.state.now + delay, "retry", run)

    def fail(self, run: _Attempt, result: RunResult, common: dict[str, object]) -> None:
        s, tid = self.state, run.task.id
        self.backoffs.pop(tid, None)  # a non-429 outcome ends the run of consecutive 429s
        kind = EventType.OOM if result.status is RunStatus.CONTEXT_OVERFLOW else EventType.FAIL
        s.attempts[tid] += 1
        error = self.errors.pop(tid, None)
        extra = {"error": error} if error else {}
        if s.attempts[tid] < self.max_attempts:
            s.status[tid] = TaskStatus.PENDING
            self.emit(
                self.ev(kind, **common, data={"attempt": run.attempt, "final": False, **extra})
            )
            self.emit(self.ev(EventType.RETRY, task=tid, data={"attempt": s.attempts[tid]}))
            return
        s.status[tid] = TaskStatus.FAILED
        skipped = self.skip_descendants(tid)
        data = {"attempt": run.attempt, "final": True, "skipped": skipped, **extra}
        self.emit(self.ev(kind, **common, data=data))

    def skip_descendants(self, task_id: str) -> list[str]:
        s, out, frontier = self.state, [], [task_id]
        while frontier:
            for child in s.workflow.children(frontier.pop()):
                if s.status[child] is TaskStatus.PENDING:
                    s.status[child] = TaskStatus.SKIPPED
                    out.append(child)
                    frontier.append(child)
        return sorted(out)


async def run_workflow(
    workflow: Workflow,
    fleet: Fleet,
    strategy: Strategy,
    runner: BaseAgentRunner,
    clock: Clock,
    *,
    seed: int,
    max_attempts: int = MAX_ATTEMPTS,
) -> list[Event]:
    """Execute ``workflow`` under ``strategy`` and return the full event log.

    The first event is always an engine ``plan`` event with ``data["n_tasks"]`` and
    ``data["strategy"]``. Spawned task ids follow ``f"{parent_id}.fc{k}"``.
    """
    engine = _Engine(workflow, fleet, strategy, runner, clock, seed, max_attempts)
    return await engine.run()
