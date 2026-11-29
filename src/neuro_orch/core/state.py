"""Shared runtime state: rate windows, clocks, and the engine state strategies read from.

Frozen in phase 1: the engine, the mock environment and every strategy build on these types.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from neuro_orch.core.models import MICRO_PER_USD, Fleet, TaskNode, TaskStatus, Workflow

WINDOW_S = 60.0


class RateWindow:
    """Sliding 60-s window over requests, counted at request start (how providers meter TPM/RPM).

    A request at time ``s`` occupies ``[s, s + window_s)``.
    """

    def __init__(self, tpm: int, rpm: int, window_s: float = WINDOW_S) -> None:
        self.tpm = tpm
        self.rpm = rpm
        self.window_s = window_s
        self._entries: deque[tuple[float, int]] = deque()

    def _expired(self, start: float, at: float) -> bool:
        # One expression everywhere: `at - window` can round below `start` and resurrect entries.
        return start + self.window_s <= at

    def _live(self, now: float) -> list[tuple[float, int]]:
        while self._entries and self._expired(self._entries[0][0], now):
            self._entries.popleft()
        return [e for e in self._entries if e[0] <= now]

    def next_expiry(self, now: float) -> float:
        """When the oldest live entry leaves the window (``inf`` if the window is empty)."""
        live = self._live(now)
        return live[0][0] + self.window_s if live else math.inf

    def admits(self, now: float, tokens: int) -> bool:
        live = self._live(now)
        return sum(k for _, k in live) + tokens <= self.tpm and len(live) + 1 <= self.rpm

    def record(self, now: float, tokens: int) -> None:
        self._live(now)
        self._entries.append((now, tokens))

    def next_admit_time(self, now: float, tokens: int) -> float:
        """Earliest ``t >= now`` at which a request of ``tokens`` would be admitted."""
        if tokens > self.tpm or self.rpm < 1:
            return math.inf
        live = self._live(now)
        # Admission only changes when an entry expires, so test now and each expiry in order.
        for candidate in [now, *(s + self.window_s for s, _ in live)]:
            alive = [k for s, k in live if not self._expired(s, candidate)]
            if sum(alive) + tokens <= self.tpm and len(alive) + 1 <= self.rpm:
                return candidate
        return math.inf  # unreachable: once every entry expires the request fits

    def recent(self, now: float) -> tuple[tuple[float, int], ...]:
        return tuple(self._live(now))


@runtime_checkable
class Clock(Protocol):
    virtual: bool

    def now(self) -> float: ...


class VirtualClock:
    """Simulated time; the engine advances it to the next event, so nothing sleeps."""

    virtual = True

    def __init__(self, start: float = 0.0) -> None:
        self._now = start

    def now(self) -> float:
        return self._now

    def advance_to(self, t: float) -> None:
        if t < self._now:
            raise ValueError(f"virtual clock cannot go back from {self._now} to {t}")
        self._now = t


class RealClock:
    """Wall-clock seconds since construction (monotonic)."""

    virtual = False

    def __init__(self) -> None:
        self._t0 = time.monotonic()

    def now(self) -> float:
        return time.monotonic() - self._t0


@dataclass(frozen=True)
class RunningTask:
    task_id: str
    agent_id: str
    start: float
    attempt: int
    est_end: float


@dataclass
class EngineState:
    """Mutable run state owned by the engine. Strategies must treat it as read-only."""

    now: float
    workflow: Workflow
    fleet: Fleet
    status: dict[str, TaskStatus]
    running: dict[str, RunningTask] = field(default_factory=dict)
    finished_end: dict[str, float] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)  # finished task -> generated text
    attempts: dict[str, int] = field(default_factory=dict)
    spent_micro: int = 0
    budget_micro: int | None = None
    shadow: dict[str, RateWindow] = field(default_factory=dict)

    @classmethod
    def initial(cls, workflow: Workflow, fleet: Fleet, now: float = 0.0) -> EngineState:
        budget = workflow.budget_usd
        return cls(
            now=now,
            workflow=workflow,
            fleet=fleet,
            status={t.id: TaskStatus.PENDING for t in workflow.tasks},
            attempts={t.id: 0 for t in workflow.tasks},
            budget_micro=None if budget is None else round(budget * MICRO_PER_USD),
            shadow={p.id: RateWindow(p.tpm, p.rpm) for p in fleet.providers.values()},
        )

    def in_flight(self, agent_id: str) -> int:
        return sum(1 for r in self.running.values() if r.agent_id == agent_id)

    def free_slots(self, agent_id: str) -> int:
        """May go negative for strategies that ignore concurrency (llm-router-mock)."""
        return self.fleet.agent(agent_id).max_concurrent - self.in_flight(agent_id)

    def ready(self) -> list[TaskNode]:
        done = TaskStatus.DONE
        return sorted(
            (
                t
                for t in self.workflow.tasks
                if self.status[t.id] is TaskStatus.PENDING
                and all(self.status[d] is done for d in t.deps)
            ),
            key=lambda t: t.id,
        )

    def remaining_budget_micro(self) -> int | None:
        return None if self.budget_micro is None else self.budget_micro - self.spent_micro
