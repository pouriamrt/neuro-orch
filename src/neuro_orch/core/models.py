"""Domain models: tasks, agents, fleets, workflows, plans, run results and the event-log schema.

All models are immutable. Units: tokens are ints, durations inside plans are integer seconds,
money inside plans is integer micro-USD (1 USD = 1_000_000).
"""

from __future__ import annotations

import graphlib
import json
import math
from collections.abc import Sequence
from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    PrivateAttr,
    model_validator,
)

MICRO_PER_USD = 1_000_000


class NeuroOrchError(Exception):
    """Base class for every error raised by neuro-orch."""


class WorkflowValidationError(NeuroOrchError):
    """The workflow DAG is malformed (cycle, unknown dependency, duplicate id, unknown skill)."""


class SchedulerError(NeuroOrchError):
    """The scheduler could not produce any plan, even after relaxing soft constraints."""


class NoEligibleAgent(NeuroOrchError):
    """A task cannot be assigned to any agent in the fleet."""

    def __init__(self, task_id: str, reasons: tuple[str, ...]) -> None:
        self.task_id = task_id
        self.reasons = reasons
        detail = "; ".join(reasons) if reasons else "fleet is empty"
        super().__init__(f"no eligible agent for task {task_id!r}: {detail}")


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TaskNode(_Frozen):
    """One unit of LLM work in a workflow DAG."""

    id: str = Field(min_length=1)
    name: str
    skills: frozenset[str] = Field(min_length=1)
    est_in: PositiveInt
    est_out: PositiveInt
    deps: tuple[str, ...] = ()
    priority: int = Field(default=1, ge=1, le=5)
    min_reliability: float = Field(default=0.0, ge=0.0, le=1.0)

    @property
    def est_tokens(self) -> int:
        return self.est_in + self.est_out


class Provider(_Frozen):
    """An API provider; agents on the same provider share its rate limits."""

    id: str
    tpm: PositiveInt
    rpm: PositiveInt


class AgentProfile(_Frozen):
    """A worker: one model behind one provider, with its capabilities and prices."""

    id: str
    model: str
    provider: str
    skills: frozenset[str]
    reliability: dict[str, float]
    max_context: PositiveInt
    max_concurrent: PositiveInt
    tokens_per_sec: PositiveFloat
    base_latency_s: NonNegativeFloat
    usd_per_1k_in: NonNegativeFloat
    usd_per_1k_out: NonNegativeFloat

    def rel_for(self, task: TaskNode) -> float:
        """Success probability on ``task``: its weakest required skill (0.0 if one is missing)."""
        return min(self.reliability.get(s, 0.0) for s in task.skills)

    def est_cost_micro(self, task: TaskNode) -> int:
        usd = (task.est_in * self.usd_per_1k_in + task.est_out * self.usd_per_1k_out) / 1000
        return round(usd * MICRO_PER_USD)

    def est_duration_s(self, task: TaskNode) -> int:
        seconds = self.base_latency_s + task.est_out / self.tokens_per_sec
        return max(1, math.ceil(seconds - 1e-9))  # epsilon: 4.0000000001 must stay 4


class Fleet(_Frozen):
    """The agents available to a workflow plus the providers they draw rate limits from."""

    agents: tuple[AgentProfile, ...]
    providers: dict[str, Provider]

    @model_validator(mode="after")
    def _check(self) -> Self:
        ids = [a.id for a in self.agents]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate agent ids in fleet: {sorted(ids)}")
        for agent in self.agents:
            if agent.provider not in self.providers:
                raise ValueError(f"agent {agent.id!r} uses unknown provider {agent.provider!r}")
        return self

    def agent(self, agent_id: str) -> AgentProfile:
        for a in self.agents:
            if a.id == agent_id:
                return a
        raise KeyError(agent_id)


class Workflow(_Frozen):
    """A validated, acyclic DAG of tasks with optional budget and deadline."""

    id: str
    tasks: tuple[TaskNode, ...]
    budget_usd: NonNegativeFloat | None = None
    deadline_s: PositiveInt | None = None
    goal: str | None = None  # what the whole workflow is for; real runners put it in every prompt
    _index: dict[str, TaskNode] = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Self:
        index: dict[str, TaskNode] = {}
        for t in self.tasks:
            if t.id in index:
                raise WorkflowValidationError(f"duplicate task id {t.id!r}")
            index[t.id] = t
        for t in self.tasks:
            missing = sorted(d for d in t.deps if d not in index)
            if missing:
                raise WorkflowValidationError(f"task {t.id!r} depends on unknown {missing}")
        sorter = graphlib.TopologicalSorter({t.id: t.deps for t in self.tasks})
        try:
            sorter.prepare()
        except graphlib.CycleError as exc:
            raise WorkflowValidationError(f"dependency cycle: {exc.args[1]}") from exc
        self._index = index
        return self

    def task(self, task_id: str) -> TaskNode:
        return self._index[task_id]

    def children(self, task_id: str) -> tuple[str, ...]:
        return tuple(sorted(t.id for t in self.tasks if task_id in t.deps))

    def topo_order(self) -> tuple[str, ...]:
        """Topological order with ties broken by id, so iteration is deterministic."""
        sorter = graphlib.TopologicalSorter({t.id: t.deps for t in self.tasks})
        sorter.prepare()
        order: list[str] = []
        while sorter.is_active():
            ready = sorted(sorter.get_ready())
            order.extend(ready)
            sorter.done(*ready)
        return tuple(order)

    def with_spawned(self, parent_id: str, new: Sequence[TaskNode]) -> Workflow:
        """Insert ``new`` tasks after ``parent_id``; its original children also wait for them."""
        new_ids = tuple(t.id for t in new)
        spawned = [t.model_copy(update={"deps": (parent_id,)}) for t in new]
        rewired = [
            t.model_copy(update={"deps": (*t.deps, *new_ids)}) if parent_id in t.deps else t
            for t in self.tasks
        ]
        return Workflow(
            id=self.id,
            tasks=(*rewired, *spawned),
            budget_usd=self.budget_usd,
            deadline_s=self.deadline_s,
            goal=self.goal,
        )


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


class RunStatus(StrEnum):
    OK = "ok"
    FAILED = "failed"
    RATE_LIMITED = "rate_limited"
    CONTEXT_OVERFLOW = "context_overflow"


class RunResult(_Frozen):
    """Outcome of one attempt of one task on one agent."""

    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    duration_s: float = Field(ge=0.0)
    status: RunStatus
    spawned: tuple[TaskNode, ...] = ()
    output: str | None = None  # generated text (real runners); None in simulation
    truncated: bool = False  # the backend stopped at max_tokens, so ``output`` is incomplete
    reasoning_tokens: int = Field(default=0, ge=0)  # hidden thinking inside ``tokens_out``


class Assignment(_Frozen):
    task_id: str
    agent_id: str
    start: int
    end: int


class InfeasibilityReport(_Frozen):
    """Which soft constraint families conflicted and how much slack the relaxed plan used."""

    conflicts: tuple[str, ...]
    slack_used: dict[str, int]


PlanStatus = Literal["OPTIMAL", "FEASIBLE", "RELAXED"]


class Plan(_Frozen):
    assignments: dict[str, Assignment]
    status: PlanStatus
    makespan: int
    cost_micro: int
    risk: int
    objective: int
    solve_ms: float
    deterministic_time: float
    relaxation: InfeasibilityReport | None = None


class EventType(StrEnum):
    PLAN = "plan"
    START = "start"
    FINISH = "finish"
    FAIL = "fail"
    RETRY = "retry"
    RATE_LIMITED = "rate_limited"
    OOM = "oom"
    SPAWN = "spawn"
    RESOLVE = "resolve"
    RELAXATION = "relaxation"


class Event(_Frozen):
    """One line of the JSONL event log: the single source for metrics and the dashboard."""

    t: float
    type: EventType
    task: str | None = None
    agent: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_micro: int = 0
    solve_ms: float | None = None
    data: dict[str, Any] = Field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> Event:
        return cls.model_validate_json(line)
