"""CP-SAT scheduler: assign and time pending tasks on heterogeneous agents (an RCPSP variant).

One optional interval per feasible (task, agent) pair; exactly one is present per task.
Hard constraints: precedence, skills/context/reliability (pre-solve), per-agent concurrency, budget,
optional deadline. Objective: weighted makespan + cost + risk, each normalized by a lower bound.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ortools.sat.python import cp_model

from neuro_orch.models import (
    AgentProfile,
    Assignment,
    Fleet,
    InfeasibilityReport,
    NoEligibleAgent,
    Plan,
    PlanStatus,
    SchedulerError,
    TaskNode,
)

log = logging.getLogger(__name__)

RISK_SCALE = 10_000
WINDOW_S = 60  # provider rate-limit window, integer seconds
OBJECTIVE_SCALE = 1_000_000_000


@dataclass(frozen=True)
class SolverConfig:
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2)  # makespan, cost, risk
    context_margin: float = 0.2
    # One worker + a deterministic-time budget is the only reproducible *and* fast setup measured:
    # the 8-worker portfolio returns different (equally optimal) plans run to run, and
    # interleave_search is deterministic but ~10x slower. See spec §14 spike results.
    max_deterministic_time: float = 0.5
    num_workers: int = 1
    interleave_search: bool = False
    random_seed: int = 0


@dataclass(frozen=True)
class ScheduleRequest:
    """Snapshot handed to the solver. ``tasks`` are the pending ones only."""

    tasks: tuple[TaskNode, ...]
    fleet: Fleet
    now: int = 0
    finished_end: Mapping[str, int] = field(default_factory=dict)
    pinned: Mapping[str, Assignment] = field(default_factory=dict)
    # provider -> (start, tokens) of requests already sent, incl. running tasks' (window carry-over)
    carried: Mapping[str, tuple[tuple[int, int], ...]] = field(default_factory=dict)
    budget_micro: int | None = None
    deadline_s: int | None = None
    hint: Plan | None = None


def eligibility_reasons(
    task: TaskNode, agent: AgentProfile, fleet: Fleet, cfg: SolverConfig = SolverConfig()
) -> tuple[str, ...]:
    """Why ``agent`` cannot take ``task``; empty when it can."""
    reasons: list[str] = []
    missing = sorted(task.skills - agent.skills)
    if missing:
        reasons.append(f"{agent.id}: missing skills {missing}")
    need = task.est_tokens * (1 + cfg.context_margin)
    if agent.max_context < need:
        reasons.append(f"{agent.id}: context {agent.max_context} < {need:.0f}")
    if not missing and agent.rel_for(task) < task.min_reliability:
        reasons.append(
            f"{agent.id}: reliability {agent.rel_for(task):.2f} < {task.min_reliability}"
        )
    tpm = fleet.providers[agent.provider].tpm
    if task.est_tokens > tpm:
        reasons.append(f"{agent.id}: {task.est_tokens} tokens > provider tpm {tpm}")
    return tuple(reasons)


def eligible_agents(
    task: TaskNode, fleet: Fleet, cfg: SolverConfig = SolverConfig()
) -> tuple[AgentProfile, ...]:
    return tuple(
        sorted(
            (a for a in fleet.agents if not eligibility_reasons(task, a, fleet, cfg)),
            key=lambda a: a.id,
        )
    )


@dataclass
class _Pair:
    agent: AgentProfile
    x: cp_model.IntVar
    interval: cp_model.IntervalVar
    duration: int
    cost: int
    risk: int


class _Builder:
    """Builds one CP-SAT model for a request. Kept as a class so helpers share variables."""

    def __init__(self, req: ScheduleRequest, cfg: SolverConfig) -> None:
        self.req, self.cfg = req, cfg
        self.m = cp_model.CpModel()
        self.tasks = sorted(req.tasks, key=lambda t: t.id)
        self.task_tokens = {t.id: t.est_tokens for t in self.tasks}
        self.eligible = self._check_eligibility()
        self.horizon = self._horizon()
        self.start: dict[str, cp_model.IntVar] = {}
        self.end: dict[str, cp_model.IntVar] = {}
        self.pairs: dict[str, list[_Pair]] = {}
        self.makespan = self.m.new_int_var(req.now, self.horizon, "makespan")
        self.cost_expr: cp_model.LinearExpr | int = 0
        self.risk_expr: cp_model.LinearExpr | int = 0

    def _check_eligibility(self) -> dict[str, tuple[AgentProfile, ...]]:
        out: dict[str, tuple[AgentProfile, ...]] = {}
        for t in self.tasks:
            agents = eligible_agents(t, self.req.fleet, self.cfg)
            if not agents:
                reasons = tuple(
                    r
                    for a in self.req.fleet.agents
                    for r in eligibility_reasons(t, a, self.req.fleet, self.cfg)
                )
                raise NoEligibleAgent(t.id, reasons)
            out[t.id] = agents
        return out

    def _horizon(self) -> int:
        """A safe upper bound: tasks run one after another, each waiting out a full rate window."""
        base = max(
            [
                self.req.now,
                *(a.end for a in self.req.pinned.values()),
                *self.req.finished_end.values(),
            ]
        )
        worst = sum(
            max(WINDOW_S, *(a.est_duration_s(t) for a in self.eligible[t.id])) for t in self.tasks
        )
        return base + worst + WINDOW_S + 1

    def build(self) -> None:
        self._add_assignment_vars()
        self._add_precedence()
        self._add_capacity()
        self._add_rate_windows()
        self._add_makespan()

    def _add_rate_windows(self) -> None:
        """TPM/RPM per provider: each request occupies [start, start + 60) with its token demand.

        Providers meter at request time, so this is an exact sliding-window encoding.
        """
        for pid in sorted(self.req.fleet.providers):
            prov = self.req.fleet.providers[pid]
            ivs: list[cp_model.IntervalVar] = []
            tokens: list[int] = []
            for tid in sorted(self.pairs):
                for p in self.pairs[tid]:
                    if p.agent.provider == pid:
                        ivs.append(
                            self.m.new_optional_fixed_size_interval_var(
                                self.start[tid], WINDOW_S, p.x, f"w[{tid},{p.agent.id}]"
                            )
                        )
                        tokens.append(self.task_tokens[tid])
            for i, (s, k) in enumerate(self.req.carried.get(pid, ())):
                ivs.append(self.m.new_fixed_size_interval_var(s, WINDOW_S, f"carry[{pid},{i}]"))
                tokens.append(k)
            if ivs:
                self.m.add_cumulative(ivs, tokens, prov.tpm)
                self.m.add_cumulative(ivs, [1] * len(ivs), prov.rpm)

    def _add_assignment_vars(self) -> None:
        now, h = self.req.now, self.horizon
        for t in self.tasks:
            s = self.m.new_int_var(now, h, f"s[{t.id}]")
            e = self.m.new_int_var(now, h, f"e[{t.id}]")
            pairs = []
            for a in self.eligible[t.id]:
                x = self.m.new_bool_var(f"x[{t.id},{a.id}]")
                d = a.est_duration_s(t)
                iv = self.m.new_optional_interval_var(s, d, e, x, f"iv[{t.id},{a.id}]")
                risk = round((1 - a.rel_for(t)) * RISK_SCALE) * t.priority
                pairs.append(_Pair(a, x, iv, d, a.est_cost_micro(t), risk))
            self.m.add_exactly_one(p.x for p in pairs)
            self.start[t.id], self.end[t.id], self.pairs[t.id] = s, e, pairs
            self.cost_expr += sum(p.cost * p.x for p in pairs)
            self.risk_expr += sum(p.risk * p.x for p in pairs)

    def _dep_end(self, dep: str) -> cp_model.IntVar | int:
        if dep in self.end:
            return self.end[dep]
        if dep in self.req.pinned:
            return max(self.req.pinned[dep].end, self.req.now + 1)
        if dep in self.req.finished_end:
            return self.req.finished_end[dep]
        raise SchedulerError(f"dependency {dep!r} is neither pending, running nor finished")

    def _add_precedence(self) -> None:
        for t in self.tasks:
            for dep in sorted(t.deps):
                self.m.add(self.start[t.id] >= self._dep_end(dep))

    def _pinned_interval(self, a: Assignment) -> cp_model.IntervalVar:
        end = max(a.end, self.req.now + 1)  # overdue tasks assumed to finish next second
        return self.m.new_fixed_size_interval_var(a.start, end - a.start, f"pin[{a.task_id}]")

    def _add_capacity(self) -> None:
        for agent in sorted(self.req.fleet.agents, key=lambda a: a.id):
            ivs = [p.interval for ps in self.pairs.values() for p in ps if p.agent.id == agent.id]
            ivs += [
                self._pinned_interval(a) for a in self.req.pinned.values() if a.agent_id == agent.id
            ]
            if ivs:
                self.m.add_cumulative(ivs, [1] * len(ivs), agent.max_concurrent)

    def _add_makespan(self) -> None:
        pinned_ends = [max(a.end, self.req.now + 1) for a in self.req.pinned.values()]
        self.m.add_max_equality(self.makespan, [self.req.now, *pinned_ends, *self.end.values()])

    def add_budget_deadline(self, relax: bool = False) -> dict[str, cp_model.IntVar]:
        """Soft families. With ``relax`` each gets a non-negative slack var, returned by name."""
        slack: dict[str, cp_model.IntVar] = {}
        budget, deadline = self.req.budget_micro, self.req.deadline_s
        if budget is not None:
            if relax:
                ub = max(0, -budget) + sum(max(p.cost for p in ps) for ps in self.pairs.values())
                slack["budget"] = self.m.new_int_var(0, ub, "slack[budget]")
            self.m.add(self.cost_expr <= budget + slack.get("budget", 0))
        if deadline is not None:
            if relax:
                slack["deadline"] = self.m.new_int_var(0, self.horizon, "slack[deadline]")
            self.m.add(self.makespan <= deadline + slack.get("deadline", 0))
        return slack

    def objective(self) -> cp_model.LinearExpr:
        w_m, w_c, w_r = self.cfg.weights
        ref_m, ref_c, ref_r = self._lower_bounds()
        c_m, c_c, c_r = (_coef(w, ref) for w, ref in ((w_m, ref_m), (w_c, ref_c), (w_r, ref_r)))
        return c_m * (self.makespan - self.req.now) + c_c * self.cost_expr + c_r * self.risk_expr

    def _lower_bounds(self) -> tuple[int, int, int]:
        earliest_end: dict[str, int] = {}

        def dep_lb(d: str) -> int:
            return earliest_end[d] if d in earliest_end else _const(self._dep_end(d))

        for t in _topo(self.tasks):
            ready = max([self.req.now, *(dep_lb(d) for d in t.deps)])
            earliest_end[t.id] = ready + min(p.duration for p in self.pairs[t.id])
        span = max(earliest_end.values(), default=self.req.now) - self.req.now
        cost = sum(min(p.cost for p in ps) for ps in self.pairs.values())
        risk = sum(min(p.risk for p in ps) for ps in self.pairs.values())
        return max(span, 1), max(cost, 1), max(risk, 1)

    def add_hints(self) -> None:
        hint = self.req.hint
        if hint is None:
            return
        for tid, pairs in self.pairs.items():
            prev = hint.assignments.get(tid)
            if prev is None:
                continue
            for p in pairs:
                self.m.add_hint(p.x, p.agent.id == prev.agent_id)
            if prev.start >= self.req.now:
                self.m.add_hint(self.start[tid], prev.start)

    def solver(self) -> cp_model.CpSolver:
        s = cp_model.CpSolver()
        s.parameters.max_deterministic_time = self.cfg.max_deterministic_time
        s.parameters.num_workers = self.cfg.num_workers
        s.parameters.interleave_search = self.cfg.interleave_search
        s.parameters.random_seed = self.cfg.random_seed
        return s

    def extract(self, s: cp_model.CpSolver, status: PlanStatus) -> Plan:
        assignments = dict(self.req.pinned)
        cost = risk = 0
        for tid, pairs in self.pairs.items():
            chosen = next(p for p in pairs if s.boolean_value(p.x))
            cost, risk = cost + chosen.cost, risk + chosen.risk
            assignments[tid] = Assignment(
                task_id=tid,
                agent_id=chosen.agent.id,
                start=s.value(self.start[tid]),
                end=s.value(self.end[tid]),
            )
        return Plan(
            assignments=dict(sorted(assignments.items())),
            status=status,
            makespan=s.value(self.makespan),
            cost_micro=cost,
            risk=risk,
            objective=round(s.objective_value),
            solve_ms=s.wall_time * 1000,
            deterministic_time=s.response_proto.deterministic_time,
        )


def _coef(weight: float, ref: int) -> int:
    if weight <= 0:
        return 0
    return max(1, round(weight * OBJECTIVE_SCALE / ref))


def _const(v: cp_model.IntVar | int) -> int:
    if isinstance(v, int):
        return v
    raise SchedulerError("internal: lower bound over a non-constant dependency")


def _topo(tasks: Sequence[TaskNode]) -> list[TaskNode]:
    """Pending tasks in dependency order (ties by id); deps outside ``tasks`` are constants."""
    ids = {t.id for t in tasks}
    remaining = {t.id: t for t in tasks}
    order: list[TaskNode] = []
    done: set[str] = set()
    while remaining:
        ready = sorted(
            tid for tid, t in remaining.items() if all(d in done or d not in ids for d in t.deps)
        )
        if not ready:
            raise SchedulerError("dependency cycle among pending tasks")
        for tid in ready:
            order.append(remaining.pop(tid))
            done.add(tid)
    return order


def _empty_plan(req: ScheduleRequest) -> Plan:
    ends = [max(a.end, req.now + 1) for a in req.pinned.values()]
    return Plan(
        assignments=dict(sorted(req.pinned.items())),
        status="OPTIMAL",
        makespan=max([req.now, *ends]),
        cost_micro=0,
        risk=0,
        objective=0,
        solve_ms=0.0,
        deterministic_time=0.0,
    )


def solve(req: ScheduleRequest, cfg: SolverConfig = SolverConfig()) -> Plan:
    """Optimal (or best-within-limit) plan for ``req``.

    Raises ``NoEligibleAgent`` before solving if a task has no feasible agent, and
    ``SchedulerError`` if no plan exists.
    """
    if not req.tasks:
        return _empty_plan(req)
    b = _Builder(req, cfg)
    b.build()
    b.add_budget_deadline()
    b.m.minimize(b.objective())
    b.add_hints()
    s = b.solver()
    status = s.solve(b.m)
    if status in _FOUND:
        name: PlanStatus = "OPTIMAL" if status == cp_model.OPTIMAL else "FEASIBLE"
        return b.extract(s, name)
    has_soft = req.budget_micro is not None or req.deadline_s is not None
    if status == cp_model.INFEASIBLE and has_soft:
        log.info("schedule infeasible; relaxing budget/deadline")
        return _solve_relaxed(req, cfg)
    raise SchedulerError(f"no plan found: solver status {s.status_name(status)}")


_FOUND = (cp_model.OPTIMAL, cp_model.FEASIBLE)


def _solve_relaxed(req: ScheduleRequest, cfg: SolverConfig) -> Plan:
    """Lexicographic relaxation: (1) minimize total slack, (2) fix it, optimize the objective.

    The families with slack > 0 after (1) are the conflicting ones.
    """
    b = _Builder(req, cfg)
    b.build()
    slack = b.add_budget_deadline(relax=True)
    # Weigh each slack against its own scale so micro-USD and seconds are comparable.
    ref_m, ref_c, _ = b._lower_bounds()
    scale = {"budget": ref_c, "deadline": ref_m}
    b.m.minimize(sum(max(1, OBJECTIVE_SCALE // scale[k]) * v for k, v in slack.items()))
    b.add_hints()
    s1 = b.solver()
    if s1.solve(b.m) not in _FOUND:
        raise SchedulerError("no plan found even after relaxing budget and deadline")
    found = {k: s1.value(v) for k, v in slack.items()}
    for k, v in slack.items():
        b.m.add(v <= found[k])
    b.m.clear_hints()  # type: ignore[no-untyped-call]  # ortools stub gap
    for ps in b.pairs.values():
        for p in ps:
            b.m.add_hint(p.x, s1.boolean_value(p.x))
    b.m.minimize(b.objective())
    s2 = b.solver()
    if s2.solve(b.m) not in _FOUND:
        raise SchedulerError("relaxed re-optimization found no plan")
    plan = b.extract(s2, "RELAXED")
    used = {k: s2.value(v) for k, v in sorted(slack.items())}
    report = InfeasibilityReport(  # conflicts and slack come from the same (returned) solve
        conflicts=tuple(k for k, v in used.items() if v > 0), slack_used=used
    )
    return plan.model_copy(
        update={"relaxation": report, "solve_ms": (s1.wall_time + s2.wall_time) * 1000}
    )
