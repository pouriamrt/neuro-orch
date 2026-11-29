"""Public solve entry point, including lexicographic relaxation of budget/deadline."""

from __future__ import annotations

import logging

from ortools.sat.python import cp_model

from neuro_orch.core.models import (
    InfeasibilityReport,
    Plan,
    PlanStatus,
    SchedulerError,
)
from neuro_orch.scheduling.builder import OBJECTIVE_SCALE, _Builder
from neuro_orch.scheduling.request import ScheduleRequest, SolverConfig

log = logging.getLogger(__name__)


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
        if cfg.overspend_penalty is not None:
            return _solve_priced(req, cfg, cfg.overspend_penalty)
        return _solve_relaxed(req, cfg)
    raise SchedulerError(f"no plan found: solver status {s.status_name(status)}")


_FOUND = (cp_model.OPTIMAL, cp_model.FEASIBLE)


def _solve_priced(req: ScheduleRequest, cfg: SolverConfig, penalty: float) -> Plan:
    """One solve: slack is allowed, each unit charged ``penalty`` x the matching coefficient.

    The charge comes on top of the objective's own cost/makespan terms. Slack used is computed
    from the returned plan, so a time-limited (FEASIBLE) solve cannot report inflated slack.
    """
    b = _Builder(req, cfg)
    b.build()
    slack = b.add_budget_deadline(relax=True)
    c_m, c_c, _ = b.coefficients()
    price = {"budget": c_c, "deadline": c_m}
    charge = sum(max(1, round(penalty * price[k])) * v for k, v in slack.items())
    b.m.minimize(b.objective() + charge)
    b.add_hints()
    s = b.solver()
    if (st := s.solve(b.m)) not in _FOUND:
        raise SchedulerError(f"priced relaxed solve found no plan: {s.status_name(st)}")
    plan = b.extract(s, "RELAXED")
    over = {
        "budget": plan.cost_micro - (req.budget_micro or 0),
        "deadline": plan.makespan - (req.deadline_s or 0),
    }
    used = {k: max(0, over[k]) for k in sorted(slack)}
    report = InfeasibilityReport(
        conflicts=tuple(k for k, v in used.items() if v > 0), slack_used=used
    )
    return plan.model_copy(update={"relaxation": report})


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
    if (st1 := s1.solve(b.m)) not in _FOUND:
        raise SchedulerError(f"relaxed solve found no plan: {s1.status_name(st1)}")
    found = {k: s1.value(v) for k, v in slack.items()}
    for k, v in slack.items():
        b.m.add(v <= found[k])
    b.m.clear_hints()  # type: ignore[no-untyped-call]  # ortools stub gap
    for ps in b.pairs.values():
        for p in ps:
            b.m.add_hint(p.x, s1.boolean_value(p.x))
    b.m.minimize(b.objective())
    s2 = b.solver()
    if (st2 := s2.solve(b.m)) not in _FOUND:
        raise SchedulerError(f"relaxed re-optimization found no plan: {s2.status_name(st2)}")
    plan = b.extract(s2, "RELAXED")
    used = {k: s2.value(v) for k, v in sorted(slack.items())}
    report = InfeasibilityReport(  # conflicts and slack come from the same (returned) solve
        conflicts=tuple(k for k, v in used.items() if v > 0), slack_used=used
    )
    return plan.model_copy(
        update={"relaxation": report, "solve_ms": (s1.wall_time + s2.wall_time) * 1000}
    )
