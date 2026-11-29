"""CP-SAT scheduler: hard constraints, objective trade-offs, pins/re-solve, determinism."""

import random
from dataclasses import replace

import pytest
from factories import mk_agent, mk_fleet, mk_task

from neuro_orch.core.models import Assignment, Fleet, NoEligibleAgent, Plan, TaskNode
from neuro_orch.scheduling import ScheduleRequest, SolverConfig, eligible_agents, solve

MAKESPAN_ONLY = SolverConfig(weights=(1.0, 0.0, 0.0))


def _overlap_at(plan: Plan, agent_id: str, t: int) -> int:
    return sum(
        1 for a in plan.assignments.values() if a.agent_id == agent_id and a.start <= t < a.end
    )


def test_precedence() -> None:
    req = ScheduleRequest(
        tasks=(mk_task("a"), mk_task("b", deps=("a",))),
        fleet=mk_fleet(mk_agent("A", conc=2)),
    )
    p = solve(req)
    assert p.assignments["b"].start >= p.assignments["a"].end
    assert p.status == "OPTIMAL"


def test_context_margin_excludes_small_agent() -> None:
    t = mk_task("t", est_in=300, est_out=300)  # 600 * 1.2 = 720 > 700
    fleet = mk_fleet(mk_agent("big", ctx=1000), mk_agent("small", ctx=700))
    assert [a.id for a in eligible_agents(t, fleet)] == ["big"]
    assert solve(ScheduleRequest(tasks=(t,), fleet=fleet)).assignments["t"].agent_id == "big"


def test_no_eligible_agent_raises() -> None:
    req = ScheduleRequest(tasks=(mk_task("v", skills=("vision",)),), fleet=mk_fleet(mk_agent("A")))
    with pytest.raises(NoEligibleAgent) as exc:
        solve(req)
    assert exc.value.task_id == "v"
    assert any("vision" in r for r in exc.value.reasons)


def test_reliability_threshold() -> None:
    fleet = mk_fleet(mk_agent("bad", rel=0.8, tps=1000.0), mk_agent("good", rel=0.95))
    p = solve(ScheduleRequest(tasks=(mk_task("t", min_rel=0.9),), fleet=fleet))
    assert p.assignments["t"].agent_id == "good"


def test_concurrency_cap() -> None:
    agent = mk_agent("A", conc=2)
    tasks = tuple(mk_task(f"t{i}") for i in range(3))
    p = solve(ScheduleRequest(tasks=tasks, fleet=mk_fleet(agent)))
    d = agent.est_duration_s(tasks[0])
    assert max(_overlap_at(p, "A", t) for t in range(p.makespan + 1)) == 2
    assert p.makespan == 2 * d


def _fast_slow() -> tuple[TaskNode, ...]:
    return (mk_task("t"),)


def test_budget_forces_cheaper_agent() -> None:
    fleet = mk_fleet(
        mk_agent("fast", tps=100.0, cin=0.01, cout=0.02),  # 3000 micro
        mk_agent("slow", tps=10.0, cin=0.001, cout=0.002),  # 300 micro
    )
    p = solve(ScheduleRequest(tasks=_fast_slow(), fleet=fleet, budget_micro=1000), MAKESPAN_ONLY)
    assert p.assignments["t"].agent_id == "slow"
    assert p.cost_micro == 300


def test_no_budget_prefers_fast_with_makespan_weight() -> None:
    fleet = mk_fleet(
        mk_agent("fast", tps=100.0, cin=0.01, cout=0.02),
        mk_agent("slow", tps=10.0, cin=0.001, cout=0.002),
    )
    p = solve(ScheduleRequest(tasks=_fast_slow(), fleet=fleet), MAKESPAN_ONLY)
    assert p.assignments["t"].agent_id == "fast"


def test_cost_weight_prefers_cheap() -> None:
    fleet = mk_fleet(
        mk_agent("fast", tps=100.0, cin=0.01, cout=0.02),
        mk_agent("slow", tps=10.0, cin=0.001, cout=0.002),
    )
    p = solve(ScheduleRequest(tasks=_fast_slow(), fleet=fleet), SolverConfig(weights=(0, 1, 0)))
    assert p.assignments["t"].agent_id == "slow"


def test_pinned_respected() -> None:
    pinned = Assignment(task_id="p", agent_id="A", start=0, end=50)
    req = ScheduleRequest(
        tasks=(mk_task("q", deps=("p",)),),
        fleet=mk_fleet(mk_agent("A")),
        now=10,
        pinned={"p": pinned},
    )
    p = solve(req)
    assert p.assignments["p"] == pinned
    assert p.assignments["q"].start >= 50


def test_pinned_occupies_concurrency() -> None:
    req = ScheduleRequest(
        tasks=(mk_task("q"),),
        fleet=mk_fleet(mk_agent("A", conc=1)),
        now=10,
        pinned={"p": Assignment(task_id="p", agent_id="A", start=0, end=50)},
    )
    assert solve(req).assignments["q"].start >= 50


def test_overdue_pinned_task_not_infeasible() -> None:
    req = ScheduleRequest(
        tasks=(mk_task("q", deps=("p",)),),
        fleet=mk_fleet(mk_agent("A")),
        now=10,
        pinned={"p": Assignment(task_id="p", agent_id="A", start=0, end=5)},
    )
    p = solve(req)
    assert p.status != "RELAXED"
    assert p.assignments["q"].start >= 11


def test_resolve_with_spawned_children() -> None:
    tasks = (
        mk_task("r.fc0", deps=("r",)),
        mk_task("r.fc1", deps=("r",)),
        mk_task("c", deps=("r", "r.fc0", "r.fc1")),
    )
    req = ScheduleRequest(
        tasks=tasks, fleet=mk_fleet(mk_agent("A")), now=20, finished_end={"r": 20}
    )
    a = solve(req).assignments
    assert a["r.fc0"].start >= 20
    assert a["c"].start >= max(a["r.fc0"].end, a["r.fc1"].end)


def _random_request(seed: int, n: int = 25) -> ScheduleRequest:
    rng = random.Random(seed)
    agents = tuple(
        mk_agent(f"A{i}", conc=rng.randint(1, 3), tps=rng.uniform(10, 80), cin=rng.uniform(0, 0.01))
        for i in range(4)
    )
    tasks = []
    for i in range(n):
        deps = rng.sample([t.id for t in tasks], k=min(len(tasks), rng.randint(0, 2)))
        tasks.append(mk_task(f"t{i:02d}", deps=sorted(deps), est_out=rng.randint(50, 800)))
    return ScheduleRequest(tasks=tuple(tasks), fleet=mk_fleet(*agents))


def test_deterministic() -> None:
    req = _random_request(3)
    assert solve(req).assignments == solve(req).assignments


def test_hint_accepted() -> None:
    req = _random_request(4)
    p1 = solve(req)
    p2 = solve(replace(req, hint=p1))
    assert p2.objective <= p1.objective


def test_empty_request() -> None:
    p = solve(ScheduleRequest(tasks=(), fleet=mk_fleet(mk_agent("A")), now=7))
    assert p.assignments == {}
    assert p.makespan == 7


def _two_agents_one_provider(tpm: int = 10**9, rpm: int = 10**6) -> Fleet:
    return mk_fleet(mk_agent("A"), mk_agent("B"), mk_agent("C"), tpm=tpm, rpm=rpm)


def test_tpm_window_spaces_requests() -> None:
    tasks = (mk_task("a", est_in=300, est_out=300), mk_task("b", est_in=300, est_out=300))
    p = solve(ScheduleRequest(tasks=tasks, fleet=_two_agents_one_provider(tpm=1000)))
    assert abs(p.assignments["a"].start - p.assignments["b"].start) >= 60


def test_rpm_window() -> None:
    tasks = tuple(mk_task(f"t{i}", est_in=1, est_out=1) for i in range(3))
    p = solve(ScheduleRequest(tasks=tasks, fleet=_two_agents_one_provider(rpm=2)))
    starts = sorted(a.start for a in p.assignments.values())
    assert starts[2] - starts[0] >= 60


def test_carried_window_delays_start() -> None:
    req = ScheduleRequest(
        tasks=(mk_task("t", est_in=300, est_out=300),),
        fleet=_two_agents_one_provider(tpm=1000),
        now=100,
        carried={"p": ((70, 600),)},
    )
    assert solve(req).assignments["t"].start >= 130


def test_task_over_tpm_ineligible() -> None:
    req = ScheduleRequest(
        tasks=(mk_task("t", est_in=300, est_out=300),), fleet=_two_agents_one_provider(tpm=500)
    )
    with pytest.raises(NoEligibleAgent) as exc:
        solve(req)
    assert any("tpm" in r for r in exc.value.reasons)


def _cheap_fleet() -> Fleet:
    return mk_fleet(mk_agent("A", lat=0.0, tps=10.0, cin=0.001, cout=0.002))  # 300 micro, 10 s


def test_budget_infeasible_relaxes() -> None:
    req = ScheduleRequest(
        tasks=(mk_task("a"), mk_task("b")), fleet=_cheap_fleet(), budget_micro=600 - 500
    )
    p = solve(req)
    assert p.status == "RELAXED"
    assert p.relaxation is not None
    assert p.relaxation.conflicts == ("budget",)
    assert p.relaxation.slack_used["budget"] == 500
    assert set(p.assignments) == {"a", "b"}


def test_deadline_infeasible_relaxes() -> None:
    chain = (mk_task("a"), mk_task("b", deps=("a",)), mk_task("c", deps=("b",)))
    p = solve(ScheduleRequest(tasks=chain, fleet=_cheap_fleet(), deadline_s=20))
    assert p.relaxation is not None
    assert "deadline" in p.relaxation.conflicts
    assert p.relaxation.slack_used["deadline"] == 10
    assert p.makespan == 30


def test_both_infeasible_names_both() -> None:
    chain = (mk_task("a"), mk_task("b", deps=("a",)))
    p = solve(ScheduleRequest(tasks=chain, fleet=_cheap_fleet(), budget_micro=0, deadline_s=5))
    assert p.relaxation is not None
    assert p.relaxation.conflicts == ("budget", "deadline")


def test_feasible_budget_is_not_relaxed() -> None:
    p = solve(ScheduleRequest(tasks=(mk_task("a"),), fleet=_cheap_fleet(), budget_micro=300))
    assert p.status != "RELAXED"
    assert p.relaxation is None


def _slow_cheap_fast_dear() -> Fleet:
    # "slow": 100 s for 300 micro-USD; "fast": 1 s for 600 micro-USD.
    return mk_fleet(
        mk_agent("slow", lat=0.0, tps=1.0, cin=0.001, cout=0.002),
        mk_agent("fast", lat=0.0, tps=100.0, cin=0.002, cout=0.004),
    )


def test_lexicographic_relaxation_overspends_least() -> None:
    req = ScheduleRequest(tasks=(mk_task("a"),), fleet=_slow_cheap_fast_dear(), budget_micro=100)
    p = solve(req)
    assert p.assignments["a"].agent_id == "slow"
    assert p.relaxation is not None and p.relaxation.slack_used["budget"] == 200


def test_priced_relaxation_trades_overspend_for_time() -> None:
    req = ScheduleRequest(tasks=(mk_task("a"),), fleet=_slow_cheap_fast_dear(), budget_micro=100)
    p = solve(req, SolverConfig(overspend_penalty=0.0))
    assert p.status == "RELAXED"
    assert p.assignments["a"].agent_id == "fast"
    # Slack is the true overspend of the chosen plan, not an arbitrary value above it.
    assert p.relaxation is not None and p.relaxation.slack_used["budget"] == 500
    assert p.relaxation.conflicts == ("budget",)


def test_high_overspend_penalty_matches_lexicographic() -> None:
    req = ScheduleRequest(tasks=(mk_task("a"),), fleet=_slow_cheap_fast_dear(), budget_micro=100)
    p = solve(req, SolverConfig(overspend_penalty=1000.0))
    assert p.assignments["a"].agent_id == "slow"
    assert p.relaxation is not None and p.relaxation.slack_used["budget"] == 200


def test_overspend_penalty_ignored_when_feasible() -> None:
    req = ScheduleRequest(tasks=(mk_task("a"),), fleet=_slow_cheap_fast_dear(), budget_micro=600)
    p = solve(req, SolverConfig(overspend_penalty=0.0))
    assert p.relaxation is None


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_invalid_overspend_penalty_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="overspend_penalty"):
        SolverConfig(overspend_penalty=bad)


def test_paid_cost_ref_mixed_free_only_task() -> None:
    # "a" can only use the free agent; "b" can use either. Only "b" counts toward the reference.
    fleet = mk_fleet(
        mk_agent("free", skills=("x", "y"), lat=0.0, tps=1.0, cin=0.0, cout=0.0),
        mk_agent("paid", skills=("x",), lat=0.0, tps=10.0, cin=0.001, cout=0.002),
    )
    tasks = (mk_task("a", skills=("y",), est_out=1), mk_task("b"))  # "a" takes 1 s
    p = solve(ScheduleRequest(tasks=tasks, fleet=fleet), SolverConfig(cost_ref="paid"))
    assert p.assignments["a"].agent_id == "free"
    assert p.assignments["b"].agent_id == "paid"


def _free_slow_paid_fast() -> Fleet:
    # "free": 100 s at no cost; "paid": 10 s for 300 micro-USD.
    return mk_fleet(
        mk_agent("free", lat=0.0, tps=1.0, cin=0.0, cout=0.0),
        mk_agent("paid", lat=0.0, tps=10.0, cin=0.001, cout=0.002),
    )


def test_lb_cost_ref_collapses_when_free_agent_exists() -> None:
    # v0.1 behaviour: cheapest plan costs 0, the reference floors at 1 micro-USD, cost dominates.
    p = solve(ScheduleRequest(tasks=(mk_task("a"),), fleet=_free_slow_paid_fast()))
    assert p.assignments["a"].agent_id == "free"


def test_paid_cost_ref_keeps_cost_and_time_comparable() -> None:
    req = ScheduleRequest(tasks=(mk_task("a"),), fleet=_free_slow_paid_fast())
    p = solve(req, SolverConfig(cost_ref="paid"))
    assert p.assignments["a"].agent_id == "paid"  # 10x faster for its own reference cost


def test_paid_cost_ref_all_free_fleet() -> None:
    fleet = mk_fleet(mk_agent("free", cin=0.0, cout=0.0))
    p = solve(ScheduleRequest(tasks=(mk_task("a"),), fleet=fleet), SolverConfig(cost_ref="paid"))
    assert p.assignments["a"].agent_id == "free" and p.cost_micro == 0
