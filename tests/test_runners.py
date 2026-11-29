"""MockEnvironment determinism and limits."""

from factories import mk_agent, mk_fleet, mk_task

from neuro_orch.models import AgentProfile, RunStatus
from neuro_orch.runners import MockEnvironment, MockStochasticRunner


def _env(*agents: AgentProfile, seed: int = 1, **kw: float) -> MockEnvironment:
    return MockEnvironment(seed, mk_fleet(*agents), **kw)


def test_crn_same_seed_same_realization() -> None:
    a, t = mk_agent("a"), mk_task("t")
    assert _env(a).request(t, a, 0, 0.0) == _env(a).request(t, a, 0, 0.0)


def test_crn_independent_of_agent_for_tokens() -> None:
    a, b, t = mk_agent("a", rel=1.0), mk_agent("b", rel=1.0, tps=10.0), mk_task("t")
    env = _env(a, b)
    ra, rb = env.request(t, a, 0, 0.0), env.request(t, b, 0, 0.0)
    assert (ra.tokens_in, ra.tokens_out) == (rb.tokens_in, rb.tokens_out)


def test_rate_limited_consumes_nothing() -> None:
    a, t = mk_agent("a", rel=1.0), mk_task("t")
    env = MockEnvironment(1, mk_fleet(a, tpm=1, rpm=10))
    r = env.request(t, a, 0, 0.0)
    assert r.status is RunStatus.RATE_LIMITED and r.duration_s == 0.5
    assert env._windows["p"].recent(0.0) == ()
    assert env._inflight == {}


def test_concurrency_429() -> None:
    a, t1, t2 = mk_agent("a", conc=1, rel=1.0), mk_task("t1"), mk_task("t2")
    env = _env(a)
    assert env.request(t1, a, 0, 0.0).status is RunStatus.OK
    assert env.request(t2, a, 0, 0.1).status is RunStatus.RATE_LIMITED
    assert env.request(t2, a, 0, 1000.0).status is RunStatus.OK


def test_context_overflow() -> None:
    a, t = mk_agent("a", ctx=10, lat=2.0), mk_task("t")
    r = _env(a).request(t, a, 0, 0.0)
    assert r.status is RunStatus.CONTEXT_OVERFLOW and r.duration_s == 2.0


def test_spawn_ids_deterministic() -> None:
    a, t = mk_agent("a", skills=("research",), rel=1.0), mk_task("r", skills=("research",))
    r = _env(a, spawn_p=1.0).request(t, a, 0, 0.0)
    assert [n.id for n in r.spawned] == ["r.fc0", "r.fc1"]
    assert all(n.skills == {"factcheck"} for n in r.spawned)


def test_failure_rate_matches_reliability() -> None:
    a = mk_agent("a", rel=0.8, conc=10**6)
    env = _env(a)
    fails = sum(
        env.request(mk_task(f"t{i}"), a, 0, 0.0).status is RunStatus.FAILED for i in range(2000)
    )
    assert abs(fails / 2000 - 0.2) < 0.03


async def test_runner_delegates() -> None:
    a, t = mk_agent("a"), mk_task("t")
    env = _env(a)
    assert await MockStochasticRunner(_env(a)).run(t, a, 0, 0.0) == env.request(t, a, 0, 0.0)
