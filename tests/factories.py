"""Small object factories shared by the test suite."""

from collections.abc import Iterable

from neuro_orch.core.models import AgentProfile, Fleet, Provider, TaskNode


def mk_task(
    id: str,
    *,
    deps: Iterable[str] = (),
    skills: Iterable[str] = ("x",),
    est_in: int = 100,
    est_out: int = 100,
    priority: int = 1,
    min_rel: float = 0.0,
) -> TaskNode:
    return TaskNode(
        id=id,
        name=id,
        skills=frozenset(skills),
        est_in=est_in,
        est_out=est_out,
        deps=tuple(deps),
        priority=priority,
        min_reliability=min_rel,
    )


def mk_agent(
    id: str,
    *,
    provider: str = "p",
    skills: Iterable[str] = ("x",),
    rel: float | dict[str, float] = 0.95,
    ctx: int = 10_000,
    conc: int = 4,
    tps: float = 50.0,
    lat: float = 1.0,
    cin: float = 0.001,
    cout: float = 0.002,
) -> AgentProfile:
    skill_set = frozenset(skills)
    reliability = rel if isinstance(rel, dict) else dict.fromkeys(sorted(skill_set), rel)
    return AgentProfile(
        id=id,
        model=f"mock/{id}",
        provider=provider,
        skills=skill_set,
        reliability=reliability,
        max_context=ctx,
        max_concurrent=conc,
        tokens_per_sec=tps,
        base_latency_s=lat,
        usd_per_1k_in=cin,
        usd_per_1k_out=cout,
    )


def mk_fleet(
    *agents: AgentProfile,
    tpm: int = 10**9,
    rpm: int = 10**6,
    providers: dict[str, Provider] | None = None,
) -> Fleet:
    if providers is None:
        names = sorted({a.provider for a in agents})
        providers = {n: Provider(id=n, tpm=tpm, rpm=rpm) for n in names}
    return Fleet(agents=tuple(agents), providers=providers)
