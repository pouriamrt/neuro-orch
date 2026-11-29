"""Default and benchmark agent fleets."""

from __future__ import annotations

from neuro_orch.core.models import AgentProfile, Fleet, Provider
from neuro_orch.presets.calibration import apply_calibration, load_calibration

SKILLS: tuple[str, ...] = ("research", "code", "math", "writing", "factcheck", "summarize")

_ALL = {"research", "code", "math", "writing", "factcheck", "summarize"}


def _rel(**kw: float) -> dict[str, float]:
    return dict(sorted(kw.items()))


# prices as of 2026-11, configurable
# Speeds below are assumptions; measured ones from calibration.json replace them (see below).
_ASSUMED_AGENTS: tuple[AgentProfile, ...] = (
    AgentProfile(
        id="opus",
        model="claude-opus-5-5",
        provider="anthropic",
        skills=frozenset(_ALL),
        reliability=_rel(
            research=0.97, code=0.98, math=0.97, writing=0.96, factcheck=0.96, summarize=0.97
        ),
        max_context=200_000,
        max_concurrent=8,
        tokens_per_sec=40.0,
        base_latency_s=2.0,
        usd_per_1k_in=0.004,
        usd_per_1k_out=0.020,
    ),
    AgentProfile(
        id="sonnet",
        model="claude-sonnet-5-5",
        provider="anthropic",
        skills=frozenset(_ALL),
        reliability=_rel(
            research=0.93, code=0.95, math=0.92, writing=0.94, factcheck=0.93, summarize=0.95
        ),
        max_context=200_000,
        max_concurrent=8,
        tokens_per_sec=70.0,
        base_latency_s=1.2,
        usd_per_1k_in=0.002,
        usd_per_1k_out=0.010,
    ),
    AgentProfile(
        id="haiku",
        model="claude-haiku-5-5",
        provider="anthropic",
        skills=frozenset({"research", "writing", "factcheck", "summarize"}),
        reliability=_rel(research=0.80, writing=0.85, factcheck=0.85, summarize=0.90),
        max_context=200_000,
        max_concurrent=16,
        tokens_per_sec=150.0,
        base_latency_s=0.5,
        usd_per_1k_in=0.0001,
        usd_per_1k_out=0.0005,
    ),
    AgentProfile(
        id="gpt-mini",
        model="gpt-4o-mini",
        provider="openai",
        skills=frozenset({"code", "math", "writing", "factcheck", "summarize"}),
        reliability=_rel(code=0.85, math=0.82, writing=0.85, factcheck=0.80, summarize=0.88),
        max_context=128_000,
        max_concurrent=12,
        tokens_per_sec=110.0,
        base_latency_s=0.6,
        usd_per_1k_in=0.00015,
        usd_per_1k_out=0.0006,
    ),
    AgentProfile(
        id="llama-local",
        model="ollama/llama3",
        provider="local",
        skills=frozenset({"writing", "factcheck", "summarize"}),
        reliability=_rel(writing=0.70, factcheck=0.65, summarize=0.75),
        max_context=8_000,
        max_concurrent=1,
        tokens_per_sec=25.0,
        base_latency_s=0.3,
        usd_per_1k_in=0.0,
        usd_per_1k_out=0.0,
    ),
)

_DEFAULT_LIMITS = {
    "anthropic": (400_000, 1_000),
    "openai": (2_000_000, 5_000),
    "local": (10**9, 10**6),
}
# Tight enough that TPM/RPM/concurrency bind on 15-40 task DAGs; tuned in Task 22.
_BENCH_LIMITS = {
    "anthropic": (40_000, 30),
    "openai": (60_000, 40),
    "local": (10**8, 10**5),
}
_BENCH_CONC = {"opus": 2, "sonnet": 3, "haiku": 4, "gpt-mini": 3, "llama-local": 1}


# Measured latency/throughput (`neuro-orch calibrate`) override the assumed speeds above.
_DEFAULT_AGENTS = apply_calibration(_ASSUMED_AGENTS, load_calibration())


def _providers(limits: dict[str, tuple[int, int]]) -> dict[str, Provider]:
    return {p: Provider(id=p, tpm=t, rpm=r) for p, (t, r) in sorted(limits.items())}


def default_fleet() -> Fleet:
    return Fleet(agents=_DEFAULT_AGENTS, providers=_providers(_DEFAULT_LIMITS))


def benchmark_fleet() -> Fleet:
    agents = tuple(
        a.model_copy(update={"max_concurrent": _BENCH_CONC[a.id]}) for a in _DEFAULT_AGENTS
    )
    return Fleet(agents=agents, providers=_providers(_BENCH_LIMITS))


def cloud_fleet() -> Fleet:
    """The default fleet without local models: for live runs on machines with no Ollama/GPU."""
    agents = tuple(a for a in _DEFAULT_AGENTS if a.provider != "local")
    used = {a.provider for a in agents}
    return Fleet(
        agents=agents, providers=_providers({k: v for k, v in _DEFAULT_LIMITS.items() if k in used})
    )
