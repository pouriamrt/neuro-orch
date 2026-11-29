"""Fleet definitions."""

from neuro_orch.presets.fleets import SKILLS, benchmark_fleet, cloud_fleet, default_fleet


def test_every_skill_has_an_agent() -> None:
    fleet = default_fleet()
    for s in SKILLS:
        assert any(s in a.skills for a in fleet.agents)


def test_llama_local_is_cheap_low_context_conc1() -> None:
    fleet = default_fleet()
    a = fleet.agent("llama-local")
    assert a.usd_per_1k_in == 0 == a.usd_per_1k_out
    assert a.max_concurrent == 1
    assert a.max_context < fleet.agent("sonnet").max_context


def test_benchmark_fleet_tighter_than_default() -> None:
    d, b = default_fleet(), benchmark_fleet()
    for pid in d.providers:
        assert b.providers[pid].tpm < d.providers[pid].tpm
    assert {a.id for a in b.agents} == {a.id for a in d.agents}


def test_cloud_fleet_has_no_local_agents_and_covers_every_skill() -> None:
    fleet = cloud_fleet()
    assert {a.provider for a in fleet.agents} == {"anthropic", "openai"}
    assert set(fleet.providers) == {"anthropic", "openai"}
    for s in SKILLS:
        assert any(s in a.skills for a in fleet.agents)
