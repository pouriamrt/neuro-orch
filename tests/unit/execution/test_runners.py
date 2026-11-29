"""MockEnvironment determinism and limits."""

import litellm
import litellm.exceptions
import pytest
from factories import mk_agent, mk_fleet, mk_task

from neuro_orch.core.models import AgentProfile, NeuroOrchError, RunStatus
from neuro_orch.execution.runners import LiteLLMRunner, MockEnvironment, MockStochasticRunner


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
    a = mk_agent("a", rel=1.0)
    env = MockEnvironment(1, mk_fleet(a, tpm=250, rpm=10), sigma=0.0)  # 200 tokens per task
    assert env.request(mk_task("t1"), a, 0, 0.0).status is RunStatus.OK
    r = env.request(mk_task("t2"), a, 0, 0.0)  # 200 + 200 > 250 within the window
    assert r.status is RunStatus.RATE_LIMITED and r.duration_s == 0.5
    assert (r.tokens_in, r.tokens_out) == (0, 0)
    assert len(env._windows["p"].recent(0.0)) == 1
    assert len(env._inflight["a"]) == 1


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


class _Usage:
    prompt_tokens = 11
    completion_tokens = 7


class _Resp:
    usage = _Usage()


async def test_maps_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, object] = {}

    async def fake(**kw: object) -> _Resp:
        calls.update(kw)
        return _Resp()

    monkeypatch.setattr(litellm, "acompletion", fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    a, t = mk_agent("a", provider="anthropic"), mk_task("t", est_out=50)
    r = await LiteLLMRunner().run(t, a, 0, 0.0)
    assert (r.status, r.tokens_in, r.tokens_out) == (RunStatus.OK, 11, 7)
    assert calls["model"] == "mock/a"
    assert calls["max_tokens"] == 256  # floor: 3 x 50 estimated output is below the minimum


async def test_maps_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake(**kw: object) -> _Resp:
        raise litellm.exceptions.RateLimitError("slow down", "anthropic", "m")

    monkeypatch.setattr(litellm, "acompletion", fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    r = await LiteLLMRunner().run(mk_task("t"), mk_agent("a", provider="anthropic"), 0, 0.0)
    assert r.status is RunStatus.RATE_LIMITED


async def test_maps_context_and_other_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    errs: list[Exception] = [
        litellm.exceptions.ContextWindowExceededError("big", "m", "anthropic"),
        litellm.exceptions.APIError(500, "boom", "anthropic", "m"),
    ]

    async def fake(**kw: object) -> _Resp:
        raise errs.pop(0)

    monkeypatch.setattr(litellm, "acompletion", fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    run = LiteLLMRunner().run
    a, t = mk_agent("a", provider="anthropic"), mk_task("t")
    assert (await run(t, a, 0, 0.0)).status is RunStatus.CONTEXT_OVERFLOW
    assert (await run(t, a, 0, 0.0)).status is RunStatus.FAILED


async def test_missing_key_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(NeuroOrchError, match="OPENAI_API_KEY"):
        await LiteLLMRunner().run(mk_task("t"), mk_agent("a", provider="openai"), 0, 0.0)


def test_request_larger_than_tpm_fails_instead_of_429_forever() -> None:
    # Regression: an always-429 request reused the same draw on every retry and livelocked.
    agent = mk_agent("A", ctx=10**7)
    env = MockEnvironment(seed=4, fleet=mk_fleet(agent, tpm=1000), sigma=0.0)
    res = env.request(mk_task("big", est_in=900, est_out=900), agent, 0, 0.0)
    assert res.status is RunStatus.FAILED
    assert (res.tokens_in, res.tokens_out) == (0, 0)


def test_rejected_requests_bill_nothing() -> None:
    agent = mk_agent("A", ctx=50, conc=1)
    env = MockEnvironment(seed=1, fleet=mk_fleet(agent), sigma=0.0)
    res = env.request(mk_task("t", est_in=100, est_out=100), agent, 0, 0.0)
    assert res.status is RunStatus.CONTEXT_OVERFLOW
    assert (res.tokens_in, res.tokens_out) == (0, 0)


def test_litellm_preflight_names_missing_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    fleet = mk_fleet(mk_agent("c", provider="anthropic"), mk_agent("g", provider="openai"))
    with pytest.raises(NeuroOrchError, match="ANTHROPIC_API_KEY") as exc:
        LiteLLMRunner.preflight(fleet)
    assert "OPENAI" not in str(exc.value)


class _Msg:
    content = "the generated text"


class _Choice:
    message = _Msg()


class _RespWithText(_Resp):
    choices = (_Choice(),)


async def test_prompt_carries_parent_outputs_and_target_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: dict[str, object] = {}

    async def fake(**kw: object) -> _RespWithText:
        sent.update(kw)
        return _RespWithText()

    monkeypatch.setattr(litellm, "acompletion", fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    task = mk_task("draft", deps=("research",), est_out=800)
    res = await LiteLLMRunner(goal="EV battery report").run(
        task, mk_agent("a", provider="anthropic"), 0, 0.0, context={"research": "LFP is cheap."}
    )
    prompt = sent["messages"][0]["content"]  # type: ignore[index]
    assert "LFP is cheap." in prompt and "research" in prompt
    assert "under 600 words" in prompt  # 800 tokens ~ 600 words, as a hard limit
    assert "EV battery report" in prompt
    assert res.output == "the generated text"


async def test_long_parent_output_is_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, object] = {}

    async def fake(**kw: object) -> _RespWithText:
        sent.update(kw)
        return _RespWithText()

    monkeypatch.setattr(litellm, "acompletion", fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    huge = "x" * 50_000
    await LiteLLMRunner().run(
        mk_task("t", deps=("p",)), mk_agent("a", provider="anthropic"), 0, 0.0, context={"p": huge}
    )
    prompt = sent["messages"][0]["content"]  # type: ignore[index]
    assert len(prompt) < 20_000 and "[truncated]" in prompt


async def test_low_reasoning_effort_and_truncation_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, object] = {}

    class _Cut(_RespWithText):
        class _C:
            message = _Msg()
            finish_reason = "length"

        choices = (_C(),)

    async def fake(**kw: object) -> _Cut:
        sent.update(kw)
        return _Cut()

    monkeypatch.setattr(litellm, "acompletion", fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    res = await LiteLLMRunner().run(mk_task("t"), mk_agent("a", provider="anthropic"), 0, 0.0)
    assert sent["reasoning_effort"] == "low" and sent["drop_params"] is True  # mock/a: default path
    assert res.truncated is True


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-haiku-5-5", {"thinking": {"type": "disabled"}}),
        ("claude-sonnet-5-5", {"thinking": {"type": "between_tools"}}),
        ("claude-opus-5-5", {"reasoning_effort": "low"}),
        ("claude-fable-5-2", {"reasoning_effort": "low"}),
        ("claude-sonnet-4-6", {}),  # older Claude: leave thinking at the API default (off)
        ("gpt-4o-mini", {"reasoning_effort": "low"}),  # dropped by litellm for non-reasoning models
    ],
)
def test_thinking_settings_per_model(model: str, expected: dict[str, object]) -> None:
    from neuro_orch.execution.runners.litellm_runner import thinking_params

    assert thinking_params(model) == expected


async def test_reasoning_tokens_recorded_and_opus_gets_headroom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: dict[str, object] = {}

    class _Details:
        reasoning_tokens = 40

    class _U:
        prompt_tokens, completion_tokens, completion_tokens_details = 5, 90, _Details()

    class _R(_RespWithText):
        usage = _U()

    async def fake(**kw: object) -> _R:
        sent.update(kw)
        return _R()

    monkeypatch.setattr(litellm, "acompletion", fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    opus = mk_agent("o", provider="anthropic").model_copy(update={"model": "claude-opus-5-5"})
    res = await LiteLLMRunner().run(mk_task("t", est_out=500), opus, 0, 0.0)
    assert res.reasoning_tokens == 40
    assert sent["max_tokens"] == 3 * 500 + 1024  # thinking cannot be disabled on Opus 5.5


def test_fable_also_gets_thinking_headroom() -> None:
    from neuro_orch.execution.runners.litellm_runner import needs_thinking_headroom

    assert needs_thinking_headroom("claude-fable-5-2") and needs_thinking_headroom(
        "claude-opus-5-5"
    )
    assert not needs_thinking_headroom("claude-haiku-5-5")


async def test_context_cap_holds_with_many_parents(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, object] = {}

    async def fake(**kw: object) -> _RespWithText:
        sent.update(kw)
        return _RespWithText()

    monkeypatch.setattr(litellm, "acompletion", fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    parents = {f"p{i:02d}": "y" * 5000 for i in range(40)}
    task = mk_task("t", deps=tuple(parents))
    await LiteLLMRunner().run(task, mk_agent("a", provider="anthropic"), 0, 0.0, context=parents)
    prompt = sent["messages"][0]["content"]  # type: ignore[index]
    assert len(prompt) < 16_000 + 2_000  # upstream budget plus fixed instructions and headers
