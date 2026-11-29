import math

import pytest
from factories import mk_agent, mk_fleet, mk_task
from hypothesis import given
from hypothesis import strategies as st

from neuro_orch.core.models import TaskStatus, Workflow
from neuro_orch.core.state import EngineState, RateWindow, RunningTask, VirtualClock


def test_window_blocks_until_old_request_ages_out() -> None:
    w = RateWindow(tpm=1000, rpm=100)
    w.record(0.0, 600)
    assert not w.admits(30.0, 600)
    assert w.next_admit_time(30.0, 600) == 60.0
    assert w.admits(60.0, 600)


def test_window_rpm() -> None:
    w = RateWindow(tpm=10**9, rpm=2)
    w.record(0.0, 1)
    w.record(0.0, 1)
    assert not w.admits(1.0, 1)
    assert w.next_admit_time(1.0, 1) == 60.0


def test_next_admit_inf_when_over_tpm() -> None:
    assert RateWindow(tpm=100, rpm=10).next_admit_time(0.0, 101) == math.inf


def test_next_admit_is_now_when_free() -> None:
    assert RateWindow(tpm=100, rpm=10).next_admit_time(5.0, 50) == 5.0


def test_recent_returns_live_entries_only() -> None:
    w = RateWindow(tpm=10**6, rpm=100)
    w.record(0.0, 10)
    w.record(50.0, 20)
    assert w.recent(70.0) == ((50.0, 20),)


@given(st.lists(st.tuples(st.floats(0, 30), st.integers(1, 400)), max_size=60))
def test_window_never_exceeds_tpm_property(steps: list[tuple[float, int]]) -> None:
    w = RateWindow(tpm=1000, rpm=5)
    now, accepted = 0.0, []
    for dt, tokens in steps:
        now += dt
        if w.admits(now, tokens):
            w.record(now, tokens)
            accepted.append((now, tokens))
    for t, _ in accepted:
        live = [k for s, k in accepted if t - 60.0 < s <= t]
        assert sum(live) <= 1000
        assert len(live) <= 5


def test_virtual_clock_monotonic() -> None:
    c = VirtualClock()
    assert c.virtual and c.now() == 0.0
    c.advance_to(5.0)
    assert c.now() == 5.0
    with pytest.raises(ValueError):
        c.advance_to(4.0)


def _state() -> EngineState:
    wf = Workflow(
        id="w",
        tasks=(mk_task("b"), mk_task("a"), mk_task("c", deps=("a",)), mk_task("d", deps=("b",))),
        budget_usd=1.0,
    )
    return EngineState.initial(wf, mk_fleet(mk_agent("A", conc=2)))


def test_ready_sorted_and_dep_gated() -> None:
    s = _state()
    assert [t.id for t in s.ready()] == ["a", "b"]
    s.status["a"] = TaskStatus.DONE
    s.status["b"] = TaskStatus.RUNNING
    assert [t.id for t in s.ready()] == ["c"]


def test_slots_and_budget() -> None:
    s = _state()
    s.running["a"] = RunningTask(task_id="a", agent_id="A", start=0.0, attempt=0, est_end=3.0)
    assert s.in_flight("A") == 1
    assert s.free_slots("A") == 1
    s.spent_micro = 250_000
    assert s.remaining_budget_micro() == 750_000
    assert set(s.shadow) == {"p"}


@pytest.mark.parametrize("s", [0.01, 0.1, 0.3, 1.7, 123.456])
def test_window_entry_expires_exactly_at_next_admit_time(s: float) -> None:
    # Regression: (s + 60) - 60 < s in floats made an entry outlive its own expiry time.
    w = RateWindow(tpm=100, rpm=100)
    w.record(s, 100)
    when = w.next_admit_time(s + 1, 100)
    assert when == s + 60.0
    assert w.admits(when, 100)
