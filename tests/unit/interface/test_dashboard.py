"""Replay dashboard: log loading, frame rendering, asciinema recording."""

import json
import logging
from pathlib import Path

import pytest
from rich.console import Console

from neuro_orch.core.models import Event, EventType, NeuroOrchError
from neuro_orch.interface.dashboard import load_events, render_frame, replay, write_events


def _events() -> list[Event]:
    return [
        Event(t=0, type=EventType.PLAN, data={"n_tasks": 3, "strategy": "s"}),
        Event(t=0, type=EventType.RESOLVE, solve_ms=12.0, data={"reason": "initial"}),
        Event(t=0, type=EventType.START, task="a", agent="A"),
        Event(t=0, type=EventType.START, task="b", agent="B"),
        Event(t=4, type=EventType.FINISH, task="a", agent="A", cost_micro=1500),
        Event(t=5, type=EventType.RATE_LIMITED, task="b", agent="B"),
        Event(t=8, type=EventType.START, task="c", agent="A"),
        Event(t=9, type=EventType.FAIL, task="c", agent="A", data={"final": False}),
    ]


def test_write_then_load_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    write_events(path, _events())
    assert load_events(path) == _events()


def test_replay_skips_truncated_line(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "run.jsonl"
    write_events(path, _events()[:2])
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"t": 3, "type": "sta')
    with caplog.at_level(logging.WARNING):
        assert len(load_events(path)) == 2
    assert "truncated" in caplog.text


def test_load_events_rejects_mid_file_corruption(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text('{"broken\n' + _events()[0].to_json() + "\n", encoding="utf-8")
    with pytest.raises(NeuroOrchError, match=":1:"):
        load_events(path)


def test_render_frame_mentions_every_agent() -> None:
    console = Console(record=True, width=120, color_system=None)
    console.print(render_frame(_events(), ["A", "B"], now=9.0))
    text = console.export_text()
    for needle in ("A", "B", "$0.0015", "429s=1", "waiting", "failed"):
        assert needle in text


def test_cast_header_valid_json(tmp_path: Path) -> None:
    cast = tmp_path / "demo.cast"
    replay(_events(), speed=1e9, record=cast, sleep=lambda _s: None, width=100, height=30)
    lines = cast.read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    assert header["version"] == 2 and header["width"] == 100
    frames = [json.loads(line) for line in lines[1:]]
    assert frames and all(f[1] == "o" for f in frames)
    assert [f[0] for f in frames] == sorted(f[0] for f in frames)
