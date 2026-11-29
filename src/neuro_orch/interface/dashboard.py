"""Replay dashboard: renders a recorded event log as a live terminal view (and an asciinema cast).

The dashboard never runs a workflow; it replays the log, so a README recording shows exactly the
run behind the published numbers.
"""

from __future__ import annotations

import io
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, cast

from pydantic import ValidationError
from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from neuro_orch.core.models import MICRO_PER_USD, Event, EventType, NeuroOrchError

log = logging.getLogger(__name__)

SPARK = "▁▂▃▄▅▆▇█"
MAX_TASK_ROWS = 18
_STATUS_STYLE = {"running": "yellow", "done": "green", "failed": "red", "waiting": "magenta"}


def write_events(path: Path, events: Sequence[Event]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(e.to_json() + "\n" for e in events), encoding="utf-8")


def load_events(path: Path) -> list[Event]:
    """Parse a JSONL event log; a truncated *last* line (crash mid-write) is skipped, warned."""
    lines = path.read_text(encoding="utf-8").splitlines()
    events: list[Event] = []
    for i, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            events.append(Event.from_json(line))
        except ValidationError as exc:
            if i == len(lines):
                log.warning("skipping truncated last line %d of %s", i, path)
                continue
            raise NeuroOrchError(f"{path}:{i}: corrupt event line") from exc
    return events


@dataclass
class _View:
    status: dict[str, str] = field(default_factory=dict)
    agent_of: dict[str, str] = field(default_factory=dict)
    bars: dict[str, list[tuple[float, float | None, str]]] = field(default_factory=dict)
    cost_micro: int = 0
    n_429: int = 0
    n_tasks: int = 0
    solve_ms: list[float] = field(default_factory=list)
    strategy: str = ""


def _fold(events: Sequence[Event]) -> _View:
    v = _View()
    for e in events:
        v.cost_micro += e.cost_micro
        if e.type is EventType.PLAN:
            v.n_tasks, v.strategy = int(e.data.get("n_tasks", 0)), str(e.data.get("strategy", ""))
        elif e.type is EventType.RESOLVE and e.solve_ms is not None:
            v.solve_ms.append(e.solve_ms)
        elif e.type is EventType.SPAWN:
            v.n_tasks += len(e.data.get("children", []))
        if e.task is None or e.agent is None:
            continue
        if e.type is EventType.START:
            v.status[e.task], v.agent_of[e.task] = "running", e.agent
            v.bars.setdefault(e.agent, []).append((e.t, None, e.task))
        elif e.type in (EventType.FINISH, EventType.FAIL, EventType.OOM, EventType.RATE_LIMITED):
            _close_bar(v, e)
    return v


def _close_bar(v: _View, e: Event) -> None:
    assert e.task is not None and e.agent is not None
    outcome = {EventType.FINISH: "done", EventType.RATE_LIMITED: "waiting"}.get(e.type, "failed")
    if e.type is EventType.RATE_LIMITED:
        v.n_429 += 1
    v.status[e.task] = outcome
    bars = v.bars.get(e.agent, [])
    for i in range(len(bars) - 1, -1, -1):
        start, end, task = bars[i]
        if task == e.task and end is None:
            bars[i] = (start, e.t, outcome)
            break


def _gantt(v: _View, agents: Sequence[str], now: float, width: int) -> Table:
    table = Table(title="Agent timeline", expand=True, show_header=False, box=None)
    table.add_column("agent", style="bold", no_wrap=True)
    table.add_column("timeline", no_wrap=True)
    scale = width / max(now, 1.0)
    for agent in agents:
        cells = [" "] * width
        styles = [""] * width
        for start, end, outcome in v.bars.get(agent, []):
            lo = min(width - 1, int(start * scale))
            hi = max(lo + 1, min(width, int((end if end is not None else now) * scale)))
            style = _STATUS_STYLE.get(outcome if end is not None else "running", "")
            for c in range(lo, hi):
                cells[c], styles[c] = ("█" if end is not None else "▒"), style
        line = Text()
        for ch, st in zip(cells, styles, strict=True):
            line.append(ch, style=st)
        table.add_row(agent, line)
    return table


def _tasks_table(v: _View) -> Table:
    table = Table(title="DAG state", expand=True)
    for col in ("task", "status", "agent"):
        table.add_column(col)
    live = [t for t in sorted(v.status) if v.status[t] != "done"]
    shown = (live + [t for t in sorted(v.status) if v.status[t] == "done"])[:MAX_TASK_ROWS]
    for task in shown:
        st = v.status[task]
        table.add_row(task, Text(st, style=_STATUS_STYLE.get(st, "")), v.agent_of.get(task, ""))
    return table


def _sparkline(values: Sequence[float]) -> str:
    if not values:
        return "-"
    top = max(values) or 1.0
    return "".join(SPARK[min(len(SPARK) - 1, int(x / top * (len(SPARK) - 1)))] for x in values)


def render_frame(
    events_upto: Sequence[Event], fleet_ids: Sequence[str], now: float, width: int = 60
) -> RenderableType:
    v = _fold(events_upto)
    done = sum(1 for s in v.status.values() if s == "done")
    header = (
        f"[bold]{v.strategy}[/]  t={now:7.1f}s  cost=${v.cost_micro / MICRO_PER_USD:.4f}  "
        f"done {done}/{v.n_tasks}  429s={v.n_429}  re-solves={len(v.solve_ms)}"
    )
    solver = f"solver ms {_sparkline(v.solve_ms)}  last={v.solve_ms[-1] if v.solve_ms else 0:.0f}"
    return Group(
        Panel(header, title="neuro-orch replay"),
        _gantt(v, fleet_ids, now, width),
        _tasks_table(v),
        Text(solver),
    )


class _CastTee(io.TextIOBase):
    """File-like target for Rich that echoes to the terminal and records asciinema v2 frames."""

    def __init__(self, cast: IO[str], echo: IO[str] | None, clock: Callable[[], float]) -> None:
        self._cast, self._echo, self._clock = cast, echo, clock
        self._t0 = clock()

    def write(self, s: str) -> int:
        if self._echo is not None:
            self._echo.write(s)
        self._cast.write(json.dumps([round(self._clock() - self._t0, 6), "o", s]) + "\n")
        return len(s)

    def flush(self) -> None:
        if self._echo is not None:
            self._echo.flush()


def replay(
    events: Sequence[Event],
    *,
    speed: float = 20.0,
    record: Path | None = None,
    sleep: Callable[[float], None] = time.sleep,
    width: int = 110,
    height: int = 40,
) -> None:
    """Replay ``events`` in a Rich Live view at ``speed``x; optionally record an asciinema cast."""
    agents = sorted({e.agent for e in events if e.agent is not None})
    times = sorted({e.t for e in events})
    cast_fh = record.open("w", encoding="utf-8") if record is not None else None
    try:
        console = _console(cast_fh, width, height)
        with Live(console=console, auto_refresh=False, transient=False) as live:
            prev = 0.0
            for t in times:
                sleep(min(0.5, max(0.0, (t - prev) / speed)))
                live.update(render_frame([e for e in events if e.t <= t], agents, t), refresh=True)
                prev = t
    finally:
        if cast_fh is not None:
            cast_fh.close()


def _console(cast_fh: IO[str] | None, width: int, height: int) -> Console:
    if cast_fh is None:
        return Console()
    cast_fh.write(json.dumps({"version": 2, "width": width, "height": height}) + "\n")
    echo = sys.stdout if sys.stdout.isatty() else None
    tee = _CastTee(cast_fh, echo, time.monotonic)
    # TextIOBase is file-like at runtime; typeshed does not model it as IO[str].
    return Console(file=cast(IO[str], tee), width=width, height=height, force_terminal=True)
