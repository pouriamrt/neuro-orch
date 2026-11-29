"""Command-line interface: ``run`` a workflow, ``replay`` its log, ``benchmark`` the strategies."""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import os
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from neuro_orch import __version__
from neuro_orch.benchmark import (
    BenchmarkConfig,
    markdown_summary,
    metrics_from_events,
    run_benchmark,
    write_results,
)
from neuro_orch.core.models import Event, NeuroOrchError, Workflow
from neuro_orch.core.state import Clock, RealClock, VirtualClock
from neuro_orch.execution.engine import run_workflow
from neuro_orch.execution.runners import (
    BaseAgentRunner,
    LiteLLMRunner,
    MockEnvironment,
    MockStochasticRunner,
)
from neuro_orch.interface.dashboard import load_events, replay, write_events
from neuro_orch.planning import llm_plan, random_workflow, template
from neuro_orch.presets.calibration import calibration_sha256, fit, probe, rmse, write_calibration
from neuro_orch.presets.fleets import benchmark_fleet, cloud_fleet, default_fleet
from neuro_orch.strategies import ABLATIONS, STRATEGIES

app = typer.Typer(name="neuro-orch", no_args_is_help=True, add_completion=False)
console = Console()
err = Console(stderr=True)

EXIT_USAGE = 2
PLANNER_KEY_ENV = "ANTHROPIC_API_KEY"  # llm_plan defaults to claude-sonnet-5-5


class PlannerKind(StrEnum):
    templates = "templates"
    llm = "llm"


class RunnerKind(StrEnum):
    mock = "mock"
    litellm = "litellm"


class FleetKind(StrEnum):
    default = "default"
    benchmark = "benchmark"
    cloud = "cloud"  # no local models: live runs without Ollama/GPU


_FLEETS = {
    FleetKind.default: default_fleet,
    FleetKind.benchmark: benchmark_fleet,
    FleetKind.cloud: cloud_fleet,
}


@app.callback()
def _root(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    """CP-SAT rolling-horizon scheduler for multi-agent LLM workflows."""
    for stream in (sys.stdout, sys.stderr):
        # Windows consoles default to cp1252, which cannot print the dashboard's glyphs.
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)


def _fail(message: str) -> typer.Exit:
    err.print(f"[bold red]error:[/] {message}", highlight=False)
    return typer.Exit(EXIT_USAGE)


def _workflow(
    template_name: str | None, random_seed: int | None, planner: PlannerKind, goal: str | None
) -> Workflow:
    if planner is PlannerKind.llm:
        if not goal:
            raise NeuroOrchError("--planner llm needs --goal")
        if not os.environ.get(PLANNER_KEY_ENV):
            raise NeuroOrchError(f"--planner llm needs {PLANNER_KEY_ENV} set")
        try:
            return asyncio.run(llm_plan(goal))
        except NeuroOrchError:
            raise
        except Exception as exc:  # network/auth/SDK errors: report, don't traceback
            raise NeuroOrchError(f"LLM planner call failed: {type(exc).__name__}: {exc}") from exc
    if template_name is not None:
        wf = template(template_name)
        return wf.model_copy(update={"goal": goal}) if goal else wf
    return random_workflow(0 if random_seed is None else random_seed)


def _summary(events: list[Event], budget: float | None) -> Table:
    m = metrics_from_events(events, budget)
    table = Table(title="run summary", show_header=False)
    per = "n/a" if m.cost_per_completed_usd is None else f"${m.cost_per_completed_usd:.4f}"
    for key, value in (
        ("makespan", f"{m.makespan:.1f} s"),
        ("cost", f"${m.cost_usd:.4f} ({per} per completed task)"),
        ("success", f"{m.success_rate:.0%}"),
        ("429s / OOMs", f"{m.n_429} / {m.n_oom}"),
        ("re-solves", str(m.n_resolves)),
    ):
        table.add_row(key, value)
    return table


@app.command()
def run(
    template_name: Annotated[str | None, typer.Option("--template", help="Template name.")] = None,
    random_seed: Annotated[int | None, typer.Option(help="Random DAG seed.")] = None,
    planner: Annotated[PlannerKind, typer.Option()] = PlannerKind.templates,
    goal: Annotated[
        str | None, typer.Option(help="Workflow goal (required for --planner llm).")
    ] = None,
    runner_kind: Annotated[RunnerKind, typer.Option("--runner")] = RunnerKind.mock,
    fleet_kind: Annotated[FleetKind, typer.Option("--fleet")] = FleetKind.default,
    strategy: Annotated[str, typer.Option(help="Scheduling strategy.")] = "ortools-rolling",
    budget: Annotated[float | None, typer.Option(min=0.0, help="Dollar budget.")] = None,
    seed: Annotated[int, typer.Option(help="Environment seed (mock runner).")] = 0,
    log: Annotated[Path | None, typer.Option(help="Event log path (JSONL).")] = None,
) -> None:
    """Plan and execute one workflow, then write its event log."""
    try:
        if strategy not in STRATEGIES:
            raise NeuroOrchError(f"unknown strategy {strategy!r}; valid: {', '.join(STRATEGIES)}")
        fleet = _FLEETS[fleet_kind]()
        wf = _workflow(template_name, random_seed, planner, goal)
        if budget is not None:
            wf = wf.model_copy(update={"budget_usd": budget})
        backend: BaseAgentRunner
        clock: Clock
        if runner_kind is RunnerKind.litellm:
            LiteLLMRunner.preflight(fleet)
            backend, clock = LiteLLMRunner(goal=wf.goal), RealClock()
        else:
            backend, clock = MockStochasticRunner(MockEnvironment(seed, fleet)), VirtualClock()
        events = asyncio.run(
            run_workflow(wf, fleet, STRATEGIES[strategy](), backend, clock, seed=seed)
        )
        out = log or Path("results/runs") / f"run-{wf.id}-{seed}.jsonl"
        write_events(out, events)
    except NeuroOrchError as exc:
        raise _fail(str(exc)) from None
    except OSError as exc:
        raise _fail(f"cannot write event log: {exc}") from None
    console.print(_summary(events, wf.budget_usd))
    console.print(f"event log: {out}")


@app.command(name="replay")
def replay_cmd(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Event log (JSONL).")],
    speed: Annotated[float, typer.Option(help="Playback speed multiplier.")] = 20.0,
    record: Annotated[Path | None, typer.Option(help="Write an asciinema v2 cast.")] = None,
) -> None:
    """Replay a recorded run as a live dashboard."""
    try:
        events = load_events(path)
        if not events:
            raise NeuroOrchError(f"no events in {path}: is it a neuro-orch event log?")
        replay(events, speed=speed, record=record)
    except NeuroOrchError as exc:
        raise _fail(str(exc)) from None


@app.command()
def benchmark(
    seed: Annotated[int, typer.Option(help="First DAG seed (tune on 1000+, report on 0).")] = 0,
    n: Annotated[int, typer.Option(min=1, help="Number of DAGs.")] = 20,
    realizations: Annotated[int, typer.Option(min=1, help="Realizations per DAG.")] = 3,
    out: Annotated[Path, typer.Option(help="Results directory.")] = Path("results"),
) -> None:
    """Compare every strategy on seeded random DAGs; writes benchmark and timing JSON."""
    cfg = BenchmarkConfig(base_seed=seed, n_dags=n, n_realizations=realizations)
    fleet = benchmark_fleet()
    try:
        result = run_benchmark(
            cfg,
            {**STRATEGIES, **ABLATIONS},
            workflow_factory=random_workflow,
            fleet=fleet,
            runner_factory=lambda s, f: MockStochasticRunner(MockEnvironment(s, f)),
        )
    except NeuroOrchError as exc:
        raise _fail(str(exc)) from None
    bench_path, timing_path = write_results(
        result, out, ablations=ABLATIONS, fleet=fleet, calibration_sha256=calibration_sha256()
    )
    typer.echo(markdown_summary(json.loads(bench_path.read_text(encoding="utf-8"))))
    console.print(f"results: {bench_path}  timing: {timing_path}")


@app.command()
def report(
    path: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="benchmark-<seed>.json")
    ],
) -> None:
    """Print the benchmark results as markdown tables (for the README)."""
    try:
        summary = markdown_summary(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError) as exc:
        raise _fail(
            f"{path} is not a benchmark results file ({type(exc).__name__}: {exc})"
        ) from None
    typer.echo(summary, nl=False)


@app.command()
def calibrate(
    fleet_kind: Annotated[FleetKind, typer.Option("--fleet")] = FleetKind.cloud,
    out: Annotated[
        Path | None,
        typer.Option(
            help="Default: results/calibration.json. Pass the packaged path to update fleets."
        ),
    ] = None,
) -> None:
    """Measure each model's latency and tokens/sec with a few short real calls (costs cents)."""
    fleet = _FLEETS[fleet_kind]()
    # Never overwrite the packaged file by default: it feeds the published benchmark fleet.
    target = out or Path("results/calibration.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        LiteLLMRunner.preflight(fleet)
        runner = LiteLLMRunner()
        fitted: dict[str, tuple[float, float, int, float]] = {}
        table = Table(title="calibration")
        for col in ("model", "current latency / tok/s", "measured latency / tok/s", "n", "RMSE"):
            table.add_column(col)
        for agent in sorted(
            {a.model: a for a in fleet.agents if a.provider != "local"}.values(),
            key=lambda a: a.model,
        ):
            samples = asyncio.run(probe(runner, agent))
            if not samples:
                err.print(f"[yellow]skipped {agent.model}: every probe failed[/]")
                continue
            latency, tps = fit(samples)
            err_s = rmse(samples, latency, tps)
            fitted[agent.model] = (latency, tps, len(samples), err_s)
            table.add_row(
                agent.model,
                f"{agent.base_latency_s:.2f} s / {agent.tokens_per_sec:.0f}",
                f"{latency:.2f} s / {tps:.0f}",
                str(len(samples)),
                f"{err_s:.2f} s",
            )
        if not fitted:
            raise NeuroOrchError("no model could be calibrated")
        write_calibration(target, fitted, datetime.date.today().isoformat())
    except NeuroOrchError as exc:
        raise _fail(str(exc)) from None
    console.print(table)
    console.print(f"calibration: {target}")


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)
