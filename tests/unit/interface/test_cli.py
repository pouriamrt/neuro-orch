"""CLI: run / replay / benchmark, friendly errors, key pre-flight."""

import json
from pathlib import Path

import pytest
from factories import mk_task
from typer.testing import CliRunner

from neuro_orch.core.models import Workflow
from neuro_orch.interface import cli

runner = CliRunner()


def test_run_mock_writes_log(tmp_path: Path) -> None:
    log = tmp_path / "run.jsonl"
    result = runner.invoke(cli.app, ["run", "--random-seed", "3", "--log", str(log)])
    assert result.exit_code == 0, result.output
    first = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert first["type"] == "plan"
    assert "success" in result.output


def test_run_template_with_baseline_strategy(tmp_path: Path) -> None:
    log = tmp_path / "t.jsonl"
    args = ["run", "--template", "research_report", "--strategy", "greedy-heft", "--log", str(log)]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output


def test_unknown_template_lists_valid() -> None:
    result = runner.invoke(cli.app, ["run", "--template", "nope"])
    assert result.exit_code == 2
    assert "research_report" in result.output


def test_unknown_strategy_rejected() -> None:
    result = runner.invoke(cli.app, ["run", "--random-seed", "1", "--strategy", "magic"])
    assert result.exit_code == 2
    assert "ortools-rolling" in result.output


def test_run_no_eligible_agent_friendly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    async def fake_plan(goal: str, **_: object) -> Workflow:
        return Workflow(id="llm", tasks=(mk_task("see", skills=("vision",)),))

    monkeypatch.setattr(cli, "llm_plan", fake_plan)
    args = ["run", "--planner", "llm", "--goal", "look at it", "--log", str(tmp_path / "x.jsonl")]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 2
    assert "error:" in result.output and "vision" in result.output
    assert "Traceback" not in result.output


def test_litellm_runner_preflights_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = runner.invoke(cli.app, ["run", "--template", "research_report", "--runner", "litellm"])
    assert result.exit_code == 2
    assert "ANTHROPIC_API_KEY" in result.output


def test_replay_command(tmp_path: Path) -> None:
    log = tmp_path / "run.jsonl"
    assert runner.invoke(cli.app, ["run", "--random-seed", "2", "--log", str(log)]).exit_code == 0
    cast = tmp_path / "demo.cast"
    args = ["replay", str(log), "--speed", "1000000", "--record", str(cast)]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(cast.read_text(encoding="utf-8").splitlines()[0])["version"] == 2


def test_benchmark_small_writes_both_json(tmp_path: Path) -> None:
    args = [
        "benchmark",
        "--seed",
        "1000",
        "--n",
        "1",
        "--realizations",
        "1",
        "--out",
        str(tmp_path),
    ]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert (tmp_path / "benchmark-1000.json").exists()
    assert (tmp_path / "timing-1000.json").exists()


def test_version() -> None:
    result = runner.invoke(cli.app, ["version"])
    assert result.exit_code == 0 and result.output.strip()


def test_report_prints_markdown(tmp_path: Path) -> None:
    args = [
        "benchmark",
        "--seed",
        "1000",
        "--n",
        "1",
        "--realizations",
        "1",
        "--out",
        str(tmp_path),
    ]
    assert runner.invoke(cli.app, args).exit_code == 0
    result = runner.invoke(cli.app, ["report", str(tmp_path / "benchmark-1000.json")])
    assert result.exit_code == 0 and "| **ortools-rolling** |" in result.output
