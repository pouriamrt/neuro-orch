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
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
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


@pytest.mark.parametrize("flag", ["--n", "--realizations"])
def test_benchmark_rejects_zero_runs(tmp_path: Path, flag: str) -> None:
    # Regression: --n 0 wrote an empty table over the published results.
    result = runner.invoke(cli.app, ["benchmark", flag, "0", "--out", str(tmp_path)])
    assert result.exit_code == 2
    assert not list(tmp_path.iterdir())


def test_negative_budget_rejected_without_traceback() -> None:
    result = runner.invoke(cli.app, ["run", "--random-seed", "1", "--budget", "-1"])
    assert result.exit_code == 2
    assert "Traceback" not in result.output


@pytest.mark.parametrize("content", ["not json", "{}"])
def test_report_bad_file_is_friendly(tmp_path: Path, content: str) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(content, encoding="utf-8")
    result = runner.invoke(cli.app, ["report", str(bad)])
    assert result.exit_code == 2 and "error:" in result.output


def test_unwritable_log_is_friendly(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    result = runner.invoke(
        cli.app, ["run", "--random-seed", "1", "--log", str(blocker / "run.jsonl")]
    )
    assert result.exit_code == 2 and "error:" in result.output


def test_replay_of_empty_log_fails(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text('{"not": "an event"}\n', encoding="utf-8")
    result = runner.invoke(cli.app, ["replay", str(empty)])
    assert result.exit_code == 2 and "no events" in result.output


def test_llm_planner_needs_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = runner.invoke(cli.app, ["run", "--planner", "llm", "--goal", "x"])
    assert result.exit_code == 2 and "ANTHROPIC_API_KEY" in result.output


def test_llm_planner_sdk_error_is_friendly(monkeypatch: pytest.MonkeyPatch) -> None:
    async def boom(goal: str, **_: object) -> Workflow:
        raise RuntimeError("401 invalid x-api-key")

    monkeypatch.setattr(cli, "llm_plan", boom)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "bad")
    result = runner.invoke(cli.app, ["run", "--planner", "llm", "--goal", "x"])
    assert result.exit_code == 2 and "401" in result.output and "Traceback" not in result.output


def test_cloud_fleet_mock_run_uses_no_local_agent(tmp_path: Path) -> None:
    log = tmp_path / "cloud.jsonl"
    args = ["run", "--template", "research_report", "--fleet", "cloud", "--log", str(log)]
    assert runner.invoke(cli.app, args).exit_code == 0
    agents = {
        json.loads(line).get("agent") for line in log.read_text(encoding="utf-8").splitlines()
    }
    assert "llama-local" not in agents


def test_cloud_fleet_litellm_preflight_needs_only_cloud_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    args = ["run", "--template", "research_report", "--fleet", "cloud", "--runner", "litellm"]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 2 and "OPENAI_API_KEY" in result.output


def test_calibrate_writes_fitted_speeds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class FakeLiteLLM:
        @staticmethod
        def preflight(fleet: object) -> None:
            return None

        async def run(
            self, task: object, agent: object, attempt: int, now: float, **_: object
        ) -> object:
            from neuro_orch.core.models import RunResult, RunStatus

            n = task.est_out  # type: ignore[attr-defined]
            return RunResult(
                tokens_in=20, tokens_out=n, duration_s=0.3 + n / 80, status=RunStatus.OK
            )

    monkeypatch.setattr(cli, "LiteLLMRunner", FakeLiteLLM)
    out = tmp_path / "cal.json"
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(cli.app, ["calibrate"]).exit_code == 0
    assert (
        tmp_path / "results" / "calibration.json"
    ).exists()  # never the packaged file by default
    result = runner.invoke(cli.app, ["calibrate", "--out", str(out)])
    assert result.exit_code == 0, result.output
    models = json.loads(out.read_text(encoding="utf-8"))["models"]
    assert "ollama/llama3" not in models and "claude-haiku-5-5" in models
    assert models["claude-haiku-5-5"]["tokens_per_sec"] == pytest.approx(80.0, rel=1e-3)
    assert models["claude-haiku-5-5"]["base_latency_s"] == pytest.approx(0.3, abs=1e-3)
