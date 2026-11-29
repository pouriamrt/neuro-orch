"""Record one LLM-planner run: a live goal decomposition, then mock execution of the resulting DAG.

Needs ANTHROPIC_API_KEY (the planner calls claude-sonnet-5-5 once or twice; execution is simulated).
Run with:  uv run python examples/llm_plan_example/record.py
"""

import asyncio
import json
from pathlib import Path

from neuro_orch.benchmark import metrics_from_events
from neuro_orch.core.state import VirtualClock
from neuro_orch.execution.engine import run_workflow
from neuro_orch.execution.runners import MockEnvironment, MockStochasticRunner
from neuro_orch.interface.dashboard import write_events
from neuro_orch.planning import llm_plan
from neuro_orch.presets.fleets import cloud_fleet
from neuro_orch.strategies import OrtoolsRolling

GOAL = (
    "Write a market report on EV batteries: chemistries, top suppliers, cost trends, 2030 outlook."
)
HERE = Path(__file__).parent
SEED = 0


def main() -> None:
    workflow = asyncio.run(llm_plan(GOAL))
    (HERE / "goal.txt").write_text(GOAL + "\n", encoding="utf-8")
    dag = workflow.model_dump(mode="json")
    (HERE / "workflow.json").write_text(json.dumps(dag, indent=2, sort_keys=True) + "\n", "utf-8")
    print(f"planner returned {len(workflow.tasks)} tasks:")
    for task_id in workflow.topo_order():
        t = workflow.task(task_id)
        print(f"  {t.id:<14} {sorted(t.skills)!s:<24} deps={list(t.deps)}")

    fleet = cloud_fleet()
    env = MockEnvironment(seed=SEED, fleet=fleet)
    events = asyncio.run(
        run_workflow(
            workflow, fleet, OrtoolsRolling(), MockStochasticRunner(env), VirtualClock(), seed=SEED
        )
    )
    write_events(HERE / "run.jsonl", events)
    m = metrics_from_events(events, None)
    print(
        f"mock execution: makespan {m.makespan:.1f}s, cost ${m.cost_usd:.4f}, "
        f"success {m.success_rate:.0%}, {m.n_resolves} CP-SAT solves"
    )


if __name__ == "__main__":
    main()
