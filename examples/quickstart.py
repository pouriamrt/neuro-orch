"""Quickstart: schedule a small DAG with CP-SAT, then execute it against the mock environment.

Run with:  uv run python examples/quickstart.py
"""

import asyncio

from neuro_orch.core.models import TaskNode, Workflow
from neuro_orch.core.state import VirtualClock
from neuro_orch.execution.engine import run_workflow
from neuro_orch.execution.runners import MockEnvironment, MockStochasticRunner
from neuro_orch.presets.fleets import default_fleet
from neuro_orch.scheduling import ScheduleRequest, solve
from neuro_orch.strategies import OrtoolsRolling


def task(id: str, skill: str, *deps: str, est_out: int = 600) -> TaskNode:
    return TaskNode(
        id=id, name=id, skills=frozenset({skill}), est_in=1500, est_out=est_out, deps=deps
    )


def main() -> None:
    workflow = Workflow(
        id="quickstart",
        tasks=(
            task("research", "research"),
            task("analysis", "math", "research"),
            task("code", "code", "research", est_out=1500),
            task("report", "writing", "analysis", "code"),
        ),
        budget_usd=0.25,
    )
    fleet = default_fleet()

    # 1. One-shot plan: who runs what, and when.
    plan = solve(ScheduleRequest(tasks=workflow.tasks, fleet=fleet, budget_micro=250_000))
    print(f"plan: {plan.status}, makespan {plan.makespan}s, est. cost ${plan.cost_micro / 1e6:.4f}")
    for a in plan.assignments.values():
        print(f"  {a.task_id:<9} -> {a.agent_id:<12} [{a.start:>4}s, {a.end:>4}s)")

    # 2. Rolling execution: noisy token counts, failures and spawned fact-checks trigger re-solves.
    env = MockEnvironment(seed=7, fleet=fleet)
    events = asyncio.run(
        run_workflow(
            workflow, fleet, OrtoolsRolling(), MockStochasticRunner(env), VirtualClock(), seed=7
        )
    )
    finished = [e for e in events if e.type == "finish"]
    resolves = [e for e in events if e.type == "resolve"]
    print(
        f"executed: {len(finished)} tasks finished, {len(resolves)} CP-SAT solves, "
        f"ended at t={events[-1].t:.1f}s"
    )


if __name__ == "__main__":
    main()
