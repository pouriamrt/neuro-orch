"""Pre-solve filter: which agents may take which task, and why not."""

from __future__ import annotations

from neuro_orch.core.models import (
    AgentProfile,
    Fleet,
    TaskNode,
)
from neuro_orch.scheduling.request import SolverConfig


def eligibility_reasons(
    task: TaskNode, agent: AgentProfile, fleet: Fleet, cfg: SolverConfig = SolverConfig()
) -> tuple[str, ...]:
    """Why ``agent`` cannot take ``task``; empty when it can."""
    reasons: list[str] = []
    missing = sorted(task.skills - agent.skills)
    if missing:
        reasons.append(f"{agent.id}: missing skills {missing}")
    need = task.est_tokens * (1 + cfg.context_margin)
    if agent.max_context < need:
        reasons.append(f"{agent.id}: context {agent.max_context} < {need:.0f}")
    if not missing and agent.rel_for(task) < task.min_reliability:
        reasons.append(
            f"{agent.id}: reliability {agent.rel_for(task):.2f} < {task.min_reliability}"
        )
    tpm = fleet.providers[agent.provider].tpm
    if task.est_tokens > tpm:
        reasons.append(f"{agent.id}: {task.est_tokens} tokens > provider tpm {tpm}")
    return tuple(reasons)


def eligible_agents(
    task: TaskNode, fleet: Fleet, cfg: SolverConfig = SolverConfig()
) -> tuple[AgentProfile, ...]:
    return tuple(
        sorted(
            (a for a in fleet.agents if not eligibility_reasons(task, a, fleet, cfg)),
            key=lambda a: a.id,
        )
    )
