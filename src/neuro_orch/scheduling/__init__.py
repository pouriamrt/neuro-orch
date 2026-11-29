"""CP-SAT scheduling: one optional interval per feasible (task, agent) pair."""

from neuro_orch.scheduling.eligibility import eligibility_reasons, eligible_agents
from neuro_orch.scheduling.request import ScheduleRequest, SolverConfig
from neuro_orch.scheduling.solver import solve

__all__ = ["ScheduleRequest", "SolverConfig", "eligibility_reasons", "eligible_agents", "solve"]
