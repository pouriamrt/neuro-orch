"""``BaseAgentRunner``: the frozen contract between the engine and an execution backend.

Mock contract: ``run`` returns immediately and ``RunResult.duration_s`` is *virtual* time.
Real contract: ``run`` awaits the actual API call and ``duration_s`` is measured.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping

from neuro_orch.core.models import (
    AgentProfile,
    RunResult,
    TaskNode,
)


class BaseAgentRunner(ABC):
    @abstractmethod
    async def run(
        self,
        task: TaskNode,
        agent: AgentProfile,
        attempt: int,
        now: float,
        *,
        context: Mapping[str, str] | None = None,
    ) -> RunResult:
        """Execute one attempt of ``task`` on ``agent`` starting at engine time ``now``.

        ``context`` maps each finished dependency to the text it produced, so a real backend can
        build on its parents' work. Simulated backends may ignore it.

        Called in nondecreasing ``now`` order. ``attempt`` counts failures only: a 429 retry reuses
        the same attempt number, so seeded realizations stay paired across strategies.
        """
