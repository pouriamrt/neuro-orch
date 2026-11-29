"""Seeded random layered DAGs for the benchmark."""

from __future__ import annotations

import hashlib
import math
import random

from neuro_orch.core.models import TaskNode, Workflow
from neuro_orch.presets.fleets import SKILLS


def _loguniform(rng: random.Random, lo: int, hi: int) -> int:
    return round(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def random_workflow(seed: int, n_tasks: int | None = None) -> Workflow:
    """Layered DAG, fully determined by ``seed`` (blake2b-derived, never ``hash()``)."""
    if n_tasks is not None and n_tasks < 1:
        raise ValueError(f"n_tasks must be >= 1, got {n_tasks}")
    digest = hashlib.blake2b(f"planner:{seed}".encode(), digest_size=8).digest()
    rng = random.Random(int.from_bytes(digest))
    n = rng.randint(15, 40) if n_tasks is None else n_tasks
    layers: list[list[str]] = []
    count = 0
    while count < n:
        width = min(rng.randint(2, 5), n - count)
        layers.append([f"t{count + i:02d}" for i in range(width)])
        count += width
    skills = [rng.choice(SKILLS) for _ in range(n)]
    if "research" not in skills:
        skills[rng.randrange(n)] = "research"
    tasks: list[TaskNode] = []
    earlier: list[str] = []
    k = 0
    for layer in layers:
        for tid in layer:
            deps = tuple(sorted(rng.sample(earlier, min(rng.randint(1, 3), len(earlier)))))
            tasks.append(
                TaskNode(
                    id=tid,
                    name=f"task {tid}",
                    skills=frozenset({skills[k]}),
                    est_in=_loguniform(rng, 200, 6000),
                    est_out=_loguniform(rng, 100, 3000),
                    deps=deps,
                    priority=rng.randint(1, 5),
                    min_reliability=round(rng.uniform(0.6, 0.9), 2),
                )
            )
            k += 1
        earlier.extend(layer)
    return Workflow(id=f"random-{seed}", tasks=tuple(tasks))
