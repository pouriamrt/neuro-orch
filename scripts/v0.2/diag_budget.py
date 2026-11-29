"""Diagnostics that motivated v0.2, tuning seeds only.

Usage: uv run python scripts/v0.2/diag_budget.py 1000 20 3
Numbers quoted in results/preregistration-0.2.md.

Variants: rolling (lexicographic, v0.1), static, nobudget (ceiling: budget never constrains),
fallback0 (hard budget while feasible; when infeasible, re-plan with no budget = overspend free).
"""

import asyncio
import dataclasses
import json
import statistics as st
import sys
from collections import Counter

from neuro_orch.benchmark.metrics import metrics_from_events, paired_bootstrap_ci
from neuro_orch.benchmark.runner import blake_seed, budget_for
from neuro_orch.core.models import EventType
from neuro_orch.core.state import VirtualClock
from neuro_orch.execution.engine import run_workflow
from neuro_orch.execution.runners import MockEnvironment, MockStochasticRunner
from neuro_orch.planning import random_workflow
from neuro_orch.presets.fleets import benchmark_fleet
from neuro_orch.scheduling import builder as B
from neuro_orch.scheduling import solve
from neuro_orch.strategies import OrtoolsRolling, OrtoolsStatic

REF_C: Counter[str] = Counter()
_orig_lb = B._Builder._lower_bounds
CUR = {"name": ""}


def _lb(self):  # type: ignore[no-untyped-def]
    m, c, r = _orig_lb(self)
    if CUR["name"] == "nofloor":  # cost reference never collapses below the cheapest paid plan
        paid = sum(min((p.cost for p in ps if p.cost > 0), default=0) for ps in self.pairs.values())
        c = max(c, paid, 1)
    return m, c, r


_orig_obj = B._Builder.objective


def _obj(self):  # type: ignore[no-untyped-def]
    REF_C[(CUR["name"], "solves")] += 1  # objective() runs once per (final) solve
    if self._lower_bounds()[1] == 1:
        REF_C[(CUR["name"], "ref_c_floor")] += 1
    return _orig_obj(self)


B._Builder.objective = _obj
B._Builder._lower_bounds = _lb


class NoBudget(OrtoolsRolling):
    def __init__(self) -> None:
        super().__init__(name="nobudget")

    def _request(self, state):  # type: ignore[no-untyped-def]
        return dataclasses.replace(super()._request(state), budget_micro=None)


class Fallback0(OrtoolsRolling):
    def __init__(self) -> None:
        super().__init__(name="fallback0")

    def _request(self, state):  # type: ignore[no-untyped-def]
        req = super()._request(state)
        if req.tasks and req.budget_micro is not None:
            try:
                if solve(req, self.cfg).relaxation is not None:
                    REF_C[("fallback0", "swapped")] += 1
                    return dataclasses.replace(req, budget_micro=None)
            except Exception:
                pass
        return req


class NoFloor(OrtoolsRolling):
    def __init__(self) -> None:
        super().__init__(name="nofloor")


VARIANTS = {
    "rolling": OrtoolsRolling,
    "static": OrtoolsStatic,
    "nobudget": NoBudget,
    "fallback0": Fallback0,
    "nofloor": NoFloor,
}


def main(base: int, n: int, reals: int) -> None:
    fleet = benchmark_fleet()
    rows: dict[str, list] = {k: [] for k in VARIANTS}
    status: dict[str, Counter[str]] = {k: Counter() for k in VARIANTS}
    for i in range(n):
        base_wf = random_workflow(base + i)
        wf = base_wf.model_copy(update={"budget_usd": budget_for(base_wf, fleet)})
        for r in range(reals):
            seed = blake_seed(f"{base + i}:{r}")
            for name, f in VARIANTS.items():
                CUR["name"] = name
                ev = asyncio.run(
                    run_workflow(
                        wf,
                        fleet,
                        f(),
                        MockStochasticRunner(MockEnvironment(seed, fleet)),
                        VirtualClock(),
                        seed=seed,
                    )
                )
                m = metrics_from_events(ev, wf.budget_usd)
                rows[name].append((i, m))
                for e in ev:
                    if e.type is EventType.RESOLVE and "status" in e.data:
                        status[name][e.data["status"]] += 1
    out = {}
    for name, rs in rows.items():
        dag = {}
        for i, m in rs:
            dag.setdefault(i, []).append(m)
        per = {i: st.mean(x.makespan for x in ms) for i, ms in dag.items()}
        per_o = {i: st.mean(x.budget_overrun_usd for x in ms) for i, ms in dag.items()}
        per_c = {i: st.mean(x.cost_usd for x in ms) for i, ms in dag.items()}
        out[name] = {
            "makespan": round(st.mean(m.makespan for _, m in rs), 1),
            "cost": round(st.mean(m.cost_usd for _, m in rs), 4),
            "overrun": round(st.mean(m.budget_overrun_usd for _, m in rs), 4),
            "violations": sum(m.budget_violations > 0 for _, m in rs),
            "success": round(st.mean(m.success_rate for _, m in rs), 3),
            "relax_runs": sum(m.n_budget_relaxations > 0 for _, m in rs),
            "status": dict(status[name]),
            "per_dag": per,
            "per_o": per_o,
            "per_c": per_c,
        }
    ref = out["rolling"]["per_dag"]
    for name in out:
        d = [out[name]["per_dag"][i] - ref[i] for i in ref]
        out[name]["vs_rolling_mean"] = round(st.mean(d), 1)
        out[name]["faster_dags"] = sum(x < -0.005 * ref[i] for x, i in zip(d, ref, strict=True))
        if name != "rolling":
            for key, lab, nd in (
                ("per_dag", "ci_makespan", 1),
                ("per_o", "ci_overrun", 5),
                ("per_c", "ci_cost", 5),
            ):
                diffs = [out[name][key][i] - out["rolling"][key][i] for i in ref]
                out[name][lab] = [round(x, nd) for x in paired_bootstrap_ci(diffs)]
    for name in out:
        for key in ("per_dag", "per_o", "per_c"):
            out[name].pop(key)
    print(json.dumps(out, indent=1))
    print({f"{k[0]}:{k[1]}": v for k, v in sorted(REF_C.items())})


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
