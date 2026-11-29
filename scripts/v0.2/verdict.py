"""Apply the Factor A criteria in results/preregistration-0.2.md to a benchmark JSON.

Usage: uv run python scripts/v0.2/verdict.py results/benchmark-2000.json
"""

import json
import sys

with open(sys.argv[1], encoding="utf-8") as fh:
    d = json.load(fh)
ci = d["paired_ci_vs_reference"]
a = ci["ortools-rolling-paidref"]
checks = {
    "makespan CI upper < 0": a["makespan"][2] < 0,
    "overrun CI upper <= 0.0005": a["budget_overrun_usd"][2] <= 0.0005,
    "success mean diff >= -0.005": a["success_rate"][0] >= -0.005,
}
print("Factor A (paidref):", {k: a[k] for k in ("makespan", "budget_overrun_usd", "success_rate")})
for k, v in checks.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")
print("  => PROMOTE to default" if all(checks.values()) else "  => stays an ablation (null)")
for k in ("ortools-rolling-priced", "ortools-static", "ortools-rolling-risk0", "greedy-heft"):
    c = ci[k]
    print(k, {m: c[m] for m in ("makespan", "budget_overrun_usd", "cost_usd", "success_rate")})
