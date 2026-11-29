# v0.2 pre-registration: budget handling in `ortools-rolling`

This file is committed before the penalty sweep and before any run on seeds 2000-2079. The rules
below decide what ships. They are not changed after those runs.

## Why

In v0.1, `ortools-static` (solve once) was 24.6 s faster than `ortools-rolling` on seeds 0-19. On
the tuning seeds 1000-1019, diagnostic runs showed:

| rolling variant | makespan vs v0.1, s (95% CI) | budget overrun vs v0.1, USD (95% CI) |
|---|---|---|
| cost reference never below the cheapest paid plan | -4.9 [-13.0, +0.6] | +0.00001 [-0.0001, +0.0001] |
| free overspend once the budget is infeasible | -7.6 [-15.8, -1.5] | +0.0012 [+0.0001, +0.0029] |
| no budget at all | -15.3 [-26.2, -6.5] | +0.0036 [+0.0011, +0.0064] |
| `ortools-static` (for reference) | -9.7 [-23.3, +0.7] | +0.0022 [+0.0002, +0.0047] |

v0.1 rolling breaks the budget in 31 of 60 tuning runs. Speed beyond the first row costs budget.

## Factor A: cost reference (`SolverConfig.cost_ref`)

v0.1 normalizes the cost term by the cheapest plan's cost. Once only free work is left, that is 0,
the reference floors at 1 micro-USD and cost outweighs makespan. `cost_ref="paid"` uses at least
the cheapest plan over paid agents. Ablation name: `ortools-rolling-paidref`.

It becomes the default in v0.2 only if all three hold on seeds 2000-2079 (80 DAGs, 3 realizations,
paired DAG-cluster bootstrap vs `ortools-rolling`, 10,000 resamples, seed 0):

1. makespan: the 95% CI upper bound is below 0;
2. `budget_overrun_usd`: the 95% CI upper bound is at most +0.0005;
3. `success_rate`: the mean difference is at least -0.005.

Otherwise it stays an ablation and the result is reported as a null.

## Factor B: priced overspend (`SolverConfig.overspend_penalty`)

When budget or deadline cannot be met, v0.1 first minimizes the slack and then optimizes. With a
penalty `λ`, one solve charges each unit of slack `λ` times the matching objective coefficient.
Ablation name: `ortools-rolling-priced`. It is opt-in and never the default in v0.2, because it
spends more by design.

- Grid, on tuning seeds 1000-1019 only (3 realizations): `λ ∈ {0, 0.25, 0.5, 1, 2, 4, 8}`, with
  v0.1 rolling and `ortools-static` in the same run.
- Selection: among the `λ` whose mean budget overrun is at most `ortools-static`'s in that run,
  take the lowest mean makespan. Makespans within 0.5% of each other count as tied, and a tie goes
  to the larger `λ`. If no `λ` qualifies, take the one with the lowest mean overrun.
- The chosen `λ` runs once on seeds 2000-2079. Its makespan and overrun CIs vs `ortools-rolling`
  are reported as a trade-off, whatever they show. No re-tuning after that run.

## Runs and reporting

- One `neuro-orch benchmark` run on seeds 2000-2079 with every strategy and ablation. Not repeated.
- Seeds 0-19 are re-run with the new ablations for comparability with v0.1. They produced the
  hypothesis, so they are not evidence for it. The v0.1 strategy blocks must stay byte-identical.
