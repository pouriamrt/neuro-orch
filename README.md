<div align="center">

# neuro-orch

**Constraint-solver scheduling for multi-agent LLM workflows.**

Google OR-Tools CP-SAT decides which model runs each task and when. When LLMs behave like LLMs,
it re-plans.

[![CI](https://github.com/pouriamrt/neuro-orch/actions/workflows/ci.yml/badge.svg)](https://github.com/pouriamrt/neuro-orch/actions/workflows/ci.yml)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![OR-Tools CP-SAT](https://img.shields.io/badge/OR--Tools-CP--SAT-4285F4?logo=google&logoColor=white)](https://developers.google.com/optimization/cp/cp_solver)
[![mypy strict](https://img.shields.io/badge/mypy-strict-2A6DB2)](pyproject.toml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<img src="assets/demo.svg" alt="Terminal replay of a run: per-agent timeline, DAG state, solver time per re-solve and running cost" width="900">

</div>

You give it a DAG of tasks and a fleet of models with different skills, prices, context windows, speeds
and reliabilities. It picks an agent and a start time for every task. Each plan respects provider TPM/RPM
limits, per-model concurrency and a dollar budget. LLM runs never go exactly to plan: token counts drift,
calls fail and tasks spawn follow-up work. When that happens it re-solves the remaining work,
warm-started from the last plan, while running tasks stay pinned.

```mermaid
flowchart LR
    goal(["Goal or template"]) --> planner

    subgraph neuro["Neuro: language models"]
        planner["Planner<br/>templates · random DAGs · LLM"]
        agents["Agent fleet<br/>Opus · Sonnet · Haiku · GPT · Llama"]
    end

    subgraph symbolic["Symbolic: constraint solver"]
        solver["CP-SAT scheduler<br/>skills · context · concurrency<br/>TPM/RPM windows · budget"]
    end

    planner -- "task DAG" --> solver
    solver -- "plan: who runs what, when" --> engine["Rolling-horizon engine<br/>async, virtual or real clock"]
    engine -- "dispatch" --> agents
    agents -- "tokens · latency · failures<br/>429s · spawned subtasks" --> engine
    engine -. "drift > 25% · failure · spawn<br/>re-solve: running tasks pinned,<br/>warm-started from last plan" .-> solver
    engine -- "event log" --> outputs["Dashboard replay<br/>Benchmark metrics"]

    classDef neuroStyle fill:#e8f1ff,stroke:#3b6fd8,color:#0b2a66
    classDef symStyle fill:#fff4e0,stroke:#d18a1f,color:#5a3600
    classDef coreStyle fill:#eefaf0,stroke:#2f9e57,color:#0f4024
    class planner,agents neuroStyle
    class solver symStyle
    class engine,outputs coreStyle
```

What makes it worth a look:

- Against a capacity-aware HEFT baseline, it finishes **45% sooner** and costs **11% less**, with
  paired 95% CIs that exclude zero ([results](#results)). On 80 fresh DAGs the gap is 142 s.
- Provider rate limits are encoded exactly. Each request gets a 60-second interval, and cumulative
  constraints handle the sliding TPM/RPM window, so there are no time buckets.
- Re-planning is not free. A solve-once ablation is faster than the rolling planner. A
  pre-registered test on 80 fresh DAGs traced about 70% of the gap to how a re-solve handles a budget
  it can no longer meet ([v0.2](#v02-what-the-budget-costs-in-time)).
- The numbers are reproducible: `results/benchmark-0.json` is byte-identical on rerun, and a test checks
  it across interpreter hash seeds. Model speeds are measured, not assumed.

**Contents:** [Results](#results) · [Ablations](#ablations-what-re-planning-buys) ·
[Install and use](#install-and-use) · [How it works](#how-it-works) · [Live run](#a-live-run) ·
[Project layout](#project-layout) · [Limitations](#limitations)

## Results

Each strategy ran 20 random DAGs (15 to 40 tasks), each with 3 random realizations, for 60 runs per
strategy. Every strategy faces the same realized token counts, failures and spawned tasks (common random
numbers), so the comparison is paired. The fleet uses measured model speeds
([calibration](#model-speeds-are-measured)) and has rate limits, concurrency caps and a budget, all tight
enough to bind. Confidence intervals resample the 20 DAGs, with each DAG's 3 realizations averaged
first, because runs of the same DAG are not independent.

| strategy | makespan (s) | cost ($) | $ per completed task | 429s | OOMs | budget violations | success rate |
|---|---|---|---|---|---|---|---|
| **ortools-rolling** | 123.2 | 0.0798 | 0.00276 | 1.32 | 0.02 | 0.38 | 0.974 |
| greedy-cheapest | 167.7 | 0.0808 | 0.00282 | 10.53 | 0.05 | 0.42 | 0.976 |
| greedy-heft | 221.9 | 0.0900 | 0.00312 | 0.78 | 0.03 | 0.73 | 0.970 |
| llm-router-mock | 183.8 | 0.7158 | 0.02423 | 38.35 | 0.00 | 1.00 | 1.000 |

Paired difference (strategy - ortools-rolling), mean [95% CI, resampling DAGs]:

| vs reference | makespan (s) | cost ($) | $ per completed task | 429s | OOMs | budget violations | success rate |
|---|---|---|---|---|---|---|---|
| greedy-cheapest | 44.6 [22.8, 71.7] | 0.0011 [-0.0036, 0.0064] | 0.00006 [-0.00012, 0.00029] | 9.22 [4.48, 14.73] | 0.03 [0.00, 0.08] | 0.03 [-0.10, 0.18] | 0.001 [0.000, 0.003] |
| greedy-heft | 98.8 [59.9, 140.6] | 0.0103 [0.0073, 0.0133] | 0.00036 [0.00026, 0.00045] | -0.53 [-1.05, -0.10] | 0.02 [0.00, 0.05] | 0.35 [0.20, 0.50] | -0.004 [-0.010, 0.000] |
| llm-router-mock | 60.6 [35.5, 85.0] | 0.6360 [0.5525, 0.7195] | 0.02148 [0.02003, 0.02294] | 37.03 [30.50, 43.90] | -0.02 [-0.05, 0.00] | 0.62 [0.52, 0.72] | 0.026 [0.005, 0.054] |

Per-DAG outcomes (DAG mean over realizations; tie = within 0.5%):

| vs reference | makespan (rolling better / other better / tie) | cost_usd (rolling better / other better / tie) |
|---|---|---|
| greedy-cheapest | 16 / 4 / 0 | 7 / 13 / 0 |
| greedy-heft | 17 / 2 / 1 | 19 / 1 / 0 |
| llm-router-mock | 17 / 3 / 0 | 20 / 0 / 0 |

`neuro-orch report results/benchmark-0.json` generates every table in this section. The raw per-run
numbers are in [`results/benchmark-0.json`](results/benchmark-0.json).

How to read them:

- `greedy-heft` is the strongest baseline. It ranks tasks by upward rank, picks the agent that finishes
  earliest, and respects concurrency, the same rate-window shadow and a budget reserve that includes
  running work. CP-SAT finishes 98.8 s sooner on average (CI [59.9, 140.6]) and costs 11% less, and it
  is faster on 17 of the 20 DAGs. HEFT takes fewer 429s, 0.53 per run (CI [0.10, 1.05]), because its
  greedy choices leave more slack in the rate windows.
- Against `greedy-cheapest`, cost is tied. CP-SAT is 44.6 s faster and takes 9.2 fewer 429s per run,
  because greedy-cheapest ignores rate windows. greedy-cheapest wins on cost on 13 of 20 DAGs, by small
  margins.
- `llm-router-mock` has the best success rate: 1.000 against 0.974 (CI [0.005, 0.054]). It always sends
  a task to its most reliable model, which costs 9× as much and draws 38 429s per run, because it
  ignores capacity.

### Ablations: what re-planning buys

Four variants ran on the same seeds and random numbers and are reported apart from the comparison.
`ortools-static` solves the same CP-SAT model once at t=0 and never re-solves. Spawned subtasks, which
its plan cannot know about, go to the cheapest eligible agent: 2.57 tasks per run on average.
`ortools-rolling-risk0` drops the risk term from the objective, as a post-hoc sensitivity check. The two
v0.2 variants, `ortools-rolling-paidref` and `ortools-rolling-priced`, are explained
[below](#v02-what-the-budget-costs-in-time). Their rows on these seeds are for comparison only, because
these seeds suggested the hypothesis they test.

Ablations (same seeds and random numbers, reported apart from the comparison):

| strategy | makespan (s) | cost ($) | $ per completed task | 429s | OOMs | budget violations | success rate |
|---|---|---|---|---|---|---|---|
| ortools-rolling-paidref | 112.9 | 0.0800 | 0.00277 | 1.47 | 0.02 | 0.38 | 0.974 |
| ortools-rolling-priced | 106.5 | 0.0802 | 0.00277 | 1.40 | 0.00 | 0.40 | 0.976 |
| ortools-rolling-risk0 | 113.6 | 0.0768 | 0.00268 | 1.18 | 0.03 | 0.27 | 0.973 |
| ortools-static | 98.5 | 0.0817 | 0.00285 | 1.53 | 0.02 | 0.38 | 0.964 |

Tasks per run dispatched without a CP-SAT plan: ortools-rolling-paidref 0.00, ortools-rolling-priced 0.00, ortools-rolling-risk0 0.00, ortools-static 2.57.

| vs reference | makespan (s) | cost ($) | $ per completed task | 429s | OOMs | budget violations | success rate |
|---|---|---|---|---|---|---|---|
| ortools-rolling-paidref | -10.3 [-24.0, -2.0] | 0.0003 [-0.0001, 0.0006] | 0.00001 [0.00000, 0.00002] | 0.15 [-0.03, 0.37] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] |
| ortools-rolling-priced | -16.6 [-29.9, -5.3] | 0.0005 [0.0002, 0.0007] | 0.00001 [0.00000, 0.00002] | 0.08 [0.02, 0.17] | -0.02 [-0.05, 0.00] | 0.02 [0.00, 0.05] | 0.001 [0.000, 0.003] |
| ortools-rolling-risk0 | -9.6 [-19.2, -1.3] | -0.0030 [-0.0048, -0.0015] | -0.00008 [-0.00013, -0.00004] | -0.13 [-0.55, 0.23] | 0.02 [0.00, 0.05] | -0.12 [-0.20, -0.03] | -0.002 [-0.005, 0.001] |
| ortools-static | -24.6 [-42.6, -8.8] | 0.0019 [-0.0020, 0.0058] | 0.00009 [-0.00001, 0.00022] | 0.22 [-0.22, 0.63] | 0.00 [0.00, 0.00] | 0.00 [-0.08, 0.10] | -0.011 [-0.032, 0.001] |

| vs reference | makespan (rolling better / other better / tie) | cost_usd (rolling better / other better / tie) |
|---|---|---|
| ortools-rolling-paidref | 3 / 11 / 6 | 6 / 1 / 13 |
| ortools-rolling-priced | 2 / 9 / 9 | 8 / 0 / 12 |
| ortools-rolling-risk0 | 4 / 12 / 4 | 0 / 15 / 5 |
| ortools-static | 5 / 14 / 1 | 12 / 6 / 2 |

The static variant is faster than the rolling planner: 24.6 s on average (CI [8.8, 42.6]), and faster on
14 of the 20 DAGs. Cost and success rate are tied. In v0.1 the explanation was budget relaxation,
plausible but not established; v0.2 tested it on fresh seeds (next section). When realized spending
runs past what the remaining budget allows, the re-solve's lexicographic relaxation first minimizes
the overspend, so every remaining task goes to its cheapest eligible agent (70 of 70 such dispatches
on the tuning seeds). In this fleet the shift lands mostly on the free local model, the slowest agent and limited to one task at a time: its share of rolling's
dispatches rises from about 3% to 28% after the first relaxation. The static plan never sees the
realized spend. In the 19 rolling runs with at least one budget relaxation, static is 61.4 s faster; in
the 41 runs without one, the gap is 7.6 s. That run-level split overstates the evidence, though: at the
DAG level the number of relaxations correlates with the gap at r = -0.45, with a 95% cluster-bootstrap
CI of [-0.85, 0.03] that includes zero, and DAGs that hit the budget may be harder in other ways. One
more confound: static sends the 2.57 spawned tasks per run to their cheapest agent without consulting
the budget. The run-level numbers are in `analysis.budget_panic` in the results file.

Dropping the risk term makes plans 9.6 s faster (CI [1.3, 19.2]) and slightly cheaper, with a success
rate that is statistically tied on these seeds. It was evaluated after the fact on the reporting seeds
and did not change any default. On the fresh v0.2 seeds it lowers success rate by 1 point (below).

### v0.2: what the budget costs in time

v0.2 tested the budget explanation on seeds the earlier analysis never saw. The rules were committed in
[`results/preregistration-0.2.md`](results/preregistration-0.2.md) before the penalty sweep and before
any fresh-seed run. Diagnostics on the tuning seeds 1000-1019 had found two things. Every rolling
variant that ran faster also overspent more, so most of the gap is a trade between speed and budget.
And the cost term's reference, the cost of the cheapest plan, collapses to 1 micro-dollar once only free
work is left, after which cost outweighs everything else in the objective.

Two opt-in variants test those findings. Both are off by default, so the v0.1 strategy rows above are
byte-identical to v0.1.

- `ortools-rolling-paidref` sets `SolverConfig(cost_ref="paid")`: the cost term is normalized by at
  least the cheapest plan over paid agents.
- `ortools-rolling-priced` sets `SolverConfig(overspend_penalty=2.0)`. When the budget cannot be met, one
  solve charges each overspent micro-dollar 2× the cost coefficient on top of the cost term, so
  overspending weighs 3× normal spending and is traded against time. v0.1 instead minimizes the
  overspend first, which sends the remaining work to the cheapest, slowest agents. The value 2 came from
  a grid of seven values on the tuning seeds, picked by the frozen rule
  ([`results/sweep-0.2-1000.json`](results/sweep-0.2-1000.json)).

The confirmation used 80 fresh DAGs (seeds 2000-2079, 3 realizations each, 240 paired runs), because 20
could not detect a 5 s effect. The results below come from its first run, and the verdicts were decided
on that run. The pre-registration says the run is not repeated. We departed from that once, after v0.2.0
was released, and re-ran the same benchmark to re-measure solver time
([solver overhead](#solver-overhead)). `benchmark-2000.json` came out byte-identical, and nothing was
re-tuned. Against `ortools-rolling`, mean [95% CI over DAGs]:

| variant | makespan (s) | cost ($) | budget overrun ($) | success rate | faster / slower / tied DAGs |
|---|---|---|---|---|---|
| ortools-rolling-paidref | -1.4 [-4.0, 1.6] | 0.0003 [0.0001, 0.0006] | 0.0001 [0.0000, 0.0002] | -0.000 [-0.001, 0.000] | 31 / 12 / 37 |
| ortools-rolling-priced | -15.2 [-23.2, -8.5] | 0.0005 [0.0003, 0.0007] | 0.0004 [0.0003, 0.0006] | 0.003 [0.000, 0.009] | 36 / 4 / 40 |
| ortools-static | -21.2 [-31.0, -12.5] | 0.0009 [-0.0005, 0.0024] | 0.0010 [0.0003, 0.0017] | -0.010 [-0.021, 0.000] | 54 / 17 / 9 |

On these seeds `ortools-rolling` averages 130.8 s and $0.0967 per run.

- The cost-reference fix did not replicate. Its -10.3 s on seeds 0-19 shrank to -1.4 s, with a CI that
  includes zero. It failed the pre-registered rule, so it stays an ablation and the default is
  unchanged. Judged on seeds 0-19 alone, it would have shipped.
- Pricing the overspend did replicate. It wins back 15.2 of static's 21.2 s, about 72%, for 0.04 cents
  more overspend per run, and it is faster on 36 DAGs and slower on 4. It differs from `ortools-rolling`
  only in solves whose budget can no longer be met, so that is where the time was being lost. v0.1 had
  only a correlation; this is the direct test, and it supports the budget explanation.
- `ortools-rolling-priced` is opt-in because it spends more by design. Whether 15 s is worth $0.0004 is
  the user's call, not the planner's.
- Static stays fastest. Compared directly, a contrast computed after the fact, it beats
  `ortools-rolling-priced` by 5.9 s (CI [1.4, 11.6]) but completes 1.3 points fewer tasks (CI [0.5,
  2.4]). Their overspend is tied (CI includes zero).
- One v0.1 conclusion did not hold up. On these seeds, dropping the risk term costs 1.0 point of success
  rate (CI [0.3, 1.9]); on seeds 0-19 the two were tied.

The main comparison replicates on the fresh seeds. HEFT is 142.4 s slower (CI [117.6, 168.0]) and
$0.013 dearer per run, and slower on 78 of 80 DAGs. `neuro-orch report results/benchmark-2000.json`
prints the full tables.

A caveat on `cost_ref="paid"`: when budget and deadline are both infeasible, it also changes how the
lexicographic solve weighs one against the other. The benchmark DAGs have no deadlines, so the results
above are not affected.

### Solver overhead

Solver time is wall-clock time, so it depends on the machine and its load. It is not charged to the
simulated clock. For `ortools-rolling`:

| seeds | solves per run | median solve | p99 solve | slowest solve | solve time per run, mean / max | mean makespan |
|---|---|---|---|---|---|---|
| 0-19 | 21 | 20 ms | 770 ms | 2.4 s | 1.1 s / 6.7 s | 123 s |
| 2000-2079 | 23 | 27 ms | 1.6 s | 6.0 s | 1.9 s / 31.9 s | 131 s |

`ortools-rolling-priced` costs about the same to solve: median 27 ms, p99 1.4 s and 1.8 s per run on
seeds 2000-2079. On average, solving adds 1 to 1.5% to the makespan. The tail is worse: in the worst of
the 240 fresh-seed runs the solves add up to 31.9 s against a 98 s makespan, and 9 runs spend more than
10 s solving.

Repeat runs of the same benchmark differ in timing but not in results. The 2000-2079 row comes from a
rerun with no other benchmark running, and `benchmark-2000.json` came out byte-identical. The first run,
which shared the CPU with another benchmark, was faster (median 21 ms, mean 1.3 s per run), so read
these numbers as a rough scale. [`results/timing-0.json`](results/timing-0.json) and
[`results/timing-2000.json`](results/timing-2000.json) also give, per run, makespan plus total solve
time as a pessimistic bound, as if every solve blocked dispatching.

### What was tuned, and on which seeds

The benchmark fleet's limits, the budget rule (1.25× the cheapest paid assignment) and the objective
weights were tuned only on DAG seeds 1000-1019. The tables use seeds 0-19, which were not used for
tuning. The objective weights moved from `(0.5, 0.3, 0.2)` to `(0.45, 0.45, 0.1)` for makespan, cost and
risk, because the risk term's tiny lower bound made it dominate.

The reporting seeds were run several times, each time because of a bug or a measurement fix, never to
improve a number:

1. A task backing off after a 429 was pinned to its agent while its slot had gone to another task, so 3
   of 1,204 re-solves were infeasible (`6990488`).
2. Model speeds changed from hand-set to measured, and the measurement was redone after a second fix
   turned thinking off for workflow steps (below).
3. A review of the method against the code found four bugs, all fixed before the final run (`0491e2e`):
   - spawned tasks could stall after a failed re-solve
   - backoff jitter could exceed its 60 s cap
   - the 429 counter did not reset after other failures
   - HEFT did not reserve the cost of running work, which the CP-SAT planner does

The ablations and the budget-relaxation analysis were added before the final run.

v0.2 followed the same split. The penalty grid was swept on seeds 1000-1019 only, the selection rule was
committed before the sweep, and seeds 2000-2079 first ran after the rule and λ were fixed. They were
re-run once, after the v0.2.0 release, only to re-measure solver time; the results were byte-identical.
Seeds 0-19 were re-run only to add the v0.2 ablations; the v0.1 strategy rows came out byte-identical.

### Reproduce

```bash
uv sync
uv run neuro-orch benchmark --seed 0      # about 4 minutes on a laptop, including the ablations
cmp results/benchmark-0.json <(git show HEAD:results/benchmark-0.json)
uv run neuro-orch benchmark --seed 2000 --n 80   # the v0.2 confirmation, about 16 minutes
```

Verified on Windows 11 with Python 3.14 and ortools 9.15.6755: `benchmark-0.json` is byte-identical
across reruns and across interpreter hash seeds. Another platform or ortools build may take a different
search path and produce different numbers, so treat the committed file as the reference. The test
`tests/integration/test_end_to_end.py` checks this. Two things make it hold. CP-SAT runs with one worker
and a deterministic-time budget, because the 8-worker portfolio returns different optimal plans run to
run. Every random draw is seeded from `blake2b`, never from `hash()`.

## Demo

The animation at the top is [`results/demo.cast`](results/demo.cast), rendered to SVG with
[svg-term-cli](https://github.com/marionebl/svg-term-cli). It replays one benchmark-fleet run (DAG
seed 3, environment seed 7) in the terminal dashboard, showing the agent timeline, DAG state, solver
time per re-solve and the running cost.

```bash
asciinema play results/demo.cast
uv run neuro-orch replay results/runs/demo.jsonl --speed 30   # after `neuro-orch run` (below)
```

## Install and use

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run neuro-orch run --template research_report             # plan + execute against the mock env
uv run neuro-orch run --random-seed 3 --fleet benchmark --seed 7 --log results/runs/demo.jsonl
uv run neuro-orch replay results/runs/demo.jsonl              # live dashboard from the event log
uv run neuro-orch benchmark --seed 1000 --n 5 --out results/runs   # quick check on tuning seeds
uv run neuro-orch report results/benchmark-0.json             # the README tables from the JSON
uv run python examples/quickstart.py                          # the Python API in 40 lines
```

Running against real models with `--runner litellm` needs the key of every provider in the fleet. The
default fleet needs both `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`, and its `ollama/llama3` agent needs a
local Ollama server. `--fleet cloud` drops the local agent for machines without Ollama or a GPU.
The CLI checks the keys before making any call. `--goal "..."` sets what the workflow is for; every
template has a default. `--planner llm --goal "..."` asks a model to break the goal down into a DAG. The
result is checked against the schema, cycles, known skills and size, with one retry on failure.
`neuro-orch calibrate` measures each model's speed (below) for a few cents.

## How it works

### The CP-SAT model

[`src/neuro_orch/scheduling/`](src/neuro_orch/scheduling) builds one model per (re-)solve:

- Assignment: Each (task, agent) pair that passes the pre-solve filter gets a boolean `x[t,a]` and an
  optional interval. The filter checks skills, `max_context ≥ 1.2 × estimated tokens`, minimum
  reliability, and that the task's tokens fit inside the provider's TPM. All of a task's intervals share
  its start and end variables, and `ExactlyOne(x[t,·])` holds.
- Precedence: `start[j] ≥ end[i]` for every dependency. Finished and running dependencies enter as
  constants.
- Concurrency: one `AddCumulative` per agent, capacity `max_concurrent`. Running tasks are fixed
  intervals.
- Rate limits: Providers meter tokens when a request is made. So every pair also gets a 60-second
  "window" interval `[start, start+60)` sharing the same presence literal. Two `AddCumulative` calls per
  provider, one for tokens (capacity TPM) and one for requests (capacity RPM), encode the sliding window
  exactly, so no time buckets are needed. Requests sent in the last 60 s carry into each re-solve as fixed
  windows.
- Budget: `Σ cost[t,a]·x[t,a] ≤ remaining budget`, in integer micro-dollars. The estimated cost of
  work already running is reserved first.
- Objective: a weighted sum of makespan, cost and risk, where risk is
  `Σ (1 - reliability)·priority·x`. Each term is divided by its lower bound. That makes terms with a tiny
  lower bound (risk) weigh more than their nominal weight, which is why the weights were tuned (above).
- Infeasibility: if the budget or deadline cannot be met, a second, lexicographic solve runs: first
  minimize the slack (each slack scaled to its own unit), then fix it and optimize the objective. The
  families with slack above zero are reported as the bottleneck. CP-SAT's assumption cores came back
  non-minimal in testing, so they are not used. With `SolverConfig(overspend_penalty=λ)` the slack is
  priced into one solve instead ([v0.2](#v02-what-the-budget-costs-in-time)).

### The rolling horizon

[`src/neuro_orch/execution/engine.py`](src/neuro_orch/execution/engine.py) is a discrete-event async
loop. In mock mode it runs on a virtual clock, so a 40-task workflow finishes in milliseconds. With the
LiteLLM runner it awaits real calls. The `ortools-rolling` strategy dispatches by the plan, gated by a
shadow copy of each provider's rate window. It re-solves when one of these happens:

- a task's duration misses the plan by more than 25%
- an attempt fails
- a research task spawns fact-check subtasks

Running tasks stay pinned and the previous plan is the warm-start hint. A task the current plan does
not cover, for example a subtask spawned after a failed re-solve, goes to the cheapest eligible agent
that fits. On a 429, a task backs off for `min(60, 2·2^j·(1 + 0.25u))` seconds after its j-th
consecutive 429 (j from 0, u a deterministic jitter) and keeps its attempt number, so its random draw
stays paired across strategies. Any other outcome resets the count, and the 13th 429 in a row counts as
a failed attempt.

In real runs each task's prompt carries the workflow goal, the task, and the outputs of the tasks it
depends on, so the steps form a real pipeline. Upstream text is clipped to 16,000 characters per prompt.

### Model speeds are measured

`neuro-orch calibrate` sends short real requests to each model at three output lengths, two calls each
after one discarded warm-up call, and fits `duration = latency + tokens / speed` by least squares. The
result is [`presets/calibration.json`](src/neuro_orch/presets/calibration.json), which the fleet presets
load at import:

| model | latency (s) | tokens/s | fit RMSE (s) |
|---|---|---|---|
| claude-haiku-5-5 | 0.41 | 222 | 0.04 |
| claude-opus-5-5 | 0.46 | 117 | 0.18 |
| claude-sonnet-5-5 | 0.77 | 154 | 0.32 |
| gpt-4o-mini | 0.31 | 67 | 0.10 |

Probes run with the same settings as workflow steps. That matters on Claude 5.x models: with default
thinking, a long prompt spent its whole token budget on hidden reasoning and returned nothing, even at
low effort. Steps therefore run with thinking off where the model allows it (Haiku), `between_tools` on
Sonnet, and low effort with 1,024 extra tokens on Opus, whose thinking cannot be turned off. The local
Llama agent keeps assumed speeds; it is not part of the cloud fleet.

### The mock environment

[`MockEnvironment`](src/neuro_orch/execution/runners/mock.py) is the ground truth every strategy is
scored against:

- realized tokens are log-normal around the estimates (σ = 0.35)
- latency jitters
- a task fails with probability `1 - reliability`
- an over-context request is an OOM
- a request that the provider's real window or the agent's concurrency can't admit gets a 429
- a research task spawns 2 fact-check children with probability 0.3

Draws are keyed on `(seed, task, attempt)`, never on the agent or the strategy.

## A live run

[`examples/live_run/`](examples/live_run) holds one run of the `research_report` template against the
real APIs on `--fleet cloud`: 11 tasks, all successful, no 429s, 58 s, about $0.03 at list prices. The
final step's output is [`report.md`](examples/live_run/report.md), a 1,255-word report on solid-state
EV batteries built from the research, summaries and fact-check steps before it. No step was truncated
and none used hidden reasoning tokens.

The run also shows where the planner's inputs are rough. Models wrote 1.5 to 2 times the output the
template estimates, so most tasks ran longer than planned and the planner re-solved 9 times. The token
estimates in the templates are hand-set, and closing that gap is a modelling problem, not a solver one.

## Project layout

```
src/neuro_orch/
├── core/          domain models (tasks, agents, plans, events) and runtime state
├── scheduling/    the CP-SAT model: request, eligibility, builder, solver
├── execution/     discrete-event engine and runners (mock, LiteLLM)
├── planning/      templates, seeded random DAGs, LLM decomposition
├── strategies/    ortools-rolling and the three baselines
├── benchmark/     metrics, driver, reports
├── presets/       default and benchmark fleets
└── interface/     CLI and replay dashboard
tests/
├── unit/          one folder per package
└── integration/   end-to-end and cross-process reproducibility
examples/          API quickstart, a recorded LLM-planner run, a recorded live run
results/           published benchmark JSON and the demo recording
```

Development: `uv run pytest` (220 tests, 96% coverage), `uv run ruff check .`, `uv run mypy` (strict).

## Limitations

- The benchmark runs against a simulator, not real APIs. The simulator follows the model's rules (request-
  time metering, concurrency, per-attempt failures), and that helps a planner which models those same
  rules. The noise is real, though: realized tokens drift from the plan, so CP-SAT still takes 429s.
- Prices and rate limits are illustrative, as of 2026-11, and editable in
  [`presets/fleets.py`](src/neuro_orch/presets/fleets.py).
- The budget only covers the tasks known at the start. Spawned fact-check tasks cost extra, which is one
  reason every strategy overruns the budget on some runs.
- `--planner llm` has run live once, recorded in [`examples/llm_plan_example/`](examples/llm_plan_example)
  with the goal, the validated 13-task DAG and the event log of its mock execution. Live execution has
  one recorded run ([above](#a-live-run)); real-API behaviour beyond that is covered by mocked tests.
- Rolling re-planning still loses to solving once when the budget binds. Pricing the overspend closes
  about 70% of the gap by spending a little more ([v0.2](#v02-what-the-budget-costs-in-time)). With the
  default settings the planner stays closer to the budget and is slower.
- CI passes on Ubuntu and Windows with Python 3.13 and 3.14, including the cross-process
  reproducibility test. The published `benchmark-0.json` itself was produced and byte-checked on
  Windows only; whether Linux reproduces the same bytes has not been compared.

## License

MIT, see [LICENSE](LICENSE).
