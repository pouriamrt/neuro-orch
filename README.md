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

- Against a capacity-aware HEFT baseline, it finishes **17% sooner** and costs **5.6% less**, with paired
  95% CIs that exclude zero ([results](#results)).
- Provider rate limits are encoded exactly. Each request gets a 60-second interval, and cumulative
  constraints handle the sliding TPM/RPM window, so there are no time buckets.
- The numbers are reproducible: `results/benchmark-0.json` is byte-identical on rerun, and a test checks
  it across interpreter hash seeds.
- The comparison is honest. Tuning and reporting seeds are disjoint, the baselines are not strawmen,
  and the one metric a baseline wins is reported.

**Contents:** [Results](#results) · [Install and use](#install-and-use) · [How it works](#how-it-works) ·
[Project layout](#project-layout) · [Limitations](#limitations)

## Results

Each strategy ran 20 random DAGs (15 to 40 tasks), each with 3 random realizations, for 60 runs per
strategy. Every strategy faces the same realized token counts, failures and spawned tasks (common random
numbers), so the comparison is paired. The fleet has rate limits, concurrency caps and a budget, all
tight enough to bind.

| strategy | makespan (s) | cost ($) | $ per completed task | 429s | OOMs | budget violations | success rate |
|---|---|---|---|---|---|---|---|
| **ortools-rolling** | 117.6 | 0.0795 | 0.00274 | 1.23 | 0.03 | 0.37 | 0.975 |
| greedy-cheapest | 161.1 | 0.0794 | 0.00278 | 9.73 | 0.05 | 0.38 | 0.965 |
| greedy-heft | 142.0 | 0.0842 | 0.00290 | 1.20 | 0.03 | 0.57 | 0.975 |
| llm-router-mock | 464.9 | 0.7158 | 0.02423 | 54.13 | 0.00 | 1.00 | 1.000 |

Paired difference (baseline minus ortools-rolling), mean [95% CI]. The bootstrap resamples the 20 DAGs,
with each DAG's 3 realizations averaged first, because runs of the same DAG are not independent.
Positive means the baseline is higher:

| baseline | makespan (s) | cost ($) | $ per completed task | 429s | OOMs | budget violations | success rate |
|---|---|---|---|---|---|---|---|
| greedy-cheapest | 43.5 [15.0, 76.1] | -0.0000 [-0.0040, 0.0043] | 0.00004 [-0.00008, 0.00020] | 8.50 [4.18, 13.28] | 0.02 [-0.03, 0.07] | 0.02 [-0.10, 0.17] | -0.010 [-0.031, 0.002] |
| greedy-heft | 24.4 [7.4, 42.0] | 0.0047 [0.0025, 0.0070] | 0.00016 [0.00008, 0.00023] | -0.03 [-0.38, 0.28] | 0.00 [-0.05, 0.05] | 0.20 [0.08, 0.33] | -0.000 [-0.002, 0.001] |
| llm-router-mock | 347.3 [303.6, 393.8] | 0.6363 [0.5533, 0.7196] | 0.02149 [0.02005, 0.02295] | 52.90 [43.82, 62.83] | -0.03 [-0.08, 0.00] | 0.63 [0.52, 0.75] | 0.025 [0.004, 0.055] |

`neuro-orch report results/benchmark-0.json` generates both tables. The raw per-run numbers are in
[`results/benchmark-0.json`](results/benchmark-0.json).

How to read them:

- `greedy-heft` is the strongest baseline. It ranks tasks by upward rank, picks the agent that finishes
  earliest, and respects concurrency, the same rate-window shadow and a budget reserve. CP-SAT finishes
  17% sooner and costs 5.6% less, and both confidence intervals exclude zero after resampling by DAG. It also breaks the budget
  on 12 fewer of the 60 runs. 429s, OOMs and success rate are statistically tied.
- Against `greedy-cheapest`, cost and success rate are tied. CP-SAT is 43.5 s faster and takes 8.5
  fewer 429s per run, because greedy-cheapest ignores rate windows.
- `llm-router-mock` has the best success rate: 1.000 against 0.975 (CI [0.004, 0.055]). It always sends
  a task to its most reliable model. That costs 9× as much, takes 4× as long, and draws 54 429s per
  run, because it ignores capacity.
- CP-SAT re-solves about 20 times per run, with a median solve time of 23 ms and a p95 of 129 ms.
  Solver wall time goes in [`results/timing-0.json`](results/timing-0.json) and is not charged to the
  simulated clock.

### What was tuned, and on which seeds

The benchmark fleet, the budget rule (1.25× the cheapest paid assignment) and the objective weights were
tuned only on DAG seeds 1000-1019. The tables use seeds 0-19, which were not used for tuning.

The objective weights moved from `(0.5, 0.3, 0.2)` to `(0.45, 0.45, 0.1)` for makespan, cost and risk.
Each term is normalized by its lower bound, and with the old weights the risk term dominated and pushed
plans toward expensive, slow agents.

One bug was fixed after the first reporting run, which logged 3 failed re-solves out of 1,204 on seeds
0-19. A task backing off after a 429 was pinned to its agent while that slot had already gone to another
task, which made the model infeasible. Commit `6990488` fixes it and adds a regression test. The numbers
above are from the rerun after that fix, and nothing was tuned between the two runs.

### Reproduce

```bash
uv sync
uv run neuro-orch benchmark --seed 0      # about 80 s on a laptop
cmp results/benchmark-0.json <(git show HEAD:results/benchmark-0.json)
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
uv run python examples/quickstart.py                          # the Python API in 40 lines
```

Running against real models with `--runner litellm` needs the key of every provider in the fleet. The
default fleet needs both `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`, and its `ollama/llama3` agent needs a
local Ollama server. `--fleet cloud` drops the local agent for machines without Ollama or a GPU.
The CLI checks the keys before making any call. `--planner llm --goal "..."` asks a model to break a goal
down into a DAG. The result is checked against the schema, cycles and known skills, with one retry on
failure.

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
  non-minimal in testing, so they are not used.

### The rolling horizon

[`src/neuro_orch/execution/engine.py`](src/neuro_orch/execution/engine.py) is a discrete-event async
loop. In mock mode it runs on a virtual clock, so a 40-task workflow finishes in milliseconds. With the
LiteLLM runner it awaits real calls. The `ortools-rolling` strategy dispatches by the plan, gated by a
shadow copy of each provider's rate window. It re-solves when one of these happens:

- a task's duration misses the plan by more than 25%
- an attempt fails
- a research task spawns fact-check subtasks

Running tasks stay pinned and the previous plan is the warm-start hint. On a 429, a task backs off
exponentially with deterministic jitter and keeps its attempt number, so its random draw stays paired
across strategies. After 12 back-offs in a row, the next 429 counts as a failed attempt.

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
examples/          runnable API example
results/           published benchmark JSON and the demo recording
```

Development: `uv run pytest` (166 tests, 96% coverage), `uv run ruff check .`, `uv run mypy` (strict).

## Limitations

- The benchmark runs against a simulator, not real APIs. The simulator follows the model's rules (request-
  time metering, concurrency, per-attempt failures), and that helps a planner which models those same
  rules. The noise is real, though: realized tokens drift from the plan, so CP-SAT still takes 429s.
- The fleet numbers and prices are illustrative, as of 2026-11, and editable in
  [`presets/fleets.py`](src/neuro_orch/presets/fleets.py).
- The budget only covers the tasks known at the start. Spawned fact-check tasks cost extra, which is one
  reason every strategy overruns the budget on some runs.
- `--planner llm` has run live once, recorded in [`examples/llm_plan_example/`](examples/llm_plan_example)
  with the goal, the validated 13-task DAG and the event log of its mock execution. Live execution
  (`--runner litellm`) has also run once: [`examples/live_run/run.jsonl`](examples/live_run/run.jsonl)
  holds the `research_report` template on `--fleet cloud`, with 11 tasks, 100% success, no 429s, 18.8 s
  and about $0.003. That run exposed two gaps. The default prompt sends only the task name and skills,
  not the parents' outputs, so real input was about 30 tokens against estimates of 400 to 3,000, and the
  tasks are not yet a real pipeline. The fleet's speed estimates are also conservative: calls took 1 to
  3 s where 3 to 14 s were planned, so every completion triggered a re-solve, each taking 2 to 16 ms.
- CI passes on Ubuntu and Windows with Python 3.13 and 3.14, including the cross-process
  reproducibility test. The published `benchmark-0.json` itself was produced and byte-checked on
  Windows only; whether Linux reproduces the same bytes has not been compared.

## License

MIT, see [LICENSE](LICENSE).
