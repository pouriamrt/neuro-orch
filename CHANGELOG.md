# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [SemVer](https://semver.org/).

## [Unreleased]

### Fixed
- The README's solver-overhead numbers came from an older `timing-0.json` than the published one
  (median 15 ms, p99 581 ms, 0.83 s per run). They now match the committed files: 20 ms, 770 ms and
  1.1 s on seeds 0-19. Seeds 2000-2079 are added from a rerun with no other benchmark running.
- The README said seeds 2000-2079 ran once. It now discloses that timing rerun, which departs from the
  pre-registration's "not repeated" rule. `benchmark-2000.json` came out byte-identical, and no result
  or verdict changed.

## [0.2.0] - 2026-11-29

### Added
- `SolverConfig(overspend_penalty=λ)`: when the budget or deadline cannot be met, one solve prices the
  slack (an overspent micro-USD weighs 1 + λ) instead of minimizing it first. Opt-in ablation
  `ortools-rolling-priced` (λ = 2). On 80 fresh DAGs it is 15.2 s faster than `ortools-rolling`
  (CI [8.5, 23.2]) for $0.0004 more overspend per run.
- `SolverConfig(cost_ref="paid")`: normalizes the cost term by at least the cheapest paid plan.
  Ablation `ortools-rolling-paidref`. It did not meet its pre-registered promotion rule on the fresh
  seeds (-1.4 s, CI [-4.0, 1.6]), so the default is unchanged.
- `results/preregistration-0.2.md`, the tuning sweep `results/sweep-0.2-1000.json`, and the
  confirmation run `results/benchmark-2000.json` (seeds 2000-2079).

### Changed
- `results/benchmark-0.json` gains the two new ablations. Every v0.1 strategy and ablation block is
  byte-identical.

## [0.1.0] - 2026-11-29

### Added
- Real runs pass each task's parents' outputs and the workflow goal into its prompt, so steps form a
  pipeline. Outputs, truncation and hidden reasoning tokens are recorded in the event log.
- `neuro-orch calibrate`: measures each model's latency and tokens/sec (least-squares fit, warm-up call,
  repeated probes, RMSE). Fleets load the packaged `calibration.json`.
- Ablations `ortools-static` (solve once) and `ortools-rolling-risk0`, reported apart from the main
  comparison.
- Per-DAG win/loss/tie counts, the DAG-cluster bootstrap and solver-overhead statistics.
- A budget-relaxation analysis (`analysis.budget_panic`) in the results file.
- `--fleet cloud`, workflow goals, and descriptive template task names.

### Fixed
- Spawned tasks could stall after a failed re-solve (shared fallback dispatch).
- Backoff jitter could exceed the 60 s cap.
- The consecutive-429 counter did not reset after other failures.
- HEFT did not reserve the cost of running work.
- `neuro-orch calibrate` wrote to the packaged calibration by default, which silently changed the
  benchmark fleet. It now writes `results/calibration.json`, results record the calibration sha256 and
  the exact speeds used, and a test guard fails if any test touches the packaged file.
- Thinking settings match exact Claude 5.x model ids; older Claude models get none. Upstream context
  in prompts is now a true 16,000-character cap.
- Workflow steps ran with default model thinking, which could spend the whole output budget on hidden
  reasoning. Thinking is now off where the model allows it, with low effort and headroom elsewhere.

### Earlier in this release

### Added
- CP-SAT scheduler with one optional interval per feasible (task, agent) pair. It handles precedence,
  per-agent concurrency, exact 60-s sliding-window TPM/RPM per provider (with carry-over between
  re-solves), a budget and an optional deadline.
- Weighted makespan/cost/risk objective, each term normalized by a lower bound.
- Lexicographic relaxation that reports which soft constraint (budget, deadline) is the bottleneck.
- Discrete-event async engine with a virtual clock (mock) or a real clock (LiteLLM). It handles
  deterministic 429 backoff, retries, skipped descendants and spawned subtasks.
- `ortools-rolling` strategy that re-solves on duration deviation, failure and spawning, plus three
  baselines: `greedy-heft`, `greedy-cheapest` and `llm-router-mock`.
- Seeded mock environment with common random numbers across strategies; LiteLLM runner with a key
  pre-flight check.
- Planning from templates, a seeded random DAG generator, and LLM decomposition with validation and
  one retry.
- Benchmark driver, paired bootstrap CIs, byte-identical results JSON and a markdown report.
- Typer CLI (`run`, `replay`, `benchmark`, `report`) and a Rich replay dashboard with asciinema
  recording.
- Published results for seeds 0-19 (`results/benchmark-0.json`) and a demo recording.

### Notes
- `litellm` is a core dependency, imported lazily (it resolves cleanly on Python 3.14).
- Objective weights `(0.45, 0.45, 0.1)` were tuned on seeds 1000-1019 only.
- Fixed before publishing: tasks in 429 backoff were pinned to their agent, which could make a
  re-solve infeasible (3 of 1,204 re-solves in the first reporting run).
