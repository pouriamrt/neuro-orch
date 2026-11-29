# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [SemVer](https://semver.org/).

## [Unreleased]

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
