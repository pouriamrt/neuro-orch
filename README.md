# neuro-orch

Deterministic **CP-SAT** (Google OR-Tools) rolling-horizon scheduler that assigns the tasks of an LLM workflow
DAG to a fleet of heterogeneous agents. It respects skills, context windows, concurrency, provider TPM/RPM
limits and a dollar budget. It re-solves when stochastic reality drifts from the plan.

> Status: under construction. A benchmark, a demo recording and a reproduction guide will land here.

## Quickstart

```bash
uv sync
uv run pytest
```

## License

MIT
