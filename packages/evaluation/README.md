# gigacity-evaluation

D owns dataset manifests, causal replay, baseline comparisons, and scoring within
the C/D team. Keep answer/event labels separate from online inference inputs.
Import shared types from `gigacity_contracts`. Add unit tests under `tests/`.

This package also holds the experiment orchestrator
(`python -m gigacity_evaluation run|sweep|compare|cleanup`); see
[docs/EXPERIMENT_INFRASTRUCTURE.md](../../docs/EXPERIMENT_INFRASTRUCTURE.md).

| Module | Purpose |
|---|---|
| `spec` | Experiment file schema, validation, profile resolution, sweeps |
| `infrastructure` | Edge and central infrastructure profiles, start scripts, RunPod pod bodies |
| `deploy` | Local, existing, and RunPod deployments; resource tracking; teardown |
| `edge_agent` | HTTP agent that runs A/B's runner per arm on an edge node |
| `orchestrator` | One run end to end: deploy, run, collect, evaluate, report |
| `metrics` | Per-window join of edge and central records; system and quality metrics |
| `compare` | Comparison tables and charts across saved runs |
| `mock_data` | Synthetic clips, questions, and labels for zero-GPU runs |
