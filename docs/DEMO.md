# Five-minute demo

A script for showing the packaged pipeline on a laptop: one end-to-end run, a new
selector added without editing the runner, a model swap, and a sweep. Every step
except the last runs offline with no GPU and no credentials. All results in steps 1–4
are **synthetic**: C answers with a deterministic stand-in model, so the quality
numbers say nothing about selectors or models. Outputs go to `results/`, which Git
ignores.

## Before the demo (not timed)

```bash
uv sync --locked --all-packages
```

## 1. The whole path in one command (1 min)

```bash
uv run python -m gigacity_evaluation run --config configs/experiments/mock_local.yaml
```

Say: one YAML file started C's real server (synthetic backend) and the edge agent,
ran A/B's runner with three selector arms on 8 generated clips, sent every request
to `POST /v1/infer` with a per-run bearer token, collected C's records, and scored
the run. Open the `summary.md` path it prints. Show the system table (attempted,
completed, round-trip percentiles, request size) and the "Unavailable metrics" list:
every missing number says why instead of showing 0.

## 2. Add a selector without touching the runner (1.5 min)

Write a toy selector and an experiment file that uses it:

```bash
mkdir -p results/demo
cat > results/demo/toy_selector.py <<'EOF'
"""Toy selector for the demo: evenly spaced frames, always the first and last."""

import time

from gigacity_edge.selector_adapter import (
    SelectionContext,
    SelectionResult,
    register_selector,
)


class FirstAndLast:
    name = "first-and-last"
    uses_query = False

    def select(self, ctx: SelectionContext) -> SelectionResult:
        start = time.perf_counter()
        n = max(1, ctx.budget)
        last = max(0, ctx.duration_ms - 1)
        times = sorted({round(i * last / max(1, n - 1)) for i in range(n)})
        return SelectionResult(
            timestamps_ms=times,
            select_ms=int((time.perf_counter() - start) * 1000),
        )


register_selector(FirstAndLast())
EOF
sed -e 's/^name: mock-local/name: demo-toy-selector/' \
  -e 's/- {name: uniform-8, selector: uniform, budget: 8}/- {name: first-and-last-8, selector: first-and-last, budget: 8}/' \
  -e '/motion-v2-8/d' \
  configs/experiments/mock_local.yaml > results/demo/toy.yaml
```

Run it. The selector is registered in the same process, so the local mock's edge
agent can use it:

```bash
PYTHONPATH=results/demo uv run python -c "
import sys, toy_selector
from gigacity_evaluation.__main__ import main
sys.exit(main(['run', '--config', 'results/demo/toy.yaml']))
"
```

Say: the selector is one class and one `register_selector` call. The runner,
orchestrator, and metrics did not change. The arm `first-and-last-8` sent 8 frames
per request. To ship a selector to RunPod edge pods, add it to the built-ins in
`selector_adapter.py` with a test, and document it in [selectors.md](selectors.md).

## 3. Swap the model (1 min)

Model profiles in `configs/models/` turn into RunPod pods and templates. `render`
prints the exact pod body and needs no RunPod key:

```bash
uv run python packages/edge/scripts/runpod_ctl.py render --profile qwen3-vl-30b-a3b-fp8
uv run python packages/edge/scripts/runpod_ctl.py render --profile qwen3-vl-8b
```

Say: same image, GPU list, and vLLM flags; only the model and its pinned revision
change. In an experiment file the swap is one line, `central.model_profile:
qwen3-vl-8b`, and the orchestrator and C's server sweep read the same profile.

## 4. Change parameters and compare (1 min)

```bash
uv run python -m gigacity_evaluation sweep --config configs/experiments/mock_sweep.yaml
```

Say: 8 runs (frame budgets 4, 8, 16, 32 × concurrency 1 and 4) share one
deployment, and one `comparison.md` lines them up. Open the `comparison.md` path it
prints. With the `plot` extra installed it also draws charts.

## 5. The same file on RunPod (30 s, not run live in the demo)

```bash
uv run python -m gigacity_evaluation run --config configs/experiments/smoke_runpod.yaml --dry-run
```

In RunPod mode the dry run checks only that `data/tad/dev_labels.json` exists
locally (labels stay on the orchestrator machine; the edge pod reads the questions
from its network volume), so run it only where that file exists. Without
`--dry-run`, this
starts paid pods. Show the result Aditya recorded on #27 instead. On December 18 the
two-pod run (Qwen3-VL-30B-A3B FP8 at 32 frames on an L40S central pod, a `cpu5c`
edge pod, 2 TAD clips):
- completed 4/4 real requests, with a Yes probability for every answer;
- had a round trip of 3,303 ms p50 / 7,702 ms p95, and C service time of 2,233 ms p50;
- peaked at 6.13% KV cache use;
- took 10 min 57 s, cost about $0.20, and deleted both pods automatically.

## Rehearsal record

Rehearsed on December 20, 2026 on `main` (55d24e6), on a Linux container without a
GPU:

| Step | Result |
|---|---|
| 1. `mock_local.yaml` | Completed in about 2 s; 3 arms × 8 requests, all completed; `summary.md` written |
| 2. Toy selector | Completed in about 1.5 s; `first-and-last-8` sent 8 frames on all 8 requests, all completed |
| 3. `render` for both profiles | Pod bodies printed with no key; both on `vllm/vllm-openai:v0.11.0`, first GPU `NVIDIA L40S` |
| 4. `mock_sweep.yaml` | 8 runs completed in about 6 s; `comparison.md` and `comparison.csv` written (no charts: `plot` extra not installed) |
| 5. RunPod | Not run: needs the TAD data and paid pods; result quoted from #27 |
