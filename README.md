# GigaCity video pipeline

A collision-focused research pipeline: replay recorded traffic video, select evidence
at the edge, send it to central VLM serving, and evaluate the complete flow.

**Status (December 20, 2026):** the packaged edge-to-central pipeline is on `main`
(#27). One YAML file deploys the nodes, runs the workload, collects results, writes
a report, and deletes the nodes. It runs locally with no GPU, against endpoints that
are already running, or on RunPod, where all three modes were checked end to end
on #27, including Qwen3-VL-30B-A3B FP8 at 32 frames on an L40S. Results so far are
in [docs/results/](docs/results/), and the work left is in the [plan](docs/plan.md).
Live 10 s camera replay, uplink emulation, and adaptive load-aware budgets are not
built yet.

## Where things are documented

| Document | Purpose |
|---|---|
| [docs/EXPERIMENT_INFRASTRUCTURE.md](docs/EXPERIMENT_INFRASTRUCTURE.md) | Run an edge-to-central experiment from one YAML file: local mock, existing endpoints, or RunPod pods; sweeps, outputs, metrics, security |
| [docs/EXPERIMENT_RUNBOOK.md](docs/EXPERIMENT_RUNBOOK.md) | A/B's selector runner (`gigacity_edge.experiment`): every YAML parameter, direct-vLLM and central-API runs |
| [docs/selectors.md](docs/selectors.md) | Every edge frame selector: method, cost, licence, and comparable results |
| [docs/DEMO.md](docs/DEMO.md) | A 5-minute demo script that runs on a laptop |
| [docs/plan.md](docs/plan.md) | Milestones, owners, and status |
| [docs/decisions.md](docs/decisions.md) | Decision log: agreed, proposed, open |
| [docs/architecture.md](docs/architecture.md) | Components, ownership, and data flow |
| [docs/contracts.md](docs/contracts.md) | Shared message semantics; models in `packages/contracts` |
| [docs/serving-runbook.md](docs/serving-runbook.md) | C's manual vLLM pod setup, used for the November 17 serving results |
| [docs/results/](docs/results/) | Dated result reports and their summary data |
| [docs/research/](docs/research/) | Historical research snapshots, not current decisions |
| Team Google Docs | Discussion, proposals, meeting notes, mentor feedback |

Proposals are discussed in the team Google Docs. Once agreed, they are recorded in
this repo, which is authoritative when the two disagree.

## Quick start: the whole pipeline on a laptop

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from this
directory:

```bash
uv sync --locked --all-packages
uv run python -m gigacity_evaluation run --config configs/experiments/mock_local.yaml
```

The mock takes about 2 seconds and needs no GPU and no credentials. It runs C's real
server with a synthetic model, the real edge agent, and A/B's runner and selectors
on generated clips, then collects and scores everything. Open the `summary.md` path
it prints, under `results/mock-local/<run_id>/`. All results from this run are
synthetic and are labelled `is_synthetic: true`.

## Run on RunPod

These commands start paid pods. Look at the plan first with `--dry-run`, which
creates nothing.

### One experiment: a central GPU pod and an edge CPU pod

1. Put `RUNPOD_API_KEY=...` in `.env` (git-ignored) or the environment. Optionally
   add `GIGACITY_USER=<your-id>`, so pods are named `gigacity-g1-<your-id>-...`.
2. Create a RunPod network volume in a datacenter that offers **CPU pods** (for
   example `EUR-IS-1`; GPU-only datacenters such as `US-TX-3` reject CPU pods).
   Copy the dataset onto it so `data/tad/...` exists, with the repo-relative video
   paths that `gigacity_edge.analysis.tad_manifest` writes. Then
   `export GIGACITY_EDGE_VOLUME_ID=<volume id>`.
3. Commit and push your branch: the pods check out the exact commit you run from.
4. Run:

   ```bash
   uv run python -m gigacity_evaluation run --config configs/experiments/smoke_runpod.yaml --dry-run
   uv run python -m gigacity_evaluation run --config configs/experiments/smoke_runpod.yaml
   ```

   `smoke_runpod.yaml` is a short check on 2 clips. `baseline_runpod.yaml` is the
   full held-out run. In RunPod mode the `--dry-run` checks only that the labels
   file (`labels_path`, for example `data/tad/dev_labels.json`) exists locally;
   labels stay on your machine. The questions file is read on the edge pod, from
   the network volume.

The orchestrator deletes both pods at the end, also after a failure. If a run is
interrupted, `uv run python -m gigacity_evaluation cleanup results/.../resources.json`
deletes what is left. Each session makes its own random tokens; the edge sends one
to C's `/v1/infer` as a bearer token, so the public RunPod URL is not open. Details:
[EXPERIMENT_INFRASTRUCTURE.md](docs/EXPERIMENT_INFRASTRUCTURE.md).

### A single vLLM serving pod

`packages/edge/scripts/runpod_ctl.py` turns a model profile into a RunPod template or
pod. `render` needs no key; the others read `RUNPOD_API_KEY`.

```bash
uv run python packages/edge/scripts/runpod_ctl.py render --profile qwen3-vl-30b-a3b-fp8
uv run python packages/edge/scripts/runpod_ctl.py sync --profile qwen3-vl-30b-a3b-fp8
uv run python packages/edge/scripts/runpod_ctl.py up --profile qwen3-vl-30b-a3b-fp8
uv run python packages/edge/scripts/runpod_ctl.py list --mine
uv run python packages/edge/scripts/runpod_ctl.py down <pod_id>
```

`sync` creates or updates the template `gigacity-g1-<profile>`. `up` tries the
profile's GPU types in order and waits for vLLM's `/health`. These pods read their
vLLM key from a RunPod secret named `vllm_api_key`; create it in the RunPod console
first. Pods started by the orchestrator above do not need it, because vLLM stays
inside the pod.

## Swap the VLM model

Each model is one file in [configs/models/](configs/models/):

| Profile | Model |
|---|---|
| `qwen3-vl-30b-a3b-fp8` | Qwen3-VL-30B-A3B-Instruct-FP8, the benchmark model (Ada or Hopper GPU) |
| `qwen3-vl-8b` | Qwen3-VL-8B-Instruct |
| `qwen2.5-vl-7b` | Qwen2.5-VL-7B-Instruct |
| `nvidia-vlm` | Placeholder, `enabled: false` until the model is chosen |

A profile pins the Hugging Face revision and holds the vLLM image, GPU types in
order, `max_model_len`, `max_images` (32: the largest frame budget in the TAD
sweeps; a test fails if a `configs/*.yaml` runner config asks for more), and extra
vLLM flags. To use another model:

- In an experiment file, set `central.model_profile: qwen3-vl-8b`.
- For a single pod, pass `--profile qwen3-vl-8b` to `runpod_ctl.py`.
- To add a model, copy a profile, set `model_id`, a pinned `hf_revision`,
  `served_name`, `gpu_types`, and `max_images`, and keep `enabled: false` until it is
  checked with `render` or `--dry-run`.

Both the orchestrator and C's server-config sweep read the same profiles.

## Add a frame selector

Selectors plug into one registry, `gigacity_edge.selector_adapter`. Implement the
`FrameSelector` protocol and register it; its name then works in every runner and
in `edge.arms` of an experiment file:

```python
import time

from gigacity_edge.selector_adapter import (
    SelectionContext,
    SelectionResult,
    register_selector,
)


class FirstAndLast:
    name = "first-and-last"
    uses_query = False  # True: the question text arrives in ctx.query

    def select(self, ctx: SelectionContext) -> SelectionResult:
        start = time.perf_counter()
        last = max(0, ctx.duration_ms - 1)
        n = max(1, ctx.budget)
        times = sorted({round(i * last / max(1, n - 1)) for i in range(n)})
        return SelectionResult(
            timestamps_ms=times,
            select_ms=int((time.perf_counter() - start) * 1000),
        )


register_selector(FirstAndLast())
```

Timestamps must be strictly increasing, inside `[0, duration_ms)`, and at most
`ctx.budget`. Selectors see video pixels, timestamps, and the question only, never
labels. To ship a selector to RunPod edge pods, add it to the built-in list in
`_ensure_builtins()` in `packages/edge/src/gigacity_edge/selector_adapter.py`,
with a test, and describe it in [docs/selectors.md](docs/selectors.md).
[docs/DEMO.md](docs/DEMO.md) runs the example above in the mock pipeline.

## Sweeps and reports

```bash
uv run python -m gigacity_evaluation sweep --config configs/experiments/mock_sweep.yaml
uv run python -m gigacity_evaluation compare results/mock-local --out results/comparisons/mock
```

A sweep runs every combination of the listed values and writes
`results/<sweep>/sweep-<time>/comparison.md` and `comparison.csv`. Each run folder
holds `summary.md` and `summary.json` (system and quality metrics per arm, with a
reason for every metric that is unavailable), `windows.jsonl`, the edge CSVs, C's
records, and logs. `sweep_runpod.yaml` is the RunPod version; edge-only changes reuse
the pods, and a vLLM flag change restarts only the central pod. Charts need the
`plot` extra.

## Optional extras

The default install has no GPU or model dependencies. Install extras with
`uv sync --locked --all-packages --extra <name>`:

| Extra | Adds | Needed for |
|---|---|---|
| `plot` | `matplotlib` | Report and comparison charts |
| `clip` | `onnxruntime`, `tokenizers` | `clip`, `clip-generic`, and the CLIP fusion selectors |
| `yolo` | `ultralytics`, `lap` | `yolo-interact`, `yolo-interact-roi`, `fusion-clip-yolo` |

**Licence notice:** `ultralytics` is licensed under **AGPL-3.0**. It is only in the
optional `yolo` extra and is never installed by default. Check what AGPL-3.0 means
for your use before installing it or distributing anything built with it. This
repository has not selected its own licence yet.

## Development

```bash
uv sync --locked --all-packages
uv run poe check
uv run poe format
```

`poe check` runs exactly what CI runs on every pull request: the format check, Ruff
lint, and pytest. `poe format` fixes import order and formatting. The root
`.python-version` selects Python 3.12; uv can download it if needed. Tests skip
optional extras that are not installed.

## Layout and ownership

- `packages/contracts`: shared Pydantic types (draft); changes need A/B and C/D
  review.
- `packages/edge`: A/B, Aditya and Aryan; selectors, the selector runner, the
  `ServingClient` adapter, model profiles, and the RunPod client.
- `packages/central`: C, owned by the C/D team; C's `/v1/infer` server, the vLLM
  backend, and the node launcher.
- `packages/evaluation`: D, owned by the C/D team; the experiment orchestrator
  (`python -m gigacity_evaluation`), edge agent, metrics, and comparisons.
- `configs/`: `models/` (model profiles), `infrastructure/` (edge and central
  nodes), `experiments/` (whole experiments and sweeps), and A/B's selector-runner
  configs (`tad_*.yaml`, `e2e_central.yaml`).
- `docs/`: the documents in the table above.

Each package has its own `pyproject.toml`, `src/`, and `tests/` directory. The virtual
workspace root holds shared development tools and configuration, plus one `uv.lock`.

## Research context

- [Original project proposal](docs/research/project-proposal.md): background rationale
  and proposed workstreams; some decisions predate the October 27 meeting.
- [Initial dataset evaluation and pilot](docs/research/dataset-selection-and-pilot.md):
  dataset selection, recorded results, caveats, and a local copy of the pilot plot.

These are dated research snapshots. Use [architecture](docs/architecture.md) and
[contracts](docs/contracts.md) for current implementation decisions and open interfaces.

## Dependencies and deployment

Add shared tools from the root with `uv add --dev <tool>`. Add runtime dependencies
to their owning package with `uv add --package gigacity-edge <dependency>` (substitute
the appropriate package). Commit both manifest changes and `uv.lock`.

All consumers declare `gigacity-contracts`; uv resolves it from the workspace and
installs it editable during development. Import it as `gigacity_contracts`.
Keep GPU/model dependencies in their owning component, not in contracts or root tools.

Deployment uses RunPod templates and YAML configs rather than Docker images
(decision 21): the central pod installs C into the pinned vLLM image, and the edge
pod runs `uv sync --locked`. A future image can install one package and its runtime
dependencies:

```bash
uv sync --locked --package gigacity-edge --no-dev --no-editable
```

CI (`.github/workflows/ci.yml`) runs `poe check` on every pull request and on
pushes to `main`; Dependabot keeps the pinned GitHub Actions up to date.

## Editors and coding agents

VS Code and Cursor users should install the recommended extensions and select this
repo's `.venv` interpreter. Python uses four spaces; other text defaults to two.

Codex and Cursor use root [AGENTS.md](AGENTS.md). Claude Code loads the same guidance
through [CLAUDE.md](CLAUDE.md). Ask your agent to summarize the project instructions
to verify that it loaded them. For contract work, it should read
[the contract-review skill](.agents/skills/contract-review/SKILL.md); tools without
native discovery can read that file directly. For writing in ASD-STE100 Simplified
Technical English, Claude Code can use [the ste100 skill](.claude/skills/ste100/SKILL.md).

## Contributing

Make focused changes in the owning component. Update draft models, examples, tests,
and affected consumers together when proposing a shared contract change. Use
Conventional Commit messages; agent-created commits must include the agent co-author
trailer described in `AGENTS.md`. Open pull requests against `main`, fill in the
pull request template, and run `uv run poe check` before asking for review.
Use small synthetic test fixtures; keep datasets, weights, secrets, and generated
results out of Git. A project license has not yet been selected.
