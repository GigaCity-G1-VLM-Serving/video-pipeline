# Experiment infrastructure: deploy, run, collect, compare

**Status:** proposed by C/D (December 8, 2026), built on A/B's runner, selector
registry, serving client, and model profiles. Needs joint A/B and C/D review (see
[Review needed](#review-needed)).

One experiment file describes a whole edge-to-central experiment. One command
deploys the nodes, runs the workload, collects every record, evaluates, writes a
report, and deletes the nodes, also when something fails. To change a system
parameter you edit YAML and run again; no Python changes.

```text
configs/experiments/*.yaml ──► python -m gigacity_evaluation run
        │                              │
        │  validate + resolve profiles │  (before anything is created)
        ▼                              ▼
configs/infrastructure/{edge,central}.yaml   configs/models/*.yaml
        │                                         │
        ▼                                         ▼
 edge node (CPU pod or local)  ── HTTP ──►  central node (GPU pod)
 gigacity_evaluation.edge_agent             gigacity_central.launch
   └ A/B runner: gigacity_edge.experiment     ├ C API  :8200  /v1/infer
     selectors, JPEG, closed-loop requests    └ vLLM   :8000  (internal)
        │                                         │
        └────────────── collected by the orchestrator ──────────────┐
                                                                    ▼
             results/<experiment>/<run_id>/  metadata, records, metrics, reports
                                                                    │
                                                    teardown (always) ◄┘
```

## For a new teammate: the ten steps

1. **Clone.** `git clone https://github.com/GigaCity-G1-VLM-Serving/video-pipeline.git`
2. **Install.** `uv sync --locked --all-packages` (Python 3.12, uv). Add
   `--extra plot` for comparison charts.
3. **Run the local mock** (no GPU, no credentials, about 2 seconds):

   ```bash
   uv run python -m gigacity_evaluation run --config configs/experiments/mock_local.yaml
   ```

   It runs C's real server with a synthetic model and the real edge agent and A/B
   runner on generated clips. Results are marked `is_synthetic: true`.
4. **Configure RunPod.** Put `RUNPOD_API_KEY=...` (and optionally
   `GIGACITY_USER=<your-id>` so pods are named `gigacity-g1-<your-id>-...`) in
   `.env` (git-ignored) or the environment. Create a network volume in a
   datacenter that supports **CPU pods** (for example `EUR-IS-1`; some GPU
   datacenters such as `US-TX-3` do not offer CPU flavors), copy the dataset to
   it so that `data/tad/...` paths exist under its `data/` folder with
   repo-relative video paths (`data/tad/videos/...`, emitted by default by
   `gigacity_edge.analysis.tad_manifest`), and export
   `GIGACITY_EDGE_VOLUME_ID=<volume id>`. Optionally export
   `GIGACITY_CENTRAL_VOLUME_ID` so model weights download once. If you pin
   `data_center_ids`, it must match the volume's datacenter.
   Commit and push your branch: pods check out the exact commit you run from.
5. **Run a remote experiment.** Look first, then run (this starts paid pods):

   ```bash
   uv run python -m gigacity_evaluation run --config configs/experiments/baseline_runpod.yaml --dry-run
   uv run python -m gigacity_evaluation run --config configs/experiments/baseline_runpod.yaml
   ```

6. **Change one parameter.** For example in `baseline_runpod.yaml` set
   `central.overrides.max_num_seqs: 8` or `workload.concurrency: 8`.
7. **Run again** with the same command. Each run gets a new run ID and folder.
8. **Compare.**

   ```bash
   uv run python -m gigacity_evaluation compare results/baseline --out results/comparisons/seqs
   ```

   Or let a sweep do steps 6–8 for several values in one go:

   ```bash
   uv run python -m gigacity_evaluation sweep --config configs/experiments/mock_sweep.yaml
   uv run python -m gigacity_evaluation sweep --config configs/experiments/sweep_runpod.yaml --dry-run
   ```

9. **Add a model.** Copy a file in `configs/models/`, set `model_id`, a pinned
   `hf_revision`, `served_name`, `gpu_types`, `max_images`; keep
   `enabled: false` until it is checked; then point `central.model_profile` at it.
   Check with `--dry-run`.
10. **Add a selector or backend.** Selectors: implement A/B's `FrameSelector` in
    `packages/edge` and register it (see [docs/selectors.md](selectors.md)); it is
    then valid in `edge.selector` / `edge.arms`. Backends: add an adapter in
    `gigacity_central.backends` that returns `BackendAnswer`; the edge does not
    change, because it only talks to C's `/v1/infer`.

## Commands

| Command | What it does |
|---|---|
| `run --config F` | One experiment end to end |
| `run --config F --dry-run` | Prints the resolved config, profiles, pod bodies (secrets redacted), engine command, and A/B runner configs; creates nothing |
| `sweep --config S` | Every combination in a sweep file, sharing deployments where safe, then `comparison.md` |
| `compare PATH...` | Comparison report from saved runs (never reruns inference) |
| `cleanup results/.../resources.json` | Deletes pods a run or sweep could not delete |

All are `uv run python -m gigacity_evaluation <command>`. Exit status: 0 success,
1 a run failed (its folder still has every collected artifact), 2 invalid
configuration (nothing was created), 3 teardown incomplete (run `cleanup`).

## Execution modes (`infrastructure.mode`)

| Mode | Central | Edge | Needs |
|---|---|---|---|
| `local_mock` | C server thread, synthetic backend | agent thread here | nothing |
| `existing` | `infrastructure.central.url` (or `vllm_url` for `direct_vllm`) | agent here, or `infrastructure.edge.url` | running endpoints; `CENTRAL_ADMIN_TOKEN` / `CENTRAL_INFER_TOKEN` / `EDGE_AGENT_TOKEN` if they use tokens |
| `runpod` | GPU pod: vLLM + C | CPU pod: agent | `RUNPOD_API_KEY`, pushed clean commit, dataset volume |

`central.endpoint_mode: direct_vllm` skips C and calls vLLM directly with A/B's
prompt module, for controlled baseline comparisons (the engine port is then
exposed on the pod). The default, `central_api`, sends A/B's `InferenceRequest` to
C, which calls the engine; the edge does not know which backend C uses.

## Three configuration layers

| Layer | Files | Decides |
|---|---|---|
| Infrastructure | `configs/infrastructure/central.yaml`, `edge.yaml` | image, GPU types/count or CPU flavor and vCPUs, container disk, network volume and mount paths, model cache, ports, repository, secrets (as RunPod secret names), readiness timeouts |
| Model | `configs/models/*.yaml` (A/B's `ModelProfile`) | model ID, pinned revision, served name, engine image, compatible GPUs, context length, image limit, GPU memory share, fixed vLLM flags, env |
| Experiment | `configs/experiments/*.yaml` | mode, model choice, serving overrides, arms (selector, frame budget), image size and JPEG quality, workload, deadline, outputs, lifecycle |

Precedence, lowest to highest (saved in every `config.resolved.yaml`):

- **Serving flags:** model profile, then `central.overrides`
  (`max_num_batched_tokens`, `max_num_seqs`, `gpu_memory_utilization`,
  `kv_cache_dtype`, `prefix_caching`, `max_model_len`, `max_images`,
  `extra_vllm_args`). An override replaces the profile's flag; nothing appears twice.
  `gigacity_central.serving_flags` builds the command for every path, including
  C's sweep scripts.
- **GPU types:** the model profile's `gpu_types` is the compatible set; the
  infrastructure profile and `central.overrides.gpu_types` may only narrow it. The
  launcher checks the GPU it got against this list before starting vLLM.
- **Image:** the infrastructure profile's `image` if set, else the model profile's
  (which pins the vLLM release).

Everything is validated before any resource is created; all problems are listed
at once. Settings that are not implemented are errors, not silent defaults:
`workload.mode: open_loop`, `num_cameras`, `arrival_rate_hz`, `replay_speed`,
`network.*`, `edge.window_seconds`, and `replicas > 1`.

## What can be changed in YAML

| Side | Setting | Key |
|---|---|---|
| Edge | selector, frame budget | `edge.selector` + `edge.frame_budget`, or `edge.arms` (A/B arm format, incl. adaptive) |
| Edge | image size, JPEG quality, resizing | `edge.max_image_side`, `edge.jpeg_quality`, `edge.resize` |
| Edge | frame cache | `edge.frame_cache` |
| Central | model, backend, endpoint | `central.model_profile`, `central.backend`, `central.endpoint_mode` |
| Central | GPU type / count | infrastructure `compute`, `central.overrides.gpu_types` |
| Central | batching, sequences, context, memory, KV dtype, prefix caching | `central.overrides.*` |
| Central | multimodal processor cache and any other vLLM flag | `central.overrides.extra_vllm_args` |
| Central | request timeout | `central.request_timeout_s` |
| Workload | dataset, split, size | `workload.dataset`, `questions_path`, `split`, `limit_videos` |
| Workload | requests in flight (closed loop) | `workload.concurrency` |
| Evaluation | deadline | `evaluation.deadline_ms` |
| Lifecycle | keep pods after the run | `lifecycle.auto_teardown: false` |

Camera count, arrival rate, and request concurrency are different properties. Only
concurrency exists today, because the only workload is closed loop: a fixed number
of requests in flight over whole clips. Every run's metadata records
`workload_mode`, and comparisons never mix modes.

## Sweeps

```yaml
name: frame-budget
base_config: baseline_runpod.yaml
sweep:
  edge.frame_budget: [4, 8, 16, 32]
  central.overrides.max_num_batched_tokens: [2048, 4096]
```

Keys are dotted paths in the experiment file; all combinations run, each with its
own resolved config and run folder. Runs are ordered so that runs with the same
central settings are adjacent. Edge-only changes reuse both pods (the agent gets a
new job). A change to anything that alters the engine command, model, image, or GPU
choice deletes the central pod and starts a new one.

## Outputs

```text
results/<experiment>/<run_id>/
  config.resolved.yaml / .json  resolved experiment, profiles, engine command, precedence
  metadata.json       git commit and dirty flag, mode, workload mode, seed, dataset
                      fingerprints, edge and central environment (GPU, driver,
                      vLLM/torch versions, engine command), start/end, status, error
  windows.jsonl       one row per arm and question: edge and central view, label,
                      prediction, Yes probability, tokens, bytes, timings, deadline
  requests.csv        A/B runner rows from every arm
  inference_results.jsonl   C's own record of every request it answered
  edge/               edge job: per-arm CSVs, EdgeRecord JSONL, and runner configs, edge_metrics.csv,
                      edge_environment.json, job.json (arm timings)
  central_metrics.csv GPU utilisation and memory, KV cache use, queue depth (launcher)
  central_server_info.json
  logs/               engine metrics before/after, central vLLM and launcher logs
  summary.json / summary.md   system and quality metrics per arm, unavailable reasons
  report/             A/B's reporter on the same CSVs (bootstrap AUC intervals, charts)
  resources.json      every pod created and whether it was deleted
results/<sweep>/sweep-<time>/comparison.md, comparison.csv, charts
```

Every `run_id` and `window_id` traces across the edge CSV, C's records, and
`windows.jsonl`. Each arm runs with its own run ID, `<run_id>--<arm>`, so window
IDs are unique across arms.

### Metrics and how to read them

- **System:** attempted, completed, failed, rejected, late, transport errors,
  completion rate, throughput and deadline-compliant throughput (edge wall time
  per arm), round-trip p50/p95/p99, C service time p50/p95/p99, selection time,
  request and JPEG bytes, frames sent, prompt/completion tokens, edge CPU and RAM,
  GPU utilisation and memory, KV cache use, and queue depth.
- **Quality** (when labels are given): confusion matrix, accuracy over completed
  windows and over all attempted windows (failures count as wrong), precision,
  recall, F1, false positive and negative rates, ROC AUC with Yes-probability
  coverage, and correct-on-time rate.
- **Clocks:** each duration is measured on one machine's monotonic clock. Wall
  clocks of different machines are never subtracted. GPU samples are matched to
  an arm using C's own receipt and completion times.
- `round_trip_ms` is the edge-measured latency. `central_service_ms` is C's time
  around its engine call (including C's HTTP call to vLLM); it is not GPU time.
- A metric that cannot be computed is `null` with a reason under `unavailable`.
  `end_to_end_ms` is unavailable today (see Limitations).
- `select_ms`, `decode_ms`, and `encode_ms` are the edge's cost of preparing the
  frames, from A/B's runner CSV. When frames come from the frame cache, these are
  the times measured when the frames were first prepared (possibly on another
  machine); `frame_cache_hits` in the summary counts those rows.
- Labels stay on the orchestrator machine. Edge jobs contain questions only.

## Failure behaviour and cleanup

- Each pod is written to `resources.json` the moment RunPod returns its ID, before
  waiting for it.
- The central launcher starts C first, so a failed start (wrong GPU, vLLM crash,
  timeout) is reported with its reason and the last lines of the vLLM log instead
  of a silent timeout.
- Collection happens before teardown, and every artifact is written as soon as it
  is fetched. A failed run still has whatever was collected, and status `failed`
  with the error in `metadata.json`.
- Teardown runs in `finally` blocks for runs, sweeps, and interrupted sessions.
  If a delete fails, the command exits 3; run `cleanup` on the `resources.json` it
  names, and check the RunPod console.

## Security

- No secrets in the repository. `RUNPOD_API_KEY` stays on the orchestrator
  machine. The vLLM API key, Hugging Face token, and a GitHub token for a private
  repository are RunPod secret references (`{{ RUNPOD_SECRET_name }}`) set in the
  infrastructure profile.
- Each session makes random admin, infer, and agent tokens. C's collection
  endpoints need the admin token, `POST /v1/infer` needs the infer token
  (`CENTRAL_INFER_TOKEN`), and every agent endpoint except `/health` needs the
  agent token. The orchestrator gives the infer token to the edge agent with each
  job, and the edge sends it as `Authorization: Bearer <token>`; it is never
  written to disk. The infer token does not open the collection endpoints. Stop
  pods as soon as a run ends; teardown does that automatically.
- Saved metadata, pod bodies in `--dry-run`, and logs redact these tokens.

## Edge environment

The edge pod is **emulated edge on cloud CPUs**: timings there say nothing about a
Jetson Orin Nano. Metadata records `edge_environment` (`emulated-cloud-cpu`,
`local-workstation`, or `physical-edge`) and `physical_edge_hardware`. To measure
real hardware, start the agent on the device
(`python -m gigacity_evaluation.edge_agent --environment physical-edge`) and use
`existing` mode with `infrastructure.edge.url`.

## Multiple nodes (planned, not implemented)

`replicas` is part of the schema but must be 1. The plan for more edge nodes:
partition by source video, never by question, so no clip is sent twice and
per-clip results stay paired across arms. Node *i* of *n* takes videos at
positions *i*, *i+n*, … — the same rule as A/B's runner `--shard-index/--shard-count`,
so each agent job would carry its shard. Several central nodes need a router in
front of C; that is a separate design.

## Live RunPod smoke test

Needs explicit approval, because it starts a paid GPU pod for a few minutes:

```bash
uv run python -m gigacity_evaluation run --config configs/experiments/smoke_runpod.yaml
```

It checks one central pod and one edge pod, inference through `/v1/infer`, the full
model ID, prompt tokens and Yes probability in `inference_results.jsonl`, a
32-frame request (`uniform-32`), result collection, and deletion of both pods
(`resources.json` shows `deleted: true`).

## Limitations

- Workload is closed loop over whole clips. Open-loop camera replay, 10 s
  windows, deadline enforcement at C, and uplink emulation are B's and C's later
  milestones; their YAML keys are rejected until then.
- A/B's runner writes an `EdgeRecord` per request only when the frame budget is
  4, 8, 16, or 32, the budgets the contract allows (#17); it skips and counts
  the others.
- `end_to_end_ms` needs a capture-time origin, which whole-clip requests do not
  have.
- Edge CPU pods try `cpu5c` then `cpu3c` (`configs/infrastructure/edge.yaml`).
  When mounting `GIGACITY_EDGE_VOLUME_ID`, the volume must live in a RunPod
  datacenter that offers those CPU flavors (verified on `EUR-IS-1`; GPU-only
  datacenters such as `US-TX-3` reject CPU pod creation). Check available
  flavors with `GET https://api.runpod.io/v2/catalog/cpus`.
- The central pod installs C into the vLLM image with `pip --no-deps`; edge pods
  run `uv sync --locked` at start (a few minutes). Docker images are deferred
  (decision 21).
- Live `existing` and 2-pod `runpod` smoke runs (`smoke_runpod.yaml`, `EUR-IS-1`
  `cpu5c` edge + `NVIDIA L40S` central running `Qwen3-VL-30B-A3B-Instruct-FP8`
  at 32 frames) have been verified end to end on RunPod, including result
  collection and automatic pod teardown.

## Review needed

- **A/B:** this calls `gigacity_edge.experiment.run_experiment` once per arm
  through the edge agent instead of replacing it. #13 (orchestrator in
  `experiment.py`) should decide whether to call this orchestrator or keep its own
  `runpod:` block; the two should not both own pods. Agreed on #24: this
  orchestrator owns pods. The `/v1/infer` bearer token (#26) and encode time /
  `EdgeRecord` output in the runner (#28) are done.
- **C/D:** C's server gained collection endpoints, a results log, `/ready`, and
  optional bearer auth; the launcher is new.
- **Contracts:** unchanged. `InferenceResult` fields were already in the draft.
