# GigaCity A/B Experiment Runbook

This guide explains how to configure, run, and evaluate the A/B edge frame-selection pipeline on a laptop, RunPod, a dedicated GPU server, or a Docker container.

> **Edge-to-central experiments.** To deploy edge and central nodes, run the
> workload through C, and collect and compare results from one YAML file, see
> [EXPERIMENT_INFRASTRUCTURE.md](EXPERIMENT_INFRASTRUCTURE.md). It runs the runner
> below once per arm; everything in this runbook still works on its own.

## 1. Setup

### System requirements
- Python 3.12 and `uv`
- `ffmpeg` and `ffprobe` (for `codec-pkt` and video metadata; install with `apt-get install -y ffmpeg` in Debian/Ubuntu Docker images or `brew install ffmpeg` on macOS)

### Install workspace packages
Base edge install (uniform, `motion`, `motion-v2`, `codec-pkt`, `ecoframe-gated`):

```bash
uv sync --locked --package gigacity-edge
```

Install optional extras as needed:

```bash
# CLIP semantic selector + fusion
uv sync --package gigacity-edge --extra clip

# YOLO11n + ByteTrack vehicle-interaction selector (+ ROI zoom)
uv sync --package gigacity-edge --extra yolo

# Matplotlib charts for the simplified reporter
uv sync --package gigacity-edge --extra plot
```

For production/Docker builds:

```bash
uv sync --locked --package gigacity-edge --no-dev --no-editable --extra clip --extra yolo --extra plot
```

## 2. Dataset preparation (TAD-benchmark)

Unpack the local TAD archive and generate leak-free `dev`, `eval`, and `crash_vs_normal` splits (questions and offline labels stay in separate JSON files):

```bash
uv run --no-sync python -m gigacity_edge.analysis.tad_manifest \
  --archive data/auc-tad-candidates/tad-benchmark.zip \
  --videos data/tad/videos \
  --annotations data/tar/bcq.json \
  --temporal data/tar/temporal_localization.json \
  --shortlist data/auc-tad-candidates/shortlist-for-review.json \
  --out data/tad
```

## 3. CPU selector screen and visual frame check (zero GPU cost)

Check TAR event-capture hit rate and CPU scan time across selectors:

```bash
uv run --no-sync python -m gigacity_edge.analysis.capture \
  --questions data/tad/dev_questions.json \
  --tar data/tar/temporal_localization.json \
  --selectors uniform motion motion-v2 codec-pkt clip-generic yolo-interact fusion-clip-motion fusion-clip-yolo \
  --budgets 8 16 32 \
  --unique-videos \
  --out results/tad-dev-capture
```

Build a self-contained HTML contact-sheet gallery to inspect the exact frames each selector chooses:

```bash
uv run --no-sync python -m gigacity_edge.analysis.inspect_frames \
  --questions data/tad/dev_questions.json \
  --labels data/tad/dev_labels.json \
  --temporal data/tar/temporal_localization.json \
  --selectors uniform motion motion-v2 codec-pkt clip-generic yolo-interact \
  --budget 8 \
  --out results/inspect/tad_dev_gallery.html
```

Open `results/inspect/tad_dev_gallery.html` in a browser to review the clips.

## 4. Key configuration parameters (`configs/*.yaml`)

Every experiment parameter lives in a YAML file (no hardcoded URLs, paths, or secrets). Environment variables use `${VAR:-default}` syntax.

| Parameter | Purpose | Default / Example |
|---|---|---|
| `dataset.questions_path` | Path to question JSON (never contains labels) | `data/tad/eval_questions.json` |
| `dataset.labels_path` | Offline label JSON (used only for scoring/reporting) | `data/tad/eval_labels.json` |
| `endpoint.mode` | `direct_vllm` (`/v1/chat/completions`) or `central_api` (`POST /v1/infer`) | `direct_vllm` |
| `endpoint.base_url` | Server base URL (RunPod proxy, localhost, or dedicated GPU) | `${POD_URL}` |
| `endpoint.api_key_env` | Env var name holding the vLLM API key (`direct_vllm`) | `VLLM_API_KEY` |
| `endpoint.token_env` | Env var name holding the bearer token for C's `/v1/infer` (`central_api`); unset or empty sends no `Authorization` header | `CENTRAL_INFER_TOKEN` |
| `endpoint.model` | Served model alias | `qwen3-vl-30b-a3b` |
| `endpoint.concurrency` | Parallel HTTP workers (use `6–8` on L40S) | `6` |
| `preprocessing.max_image_side` | Long-edge pixel cap (rounded to 28 px patches) | `448` |
| `preprocessing.jpeg_quality` | JPEG encoding quality | `85` |
| `frame_cache_dir` | Local disk cache for pre-encoded frames | `data/tad/frame_cache` |
| `arms[].selector` | Selector name (`uniform`, `motion`, `motion-v2`, `codec-pkt`, `clip-generic`, `yolo-interact`, `yolo-interact-roi`, `fusion-clip-motion`, `fusion-clip-yolo`) | `motion-v2` |
| `arms[].budget` | Fixed frame budget (4–64) | `16` |
| `arms[].roi_zoom` | Add zoomed crops around interacting vehicles (`yolo-interact`) | `false` |
| `arms[].adaptive` | Two-stage EcoFrame config (`initial_budget`, `escalated_budget`, `low_threshold`, `high_threshold`) | `8 -> 32`, `[0.15, 0.85]` |

Each run writes three files to `output_dir`:

- `<run_name>.csv`: one row per question and arm. Besides the answer, bytes, and
  round trip, it has the edge cost of preparing the frames: `select_ms`,
  `decode_ms` (reading the frames from the video), and `encode_ms` (resize, JPEG,
  and base64, ROI crops included). Two-stage arms add both stages.
  `frame_cache_hit` is `1` when the frames came from `frame_cache_dir`; their
  times were then measured when the frames were first prepared, possibly on
  another machine.
- `<run_name>.edge_records.jsonl`: one shared-contract `EdgeRecord` per request
  (two for an escalated two-stage arm). A request whose budget is not 4, 8, 16,
  or 32 has no record, because the contract allows only those budgets (#17); the
  run prints how many it skipped.
- `<run_name>.config.json`: the resolved config, without keys or tokens.

`--resume` refuses a CSV written by an older runner with different columns; rerun
without `--resume` or use a new `output_dir`.

## 5. Run VLM sweeps (RunPod, dedicated GPU, or Central C)

### Step A: Pre-compute and cache frames on CPU first (saves GPU time)

```bash
uv run --no-sync python -m gigacity_edge.experiment \
  --config configs/tad_dev_screen.yaml \
  --prepare-only
```

### Step B: Run inference against a live vLLM or Central C endpoint

Single endpoint (RunPod or dedicated GPU):

```bash
POD_URL="https://<pod>-8000.proxy.runpod.net" \
MODEL="qwen3-vl-30b-a3b" \
VLLM_API_KEY="<token>" \
uv run --no-sync python -m gigacity_edge.experiment \
  --config configs/tad_dev_screen.yaml
```

Parallel sharding across 2 GPU pods (half wall-clock time, same total GPU-hours):

```bash
# Terminal 1 (Pod 1)
POD_URL="$POD_1_URL" uv run --no-sync python -m gigacity_edge.experiment \
  --config configs/tad_eval_confirm.yaml --shard-index 0 --shard-count 2

# Terminal 2 (Pod 2)
POD_URL="$POD_2_URL" uv run --no-sync python -m gigacity_edge.experiment \
  --config configs/tad_eval_confirm.yaml --shard-index 1 --shard-count 2
```

### Recommended vLLM launch flags for 32-frame sweeps (1× L40S 48 GB)

```bash
: "${VLLM_API_KEY:?Set VLLM_API_KEY first}"
exec python3 -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-VL-30B-A3B-Instruct-FP8 \
  --revision d9748a51ae66354c4dad665aab2c71f26cf2c8cd \
  --served-model-name qwen3-vl-30b-a3b \
  --host 0.0.0.0 --port 8000 \
  --limit-mm-per-prompt '{"image":32,"video":0}' \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.92 \
  --seed 0 --no-enable-prefix-caching
```

To test a larger model (for example `Qwen/Qwen3-VL-32B-Instruct-FP8` or `Qwen3-VL-235B-A22B` on a multi-GPU dedicated host), update `--model` on the server and set `MODEL` in the environment. No code changes are needed.

## 6. Generate simplified report and 2 clean charts

Produce `summary.md`, `summary.json`, `01_quality_vs_frames.png`, and `02_quality_vs_cost.png`:

```bash
uv run --no-sync python -m gigacity_edge.analysis.report \
  --labels data/tad/eval_labels.json \
  --csv results/tad-eval-confirm/tad-eval-confirm*.csv \
  --out-dir results/tad-eval-confirm/report \
  --title "TAD-benchmark Held-Out Evaluation"
```
