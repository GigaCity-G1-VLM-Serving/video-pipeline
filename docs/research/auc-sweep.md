# A/B frame coverage and resolution sweep

Use one vLLM endpoint, pinned checkpoint and processor configuration, and the existing
`v1` prompt for all six primary conditions. Compare 4, 8, and 16 motion-selected frames
at both resolutions. The optional whole-clip baseline targets 1 frame/s, capped at 16.
Each condition submits ordered JPEGs, so input format stays fixed. “Full span” is
a whole-clip sample. Literal all-frame or native-video inference would be a
separate baseline. Each pair uses identical timestamps at source JPEG resolution
and at the existing 448 px long-edge cap. Report uploaded dimensions and check
server preprocessing using prompt token counts and the server's pixel settings.

The original 25-video pilot gives a quick split with paired Yes/No TAR questions.
It is exploratory and video-disjoint. D's incident-disjoint labels and verified
negative windows are needed for a live monitoring claim.

## Decision and experiment matrix

**Decision:** Given the quality and cost of each setting, choose whether the
next baseline should spend its budget on more temporal coverage or sharper
images. Start from eight motion frames at the 448 px cap. Compare each arm
against that baseline and against the other resolution at the same frame count.

| Selection | 448 px cap | Source resolution | Evaluation requests |
|---|---|---|---:|
| Motion, 4 frames | motion-4-reduced | motion-4-source | 60 |
| Motion, 8 frames | motion-8-reduced | motion-8-source | 60 |
| Motion, 16 frames | motion-16-reduced | motion-16-source | 60 |
| Whole-clip uniform sampling (optional) | full-span-reduced | full-span-source | 60 |

Use all 30 evaluation questions (15 Yes and 15 No, paired across 15 videos)
in every arm. Use the separate six calibration questions to check the serving
path. The question manifest contains no answers. Join the separate labels to
the scored output by case ID. Lock the model revision, server settings,
prompt, selector, and concurrency before looking at the evaluation results.
Keep JPEG quality fixed at 85. Record the actual uploaded dimensions because
some source clips are already near or below the cap.

**Execution order**

1. Confirm the model is ready and the endpoint authenticates. Submit the 12
   calibration requests for eight frames at both resolutions. Check HTTP
   success, paired timestamps, dimensions, prompt tokens, and continuous Yes
   scores. Check 16 source-resolution frames independently, including a
   1280 × 720 input for capacity validation. Keep this preflight out of results.
2. Run the 60 evaluation requests for eight frames first. Save the raw CSV
   and produce the paired plot before starting the remaining 120 requests.
   Then add four and 16 frames at both resolutions. Run the optional baseline
   after the six primary conditions, with the same questions and server.
3. If a condition needs a server setting changed, rerun the compared conditions
   under one configuration. Investigate authentication errors, context
   rejections, and missing Yes scores in the smoke test before submitting
   the evaluation. Keep a partial result labeled with the arms that ran.

Budget 15–30 minutes for the smoke test, primary run, and plots once the model
is warm. Time the smoke requests and revise the estimate before starting the
full run. A cold pod can add up to an hour to the planning budget. Use one
GPU for the primary quality and latency comparison.

## A/B stand-in server

Use the shared RunPod account to launch one L40S 48 GB Pod named
`ac3354-gigacity-ab-auc-l40s` with the
`vllm/vllm-openai:v0.11.0` image and 80 GB of container disk. A warm compatible
Pod can save the model download. Set `VLLM_API_KEY` in the Pod environment and
expose only HTTP port 8000. Use `/bin/bash -c` as the entrypoint and the following
as its command. The key check prevents an unauthenticated launch if the
environment variable is empty.

```bash
: "${VLLM_API_KEY:?Set the Pod API key first}"
exec python3 -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-VL-30B-A3B-Instruct-FP8 \
  --revision d9748a51ae66354c4dad665aab2c71f26cf2c8cd \
  --served-model-name qwen3-vl-30b-a3b --host 0.0.0.0 --port 8000 \
  --limit-mm-per-prompt '{"image":16,"video":0}' --max-model-len 16384 \
  --gpu-memory-utilization 0.92 --seed 0 --no-enable-prefix-caching
```

Use the port 8000 URL in the Pod's Connect panel. Once vLLM reports the model
loaded, check an eight-frame request and then a 16-frame request on one of the
1280 × 720 clips before running the held-out batch. The older 8192-token setting
may be too small for this resolution. Save the CSVs locally and stop the GPU when
the run is finished.

The sweep calls vLLM's `/v1/chat/completions` directly. If C/D offers the same
API with image inputs and first-token log probabilities, switch the configured
base URL, model alias, and key. If C/D instead exposes the shared `/v1/infer`
contract, add a client adapter for that route and confirm that it returns the
continuous Yes score needed by the ROC calculation.

## Run

From the repository root, prepare three cached calibration clips (six questions),
then separately prepare the 15 evaluation clips (30 questions). The latter command
downloads only uncached clips. If the existing cache is elsewhere, change
`--cache` and `--annotations` accordingly.

```sh
uv run --locked python -m gigacity_edge.analysis.auc_sweep prepare \
  --annotations ../initial-research/bench/data/annotations/bcq.json \
  --cache ../initial-research/bench/data/videos --split calibration --cached-only \
  --limit 3 --out data/auc-smoke
uv run --locked python -m gigacity_edge.analysis.auc_sweep prepare \
  --annotations ../initial-research/bench/data/annotations/bcq.json \
  --cache ../initial-research/bench/data/videos --split evaluation \
  --out data/auc-evaluation
```

Set `POD_URL` to the vLLM base URL (without `/v1`), `MODEL` to its served model
name and `VLLM_API_KEY` in the environment when required. Use the same serving
settings for both resolutions. Confirm that the representative source JPEGs
and the longest full-span input fit the processor and model context.

```sh
uv run --locked python -m gigacity_edge.analysis.auc_sweep run \
  --questions data/auc-smoke/questions.json --url "$POD_URL" --model "$MODEL" \
  --budgets 8 --out results/auc-smoke-selected.csv
uv run --locked python -m gigacity_edge.analysis.auc_sweep run \
  --questions data/auc-smoke/questions.json --url "$POD_URL" --model "$MODEL" \
  --budgets 16 --resolutions source --limit 1 --out results/auc-smoke-16-source.csv
uv run --locked python -m gigacity_edge.analysis.auc_sweep run \
  --questions data/auc-evaluation/questions.json --url "$POD_URL" --model "$MODEL" \
  --budgets 8 --out results/auc-evaluation-8.csv
uv run --locked python -m gigacity_edge.analysis.auc_sweep run \
  --questions data/auc-evaluation/questions.json --url "$POD_URL" --model "$MODEL" \
  --budgets 4 16 --out results/auc-evaluation-4-16.csv
uv run --locked --with matplotlib python -m gigacity_edge.analysis.auc_sweep plot \
  --labels data/auc-evaluation/labels.json --csv results/auc-evaluation-8.csv results/auc-evaluation-4-16.csv \
  --out results/auc-evaluation.png
```

Plot ROC curves in two resolution panels on common scored question IDs. Report that sample
size, per-condition score coverage, mean JSON body size, and p95 round-trip
latency. Scores are missing when either answer token is absent from the
returned top log probabilities. If coverage falls substantially, diagnose the
missing scores before interpreting the curves. QA false positives refer to
incorrect Yes answers on TAR No questions. Report the exact frame cap, model
revision and processor configuration alongside the figure.

If GPU time runs short, pass only the eight-frame CSV to `plot` and mark the
remaining budgets pending. If time permits, run another CSV with
`--coverage full-span` and include it in the plot. The 16-frame smoke command
uses the first calibration clip. Separately check a 1280 × 720 input before
launching the full batch if the smoke input is smaller.

## Interpret the results

- Use the same scored case IDs across all curves in the primary comparison.
  Report the common count and the Yes/No counts. If either class is missing,
  there is no ROC comparison. Report failures and missing scores by arm before
  interpreting the matched subset.
- Compare resolution at each budget, then compare frame budgets within each
  resolution. Report AUC, score coverage, mean request bytes and p95 round
  trip together. Request sizes are JSON body bytes; p95 describes completed
  requests and includes the network and proxy. Record the GPU and concurrency.
- Prefer a setting that gives similar discrimination with fewer bytes and lower
  latency. Treat small AUC changes on 15 videos as directional. This pilot
  supports a decision about the next configuration to test. Confirm any
  claimed gain on a larger incident-disjoint set.
- Keep the two-panel PNG and the per-request CSVs locally in `results/`.
  For the meeting, show the six primary curves or the two completed eight-frame
  curves if the run is partial. Score the optional baseline on a matched subset
  and disclose if adding it reduces coverage.

## Follow-ups

1. Compare the ViTED-inspired prompt with `v1` on identical eight-frame inputs.
   Ask for Yes/No first, then at most two supplied frame IDs and one short
   visible observation. Compare accuracy, recall, evidence support and latency.
2. At the same eight-frame budget, compare motion with four uniform frames
   plus four around the strongest motion peak. Deduplicate, fill from uniform
   samples if needed, and keep resolution and prompt fixed. Compare event
   coverage and QA quality.
3. Ask D for incident-disjoint verified collision and collision-free windows
   for the subsequent live detection experiment.

## Extended frame budgets

The runner accepts 4, 8, 16, 24, 32, 40, 48, and 64 motion-selected frames.
Use 24 and 32 at the 448 px cap as the next stage. Smoke-test the largest
requested budget before each stage and raise both the image limit and
context length on the server as needed. Verify with measured prompt tokens.
If the ROC and cost justify it, extend to 40, 48, and 64. Keep source-resolution
requests in a separate stage and check capacity on the largest image size.
Rerun the 16-frame anchor under the expanded server settings to check
comparability. When the decoder yields fewer frames, report the actual count.

Compare motion with uniform sampling at matching frame budgets. The initial
uniform baseline covers the whole clip with up to 16 JPEGs. Native video
inference is a separate comparison; record its actual sampled frames,
resolution, request bytes and model input tokens if used.

A ROC curve shows correct Yes answers on Yes questions versus incorrect Yes
answers on No questions as the score threshold varies. Read upward at the
false-positive rate your application can tolerate. Higher AUC indicates
better ranking overall, while request bytes and p95 quantify the cost of
that improvement. TAR No questions do not estimate live false alarms.
