# C scheduling configs: Qwen3-VL-30B-A3B on one L40S, December 1, 2026

**Status: C serving measurements through C's `/v1/infer`.** These are load numbers, not
answer quality. Answers were parsed but not scored. The client, C and vLLM ran on the
same pod, so timings contain no proxy or network time.

## Question

Which vLLM scheduling setting serves the A/B request path best: the shared baseline,
a larger prefill budget (`--max-num-batched-tokens 4096`), or fewer concurrent sequences
(`--max-num-seqs 8`)? Memory and KV cache settings are measured separately.

## Setup

- **GPU:** one NVIDIA L40S 48 GB, RunPod On-Demand, driver 595.112.07.
- **Serving:** vLLM 0.11.0 (pip install with `transformers<5` on the RunPod PyTorch 2.8.0
  template, not the `vllm/vllm-openai:v0.11.0` image of decision 7). Prefix caching off,
  max model length 16,384, up to 16 images per request, seed 0, GPU memory utilisation
  0.90, KV cache dtype `auto`.
- **Model:** `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`, revision `d9748a51ae66`, loaded from a
  local copy of that revision. Served as `qwen3-vl-30b-a3b`. Weights leave about 6.0 GiB
  of KV cache (66,000 tokens).
- **Path:** `packages/central/scripts/run_load_sweep.py` → C (`gigacity_central.server`,
  vLLM backend) → vLLM. This is the path A/B use.
- **Workload:** the 32 calibration clips of the 80-video pilot (seed 0). The pilot was
  rebuilt with `gigacity_edge.pilot --n-videos 80 --seed 0` and matched the committed
  [pilot answers CSV](data/2026-11-11-pilot80-q30-l40s-answers.csv) on every question
  ID, video and split. One clip is the warm-up; 31 are measured. Uniform selector,
  8 frames, 448×252 JPEG at quality 85, temperature 0, at most 16 output tokens.
- **Load:** closed-loop. At each concurrency level (1, 4, 8, 16), all 31 requests are
  sent with that many in flight. Three repeats per config on one vLLM launch. Throughput
  is completed requests divided by the wall time of the level.
- **Code:** commit `2430c36` on `feat/c-server-config-sweep`
  (`run_server_configs.sh scheduling`).

| Config | `--max-num-batched-tokens` | `--max-num-seqs` |
|---|---|---|
| baseline | 2048 | 16 |
| batch-tokens-4096 | **4096** | 16 |
| max-seqs-8 | 2048 | **8** |

## Results

All 1,116 requests completed and returned a parsed Yes or No. Throughput is the median
of three repeats, with the range in brackets. Latencies pool all three repeats (93
requests per cell).

| Concurrency | Config | Completed/s | p50 RTT | p95 RTT | Failures |
|---|---|---|---|---|---|
| 1 | baseline | 5.49 (2.68–5.73) | 195 ms | 415 ms | 0 |
| 1 | batch-tokens-4096 | 5.17 (2.94–5.37) | 202 ms | 411 ms | 0 |
| 1 | max-seqs-8 | 5.26 (3.14–5.64) | 200 ms | 408 ms | 0 |
| 4 | baseline | 8.86 (8.44–8.94) | 431 ms | 586 ms | 0 |
| 4 | batch-tokens-4096 | 8.32 (8.12–8.92) | 435 ms | 596 ms | 0 |
| 4 | max-seqs-8 | 8.55 (8.39–8.60) | 455 ms | 609 ms | 0 |
| 8 | baseline | 10.45 (9.75–10.45) | 690 ms | 1,099 ms | 0 |
| 8 | batch-tokens-4096 | 10.39 (9.93–10.63) | 710 ms | 1,033 ms | 0 |
| 8 | max-seqs-8 | 10.32 (10.13–10.38) | 694 ms | 1,037 ms | 0 |
| 16 | baseline | 10.11 (9.98–10.34) | 1,355 ms | 2,262 ms | 0 |
| 16 | batch-tokens-4096 | **11.22 (11.08–11.22)** | **1,251 ms** | **1,884 ms** | 0 |
| 16 | max-seqs-8 | 10.32 (10.06–10.41) | 1,375 ms | 1,748 ms | 0 |

Per-request rows: [CSV](data/2026-12-01-c-scheduling-l40s.csv).

## Findings

1. **`--max-num-batched-tokens 4096` helps once requests queue.** At concurrency 16 it
   serves 11% more requests per second than the baseline, with p50 8% lower and p95 17%
   lower. The repeat ranges do not overlap. At concurrency 1 to 8 there is no
   difference. An 8-frame request has about 1,000 prompt tokens, so a 2,048-token budget
   admits about two prefills per step; 4,096 admits about four.
2. **`--max-num-seqs 8` does not help.** Throughput at concurrency 16 stays at the
   concurrency 8 level and overlaps the baseline. Its p95 is lower, but p50 is not, and a
   p95 from 93 requests rests on about five values. Keep 16.
3. **The baseline saturates at about 10 requests per second by concurrency 8.** Above
   that, extra concurrency adds queueing time, not throughput.
4. **Memory is not the limit at this load.** vLLM's logged KV cache usage peaked at about
   6% of 66,000 tokens. Sixteen 8-frame requests need about 17,000 tokens, a quarter of
   the cache. No requests waited for KV space.

**Proposed scheduling setting for the combined confirmation sweep:** 4096 batched
tokens, 16 sequences.

## Caveats

- **Repeated clips are probably cached.** Each level resends the same 31 clips. At
  concurrency 1, the median RTT is about 310 ms in the first repeat and about 175 ms in
  repeats 2 and 3, in every config. That pattern fits vLLM's multimodal preprocessing
  cache, which prefix-caching-off does not disable. The effect is the same across
  configs, so the comparison holds, but absolute numbers are optimistic for live cameras
  that always send new frames. The confirmation sweep should disable that cache
  (`--mm-processor-cache-gb 0`; check `vllm serve --help`) or add warm-up passes.
- **Lower than the November 17 numbers.** That run reached 13.3 requests/s at 8 frames
  and concurrency 16 by calling vLLM directly with one repeated payload. This run goes
  through C with 31 distinct clips. The path, the payloads and the load pattern all
  differ, so the gap is not a measure of C's overhead.
- **Burst load, not live arrivals.** All requests at a level start together.
- **One launch per config.** Repeats share a server launch; launch-to-launch variation is
  not measured.
- **Untuned kernels.** vLLM warned that it used default MoE and FP8 block kernel configs
  for this model on the L40S. Tuned configs may raise throughput for every setting.

## Reproducing

On an L40S pod with vLLM 0.11.0 and the repo synced:

```bash
MODEL_REPO=<local copy of Qwen/Qwen3-VL-30B-A3B-Instruct-FP8@d9748a51ae66> \
PILOT=data/pilot80/pilot_questions.jsonl VIDEOS=data/videos \
  bash packages/central/scripts/run_server_configs.sh scheduling
```

Raw JSONL, launch flags and vLLM logs are kept out of Git.

GPU cost: one L40S for about 1.2 hours including setup, about $1.30.
