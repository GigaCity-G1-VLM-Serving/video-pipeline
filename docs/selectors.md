# Edge Frame Selectors: Reference and Comparable Results

This document is the single source of truth for all edge frame selectors implemented in `packages/edge/`. It covers each selector's algorithm, dependencies, CPU cost, paper or method basis, and apples-to-apples benchmark results grouped strictly by dataset split.

All selectors see only video pixels (or packet metadata), capture timestamps, and an optional query string (`clip` only). Evaluation labels never enter selection, budgeting, or inference.

---

## 1. Selector Catalog

All selectors below share the same default frame preprocessing (`packages/edge/src/gigacity_edge/frames.py`): aspect-preserving downscale to a **448 px** long-edge cap rounded to **28 px** patch multiples, encoded as **JPEG quality 85**.

| Selector | Category | Algorithm & Key Defaults | Dependencies / License | CPU Cost (TAD `dev`, 13.5 s median) | Method / Paper Basis |
|---|---|---|---|---:|---|
| `uniform` | Baseline | Centers of `n` equal segments in `[0, duration_ms)`. Zero pixel decoding during selection. | Core (`opencv-python-headless`) | **< 0.05 s** | Standard temporal uniform sampling |
| `motion` | Baseline | 4 fps scan at `160×90` grayscale; mean absolute pixel diff vs. previous frame; NMS `pick_peaks` (`min_gap = duration / 2n`). | Core | 0.21–0.30 s | Classical whole-frame pixel differencing (cf. Reducto [6]) |
| `clip` | Baseline (query-aware) | 2 fps scan (`224×224` full-frame bicubic); max cosine similarity against `query` text via ONNX CLIP ViT-B/32; `pick_peaks`. Only query-aware selector (`run.py`, and `experiment.py` via #21). | Optional `[clip]` (`onnxruntime`, `tokenizers`) | ~1.0 s *(3.8 s on 63 s TAR clips)* | CLIP ViT-B/32 [1] |
| `clip-generic` | Baseline | Same as `clip`, but ignores `query` and scores against 3 generic crash prompts (`"a traffic accident"`, `"a car crash on the road"`, `"vehicles colliding at an intersection"`). | Optional `[clip]` | 1.03 s | CLIP ViT-B/32 [1] |
| `motion-v2` | Hypothesis 1 | 4 fps scan at `320×180` grayscale + `3×3` Gaussian blur; `4×4` spatial grid; drops whole-frame cuts (`>=75%` cells `>=25`); scores `mean(top-2 cells) - median(all cells)`; `pick_burst_peaks` (25% uniform context + 3-frame `±400 ms` bursts). | Core | **0.23–0.29 s** | Localized grid foreground motion + temporal bursts |
| `yolo-interact` | Hypothesis 2 | 3 fps scan (`imgsz=640`, `conf=0.25`) with YOLO11n + ByteTrack on traffic classes (person, bicycle, car, motorcycle, bus, truck); scores pairwise IoU (`2.0`) + proximity (`1.0`) + track accel (`1.5`) + box deformation (`1.0`); `pick_burst_peaks`. | Optional `[yolo]` (`ultralytics` **AGPL-3.0**, `lap`) | 3.08–5.20 s | Ultralytics YOLO11 [3] + ByteTrack [2] |
| `yolo-interact-roi` | Hypothesis 2 + ROI | Same scoring as `yolo-interact`, but reserves `roi_count` budget slots (4 in Stage B, default `budget // 4`) for zoomed union-box crops (`+35%` padding) around top interacting vehicles, stamped at `t + 1 ms`. | Optional `[yolo]` (`ultralytics` **AGPL-3.0**, `lap`) | 3.16 s | YOLO11 [3] + ByteTrack [2] + ROI zoom |
| `fusion-clip-motion` | Hypothesis 3a | Robust IQR-median normalization of `clip-generic` (2 fps) + `motion-v2` (4 fps) on a 4 fps grid; `50/50` blend (`alpha=0.5`); `pick_burst_peaks`. | Optional `[clip]` | 1.24 s | Multimodal static-semantic + motion fusion |
| `fusion-clip-yolo` | Hypothesis 3b | Robust IQR-median normalization of `clip-generic` (2 fps) + `yolo-interact` (3 fps) on a 4 fps grid; `50/50` blend (`alpha=0.5`); `pick_burst_peaks`. | Optional `[clip]`, `[yolo]` (**AGPL-3.0**) | 3.71–6.67 s | Multimodal static-semantic + object-interaction fusion |
| `codec-pkt` | Hypothesis 5 | Reads P/B-frame `pkt_size` via `ffprobe` (zero pixel decode); scores spike ratio above a 25-frame local median; `pick_burst_peaks`. | Core + system `ffprobe` (`ffmpeg`) | 0.93 s | CodecSight-inspired compressed-domain heuristic [5] |
| `ecoframe-gated` | Hypothesis 4 (policy wrapper) | Two-stage wrapper around any base selector (tested with `motion-v2`): sends `initial_budget=8` frames first; escalates to `escalated_budget=32` only if Stage 1 `yes_probability` falls in `(low, high)` (`[0.40, 0.95]` in Stage C) or is missing. | Core (needs `yes_probability` from server) | Same as base selector | EcoFrame-inspired confidence-gated escalation [4] |

*Note on licensing:* `ultralytics` (`[yolo]` extra) is licensed under **AGPL-3.0**. It is strictly an optional extra (`uv sync --extra yolo`) and is never installed in default dependencies.

*Historical baseline note:* The Nov 17 pilot also tested an exploratory `hybrid-8` arm (4 uniform + 4 motion-peak frames in `packages/edge/src/gigacity_edge/analysis/auc_sweep.py`); it scored below matched `motion-8` and was superseded by `motion-v2`'s `pick_burst_peaks`.

---

## 2. Benchmark Splits (Do Not Compare Across Splits)

Metrics below are strictly separated by dataset split because clip length, resolution, and question difficulty differ sharply:

1. **TAD-Benchmark (Dec 1, 2026 — primary apples-to-apples benchmark):** 404 fresh CCTV clips (277 crash, 127 normal; >60% `>=1080p`; median length **13.5 s**). Cleanly split into `dev` (30 crash clips, 60 paired Yes/No Qs), untouched `eval` (218 crash clips, 436 paired Qs), and `crash_vs_normal` (all 404 clips with one binary crash prompt).
2. **Accident-Bench / TAR Pilots (Nov 10–17, 2026 — earlier longer-clip pilots):** Median length **62.9 s** (range 10.5–212.5 s) across 25-video (50 Qs), 80-video (160 Qs), and 15-video (30 Qs) subsets.

**Important evaluation rule:** TAR distractor `No` questions ask about a non-occurring event on a crash video. They measure fine-grained QA discrimination, **not** quiet-road false alarms. Real false-alarm rate (FPR) is measured only on the 127 normal CCTV clips in Stage C Part 2.

---

## 3. Comparable Results

### 3.1 TAD-Benchmark Stage A: CPU Capture & Speed (30 `dev` Clips, Zero GPU Cost)

Source: [2026-12-01-ab-meeting-report.md](results/2026-12-01-ab-meeting-report.md).

![Stage A CPU Selector Capture vs. Speed](results/plots/2026-12-01/01-stage-a-cpu-capture-vs-speed.png)

- `uniform-16`: **< 0.05 s/clip** CPU; **90%** strict TAR event capture (**93%** within `±1 s`).
- `motion-v2`: **0.29 s/clip** CPU (matching `motion` at **0.30 s/clip**); at 8 frames packs more frames inside the annotated crash window (**42%** vs. **38%**).
- `codec-pkt-16`: **63%** strict (**80%** within `±1 s`).
- `yolo-interact` (**5.20 s/clip**) and `fusion-clip-yolo` (**6.67 s/clip**) run **18×–23× slower** on CPU than `motion-v2`.

### 3.2 TAD-Benchmark Stage B: All 11 Arms Head-to-Head (30 `dev` Clips, 60 Paired Qs)

Fixed serving setup: `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8` (`rev d9748a51`), 1× RunPod L40S (48 GB VRAM), 448 px cap, q85 JPEG, prompt `v1`, concurrency 6. **660/660** completed. 95% CIs use 2,000 clip-level bootstrap draws (`seed 0`). **Request size** reports mean `json_bytes` (full JSON request including base64-encoded frames, not raw `jpeg_bytes`; e.g., Stage C `uniform-16` is 558.7 kB JSON vs. 417.4 kB raw JPEG).
Source: [2026-12-01-tad-dev-screen.csv](results/data/2026-12-01-tad-dev-screen.csv).

![Stage B 11-Arm Dev Screen Quality vs. Cost](results/plots/2026-12-01/02-stage-b-dev-screen-quality-vs-cost.png)

| Arm | Mean Frames | Accuracy | Yes Recall | No Acc | ROC AUC (95% CI) | Mean Request Size (JSON, base64) | p95 Latency | Mean `select_ms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `motion-v2-32` | 32.0 | 80.0% | **73.3%** | 86.7% | **0.923** (0.857–0.976) | 1133.9 kB | 20.30 s | 225 ms |
| `yolo-interact-roi-16` | 15.8 | 75.0% | 60.0% | 90.0% | **0.917** (0.846–0.969) | 479.7 kB | **14.20 s** | 3164 ms |
| `clip-generic-16` | 16.0 | 78.3% | 66.7% | 90.0% | 0.909 (0.822–0.972) | 567.0 kB | 19.49 s | 1032 ms |
| `uniform-16` (baseline) | 16.0 | 80.0% | 66.7% | 93.3% | 0.903 (0.831–0.964) | 570.2 kB | 17.31 s | 0 ms |
| `motion-v2-8` | **8.0** | 80.0% | 70.0% | 90.0% | 0.903 (0.827–0.964) | **282.3 kB** | **14.20 s** | 253 ms |
| `fusion-clip-yolo-16` | 16.0 | 80.0% | 63.3% | **96.7%** | 0.900 (0.821–0.963) | 566.2 kB | 14.84 s | 3715 ms |
| `yolo-interact-16` | 16.0 | 80.0% | 66.7% | 93.3% | 0.899 (0.813–0.963) | 568.1 kB | 17.67 s | 3077 ms |
| `codec-pkt-16` | 16.0 | 75.0% | 56.7% | 93.3% | 0.898 (0.808–0.966) | 570.8 kB | 16.77 s | 930 ms |
| `motion-16` (baseline) | 16.0 | 78.3% | 66.7% | 90.0% | 0.896 (0.816–0.959) | 564.1 kB | 19.50 s | 209 ms |
| `fusion-clip-motion-16` | 16.0 | 76.7% | 66.7% | 86.7% | 0.896 (0.826–0.958) | 562.8 kB | 14.60 s | 1236 ms |
| `motion-v2-16` | 16.0 | 71.7% | 63.3% | 80.0% | 0.879 (0.792–0.949) | 567.5 kB | 14.68 s | 237 ms |
| `ecoframe-8-to-32` *(offline dev cal., `[0.40, 0.95]`, 30% esc.)* | ~17.6 | **81.7%** | — | — | **0.923** *(offline)* | ~622 kB | — | — |

*Takeaway:* All 95% CIs overlap on 30 clips, so Stage B served as a screen. Notably, `yolo-interact-roi-16` beat plain `yolo-interact-16` on ROC AUC (**0.917 vs. 0.899**) while cutting request size by **15%** (479.7 vs. 568.1 kB) because zoomed crops compress smaller than full frames. Static CLIP fusion arms did not beat `motion-v2-32`, matching Binze Cai's observation that CLIP encodes static image-caption semantics rather than temporal collision actions.

### 3.3 TAD-Benchmark Stage C Part 1: Held-Out QA Confirmation (218 Untouched Clips, 436 Qs)

Same L40S serving setup (concurrency 8). **1,744/1,744** completed, 100% score coverage.
Source: [2026-12-01-tad-eval-confirm.csv](results/data/2026-12-01-tad-eval-confirm.csv).

![Stage C Held-Out Quality vs. Frame Count](results/plots/2026-12-01/03-stage-c-eval-quality-vs-frames.png)

![Stage C Held-Out Quality vs. Cost](results/plots/2026-12-01/04-stage-c-eval-quality-vs-cost.png)

| Arm | Mean Frames | Accuracy | Yes Recall | No Acc | ROC AUC (95% CI) | Mean Request Size (JSON, base64) | p95 Latency | Escalation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`motion-v2-32`** | 32.0 | **79.8%** | **69.7%** | 89.9% | **0.879** (0.845–0.909) | 1113.9 kB | 34.22 s | 0.0% |
| **`uniform-16`** | 16.0 | 78.4% | 66.5% | 90.4% | 0.875 (0.842–0.906) | 558.7 kB | 29.78 s | 0.0% |
| `motion-16` | 16.0 | 75.2% | 63.8% | 86.7% | 0.865 (0.830–0.896) | 556.3 kB | **29.18 s** | 0.0% |
| `ecoframe-8-to-32` (`[0.40, 0.95]`) | **14.1** | 75.5% | 58.3% | **92.7%** | 0.841 (0.802–0.877) | **494.1 kB** | 45.21 s | 19.0% |

*Takeaway:* `motion-v2-32` wins on accuracy (+4.6 pp vs. `motion-16`), Yes recall (+5.9 pp), and ROC AUC at 2× bandwidth. At 16 frames, `uniform-16` beats naive `motion-16` with zero CPU scan overhead. Live `ecoframe-8-to-32` under-escalated on held-out clips (19.0% vs. 30% on dev), hurting recall (58.3%) and inflating p95 latency to 45.21 s across two round trips.

### 3.4 TAD-Benchmark Stage C Part 2: Crash vs. Normal CCTV (404 Clips: 277 Crash, 127 Normal)

Fixed binary prompt: `"Did any traffic collision occur during the shown observation window?"` (concurrency 8; 403 shared completed clips for matched ROC AUC due to 1 failed request in `uniform-16`).
Source: [2026-12-01-tad-crash-vs-normal.csv](results/data/2026-12-01-tad-crash-vs-normal.csv).

![Stage C Crash vs. Normal Quality vs. Cost](results/plots/2026-12-01/05-stage-c-crash-vs-normal-cost.png)

| Arm | Mean Frames | Accuracy | Crash Recall | Normal-Road FPR | ROC AUC (95% CI) | Mean Request Size (JSON, base64) | p95 Latency | Escalation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`uniform-16`** | 16.0 | **91.1%** | **87.0%** | **0.0%** (0/127) | **0.993** (0.987–0.998) | 575.4 kB | **54.48 s** | 0.0% |
| `ecoframe-8-to-32` (`[0.40, 0.95]`) | **14.6** | 87.6% | 81.9% | **0.0%** (0/127) | 0.987 (0.979–0.994) | **509.0 kB** | 99.52 s | 20.5% |

*Takeaway:* Both arms achieved **0.0% false alarms** on all 127 quiet-road CCTV clips, and `uniform-16` reached **0.993 ROC AUC** / **87.0% crash recall**.

### 3.5 Earlier Accident-Bench / TAR Pilots (Longer Clips, Median 62.9 s)

Kept separate from TAD because clips are ~4.7× longer and questions come from Accident-Bench / TAR.

- **Nov 11 Model & Selector Screen (80 videos, 160 Qs, `Qwen3-VL-30B-A3B-Instruct-FP8`, 1× H100):**
  - Event capture at 16 frames (±1 s / strict): `clip-generic` **91% / 81%**, `clip` 91% / 71%, `motion` 89% / 71%, `uniform` 90% / 68%.
  - End-to-end VLM accuracy (4 / 8 / 16 frames): `uniform` 60% / 63% / 68%, `motion` 62% / 62% / 68%, `clip-generic` 61% / 67% / 69% (differences at 8 frames not statistically significant, sign-test `p >= 0.19`). See [2026-11-11-model-and-selector-screen.md](results/2026-11-11-model-and-selector-screen.md).
- **Nov 17 Resolution, Extended Budget & Hybrid Sweeps (15 videos, 30 Qs, `Qwen3-VL-30B-A3B-Instruct-FP8`, 1× L40S):**
  - **Frames beat resolution at equal bytes:** `motion-16` at 448 px scored **0.804 AUC** (464 kB, 1.09 s p95) vs. `motion-8` at source resolution at **0.716 AUC** (443 kB, 2.41 s p95).
  - **More frames raise ranking:** In the extended budget run, `motion` 16 → 24 → 32 frames at 448 px moved AUC from **0.773 → 0.809 → 0.836** (464 → 707 → 951 kB).
  - **Hybrid 4+4 underperformed:** `hybrid-8-reduced` scored **0.658 AUC** (14/30) vs. matched `motion-8-reduced` at **0.673 AUC** (17/30). See [2026-11-17-ab-meeting-update.md](results/2026-11-17-ab-meeting-update.md).

![Nov 17 Motion Frame Budgets by Resolution](results/plots/2026-11-17/ROC-01-Motion-Frame-Budgets-by-Resolution.png)

![Nov 17 AUC vs. Frame Count](results/plots/2026-11-17/Sweep-01-AUC-vs-Frame-Count.png)

---

## 4. Practical Selection Guide

| Goal / Constraint | Recommended Selector | Why |
|---|---|---|
| **Maximum accuracy & recall** (bandwidth available) | `motion-v2-32` | Top Stage C QA score (**79.8% acc, 69.7% Yes recall, 0.879 AUC**); fast on CPU (~0.25 s/clip). |
| **Best cost-balanced default on short clips (~10–15 s)** | `uniform-16` | Near-top QA (**78.4% acc, 0.875 AUC**), **0.993 AUC / 0.0% FPR** on crash-vs-normal, half the bytes of 32 frames, <0.05 s CPU. |
| **Tight bandwidth on HD CCTV with spare edge CPU** | `yolo-interact-roi-16` | Strong Stage B AUC (**0.917**) at **15% smaller payload** than full-frame 16-frame arms (479.7 kB); caveat: ~3.2 s CPU/clip and optional AGPL-3.0 dependency. |
| **Avoid as default on short clips** | `motion-16`, `codec-pkt-16`, static `clip-*`, `ecoframe-8-to-32` | Naive `motion-16` loses to `uniform-16`; `codec-pkt` trails on event capture; static CLIP misses collision motion; two-stage `ecoframe` under-escalates and doubles tail latency on 13.5 s clips (better suited to long multi-minute streams once Stage 1 calibration improves). |

---

## 5. Adding or Swapping a Selector

Selectors plug into `packages/edge/` through the `FrameSelector` adapter protocol and central registry (`packages/edge/src/gigacity_edge/selector_adapter.py`, tracked in #10). To run any registered selector in a sweep, reference its name in a YAML arm under `configs/` (see [EXPERIMENT_RUNBOOK.md](EXPERIMENT_RUNBOOK.md)).

---

## 6. Verified References

1. **CLIP:** Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. 2021. *Learning Transferable Visual Models From Natural Language Supervision.* ICML 2021, PMLR Vol. 139, pp. 8748–8763 (`arXiv:2103.00020`). Used via ONNX weights `Xenova/clip-vit-base-patch32` (`rev 6b7c523703ae26e39be4b03774966f8571c7f523`).
2. **ByteTrack:** Yifu Zhang, Peize Sun, Yi Jiang, Dongdong Yu, Fucheng Weng, Zehuan Yuan, Ping Luo, Wenyu Liu, and Xinggang Wang. 2022. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV 2022 (`arXiv:2110.06864`).
3. **Ultralytics YOLO11:** Glenn Jocher and Jing Qiu. 2024. *Ultralytics YOLO11* (Version 11.0.0) [Software]. `https://github.com/ultralytics/ultralytics` (License: **AGPL-3.0**).
4. **EcoFrame:** Ke Li, Jiayu Chen, Maoliang Li, Zihao Zheng, Hailong Zou, Hengyi Zhang, Xuanzhe Liu, and Xiang Chen. 2026. *When and Where to Look: Adaptive Visual Evidence Scheduling for Efficient Long Video Understanding.* `arXiv:2608.03918`. *(Our `adaptive.py` implements an EcoFrame-inspired two-stage confidence-gated budgeting heuristic using first-token `yes_probability`, without EcoFrame's attention-guided candidate proposal module.)*
5. **CodecSight:** Yulin Zou, Yan Chen, Wenyan Chen, JooYoung Park, Shivaraman Nitin, Luo Tao, Francisco Romero, and Dmitrii Ustiugov. 2026. *CodecSight: Leveraging Video Codec Signals for Efficient Streaming VLM Inference.* `arXiv:2604.06036`. *(Our `codec-pkt` implements a CodecSight-inspired compressed-domain heuristic using `ffprobe` P/B-frame `pkt_size` spikes normalized by a 25-frame local median.)*
6. **Reducto:** Yuanqi Li, Arthi Padmanabhan, Pengzhan Zhao, Yufei Wang, Guoqing Harry Xu, and Ravi Netravali. 2020. *Reducto: On-Camera Filtering for Resource-Efficient Real-Time Video Analytics.* ACM SIGCOMM 2020.
