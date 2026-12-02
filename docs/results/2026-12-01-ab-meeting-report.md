# A/B Final Experiment Report: TAD Frame Selection and Next Steps

- **Date:** December 1, 2026.
- **Audience:** Full team (A/B, C/D) and mentors (Binze Cai, Xi Cheng).
- **Branch:** `feat/ab-auc-sweep` (rebased on `origin/feat/ab-whole-video-pipeline`).
- **Fixed Benchmark Model:** `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8` (`rev d9748a51`, 448 px cap, prompt `v1`).

## Summary

- **Complete Phase 1 validation:** We evaluated five new edge frame-selection hypotheses across **404 fresh TAD-benchmark CCTV clips** (277 accident, 127 normal) with zero label leakage and 148 passing workspace unit tests.
- **Held-out TAD QA winner (218 clips, 436 paired Qs):** `motion-v2-32` achieved the highest accuracy (**79.8%**), crash recall (**69.7%**), and ROC AUC (**0.879**, 95% CI 0.845–0.909), beating baseline `motion-16` (**75.2%** acc, 0.865 AUC) and `uniform-16` (**78.4%** acc, 0.875 AUC).
- **Naive pixel diffing underperformed uniform sampling:** Baseline `motion-16` scored lower than `uniform-16` on held-out TAD clips (75.2% vs. 78.4%), confirming Binze's feedback that simple frame diffing needed upgrading.
- **Live EcoFrame did not transfer cleanly on short clips:** On held-out TAD clips (median 13.5 s), `ecoframe-8-to-32` escalated only 19.0% of questions, lowering AUC to **0.841** and raising p95 latency to **45.2 s**.
- **Real quiet-road false-alarm check (404 clips: 277 accident, 127 normal):** Both `uniform-16` and `ecoframe-8-to-32` achieved **0.0% false-alarm rate** across all 127 normal CCTV clips. `uniform-16` reached **91.1% accuracy**, **87.0% crash recall**, and **0.993 ROC AUC** (95% CI 0.987–0.998).
- **Next focus (per Dec 1 meeting):** No new edge experiments before finals. Merge `feat/ab-whole-video-pipeline` and `feat/ab-auc-sweep` into `main`, package configurable RunPod templates for swappable VLM backends, and prepare the combined 5–6 page final report (target December 18–19).

---

## 1. Project Plan and Status

Per the December 1 meeting, there is no final presentation; the track will submit one combined 5–6 page report around December 18–19 (after finals). Code packaging and merging to `main` take priority over new experiments.

| Phase | Deliverable | Owner | Status |
|---|---|---|---|
| Phase 1.1 | Unpack 404 TAD clips, build leak-free splits, build HTML frame inspector | A/B | Done |
| Phase 1.2 | Implement 5 hypotheses (`motion-v2`, `yolo-interact` + ROI, `fusion`, `ecoframe`, `codec-pkt`) | A/B | Done |
| Phase 1.3a | Stage A: CPU event-capture screen + pre-cache 2,290 frame sets locally | A/B | Done |
| Phase 1.3b | Stage B: 11-arm GPU dev screen (30 clips, 60 Qs, 660 requests) | A/B | Done |
| Phase 1.3c | Stage C Part 1: Held-out TAD QA sweep (218 clips, 436 Qs, 1,744 requests) | A/B | Done |
| Phase 1.3d | Stage C Part 2: `tad_crash_vs_normal` false-alarm test (404 clips, 808 requests) | A/B | Done |
| Phase 2 | Merge integrated branches into `main`; expose `yes_probability` in C backend; E2E demo | A/B + C/D | Next |
| Phase 3 | Portable YAML runner (`experiment.py`), RunPod serving templates, followable `README` | A/B + C/D | In progress |

---

## 2. What A/B Built

All code passes Ruff formatting/lint and all **148 workspace tests**.

1. **Clean TAD dataset (`data/tad/`):** All 404 clips from `tad-benchmark.zip` passed integrity and duplicate checks (zero excluded). Over 60% of clips are 1080p or higher, with a median length of 13.5 s. Three leak-free splits (offline labels kept separate):
   - `dev`: 30 accident clips (60 paired Yes/No questions).
   - `eval`: 218 held-out accident clips (436 paired questions).
   - `crash_vs_normal`: 404 clips (277 accident, 127 normal CCTV) for real quiet-road false alarms.
2. **Selectors tested (3 baselines and 5 new hypotheses):**

| Selector | Type | How it works (simple view) |
|---|---|---|
| `uniform` | Baseline | Picks frames at equal time steps across the clip (< 0.05 s CPU). |
| `motion` | Baseline | Compares each whole frame to the previous frame and picks the largest total pixel change. |
| `clip-generic` | Baseline | Scores each frame with CLIP ViT-B/32 against generic crash captions and picks the highest scores. |
| `motion-v2` | Hypothesis 1 | Splits each frame into a 4×4 grid, tracks the top local motion cells, filters whole-frame scene cuts, and picks 3-frame bursts (`before`, `impact`, `after`) plus global context frames. |
| `yolo-interact` / `yolo-interact-roi` | Hypothesis 2 | Tracks vehicles with YOLO11n + ByteTrack and scores proximity/overlap, sudden stops, and shape changes. The `roi` mode also sends zoomed crops of interacting vehicles. |
| `fusion-clip-motion` / `fusion-clip-yolo` | Hypothesis 3 | Combines normalized CLIP semantic scores with `motion-v2` or `yolo-interact` scores (50/50) and picks 3-frame bursts around top peaks. |
| `ecoframe-gated` | Hypothesis 4 | Sends 8 frames first; stops if `yes_probability` is confident, or escalates to 32 frames when uncertain. |
| `codec-pkt` | Hypothesis 5 | Reads compressed P-frame packet sizes via `ffprobe` without pixel decoding; packet-size spikes mark fast scene changes. |

3. **Tooling and portability:** `inspect_frames.py` (self-contained HTML thumbnail galleries), `experiment.py` (YAML config runner with CSV `--resume`, frame caching, and multi-pod sharding), `report.py` (3-metric table + 2 charts), `runpod_ctl.py` (REST v2 pod manager), and [EXPERIMENT_RUNBOOK.md](../EXPERIMENT_RUNBOOK.md).

---

## 3. Stage A Results: CPU Selector Screen (Zero GPU Cost)

![Stage A CPU Selector Screen](plots/2026-12-01/01-stage-a-cpu-capture-vs-speed.png)

- **Short clips favor `uniform`:** Median TAD clip length is 13.5 s, so 16 uniform frames already sample ~1.2 fps and hit **90%** of TAR crash intervals strictly (**93%** within ±1 s) in < 0.05 s.
- **`motion-v2` matches `motion` speed:** Both run in **0.29–0.30 s/clip** and hit **90%** within ±1 s at 16 frames while `motion-v2` packs more frames inside the crash interval (42% vs. 38% at 8 frames).
- **YOLO is heavy on CPU:** `yolo-interact` takes **5.20 s/clip** and `fusion-clip-yolo` takes **6.67 s/clip** (18× to 23× slower than `motion-v2`).
- **`codec-pkt` trails on capture:** Packet-size spikes hit **63%** strict (**80%** within ±1 s) at 16 frames.

---

## 4. Stage B Results: 11-Arm Dev Screen (30 Clips, 60 Questions)

All **660 of 660** requests completed on one RunPod L40S (`Qwen3-VL-30B-A3B-Instruct-FP8`, 448 px cap, concurrency 6) with 100% score coverage. [Per-question CSV](data/2026-12-01-tad-dev-screen.csv)

![Stage B 11-Arm Dev Screen](plots/2026-12-01/02-stage-b-dev-screen-quality-vs-cost.png)

| Arm | Mean Frames | Accuracy | Yes Recall | ROC AUC (95% CI) | Mean Size | p95 Latency |
|---|---:|---:|---:|---:|---:|---:|
| `motion-v2-32` | 32.0 | 80.0% | **73.3%** | **0.923** (0.857–0.976) | 1133.9 kB | 20.30 s |
| `yolo-interact-roi-16` | 15.8 | 75.0% | 60.0% | **0.917** (0.846–0.969) | 479.7 kB | **14.20 s** |
| `clip-generic-16` | 16.0 | 78.3% | 66.7% | 0.909 (0.822–0.972) | 567.0 kB | 19.49 s |
| `uniform-16` (baseline) | 16.0 | 80.0% | 66.7% | 0.903 (0.831–0.964) | 570.2 kB | 17.31 s |
| `motion-v2-8` | **8.0** | 80.0% | 70.0% | 0.903 (0.827–0.964) | **282.3 kB** | **14.20 s** |
| `yolo-interact-16` | 16.0 | 80.0% | 66.7% | 0.899 (0.813–0.963) | 568.1 kB | 17.67 s |
| `motion-16` (baseline) | 16.0 | 78.3% | 66.7% | 0.896 (0.816–0.959) | 564.1 kB | 19.50 s |
| `motion-v2-16` | 16.0 | 71.7% | 63.3% | 0.879 (0.792–0.949) | 567.5 kB | 14.68 s |
| `ecoframe-8-to-32` *(offline dev cal.)* | ~17.6 | **81.7%** | — | **0.923** *(offline)* | ~622 kB | — |

*Other 16-frame arms: `fusion-clip-yolo-16` (0.900 AUC, 80.0% acc), `codec-pkt-16` (0.898 AUC, 75.0% acc), `fusion-clip-motion-16` (0.896 AUC, 76.7% acc).*

- **ROI zoom helped ranking on HD CCTV:** `yolo-interact-roi-16` beat plain `yolo-interact-16` (**0.917 vs. 0.899 AUC**) while cutting request size by **15%** (479.7 vs. 568.1 kB).
- **Offline EcoFrame calibration:** Threshold band `[0.40, 0.95]` escalated 30% of dev questions from 8 to 32 frames, matching 32-frame AUC (**0.923**) at half the frame budget.

---

## 5. Stage C Part 1 (FINAL): Held-Out TAD QA (218 Clips, 436 Questions)

All **1,744 of 1,744** requests completed on the same warm L40S (concurrency 8, 100% score coverage, zero failures). [Per-question CSV](data/2026-12-01-tad-eval-confirm.csv)

![Stage C Held-Out Quality vs. Frame Count](plots/2026-12-01/03-stage-c-eval-quality-vs-frames.png)

![Stage C Held-Out Quality vs. Cost](plots/2026-12-01/04-stage-c-eval-quality-vs-cost.png)

| Arm | Mean Frames | Accuracy | Yes Recall | ROC AUC (95% CI) | Mean Size | p95 Latency | Escalation Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`motion-v2-32`** | 32.0 | **79.8%** | **69.7%** | **0.879** (0.845–0.909) | 1113.9 kB | 34.22 s | 0.0% |
| `uniform-16` | 16.0 | 78.4% | 66.5% | 0.875 (0.842–0.906) | 558.7 kB | 29.78 s | 0.0% |
| `motion-16` | 16.0 | 75.2% | 63.8% | 0.865 (0.830–0.896) | 556.3 kB | **29.18 s** | 0.0% |
| `ecoframe-8-to-32` | **14.1** | 75.5% | 58.3% | 0.841 (0.802–0.877) | **494.1 kB** | 45.21 s | 19.0% |

*Matched ROC AUC uses all 436 questions across 218 clips (2,000 clip-level bootstrap draws, seed 0).*

**Takeaways:**
- **`motion-v2-32` is the top overall setting:** +4.6 pts accuracy and +5.9 pts Yes recall over baseline `motion-16`, at roughly double the bandwidth (1,113.9 kB vs. 556.3 kB).
- **`uniform-16` is the strongest cost-balanced baseline on short clips:** On 13.5 s clips, `uniform-16` beats naive `motion-16` (**78.4% vs. 75.2%** accuracy; **0.875 vs. 0.865** AUC) with zero CPU selection overhead.
- **Two-stage `ecoframe-8-to-32` underperformed on held-out short clips:** Only 19.0% of questions escalated under `[0.40, 0.95]`, leaving too many hard crashes at 8 frames (Yes recall 58.3%, AUC 0.841) while two round trips raised p95 latency to 45.21 s.

---

## 6. Stage C Part 2 (FINAL): Crash vs. Normal CCTV Detection (404 Clips)

To measure **real quiet-road false-alarm rates** (which TAR distractor `No` questions cannot), we ran all **404 TAD clips** (277 accident, 127 normal CCTV) using the fixed monitoring prompt (`"Did any traffic collision occur during the shown observation window?"`). [Per-question CSV](data/2026-12-01-tad-crash-vs-normal.csv)

![Stage C Crash vs. Normal Quality vs. Cost](plots/2026-12-01/05-stage-c-crash-vs-normal-cost.png)

| Arm | Mean Frames | Accuracy | Crash Recall | Normal-Road FPR | ROC AUC (95% CI) | Mean Size | p95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`uniform-16`** | 16.0 | **91.1%** | **87.0%** | **0.0%** (0/127) | **0.993** (0.987–0.998) | 575.4 kB | **54.48 s** |
| `ecoframe-8-to-32` | **14.6** | 87.6% | 81.9% | **0.0%** (0/127) | 0.987 (0.979–0.994) | **509.0 kB** | 99.52 s |

*Matched ROC AUC uses 403 shared clips (1 request failed in `uniform-16`; 404/404 scored in `ecoframe-8-to-32`, 20.5% Stage-2 escalation).*

**Takeaways:**
- **Zero false alarms on quiet roads:** Neither arm produced a single false positive across all 127 normal CCTV clips (`FPR = 0.0%`).
- **Strong binary crash detection:** On real crash-vs-normal detection, `Qwen3-VL-30B-A3B-Instruct-FP8` with `uniform-16` reaches **91.1% accuracy**, **87.0% crash recall**, and **0.993 ROC AUC** — much higher than fine-grained TAR distractor QA because real normal traffic is clearly distinguishable from collisions.

---

## 7. Operational Notes & Next Steps

- **RunPod notes:** On `US-MO-1` (1× L40S, \$1.09/hr), `hf_transfer` downloaded the 30 GB model in **2.7 minutes**, while container-disk safetensors load took **17.3 minutes**. Reusing one warm pod across Stage B + Stage C Part 1 + Stage C Part 2 completed all **3,212 VLM requests** in one session (~2.5 hrs, ~\$2.75 total) before termination.
- **Immediate priorities (per Dec 1 meeting):**
  1. Merge `feat/ab-whole-video-pipeline` + `feat/ab-auc-sweep` into `main` so all teams share one runnable baseline.
  2. Package configurable **RunPod templates** + followable `README` so serving models (Qwen, MoE, NVIDIA Real-Time VLM) can be swapped cleanly.
  3. Expose `yes_probability` (`confidence`) in C's `vllm_backend` and run one verified end-to-end demo (`configs/e2e_central.yaml`).
  4. Write the combined 5–6 page final report (target December 18–19).
