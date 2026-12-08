# A/B Final Experiment Report: TAD Frame Selection and Next Steps

- **Date:** December 1, 2026.
- **Audience:** Full team (A/B and C/D) and mentors (Binze Cai and Xi Cheng).
- **Branch:** `feat/ab-auc-sweep` (rebased on `origin/feat/ab-whole-video-pipeline`).
- **Fixed Benchmark Model:** `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8` (`rev d9748a51`, 448 px cap, prompt `v1`).

## Key Takeaways

- **All Phase 1 experiments are complete.** We tested five new frame selectors across **404 fresh TAD-benchmark CCTV clips** (277 crash clips and 127 normal clips).
- **Top accuracy on held-out TAD QA (218 clips, 436 questions):** `motion-v2-32` scored **79.8% accuracy**, **69.7% Yes recall**, and **0.879 ROC AUC** (95% CI 0.845–0.909).
- **Best balance at 16 frames on short clips:** `uniform-16` scored **78.4% accuracy** and **0.875 ROC AUC** at half the bytes (558.7 kB vs. 1113.9 kB).
- **Simple frame diffs hurt accuracy:** Baseline `motion-16` scored lower than `uniform-16` (75.2% vs. 78.4% accuracy). This confirms Binze's feedback that naive pixel diffs are too rough.
- **Two-stage EcoFrame did not help on short clips:** `ecoframe-8-to-32` escalated only 19.0% of held-out questions. Its ROC AUC fell to **0.841** and p95 latency rose to **45.2 s**.
- **Zero false alarms on quiet roads (404 clips):** Both `uniform-16` and `ecoframe-8-to-32` gave **0.0% false alarms** across all 127 normal CCTV clips. `uniform-16` reached **91.1% accuracy**, **87.0% crash recall**, and **0.993 ROC AUC**.
- **Next focus (December 1 team sync):** Stop new edge experiments before finals. Merge all branches into `main` and add RunPod templates. Write the 5–6 page final report by December 18–19.

---

## 1. Project Plan and Status

Track 1 has no final presentation. The team will submit one combined 5–6 page report around December 18–19 after finals. Code merge into `main` and configurable RunPod templates now take priority over new experiments.

| Phase | Deliverable | Owner | Status |
|---|---|---|---|
| Phase 1.1 | Unpack 404 TAD clips, build leak-free splits, build HTML frame inspector | A/B | Done |
| Phase 1.2 | Build 5 hypotheses (`motion-v2`, `yolo-interact` + ROI, `fusion`, `ecoframe`, `codec-pkt`) | A/B | Done |
| Phase 1.3a | Stage A: CPU capture screen and local pre-cache of 2,290 frame sets | A/B | Done |
| Phase 1.3b | Stage B: 11-arm GPU dev screen (30 clips, 60 questions, 660 requests) | A/B | Done |
| Phase 1.3c | Stage C Part 1: Held-out TAD QA sweep (218 clips, 436 questions, 1,744 requests) | A/B | Done |
| Phase 1.3d | Stage C Part 2: Crash vs. normal false-alarm test (404 clips, 808 requests) | A/B | Done |
| Phase 2 | Merge integrated branches into `main`, add `yes_probability` in C, run E2E demo | A/B + C/D | Next |
| Phase 3 | Portable YAML runner (`experiment.py`), RunPod templates, clear `README` | A/B + C/D | In progress |

---

## 2. Dataset and Selectors

All code passes Ruff checks and all **149 workspace unit tests**.

### Clean TAD-benchmark splits (`data/tad/`)

All 404 clips from `tad-benchmark.zip` passed integrity and duplicate checks (zero clips dropped). More than 60% of clips are 1080p or higher, and the median clip length is 13.5 s. Offline labels stay in separate JSON files and never enter selection or inference.

- **`dev`:** 30 crash clips (60 paired Yes/No questions).
- **`eval`:** 218 untouched crash clips (436 paired Yes/No questions).
- **`crash_vs_normal`:** 404 clips (277 crash clips and 127 normal CCTV clips) to measure real quiet-road false alarms.

### Selectors (3 baselines and 5 hypotheses)

| Selector | Type | Simple description |
|---|---|---|
| `uniform` | Baseline | Picks frames at equal time steps across the clip (< 0.05 s CPU). |
| `motion` | Baseline | Compares each whole frame to the previous frame and picks the largest total pixel change. |
| `clip-generic` | Baseline | Scores each frame with CLIP ViT-B/32 against generic crash text and picks the top scores. |
| `motion-v2` | Hypothesis 1 | Splits each frame into a 4×4 grid, drops whole-frame cuts, and picks 3-frame bursts (`before`, `impact`, `after`) plus context frames. |
| `yolo-interact` / `yolo-interact-roi` | Hypothesis 2 | Uses YOLO11n + ByteTrack to score vehicle overlap, sudden stops, and shape changes. The `roi` mode also sends zoomed crops of close vehicles. |
| `fusion-clip-motion` / `fusion-clip-yolo` | Hypothesis 3 | Combines normalized CLIP scores with `motion-v2` or `yolo-interact` scores (50/50) and picks 3-frame bursts around top peaks. |
| `ecoframe-gated` | Hypothesis 4 | Sends 8 frames first. If `yes_probability` is confident, it stops. If not, it sends 32 frames. |
| `codec-pkt` | Hypothesis 5 | Reads P-frame packet sizes with `ffprobe` and decodes zero pixels. Packet-size spikes mark fast scene changes. |

We also built `inspect_frames.py` (HTML frame grids), `experiment.py` (YAML runner with CSV `--resume`), and `report.py` (3 metrics and 2 charts). We added `runpod_ctl.py` (RunPod REST v2 tool) and [EXPERIMENT_RUNBOOK.md](../EXPERIMENT_RUNBOOK.md).

---

## 3. Stage A Results: CPU Selector Screen (Zero GPU Cost)

Before we started a GPU pod, we measured TAR event-interval hit rate and CPU scan time across all 30 `dev` clips. Refer to the plot below for the capture vs. speed trade-off.

![Stage A CPU Selector Screen](plots/2026-12-01/01-stage-a-cpu-capture-vs-speed.png)

**Takeaways from Stage A (plot above):**

- **Short clips favor `uniform`:** Median TAD length is 13.5 s. At 16 frames, `uniform` samples approximately 1.2 frames/s and hits **90%** of crash intervals strictly (**93%** within ±1 s) in under 0.05 s.
- **`motion-v2` stays fast on CPU:** `motion-v2` runs in **0.29 s/clip** (baseline `motion` takes 0.30 s/clip). At 8 frames, `motion-v2` packs more frames inside the crash window (42% vs. 38%).
- **YOLO costs much more CPU:** `yolo-interact` takes **5.20 s/clip** and `fusion-clip-yolo` takes **6.67 s/clip** (18× to 23× slower than `motion-v2`).
- **`codec-pkt` trails on capture:** Packet-size spikes hit only **63%** strict (**80%** within ±1 s) at 16 frames.

---

## 4. Stage B Results: 11-Arm Dev Screen (30 Clips, 60 Questions)

We ran all 11 arms on one RunPod L40S (48 GB VRAM, `Qwen3-VL-30B-A3B-Instruct-FP8`, 448 px cap, concurrency 6). All **660 of 660** requests finished with 100% score coverage. Refer to the Stage B plot below and [the dev CSV](data/2026-12-01-tad-dev-screen.csv).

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

*Other 16-frame arms scored near `motion-16`: `fusion-clip-yolo-16` (0.900 AUC, 80.0% acc), `codec-pkt-16` (0.898 AUC, 75.0% acc), and `fusion-clip-motion-16` (0.896 AUC, 76.7% acc).*

**Takeaways from Stage B (plot and table above):**

- **More frames still give the highest score:** `motion-v2-32` hit **0.923 ROC AUC** and **73.3% Yes recall**, at double the request size (1133.9 kB).
- **ROI zoom helps on HD CCTV:** `yolo-interact-roi-16` beat plain `yolo-interact-16` on ROC AUC (**0.917 vs. 0.899**) and cut request size by **15%** (479.7 vs. 568.1 kB).
- **Offline EcoFrame looked strong on dev:** Thresholds `[0.40, 0.95]` escalated 30% of dev questions from 8 to 32 frames. This matched 32-frame AUC (**0.923**) at approximately half the frames.
- **Static CLIP fusion did not beat motion:** CLIP encodes static images and text, not motion or crash actions. Neither CLIP fusion arm beat `motion-v2-32`.
- **30 clips are too few for a final pick:** All 95% confidence intervals overlap on 30 clips. We ran Stage C on 218 untouched clips to test these gains.

---

## 5. Stage C Part 1 (Final): Held-Out TAD QA (218 Clips, 436 Questions)

All **1,744 of 1,744** requests finished on the same warm L40S (concurrency 8, 100% score coverage, zero failures). Refer to the two Stage C plots below and [the held-out eval CSV](data/2026-12-01-tad-eval-confirm.csv).

![Stage C Held-Out Quality vs. Frame Count](plots/2026-12-01/03-stage-c-eval-quality-vs-frames.png)

![Stage C Held-Out Quality vs. Cost](plots/2026-12-01/04-stage-c-eval-quality-vs-cost.png)

| Arm | Mean Frames | Accuracy | Yes Recall | ROC AUC (95% CI) | Mean Size | p95 Latency | Escalation Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`motion-v2-32`** | 32.0 | **79.8%** | **69.7%** | **0.879** (0.845–0.909) | 1113.9 kB | 34.22 s | 0.0% |
| `uniform-16` | 16.0 | 78.4% | 66.5% | 0.875 (0.842–0.906) | 558.7 kB | 29.78 s | 0.0% |
| `motion-16` | 16.0 | 75.2% | 63.8% | 0.865 (0.830–0.896) | 556.3 kB | **29.18 s** | 0.0% |
| `ecoframe-8-to-32` | **14.1** | 75.5% | 58.3% | 0.841 (0.802–0.877) | **494.1 kB** | 45.21 s | 19.0% |

*Matched ROC AUC uses all 436 questions across 218 clips (2,000 clip-level bootstrap draws, seed 0).*

**Takeaways from Stage C Part 1 (plots and table above):**

- **`motion-v2-32` wins overall:** It beats baseline `motion-16` by **+4.6 points accuracy** and **+5.9 points Yes recall**. The cost is double bandwidth (1113.9 kB vs. 556.3 kB).
- **`uniform-16` is the best cost-balanced baseline on short clips:** As shown in the Quality vs. Cost plot, `uniform-16` beats naive `motion-16` (**78.4% vs. 75.2%** accuracy and **0.875 vs. 0.865** AUC) with zero CPU cost.
- **Two-stage `ecoframe-8-to-32` did not transfer well:** Only 19.0% of held-out questions escalated under `[0.40, 0.95]`. Too many hard crashes stopped at 8 frames (58.3% Yes recall, 0.841 AUC), and two round trips raised p95 latency to 45.21 s.

---

## 6. Stage C Part 2 (Final): Crash vs. Normal CCTV Detection (404 Clips)

TAR distractor `No` questions do not measure real false alarms on quiet roads. To measure real false alarms, we tested all **404 TAD clips** (277 crash clips and 127 normal CCTV clips) with one fixed question (`"Did any traffic collision occur during the shown observation window?"`). Refer to the plot below and [the crash-vs-normal CSV](data/2026-12-01-tad-crash-vs-normal.csv).

![Stage C Crash vs. Normal Quality vs. Cost](plots/2026-12-01/05-stage-c-crash-vs-normal-cost.png)

| Arm | Mean Frames | Accuracy | Crash Recall | Normal-Road FPR | ROC AUC (95% CI) | Mean Size | p95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`uniform-16`** | 16.0 | **91.1%** | **87.0%** | **0.0%** (0/127) | **0.993** (0.987–0.998) | 575.4 kB | **54.48 s** |
| `ecoframe-8-to-32` | **14.6** | 87.6% | 81.9% | **0.0%** (0/127) | 0.987 (0.979–0.994) | **509.0 kB** | 99.52 s |

*Matched ROC AUC uses 403 shared clips (1 request failed in `uniform-16`). `ecoframe-8-to-32` scored 404 of 404 clips with a 20.5% escalation rate.*

**Takeaways from Stage C Part 2 (plot and table above):**

- **Zero false alarms on quiet roads:** Neither arm gave a single false positive across all 127 normal CCTV clips (`FPR = 0.0%`).
- **Strong binary crash detection:** With `uniform-16`, `Qwen3-VL-30B-A3B-Instruct-FP8` reaches **91.1% accuracy**, **87.0% crash recall**, and **0.993 ROC AUC**. This is much higher than fine-grained TAR distractor QA because normal traffic looks clearly different from collisions.

---

## 7. RunPod Operations Summary

- **Disk read was the slow step, not download:** On RunPod `US-MO-1` (1× L40S at $1.09/hr), `hf_transfer` downloaded the 30 GB model in **2.7 minutes**. Container-disk shard load took **17.3 minutes**.
- **One warm pod ran all 3,212 VLM requests:** We cached all 2,290 frame sets on local CPU first. One warm pod finished Stage B and Stage C in approximately 2.5 hours (~$2.75 total). We stopped the pod right after the run.

---

## 8. Next Steps (December 2 – December 19)

1. **Merge all branches into `main`:** Combine `feat/ab-whole-video-pipeline` and `feat/ab-auc-sweep` into `main` before the next team sync.
2. **Add configurable RunPod templates:** Document RunPod templates and YAML configs in `README.md`. Make sure teammates can swap VLM backends (Qwen, MoE, or NVIDIA Real-Time VLM).
3. **Add `yes_probability` in C's vLLM backend:** Update `packages/central/src/gigacity_central/backends.py` to request `logprobs=True` (`top_logprobs=20`). Run one end-to-end check through `POST /v1/infer` (`configs/e2e_central.yaml`).
4. **Write the combined final report (December 18–19):** Write one 5–6 page Track 1 report. Include our semester work, final TAD results, system design, and future work (live 10 s replay and motion-aware encoders).
