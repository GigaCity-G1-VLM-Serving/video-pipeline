# A/B update — frame budget, resolution, and next steps

November 17, 2026

## TL;DR

- **Working baseline: 16 motion-selected frames at a 448 px cap.** It scored **0.804 ROC AUC** versus **0.716** for 8 source-resolution frames at similar request size (**464 vs. 443 kB**).
- **More frames may help ranking.** In a separate run, going from 16 to 32 reduced-resolution frames raised AUC from **0.773 to 0.836**, roughly doubled request size, and moved from **19 to 18 correct out of 30**.
- **Keep the current prompt and motion selector.** The frame-citation prompt and the uniform-plus-motion selector both scored lower than their matched baselines.
  - **Meeting discussion takeaways:**
    - Manually inspect selected frames to check whether selectors capture the actual crash.
    - Upgrade "interesting" frame selection beyond raw frame-to-frame pixel diffing.
    - Validate findings on a much larger, fresh dataset beyond the 30-question pilot.
- **Next: validate 16 vs. 32 on fresh clips**, then rerun the chosen settings on C’s endpoint and evaluate verified 10-second windows with D.

## What we built

The whole-video edge pipeline selects JPEG frames, sends them to vLLM using the shared request contract, and logs per-question responses for rescoring. Since Nov 13, we’ve used it to sweep frame budget and resolution and compare prompt and selector variants. The resolution sweep held the model, prompt, and 30 evaluation questions fixed. Within each frame budget, both resolutions used the same timestamps. All 180 requests produced usable Yes scores. [Sweep setup and results](2026-11-17-resolution-sweep.md)

## Experiments and results

1. **Frame count vs. resolution.** At 4, 8, and 16 motion-selected frames, AUC was **0.689 / 0.733 / 0.804** at the 448 px cap and **0.711 / 0.716 / 0.760** at source resolution. At similar request size, 16 reduced-resolution frames also had lower p95 round-trip latency than 8 source-resolution frames (**1.09 vs. 2.41 s**).
2. **Whole-clip uniform baseline.** Up to 16 uniformly sampled JPEGs across the clip scored **0.751** at the 448 px cap and **0.769** at source resolution. This arm ran on a replacement L40S, so use the original sweep for latency comparisons.
3. **Extended frame budget.** The 16/24/32-frame run at 448 px scored **0.773 / 0.809 / 0.836** AUC at **464 / 707 / 951 kB** mean request size. The model answered **19 / 19 / 18** of 30 questions correctly. Use this run’s own 16-frame baseline when comparing the three budgets.
4. **Kaggle-inspired hybrid sampling.** We tested four uniform frames plus four near the strongest motion peak. On the 28 questions with scores from both runs, hybrid scored **0.658 AUC** vs. **0.673** for eight motion-selected frames. Score coverage was **28/30 vs. 30/30**.

[Detailed metrics and uncertainty](2026-11-17-meeting-experiment-brief.md)

## Sweep comparison

ROC AUC measures how well the Yes scores rank positive questions above negative ones. **Correct** counts the model’s actual answers. **p95 time** is the 95th-percentile end-to-end request time, including the RunPod proxy.

| Sweep | Frames and resolution | ROC AUC | Correct | p95 time | Mean request |
|---|---|---:|---:|---:|---:|
| Motion | 4 · 448 px cap | 0.689 | — | 0.69 s | 109 kB |
| Motion | 8 · 448 px cap | 0.733 | — | 1.01 s | 222 kB |
| Motion | **16 · 448 px cap** | **0.804** | — | **1.09 s** | **464 kB** |
| Motion | 4 · source | 0.711 | — | 1.09 s | 215 kB |
| Motion | **8 · source** | **0.716** | — | **2.41 s** | **443 kB** |
| Motion | 16 · source | 0.760 | — | 4.06 s | 929 kB |
| Whole-clip uniform | Up to 16 · 448 px cap | 0.751 | 18/30 | 5.48 s | 454 kB |
| Whole-clip uniform | Up to 16 · source | 0.769 | 20/30 | 4.79 s | 893 kB |
| Extended motion | 16 · 448 px cap | 0.773 | 19/30 | 1.54 s | 464 kB |
| Extended motion | 24 · 448 px cap | 0.809 | 19/30 | 1.44 s | 707 kB |
| Extended motion | 32 · 448 px cap | 0.836 | 18/30 | 1.47 s | 951 kB |

Every row has usable scores for all 30 questions. The original motion sweep saved Yes scores without the emitted answers, so its correctness cells are blank. Compare p95 within each sweep because the runs used different host or proxy conditions. [Resolution and uniform results](2026-11-17-resolution-sweep.md) · [Extended sweep results](2026-11-17-meeting-experiment-brief.md)

## Meeting plots

![AUC vs. frame count by resolution](plots/2026-11-17/Sweep-01-AUC-vs-Frame-Count.png)

![Request size and p95 latency vs. frame count](plots/2026-11-17/Sweep-02-Request-Size-and-Latency-vs-Frame-Count.png)

![ROC curves for 4, 8, and 16 motion-selected frames by resolution](plots/2026-11-17/ROC-01-Motion-Frame-Budgets-by-Resolution.png)

![ROC curves for motion selection vs. whole-clip uniform sampling](plots/2026-11-17/ROC-02-Motion-vs-Whole-Clip-Sampling.png)

![ROC curves for 8 frames at reduced vs. source resolution](plots/2026-11-17/ROC-03-Eight-Frames-Reduced-vs-Source.png)

## Prompts we tried

Each prompt interleaves timestamped frames and their images, then asks the evaluation question. The variants change the text around that question.

- `v1` **(default).** Appends “Answer only Yes or No.”
- `v2-context`**.** Adds “These are frames from a fixed traffic CCTV camera, in time order.” before the frames and keeps the default answer instruction. The Nov 11 run showed no reliable accuracy gain.
- `v3-careful`**.** Adds “Look carefully at every frame for any collision or crash, even brief or partly visible.” before the default answer instruction. With CLIP-selected frames, `v1` alone was right on 20 questions and `v3-careful` alone was right on 5 (paired p < 0.01).
- **ViTED-inspired frame citation.** Asks for Yes or No on the first line, then up to two supplied frame numbers and a short description of what is visible. If the decisive moment is missing, the second line should read “Evidence insufficient.” On the same 16-frame inputs, it got **17/30** correct vs. **19/30** for `v1` and caught **4/15** Yes answers vs. **6/15**. Citation accuracy remains unevaluated.

Use `v1` for the next sweep. [Nov 11 prompt results](2026-11-11-threshold-and-prompts.md) · [Nov 17 citation comparison](2026-11-17-meeting-experiment-brief.md)

## What we learned

At roughly the same bandwidth, the pilot favored sending more frames at lower resolution. The estimated AUC gain for 16 reduced vs. 8 source frames was **+0.089**, with a clip-level 95% bootstrap interval of **−0.022 to +0.244**. These are preliminary results from 15 clips on A/B’s Qwen3-VL-30B-A3B test server.

For the meeting, lead with **AUC vs. frame count**, with a line per resolution. Follow with **AUC vs. request size** to show what the quality gain costs. Use ROC curves in discussion to compare recall at a shared false-positive rate. AUC measures how well the model ranks Yes above No across thresholds. The accuracy counts show how the emitted answers performed, and verified live windows are needed to estimate deployment false alarms.

## Next steps and asks

- **A/B** — Review 30 shortlisted TAD-benchmark clips for repeated incidents and question quality, then compare 16 vs. 32 motion-selected frames at 448 px on the same fresh questions. Report AUC, answer accuracy, score coverage, request size, and p95 latency.
- **C** — Share the endpoint and confirm the served model, effective image resolution, and whether the response exposes a Yes score. We’ll rerun the paired comparison on that endpoint.
- **D** — Share the incident-deduplicated evaluation manifest and verified collision and collision-free 10-second windows. We’ll use those to measure recall and false alarms for live monitoring.

[Experiment plan and runbook](../research/auc-sweep.md) · [Per-question score exports and provenance](data/README.md)
