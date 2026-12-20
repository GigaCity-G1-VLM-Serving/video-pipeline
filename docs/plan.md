# Plan and milestones

The canonical plan. Updated December 20, 2026. Per the December 1 team meeting there
is no final presentation; Track 1 submits one combined 5–6 page final report around
December 18–19. Packaging and merging into `main` came before new experiments; both
are done (#27). Decisions referenced here are in [decisions](decisions.md).

Ownership: A (selection) and B (edge and transport) are the edge pair; C (serving
and budgets) and D (workload and evaluation) are the central pair.

## Milestone 1: whole-video baseline (week of November 10)

Goal: one video produces a logged, scored yes/no answer; then uniform versus motion
selection at 4, 8, and 16 frames on a pilot set.

| Step | Owner | Status |
|---|---|---|
| Agree on draft contracts and defaults with C/D | A/B, C/D | proposed; see [decisions](decisions.md) |
| Draft inference contracts in `packages/contracts` | A/B | done (draft) |
| Temporary pilot list from TAR train yes/no questions, split by source video | A/B, hand to D | done: 25 Accident-Bench videos, 50 questions; hand to D |
| Uniform and motion selectors over the whole video | A | done |
| Edge pipeline: decode, resize, JPEG, bytes, request, JSONL records | B | done |
| Mock C server returning synthetic results | A/B | done |
| A/B test server: vLLM + Qwen2.5-VL-7B on RunPod, labeled as A/B test runs | A/B | done (November 10 runs; pod deleted after use) |
| C's serving endpoint | C | done: `POST /v1/infer` with a vLLM backend (#1–#3); Yes probability, token counts, and full model ID (#23); bearer token (#26) |
| Whole-video comparison scored on accuracy and Yes recall | A/B, then D | first A/B test-server results in [results](results/2026-11-10-whole-video-pilot.md); D to rescore |

## Milestone 2: bandwidth and load (November 10–16)

| Step | Owner | Status |
|---|---|---|
| Request size at 4, 8, 16 frames versus compressed full video; what fits under 5 Mbit/s | B | done (first pass) |
| Fixed budgets at 1, 2, 4, 8, 16 concurrent requests: throughput, tail latency | B with C | done: A/B test-server sweep, C's [serving load](results/2026-11-17-c-serving-load-qwen3-30b-l40s.md) and [scheduling](results/2026-12-01-c-scheduling-l40s.md) results on one L40S |

## Milestone 3: live monitoring (November 17–23)

| Step | Owner | Status |
|---|---|---|
| Continuous replay of 10-second windows, several cameras, uplink rate limiting | B | not started; future work (the orchestrator rejects open-loop and window settings until it exists) |
| Per-window selection; event capture on D's verified windows | A | not started; future work. Whole-clip event capture is measured instead ([Dec 1 report](results/2026-12-01-ab-meeting-report.md)) |
| Verified collision and non-collision windows | D | not started; future work |

## Milestone 4: adaptive budgets (November 17–23)

| Step | Owner | Status |
|---|---|---|
| Budget loop with a simulated schedule, then C's load-aware budgets | A/B with C | not started; future work. The two-stage `ecoframe-8-to-32` arm escalates on the model's own confidence, not on load ([selectors](selectors.md)) |
| Load-aware budget controller | C | not started; future work |

## Robustness, packaging, and final report (December 1 – December 19)

| Step | Owner | Status |
|---|---|---|
| TAD benchmark: 404 clips (218 held-out accident clips with 436 paired questions, and 404 crash-versus-normal CCTV clips for real quiet-road false alarms), 5 selector hypotheses, YAML runner, reporter | A/B | done; [December 1 report](results/2026-12-01-ab-meeting-report.md) |
| CI on every pull request, PR template, generated-file attributes | A/B | done (#18) |
| One prompt module and the `ServingClient` adapter; the runner sends every call through it | A/B | done (#19, #25) |
| Selector registry (`FrameSelector`) and [docs/selectors.md](selectors.md) | A/B | done (#21, #22) |
| Model profiles (`configs/models/`), RunPod REST v2 templates and pods (`runpod_ctl.py`) | A/B | done (#20) |
| Yes probability, tokens, and model ID from C; C's sweep reads the model profiles | C | done (#23) |
| Experiment orchestrator: one YAML file deploys, runs, collects, scores, and tears down (`python -m gigacity_evaluation`) | C/D | done (#24) |
| Bearer token on `/v1/infer`, created per session by the orchestrator | A/B, C | done (#25, #26) |
| Merge into `main` | all | done (#27, December 20) |
| End-to-end checks | all | done on #27, December 18: the local mock; a real model through C on RunPod with the edge here (Qwen2.5-VL-7B, 4/4 requests); and two RunPod pods (Qwen3-VL-30B-A3B FP8 at 32 frames on an L40S, `cpu5c` edge, 4/4 requests, both pods deleted automatically) |
| Encode time and `EdgeRecord` output from the runner; a test that both vLLM command builders agree | A/B | done in #29 (issue #28) |
| `FrameBudget` without a fixed ceiling (any count of at least 1) | A/B, C/D | deferred; 32 is allowed (#23, #17) |
| README, plan, decisions, architecture, demo script ([DEMO.md](DEMO.md)) | A/B | done (#14) |
| Final report | all | December 18–19: semester work, results, and future work (live 10 s replay, uplink emulation, adaptive budgets, verified windows) |

## Blocked or waiting

- Selector gains are within noise on the sample sizes so far; see
  [selectors](selectors.md) for comparable results per split.
- A Yes threshold and two prompt variants did not improve held-out accuracy; see
  [results](results/2026-11-11-threshold-and-prompts.md). Remaining errors are mostly
  the model failing to tell, plus questions about events outside the annotation.
- Mentor confirmation of vLLM (decision 7). Both teams use it in every run so far.
- HTV videos need a Kaggle API key; the pilot starts with Accident-Bench only.
- D's official manifest and verified windows.

Resolved since the last update: the benchmark model is Qwen3-VL-30B-A3B FP8
(decision 3a), and C's serving endpoint is in the repo.
