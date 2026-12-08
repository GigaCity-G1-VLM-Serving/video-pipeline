# Committed result summaries

Small CSV summaries of A/B test-server runs, so results survive without the raw
outputs. Raw per-request JSONL (`results/<run_id>/edge.jsonl`, `results.jsonl`,
`run.json`) stays local and out of Git, per project rules; it is not backed up
elsewhere. None of these files contain images, payloads, or credentials.

All rows come from the temporary A/B pilot lists (TAR train, AI-generated labels) and
A/B-operated vLLM servers, not C's service. See the matching write-ups in
[`docs/results/`](..) for setup and caveats.

| File | Source runs |
|---|---|
| `2026-11-10-pilot25-answers.csv` | 25-video pilot: Qwen2.5-VL-7B (`real-*`) and Qwen3-VL-8B (`q3-*`), uniform and motion, 4/8/16 frames |
| `2026-11-10-load-sweep.csv` | Qwen2.5-VL-7B, uniform, 8 frames, 1–16 concurrent requests (A40) |
| `2026-11-10-pilot25-bandwidth.csv` | Request bytes per video and budget versus the original and a 448×252 H.264 re-encode |
| `2026-11-11-pilot80-q30-answers.csv` | 80-video pilot: Qwen3-VL-30B-A3B FP8 (H100), uniform, motion, clip-generic, 4/8/16 frames |
| `2026-11-11-pilot80-capture.csv` | Selector event capture, no VLM: uniform, motion, clip, clip-generic |
| `event-oracle-diagnostics.csv` | Eight frames placed on the annotated event (uses labels; diagnostic only) |
| `2026-12-01-c-scheduling-l40s.csv` | C scheduling configs through `/v1/infer`: Qwen3-VL-30B-A3B FP8, L40S, 8 uniform frames, concurrency 1–16 (C measurement, not A/B) |

## Columns

**`*-answers.csv`** (from `python -m gigacity_edge.analysis.compare export`): one row per
request. `status` is the server status (`missing` if no result arrived); `answer` is the
parsed `yes`/`no`/`unparsed`, empty when not completed; `correct` is false for any
failure, so failures count as misses. `yes_probability` is empty for runs before
November 11, which did not request token logprobs. `round_trip_ms` is measured on the
edge clock and includes the RunPod proxy. `split` is `calibration` or `evaluation`.

**`*-capture.csv`**: `hit_1s` / `hit_strict` mean at least one selected frame fell
inside the annotated event interval with or without 1 s tolerance;
`frames_inside_1s` counts such frames. Frame times are omitted.

**`event-oracle-diagnostics.csv`**: one row per question; `correct` compares the parsed
answer with the label.

Reproduce a paired comparison from the raw outputs with
`python -m gigacity_edge.analysis.compare paired --labels L --budget 8 --a RUN_A --b RUN_B`,
and Yes-threshold fitting with `python -m gigacity_edge.analysis.threshold`.

## November 17 follow-up exports

- [Extended frame budgets](2026-11-17-extended-budgets.csv) — 90 requests, 16/24/32 motion-selected frames at the 448 px cap.
- [Paired selectors](2026-11-17-paired-selectors.csv) — 60 requests, motion vs. uniform-plus-motion, eight frames at the 448 px cap.
- [Prompt comparison](2026-11-17-prompt-comparison.csv) — 60 requests, default vs. frame citation, 16 frames at the 448 px cap.

These exports retain the runner columns and add the offline TAR label by case ID. They contain parsed answers, answer text, Yes scores, request sizes, and round-trip timings. Missing scores remain empty. Compute paired AUC on the intersection of usable scored cases. Count failed or unparsed answers as incorrect when reporting correctness over all 30 questions.

## December 1 TAD-benchmark exports

- [TAD dev screen](2026-12-01-tad-dev-screen.csv) — 660 requests (30 TAD accident clips, 60 paired questions, 11 selector/budget arms at the 448 px cap on `Qwen3-VL-30B-A3B-Instruct-FP8`).
- [TAD held-out evaluation](2026-12-01-tad-eval-confirm.csv) — 1,744 requests (218 untouched TAD accident clips, 436 paired questions, 4 arms: `uniform-16`, `motion-16`, `motion-v2-32`, `ecoframe-8-to-32`).
- [TAD crash vs. normal CCTV](2026-12-01-tad-crash-vs-normal.csv) — 808 requests (404 TAD clips: 277 accident, 127 normal CCTV, fixed monitoring prompt, `uniform-16` vs. `ecoframe-8-to-32`).

See [the December 1 final report](../2026-12-01-ab-meeting-report.md) for setup, plots, and clip-level bootstrap confidence intervals.
