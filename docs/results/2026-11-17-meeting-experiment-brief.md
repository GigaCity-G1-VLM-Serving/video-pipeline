# A/B experiment brief — November 17

Use **16 motion-selected frames at the 448 px cap** as the working baseline.
On 30 matched TAR questions across 15 clips, it reached **0.804 AUC** with
a 464 kB mean request and 1.09 s p95 round trip. Eight source-resolution
frames used 443 kB and reached 0.716 AUC with 2.41 s p95. At the same
reduced resolution, 4 and 8 frames scored 0.689 and 0.733 AUC.
[Resolution sweep and per-question data](2026-11-17-resolution-sweep.md)

**Whole-clip uniform sampling:** With up to 16 JPEGs, AUC was 0.751 at the
448 px cap and 0.769 at source resolution. This is a uniform sample across
the entire clip. Sixteen motion-selected frames at reduced resolution
scored higher in this pilot. The baseline ran on a replacement L40S, so
host and proxy effects limit cross-run latency comparisons.

**Frame-citation prompt:** On identical 16-frame reduced inputs and a shared
64-token output cap, the citation prompt answered 17/30 correctly versus
19/30 for `v1`. Yes recall was 4/15 versus 6/15, AUC was 0.791 versus 0.804,
and p95 round trip was 2.19 s versus 1.15 s. Both conditions produced usable
scores on all 30 questions. Keep `v1` for the next quality sweep. Citation
faithfulness needs a separate review of the referenced frames.

## What the pilot can resolve

A paired bootstrap with 5,000 draws resampled whole clips, keeping the two
questions together. The AUC gain from 16 vs. 8 reduced frames was +0.071
(95% interval −0.022 to +0.182). Versus 8 source frames it was +0.089
(−0.022 to +0.244). Both intervals include zero, so the ranking needs a
larger independent evaluation.

At the most permissive threshold that produced at most one incorrect Yes
on the 15 No questions, 16 reduced frames recovered 5/15 Yes answers,
compared with 4/15 for 8 reduced and 3/15 for 8 source frames. This is a
descriptive read of the evaluation ROC. Choose a threshold on calibration
data before evaluating a real deployment operating point.

## Queued comparisons

- **Does quality improve beyond 16 frames?** Run 16, 24, and 32
  motion-selected frames at the 448 px cap on one L40S with the same `v1`
  prompt and questions. Run the 32-frame smoke test first.
- **Does retaining broad context help at the same cost?** Compare eight
  motion-selected frames with four uniform and four near the strongest
  motion peak. Use the 448 px cap and `v1` for both conditions. Report AUC,
  answer accuracy, mean request size, and p95 round trip.

These are exploratory whole-video QA runs on the same small set. Validate
the chosen setting on an incident-disjoint set with verified live windows
before making claims about deployment or false alarms.

## Follow-up results

### Extended budget

- `motion-16-reduced`: AUC 0.773 on 30 matched questions, 30/30 usable scores, 19/30 correct, 463.9 kB mean request, 1.54 s p95.
- `motion-24-reduced`: AUC 0.809 on 30 matched questions, 30/30 usable scores, 19/30 correct, 706.5 kB mean request, 1.44 s p95.
- `motion-32-reduced`: AUC 0.836 on 30 matched questions, 30/30 usable scores, 18/30 correct, 951.0 kB mean request, 1.47 s p95.

### Paired selector

- `hybrid-8-reduced`: AUC 0.658 on 28 matched questions, 28/30 usable scores, 14/30 correct, 228.1 kB mean request, 1.03 s p95.
- `motion-8-reduced`: AUC 0.673 on 28 matched questions, 30/30 usable scores, 17/30 correct, 222.2 kB mean request, 1.46 s p95.

## Follow-up per-question data

- [Extended budget scores and answers](data/2026-11-17-extended-budgets.csv)
- [Paired selector scores and answers](data/2026-11-17-paired-selectors.csv)
- [Prompt comparison scores and answers](data/2026-11-17-prompt-comparison.csv)
