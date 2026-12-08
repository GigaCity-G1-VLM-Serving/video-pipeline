# Resolution and frame-budget pilot

On this pilot, 16 motion-selected frames at the 448 px cap gave the highest
whole-video QA ROC AUC. Compared with eight source-resolution frames, it used
about the same request size and had lower tail latency.

| Frames | Uploaded resolution | Scored | ROC AUC | Mean JSON body | p95 round trip |
|---:|---|---:|---:|---:|---:|
| 4 | 448 px cap | 30/30 | 0.689 | 108.6 kB | 0.69 s |
| 8 | 448 px cap | 30/30 | 0.733 | 222.2 kB | 1.01 s |
| 16 | 448 px cap | 30/30 | 0.804 | 463.9 kB | 1.09 s |
| 4 | Source | 30/30 | 0.711 | 215.2 kB | 1.09 s |
| 8 | Source | 30/30 | 0.716 | 442.7 kB | 2.41 s |
| 16 | Source | 30/30 | 0.760 | 928.5 kB | 4.06 s |

All 180 evaluation requests scored on the same 30 TAR BCQ questions (15 Yes
and 15 No, paired across 15 Accident-Bench videos). Calibration smoke responses
were excluded. A/B ran Qwen3-VL-30B-A3B-Instruct-FP8 (revision
`d9748a51ae66354c4dad665aab2c71f26cf2c8cd`) on a single L40S through
vLLM 0.11.0, with the `v1` prompt, temperature zero, and client concurrency
two. Frames were ordered JPEGs at quality 85. Timestamps matched within each
frame budget across resolutions. p95 includes the RunPod proxy. The [plan and
runbook](../research/auc-sweep.md) record the server settings.

Treat the ranking as directional. The clips are few, the TAR QA labels are
exploratory, and some source images are already near the resize cap. These
results do not measure live false alarms. Sixteen reduced-resolution frames
are the candidate to validate on a larger incident-disjoint set.

## Reproduce the figure

Use the [per-question score export](data/2026-11-17-resolution-sweep.csv).
The plotting command expects a separate JSON label list:

```sh
mkdir -p results
python3 - <<'PY'
import csv, json
from pathlib import Path
with open("docs/results/data/2026-11-17-resolution-sweep.csv") as f:
    labels = {r["case_id"]: r["label"] for r in csv.DictReader(f)}
Path("results/auc-labels.json").write_text(json.dumps([
    {"case_id": case_id, "label": label} for case_id, label in labels.items()
]))
PY
uv run --locked --with matplotlib python -m gigacity_edge.analysis.auc_sweep plot \
  --labels results/auc-labels.json \
  --csv docs/results/data/2026-11-17-resolution-sweep.csv \
  --out results/auc-resolution-roc.png
```

## Next experiments

Complete the two whole-clip uniform sampling arms using the same questions and
server settings. Compare 16 reduced-resolution motion frames against the
reduced whole-clip sample first. Then compare a concise frame-citation prompt
with a fresh `v1` baseline on identical frames. Hold prompt and resolution
fixed for the subsequent uniform-plus-motion sampling comparison.

## Whole-clip uniform baseline

All 60 follow-up requests scored on the same 30 evaluation questions.
Uniform sampling across the whole clip, capped at 16 JPEG images, scored
**0.751 AUC at the 448 px cap** (454.2 kB mean JSON body) and **0.769 at source
resolution** (893.2 kB). The measured AUC for 16 motion-selected frames at
the 448 px cap remained higher (0.804). This follow-up used a replacement
L40S with the same model and serving settings. Its p95 was 5.48 s reduced
and 4.79 s source; those timings include a different host and proxy path.
[Per-question scores](data/2026-11-17-whole-clip-sampling.csv)
