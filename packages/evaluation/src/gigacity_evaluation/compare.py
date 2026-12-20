"""Compare saved runs: one table per compatible group, plus optional charts.

Owned by D. Reads ``summary.json`` and ``metadata.json`` from run directories; it
never reruns inference. Runs are only compared within a group that shares the
dataset file, the labels file, the workload mode, and synthetic-or-real results;
other runs go in separate groups with a note, never silently mixed.

Charts need matplotlib (``uv sync --extra plot``); without it the tables and CSV
are still written and the report says which charts were skipped.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

# (label, section, key) for the comparison table.
METRICS = (
    ("accuracy (completed)", "quality", "accuracy_completed"),
    ("accuracy (attempted)", "quality", "accuracy_attempted"),
    ("recall", "quality", "recall"),
    ("FPR", "quality", "false_positive_rate"),
    ("ROC AUC", "quality", "roc_auc"),
    ("correct on time", "quality", "correct_on_time_rate"),
    ("completion rate", "system", "completion_rate"),
    ("throughput req/s", "system", "throughput_rps"),
    ("RTT p50 ms", "system", "round_trip_ms_p50"),
    ("RTT p95 ms", "system", "round_trip_ms_p95"),
    ("C service p50 ms", "system", "central_service_ms_p50"),
    ("edge encode p50 ms", "system", "encode_ms_p50"),
    ("request bytes", "system", "request_bytes_mean"),
    ("GPU util %", "system", "gpu_util_pct_mean"),
    ("KV cache % max", "system", "kv_cache_usage_pct_max"),
)
# (file, title, x parameter, y section, y key)
CHARTS = (
    (
        "accuracy_vs_frames.png",
        "Accuracy vs frame budget",
        "frame_budget",
        "quality",
        "accuracy_completed",
    ),
    (
        "latency_vs_frames.png",
        "RTT p95 vs frame budget",
        "frame_budget",
        "system",
        "round_trip_ms_p95",
    ),
    (
        "bytes_vs_frames.png",
        "Request size vs frame budget",
        "frame_budget",
        "system",
        "request_bytes_mean",
    ),
    (
        "throughput_vs_concurrency.png",
        "Throughput vs concurrency",
        "concurrency",
        "system",
        "throughput_rps",
    ),
    (
        "gpu_vs_concurrency.png",
        "GPU utilization vs concurrency",
        "concurrency",
        "system",
        "gpu_util_pct_mean",
    ),
)
NOT_APPLICABLE = {
    "deadline compliance vs camera load": "needs open-loop camera replay (not implemented)",
    "correct-on-time vs camera load": "needs open-loop camera replay (not implemented)",
}


def find_runs(paths: list[Path]) -> list[Path]:
    """Run directories under the given paths: they hold metadata.json and
    summary.json (A/B's report/ folder inside a run has only summary.json)."""

    def is_run(path: Path) -> bool:
        return (path / "summary.json").is_file() and (path / "metadata.json").is_file()

    found = []
    for path in paths:
        if is_run(path):
            found.append(path)
        else:
            found += [p.parent for p in path.rglob("metadata.json") if is_run(p.parent)]
    return sorted(set(found))


def load_rows(run_dirs: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for run_dir in run_dirs:
        summary = json.loads((run_dir / "summary.json").read_text())
        meta_path = run_dir / "metadata.json"
        meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        params = summary.get("parameters", {})
        for arm_name, arm in summary.get("arms", {}).items():
            row = {
                "run_dir": str(run_dir),
                "run_id": summary.get("run_id"),
                "experiment": summary.get("experiment"),
                "status": meta.get("status"),
                "arm": arm_name,
                "frame_budget": arm.get("arm", {}).get("frame_budget"),
                "group": json.dumps(summary.get("compatibility", {}), sort_keys=True),
                **{k: v for k, v in params.items() if k not in ("frame_budgets",)},
            }
            for _label, section, key in METRICS:
                row[key] = arm.get(section, {}).get(key)
            rows.append(row)
    return rows


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    if isinstance(value, list):
        return ",".join(map(str, value))
    return str(value)


PARAM_KEYS = (
    "model_profile",
    "endpoint_mode",
    "selectors",
    "frame_budget",
    "max_image_side",
    "jpeg_quality",
    "concurrency",
    "max_num_batched_tokens",
    "max_num_seqs",
    "gpu_memory_utilization",
    "kv_cache_dtype",
    "prefix_caching",
    "gpu_types",
)


def _order_key(row: dict) -> tuple:
    def num(value: Any) -> float:
        return float(value) if isinstance(value, int | float) else float("inf")

    return (
        str(row.get("model_profile")),
        ",".join(row.get("selectors") or []),
        num(row.get("frame_budget")),
        num(row.get("concurrency")),
        num(row.get("max_num_batched_tokens")),
        str(row.get("run_id")),
    )


def write_comparison(run_dirs: list[Path], out_dir: Path) -> Path:
    rows = load_rows(run_dirs)
    out_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (out_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {k: _fmt(v) if isinstance(v, list) else v for k, v in row.items()}
                )
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    lines = [
        "# Run comparison",
        "",
        f"{len(run_dirs)} runs, {len(rows)} arms, {len(groups)} compatible group(s).",
        "Only runs with the same dataset, labels, workload mode, and synthetic flag",
        "share a table.",
        "",
    ]
    for number, (group, members) in enumerate(groups.items(), start=1):
        members.sort(key=_order_key)
        varying = [k for k in PARAM_KEYS if len({_fmt(m.get(k)) for m in members}) > 1]
        fixed = [k for k in PARAM_KEYS if k not in varying]
        lines += [f"## Group {number}", "", f"Compatibility: `{group}`", ""]
        lines.append(
            "Same in every run: "
            + "; ".join(f"{k}={_fmt(members[0].get(k))}" for k in fixed)
        )
        lines.append("")
        header = ["run", "arm", "status", *varying, *[m[0] for m in METRICS]]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        for m in members:
            cells = [
                m["run_id"] or "",
                m["arm"],
                m.get("status") or "",
                *[_fmt(m.get(k)) for k in varying],
                *[_fmt(m.get(key)) for _l, _s, key in METRICS],
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    charts, skipped = _charts(rows, groups, out_dir)
    if charts:
        lines += ["## Charts", ""] + [f"![{c.stem}]({c.name})" for c in charts] + [""]
    if skipped:
        lines += ["## Charts not drawn", ""] + [f"- {s}" for s in skipped] + [""]
    for chart, reason in NOT_APPLICABLE.items():
        lines.append(f"- {chart}: {reason}")
    report = out_dir / "comparison.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def _charts(rows, groups, out_dir: Path) -> tuple[list[Path], list[str]]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return [], ["matplotlib is not installed (uv sync --extra plot)"]
    drawn, skipped = [], []
    for filename, title, x_key, _section, y_key in CHARTS:
        series: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for number, members in enumerate(groups.values(), start=1):
            # One line per combination of the other parameters that vary.
            others = [
                k
                for k in PARAM_KEYS
                if k != x_key and len({_fmt(m.get(k)) for m in members}) > 1
            ]
            for m in members:
                x, y = m.get(x_key), m.get(y_key)
                if isinstance(x, int | float) and isinstance(y, int | float):
                    parts = [f"g{number}", ",".join(m.get("selectors") or [])]
                    parts += [f"{k}={_fmt(m.get(k))}" for k in others]
                    series[" ".join(parts)].append((x, y))
        if not series:
            skipped.append(f"{title}: {y_key} is unavailable in these runs")
            continue
        if not any(len({p[0] for p in pts}) > 1 for pts in series.values()):
            skipped.append(f"{title}: needs at least two {x_key} values")
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        for label, points in sorted(series.items()):
            points.sort()
            ax.plot(
                [p[0] for p in points], [p[1] for p in points], marker="o", label=label
            )
        ax.set_xlabel(x_key)
        ax.set_ylabel(y_key)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = out_dir / filename
        fig.savefig(path, dpi=120)
        plt.close(fig)
        drawn.append(path)
    return drawn, skipped
