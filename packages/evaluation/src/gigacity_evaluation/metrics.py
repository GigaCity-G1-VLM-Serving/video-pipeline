"""Join edge and central records per window and compute run metrics.

Owned by D. Inputs are saved artifacts only, so metrics can be recomputed without
rerunning inference:

- Edge rows: A/B's runner CSV per arm (``edge/arms/<run_id>--<arm>.csv``).
- Central records: C's results log lines (``inference_results.jsonl``).
- Labels (optional): ``[{case_id, label}]``, used here and nowhere upstream.
- Resource samples: ``edge/edge_metrics.csv`` (edge clock) and
  ``central_metrics.csv`` (central clock).

Clock rules: durations come from one machine's monotonic clock (edge round trip,
selection time, C's service time). Edge and central wall clocks are never
subtracted from each other. Resource samples are matched to an arm using the same
machine's clock only: edge samples by the edge job's arm times, GPU samples by the
receipt and completion times C logged.

A metric that cannot be computed is ``None`` with a reason in ``unavailable``,
never a made-up zero. Failed, rejected, and late windows stay in the counts.
"""

import csv
import json
import statistics
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from gigacity_edge.analysis.report import compute_roc_auc, load_labels
from gigacity_edge.analysis.score import percentile

TERMINAL = ("completed", "failed", "rejected", "late")


def _float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: Any) -> int | None:
    number = _float(value)
    return None if number is None else int(number)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def case_from_window(window_id: str, run_id: str) -> str | None:
    """``<run_id>:<case_id>:b<n>`` (A/B's runner) -> case_id."""
    prefix = run_id + ":"
    if not window_id.startswith(prefix) or ":b" not in window_id:
        return None
    return window_id[len(prefix) :].rsplit(":b", 1)[0]


def normalize_status(status: str) -> str:
    status = (status or "").strip().lower()
    if status in TERMINAL:
        return status
    return "transport_error" if status else "missing"


def join_windows(
    *,
    arms: list[dict],
    edge_dir: Path,
    central_records: list[dict],
    labels: dict[str, str] | None,
    deadline_ms: int | None,
) -> list[dict[str, Any]]:
    """One row per (arm, question): edge view, central view, label, outcome."""
    by_case: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in central_records:
        result = record.get("result", {})
        run_id = result.get("run_id", "")
        case = case_from_window(result.get("window_id", ""), run_id)
        if case is not None:
            by_case[(run_id, case)].append(record)

    rows = []
    for arm in arms:
        csv_path = edge_dir / arm["csv"] if arm.get("csv") else None
        for edge in read_csv(csv_path) if csv_path else []:
            run_id = arm["run_id"]
            case_id = edge["case_id"]
            central = by_case.get((run_id, case_id), [])
            results = [c["result"] for c in central]
            durations = [r.get("inference_duration_ms") for r in results]
            completions = [r.get("completion_tokens") for r in results]
            status = normalize_status(edge.get("status", ""))
            answer = (edge.get("answer") or "").strip().lower() or None
            prediction = (
                answer if status == "completed" and answer in ("yes", "no") else None
            )
            rtt = _float(edge.get("round_trip_ms"))
            label = labels.get(case_id) if labels else None
            met = None
            if deadline_ms is not None and status == "completed" and rtt is not None:
                met = rtt <= deadline_ms
            rows.append(
                {
                    "run_id": run_id,
                    "arm": arm["arm"],
                    "case_id": case_id,
                    "video_id": edge.get("video_id"),
                    "window_ids": [r.get("window_id") for r in results] or None,
                    "selector": edge.get("selector"),
                    "requested_frames": arm.get("budget"),
                    "frames_sent": _int(edge.get("frames")),
                    "image_size": edge.get("dimensions") or None,
                    "jpeg_bytes": _int(edge.get("jpeg_bytes")),
                    "request_bytes": _int(edge.get("json_bytes")),
                    "select_ms": _float(edge.get("select_ms")),
                    # Empty for CSVs from runners before #28.
                    "decode_ms": _float(edge.get("decode_ms")),
                    "encode_ms": _float(edge.get("encode_ms")),
                    "frame_cache_hit": edge.get("frame_cache_hit") == "1"
                    if edge.get("frame_cache_hit") in ("0", "1")
                    else None,
                    "round_trip_ms": rtt,
                    "central_service_ms": sum(durations)
                    if durations and all(d is not None for d in durations)
                    else None,
                    "end_to_end_ms": None,
                    "status": status,
                    "raw_status": edge.get("status"),
                    "central_statuses": [r.get("status") for r in results] or None,
                    "answer_text": edge.get("answer_text") or None,
                    "prediction": prediction,
                    "label": label,
                    "correct": (prediction == label) if prediction and label else None,
                    "yes_probability": _float(edge.get("yes_probability")),
                    "prompt_tokens": _int(edge.get("prompt_tokens")),
                    "completion_tokens": sum(completions)
                    if completions and all(c is not None for c in completions)
                    else None,
                    "model_id": results[0].get("model_id") if results else None,
                    "is_synthetic": results[0].get("is_synthetic") if results else None,
                    "deadline_ms": deadline_ms,
                    "deadline_met": met,
                    "stage2_escalated": edge.get("stage2_escalated") in ("1", "true"),
                }
            )
    return rows


def _pcts(values: Iterable[float | None], prefix: str, out: dict, why: dict) -> None:
    present = [v for v in values if v is not None]
    for q in (50, 95, 99):
        key = f"{prefix}_p{q}"
        out[key] = percentile(present, q) if present else None
        if not present:
            why[key] = f"no {prefix} measurements"


def _window_samples(rows: list[dict], start: int | None, end: int | None) -> list[dict]:
    if start is None or end is None:
        return []
    return [r for r in rows if start <= (_int(r.get("unix_ms")) or -1) <= end]


def _stat(samples: list[dict], key: str, fn) -> float | None:
    values = [_float(s.get(key)) for s in samples]
    values = [v for v in values if v is not None]
    return round(fn(values), 2) if values else None


def summarize_arm(
    rows: list[dict],
    *,
    arm: dict,
    edge_samples: list[dict],
    central_samples: list[dict],
    central_records: list[dict],
    has_labels: bool,
    endpoint_mode: str,
) -> dict[str, Any]:
    system: dict[str, Any] = {}
    quality: dict[str, Any] = {}
    why: dict[str, str] = {}
    attempted = len(rows)
    counts = defaultdict(int)
    for row in rows:
        counts[row["status"]] += 1
    completed = [r for r in rows if r["status"] == "completed"]
    system.update(
        attempted=attempted,
        completed=counts["completed"],
        failed=counts["failed"],
        rejected=counts["rejected"],
        late=counts["late"],
        transport_error=counts["transport_error"],
        completion_rate=round(len(completed) / attempted, 4) if attempted else None,
    )
    why["dropped"] = why["skipped"] = (
        "not applicable: the closed-loop runner sends every window"
    )
    wall = _float(arm.get("wall_s"))
    system["wall_s"] = wall
    met = [r for r in rows if r["deadline_met"]]
    if wall and wall > 0:
        system["throughput_rps"] = round(len(completed) / wall, 3)
        system["deadline_throughput_rps"] = (
            round(len(met) / wall, 3) if rows and rows[0]["deadline_ms"] else None
        )
    else:
        system["throughput_rps"] = system["deadline_throughput_rps"] = None
        why["throughput_rps"] = "no edge wall time for this arm"
    if not (rows and rows[0]["deadline_ms"]):
        why["deadline_throughput_rps"] = "no deadline configured"
    system["deadline_met"] = len(met) if rows and rows[0]["deadline_ms"] else None
    _pcts([r["round_trip_ms"] for r in completed], "round_trip_ms", system, why)
    _pcts(
        [r["central_service_ms"] for r in completed], "central_service_ms", system, why
    )
    if endpoint_mode == "direct_vllm":
        why["central_service_ms_p50"] = "direct_vllm mode bypasses C"
    _pcts([r["select_ms"] for r in rows], "select_ms", system, why)
    _pcts([r["decode_ms"] for r in rows], "decode_ms", system, why)
    _pcts([r["encode_ms"] for r in rows], "encode_ms", system, why)
    cached = [r for r in rows if r["frame_cache_hit"]]
    if cached:
        # Cached frames carry the times measured when they were first prepared.
        system["frame_cache_hits"] = len(cached)
    why["end_to_end_ms"] = (
        "whole-clip closed-loop requests have no capture-time origin; the edge "
        "round trip (round_trip_ms) is the latency measured end to end on one clock"
    )
    req = [r["request_bytes"] for r in rows if r["request_bytes"] is not None]
    system["request_bytes_mean"] = round(statistics.fmean(req)) if req else None
    system["request_bytes_total"] = sum(req) if req else None
    jpeg = [r["jpeg_bytes"] for r in rows if r["jpeg_bytes"] is not None]
    system["jpeg_bytes_mean"] = round(statistics.fmean(jpeg)) if jpeg else None
    frames = [r["frames_sent"] for r in rows if r["frames_sent"] is not None]
    system["frames_sent_mean"] = round(statistics.fmean(frames), 2) if frames else None
    for key in ("prompt_tokens", "completion_tokens"):
        values = [r[key] for r in completed if r[key] is not None]
        system[f"{key}_mean"] = round(statistics.fmean(values), 1) if values else None
        if not values:
            why[f"{key}_mean"] = "the serving endpoint did not report token counts"

    # Edge resources: edge clock, this arm's edge start and end.
    edge_window = _window_samples(
        edge_samples, arm.get("started_unix_ms"), arm.get("ended_unix_ms")
    )
    system["edge_cpu_pct_mean"] = _stat(edge_window, "cpu_pct", statistics.fmean)
    system["edge_cpu_pct_max"] = _stat(edge_window, "cpu_pct", max)
    system["edge_mem_used_mb_max"] = _stat(edge_window, "mem_used_mb", max)
    if not edge_window:
        why["edge_cpu_pct_mean"] = (
            "no edge resource samples in this arm's time window (arm shorter than "
            "the sampling interval, sampling disabled, or not Linux)"
        )
    # Central resources: central clock, between the first receipt and last completion
    # that C logged for this arm.
    received = [c["result"].get("received_at_unix_ms") for c in central_records]
    done = [c["result"].get("completed_at_unix_ms") for c in central_records]
    received = [v for v in received if v is not None]
    done = [v for v in done if v is not None]
    gpu = _window_samples(
        central_samples,
        min(received) if received else None,
        max(done) if done else None,
    )
    system["gpu_util_pct_mean"] = _stat(gpu, "gpu_util_pct", statistics.fmean)
    system["gpu_util_pct_max"] = _stat(gpu, "gpu_util_pct", max)
    system["gpu_mem_used_mb_max"] = _stat(gpu, "gpu_mem_used_mb", max)
    system["kv_cache_usage_pct_mean"] = _stat(
        gpu, "kv_cache_usage_pct", statistics.fmean
    )
    system["kv_cache_usage_pct_max"] = _stat(gpu, "kv_cache_usage_pct", max)
    system["requests_waiting_max"] = _stat(gpu, "requests_waiting", max)
    if not gpu:
        why["gpu_util_pct_mean"] = (
            "no central telemetry in this arm's window (mock backend, existing "
            "endpoint without the launcher, or no C records)"
        )

    if not has_labels:
        why["quality"] = "no labels_path configured"
        return {"system": system, "quality": quality, "unavailable": why}

    scored = [r for r in completed if r["prediction"] and r["label"]]
    tp = sum(r["prediction"] == "yes" and r["label"] == "yes" for r in scored)
    fp = sum(r["prediction"] == "yes" and r["label"] == "no" for r in scored)
    tn = sum(r["prediction"] == "no" and r["label"] == "no" for r in scored)
    fn = sum(r["prediction"] == "no" and r["label"] == "yes" for r in scored)

    def ratio(num: int, den: int, key: str) -> float | None:
        if den:
            return round(num / den, 4)
        why[key] = "denominator is zero"
        return None

    labelled = [r for r in rows if r["label"]]
    quality.update(
        labelled=len(labelled),
        scored=len(scored),
        unparsed_or_unanswered=len(labelled) - len(scored),
        confusion={"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        accuracy_completed=ratio(tp + tn, len(scored), "accuracy_completed"),
        accuracy_attempted=ratio(tp + tn, len(labelled), "accuracy_attempted"),
        precision=ratio(tp, tp + fp, "precision"),
        recall=ratio(tp, tp + fn, "recall"),
        false_positive_rate=ratio(fp, fp + tn, "false_positive_rate"),
        false_negative_rate=ratio(fn, fn + tp, "false_negative_rate"),
    )
    p, r = quality["precision"], quality["recall"]
    if p is None or r is None:
        quality["f1"] = None
        why["f1"] = "precision or recall is unavailable"
    else:
        quality["f1"] = round(2 * p * r / (p + r), 4) if p + r else 0.0
    if rows and rows[0]["deadline_ms"]:
        quality["correct_on_time_rate"] = ratio(
            sum(1 for r in labelled if r["correct"] and r["deadline_met"]),
            len(labelled),
            "correct_on_time_rate",
        )
    else:
        quality["correct_on_time_rate"] = None
        why["correct_on_time_rate"] = "no deadline configured"
    probs = [
        (r["yes_probability"], r["label"])
        for r in completed
        if r["yes_probability"] is not None and r["label"]
    ]
    quality["yes_probability_coverage"] = ratio(
        len(probs), len(labelled), "yes_probability_coverage"
    )
    quality["roc_auc"] = compute_roc_auc(probs) if probs else None
    if quality["roc_auc"] is None:
        why["roc_auc"] = (
            "no Yes probabilities" if not probs else "labels contain only one class"
        )
    return {"system": system, "quality": quality, "unavailable": why}


def load_label_map(path: Path | None) -> dict[str, str] | None:
    if path is None:
        return None
    labels, _videos = load_labels(path)
    return labels


def summarize_run(
    run_dir: Path,
    *,
    labels_path: Path | None,
    deadline_ms: int | None,
    endpoint_mode: str,
) -> dict[str, Any]:
    """Compute windows.jsonl and the per-arm summary from a run directory."""
    edge_dir = run_dir / "edge"
    job = json.loads((edge_dir / "job.json").read_text(encoding="utf-8"))
    arms = job.get("arms", [])
    budgets = json.loads((run_dir / "config.resolved.json").read_text())["arms"]
    budget_of = {
        a["name"]: (
            a["adaptive"]["escalated_budget"] if a.get("adaptive") else a["budget"]
        )
        for a in budgets
    }
    for arm in arms:
        arm["budget"] = budget_of.get(arm["arm"])
    records = read_jsonl(run_dir / "inference_results.jsonl")
    labels = load_label_map(labels_path)
    rows = join_windows(
        arms=arms,
        edge_dir=edge_dir,
        central_records=records,
        labels=labels,
        deadline_ms=deadline_ms,
    )
    with (run_dir / "windows.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    edge_samples = read_csv(edge_dir / "edge_metrics.csv")
    central_samples = read_csv(run_dir / "central_metrics.csv")
    arm_summaries = {}
    for arm in arms:
        arm_rows = [r for r in rows if r["run_id"] == arm["run_id"]]
        arm_records = [
            c for c in records if c.get("result", {}).get("run_id") == arm["run_id"]
        ]
        summary = summarize_arm(
            arm_rows,
            arm=arm,
            edge_samples=edge_samples,
            central_samples=central_samples,
            central_records=arm_records,
            has_labels=labels is not None,
            endpoint_mode=endpoint_mode,
        )
        summary["arm"] = {
            "name": arm["arm"],
            "run_id": arm["run_id"],
            "frame_budget": arm.get("budget"),
            "status": arm.get("status"),
        }
        arm_summaries[arm["arm"]] = summary
    return {
        "job_status": job.get("status"),
        "job_error": job.get("error"),
        "arms": arm_summaries,
        "windows": len(rows),
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return (
            f"{value:.3f}".rstrip("0").rstrip(".")
            if abs(value) < 1000
            else f"{value:.0f}"
        )
    return str(value)


def render_summary_md(summary: dict[str, Any], metadata: dict[str, Any]) -> str:
    spec = metadata.get("experiment", {})
    lines = [
        f"# {spec.get('name', 'experiment')} — run {metadata.get('run_id')}",
        "",
        f"- Status: **{metadata.get('status')}**"
        + (f" ({metadata.get('error')})" if metadata.get("error") else ""),
        (
            f"- Mode: {metadata.get('mode')}; workload: {metadata.get('workload_mode')}; "
            f"endpoint: {metadata.get('endpoint_mode')}"
        ),
        (
            f"- Model: {metadata.get('model_id') or 'n/a'}; synthetic results: "
            f"{metadata.get('is_synthetic')}"
        ),
        f"- Edge environment: {metadata.get('edge_environment')}",
        (
            f"- Git commit: {metadata.get('git', {}).get('commit')} "
            f"(dirty: {metadata.get('git', {}).get('dirty')})"
        ),
        "",
        "## System",
        "",
        "| Arm | Attempted | Completed | Failed | Throughput (req/s) | RTT p50 / p95 / p99 (ms) | C service p50 (ms) | Edge select / decode / encode p50 (ms) | Request kB | GPU util % | Deadline met |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, arm in summary["arms"].items():
        s = arm["system"]
        kb = s["request_bytes_mean"] / 1000 if s["request_bytes_mean"] else None
        lines.append(
            f"| {name} | {s['attempted']} | {s['completed']} | "
            f"{s['failed'] + s['rejected'] + s['late'] + s['transport_error']} | "
            f"{_fmt(s['throughput_rps'])} | {_fmt(s['round_trip_ms_p50'])} / "
            f"{_fmt(s['round_trip_ms_p95'])} / {_fmt(s['round_trip_ms_p99'])} | "
            f"{_fmt(s['central_service_ms_p50'])} | "
            f"{_fmt(s['select_ms_p50'])} / {_fmt(s['decode_ms_p50'])} / "
            f"{_fmt(s['encode_ms_p50'])} | {_fmt(kb)} | "
            f"{_fmt(s['gpu_util_pct_mean'])} | {_fmt(s['deadline_met'])} |"
        )
    any_quality = any(arm["quality"] for arm in summary["arms"].values())
    if any_quality:
        lines += [
            "",
            "## Quality",
            "",
            "| Arm | Scored | Accuracy (completed) | Accuracy (attempted) | Precision | Recall | F1 | FPR | ROC AUC | P(yes) coverage | Correct on time |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, arm in summary["arms"].items():
            q = arm["quality"]
            if not q:
                continue
            lines.append(
                f"| {name} | {q['scored']}/{q['labelled']} | "
                f"{_fmt(q['accuracy_completed'])} | {_fmt(q['accuracy_attempted'])} | "
                f"{_fmt(q['precision'])} | {_fmt(q['recall'])} | {_fmt(q['f1'])} | "
                f"{_fmt(q['false_positive_rate'])} | {_fmt(q['roc_auc'])} | "
                f"{_fmt(q['yes_probability_coverage'])} | "
                f"{_fmt(q['correct_on_time_rate'])} |"
            )
    lines += ["", "## Unavailable metrics", ""]
    for name, arm in summary["arms"].items():
        for key, reason in sorted(arm["unavailable"].items()):
            lines.append(f"- {name} · `{key}`: {reason}")
    lines += [
        "",
        "Latency is the edge-measured round trip (one clock). C service time is C's",
        "own monotonic time around the engine call, not GPU time. Accuracy over",
        "attempted windows counts failed and unparsed windows as wrong.",
        "",
    ]
    return "\n".join(lines)
