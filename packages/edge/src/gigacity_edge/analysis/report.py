"""Clean evaluation reporter and plotter for paired VLM sweep CSVs.

Summarizes each arm with three core metrics:
1. Accuracy (%)
2. ROC AUC with 95% clip-level paired bootstrap confidence interval
3. Cost: mean request size (kB), p95 latency (s), and mean frame count

Usage:
  python -m gigacity_edge.analysis.report \\
      --labels labels.json --csv sweep.csv --out-dir results/report
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gigacity_edge.standins.vllm_shim import parse_answer

DEFAULT_BOOTSTRAP_DRAWS = 2000
DEFAULT_SEED = 0
RESOLUTION_SUFFIXES = ("reduced", "source")
TRUTHY = {"1", "true", "yes", "y"}
FALSY = {"0", "false", "no", "n"}


@dataclass(frozen=True)
class EvalRow:
    """Normalized CSV row joined with ground-truth label."""

    case_id: str
    video_id: str
    arm: str
    selector: str
    budget: int | None
    resolution: str | None
    frames: float | None
    json_bytes: int | None
    round_trip_ms: float | None
    status: str
    completed: bool
    yes_probability: float | None
    answer: str | None
    label: str
    stage2_escalated: bool | None


def parse_arm(arm: str) -> tuple[str, int | None, str | None]:
    """Infer `(selector, budget, resolution)` from an arm identifier."""
    parts = [p for p in arm.strip().split("-") if p]
    if not parts:
        return arm, None, None

    resolution: str | None = None
    if len(parts) > 1 and parts[-1].lower() in RESOLUTION_SUFFIXES:
        resolution = parts.pop().lower()

    budgets: list[int] = []
    while len(parts) > 1 and parts[-1].isdigit():
        budgets.append(int(parts.pop()))
    budget = budgets[0] if budgets else None
    selector = "-".join(parts) if parts else arm
    return selector, budget, resolution


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    parsed = float(text)
    if not math.isfinite(parsed):
        return None
    return parsed


def _parse_int(value: str | None) -> int | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    return int(float(text))


def _parse_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    text = value.strip().lower()
    if not text:
        return None
    if text in TRUTHY:
        return True
    if text in FALSY:
        return False
    raise ValueError(f"Unrecognized boolean value for stage2_escalated: {value!r}")


def _percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile matching score.py and auc_sweep.py."""
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(q / 100.0 * len(ordered)) - 1)
    return float(ordered[index])


def load_labels(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Load `[{case_id, label}]` or `[{case_id, video_id, label}]` JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError(f"Labels file must contain a JSON list: {path}")

    labels: dict[str, str] = {}
    videos: dict[str, str] = {}
    for item in raw:
        case_id = str(item["case_id"]).strip()
        label = str(item["label"]).strip().lower()
        if label not in ("yes", "no"):
            raise ValueError(f"Invalid label {item['label']!r} for case_id {case_id!r}")
        if case_id in labels:
            raise ValueError(f"Duplicate label for case_id: {case_id}")
        labels[case_id] = label
        if item.get("video_id"):
            videos[case_id] = str(item["video_id"]).strip()
    return labels, videos


def load_rows(
    csv_paths: list[Path],
    labels: dict[str, str],
    label_videos: dict[str, str] | None = None,
) -> list[EvalRow]:
    """Load and validate one or more sweep CSVs against ground-truth labels."""
    label_videos = label_videos or {}
    rows: list[EvalRow] = []
    seen: set[tuple[str, str]] = set()

    for path in csv_paths:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fieldnames = set(reader.fieldnames or ())
            has_answer_cols = "answer" in fieldnames or "answer_text" in fieldnames
            for raw in reader:
                case_id = (raw.get("case_id") or "").strip()
                arm = (raw.get("arm") or "").strip()
                if not case_id or not arm:
                    raise ValueError(f"CSV row missing case_id or arm in {path}")
                if case_id not in labels:
                    raise ValueError(f"Missing label for case_id: {case_id}")
                key = (arm, case_id)
                if key in seen:
                    raise ValueError(f"Duplicate case in {arm}: {case_id}")
                seen.add(key)

                video_id = (
                    raw.get("video_id") or label_videos.get(case_id) or ""
                ).strip()
                if not video_id:
                    video_id = case_id

                parsed_selector, parsed_budget, resolution = parse_arm(arm)
                selector = (raw.get("selector") or "").strip() or parsed_selector
                budget = _parse_int(raw.get("budget"))
                if budget is None:
                    budget = parsed_budget

                status = (raw.get("status") or "").strip()
                completed = status.lower() == "completed"
                yes_prob = (
                    _parse_float(raw.get("yes_probability")) if completed else None
                )

                answer: str | None = None
                if completed:
                    raw_answer = (raw.get("answer") or "").strip().lower()
                    if raw_answer:
                        answer = raw_answer
                    elif (raw.get("answer_text") or "").strip():
                        answer = parse_answer(raw.get("answer_text"))
                    elif not has_answer_cols and yes_prob is not None:
                        answer = "yes" if yes_prob >= 0.5 else "no"

                rows.append(
                    EvalRow(
                        case_id=case_id,
                        video_id=video_id,
                        arm=arm,
                        selector=selector,
                        budget=budget,
                        resolution=resolution,
                        frames=_parse_float(raw.get("frames")),
                        json_bytes=_parse_int(raw.get("json_bytes")),
                        round_trip_ms=_parse_float(raw.get("round_trip_ms")),
                        status=status,
                        completed=completed,
                        yes_probability=yes_prob,
                        answer=answer,
                        label=labels[case_id],
                        stage2_escalated=_parse_bool(raw.get("stage2_escalated")),
                    )
                )

    if not rows:
        raise ValueError("No result rows found in CSV.")
    return rows


def compute_roc_auc(scored: list[tuple[float, str]]) -> float | None:
    """Compute trapezoidal ROC AUC with exact tie handling.

    Returns ``None`` if either positive (``yes``) or negative (``no``) cases
    are absent.
    """
    positives = sum(label == "yes" for _, label in scored)
    negatives = len(scored) - positives
    if not positives or not negatives:
        return None

    groups: dict[float, list[str]] = defaultdict(list)
    for score, label in scored:
        groups[score].append(label)

    fpr_prev = 0.0
    tpr_prev = 0.0
    pos = 0
    neg = 0
    auc = 0.0
    for score in sorted(groups, reverse=True):
        bucket = groups[score]
        pos += bucket.count("yes")
        neg += bucket.count("no")
        fpr_cur = neg / negatives
        tpr_cur = pos / positives
        auc += (fpr_cur - fpr_prev) * (tpr_prev + tpr_cur) / 2.0
        fpr_prev = fpr_cur
        tpr_prev = tpr_cur
    return float(auc)


def _cluster_roc_auc(
    sampled_clusters: list[list[tuple[float, int]]],
) -> float | None:
    """Fast ROC AUC over resampled `(score, is_yes)` clusters."""
    positives = 0
    negatives = 0
    groups: dict[float, list[int]] = defaultdict(lambda: [0, 0])
    for cluster in sampled_clusters:
        for score, is_yes in cluster:
            counts = groups[score]
            if is_yes:
                counts[0] += 1
                positives += 1
            else:
                counts[1] += 1
                negatives += 1
    if not positives or not negatives:
        return None

    fpr_prev = 0.0
    tpr_prev = 0.0
    pos = 0
    neg = 0
    auc = 0.0
    for score in sorted(groups, reverse=True):
        p_cnt, n_cnt = groups[score]
        pos += p_cnt
        neg += n_cnt
        fpr_cur = neg / negatives
        tpr_cur = pos / positives
        auc += (fpr_cur - fpr_prev) * (tpr_prev + tpr_cur) / 2.0
        fpr_prev = fpr_cur
        tpr_prev = tpr_cur
    return float(auc)


def clip_bootstrap_auc_ci(
    rows: list[EvalRow],
    *,
    n_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_SEED,
) -> tuple[float | None, float | None]:
    """Clip-level paired bootstrap 95% CI resampling `video_id` clusters."""
    clusters_by_video: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for row in rows:
        if row.yes_probability is None:
            continue
        clusters_by_video[row.video_id].append(
            (row.yes_probability, 1 if row.label == "yes" else 0)
        )

    if len(clusters_by_video) < 2 or n_draws < 1:
        return None, None

    ordered_videos = sorted(clusters_by_video)
    cluster_list = [clusters_by_video[vid] for vid in ordered_videos]
    n_clusters = len(cluster_list)

    rng = random.Random(seed)
    boot_aucs: list[float] = []
    for _ in range(n_draws):
        indices = rng.choices(range(n_clusters), k=n_clusters)
        sampled = [cluster_list[idx] for idx in indices]
        auc = _cluster_roc_auc(sampled)
        if auc is not None:
            boot_aucs.append(auc)

    if not boot_aucs:
        return None, None
    low, high = np.percentile(boot_aucs, [2.5, 97.5])
    return float(low), float(high)


def summarize_arms(
    rows: list[EvalRow],
    labels: dict[str, str],
    *,
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Compute per-arm metrics, matched ROC AUC, and clip-level bootstrap CIs."""
    by_arm: dict[str, list[EvalRow]] = defaultdict(list)
    for row in rows:
        by_arm[row.arm].append(row)

    scored_by_arm: dict[str, dict[str, EvalRow]] = {
        arm: {
            r.case_id: r
            for r in arm_rows
            if r.completed and r.yes_probability is not None
        }
        for arm, arm_rows in by_arm.items()
    }

    common_scored_ids: set[str] = (
        set.intersection(*(set(scored) for scored in scored_by_arm.values()))
        if scored_by_arm
        else set()
    )
    common_classes = {labels[cid] for cid in common_scored_ids}
    common_valid = len(common_scored_ids) > 0 and common_classes == {"yes", "no"}

    arm_summaries: list[dict] = []
    for arm, arm_rows in by_arm.items():
        completed_rows = [r for r in arm_rows if r.completed]
        scored_map = scored_by_arm[arm]
        yes_rows = [r for r in completed_rows if r.label == "yes"]
        no_rows = [r for r in completed_rows if r.label == "no"]

        accuracy = (
            sum(r.answer == r.label for r in completed_rows) / len(completed_rows)
            if completed_rows
            else None
        )
        yes_recall = (
            sum(r.answer == "yes" for r in yes_rows) / len(yes_rows)
            if yes_rows
            else None
        )
        no_accuracy = (
            sum(r.answer == "no" for r in no_rows) / len(no_rows) if no_rows else None
        )
        fpr = 1.0 - no_accuracy if no_accuracy is not None else None

        frames_vals = [r.frames for r in completed_rows if r.frames is not None]
        mean_frames = statistics.fmean(frames_vals) if frames_vals else None

        kb_vals = [
            r.json_bytes / 1000.0 for r in completed_rows if r.json_bytes is not None
        ]
        mean_kb = statistics.fmean(kb_vals) if kb_vals else None

        lat_vals = [
            r.round_trip_ms / 1000.0
            for r in completed_rows
            if r.round_trip_ms is not None
        ]
        p95_s = _percentile(lat_vals, 95.0)

        standalone_rows = list(scored_map.values())
        standalone_auc = compute_roc_auc(
            [
                (r.yes_probability, r.label)
                for r in standalone_rows
                if r.yes_probability is not None
            ]
        )

        partial_coverage = (
            len(scored_map) < len(labels) or set(scored_map) != common_scored_ids
        )

        if common_valid:
            matched_rows = [scored_map[cid] for cid in sorted(common_scored_ids)]
            roc_auc = compute_roc_auc(
                [
                    (r.yes_probability, r.label)
                    for r in matched_rows
                    if r.yes_probability is not None
                ]
            )
            ci_low, ci_high = clip_bootstrap_auc_ci(
                matched_rows, n_draws=bootstrap_draws, seed=seed
            )
            auc_scope = "matched"
        else:
            roc_auc = standalone_auc
            ci_low, ci_high = clip_bootstrap_auc_ci(
                standalone_rows, n_draws=bootstrap_draws, seed=seed
            )
            auc_scope = "standalone"

        escalated_vals = [
            r.stage2_escalated for r in completed_rows if r.stage2_escalated is not None
        ]

        first = arm_rows[0]
        entry: dict = {
            "arm": arm,
            "selector": first.selector,
            "budget": first.budget,
            "resolution": first.resolution,
            "mean_frames": mean_frames,
            "attempted": len(arm_rows),
            "completed": len(completed_rows),
            "scored": len(scored_map),
            "matched_scored": len(common_scored_ids) if common_valid else 0,
            "failed": len(arm_rows) - len(completed_rows),
            "accuracy": accuracy,
            "yes_recall": yes_recall,
            "no_accuracy": no_accuracy,
            "fpr": fpr,
            "roc_auc": roc_auc,
            "auc_ci_low": ci_low,
            "auc_ci_high": ci_high,
            "standalone_roc_auc": standalone_auc,
            "auc_scope": auc_scope,
            "partial_coverage": partial_coverage,
            "mean_kb": mean_kb,
            "p95_s": p95_s,
        }
        if escalated_vals:
            entry["escalation_rate"] = sum(escalated_vals) / len(escalated_vals)
        arm_summaries.append(entry)

    arm_summaries.sort(
        key=lambda item: (
            item["selector"],
            item["resolution"] or "",
            item["mean_frames"] if item["mean_frames"] is not None else float("inf"),
            item["arm"],
        )
    )

    auc_candidates = [a for a in arm_summaries if a["roc_auc"] is not None]
    best_auc_arm = (
        max(
            auc_candidates,
            key=lambda a: (
                a["roc_auc"],
                -(a["mean_kb"] if a["mean_kb"] is not None else float("inf")),
            ),
        )["arm"]
        if auc_candidates
        else None
    )

    acc_candidates = [a for a in arm_summaries if a["accuracy"] is not None]
    best_acc_arm = (
        max(
            acc_candidates,
            key=lambda a: (
                a["accuracy"],
                -(a["mean_kb"] if a["mean_kb"] is not None else float("inf")),
            ),
        )["arm"]
        if acc_candidates
        else None
    )

    all_clips = {r.video_id for r in rows}
    common_clips = (
        {next(iter(scored_by_arm.values()))[cid].video_id for cid in common_scored_ids}
        if common_valid
        else set()
    )

    return {
        "metadata": {
            "label_count": len(labels),
            "clip_count": len(all_clips),
            "common_scored_cases": len(common_scored_ids),
            "common_scored_clips": len(common_clips),
            "common_intersection_valid": common_valid,
            "bootstrap_draws": bootstrap_draws,
            "seed": seed,
            "best_arm_by_auc": best_auc_arm,
            "best_arm_by_accuracy": best_acc_arm,
            "arms_count": len(arm_summaries),
        },
        "arms": arm_summaries,
    }


def _fmt_frames(val: float | None) -> str:
    if val is None:
        return "-"
    return str(int(val)) if float(val).is_integer() else f"{val:.1f}"


def _fmt_pct(val: float | None) -> str:
    return f"{val:.1%}" if val is not None else "-"


def _fmt_auc_ci(arm: dict) -> str:
    auc = arm["roc_auc"]
    if auc is None:
        return "-"
    low = arm["auc_ci_low"]
    high = arm["auc_ci_high"]
    flag = "*" if arm["partial_coverage"] else ""
    if low is not None and high is not None:
        return f"{auc:.3f} ({low:.3f}-{high:.3f}){flag}"
    return f"{auc:.3f}{flag}"


def render_markdown(summary: dict, title: str = "Evaluation Report") -> str:
    """Render a concise ASD-STE100 markdown summary."""
    meta = summary["metadata"]
    arms = summary["arms"]
    lines: list[str] = [f"# {title}", ""]

    best_name = meta.get("best_arm_by_auc") or meta.get("best_arm_by_accuracy")
    best_arm = next((a for a in arms if a["arm"] == best_name), None)
    if best_arm is not None:
        parts = [f"**Takeaway:** `{best_arm['arm']}` achieved the highest"]
        if best_arm["roc_auc"] is not None:
            ci = (
                f" (95% CI {best_arm['auc_ci_low']:.3f}-{best_arm['auc_ci_high']:.3f})"
                if best_arm["auc_ci_low"] is not None
                else ""
            )
            parts.append(f"ROC AUC at {best_arm['roc_auc']:.3f}{ci}")
        elif best_arm["accuracy"] is not None:
            parts.append(f"accuracy at {best_arm['accuracy']:.1%}")
        if best_arm["accuracy"] is not None and best_arm["roc_auc"] is not None:
            parts.append(f"with {best_arm['accuracy']:.1%} accuracy")
        cost_bits = []
        if best_arm["mean_frames"] is not None:
            cost_bits.append(f"{_fmt_frames(best_arm['mean_frames'])} mean frames")
        if best_arm["mean_kb"] is not None:
            cost_bits.append(f"{best_arm['mean_kb']:.1f} kB mean size")
        if best_arm["p95_s"] is not None:
            cost_bits.append(f"{best_arm['p95_s']:.2f} s p95 latency")
        cost_text = f" using {', '.join(cost_bits)}" if cost_bits else ""
        lines.append(" ".join(parts) + cost_text + ".")
    else:
        lines.append("**Takeaway:** No completed arms produced scorable results.")
    lines.append("")

    lines.append(
        "| Arm | Frames | Accuracy | Yes Recall | ROC AUC (95% CI) | Mean kB | p95 Time |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for arm in arms:
        kb = f"{arm['mean_kb']:.1f}" if arm["mean_kb"] is not None else "-"
        p95 = f"{arm['p95_s']:.2f} s" if arm["p95_s"] is not None else "-"
        lines.append(
            f"| {arm['arm']} | {_fmt_frames(arm['mean_frames'])} "
            f"| {_fmt_pct(arm['accuracy'])} | {_fmt_pct(arm['yes_recall'])} "
            f"| {_fmt_auc_ci(arm)} | {kb} | {p95} |"
        )
    lines.append("")

    lines.append("## Notes")
    lines.append("")
    if meta["common_intersection_valid"]:
        lines.append(
            f"- Matched ROC AUC uses {meta['common_scored_cases']} shared questions "
            f"across {meta['common_scored_clips']} clips "
            f"({meta['bootstrap_draws']} clip-level bootstrap draws, seed {meta['seed']})."
        )
    else:
        lines.append(
            "- No shared Yes/No intersection across all arms; "
            "ROC AUC values use each arm's standalone scored rows."
        )

    issue_notes: list[str] = []
    for arm in arms:
        reasons: list[str] = []
        if arm["failed"] > 0:
            reasons.append(f"{arm['failed']} failed")
        unscored = arm["completed"] - arm["scored"]
        if unscored > 0:
            reasons.append(f"{unscored} missing probability")
        missing = meta["label_count"] - arm["attempted"]
        if missing > 0:
            reasons.append(f"{missing} missing from CSV")
        if arm["partial_coverage"]:
            if arm["auc_scope"] == "matched" and arm["standalone_roc_auc"] is not None:
                reasons.append(
                    f"partial coverage* ({arm['scored']}/{meta['label_count']} scored; "
                    f"standalone AUC {arm['standalone_roc_auc']:.3f})"
                )
            else:
                reasons.append(
                    f"partial coverage* ({arm['scored']}/{meta['label_count']} scored)"
                )
        if reasons:
            issue_notes.append(f"  - `{arm['arm']}`: {', '.join(reasons)}.")

    if issue_notes:
        lines.append("- Missing, failed, or partial-coverage requests:")
        lines.extend(issue_notes)
    else:
        lines.append(
            f"- All {meta['label_count']} labeled questions completed and scored for every arm."
        )

    esc_arms = [a for a in arms if "escalation_rate" in a]
    if esc_arms:
        esc_text = ", ".join(
            f"`{a['arm']}` {a['escalation_rate']:.1%}" for a in esc_arms
        )
        lines.append(f"- Stage-2 escalation rate: {esc_text}.")

    return "\n".join(lines) + "\n"


def pareto_frontier(
    points: list[tuple[float, float, str]],
) -> list[tuple[float, float, str]]:
    """Return non-dominated points maximizing quality `y` and minimizing cost `x`."""
    ordered = sorted(points, key=lambda pt: (pt[0], -pt[1], pt[2]))
    frontier: list[tuple[float, float, str]] = []
    best_y = float("-inf")
    for x, y, label in ordered:
        if y > best_y:
            frontier.append((x, y, label))
            best_y = y
    return frontier


def _family_key(arm: dict, multi_res_selectors: set[str]) -> str:
    selector = arm["selector"]
    resolution = arm.get("resolution")
    if resolution and selector in multi_res_selectors:
        return f"{selector} ({resolution})"
    return selector


def generate_plots(
    summary: dict,
    out_dir: Path,
    *,
    title: str = "Evaluation Report",
) -> list[Path]:
    """Generate the two uncluttered PNG summary charts using lazy matplotlib import."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "Error: matplotlib is not installed; skipping PNG plot generation.",
            file=sys.stderr,
        )
        return []

    arms = summary["arms"]
    resolutions_by_selector: dict[str, set[str]] = defaultdict(set)
    for arm in arms:
        if arm.get("resolution"):
            resolutions_by_selector[arm["selector"]].add(arm["resolution"])
    multi_res = {sel for sel, res in resolutions_by_selector.items() if len(res) > 1}

    families = list(dict.fromkeys(_family_key(a, multi_res) for a in arms))
    palette = [f"C{i % 10}" for i in range(len(families))]
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    family_style = {
        fam: (palette[idx], markers[idx % len(markers)])
        for idx, fam in enumerate(families)
    }

    written: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Quality vs. Mean Frame Count
    fig1, (ax_auc, ax_acc) = plt.subplots(
        1, 2, figsize=(11, 4.8), sharex=True, layout="constrained"
    )
    by_family: dict[str, list[dict]] = defaultdict(list)
    for arm in arms:
        by_family[_family_key(arm, multi_res)].append(arm)

    for fam in families:
        color, marker = family_style[fam]
        pts = sorted(
            [a for a in by_family[fam] if a["mean_frames"] is not None],
            key=lambda a: a["mean_frames"],
        )
        auc_pts = [a for a in pts if a["roc_auc"] is not None]
        if auc_pts:
            ax_auc.plot(
                [a["mean_frames"] for a in auc_pts],
                [a["roc_auc"] for a in auc_pts],
                color=color,
                marker=marker,
                linewidth=2.0,
                markersize=6,
                label=fam,
            )
        acc_pts = [a for a in pts if a["accuracy"] is not None]
        if acc_pts:
            ax_acc.plot(
                [a["mean_frames"] for a in acc_pts],
                [a["accuracy"] * 100.0 for a in acc_pts],
                color=color,
                marker=marker,
                linewidth=2.0,
                markersize=6,
                label=fam,
            )

    for ax, ylabel, subtitle in (
        (ax_auc, "ROC AUC", "ROC AUC vs. Mean Frames"),
        (ax_acc, "Accuracy (%)", "Accuracy vs. Mean Frames"),
    ):
        ax.set_xlabel("Mean Frame Count")
        ax.set_ylabel(ylabel)
        ax.set_title(subtitle)
        ax.grid(True, alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    seen_f1: dict[str, object] = {}
    for ax in (ax_auc, ax_acc):
        for handle, lbl in zip(*ax.get_legend_handles_labels(), strict=True):
            if lbl not in seen_f1:
                seen_f1[lbl] = handle
    if seen_f1:
        fig1.legend(
            list(seen_f1.values()),
            list(seen_f1.keys()),
            loc="outside lower center",
            ncol=min(4, len(seen_f1)),
            frameon=False,
        )
    fig1.suptitle(f"{title}: Quality vs. Frame Count")
    path1 = out_dir / "01_quality_vs_frames.png"
    fig1.savefig(path1, dpi=180)
    plt.close(fig1)
    written.append(path1)

    # 2. Quality vs. Cost (kB & p95 latency) with Pareto frontier
    fig2, (ax_kb, ax_lat) = plt.subplots(
        1, 2, figsize=(11, 4.8), sharey=True, layout="constrained"
    )
    for ax, cost_key, xlabel, subtitle in (
        (ax_kb, "mean_kb", "Mean Request Size (kB)", "ROC AUC vs. Request Size"),
        (ax_lat, "p95_s", "p95 Latency (s)", "ROC AUC vs. p95 Latency"),
    ):
        valid = [
            a for a in arms if a[cost_key] is not None and a["roc_auc"] is not None
        ]
        frontier = pareto_frontier(
            [(a[cost_key], a["roc_auc"], a["arm"]) for a in valid]
        )
        frontier_arms = {arm_name for _, _, arm_name in frontier}

        if len(frontier) >= 2:
            ax.plot(
                [pt[0] for pt in frontier],
                [pt[1] for pt in frontier],
                color="#111827",
                linestyle="--",
                linewidth=1.5,
                zorder=2,
                label="Pareto frontier",
            )

        for idx, arm in enumerate(valid):
            fam = _family_key(arm, multi_res)
            color, marker = family_style[fam]
            is_pareto = arm["arm"] in frontier_arms
            ax.scatter(
                arm[cost_key],
                arm["roc_auc"],
                color=color,
                marker=marker,
                s=75 if is_pareto else 50,
                edgecolors="black" if is_pareto else "white",
                linewidths=1.3 if is_pareto else 0.7,
                zorder=4 if is_pareto else 3,
                label=fam,
            )
            dy = 5 if idx % 2 == 0 else -10
            ax.annotate(
                arm["arm"],
                (arm[cost_key], arm["roc_auc"]),
                textcoords="offset points",
                xytext=(5, dy),
                fontsize=8,
                alpha=0.9,
            )

        ax.set_xlabel(xlabel)
        ax.set_title(subtitle)
        ax.grid(True, alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax_kb.set_ylabel("ROC AUC")
    seen_labels: dict[str, object] = {}
    for ax in (ax_kb, ax_lat):
        for handle, lbl in zip(*ax.get_legend_handles_labels(), strict=True):
            if lbl not in seen_labels:
                seen_labels[lbl] = handle
    if seen_labels:
        fig2.legend(
            list(seen_labels.values()),
            list(seen_labels.keys()),
            loc="outside lower center",
            ncol=min(4, len(seen_labels)),
            frameon=False,
        )
    fig2.suptitle(f"{title}: Quality vs. Cost")
    path2 = out_dir / "02_quality_vs_cost.png"
    fig2.savefig(path2, dpi=180)
    plt.close(fig2)
    written.append(path2)

    return written


def generate_report(
    *,
    labels_path: Path,
    csv_paths: list[Path],
    out_dir: Path,
    title: str = "Evaluation Report",
    plots: bool = True,
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Run full load, summarize, JSON/MD export, and optional plotting pipeline."""
    labels, label_videos = load_labels(labels_path)
    rows = load_rows(csv_paths, labels, label_videos)
    summary = summarize_arms(rows, labels, bootstrap_draws=bootstrap_draws, seed=seed)
    summary["title"] = title

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = generate_plots(summary, out_dir, title=title) if plots else []
    summary["metadata"]["plots_generated"] = [p.name for p in plot_paths]

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(
        render_markdown(summary, title=title), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--csv", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--title", default="Evaluation Report")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--bootstrap-draws", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    generate_report(
        labels_path=args.labels,
        csv_paths=args.csv,
        out_dir=args.out_dir,
        title=args.title,
        plots=not args.no_plots,
        bootstrap_draws=args.bootstrap_draws,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
