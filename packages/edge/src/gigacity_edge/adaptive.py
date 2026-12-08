"""EcoFrame-inspired two-stage confidence-gated adaptive frame budgeting.

Stage 1 sends a low frame budget (e.g. 8 frames) and inspects the VLM's first-token
`yes_probability`. When the model is confident (low binary entropy), inference halts
early. Only uncertain cases escalate to Stage 2 (e.g. 24 or 32 frames).

Thresholds are always calibrated offline on a separate dev/calibration split and
never read labels during online inference.
"""

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AdaptiveConfig:
    """Parameters for two-stage confidence-gated frame budgeting."""

    initial_budget: int = 8
    escalated_budget: int = 32
    low_threshold: float = 0.15
    high_threshold: float = 0.85
    escalate_on_missing_prob: bool = True

    def __post_init__(self) -> None:
        if self.initial_budget < 1 or self.escalated_budget <= self.initial_budget:
            raise ValueError("escalated_budget must exceed initial_budget >= 1")
        if not (0.0 <= self.low_threshold <= self.high_threshold <= 1.0):
            raise ValueError("thresholds must satisfy 0 <= low <= high <= 1")


def binary_entropy(p: float) -> float:
    """Binary Shannon entropy in bits for p in [0, 1]."""
    p = min(max(float(p), 0.0), 1.0)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def should_escalate(yes_prob: float | None, config: AdaptiveConfig) -> bool:
    """Return True when Stage 1 confidence is inside the uncertain band."""
    if yes_prob is None:
        return config.escalate_on_missing_prob
    return config.low_threshold < yes_prob < config.high_threshold


def combine_stage_rows(
    stage1: dict[str, Any],
    stage2: dict[str, Any] | None,
    arm: str,
) -> dict[str, Any]:
    """Build one combined evaluation row accounting for cumulative cost of both stages."""
    escalated = stage2 is not None
    final = stage2 if stage2 is not None else stage1
    total_frames = int(stage1.get("frames") or 0) + (
        int(stage2.get("frames") or 0) if stage2 else 0
    )
    total_jpeg = int(stage1.get("jpeg_bytes") or 0) + (
        int(stage2.get("jpeg_bytes") or 0) if stage2 else 0
    )
    total_json = int(stage1.get("json_bytes") or 0) + (
        int(stage2.get("json_bytes") or 0) if stage2 else 0
    )
    total_rtt = int(stage1.get("round_trip_ms") or 0) + (
        int(stage2.get("round_trip_ms") or 0) if stage2 else 0
    )
    p1 = stage1.get("prompt_tokens")
    p2 = stage2.get("prompt_tokens") if stage2 else 0
    total_tokens = (
        (int(p1) + int(p2))
        if p1 not in (None, "") and p2 not in (None, "")
        else final.get("prompt_tokens")
    )
    return {
        "case_id": final["case_id"],
        "video_id": final["video_id"],
        "arm": arm,
        "model": final["model"],
        "frames": total_frames,
        "dimensions": final["dimensions"],
        "jpeg_bytes": total_jpeg,
        "json_bytes": total_json,
        "prompt_tokens": total_tokens,
        "round_trip_ms": total_rtt,
        "status": final["status"],
        "yes_probability": final.get("yes_probability"),
        "answer": final.get("answer"),
        "answer_text": final.get("answer_text"),
        "stage2_escalated": "1" if escalated else "0",
    }


def simulate_adaptive_offline(
    stage1_by_case: dict[str, dict[str, Any]],
    stage2_by_case: dict[str, dict[str, Any]],
    config: AdaptiveConfig,
    arm: str,
) -> list[dict[str, Any]]:
    """Simulate two-stage gating offline on paired Stage 1 and Stage 2 result rows."""
    rows: list[dict[str, Any]] = []
    for case_id in sorted(stage1_by_case):
        r1 = stage1_by_case[case_id]
        raw_p = r1.get("yes_probability")
        prob = float(raw_p) if raw_p not in (None, "") else None
        r2 = stage2_by_case.get(case_id) if should_escalate(prob, config) else None
        rows.append(combine_stage_rows(r1, r2, arm=arm))
    return rows


def calibrate_thresholds(
    stage1_by_case: dict[str, dict[str, Any]],
    stage2_by_case: dict[str, dict[str, Any]],
    labels: dict[str, str],
    *,
    max_escalation_rate: float = 0.5,
    grid_step: float = 0.05,
) -> dict[str, Any]:
    """Grid-search (low, high) thresholds on calibration/dev data to maximize ROC AUC.

    Subject to escalation_rate <= max_escalation_rate. Ties favor higher accuracy,
    then lower escalation rate.
    """
    from gigacity_edge.analysis.auc_sweep import roc

    steps = max(2, round(0.5 / grid_step))
    lows = [round(i * grid_step, 4) for i in range(steps + 1)]
    highs = [round(1.0 - i * grid_step, 4) for i in range(steps + 1)]

    best: dict[str, Any] | None = None
    for lo in lows:
        for hi in highs:
            if lo > hi:
                continue
            cfg = AdaptiveConfig(low_threshold=lo, high_threshold=hi)
            sim = simulate_adaptive_offline(
                stage1_by_case, stage2_by_case, cfg, arm="cal"
            )
            esc_rate = sum(r["stage2_escalated"] == "1" for r in sim) / max(len(sim), 1)
            if esc_rate > max_escalation_rate + 1e-9:
                continue
            scored = [
                (float(r["yes_probability"]), labels[r["case_id"]])
                for r in sim
                if r["status"] == "completed"
                and r["yes_probability"] not in (None, "")
                and r["case_id"] in labels
            ]
            if len({lab for _, lab in scored}) < 2:
                continue
            _, _, auc = roc(scored)
            correct = sum(
                r.get("answer") == labels.get(r["case_id"])
                for r in sim
                if r["status"] == "completed" and r["case_id"] in labels
            )
            acc = correct / max(len(sim), 1)
            key = (round(auc, 6), round(acc, 6), -round(esc_rate, 6))
            if best is None or key > best["_key"]:
                best = {
                    "_key": key,
                    "low_threshold": lo,
                    "high_threshold": hi,
                    "dev_auc": auc,
                    "dev_accuracy": acc,
                    "escalation_rate": esc_rate,
                }
    if best is None:
        return {
            "low_threshold": 0.15,
            "high_threshold": 0.85,
            "dev_auc": None,
            "dev_accuracy": None,
            "escalation_rate": None,
        }
    best.pop("_key")
    return best
