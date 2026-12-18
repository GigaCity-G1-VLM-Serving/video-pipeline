"""Unit tests for EcoFrame-inspired two-stage adaptive frame budgeting."""

import pytest

from gigacity_edge.adaptive import (
    AdaptiveConfig,
    binary_entropy,
    calibrate_thresholds,
    combine_stage_rows,
    should_escalate,
    simulate_adaptive_offline,
)


def _row(
    case_id: str,
    *,
    frames: int,
    yes_prob: float | None,
    answer: str,
    status: str = "completed",
    jpeg_bytes: int = 1000,
    json_bytes: int = 2000,
    prompt_tokens: int | None = 500,
    round_trip_ms: int = 100,
) -> dict:
    return {
        "case_id": case_id,
        "video_id": f"v_{case_id}",
        "arm": "stage",
        "model": "qwen2.5-vl-7b",
        "frames": frames,
        "dimensions": "448x252",
        "jpeg_bytes": jpeg_bytes,
        "json_bytes": json_bytes,
        "prompt_tokens": prompt_tokens if prompt_tokens is not None else "",
        "round_trip_ms": round_trip_ms,
        "status": status,
        "yes_probability": yes_prob if yes_prob is not None else "",
        "answer": answer,
        "answer_text": answer.title(),
    }


def test_adaptive_config_validation():
    cfg = AdaptiveConfig()
    assert cfg.initial_budget == 8 and cfg.escalated_budget == 32

    with pytest.raises(ValueError):
        AdaptiveConfig(initial_budget=0, escalated_budget=8)
    with pytest.raises(ValueError):
        AdaptiveConfig(initial_budget=8, escalated_budget=8)
    with pytest.raises(ValueError):
        AdaptiveConfig(low_threshold=0.7, high_threshold=0.3)
    with pytest.raises(ValueError):
        AdaptiveConfig(low_threshold=-0.1, high_threshold=0.8)


def test_binary_entropy():
    assert binary_entropy(0.0) == 0.0
    assert binary_entropy(1.0) == 0.0
    assert binary_entropy(-0.5) == 0.0
    assert binary_entropy(1.5) == 0.0
    assert binary_entropy(0.5) == pytest.approx(1.0)
    assert binary_entropy(0.2) == pytest.approx(binary_entropy(0.8))


def test_should_escalate():
    cfg = AdaptiveConfig(
        low_threshold=0.2, high_threshold=0.8, escalate_on_missing_prob=True
    )
    assert should_escalate(0.5, cfg) is True
    assert should_escalate(0.2, cfg) is False
    assert should_escalate(0.8, cfg) is False
    assert should_escalate(0.05, cfg) is False
    assert should_escalate(0.95, cfg) is False
    assert should_escalate(None, cfg) is True

    cfg_no_missing = AdaptiveConfig(escalate_on_missing_prob=False)
    assert should_escalate(None, cfg_no_missing) is False


def test_combine_stage_rows_single_and_escalated():
    s1 = _row(
        "c1",
        frames=8,
        yes_prob=0.5,
        answer="no",
        jpeg_bytes=800,
        json_bytes=1200,
        prompt_tokens=400,
        round_trip_ms=50,
    )
    s2 = _row(
        "c1",
        frames=24,
        yes_prob=0.92,
        answer="yes",
        jpeg_bytes=2400,
        json_bytes=3600,
        prompt_tokens=1200,
        round_trip_ms=150,
    )

    single = combine_stage_rows(s1, None, arm="adaptive")
    assert single["arm"] == "adaptive"
    assert single["frames"] == 8
    assert single["jpeg_bytes"] == 800
    assert single["json_bytes"] == 1200
    assert single["prompt_tokens"] == 400
    assert single["round_trip_ms"] == 50
    assert single["answer"] == "no"
    assert single["stage2_escalated"] == "0"

    both = combine_stage_rows(s1, s2, arm="adaptive")
    assert both["frames"] == 32
    assert both["jpeg_bytes"] == 3200
    assert both["json_bytes"] == 4800
    assert both["prompt_tokens"] == 1600
    assert both["round_trip_ms"] == 200
    assert both["answer"] == "yes"
    assert both["yes_probability"] == 0.92
    assert both["stage2_escalated"] == "1"

    s1_no_tok = _row("c2", frames=8, yes_prob=0.5, answer="no", prompt_tokens=None)
    both_no_tok = combine_stage_rows(s1_no_tok, s2, arm="adaptive")
    assert both_no_tok["prompt_tokens"] == 1200


def test_simulate_adaptive_offline():
    stage1 = {
        "c2": _row("c2", frames=8, yes_prob=0.9, answer="yes"),
        "c1": _row("c1", frames=8, yes_prob=0.5, answer="no"),
        "c3": _row("c3", frames=8, yes_prob=None, answer="no"),
    }
    stage2 = {
        "c1": _row("c1", frames=24, yes_prob=0.88, answer="yes"),
        "c2": _row("c2", frames=24, yes_prob=0.95, answer="yes"),
        "c3": _row("c3", frames=24, yes_prob=0.1, answer="no"),
    }
    cfg = AdaptiveConfig(
        initial_budget=8, escalated_budget=24, low_threshold=0.2, high_threshold=0.8
    )
    rows = simulate_adaptive_offline(stage1, stage2, cfg, arm="eco")

    assert [r["case_id"] for r in rows] == ["c1", "c2", "c3"]
    by_id = {r["case_id"]: r for r in rows}
    assert by_id["c1"]["stage2_escalated"] == "1" and by_id["c1"]["frames"] == 32
    assert by_id["c2"]["stage2_escalated"] == "0" and by_id["c2"]["frames"] == 8
    assert by_id["c3"]["stage2_escalated"] == "1" and by_id["c3"]["frames"] == 32


def test_calibrate_thresholds_finds_auc_maximizing_band():
    # c1, c2 are positive ("yes"); c3, c4 are negative ("no").
    # Stage 1 gets c1 wrong with uncertain prob (0.4) and c3 wrong with uncertain prob (0.6).
    # Stage 2 corrects both c1 (0.95) and c3 (0.05). Confident cases (c2, c4) stay at Stage 1.
    stage1 = {
        "c1": _row("c1", frames=8, yes_prob=0.40, answer="no"),
        "c2": _row("c2", frames=8, yes_prob=0.90, answer="yes"),
        "c3": _row("c3", frames=8, yes_prob=0.60, answer="yes"),
        "c4": _row("c4", frames=8, yes_prob=0.10, answer="no"),
    }
    stage2 = {
        "c1": _row("c1", frames=32, yes_prob=0.95, answer="yes"),
        "c2": _row("c2", frames=32, yes_prob=0.95, answer="yes"),
        "c3": _row("c3", frames=32, yes_prob=0.05, answer="no"),
        "c4": _row("c4", frames=32, yes_prob=0.05, answer="no"),
    }
    labels = {"c1": "yes", "c2": "yes", "c3": "no", "c4": "no"}

    best = calibrate_thresholds(
        stage1, stage2, labels, max_escalation_rate=0.5, grid_step=0.1
    )
    assert best["dev_auc"] == pytest.approx(1.0)
    assert best["dev_accuracy"] == pytest.approx(1.0)
    assert best["escalation_rate"] == pytest.approx(0.5)
    assert best["low_threshold"] < 0.40
    assert best["high_threshold"] > 0.60

    # Impossible constraint (single class) returns fallback defaults.
    single_class = calibrate_thresholds(stage1, stage2, {"c1": "yes", "c2": "yes"})
    assert single_class["dev_auc"] is None
    assert single_class["low_threshold"] == 0.15
    assert single_class["high_threshold"] == 0.85
