"""Contract and integration tests for the FrameSelector adapter and registry."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from gigacity_edge import experiment, run, selectors
from gigacity_edge.analysis import capture
from gigacity_edge.selector_adapter import (
    FrameSelector,
    ScoredFrameSelector,
    SelectionContext,
    SelectionResult,
    get_selector,
    list_selectors,
    register_selector,
    select_frames,
    unregister_selector,
)


def _make_video(path: Path, *, frames: int = 12, fps: int = 6) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (112, 112)
    )
    assert writer.isOpened()
    for i in range(frames):
        img = np.full((112, 112, 3), i * 18, dtype=np.uint8)
        writer.write(img)
    writer.release()
    return path


def test_builtin_selectors_implement_protocol():
    expected = (
        "uniform",
        "motion",
        "clip",
        "clip-generic",
        "motion-v2",
        "codec-pkt",
        "yolo-interact",
        "yolo-interact-roi",
        "fusion-clip-motion",
        "fusion-clip-yolo",
    )
    names = list_selectors()
    assert names == expected
    assert selectors.SELECTORS == expected
    for name in names:
        adapter = get_selector(name)
        assert isinstance(adapter, FrameSelector)
        assert adapter.name == name
        assert adapter.uses_query is (name == "clip")


def test_unknown_selector_raises_value_error():
    with pytest.raises(ValueError, match="unknown selector"):
        get_selector("does-not-exist")


def test_register_duplicate_replace_and_type_check():
    class DummySelector:
        name = "test-dummy-dup"
        uses_query = False

        def select(self, ctx: SelectionContext) -> SelectionResult:
            return SelectionResult(timestamps_ms=[0], select_ms=1)

    with pytest.raises(TypeError):
        register_selector(object())  # type: ignore[arg-type]

    try:
        register_selector(DummySelector())
        with pytest.raises(ValueError, match="already registered"):
            register_selector(DummySelector())
        replacement = DummySelector()
        register_selector(replacement, replace=True)
        assert get_selector("test-dummy-dup") is replacement
    finally:
        unregister_selector("test-dummy-dup")


def test_custom_selector_works_across_all_callers(tmp_path):
    video = _make_video(tmp_path / "clip.mp4")

    class RoiToySelector:
        name = "test-toy-roi"
        uses_query = False

        def select(self, ctx: SelectionContext) -> SelectionResult:
            times = [100, 500][: ctx.budget]
            return SelectionResult(
                timestamps_ms=times,
                select_ms=7,
                rois={100: (10, 10, 80, 80)},
                metadata={"source": "toy"},
            )

    register_selector(RoiToySelector())
    try:
        assert "test-toy-roi" in list_selectors()

        res = select_frames("test-toy-roi", video, 2, 2000)
        assert res.timestamps_ms == [100, 500]
        assert res.select_ms == 7
        assert res.rois == {100: (10, 10, 80, 80)}

        legacy_times, legacy_ms = selectors.select("test-toy-roi", video, 2, 2000)
        assert legacy_times == [100, 500]
        assert legacy_ms == 7

        prepared = run.prepare(video, "test-toy-roi", 2)
        assert prepared.times_ms == [100, 500]
        assert prepared.select_ms == 7

        scans = capture.Scans()
        assert scans.select("test-toy-roi", video, 2, 2000, None) == [100, 500]

        arm = experiment.ArmConfig(name="toy", selector="test-toy-roi", budget=2)
        arm.validate_arm()
        _, encoded, select_ms = experiment.prepare_encoded_frames(
            video,
            "test-toy-roi",
            2,
            roi_zoom=False,
            selector_params={},
            prep=experiment.PreprocessingConfig(),
        )
        # 2 full frames (100 ms, 500 ms) + 1 ROI crop stamped at 101 ms.
        assert [f.capture_ms for f in encoded] == [100, 101, 500]
        assert select_ms == 7
    finally:
        unregister_selector("test-toy-roi")


def test_query_aware_selector_receives_query_and_caches_per_question(tmp_path):
    video = _make_video(tmp_path / "q.mp4")
    seen_queries: list[str | None] = []

    class QueryAwareToy:
        name = "test-query-toy"
        uses_query = True

        def select(self, ctx: SelectionContext) -> SelectionResult:
            seen_queries.append(ctx.query)
            ts = [200] if (ctx.query and "bus" in ctx.query) else [600]
            return SelectionResult(timestamps_ms=ts, select_ms=2)

    register_selector(QueryAwareToy())
    try:
        questions_path = tmp_path / "questions.json"
        questions_path.write_text(
            json.dumps(
                [
                    {
                        "case_id": "c1",
                        "video_id": "q.mp4",
                        "video": str(video),
                        "question": "Did a bus crash?",
                    },
                    {
                        "case_id": "c2",
                        "video_id": "q.mp4",
                        "video": str(video),
                        "question": "Did a truck crash?",
                    },
                ]
            ),
            encoding="utf-8",
        )
        cache_dir = tmp_path / "cache"
        cfg = experiment.ExperimentConfig(
            run_name="q_test",
            dataset=experiment.DatasetConfig(questions_path=questions_path),
            endpoint=experiment.EndpointConfig(
                mode="direct_vllm",
                base_url="http://127.0.0.1:9999",
                model="fake",
            ),
            arms=[
                experiment.ArmConfig(name="qarm", selector="test-query-toy", budget=1)
            ],
            output_dir=tmp_path / "out",
            frame_cache_dir=cache_dir,
        )
        assert experiment.run_experiment(cfg, prepare_only=True) is None
        assert seen_queries == ["Did a bus crash?", "Did a truck crash?"]
        # Both questions produce distinct disk cache entries.
        assert len(list(cache_dir.glob("*.json"))) == 2
        # Running again hits disk cache with zero new selector calls.
        assert experiment.run_experiment(cfg, prepare_only=True) is None
        assert len(seen_queries) == 2
    finally:
        unregister_selector("test-query-toy")


def test_yolo_interact_roi_adapter_reserves_budget(tmp_path, monkeypatch):
    video = _make_video(tmp_path / "roi.mp4")
    captured: dict[str, object] = {}

    def fake_yolo_roi(path, n, duration_ms, config=None):
        captured["n"] = n
        captured["config"] = dict(config or {})
        return [100, 400, 900], {400: (0, 0, 50, 50)}, 19

    monkeypatch.setattr(
        "gigacity_edge.yolo_selector.yolo_interact_with_rois", fake_yolo_roi
    )

    res = select_frames("yolo-interact-roi", video, 8, 2000, params={"roi_count": 2})
    assert captured["n"] == 6
    assert captured["config"] == {"roi_count": 2}
    assert res.timestamps_ms == [100, 400, 900]
    assert res.rois == {400: (0, 0, 50, 50)}
    assert res.select_ms == 19
    assert res.metadata == {"roi_count": 1}


def test_scored_selector_caches_curve_across_budgets_in_capture(tmp_path):
    video = _make_video(tmp_path / "scored.mp4")
    score_calls = 0

    class CountingScoredSelector:
        name = "test-counting-scored"
        uses_query = False

        def score_cache_key(self, ctx: SelectionContext):
            return (self.name, ctx.video_path)

        def score(self, ctx: SelectionContext):
            nonlocal score_calls
            score_calls += 1
            return [(200, 0.2), (600, 0.9), (1200, 0.5), (1600, 0.8)]

        def pick_from_scores(self, scores, ctx: SelectionContext):
            return selectors.pick_peaks(scores, ctx.budget, ctx.duration_ms)

        def select(self, ctx: SelectionContext) -> SelectionResult:
            times = self.pick_from_scores(self.score(ctx), ctx)
            return SelectionResult(timestamps_ms=times, select_ms=1)

    adapter = CountingScoredSelector()
    assert isinstance(adapter, ScoredFrameSelector)
    register_selector(adapter)
    try:
        scans = capture.Scans()
        for budget in (2, 3, 4):
            times = scans.select("test-counting-scored", video, budget, 2000, None)
            assert len(times) == budget
        assert score_calls == 1
    finally:
        unregister_selector("test-counting-scored")


def test_fusion_reuses_cached_component_curves_in_capture(tmp_path, monkeypatch):
    video = _make_video(tmp_path / "fuse.mp4")
    clip_calls = 0
    motion_calls = 0

    def fake_clip_scores(path, texts, scan_fps=2.0, scorer=None):
        nonlocal clip_calls
        clip_calls += 1
        return [(200, 0.2), (800, 0.9), (1400, 0.4)]

    def fake_motion_v2_scores(path, **kwargs):
        nonlocal motion_calls
        motion_calls += 1
        return [(200, 0.1), (800, 0.8), (1400, 0.5)]

    monkeypatch.setattr(selectors, "clip_scores", fake_clip_scores)
    monkeypatch.setattr(selectors, "motion_v2_scores", fake_motion_v2_scores)

    scans = capture.Scans()
    scans.select("clip-generic", video, 2, 2000, None)
    scans.select("motion-v2", video, 2, 2000, None)
    fused_times = scans.select("fusion-clip-motion", video, 2, 2000, None)
    assert len(fused_times) == 2
    assert clip_calls == 1
    assert motion_calls == 1
