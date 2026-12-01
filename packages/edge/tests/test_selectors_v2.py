"""Focused unit tests for Phase 1 selectors (motion-v2, burst peaks, codec-pkt, fusion, yolo-interact)."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from gigacity_edge.selectors import (
    fuse_score_curves,
    motion_v2,
    motion_v2_scores,
    pick_burst_peaks,
    score_packet_frames,
)
from gigacity_edge.yolo_selector import (
    Detection,
    box_iou,
    crop_roi,
    score_tracks,
    union_box,
    yolo_interact,
    yolo_interact_with_rois,
)


class _ArrayStub:
    """Minimal tensor-like stub supporting `.cpu().numpy()` without torch."""

    def __init__(self, data: np.ndarray) -> None:
        self._data = np.asarray(data)

    def cpu(self) -> "_ArrayStub":
        return self

    def numpy(self) -> np.ndarray:
        return self._data


class _BoxesStub:
    """Minimal ultralytics Boxes stub."""

    def __init__(
        self,
        xyxy: list[list[float]],
        confs: list[float],
        clss: list[int],
        ids: list[int] | None,
    ) -> None:
        self.xyxy = _ArrayStub(np.array(xyxy, dtype=np.float32))
        self.conf = _ArrayStub(np.array(confs, dtype=np.float32))
        self.cls = _ArrayStub(np.array(clss, dtype=np.float32))
        self.id = (
            _ArrayStub(np.array(ids, dtype=np.float32)) if ids is not None else None
        )

    def __len__(self) -> int:
        return len(self.xyxy.numpy())


class _FakeDetector:
    """Deterministic frame-by-frame YOLO+ByteTrack stub (no network or weights)."""

    def __init__(self, per_frame: list[tuple[list[list[float]], list[int]]]) -> None:
        self._per_frame = per_frame
        self._idx = 0
        self.predictor = SimpleNamespace(trackers=["stale"])

    def track(self, frame, **kwargs):
        if self._idx < len(self._per_frame):
            xyxy, tids = self._per_frame[self._idx]
        else:
            xyxy, tids = [], []
        self._idx += 1
        if not xyxy:
            return [SimpleNamespace(boxes=None)]
        boxes = _BoxesStub(
            xyxy=xyxy,
            confs=[0.9] * len(xyxy),
            clss=[2] * len(xyxy),
            ids=tids,
        )
        return [SimpleNamespace(boxes=boxes)]


def _write_avi(path, frames: list[np.ndarray], fps: int = 10) -> None:
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened()
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def test_motion_v2_catches_localized_square_and_rejects_flash(tmp_path):
    fps = 10
    width, height = 640, 360
    frames: list[np.ndarray] = []
    # 0.0s - 1.9s: static dark background with a single whole-frame white flash at 1.0s (idx 10).
    for idx in range(20):
        val = 255 if idx == 10 else 0
        frames.append(np.full((height, width, 3), val, dtype=np.uint8))
    # 2.0s - 3.9s: localized white square inside top-left grid cell jumping to adjacent cell at 3.0s.
    for idx in range(20, 40):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        if idx < 30:
            cv2.rectangle(frame, (10, 10), (90, 70), (255, 255, 255), -1)
        else:
            cv2.rectangle(frame, (180, 10), (260, 70), (255, 255, 255), -1)
        frames.append(frame)

    video_path = tmp_path / "flash_and_square.avi"
    _write_avi(video_path, frames, fps=fps)

    scores = motion_v2_scores(video_path, scan_fps=fps)
    flash_scores = [s for t, s in scores if 900 <= t <= 1200]
    assert flash_scores and max(flash_scores) == pytest.approx(0.0)

    peak_t, peak_s = max(scores, key=lambda item: item[1])
    assert 2900 <= peak_t <= 3100
    assert peak_s > 20.0

    times, select_ms = motion_v2(
        video_path,
        n=5,
        duration_ms=4000,
        config={
            "scan_fps": fps,
            "context_ratio": 0.2,
            "burst_size": 3,
            "burst_step_ms": 200,
        },
    )
    assert select_ms >= 0
    assert len(times) == 5
    assert times == sorted(set(times))
    assert any(2800 <= t <= 3200 for t in times)
    assert all(not (950 <= t <= 1050) for t in times)


def test_pick_burst_peaks_returns_strictly_increasing_bursts():
    scores = [(t, 1.0) for t in range(0, 10000, 250)]
    scores.append((5000, 100.0))
    scores.append((1500, 50.0))

    times = pick_burst_peaks(
        scores,
        n=8,
        duration_ms=10000,
        context_ratio=0.25,
        burst_size=3,
        burst_step_ms=300,
    )
    assert len(times) == 8
    assert times == sorted(set(times))
    assert all(0 <= t < 10000 for t in times)
    # Tight 3-frame burst around the dominant peak at 5000 ms.
    assert {4700, 5000, 5300}.issubset(set(times))
    assert pick_burst_peaks(scores, n=0, duration_ms=10000) == []
    assert pick_burst_peaks(scores, n=4, duration_ms=0) == []


def test_score_packet_frames_ignores_i_frames_and_scores_p_spikes():
    frames = []
    for idx in range(20):
        pict_type = "I" if idx in (0, 10) else "P"
        # Huge I-frames should be ignored; P-frame at idx=15 has a genuine motion spike.
        if pict_type == "I":
            pkt_size = 50_000
        elif idx == 15:
            pkt_size = 8_000
        else:
            pkt_size = 1_000
        frames.append(
            {
                "best_effort_timestamp_time": f"{idx * 0.1:.3f}",
                "pict_type": pict_type,
                "pkt_size": str(pkt_size),
            }
        )

    scores = score_packet_frames(frames, duration_ms=2000, window_frames=11)
    score_map = dict(scores)
    # I-frames at 0 ms and 1000 ms were filtered out.
    assert 0 not in score_map
    assert 1000 not in score_map
    peak_t, peak_s = max(scores, key=lambda item: item[1])
    assert peak_t == 1500
    assert peak_s == pytest.approx(7.0)
    assert score_packet_frames([], duration_ms=1000) == []


def test_fuse_score_curves_combines_normalized_peaks():
    curve_a = [(t, 10.0 if t == 2000 else 0.0) for t in range(0, 5000, 500)]
    curve_b = [(t, 5.0 if t == 4000 else 0.0) for t in range(0, 5000, 500)]

    fused = fuse_score_curves(
        curve_a, curve_b, duration_ms=5000, alpha=0.7, grid_fps=4.0
    )
    assert fused
    assert all(0 <= t < 5000 for t, _ in fused)
    score_at_2000 = min(fused, key=lambda item: abs(item[0] - 2000))[1]
    score_at_4000 = min(fused, key=lambda item: abs(item[0] - 4000))[1]
    score_at_500 = min(fused, key=lambda item: abs(item[0] - 500))[1]
    assert score_at_2000 > score_at_4000 > score_at_500
    assert fuse_score_curves([], [], duration_ms=5000) == []


def test_box_iou_union_box_and_crop_roi():
    a = Detection(track_id=1, cls_id=2, conf=0.9, x1=10, y1=10, x2=50, y2=50)
    b = Detection(track_id=2, cls_id=2, conf=0.9, x1=30, y1=10, x2=70, y2=50)
    c = Detection(track_id=3, cls_id=2, conf=0.9, x1=100, y1=100, x2=140, y2=140)
    assert box_iou(a, a) == pytest.approx(1.0)
    assert box_iou(a, c) == pytest.approx(0.0)
    # Intersection 20x40=800, union 1600+1600-800=2400 -> 1/3.
    assert box_iou(a, b) == pytest.approx(1.0 / 3.0)

    box = union_box([a, b], frame_width=200, frame_height=100, pad_ratio=0.35)
    x1, y1, x2, y2 = box
    assert 0 <= x1 < x2 <= 200
    assert 0 <= y1 < y2 <= 100

    img = np.zeros((100, 200, 3), dtype=np.uint8)
    cropped = crop_roi(img, (-10, -5, 250, 120))
    assert cropped.shape == (100, 200, 3)


def test_score_tracks_spikes_on_convergence_and_sudden_stop():
    # Frames at 0, 500, 1000, 1500 ms.
    # t=0, 500: cars far apart moving steadily.
    # t=1000: cars converge and overlap + car 1 stops abruptly at t=1500.
    tracks = [
        (
            0,
            [
                Detection(1, 2, 0.9, 20, 100, 80, 160),
                Detection(2, 2, 0.9, 500, 100, 560, 160),
            ],
        ),
        (
            500,
            [
                Detection(1, 2, 0.9, 120, 100, 180, 160),
                Detection(2, 2, 0.9, 400, 100, 460, 160),
            ],
        ),
        (
            1000,
            [
                Detection(1, 2, 0.9, 250, 100, 310, 160),
                Detection(2, 2, 0.9, 270, 100, 330, 160),
            ],
        ),
        (
            1500,
            [
                Detection(1, 2, 0.9, 250, 100, 310, 160),
                Detection(2, 2, 0.9, 270, 100, 330, 160),
            ],
        ),
    ]
    scores, rois = score_tracks(tracks, frame_width=640, frame_height=360)
    score_by_t = dict(scores)
    assert score_by_t[1000] > score_by_t[500]
    assert score_by_t[1500] > score_by_t[0]
    for t, (x1, y1, x2, y2) in rois.items():
        assert 0 <= x1 < x2 <= 640
        assert 0 <= y1 < y2 <= 360
        assert t in score_by_t


def test_yolo_interact_and_rois_with_fake_detector(tmp_path):
    fps = 4
    frames = [np.zeros((180, 320, 3), dtype=np.uint8) for _ in range(12)]
    video_path = tmp_path / "traffic.avi"
    _write_avi(video_path, frames, fps=fps)

    # 12 frames at 4 fps (0..2750 ms). Overlap happens around frame 8 (2000 ms).
    per_frame: list[tuple[list[list[float]], list[int]]] = []
    for idx in range(12):
        if idx < 7:
            per_frame.append(([[10, 60, 50, 100], [260, 60, 300, 100]], [1, 2]))
        elif idx == 8:
            per_frame.append(([[130, 60, 170, 100], [140, 60, 180, 100]], [1, 2]))
        else:
            per_frame.append(([[130, 60, 170, 100], [200, 60, 240, 100]], [1, 2]))

    detector = _FakeDetector(per_frame)
    times, select_ms = yolo_interact(
        video_path,
        n=5,
        duration_ms=3000,
        config={
            "scan_fps": fps,
            "context_ratio": 0.2,
            "burst_size": 3,
            "burst_step_ms": 250,
        },
        detector=detector,
    )
    assert detector.predictor.trackers == []
    assert select_ms >= 0
    assert len(times) == 5
    assert times == sorted(set(times))
    assert any(1750 <= t <= 2250 for t in times)

    detector2 = _FakeDetector(per_frame)
    times_roi, rois, select_ms2 = yolo_interact_with_rois(
        video_path,
        n=5,
        duration_ms=3000,
        config={"scan_fps": fps, "roi_count": 2, "burst_step_ms": 250},
        detector=detector2,
    )
    assert select_ms2 >= 0
    assert len(times_roi) == 5
    assert 1 <= len(rois) <= 2
    for t, (x1, y1, x2, y2) in rois.items():
        assert t in times_roi
        assert 0 <= x1 < x2 <= 320
        assert 0 <= y1 < y2 <= 180
