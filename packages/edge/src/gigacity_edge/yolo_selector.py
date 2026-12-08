"""Vehicle detector + interaction selector (YOLO11n + ByteTrack) and ROI zoom crops.

Sees only video pixels and timestamps, never evaluation labels. Optional dependency:
install with `uv sync --package gigacity-edge --extra yolo`.
"""

import math
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from gigacity_edge.frames import probe
from gigacity_edge.selectors import pick_burst_peaks

# COCO traffic classes: person(0), bicycle(1), car(2), motorcycle(3), bus(5), truck(7).
TRAFFIC_CLASSES = (0, 1, 2, 3, 5, 7)
DEFAULT_MODEL = "yolo11n.pt"


def default_model_path(model_name: str = DEFAULT_MODEL) -> str:
    """Resolve bare weight names into gitignored `data/models/yolo/`."""
    candidate = Path(model_name)
    if candidate.is_absolute() or len(candidate.parts) > 1:
        return model_name
    cache_dir = Path(os.environ.get("GIGACITY_YOLO_DIR", "data/models/yolo"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    return str(cache_dir / model_name)


@dataclass(frozen=True)
class Detection:
    """One tracked object bounding box in pixel coordinates."""

    track_id: int
    cls_id: int
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def diag(self) -> float:
        return math.hypot(self.width, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    @property
    def aspect(self) -> float:
        return self.width / self.height


def box_iou(a: Detection, b: Detection) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / max(union, 1e-6)


def union_box(
    boxes: list[Detection],
    frame_width: int,
    frame_height: int,
    pad_ratio: float = 0.35,
) -> tuple[int, int, int, int]:
    """Return a padded integer crop box (x1, y1, x2, y2) clamped to frame bounds."""
    x1 = min(b.x1 for b in boxes)
    y1 = min(b.y1 for b in boxes)
    x2 = max(b.x2 for b in boxes)
    y2 = max(b.y2 for b in boxes)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    # Enforce a minimum crop size so crops stay readable for the VLM.
    min_side = min(frame_width, frame_height) * 0.25
    pad_x = max(bw * pad_ratio, (min_side - bw) * 0.5, 0.0)
    pad_y = max(bh * pad_ratio, (min_side - bh) * 0.5, 0.0)
    cx1 = max(0, math.floor(x1 - pad_x))
    cy1 = max(0, math.floor(y1 - pad_y))
    cx2 = min(frame_width, math.ceil(x2 + pad_x))
    cy2 = min(frame_height, math.ceil(y2 + pad_y))
    return (cx1, cy1, max(cx1 + 1, cx2), max(cy1 + 1, cy2))


def crop_roi(image: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    """Slice an image to (x1, y1, x2, y2), returning the original if invalid."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = roi
    x1 = min(max(0, x1), w - 1)
    y1 = min(max(0, y1), h - 1)
    x2 = min(max(x1 + 1, x2), w)
    y2 = min(max(y1 + 1, y2), h)
    return image[y1:y2, x1:x2]


def score_tracks(
    frame_tracks: list[tuple[int, list[Detection]]],
    frame_width: int,
    frame_height: int,
    *,
    w_iou: float = 2.0,
    w_prox: float = 1.0,
    w_accel: float = 1.5,
    w_shape: float = 1.0,
    roi_pad_ratio: float = 0.35,
) -> tuple[list[tuple[int, float]], dict[int, tuple[int, int, int, int]]]:
    """Score per-frame vehicle collision/anomaly cues and locate top ROI boxes."""
    scores: list[tuple[int, float]] = []
    rois: dict[int, tuple[int, int, int, int]] = {}

    prev_pos: dict[int, tuple[float, float]] = {}
    prev_vel: dict[int, tuple[float, float]] = {}
    prev_det: dict[int, Detection] = {}
    prev_time_ms: int | None = None

    for time_ms, dets in frame_tracks:
        dt_s = (
            max((time_ms - prev_time_ms) / 1000.0, 0.05)
            if prev_time_ms is not None
            else 0.33
        )
        best_pair_score = 0.0
        best_pair: list[Detection] = []

        # 1. Pairwise proximity and IoU convergence between distinct objects.
        for i in range(len(dets)):
            for j in range(i + 1, len(dets)):
                a, b = dets[i], dets[j]
                iou = box_iou(a, b)
                ax, ay = a.center
                bx, by = b.center
                dist = math.hypot(ax - bx, ay - by)
                scale = max(a.diag, b.diag, 1.0)
                prox = math.exp(-dist / scale)
                pair_score = w_iou * iou + w_prox * prox
                if pair_score > best_pair_score:
                    best_pair_score = pair_score
                    best_pair = [a, b]

        # 2. Sudden deceleration / trajectory shock and shape change per track.
        best_track_score = 0.0
        best_track_det: Detection | None = None
        new_vel: dict[int, tuple[float, float]] = {}
        for det in dets:
            tid = det.track_id
            cx, cy = det.center
            track_score = 0.0
            if tid in prev_pos:
                px, py = prev_pos[tid]
                vx = (cx - px) / dt_s
                vy = (cy - py) / dt_s
                new_vel[tid] = (vx, vy)
                if tid in prev_vel:
                    pvx, pvy = prev_vel[tid]
                    accel = math.hypot(vx - pvx, vy - pvy) / max(det.diag, 1.0)
                    track_score += w_accel * min(accel, 5.0)
                old = prev_det[tid]
                aspect_delta = abs(
                    math.log(max(det.aspect, 1e-3) / max(old.aspect, 1e-3))
                )
                area_delta = abs(math.log(max(det.area, 1.0) / max(old.area, 1.0)))
                track_score += w_shape * min(aspect_delta + 0.5 * area_delta, 4.0)
            if track_score > best_track_score:
                best_track_score = track_score
                best_track_det = det

        total_score = best_pair_score + best_track_score
        scores.append((time_ms, float(total_score)))

        roi_boxes: list[Detection] = []
        if best_pair and best_pair_score >= best_track_score:
            roi_boxes = best_pair
        elif best_track_det is not None:
            roi_boxes = [best_track_det]
        elif best_pair:
            roi_boxes = best_pair
        if roi_boxes:
            rois[time_ms] = union_box(
                roi_boxes, frame_width, frame_height, pad_ratio=roi_pad_ratio
            )

        for det in dets:
            prev_pos[det.track_id] = det.center
            prev_det[det.track_id] = det
        prev_vel.update(new_vel)
        prev_time_ms = time_ms

    return scores, rois


_MODEL_CACHE: dict[str, Any] = {}


def _load_yolo(model_name: str):
    resolved = default_model_path(model_name)
    if resolved not in _MODEL_CACHE:
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "yolo-interact requires the optional yolo extra: "
                "`uv sync --package gigacity-edge --extra yolo`"
            ) from error
        _MODEL_CACHE[resolved] = YOLO(resolved)
    return _MODEL_CACHE[resolved]


def yolo_interact_scores(
    path: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
    detector=None,
) -> tuple[list[tuple[int, float]], dict[int, tuple[int, int, int, int]]]:
    """Run YOLO11n + ByteTrack over a video and return (scores, roi_boxes_by_ms)."""
    cfg = config or {}
    scan_fps = float(cfg.get("scan_fps", 3.0))
    model_name = str(cfg.get("model", DEFAULT_MODEL))
    conf_thresh = float(cfg.get("conf", 0.25))
    imgsz = int(cfg.get("imgsz", 640))
    classes = list(cfg.get("classes", TRAFFIC_CLASSES))

    duration_ms, fps, count = probe(path)
    step = max(1, round(fps / scan_fps))
    model = detector if detector is not None else _load_yolo(model_name)

    # Reset ByteTrack state per video when supported.
    predictor = getattr(model, "predictor", None)
    if predictor is not None and hasattr(predictor, "trackers"):
        predictor.trackers = []

    cap = cv2.VideoCapture(str(path))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_tracks: list[tuple[int, list[Detection]]] = []
    fallback_id = 1_000_000
    try:
        for index in range(count):
            if not cap.grab():
                break
            if index % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            if frame_width <= 0 or frame_height <= 0:
                frame_height, frame_width = frame.shape[:2]
            time_ms = min(int(index * 1000 / fps), duration_ms - 1)
            results = model.track(
                frame,
                persist=True,
                conf=conf_thresh,
                imgsz=imgsz,
                classes=classes,
                verbose=False,
            )
            dets: list[Detection] = []
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy()
                ids = (
                    boxes.id.cpu().numpy()
                    if boxes.id is not None
                    else [None] * len(xyxy)
                )
                for box, c, cl, tid in zip(xyxy, confs, clss, ids, strict=True):
                    if tid is None:
                        fallback_id += 1
                        track_id = fallback_id
                    else:
                        track_id = int(tid)
                    dets.append(
                        Detection(
                            track_id=track_id,
                            cls_id=int(cl),
                            conf=float(c),
                            x1=float(box[0]),
                            y1=float(box[1]),
                            x2=float(box[2]),
                            y2=float(box[3]),
                        )
                    )
            frame_tracks.append((time_ms, dets))
    finally:
        cap.release()

    score_keys = ("w_iou", "w_prox", "w_accel", "w_shape", "roi_pad_ratio")
    return score_tracks(
        frame_tracks,
        max(frame_width, 1),
        max(frame_height, 1),
        **{k: float(cfg[k]) for k in score_keys if k in cfg},
    )


def yolo_interact(
    path: str | Path,
    n: int,
    duration_ms: int,
    config: Mapping[str, Any] | None = None,
    *,
    detector=None,
) -> tuple[list[int], int]:
    """YOLO11n + ByteTrack vehicle interaction selector. Returns (times_ms, select_ms)."""
    cfg = config or {}
    start = time.perf_counter()
    scores, _ = yolo_interact_scores(path, config=cfg, detector=detector)
    burst_keys = ("context_ratio", "burst_size", "burst_step_ms", "min_peak_gap_ms")
    times = pick_burst_peaks(
        scores, n, duration_ms, **{k: cfg[k] for k in burst_keys if k in cfg}
    )
    return times, int((time.perf_counter() - start) * 1000)


def yolo_interact_with_rois(
    path: str | Path,
    n: int,
    duration_ms: int,
    config: Mapping[str, Any] | None = None,
    *,
    detector=None,
) -> tuple[list[int], dict[int, tuple[int, int, int, int]], int]:
    """Select timestamps and return the top interaction ROI crop boxes."""
    cfg = config or {}
    start = time.perf_counter()
    scores, all_rois = yolo_interact_scores(path, config=cfg, detector=detector)
    burst_keys = ("context_ratio", "burst_size", "burst_step_ms", "min_peak_gap_ms")
    times = pick_burst_peaks(
        scores, n, duration_ms, **{k: cfg[k] for k in burst_keys if k in cfg}
    )
    score_by_t = dict(scores)
    roi_count = int(cfg.get("roi_count", 2))
    # Map each selected timestamp to the nearest scored timestamp with an ROI.
    ranked_rois: list[tuple[float, int, tuple[int, int, int, int]]] = []
    if all_rois:
        roi_times = sorted(all_rois)
        for t in times:
            nearest = min(roi_times, key=lambda rt: abs(rt - t))
            if abs(nearest - t) <= 1000:
                ranked_rois.append((score_by_t.get(nearest, 0.0), t, all_rois[nearest]))
    ranked_rois.sort(key=lambda item: -item[0])
    chosen_rois = {t: box for _, t, box in ranked_rois[: max(0, roi_count)]}
    return times, chosen_rois, int((time.perf_counter() - start) * 1000)
