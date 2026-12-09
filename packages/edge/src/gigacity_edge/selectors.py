"""Frame selectors. They see only video pixels, timing, and optional query, never labels."""

import json
import math
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from gigacity_edge.frames import probe
from gigacity_edge.selector_adapter import (
    BBox,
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

SCAN_SIZE = (160, 90)
MOTION_V2_SCAN_SIZE = (320, 180)

GENERIC_PROMPTS = (
    "a traffic accident",
    "a car crash on the road",
    "vehicles colliding at an intersection",
)


def uniform(duration_ms: int, n: int) -> list[int]:
    """n times at the centers of n equal segments of [0, duration_ms)."""
    if n <= 0 or duration_ms <= 0:
        return []
    times = sorted({int((i + 0.5) * duration_ms / n) for i in range(n)})
    return [t for t in times if 0 <= t < duration_ms]


def motion_scores(path: str | Path, scan_fps: float = 4.0) -> list[tuple[int, float]]:
    """(time_ms, mean absolute difference vs the previous scanned frame)."""
    duration_ms, fps, count = probe(path)
    step = max(1, round(fps / scan_fps))
    cap = cv2.VideoCapture(str(path))
    scores: list[tuple[int, float]] = []
    previous = None
    try:
        for index in range(count):
            if not cap.grab():
                break
            if index % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            gray = cv2.cvtColor(cv2.resize(frame, SCAN_SIZE), cv2.COLOR_BGR2GRAY)
            gray = gray.astype(np.float32)
            time_ms = min(int(index * 1000 / fps), duration_ms - 1)
            if previous is not None:
                scores.append((time_ms, float(np.mean(np.abs(gray - previous)))))
            previous = gray
    finally:
        cap.release()
    return scores


def pick_peaks(scores: list[tuple[int, float]], n: int, duration_ms: int) -> list[int]:
    """Top-n times by score with non-max suppression, padded with uniform times."""
    if n <= 0 or duration_ms <= 0:
        return []
    min_gap = duration_ms / (2 * n) if n else 0
    chosen: list[int] = []
    for time_ms, _ in sorted(scores, key=lambda item: (-item[1], item[0])):
        if len(chosen) == n:
            break
        if all(abs(time_ms - other) >= min_gap for other in chosen):
            chosen.append(time_ms)
    for time_ms in uniform(duration_ms, n * 4):
        if len(chosen) == n:
            break
        if all(abs(time_ms - other) >= min_gap / 2 for other in chosen):
            chosen.append(time_ms)
    for time_ms in uniform(duration_ms, n * 16):
        if len(chosen) == n:
            break
        if time_ms not in chosen:
            chosen.append(time_ms)
    return sorted(t for t in set(chosen) if 0 <= t < duration_ms)


def pick_burst_peaks(
    scores: list[tuple[int, float]],
    n: int,
    duration_ms: int,
    *,
    context_ratio: float = 0.25,
    burst_size: int = 3,
    burst_step_ms: int = 400,
    min_peak_gap_ms: float | None = None,
) -> list[int]:
    """Reserve global context frames and place tight before/impact/after bursts on peaks."""
    if n <= 0 or duration_ms <= 0:
        return []
    if n <= 2 or not scores:
        return uniform(duration_ms, n)

    context_ratio = min(max(float(context_ratio), 0.0), 0.75)
    burst_size = max(1, int(burst_size))
    burst_step_ms = max(50, int(burst_step_ms))

    n_context = min(n, round(n * context_ratio))
    chosen: set[int] = set(uniform(duration_ms, n_context)) if n_context > 0 else set()

    if min_peak_gap_ms is None:
        min_peak_gap_ms = max(
            float(burst_size * burst_step_ms),
            duration_ms / max(n, 4),
        )

    # Symmetric offsets around peak: e.g. burst_size=3 -> [-step, 0, +step].
    half = burst_size // 2
    offsets = [(i - half) * burst_step_ms for i in range(burst_size)]
    peak_centers: list[int] = []

    for time_ms, _ in sorted(scores, key=lambda item: (-item[1], item[0])):
        if len(chosen) >= n:
            break
        if any(abs(time_ms - c) < min_peak_gap_ms for c in peak_centers):
            continue
        peak_centers.append(time_ms)
        for offset in offsets:
            if len(chosen) >= n:
                break
            candidate = min(max(int(time_ms + offset), 0), duration_ms - 1)
            chosen.add(candidate)

    # Pad with next-best scored timestamps, then uniform timestamps if still short.
    for time_ms, _ in sorted(scores, key=lambda item: (-item[1], item[0])):
        if len(chosen) >= n:
            break
        candidate = min(max(int(time_ms), 0), duration_ms - 1)
        chosen.add(candidate)

    for mult in (4, 16, 64):
        if len(chosen) >= n:
            break
        for time_ms in uniform(duration_ms, n * mult):
            if len(chosen) >= n:
                break
            chosen.add(time_ms)

    return sorted(t for t in chosen if 0 <= t < duration_ms)[:n]


def motion_v2_scores(
    path: str | Path,
    *,
    scan_fps: float = 4.0,
    scan_width: int = MOTION_V2_SCAN_SIZE[0],
    scan_height: int = MOTION_V2_SCAN_SIZE[1],
    grid_rows: int = 4,
    grid_cols: int = 4,
    top_k_cells: int = 2,
    cut_cell_threshold: float = 25.0,
    cut_cell_fraction: float = 0.75,
) -> list[tuple[int, float]]:
    """Localized grid-max foreground motion with whole-frame scene-cut filtering.

    Splits each frame diff into an R x C spatial grid, rejects frames where nearly
    every cell jumps at once (scene cuts / exposure flashes), and scores the excess
    energy of the top-k active cells above the frame's median cell motion.
    """
    duration_ms, fps, count = probe(path)
    step = max(1, round(fps / scan_fps))
    rows = max(1, int(grid_rows))
    cols = max(1, int(grid_cols))
    width = max(cols, (int(scan_width) // cols) * cols)
    height = max(rows, (int(scan_height) // rows) * rows)
    k = min(max(1, int(top_k_cells)), rows * cols)

    cap = cv2.VideoCapture(str(path))
    scores: list[tuple[int, float]] = []
    previous: np.ndarray | None = None
    try:
        for index in range(count):
            if not cap.grab():
                break
            if index % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            gray = cv2.cvtColor(cv2.resize(frame, (width, height)), cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
            time_ms = min(int(index * 1000 / fps), duration_ms - 1)
            if previous is not None:
                diff = np.abs(gray - previous)
                cells = diff.reshape(rows, height // rows, cols, width // cols).mean(
                    axis=(1, 3)
                )
                flat = cells.ravel()
                # Reject whole-frame cuts / exposure flashes where most cells spike.
                active_fraction = float(np.mean(flat >= cut_cell_threshold))
                if active_fraction >= cut_cell_fraction:
                    score = 0.0
                else:
                    top_mean = float(np.mean(np.sort(flat)[-k:]))
                    bg_median = float(np.median(flat))
                    score = max(0.0, top_mean - bg_median)
                scores.append((time_ms, score))
            previous = gray
    finally:
        cap.release()
    return scores


def score_packet_frames(
    frames: list[dict[str, Any]],
    duration_ms: int,
    *,
    window_frames: int = 25,
) -> list[tuple[int, float]]:
    """Compute local P/B-frame packet-size spike ratios from ffprobe frame records."""
    parsed: list[tuple[int, str, int]] = []
    for item in frames:
        ts_raw = item.get("best_effort_timestamp_time") or item.get("pts_time")
        size_raw = item.get("pkt_size")
        pict_type = str(item.get("pict_type") or "").upper()
        if ts_raw is None or size_raw is None:
            continue
        try:
            time_ms = min(max(round(float(ts_raw) * 1000), 0), duration_ms - 1)
            pkt_size = int(size_raw)
        except (TypeError, ValueError):
            continue
        parsed.append((time_ms, pict_type, pkt_size))

    # Prefer non-I frames (P/B residuals track inter-frame motion); fall back if all I.
    inter = [(t, s) for t, p, s in parsed if p != "I"]
    series = inter if len(inter) >= 4 else [(t, s) for t, _, s in parsed]
    if not series:
        return []

    sizes = np.array([s for _, s in series], dtype=np.float64)
    half = max(1, int(window_frames) // 2)
    scores: list[tuple[int, float]] = []
    for idx, (time_ms, size) in enumerate(series):
        lo = max(0, idx - half)
        hi = min(len(sizes), idx + half + 1)
        baseline = float(np.median(sizes[lo:hi]))
        ratio = float(size) / max(baseline, 1.0)
        scores.append((time_ms, max(0.0, ratio - 1.0)))
    return scores


def codec_pkt_scores(
    path: str | Path,
    *,
    window_frames: int = 25,
) -> list[tuple[int, float]]:
    """CodecSight-inspired compressed-domain scoring via ffprobe P-frame pkt_size."""
    duration_ms, _, _ = probe(path)
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pts_time,best_effort_timestamp_time,pict_type,pkt_size",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(out.stdout or "{}")
    return score_packet_frames(
        payload.get("frames") or [],
        duration_ms,
        window_frames=window_frames,
    )


def clip_scores(
    path: str | Path, texts: list[str], scan_fps: float = 2.0, scorer=None
) -> list[tuple[int, float]]:
    """(time_ms, max cosine similarity to any text) for frames scanned at scan_fps."""
    if scorer is None:
        from gigacity_edge.clip import get_scorer

        scorer = get_scorer()
    duration_ms, fps, count = probe(path)
    step = max(1, round(fps / scan_fps))
    times: list[int] = []
    frames: list[np.ndarray] = []
    cap = cv2.VideoCapture(str(path))
    try:
        for index in range(count):
            if not cap.grab():
                break
            if index % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            times.append(min(int(index * 1000 / fps), duration_ms - 1))
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        return []
    similarity = scorer.encode_images(frames) @ scorer.encode_text(list(texts)).T
    return list(zip(times, similarity.max(axis=1).astype(float).tolist()))


def _robust_normalize(values: np.ndarray) -> np.ndarray:
    """Robustly map an arbitrary 1-D score curve into [0, 1]."""
    if len(values) == 0:
        return values
    median = float(np.median(values))
    q75, q25 = np.percentile(values, [75, 25])
    scale = float(q75 - q25)
    if scale < 1e-6:
        scale = float(np.std(values))
    if scale < 1e-6:
        return np.zeros_like(values, dtype=np.float64)
    z = np.clip((values - median) / scale, -3.0, 6.0)
    lo, hi = float(z.min()), float(z.max())
    if hi - lo < 1e-6:
        return np.zeros_like(values, dtype=np.float64)
    return (z - lo) / (hi - lo)


def fuse_score_curves(
    curve_a: list[tuple[int, float]],
    curve_b: list[tuple[int, float]],
    duration_ms: int,
    *,
    alpha: float = 0.5,
    grid_fps: float = 4.0,
) -> list[tuple[int, float]]:
    """Interpolate two (time_ms, score) curves onto a shared grid and fuse them."""
    if not curve_a and not curve_b:
        return []
    if not curve_a:
        return list(curve_b)
    if not curve_b:
        return list(curve_a)

    step_ms = max(50, round(1000.0 / max(grid_fps, 0.5)))
    n_grid = max(2, math.ceil(duration_ms / step_ms))
    grid = np.linspace(0, max(duration_ms - 1, 0), n_grid)

    def interp_norm(curve: list[tuple[int, float]]) -> np.ndarray:
        ordered = sorted(curve, key=lambda pair: pair[0])
        xs = np.array([t for t, _ in ordered], dtype=np.float64)
        ys = np.array([s for _, s in ordered], dtype=np.float64)
        sampled = np.interp(grid, xs, ys)
        return _robust_normalize(sampled)

    na = interp_norm(curve_a)
    nb = interp_norm(curve_b)
    weight = min(max(float(alpha), 0.0), 1.0)
    fused = weight * na + (1.0 - weight) * nb
    return [(round(t), float(s)) for t, s in zip(grid, fused, strict=True)]


def clip(
    path: str | Path,
    n: int,
    duration_ms: int,
    query: str | None = None,
    scan_fps: float = 2.0,
    scorer=None,
) -> tuple[list[int], int]:
    """CLIP text-frame relevance selection, using the same peak picking as motion."""
    start = time.perf_counter()
    texts = [query] if query else list(GENERIC_PROMPTS)
    scores = clip_scores(path, texts, scan_fps, scorer)
    times = pick_peaks(scores, n, duration_ms)
    return times, int((time.perf_counter() - start) * 1000)


def motion(
    path: str | Path, n: int, duration_ms: int, scan_fps: float = 4.0
) -> tuple[list[int], int]:
    """Motion/scene-change selection. Returns (times_ms, select_ms)."""
    start = time.perf_counter()
    times = pick_peaks(motion_scores(path, scan_fps), n, duration_ms)
    return times, int((time.perf_counter() - start) * 1000)


def _burst_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("context_ratio", "burst_size", "burst_step_ms", "min_peak_gap_ms")
    return {k: config[k] for k in keys if k in config}


def motion_v2(
    path: str | Path,
    n: int,
    duration_ms: int,
    config: Mapping[str, Any] | None = None,
) -> tuple[list[int], int]:
    """Grid-max localized motion with cut filtering and burst-around-peak selection."""
    cfg = config or {}
    start = time.perf_counter()
    score_keys = (
        "scan_fps",
        "scan_width",
        "scan_height",
        "grid_rows",
        "grid_cols",
        "top_k_cells",
        "cut_cell_threshold",
        "cut_cell_fraction",
    )
    scores = motion_v2_scores(path, **{k: cfg[k] for k in score_keys if k in cfg})
    times = pick_burst_peaks(scores, n, duration_ms, **_burst_kwargs(cfg))
    return times, int((time.perf_counter() - start) * 1000)


def codec_pkt(
    path: str | Path,
    n: int,
    duration_ms: int,
    config: Mapping[str, Any] | None = None,
) -> tuple[list[int], int]:
    """Compressed-domain ffprobe P-frame packet-size spike selector."""
    cfg = config or {}
    start = time.perf_counter()
    scores = codec_pkt_scores(
        path,
        window_frames=int(cfg.get("window_frames", 25)),
    )
    times = pick_burst_peaks(scores, n, duration_ms, **_burst_kwargs(cfg))
    return times, int((time.perf_counter() - start) * 1000)


def fusion_scores(
    path: str | Path,
    duration_ms: int,
    *,
    secondary: str = "motion-v2",
    config: Mapping[str, Any] | None = None,
) -> list[tuple[int, float]]:
    """Compute fused CLIP-generic + secondary score curve on a shared grid."""
    cfg = config or {}
    clip_curve = clip_scores(
        path,
        list(GENERIC_PROMPTS),
        scan_fps=float(cfg.get("clip_scan_fps", 2.0)),
    )
    sec_selector = get_selector(secondary)
    if not isinstance(sec_selector, ScoredFrameSelector):
        raise TypeError(f"unsupported fusion secondary: {secondary}")
    sec_ctx = SelectionContext(
        video_path=Path(path),
        duration_ms=duration_ms,
        budget=1,
        params=cfg,
    )
    sec_curve = sec_selector.score(sec_ctx)
    return fuse_score_curves(
        clip_curve,
        sec_curve,
        duration_ms,
        alpha=float(cfg.get("alpha", 0.5)),
        grid_fps=float(cfg.get("grid_fps", 4.0)),
    )


def fusion(
    path: str | Path,
    n: int,
    duration_ms: int,
    *,
    secondary: str = "motion-v2",
    config: Mapping[str, Any] | None = None,
) -> tuple[list[int], int]:
    """Fuse CLIP-generic semantic scores with a scored secondary selector."""
    cfg = config or {}
    start = time.perf_counter()
    fused = fusion_scores(path, duration_ms, secondary=secondary, config=cfg)
    times = pick_burst_peaks(fused, n, duration_ms, **_burst_kwargs(cfg))
    return times, int((time.perf_counter() - start) * 1000)


def select(
    name: str,
    path: str | Path,
    n: int,
    duration_ms: int,
    query: str | None = None,
    config: Mapping[str, Any] | None = None,
) -> tuple[list[int], int]:
    """Dispatch by selector name through the registry. Returns (times_ms, select_ms).

    ``query`` is passed to every selector via ``SelectionContext``; query-agnostic
    selectors ignore it.
    """
    result = select_frames(name, path, n, duration_ms, query=query, params=config)
    return result.timestamps_ms, result.select_ms


SELECTORS = list_selectors()


__all__ = [
    "GENERIC_PROMPTS",
    "MOTION_V2_SCAN_SIZE",
    "SCAN_SIZE",
    "SELECTORS",
    "BBox",
    "FrameSelector",
    "ScoredFrameSelector",
    "SelectionContext",
    "SelectionResult",
    "clip",
    "clip_scores",
    "codec_pkt",
    "codec_pkt_scores",
    "fuse_score_curves",
    "fusion",
    "fusion_scores",
    "get_selector",
    "list_selectors",
    "motion",
    "motion_scores",
    "motion_v2",
    "motion_v2_scores",
    "pick_burst_peaks",
    "pick_peaks",
    "register_selector",
    "score_packet_frames",
    "select",
    "select_frames",
    "uniform",
    "unregister_selector",
]
