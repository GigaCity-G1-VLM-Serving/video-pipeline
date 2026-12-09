"""Unified FrameSelector adapter protocol and registry for edge frame selection.

Adding a new selector requires only implementing ``FrameSelector`` and calling
``register_selector(...)``. Callers (``experiment.py``, ``run.py``,
``analysis/capture.py``, ``analysis/inspect_frames.py``) dispatch solely through
this registry without selector-specific ``if/elif`` branches.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

BBox = tuple[int, int, int, int]
ScoreCurve = list[tuple[int, float]]


@dataclass(frozen=True)
class SelectionContext:
    """Inputs visible to every edge frame selector (never evaluation labels)."""

    video_path: Path
    duration_ms: int
    budget: int
    query: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SelectionResult:
    """Uniform output returned by every ``FrameSelector``."""

    timestamps_ms: list[int]
    select_ms: int
    rois: dict[int, BBox] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class FrameSelector(Protocol):
    """Adapter interface implemented by every edge frame selector."""

    name: str
    uses_query: bool

    def select(self, ctx: SelectionContext) -> SelectionResult:
        """Select up to ``ctx.budget`` frame timestamps (and optional ROIs)."""
        ...


@runtime_checkable
class ScoredFrameSelector(FrameSelector, Protocol):
    """Optional extension for selectors whose per-frame score curve can be cached.

    ``analysis/capture.py`` uses this to scan each video once and evaluate
    multiple frame budgets from the same score curve.
    """

    def score_cache_key(self, ctx: SelectionContext) -> tuple[Any, ...]:
        """Cache key identifying the underlying signal scan for ``ctx``."""
        ...

    def score(self, ctx: SelectionContext) -> ScoreCurve:
        """Compute ``(time_ms, score)`` samples across ``ctx.video_path``."""
        ...

    def pick_from_scores(self, scores: ScoreCurve, ctx: SelectionContext) -> list[int]:
        """Pick up to ``ctx.budget`` timestamps from precomputed ``scores``."""
        ...


class _UniformSelector:
    name = "uniform"
    uses_query = False

    def select(self, ctx: SelectionContext) -> SelectionResult:
        from gigacity_edge.selectors import uniform

        start = time.perf_counter()
        times = uniform(ctx.duration_ms, ctx.budget)
        return SelectionResult(
            timestamps_ms=times,
            select_ms=int((time.perf_counter() - start) * 1000),
        )


class _ScoredAdapter:
    """Wraps a ``(score_fn, pick_fn)`` pair into a ``ScoredFrameSelector``."""

    def __init__(
        self,
        name: str,
        *,
        uses_query: bool,
        score_fn: Callable[[SelectionContext], ScoreCurve],
        pick_fn: Callable[[ScoreCurve, SelectionContext], list[int]],
        cache_key_fn: Callable[[SelectionContext], tuple[Any, ...]] | None = None,
    ) -> None:
        self.name = name
        self.uses_query = uses_query
        self._score_fn = score_fn
        self._pick_fn = pick_fn
        self._cache_key_fn = cache_key_fn

    def score_cache_key(self, ctx: SelectionContext) -> tuple[Any, ...]:
        if self._cache_key_fn is not None:
            return self._cache_key_fn(ctx)
        query_key = ctx.query if self.uses_query else None
        return (self.name, ctx.video_path, query_key)

    def score(self, ctx: SelectionContext) -> ScoreCurve:
        return self._score_fn(ctx)

    def pick_from_scores(self, scores: ScoreCurve, ctx: SelectionContext) -> list[int]:
        return self._pick_fn(scores, ctx)

    def select(self, ctx: SelectionContext) -> SelectionResult:
        start = time.perf_counter()
        scores = self.score(ctx)
        times = self.pick_from_scores(scores, ctx)
        return SelectionResult(
            timestamps_ms=times,
            select_ms=int((time.perf_counter() - start) * 1000),
        )


class _ClipAdapter(_ScoredAdapter):
    """CLIP adapter that delegates ``select`` through ``selectors.clip``."""

    def select(self, ctx: SelectionContext) -> SelectionResult:
        from gigacity_edge import selectors as sel

        query = ctx.query if self.uses_query else None
        scan_fps = float(ctx.params.get("scan_fps", 2.0))
        times, select_ms = sel.clip(
            ctx.video_path, ctx.budget, ctx.duration_ms, query, scan_fps=scan_fps
        )
        return SelectionResult(timestamps_ms=times, select_ms=select_ms)


class _FusionAdapter(_ScoredAdapter):
    """Score-fusing adapter exposing its component selectors for curve reuse."""

    def __init__(
        self,
        name: str,
        *,
        secondary: str,
        pick_fn: Callable[[ScoreCurve, SelectionContext], list[int]],
    ) -> None:
        self.component_selectors: tuple[str, str] = ("clip-generic", secondary)
        self._secondary = secondary
        super().__init__(
            name,
            uses_query=False,
            score_fn=self._score_from_scratch,
            pick_fn=pick_fn,
        )

    def _score_from_scratch(self, ctx: SelectionContext) -> ScoreCurve:
        from gigacity_edge import selectors as sel

        return sel.fusion_scores(
            ctx.video_path,
            ctx.duration_ms,
            secondary=self._secondary,
            config=ctx.params,
        )

    def fuse_component_scores(
        self, curves: tuple[ScoreCurve, ScoreCurve], ctx: SelectionContext
    ) -> ScoreCurve:
        from gigacity_edge import selectors as sel

        return sel.fuse_score_curves(
            curves[0],
            curves[1],
            ctx.duration_ms,
            alpha=float(ctx.params.get("alpha", 0.5)),
            grid_fps=float(ctx.params.get("grid_fps", 4.0)),
        )


class _YoloInteractRoiSelector:
    """YOLO interaction selector that reserves budget slots for zoomed ROI crops."""

    name = "yolo-interact-roi"
    uses_query = False

    def select(self, ctx: SelectionContext) -> SelectionResult:
        from gigacity_edge.yolo_selector import yolo_interact_with_rois

        roi_count = min(
            int(ctx.params.get("roi_count", max(1, ctx.budget // 4))),
            max(0, ctx.budget - 2),
        )
        base_count = max(1, ctx.budget - roi_count)
        times, rois, select_ms = yolo_interact_with_rois(
            ctx.video_path,
            base_count,
            ctx.duration_ms,
            config={**ctx.params, "roi_count": roi_count},
        )
        return SelectionResult(
            timestamps_ms=times,
            select_ms=select_ms,
            rois=rois,
            metadata={"roi_count": len(rois)},
        )


_REGISTRY: dict[str, FrameSelector] = {}
_BUILTINS_LOADED = False


def register_selector(
    selector: FrameSelector, *, replace: bool = False
) -> FrameSelector:
    """Register a ``FrameSelector`` instance by ``selector.name``."""
    _ensure_builtins()
    if not isinstance(selector, FrameSelector):
        raise TypeError("selector must implement the FrameSelector protocol")
    if not selector.name or not selector.name.strip():
        raise ValueError("selector name must not be blank")
    if selector.name in _REGISTRY and not replace:
        raise ValueError(f"selector already registered: {selector.name!r}")
    _REGISTRY[selector.name] = selector
    return selector


def unregister_selector(name: str) -> None:
    """Remove a selector from the registry (primarily for test isolation)."""
    _ensure_builtins()
    _REGISTRY.pop(name, None)


def get_selector(name: str) -> FrameSelector:
    """Look up a registered ``FrameSelector`` by name."""
    _ensure_builtins()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown selector: {name}") from None


def list_selectors() -> tuple[str, ...]:
    """Return all registered selector names in registration order."""
    _ensure_builtins()
    return tuple(_REGISTRY)


def select_frames(
    name: str,
    video_path: str | Path,
    budget: int,
    duration_ms: int,
    *,
    query: str | None = None,
    params: Mapping[str, Any] | None = None,
) -> SelectionResult:
    """Convenience helper: dispatch ``name`` through the registry."""
    selector = get_selector(name)
    ctx = SelectionContext(
        video_path=Path(video_path),
        duration_ms=duration_ms,
        budget=budget,
        query=query,
        params=params or {},
    )
    return selector.select(ctx)


def _ensure_builtins() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return

    from gigacity_edge import selectors as sel

    def _burst_pick(scores: ScoreCurve, ctx: SelectionContext) -> list[int]:
        keys = ("context_ratio", "burst_size", "burst_step_ms", "min_peak_gap_ms")
        kwargs = {k: ctx.params[k] for k in keys if k in ctx.params}
        return sel.pick_burst_peaks(scores, ctx.budget, ctx.duration_ms, **kwargs)

    def _peak_pick(scores: ScoreCurve, ctx: SelectionContext) -> list[int]:
        return sel.pick_peaks(scores, ctx.budget, ctx.duration_ms)

    def _motion_v2_score(ctx: SelectionContext) -> ScoreCurve:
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
        kwargs = {k: ctx.params[k] for k in score_keys if k in ctx.params}
        return sel.motion_v2_scores(ctx.video_path, **kwargs)

    def _clip_texts(ctx: SelectionContext, *, use_query: bool) -> list[str]:
        if use_query and ctx.query:
            return [ctx.query]
        return list(sel.GENERIC_PROMPTS)

    def _yolo_score(ctx: SelectionContext) -> ScoreCurve:
        from gigacity_edge.yolo_selector import yolo_interact_scores

        scores, _ = yolo_interact_scores(ctx.video_path, config=ctx.params)
        return scores

    builtins: list[FrameSelector] = [
        _UniformSelector(),
        _ScoredAdapter(
            "motion",
            uses_query=False,
            score_fn=lambda ctx: sel.motion_scores(
                ctx.video_path, scan_fps=float(ctx.params.get("scan_fps", 4.0))
            ),
            pick_fn=_peak_pick,
        ),
        _ClipAdapter(
            "clip",
            uses_query=True,
            score_fn=lambda ctx: sel.clip_scores(
                ctx.video_path,
                _clip_texts(ctx, use_query=True),
                scan_fps=float(ctx.params.get("scan_fps", 2.0)),
            ),
            pick_fn=_peak_pick,
            cache_key_fn=lambda ctx: (
                "clip",
                ctx.video_path,
                tuple(_clip_texts(ctx, use_query=True)),
            ),
        ),
        _ClipAdapter(
            "clip-generic",
            uses_query=False,
            score_fn=lambda ctx: sel.clip_scores(
                ctx.video_path,
                list(sel.GENERIC_PROMPTS),
                scan_fps=float(ctx.params.get("scan_fps", 2.0)),
            ),
            pick_fn=_peak_pick,
            cache_key_fn=lambda ctx: ("clip", ctx.video_path, sel.GENERIC_PROMPTS),
        ),
        _ScoredAdapter(
            "motion-v2",
            uses_query=False,
            score_fn=_motion_v2_score,
            pick_fn=_burst_pick,
        ),
        _ScoredAdapter(
            "codec-pkt",
            uses_query=False,
            score_fn=lambda ctx: sel.codec_pkt_scores(
                ctx.video_path,
                window_frames=int(ctx.params.get("window_frames", 25)),
            ),
            pick_fn=_burst_pick,
        ),
        _ScoredAdapter(
            "yolo-interact",
            uses_query=False,
            score_fn=_yolo_score,
            pick_fn=_burst_pick,
        ),
        _YoloInteractRoiSelector(),
        _FusionAdapter(
            "fusion-clip-motion",
            secondary="motion-v2",
            pick_fn=_burst_pick,
        ),
        _FusionAdapter(
            "fusion-clip-yolo",
            secondary="yolo-interact",
            pick_fn=_burst_pick,
        ),
    ]
    for item in builtins:
        _REGISTRY[item.name] = item
    _BUILTINS_LOADED = True
