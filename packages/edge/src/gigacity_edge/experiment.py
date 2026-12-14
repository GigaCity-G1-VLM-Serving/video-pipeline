"""Portable, YAML/JSON config-driven experiment runner for GigaCity A/B edge sweeps.

Zero hardcoded paths, URLs, credentials, or thresholds. Supports:
- All registered selectors (`uniform`, `motion`, `clip-generic`, `motion-v2`,
  `codec-pkt`, `yolo-interact`, `yolo-interact-roi`, `fusion-clip-motion`,
  `fusion-clip-yolo`).
- EcoFrame-inspired two-stage confidence-gated adaptive frame budgeting.
- Local CPU frame pre-computation and caching (`--cache-frames` or `cache_dir`) so
  GPU pods spend time only on inference.
- Clean sharding (`--shard-index` / `--shard-count`) to parallelize sweeps across
  multiple GPU pods.
- Both `direct_vllm` (`/v1/chat/completions`) and `central_api` (`POST /v1/infer`)
  endpoint modes.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal
from urllib.error import HTTPError, URLError

import yaml
from pydantic import BaseModel, ConfigDict, Field

from gigacity_contracts import InferenceRequest, SelectedFrame, WindowMetadata
from gigacity_edge.adaptive import AdaptiveConfig, combine_stage_rows, should_escalate
from gigacity_edge.client import now_ms, post_request
from gigacity_edge.frames import (
    JPEG_QUALITY,
    MAX_SIDE,
    PATCH,
    data_uri,
    encode_jpeg,
    probe,
    read_frames_at,
)
from gigacity_edge.selectors import get_selector, select_frames
from gigacity_edge.standins.vllm_shim import (
    build_chat_request,
    call_vllm,
    parse_answer,
    yes_probability,
)
from gigacity_edge.yolo_selector import crop_roi

CSV_FIELDS = (
    "case_id",
    "video_id",
    "arm",
    "selector",
    "model",
    "frames",
    "dimensions",
    "jpeg_bytes",
    "json_bytes",
    "prompt_tokens",
    "round_trip_ms",
    "select_ms",
    "status",
    "yes_probability",
    "answer",
    "answer_text",
    "stage2_escalated",
)

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_RE.sub(
            lambda m: os.environ.get(
                m.group(1), m.group(2) if m.group(2) is not None else ""
            ),
            value,
        )
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    return value


class DatasetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions_path: Path
    labels_path: Path | None = None
    limit_videos: int | None = Field(default=None, ge=1)


class EndpointConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["direct_vllm", "central_api"] = "direct_vllm"
    base_url: str = Field(min_length=1)
    api_key_env: str = "VLLM_API_KEY"
    model: str = Field(min_length=1)
    prompt_variant: Literal["v1", "v2-context", "v3-careful"] = "v1"
    concurrency: int = Field(default=6, ge=1)
    timeout_s: float = Field(default=120.0, gt=0)


class PreprocessingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_image_side: int = Field(default=MAX_SIDE, ge=PATCH)
    jpeg_quality: int = Field(default=JPEG_QUALITY, ge=1, le=100)
    resize: bool = True


class AdaptiveArmSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    initial_budget: int = Field(default=8, ge=1)
    escalated_budget: int = Field(default=32, ge=2)
    low_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    high_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    escalate_on_missing_prob: bool = True


class ArmConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    selector: str = Field(min_length=1)
    budget: int | None = Field(default=None, ge=1)
    roi_zoom: bool = False
    selector_params: dict[str, Any] = Field(default_factory=dict)
    adaptive: AdaptiveArmSpec | None = None

    def validate_arm(self) -> None:
        try:
            get_selector(self.selector)
        except ValueError:
            raise ValueError(
                f"unknown selector {self.selector!r} in arm {self.name!r}"
            ) from None
        if self.adaptive is None and self.budget is None:
            raise ValueError(f"arm {self.name!r} requires either budget or adaptive")


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_name: str = Field(min_length=1)
    dataset: DatasetConfig
    endpoint: EndpointConfig
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    arms: list[ArmConfig] = Field(min_length=1)
    output_dir: Path
    frame_cache_dir: Path | None = None

    def model_post_init(self, context: Any, /) -> None:
        names = [a.name for a in self.arms]
        if len(set(names)) != len(names):
            raise ValueError("arm names must be unique")
        for arm in self.arms:
            arm.validate_arm()


def load_config(path: Path) -> ExperimentConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    expanded = _expand_env(raw)
    return ExperimentConfig.model_validate(expanded)


def _resize_to_cap(image, max_side: int):
    import cv2

    height, width = image.shape[:2]
    scale = min(max_side / width, max_side / height, 1.0)
    w = max(PATCH, round(width * scale) // PATCH * PATCH)
    h = max(PATCH, round(height * scale) // PATCH * PATCH)
    if (w, h) == (width, height):
        return image
    return cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)


def _encode_selected(
    time_ms: int,
    image,
    prep: PreprocessingConfig,
) -> SelectedFrame:
    processed = _resize_to_cap(image, prep.max_image_side) if prep.resize else image
    data = encode_jpeg(processed, quality=prep.jpeg_quality)
    return SelectedFrame(
        capture_ms=time_ms,
        codec="jpeg",
        width=processed.shape[1],
        height=processed.shape[0],
        byte_count=len(data),
        data_ref=data_uri(data),
    )


def _resolve_selector_name(selector: str, *, roi_zoom: bool) -> str:
    if roi_zoom and selector == "yolo-interact":
        return "yolo-interact-roi"
    return selector


def _cache_key(
    video_path: Path,
    selector: str,
    budget: int,
    roi_zoom: bool,
    selector_params: dict[str, Any],
    prep: PreprocessingConfig,
    *,
    query: str | None = None,
) -> str:
    payload: dict[str, Any] = {
        "video": str(video_path.resolve()),
        "selector": selector,
        "budget": budget,
        "roi_zoom": roi_zoom,
        "params": selector_params,
        "prep": prep.model_dump(),
    }
    if query is not None:
        payload["query"] = query
    blob = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def prepare_encoded_frames(
    video_path: Path,
    selector: str,
    budget: int,
    *,
    roi_zoom: bool,
    selector_params: dict[str, Any],
    prep: PreprocessingConfig,
    cache_dir: Path | None = None,
    query: str | None = None,
) -> tuple[int, list[SelectedFrame], int]:
    """Select, decode, resize, and JPEG-encode frames, with optional disk caching."""
    eff_selector = _resolve_selector_name(selector, roi_zoom=roi_zoom)
    adapter = get_selector(eff_selector)
    effective_query = query if adapter.uses_query else None

    cache_file = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / (
            _cache_key(
                video_path,
                eff_selector,
                budget,
                roi_zoom,
                selector_params,
                prep,
                query=effective_query,
            )
            + ".json"
        )
        if cache_file.is_file():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            return (
                int(cached["duration_ms"]),
                [SelectedFrame.model_validate(f) for f in cached["frames"]],
                int(cached["select_ms"]),
            )

    duration_ms, _, total_frames = probe(video_path)
    effective_budget = min(total_frames, budget)
    selection = select_frames(
        eff_selector,
        video_path,
        effective_budget,
        duration_ms,
        query=effective_query,
        params=selector_params,
    )
    times = selection.timestamps_ms
    rois = selection.rois
    select_ms = selection.select_ms

    images = read_frames_at(video_path, times)
    encoded: list[SelectedFrame] = []
    for idx, (t, img) in enumerate(zip(times, images, strict=True)):
        encoded.append(_encode_selected(t, img, prep))
        if t in rois:
            # Stamp ROI crop at t+1 ms (strictly increasing, inside [start, end)) when room allows.
            next_t = times[idx + 1] if idx + 1 < len(times) else duration_ms
            crop_t = t + 1
            if crop_t < next_t and crop_t < duration_ms:
                encoded.append(_encode_selected(crop_t, crop_roi(img, rois[t]), prep))

    if cache_file is not None:
        cache_file.write_text(
            json.dumps(
                {
                    "duration_ms": duration_ms,
                    "select_ms": select_ms,
                    "frames": [f.model_dump() for f in encoded],
                }
            ),
            encoding="utf-8",
        )
    return duration_ms, encoded, select_ms


def _build_request(
    run_id: str,
    case: dict[str, Any],
    duration_ms: int,
    frames: list[SelectedFrame],
    selector_label: str,
) -> InferenceRequest:
    return InferenceRequest(
        run_id=run_id,
        window=WindowMetadata(
            window_id=f"{run_id}:{case['case_id']}:b{len(frames)}",
            camera_id="tad-cam",
            source_video_id=case["video_id"],
            start_ms=0,
            end_ms=duration_ms,
        ),
        frames=frames,
        total_bytes=sum(f.byte_count for f in frames),
        selector=selector_label,
        query=case["question"],
        sent_at_unix_ms=now_ms(),
    )


def _infer_one(
    request: InferenceRequest,
    case: dict[str, Any],
    arm_name: str,
    selector_label: str,
    select_ms: int,
    endpoint: EndpointConfig,
    api_key: str | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "case_id": case["case_id"],
        "video_id": case["video_id"],
        "arm": arm_name,
        "selector": selector_label,
        "model": endpoint.model,
        "frames": len(request.frames),
        "dimensions": f"{request.frames[0].width}x{request.frames[0].height}",
        "jpeg_bytes": request.total_bytes,
        "json_bytes": 0,
        "prompt_tokens": "",
        "round_trip_ms": 0,
        "select_ms": select_ms,
        "status": "",
        "yes_probability": "",
        "answer": "",
        "answer_text": "",
        "stage2_escalated": "0",
    }

    if endpoint.mode == "central_api":
        row["json_bytes"] = len(request.model_dump_json().encode())
        try:
            result, rtt = post_request(endpoint.base_url, request, endpoint.timeout_s)
            row.update(
                round_trip_ms=rtt,
                status=result.status,
                answer=result.answer or "",
                answer_text=result.answer_text or "",
                yes_probability=(
                    result.yes_probability if result.yes_probability is not None else ""
                ),
                prompt_tokens=(
                    result.prompt_tokens if result.prompt_tokens is not None else ""
                ),
            )
        except HTTPError as error:
            row["status"] = f"http_{error.code}"
        except (URLError, TimeoutError, OSError, ValueError) as error:
            row["status"] = type(error).__name__
        return row

    payload = build_chat_request(
        request,
        endpoint.model,
        variant=endpoint.prompt_variant,
        logprobs=True,
    )
    row["json_bytes"] = len(json.dumps(payload).encode())
    started = time.perf_counter()
    try:
        response = call_vllm(endpoint.base_url, api_key, payload, endpoint.timeout_s)
        answer_text = response["choices"][0]["message"]["content"]
        prob = yes_probability(response)
        row.update(
            status="completed",
            answer=parse_answer(answer_text),
            answer_text=answer_text,
            yes_probability=prob if prob is not None else "",
            prompt_tokens=(response.get("usage") or {}).get("prompt_tokens", ""),
        )
    except HTTPError as error:
        row["status"] = f"http_{error.code}"
    except (
        URLError,
        TimeoutError,
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
    ) as error:
        row["status"] = type(error).__name__
    row["round_trip_ms"] = round(1000 * (time.perf_counter() - started))
    return row


def run_experiment(
    config: ExperimentConfig,
    *,
    prepare_only: bool = False,
    shard_index: int = 0,
    shard_count: int = 1,
    overwrite: bool = False,
    resume: bool = False,
) -> Path | None:
    """Execute (or pre-cache frames for) all arms in `config`."""
    if not (0 <= shard_index < shard_count):
        raise ValueError("shard_index must satisfy 0 <= shard_index < shard_count")

    questions = json.loads(config.dataset.questions_path.read_text(encoding="utf-8"))
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in questions:
        by_video[row["video"]].append(row)

    videos = list(by_video.items())
    if config.dataset.limit_videos is not None:
        videos = videos[: config.dataset.limit_videos]
    videos = [v for i, v in enumerate(videos) if i % shard_count == shard_index]
    if not videos:
        raise ValueError("No videos selected for this shard/limit")

    # Pre-compute (and optionally disk-cache) frames for all (video, arm, budget, query) keys.
    prepared: dict[
        tuple[str, str, int, str | None], tuple[int, list[SelectedFrame], int]
    ] = {}
    for video_str, cases in videos:
        video_path = Path(video_str)
        for arm in config.arms:
            eff_selector = _resolve_selector_name(arm.selector, roi_zoom=arm.roi_zoom)
            per_question = get_selector(eff_selector).uses_query
            queries: list[str | None] = (
                [c["question"] for c in cases] if per_question else [None]
            )
            budgets = (
                [arm.adaptive.initial_budget, arm.adaptive.escalated_budget]
                if arm.adaptive is not None
                else [int(arm.budget or 16)]
            )
            for budget in budgets:
                for q in queries:
                    key = (video_str, arm.name, budget, q)
                    if key not in prepared:
                        prepared[key] = prepare_encoded_frames(
                            video_path,
                            arm.selector,
                            budget,
                            roi_zoom=arm.roi_zoom,
                            selector_params=arm.selector_params,
                            prep=config.preprocessing,
                            cache_dir=config.frame_cache_dir,
                            query=q,
                        )

    if prepare_only:
        print(
            f"Prepared & cached {len(prepared)} video-arm encodings across {len(videos)} videos."
        )
        return None

    config.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-shard{shard_index}of{shard_count}" if shard_count > 1 else ""
    out_csv = config.output_dir / f"{config.run_name}{suffix}.csv"
    api_key = os.environ.get(config.endpoint.api_key_env)

    # Save resolved config metadata (never writing API keys).
    meta_path = config.output_dir / f"{config.run_name}{suffix}.config.json"
    meta_path.write_text(config.model_dump_json(indent=2) + "\n", encoding="utf-8")

    def execute_case(task):
        video_str, case, arm = task
        eff_selector = _resolve_selector_name(arm.selector, roi_zoom=arm.roi_zoom)
        q_key = case["question"] if get_selector(eff_selector).uses_query else None
        if arm.adaptive is None:
            budget = int(arm.budget or 16)
            duration_ms, frames, select_ms = prepared[
                (video_str, arm.name, budget, q_key)
            ]
            req = _build_request(
                config.run_name, case, duration_ms, frames, arm.selector
            )
            return _infer_one(
                req, case, arm.name, arm.selector, select_ms, config.endpoint, api_key
            )

        spec = arm.adaptive
        acfg = AdaptiveConfig(
            initial_budget=spec.initial_budget,
            escalated_budget=spec.escalated_budget,
            low_threshold=spec.low_threshold,
            high_threshold=spec.high_threshold,
            escalate_on_missing_prob=spec.escalate_on_missing_prob,
        )
        dur1, frames1, sel1 = prepared[
            (video_str, arm.name, spec.initial_budget, q_key)
        ]
        req1 = _build_request(config.run_name, case, dur1, frames1, arm.selector)
        r1 = _infer_one(
            req1, case, arm.name, arm.selector, sel1, config.endpoint, api_key
        )
        raw_p = r1.get("yes_probability")
        prob = float(raw_p) if raw_p not in (None, "") else None
        r2 = None
        sel2 = 0
        if should_escalate(prob, acfg):
            dur2, frames2, sel2 = prepared[
                (video_str, arm.name, spec.escalated_budget, q_key)
            ]
            req2 = _build_request(config.run_name, case, dur2, frames2, arm.selector)
            r2 = _infer_one(
                req2, case, arm.name, arm.selector, sel2, config.endpoint, api_key
            )
        combined = combine_stage_rows(r1, r2, arm=arm.name)
        combined["selector"] = arm.selector
        combined["select_ms"] = sel1 + sel2
        return combined

    tasks = [
        (video_str, case, arm)
        for video_str, cases in videos
        for arm in config.arms
        for case in cases
    ]

    completed_keys: set[tuple[str, str]] = set()
    appending = False
    if resume and out_csv.is_file():
        with out_csv.open(newline="", encoding="utf-8") as existing:
            for prev in csv.DictReader(existing):
                if prev.get("status") == "completed":
                    completed_keys.add((prev["arm"], prev["case_id"]))
        before = len(tasks)
        tasks = [t for t in tasks if (t[2].name, t[1]["case_id"]) not in completed_keys]
        appending = True
        print(
            f"Resuming {out_csv}: {len(completed_keys)} completed, "
            f"{len(tasks)}/{before} remaining.",
            flush=True,
        )
        if not tasks:
            return out_csv

    mode = "a" if appending else ("w" if overwrite else "x")
    with (
        out_csv.open(mode, newline="", encoding="utf-8") as handle,
        ThreadPoolExecutor(max_workers=config.endpoint.concurrency) as pool,
    ):
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if not appending:
            writer.writeheader()
            handle.flush()
        for idx, row in enumerate(pool.map(execute_case, tasks), start=1):
            writer.writerow(row)
            handle.flush()
            if idx % 20 == 0 or idx == len(tasks):
                print(
                    f"[{idx}/{len(tasks)}] {row['case_id']} {row['arm']} "
                    f"frames={row['frames']} status={row['status']} "
                    f"p={row.get('yes_probability')}",
                    flush=True,
                )
    return out_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-completed (arm, case_id) rows in existing output CSV",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run_experiment(
        cfg,
        prepare_only=args.prepare_only,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
        overwrite=args.overwrite,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
