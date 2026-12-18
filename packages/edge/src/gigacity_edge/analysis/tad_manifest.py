"""Build clean, leak-free TAD-benchmark manifests (dev, eval, and crash-vs-normal).

Reads extracted TAD videos plus TAR annotations (`bcq.json` and optionally
`temporal_localization.json`). Always writes questions and offline labels to
separate files so selection and inference never see ground-truth answers.
"""

import argparse
import hashlib
import json
import statistics
import zipfile
from collections import Counter
from pathlib import Path

import cv2

from gigacity_edge.analysis.capture import load_intervals
from gigacity_edge.frames import probe
from gigacity_edge.pilot import questions_for, strip_answer_suffix
from gigacity_edge.standins.vllm_shim import DEFAULT_QUERY

TAD_PREFIX = "TAD-benchmark/"


def extract_archive(archive: Path, out_dir: Path) -> int:
    """Safely extract `.mp4` entries from a zip archive into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir.resolve()
    extracted = 0
    with zipfile.ZipFile(archive) as handle:
        for info in handle.infolist():
            if not info.filename.endswith(".mp4"):
                continue
            target = (out_dir / info.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"unsafe zip member path: {info.filename}")
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with handle.open(info) as src, target.open("wb") as dst:
                while chunk := src.read(1024 * 1024):
                    dst.write(chunk)
            extracted += 1
    return extracted


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video_meta(path: Path) -> dict | None:
    """Return duration, fps, dimensions, and sha256, or None if unreadable."""
    try:
        duration_ms, fps, count = probe(path)
    except ValueError:
        return None
    cap = cv2.VideoCapture(str(path))
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    if width <= 0 or height <= 0:
        return None
    return {
        "duration_ms": duration_ms,
        "duration_s": round(duration_ms / 1000, 3),
        "fps": round(fps, 3),
        "frame_count": count,
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}",
        "sha256": file_sha256(path),
    }


def is_accident_path(video_id: str) -> bool:
    return "/accident" in video_id.lower()


def is_normal_path(video_id: str) -> bool:
    return "/normal/" in video_id.lower()


def _manifest_video_path(path: Path, *, base_dir: Path | None = None) -> str:
    """Return a portable POSIX path relative to ``base_dir`` (or CWD) when possible."""
    if base_dir is None and not path.is_absolute():
        return path.as_posix()
    root = (base_dir or Path.cwd()).resolve()
    for candidate in (path, path.resolve()):
        if candidate.is_absolute() and candidate.is_relative_to(root):
            return candidate.relative_to(root).as_posix()
    return path.as_posix()


def _write_split(
    out: Path, name: str, questions: list[dict], labels: list[dict]
) -> None:
    (out / f"{name}_questions.json").write_text(
        json.dumps(questions, indent=2) + "\n", encoding="utf-8"
    )
    (out / f"{name}_labels.json").write_text(
        json.dumps(labels, indent=2) + "\n", encoding="utf-8"
    )


def build_manifests(
    *,
    video_root: Path,
    annotations_path: Path,
    shortlist_path: Path | None,
    temporal_path: Path | None,
    out_dir: Path,
    max_duration_s: float = 300.0,
    path_base: Path | None = None,
) -> dict:
    """Scan extracted TAD clips and emit dev, eval, and crash_vs_normal splits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bcq_items = json.loads(annotations_path.read_text(encoding="utf-8"))["items"]
    intervals = (
        load_intervals(temporal_path)
        if temporal_path and temporal_path.is_file()
        else {}
    )

    bcq_answers: dict[str, set[str]] = {}
    for item in bcq_items:
        vid = item["video_id"]
        if vid.startswith(TAD_PREFIX):
            bcq_answers.setdefault(vid, set()).add(item["answer"])

    shortlist_entries: list[dict] = []
    if shortlist_path and shortlist_path.is_file():
        shortlist_entries = json.loads(shortlist_path.read_text(encoding="utf-8"))
    shortlist_ids = {entry["video_id"] for entry in shortlist_entries}

    mp4s = sorted(video_root.rglob("*.mp4"))
    valid_meta: dict[str, dict] = {}
    seen_hashes: dict[str, str] = {}
    excluded: list[dict] = []

    # Process shortlist videos first so exact-duplicate deduplication preserves dev clips.
    ordered_paths = sorted(
        mp4s,
        key=lambda p: (
            0 if p.relative_to(video_root).as_posix() in shortlist_ids else 1,
            p.relative_to(video_root).as_posix(),
        ),
    )
    for path in ordered_paths:
        video_id = path.relative_to(video_root).as_posix()
        meta = probe_video_meta(path)
        if meta is None:
            excluded.append({"video_id": video_id, "reason": "unreadable"})
            continue
        if meta["duration_s"] > max_duration_s:
            excluded.append(
                {"video_id": video_id, "reason": f"duration>{max_duration_s}s"}
            )
            continue
        digest = meta["sha256"]
        if digest in seen_hashes:
            excluded.append(
                {
                    "video_id": video_id,
                    "reason": f"exact_duplicate_of:{seen_hashes[digest]}",
                }
            )
            continue
        seen_hashes[digest] = video_id
        meta["path"] = _manifest_video_path(path, base_dir=path_base)
        meta["has_temporal_interval"] = video_id in intervals
        valid_meta[video_id] = meta

    # Split 1: dev (30-clip shortlist, paired Yes/No QA).
    dev_questions, dev_labels = [], []
    dev_videos: set[str] = set()
    for idx, entry in enumerate(shortlist_entries):
        video_id = entry["video_id"]
        if video_id not in valid_meta:
            continue
        dev_videos.add(video_id)
        for q_idx, q in enumerate(entry["questions"]):
            case_id = f"tad_dev_{idx:03d}_{q_idx}"
            dev_questions.append(
                {
                    "case_id": case_id,
                    "video_id": video_id,
                    "video": valid_meta[video_id]["path"],
                    "question": strip_answer_suffix(q["question"]),
                }
            )
            dev_labels.append(
                {
                    "case_id": case_id,
                    "video_id": video_id,
                    "label": q["label"].lower(),
                }
            )

    # Split 2: eval (remaining accident clips with paired Yes+No in bcq.json).
    eval_questions, eval_labels = [], []
    eval_videos: list[str] = []
    for video_id in sorted(valid_meta):
        if video_id in dev_videos or not is_accident_path(video_id):
            continue
        if not ({"Yes", "No"} <= bcq_answers.get(video_id, set())):
            continue
        pair = questions_for(bcq_items, video_id)
        v_idx = len(eval_videos)
        eval_videos.append(video_id)
        for q_idx, item in enumerate(pair):
            case_id = f"tad_eval_{v_idx:03d}_{q_idx}"
            eval_questions.append(
                {
                    "case_id": case_id,
                    "video_id": video_id,
                    "video": valid_meta[video_id]["path"],
                    "question": strip_answer_suffix(item["question"]),
                }
            )
            eval_labels.append(
                {
                    "case_id": case_id,
                    "video_id": video_id,
                    "label": item["answer"].lower(),
                }
            )

    # Split 3: crash_vs_normal (fixed monitoring prompt across accident vs normal CCTV).
    cvn_questions, cvn_labels = [], []
    cvn_accident = cvn_normal = 0
    for idx, video_id in enumerate(sorted(valid_meta)):
        if is_accident_path(video_id):
            label = "yes"
            cvn_accident += 1
        elif is_normal_path(video_id):
            label = "no"
            cvn_normal += 1
        else:
            continue
        case_id = f"tad_cvn_{idx:03d}"
        cvn_questions.append(
            {
                "case_id": case_id,
                "video_id": video_id,
                "video": valid_meta[video_id]["path"],
                "question": DEFAULT_QUERY,
            }
        )
        cvn_labels.append({"case_id": case_id, "video_id": video_id, "label": label})

    _write_split(out_dir, "dev", dev_questions, dev_labels)
    _write_split(out_dir, "eval", eval_questions, eval_labels)
    _write_split(out_dir, "crash_vs_normal", cvn_questions, cvn_labels)

    durations = [m["duration_s"] for m in valid_meta.values()]
    resolutions = Counter(m["resolution"] for m in valid_meta.values())
    summary = {
        "total_extracted_mp4": len(mp4s),
        "valid_unique_videos": len(valid_meta),
        "excluded_count": len(excluded),
        "excluded": excluded,
        "splits": {
            "dev": {
                "videos": len(dev_videos),
                "questions": len(dev_questions),
                "with_temporal_interval": sum(
                    valid_meta[v]["has_temporal_interval"] for v in dev_videos
                ),
            },
            "eval": {
                "videos": len(eval_videos),
                "questions": len(eval_questions),
                "with_temporal_interval": sum(
                    valid_meta[v]["has_temporal_interval"] for v in eval_videos
                ),
            },
            "crash_vs_normal": {
                "videos": len(cvn_questions),
                "accident": cvn_accident,
                "normal": cvn_normal,
            },
        },
        "duration_s": {
            "min": min(durations) if durations else 0.0,
            "median": round(statistics.median(durations), 2) if durations else 0.0,
            "max": max(durations) if durations else 0.0,
        },
        "resolution_counts": dict(resolutions.most_common()),
    }
    (out_dir / "manifest_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=None)
    parser.add_argument("--videos", type=Path, default=Path("data/tad/videos"))
    parser.add_argument("--annotations", type=Path, default=Path("data/tar/bcq.json"))
    parser.add_argument(
        "--temporal",
        type=Path,
        default=Path("data/tar/temporal_localization.json"),
    )
    parser.add_argument(
        "--shortlist",
        type=Path,
        default=Path("data/auc-tad-candidates/shortlist-for-review.json"),
    )
    parser.add_argument("--out", type=Path, default=Path("data/tad"))
    parser.add_argument("--max-duration-s", type=float, default=300.0)
    args = parser.parse_args(argv)

    if args.archive:
        n = extract_archive(args.archive, args.videos)
        print(f"Extracted {n} new mp4 files to {args.videos}")
    summary = build_manifests(
        video_root=args.videos,
        annotations_path=args.annotations,
        shortlist_path=args.shortlist,
        temporal_path=args.temporal,
        out_dir=args.out,
        max_duration_s=args.max_duration_s,
    )
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "valid_unique_videos",
                    "excluded_count",
                    "splits",
                    "duration_s",
                    "resolution_counts",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
