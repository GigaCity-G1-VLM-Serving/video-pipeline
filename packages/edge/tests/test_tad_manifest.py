"""Tests for leak-free TAD manifest building on tiny synthetic MP4 videos."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from gigacity_edge.analysis.tad_manifest import build_manifests


def _write_mp4(path, *, frames: int, fps: int, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (128, 96))
    assert writer.isOpened()
    try:
        for idx in range(frames):
            img = np.zeros((96, 128, 3), dtype=np.uint8)
            cv2.rectangle(img, (10 + idx * 4, 20), (40 + idx * 4, 60), color, -1)
            writer.write(img)
    finally:
        writer.release()


def test_build_manifests_deduplicates_splits_and_strips_labels(tmp_path):
    video_root = tmp_path / "videos"
    dev_id = "TAD-benchmark/Accident-Bench/dev_acc.mp4"
    dup_id = "TAD-benchmark/Accident-Bench/aaa_dup.mp4"
    eval_id = "TAD-benchmark/Accident-Bench/eval_acc.mp4"
    norm_id = "TAD-benchmark/Normal/norm_01.mp4"

    _write_mp4(video_root / dev_id, frames=8, fps=4, color=(255, 255, 255))
    _write_mp4(video_root / eval_id, frames=8, fps=4, color=(0, 200, 255))
    _write_mp4(video_root / norm_id, frames=8, fps=4, color=(0, 255, 0))
    # Exact byte-for-byte duplicate of dev_acc.mp4; even though "aaa_dup" sorts first,
    # shortlist-first ordering must preserve dev_acc.mp4 and exclude aaa_dup.mp4.
    (video_root / dup_id).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(video_root / dev_id, video_root / dup_id)

    annotations_path = tmp_path / "bcq.json"
    annotations_path.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "video_id": dev_id,
                        "question": "Did two cars collide?\nAnswer with Yes or No.",
                        "answer": "Yes",
                    },
                    {
                        "video_id": dev_id,
                        "question": "Did a bus explode?\nAnswer with Yes or No.",
                        "answer": "No",
                    },
                    {
                        "video_id": eval_id,
                        "question": "Did a truck rear-end a car?\nAnswer with Yes or No.",
                        "answer": "Yes",
                    },
                    {
                        "video_id": eval_id,
                        "question": "Did a motorcycle overturn?\nAnswer with Yes or No.",
                        "answer": "No",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    shortlist_path = tmp_path / "shortlist.json"
    shortlist_path.write_text(
        json.dumps(
            [
                {
                    "video_id": dev_id,
                    "questions": [
                        {
                            "question": "Did two cars collide?\nAnswer with Yes or No.",
                            "label": "Yes",
                        },
                        {
                            "question": "Did a bus explode?\nAnswer with Yes or No.",
                            "label": "No",
                        },
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    temporal_path = tmp_path / "temporal_localization.json"
    temporal_path.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "video_id": eval_id,
                        "answer": json.dumps({"start": "00:00.5", "end": "00:01.5"}),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "manifests"
    summary = build_manifests(
        video_root=video_root,
        annotations_path=annotations_path,
        shortlist_path=shortlist_path,
        temporal_path=temporal_path,
        out_dir=out_dir,
    )

    assert summary["total_extracted_mp4"] == 4
    assert summary["valid_unique_videos"] == 3
    assert summary["excluded_count"] == 1
    assert summary["excluded"] == [
        {"video_id": dup_id, "reason": f"exact_duplicate_of:{dev_id}"}
    ]
    assert summary["splits"]["dev"] == {
        "videos": 1,
        "questions": 2,
        "with_temporal_interval": 0,
    }
    assert summary["splits"]["eval"] == {
        "videos": 1,
        "questions": 2,
        "with_temporal_interval": 1,
    }
    assert summary["splits"]["crash_vs_normal"] == {
        "videos": 3,
        "accident": 2,
        "normal": 1,
    }

    dev_q = json.loads((out_dir / "dev_questions.json").read_text(encoding="utf-8"))
    eval_q = json.loads((out_dir / "eval_questions.json").read_text(encoding="utf-8"))
    cvn_q = json.loads(
        (out_dir / "crash_vs_normal_questions.json").read_text(encoding="utf-8")
    )
    dev_l = json.loads((out_dir / "dev_labels.json").read_text(encoding="utf-8"))
    eval_l = json.loads((out_dir / "eval_labels.json").read_text(encoding="utf-8"))
    cvn_l = json.loads(
        (out_dir / "crash_vs_normal_labels.json").read_text(encoding="utf-8")
    )

    # Dev and eval video splits must be strictly disjoint.
    assert {q["video_id"] for q in dev_q}.isdisjoint({q["video_id"] for q in eval_q})
    assert {q["video_id"] for q in dev_q} == {dev_id}
    assert {q["video_id"] for q in eval_q} == {eval_id}

    # Zero labels or answer fields may leak into *_questions.json.
    for split_questions in (dev_q, eval_q, cvn_q):
        for row in split_questions:
            assert "label" not in row
            assert "answer" not in row
            assert "Answer with Yes or No" not in row["question"]

    assert [r["label"] for r in dev_l] == ["yes", "no"]
    assert [r["label"] for r in eval_l] == ["yes", "no"]
    assert {r["video_id"]: r["label"] for r in cvn_l} == {
        dev_id: "yes",
        eval_id: "yes",
        norm_id: "no",
    }


def test_build_manifests_writes_portable_relative_paths(tmp_path, monkeypatch):
    video_root = tmp_path / "data" / "tad" / "videos"
    clip_id = "TAD-benchmark/Accident-Bench/acc_01.mp4"
    _write_mp4(video_root / clip_id, frames=8, fps=4, color=(255, 255, 255))

    annotations_path = tmp_path / "bcq.json"
    annotations_path.write_text(
        json.dumps(
            {
                "items": [
                    {"video_id": clip_id, "question": "Crash?", "answer": "Yes"},
                    {"video_id": clip_id, "question": "Fire?", "answer": "No"},
                ]
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    out_rel = tmp_path / "out_rel"
    build_manifests(
        video_root=Path("data/tad/videos"),
        annotations_path=annotations_path,
        shortlist_path=None,
        temporal_path=None,
        out_dir=out_rel,
    )
    eval_rel = json.loads((out_rel / "eval_questions.json").read_text(encoding="utf-8"))
    assert {r["video"] for r in eval_rel} == {f"data/tad/videos/{clip_id}"}

    out_abs = tmp_path / "out_abs"
    build_manifests(
        video_root=video_root.resolve(),
        annotations_path=annotations_path,
        shortlist_path=None,
        temporal_path=None,
        out_dir=out_abs,
    )
    eval_abs = json.loads((out_abs / "eval_questions.json").read_text(encoding="utf-8"))
    assert {r["video"] for r in eval_abs} == {f"data/tad/videos/{clip_id}"}
