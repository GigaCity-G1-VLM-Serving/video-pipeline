"""Synthetic clips, questions, and labels for zero-GPU mock experiments.

Owned by D. Half the clips show two boxes that move together and overlap (label
yes), half show boxes moving in parallel (label no). They exist to exercise the
whole pipeline, selectors included, without the TAD dataset. Nothing measured on
them says anything about real collision detection. Output is deterministic for a
given seed.
"""

import json
import random
from pathlib import Path

import cv2
import numpy as np

QUESTION = "Did any traffic collision occur during the shown observation window?"


def write_clip(path: Path, *, collide: bool, seconds: float, fps: int, rng) -> None:
    width, height = 320, 180
    frames = max(int(seconds * fps), 4)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV cannot write mp4v video on this machine")
    lane = rng.randint(40, 110)
    speed = rng.uniform(3.0, 6.0)
    try:
        for index in range(frames):
            frame = np.full((height, width, 3), 40, np.uint8)
            cv2.line(frame, (0, lane + 35), (width, lane + 35), (90, 90, 90), 2)
            left = int(10 + speed * index)
            if collide:
                right = int(width - 40 - speed * index)
                y_right = lane
            else:
                right = int(width - 40 - speed * index)
                y_right = lane - 30 if lane > 60 else lane + 45
            cv2.rectangle(frame, (left, lane), (left + 30, lane + 20), (0, 0, 220), -1)
            cv2.rectangle(
                frame, (right, y_right), (right + 30, y_right + 20), (220, 120, 0), -1
            )
            writer.write(frame)
    finally:
        writer.release()


def generate(
    out_dir: Path, *, num_videos: int, seconds: float, fps: int, seed: int
) -> tuple[Path, Path]:
    """Write clips plus questions.json and labels.json; return their paths."""
    rng = random.Random(seed)
    videos = out_dir / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    questions, labels = [], []
    for index in range(num_videos):
        collide = index % 2 == 0
        video_id = f"synthetic_{index:03d}"
        path = (videos / f"{video_id}.mp4").resolve()
        write_clip(path, collide=collide, seconds=seconds, fps=fps, rng=rng)
        case_id = f"syn_{index:03d}"
        questions.append(
            {
                "case_id": case_id,
                "video_id": video_id,
                "video": str(path),
                "question": QUESTION,
            }
        )
        labels.append(
            {
                "case_id": case_id,
                "video_id": video_id,
                "label": "yes" if collide else "no",
            }
        )
    questions_path = out_dir / "questions.json"
    labels_path = out_dir / "labels.json"
    questions_path.write_text(json.dumps(questions, indent=2) + "\n", encoding="utf-8")
    labels_path.write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    return questions_path.resolve(), labels_path.resolve()
