"""Unit tests for the self-contained HTML frame-selector inspector."""

import base64
import csv
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import cv2
import numpy as np

from gigacity_edge import selectors
from gigacity_edge.analysis import inspect_frames

FPS = 10
SECONDS = 4
WIDTH = 640
HEIGHT = 360
JUMP_MS = 2000


def make_synthetic_mp4(path: Path) -> Path:
    """Write a synthetic 640x360, 4 s, 10 fps .mp4 with a motion jump at 2.0 s."""
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT)
    )
    assert writer.isOpened(), f"failed to open mp4 writer for {path}"
    try:
        for index in range(FPS * SECONDS):
            frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            x = 40 + index if index < FPS * JUMP_MS // 1000 else 460
            cv2.rectangle(frame, (x, 100), (x + 120, 260), (255, 255, 255), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


class _FrameCardParser(HTMLParser):
    """Collect frame-card classes and text snippets from rendered HTML."""

    def __init__(self) -> None:
        super().__init__()
        self.cards: list[tuple[str, list[str]]] = []
        self._in_figure = False
        self._current_cls = ""
        self._current_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "figure":
            attr_map = dict(attrs)
            cls = attr_map.get("class") or ""
            if "frame-card" in cls:
                self._in_figure = True
                self._current_cls = cls
                self._current_text = []

    def handle_data(self, data: str) -> None:
        if self._in_figure:
            text = data.strip()
            if text:
                self._current_text.append(text)

    def handle_endtag(self, tag: str) -> None:
        if tag == "figure" and self._in_figure:
            self.cards.append((self._current_cls, self._current_text))
            self._in_figure = False


def test_generates_self_contained_html_with_base64_jpegs(tmp_path):
    video = make_synthetic_mp4(tmp_path / "clip1.mp4")
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            [
                {
                    "case_id": "c1",
                    "video_id": "clip1.mp4",
                    "video": str(video),
                    "question": "Did a collision happen?",
                }
            ]
        ),
        encoding="utf-8",
    )
    out_html = tmp_path / "out" / "report.html"

    rc = inspect_frames.main(
        [
            "--questions",
            str(questions_path),
            "--selectors",
            "uniform",
            "motion",
            "--budget",
            "4",
            "--thumb-width",
            "200",
            "--out",
            str(out_html),
        ]
    )
    assert rc == 0
    html_text = out_html.read_text(encoding="utf-8")

    # Self-contained: no external HTTP assets, filter bar present, metadata rendered.
    assert "http://" not in html_text and "https://" not in html_text
    assert 'id="filter-video"' in html_text
    assert "clip1.mp4" in html_text
    assert "4.0 s" in html_text
    assert "640x360" in html_text
    assert "Did a collision happen?" in html_text
    assert "select_ms:" in html_text

    uris = re.findall(r'src="(data:image/jpeg;base64,[^"]+)"', html_text)
    assert len(uris) == 8  # 2 selectors * budget 4
    for uri in uris:
        raw = base64.b64decode(uri.removeprefix("data:image/jpeg;base64,"))
        assert raw[:2] == b"\xff\xd8"
        decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None
        assert decoded.shape[1] == 200
        assert decoded.shape[0] == 112


def test_temporal_interval_highlighting(tmp_path):
    video = make_synthetic_mp4(tmp_path / "clip_tar.mp4")
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            [
                {
                    "case_id": "c1",
                    "video_id": "clip_tar.mp4",
                    "video": str(video),
                    "question": "Was there impact?",
                }
            ]
        ),
        encoding="utf-8",
    )
    temporal_path = tmp_path / "temporal_localization.json"
    # Interval [2000, 2500] ms -> with +-1000 ms tolerance: [1000, 3500] ms.
    # Uniform(4000, 4) produces [500, 1500, 2500, 3500] ms:
    # 0.5 s is outside, while 1.5 s, 2.5 s, and 3.5 s are inside.
    temporal_path.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "video_id": "clip_tar.mp4",
                        "answer": '{"start": "00:02", "end": "00:02.5"}',
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_html = tmp_path / "tar_report.html"

    rc = inspect_frames.main(
        [
            "--questions",
            str(questions_path),
            "--selectors",
            "uniform",
            "--budget",
            "4",
            "--temporal",
            str(temporal_path),
            "--out",
            str(out_html),
        ]
    )
    assert rc == 0
    html_text = out_html.read_text(encoding="utf-8")
    assert "[2.0 s, 2.5 s]" in html_text

    parser = _FrameCardParser()
    parser.feed(html_text)
    assert len(parser.cards) == 4
    by_time = {texts[0]: (cls, texts) for cls, texts in parser.cards}
    assert "in-interval" not in by_time["0.5 s"][0]
    assert "IN TAR ±1s" not in by_time["0.5 s"][1]
    for stamp in ("1.5 s", "2.5 s", "3.5 s"):
        assert "in-interval" in by_time[stamp][0]
        assert "IN TAR ±1s" in by_time[stamp][1]


def test_zero_label_leakage_into_selector_calls(tmp_path, monkeypatch):
    video = make_synthetic_mp4(tmp_path / "clip_leak.mp4")
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            [
                {
                    "case_id": "c_leak",
                    "video_id": "clip_leak.mp4",
                    "video": str(video),
                    "question": "Did a car swerve?",
                }
            ]
        ),
        encoding="utf-8",
    )
    labels_path = tmp_path / "labels.json"
    sentinel_label = "SECRET_OFFLINE_LABEL_YES"
    labels_path.write_text(
        json.dumps([{"case_id": "c_leak", "label": sentinel_label}]),
        encoding="utf-8",
    )

    recorded_calls: list[tuple] = []

    def spy_select(name, path, budget, duration_ms, query=None):
        recorded_calls.append((name, path, budget, duration_ms, query))
        return [500, 1500], 7

    monkeypatch.setattr(selectors, "select", spy_select)
    out_html = tmp_path / "leak_check.html"

    rc = inspect_frames.main(
        [
            "--questions",
            str(questions_path),
            "--selectors",
            "uniform",
            "motion",
            "--budget",
            "2",
            "--labels",
            str(labels_path),
            "--out",
            str(out_html),
        ]
    )
    assert rc == 0
    assert len(recorded_calls) == 2
    for name, path, budget, duration_ms, query in recorded_calls:
        assert name in ("uniform", "motion")
        assert Path(path) == video
        assert budget == 2
        assert duration_ms == 4000
        assert query == "Did a car swerve?"
        assert sentinel_label not in repr((name, path, budget, duration_ms, query))

    html_text = out_html.read_text(encoding="utf-8")
    assert sentinel_label in html_text


def test_results_csv_miss_flag_and_video_limit(tmp_path):
    v1 = make_synthetic_mp4(tmp_path / "v1.mp4")
    v2 = make_synthetic_mp4(tmp_path / "v2.mp4")
    v3 = make_synthetic_mp4(tmp_path / "v3.mp4")
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            [
                {
                    "case_id": "c1",
                    "video_id": "v1.mp4",
                    "video": str(v1),
                    "question": "Q1?",
                },
                {
                    "case_id": "c2",
                    "video_id": "v2.mp4",
                    "video": str(v2),
                    "question": "Q2?",
                },
                {
                    "case_id": "c3",
                    "video_id": "v3.mp4",
                    "video": str(v3),
                    "question": "Q3?",
                },
            ]
        ),
        encoding="utf-8",
    )
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(
        json.dumps(
            [
                {"case_id": "c1", "label": "yes"},
                {"case_id": "c2", "label": "no"},
                {"case_id": "c3", "label": "yes"},
            ]
        ),
        encoding="utf-8",
    )
    csv_path = tmp_path / "sweep.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["case_id", "arm", "answer", "yes_probability"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "case_id": "c1",
                "arm": "motion-8-reduced",
                "answer": "yes",
                "yes_probability": "0.912",
            }
        )
        writer.writerow(
            {
                "case_id": "c2",
                "arm": "motion-8-reduced",
                "answer": "yes",
                "yes_probability": "0.740",
            }
        )
    out_html = tmp_path / "results.html"

    rc = inspect_frames.main(
        [
            "--questions",
            str(questions_path),
            "--selectors",
            "uniform",
            "--budget",
            "2",
            "--labels",
            str(labels_path),
            "--results-csv",
            str(csv_path),
            "--limit",
            "2",
            "--out",
            str(out_html),
        ]
    )
    assert rc == 0
    html_text = out_html.read_text(encoding="utf-8")
    assert 'id="filter-misses"' in html_text
    assert 'data-video-id="v1.mp4" data-has-miss="false"' in html_text
    assert 'data-video-id="v2.mp4" data-has-miss="true"' in html_text
    assert "v3.mp4" not in html_text
    assert "motion-8-reduced" in html_text
    assert "0.912" in html_text
    assert "0.740" in html_text
