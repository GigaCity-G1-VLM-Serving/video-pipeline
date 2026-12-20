"""Self-contained HTML visual inspector for edge frame selectors.

Generates a single HTML file with inline base64 JPEG thumbnails for each video
and selector, optionally annotated with offline labels, TAR temporal intervals,
and VLM sweep CSV predictions. Offline labels and ground-truth data are used
strictly for rendering the report and are never passed to selectors.

Run: python -m gigacity_edge.analysis.inspect_frames --questions questions.json \
         --selectors uniform motion --budget 8 --out report.html
"""

import argparse
import csv
import html
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from gigacity_edge import selectors
from gigacity_edge.analysis import capture
from gigacity_edge.frames import data_uri, encode_jpeg, probe, read_frames_at

THUMB_JPEG_QUALITY = 75


@dataclass(frozen=True)
class FrameThumb:
    time_ms: int
    data_uri: str


@dataclass(frozen=True)
class SelectorStrip:
    selector: str
    select_ms: int
    frames: list[FrameThumb]


@dataclass(frozen=True)
class VideoInspection:
    video_id: str
    video_path: Path
    duration_ms: int
    width: int
    height: int
    cases: list[dict[str, str]]
    strips: list[SelectorStrip]


def load_questions(path: Path) -> list[dict[str, str]]:
    """Load question records containing case_id, video_id, video, and question."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        {
            "case_id": str(row["case_id"]),
            "video_id": str(row["video_id"]),
            "video": str(row["video"]),
            "question": str(row["question"]),
        }
        for row in rows
    ]


def load_labels(path: Path | None) -> dict[str, str]:
    """Load offline labels [{case_id, label}] for report display only."""
    if path is None:
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {str(row["case_id"]): str(row["label"]) for row in rows}


def load_results_csv(paths: list[Path]) -> dict[str, list[dict[str, str]]]:
    """Load VLM sweep CSV rows grouped by case_id."""
    grouped: dict[str, list[dict[str, str]]] = {}
    for path in paths:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                case_id = str(row["case_id"])
                grouped.setdefault(case_id, []).append(
                    {
                        "case_id": case_id,
                        "arm": str(row.get("arm") or ""),
                        "answer": str(row.get("answer") or ""),
                        "yes_probability": str(row.get("yes_probability") or ""),
                        "status": str(row.get("status") or ""),
                    }
                )
    return grouped


def group_by_video(
    questions: list[dict[str, str]], limit: int | None
) -> list[tuple[str, Path, list[dict[str, str]]]]:
    """Group question rows by (video_id, video path), preserving first-seen order."""
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in questions:
        key = (row["video_id"], row["video"])
        groups.setdefault(key, []).append(row)
    items = [
        (video_id, Path(video), cases) for (video_id, video), cases in groups.items()
    ]
    return items[:limit] if limit is not None else items


def video_dimensions(path: Path) -> tuple[int, int]:
    """Read (width, height) from a video file."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    return width, height


def resize_thumbnail(image: np.ndarray, max_width: int) -> np.ndarray:
    """Downscale image so width <= max_width while preserving aspect ratio."""
    height, width = image.shape[:2]
    if max_width <= 0 or width <= max_width:
        return image
    scale = max_width / width
    new_height = max(1, round(height * scale))
    return cv2.resize(image, (max_width, new_height), interpolation=cv2.INTER_AREA)


def inspect_videos(
    groups: list[tuple[str, Path, list[dict[str, str]]]],
    selector_names: list[str],
    budget: int,
    thumb_width: int,
) -> list[VideoInspection]:
    """Run frame selectors on each video without access to labels or intervals."""
    inspections: list[VideoInspection] = []
    for video_id, video_path, cases in groups:
        if not video_path.exists():
            print(f"warning: missing video {video_path}", file=sys.stderr)
            continue
        duration_ms, _, _ = probe(video_path)
        width, height = video_dimensions(video_path)
        query = cases[0]["question"] if cases else None
        strips: list[SelectorStrip] = []
        for name in selector_names:
            times_ms, select_ms = selectors.select(
                name, video_path, budget, duration_ms, query
            )
            images = read_frames_at(video_path, times_ms) if times_ms else []
            if images and (width == 0 or height == 0):
                height, width = images[0].shape[:2]
            thumbs = [
                FrameThumb(
                    time_ms=t,
                    data_uri=data_uri(
                        encode_jpeg(
                            resize_thumbnail(img, thumb_width),
                            quality=THUMB_JPEG_QUALITY,
                        )
                    ),
                )
                for t, img in zip(times_ms, images, strict=True)
            ]
            strips.append(
                SelectorStrip(selector=name, select_ms=select_ms, frames=thumbs)
            )
        inspections.append(
            VideoInspection(
                video_id=video_id,
                video_path=video_path,
                duration_ms=duration_ms,
                width=width,
                height=height,
                cases=cases,
                strips=strips,
            )
        )
    return inspections


def is_in_interval(
    time_ms: int,
    interval: tuple[int, int] | None,
    tolerance_ms: int = capture.TOLERANCE_MS,
) -> bool:
    """Return True when time_ms falls inside [start_ms - tol, end_ms + tol]."""
    if interval is None:
        return False
    start_ms, end_ms = interval
    return start_ms - tolerance_ms <= time_ms <= end_ms + tolerance_ms


def _format_prob(value: str) -> str:
    if not value:
        return "-"
    try:
        return f"{float(value):.3f}"
    except ValueError:
        return html.escape(value)


def _row_is_miss(row: dict[str, str], label: str | None) -> bool:
    answer = row["answer"].strip().lower()
    status = row["status"].strip().lower()
    if label is not None:
        return answer != label.strip().lower()
    if status and status != "completed":
        return True
    return answer not in ("yes", "no")


def _render_results_table(
    cases: list[dict[str, str]],
    results_by_case: dict[str, list[dict[str, str]]],
    labels: dict[str, str],
) -> tuple[str, bool]:
    rows_html: list[str] = []
    has_miss = False
    for case in cases:
        case_id = case["case_id"]
        label = labels.get(case_id)
        for row in results_by_case.get(case_id, []):
            miss = _row_is_miss(row, label)
            has_miss = has_miss or miss
            row_class = "result-miss" if miss else "result-ok"
            answer_disp = html.escape(row["answer"]) if row["answer"] else "-"
            status_badge = ""
            if label is not None:
                badge_cls = "badge-miss" if miss else "badge-hit"
                badge_txt = "MISS" if miss else "MATCH"
                status_badge = f'<span class="badge {badge_cls}">{badge_txt}</span>'
            elif miss:
                status_badge = '<span class="badge badge-miss">MISS</span>'
            rows_html.append(
                f'<tr class="{row_class}">'
                f"<td><code>{html.escape(case_id)}</code></td>"
                f"<td><code>{html.escape(row['arm'] or '-')}</code></td>"
                f"<td>{answer_disp}</td>"
                f"<td>{_format_prob(row['yes_probability'])}</td>"
                f"<td>{status_badge or '-'}</td>"
                "</tr>"
            )
    if not rows_html:
        return "", False
    table = (
        '<div class="results-wrap">'
        '<table class="results-table">'
        "<thead><tr>"
        "<th>case_id</th><th>arm</th><th>answer</th>"
        "<th>yes_probability</th><th>check</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
        "</div>"
    )
    return table, has_miss


def _render_strip(strip: SelectorStrip, interval: tuple[int, int] | None) -> str:
    hit_count = sum(is_in_interval(frame.time_ms, interval) for frame in strip.frames)
    tar_summary = ""
    if interval is not None:
        tar_summary = (
            f'<span class="pill pill-muted">'
            f"{hit_count}/{len(strip.frames)} in TAR ±1 s"
            "</span>"
        )
    cards: list[str] = []
    for index, frame in enumerate(strip.frames, start=1):
        inside = is_in_interval(frame.time_ms, interval)
        card_cls = "frame-card in-interval" if inside else "frame-card"
        badge = '<span class="badge badge-hit">IN TAR ±1s</span>' if inside else ""
        stamp = f"{frame.time_ms / 1000:.1f} s"
        cards.append(
            f'<figure class="{card_cls}">'
            f'<img src="{frame.data_uri}" alt="Frame {index} at {stamp}" loading="lazy">'
            "<figcaption>"
            f'<span class="frame-time">{stamp}</span>'
            f"{badge}"
            "</figcaption>"
            "</figure>"
        )
    frames_html = (
        "".join(cards)
        if cards
        else '<div class="empty-strip">No frames selected.</div>'
    )
    return (
        '<div class="strip-block">'
        '<div class="strip-header">'
        f'<span class="pill pill-selector">{html.escape(strip.selector)}</span>'
        f'<span class="pill pill-muted">{len(strip.frames)} frames</span>'
        f'<span class="pill pill-muted">select_ms: {strip.select_ms} ms</span>'
        f"{tar_summary}"
        "</div>"
        f'<div class="thumb-strip">{frames_html}</div>'
        "</div>"
    )


def _render_video_card(
    inspection: VideoInspection,
    labels: dict[str, str],
    intervals: dict[str, tuple[int, int]],
    results_by_case: dict[str, list[dict[str, str]]],
) -> str:
    interval = intervals.get(inspection.video_id)
    interval_badge = ""
    if interval is not None:
        start_s = f"{interval[0] / 1000:.1f} s"
        end_s = f"{interval[1] / 1000:.1f} s"
        interval_badge = (
            '<span class="pill pill-tar">'
            f"TAR interval: [{start_s}, {end_s}] (±1.0 s)"
            "</span>"
        )

    questions_html: list[str] = []
    for case in inspection.cases:
        cid = case["case_id"]
        label = labels.get(cid)
        label_html = ""
        if label is not None:
            label_cls = "badge-yes" if label.strip().lower() == "yes" else "badge-no"
            label_html = (
                f' <span class="badge {label_cls}">label: {html.escape(label)}</span>'
            )
        questions_html.append(
            "<li>"
            f"<code>{html.escape(cid)}</code> "
            f"{html.escape(case['question'])}"
            f"{label_html}"
            "</li>"
        )

    results_html, has_miss = _render_results_table(
        inspection.cases, results_by_case, labels
    )
    strips_html = "".join(_render_strip(strip, interval) for strip in inspection.strips)
    duration_s = f"{inspection.duration_ms / 1000:.1f} s"
    resolution = f"{inspection.width}x{inspection.height}"
    miss_attr = "true" if has_miss else "false"
    return (
        f'<section class="video-card" '
        f'data-video-id="{html.escape(inspection.video_id)}" '
        f'data-has-miss="{miss_attr}">'
        '<div class="video-header">'
        '<div class="video-title-row">'
        f"<h2>{html.escape(inspection.video_id)}</h2>"
        '<div class="video-meta">'
        f'<span class="pill">{duration_s}</span>'
        f'<span class="pill">{resolution}</span>'
        f"{interval_badge}"
        "</div>"
        "</div>"
        f'<ul class="question-list">{"".join(questions_html)}</ul>'
        f"{results_html}"
        "</div>"
        f'<div class="strips-container">{strips_html}</div>'
        "</section>"
    )


_CSS = """\
:root {
  color-scheme: light;
  --bg: #f5f7fa;
  --card: #ffffff;
  --border: #d8e0ea;
  --text: #16202a;
  --muted: #5b6b7c;
  --accent: #1d4ed8;
  --green: #16a34a;
  --green-bg: #dcfce7;
  --red: #dc2626;
  --red-bg: #fee2e2;
  --amber-bg: #fef3c7;
  --amber: #92400e;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.45;
}
code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.88em;
}
.topbar {
  position: sticky;
  top: 0;
  z-index: 10;
  background: rgba(255, 255, 255, 0.96);
  backdrop-filter: blur(6px);
  border-bottom: 1px solid var(--border);
  padding: 12px 20px;
}
.topbar-inner {
  max-width: 1440px;
  margin: 0 auto;
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: center;
  justify-content: space-between;
}
.title-group h1 {
  margin: 0;
  font-size: 1.15rem;
}
.subtitle {
  font-size: 0.85rem;
  color: var(--muted);
}
.filter-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: center;
}
.filter-bar input[type="search"] {
  padding: 6px 10px;
  border: 1px solid var(--border);
  border-radius: 6px;
  min-width: 240px;
  font-size: 0.9rem;
}
.filter-check {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 0.9rem;
  cursor: pointer;
}
.visible-count {
  font-size: 0.85rem;
  color: var(--muted);
}
main {
  max-width: 1440px;
  margin: 18px auto 40px;
  padding: 0 20px;
  display: flex;
  flex-direction: column;
  gap: 18px;
}
.video-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px;
  box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
}
.video-card.hidden {
  display: none;
}
.video-title-row {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  justify-content: space-between;
}
.video-title-row h2 {
  margin: 0;
  font-size: 1.05rem;
  word-break: break-all;
}
.video-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
}
.pill {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  background: #eef2f7;
  color: var(--text);
}
.pill-muted {
  color: var(--muted);
  font-weight: 500;
}
.pill-selector {
  background: #dbeafe;
  color: #1e40af;
}
.pill-tar {
  background: var(--green-bg);
  color: #166534;
}
.question-list {
  margin: 10px 0 0;
  padding-left: 18px;
  font-size: 0.92rem;
}
.question-list li + li {
  margin-top: 4px;
}
.badge {
  display: inline-block;
  padding: 1px 6px;
  border-radius: 4px;
  font-size: 0.74rem;
  font-weight: 700;
  vertical-align: middle;
}
.badge-hit {
  background: var(--green-bg);
  color: #166534;
}
.badge-miss {
  background: var(--red-bg);
  color: #991b1b;
}
.badge-yes {
  background: var(--amber-bg);
  color: var(--amber);
}
.badge-no {
  background: #e2e8f0;
  color: #334155;
}
.results-wrap {
  margin-top: 12px;
  overflow-x: auto;
}
.results-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.86rem;
}
.results-table th,
.results-table td {
  text-align: left;
  padding: 6px 8px;
  border-bottom: 1px solid var(--border);
}
.results-table th {
  color: var(--muted);
  font-weight: 600;
  background: #f8fafc;
}
.results-table tr.result-miss {
  background: #fff5f5;
}
.strips-container {
  margin-top: 14px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.strip-block {
  border-top: 1px solid var(--border);
  padding-top: 10px;
}
.strip-header {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  margin-bottom: 8px;
}
.thumb-strip {
  display: flex;
  flex-direction: row;
  gap: 10px;
  overflow-x: auto;
  padding-bottom: 6px;
}
.frame-card {
  margin: 0;
  flex: 0 0 auto;
  background: #f8fafc;
  border: 2px solid var(--border);
  border-radius: 8px;
  padding: 4px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.frame-card.in-interval {
  border: 3px solid var(--green);
  background: #f0fdf4;
}
.frame-card img {
  display: block;
  max-width: 100%;
  height: auto;
  border-radius: 4px;
}
.frame-card figcaption {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 0.78rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.empty-strip {
  color: var(--muted);
  font-size: 0.85rem;
}
"""

_SCRIPT = """\
(function () {
  const input = document.getElementById("filter-video");
  const missBox = document.getElementById("filter-misses");
  const counter = document.getElementById("visible-count");
  const cards = Array.from(document.querySelectorAll(".video-card"));

  function applyFilters() {
    const query = (input ? input.value : "").trim().toLowerCase();
    const onlyMisses = Boolean(missBox && missBox.checked);
    let shown = 0;
    for (const card of cards) {
      const vid = (card.dataset.videoId || "").toLowerCase();
      const hasMiss = card.dataset.hasMiss === "true";
      const match = (!query || vid.includes(query)) && (!onlyMisses || hasMiss);
      card.classList.toggle("hidden", !match);
      if (match) {
        shown += 1;
      }
    }
    if (counter) {
      counter.textContent = "Showing " + shown + " of " + cards.length + " videos";
    }
  }

  if (input) {
    input.addEventListener("input", applyFilters);
  }
  if (missBox) {
    missBox.addEventListener("change", applyFilters);
  }
  applyFilters();
})();
"""


def render_html(
    inspections: list[VideoInspection],
    *,
    selectors_used: list[str],
    budget: int,
    labels: dict[str, str] | None = None,
    intervals: dict[str, tuple[int, int]] | None = None,
    results_by_case: dict[str, list[dict[str, str]]] | None = None,
) -> str:
    """Render a self-contained HTML inspection report."""
    labels = labels or {}
    intervals = intervals or {}
    results_by_case = results_by_case or {}

    cards = [
        _render_video_card(item, labels, intervals, results_by_case)
        for item in inspections
    ]
    has_results = bool(results_by_case)
    miss_filter = (
        '<label class="filter-check">'
        '<input id="filter-misses" type="checkbox">'
        " Only videos with misses"
        "</label>"
        if has_results
        else ""
    )
    selectors_label = html.escape(", ".join(selectors_used))
    total = len(inspections)
    body = (
        "".join(cards)
        if cards
        else '<section class="video-card"><p>No videos to display.</p></section>'
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>Frame Selector Inspector</title>\n"
        f"<style>\n{_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '<header class="topbar">\n'
        '<div class="topbar-inner">\n'
        '<div class="title-group">\n'
        "<h1>Frame Selector Inspector</h1>\n"
        f'<div class="subtitle">Selectors: {selectors_label} · Budget: {budget} · Videos: {total}</div>\n'
        "</div>\n"
        '<div class="filter-bar">\n'
        '<input id="filter-video" type="search" placeholder="Filter by video_id...">\n'
        f"{miss_filter}\n"
        f'<span id="visible-count" class="visible-count">Showing {total} of {total} videos</span>\n'
        "</div>\n"
        "</div>\n"
        "</header>\n"
        f"<main>\n{body}\n</main>\n"
        f"<script>\n{_SCRIPT}</script>\n"
        "</body>\n"
        "</html>\n"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--selectors", nargs="+", default=["uniform", "motion"])
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--temporal", type=Path, default=None)
    parser.add_argument("--results-csv", type=Path, nargs="+", default=[])
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--thumb-width", type=int, default=200)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.budget < 0 or args.limit < 1 or args.thumb_width < 1:
        parser.error("budget must be >= 0; limit and thumb-width must be >= 1")

    questions = load_questions(args.questions)
    groups = group_by_video(questions, args.limit)
    inspections = inspect_videos(groups, args.selectors, args.budget, args.thumb_width)

    labels = load_labels(args.labels)
    intervals = capture.load_intervals(args.temporal) if args.temporal else {}
    results_by_case = load_results_csv(args.results_csv) if args.results_csv else {}

    document = render_html(
        inspections,
        selectors_used=args.selectors,
        budget=args.budget,
        labels=labels,
        intervals=intervals,
        results_by_case=results_by_case,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(document, encoding="utf-8")
    print(f"Wrote {len(inspections)} video(s) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
