"""Event-capture scoring for selectors: a stand-in for D's evaluation, no VLM needed.

For each pilot/manifest clip, runs each selector at each budget, then (only
afterwards) compares chosen capture times with TAR's annotated event interval.
Labels never reach the selectors. TAR intervals are AI-generated and may describe
a different event than the question, so treat capture as an approximate signal.
"""

import argparse
import functools
import json
import statistics
import time
from pathlib import Path

from gigacity_edge import selectors
from gigacity_edge.frames import probe

TOLERANCE_MS = 1000


def parse_timestamp(stamp: str) -> int:
    """'SS', 'MM:SS(.ff)' or 'HH:MM:SS(.ff)' to integer milliseconds."""
    seconds = 0.0
    for part in stamp.strip().split(":"):
        seconds = seconds * 60 + float(part)
    return round(seconds * 1000)


def load_intervals(path: Path) -> dict[str, tuple[int, int]]:
    """video_id -> (start_ms, end_ms) from TAR temporal_localization.json."""
    intervals = {}
    for item in json.loads(path.read_text(encoding="utf-8"))["items"]:
        span = json.loads(item["answer"])
        start, end = parse_timestamp(span["start"]), parse_timestamp(span["end"])
        if end > start:
            intervals.setdefault(item["video_id"], (start, end))
    return intervals


def capture_stats(times: list[int], interval: tuple[int, int], tolerance: int) -> dict:
    start, end = interval
    inside = [t for t in times if start - tolerance <= t <= end + tolerance]
    return {"hit": bool(inside), "inside": len(inside), "frames": len(times)}


class Scans:
    """Scan each video once per underlying signal, then pick frames for every budget."""

    def __init__(self) -> None:
        self.cache: dict[tuple, tuple[list, float]] = {}

    def _compute(self, key: tuple, fn):
        if key not in self.cache:
            started = time.perf_counter()
            result = fn()
            self.cache[key] = (result, time.perf_counter() - started)
        return self.cache[key]

    def scores(
        self, name: str, path: Path, query: str | None, duration_ms: int | None = None
    ):
        if name == "motion":
            return self._compute(
                ("motion", path), functools.partial(selectors.motion_scores, path)
            )
        if name == "motion-v2":
            return self._compute(
                ("motion-v2", path), functools.partial(selectors.motion_v2_scores, path)
            )
        if name == "codec-pkt":
            return self._compute(
                ("codec-pkt", path), functools.partial(selectors.codec_pkt_scores, path)
            )
        if name == "yolo-interact":
            from gigacity_edge.yolo_selector import yolo_interact_scores

            return self._compute(
                ("yolo-interact", path), lambda: yolo_interact_scores(path)[0]
            )
        if name in ("fusion-clip-motion", "fusion-clip-yolo"):
            clip_s, clip_t = self.scores("clip-generic", path, None, duration_ms)
            sec_name = "motion-v2" if name == "fusion-clip-motion" else "yolo-interact"
            sec_s, sec_t = self.scores(sec_name, path, None, duration_ms)
            dur = duration_ms if duration_ms is not None else probe(path)[0]
            key = (name, path)
            if key not in self.cache:
                t0 = time.perf_counter()
                fused = selectors.fuse_score_curves(clip_s, sec_s, dur)
                self.cache[key] = (fused, clip_t + sec_t + (time.perf_counter() - t0))
            return self.cache[key]

        texts = [query] if (name == "clip" and query) else selectors.GENERIC_PROMPTS
        return self._compute(
            ("clip", path, tuple(texts)),
            functools.partial(selectors.clip_scores, path, texts),
        )

    def select(self, name, path, budget, duration_ms, query):
        if name == "uniform":
            return selectors.uniform(duration_ms, budget)
        scores, _ = self.scores(name, path, query, duration_ms)
        if name in (
            "motion-v2",
            "codec-pkt",
            "yolo-interact",
            "fusion-clip-motion",
            "fusion-clip-yolo",
        ):
            return selectors.pick_burst_peaks(scores, budget, duration_ms)
        return selectors.pick_peaks(scores, budget, duration_ms)


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["selector"], row["budget"]), []).append(row)
    table = []
    for (selector, budget), items in sorted(groups.items()):
        table.append(
            {
                "selector": selector,
                "budget": budget,
                "n": len(items),
                "hit_rate": statistics.mean(r["hit"] for r in items),
                "hit_rate_strict": statistics.mean(r["hit_strict"] for r in items),
                "frames_inside": statistics.mean(
                    r["inside"] / r["frames"] for r in items if r["frames"]
                ),
            }
        )
    return table


def _load_entries(
    *,
    pilot: Path | None,
    questions_json: Path | None,
    videos: Path,
    split: str | None,
    unique_videos: bool,
    limit: int | None,
) -> list[dict]:
    entries: list[dict] = []
    if questions_json is not None:
        raw = json.loads(questions_json.read_text(encoding="utf-8"))
        for row in raw:
            entries.append(
                {
                    "question_id": row["case_id"],
                    "video_id": row["video_id"],
                    "video_path": Path(row["video"]),
                    "question": row["question"],
                }
            )
    elif pilot is not None:
        for line in pilot.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if split and row.get("split") != split:
                continue
            entries.append(
                {
                    "question_id": row["question_id"],
                    "video_id": row["video_id"],
                    "video_path": videos / row["video_id"],
                    "question": row["question"],
                }
            )
    else:
        raise ValueError("Provide either --pilot or --questions")

    if unique_videos:
        seen: set[str] = set()
        deduped = []
        for item in entries:
            if item["video_id"] not in seen:
                seen.add(item["video_id"])
                deduped.append(item)
        entries = deduped
    if limit is not None:
        entries = entries[:limit]
    return entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=None)
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--videos", type=Path, default=Path("data/videos"))
    parser.add_argument("--tar", type=Path, required=True)
    parser.add_argument(
        "--selectors", nargs="+", default=["uniform", "motion", "motion-v2"]
    )
    parser.add_argument("--budgets", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--split", default=None, help="calibration or evaluation")
    parser.add_argument(
        "--unique-videos",
        action="store_true",
        help="Evaluate once per unique video_id (for query-agnostic selectors)",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    intervals = load_intervals(args.tar)
    questions = _load_entries(
        pilot=args.pilot,
        questions_json=args.questions,
        videos=args.videos,
        split=args.split,
        unique_videos=args.unique_videos,
        limit=args.limit,
    )
    scans = Scans()
    rows, skipped = [], []
    for question in questions:
        path = question["video_path"]
        interval = intervals.get(question["video_id"])
        if not path.exists() or interval is None:
            skipped.append(question["question_id"])
            continue
        duration_ms, _, _ = probe(path)
        for name in args.selectors:
            for budget in args.budgets:
                times = scans.select(
                    name, path, budget, duration_ms, question["question"]
                )
                loose = capture_stats(times, interval, TOLERANCE_MS)
                strict = capture_stats(times, interval, 0)
                rows.append(
                    {
                        "question_id": question["question_id"],
                        "video_id": question["video_id"],
                        "selector": name,
                        "budget": budget,
                        "times_ms": times,
                        "interval_ms": list(interval),
                        "duration_ms": duration_ms,
                        "hit": loose["hit"],
                        "hit_strict": strict["hit"],
                        "inside": loose["inside"],
                        "frames": loose["frames"],
                    }
                )

    scan_cost: dict[str, list[float]] = {}
    for key, (_, seconds) in scans.cache.items():
        scan_cost.setdefault(key[0], []).append(seconds)
    table = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "capture.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    lines = [
        (
            "| Selector | Frames | N | Any frame on event (±1 s) | Any frame on event "
            "(strict) | Share of frames on event |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for r in table:
        lines.append(
            f"| {r['selector']} | {r['budget']} | {r['n']} | {r['hit_rate']:.0%} | "
            f"{r['hit_rate_strict']:.0%} | {r['frames_inside']:.0%} |"
        )
    lines.append("")
    for name, seconds in sorted(scan_cost.items()):
        lines.append(
            f"- {name} scan: {statistics.mean(seconds):.2f} s per video "
            f"({len(seconds)} scans)"
        )
    if skipped:
        lines.append(f"- skipped {len(skipped)} entries (missing video or interval)")
    summary = "\n".join(lines) + "\n"
    (args.out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
