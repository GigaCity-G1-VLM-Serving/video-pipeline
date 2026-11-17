"""Run a paired frame-coverage/resolution sweep and plot matched ROC curves."""

import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError

from gigacity_edge.frames import probe, read_frames_at, selected_frame
from gigacity_edge.pilot import (
    ACCIDENT_BENCH_BASE,
    SOURCE_PREFIX,
    download,
    questions_for,
    strip_answer_suffix,
)
from gigacity_edge.run import Prepared, build_request
from gigacity_edge.selectors import select, uniform
from gigacity_edge.standins.vllm_shim import (
    build_chat_request,
    call_vllm,
    yes_probability,
)

FIELDS = (
    "case_id",
    "video_id",
    "arm",
    "model",
    "frames",
    "dimensions",
    "jpeg_bytes",
    "json_bytes",
    "prompt_tokens",
    "round_trip_ms",
    "status",
    "yes_probability",
)


def prepare(args):
    with args.pilot_csv.open(newline="") as handle:
        # The published CSV repeats each original case across experiment settings.
        cases = {
            r["question_id"]: (r["video_id"], r["label"])
            for r in csv.DictReader(handle)
            if r["split"] == args.split
        }
    items = json.loads(args.annotations.read_text())["items"]
    ids = sorted({video for video, _ in cases.values()})
    if args.cached_only:
        ids = [video for video in ids if (args.cache / video).is_file()]
    ids = ids[: args.limit]
    if not ids:
        raise SystemExit("No pilot clips match the requested split and cache.")
    args.out.mkdir(parents=True, exist_ok=False)
    samples, labels = [], []
    for case_id, (video_id, label) in sorted(cases.items()):
        if video_id not in ids:
            continue
        video = args.cache / video_id
        if not video.is_file():
            video = args.videos / video_id
            download(ACCIDENT_BENCH_BASE + video_id.removeprefix(SOURCE_PREFIX), video)
        questions = {
            row["answer"].lower(): row for row in questions_for(items, video_id)
        }
        question = strip_answer_suffix(questions[label]["question"])
        samples.append(
            {
                "case_id": case_id,
                "video_id": video_id,
                "video": str(video.resolve()),
                "question": question,
            }
        )
        labels.append({"case_id": case_id, "label": label})
    for name, rows in (("questions", samples), ("labels", labels)):
        (args.out / f"{name}.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Prepared {len(samples)} questions from {len(ids)} clips ({args.split}).")


def payloads(video, cases, args):
    duration, _, frames = probe(video)
    settings = [
        (coverage, budget)
        for coverage in args.coverage
        for budget in (args.budgets if coverage == "selected" else [None])
    ]
    for coverage, budget in settings:
        if coverage == "full-span":
            # Uniform coverage of the entire clip, bounded by the server's image budget.
            count = min(frames, args.full_cap, max(1, math.ceil(duration / 1000)))
            times = uniform(duration, count)
        else:
            times, _ = select("motion", video, min(frames, budget), duration)
        images = read_frames_at(video, times)
        for resolution in args.resolutions:
            arm = (
                f"motion-{budget}-{resolution}" if budget else f"full-span-{resolution}"
            )
            encoded = [
                selected_frame(t, img, resize=resolution == "reduced")
                for t, img in zip(times, images, strict=True)
            ]
            prepared = Prepared(duration, times, encoded, 0, 0, 0)
            for case in cases:
                request = build_request(
                    arm,
                    case["case_id"],
                    case["video_id"],
                    case["question"],
                    len(times),
                    coverage,
                    prepared,
                )
                payload = build_chat_request(request, args.model, logprobs=True)
                yield (
                    payload,
                    {
                        "case_id": case["case_id"],
                        "video_id": case["video_id"],
                        "arm": arm,
                        "model": args.model,
                        "frames": len(times),
                        "dimensions": f"{encoded[0].width}x{encoded[0].height}",
                        "jpeg_bytes": request.total_bytes,
                        "json_bytes": len(json.dumps(payload).encode()),
                    },
                )


def run(args):
    cases_by_video = defaultdict(list)
    for row in json.loads(args.questions.read_text()):
        cases_by_video[row["video"]].append(row)
    if args.limit is not None:
        cases_by_video = dict(list(cases_by_video.items())[: args.limit])
    if not cases_by_video:
        raise SystemExit("Question manifest is empty.")
    key = os.environ.get("VLLM_API_KEY")

    def infer(job):
        payload, row = job
        started = time.perf_counter()
        try:
            response = call_vllm(args.url, key, payload, args.timeout)
            row.update(
                status="completed",
                yes_probability=yes_probability(response),
                prompt_tokens=(response.get("usage") or {}).get("prompt_tokens"),
            )
        except HTTPError as error:
            row.update(status=f"http_{error.code}")
        except (URLError, TimeoutError, OSError, ValueError) as error:
            row.update(status=type(error).__name__)
        row["round_trip_ms"] = round(1000 * (time.perf_counter() - started))
        return row

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.out.open("x", newline="") as handle,
        ThreadPoolExecutor(args.concurrency) as pool,
    ):
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for video, cases in cases_by_video.items():
            for row in pool.map(infer, payloads(Path(video), cases, args)):
                writer.writerow(row)
                handle.flush()
                print(
                    row["case_id"],
                    row["arm"],
                    row["dimensions"],
                    row["frames"],
                    row["status"],
                    row.get("yes_probability"),
                    flush=True,
                )


def roc(scored):
    positives = sum(label == "yes" for _, label in scored)
    negatives = len(scored) - positives
    if not positives or not negatives:
        raise ValueError("ROC requires both Yes and No on the common scored cases.")
    groups = defaultdict(list)
    for score, label in scored:
        groups[score].append(label)
    fpr, tpr = [0.0], [0.0]
    pos = neg = 0
    for score in sorted(groups, reverse=True):
        labels = groups[score]
        pos += labels.count("yes")
        neg += labels.count("no")
        fpr.append(neg / negatives)
        tpr.append(pos / positives)
    auc = sum(
        (x2 - x1) * (y1 + y2) / 2 for x1, x2, y1, y2 in zip(fpr, fpr[1:], tpr, tpr[1:])
    )
    return fpr, tpr, auc


def plot(args):
    import matplotlib.pyplot as plt

    labels = {r["case_id"]: r["label"] for r in json.loads(args.labels.read_text())}
    arms = defaultdict(dict)
    for path in args.csv:
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                scores = arms[row["arm"]]
                if row["case_id"] in scores:
                    raise SystemExit(
                        f"Duplicate case in {row['arm']}: {row['case_id']}"
                    )
                if row["case_id"] not in labels:
                    raise SystemExit(f"Missing label: {row['case_id']}")
                scores[row["case_id"]] = row
    if not arms:
        raise SystemExit("No result rows.")
    common = set.intersection(
        *[
            {
                i
                for i, r in rows.items()
                if r["status"] == "completed" and r["yes_probability"] != ""
            }
            for rows in arms.values()
        ]
    )
    if {labels[i] for i in common} != {"yes", "no"}:
        raise SystemExit("ROC requires shared scored Yes and No questions.")
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 5), sharex=True, sharey=True, layout="constrained"
    )
    panels = dict(zip(("reduced", "source"), axes, strict=True))
    colors = {"motion-4": "C0", "motion-8": "C1", "motion-16": "C2", "full-span": "C3"}
    for arm, rows in sorted(arms.items()):
        coverage = sum(
            r["status"] == "completed" and r["yes_probability"] != ""
            for r in rows.values()
        )
        print(f"{arm}: {coverage}/{len(labels)} scored ({len(rows)} attempted)")
        scored = [(float(rows[i]["yes_probability"]), labels[i]) for i in common]
        x, y, auc = roc(scored)
        setting, resolution = arm.rsplit("-", 1)
        label = (
            setting.replace("motion-", "Motion · ") + " frames"
            if setting.startswith("motion-")
            else "Whole-clip sample"
        )
        panels[resolution].plot(
            x, y, color=colors.get(setting), label=f"{label} · AUC {auc:.3f}"
        )
        completed = [r for r in rows.values() if r["status"] == "completed"]
        latencies = sorted(int(r["round_trip_ms"]) for r in completed)
        p95 = latencies[math.ceil(0.95 * len(latencies)) - 1]
        avg_bytes = sum(int(r["json_bytes"]) for r in completed) / len(completed)
        print(
            f"  matched AUC {auc:.3f}, mean request {avg_bytes / 1000:.1f} kB, p95 {p95} ms"
        )
    for resolution, ax in panels.items():
        ax.plot([0, 1], [0, 1], linestyle=":", color="gray")
        ax.set(
            xlabel="False positive rate on No QA labels",
            xlim=(0, 1),
            ylim=(0, 1.01),
            title="Reduced resolution (448 px cap)"
            if resolution == "reduced"
            else "Source resolution",
        )
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower right")
    axes[0].set_ylabel("True positive rate on Yes QA labels")
    fig.suptitle(f"TAR whole-video QA · {len(common)} common scored questions")
    fig.savefig(args.out, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument(
        "--pilot-csv",
        type=Path,
        default=Path("docs/results/data/2026-11-10-pilot25-answers.csv"),
    )
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--videos", type=Path, default=Path("data/videos"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=("calibration", "evaluation"), required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--cached-only", action="store_true")
    p.set_defaults(func=prepare)
    p = sub.add_parser("run")
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--url", required=True, help="vLLM base URL, without /v1")
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--coverage",
        nargs="+",
        choices=("selected", "full-span"),
        default=("selected",),
    )
    p.add_argument(
        "--budgets", nargs="+", type=int, choices=(4, 8, 16), default=(4, 8, 16)
    )
    p.add_argument(
        "--resolutions",
        nargs="+",
        choices=("reduced", "source"),
        default=("reduced", "source"),
    )
    p.add_argument("--limit", type=int, help="Maximum number of videos")
    p.add_argument("--full-cap", type=int, default=16)
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--timeout", type=float, default=90)
    p.set_defaults(func=run)
    p = sub.add_parser("plot")
    p.add_argument("--csv", type=Path, nargs="+", required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=plot)
    args = parser.parse_args()
    if args.command == "run" and (
        args.full_cap < 1
        or args.concurrency < 1
        or args.timeout <= 0
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error("full-cap, concurrency, and timeout must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
