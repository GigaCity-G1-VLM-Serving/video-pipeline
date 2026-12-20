"""Unit tests for the simplified evaluation reporter and plotter."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from gigacity_edge.analysis import auc_sweep, report

BASE_FIELDS = list(auc_sweep.FIELDS)


def write_labels(path: Path, items: list[dict]) -> Path:
    path.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
    return path


def write_csv(path: Path, rows: list[dict], extra_fields: tuple[str, ...] = ()) -> Path:
    fieldnames = BASE_FIELDS + list(extra_fields)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            full = {field: "" for field in fieldnames}
            full.update(row)
            writer.writerow(full)
    return path


def make_row(
    *,
    case_id: str,
    video_id: str,
    arm: str,
    frames: int = 8,
    json_bytes: int = 200_000,
    round_trip_ms: int = 500,
    status: str = "completed",
    yes_probability: float | str = 0.8,
    answer: str = "yes",
    **extra: object,
) -> dict:
    row: dict[str, object] = {
        "case_id": case_id,
        "video_id": video_id,
        "arm": arm,
        "model": "qwen3-vl-30b-a3b",
        "frames": frames,
        "dimensions": "448x252",
        "jpeg_bytes": int(json_bytes * 0.75),
        "json_bytes": json_bytes,
        "prompt_tokens": frames * 140,
        "round_trip_ms": round_trip_ms,
        "status": status,
        "yes_probability": yes_probability,
        "answer": answer,
        "answer_text": answer.capitalize() if answer in ("yes", "no") else answer,
    }
    row.update(extra)
    return row


def test_parse_arm_extracts_selector_budget_and_resolution():
    assert report.parse_arm("motion-16-reduced") == ("motion", 16, "reduced")
    assert report.parse_arm("full-span-source") == ("full-span", None, "source")
    assert report.parse_arm("uniform-8") == ("uniform", 8, None)
    assert report.parse_arm("adaptive-4-16") == ("adaptive", 16, None)
    assert report.parse_arm("v1-motion-24-reduced") == ("v1-motion", 24, "reduced")


def test_compute_roc_auc_exact_and_ties():
    perfect = [(0.9, "yes"), (0.7, "yes"), (0.3, "no"), (0.1, "no")]
    assert report.compute_roc_auc(perfect) == pytest.approx(1.0)

    inverted = [(0.1, "yes"), (0.9, "no")]
    assert report.compute_roc_auc(inverted) == pytest.approx(0.0)

    tied = [(0.5, "yes"), (0.5, "no")]
    assert report.compute_roc_auc(tied) == pytest.approx(0.5)

    single_class = [(0.9, "yes"), (0.8, "yes")]
    assert report.compute_roc_auc(single_class) is None


def test_clip_bootstrap_auc_ci_clusters_and_deterministic_seed():
    # Each video has one Yes and one No question. Within every clip Yes > No,
    # except clip v3 where scores are flipped.
    rows = []
    for idx, (y_prob, n_prob) in enumerate(
        [(0.9, 0.1), (0.85, 0.15), (0.8, 0.2), (0.2, 0.8)]
    ):
        vid = f"v{idx}.mp4"
        rows.append(
            report.EvalRow(
                case_id=f"q{idx}_y",
                video_id=vid,
                arm="motion-8-reduced",
                selector="motion",
                budget=8,
                resolution="reduced",
                frames=8,
                json_bytes=100_000,
                round_trip_ms=500,
                status="completed",
                completed=True,
                yes_probability=y_prob,
                answer="yes",
                label="yes",
                stage2_escalated=None,
            )
        )
        rows.append(
            report.EvalRow(
                case_id=f"q{idx}_n",
                video_id=vid,
                arm="motion-8-reduced",
                selector="motion",
                budget=8,
                resolution="reduced",
                frames=8,
                json_bytes=100_000,
                round_trip_ms=500,
                status="completed",
                completed=True,
                yes_probability=n_prob,
                answer="no",
                label="no",
                stage2_escalated=None,
            )
        )

    ci_a = report.clip_bootstrap_auc_ci(rows, n_draws=200, seed=0)
    ci_b = report.clip_bootstrap_auc_ci(rows, n_draws=200, seed=0)
    assert ci_a == ci_b
    assert ci_a[0] is not None and ci_a[1] is not None
    assert 0.0 <= ci_a[0] <= ci_a[1] <= 1.0

    # Single clip cannot form a bootstrap CI.
    assert report.clip_bootstrap_auc_ci(rows[:2], n_draws=100, seed=0) == (None, None)


def test_matched_roc_partial_coverage_and_failures(tmp_path: Path):
    labels_path = write_labels(
        tmp_path / "labels.json",
        [
            {"case_id": "q1y", "video_id": "v1.mp4", "label": "yes"},
            {"case_id": "q1n", "video_id": "v1.mp4", "label": "no"},
            {"case_id": "q2y", "video_id": "v2.mp4", "label": "yes"},
            {"case_id": "q2n", "video_id": "v2.mp4", "label": "no"},
            {"case_id": "q3y", "video_id": "v3.mp4", "label": "yes"},
            {"case_id": "q3n", "video_id": "v3.mp4", "label": "no"},
        ],
    )

    # Arm A completes all 6; fails on q3n probability separation so standalone AUC < 1.0
    # while matched AUC on {q1y, q1n, q2y, q2n, q3y} is 1.0.
    arm_a_rows = [
        make_row(
            case_id="q1y",
            video_id="v1.mp4",
            arm="motion-8-reduced",
            json_bytes=200_000,
            round_trip_ms=400,
            yes_probability=0.9,
            answer="yes",
        ),
        make_row(
            case_id="q1n",
            video_id="v1.mp4",
            arm="motion-8-reduced",
            json_bytes=200_000,
            round_trip_ms=500,
            yes_probability=0.1,
            answer="no",
        ),
        make_row(
            case_id="q2y",
            video_id="v2.mp4",
            arm="motion-8-reduced",
            json_bytes=200_000,
            round_trip_ms=600,
            yes_probability=0.8,
            answer="yes",
        ),
        make_row(
            case_id="q2n",
            video_id="v2.mp4",
            arm="motion-8-reduced",
            json_bytes=200_000,
            round_trip_ms=700,
            yes_probability=0.2,
            answer="no",
        ),
        make_row(
            case_id="q3y",
            video_id="v3.mp4",
            arm="motion-8-reduced",
            json_bytes=200_000,
            round_trip_ms=800,
            yes_probability=0.7,
            answer="yes",
        ),
        make_row(
            case_id="q3n",
            video_id="v3.mp4",
            arm="motion-8-reduced",
            json_bytes=200_000,
            round_trip_ms=1000,
            yes_probability=0.95,
            answer="yes",
        ),
    ]

    # Arm B has 5 completed and 1 failed (q3n failed -> excluded from matched intersection).
    arm_b_rows = [
        make_row(
            case_id="q1y",
            video_id="v1.mp4",
            arm="uniform-8-reduced",
            json_bytes=150_000,
            round_trip_ms=300,
            yes_probability=0.6,
            answer="yes",
        ),
        make_row(
            case_id="q1n",
            video_id="v1.mp4",
            arm="uniform-8-reduced",
            json_bytes=150_000,
            round_trip_ms=400,
            yes_probability=0.4,
            answer="no",
        ),
        make_row(
            case_id="q2y",
            video_id="v2.mp4",
            arm="uniform-8-reduced",
            json_bytes=150_000,
            round_trip_ms=500,
            yes_probability=0.3,
            answer="no",
        ),
        make_row(
            case_id="q2n",
            video_id="v2.mp4",
            arm="uniform-8-reduced",
            json_bytes=150_000,
            round_trip_ms=600,
            yes_probability=0.2,
            answer="no",
        ),
        make_row(
            case_id="q3y",
            video_id="v3.mp4",
            arm="uniform-8-reduced",
            json_bytes=150_000,
            round_trip_ms=700,
            yes_probability=0.55,
            answer="yes",
        ),
        make_row(
            case_id="q3n",
            video_id="v3.mp4",
            arm="uniform-8-reduced",
            json_bytes=150_000,
            round_trip_ms=9999,
            status="http_500",
            yes_probability="",
            answer="",
        ),
    ]

    csv_a = write_csv(tmp_path / "a.csv", arm_a_rows)
    csv_b = write_csv(tmp_path / "b.csv", arm_b_rows)
    out_dir = tmp_path / "out"

    summary = report.generate_report(
        labels_path=labels_path,
        csv_paths=[csv_a, csv_b],
        out_dir=out_dir,
        plots=False,
        bootstrap_draws=200,
        seed=0,
    )

    assert summary["metadata"]["common_scored_cases"] == 5
    assert summary["metadata"]["clip_count"] == 3
    by_arm = {item["arm"]: item for item in summary["arms"]}

    arm_a = by_arm["motion-8-reduced"]
    assert arm_a["scored"] == 6
    assert arm_a["matched_scored"] == 5
    assert arm_a["partial_coverage"] is True
    assert arm_a["roc_auc"] == pytest.approx(1.0)
    assert arm_a["standalone_roc_auc"] < 1.0
    assert arm_a["accuracy"] == pytest.approx(5 / 6)
    assert arm_a["yes_recall"] == pytest.approx(1.0)
    assert arm_a["no_accuracy"] == pytest.approx(2 / 3)
    assert arm_a["fpr"] == pytest.approx(1 / 3)
    assert arm_a["mean_kb"] == pytest.approx(200.0)
    assert arm_a["p95_s"] == pytest.approx(1.0)

    arm_b = by_arm["uniform-8-reduced"]
    assert arm_b["failed"] == 1
    assert arm_b["completed"] == 5
    assert arm_b["accuracy"] == pytest.approx(4 / 5)
    assert arm_b["yes_recall"] == pytest.approx(2 / 3)
    assert arm_b["no_accuracy"] == pytest.approx(1.0)
    assert arm_b["fpr"] == pytest.approx(0.0)
    # Failed request's 9999 ms must not pollute completed p95 latency.
    assert arm_b["p95_s"] == pytest.approx(0.7)

    md_text = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "partial coverage*" in md_text
    assert "1 failed" in md_text
    assert "standalone AUC" in md_text


def test_adaptive_mean_frames_and_escalation_rate(tmp_path: Path):
    labels_path = write_labels(
        tmp_path / "labels.json",
        [
            {"case_id": "q1", "label": "yes"},
            {"case_id": "q2", "label": "no"},
            {"case_id": "q3", "label": "yes"},
            {"case_id": "q4", "label": "no"},
            {"case_id": "q5", "label": "yes"},
        ],
    )
    rows = [
        make_row(
            case_id="q1",
            video_id="v1.mp4",
            arm="two-stage-4-16",
            frames=16,
            yes_probability=0.9,
            answer="yes",
            selector="adaptive",
            budget=16,
            stage2_escalated="true",
        ),
        make_row(
            case_id="q2",
            video_id="v1.mp4",
            arm="two-stage-4-16",
            frames=4,
            yes_probability=0.1,
            answer="no",
            selector="adaptive",
            budget=16,
            stage2_escalated="false",
        ),
        make_row(
            case_id="q3",
            video_id="v2.mp4",
            arm="two-stage-4-16",
            frames=16,
            yes_probability=0.85,
            answer="yes",
            selector="adaptive",
            budget=16,
            stage2_escalated="1",
        ),
        make_row(
            case_id="q4",
            video_id="v2.mp4",
            arm="two-stage-4-16",
            frames=4,
            yes_probability=0.2,
            answer="no",
            selector="adaptive",
            budget=16,
            stage2_escalated="0",
        ),
        make_row(
            case_id="q5",
            video_id="v3.mp4",
            arm="two-stage-4-16",
            frames=4,
            status="TimeoutError",
            yes_probability="",
            answer="",
            selector="adaptive",
            budget=16,
            stage2_escalated="false",
        ),
    ]
    csv_path = write_csv(
        tmp_path / "adaptive.csv",
        rows,
        extra_fields=("selector", "budget", "stage2_escalated"),
    )

    summary = report.generate_report(
        labels_path=labels_path,
        csv_paths=[csv_path],
        out_dir=tmp_path / "out",
        plots=False,
        bootstrap_draws=100,
    )
    arm = summary["arms"][0]
    assert arm["selector"] == "adaptive"
    assert arm["budget"] == 16
    assert arm["mean_frames"] == pytest.approx(10.0)
    assert arm["escalation_rate"] == pytest.approx(0.5)

    md_text = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "Stage-2 escalation rate" in md_text
    assert "50.0%" in md_text


def test_cli_outputs_json_and_compact_markdown(tmp_path: Path):
    labels_path = write_labels(
        tmp_path / "labels.json",
        [
            {"case_id": "c1", "label": "yes"},
            {"case_id": "c2", "label": "no"},
            {"case_id": "c3", "label": "yes"},
            {"case_id": "c4", "label": "no"},
        ],
    )
    rows = [
        make_row(
            case_id="c1",
            video_id="v1.mp4",
            arm="motion-8-reduced",
            frames=8,
            json_bytes=160_000,
            round_trip_ms=400,
            yes_probability=0.9,
            answer="yes",
        ),
        make_row(
            case_id="c2",
            video_id="v1.mp4",
            arm="motion-8-reduced",
            frames=8,
            json_bytes=160_000,
            round_trip_ms=500,
            yes_probability=0.1,
            answer="no",
        ),
        make_row(
            case_id="c3",
            video_id="v2.mp4",
            arm="motion-8-reduced",
            frames=8,
            json_bytes=160_000,
            round_trip_ms=600,
            yes_probability=0.8,
            answer="yes",
        ),
        make_row(
            case_id="c4",
            video_id="v2.mp4",
            arm="motion-8-reduced",
            frames=8,
            json_bytes=160_000,
            round_trip_ms=700,
            yes_probability=0.2,
            answer="no",
        ),
        make_row(
            case_id="c1",
            video_id="v1.mp4",
            arm="motion-16-reduced",
            frames=16,
            json_bytes=320_000,
            round_trip_ms=800,
            yes_probability=0.95,
            answer="yes",
        ),
        make_row(
            case_id="c2",
            video_id="v1.mp4",
            arm="motion-16-reduced",
            frames=16,
            json_bytes=320_000,
            round_trip_ms=900,
            yes_probability=0.05,
            answer="no",
        ),
        make_row(
            case_id="c3",
            video_id="v2.mp4",
            arm="motion-16-reduced",
            frames=16,
            json_bytes=320_000,
            round_trip_ms=1000,
            yes_probability=0.85,
            answer="yes",
        ),
        make_row(
            case_id="c4",
            video_id="v2.mp4",
            arm="motion-16-reduced",
            frames=16,
            json_bytes=320_000,
            round_trip_ms=1100,
            yes_probability=0.15,
            answer="no",
        ),
    ]
    csv_path = write_csv(tmp_path / "sweep.csv", rows)
    out_dir = tmp_path / "report_out"

    exit_code = report.main(
        [
            "--labels",
            str(labels_path),
            "--csv",
            str(csv_path),
            "--out-dir",
            str(out_dir),
            "--title",
            "Pilot Sweep",
            "--no-plots",
            "--bootstrap-draws",
            "200",
        ]
    )
    assert exit_code == 0

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["title"] == "Pilot Sweep"
    assert summary["metadata"]["common_scored_cases"] == 4
    assert summary["metadata"]["clip_count"] == 2
    assert summary["metadata"]["best_arm_by_auc"] == "motion-8-reduced"
    assert summary["metadata"]["best_arm_by_accuracy"] == "motion-8-reduced"
    assert summary["metadata"]["plots_generated"] == []
    assert "escalation_rate" not in summary["arms"][0]

    md_text = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "# Pilot Sweep" in md_text
    assert "**Takeaway:**" in md_text
    assert (
        "| Arm | Frames | Accuracy | Yes Recall | ROC AUC (95% CI) | Mean kB | p95 Time |"
        in md_text
    )
    assert "## Notes" in md_text


def test_pareto_frontier_filters_dominated_points():
    pts = [
        (100.0, 0.70, "a"),
        (150.0, 0.68, "dominated_higher_cost_lower_auc"),
        (200.0, 0.82, "b"),
        (200.0, 0.80, "dominated_same_cost"),
        (400.0, 0.82, "dominated_tie_auc_higher_cost"),
        (500.0, 0.90, "c"),
    ]
    assert report.pareto_frontier(pts) == [
        (100.0, 0.70, "a"),
        (200.0, 0.82, "b"),
        (500.0, 0.90, "c"),
    ]


def test_plots_skip_gracefully_when_matplotlib_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    labels_path = write_labels(
        tmp_path / "labels.json",
        [{"case_id": "c1", "label": "yes"}, {"case_id": "c2", "label": "no"}],
    )
    csv_path = write_csv(
        tmp_path / "sweep.csv",
        [
            make_row(
                case_id="c1",
                video_id="v1.mp4",
                arm="motion-8-reduced",
                yes_probability=0.9,
                answer="yes",
            ),
            make_row(
                case_id="c2",
                video_id="v1.mp4",
                arm="motion-8-reduced",
                yes_probability=0.1,
                answer="no",
            ),
        ],
    )
    monkeypatch.setitem(sys.modules, "matplotlib", None)

    out_dir = tmp_path / "out"
    exit_code = report.main(
        [
            "--labels",
            str(labels_path),
            "--csv",
            str(csv_path),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert exit_code == 0
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "summary.md").is_file()
    captured = capsys.readouterr()
    assert "matplotlib" in captured.err.lower()


def test_plots_with_stubbed_matplotlib(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Exercise plot code paths even when matplotlib is absent from the venv."""
    recorded: dict[str, object] = {
        "backends": [],
        "saved": [],
        "plots": 0,
        "scatters": 0,
    }

    class FakeSpine:
        def set_visible(self, visible: bool) -> None:
            pass

    class FakeAx:
        def __init__(self) -> None:
            self.spines = {"top": FakeSpine(), "right": FakeSpine()}
            self._handles: list[str] = []
            self._labels: list[str] = []

        def plot(self, x, y, **kwargs):
            recorded["plots"] = int(recorded["plots"]) + 1
            if "label" in kwargs:
                self._handles.append(kwargs["label"])
                self._labels.append(kwargs["label"])

        def scatter(self, x, y, **kwargs):
            recorded["scatters"] = int(recorded["scatters"]) + 1
            if "label" in kwargs:
                self._handles.append(kwargs["label"])
                self._labels.append(kwargs["label"])

        def annotate(self, text, xy, **kwargs):
            pass

        def set_xlabel(self, label):
            pass

        def set_ylabel(self, label):
            pass

        def set_title(self, title):
            pass

        def grid(self, *args, **kwargs):
            pass

        def get_legend_handles_labels(self):
            return self._handles, self._labels

    class FakeFig:
        def legend(self, *args, **kwargs):
            pass

        def suptitle(self, title):
            pass

        def savefig(self, path: Path, **kwargs):
            path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            recorded["saved"].append(path.name)

    fake_plt = types.ModuleType("matplotlib.pyplot")
    fake_plt.subplots = lambda *a, **kw: (FakeFig(), (FakeAx(), FakeAx()))
    fake_plt.close = lambda fig: None

    fake_mpl = types.ModuleType("matplotlib")
    fake_mpl.use = lambda backend: recorded["backends"].append(backend)
    fake_mpl.pyplot = fake_plt

    monkeypatch.setitem(sys.modules, "matplotlib", fake_mpl)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", fake_plt)

    summary = {
        "arms": [
            {
                "arm": "motion-8-reduced",
                "selector": "motion",
                "resolution": "reduced",
                "mean_frames": 8.0,
                "roc_auc": 0.75,
                "accuracy": 0.70,
                "mean_kb": 150.0,
                "p95_s": 0.8,
            },
            {
                "arm": "motion-16-reduced",
                "selector": "motion",
                "resolution": "reduced",
                "mean_frames": 16.0,
                "roc_auc": 0.85,
                "accuracy": 0.80,
                "mean_kb": 300.0,
                "p95_s": 1.2,
            },
        ]
    }
    paths = report.generate_plots(summary, tmp_path / "plots", title="Test")
    assert [p.name for p in paths] == [
        "01_quality_vs_frames.png",
        "02_quality_vs_cost.png",
    ]
    assert recorded["backends"] == ["Agg"]
    assert recorded["saved"] == ["01_quality_vs_frames.png", "02_quality_vs_cost.png"]
    assert recorded["plots"] >= 4
    assert recorded["scatters"] >= 4


def test_real_png_generation_when_matplotlib_installed(tmp_path: Path):
    if importlib.util.find_spec("matplotlib") is None:
        pytest.skip("matplotlib is not installed in the current environment")

    labels_path = write_labels(
        tmp_path / "labels.json",
        [
            {"case_id": "c1", "label": "yes"},
            {"case_id": "c2", "label": "no"},
            {"case_id": "c3", "label": "yes"},
            {"case_id": "c4", "label": "no"},
        ],
    )
    csv_path = write_csv(
        tmp_path / "sweep.csv",
        [
            make_row(
                case_id="c1",
                video_id="v1.mp4",
                arm="motion-8-reduced",
                frames=8,
                json_bytes=150_000,
                round_trip_ms=500,
                yes_probability=0.8,
                answer="yes",
            ),
            make_row(
                case_id="c2",
                video_id="v1.mp4",
                arm="motion-8-reduced",
                frames=8,
                json_bytes=150_000,
                round_trip_ms=600,
                yes_probability=0.2,
                answer="no",
            ),
            make_row(
                case_id="c3",
                video_id="v2.mp4",
                arm="motion-8-reduced",
                frames=8,
                json_bytes=150_000,
                round_trip_ms=700,
                yes_probability=0.75,
                answer="yes",
            ),
            make_row(
                case_id="c4",
                video_id="v2.mp4",
                arm="motion-8-reduced",
                frames=8,
                json_bytes=150_000,
                round_trip_ms=800,
                yes_probability=0.25,
                answer="no",
            ),
        ],
    )
    out_dir = tmp_path / "out"
    report.main(
        [
            "--labels",
            str(labels_path),
            "--csv",
            str(csv_path),
            "--out-dir",
            str(out_dir),
        ]
    )
    for name in ("01_quality_vs_frames.png", "02_quality_vs_cost.png"):
        png = out_dir / name
        assert png.is_file() and png.stat().st_size > 0
