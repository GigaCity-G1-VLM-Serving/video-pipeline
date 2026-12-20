"""End-to-end mock experiments, the edge agent, and metric aggregation."""

import csv
import json
import math
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import yaml

from gigacity_evaluation.__main__ import main as cli
from gigacity_evaluation.deploy import _serve
from gigacity_evaluation.edge_agent import build_agent
from gigacity_evaluation.metrics import join_windows, summarize_arm


def mock_config(tmp_path: Path, **edge) -> dict:
    return {
        "name": "e2e",
        "seed": 1,
        "infrastructure": {"mode": "local_mock"},
        "central": {"backend": "mock", "mock": {"latency_ms_per_frame": 0}},
        "edge": edge
        or {
            "arms": [
                {"name": "uniform-4", "selector": "uniform", "budget": 4},
                {"name": "motion-v2-32", "selector": "motion-v2", "budget": 32},
            ]
        },
        "workload": {
            "dataset": "synthetic",
            "concurrency": 2,
            "synthetic": {"num_videos": 4, "seconds": 4, "fps": 10},
        },
        "evaluation": {"deadline_ms": 5000},
        "results": {"output_dir": str(tmp_path / "results")},
    }


def write(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data))
    return path


def only_run(tmp_path: Path, name: str = "e2e") -> Path:
    [run] = [
        p for p in (tmp_path / "results" / name).iterdir() if p.name != ".sessions"
    ]
    return run


def test_mock_experiment_end_to_end(tmp_path):
    config = write(tmp_path / "exp.yaml", mock_config(tmp_path))
    assert cli(["run", "--config", str(config)]) == 0
    run = only_run(tmp_path)
    for name in (
        "config.resolved.yaml",
        "metadata.json",
        "summary.json",
        "summary.md",
        "windows.jsonl",
        "requests.csv",
        "inference_results.jsonl",
        "resources.json",
        "edge/job.json",
        "report/summary.json",
    ):
        assert (run / name).is_file(), name
    meta = json.loads((run / "metadata.json").read_text())
    assert meta["status"] == "completed"
    assert meta["is_synthetic"] is True
    assert meta["workload_mode"] == "closed_loop"
    assert meta["dataset"]["questions_fingerprint"]
    assert meta["git"]["commit"]
    summary = json.loads((run / "summary.json").read_text())
    assert set(summary["arms"]) == {"uniform-4", "motion-v2-32"}
    arm = summary["arms"]["motion-v2-32"]
    assert arm["system"]["attempted"] == arm["system"]["completed"] == 4
    assert arm["system"]["central_service_ms_p50"] is not None
    assert arm["quality"]["yes_probability_coverage"] == 1.0
    # Edge cost from A/B's runner (#28): measured, not reported as unavailable.
    for key in ("select_ms_p50", "decode_ms_p50", "encode_ms_p50"):
        assert arm["system"][key] is not None
        assert key not in arm["unavailable"]
    assert "Edge select / decode / encode p50" in (run / "summary.md").read_text()
    windows = [
        json.loads(line) for line in (run / "windows.jsonl").read_text().splitlines()
    ]
    assert len(windows) == 8
    # 32-frame requests went through C and joined to C's records.
    big = [w for w in windows if w["arm"] == "motion-v2-32"]
    assert all(w["frames_sent"] > 16 and w["window_ids"] for w in big)
    assert all(w["label"] in ("yes", "no") for w in windows)
    # Labels never went to the edge.
    edge_configs = list((run / "edge" / "arms").glob("*.config.json"))
    assert edge_configs
    for path in edge_configs:
        assert json.loads(path.read_text())["dataset"]["labels_path"] is None


def test_same_config_gives_the_same_results(tmp_path):
    config = write(
        tmp_path / "exp.yaml", mock_config(tmp_path, selector="uniform", frame_budget=8)
    )
    assert cli(["run", "--config", str(config)]) == 0
    assert cli(["run", "--config", str(config)]) == 0
    runs = sorted(
        p for p in (tmp_path / "results" / "e2e").iterdir() if p.name != ".sessions"
    )
    answers = [
        [
            (w["case_id"], w["prediction"], w["yes_probability"])
            for w in map(json.loads, (r / "windows.jsonl").read_text().splitlines())
        ]
        for r in runs
    ]
    assert answers[0] == answers[1]


def test_sweep_reuses_deployments_and_compares(tmp_path, capsys):
    write(
        tmp_path / "base.yaml",
        mock_config(tmp_path, selector="uniform", frame_budget=4),
    )
    sweep = write(
        tmp_path / "sweep.yaml",
        {
            "name": "budget",
            "base_config": "base.yaml",
            "sweep": {"edge.frame_budget": [4, 16], "workload.concurrency": [1, 2]},
        },
    )
    assert cli(["sweep", "--config", str(sweep)]) == 0
    out = capsys.readouterr().out
    assert out.count("local mock central API") == 1  # one central for 4 runs
    assert out.count("local edge agent") == 1
    [sweep_dir] = (tmp_path / "results" / "budget").iterdir()
    report = (sweep_dir / "comparison.md").read_text()
    assert "1 compatible group(s)" in report
    rows = list(csv.DictReader((sweep_dir / "comparison.csv").open()))
    assert sorted({r["frame_budget"] for r in rows}) == ["16", "4"]
    bytes_by_budget = {
        int(r["frame_budget"]): float(r["request_bytes_mean"]) for r in rows
    }
    assert bytes_by_budget[16] > bytes_by_budget[4]


def test_dry_run_creates_nothing(tmp_path, capsys):
    config = write(tmp_path / "exp.yaml", mock_config(tmp_path))
    assert cli(["run", "--config", str(config), "--dry-run"]) == 0
    assert "runner_configs" in capsys.readouterr().out
    assert not (tmp_path / "results").exists()


def test_invalid_config_exits_2(tmp_path, capsys):
    raw = mock_config(tmp_path)
    raw["workload"]["mode"] = "open_loop"
    assert cli(["run", "--config", str(write(tmp_path / "bad.yaml", raw))]) == 2
    assert "open_loop" in capsys.readouterr().err


def test_edge_failure_is_recorded_and_exits_1(tmp_path):
    # clip-generic needs the optional onnxruntime extra; the edge job fails.
    pytest.importorskip("cv2")
    try:
        import onnxruntime  # noqa: F401

        pytest.skip("onnxruntime installed; clip-generic would not fail")
    except ImportError:
        pass
    config = write(
        tmp_path / "exp.yaml",
        mock_config(tmp_path, selector="clip-generic", frame_budget=4),
    )
    assert cli(["run", "--config", str(config)]) == 1
    meta = json.loads((only_run(tmp_path) / "metadata.json").read_text())
    assert meta["status"] == "failed"
    assert "edge job failed" in meta["error"]


def call(url, token=None, body=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(body).encode() if body is not None else None
    try:
        with urlopen(Request(url, data=data, headers=headers), timeout=5) as response:
            return response.status, json.loads(response.read())
    except HTTPError as error:
        return error.code, json.loads(error.read())


def test_edge_agent_requires_its_token_and_valid_jobs(tmp_path):
    server = build_agent(tmp_path, port=0, token="edge-token")
    stop = _serve(server)
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        assert call(base + "/health")[0] == 200
        assert call(base + "/ready")[0] == 401
        status, info = call(base + "/ready?questions=/nope.json", "edge-token")
        assert status == 200 and info["questions_found"] is False
        assert info["physical_edge_hardware"] is False
        assert call(base + "/v1/jobs", "edge-token", {"run_id": "x"})[0] == 400
        bad = {"run_id": "../x", "configs": [{}]}
        assert call(base + "/v1/jobs", "edge-token", bad)[0] == 400
        assert call(base + "/v1/jobs", None, {"run_id": "x", "configs": []})[0] == 401
    finally:
        stop()


def edge_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "case_id",
        "video_id",
        "arm",
        "selector",
        "frames",
        "json_bytes",
        "round_trip_ms",
        "select_ms",
        "status",
        "yes_probability",
        "answer",
        "answer_text",
        "prompt_tokens",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def test_metrics_keep_failures_and_separate_denominators(tmp_path):
    rows = [
        # case, label, status, answer, p(yes), rtt
        ("c1", "yes", "completed", "yes", 0.9, 100),
        ("c2", "yes", "completed", "no", 0.4, 200),
        ("c3", "no", "completed", "no", 0.1, 6000),  # correct but late
        ("c4", "no", "failed", "", "", 50),
        ("c5", "yes", "http_500", "", "", 10),
    ]
    edge_csv(
        tmp_path / "a.csv",
        [
            {
                "case_id": c,
                "video_id": c,
                "arm": "a",
                "frames": 8,
                "json_bytes": 1000,
                "round_trip_ms": rtt,
                "select_ms": 3,
                "status": s,
                "answer": a,
                "yes_probability": p,
            }
            for c, _l, s, a, p, rtt in rows
        ],
    )
    labels = {c: label for c, label, *_ in rows}
    records = [
        {
            "result": {
                "run_id": "r--a",
                "window_id": f"r--a:{c}:b8",
                "status": "completed",
                "inference_duration_ms": 40,
                "completion_tokens": 1,
                "received_at_unix_ms": 1000,
                "completed_at_unix_ms": 2000,
            }
        }
        for c in ("c1", "c2", "c3")
    ]
    arm = {
        "arm": "a",
        "run_id": "r--a",
        "csv": "a.csv",
        "budget": 8,
        "wall_s": 2.0,
        "started_unix_ms": 0,
        "ended_unix_ms": 10,
    }
    windows = join_windows(
        arms=[arm],
        edge_dir=tmp_path,
        central_records=records,
        labels=labels,
        deadline_ms=5000,
    )
    assert [w["status"] for w in windows] == ["completed"] * 3 + [
        "failed",
        "transport_error",
    ]
    assert (
        windows[0]["central_service_ms"] == 40
        and windows[3]["central_service_ms"] is None
    )
    assert windows[2]["deadline_met"] is False
    summary = summarize_arm(
        windows,
        arm=arm,
        edge_samples=[],
        central_samples=[
            {"unix_ms": "1500", "gpu_util_pct": "80", "kv_cache_usage_pct": "10"},
            {"unix_ms": "9999", "gpu_util_pct": "5"},  # outside the arm: ignored
        ],
        central_records=records,
        has_labels=True,
        endpoint_mode="central_api",
    )
    system, quality = summary["system"], summary["quality"]
    assert system["attempted"] == 5 and system["completed"] == 3
    assert system["failed"] == 1 and system["transport_error"] == 1
    assert system["completion_rate"] == 0.6
    assert system["throughput_rps"] == 1.5
    assert system["deadline_met"] == 2
    assert system["gpu_util_pct_mean"] == 80
    assert quality["confusion"] == {"tp": 1, "fp": 0, "tn": 1, "fn": 1}
    assert quality["accuracy_completed"] == pytest.approx(2 / 3, abs=1e-4)
    assert quality["accuracy_attempted"] == 0.4  # failures count as wrong
    assert quality["correct_on_time_rate"] == 0.2  # c3 was correct but late
    assert quality["recall"] == 0.5 and quality["precision"] == 1.0
    assert quality["roc_auc"] == 1.0
    assert quality["yes_probability_coverage"] == 0.6
    assert summary["unavailable"]["prompt_tokens_mean"]
    assert not math.isnan(quality["f1"])


def test_metrics_without_labels_or_probabilities(tmp_path):
    edge_csv(
        tmp_path / "a.csv",
        [{"case_id": "c1", "status": "completed", "answer": "yes", "round_trip_ms": 5}],
    )
    arm = {"arm": "a", "run_id": "r--a", "csv": "a.csv", "budget": 4}
    windows = join_windows(
        arms=[arm], edge_dir=tmp_path, central_records=[], labels=None, deadline_ms=None
    )
    summary = summarize_arm(
        windows,
        arm=arm,
        edge_samples=[],
        central_samples=[],
        central_records=[],
        has_labels=False,
        endpoint_mode="direct_vllm",
    )
    assert summary["quality"] == {}
    assert summary["unavailable"]["quality"] == "no labels_path configured"
    assert summary["system"]["throughput_rps"] is None
    assert "deadline" in summary["unavailable"]["deadline_throughput_rps"]
