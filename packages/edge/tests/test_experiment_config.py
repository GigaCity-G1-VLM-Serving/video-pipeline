"""Tests for experiment config loading, frame disk caching, and end-to-end dry runs."""

import csv
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from gigacity_contracts import EdgeRecord, InferenceRequest
from gigacity_edge.experiment import (
    CSV_FIELDS,
    ExperimentConfig,
    PreprocessingConfig,
    load_config,
    prepare_encoded_frames,
    prepare_frames,
    run_experiment,
)
from gigacity_edge.standins.mock_central import mock_result


def _make_video(path, *, frames: int = 12, fps: int = 6) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 120)
    )
    assert writer.isOpened()
    try:
        for idx in range(frames):
            img = np.zeros((120, 160, 3), dtype=np.uint8)
            cv2.rectangle(
                img, (10 + idx * 5, 20), (50 + idx * 5, 60), (255, 255, 255), -1
            )
            writer.write(img)
    finally:
        writer.release()


def _write_yaml(path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def test_load_config_expands_env_and_rejects_extra_fields(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_VLLM_URL", "http://127.0.0.1:9999")
    monkeypatch.delenv("TEST_RUN_SUFFIX", raising=False)

    cfg_path = tmp_path / "exp.yaml"
    _write_yaml(
        cfg_path,
        f"""
run_name: smoke_${{TEST_RUN_SUFFIX:-local}}
dataset:
  questions_path: {tmp_path / "questions.json"}
endpoint:
  mode: direct_vllm
  base_url: ${{TEST_VLLM_URL}}
  model: qwen2.5-vl-7b
arms:
  - name: fixed_u
    selector: uniform
    budget: 4
output_dir: {tmp_path / "out"}
""",
    )
    cfg = load_config(cfg_path)
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.run_name == "smoke_local"
    assert cfg.endpoint.base_url == "http://127.0.0.1:9999"

    # Extra unknown field must be rejected by ConfigDict(extra="forbid").
    bad_extra = tmp_path / "bad_extra.yaml"
    _write_yaml(
        bad_extra,
        cfg_path.read_text(encoding="utf-8") + "unexpected_key: 123\n",
    )
    with pytest.raises(ValidationError):
        load_config(bad_extra)

    # Unknown selector must be rejected.
    bad_sel = tmp_path / "bad_sel.yaml"
    _write_yaml(
        bad_sel,
        cfg_path.read_text(encoding="utf-8").replace(
            "selector: uniform", "selector: bogus"
        ),
    )
    with pytest.raises(ValueError, match="unknown selector"):
        load_config(bad_sel)


def test_prepare_encoded_frames_uses_disk_cache(tmp_path, monkeypatch):
    video_path = tmp_path / "clip.avi"
    _make_video(video_path, frames=10, fps=5)
    cache_dir = tmp_path / "cache"
    prep = PreprocessingConfig(max_image_side=112, jpeg_quality=80)

    dur1, frames1, sel1 = prepare_encoded_frames(
        video_path,
        "motion-v2",
        4,
        roi_zoom=False,
        selector_params={"scan_fps": 5},
        prep=prep,
        cache_dir=cache_dir,
    )
    assert dur1 == 2000
    assert len(frames1) == 4
    assert len(list(cache_dir.glob("*.json"))) == 1

    # Ensure second call serves strictly from disk cache without probing/selecting video.
    def _boom(*args, **kwargs):
        raise AssertionError("should have hit disk cache")

    monkeypatch.setattr("gigacity_edge.experiment.probe", _boom)
    monkeypatch.setattr("gigacity_edge.experiment.select_frames", _boom)

    dur2, frames2, sel2 = prepare_encoded_frames(
        video_path,
        "motion-v2",
        4,
        roi_zoom=False,
        selector_params={"scan_fps": 5},
        prep=prep,
        cache_dir=cache_dir,
    )
    assert dur2 == dur1
    assert sel2 == sel1
    assert frames2 == frames1


class _FakeVllmHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI chat completions fake server with deterministic logprobs."""

    requests_seen: ClassVar[list[dict]] = []

    def log_message(self, format, *args):
        return

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        self.__class__.requests_seen.append(payload)

        content = payload["messages"][0]["content"]
        n_images = sum(1 for item in content if item.get("type") == "image_url")
        question_text = content[-1]["text"]

        # Make "v1" uncertain at small frame budget (n_images <= 2) so adaptive escalates,
        # and confident at larger frame budget or for "v2".
        if "clip_one" in question_text and n_images <= 2:
            answer = "No"
            p_yes, p_no = 0.50, 0.50
        elif "clip_one" in question_text:
            answer = "Yes"
            p_yes, p_no = 0.95, 0.05
        else:
            answer = "No"
            p_yes, p_no = 0.05, 0.95

        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {"content": answer},
                        "logprobs": {
                            "content": [
                                {
                                    "token": answer,
                                    "top_logprobs": [
                                        {"token": "Yes", "logprob": math.log(p_yes)},
                                        {"token": "No", "logprob": math.log(p_no)},
                                    ],
                                }
                            ]
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100 * n_images, "completion_tokens": 1},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_run_experiment_dry_run_fixed_and_adaptive(tmp_path):
    v1 = tmp_path / "v1.avi"
    v2 = tmp_path / "v2.avi"
    _make_video(v1, frames=12, fps=6)
    _make_video(v2, frames=12, fps=6)

    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            [
                {
                    "case_id": "case_1",
                    "video_id": "vid_1",
                    "video": str(v1),
                    "question": "Did clip_one have a crash?",
                },
                {
                    "case_id": "case_2",
                    "video_id": "vid_2",
                    "video": str(v2),
                    "question": "Did clip_two have a crash?",
                },
            ]
        ),
        encoding="utf-8",
    )

    _FakeVllmHandler.requests_seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeVllmHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cfg_path = tmp_path / "run.yaml"
        _write_yaml(
            cfg_path,
            f"""
run_name: dry_run
dataset:
  questions_path: {questions_path}
endpoint:
  mode: direct_vllm
  base_url: http://127.0.0.1:{server.server_port}
  model: fake-qwen
  concurrency: 1
arms:
  - name: fixed_motion
    selector: motion-v2
    budget: 3
  - name: adaptive_uniform
    selector: uniform
    adaptive:
      initial_budget: 2
      escalated_budget: 4
      low_threshold: 0.15
      high_threshold: 0.85
output_dir: {tmp_path / "out"}
frame_cache_dir: {tmp_path / "cache"}
""",
        )
        cfg = load_config(cfg_path)

        # Prepare-only warms cache and writes no CSV.
        assert run_experiment(cfg, prepare_only=True) is None
        assert len(list((tmp_path / "cache").glob("*.json"))) == 6

        out_csv = run_experiment(cfg)
    finally:
        server.shutdown()
        server.server_close()

    assert out_csv is not None and out_csv.is_file()
    assert (tmp_path / "out" / "dry_run.config.json").is_file()

    with out_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == CSV_FIELDS
        rows = list(reader)

    assert len(rows) == 4
    by_key = {(r["arm"], r["case_id"]): r for r in rows}

    # Fixed arm: 3 frames each, never escalated.
    assert by_key[("fixed_motion", "case_1")]["frames"] == "3"
    assert by_key[("fixed_motion", "case_1")]["stage2_escalated"] == "0"
    assert by_key[("fixed_motion", "case_2")]["frames"] == "3"
    assert by_key[("fixed_motion", "case_2")]["status"] == "completed"

    # Adaptive arm: case_1 uncertain (p=0.5) -> escalates (2 + 4 = 6 frames, answer=yes);
    # case_2 confident (p=0.05) -> halts at Stage 1 (2 frames, answer=no).
    r_esc = by_key[("adaptive_uniform", "case_1")]
    assert r_esc["stage2_escalated"] == "1"
    assert r_esc["frames"] == "6"
    assert r_esc["prompt_tokens"] == "600"
    assert r_esc["answer"] == "yes"

    r_halt = by_key[("adaptive_uniform", "case_2")]
    assert r_halt["stage2_escalated"] == "0"
    assert r_halt["frames"] == "2"
    assert r_halt["prompt_tokens"] == "200"
    assert r_halt["answer"] == "no"


def test_run_experiment_resume_skips_completed_cases(tmp_path):
    video_a = tmp_path / "r1.mp4"
    video_b = tmp_path / "r2.mp4"
    _make_video(video_a, frames=12)
    _make_video(video_b, frames=12)
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            [
                {
                    "case_id": "c1",
                    "video_id": "r1.mp4",
                    "video": str(video_a),
                    "question": "Crash in r1?",
                },
                {
                    "case_id": "c2",
                    "video_id": "r2.mp4",
                    "video": str(video_b),
                    "question": "Crash in r2?",
                },
            ]
        ),
        encoding="utf-8",
    )

    calls: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            q_text = body["messages"][0]["content"][-1]["text"]
            calls.append(q_text)
            payload = {
                "choices": [
                    {
                        "message": {"content": "Yes"},
                        "logprobs": {
                            "content": [
                                {
                                    "token": "Yes",
                                    "logprob": math.log(0.9),
                                    "top_logprobs": [
                                        {"token": "Yes", "logprob": math.log(0.9)},
                                        {"token": "No", "logprob": math.log(0.1)},
                                    ],
                                }
                            ]
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100},
            }
            encoded = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        cfg_path = tmp_path / "resume.yaml"
        cfg_path.write_text(
            f"""
run_name: resume_run
dataset:
  questions_path: {questions_path}
endpoint:
  mode: direct_vllm
  base_url: http://127.0.0.1:{server.server_port}
  model: fake-qwen
  concurrency: 1
arms:
  - name: u2
    selector: uniform
    budget: 2
output_dir: {tmp_path / "out"}
""",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        out_csv = tmp_path / "out" / "resume_run.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        # Seed c1 as already completed before calling resume=True.
        with out_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerow(
                {
                    "case_id": "c1",
                    "video_id": "r1.mp4",
                    "arm": "u2",
                    "selector": "uniform",
                    "model": "fake-qwen",
                    "frames": 2,
                    "dimensions": "64x64",
                    "jpeg_bytes": 100,
                    "json_bytes": 200,
                    "prompt_tokens": 100,
                    "round_trip_ms": 10,
                    "select_ms": 0,
                    "status": "completed",
                    "yes_probability": 0.9,
                    "answer": "yes",
                    "answer_text": "Yes",
                    "stage2_escalated": "0",
                }
            )

        res = run_experiment(cfg, resume=True)
        assert res == out_csv
        # Running resume again when all tasks are complete makes zero new calls.
        assert run_experiment(cfg, resume=True) == out_csv
    finally:
        server.shutdown()
        server.server_close()

    assert len(calls) == 1
    assert "r2" in calls[0]
    with out_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["case_id"] for r in rows] == ["c1", "c2"]


class _TokenCentralHandler(BaseHTTPRequestHandler):
    """A stand-in C endpoint that accepts only ``Bearer good-token``."""

    authorizations: ClassVar[list[str | None]] = []

    def log_message(self, *args):
        return

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        supplied = self.headers.get("Authorization")
        self.authorizations.append(supplied)
        if supplied != "Bearer good-token":
            self.send_response(401)
            self.end_headers()
            return
        request = InferenceRequest.model_validate_json(body)
        data = mock_result(request, 1, base_ms=0, per_frame_ms=0).model_dump_json()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data.encode())


def _central_api_config(tmp_path, url: str, run_name: str) -> ExperimentConfig:
    video = tmp_path / "c1.avi"
    _make_video(video, frames=12, fps=6)
    questions = tmp_path / "questions.json"
    questions.write_text(
        json.dumps(
            [
                {
                    "case_id": "case_1",
                    "video_id": "vid_1",
                    "video": str(video),
                    "question": "Did a crash occur?",
                }
            ]
        ),
        encoding="utf-8",
    )
    return ExperimentConfig.model_validate(
        {
            "run_name": run_name,
            "dataset": {"questions_path": str(questions)},
            "endpoint": {
                "mode": "central_api",
                "base_url": url,
                "model": "central",
                "concurrency": 1,
                "timeout_s": 5,
            },
            "arms": [{"name": "uniform-2", "selector": "uniform", "budget": 2}],
            "output_dir": str(tmp_path / "out"),
        }
    )


def _single_row(path) -> dict:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    return rows[0]


@pytest.mark.parametrize(
    ("env_token", "central_token", "expected_status"),
    [
        ("good-token", None, "completed"),  # from endpoint.token_env
        ("wrong-token", "good-token", "completed"),  # orchestrator override wins
        ("wrong-token", None, "http_401"),
        (None, None, "http_401"),  # no header at all
    ],
)
def test_central_api_runs_send_the_infer_token(
    tmp_path, monkeypatch, env_token, central_token, expected_status
):
    if env_token is None:
        monkeypatch.delenv("CENTRAL_INFER_TOKEN", raising=False)
    else:
        monkeypatch.setenv("CENTRAL_INFER_TOKEN", env_token)
    _TokenCentralHandler.authorizations = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _TokenCentralHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        config = _central_api_config(tmp_path, url, "token_run")
        out_csv = run_experiment(config, central_token=central_token)
    finally:
        server.shutdown()
        server.server_close()

    row = _single_row(out_csv)
    assert row["status"] == expected_status
    assert int(row["json_bytes"]) > int(row["jpeg_bytes"]) > 0
    if expected_status == "completed":
        assert row["answer"] in ("yes", "no")
    # The token never reaches the CSV or the saved config.
    saved = (tmp_path / "out" / "token_run.config.json").read_text(encoding="utf-8")
    for secret in ("good-token", "wrong-token"):
        assert secret not in out_csv.read_text(encoding="utf-8")
        assert secret not in saved
    sent = _TokenCentralHandler.authorizations[0]
    expected_header = (
        None
        if env_token is None and central_token is None
        else f"Bearer {central_token or env_token}"
    )
    assert sent == expected_header


def test_prepare_frames_times_decode_and_encode_and_caches_them(tmp_path):
    video_path = tmp_path / "timed.avi"
    _make_video(video_path, frames=10, fps=5)
    cache_dir = tmp_path / "cache"
    args = {
        "roi_zoom": False,
        "selector_params": {},
        "prep": PreprocessingConfig(max_image_side=112, jpeg_quality=80),
        "cache_dir": cache_dir,
    }

    first = prepare_frames(video_path, "uniform", 4, **args)
    second = prepare_frames(video_path, "uniform", 4, **args)

    assert not first.from_cache
    assert first.decode_ms >= 0 and first.encode_ms >= 0
    assert second.from_cache
    assert (second.decode_ms, second.encode_ms) == (first.decode_ms, first.encode_ms)
    assert second.frames == first.frames


def test_cache_entries_without_timings_are_recomputed(tmp_path):
    video_path = tmp_path / "old.avi"
    _make_video(video_path, frames=10, fps=5)
    cache_dir = tmp_path / "cache"
    args = {
        "roi_zoom": False,
        "selector_params": {},
        "prep": PreprocessingConfig(max_image_side=112, jpeg_quality=80),
        "cache_dir": cache_dir,
    }
    prepare_frames(video_path, "uniform", 4, **args)
    (entry,) = cache_dir.glob("*.json")
    old = json.loads(entry.read_text())
    del old["decode_ms"], old["encode_ms"]  # the format before #28
    entry.write_text(json.dumps(old))

    upgraded = prepare_frames(video_path, "uniform", 4, **args)

    assert not upgraded.from_cache  # timings were measured again
    assert {"decode_ms", "encode_ms"} <= set(json.loads(entry.read_text()))
    assert prepare_frames(video_path, "uniform", 4, **args).from_cache


def test_run_writes_edge_records_and_timing_columns(tmp_path, capsys):
    video = tmp_path / "rec.avi"
    _make_video(video, frames=12, fps=6)
    questions = tmp_path / "questions.json"
    questions.write_text(
        json.dumps(
            [
                {
                    "case_id": "case_1",
                    "video_id": "vid_1",
                    "video": str(video),
                    "question": "Did clip_one have a crash?",
                }
            ]
        ),
        encoding="utf-8",
    )
    _FakeVllmHandler.requests_seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeVllmHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        config = ExperimentConfig.model_validate(
            {
                "run_name": "records",
                "dataset": {"questions_path": str(questions)},
                "endpoint": {
                    "base_url": f"http://127.0.0.1:{server.server_port}",
                    "model": "fake-qwen",
                    "concurrency": 1,
                },
                "arms": [
                    {"name": "uniform-4", "selector": "uniform", "budget": 4},
                    {"name": "uniform-3", "selector": "uniform", "budget": 3},
                    {
                        "name": "adaptive",
                        "selector": "uniform",
                        # The fake server answers p=0.95 at 4 frames; a 0.99 high
                        # threshold makes that uncertain, so stage 2 runs.
                        "adaptive": {
                            "initial_budget": 4,
                            "escalated_budget": 8,
                            "high_threshold": 0.99,
                        },
                    },
                ],
                "output_dir": str(tmp_path / "out"),
            }
        )
        out_csv = run_experiment(config)
    finally:
        server.shutdown()
        server.server_close()

    rows = {row["arm"]: row for row in csv.DictReader(out_csv.open())}
    for row in rows.values():
        assert int(row["decode_ms"]) >= 0 and int(row["encode_ms"]) >= 0
        assert row["frame_cache_hit"] == "0"  # no frame_cache_dir configured

    records_path = tmp_path / "out" / "records.edge_records.jsonl"
    records = [
        EdgeRecord.model_validate_json(line)
        for line in records_path.read_text().splitlines()
    ]
    # uniform-4, plus both adaptive stages (4 then 8); uniform-3 is skipped because
    # the EdgeRecord contract accepts only 4, 8, 16, or 32 frames (#17).
    assert sorted(r.frame_budget for r in records) == [4, 4, 8]
    assert all(r.run_id == "records" and r.status == "sent" for r in records)
    by_window = {r.window.window_id: r for r in records}
    stage2 = by_window["records:case_1:b8"]
    assert len(stage2.selected_capture_ms) == 8
    assert stage2.round_trip_ms is not None
    # Records follow task order: uniform-4, then the adaptive arm's two stages. The
    # adaptive CSV row reports the cost of both stages.
    adaptive = rows["adaptive"]
    assert adaptive["stage2_escalated"] == "1"
    stage1, stage2_record = records[1], records[2]
    assert (stage1.frame_budget, stage2_record.frame_budget) == (4, 8)
    assert int(adaptive["encode_ms"]) == stage1.encode_ms + stage2_record.encode_ms
    assert int(adaptive["decode_ms"]) == stage1.decode_ms + stage2_record.decode_ms
    assert "EdgeRecords skipped (1): frame budget 3" in capsys.readouterr().out


def test_resume_refuses_a_csv_from_an_older_runner(tmp_path):
    video = tmp_path / "old.avi"
    _make_video(video, frames=12, fps=6)
    questions = tmp_path / "questions.json"
    questions.write_text(
        json.dumps(
            [{"case_id": "c1", "video_id": "v1", "video": str(video), "question": "Q?"}]
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    out.mkdir()
    old_fields = [f for f in CSV_FIELDS if f not in ("decode_ms", "encode_ms")]
    with (out / "old_run.csv").open("w", newline="") as handle:
        csv.DictWriter(handle, fieldnames=old_fields).writeheader()
    config = ExperimentConfig.model_validate(
        {
            "run_name": "old_run",
            "dataset": {"questions_path": str(questions)},
            "endpoint": {"base_url": "http://127.0.0.1:9", "model": "m"},
            "arms": [{"name": "u4", "selector": "uniform", "budget": 4}],
            "output_dir": str(out),
        }
    )

    with pytest.raises(ValueError, match="different columns"):
        run_experiment(config, resume=True)
