"""Central node: vLLM flag building, launcher lifecycle, and admin endpoints."""

import json
import socket
import sys
import textwrap
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from gigacity_central.launch import (
    Launcher,
    LaunchSpec,
    decode_spec,
    encode_spec,
    gpu_mismatch,
    parse_engine_gauges,
)
from gigacity_central.serving_flags import (
    ServingOverrides,
    prefix_caching_enabled,
    vllm_launch_argv,
    without_flags,
)
from gigacity_contracts import InferenceRequest
from gigacity_edge.client import post_request

EXAMPLE = Path(__file__).resolve().parents[3] / "docs/examples/inference_request.json"


@dataclass
class Profile:
    name: str = "test"
    model_id: str = "Org/Model-FP8"
    hf_revision: str | None = "abc123"
    served_name: str = "model"
    gpu_count: int = 1
    max_model_len: int = 16384
    max_images: int = 32
    gpu_memory_utilization: float = 0.9
    vllm_args: list[str] = field(
        default_factory=lambda: [
            "--max-num-batched-tokens",
            "4096",
            "--no-enable-prefix-caching",
            "--seed",
            "0",
        ]
    )
    env: dict[str, str] = field(default_factory=dict)


def flag_values(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


def test_profile_flags_without_overrides():
    argv = vllm_launch_argv(Profile())
    assert argv[:3] == ["python3", "-m", "vllm.entrypoints.openai.api_server"]
    assert flag_values(argv, "--model") == ["Org/Model-FP8"]
    assert flag_values(argv, "--revision") == ["abc123"]
    assert flag_values(argv, "--limit-mm-per-prompt") == ['{"image":32,"video":0}']
    assert flag_values(argv, "--max-num-batched-tokens") == ["4096"]
    assert flag_values(argv, "--host") == ["127.0.0.1"]
    assert prefix_caching_enabled(argv) is False
    assert "--tensor-parallel-size" not in argv


def test_overrides_replace_profile_flags_once():
    overrides = ServingOverrides(
        max_num_batched_tokens=2048,
        max_num_seqs=8,
        gpu_memory_utilization=0.95,
        kv_cache_dtype="fp8",
        prefix_caching=True,
        max_images=16,
        extra_args=("--mm-processor-cache-gb", "4"),
    )
    argv = vllm_launch_argv(Profile(gpu_count=2), overrides, host="0.0.0.0", port=9000)
    assert flag_values(argv, "--max-num-batched-tokens") == ["2048"]
    assert flag_values(argv, "--max-num-seqs") == ["8"]
    assert flag_values(argv, "--gpu-memory-utilization") == ["0.95"]
    assert flag_values(argv, "--kv-cache-dtype") == ["fp8"]
    assert flag_values(argv, "--limit-mm-per-prompt") == ['{"image":16,"video":0}']
    assert flag_values(argv, "--tensor-parallel-size") == ["2"]
    assert flag_values(argv, "--port") == ["9000"]
    assert prefix_caching_enabled(argv) is True
    assert "--no-enable-prefix-caching" not in argv
    assert flag_values(argv, "--seed") == ["0"]
    assert argv[-2:] == ["--mm-processor-cache-gb", "4"]


@pytest.mark.parametrize(
    "bad",
    [
        {"extra_args": ("--max-num-seqs", "4")},
        {"extra_args": ("--enable-prefix-caching",)},
        {"gpu_memory_utilization": 1.5},
        {"max_num_seqs": 0},
    ],
)
def test_invalid_overrides_are_rejected(bad):
    with pytest.raises(ValueError):
        ServingOverrides(**bad)


def test_without_flags_keeps_values_after_boolean_flags():
    args = ["--no-enable-prefix-caching", "--seed", "0", "--max-num-seqs=4", "--x"]
    assert without_flags(args, {"--no-enable-prefix-caching", "--max-num-seqs"}) == [
        "--seed",
        "0",
        "--x",
    ]


@pytest.mark.parametrize(
    ("gpus", "allowed", "ok"),
    [
        ([{"name": "NVIDIA L40S"}], ["NVIDIA L40S", "NVIDIA L40"], True),
        ([{"name": "NVIDIA H100 80GB HBM3"}], ["NVIDIA H100 80GB HBM3"], True),
        ([{"name": "NVIDIA A100-SXM4-80GB"}], ["NVIDIA L40S"], False),
        ([], ["NVIDIA L40S"], False),
        ([], [], True),
    ],
)
def test_gpu_compatibility(gpus, allowed, ok):
    assert (gpu_mismatch(gpus, allowed) is None) is ok


def test_engine_gauges_from_either_vllm_name():
    text = textwrap.dedent(
        """
        # HELP vllm:kv_cache_usage_perc KV-cache usage.
        vllm:kv_cache_usage_perc{model_name="m"} 0.25
        vllm:num_requests_running{model_name="m"} 3
        vllm:num_requests_waiting{model_name="m"} 1
        """
    )
    assert parse_engine_gauges(text) == {
        "kv_cache_usage_pct": 25.0,
        "requests_running": 3.0,
        "requests_waiting": 1.0,
    }
    old = parse_engine_gauges('vllm:gpu_cache_usage_perc{a="b"} 0.5\n')
    assert old["kv_cache_usage_pct"] == 50.0
    assert parse_engine_gauges("")["kv_cache_usage_pct"] is None


# A stand-in vLLM server process: /health, /metrics, /v1/models, chat completions.
FAKE_VLLM = textwrap.dedent(
    """
    import json, math, sys
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass
        def send(self, body, kind="application/json"):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            if self.path == "/health":
                self.send("")
            elif self.path == "/metrics":
                self.send("vllm:kv_cache_usage_perc 0.1\\n", "text/plain")
            else:
                self.send_response(404); self.end_headers()
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert payload["logprobs"] is True
            top = [{"token": "Yes", "logprob": math.log(0.7)},
                   {"token": "No", "logprob": math.log(0.3)}]
            self.send(json.dumps({
                "choices": [{"message": {"content": "Yes"},
                             "logprobs": {"content": [{"token": "Yes",
                                 "logprob": math.log(0.7), "top_logprobs": top}]}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 1},
            }))

    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
    """
)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def get(url: str, token: str | None = None) -> tuple[int, bytes]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        with urlopen(Request(url, headers=headers), timeout=5) as response:
            return response.status, response.read()
    except HTTPError as error:
        return error.code, error.read()


def wait_for(condition, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.1)
    raise AssertionError("condition not met in time")


def make_spec(tmp_path: Path, argv: list[str], vllm_port: int, **extra) -> LaunchSpec:
    return LaunchSpec(
        vllm_argv=argv,
        vllm_port=vllm_port,
        served_name="model",
        model_id="Org/Model-FP8",
        hf_revision="abc123",
        require_gpu_match=False,
        central_host="127.0.0.1",
        central_port=free_port(),
        state_dir=tmp_path / "state",
        startup_timeout_s=20,
        telemetry_interval_s=0.2,
        failure_grace_s=0,
        **extra,
    )


def test_spec_round_trips_through_the_environment_encoding(tmp_path):
    spec = make_spec(tmp_path, ["vllm"], 8000, metadata={"run": "x"})
    assert decode_spec(encode_spec(spec)) == spec


def test_launcher_serves_through_a_real_engine_process(tmp_path, monkeypatch):
    monkeypatch.setenv("CENTRAL_ADMIN_TOKEN", "admin-secret")
    monkeypatch.setenv("CENTRAL_INFER_TOKEN", "infer-secret")
    script = tmp_path / "fake_vllm.py"
    script.write_text(FAKE_VLLM)
    vllm_port = free_port()
    spec = make_spec(tmp_path, [sys.executable, str(script), str(vllm_port)], vllm_port)
    launcher = Launcher(spec, poll_s=0.1)
    codes = []
    thread = threading.Thread(target=lambda: codes.append(launcher.run()))
    thread.start()
    base = f"http://127.0.0.1:{spec.central_port}"
    try:
        wait_for(lambda: get(base + "/ready")[0] == 200)
        request = InferenceRequest.model_validate_json(EXAMPLE.read_bytes())
        unauthorized, _ = post_request(base, request, timeout=5)
        assert unauthorized.status == "failed"  # 401 without the infer token
        result, _ = post_request(base, request, timeout=5, token="infer-secret")
        assert result.status == "completed"
        assert result.answer == "yes"
        assert result.model_id == "Org/Model-FP8"
        assert result.yes_probability == pytest.approx(0.7)
        assert result.prompt_tokens == 500
        assert not result.is_synthetic

        assert get(base + "/v1/records")[0] == 401
        status, body = get(
            base + f"/v1/records?run_id_prefix={request.run_id}", "admin-secret"
        )
        [line] = body.decode().splitlines()
        assert status == 200
        assert json.loads(line)["result"]["window_id"] == request.window.window_id
        assert get(base + "/v1/records?run_id_prefix=other", "admin-secret")[1] == b""
        info = json.loads(get(base + "/v1/server-info", "admin-secret")[1])
        assert info["phase"] == "ready"
        assert info["engine_argv"][0] == sys.executable
        assert "admin-secret" not in json.dumps(info)
        wait_for(lambda: launcher.telemetry.is_file())
        status, log = get(base + "/v1/logs/launcher", "admin-secret")
        assert status == 200 and b"central API ready" in log
        assert get(base + "/v1/logs/../../etc/passwd", "admin-secret")[0] == 404
    finally:
        launcher.stop.set()
        thread.join(timeout=30)
    assert codes == [0]
    assert launcher.process.poll() is not None  # engine stopped with the launcher


def test_engine_that_exits_marks_the_launch_failed(tmp_path):
    argv = [sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"]
    launcher = Launcher(make_spec(tmp_path, argv, free_port()), poll_s=0.1)
    assert launcher.run() == 1
    assert launcher.phase == "failed"
    assert "status 3" in launcher.error
    assert any("boom" in line for line in launcher.info()["engine_log_tail"])


def test_gpu_mismatch_stops_before_the_engine_starts(tmp_path):
    spec = make_spec(tmp_path, ["false"], free_port()).model_copy(
        update={"require_gpu_match": True, "allowed_gpus": ["NVIDIA L40S"]}
    )
    launcher = Launcher(spec, poll_s=0.1)
    launcher.gpus = [{"name": "NVIDIA A100-SXM4-80GB"}]
    assert launcher.run() == 1
    assert launcher.process is None
    assert "not in the model profile" in launcher.error
