"""C-owned HTTP entry point for the draft B-to-C inference contract.

Endpoints:

- ``GET /health``: the C process is up.
- ``GET /ready``: C can serve; with a vLLM backend this also checks vLLM's /health.
- ``POST /v1/infer``: the shared ``InferenceRequest`` -> ``InferenceResult`` call.
  When ``CENTRAL_INFER_TOKEN`` is set it needs ``Authorization: Bearer <token>``;
  without it the call returns 401. On RunPod the API is reachable through a public
  proxy URL, so set the token there.

Collection endpoints for the experiment orchestrator (``gigacity_evaluation``).
When ``CENTRAL_ADMIN_TOKEN`` is set they need ``Authorization: Bearer <token>``:

- ``GET /v1/records?run_id_prefix=<p>``: JSON lines that C logged with
  ``--results-log``, one per answered request, for runs whose ``run_id`` is ``p`` or
  starts with ``p--``.
- ``GET /v1/server-info``: how this server and its engine were started.
- ``GET /v1/telemetry``: GPU and engine samples (CSV) written by the launcher.
- ``GET /v1/engine-metrics``: vLLM's Prometheus ``/metrics`` text, passed through.
- ``GET /v1/logs/<name>``: a log file the launcher registered (``vllm``, ``launcher``).

``inference_duration_ms`` in a result is C's monotonic time around the backend call,
including C's HTTP call to vLLM. It is central service time, not GPU time.
"""

import argparse
import base64
import binascii
import hmac
import json
import os
import string
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

from gigacity_central.backends import (
    USER_AGENT,
    Backend,
    BackendAnswer,
    BackendError,
    synthetic_backend,
    vllm_backend,
    vllm_model_root,
)
from gigacity_contracts import InferenceRequest, InferenceResult

JPEG_DATA_URI = "data:image/jpeg;base64,"
ADMIN_TOKEN_ENV = "CENTRAL_ADMIN_TOKEN"
INFER_TOKEN_ENV = "CENTRAL_INFER_TOKEN"
ADMIN_PATHS = ("/v1/records", "/v1/server-info", "/v1/telemetry", "/v1/engine-metrics")


def validate_frames(request: InferenceRequest) -> None:
    """Validate the proposed inline JPEG transport before calling the backend."""
    for frame in request.frames:
        if frame.codec != "jpeg" or not frame.data_ref.startswith(JPEG_DATA_URI):
            raise ValueError("frames must use inline JPEG data URIs")
        encoded = frame.data_ref.removeprefix(JPEG_DATA_URI)
        try:
            payload = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError("frame data URI must contain valid base64") from error
        if len(payload) != frame.byte_count:
            raise ValueError("frame byte_count must match the decoded payload size")


def http_get_ok(url: str, timeout: float = 5.0) -> bool:
    try:
        with urlopen(
            Request(url, headers={"User-Agent": USER_AGENT}), timeout=timeout
        ) as response:
            return response.status == 200
    except (OSError, ValueError):
        return False


def record_matches(run_id: str, prefix: str | None) -> bool:
    """Runs of one experiment share a prefix: ``<run>`` or ``<run>--<arm>``."""
    return prefix is None or run_id == prefix or run_id.startswith(prefix + "--")


class ResultsLog:
    """Append-only JSON lines of every answered request, safe across threads."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, request: InferenceRequest, result: InferenceResult) -> None:
        line = json.dumps(
            {
                "result": result.model_dump(mode="json"),
                "request": {
                    "selector": request.selector,
                    "frame_count": len(request.frames),
                    "total_bytes": request.total_bytes,
                    "budget_id": request.budget_id,
                    "source_video_id": request.window.source_video_id,
                    "camera_id": request.window.camera_id,
                },
            },
            separators=(",", ":"),
        )
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def read(self, run_id_prefix: str | None) -> bytes:
        if not self.path.is_file():
            return b""
        with self._lock:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        kept = [
            line
            for line in lines
            if line.strip()
            and record_matches(json.loads(line)["result"]["run_id"], run_id_prefix)
        ]
        return ("\n".join(kept) + "\n").encode() if kept else b""


def build_server(
    backend: Backend,
    *,
    model_id: str,
    is_synthetic: bool,
    host: str = "127.0.0.1",
    port: int = 8200,
    results_log: Path | None = None,
    server_info: Callable[[], dict] | None = None,
    telemetry_path: Path | None = None,
    engine_metrics_url: str | None = None,
    ready_check: Callable[[], bool] | None = None,
    admin_token: str | None = None,
    log_files: dict[str, Path] | None = None,
    infer_token: str | None = None,
) -> ThreadingHTTPServer:
    """Serve the shared contract using an injected inference backend.

    ``admin_token`` protects the collection endpoints and ``infer_token`` protects
    ``POST /v1/infer``. Either one left unset leaves its endpoints open.
    """
    log = ResultsLog(results_log) if results_log is not None else None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            # Keep request lines out of stderr; results go to the results log.
            return

        def send_body(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status: int, data: dict) -> None:
            self.send_body(status, json.dumps(data).encode(), "application/json")

        def authorized(self, token: str | None = admin_token) -> bool:
            if not token:
                return True
            supplied = self.headers.get("Authorization", "")
            return hmac.compare_digest(supplied, f"Bearer {token}")

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            path = url.path
            if path == "/health":
                self.send_body(200, b"ok", "text/plain")
                return
            if path == "/ready":
                ready = ready_check() if ready_check is not None else True
                self.send_json(200 if ready else 503, {"ready": ready})
                return
            is_log = path.startswith("/v1/logs/")
            if path not in ADMIN_PATHS and not is_log:
                self.send_error(404)
                return
            if not self.authorized():
                self.send_json(401, {"error": "unauthorized"})
                return
            if is_log:
                log_path = (log_files or {}).get(path.removeprefix("/v1/logs/"))
                if log_path is not None and log_path.is_file():
                    self.send_body(200, log_path.read_bytes(), "text/plain")
                else:
                    self.send_json(404, {"error": "no such log"})
            elif path == "/v1/records":
                prefix = parse_qs(url.query).get("run_id_prefix", [None])[0]
                body = log.read(prefix) if log is not None else b""
                self.send_body(200, body, "application/x-ndjson")
            elif path == "/v1/server-info":
                info = server_info() if server_info is not None else {}
                self.send_json(
                    200,
                    {"model_id": model_id, "is_synthetic": is_synthetic, **info},
                )
            elif path == "/v1/telemetry":
                if telemetry_path is not None and telemetry_path.is_file():
                    self.send_body(200, telemetry_path.read_bytes(), "text/csv")
                else:
                    self.send_json(404, {"error": "no telemetry recorded"})
            elif path == "/v1/engine-metrics":
                self.send_engine_metrics()

        def send_engine_metrics(self) -> None:
            if engine_metrics_url is None:
                self.send_json(404, {"error": "no inference engine metrics"})
                return
            try:
                with urlopen(
                    Request(engine_metrics_url, headers={"User-Agent": USER_AGENT}),
                    timeout=5,
                ) as response:
                    body = response.read()
            except OSError:
                self.send_json(502, {"error": "engine metrics unavailable"})
                return
            self.send_body(200, body, "text/plain; version=0.0.4")

        def do_POST(self) -> None:
            if self.path != "/v1/infer":
                self.send_error(404)
                return
            if not self.authorized(infer_token):
                self.send_json(401, {"error": "unauthorized"})
                return

            received_ms = time.time_ns() // 1_000_000
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    raise ValueError("request body required")
                request = InferenceRequest.model_validate_json(self.rfile.read(length))
                validate_frames(request)
            except ValueError:
                self.send_body(
                    400, b'{"error":"invalid inference request"}', "application/json"
                )
                return

            started = time.perf_counter()
            try:
                output = backend(request)
            except BackendError:
                status = "failed"
                details = BackendAnswer(text=None)
                answer = None
                frames_used = 0
            else:
                status = "completed"
                details = (
                    output
                    if isinstance(output, BackendAnswer)
                    else BackendAnswer(text=output)
                )
                words = (details.text or "").lower().split(maxsplit=1)
                first_word = words[0].strip(string.punctuation) if words else ""
                answer = first_word if first_word in ("yes", "no") else "unparsed"
                frames_used = len(request.frames)

            result = InferenceResult(
                run_id=request.run_id,
                window_id=request.window.window_id,
                status=status,
                answer_text=details.text,
                answer=answer,
                yes_probability=details.yes_probability,
                model_id=model_id,
                frames_used=frames_used,
                prompt_tokens=details.prompt_tokens,
                completion_tokens=details.completion_tokens,
                received_at_unix_ms=received_ms,
                completed_at_unix_ms=time.time_ns() // 1_000_000,
                inference_duration_ms=round((time.perf_counter() - started) * 1000),
                is_synthetic=is_synthetic,
            )
            if log is not None:
                try:
                    log.append(request, result)
                except OSError as error:
                    print(f"results log write failed: {error}", flush=True)
            self.send_body(200, result.model_dump_json().encode(), "application/json")

    return ThreadingHTTPServer((host, port), Handler)


def file_info(path: Path | None) -> Callable[[], dict]:
    """Server info read from a JSON file written by the launcher, if any."""

    def read() -> dict:
        if path is None or not path.is_file():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"server_info_error": f"could not read {path.name}"}

    return read


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8200)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--vllm-url", help="vLLM base URL without /v1")
    parser.add_argument("--model", help="Model name listed by vLLM at /v1/models")
    parser.add_argument(
        "--model-id",
        help=(
            "Full model ID to report in results, for example "
            "Qwen/Qwen3-VL-30B-A3B-Instruct-FP8. Default: the model vLLM lists "
            "for --model at /v1/models, else --model"
        ),
    )
    parser.add_argument("--backend-timeout", type=float, default=120.0)
    parser.add_argument(
        "--synthetic-mode",
        choices=("always-yes", "hashed"),
        default="always-yes",
        help="always-yes: answer Yes. hashed: deterministic Yes probability per "
        "video and question (for mock experiments).",
    )
    parser.add_argument("--synthetic-seed", type=int, default=0)
    parser.add_argument("--results-log", type=Path, help="Append results as JSONL")
    parser.add_argument("--server-info-file", type=Path)
    parser.add_argument("--telemetry-file", type=Path)
    args = parser.parse_args()

    def always_yes(_request: InferenceRequest) -> str:
        return "Yes"

    backend: Backend = always_yes
    if args.synthetic_mode == "hashed":
        backend = synthetic_backend(seed=args.synthetic_seed)
    model_id = "central-synthetic"
    ready_check = None
    engine_metrics_url = None
    if args.vllm_url:
        if not args.model or not args.model.strip():
            parser.error("--vllm-url requires --model")
        if args.backend_timeout <= 0:
            parser.error("--backend-timeout must be positive")
        api_key = os.environ.get("VLLM_API_KEY")
        model_id = (
            args.model_id
            or vllm_model_root(args.vllm_url, args.model, api_key=api_key, timeout=10.0)
            or args.model
        )
        backend = vllm_backend(
            args.vllm_url,
            args.model,
            api_key=api_key,
            timeout=args.backend_timeout,
        )
        base = args.vllm_url.rstrip("/")
        ready_check = lambda: http_get_ok(base + "/health")
        engine_metrics_url = base + "/metrics"

    with build_server(
        backend,
        model_id=model_id,
        is_synthetic=args.synthetic,
        host=args.host,
        port=args.port,
        results_log=args.results_log,
        server_info=file_info(args.server_info_file),
        telemetry_path=args.telemetry_file,
        engine_metrics_url=engine_metrics_url,
        ready_check=ready_check,
        admin_token=os.environ.get(ADMIN_TOKEN_ENV) or None,
        infer_token=os.environ.get(INFER_TOKEN_ENV) or None,
    ) as server:
        print(
            f"C endpoint for {model_id} at http://{args.host}:{server.server_port}",
            flush=True,
        )
        server.serve_forever()


if __name__ == "__main__":
    main()
