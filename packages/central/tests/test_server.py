"""Exercise C's HTTP boundary through the existing A/B client."""

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from gigacity_central.backends import (
    BackendAnswer,
    BackendError,
    _chat_payload,
    vllm_backend,
    vllm_model_root,
    yes_probability,
)
from gigacity_central.server import build_server
from gigacity_contracts import InferenceRequest
from gigacity_edge.client import post_request
from gigacity_edge.standins import vllm_shim

EXAMPLE = Path(__file__).resolve().parents[3] / "docs/examples/inference_request.json"

# A vLLM chat completion with first-token logprobs: P(No) = 0.6, P(Yes) = 0.15.
VLLM_RESPONSE = {
    "model": "pilot-model",
    "choices": [
        {
            "message": {"content": "No."},
            "logprobs": {
                "content": [
                    {
                        "token": "No",
                        "logprob": math.log(0.6),
                        "top_logprobs": [
                            {"token": "No", "logprob": math.log(0.6)},
                            {"token": "Yes", "logprob": math.log(0.15)},
                            {"token": "The", "logprob": math.log(0.05)},
                        ],
                    }
                ]
            },
        }
    ],
    "usage": {"prompt_tokens": 321, "completion_tokens": 2, "total_tokens": 323},
}


@pytest.fixture
def start_server():
    servers = []
    threads = []

    def start(backend, *, is_synthetic=True):
        server = build_server(
            backend, model_id="test-backend", is_synthetic=is_synthetic, port=0
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        servers.append(server)
        threads.append(thread)
        thread.start()
        return f"http://127.0.0.1:{server.server_port}"

    yield start

    for server, thread in zip(servers, threads, strict=True):
        server.shutdown()
        thread.join()
        server.server_close()


def test_edge_client_gets_correlated_result(start_server):
    request = InferenceRequest.model_validate_json(EXAMPLE.read_bytes())

    def backend(received):
        assert received == request
        return " Yes."

    url = start_server(backend)
    with urlopen(url + "/health", timeout=2) as health:
        assert health.read() == b"ok"

    result, _ = post_request(url, request, timeout=2)
    assert result.status == "completed"
    assert result.answer == "yes"
    assert result.answer_text == " Yes."
    assert result.is_synthetic
    assert result.model_id == "test-backend"
    assert result.run_id == request.run_id
    assert result.window_id == request.window.window_id
    assert result.frames_used == len(request.frames)


def test_backend_failure_is_a_correlated_result(start_server):
    request = InferenceRequest.model_validate_json(EXAMPLE.read_bytes())

    def backend(_request):
        raise BackendError("backend unavailable")

    result, _ = post_request(start_server(backend), request, timeout=2)
    assert result.status == "failed"
    assert result.answer is None
    assert result.frames_used == 0
    assert result.run_id == request.run_id
    assert result.window_id == request.window.window_id
    assert result.model_id == "test-backend"
    assert result.is_synthetic


@pytest.mark.parametrize("invalid", ["json", "uri", "byte_count"])
def test_invalid_request_never_reaches_backend(start_server, invalid):
    def backend(_request):
        pytest.fail("invalid request reached the backend")

    data = json.loads(EXAMPLE.read_bytes())
    if invalid == "uri":
        data["frames"][0]["data_ref"] = "data:image/jpeg;base64,?"
    if invalid == "byte_count":
        data["frames"][0]["byte_count"] += 1
        data["total_bytes"] += 1
    body = b"{" if invalid == "json" else json.dumps(data).encode()
    request = Request(
        start_server(backend) + "/v1/infer",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with pytest.raises(HTTPError) as error:
        urlopen(request, timeout=2)
    with error.value as response:
        assert response.code == 400
        assert json.load(response) == {"error": "invalid inference request"}


@pytest.mark.parametrize("upstream_status", [200, 503])
def test_edge_client_through_vllm_adapter(start_server, upstream_status):
    request = InferenceRequest.model_validate_json(EXAMPLE.read_bytes())
    received = []

    class FakeVllm(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, self.headers.get("Authorization"), payload))
            self.send_response(upstream_status)
            self.end_headers()
            if upstream_status == 200:
                self.wfile.write(json.dumps(VLLM_RESPONSE).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm) as upstream:
        thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        thread.start()
        try:
            backend = vllm_backend(
                f"http://127.0.0.1:{upstream.server_port}",
                "pilot-model",
                api_key="test-token",
                timeout=2,
            )
            url = start_server(backend, is_synthetic=False)
            result, _ = post_request(url, request, timeout=2)
        finally:
            upstream.shutdown()
            thread.join()

    [(path, auth, payload)] = received
    assert path == "/v1/chat/completions"
    assert auth == "Bearer test-token"
    assert payload["model"] == "pilot-model"
    assert payload["logprobs"] is True
    assert payload["top_logprobs"] == 20
    [message] = payload["messages"]
    first_time, first_image, second_time, second_image, query = message["content"]
    assert first_time["text"] == "Frame 1 at 1.2 s:"
    assert second_time["text"] == "Frame 2 at 7.4 s:"
    assert first_image["image_url"]["url"] == request.frames[0].data_ref
    assert second_image["image_url"]["url"] == request.frames[1].data_ref
    assert query["text"] == f"{request.query} Answer only Yes or No."
    assert result.run_id == request.run_id
    assert result.window_id == request.window.window_id
    assert result.model_id == "test-backend"
    assert not result.is_synthetic
    if upstream_status == 200:
        assert result.status == "completed"
        assert result.answer == "no"
        assert result.yes_probability == pytest.approx(0.2)
        assert result.prompt_tokens == 321
        assert result.completion_tokens == 2
    else:
        assert result.status == "failed"
        assert result.answer is None
        assert result.yes_probability is None
        assert result.prompt_tokens is None


def test_backend_answer_fields_reach_the_result(start_server):
    request = InferenceRequest.model_validate_json(EXAMPLE.read_bytes())

    def backend(_request):
        return BackendAnswer(
            text="Yes", yes_probability=0.9, prompt_tokens=500, completion_tokens=1
        )

    result, _ = post_request(start_server(backend), request, timeout=2)
    assert result.status == "completed"
    assert result.answer == "yes"
    assert result.answer_text == "Yes"
    assert result.yes_probability == pytest.approx(0.9)
    assert result.prompt_tokens == 500
    assert result.completion_tokens == 1


def test_plain_text_backend_leaves_token_fields_empty(start_server):
    request = InferenceRequest.model_validate_json(EXAMPLE.read_bytes())
    result, _ = post_request(start_server(lambda _r: "No"), request, timeout=2)
    assert result.answer == "no"
    assert result.yes_probability is None
    assert result.prompt_tokens is None
    assert result.completion_tokens is None


def test_yes_probability_matches_edge_formula():
    assert yes_probability(VLLM_RESPONSE) == pytest.approx(0.2)
    assert yes_probability(VLLM_RESPONSE) == pytest.approx(
        vllm_shim.yes_probability(VLLM_RESPONSE)
    )


@pytest.mark.parametrize(
    "response",
    [
        {"choices": [{"message": {"content": "No"}}]},
        {"choices": [{"message": {"content": "No"}, "logprobs": None}]},
        {
            "choices": [
                {
                    "logprobs": {
                        "content": [
                            {
                                "token": "No",
                                "logprob": -0.1,
                                "top_logprobs": [{"token": "No", "logprob": -0.1}],
                            }
                        ]
                    }
                }
            ]
        },
    ],
    ids=["no-logprobs", "null-logprobs", "only-no-in-top"],
)
def test_yes_probability_is_none_without_both_answers(response):
    assert yes_probability(response) is None
    assert vllm_shim.yes_probability(response) is None


def test_central_prompt_matches_edge_v1_prompt():
    # C must send the same prompt as direct_vllm runs, or results are not comparable.
    request = InferenceRequest.model_validate_json(EXAMPLE.read_bytes())
    edge = vllm_shim.build_chat_request(request, "m", "v1", logprobs=True)
    assert _chat_payload(request, "m") == edge


@pytest.mark.parametrize(
    ("listed", "expected"),
    [
        (
            [{"id": "served", "root": "Org/Full-Model-FP8"}],
            "Org/Full-Model-FP8",
        ),
        ([{"id": "other", "root": "Org/Other"}], None),
        ([{"id": "served"}], None),
    ],
    ids=["listed", "other-name", "no-root"],
)
def test_vllm_model_root(listed, expected):
    seen = []

    class FakeModels(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            body = json.dumps({"object": "list", "data": listed}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), FakeModels) as upstream:
        thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        thread.start()
        try:
            root = vllm_model_root(
                f"http://127.0.0.1:{upstream.server_port}/",
                "served",
                api_key="k",
                timeout=2,
            )
        finally:
            upstream.shutdown()
            thread.join()

    assert root == expected
    assert seen == [("/v1/models", "Bearer k")]


def test_vllm_model_root_unreachable_is_none():
    with ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as closed:
        port = closed.server_port
    assert (
        vllm_model_root(f"http://127.0.0.1:{port}", "s", api_key=None, timeout=1)
        is None
    )


def _post_status(url: str, path: str, token: str | None, body: bytes) -> int:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urlopen(Request(url + path, data=body, headers=headers), timeout=5) as r:
            return r.status
    except HTTPError as error:
        return error.code


def _get_status(url: str, path: str, token: str | None) -> int:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        with urlopen(Request(url + path, headers=headers), timeout=5) as response:
            return response.status
    except HTTPError as error:
        return error.code


def test_infer_token_guards_v1_infer_and_is_separate_from_admin():
    calls = []

    def backend(request):
        calls.append(request.window.window_id)
        return "Yes"

    server = build_server(
        backend,
        model_id="test-backend",
        is_synthetic=True,
        port=0,
        admin_token="admin-secret",
        infer_token="infer-secret",
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    body = EXAMPLE.read_bytes()
    try:
        assert _post_status(url, "/v1/infer", None, body) == 401
        assert _post_status(url, "/v1/infer", "wrong", body) == 401
        assert _post_status(url, "/v1/infer", "admin-secret", body) == 401
        assert calls == []  # rejected requests never reach the backend

        request = InferenceRequest.model_validate_json(body)
        result, _ = post_request(url, request, timeout=5, token="infer-secret")
        assert result.status == "completed"
        assert calls == [request.window.window_id]

        # The infer token does not open the collection endpoints.
        assert _get_status(url, "/v1/server-info", "infer-secret") == 401
        assert _get_status(url, "/v1/server-info", "admin-secret") == 200
        assert _get_status(url, "/health", None) == 200
    finally:
        server.shutdown()
        server.server_close()


def test_infer_is_open_when_no_infer_token_is_set(start_server):
    request = InferenceRequest.model_validate_json(EXAMPLE.read_bytes())
    result, _ = post_request(start_server(lambda _r: "Yes"), request, timeout=2)
    assert result.status == "completed"
