"""ServingClient adapters: both endpoint modes return the same ServingAnswer shape."""

import dataclasses
import json
import math
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from gigacity_contracts import InferenceRequest
from gigacity_edge import prompting, serving_client
from gigacity_edge.serving_client import (
    CentralApiClient,
    DirectVllmClient,
    ServingAnswer,
    make_serving_client,
)
from gigacity_edge.standins import mock_central, vllm_shim

EXAMPLES = Path(__file__).resolve().parents[3] / "docs/examples"


def example_request() -> InferenceRequest:
    text = (EXAMPLES / "inference_request.json").read_text(encoding="utf-8")
    return InferenceRequest.model_validate_json(text)


def serve(server: ThreadingHTTPServer):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return f"http://127.0.0.1:{server.server_port}"


@pytest.fixture
def central_url():
    """The mock C server: completed results without yes_probability or tokens."""
    server = mock_central.build_server(port=0, base_ms=1, per_frame_ms=1)
    yield serve(server)
    server.shutdown()
    server.server_close()


@pytest.fixture
def fake_vllm():
    """A fake vLLM chat-completions server that records the payloads it receives."""
    received: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            received.append(
                {
                    "path": self.path,
                    "authorization": self.headers.get("Authorization"),
                    "body": json.loads(self.rfile.read(length)),
                }
            )
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {"content": "Yes."},
                            "logprobs": {
                                "content": [
                                    {
                                        "token": "Yes",
                                        "logprob": math.log(0.8),
                                        "top_logprobs": [
                                            {"token": "Yes", "logprob": math.log(0.8)},
                                            {"token": "No", "logprob": math.log(0.2)},
                                        ],
                                    }
                                ]
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 321, "completion_tokens": 2},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    yield serve(server), received
    server.shutdown()
    server.server_close()


def closed_port_url() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{sock.getsockname()[1]}"


def test_both_modes_return_the_same_answer_shape(central_url, fake_vllm):
    vllm_url, _ = fake_vllm
    central = CentralApiClient(central_url).infer(example_request())
    direct = DirectVllmClient(vllm_url, model="m").infer(example_request())
    for answer in (central, direct):
        assert isinstance(answer, ServingAnswer)
        assert answer.status == "completed"
        assert answer.answer in ("yes", "no")
        assert answer.round_trip_ms >= 0
    assert [f.name for f in dataclasses.fields(central)] == [
        f.name for f in dataclasses.fields(direct)
    ]
    assert (central.mode, direct.mode) == ("central_api", "direct_vllm")


def test_central_api_reports_missing_fields_as_none(central_url):
    answer = CentralApiClient(central_url).infer(example_request())
    assert answer.yes_probability is None
    assert answer.prompt_tokens is None
    assert answer.model_id == mock_central.MODEL_ID
    assert answer.error is None


def test_direct_vllm_sends_the_shared_prompt_and_reads_probability(fake_vllm):
    vllm_url, received = fake_vllm
    client = DirectVllmClient(vllm_url, model="served-name", api_key="secret-key")
    answer = client.infer(example_request())
    (call,) = received
    assert call["path"] == "/v1/chat/completions"
    assert call["authorization"] == "Bearer secret-key"
    assert call["body"] == prompting.build_chat_request(
        example_request(), "served-name", "v1", True
    )
    assert answer.answer == "yes"
    assert answer.yes_probability == pytest.approx(0.8)
    assert (answer.prompt_tokens, answer.completion_tokens) == (321, 2)
    assert answer.model_id == "served-name"


def test_direct_vllm_without_logprobs_has_no_probability(fake_vllm):
    vllm_url, received = fake_vllm
    answer = DirectVllmClient(vllm_url, model="m", logprobs=False).infer(
        example_request()
    )
    assert "logprobs" not in received[0]["body"]
    assert answer.yes_probability is None


@pytest.mark.parametrize("mode", ["central_api", "direct_vllm"])
def test_unreachable_endpoint_is_a_failed_answer_without_secrets(mode):
    client = make_serving_client(
        mode, base_url=closed_port_url(), model="m", api_key="secret-key", timeout_s=2
    )
    answer = client.infer(example_request())
    assert answer.status == "failed"
    assert answer.answer is None
    assert answer.error
    assert "secret-key" not in answer.error


def test_make_serving_client_validates_mode_and_model():
    assert isinstance(
        make_serving_client("central_api", base_url="http://x"), CentralApiClient
    )
    assert isinstance(
        make_serving_client("direct_vllm", base_url="http://x", model="m"),
        DirectVllmClient,
    )
    with pytest.raises(ValueError, match="model"):
        make_serving_client("direct_vllm", base_url="http://x")
    with pytest.raises(ValueError, match="unknown"):
        make_serving_client("sglang", base_url="http://x")


def test_shim_reexports_the_single_prompt_and_transport():
    assert vllm_shim.build_chat_request is prompting.build_chat_request
    assert vllm_shim.parse_answer is prompting.parse_answer
    assert vllm_shim.yes_probability is prompting.yes_probability
    assert vllm_shim.DEFAULT_QUERY == prompting.DEFAULT_QUERY
    assert vllm_shim.call_vllm is serving_client.call_vllm


@pytest.fixture
def token_central():
    """A stand-in C endpoint that requires ``Authorization: Bearer secret-token``."""
    seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            seen.append(
                {
                    "authorization": self.headers.get("Authorization"),
                    "user_agent": self.headers.get("User-Agent"),
                    "length": len(body),
                }
            )
            if self.headers.get("Authorization") != "Bearer secret-token":
                self.send_response(401)
                self.end_headers()
                return
            request = InferenceRequest.model_validate_json(body)
            reply = mock_central.mock_result(request, 1, base_ms=1, per_frame_ms=1)
            data = reply.model_dump_json().encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    yield serve(server), seen
    server.shutdown()
    server.server_close()


def test_central_api_sends_the_bearer_token_and_request_size(token_central):
    url, seen = token_central
    request = example_request()

    answer = CentralApiClient(url, timeout_s=5, token="secret-token").infer(request)

    assert answer.status == "completed"
    assert answer.error is None
    assert seen[0]["authorization"] == "Bearer secret-token"
    assert seen[0]["user_agent"] == serving_client.USER_AGENT
    assert answer.request_bytes == seen[0]["length"]
    assert answer.request_bytes == len(request.model_dump_json().encode())


def test_central_api_reports_the_http_code_without_the_token(token_central):
    url, seen = token_central

    rejected = CentralApiClient(url, timeout_s=5, token="wrong-token")
    missing = CentralApiClient(url, timeout_s=5)

    for client in (rejected, missing):
        answer = client.infer(example_request())
        assert answer.status == "failed"
        assert answer.error == "HTTP 401"
        assert answer.request_bytes is not None
        assert "token" not in repr(client)
    assert seen[1]["authorization"] is None
    assert "wrong-token" not in repr(rejected)


def test_direct_vllm_reports_request_size_and_hides_the_key(fake_vllm):
    url, received = fake_vllm
    client = DirectVllmClient(url, "fake-model", api_key="vllm-secret", timeout_s=5)

    answer = client.infer(example_request())

    assert answer.request_bytes == len(json.dumps(received[0]["body"]).encode())
    assert "vllm-secret" not in repr(client)


def test_make_serving_client_gives_the_token_only_to_central_api():
    central = make_serving_client("central_api", base_url="http://c", token="t")
    direct = make_serving_client(
        "direct_vllm", base_url="http://v", model="m", api_key="k", token="t"
    )

    assert isinstance(central, CentralApiClient)
    assert central.token == "t"
    assert isinstance(direct, DirectVllmClient)
    assert direct.api_key == "k"
    assert not hasattr(direct, "token")
