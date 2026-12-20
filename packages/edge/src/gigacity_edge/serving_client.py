"""One interface for every way the edge asks a model for an answer.

Owned by A/B. ``ServingClient`` is the adapter between edge code and a serving
endpoint. Two implementations exist:

- ``CentralApiClient``: POST an ``InferenceRequest`` to C's ``/v1/infer``.
- ``DirectVllmClient``: send the shared prompt (``gigacity_edge.prompting``) straight
  to a vLLM OpenAI-compatible server, bypassing C. Use it for A/B experiments only.

Both return the same ``ServingAnswer``, so callers do not branch on the endpoint.
Fields an endpoint does not report are ``None``. Create a client from config with
``make_serving_client``. Keys and tokens never appear in a client's ``repr`` or in
``ServingAnswer.error``.
"""

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Literal, Protocol

from gigacity_contracts import InferenceRequest
from gigacity_edge.client import USER_AGENT, send_request
from gigacity_edge.prompting import build_chat_request, parse_answer, yes_probability

ServingMode = Literal["central_api", "direct_vllm"]
AnswerStatus = Literal["completed", "rejected", "failed", "late"]


@dataclass(frozen=True)
class ServingAnswer:
    """What any serving endpoint returned for one request."""

    status: AnswerStatus
    answer: Literal["yes", "no", "unparsed"] | None
    answer_text: str | None
    yes_probability: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    round_trip_ms: int
    model_id: str | None
    mode: ServingMode
    error: str | None = None
    # Size of the HTTP request body sent to the endpoint, in bytes.
    request_bytes: int | None = None


class ServingClient(Protocol):
    """Send one request to a model endpoint and return a ``ServingAnswer``."""

    mode: ServingMode

    def infer(self, request: InferenceRequest) -> ServingAnswer: ...


def call_vllm(url: str, api_key: str | None, payload: dict, timeout_s: float) -> dict:
    """POST a chat-completions payload to a vLLM server and return the JSON reply."""
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    http_request = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(http_request, timeout=timeout_s) as response:
        return json.loads(response.read())


@dataclass(frozen=True)
class CentralApiClient:
    """C's ``POST /v1/infer`` endpoint (the shared B -> C contract).

    ``token``, when set, is sent as ``Authorization: Bearer <token>``.
    """

    base_url: str
    timeout_s: float = 120.0
    token: str | None = field(default=None, repr=False)
    mode: ServingMode = "central_api"

    def infer(self, request: InferenceRequest) -> ServingAnswer:
        body = request.model_dump_json().encode("utf-8")
        started = time.perf_counter()
        try:
            result, round_trip_ms = send_request(
                self.base_url, body, self.timeout_s, token=self.token
            )
        except (OSError, ValueError) as error:
            # OSError covers URLError, HTTPError, timeouts, and dropped connections;
            # ValueError covers a reply that is not an InferenceResult.
            return ServingAnswer(
                status="failed",
                answer=None,
                answer_text=None,
                yes_probability=None,
                prompt_tokens=None,
                completion_tokens=None,
                round_trip_ms=_elapsed_ms(started),
                model_id=None,
                mode=self.mode,
                error=_describe(error),
                request_bytes=len(body),
            )
        return ServingAnswer(
            status=result.status,
            answer=result.answer,
            answer_text=result.answer_text,
            yes_probability=result.yes_probability,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            round_trip_ms=round_trip_ms,
            model_id=result.model_id,
            mode=self.mode,
            error=None if result.status == "completed" else result.status,
            request_bytes=len(body),
        )


@dataclass(frozen=True)
class DirectVllmClient:
    """A vLLM OpenAI-compatible server, called with the shared edge prompt."""

    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    prompt_variant: str = "v1"
    logprobs: bool = True
    timeout_s: float = 120.0
    model_id: str | None = None
    mode: ServingMode = "direct_vllm"

    def infer(self, request: InferenceRequest) -> ServingAnswer:
        payload = build_chat_request(
            request, self.model, self.prompt_variant, self.logprobs
        )
        request_bytes = len(json.dumps(payload).encode())
        started = time.perf_counter()
        try:
            response = call_vllm(self.base_url, self.api_key, payload, self.timeout_s)
            text = response["choices"][0]["message"]["content"]
        except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
            # OSError covers URLError, HTTPError, timeouts, and dropped connections.
            return ServingAnswer(
                status="failed",
                answer=None,
                answer_text=None,
                yes_probability=None,
                prompt_tokens=None,
                completion_tokens=None,
                round_trip_ms=_elapsed_ms(started),
                model_id=self.model_id or self.model,
                mode=self.mode,
                error=_describe(error),
                request_bytes=request_bytes,
            )
        usage = response.get("usage") or {}
        return ServingAnswer(
            status="completed",
            answer=parse_answer(text),
            answer_text=text,
            yes_probability=yes_probability(response) if self.logprobs else None,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            round_trip_ms=_elapsed_ms(started),
            model_id=self.model_id or self.model,
            mode=self.mode,
            request_bytes=request_bytes,
        )


def make_serving_client(
    mode: ServingMode,
    *,
    base_url: str,
    model: str | None = None,
    api_key: str | None = None,
    prompt_variant: str = "v1",
    logprobs: bool = True,
    timeout_s: float = 120.0,
    model_id: str | None = None,
    token: str | None = None,
) -> ServingClient:
    """Build the client for an endpoint mode, as named in an experiment config.

    ``api_key`` is the vLLM key (``direct_vllm``); ``token`` is the bearer token for
    C's ``/v1/infer`` (``central_api``). Each mode ignores the other.
    """
    if mode == "central_api":
        return CentralApiClient(base_url=base_url, timeout_s=timeout_s, token=token)
    if mode == "direct_vllm":
        if not model:
            raise ValueError("direct_vllm needs the served model name")
        return DirectVllmClient(
            base_url=base_url,
            model=model,
            api_key=api_key,
            prompt_variant=prompt_variant,
            logprobs=logprobs,
            timeout_s=timeout_s,
            model_id=model_id,
        )
    raise ValueError(f"unknown serving mode: {mode!r}")


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _describe(error: Exception) -> str:
    """A short error description that never includes request headers or keys."""
    if isinstance(error, urllib.error.HTTPError):
        return f"HTTP {error.code}"
    return type(error).__name__
