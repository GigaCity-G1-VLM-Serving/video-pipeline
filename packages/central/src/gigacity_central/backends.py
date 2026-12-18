"""Adapters between central inference and model-serving APIs."""

import hashlib
import json
import math
import string
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from urllib.request import Request, urlopen

from gigacity_contracts import InferenceRequest

DEFAULT_QUERY = "Did any traffic collision occur during the shown observation window?"
# Same count as the edge prompt module, so yes_probability is comparable (#15).
TOP_LOGPROBS = 20
# RunPod's HTTP proxy rejects urllib's default User-Agent.
USER_AGENT = "gigacity-central/0.1"


@dataclass(frozen=True)
class BackendAnswer:
    """What a backend returned for one request; unreported fields are None."""

    text: str | None
    yes_probability: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


# A backend returns raw answer text or a BackendAnswer with token statistics.
Backend = Callable[[InferenceRequest], str | BackendAnswer | None]


class BackendError(Exception):
    """Expected inference failure reported by an adapter."""


def _chat_payload(request: InferenceRequest, model: str) -> dict:
    # Preserve the A/B baseline prompt and the original capture time of each frame.
    content = []
    for index, frame in enumerate(request.frames, start=1):
        content.append(
            {
                "type": "text",
                "text": f"Frame {index} at {frame.capture_ms / 1000:.1f} s:",
            }
        )
        content.append({"type": "image_url", "image_url": {"url": frame.data_ref}})
    content.append(
        {
            "type": "text",
            "text": (request.query or DEFAULT_QUERY) + " Answer only Yes or No.",
        }
    )
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 16,
        # Only reports token probabilities; at temperature 0 the answer is unchanged.
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
    }


def yes_probability(response: dict) -> float | None:
    """P(yes) / (P(yes) + P(no)) from the first generated token's top logprobs.

    Same formula as the edge's ``yes_probability`` in ``gigacity_edge``, so central
    and direct-vLLM runs give comparable ROC AUC.
    """
    try:
        first = response["choices"][0]["logprobs"]["content"][0]
        candidates = first.get("top_logprobs") or [first]
    except (KeyError, IndexError, TypeError, AttributeError):
        return None
    totals = {"yes": 0.0, "no": 0.0}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        word = str(candidate.get("token", "")).strip().strip(string.punctuation).lower()
        logprob = candidate.get("logprob")
        if word in totals and isinstance(logprob, int | float):
            totals[word] += math.exp(logprob)
    if totals["yes"] <= 0 or totals["no"] <= 0:
        return None
    return totals["yes"] / (totals["yes"] + totals["no"])


def _token_count(usage: object, key: str) -> int | None:
    value = usage.get(key) if isinstance(usage, dict) else None
    return value if isinstance(value, int) and value >= 0 else None


def _headers(api_key: str | None, *, json_body: bool) -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    if json_body:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _infer_vllm(
    request: InferenceRequest,
    *,
    endpoint: str,
    model: str,
    api_key: str | None,
    timeout: float,
) -> BackendAnswer:
    upstream = Request(
        endpoint,
        data=json.dumps(_chat_payload(request, model)).encode(),
        headers=_headers(api_key, json_body=True),
    )
    try:
        with urlopen(upstream, timeout=timeout) as response:
            body = json.load(response)
        answer = body["choices"][0]["message"]["content"]
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        raise BackendError("vLLM chat completion failed") from error
    if answer is not None and not isinstance(answer, str):
        raise BackendError("vLLM returned non-text content")
    usage = body.get("usage") if isinstance(body, dict) else None
    return BackendAnswer(
        text=answer,
        yes_probability=yes_probability(body),
        prompt_tokens=_token_count(usage, "prompt_tokens"),
        completion_tokens=_token_count(usage, "completion_tokens"),
    )


def vllm_backend(
    base_url: str, model: str, *, api_key: str | None, timeout: float
) -> Backend:
    """Connect to a vLLM server given its base URL, before the /v1 path."""
    return partial(
        _infer_vllm,
        endpoint=base_url.rstrip("/") + "/v1/chat/completions",
        model=model,
        api_key=api_key,
        timeout=timeout,
    )


def vllm_model_root(
    base_url: str, served_name: str, *, api_key: str | None, timeout: float
) -> str | None:
    """Full model ID (for example a Hugging Face repo) behind a served model name.

    vLLM lists each served name at /v1/models with the model it loaded as ``root``.
    Returns None when the server cannot be reached or does not list the name.
    """
    listing = Request(
        base_url.rstrip("/") + "/v1/models",
        headers=_headers(api_key, json_body=False),
    )
    try:
        with urlopen(listing, timeout=timeout) as response:
            models = json.load(response)["data"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    for entry in models if isinstance(models, list) else []:
        if isinstance(entry, dict) and entry.get("id") == served_name:
            root = entry.get("root")
            if isinstance(root, str) and root.strip():
                return root
    return None


def synthetic_backend(
    *, seed: int = 0, latency_ms_per_frame: float = 0.0, sleep=time.sleep
) -> Backend:
    """A deterministic stand-in model for zero-GPU runs. Results are synthetic.

    The Yes probability is a hash of the seed, source video, and question, so the
    same request always gets the same answer and repeated mock runs are identical.
    It ignores the frames, so it says nothing about selector quality. Token counts
    are not reported (None), because there is no tokenizer to measure them.
    ``latency_ms_per_frame`` adds an artificial delay so latency plots are not flat.
    """

    def infer(request: InferenceRequest) -> BackendAnswer:
        key = f"{seed}:{request.window.source_video_id}:{request.query or ''}"
        digest = hashlib.sha256(key.encode()).digest()
        probability = int.from_bytes(digest[:8], "big") / 2**64
        if latency_ms_per_frame > 0:
            sleep(latency_ms_per_frame * len(request.frames) / 1000)
        return BackendAnswer(
            text="Yes" if probability >= 0.5 else "No",
            yes_probability=probability,
        )

    return infer
