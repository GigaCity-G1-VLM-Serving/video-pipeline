"""A/B stand-in for C's service, forwarding requests to a vLLM OpenAI-compatible server.

Frames are sent as separate images with capture times in the prompt (decisions #9,
#12). Results come from an A/B test server, not C's serving measurements.

Run: VLLM_API_KEY=... python -m gigacity_edge.standins.vllm_shim \
         --port 8200 --vllm-url https://<pod>-8000.proxy.runpod.net
"""

import argparse
import os
import time
from http.server import ThreadingHTTPServer

from gigacity_contracts import InferenceRequest, InferenceResult
from gigacity_edge.prompting import (
    ANSWER_SUFFIX,
    DEFAULT_QUERY,
    PROMPT_VARIANTS,
    TOP_LOGPROBS,
    build_chat_request,
    parse_answer,
    yes_probability,
)
from gigacity_edge.serving_client import call_vllm
from gigacity_edge.standins._http import make_server, unix_ms

# Prompt and answer helpers live in gigacity_edge.prompting. They are re-exported
# here because existing callers import them from this module.
__all__ = [
    "ANSWER_SUFFIX",
    "DEFAULT_QUERY",
    "PROMPT_VARIANTS",
    "TOP_LOGPROBS",
    "build_chat_request",
    "build_server",
    "call_vllm",
    "parse_answer",
    "shim_result",
    "yes_probability",
]

DEFAULT_MODEL = "qwen2.5-vl-7b"
DEFAULT_MODEL_ID = "qwen2.5-vl-7b-instruct@cc594898 vllm-v0.11.0 ab-test-server"


def shim_result(
    request: InferenceRequest,
    received_at_unix_ms: int,
    vllm_url: str,
    api_key: str | None,
    model: str = DEFAULT_MODEL,
    model_id: str = DEFAULT_MODEL_ID,
    timeout_s: float = 120.0,
    variant: str = "v1",
    logprobs: bool = True,
) -> InferenceResult:
    payload = build_chat_request(request, model, variant, logprobs)
    started = time.perf_counter()
    common = {
        "run_id": request.run_id,
        "window_id": request.window.window_id,
        "model_id": model_id,
        "frames_used": len(request.frames),
        "queue_duration_ms": None,
        "received_at_unix_ms": received_at_unix_ms,
        "is_synthetic": False,
    }
    try:
        response = call_vllm(vllm_url, api_key, payload, timeout_s)
        text = response["choices"][0]["message"]["content"]
    except (OSError, KeyError, IndexError, TypeError, ValueError):
        # OSError covers URLError/HTTPError, timeouts, and dropped connections.
        return InferenceResult(
            **common,
            status="failed",
            inference_duration_ms=round((time.perf_counter() - started) * 1000),
            completed_at_unix_ms=unix_ms(),
        )
    usage = response.get("usage") or {}
    return InferenceResult(
        **common,
        status="completed",
        answer_text=text,
        answer=parse_answer(text),
        yes_probability=yes_probability(response),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        inference_duration_ms=round((time.perf_counter() - started) * 1000),
        completed_at_unix_ms=unix_ms(),
    )


def build_server(
    vllm_url: str,
    api_key: str | None,
    host: str = "127.0.0.1",
    port: int = 8200,
    model: str = DEFAULT_MODEL,
    model_id: str = DEFAULT_MODEL_ID,
    variant: str = "v1",
    logprobs: bool = True,
) -> ThreadingHTTPServer:
    return make_server(
        host,
        port,
        lambda request, received: shim_result(
            request,
            received,
            vllm_url,
            api_key,
            model,
            model_id,
            variant=variant,
            logprobs=logprobs,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8200)
    parser.add_argument("--vllm-url", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--prompt-variant", choices=sorted(PROMPT_VARIANTS), default="v1"
    )
    parser.add_argument(
        "--no-logprobs", action="store_true", help="do not request token logprobs"
    )
    args = parser.parse_args()
    model_id = args.model_id
    if args.prompt_variant != "v1":
        model_id = f"{model_id} prompt={args.prompt_variant}"
    server = build_server(
        args.vllm_url,
        os.environ.get("VLLM_API_KEY"),
        args.host,
        args.port,
        args.model,
        model_id,
        variant=args.prompt_variant,
        logprobs=not args.no_logprobs,
    )
    print(f"vllm-shim (A/B test server) on http://{args.host}:{server.server_port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
