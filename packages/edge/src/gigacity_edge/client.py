"""Send InferenceRequests to C's service (or a stand-in) over HTTP JSON."""

import time
import urllib.error
import urllib.request

from gigacity_contracts import InferenceRequest, InferenceResult

# RunPod's proxy sits behind Cloudflare, which rejects urllib's default User-Agent
# with HTTP 403 (error 1010).
USER_AGENT = "gigacity-edge/0.1"


def now_ms() -> int:
    return int(time.time() * 1000)


def failed_result(request: InferenceRequest, received_at_ms: int) -> InferenceResult:
    return InferenceResult(
        run_id=request.run_id,
        window_id=request.window.window_id,
        status="failed",
        model_id="unknown",
        frames_used=0,
        received_at_unix_ms=received_at_ms,
        is_synthetic=False,
    )


def send_request(
    url: str,
    body: bytes,
    timeout: float = 120.0,
    *,
    token: str | None = None,
) -> tuple[InferenceResult, int]:
    """POST a serialized ``InferenceRequest`` to {url}/v1/infer and parse the reply.

    Raises ``urllib.error.HTTPError`` for an HTTP error status, other ``OSError``s for
    network failures, and ``ValueError`` for a reply that is not an
    ``InferenceResult``. Returns (result, round_trip_ms on the local clock).
    ``token``, when given, is sent as ``Authorization: Bearer <token>``.
    """
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    http = urllib.request.Request(
        url.rstrip("/") + "/v1/infer", data=body, headers=headers, method="POST"
    )
    start = time.perf_counter()
    with urllib.request.urlopen(http, timeout=timeout) as response:
        payload = response.read()
    round_trip_ms = int((time.perf_counter() - start) * 1000)
    return InferenceResult.model_validate_json(payload), round_trip_ms


def post_request(
    url: str,
    request: InferenceRequest,
    timeout: float = 120.0,
    *,
    token: str | None = None,
) -> tuple[InferenceResult, int]:
    """POST to {url}/v1/infer. Returns (result, round_trip_ms on the local clock).

    Never raises for network or reply errors: they become a ``failed`` result.
    """
    body = request.model_dump_json().encode("utf-8")
    start = time.perf_counter()
    try:
        return send_request(url, body, timeout, token=token)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        result = failed_result(request, now_ms())
    return result, int((time.perf_counter() - start) * 1000)
