"""Single source of truth for the edge prompt and for reading the model's answer.

Owned by A/B. Every edge path that talks to a vision-language model builds its
request and reads its answer here: the vLLM test shim, the direct-vLLM mode of the
experiment runner, and ``gigacity_edge.serving_client``. Frames go to the model as
separate images, each after a "Frame i at t s:" caption (decisions #9 and #12).

Prompt variant ``v1`` is the November 10-11 baseline prompt. Do not change it; add a
new variant instead, so earlier results stay reproducible.
"""

import math
import string

from gigacity_contracts import InferenceRequest

ANSWER_SUFFIX = " Answer only Yes or No."
# Used when a request carries no query (live monitoring, C/D plan section 3.1).
DEFAULT_QUERY = "Did any traffic collision occur during the shown observation window?"

# Prompt variants. "v1" is the November 10-11 prompt and must stay unchanged.
PROMPT_VARIANTS: dict[str, dict[str, str | None]] = {
    "v1": {"preamble": None, "suffix": ANSWER_SUFFIX},
    "v2-context": {
        "preamble": "These are frames from a fixed traffic CCTV camera, in time order.",
        "suffix": ANSWER_SUFFIX,
    },
    "v3-careful": {
        "preamble": None,
        "suffix": " Look carefully at every frame for any collision or crash, even "
        "brief or partly visible. Answer only Yes or No.",
    },
}
TOP_LOGPROBS = 20


def build_chat_request(
    request: InferenceRequest,
    model: str,
    variant: str = "v1",
    logprobs: bool = False,
) -> dict:
    """OpenAI chat payload: interleaved frame captions and images, then the question.

    With the defaults the payload is identical to the November 10-11 runs.
    ``logprobs`` only asks vLLM to report token probabilities; with temperature 0 it
    does not change the generated answer.
    """
    prompt = PROMPT_VARIANTS[variant]
    content: list[dict] = []
    if prompt["preamble"]:
        content.append({"type": "text", "text": prompt["preamble"]})
    for index, frame in enumerate(request.frames, start=1):
        content.append(
            {
                "type": "text",
                "text": f"Frame {index} at {frame.capture_ms / 1000:.1f} s:",
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": frame.data_ref},
            }
        )
    question = request.query or DEFAULT_QUERY
    content.append({"type": "text", "text": question + prompt["suffix"]})
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 16,
    }
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = TOP_LOGPROBS
    return payload


def parse_answer(text: str | None) -> str:
    """Map raw model text to yes, no, or unparsed using its first word."""
    words = (text or "").strip().lower().split()
    if not words:
        return "unparsed"
    first = words[0].strip(string.punctuation)
    return first if first in ("yes", "no") else "unparsed"


def yes_probability(response: dict) -> float | None:
    """P(yes) / (P(yes) + P(no)) from the first generated token's top logprobs."""
    try:
        first = response["choices"][0]["logprobs"]["content"][0]
        candidates = first.get("top_logprobs") or [first]
    except (KeyError, IndexError, TypeError):
        return None
    totals = {"yes": 0.0, "no": 0.0}
    for candidate in candidates:
        word = str(candidate.get("token", "")).strip().strip(string.punctuation).lower()
        if word in totals and candidate.get("logprob") is not None:
            totals[word] += math.exp(candidate["logprob"])
    if totals["yes"] <= 0 or totals["no"] <= 0:
        return None
    return totals["yes"] / (totals["yes"] + totals["no"])
