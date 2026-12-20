"""Both vLLM command builders start the same server from the same model profile.

``ModelProfile.vllm_command()`` (A/B: ``runpod_ctl.py up`` and RunPod templates) and
``serving_flags.vllm_launch_argv()`` (C: the experiment orchestrator and C's sweeps)
read ``configs/models/*.yaml``. If they drift, one profile would start vLLM
differently depending on the tool, and results from the two paths would not be
comparable. Host and port differ on purpose: the central launcher keeps vLLM on
127.0.0.1 behind C, while a template exposes it on 0.0.0.0.
"""

import json
from pathlib import Path

import pytest

from gigacity_central.serving_flags import BOOLEAN_FLAGS, vllm_launch_argv
from gigacity_edge.model_profiles import load_profile

PROFILE_DIR = Path(__file__).resolve().parents[3] / "configs/models"
PROFILES = sorted(PROFILE_DIR.glob("*.yaml"))
DEPLOYMENT_FLAGS = {"--host", "--port"}


def _flags(argv: list[str]) -> dict[str, object]:
    """Flag -> value (JSON values parsed, so spacing does not matter)."""
    entry, rest = argv[:3], argv[3:]
    assert entry == ["python3", "-m", "vllm.entrypoints.openai.api_server"]
    flags: dict[str, object] = {}
    index = 0
    while index < len(rest):
        flag = rest[index]
        assert flag.startswith("--"), f"unexpected argument {flag!r} in {argv}"
        if flag in BOOLEAN_FLAGS:
            value: object = True
            index += 1
        else:
            raw = rest[index + 1]
            try:
                value = json.loads(raw) if raw.startswith("{") else raw
            except ValueError:
                value = raw
            index += 2
        assert flag not in flags, f"{flag} appears twice in {argv}"
        flags[flag] = value
    return {k: v for k, v in flags.items() if k not in DEPLOYMENT_FLAGS}


def test_every_profile_is_checked():
    assert PROFILES, f"no profiles in {PROFILE_DIR}"


@pytest.mark.parametrize("path", PROFILES, ids=lambda p: p.stem)
def test_both_builders_give_the_same_vllm_flags(path):
    profile = load_profile(path.stem, PROFILE_DIR)

    edge = _flags(profile.vllm_command())
    central = _flags(vllm_launch_argv(profile))

    assert edge == central
