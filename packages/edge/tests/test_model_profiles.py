"""Model profiles in configs/models: every profile loads and renders cleanly."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gigacity_edge.model_profiles import (
    API_KEY_ENV,
    ModelProfile,
    load_profile,
    resolve_profile_path,
)

ROOT = Path(__file__).resolve().parents[3]
PROFILE_DIR = ROOT / "configs/models"
PROFILES = sorted(PROFILE_DIR.glob("*.yaml"))


def minimal(**overrides) -> dict:
    data = {
        "name": "test-model",
        "model_id": "org/model",
        "hf_revision": "abc123",
        "served_name": "test-model",
        "image": "vllm/vllm-openai:v0.11.0",
        "gpu_types": ["NVIDIA L40S"],
        "max_model_len": 8192,
        "max_images": 16,
    }
    return {**data, **overrides}


def test_profile_directory_has_the_expected_models():
    names = {path.stem for path in PROFILES}
    assert {"qwen3-vl-30b-a3b-fp8", "qwen3-vl-8b", "qwen2.5-vl-7b"} <= names


@pytest.mark.parametrize("path", PROFILES, ids=lambda p: p.stem)
def test_every_profile_loads_and_matches_its_file_name(path):
    profile = load_profile(path)
    assert profile.name == path.stem
    command = profile.vllm_command()
    assert command[:5] == [
        "python3",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        profile.model_id,
    ]
    assert "--served-model-name" in command
    if profile.enabled:
        assert command[command.index("--revision") + 1] == profile.hf_revision


def test_default_profile_keeps_the_measured_settings():
    profile = load_profile("qwen3-vl-30b-a3b-fp8", PROFILE_DIR)
    assert profile.hf_revision == "d9748a51ae66354c4dad665aab2c71f26cf2c8cd"
    assert profile.gpu_types[0] == "NVIDIA L40S"
    args = profile.vllm_args
    assert args[args.index("--max-num-batched-tokens") + 1] == "4096"
    assert "--no-enable-prefix-caching" in args


def test_api_key_is_only_a_secret_placeholder():
    profile = ModelProfile.model_validate(minimal())
    assert profile.container_env() == {API_KEY_ENV: "{{ RUNPOD_SECRET_vllm_api_key }}"}
    assert "--api-key" not in profile.vllm_command()


@pytest.mark.parametrize(
    "overrides",
    [
        {"hf_revision": None},
        {"gpu_types": []},
        {"name": "Bad Name"},
        {"log_port": 8000},
        {"env": {API_KEY_ENV: "plain-text-key"}},
        {"unknown_field": 1},
    ],
)
def test_invalid_profiles_are_rejected(overrides):
    with pytest.raises(ValidationError):
        ModelProfile.model_validate(minimal(**overrides))


def test_disabled_profile_may_leave_the_revision_open():
    profile = ModelProfile.model_validate(minimal(enabled=False, hf_revision=None))
    assert "--revision" not in profile.vllm_command()


def test_start_script_without_log_server_runs_vllm_directly():
    profile = ModelProfile.model_validate(minimal(log_port=None))
    assert profile.start_script().startswith("exec python3 -m vllm")
    assert profile.ports() == ["8000/http"]


def test_profiles_resolve_by_name_or_path(tmp_path):
    assert resolve_profile_path("qwen3-vl-8b", PROFILE_DIR) == PROFILE_DIR / (
        "qwen3-vl-8b.yaml"
    )
    with pytest.raises(FileNotFoundError, match="available"):
        load_profile("no-such-model", PROFILE_DIR)


def largest_frame_budget(node) -> int:
    """The largest budget, initial_budget or escalated_budget anywhere in a config."""
    if isinstance(node, dict):
        own = [
            v for k, v in node.items() if k.endswith("budget") and isinstance(v, int)
        ]
        return max([*own, *(largest_frame_budget(v) for v in node.values())], default=0)
    if isinstance(node, list):
        return max((largest_frame_budget(v) for v in node), default=0)
    return 0


def test_enabled_profiles_accept_every_experiment_frame_budget():
    # vLLM rejects a request with more images than --limit-mm-per-prompt (HTTP 400).
    budgets = {
        path.name: largest_frame_budget(yaml.safe_load(path.read_text()))
        for path in sorted((ROOT / "configs").glob("*.yaml"))
    }
    largest = max(budgets.values())
    assert largest >= 32, budgets
    for path in PROFILES:
        profile = load_profile(path.stem, PROFILE_DIR)
        if profile.enabled:
            assert profile.max_images >= largest, (path.name, budgets)
