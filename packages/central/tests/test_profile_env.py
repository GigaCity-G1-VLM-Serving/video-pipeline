"""C's sweep scripts read the shared model profiles in configs/models/ (#16)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "packages/central/scripts/profile_env.py"


def run_profile_env(profile: str | Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(profile)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def bash_values(env: str) -> dict:
    """Evaluate the printed assignments in bash and read them back as JSON."""
    script = (
        env + "\npython3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "
        '"$PROFILE_NAME" "$MODEL_REPO" "$HF_REVISION" "$SERVED" "$MAX_MODEL_LEN" '
        '"$MAX_IMAGES" "${PROFILE_VLLM_ARGS[@]}"'
    )
    out = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=True
    ).stdout
    name, repo, revision, served, max_len, max_images, *args = json.loads(out)
    return {
        "name": name,
        "repo": repo,
        "revision": revision,
        "served": served,
        "max_len": int(max_len),
        "max_images": int(max_images),
        "args": args,
    }


def write_profile(tmp_path: Path, **overrides) -> Path:
    profile = {
        "name": "test-model",
        "model_id": "Org/Test Model's FP8",
        "hf_revision": "abc123",
        "served_name": "test-model",
        "image": "vllm/vllm-openai:v0.11.0",
        "gpu_types": ["NVIDIA L40S"],
        "max_model_len": 8192,
        "max_images": 24,
        "vllm_args": [
            "--max-num-batched-tokens",
            "4096",
            "--no-enable-prefix-caching",
            "--kv-cache-dtype=fp8",
            "--seed",
            "0",
        ],
    } | overrides
    path = tmp_path / "test-model.yaml"
    path.write_text(json.dumps(profile), encoding="utf-8")  # JSON is valid YAML
    return path


def test_default_profile_allows_32_images():
    # The 32-frame arms (motion-v2-32) failed under the old hard-coded limit of 16.
    result = run_profile_env("qwen3-vl-30b-a3b-fp8")
    assert result.returncode == 0, result.stderr
    values = bash_values(result.stdout)
    assert values["repo"] == "Qwen/Qwen3-VL-30B-A3B-Instruct-FP8"
    assert values["served"] == "qwen3-vl-30b-a3b"
    assert values["revision"]
    assert values["max_len"] == 16384
    assert values["max_images"] >= 32
    assert "--max-num-batched-tokens" not in values["args"]
    assert "--no-enable-prefix-caching" in values["args"]


def test_swept_flags_are_removed_and_values_quoted(tmp_path):
    result = run_profile_env(write_profile(tmp_path))
    assert result.returncode == 0, result.stderr
    values = bash_values(result.stdout)
    assert values["repo"] == "Org/Test Model's FP8"
    assert values["max_images"] == 24
    assert values["args"] == ["--no-enable-prefix-caching", "--seed", "0"]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [({"enabled": False}, "disabled"), ({"gpu_count": 2}, "one GPU")],
)
def test_unusable_profiles_are_rejected(tmp_path, overrides, message):
    result = run_profile_env(write_profile(tmp_path, **overrides))
    assert result.returncode == 2
    assert message in result.stderr
    assert result.stdout == ""


def test_missing_profile_is_rejected():
    result = run_profile_env("no-such-model")
    assert result.returncode == 2
    assert "model profile not found" in result.stderr
