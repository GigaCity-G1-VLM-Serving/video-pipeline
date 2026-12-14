"""Print a model profile from configs/models/ as bash variables for C's sweeps.

Usage, from the repository root:
  eval "$(python packages/central/scripts/profile_env.py qwen3-vl-30b-a3b-fp8)"

C's sweep scripts read the same profiles as A/B's RunPod templates (issue #16), so
edge and central benchmarks use one model, revision, and vLLM flag set. Sets:

  PROFILE_NAME, MODEL_REPO, HF_REVISION, SERVED, MAX_MODEL_LEN, MAX_IMAGES
  PROFILE_VLLM_ARGS (bash array)   the profile's vllm_args, without the flags a
                                   sweep config sets per run (SWEPT_FLAGS)
"""

import argparse
import shlex
import sys

from gigacity_edge.model_profiles import load_profile

# Each sweep config sets these per run, so the profile's values are dropped.
SWEPT_FLAGS = frozenset(
    {
        "--max-num-batched-tokens",
        "--max-num-seqs",
        "--gpu-memory-utilization",
        "--kv-cache-dtype",
    }
)


def without_swept_flags(args: list[str]) -> list[str]:
    """Remove swept flags and their values, in "--flag value" or "--flag=value" form."""
    kept: list[str] = []
    skip_value = False
    for arg in args:
        if skip_value:
            skip_value = False
            continue
        flag = arg.split("=", 1)[0]
        if flag in SWEPT_FLAGS:
            skip_value = "=" not in arg
            continue
        kept.append(arg)
    return kept


def profile_env(profile: str) -> str:
    """Bash assignments for one profile, given by name or path."""
    model = load_profile(profile)
    if not model.enabled:
        raise ValueError(f"model profile {model.name} is disabled")
    if model.gpu_count != 1:
        raise ValueError("C's sweep scripts run one GPU; use a gpu_count 1 profile")
    values = {
        "PROFILE_NAME": model.name,
        "MODEL_REPO": model.model_id,
        "HF_REVISION": model.hf_revision or "",
        "SERVED": model.served_name,
        "MAX_MODEL_LEN": str(model.max_model_len),
        "MAX_IMAGES": str(model.max_images),
    }
    lines = [f"{key}={shlex.quote(value)}" for key, value in values.items()]
    vllm_args = " ".join(shlex.quote(a) for a in without_swept_flags(model.vllm_args))
    lines.append(f"PROFILE_VLLM_ARGS=({vllm_args})")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("profile", help="Profile name in configs/models/, or a path")
    args = parser.parse_args()
    try:
        print(profile_env(args.profile))
    except (OSError, ValueError) as error:
        print(f"profile_env: {error}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
