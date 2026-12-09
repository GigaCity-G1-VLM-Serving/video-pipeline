"""Build the vLLM launch command from a model profile plus experiment overrides.

Owned by C. One function decides the serving flags for every deployment path (the
central RunPod launcher and ``scripts/run_server_configs.sh`` through
``scripts/profile_env.py``), so a setting means the same thing everywhere.

Precedence, lowest to highest:

1. The model profile (``configs/models/*.yaml``): model, pinned revision, served
   name, context length, image limit, GPU memory share, environment, fixed flags.
2. ``ServingOverrides`` from the experiment's ``central.overrides`` block.

Flags this module always sets (``MANAGED_FLAGS``), and profile flags that an
override replaces, are removed from the profile's ``vllm_args`` first, so a flag
never appears twice with different values.

The profile is duck-typed (any object with ``ModelProfile``'s attributes) so this
module, which runs on the central pod, does not import ``gigacity_edge``.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

VLLM_ENTRYPOINT = ("python3", "-m", "vllm.entrypoints.openai.api_server")

# Override name -> vLLM flag, for overrides that take one value.
VALUE_FLAGS = {
    "max_num_batched_tokens": "--max-num-batched-tokens",
    "max_num_seqs": "--max-num-seqs",
    "kv_cache_dtype": "--kv-cache-dtype",
}
PREFIX_CACHING_FLAGS = ("--enable-prefix-caching", "--no-enable-prefix-caching")
# Always set by vllm_launch_argv, so always dropped from the profile's vllm_args.
MANAGED_FLAGS = frozenset(
    {
        "--model",
        "--served-model-name",
        "--host",
        "--port",
        "--revision",
        "--max-model-len",
        "--limit-mm-per-prompt",
        "--gpu-memory-utilization",
        "--tensor-parallel-size",
    }
)
# Flags that take no value: never skip the following argument after them.
BOOLEAN_FLAGS = frozenset({*PREFIX_CACHING_FLAGS})


class ProfileLike(Protocol):
    name: str
    model_id: str
    hf_revision: str | None
    served_name: str
    gpu_count: int
    max_model_len: int
    max_images: int
    gpu_memory_utilization: float
    vllm_args: list[str]
    env: dict[str, str]


@dataclass(frozen=True)
class ServingOverrides:
    """Experiment-level serving settings; None keeps the model profile's value."""

    max_num_batched_tokens: int | None = None
    max_num_seqs: int | None = None
    gpu_memory_utilization: float | None = None
    kv_cache_dtype: str | None = None
    prefix_caching: bool | None = None
    max_model_len: int | None = None
    max_images: int | None = None
    # Passed through unchanged, after every other flag (for example
    # ["--mm-processor-cache-gb", "4"]). Must not repeat a managed flag.
    extra_args: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for name in ("max_num_batched_tokens", "max_num_seqs", "max_model_len"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.max_images is not None and self.max_images <= 0:
            raise ValueError("max_images must be positive")
        gmu = self.gpu_memory_utilization
        if gmu is not None and not 0 < gmu <= 1:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        for arg in self.extra_args:
            flag = arg.split("=", 1)[0]
            if (
                flag in MANAGED_FLAGS
                or flag in PREFIX_CACHING_FLAGS
                or flag in VALUE_FLAGS.values()
            ):
                raise ValueError(
                    f"extra_args must not set {flag}; use the named override"
                )

    def as_dict(self) -> dict[str, Any]:
        return {
            "max_num_batched_tokens": self.max_num_batched_tokens,
            "max_num_seqs": self.max_num_seqs,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "kv_cache_dtype": self.kv_cache_dtype,
            "prefix_caching": self.prefix_caching,
            "max_model_len": self.max_model_len,
            "max_images": self.max_images,
            "extra_args": list(self.extra_args),
        }


def without_flags(args: list[str], flags: frozenset[str] | set[str]) -> list[str]:
    """Remove flags and their values, in "--flag value" or "--flag=value" form.

    Flags in ``BOOLEAN_FLAGS`` take no value, so the next argument is kept.
    """
    kept: list[str] = []
    skip_value = False
    for arg in args:
        if skip_value:
            skip_value = False
            if not arg.startswith("--"):
                continue
        flag = arg.split("=", 1)[0]
        if flag in flags:
            skip_value = "=" not in arg and flag not in BOOLEAN_FLAGS
            continue
        kept.append(arg)
    return kept


def effective_max_images(profile: ProfileLike, overrides: ServingOverrides) -> int:
    return overrides.max_images or profile.max_images


def vllm_launch_argv(
    profile: ProfileLike,
    overrides: ServingOverrides | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> list[str]:
    """The full vLLM OpenAI server command for this profile and overrides."""
    overrides = overrides or ServingOverrides()
    gmu = overrides.gpu_memory_utilization or profile.gpu_memory_utilization
    argv = [
        *VLLM_ENTRYPOINT,
        "--model",
        profile.model_id,
        "--served-model-name",
        profile.served_name,
        "--host",
        host,
        "--port",
        str(port),
        "--max-model-len",
        str(overrides.max_model_len or profile.max_model_len),
        "--limit-mm-per-prompt",
        json.dumps(
            {"image": effective_max_images(profile, overrides), "video": 0},
            separators=(",", ":"),
        ),
        "--gpu-memory-utilization",
        f"{gmu:g}",
    ]
    if profile.hf_revision:
        argv += ["--revision", profile.hf_revision]
    if profile.gpu_count > 1:
        argv += ["--tensor-parallel-size", str(profile.gpu_count)]

    # Profile flags stay unless an override replaces them.
    drop = set(MANAGED_FLAGS)
    drop |= {f for n, f in VALUE_FLAGS.items() if getattr(overrides, n) is not None}
    if overrides.prefix_caching is not None:
        drop |= set(PREFIX_CACHING_FLAGS)
    argv += without_flags(list(profile.vllm_args), drop)

    for name, flag in VALUE_FLAGS.items():
        value = getattr(overrides, name)
        if value is not None:
            argv += [flag, str(value)]
    if overrides.prefix_caching is not None:
        argv.append(PREFIX_CACHING_FLAGS[0 if overrides.prefix_caching else 1])
    argv += list(overrides.extra_args)
    return argv


def prefix_caching_enabled(argv: list[str]) -> bool | None:
    """True or False if the command sets prefix caching explicitly, else None."""
    state = None
    for arg in argv:
        if arg == PREFIX_CACHING_FLAGS[0]:
            state = True
        elif arg == PREFIX_CACHING_FLAGS[1]:
            state = False
    return state
