"""Model profiles: one YAML file per serving model in ``configs/models/``.

Owned by A/B. A profile names the model, its exact Hugging Face revision, the vLLM
image and flags, and the GPUs that can serve it. ``gigacity_edge.runpod`` turns a
profile into a RunPod v2 pod or template, so swapping the serving model means
choosing another profile, not editing code.

To add a model, copy an existing profile, change ``name``, ``model_id``,
``hf_revision``, ``served_name`` and ``gpu_types``, and run
``python packages/edge/scripts/runpod_ctl.py render --profile <name>`` to check it.
"""

import json
import shlex
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROFILE_DIR = Path("configs/models")
# vLLM reads its API key from this variable; the pod gets it from a RunPod secret.
API_KEY_ENV = "VLLM_API_KEY"


class ModelProfile(BaseModel):
    """One serving model and how to launch it with vLLM."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9.-]*$")
    description: str = ""
    enabled: bool = True
    model_id: str = Field(min_length=1, description="Hugging Face repository")
    hf_revision: str | None = Field(
        default=None, description="Commit of the Hugging Face repository"
    )
    served_name: str = Field(min_length=1)
    image: str = Field(min_length=1)
    gpu_types: list[str] = Field(min_length=1, description="Tried in this order")
    gpu_count: int = Field(default=1, ge=1)
    max_model_len: int = Field(gt=0)
    max_images: int = Field(gt=0)
    gpu_memory_utilization: float = Field(default=0.90, gt=0, le=1)
    vllm_args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    disk_gb: int = Field(default=80, gt=0)
    port: int = Field(default=8000, gt=0, lt=65536)
    log_port: int | None = Field(
        default=8001,
        description="Serves the vLLM startup log over HTTP; null to disable",
    )
    api_key_secret: str = Field(
        default="vllm_api_key", description="RunPod secret that holds the API key"
    )
    startup_timeout_s: int = Field(default=1500, gt=0)

    @model_validator(mode="after")
    def runnable_profiles_are_pinned(self) -> Self:
        if self.enabled and not self.hf_revision:
            raise ValueError("an enabled profile must pin hf_revision")
        if self.log_port is not None and self.log_port == self.port:
            raise ValueError("log_port must differ from port")
        if API_KEY_ENV in self.env:
            raise ValueError(f"{API_KEY_ENV} comes from api_key_secret, not env")
        return self

    def vllm_command(self) -> list[str]:
        """The vLLM OpenAI server command for this profile (no secrets in it)."""
        command = [
            "python3",
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            self.model_id,
            "--served-model-name",
            self.served_name,
            "--host",
            "0.0.0.0",
            "--port",
            str(self.port),
            "--max-model-len",
            str(self.max_model_len),
            "--limit-mm-per-prompt",
            # "video": 0 matches gigacity_central.serving_flags: no video memory
            # is reserved, because the edge sends only images.
            json.dumps({"image": self.max_images, "video": 0}, separators=(",", ":")),
            "--gpu-memory-utilization",
            f"{self.gpu_memory_utilization:g}",
        ]
        if self.hf_revision:
            command += ["--revision", self.hf_revision]
        if self.gpu_count > 1:
            command += ["--tensor-parallel-size", str(self.gpu_count)]
        return command + list(self.vllm_args)

    def start_script(self) -> str:
        """Container start script: optional log server, then vLLM with its log."""
        vllm = shlex.join(self.vllm_command())
        if self.log_port is None:
            return f"exec {vllm}"
        return (
            "mkdir -p /logs && cd /logs && "
            f"(python3 -m http.server {self.log_port} --directory /logs "
            ">/dev/null 2>&1 &) && "
            "nvidia-smi > /logs/nvidia-smi.txt 2>&1; "
            f"{vllm} 2>&1 | tee /logs/vllm.log"
        )

    def ports(self) -> list[str]:
        ports = [f"{self.port}/http"]
        if self.log_port is not None:
            ports.append(f"{self.log_port}/http")
        return ports

    def container_env(self) -> dict[str, str]:
        """Environment for the pod; the API key is a RunPod secret placeholder."""
        return {
            **self.env,
            API_KEY_ENV: f"{{{{ RUNPOD_SECRET_{self.api_key_secret} }}}}",
        }


def resolve_profile_path(profile: str | Path, root: Path = PROFILE_DIR) -> Path:
    """Accept a profile file path, or a profile name found in ``configs/models``."""
    path = Path(profile)
    if path.suffix in (".yaml", ".yml") or path.exists():
        return path
    return root / f"{profile}.yaml"


def load_profile(profile: str | Path, root: Path = PROFILE_DIR) -> ModelProfile:
    """Load and validate a model profile by name or path."""
    path = resolve_profile_path(profile, root)
    if not path.is_file():
        available = sorted(p.stem for p in root.glob("*.yaml")) if root.is_dir() else []
        raise FileNotFoundError(
            f"model profile not found: {path} (available: {', '.join(available) or 'none'})"
        )
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return ModelProfile.model_validate(data)
