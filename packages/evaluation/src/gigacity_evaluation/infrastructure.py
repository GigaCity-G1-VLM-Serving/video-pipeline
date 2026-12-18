"""Infrastructure profiles: the machine and environment for edge and central nodes.

Owned by C/D. A profile in ``configs/infrastructure/`` says which container image,
compute (GPU types or CPU flavor), disk, network volume, ports, repository, and
secrets a node uses. Model and serving behavior stay in ``configs/models/``
(``gigacity_edge.model_profiles``); this module never repeats those settings.

The functions here only build data: start scripts and RunPod REST v2 pod bodies
(fields from https://docs.runpod.io/api-reference-v2/pods/create-a-pod). Pods are
created by ``gigacity_evaluation.deploy`` through A/B's ``RunPodClient``.
"""

import os
import shlex
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

INFRA_DIR = Path("configs/infrastructure")
SECRET_REF = "{{{{ RUNPOD_SECRET_{name} }}}}"
_STRICT = ConfigDict(extra="forbid", frozen=True)


class GpuCompute(BaseModel):
    model_config = _STRICT

    kind: Literal["gpu"]
    gpu_types: list[str] = Field(default_factory=list)
    gpu_count: int | None = Field(default=None, ge=1)


class CpuCompute(BaseModel):
    model_config = _STRICT

    kind: Literal["cpu"]
    cpu_flavor_ids: list[str] = Field(min_length=1)
    vcpu_count: int = Field(ge=2)

    @model_validator(mode="after")
    def power_of_two(self) -> "CpuCompute":
        if self.vcpu_count & (self.vcpu_count - 1):
            raise ValueError("vcpu_count must be a power of two (RunPod rule)")
        return self


Compute = Annotated[GpuCompute | CpuCompute, Field(discriminator="kind")]


class Storage(BaseModel):
    model_config = _STRICT

    network_volume_id_env: str | None = None
    mount_path: str = "/workspace"
    model_cache_dir: str | None = None
    dataset_dir: str | None = None
    state_dir: str = Field(min_length=1)

    def network_volume_id(self) -> str | None:
        if not self.network_volume_id_env:
            return None
        return os.environ.get(self.network_volume_id_env) or None


class Repository(BaseModel):
    model_config = _STRICT

    url: str = Field(min_length=1, pattern=r"^https://")
    token_secret: str | None = None


class Readiness(BaseModel):
    model_config = _STRICT

    startup_timeout_s: float = Field(default=1200, gt=0)
    poll_s: float = Field(default=15, gt=0)


class Secrets(BaseModel):
    model_config = _STRICT

    vllm_api_key: str | None = None
    hf_token: str | None = None


class InfraProfile(BaseModel):
    """One node type (edge or central) and how to run it."""

    model_config = _STRICT

    name: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9.-]*$")
    role: Literal["edge", "central"]
    provider: Literal["runpod"] = "runpod"
    image: str | None = None
    apt_packages: list[str] = Field(default_factory=list)
    uv_version: str | None = None
    uv_extras: list[str] = Field(default_factory=list)
    compute: Compute
    cloud: Literal["SECURE", "COMMUNITY"] = "SECURE"
    data_center_ids: list[str] = Field(default_factory=list)
    disk_gb: int = Field(ge=1)
    storage: Storage
    ports: dict[str, int]
    expose_engine: bool = False
    repository: Repository
    secrets: Secrets = Field(default_factory=Secrets)
    readiness: Readiness = Field(default_factory=Readiness)

    @model_validator(mode="after")
    def role_matches_compute(self) -> "InfraProfile":
        if self.role == "central":
            if self.compute.kind != "gpu":
                raise ValueError("a central profile needs GPU compute")
            missing = {"central_api", "engine"} - set(self.ports)
            if missing:
                raise ValueError(f"central ports missing: {sorted(missing)}")
            if not self.storage.model_cache_dir:
                raise ValueError("a central profile needs storage.model_cache_dir")
        else:
            if self.image is None:
                raise ValueError("an edge profile needs an image")
            if "agent" not in self.ports:
                raise ValueError("edge ports must include agent")
            if not self.storage.dataset_dir:
                raise ValueError("an edge profile needs storage.dataset_dir")
            if self.uv_version is None:
                raise ValueError("an edge profile must pin uv_version")
        for port in self.ports.values():
            if not 0 < port < 65536:
                raise ValueError(f"invalid port {port}")
        return self


def load_infra_profile(profile: str | Path, root: Path = INFRA_DIR) -> InfraProfile:
    """Load an infrastructure profile by name (``configs/infrastructure``) or path."""
    path = Path(profile)
    if path.suffix not in (".yaml", ".yml") and not path.exists():
        path = root / f"{profile}.yaml"
    if not path.is_file():
        available = sorted(p.stem for p in root.glob("*.yaml")) if root.is_dir() else []
        raise FileNotFoundError(
            f"infrastructure profile not found: {path} "
            f"(available: {', '.join(available) or 'none'})"
        )
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return InfraProfile.model_validate(data)


def _clone_and_checkout(repo_dir: str) -> list[str]:
    """Shell lines that check out GIGACITY_GIT_COMMIT into repo_dir."""
    return [
        'if [ -n "${GITHUB_TOKEN:-}" ]; then',
        '  REPO_URL="${GIGACITY_REPO_URL/https:\\/\\//https://x-access-token:${GITHUB_TOKEN}@}"',
        "else",
        '  REPO_URL="$GIGACITY_REPO_URL"',
        "fi",
        f"if [ ! -d {repo_dir}/.git ]; then",
        f'  git clone -q --filter=blob:none "$REPO_URL" {repo_dir}',
        "fi",
        f"cd {repo_dir}",
        'git fetch -q origin "$GIGACITY_GIT_COMMIT"',
        'git checkout -q --detach "$GIGACITY_GIT_COMMIT"',
        'echo "checked out $(git rev-parse HEAD)"',
    ]


def central_start_script(profile: InfraProfile) -> str:
    """Pod start command: check out the pinned commit, install C, run the launcher.

    C is installed with ``pip --no-deps`` into the engine image's Python, so vLLM's
    pinned dependencies are not changed; C needs only pydantic, which vLLM ships.
    """
    repo = "/opt/gigacity/repo"
    lines = [
        "set -euo pipefail",
        (
            "command -v git >/dev/null || "
            "(apt-get update -qq && apt-get install -y -qq git >/dev/null)"
        ),
        "mkdir -p /opt/gigacity",
        *_clone_and_checkout(repo),
        "python3 -m pip install -q --no-deps ./packages/contracts ./packages/central",
        'mkdir -p "$HF_HOME" "$GIGACITY_STATE_DIR"',
        "exec python3 -m gigacity_central.launch",
    ]
    return "\n".join(lines)


def edge_start_script(profile: InfraProfile) -> str:
    """Pod start command: tools, pinned commit, locked install, then the agent."""
    repo = "/opt/gigacity/repo"
    extras = " ".join(f"--extra {shlex.quote(e)}" for e in profile.uv_extras)
    apt = " ".join(shlex.quote(p) for p in profile.apt_packages)
    lines = [
        "set -euo pipefail",
        "export DEBIAN_FRONTEND=noninteractive",
    ]
    if apt:
        lines.append(
            f"apt-get update -qq && apt-get install -y -qq --no-install-recommends "
            f"{apt} >/dev/null"
        )
    lines += [
        f"python3 -m pip install -q uv=={shlex.quote(profile.uv_version or '')}",
        "mkdir -p /opt/gigacity",
        *_clone_and_checkout(repo),
        'if [ ! -e data ]; then ln -s "$GIGACITY_DATASET_DIR" data; fi',
        f"uv sync -q --locked --all-packages {extras}".rstrip(),
        'mkdir -p "$GIGACITY_STATE_DIR"',
        (
            "exec uv run --no-sync python -m gigacity_evaluation.edge_agent "
            '--host 0.0.0.0 --port "$GIGACITY_AGENT_PORT" --work-dir "$GIGACITY_STATE_DIR"'
        ),
    ]
    return "\n".join(lines)


def _secret_env(name: str | None, variable: str) -> dict[str, str]:
    return {variable: SECRET_REF.format(name=name)} if name else {}


def pod_body(
    profile: InfraProfile,
    *,
    name: str,
    image: str,
    env: dict[str, str],
    script: str,
    ports: list[int],
    gpu_id: str | None = None,
    gpu_count: int = 1,
    cpu_flavor_id: str | None = None,
) -> dict[str, Any]:
    """A ``POST /v2/pods`` body. Exactly one of gpu_id or cpu_flavor_id is set."""
    if (gpu_id is None) == (cpu_flavor_id is None):
        raise ValueError("give exactly one of gpu_id or cpu_flavor_id")
    body: dict[str, Any] = {
        "name": name,
        "image": image,
        "cloud": profile.cloud,
        "disk": profile.disk_gb,
        "ports": [f"{port}/http" for port in ports],
        "env": {
            **env,
            **_secret_env(profile.repository.token_secret, "GITHUB_TOKEN"),
        },
        "entrypoint": ["/bin/bash", "-c"],
        "cmd": [script],
    }
    if profile.data_center_ids:
        body["dataCenterIds"] = list(profile.data_center_ids)
    if gpu_id is not None:
        body["gpu"] = {"id": gpu_id, "count": gpu_count}
    else:
        assert isinstance(profile.compute, CpuCompute)
        body["cpu"] = {"id": cpu_flavor_id, "vcpuCount": profile.compute.vcpu_count}
    volume = profile.storage.network_volume_id()
    if volume:
        body["mounts"] = {
            "network": [{"volumeId": volume, "path": profile.storage.mount_path}]
        }
    return body


def central_env(
    profile: InfraProfile,
    *,
    launch_spec_b64: str,
    git_commit: str,
    admin_token: str,
    infer_token: str,
) -> dict[str, str]:
    """Environment for the central pod. Secrets are RunPod secret references."""
    return {
        "GIGACITY_CENTRAL_LAUNCH": launch_spec_b64,
        "GIGACITY_GIT_COMMIT": git_commit,
        "GIGACITY_REPO_URL": profile.repository.url,
        "GIGACITY_STATE_DIR": profile.storage.state_dir,
        "HF_HOME": profile.storage.model_cache_dir or "/root/.cache/huggingface",
        "CENTRAL_ADMIN_TOKEN": admin_token,
        "CENTRAL_INFER_TOKEN": infer_token,
        **_secret_env(profile.secrets.vllm_api_key, "VLLM_API_KEY"),
        **_secret_env(profile.secrets.hf_token, "HF_TOKEN"),
    }


def edge_env(profile: InfraProfile, *, git_commit: str, agent_token: str) -> dict:
    return {
        "GIGACITY_GIT_COMMIT": git_commit,
        "GIGACITY_REPO_URL": profile.repository.url,
        "GIGACITY_DATASET_DIR": profile.storage.dataset_dir or "",
        "GIGACITY_STATE_DIR": profile.storage.state_dir,
        "GIGACITY_AGENT_PORT": str(profile.ports["agent"]),
        "EDGE_AGENT_TOKEN": agent_token,
    }


# Environment variables whose values never go into metadata or logs.
SENSITIVE_ENV = (
    "CENTRAL_ADMIN_TOKEN",
    "CENTRAL_INFER_TOKEN",
    "EDGE_AGENT_TOKEN",
    "VLLM_API_KEY",
    "HF_TOKEN",
    "GITHUB_TOKEN",
    "RUNPOD_API_KEY",
)


def redact_body(body: dict[str, Any]) -> dict[str, Any]:
    """A pod body safe to print or save: tokens and the launch blob shortened."""
    env = dict(body.get("env", {}))
    for key, value in list(env.items()):
        if key in SENSITIVE_ENV and "RUNPOD_SECRET_" not in value:
            env[key] = "<redacted>"
    if "GIGACITY_CENTRAL_LAUNCH" in env:
        env["GIGACITY_CENTRAL_LAUNCH"] = (
            f"<base64 launch spec, {len(env['GIGACITY_CENTRAL_LAUNCH'])} chars>"
        )
    return {**body, "env": env}
