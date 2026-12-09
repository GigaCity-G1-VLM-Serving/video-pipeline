"""Experiment configuration: one YAML file for the whole edge-to-central experiment.

Owned by C/D. Three layers, each in its own files:

- Infrastructure profiles (``configs/infrastructure/``): machines and environments.
- Model profiles (``configs/models/``, A/B's ``ModelProfile``): model and serving.
- This experiment file (``configs/experiments/``): what to run, and overrides.

Precedence for serving settings, lowest to highest: model profile, then the
experiment's ``central.overrides``. For hardware: the model profile's
``gpu_types`` is the compatible set; the infrastructure profile may narrow it.

The edge workload is A/B's ``gigacity_edge.experiment`` runner. ``to_runner_configs``
turns this file into one A/B ``ExperimentConfig`` per arm; nothing here replaces
that runner or its selector registry.

``load_spec`` validates everything that can be checked without credentials before
any resource is provisioned, and raises ``ExperimentConfigError`` listing every
problem. Unsupported combinations are errors, never silent defaults.
"""

import copy
import hashlib
import itertools
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from gigacity_central.serving_flags import (
    ServingOverrides,
    effective_max_images,
    vllm_launch_argv,
)
from gigacity_edge.experiment import (
    ArmConfig,
    DatasetConfig,
    EndpointConfig,
    ExperimentConfig,
    PreprocessingConfig,
    _expand_env,
)
from gigacity_edge.model_profiles import ModelProfile, load_profile
from gigacity_evaluation.infrastructure import InfraProfile, load_infra_profile

NAME_PATTERN = r"^[a-z0-9][a-z0-9._-]*$"
# C sends the November 10-11 v1 prompt; other variants exist only in direct_vllm.
CENTRAL_PROMPT_VARIANT = "v1"
_STRICT = ConfigDict(extra="forbid")


class ExperimentConfigError(ValueError):
    """The experiment configuration is invalid; ``problems`` lists every issue."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__(
            "invalid experiment configuration:\n- " + "\n- ".join(problems)
        )


class NodeRef(BaseModel):
    model_config = _STRICT

    profile: str = Field(min_length=1)
    replicas: int = Field(default=1, ge=1)
    # existing mode: URL of an already running node (edge agent or central API).
    url: str | None = None


class CentralNodeRef(NodeRef):
    # existing mode with endpoint_mode direct_vllm: the vLLM base URL.
    vllm_url: str | None = None


class InfrastructureSection(BaseModel):
    model_config = _STRICT

    # local_mock: everything on this machine, synthetic model, no GPU or credentials.
    # existing: use endpoints that are already running (edge local unless edge.url).
    # runpod: create one central GPU pod and one edge CPU pod, then delete them.
    mode: Literal["local_mock", "existing", "runpod"] = "local_mock"
    edge: NodeRef = Field(default_factory=lambda: NodeRef(profile="edge"))
    central: CentralNodeRef = Field(
        default_factory=lambda: CentralNodeRef(profile="central")
    )


class OverridesSection(BaseModel):
    model_config = _STRICT

    max_num_batched_tokens: int | None = Field(default=None, ge=1)
    max_num_seqs: int | None = Field(default=None, ge=1)
    gpu_memory_utilization: float | None = Field(default=None, gt=0, le=1)
    kv_cache_dtype: str | None = None
    prefix_caching: bool | None = None
    max_model_len: int | None = Field(default=None, ge=1)
    max_images: int | None = Field(default=None, ge=1)
    extra_vllm_args: list[str] = Field(default_factory=list)
    # Narrow the GPU types (must be a subset of the model profile's gpu_types).
    gpu_types: list[str] | None = None

    def serving(self) -> ServingOverrides:
        return ServingOverrides(
            max_num_batched_tokens=self.max_num_batched_tokens,
            max_num_seqs=self.max_num_seqs,
            gpu_memory_utilization=self.gpu_memory_utilization,
            kv_cache_dtype=self.kv_cache_dtype,
            prefix_caching=self.prefix_caching,
            max_model_len=self.max_model_len,
            max_images=self.max_images,
            extra_args=tuple(self.extra_vllm_args),
        )


class MockBackendSection(BaseModel):
    model_config = _STRICT

    seed: int | None = None  # None: the experiment seed
    latency_ms_per_frame: float = Field(default=2.0, ge=0)


class CentralSection(BaseModel):
    model_config = _STRICT

    backend: Literal["vllm", "mock"] = "vllm"
    model_profile: str | None = None
    endpoint_mode: Literal["central_api", "direct_vllm"] = "central_api"
    request_timeout_s: float = Field(default=120.0, gt=0)
    overrides: OverridesSection = Field(default_factory=OverridesSection)
    mock: MockBackendSection = Field(default_factory=MockBackendSection)


class EdgeSection(BaseModel):
    model_config = _STRICT

    # Single-arm shorthand (easy to sweep) ...
    selector: str | None = None
    frame_budget: int | None = Field(default=None, ge=1)
    selector_params: dict[str, Any] = Field(default_factory=dict)
    roi_zoom: bool = False
    # ... or A/B's arm list (same fields as configs/tad_*.yaml).
    arms: list[ArmConfig] | None = None
    max_image_side: int = Field(default=448, ge=28)
    jpeg_quality: int = Field(default=85, ge=1, le=100)
    resize: bool = True
    prompt_variant: Literal["v1", "v2-context", "v3-careful"] = "v1"
    # The TAD workload sends one request per clip and question.
    window: Literal["whole_clip"] = "whole_clip"
    window_seconds: float | None = None
    frame_cache: bool = True

    def arm_list(self) -> list[ArmConfig]:
        if self.arms is not None:
            return list(self.arms)
        if self.selector is None or self.frame_budget is None:
            return []
        return [
            ArmConfig(
                name=f"{self.selector}-{self.frame_budget}",
                selector=self.selector,
                budget=self.frame_budget,
                roi_zoom=self.roi_zoom,
                selector_params=self.selector_params,
            )
        ]


class SyntheticDatasetSection(BaseModel):
    model_config = _STRICT

    num_videos: int = Field(default=8, ge=2)
    seconds: float = Field(default=4.0, gt=0.5)
    fps: int = Field(default=10, ge=2)


class WorkloadSection(BaseModel):
    model_config = _STRICT

    dataset: Literal["tad", "synthetic"] = "tad"
    questions_path: Path | None = None
    # Used only by evaluation; never sent to the edge or to C.
    labels_path: Path | None = None
    split: str | None = None
    limit_videos: int | None = Field(default=None, ge=1)
    # closed_loop: a fixed number of requests in flight (benchmark).
    # open_loop: cameras replayed in real time at an arrival rate (not implemented).
    mode: Literal["closed_loop", "open_loop"] = "closed_loop"
    concurrency: int = Field(default=4, ge=1)
    num_cameras: int | None = Field(default=None, ge=1)
    arrival_rate_hz: float | None = Field(default=None, gt=0)
    replay_speed: float | None = Field(default=None, gt=0)
    synthetic: SyntheticDatasetSection = Field(default_factory=SyntheticDatasetSection)


class NetworkSection(BaseModel):
    model_config = _STRICT

    bandwidth_mbps: float | None = Field(default=None, gt=0)
    simulated_latency_ms: int = Field(default=0, ge=0)


class EvaluationSection(BaseModel):
    model_config = _STRICT

    # Deadline checked against the edge-measured round trip. null: no deadline.
    deadline_ms: int | None = Field(default=5000, ge=1)
    auto_report: bool = True


class ResultsSection(BaseModel):
    model_config = _STRICT

    output_dir: Path = Path("results")
    collect_resource_metrics: bool = True
    resource_sample_interval_s: float = Field(default=1.0, gt=0)


class LifecycleSection(BaseModel):
    model_config = _STRICT

    auto_deploy: bool = True
    auto_teardown: bool = True
    # runpod mode checks out the committed HEAD on the pods; a dirty tree would not
    # be what runs. Allow it only knowingly (metadata records it).
    allow_dirty: bool = False


class ExperimentSpec(BaseModel):
    model_config = _STRICT

    name: str = Field(min_length=1, max_length=80, pattern=NAME_PATTERN)
    description: str = ""
    seed: int = 0
    infrastructure: InfrastructureSection = Field(default_factory=InfrastructureSection)
    central: CentralSection = Field(default_factory=CentralSection)
    edge: EdgeSection = Field(default_factory=EdgeSection)
    workload: WorkloadSection = Field(default_factory=WorkloadSection)
    network: NetworkSection = Field(default_factory=NetworkSection)
    evaluation: EvaluationSection = Field(default_factory=EvaluationSection)
    results: ResultsSection = Field(default_factory=ResultsSection)
    lifecycle: LifecycleSection = Field(default_factory=LifecycleSection)


class Resolved(BaseModel):
    """A validated experiment with every profile and derived setting filled in."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    spec: ExperimentSpec
    model_profile: ModelProfile | None
    edge_infra: InfraProfile | None
    central_infra: InfraProfile | None
    serving: dict[str, Any]
    engine_argv: list[str] | None
    max_images: int | None
    gpu_types: list[str]
    gpu_count: int
    image: str | None
    arms: list[ArmConfig]
    config_path: str | None = None

    @property
    def mode(self) -> str:
        return self.spec.infrastructure.mode

    def central_signature(self) -> str:
        """Settings whose change needs a new central deployment (sweep reuse)."""
        data = {
            "mode": self.mode,
            "backend": self.spec.central.backend,
            "endpoint_mode": self.spec.central.endpoint_mode,
            "model": self.model_profile.model_dump(mode="json")
            if self.model_profile
            else None,
            "infra": self.central_infra.model_dump(mode="json")
            if self.central_infra
            else None,
            "engine_argv": self.engine_argv,
            "gpu_types": self.gpu_types,
            "mock": self.spec.central.mock.model_dump(mode="json"),
            "seed": self.spec.seed if self.spec.central.mock.seed is None else None,
            "urls": self.spec.infrastructure.central.model_dump(mode="json"),
        }
        return _digest(data)

    def edge_signature(self) -> str:
        """Settings whose change needs a new edge deployment."""
        data = {
            "mode": self.mode,
            "infra": self.edge_infra.model_dump(mode="json")
            if self.edge_infra
            else None,
            "url": self.spec.infrastructure.edge.url,
        }
        return _digest(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec.model_dump(mode="json"),
            "model_profile": self.model_profile.model_dump(mode="json")
            if self.model_profile
            else None,
            "infrastructure": {
                "edge": self.edge_infra.model_dump(mode="json")
                if self.edge_infra
                else None,
                "central": self.central_infra.model_dump(mode="json")
                if self.central_infra
                else None,
            },
            "serving": self.serving,
            "engine_argv": self.engine_argv,
            "max_images": self.max_images,
            "gpu_types": self.gpu_types,
            "gpu_count": self.gpu_count,
            "image": self.image,
            "arms": [arm.model_dump(mode="json") for arm in self.arms],
            "config_path": self.config_path,
            "precedence": [
                "serving: model profile < experiment central.overrides",
                (
                    "gpu types: model profile gpu_types, narrowed by infrastructure "
                    "compute.gpu_types, then by central.overrides.gpu_types"
                ),
                "image: infrastructure image if set, else the model profile image",
            ],
        }


def _digest(data: Any) -> str:
    blob = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def read_yaml(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ExperimentConfigError([f"{path} must contain a YAML mapping"])
    return _expand_env(raw)


def _arm_frames(arm: ArmConfig) -> int:
    """Largest number of images one request of this arm can carry."""
    budget = arm.adaptive.escalated_budget if arm.adaptive else int(arm.budget or 16)
    return budget * 2 if arm.roi_zoom else budget


def _narrow(allowed: list[str], wanted: list[str] | None, where: str, problems):
    if not wanted:
        return allowed
    outside = [g for g in wanted if g not in allowed]
    if outside:
        problems.append(
            f"{where} lists GPU types the model profile does not allow: {outside} "
            f"(allowed: {allowed})"
        )
        return allowed
    return list(wanted)


def resolve_spec(
    raw: dict[str, Any],
    *,
    models_root: Path = Path("configs/models"),
    infra_root: Path = Path("configs/infrastructure"),
    config_path: str | None = None,
) -> Resolved:
    """Validate a raw experiment mapping and resolve every profile it names."""
    try:
        spec = ExperimentSpec.model_validate(raw)
    except ValidationError as error:
        raise ExperimentConfigError(
            [
                f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}"
                for e in error.errors()
            ]
        ) from None

    problems: list[str] = []
    mode = spec.infrastructure.mode
    central = spec.central
    edge = spec.edge
    workload = spec.workload

    # Workload and network features that the runner does not implement yet.
    if workload.mode == "open_loop":
        problems.append(
            "workload.mode open_loop (real-time camera replay) is not implemented; "
            "it is B's live-monitoring milestone. Use closed_loop."
        )
    for name in ("num_cameras", "arrival_rate_hz", "replay_speed"):
        if getattr(workload, name) is not None:
            problems.append(
                f"workload.{name} applies to open_loop replay, which is not "
                "implemented; closed_loop uses workload.concurrency"
            )
    if spec.network.bandwidth_mbps is not None or spec.network.simulated_latency_ms:
        problems.append(
            "network.bandwidth_mbps and network.simulated_latency_ms are not "
            "implemented (B's uplink emulation, decision 20); leave them unset"
        )
    if edge.window_seconds is not None:
        problems.append(
            "edge.window_seconds needs windowed replay; the whole_clip workload "
            "sends one request per clip and question"
        )

    # Arms: the shorthand or A/B's list, not both.
    if edge.arms is not None and (edge.selector or edge.frame_budget):
        problems.append("set either edge.selector + edge.frame_budget or edge.arms")
    if edge.arms is None and (edge.selector is None or edge.frame_budget is None):
        problems.append("set edge.selector and edge.frame_budget, or edge.arms")
    arms = edge.arm_list()
    names = [arm.name for arm in arms]
    if len(set(names)) != len(names):
        problems.append("edge.arms names must be unique")
    for arm in arms:
        try:
            arm.validate_arm()
        except ValueError as error:
            problems.append(f"edge: {error}")
        if not re.match(NAME_PATTERN, arm.name):
            problems.append(f"arm name {arm.name!r} must match {NAME_PATTERN}")

    # Modes, backends, and endpoints.
    nodes = spec.infrastructure
    if mode == "local_mock":
        if central.backend != "mock":
            problems.append("local_mock mode needs central.backend: mock (no GPU)")
        if central.endpoint_mode != "central_api":
            problems.append("local_mock mode supports endpoint_mode central_api only")
        if nodes.edge.url or nodes.central.url:
            problems.append("local_mock mode starts its own endpoints; remove urls")
    if mode == "runpod" and central.backend != "vllm":
        problems.append("runpod mode needs central.backend: vllm")
    if mode == "existing":
        if central.endpoint_mode == "central_api" and not nodes.central.url:
            problems.append("existing mode needs infrastructure.central.url")
        if central.endpoint_mode == "direct_vllm" and not nodes.central.vllm_url:
            problems.append(
                "existing mode with direct_vllm needs infrastructure.central.vllm_url"
            )
    if central.endpoint_mode == "direct_vllm" and central.backend == "mock":
        problems.append("direct_vllm needs a real vLLM backend, not mock")
    if (
        central.endpoint_mode == "central_api"
        and edge.prompt_variant != CENTRAL_PROMPT_VARIANT
    ):
        problems.append(
            f"C sends prompt {CENTRAL_PROMPT_VARIANT}; other prompt variants need "
            "endpoint_mode direct_vllm"
        )
    for role in ("edge", "central"):
        if getattr(nodes, role).replicas != 1:
            problems.append(
                f"infrastructure.{role}.replicas > 1 is not implemented yet; "
                "see docs/EXPERIMENT_INFRASTRUCTURE.md for the partitioning plan"
            )

    # Dataset.
    if workload.dataset == "synthetic":
        if mode == "runpod" or nodes.edge.url:
            problems.append(
                "the synthetic dataset is generated on this machine; it needs a "
                "local edge (local_mock, or existing mode without edge.url)"
            )
        if workload.questions_path or workload.labels_path:
            problems.append("the synthetic dataset makes its own questions and labels")
    else:
        if workload.questions_path is None:
            problems.append("workload.questions_path is required for the tad dataset")
        local_edge = mode != "runpod" and not nodes.edge.url
        questions = workload.questions_path
        if local_edge and questions is not None and not questions.is_file():
            problems.append(f"questions file not found: {questions}")
        if workload.labels_path is not None and not workload.labels_path.is_file():
            problems.append(f"labels file not found: {workload.labels_path}")

    # Profiles.
    model: ModelProfile | None = None
    if central.backend == "vllm":
        if not central.model_profile:
            problems.append("central.model_profile is required for the vllm backend")
        else:
            try:
                model = load_profile(central.model_profile, models_root)
            except (OSError, ValueError) as error:
                problems.append(f"model profile: {error}")
            else:
                if not model.enabled:
                    problems.append(
                        f"model profile {model.name} is disabled; enable it only "
                        "after the model and its vLLM support are confirmed"
                    )
    elif central.model_profile:
        problems.append("central.model_profile is ignored by the mock backend; remove")

    edge_infra = central_infra = None
    if mode == "runpod":
        for role in ("edge", "central"):
            try:
                profile = load_infra_profile(getattr(nodes, role).profile, infra_root)
            except (OSError, ValueError) as error:
                problems.append(f"{role} infrastructure profile: {error}")
                continue
            if profile.role != role:
                problems.append(
                    f"infrastructure.{role}.profile {profile.name} has role "
                    f"{profile.role}"
                )
                continue
            if role == "edge":
                edge_infra = profile
            else:
                central_infra = profile

    # Serving: flags, image limit, GPU compatibility.
    serving: dict[str, Any] = {}
    engine_argv = None
    max_images = None
    gpu_types: list[str] = []
    gpu_count = 1
    image = None
    try:
        overrides = central.overrides.serving()
    except ValueError as error:
        problems.append(f"central.overrides: {error}")
        overrides = None
    if model is not None and overrides is not None:
        serving = overrides.as_dict()
        max_images = effective_max_images(model, overrides)
        too_big = [arm.name for arm in arms if _arm_frames(arm) > max_images]
        if too_big:
            problems.append(
                f"arms {too_big} can send more than {max_images} images, the "
                "engine limit (model profile max_images or overrides.max_images)"
            )
        expose = central.endpoint_mode == "direct_vllm" or (
            central_infra is not None and central_infra.expose_engine
        )
        engine_port = central_infra.ports["engine"] if central_infra else 8000
        engine_argv = vllm_launch_argv(
            model,
            overrides,
            host="0.0.0.0" if expose else "127.0.0.1",
            port=engine_port,
        )
        gpu_types = list(model.gpu_types)
        if central_infra is not None:
            gpu_types = _narrow(
                gpu_types,
                central_infra.compute.gpu_types,
                f"infrastructure profile {central_infra.name}",
                problems,
            )
            infra_count = central_infra.compute.gpu_count
            gpu_count = infra_count or model.gpu_count
            if infra_count and infra_count != model.gpu_count:
                problems.append(
                    f"infrastructure gpu_count {infra_count} differs from model "
                    f"profile gpu_count {model.gpu_count}; tensor parallelism comes "
                    "from the model profile"
                )
            image = central_infra.image or model.image
        else:
            gpu_count = model.gpu_count
            image = model.image
        gpu_types = _narrow(
            gpu_types, central.overrides.gpu_types, "central.overrides", problems
        )
    elif central.backend == "mock" and central.overrides != OverridesSection():
        problems.append("central.overrides apply to the vllm backend only")
    if edge_infra is not None:
        too_big = [arm.name for arm in arms if _arm_frames(arm) > 64]
        if too_big:
            problems.append(f"arms {too_big} exceed 64 frames")

    if problems:
        raise ExperimentConfigError(problems)
    return Resolved(
        spec=spec,
        model_profile=model,
        edge_infra=edge_infra,
        central_infra=central_infra,
        serving=serving,
        engine_argv=engine_argv,
        max_images=max_images,
        gpu_types=gpu_types,
        gpu_count=gpu_count,
        image=image,
        arms=arms,
        config_path=config_path,
    )


def load_spec(path: Path, **roots) -> Resolved:
    return resolve_spec(read_yaml(path), config_path=str(path), **roots)


def to_runner_configs(
    resolved: Resolved,
    *,
    run_id: str,
    endpoint_url: str,
    output_dir: Path,
    questions_path: Path,
    frame_cache_dir: Path | None,
) -> list[dict[str, Any]]:
    """One A/B ``ExperimentConfig`` (as JSON) per arm; labels never included.

    Each arm gets its own run ID, ``<run_id>--<arm>``, so window IDs are unique
    across arms and C's records can be matched to the arm that sent them.
    """
    spec = resolved.spec
    served = (
        resolved.model_profile.served_name
        if resolved.model_profile
        else "central-synthetic"
    )
    configs = []
    for arm in resolved.arms:
        config = ExperimentConfig(
            run_name=f"{run_id}--{arm.name}",
            dataset=DatasetConfig(
                questions_path=questions_path,
                labels_path=None,
                limit_videos=spec.workload.limit_videos,
            ),
            endpoint=EndpointConfig(
                mode=spec.central.endpoint_mode,
                base_url=endpoint_url,
                api_key_env="VLLM_API_KEY",
                model=served,
                prompt_variant=spec.edge.prompt_variant,
                concurrency=spec.workload.concurrency,
                timeout_s=spec.central.request_timeout_s,
            ),
            preprocessing=PreprocessingConfig(
                max_image_side=spec.edge.max_image_side,
                jpeg_quality=spec.edge.jpeg_quality,
                resize=spec.edge.resize,
            ),
            arms=[arm],
            output_dir=output_dir,
            frame_cache_dir=frame_cache_dir if spec.edge.frame_cache else None,
        )
        configs.append(config.model_dump(mode="json"))
    return configs


# Sweeps ---------------------------------------------------------------------


class SweepSpec(BaseModel):
    model_config = _STRICT

    name: str = Field(min_length=1, pattern=NAME_PATTERN)
    base_config: Path
    # Dotted path in the experiment file -> values. All combinations are run.
    sweep: dict[str, list[Any]] = Field(min_length=1)


def _set_dotted(data: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = data
    for key in keys[:-1]:
        child = node.setdefault(key, {})
        if not isinstance(child, dict):
            raise ExperimentConfigError(
                [f"sweep key {dotted}: {key} is not a mapping in the base config"]
            )
        node = child
    node[keys[-1]] = value


def _slug(value: Any) -> str:
    if isinstance(value, dict) and "name" in value:
        value = value["name"]
    elif isinstance(value, list):
        value = "+".join(_slug(v) for v in value)
    text = re.sub(r"[^a-z0-9.+]+", "-", str(value).lower()).strip("-").replace("+", "_")
    return text or "x"


def expand_sweep(path: Path) -> tuple[SweepSpec, list[tuple[dict, dict[str, Any]]]]:
    """Read a sweep file. Returns the sweep and (raw config, parameters) per run."""
    raw = read_yaml(path)
    try:
        sweep = SweepSpec.model_validate(raw)
    except ValidationError as error:
        raise ExperimentConfigError(
            [
                f"sweep {'.'.join(map(str, e['loc']))}: {e['msg']}"
                for e in error.errors()
            ]
        ) from None
    base_path = sweep.base_config
    if not base_path.is_absolute() and not base_path.is_file():
        base_path = path.parent / base_path
    base = read_yaml(base_path)
    keys = list(sweep.sweep)
    empty = [k for k in keys if not sweep.sweep[k]]
    if empty:
        raise ExperimentConfigError([f"sweep values for {empty} are empty"])
    variants = []
    for values in itertools.product(*(sweep.sweep[k] for k in keys)):
        params = dict(zip(keys, values, strict=True))
        config = copy.deepcopy(base)
        for key, value in params.items():
            _set_dotted(config, key, value)
        suffix = "-".join(f"{k.split('.')[-1]}{_slug(v)}" for k, v in params.items())
        config["name"] = f"{config.get('name', sweep.name)}--{suffix}"[:80].rstrip("-")
        variants.append((config, params))
    names = [c["name"] for c, _ in variants]
    if len(set(names)) != len(names):
        raise ExperimentConfigError(["sweep variant names collide; shorten keys"])
    return sweep, variants


# Repository state -------------------------------------------------------------


def git_state(repo: Path = Path(".")) -> dict[str, Any]:
    """Commit, branch, dirty flag, and whether HEAD is on a remote branch."""

    def git(*args: str) -> str | None:
        if shutil.which("git") is None:
            return None
        try:
            return subprocess.run(
                ["git", *args],
                cwd=repo,
                capture_output=True,
                text=True,
                check=True,
                timeout=20,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    remote_branches = git("branch", "-r", "--contains", commit) if commit else None
    remote = git("remote", "get-url", "origin")
    if remote:
        remote = re.sub(r"//[^@/]+@", "//", remote)  # drop any embedded credentials
    return {
        "commit": commit,
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "on_remote": bool(remote_branches) if remote_branches is not None else None,
        "remote_url": remote,
    }
