"""Deploy the edge and central nodes for an experiment, and always tear them down.

Owned by C/D. Three modes, chosen by ``infrastructure.mode``:

- ``local_mock``: C's server with the synthetic backend and the edge agent, both as
  threads on this machine. No GPU, credentials, or network.
- ``existing``: endpoints someone already started (``infrastructure.*.url``). The
  edge agent runs locally unless ``infrastructure.edge.url`` is set.
- ``runpod``: one central GPU pod (engine + C, ``gigacity_central.launch``) and one
  edge CPU pod (``gigacity_evaluation.edge_agent``), through A/B's ``RunPodClient``.

``Session`` keeps deployments alive across the runs of a sweep and replaces one only
when its signature changes (for example a different model or vLLM flag). Every pod
is written to ``resources.json`` as soon as RunPod returns its ID, before waiting
for it, so a failed start never leaves an untracked paid pod. ``Session.close``
deletes every pod it created, even after errors, and raises if any delete fails.
"""

import json
import os
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from gigacity_central.backends import synthetic_backend
from gigacity_central.launch import LaunchSpec, encode_spec, package_versions
from gigacity_central.server import build_server
from gigacity_edge.runpod import (
    FAILED_STATES,
    RunPodClient,
    RunPodError,
    proxy_url,
    resource_name,
)
from gigacity_evaluation.edge_agent import build_agent
from gigacity_evaluation.infrastructure import (
    CpuCompute,
    central_env,
    central_start_script,
    edge_env,
    edge_start_script,
    pod_body,
    redact_body,
)
from gigacity_evaluation.spec import Resolved

USER_AGENT = "gigacity-evaluation/0.1"
PLACEMENT_ERRORS = (400, 409, 422)


class DeploymentError(RuntimeError):
    """A node could not be started or did not become ready."""


# HTTP helpers ------------------------------------------------------------------


def _request(
    url: str,
    *,
    token: str | None = None,
    body: dict | None = None,
    timeout: float = 30.0,
) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    request = Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def get_json(url: str, *, token: str | None = None, timeout: float = 30.0) -> dict:
    return json.loads(_request(url, token=token, timeout=timeout))


def get_bytes(url: str, *, token: str | None = None, timeout: float = 120.0) -> bytes:
    return _request(url, token=token, timeout=timeout)


def post_json(url: str, body: dict, *, token: str | None = None) -> dict:
    return json.loads(_request(url, token=token, body=body))


def http_status(url: str, *, token: str | None = None, timeout: float = 10.0) -> int:
    """HTTP status of a GET, or 0 when the server cannot be reached."""
    try:
        _request(url, token=token, timeout=timeout)
        return 200
    except HTTPError as error:
        return error.code
    except (URLError, OSError, ValueError):
        return 0


# Endpoints -------------------------------------------------------------------


@dataclass
class CentralEndpoint:
    kind: str
    api_url: str | None
    vllm_url: str | None
    admin_token: str | None
    signature: str
    pod_id: str | None = None
    stop: Callable[[], None] | None = None
    # Bearer token for POST /v1/infer; the edge sends it with every request.
    infer_token: str | None = None


@dataclass
class EdgeEndpoint:
    kind: str
    url: str
    token: str | None
    signature: str
    environment: str
    pod_id: str | None = None
    stop: Callable[[], None] | None = None


def _serve(server) -> Callable[[], None]:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def stop() -> None:
        server.shutdown()
        thread.join(timeout=10)
        server.server_close()

    return stop


# Resource tracking -------------------------------------------------------------


@dataclass
class ResourceTracker:
    """Paid resources this session created, persisted after every change."""

    path: Path
    resources: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.resources, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def add(self, **resource: Any) -> dict[str, Any]:
        entry = {"deleted": False, "created_unix_ms": time.time_ns() // 1_000_000}
        entry.update(resource)
        with self.lock:
            self.resources.append(entry)
            self.save()
        return entry

    def mark_deleted(self, entry: dict[str, Any], error: str | None = None) -> None:
        with self.lock:
            if error is None:
                entry["deleted"] = True
                entry["deleted_unix_ms"] = time.time_ns() // 1_000_000
                entry.pop("delete_error", None)
            else:
                entry["delete_error"] = error
            self.save()

    def live(self) -> list[dict[str, Any]]:
        return [r for r in self.resources if not r["deleted"]]


def delete_pods(
    client: RunPodClient,
    tracker: ResourceTracker,
    entries: list[dict[str, Any]],
    *,
    attempts: int = 3,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> list[str]:
    """Delete pods; returns errors for pods that could not be deleted."""
    errors = []
    for entry in entries:
        last = None
        for attempt in range(attempts):
            try:
                client.delete_pod(entry["id"])
                last = None
                break
            except RunPodError as error:
                if error.status == 404:  # already gone
                    last = None
                    break
                last = str(error)
                sleep(2 * (attempt + 1))
        tracker.mark_deleted(entry, last)
        if last:
            errors.append(f"pod {entry['id']} ({entry.get('role')}): {last}")
            log(f"could not delete pod {entry['id']}: {last}")
        else:
            log(f"deleted pod {entry['id']} ({entry.get('role')})")
    return errors


# RunPod planning -----------------------------------------------------------------


def launch_spec(resolved: Resolved, *, run_label: str, git_commit: str) -> LaunchSpec:
    model = resolved.model_profile
    infra = resolved.central_infra
    assert model is not None and infra is not None and resolved.engine_argv
    return LaunchSpec(
        vllm_argv=resolved.engine_argv,
        vllm_env=dict(model.env),
        vllm_port=infra.ports["engine"],
        served_name=model.served_name,
        model_id=model.model_id,
        hf_revision=model.hf_revision,
        allowed_gpus=resolved.gpu_types,
        require_gpu_match=True,
        central_host="0.0.0.0",
        central_port=infra.ports["central_api"],
        backend_timeout_s=resolved.spec.central.request_timeout_s,
        state_dir=Path(infra.storage.state_dir),
        startup_timeout_s=infra.readiness.startup_timeout_s,
        metadata={
            "session": run_label,
            "git_commit": git_commit,
            "model_profile": model.name,
            "infrastructure_profile": infra.name,
        },
    )


def central_pod_plan(
    resolved: Resolved,
    *,
    run_label: str,
    git_commit: str,
    admin_token: str,
    infer_token: str,
) -> dict[str, Any]:
    infra = resolved.central_infra
    assert infra is not None and resolved.image
    spec = launch_spec(resolved, run_label=run_label, git_commit=git_commit)
    ports = [infra.ports["central_api"]]
    if resolved.spec.central.endpoint_mode == "direct_vllm" or infra.expose_engine:
        ports.append(infra.ports["engine"])
    return {
        "role": "central",
        "gpu_candidates": resolved.gpu_types,
        "gpu_count": resolved.gpu_count,
        "launch_spec": json.loads(spec.model_dump_json()),
        "body": pod_body(
            infra,
            name=resource_name(f"central-{run_label}", max_len=60),
            image=resolved.image,
            env=central_env(
                infra,
                launch_spec_b64=encode_spec(spec),
                git_commit=git_commit,
                admin_token=admin_token,
                infer_token=infer_token,
            ),
            script=central_start_script(infra),
            ports=ports,
            gpu_id=resolved.gpu_types[0] if resolved.gpu_types else "UNSET",
            gpu_count=resolved.gpu_count,
        ),
    }


def edge_pod_plan(
    resolved: Resolved, *, run_label: str, git_commit: str, agent_token: str
) -> dict[str, Any]:
    infra = resolved.edge_infra
    assert infra is not None and infra.image
    assert isinstance(infra.compute, CpuCompute)
    return {
        "role": "edge",
        "cpu_candidates": infra.compute.cpu_flavor_ids,
        "body": pod_body(
            infra,
            name=resource_name(f"edge-{run_label}", max_len=60),
            image=infra.image,
            env=edge_env(infra, git_commit=git_commit, agent_token=agent_token),
            script=edge_start_script(infra),
            ports=[infra.ports["agent"]],
            cpu_flavor_id=infra.compute.cpu_flavor_ids[0],
        ),
    }


def redacted_plan(plan: dict[str, Any]) -> dict[str, Any]:
    return {**plan, "body": redact_body(plan["body"])}


# Session -------------------------------------------------------------------------


class Session:
    """Owns the deployments of one experiment or sweep; close() tears them down."""

    def __init__(
        self,
        *,
        state_dir: Path,
        git_commit: str | None,
        client_factory: Callable[[], RunPodClient] = RunPodClient,
        log: Callable[[str], None] = print,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.state_dir = state_dir
        self.git_commit = git_commit
        self.client_factory = client_factory
        self._client: RunPodClient | None = None
        self.log = log
        self.sleep = sleep
        self.clock = clock
        self.label = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
        self.tracker = ResourceTracker(state_dir / "resources.json")
        self.tracker.save()  # every session records what it created, even nothing
        self.central: CentralEndpoint | None = None
        self.edge: EdgeEndpoint | None = None
        self.keep_pods = False

    @property
    def client(self) -> RunPodClient:
        if self._client is None:
            self._client = self.client_factory()
        return self._client

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    # Central -----------------------------------------------------------------
    def ensure_central(self, resolved: Resolved) -> CentralEndpoint:
        signature = resolved.central_signature()
        if self.central is not None and self.central.signature == signature:
            return self.central
        if self.central is not None:
            self.log("central settings changed; replacing the central deployment")
            self._stop_central()
        mode = resolved.mode
        if mode == "local_mock":
            self.central = self._local_central(resolved, signature)
        elif mode == "existing":
            nodes = resolved.spec.infrastructure.central
            self.central = CentralEndpoint(
                kind="existing",
                api_url=nodes.url,
                vllm_url=nodes.vllm_url,
                admin_token=_env_token("CENTRAL_ADMIN_TOKEN"),
                signature=signature,
                infer_token=_env_token("CENTRAL_INFER_TOKEN"),
            )
        else:
            self.central = self._runpod_central(resolved, signature)
        return self.central

    def _local_central(self, resolved: Resolved, signature: str) -> CentralEndpoint:
        mock = resolved.spec.central.mock
        seed = resolved.spec.seed if mock.seed is None else mock.seed
        state = self.state_dir / "central-local"
        state.mkdir(parents=True, exist_ok=True)
        token = secrets.token_urlsafe(16)
        infer_token = secrets.token_urlsafe(16)
        info = {
            "phase": "ready",
            "backend": "mock",
            "engine_argv": None,
            "versions": package_versions(),
            "mock": {"seed": seed, "latency_ms_per_frame": mock.latency_ms_per_frame},
        }
        server = build_server(
            synthetic_backend(
                seed=seed, latency_ms_per_frame=mock.latency_ms_per_frame
            ),
            model_id="central-synthetic",
            is_synthetic=True,
            port=0,
            results_log=state / f"results-{signature}.jsonl",
            server_info=lambda: info,
            admin_token=token,
            infer_token=infer_token,
        )
        stop = _serve(server)
        url = f"http://127.0.0.1:{server.server_port}"
        self.log(f"local mock central API at {url}")
        return CentralEndpoint(
            kind="local_mock",
            api_url=url,
            vllm_url=None,
            admin_token=token,
            signature=signature,
            stop=stop,
            infer_token=infer_token,
        )

    def _create_pod(
        self, plan: dict[str, Any], candidates: list[str], field_name: str
    ) -> dict:
        body = plan["body"]
        errors = []
        if field_name == "gpu":
            try:
                availability = self.client.gpu_availability()
            except RunPodError:
                availability = {}
            candidates = [c for c in candidates if availability.get(c, "") != "NONE"]
        for candidate in candidates:
            if field_name == "gpu":
                attempt = {**body, "gpu": {**body["gpu"], "id": candidate}}
            else:
                attempt = {**body, "cpu": {**body["cpu"], "id": candidate}}
            try:
                pod = self.client.request("/pods", "POST", attempt)
            except RunPodError as error:
                if error.status not in PLACEMENT_ERRORS:
                    raise
                errors.append(f"{candidate}: HTTP {error.status}")
                continue
            self.tracker.add(
                kind="runpod_pod",
                id=pod["id"],
                role=plan["role"],
                name=body["name"],
                placement=candidate,
            )
            self.log(f"created {plan['role']} pod {pod['id']} on {candidate}")
            return pod
        hint = ""
        if field_name == "cpu" and "mounts" in body:
            hint = (
                "; check that the mounted network volume is in a datacenter that "
                "offers these CPU flavors (e.g. EUR-IS-1)"
            )
        raise DeploymentError(
            f"no {plan['role']} pod could be placed ({'; '.join(errors) or 'none'}){hint}"
        )

    def _wait_running(self, pod_id: str, deadline: float, poll_s: float) -> None:
        while self.clock() < deadline:
            status = self.client.get_pod(pod_id).get("status", "")
            if status in FAILED_STATES:
                raise DeploymentError(f"pod {pod_id} entered state {status}")
            if status == "RUNNING":
                return
            self.sleep(poll_s)
        raise DeploymentError(f"pod {pod_id} did not reach RUNNING")

    def _runpod_central(self, resolved: Resolved, signature: str) -> CentralEndpoint:
        infra = resolved.central_infra
        assert infra is not None
        token = secrets.token_urlsafe(24)
        infer_token = secrets.token_urlsafe(24)
        plan = central_pod_plan(
            resolved,
            run_label=self.label,
            git_commit=self.git_commit or "",
            admin_token=token,
            infer_token=infer_token,
        )
        pod = self._create_pod(plan, resolved.gpu_types, "gpu")
        endpoint = CentralEndpoint(
            kind="runpod",
            api_url=proxy_url(pod["id"], infra.ports["central_api"]),
            vllm_url=proxy_url(pod["id"], infra.ports["engine"])
            if len(plan["body"]["ports"]) > 1
            else None,
            admin_token=token,
            signature=signature,
            pod_id=pod["id"],
            infer_token=infer_token,
        )
        self.central = endpoint  # tracked for teardown even if waiting fails
        deadline = self.clock() + infra.readiness.startup_timeout_s
        self._wait_running(pod["id"], deadline, infra.readiness.poll_s)
        self.wait_central_ready(endpoint, deadline, infra.readiness.poll_s)
        return endpoint

    def wait_central_ready(
        self, endpoint: CentralEndpoint, deadline: float, poll_s: float
    ) -> None:
        last_phase = None
        while self.clock() < deadline:
            if http_status(f"{endpoint.api_url}/ready") == 200:
                self.log("central API ready")
                return
            try:
                info = get_json(
                    f"{endpoint.api_url}/v1/server-info", token=endpoint.admin_token
                )
            except (OSError, ValueError):
                info = {}
            phase = info.get("phase")
            if phase != last_phase and phase:
                self.log(f"central launcher phase: {phase}")
                last_phase = phase
            if phase == "failed":
                tail = "".join(info.get("engine_log_tail", [])[-15:])
                raise DeploymentError(
                    f"central launch failed: {info.get('error')}\n{tail}".rstrip()
                )
            self.sleep(poll_s)
        raise DeploymentError("central API did not become ready in time")

    def _stop_central(self) -> None:
        central = self.central
        self.central = None
        if central is None:
            return
        if central.stop is not None:
            central.stop()
        if central.pod_id is not None and not self.keep_pods:
            entries = [r for r in self.tracker.live() if r["id"] == central.pod_id]
            errors = delete_pods(
                self.client, self.tracker, entries, log=self.log, sleep=self.sleep
            )
            if errors:
                raise DeploymentError("; ".join(errors))

    # Edge --------------------------------------------------------------------
    def ensure_edge(self, resolved: Resolved) -> EdgeEndpoint:
        signature = resolved.edge_signature()
        if self.edge is not None and self.edge.signature == signature:
            return self.edge
        if self.edge is not None:
            self._stop_edge()
        nodes = resolved.spec.infrastructure.edge
        if resolved.mode == "runpod":
            self.edge = self._runpod_edge(resolved, signature)
        elif nodes.url:
            self.edge = EdgeEndpoint(
                kind="existing",
                url=nodes.url.rstrip("/"),
                token=_env_token("EDGE_AGENT_TOKEN"),
                signature=signature,
                environment="existing-agent",
            )
        else:
            token = secrets.token_urlsafe(16)
            server = build_agent(
                self.state_dir / "edge-local",
                port=0,
                token=token,
                kind="local-workstation",
            )
            stop = _serve(server)
            url = f"http://127.0.0.1:{server.server_port}"
            self.log(f"local edge agent at {url}")
            self.edge = EdgeEndpoint(
                kind="local",
                url=url,
                token=token,
                signature=signature,
                environment="local-workstation",
                stop=stop,
            )
        return self.edge

    def _runpod_edge(self, resolved: Resolved, signature: str) -> EdgeEndpoint:
        infra = resolved.edge_infra
        assert infra is not None and isinstance(infra.compute, CpuCompute)
        token = secrets.token_urlsafe(24)
        plan = edge_pod_plan(
            resolved,
            run_label=self.label,
            git_commit=self.git_commit or "",
            agent_token=token,
        )
        pod = self._create_pod(plan, infra.compute.cpu_flavor_ids, "cpu")
        endpoint = EdgeEndpoint(
            kind="runpod",
            url=proxy_url(pod["id"], infra.ports["agent"]),
            token=token,
            signature=signature,
            environment="emulated-cloud-cpu",
            pod_id=pod["id"],
        )
        self.edge = endpoint
        deadline = self.clock() + infra.readiness.startup_timeout_s
        self._wait_running(pod["id"], deadline, infra.readiness.poll_s)
        while self.clock() < deadline:
            if http_status(f"{endpoint.url}/health") == 200:
                self.log("edge agent ready")
                return endpoint
            self.sleep(infra.readiness.poll_s)
        raise DeploymentError("edge agent did not become ready in time")

    def _stop_edge(self) -> None:
        edge = self.edge
        self.edge = None
        if edge is None:
            return
        if edge.stop is not None:
            edge.stop()
        if edge.pod_id is not None and not self.keep_pods:
            entries = [r for r in self.tracker.live() if r["id"] == edge.pod_id]
            errors = delete_pods(
                self.client, self.tracker, entries, log=self.log, sleep=self.sleep
            )
            if errors:
                raise DeploymentError("; ".join(errors))

    # Teardown ------------------------------------------------------------------
    def close(self) -> None:
        """Stop local servers and delete every pod; raise if a delete failed."""
        errors = []
        for stop in (self._stop_edge, self._stop_central):
            try:
                stop()
            except Exception as error:  # noqa: BLE001 - keep tearing down
                errors.append(str(error))
        live = self.tracker.live()
        if live and self.keep_pods:
            self.log(
                f"auto_teardown is off: {len(live)} pod(s) still running; delete "
                f"them with: python -m gigacity_evaluation cleanup "
                f"{self.tracker.path}"
            )
        elif live:
            errors += delete_pods(
                self.client, self.tracker, live, log=self.log, sleep=self.sleep
            )
        if errors:
            raise DeploymentError(
                "teardown incomplete; see resources.json: " + "; ".join(errors)
            )


def _env_token(name: str) -> str | None:
    return os.environ.get(name) or None
