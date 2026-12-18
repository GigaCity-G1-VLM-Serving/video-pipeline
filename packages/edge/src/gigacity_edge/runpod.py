"""RunPod REST v2 helpers: render, sync templates, and start, wait for, and stop pods.

Owned by A/B. A model profile (``gigacity_edge.model_profiles``) becomes a RunPod v2
pod request or template. The API key comes from ``RUNPOD_API_KEY`` or a ``.env``
file and is never printed. The vLLM API key inside the pod comes from a RunPod
secret (``{{ RUNPOD_SECRET_<name> }}``), so no key is stored in the repo.

REST v2 accepts one GPU type per pod, so ``create_pod`` tries the profile's
``gpu_types`` in order, skipping types the catalog reports as unavailable.
"""

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gigacity_edge.model_profiles import ModelProfile

API_ROOT = "https://api.runpod.io/v2"
USER_AGENT = "gigacity-edge/0.1"
RESOURCE_PREFIX = "gigacity-g1"
TEMPLATE_PREFIX = f"{RESOURCE_PREFIX}-"
USER_ENV = "GIGACITY_USER"
FAILED_STATES = {"ERROR", "TERMINATED", "EXITED"}

Opener = Callable[..., Any]


class RunPodError(RuntimeError):
    """A RunPod API call failed. ``status`` is the HTTP status, if any."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def load_api_key(env_file: Path = Path(".env")) -> str:
    """Read RUNPOD_API_KEY from the environment or a .env file."""
    if key := os.environ.get("RUNPOD_API_KEY"):
        return key.strip()
    if env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip().removeprefix("export ").strip()
            if line.startswith("RUNPOD_API_KEY="):
                return line.split("=", 1)[1].strip().strip("\"'")
    raise RunPodError("RUNPOD_API_KEY not found in the environment or .env")


class RunPodClient:
    """Minimal REST v2 client. ``opener`` is replaceable for offline tests."""

    def __init__(
        self,
        api_key: str | None = None,
        root: str = API_ROOT,
        opener: Opener = urllib.request.urlopen,
        timeout_s: float = 30.0,
    ):
        self._api_key = api_key
        self.root = root.rstrip("/")
        self._opener = opener
        self.timeout_s = timeout_s

    def request(
        self,
        path: str,
        method: str = "GET",
        body: dict | None = None,
        query: dict | None = None,
    ) -> dict:
        if self._api_key is None:
            self._api_key = load_api_key()
        url = f"{self.root}{path}"
        if query:
            url += "?" + urllib.parse.urlencode(query)
        headers = {"Authorization": f"Bearer {self._api_key}", "User-Agent": USER_AGENT}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode()
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener(request, timeout=self.timeout_s) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:300]
            raise RunPodError(
                f"RunPod {method} {path}: HTTP {error.code}: {detail}", error.code
            ) from None
        except OSError as error:
            raise RunPodError(
                f"RunPod {method} {path}: {type(error).__name__}"
            ) from None
        return json.loads(raw) if raw.strip() else {}

    def paginate(self, path: str, key: str) -> list[dict]:
        """Read every page of a v2 list endpoint (``pagination.nextCursor``)."""
        items: list[dict] = []
        cursor = None
        while True:
            page = self.request(path, query={"cursor": cursor} if cursor else None)
            items.extend(page.get(key, []))
            cursor = (page.get("pagination") or {}).get("nextCursor")
            if not cursor:
                return items

    # Pods
    def list_pods(self) -> list[dict]:
        return self.paginate("/pods", "pods")

    def get_pod(self, pod_id: str) -> dict:
        return self.request(f"/pods/{pod_id}")

    def stop_pod(self, pod_id: str) -> dict:
        return self.request(f"/pods/{pod_id}/action", "POST", {"action": "stop"})

    def delete_pod(self, pod_id: str) -> None:
        self.request(f"/pods/{pod_id}", "DELETE")

    # Templates
    def list_templates(self) -> list[dict]:
        return self.paginate("/templates", "templates")

    # Catalog
    def gpu_availability(self) -> dict[str, str]:
        """GPU type id -> availability (HIGH, MEDIUM, LOW, NONE) for pods."""
        page = self.request(
            "/catalog/gpus", query={"include": "AVAILABILITY", "product": "POD"}
        )
        return {gpu["id"]: gpu.get("availability", "") for gpu in page.get("gpus", [])}


def load_user_id(env_file: Path = Path(".env")) -> str | None:
    """Read optional GIGACITY_USER from the environment or .env and sanitize it."""
    raw = os.environ.get(USER_ENV)
    if raw is None and env_file.is_file():
        for line_raw in env_file.read_text(encoding="utf-8").splitlines():
            line = line_raw.strip().removeprefix("export ").strip()
            if line.startswith(f"{USER_ENV}="):
                raw = line.split("=", 1)[1].strip().strip("\"'")
                break
    if not raw:
        return None
    cleaned = re.sub(r"[^a-z0-9-]+", "-", raw.strip().lower()).strip("-")
    return cleaned or None


def resource_name(
    suffix: str,
    *,
    shared: bool = False,
    user: str | None = None,
    max_len: int | None = None,
) -> str:
    """Build a RunPod resource name ``gigacity-g1[-<user>]-<suffix>``.

    Shared resources (templates, common volumes) omit the user identifier.
    Per-user resources include ``user`` (or ``GIGACITY_USER`` from env / ``.env``)
    when set, falling back to ``gigacity-g1-<suffix>``.
    """
    owner = None if shared else (user if user is not None else load_user_id())
    parts = [RESOURCE_PREFIX]
    if owner:
        clean_owner = re.sub(r"[^a-z0-9-]+", "-", owner.strip().lower()).strip("-")
        if clean_owner:
            parts.append(clean_owner)
    clean_suffix = suffix.lstrip("-")
    if clean_suffix:
        parts.append(clean_suffix)
    name = "-".join(parts)
    return name[:max_len] if max_len is not None else name


def template_name(profile: ModelProfile) -> str:
    return resource_name(profile.name, shared=True)


def container_spec(profile: ModelProfile) -> dict:
    """The container fields shared by v2 pod and template requests."""
    return {
        "image": profile.image,
        "disk": profile.disk_gb,
        "ports": profile.ports(),
        "env": profile.container_env(),
        "entrypoint": ["/bin/bash", "-c"],
        "cmd": [profile.start_script()],
    }


def template_body(profile: ModelProfile) -> dict:
    """``POST /v2/templates`` body for a model profile."""
    return {"name": template_name(profile), **container_spec(profile), "public": False}


def pod_body(
    profile: ModelProfile,
    name: str,
    gpu_id: str,
    template_id: str | None = None,
) -> dict:
    """``POST /v2/pods`` body. With a template, the container comes from it."""
    body: dict[str, Any] = {
        "name": name,
        "gpu": {"id": gpu_id, "count": profile.gpu_count},
        "cloud": "SECURE",
    }
    if template_id:
        body["templateId"] = template_id
    else:
        body.update(container_spec(profile))
    return body


def require_enabled(profile: ModelProfile) -> None:
    if not profile.enabled:
        raise RunPodError(
            f"profile {profile.name} is disabled; set model_id, hf_revision and "
            "enabled: true first"
        )


def sync_template(client: RunPodClient, profile: ModelProfile) -> tuple[str, bool]:
    """Create or update the profile's template. Returns (template id, created)."""
    require_enabled(profile)
    body = template_body(profile)
    for template in client.list_templates():
        if template.get("name") == body["name"]:
            update = {key: value for key, value in body.items() if key != "name"}
            client.request(f"/templates/{template['id']}", "PATCH", update)
            return template["id"], False
    created = client.request("/templates", "POST", body)
    return created["id"], True


def gpu_order(profile: ModelProfile, availability: dict[str, str]) -> list[str]:
    """Profile GPU types in order, without types the catalog marks unavailable."""
    return [gpu for gpu in profile.gpu_types if availability.get(gpu, "") != "NONE"]


def create_pod(
    client: RunPodClient,
    profile: ModelProfile,
    name: str,
    template_id: str | None = None,
) -> dict:
    """Start a pod on the first profile GPU type RunPod can place."""
    require_enabled(profile)
    try:
        availability = client.gpu_availability()
    except RunPodError:
        availability = {}
    candidates = gpu_order(profile, availability)
    errors = []
    for gpu_id in candidates:
        try:
            return client.request(
                "/pods", "POST", pod_body(profile, name, gpu_id, template_id)
            )
        except RunPodError as error:
            if error.status not in (400, 409, 422):
                raise
            errors.append(f"{gpu_id}: HTTP {error.status}")
    tried = "; ".join(errors) or "no GPU type has availability"
    raise RunPodError(f"no pod could be placed for {profile.name} ({tried})")


def proxy_url(pod_id: str, port: int) -> str:
    return f"https://{pod_id}-{port}.proxy.runpod.net"


def http_ok(url: str, timeout_s: float = 10.0) -> bool:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return response.status == 200
    except (OSError, ValueError):
        return False


def wait_ready(
    client: RunPodClient,
    pod_id: str,
    profile: ModelProfile,
    timeout_s: float | None = None,
    poll_s: float = 15.0,
    health: Callable[[str], bool] = http_ok,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    on_status: Callable[[str], None] | None = None,
) -> str:
    """Wait until the pod is RUNNING and vLLM answers /health. Returns its base URL."""
    deadline = clock() + (timeout_s or profile.startup_timeout_s)
    base_url = proxy_url(pod_id, profile.port)
    last = None
    while clock() < deadline:
        status = client.get_pod(pod_id).get("status", "")
        if status != last and on_status:
            on_status(status)
        last = status
        if status in FAILED_STATES:
            raise RunPodError(f"pod {pod_id} entered state {status}")
        if status == "RUNNING" and health(f"{base_url}/health"):
            return base_url
        sleep(poll_s)
    raise RunPodError(
        f"pod {pod_id} not ready after {timeout_s or profile.startup_timeout_s} s"
    )
