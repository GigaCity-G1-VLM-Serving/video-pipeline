"""Infrastructure profiles, RunPod pod bodies, and provisioning/teardown (mocked)."""

import json
from pathlib import Path

import pytest

from gigacity_central.launch import decode_spec
from gigacity_edge.runpod import RunPodError
from gigacity_evaluation import deploy
from gigacity_evaluation.__main__ import main as cli
from gigacity_evaluation.deploy import DeploymentError, Session
from gigacity_evaluation.infrastructure import (
    central_start_script,
    edge_start_script,
    load_infra_profile,
    redact_body,
)
from gigacity_evaluation.spec import resolve_spec

ROOT = Path(__file__).resolve().parents[3]
INFRA = ROOT / "configs/infrastructure"


def runpod_resolved(**central):
    raw = {
        "name": "r",
        "infrastructure": {"mode": "runpod"},
        "central": {
            "backend": "vllm",
            "model_profile": "qwen3-vl-30b-a3b-fp8",
            **central,
        },
        "edge": {"selector": "uniform", "frame_budget": 32},
        "workload": {"dataset": "tad", "questions_path": "data/tad/q.json"},
    }
    return resolve_spec(raw, models_root=ROOT / "configs/models", infra_root=INFRA)


class FakeRunPod:
    """Records calls; pods go PROVISIONING -> RUNNING."""

    def __init__(
        self, *, reject_gpus=(), reject_cpus=(), fail_delete=False, unavailable=()
    ):
        self.reject_gpus = set(reject_gpus)
        self.reject_cpus = set(reject_cpus)
        self.unavailable = set(unavailable)
        self.fail_delete = fail_delete
        self.created: list[dict] = []
        self.deleted: list[str] = []
        self.polls: dict[str, int] = {}

    def gpu_availability(self):
        return {g: "NONE" for g in self.unavailable}

    def request(self, path, method="GET", body=None, query=None):
        assert (path, method) == ("/pods", "POST")
        gpu = body.get("gpu", {}).get("id")
        cpu = body.get("cpu", {}).get("id")
        if gpu in self.reject_gpus or cpu in self.reject_cpus:
            raise RunPodError("no capacity", 400)
        pod = {"id": f"pod{len(self.created)}", "status": "PROVISIONING"}
        self.created.append(body)
        return pod

    def get_pod(self, pod_id):
        self.polls[pod_id] = self.polls.get(pod_id, 0) + 1
        return {"status": "RUNNING" if self.polls[pod_id] > 1 else "PROVISIONING"}

    def delete_pod(self, pod_id):
        if self.fail_delete:
            raise RunPodError("server error", 500)
        self.deleted.append(pod_id)


@pytest.fixture
def central_http(monkeypatch):
    """Fake the central API over the RunPod proxy: ready, or launch failed."""
    state = {"ready": True, "info": {"phase": "starting_engine"}}

    def status(url, **_kw):
        return 200 if state["ready"] and url.endswith("/ready") else 503

    monkeypatch.setattr(deploy, "http_status", status)
    monkeypatch.setattr(deploy, "get_json", lambda url, **_kw: state["info"])
    return state


def session(tmp_path, fake) -> Session:
    return Session(
        state_dir=tmp_path,
        git_commit="a" * 40,
        client_factory=lambda: fake,
        log=lambda _m: None,
        sleep=lambda _s: None,
    )


def resources(tmp_path) -> list[dict]:
    return json.loads((tmp_path / "resources.json").read_text())


def test_profiles_load_and_are_valid():
    central = load_infra_profile("central", INFRA)
    edge = load_infra_profile("edge", INFRA)
    assert central.role == "central" and central.compute.kind == "gpu"
    assert edge.role == "edge" and edge.compute.vcpu_count == 8
    assert "uv sync -q --locked --all-packages" in edge_start_script(edge)
    assert "gigacity_evaluation.edge_agent" in edge_start_script(edge)
    script = central_start_script(central)
    assert "--no-deps ./packages/contracts ./packages/central" in script
    assert script.strip().endswith("exec python3 -m gigacity_central.launch")
    assert 'git checkout -q --detach "$GIGACITY_GIT_COMMIT"' in script


def test_central_pod_body_uses_runpod_v2_fields(monkeypatch):
    monkeypatch.setenv("GIGACITY_CENTRAL_VOLUME_ID", "vol123")
    resolved = runpod_resolved()
    plan = deploy.central_pod_plan(
        resolved,
        run_label="x",
        git_commit="c" * 40,
        admin_token="tok-secret",
        infer_token="infer-secret",
    )
    body = plan["body"]
    assert set(body) <= {
        "name",
        "image",
        "cloud",
        "disk",
        "ports",
        "env",
        "entrypoint",
        "cmd",
        "gpu",
        "cpu",
        "mounts",
        "dataCenterIds",
    }
    assert body["gpu"] == {"id": "NVIDIA L40S", "count": 1}
    assert "cpu" not in body
    assert body["image"] == "vllm/vllm-openai:v0.11.0"
    assert body["ports"] == ["8200/http"]  # engine stays internal
    assert body["mounts"] == {"network": [{"volumeId": "vol123", "path": "/workspace"}]}
    spec = decode_spec(body["env"]["GIGACITY_CENTRAL_LAUNCH"])
    assert spec.model_id == "Qwen/Qwen3-VL-30B-A3B-Instruct-FP8"
    assert spec.allowed_gpus == resolved.gpu_types
    assert spec.vllm_argv == resolved.engine_argv
    redacted = json.dumps(redact_body(body))
    assert "tok-secret" not in redacted


def test_secrets_are_runpod_references(monkeypatch):
    monkeypatch.delenv("GIGACITY_CENTRAL_VOLUME_ID", raising=False)
    resolved = runpod_resolved()
    profile = resolved.central_infra.model_copy(
        update={
            "secrets": resolved.central_infra.secrets.model_copy(
                update={"vllm_api_key": "vllm_api_key", "hf_token": "hf"}
            )
        }
    )
    resolved = resolved.model_copy(update={"central_infra": profile})
    body = deploy.central_pod_plan(
        resolved,
        run_label="x",
        git_commit="c",
        admin_token="t" * 8,
        infer_token="i" * 8,
    )["body"]
    assert body["env"]["VLLM_API_KEY"] == "{{ RUNPOD_SECRET_vllm_api_key }}"
    # The per-run tokens reach the pod but never a printed or saved plan.
    assert body["env"]["CENTRAL_INFER_TOKEN"] == "i" * 8
    assert redact_body(body)["env"]["CENTRAL_INFER_TOKEN"] == "<redacted>"
    assert redact_body(body)["env"]["CENTRAL_ADMIN_TOKEN"] == "<redacted>"
    assert body["env"]["HF_TOKEN"] == "{{ RUNPOD_SECRET_hf }}"
    assert "mounts" not in body  # no volume ID set: weights on container disk
    assert redact_body(body)["env"]["VLLM_API_KEY"].startswith("{{")


def test_edge_pod_body_is_a_cpu_pod(monkeypatch):
    monkeypatch.setenv("GIGACITY_EDGE_VOLUME_ID", "data-vol")
    body = deploy.edge_pod_plan(
        runpod_resolved(), run_label="x", git_commit="c", agent_token="a" * 8
    )["body"]
    assert body["cpu"] == {"id": "cpu5c", "vcpuCount": 8}
    assert "gpu" not in body
    assert body["mounts"]["network"][0]["volumeId"] == "data-vol"
    assert body["env"]["GIGACITY_DATASET_DIR"] == "/workspace/data"


def test_gpu_placement_falls_back_and_is_tracked_at_once(tmp_path, central_http):
    fake = FakeRunPod(
        reject_gpus={"NVIDIA L40S"}, unavailable={"NVIDIA RTX 6000 Ada Generation"}
    )
    with session(tmp_path, fake) as s:
        endpoint = s.ensure_central(runpod_resolved())
        assert endpoint.api_url == "https://pod0-8200.proxy.runpod.net"
        [entry] = resources(tmp_path)
        assert entry["placement"] == "NVIDIA L40"
        assert entry["deleted"] is False
        # Reused when nothing central changed.
        assert s.ensure_central(runpod_resolved()) is endpoint
    assert fake.deleted == ["pod0"]
    assert resources(tmp_path)[0]["deleted"] is True


def test_failed_launch_reports_the_reason_and_deletes_the_pod(tmp_path, central_http):
    central_http["ready"] = False
    central_http["info"] = {
        "phase": "failed",
        "error": "GPU 'NVIDIA A40' is not in the model profile's gpu_types",
        "engine_log_tail": ["line\n"],
    }
    fake = FakeRunPod()
    s = session(tmp_path, fake)
    with pytest.raises(DeploymentError, match="not in the model profile"):
        s.ensure_central(runpod_resolved())
    s.close()
    assert fake.deleted == ["pod0"]


def test_runtime_failure_still_tears_down(tmp_path, central_http):
    fake = FakeRunPod()
    with pytest.raises(RuntimeError, match="boom"), session(tmp_path, fake) as s:
        s.ensure_central(runpod_resolved())
        raise RuntimeError("boom")
    assert fake.deleted == ["pod0"]


def test_changing_central_settings_replaces_the_pod(tmp_path, central_http):
    fake = FakeRunPod()
    with session(tmp_path, fake) as s:
        s.ensure_central(runpod_resolved())
        s.ensure_central(runpod_resolved(overrides={"max_num_seqs": 4}))
        assert fake.deleted == ["pod0"]
    assert fake.deleted == ["pod0", "pod1"]


def test_failed_delete_is_surfaced_and_cleanup_retries(
    tmp_path, central_http, monkeypatch
):
    fake = FakeRunPod(fail_delete=True)
    s = session(tmp_path, fake)
    s.ensure_central(runpod_resolved())
    with pytest.raises(DeploymentError, match="teardown incomplete"):
        s.close()
    [entry] = resources(tmp_path)
    assert entry["deleted"] is False and "server error" in entry["delete_error"]

    fake.fail_delete = False
    monkeypatch.setattr("gigacity_evaluation.__main__.RunPodClient", lambda: fake)
    assert cli(["cleanup", str(tmp_path / "resources.json")]) == 0
    assert resources(tmp_path)[0]["deleted"] is True


def test_keep_pods_leaves_them_running(tmp_path, central_http):
    fake = FakeRunPod()
    with session(tmp_path, fake) as s:
        s.keep_pods = True
        s.ensure_central(runpod_resolved())
    assert fake.deleted == []
    assert resources(tmp_path)[0]["deleted"] is False


def test_no_placement_is_an_error_with_nothing_tracked(tmp_path, central_http):
    fake = FakeRunPod(reject_gpus=set(runpod_resolved().gpu_types))
    s = session(tmp_path, fake)
    with pytest.raises(DeploymentError, match="no central pod could be placed"):
        s.ensure_central(runpod_resolved())
    s.close()
    assert fake.created == [] and resources(tmp_path) == []


def test_pod_names_use_gigacity_g1_and_user_id(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GIGACITY_USER", raising=False)
    resolved = runpod_resolved()
    c_no_user = deploy.central_pod_plan(
        resolved, run_label="r1", git_commit="abc", admin_token="a", infer_token="i"
    )
    e_no_user = deploy.edge_pod_plan(
        resolved, run_label="r1", git_commit="abc", agent_token="g"
    )
    assert c_no_user["body"]["name"] == "gigacity-g1-central-r1"
    assert e_no_user["body"]["name"] == "gigacity-g1-edge-r1"

    monkeypatch.setenv("GIGACITY_USER", "ac3354")
    c_user = deploy.central_pod_plan(
        resolved, run_label="r1", git_commit="abc", admin_token="a", infer_token="i"
    )
    e_user = deploy.edge_pod_plan(
        resolved, run_label="r1", git_commit="abc", agent_token="g"
    )
    assert c_user["body"]["name"] == "gigacity-g1-ac3354-central-r1"
    assert e_user["body"]["name"] == "gigacity-g1-ac3354-edge-r1"


def test_edge_cpu_falls_back_and_hints_on_volume_datacenter_mismatch(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(deploy, "http_status", lambda *_a, **_kw: 200)
    monkeypatch.setenv("GIGACITY_EDGE_VOLUME_ID", "edge-vol")

    fake = FakeRunPod(reject_cpus={"cpu5c"})
    with session(tmp_path / "fallback", fake) as s:
        endpoint = s.ensure_edge(runpod_resolved())
        assert endpoint.url == "https://pod0-8300.proxy.runpod.net"
        [entry] = resources(tmp_path / "fallback")
        assert entry["placement"] == "cpu3c"
    assert fake.deleted == ["pod0"]

    all_rejected = FakeRunPod(reject_cpus={"cpu5c", "cpu3c"})
    s2 = session(tmp_path / "mismatch", all_rejected)
    with pytest.raises(DeploymentError, match="mounted network volume"):
        s2.ensure_edge(runpod_resolved())
    s2.close()
    assert all_rejected.created == []
