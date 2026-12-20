"""RunPod v2 helpers and runpod_ctl, tested offline with a fake HTTP opener."""

import importlib.util
import io
import json
import urllib.error
from pathlib import Path

import pytest

from gigacity_edge.model_profiles import ModelProfile
from gigacity_edge.runpod import (
    RunPodClient,
    RunPodError,
    create_pod,
    gpu_order,
    load_api_key,
    load_user_id,
    pod_body,
    proxy_url,
    resource_name,
    sync_template,
    template_body,
    wait_ready,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/runpod_ctl.py"
V1_FIELDS = {"imageName", "gpuTypeIds", "containerDiskInGb", "dockerStartCmd"}


def profile(**overrides) -> ModelProfile:
    data = {
        "name": "test-model",
        "model_id": "org/model",
        "hf_revision": "abc123",
        "served_name": "test-model",
        "image": "vllm/vllm-openai:v0.11.0",
        "gpu_types": ["NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation", "NVIDIA L40"],
        "max_model_len": 8192,
        "max_images": 16,
    }
    return ModelProfile.model_validate({**data, **overrides})


class FakeResponse(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FakeRunPod:
    """Records requests; answers from a route table of (method, path) -> reply."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def __call__(self, request, timeout):
        path = request.full_url.removeprefix("https://api.runpod.io/v2")
        body = json.loads(request.data) if request.data else None
        self.calls.append((request.get_method(), path, body, dict(request.headers)))
        reply = self.routes[(request.get_method(), path.split("?")[0])]
        if callable(reply):
            reply = reply(path, body)
        if isinstance(reply, int):
            raise urllib.error.HTTPError(
                request.full_url, reply, "error", {}, io.BytesIO(b'{"title":"x"}')
            )
        return FakeResponse(json.dumps(reply).encode())


def client_for(routes) -> tuple[RunPodClient, FakeRunPod]:
    fake = FakeRunPod(routes)
    return RunPodClient(api_key="test-key", opener=fake), fake


def test_bodies_use_v2_fields_only():
    pod = pod_body(profile(), "p", "NVIDIA L40S")
    template = template_body(profile())
    assert not V1_FIELDS & (set(pod) | set(template))
    assert pod["gpu"] == {"id": "NVIDIA L40S", "count": 1}
    assert template["name"] == "gigacity-g1-test-model"
    assert pod["cmd"] == template["cmd"]
    from_template = pod_body(profile(), "p", "NVIDIA L40S", template_id="t1")
    assert from_template["templateId"] == "t1" and "image" not in from_template


def test_requests_send_the_key_only_in_the_header():
    client, fake = client_for({("GET", "/pods/p1"): {"id": "p1"}})
    client.get_pod("p1")
    _, path, _, headers = fake.calls[0]
    assert headers["Authorization"] == "Bearer test-key"
    assert "test-key" not in path


def test_list_reads_every_page():
    def pods(path, _):
        if "cursor=c2" in path:
            return {"pods": [{"id": "b"}], "pagination": {"nextCursor": None}}
        return {"pods": [{"id": "a"}], "pagination": {"nextCursor": "c2"}}

    client, _ = client_for({("GET", "/pods"): pods})
    assert [pod["id"] for pod in client.list_pods()] == ["a", "b"]


def test_gpu_order_skips_unavailable_types():
    order = gpu_order(profile(), {"NVIDIA L40S": "NONE", "NVIDIA L40": "LOW"})
    assert order == ["NVIDIA RTX 6000 Ada Generation", "NVIDIA L40"]


def test_create_pod_falls_back_to_the_next_gpu_type():
    tried = []

    def create(_, body):
        tried.append(body["gpu"]["id"])
        return 400 if len(tried) == 1 else {"id": "p9", "gpu": body["gpu"]}

    client, _ = client_for(
        {
            ("GET", "/catalog/gpus"): {
                "gpus": [{"id": "NVIDIA L40S", "availability": "HIGH"}]
            },
            ("POST", "/pods"): create,
        }
    )
    pod = create_pod(client, profile(), "p")
    assert pod["id"] == "p9"
    assert tried == ["NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation"]


def test_create_pod_reports_when_no_gpu_can_be_placed():
    client, _ = client_for(
        {("GET", "/catalog/gpus"): {"gpus": []}, ("POST", "/pods"): 400}
    )
    with pytest.raises(RunPodError, match="no pod could be placed"):
        create_pod(client, profile(), "p")


def test_disabled_profiles_cannot_start_pods():
    client, fake = client_for({})
    with pytest.raises(RunPodError, match="disabled"):
        create_pod(client, profile(enabled=False, hf_revision=None), "p")
    assert fake.calls == []


@pytest.mark.parametrize("existing", [True, False])
def test_sync_updates_or_creates_the_template(existing):
    templates = [{"id": "t1", "name": "gigacity-g1-test-model"}] if existing else []
    client, fake = client_for(
        {
            ("GET", "/templates"): {"templates": templates, "pagination": {}},
            ("PATCH", "/templates/t1"): {"id": "t1"},
            ("POST", "/templates"): {"id": "t2"},
        }
    )
    template_id, created = sync_template(client, profile())
    assert (template_id, created) == (("t1", False) if existing else ("t2", True))
    method, _, body, _ = fake.calls[-1]
    assert method == ("PATCH" if existing else "POST")
    assert ("name" in body) is (not existing)


def test_wait_ready_waits_for_running_and_health():
    states = iter(["PROVISIONING", "STARTING", "RUNNING", "RUNNING"])
    client, _ = client_for({("GET", "/pods/p1"): lambda *_: {"status": next(states)}})
    health = iter([False, True])
    seen = []
    url = wait_ready(
        client,
        "p1",
        profile(),
        timeout_s=100,
        health=lambda _: next(health),
        clock=lambda: 0.0,
        sleep=lambda _: None,
        on_status=seen.append,
    )
    assert url == proxy_url("p1", 8000) == "https://p1-8000.proxy.runpod.net"
    assert seen == ["PROVISIONING", "STARTING", "RUNNING"]


def test_wait_ready_fails_fast_on_error_state_and_times_out():
    client, _ = client_for({("GET", "/pods/p1"): {"status": "ERROR"}})
    with pytest.raises(RunPodError, match="ERROR"):
        wait_ready(client, "p1", profile(), timeout_s=10, sleep=lambda _: None)
    client, _ = client_for({("GET", "/pods/p1"): {"status": "STARTING"}})
    ticks = iter([0.0, 5.0, 11.0])
    with pytest.raises(RunPodError, match="not ready"):
        wait_ready(
            client,
            "p1",
            profile(),
            timeout_s=10,
            clock=lambda: next(ticks),
            sleep=lambda _: None,
        )


def load_cli():
    spec = importlib.util.spec_from_file_location("runpod_ctl", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_render_needs_no_key(monkeypatch, capsys):
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    cli = load_cli()
    assert cli.main(["render", "--profile", "qwen3-vl-30b-a3b-fp8"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["gpu"]["id"] == "NVIDIA L40S"


def test_cli_list_and_down_use_the_client(capsys):
    cli = load_cli()
    client, fake = client_for(
        {
            ("GET", "/pods"): {
                "pods": [{"id": "p1", "name": "alpha"}, {"id": "p2", "name": "beta"}],
                "pagination": {},
            },
            ("DELETE", "/pods/p1"): {},
        }
    )
    args = cli.build_parser().parse_args(["list", "--filter", "alp"])
    assert cli.run(args, client) == 0
    assert "p1" in capsys.readouterr().out
    assert cli.run(cli.build_parser().parse_args(["down", "p1"]), client) == 0
    assert fake.calls[-1][:2] == ("DELETE", "/pods/p1")


def test_resource_name_uses_gigacity_g1_and_optional_user(monkeypatch, tmp_path):
    monkeypatch.delenv("GIGACITY_USER", raising=False)
    monkeypatch.chdir(tmp_path)
    assert resource_name("qwen") == "gigacity-g1-qwen"
    assert resource_name("qwen", shared=True) == "gigacity-g1-qwen"

    monkeypatch.setenv("GIGACITY_USER", "AC_3354 ")
    assert load_user_id() == "ac-3354"
    assert resource_name("central-r1") == "gigacity-g1-ac-3354-central-r1"
    assert resource_name("qwen", shared=True) == "gigacity-g1-qwen"
    assert len(resource_name("x" * 80, max_len=60)) == 60

    monkeypatch.delenv("GIGACITY_USER", raising=False)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    (tmp_path / ".env").write_text(
        '# RunPod settings\nexport GIGACITY_USER="ac3354"\nRUNPOD_API_KEY="rp-test-key" # inline\n',
        encoding="utf-8",
    )
    assert load_user_id(tmp_path / ".env") == "ac3354"
    assert load_api_key(tmp_path / ".env") == "rp-test-key"
    assert resource_name("pod") == "gigacity-g1-ac3354-pod"


def test_cli_list_mine_filters_by_user_prefix(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIGACITY_USER", "ac3354")
    cli = load_cli()
    client, _ = client_for(
        {
            ("GET", "/pods"): {
                "pods": [
                    {"id": "p1", "name": "gigacity-g1-ac3354-central-1"},
                    {"id": "p2", "name": "gigacity-g1-other-central-1"},
                ],
                "pagination": {},
            }
        }
    )
    args = cli.build_parser().parse_args(["list", "--mine"])
    assert cli.run(args, client) == 0
    out = capsys.readouterr().out
    assert "p1" in out and "p2" not in out
