"""RunPod REST v2 command line: model profiles to templates and pods.

Reads RUNPOD_API_KEY from the environment or `.env` without ever printing it.
`render` needs no key. Run from the repository root, for example:

    python packages/edge/scripts/runpod_ctl.py render --profile qwen3-vl-30b-a3b-fp8
    python packages/edge/scripts/runpod_ctl.py sync --profile qwen3-vl-30b-a3b-fp8
    python packages/edge/scripts/runpod_ctl.py up --profile qwen3-vl-30b-a3b-fp8
    python packages/edge/scripts/runpod_ctl.py down <pod-id>

`up` starts a pod and waits until vLLM answers /health (cold starts take 5-20
minutes), then prints the base URL. Pods bill until you run `down` or `stop`.
"""

import argparse
import json
import sys

from gigacity_edge.model_profiles import load_profile
from gigacity_edge.runpod import (
    RunPodClient,
    RunPodError,
    create_pod,
    pod_body,
    resource_name,
    sync_template,
    template_body,
    wait_ready,
)


def _print_pod(pod: dict) -> None:
    gpu = (pod.get("gpu") or {}).get("id")
    print(
        f"{pod.get('id')}  {pod.get('name', '')}  status={pod.get('status')}  "
        f"gpu={gpu}  dc={pod.get('dataCenterId')}  cost=${pod.get('cost')}/hr"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List pods (all pages)")
    p_list.add_argument("--filter", default="", help="Substring filter on pod name")
    p_list.add_argument(
        "--mine",
        action="store_true",
        help="Filter to gigacity-g1[-<GIGACITY_USER>]- pods",
    )
    for name in ("status", "stop"):
        sub.add_parser(name).add_argument("pod_id")
    for name in ("down", "terminate"):
        sub.add_parser(name, help="Delete a pod").add_argument("pod_id")

    p_render = sub.add_parser("render", help="Print a v2 request body (no API call)")
    p_render.add_argument("--profile", required=True)
    p_render.add_argument("--kind", choices=("pod", "template"), default="pod")
    p_render.add_argument("--gpu", help="GPU type id (default: first in profile)")
    p_render.add_argument(
        "--name",
        default=None,
        help="Pod name (default: gigacity-g1[-<GIGACITY_USER>]-<profile>)",
    )

    p_sync = sub.add_parser("sync", help="Create or update the profile's template")
    p_sync.add_argument("--profile", required=True)

    p_up = sub.add_parser("up", help="Start a pod and wait for vLLM /health")
    p_up.add_argument("--profile", required=True)
    p_up.add_argument(
        "--name",
        help="Pod name (default: gigacity-g1[-<GIGACITY_USER>]-<profile>)",
    )
    p_up.add_argument("--template-id", help="Start from this template id")
    p_up.add_argument("--no-wait", action="store_true")
    p_up.add_argument("--timeout", type=float, help="Seconds to wait for /health")

    p_wait = sub.add_parser("wait", help="Wait for an existing pod's vLLM /health")
    p_wait.add_argument("pod_id")
    p_wait.add_argument("--profile", required=True)
    p_wait.add_argument("--timeout", type=float)
    return parser


def run(args: argparse.Namespace, client: RunPodClient) -> int:
    if args.command == "render":
        profile = load_profile(args.profile)
        if args.kind == "template":
            body = template_body(profile)
        else:
            pod_name = args.name or resource_name(profile.name)
            body = pod_body(profile, pod_name, args.gpu or profile.gpu_types[0])
        print(json.dumps(body, indent=2))
        return 0
    if args.command == "list":
        needle = args.filter or (f"{resource_name('')}-" if args.mine else "")
        for pod in client.list_pods():
            if needle in str(pod.get("name", "")):
                _print_pod(pod)
        return 0
    if args.command == "status":
        pod = client.get_pod(args.pod_id)
        keys = ("id", "name", "status", "dataCenterId", "cost", "gpu")
        print(json.dumps({key: pod.get(key) for key in keys}, indent=2))
        return 0
    if args.command == "stop":
        result = client.stop_pod(args.pod_id)
        print("STOP:", args.pod_id, result.get("status", "ok"))
        return 0
    if args.command in ("down", "terminate"):
        client.delete_pod(args.pod_id)
        print("DELETED:", args.pod_id)
        return 0
    if args.command == "sync":
        template_id, created = sync_template(client, load_profile(args.profile))
        print(("CREATED" if created else "UPDATED"), "template", template_id)
        return 0
    if args.command in ("up", "wait"):
        profile = load_profile(args.profile)
        if args.command == "up":
            name = args.name or resource_name(profile.name)
            pod = create_pod(client, profile, name, args.template_id)
            pod_id = pod["id"]
            gpu = (pod.get("gpu") or {}).get("id")
            print(f"POD {pod_id} on {gpu} (cost ${pod.get('cost')}/hr)", flush=True)
            if args.no_wait:
                return 0
        else:
            pod_id = args.pod_id

        def report(status: str) -> None:
            print("status:", status, flush=True)

        url = wait_ready(client, pod_id, profile, args.timeout, on_status=report)
        print(f"READY {url}  (stop it with: runpod_ctl.py down {pod_id})")
        return 0
    return 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args, RunPodClient())
    except (RunPodError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
