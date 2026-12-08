"""Minimal RunPod REST v2 helper (list, status, stop, terminate).

Reads RUNPOD_API_KEY from the environment or `.env` without ever printing it.
"""

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://api.runpod.io/v2/pods"


def _load_api_key() -> str:
    if key := os.environ.get("RUNPOD_API_KEY"):
        return key.strip()
    env_path = Path(".env")
    if env_path.is_file():
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if line.startswith("RUNPOD_API_KEY="):
                return line.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit("RUNPOD_API_KEY not found in environment or .env")


def _request(path: str = "", *, method: str = "GET", body: dict | None = None) -> dict:
    headers = {
        "Authorization": f"Bearer {_load_api_key()}",
        "User-Agent": "gigacity-edge/0.1",
    }
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{BASE_URL}{path}", data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:300]
        raise SystemExit(f"RunPod HTTP {error.code}: {detail}") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_list = sub.add_parser("list")
    p_list.add_argument("--filter", default="ac3354", help="Substring filter on name")
    p_status = sub.add_parser("status")
    p_status.add_argument("pod_id")
    p_stop = sub.add_parser("stop")
    p_stop.add_argument("pod_id")
    p_term = sub.add_parser("terminate")
    p_term.add_argument("pod_id")
    args = parser.parse_args(argv)

    if args.command == "list":
        pods = _request().get("pods", [])
        for p in pods:
            name = str(p.get("name", ""))
            if args.filter and args.filter not in name:
                continue
            gpu = (p.get("gpu") or {}).get("id")
            print(
                f"{p.get('id')}  {name}  status={p.get('status')}  "
                f"gpu={gpu}  dc={p.get('dataCenterId')}  cost=${p.get('cost')}/hr"
            )
        return 0
    if args.command == "status":
        p = _request(f"/{args.pod_id}")
        print(
            json.dumps(
                {
                    k: p.get(k)
                    for k in ("id", "name", "status", "dataCenterId", "cost", "gpu")
                },
                indent=2,
            )
        )
        return 0
    if args.command == "stop":
        res = _request(f"/{args.pod_id}/action", method="POST", body={"action": "stop"})
        print("STOP:", args.pod_id, res.get("status", "ok"))
        return 0
    if args.command == "terminate":
        _request(f"/{args.pod_id}", method="DELETE")
        print("TERMINATED:", args.pod_id)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
