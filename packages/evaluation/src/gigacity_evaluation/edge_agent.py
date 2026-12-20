"""Edge agent: runs edge jobs that the orchestrator sends, on any edge node.

Owned by C/D. It runs on the edge RunPod pod (``configs/infrastructure/edge.yaml``)
and, in local modes, on this machine, so both paths share one implementation. The
workload itself is A/B's runner, ``gigacity_edge.experiment.run_experiment``, run
once per arm; this agent adds job control, timing, resource sampling, and artifact
download. Labels never reach the agent: jobs contain questions only.

HTTP API (bearer ``EDGE_AGENT_TOKEN`` required on everything except /health when
the variable is set):

- ``GET /health``                 the agent is up
- ``GET /ready?questions=<path>`` the dataset is readable; returns environment info
- ``POST /v1/jobs``               start a job: {"run_id", "configs", ...}
- ``GET /v1/jobs/<run_id>``       status: queued, running, completed, failed
- ``GET /v1/jobs/<run_id>/artifacts``  tar.gz of the job directory
"""

import argparse
import hmac
import importlib.metadata
import io
import json
import os
import platform
import re
import shutil
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Self
from urllib.parse import parse_qs, urlsplit

from gigacity_edge.experiment import ExperimentConfig, run_experiment

TOKEN_ENV = "EDGE_AGENT_TOKEN"
RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
EDGE_METRIC_FIELDS = ("unix_ms", "cpu_pct", "mem_used_mb", "mem_total_mb")


def environment_info(kind: str) -> dict:
    """Where the edge runs. ``kind`` says emulated (cloud CPU) or local machine."""
    versions = {}
    for name in ("gigacity-edge", "gigacity-evaluation", "opencv-python-headless"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "edge_environment": kind,
        "physical_edge_hardware": kind == "physical-edge",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "mem_total_mb": _meminfo().get("MemTotal"),
        "ffprobe": shutil.which("ffprobe") is not None,
        "versions": versions,
    }


def _meminfo() -> dict[str, int]:
    """/proc/meminfo in MB; empty where /proc is unavailable (not Linux)."""
    path = Path("/proc/meminfo")
    if not path.is_file():
        return {}
    values = {}
    for line in path.read_text().splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            values[key] = int(parts[0]) // 1024
    return values


def _cpu_times() -> tuple[int, int] | None:
    path = Path("/proc/stat")
    if not path.is_file():
        return None
    fields = [int(v) for v in path.read_text().splitlines()[0].split()[1:]]
    idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
    return sum(fields), idle


class ResourceSampler:
    """Whole-machine CPU and RAM use every ``interval_s`` (Linux /proc only)."""

    def __init__(self, path: Path, interval_s: float):
        self.path = path
        self.interval_s = interval_s
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.available = _cpu_times() is not None

    def __enter__(self) -> Self:
        if self.available:
            self.thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=5)

    def _run(self) -> None:
        previous = _cpu_times()
        with self.path.open("w", encoding="utf-8") as handle:
            handle.write(",".join(EDGE_METRIC_FIELDS) + "\n")
            while not self.stop.wait(self.interval_s):
                current = _cpu_times()
                if current is None or previous is None:
                    return
                total = current[0] - previous[0]
                busy = total - (current[1] - previous[1])
                previous = current
                mem = _meminfo()
                used = mem.get("MemTotal", 0) - mem.get("MemAvailable", 0)
                cpu = round(100 * busy / total, 1) if total > 0 else ""
                handle.write(
                    f"{time.time_ns() // 1_000_000},{cpu},{used},"
                    f"{mem.get('MemTotal', '')}\n"
                )
                handle.flush()


class Job:
    def __init__(self, run_id: str, directory: Path, payload: dict):
        self.run_id = run_id
        self.directory = directory
        self.payload = payload
        self.status = "queued"
        self.error: str | None = None
        self.arms: list[dict] = []
        self.lock = threading.Lock()

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "run_id": self.run_id,
                "status": self.status,
                "error": self.error,
                "arms": list(self.arms),
            }


def run_job(job: Job, *, kind: str) -> None:
    """Run every arm config of a job in order, recording edge-clock timing."""
    payload = job.payload
    job.directory.mkdir(parents=True, exist_ok=True)
    with job.lock:
        job.status = "running"
    (job.directory / "edge_environment.json").write_text(
        json.dumps(environment_info(kind), indent=2) + "\n", encoding="utf-8"
    )
    sampler = None
    if payload.get("collect_resource_metrics", True):
        sampler = ResourceSampler(
            job.directory / "edge_metrics.csv",
            float(payload.get("sample_interval_s", 1.0)),
        )
    try:
        if sampler is not None:
            sampler.__enter__()
        for raw in payload["configs"]:
            config = ExperimentConfig.model_validate(raw)
            config = config.model_copy(update={"output_dir": job.directory / "arms"})
            arm = config.arms[0].name
            started_unix = time.time_ns() // 1_000_000
            started = time.monotonic()
            entry = {"arm": arm, "run_id": config.run_name, "status": "running"}
            with job.lock:
                job.arms.append(entry)
            try:
                csv_path = run_experiment(
                    config,
                    overwrite=True,
                    central_token=payload.get("central_token") or None,
                )
            except Exception as error:
                entry.update(status="failed", error=f"{type(error).__name__}: {error}")
                raise
            entry.update(
                status="completed",
                csv=str(csv_path.relative_to(job.directory)) if csv_path else None,
                started_unix_ms=started_unix,
                ended_unix_ms=time.time_ns() // 1_000_000,
                wall_s=round(time.monotonic() - started, 3),
            )
        with job.lock:
            job.status = "completed"
    except Exception as error:  # noqa: BLE001 - the job reports any failure
        with job.lock:
            job.status = "failed"
            job.error = f"{type(error).__name__}: {error}"
    finally:
        if sampler is not None:
            sampler.__exit__(None, None, None)
        (job.directory / "job.json").write_text(
            json.dumps(job.snapshot(), indent=2) + "\n", encoding="utf-8"
        )


def tar_directory(
    directory: Path, exclude: tuple[str, ...] = ("frame_cache",)
) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path in sorted(directory.rglob("*")):
            relative = path.relative_to(directory)
            if path.is_file() and relative.parts[0] not in exclude:
                archive.add(path, arcname=str(relative))
    return buffer.getvalue()


def build_agent(
    work_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8300,
    token: str | None = None,
    kind: str = "emulated-cloud-cpu",
) -> ThreadingHTTPServer:
    """The agent HTTP server. Jobs run in background threads, one at a time."""
    work_dir.mkdir(parents=True, exist_ok=True)
    jobs: dict[str, Job] = {}
    busy = threading.Lock()

    def start(job: Job) -> None:
        def target() -> None:
            with busy:
                run_job(job, kind=kind)

        threading.Thread(target=target, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def send_json(self, status: int, data: dict) -> None:
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def authorized(self) -> bool:
            if not token:
                return True
            supplied = self.headers.get("Authorization", "")
            return hmac.compare_digest(supplied, f"Bearer {token}")

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            if url.path == "/health":
                self.send_json(200, {"ok": True})
                return
            if not self.authorized():
                self.send_json(401, {"error": "unauthorized"})
                return
            if url.path == "/ready":
                questions = parse_qs(url.query).get("questions", [None])[0]
                info = environment_info(kind)
                if questions is not None:
                    path = Path(questions)
                    info["questions_found"] = path.is_file()
                    if path.is_file():
                        try:
                            rows = json.loads(path.read_text(encoding="utf-8"))
                            videos = {r["video"] for r in rows}
                            missing = sorted(v for v in videos if not Path(v).is_file())
                            info.update(
                                questions=len(rows),
                                videos=len(videos),
                                videos_missing=len(missing),
                                missing_examples=missing[:3],
                            )
                        except (ValueError, KeyError, TypeError) as error:
                            info["questions_error"] = str(error)
                self.send_json(200, info)
                return
            parts = url.path.strip("/").split("/")
            if len(parts) >= 3 and parts[:2] == ["v1", "jobs"]:
                job = jobs.get(parts[2])
                if job is None:
                    self.send_json(404, {"error": "no such job"})
                elif len(parts) == 3:
                    self.send_json(200, job.snapshot())
                elif parts[3:] == ["artifacts"] and job.directory.is_dir():
                    body = tar_directory(job.directory)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/gzip")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_json(404, {"error": "not found"})
                return
            self.send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self.authorized():
                self.send_json(401, {"error": "unauthorized"})
                return
            if self.path != "/v1/jobs":
                self.send_json(404, {"error": "not found"})
                return
            try:
                payload = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                run_id = str(payload["run_id"])
                if not RUN_ID.match(run_id) or not payload.get("configs"):
                    raise ValueError("run_id and configs are required")
                for raw in payload["configs"]:
                    ExperimentConfig.model_validate(raw)
            except (KeyError, TypeError, ValueError) as error:
                self.send_json(400, {"error": f"invalid job: {error}"})
                return
            if run_id in jobs:
                self.send_json(409, {"error": "job exists"})
                return
            job = Job(run_id, work_dir / "jobs" / run_id, payload)
            jobs[run_id] = job
            start(job)
            self.send_json(202, job.snapshot())

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8300)
    parser.add_argument("--work-dir", type=Path, default=Path("edge-agent"))
    parser.add_argument(
        "--environment",
        default="emulated-cloud-cpu",
        help="Label for run metadata: emulated-cloud-cpu, local-workstation, or "
        "physical-edge (only on real edge hardware)",
    )
    args = parser.parse_args(argv)
    server = build_agent(
        args.work_dir,
        host=args.host,
        port=args.port,
        token=os.environ.get(TOKEN_ENV) or None,
        kind=args.environment,
    )
    print(f"edge agent on {args.host}:{server.server_port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
