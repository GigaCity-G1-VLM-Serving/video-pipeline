"""Start the inference engine and C's API together on one central node.

Owned by C. This is the start command of the central RunPod pod (see
``configs/infrastructure/central.yaml``); it also runs on any Linux machine with a
GPU. The orchestrator (``gigacity_evaluation``) resolves the model profile and the
experiment's serving overrides into a ``LaunchSpec`` and passes it as base64 JSON in
``GIGACITY_CENTRAL_LAUNCH`` (or as a file with ``--spec``), so this module needs no
profile files and no ``gigacity_edge``.

Order of operations:

1. Record the environment (GPU, driver, package versions, the exact vLLM command).
2. Check the visible GPU against the model profile's GPU list. FP8 models need Ada
   or Hopper GPUs, so a mismatch stops the launch before vLLM starts.
3. Start C on ``central_port`` at once. ``/health`` answers from now on and
   ``/v1/server-info`` reports the launch phase, so a failed start is visible.
   ``/ready`` stays 503 until step 5.
4. Start vLLM on 127.0.0.1 (internal to the node), logging to ``logs/vllm.log``.
5. Wait for vLLM's ``/health``; then ``/ready`` returns 200.
6. Sample GPU and engine gauges to ``telemetry.csv`` until shutdown.

On SIGTERM or SIGINT both processes stop. If vLLM exits or never becomes healthy,
the phase becomes ``failed``, C keeps answering admin calls for
``failure_grace_s`` so the orchestrator can read the reason and logs, then the
launcher exits with status 1.
"""

import argparse
import base64
import csv
import importlib.metadata
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Literal
from urllib.request import urlopen

from pydantic import BaseModel, ConfigDict, Field

from gigacity_central.backends import vllm_backend
from gigacity_central.server import build_server, http_get_ok

LAUNCH_ENV = "GIGACITY_CENTRAL_LAUNCH"
TELEMETRY_FIELDS = (
    "unix_ms",
    "gpu_util_pct",
    "gpu_mem_used_mb",
    "gpu_mem_total_mb",
    "kv_cache_usage_pct",
    "requests_running",
    "requests_waiting",
)
VERSION_PACKAGES = (
    "vllm",
    "torch",
    "transformers",
    "gigacity-central",
    "gigacity-contracts",
)
# Gauge names differ between vLLM releases; the first one present is used.
KV_CACHE_GAUGES = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
_METRIC_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)")


class LaunchSpec(BaseModel):
    """Everything the central node needs; resolved by the orchestrator."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["vllm"] = "vllm"
    vllm_argv: list[str] = Field(min_length=1)
    vllm_env: dict[str, str] = Field(default_factory=dict)
    vllm_port: int = Field(default=8000, gt=0, lt=65536)
    served_name: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    hf_revision: str | None = None
    allowed_gpus: list[str] = Field(default_factory=list)
    require_gpu_match: bool = True
    central_host: str = "0.0.0.0"
    central_port: int = Field(default=8200, gt=0, lt=65536)
    backend_timeout_s: float = Field(default=120.0, gt=0)
    state_dir: Path = Path("/workspace/gigacity")
    startup_timeout_s: float = Field(default=1500.0, gt=0)
    telemetry_interval_s: float = Field(default=2.0, gt=0)
    failure_grace_s: float = Field(default=600.0, ge=0)
    metadata: dict = Field(default_factory=dict)

    def vllm_url(self) -> str:
        return f"http://127.0.0.1:{self.vllm_port}"


def encode_spec(spec: LaunchSpec) -> str:
    return base64.b64encode(spec.model_dump_json().encode()).decode()


def decode_spec(value: str) -> LaunchSpec:
    return LaunchSpec.model_validate_json(base64.b64decode(value))


def package_versions(names=VERSION_PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def query_gpus(run=subprocess.run) -> list[dict]:
    """GPUs from nvidia-smi; an empty list when nvidia-smi is missing or fails."""
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            gpus.append(
                {"name": parts[0], "driver": parts[1], "memory_total_mb": parts[2]}
            )
    return gpus


def gpu_mismatch(gpus: list[dict], allowed: list[str]) -> str | None:
    """Why the visible GPUs do not suit the model profile, or None if they do."""
    if not allowed:
        return None
    if not gpus:
        return "no GPU is visible (nvidia-smi found none)"
    wanted = [a.lower() for a in allowed]
    for gpu in gpus:
        name = gpu["name"].lower()
        if not any(name == w or w in name or name in w for w in wanted):
            return (
                f"GPU {gpu['name']!r} is not in the model profile's gpu_types "
                f"({', '.join(allowed)})"
            )
    return None


def parse_engine_gauges(text: str) -> dict[str, float | None]:
    """KV cache use and queue depth from Prometheus text, summed over labels."""
    totals: dict[str, float] = {}
    for line in text.splitlines():
        match = _METRIC_LINE.match(line)
        if not match or line.startswith("#"):
            continue
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        totals[match.group(1)] = totals.get(match.group(1), 0.0) + value
    kv = next((totals[g] for g in KV_CACHE_GAUGES if g in totals), None)
    return {
        "kv_cache_usage_pct": None if kv is None else round(kv * 100, 2),
        "requests_running": totals.get("vllm:num_requests_running"),
        "requests_waiting": totals.get("vllm:num_requests_waiting"),
    }


def sample_gpu_utilization(run=subprocess.run) -> dict[str, float | None]:
    empty = {"gpu_util_pct": None, "gpu_mem_used_mb": None, "gpu_mem_total_mb": None}
    if shutil.which("nvidia-smi") is None:
        return empty
    try:
        out = run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return empty
    rows = [[float(v) for v in line.split(",")] for line in out.strip().splitlines()]
    if not rows:
        return empty
    return {
        "gpu_util_pct": round(sum(r[0] for r in rows) / len(rows), 1),
        "gpu_mem_used_mb": sum(r[1] for r in rows),
        "gpu_mem_total_mb": sum(r[2] for r in rows),
    }


class Launcher:
    """Runs C and the engine for one LaunchSpec. ``run()`` returns an exit code."""

    def __init__(self, spec: LaunchSpec, *, poll_s: float = 2.0):
        self.spec = spec
        self.poll_s = poll_s
        self.state = spec.state_dir
        self.logs = self.state / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.vllm_log = self.logs / "vllm.log"
        self.launcher_log = self.logs / "launcher.log"
        self.telemetry = self.state / "telemetry.csv"
        self.results = self.state / "results.jsonl"
        self.stop = threading.Event()
        self.engine_ready = threading.Event()
        self.phase = "starting"
        self.error: str | None = None
        self.process: subprocess.Popen | None = None
        self.server = None
        self.started_unix_ms = time.time_ns() // 1_000_000
        self.ready_unix_ms: int | None = None
        self.gpus = query_gpus()
        self.versions = package_versions()

    def log(self, message: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {message}"
        print(line, flush=True)
        with self.launcher_log.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def info(self) -> dict:
        info = {
            "phase": self.phase,
            "error": self.error,
            "backend": self.spec.backend,
            "model_id": self.spec.model_id,
            "hf_revision": self.spec.hf_revision,
            "served_name": self.spec.served_name,
            "engine_argv": self.spec.vllm_argv,
            "engine_env_keys": sorted(self.spec.vllm_env),
            "gpus": self.gpus,
            "versions": self.versions,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "started_unix_ms": self.started_unix_ms,
            "ready_unix_ms": self.ready_unix_ms,
            "metadata": self.spec.metadata,
        }
        if self.phase == "failed":
            info["engine_log_tail"] = self.tail(self.vllm_log)
        return info

    @staticmethod
    def tail(path: Path, lines: int = 60) -> list[str]:
        if not path.is_file():
            return []
        with path.open(encoding="utf-8", errors="replace") as handle:
            return list(deque(handle, maxlen=lines))

    def ready(self) -> bool:
        return (
            self.engine_ready.is_set()
            and not self.stop.is_set()
            and http_get_ok(self.spec.vllm_url() + "/health", timeout=3)
        )

    def fail(self, reason: str) -> None:
        self.phase = "failed"
        self.error = reason
        self.log(f"launch failed: {reason}")

    def start_server(self) -> None:
        backend = vllm_backend(
            self.spec.vllm_url(),
            self.spec.served_name,
            api_key=os.environ.get("VLLM_API_KEY"),
            timeout=self.spec.backend_timeout_s,
        )
        self.server = build_server(
            backend,
            model_id=self.spec.model_id,
            is_synthetic=False,
            host=self.spec.central_host,
            port=self.spec.central_port,
            results_log=self.results,
            server_info=self.info,
            telemetry_path=self.telemetry,
            engine_metrics_url=self.spec.vllm_url() + "/metrics",
            ready_check=self.ready,
            admin_token=os.environ.get("CENTRAL_ADMIN_TOKEN") or None,
            log_files={"vllm": self.vllm_log, "launcher": self.launcher_log},
            infer_token=os.environ.get("CENTRAL_INFER_TOKEN") or None,
        )
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.log(f"C API on {self.spec.central_host}:{self.server.server_port}")

    def start_engine(self) -> None:
        env = {**os.environ, **self.spec.vllm_env}
        self.log("starting engine: " + " ".join(self.spec.vllm_argv))
        handle = self.vllm_log.open("ab")
        self.process = subprocess.Popen(
            self.spec.vllm_argv,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        handle.close()

    def wait_engine(self) -> bool:
        deadline = time.monotonic() + self.spec.startup_timeout_s
        while not self.stop.is_set() and time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                self.fail(f"engine exited with status {self.process.returncode}")
                return False
            if http_get_ok(self.spec.vllm_url() + "/health", timeout=3):
                return True
            self.stop.wait(self.poll_s)
        if not self.stop.is_set():
            self.fail(f"engine not healthy after {self.spec.startup_timeout_s:g} s")
        return False

    def sample_telemetry(self) -> None:
        new = not self.telemetry.is_file()
        with self.telemetry.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=TELEMETRY_FIELDS)
            if new:
                writer.writeheader()
            while not self.stop.is_set():
                row: dict = {"unix_ms": time.time_ns() // 1_000_000}
                row.update(sample_gpu_utilization())
                try:
                    with urlopen(self.spec.vllm_url() + "/metrics", timeout=3) as r:
                        row.update(parse_engine_gauges(r.read().decode()))
                except (OSError, ValueError):
                    row.update(parse_engine_gauges(""))
                writer.writerow(row)
                handle.flush()
                self.stop.wait(self.spec.telemetry_interval_s)

    def stop_engine(self) -> None:
        process = self.process
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=30)
        except (ProcessLookupError, PermissionError):
            return
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)

    def run(self) -> int:
        self.log(f"launch for {self.spec.model_id}")
        self.start_server()
        exit_code = 0
        try:
            if self.spec.require_gpu_match and (
                reason := gpu_mismatch(self.gpus, self.spec.allowed_gpus)
            ):
                self.fail(reason)
            else:
                self.phase = "starting_engine"
                self.start_engine()
                if self.wait_engine():
                    self.engine_ready.set()
                    self.ready_unix_ms = time.time_ns() // 1_000_000
                    self.phase = "ready"
                    self.log("engine healthy; central API ready")
                    threading.Thread(target=self.sample_telemetry, daemon=True).start()
                    while not self.stop.wait(self.poll_s):
                        if self.process.poll() is not None:
                            self.fail(
                                f"engine exited with status {self.process.returncode}"
                            )
                            break
            if self.phase == "failed":
                exit_code = 1
                self.stop_engine()
                self.stop.wait(self.spec.failure_grace_s)
        finally:
            self.stop.set()
            if self.phase != "failed":
                self.phase = "stopped"
            self.stop_engine()
            if self.server is not None:
                self.server.shutdown()
                self.server.server_close()
            self.log(f"launcher exiting with status {exit_code}")
        return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", type=Path, help="LaunchSpec JSON file")
    parser.add_argument(
        "--print-spec", action="store_true", help="Print the spec and exit"
    )
    args = parser.parse_args(argv)
    if args.spec is not None:
        spec = LaunchSpec.model_validate_json(args.spec.read_text(encoding="utf-8"))
    elif os.environ.get(LAUNCH_ENV):
        spec = decode_spec(os.environ[LAUNCH_ENV])
    else:
        parser.error(f"give --spec or set {LAUNCH_ENV}")
    if args.print_spec:
        print(spec.model_dump_json(indent=2))
        return 0
    launcher = Launcher(spec)

    def stop(_signum, _frame) -> None:
        launcher.stop.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    return launcher.run()


if __name__ == "__main__":
    sys.exit(main())
