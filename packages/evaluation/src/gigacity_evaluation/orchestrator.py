"""Run an experiment end to end: deploy, run, collect, evaluate, report, tear down.

Owned by C/D. Entry point: ``python -m gigacity_evaluation run --config <file>``
(see ``gigacity_evaluation.__main__``). Steps for one run:

1. Validate the configuration and resolve profiles (before anything is created).
2. Make a run ID and ``results/<name>/<run_id>/``; save the resolved config.
3. Deploy or reuse the central node and wait for ``/ready``.
4. Deploy or reuse the edge node; check it can read the dataset.
5. Send the edge job (A/B runner configs, one per arm) and wait for it.
6. Collect edge artifacts, C's records, telemetry, engine metrics, and logs.
7. Join records per window, compute metrics, write summaries and reports.
8. Tear down (``Session.close``), also after any failure.

Collection happens before teardown, and each artifact is saved as soon as it is
fetched, so a later failure keeps what was already collected.
"""

import csv
import io
import json
import secrets
import shutil
import tarfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from gigacity_edge.runpod import load_api_key
from gigacity_evaluation import metrics, mock_data
from gigacity_evaluation.deploy import (
    CentralEndpoint,
    DeploymentError,
    EdgeEndpoint,
    Session,
    central_pod_plan,
    edge_pod_plan,
    get_bytes,
    get_json,
    http_status,
    post_json,
    redacted_plan,
)
from gigacity_evaluation.spec import (
    ExperimentConfigError,
    Resolved,
    git_state,
    to_runner_configs,
)


class RunFailed(RuntimeError):
    """The run finished with an error; artifacts are in ``run_dir``."""

    def __init__(self, message: str, run_dir: Path):
        super().__init__(message)
        self.run_dir = run_dir


def new_run_id(name: str) -> str:
    return f"{name}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"


def redact(text: str, values: list[str | None]) -> str:
    for value in values:
        if value and len(value) >= 6:
            text = text.replace(value, "<redacted>")
    return text


def file_sha256(path: Path | None) -> str | None:
    import hashlib

    if path is None or not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def questions_fingerprint(path: Path) -> str | None:
    """Hash of (case_id, video_id, question), independent of where videos live."""
    import hashlib

    if not path.is_file():
        return None
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        key = sorted(
            (str(r["case_id"]), str(r.get("video_id", "")), str(r["question"]))
            for r in rows
        )
    except (ValueError, KeyError, TypeError):
        return None
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def preflight(resolved: Resolved, git: dict[str, Any]) -> None:
    """Checks that need the environment, run before any resource is created."""
    problems = []
    if resolved.mode == "runpod":
        if not git.get("commit"):
            problems.append("runpod mode needs a git checkout (pods check out HEAD)")
        if git.get("dirty") and not resolved.spec.lifecycle.allow_dirty:
            problems.append(
                "the working tree has uncommitted changes; pods would run the "
                "committed HEAD instead. Commit and push, or set "
                "lifecycle.allow_dirty: true"
            )
        if git.get("on_remote") is False:
            problems.append(
                f"commit {git.get('commit', '')[:10]} is not on any remote branch; "
                "push it so the pods can fetch it"
            )
        try:
            load_api_key()
        except Exception as error:  # noqa: BLE001 - reported as a config problem
            problems.append(str(error))
        edge = resolved.edge_infra
        if (
            edge is not None
            and resolved.spec.workload.dataset == "tad"
            and not edge.storage.network_volume_id()
        ):
            problems.append(
                f"the edge pod needs the dataset on a network volume: set "
                f"{edge.storage.network_volume_id_env} to its RunPod volume ID"
            )
    if problems:
        raise ExperimentConfigError(problems)


def plan(resolved: Resolved, git: dict[str, Any]) -> dict[str, Any]:
    """What a run would do, without creating anything (``--dry-run``)."""
    commit = git.get("commit") or "<no commit>"
    out: dict[str, Any] = {
        "mode": resolved.mode,
        "resolved": resolved.to_dict(),
        "git": git,
        "central_signature": resolved.central_signature(),
    }
    if resolved.mode == "runpod":
        out["central_pod"] = redacted_plan(
            central_pod_plan(
                resolved,
                run_label="dry-run",
                git_commit=commit,
                admin_token="x" * 8,
                infer_token="x" * 8,
            )
        )
        out["edge_pod"] = redacted_plan(
            edge_pod_plan(
                resolved, run_label="dry-run", git_commit=commit, agent_token="x" * 8
            )
        )
    elif resolved.mode == "local_mock":
        out["central"] = "C server thread on 127.0.0.1 with the synthetic backend"
        out["edge"] = "edge agent thread on 127.0.0.1"
    else:
        nodes = resolved.spec.infrastructure
        out["central"] = nodes.central.url or nodes.central.vllm_url
        out["edge"] = nodes.edge.url or "edge agent thread on 127.0.0.1"
    out["runner_configs"] = to_runner_configs(
        resolved,
        run_id=f"{resolved.spec.name}-<timestamp>",
        endpoint_url="<central endpoint>",
        output_dir=Path("<edge job dir>/arms"),
        questions_path=resolved.spec.workload.questions_path
        or Path("<generated synthetic questions>"),
        frame_cache_dir=Path("<frame cache>"),
    )
    return out


def _extract(archive: bytes, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar.getmembers():
            destination = (target / member.name).resolve()
            if not member.isfile() or root not in destination.parents:
                continue  # skip links, devices, and paths outside the target
            destination.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is not None:
                destination.write_bytes(source.read())


def _write_requests_csv(run_dir: Path, arms: list[dict]) -> None:
    rows = []
    for arm in arms:
        if arm.get("csv"):
            for row in metrics.read_csv(run_dir / "edge" / arm["csv"]):
                rows.append({"run_id": arm["run_id"], **row})
    if not rows:
        return
    with (run_dir / "requests.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Orchestrator:
    def __init__(
        self,
        session: Session,
        *,
        log: Callable[[str], None] = print,
        poll_s: float | None = None,
        job_timeout_s: float = 24 * 3600,
    ):
        self.session = session
        self.log = log
        self.poll_s = poll_s
        self.job_timeout_s = job_timeout_s

    def run(self, resolved: Resolved, git: dict[str, Any]) -> Path:
        spec = resolved.spec
        run_id = new_run_id(spec.name)
        run_dir = spec.results.output_dir / spec.name / run_id
        (run_dir / "logs").mkdir(parents=True, exist_ok=True)
        resolved_dict = resolved.to_dict()
        (run_dir / "config.resolved.json").write_text(
            json.dumps(resolved_dict, indent=2) + "\n", encoding="utf-8"
        )
        (run_dir / "config.resolved.yaml").write_text(
            yaml.safe_dump(resolved_dict, sort_keys=False), encoding="utf-8"
        )
        meta: dict[str, Any] = {
            "run_id": run_id,
            "status": "running",
            "error": None,
            "experiment": {"name": spec.name, "description": spec.description},
            "config_path": resolved.config_path,
            "mode": resolved.mode,
            "workload_mode": spec.workload.mode,
            "endpoint_mode": spec.central.endpoint_mode,
            "seed": spec.seed,
            "git": git,
            "started_unix_ms": time.time_ns() // 1_000_000,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "central_signature": resolved.central_signature(),
            "session": self.session.label,
            "resources_file": str(self.session.tracker.path),
        }
        self._save_meta(run_dir, meta)
        self.log(f"run {run_id} -> {run_dir}")
        central: CentralEndpoint | None = None
        edge: EdgeEndpoint | None = None
        secrets_seen: list[str | None] = []
        try:
            questions, labels = self._dataset(resolved, run_dir)
            meta["dataset"] = {
                "name": spec.workload.dataset,
                "split": spec.workload.split,
                "questions_path": str(questions),
                "labels_path": str(labels) if labels else None,
                "questions_sha256": file_sha256(questions),
                "questions_fingerprint": questions_fingerprint(questions),
                "labels_sha256": file_sha256(labels),
                "limit_videos": spec.workload.limit_videos,
            }
            central = self.session.ensure_central(resolved)
            edge = self.session.ensure_edge(resolved)
            secrets_seen = [central.admin_token, central.infer_token, edge.token]
            meta["central"] = {"kind": central.kind, "pod_id": central.pod_id}
            meta["edge"] = {"kind": edge.kind, "pod_id": edge.pod_id}
            meta["edge_environment"] = edge.environment
            self._save_meta(run_dir, meta)
            self._check_edge(edge, questions)
            self._snapshot_central(central, run_dir, "before", secrets_seen)
            self._run_job(resolved, run_id, run_dir, central, edge, questions)
        except Exception as error:  # noqa: BLE001 - recorded in metadata, re-raised
            meta["status"] = "failed"
            meta["error"] = f"{type(error).__name__}: {error}"
            self.log(f"run failed: {meta['error']}")
        finally:
            if central is not None:
                self._collect_central(central, run_id, run_dir, resolved, secrets_seen)
            meta["ended_unix_ms"] = time.time_ns() // 1_000_000
            meta["duration_s"] = round(
                (meta["ended_unix_ms"] - meta["started_unix_ms"]) / 1000, 3
            )
            if meta["status"] == "running":
                meta["status"] = "completed"
            labels = self._labels(resolved, run_dir)
            self._evaluate(resolved, run_dir, meta, labels_path=labels)
            if meta.get("evaluation_error") and meta["status"] == "completed":
                meta["status"] = "failed"
                meta["error"] = f"evaluation: {meta['evaluation_error']}"
            self._save_meta(run_dir, meta)
        if meta["status"] != "completed":
            raise RunFailed(meta["error"] or "run failed", run_dir)
        self.log(f"run {run_id} completed: {run_dir / 'summary.md'}")
        return run_dir

    # Steps -------------------------------------------------------------------
    @staticmethod
    def _save_meta(run_dir: Path, meta: dict) -> None:
        (run_dir / "metadata.json").write_text(
            json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8"
        )

    def _labels(self, resolved: Resolved, run_dir: Path) -> Path | None:
        if resolved.spec.workload.dataset == "synthetic":
            path = run_dir / "dataset" / "labels.json"
            return path if path.is_file() else None
        return resolved.spec.workload.labels_path

    def _dataset(self, resolved: Resolved, run_dir: Path) -> tuple[Path, Path | None]:
        workload = resolved.spec.workload
        if workload.dataset == "synthetic":
            synthetic = workload.synthetic
            return mock_data.generate(
                run_dir / "dataset",
                num_videos=synthetic.num_videos,
                seconds=synthetic.seconds,
                fps=synthetic.fps,
                seed=resolved.spec.seed,
            )
        assert workload.questions_path is not None
        return workload.questions_path, workload.labels_path

    def _check_edge(self, edge: EdgeEndpoint, questions: Path) -> None:
        info = get_json(
            f"{edge.url}/ready?questions={questions}", token=edge.token, timeout=60
        )
        if not info.get("questions_found"):
            raise DeploymentError(f"edge cannot read the questions file {questions}")
        if info.get("videos_missing"):
            raise DeploymentError(
                f"edge is missing {info['videos_missing']} of {info.get('videos')} "
                f"videos, for example {info.get('missing_examples')}"
            )
        self.log(
            f"edge ready: {info.get('questions')} questions over "
            f"{info.get('videos')} videos"
        )

    def _snapshot_central(
        self, central: CentralEndpoint, run_dir: Path, when: str, hide: list
    ) -> None:
        if central.api_url is None:
            return
        url = f"{central.api_url}/v1/engine-metrics"
        if http_status(url, token=central.admin_token) == 200:
            text = get_bytes(url, token=central.admin_token).decode(errors="replace")
            (run_dir / "logs" / f"engine-metrics-{when}.prom").write_text(
                redact(text, hide), encoding="utf-8"
            )

    def _run_job(
        self,
        resolved: Resolved,
        run_id: str,
        run_dir: Path,
        central: CentralEndpoint,
        edge: EdgeEndpoint,
        questions: Path,
    ) -> None:
        spec = resolved.spec
        url = (
            central.api_url
            if spec.central.endpoint_mode == "central_api"
            else central.vllm_url
        )
        if not url:
            raise DeploymentError(
                f"no endpoint URL for {spec.central.endpoint_mode} on this deployment"
            )
        if edge.kind == "runpod" and resolved.edge_infra is not None:
            cache = Path(resolved.edge_infra.storage.state_dir) / "frame_cache"
        else:
            cache = spec.results.output_dir / ".frame_cache"
        configs = to_runner_configs(
            resolved,
            run_id=run_id,
            endpoint_url=url,
            output_dir=Path("arms"),
            questions_path=questions,
            frame_cache_dir=cache.resolve() if edge.kind != "runpod" else cache,
        )
        post_json(
            f"{edge.url}/v1/jobs",
            {
                "run_id": run_id,
                "configs": configs,
                # Sent over the agent's authenticated API; never saved to disk.
                "central_token": central.infer_token,
                "collect_resource_metrics": spec.results.collect_resource_metrics,
                "sample_interval_s": spec.results.resource_sample_interval_s,
            },
            token=edge.token,
        )
        poll = self.poll_s or (0.5 if edge.kind in ("local", "local_mock") else 15)
        deadline = time.monotonic() + self.job_timeout_s
        reported = 0
        status: dict = {}
        while time.monotonic() < deadline:
            status = get_json(f"{edge.url}/v1/jobs/{run_id}", token=edge.token)
            done = [a for a in status.get("arms", []) if a.get("status") != "running"]
            for arm in done[reported:]:
                self.log(f"arm {arm['arm']}: {arm['status']} ({arm.get('wall_s')} s)")
            reported = len(done)
            if status.get("status") in ("completed", "failed"):
                break
            time.sleep(poll)
        else:
            raise DeploymentError("edge job did not finish before job_timeout_s")
        archive = get_bytes(f"{edge.url}/v1/jobs/{run_id}/artifacts", token=edge.token)
        _extract(archive, run_dir / "edge")
        if status.get("status") != "completed":
            raise RuntimeError(f"edge job failed: {status.get('error')}")

    def _collect_central(
        self,
        central: CentralEndpoint,
        run_id: str,
        run_dir: Path,
        resolved: Resolved,
        hide: list,
    ) -> None:
        """Best effort: save whatever the central node can still give us."""
        if central.api_url is None:
            return
        token = central.admin_token
        base = central.api_url
        fetches = {
            f"/v1/records?run_id_prefix={run_id}": "inference_results.jsonl",
            "/v1/telemetry": "central_metrics.csv",
        }
        for path, name in fetches.items():
            try:
                if http_status(f"{base}{path}", token=token) == 200:
                    (run_dir / name).write_bytes(
                        get_bytes(f"{base}{path}", token=token)
                    )
            except OSError as error:
                self.log(f"could not collect {name}: {error}")
        try:
            info = get_json(f"{base}/v1/server-info", token=token)
            text = redact(json.dumps(info, indent=2), hide)
            (run_dir / "central_server_info.json").write_text(text + "\n")
        except (OSError, ValueError) as error:
            self.log(f"could not collect central server info: {error}")
        self._snapshot_central(central, run_dir, "after", hide)
        if central.kind == "runpod":
            for name in ("vllm", "launcher"):
                try:
                    text = get_bytes(f"{base}/v1/logs/{name}", token=token).decode(
                        errors="replace"
                    )
                    (run_dir / "logs" / f"central-{name}.log").write_text(
                        redact(text, hide), encoding="utf-8"
                    )
                except OSError as error:
                    self.log(f"could not collect central {name} log: {error}")

    def _evaluate(
        self, resolved: Resolved, run_dir: Path, meta: dict, *, labels_path: Path | None
    ) -> None:
        spec = resolved.spec
        if not (run_dir / "edge" / "job.json").is_file():
            self.log("no edge results to evaluate")
            return
        try:
            summary = metrics.summarize_run(
                run_dir,
                labels_path=labels_path,
                deadline_ms=spec.evaluation.deadline_ms,
                endpoint_mode=spec.central.endpoint_mode,
            )
            job = json.loads((run_dir / "edge" / "job.json").read_text())
            _write_requests_csv(run_dir, job.get("arms", []))
            env_path = run_dir / "edge" / "edge_environment.json"
            if env_path.is_file():
                meta["edge_environment_info"] = json.loads(env_path.read_text())
            server = run_dir / "central_server_info.json"
            if server.is_file():
                info = json.loads(server.read_text())
                meta["central_server_info"] = info
                meta["model_id"] = info.get("model_id")
            records = metrics.read_jsonl(run_dir / "inference_results.jsonl")
            synthetic = {r["result"].get("is_synthetic") for r in records}
            meta["is_synthetic"] = (
                synthetic.pop() if len(synthetic) == 1 else bool(synthetic) or None
            )
            summary["run_id"] = meta["run_id"]
            summary["experiment"] = spec.name
            summary["parameters"] = parameters(resolved)
            summary["compatibility"] = {
                "dataset": meta.get("dataset", {}).get("questions_fingerprint"),
                "labels": meta.get("dataset", {}).get("labels_sha256"),
                "workload_mode": spec.workload.mode,
                "is_synthetic": meta.get("is_synthetic"),
            }
            (run_dir / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            (run_dir / "summary.md").write_text(
                metrics.render_summary_md(summary, meta), encoding="utf-8"
            )
            if spec.evaluation.auto_report and labels_path is not None:
                self._ab_report(run_dir, job.get("arms", []), labels_path, spec.name)
        except Exception as error:  # noqa: BLE001 - evaluation must not hide the run
            meta["evaluation_error"] = f"{type(error).__name__}: {error}"
            self.log(f"evaluation failed: {meta['evaluation_error']}")

    def _ab_report(self, run_dir: Path, arms: list, labels: Path, title: str) -> None:
        """A/B's reporter (bootstrap AUC CIs, charts) on the same CSVs."""
        from gigacity_edge.analysis.report import generate_report

        csvs = [run_dir / "edge" / a["csv"] for a in arms if a.get("csv")]
        try:
            import matplotlib  # noqa: F401

            plots = True
        except ImportError:
            plots = False
        try:
            generate_report(
                labels_path=labels,
                csv_paths=csvs,
                out_dir=run_dir / "report",
                title=title,
                plots=plots,
                bootstrap_draws=500,
            )
        except (ValueError, TypeError) as error:
            self.log(f"A/B report skipped: {error}")


def parameters(resolved: Resolved) -> dict[str, Any]:
    """The settings that comparisons group and label runs by."""
    spec = resolved.spec
    overrides = resolved.serving or {}
    arms = resolved.arms
    return {
        "mode": resolved.mode,
        "backend": spec.central.backend,
        "endpoint_mode": spec.central.endpoint_mode,
        "model_profile": spec.central.model_profile,
        "model_id": resolved.model_profile.model_id if resolved.model_profile else None,
        "gpu_types": resolved.gpu_types,
        "max_num_batched_tokens": overrides.get("max_num_batched_tokens"),
        "max_num_seqs": overrides.get("max_num_seqs"),
        "gpu_memory_utilization": overrides.get("gpu_memory_utilization"),
        "kv_cache_dtype": overrides.get("kv_cache_dtype"),
        "prefix_caching": overrides.get("prefix_caching"),
        "max_images": resolved.max_images,
        "selectors": sorted({a.selector for a in arms}),
        "frame_budgets": sorted({a.budget for a in arms if a.budget}),
        "max_image_side": spec.edge.max_image_side,
        "jpeg_quality": spec.edge.jpeg_quality,
        "concurrency": spec.workload.concurrency,
        "workload_mode": spec.workload.mode,
        "dataset": spec.workload.dataset,
        "split": spec.workload.split,
        "limit_videos": spec.workload.limit_videos,
        "deadline_ms": spec.evaluation.deadline_ms,
        "request_timeout_s": spec.central.request_timeout_s,
    }


def run_experiments(
    items: list[Resolved],
    *,
    state_dir: Path,
    log: Callable[[str], None] = print,
    session_factory: Callable[..., Session] = Session,
    poll_s: float | None = None,
) -> tuple[list[Path], list[tuple[str, str]]]:
    """Run resolved experiments in one session (deployments reused when possible).

    Returns run directories and (name, error) failures. Teardown always runs.
    """
    git = git_state()
    for item in items:
        preflight(item, git)
    order = sorted(
        range(len(items)),
        key=lambda i: (items[i].central_signature(), items[i].edge_signature(), i),
    )
    run_dirs: list[Path] = []
    failures: list[tuple[str, str]] = []
    session = session_factory(
        state_dir=state_dir, git_commit=git.get("commit"), log=log
    )
    session.keep_pods = not all(i.spec.lifecycle.auto_teardown for i in items)
    try:
        orchestrator = Orchestrator(session, log=log, poll_s=poll_s)
        for index in order:
            item = items[index]
            try:
                run_dirs.append(orchestrator.run(item, git))
            except RunFailed as error:
                run_dirs.append(error.run_dir)
                failures.append((item.spec.name, str(error)))
    finally:
        try:
            session.close()
        finally:
            if session.tracker.path.is_file():
                for run_dir in run_dirs:
                    shutil.copy(session.tracker.path, run_dir / "resources.json")
    return run_dirs, failures
