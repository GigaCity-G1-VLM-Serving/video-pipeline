"""Experiment CLI: ``python -m gigacity_evaluation <command>``.

Commands:

  run --config FILE [--dry-run]       one experiment, end to end
  sweep --config FILE [--dry-run]     every combination in a sweep file, then compare
  compare PATH... [--out DIR]         comparison report from saved runs
  cleanup RESOURCES_JSON              delete pods left by a run or sweep

Exit status: 0 success, 1 a run failed, 2 invalid configuration, 3 teardown
incomplete (check the resources file and the RunPod console).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

from gigacity_edge.runpod import RunPodClient
from gigacity_evaluation.compare import find_runs, write_comparison
from gigacity_evaluation.deploy import DeploymentError, ResourceTracker, delete_pods
from gigacity_evaluation.orchestrator import plan, run_experiments
from gigacity_evaluation.spec import (
    ExperimentConfigError,
    expand_sweep,
    git_state,
    load_spec,
    resolve_spec,
)


def _print_plan(items) -> None:
    git = git_state()
    plans = [plan(item, git) for item in items]
    print(yaml.safe_dump(plans if len(plans) > 1 else plans[0], sort_keys=False))


def _run(items, state_dir: Path) -> int:
    try:
        run_dirs, failures = run_experiments(items, state_dir=state_dir)
    except DeploymentError as error:
        print(f"error: {error}", file=sys.stderr)
        return 3
    for run_dir in run_dirs:
        print(f"results: {run_dir}")
    for name, error in failures:
        print(f"failed: {name}: {error}", file=sys.stderr)
    return 1 if failures else 0


def cmd_run(args) -> int:
    resolved = load_spec(args.config)
    if args.dry_run:
        _print_plan([resolved])
        return 0
    state = resolved.spec.results.output_dir / resolved.spec.name / ".sessions"
    return _run([resolved], state / time.strftime("%Y%m%d-%H%M%S"))


def cmd_sweep(args) -> int:
    sweep, variants = expand_sweep(args.config)
    items = []
    problems = []
    for raw, params in variants:
        try:
            items.append(resolve_spec(raw, config_path=str(args.config)))
        except ExperimentConfigError as error:
            problems += [f"{raw.get('name')} ({params}): {p}" for p in error.problems]
    if problems:
        raise ExperimentConfigError(problems)
    print(f"sweep {sweep.name}: {len(items)} runs")
    if args.dry_run:
        _print_plan(items)
        return 0
    output = items[0].spec.results.output_dir
    sweep_dir = output / sweep.name / f"sweep-{time.strftime('%Y%m%d-%H%M%S')}"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    (sweep_dir / "sweep.json").write_text(
        json.dumps(
            {
                "sweep": sweep.model_dump(mode="json"),
                "variants": [{"name": r["name"], "parameters": p} for r, p in variants],
            },
            indent=2,
        )
        + "\n"
    )
    try:
        run_dirs, failures = run_experiments(items, state_dir=sweep_dir)
    except DeploymentError as error:
        print(f"error: {error}", file=sys.stderr)
        return 3
    (sweep_dir / "runs.json").write_text(
        json.dumps({"runs": [str(d) for d in run_dirs], "failures": failures}, indent=2)
    )
    report = write_comparison(find_runs(run_dirs), sweep_dir)
    print(f"comparison: {report}")
    for name, error in failures:
        print(f"failed: {name}: {error}", file=sys.stderr)
    return 1 if failures else 0


def cmd_compare(args) -> int:
    runs = find_runs(args.paths)
    if not runs:
        print("no runs with summary.json found", file=sys.stderr)
        return 1
    out = args.out or Path("results") / "comparisons" / time.strftime("%Y%m%d-%H%M%S")
    print(f"comparison: {write_comparison(runs, out)}")
    return 0


def cmd_cleanup(args) -> int:
    tracker = ResourceTracker(args.resources)
    tracker.resources = json.loads(args.resources.read_text())
    live = tracker.live()
    if not live:
        print("nothing to delete")
        return 0
    errors = delete_pods(RunPodClient(), tracker, live)
    return 3 if errors else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m gigacity_evaluation", description=__doc__.splitlines()[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "sweep"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument(
            "--dry-run",
            action="store_true",
            help="Print the resolved configuration, intended infrastructure, and "
            "launch commands without creating anything",
        )
    p = sub.add_parser("compare")
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--out", type=Path)
    p = sub.add_parser("cleanup")
    p.add_argument("resources", type=Path)
    args = parser.parse_args(argv)
    handlers = {
        "run": cmd_run,
        "sweep": cmd_sweep,
        "compare": cmd_compare,
        "cleanup": cmd_cleanup,
    }
    try:
        return handlers[args.command](args)
    except ExperimentConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
