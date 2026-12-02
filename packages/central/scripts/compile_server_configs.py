"""Combine run_server_configs.sh output into one markdown table.

Usage: python compile_server_configs.py results/server-configs-scheduling-<stamp>

Each config directory holds server.json and sweep-r*/ from run_load_sweep.py.
Completed/s comes from each sweep's summary.md (the wall-clock time per level is
only recorded there). p50/p95 are recomputed from the pooled raw c{level}.jsonl of
all repeats; per-repeat completed/s is shown as median and range.
"""

import json
import math
import statistics
import sys
from pathlib import Path


def percentile(values: list[int], q: float) -> int | None:
    """Nearest-rank, same as gigacity_edge.analysis.score.percentile."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


def summary_rates(sweep: Path) -> dict[int, float]:
    rates = {}
    for line in (sweep / "summary.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 7 and cells[0].isdigit():
            rates[int(cells[0])] = float(cells[4])
    return rates


def main() -> None:
    root = Path(sys.argv[1])
    out = ["# C load sweep by vLLM config", ""]
    first = True
    for config in sorted(p for p in root.iterdir() if p.is_dir()):
        server = json.loads((config / "server.json").read_text())
        if first:
            run = next(config.glob("sweep-r*/run.json"), None)
            settings = json.loads(run.read_text())["settings"] if run else {}
            out += [
                f"Model `{server['model']}`, vLLM {server['vllm_version']}, {server['gpu']}.",
                (
                    f"Workload: {settings.get('selector')} selector, "
                    f"{settings.get('budget')} frames, {settings.get('limit')} "
                    f"{settings.get('split')} clips per level after one warm-up, "
                    "through C `/v1/infer`. Prefix caching off."
                ),
                "",
            ]
            first = False
        label = (
            f"## {config.name}: batched tokens {server['max_num_batched_tokens']}, "
            f"max seqs {server['max_num_seqs']}, GPU mem {server['gpu_memory_utilization']}, "
            f"KV {server['kv_cache_dtype']}"
        )
        out += [label, ""]
        if (config / "STARTUP_FAILED.txt").exists():
            out += ["vLLM did not start. Last log lines:", "", "```"]
            out += (config / "STARTUP_FAILED.txt").read_text().splitlines()[-15:]
            out += ["```", ""]
            continue
        sweeps = sorted(config.glob("sweep-r*"))
        out += [
            (
                f"{len(sweeps)} repeat(s). Completed/s is the median (min–max) "
                "across repeats; latencies pool all repeats."
            ),
            "",
            "| Concurrency | Requests | Completed/s | p50 RTT ms | p95 RTT ms | Failures | Unparsed |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        levels = sorted({int(p.stem[1:]) for s in sweeps for p in s.glob("c*.jsonl")})
        for level in levels:
            rows = []
            for sweep in sweeps:
                path = sweep / f"c{level}.jsonl"
                if path.exists():
                    rows += [json.loads(l) for l in path.read_text().splitlines() if l]
            done = [r for r in rows if r["status"] == "completed"]
            rtts = [r["round_trip_ms"] for r in done]
            rates = [summary_rates(s).get(level) for s in sweeps]
            rates = [r for r in rates if r is not None]
            rate = (
                f"{statistics.median(rates):.2f} ({min(rates):.2f}–{max(rates):.2f})"
                if len(rates) > 1
                else (f"{rates[0]:.2f}" if rates else "-")
            )
            unparsed = sum(r["answer"] not in ("yes", "no") for r in done)
            out.append(
                f"| {level} | {len(rows)} | {rate} | {percentile(rtts, 50) or '-'} "
                f"| {percentile(rtts, 95) or '-'} | {len(rows) - len(done)} | {unparsed} |"
            )
        out += ["", f"Launch: `{server['launch_command']}`", ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
