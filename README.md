# GigaCity video pipeline

A collision-focused research pipeline: replay recorded traffic video, select evidence
at the edge, send it to central VLM serving, and evaluate the complete flow.

**Status:** development foundation and draft contracts. A/B have proposed the
inference handoff (JPEG frames sent as separate images, vLLM serving); C/D review is
pending. See the [plan](docs/plan.md) and [decision log](docs/decisions.md).

## Where things are documented

| Document | Purpose |
|---|---|
| [docs/plan.md](docs/plan.md) | Canonical milestones, owners, and status |
| [docs/decisions.md](docs/decisions.md) | Canonical decision log: agreed, proposed, open |
| [docs/architecture.md](docs/architecture.md) | Components, ownership, and data flow |
| [docs/contracts.md](docs/contracts.md) | Shared message semantics; models in `packages/contracts` |
| [docs/EXPERIMENT_INFRASTRUCTURE.md](docs/EXPERIMENT_INFRASTRUCTURE.md) | Run an edge-to-central experiment from one YAML file: local mock, existing endpoints, or RunPod pods; sweeps and comparisons |
| [docs/research/](docs/research/) | Historical research snapshots, not current decisions |
| Team Google Docs | Discussion, proposals, meeting notes, mentor feedback |

Proposals are discussed in the team Google Docs. Once agreed, they are recorded in
this repo, which is authoritative when the two disagree.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from
this directory:

```bash
uv sync --locked
uv run poe format
uv run poe test
```

The root `.python-version` selects Python 3.12; uv can download it if needed.
The virtual workspace root installs all four lightweight package scaffolds and
development tools. The initial packages have no GPU dependencies, so these example
tests run on a normal laptop.

`format` sorts Python imports and runs Ruff's formatter. `test` discovers package-local
pytest tests. EditorConfig and editor settings handle basic text conventions.

## Run an experiment

```bash
uv sync --locked --all-packages
# Zero-GPU mock of the whole path (C server, edge agent, A/B runner, metrics):
uv run python -m gigacity_evaluation run --config configs/experiments/mock_local.yaml
# Remote: one central GPU pod (vLLM + C) and one edge CPU pod, deleted afterwards.
uv run python -m gigacity_evaluation run --config configs/experiments/baseline_runpod.yaml --dry-run
```

Results go to `results/<experiment>/<run_id>/`. See
[docs/EXPERIMENT_INFRASTRUCTURE.md](docs/EXPERIMENT_INFRASTRUCTURE.md).

## Layout and ownership

- `packages/contracts`: shared Pydantic types; Aditya coordinates cross-team review.
- `packages/edge`: A/B, Aditya and Aryan; evidence selection and transport.
- `packages/central`: C, owned by the C/D team; admission, serving, and budgeting.
- `packages/evaluation`: D, owned by the C/D team; workload, replay, scoring, and
  the experiment orchestrator (`python -m gigacity_evaluation`).
- `configs/`: `models/` (model profiles), `infrastructure/` (edge and central nodes),
  `experiments/` (whole experiments and sweeps), and A/B's runner configs.
- `docs`: [architecture](docs/architecture.md) and [draft contracts](docs/contracts.md).

Each package has its own `pyproject.toml`, `src/`, and `tests/` directory. The virtual
workspace root holds shared development tools and configuration, plus one `uv.lock`.
The existing `initial-research` directory stays outside this repo; selected research
snapshots are included below for teammates and agents.

## Research context

- [Original project proposal](docs/research/project-proposal.md): background rationale
  and proposed workstreams; some decisions predate the October 27 meeting.
- [Initial dataset evaluation and pilot](docs/research/dataset-selection-and-pilot.md):
  dataset selection, recorded results, caveats, and a local copy of the pilot plot.

These are dated research snapshots. Use [architecture](docs/architecture.md) and
[contracts](docs/contracts.md) for current implementation decisions and open interfaces.

## Dependencies and deployment

Add shared tools from the root with `uv add --dev <tool>`. Add runtime dependencies
to their owning package with `uv add --package gigacity-edge <dependency>` (substitute
the appropriate package). Commit both manifest changes and `uv.lock`.

All consumers declare `gigacity-contracts`; uv resolves it from the workspace and
installs it editable during development. Import it as `gigacity_contracts`.
Keep GPU/model dependencies in their owning component, not in contracts or root tools.

Future Docker images can install an individual package and its runtime dependencies:

```bash
uv sync --locked --package gigacity-edge --no-dev --no-editable
```

Run that command in a build context containing the workspace manifests and required
source packages. The shared lockfile still resolves dependencies across the workspace;
package selection controls installation. Dockerfiles and CI are outside this milestone.

## Editors and coding agents

VS Code and Cursor users should install the recommended extensions and select this
repo's `.venv` interpreter. Python uses four spaces; other text defaults to two.

Codex and Cursor use root [AGENTS.md](AGENTS.md). Claude Code loads the same guidance
through [CLAUDE.md](CLAUDE.md). Ask your agent to summarize the project instructions
to verify that it loaded them. For contract work, it should read
[the contract-review skill](.agents/skills/contract-review/SKILL.md); tools without
native discovery can read that file directly. No matching slash-command menu is required.

## Contributing

Make focused changes in the owning component. Update draft models, examples, tests,
and affected consumers together when proposing a shared contract change. Review the
media handoff with both teams before implementing a frames-only or clips-only path.
Use Conventional Commit messages; agent-created commits must include the agent
co-author trailer described in `AGENTS.md`. Before handing off changes, run the two
commands above and report what was checked.
Use small synthetic test fixtures; keep datasets, weights, secrets, and generated
results out of Git. A project license has not yet been selected.
