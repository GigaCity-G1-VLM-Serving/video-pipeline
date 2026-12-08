## What

<!-- One or two sentences: what this PR changes. Link the issue, for example "Part of #7, resolves #8". -->

## Why

<!-- The problem it solves or the decision it implements. -->

## How to run or check it

```bash
uv sync --locked
uv run poe check
```

<!-- Add any command a reviewer should run, with the expected result. -->

## Checks

- [ ] `uv run poe check` passes locally (the same checks as CI; `uv run poe format` fixes formatting)
- [ ] Shared contracts unchanged, or reviewed by A/B and C/D (see `.agents/skills/contract-review/SKILL.md`)
- [ ] No datasets, model weights, credentials, or raw outputs added
- [ ] Mock or synthetic results are labelled as such
- [ ] Docs updated where behaviour changed

## Out of scope

<!-- What this PR deliberately does not do, and where that work is tracked. -->
