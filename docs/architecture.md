# Architecture and responsibilities

The first workload is traffic collision analysis. The task category is known at
selection time; recorded videos are replayed causally as simulated live cameras.

```mermaid
flowchart LR
    D["D: recorded-video replay"] --> AB["A/B: edge decode, score, select, transport"]
    AB --> C["C: admission, VLM serving, budgets"]
    C -. "future-window budget feedback" .-> AB
    AB --> E["D: evaluation"]
    C --> E
```

## Ownership and handoffs

- D supplies the source-video manifest, camera/window identity, replay schedule,
  and evaluation labels. Labels stay in evaluation, separate from inference inputs.
- B decodes and buffers arrived footage, invokes A's selection, and accounts for
  encoded bytes and transport timing. A owns cheap scoring and evidence selection.
- B hands evidence and window metadata to C. The media representation is unresolved:
  selected timestamped frames and short clips are alternatives for joint review.
- C owns admission and inference, and returns results, statuses, and serving timing.
  It may send a budget for a subsequent window back to B; feedback behavior is draft.
- D joins edge and central records by window identity and compares against baselines.

The shared contracts hold window metadata plus draft inference request, result, and
edge-record models. They are still drafts (see [contracts](contracts.md)), but both
sides now implement the request and result. RunPod is the GPU target; physical edge
limits are simulated. Keep deployment and provider details outside contracts.

## Packaged components (on `main` since #27)

```mermaid
flowchart LR
    X["configs/experiments/*.yaml"] --> O["D: orchestrator<br/>python -m gigacity_evaluation"]
    M["configs/models/*.yaml"] --> O
    I["configs/infrastructure/*.yaml"] --> O
    O -- "job + infer token" --> EA["edge agent<br/>(CPU pod or local)"]
    EA --> R["A/B runner<br/>experiment.py + selectors"]
    R -- "ServingClient:<br/>POST /v1/infer, bearer token" --> C["C server<br/>gigacity_central"]
    C --> V["vLLM, 127.0.0.1<br/>same GPU pod"]
    O -- "collect records, metrics,<br/>logs; delete pods" --> EA
    O --> C
```

- **Edge (A/B, `packages/edge`).** The selector registry
  (`selector_adapter.py`, [selectors](selectors.md)) picks frames. The runner
  (`experiment.py`) decodes, resizes, and JPEG-encodes them, and sends each request
  through `ServingClient`. `ServingClient` calls either C's `/v1/infer`
  (`central_api`) or vLLM directly (`direct_vllm`, for A/B baselines), with one
  shared prompt module. Model profiles and the RunPod REST v2 client
  (`model_profiles.py`, `runpod.py`, `scripts/runpod_ctl.py`) also live here.
- **Central (C, `packages/central`).** C's HTTP server implements the request and
  result contract over a vLLM backend. It returns the Yes probability, token counts,
  and full model ID, keeps a results log, and serves collection endpoints. The
  launcher (`gigacity_central.launch`) starts vLLM and C together on one GPU pod.
- **Evaluation (D, `packages/evaluation`).** The orchestrator resolves an experiment
  file against the infrastructure and model profiles, deploys locally or on RunPod,
  sends one job per run to the edge agent, collects the edge CSVs and C's records,
  joins them by `run_id` and `window_id`, computes metrics, writes reports, and
  always deletes the pods it created.

Security: `POST /v1/infer` needs a per-session bearer token, and C's collection
endpoints and the edge agent each have their own token (decision 25). Keys are
RunPod secret references, never stored in the repository.

Not built yet (future work): open-loop replay of 10 s windows, uplink emulation,
C's budget feedback to the edge, and D's verified windows. The workload is
closed-loop over whole clips. Experiment files reject these settings until they
exist.

## Design decisions

The [decision log](decisions.md) records each decision and whether it is agreed or
only proposed. Agreed: the benchmark model, RunPod templates and YAML configs instead
of Docker images, the orchestrator and its configuration layers, the `/v1/infer`
token, and model profiles as the single source. Still proposed: JPEG frames sent to
vLLM as separate images, the request/result/edge-record shape, and defaults for
windows, deadlines, and budgets. Full-video archival is an experimental question,
not a required storage subsystem. No implementation should treat a proposed decision
as agreed.

## Research references

See the local [proposal snapshot](research/project-proposal.md) and
[initial dataset/pilot evaluation](research/dataset-selection-and-pilot.md).
The October 27 meeting narrowed the initial workload to collisions, chose simulated
edge constraints and RunPod, and assigned repo/interfaces to Aditya before A/B research.
