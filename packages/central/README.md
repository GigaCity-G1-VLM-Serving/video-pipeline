# gigacity-central

C owns admission, VLM serving, and budgeting within the C/D team. Serving engine, media ingestion, and feedback semantics remain open. Import shared types from `gigacity_contracts`. Add unit tests under `tests/`.

## Run the draft endpoint locally

From the repository root, install the workspace and start the synthetic backend.

```bash
uv sync --locked --all-packages
uv run --no-sync python -m gigacity_central.server --synthetic --port 8200
```

From another terminal at the repository root:

```bash
curl -fsS http://127.0.0.1:8200/health
curl -fsS http://127.0.0.1:8200/v1/infer \
  -H 'Content-Type: application/json' \
  --data-binary @docs/examples/inference_request.json
```

The response contains the request's IDs and a synthetic Yes answer. See
[the draft contract](../../docs/contracts.md#draft-http-endpoint).

## Connect to vLLM

With a vLLM server running, start C locally. The base URL ends before `/v1`.
Use the served name from vLLM's `/v1/models` response. Set `VLLM_API_KEY` in the
environment when the upstream endpoint requires bearer authentication.

```bash
uv run --no-sync python -m gigacity_central.server \
  --vllm-url http://127.0.0.1:8000 \
  --model qwen3-vl-30b-a3b --port 8200
```

C asks vLLM for the first token's top 20 logprobs and fills these result fields:

- `yes_probability`: P(Yes) / (P(Yes) + P(No)), the same formula as the edge's
  `direct_vllm` mode, so ROC AUC and EcoFrame escalation work through C. It is
  `null` when Yes or No is missing from the top logprobs.
- `prompt_tokens` and `completion_tokens`: from vLLM's `usage`.
- `model_id`: the full model ID, for example `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`.
  C reads it at startup from the `root` that vLLM lists for `--model` at
  `/v1/models`. Pass `--model-id` to set it, for example when vLLM loaded the
  weights from a local path. If neither is available, C reports `--model`.

## Run vLLM and C together on one node

`python -m gigacity_central.launch` starts C, checks the GPU against the model
profile, starts vLLM on 127.0.0.1, waits for its `/health`, then reports ready at
`/ready`. It is the central RunPod pod's start command; the experiment
orchestrator builds its launch spec from a model profile and the experiment's
serving overrides (`gigacity_central.serving_flags`, also used by
`scripts/profile_env.py`). See
[docs/EXPERIMENT_INFRASTRUCTURE.md](../../docs/EXPERIMENT_INFRASTRUCTURE.md).

Collection endpoints, for the orchestrator (bearer `CENTRAL_ADMIN_TOKEN` when set):
`/v1/records?run_id_prefix=...` (results logged with `--results-log`),
`/v1/server-info`, `/v1/telemetry`, `/v1/engine-metrics`, and
`/v1/logs/{vllm,launcher}`. `POST /v1/infer` needs bearer `CENTRAL_INFER_TOKEN`
when that is set (a separate token, so the edge cannot read the collection
endpoints); the edge sends it from `endpoint.token_env`.

A/B still sends requests to C at `http://127.0.0.1:8200/v1/infer`. The example
request has placeholder image bytes. Use the edge runner to send real JPEGs
when checking vLLM.
