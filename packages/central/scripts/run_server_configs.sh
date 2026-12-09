#!/usr/bin/env bash
# Run the C load sweep once per vLLM launch configuration, end to end, on one GPU.
#
# For each config: start vLLM -> wait for /health -> start C (/v1/infer) -> run
# run_load_sweep.py REPEATS times -> stop both -> wait for the GPU to free.
# Then compile_server_configs.py writes one combined table.
#
# Run from the repository root on the pod, inside tmux:
#   PILOT=data/pilot80/pilot_questions.jsonl VIDEOS=data/videos \
#     bash packages/central/scripts/run_server_configs.sh scheduling
#
# Config sets: "scheduling" (Parvi), "memory" (Elaine), or a file of lines
#   name|max_num_batched_tokens|max_num_seqs|gpu_memory_utilization|kv_cache_dtype
#
# The model comes from a shared profile in configs/models/ (issue #16), the same
# files A/B use for RunPod templates: model, pinned revision, served name, context
# length, image limit, and fixed vLLM flags. Choose another model with PROFILE:
#   PROFILE=qwen3-vl-8b bash packages/central/scripts/run_server_configs.sh scheduling
# Each sweep config still sets batched tokens, max seqs, GPU memory, and KV dtype.
set -euo pipefail

SET=${1:?usage: run_server_configs.sh scheduling|memory|<config file>}

PILOT=${PILOT:-data/pilot80/pilot_questions.jsonl}
VIDEOS=${VIDEOS:-data/videos}
SPLIT=${SPLIT:-calibration}
LIMIT=${LIMIT:-31}            # 32 calibration clips = 1 warm-up + 31 measured
LEVELS=${LEVELS:-"1 4 8 16"}
SELECTOR=${SELECTOR:-uniform} # confirm frame setting with A/B
BUDGET=${BUDGET:-8}
REPEATS=${REPEATS:-3}         # sweeps per config on the same server launch
PROFILE=${PROFILE:-qwen3-vl-30b-a3b-fp8}
VLLM_PORT=${VLLM_PORT:-8000}
C_PORT=${C_PORT:-8200}
STARTUP_TIMEOUT_S=${STARTUP_TIMEOUT_S:-1200}
OUT=${OUT:-results/server-configs-$SET-$(date +%Y%m%d-%H%M)}

case "$SET" in
  scheduling)
    CONFIGS=$'baseline|2048|16|0.90|auto\nbatch-tokens-4096|4096|16|0.90|auto\nmax-seqs-8|2048|8|0.90|auto' ;;
  memory)
    CONFIGS=$'baseline|2048|16|0.90|auto\ngpu-mem-0.95|2048|16|0.95|auto\nkv-fp8|2048|16|0.90|fp8' ;;
  *)
    [[ -f "$SET" ]] || { echo "no such config set or file: $SET" >&2; exit 2; }
    CONFIGS=$(grep -v '^\s*\(#\|$\)' "$SET") ;;
esac

PROFILE_ENV=$(uv run --no-sync python packages/central/scripts/profile_env.py "$PROFILE") \
  || { echo "could not load model profile: $PROFILE" >&2; exit 2; }
eval "$PROFILE_ENV"
echo "model profile $PROFILE_NAME: $MODEL_REPO@${HF_REVISION:-unpinned}, up to $MAX_IMAGES images"

[[ -f "$PILOT" ]] || { echo "pilot questions not found: $PILOT" >&2; exit 2; }
[[ -d "$VIDEOS" ]] || { echo "videos dir not found: $VIDEOS" >&2; exit 2; }
command -v vllm >/dev/null || { echo "vllm not on PATH" >&2; exit 2; }
if curl -s -o /dev/null "localhost:$VLLM_PORT/health" || curl -s -o /dev/null "localhost:$C_PORT/health"; then
  echo "something is already listening on :$VLLM_PORT or :$C_PORT; stop it first" >&2
  exit 2
fi

mkdir -p "$OUT"
echo "writing to $OUT"
VLLM_VERSION=$(python -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo unknown)
GPU=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)

VLLM_PGID=""; C_PGID=""
stop_group() {
  local pgid=$1
  [[ -n "$pgid" ]] || return 0
  kill -TERM -- "-$pgid" 2>/dev/null || true
  for _ in $(seq 60); do kill -0 -- "-$pgid" 2>/dev/null || return 0; sleep 1; done
  kill -KILL -- "-$pgid" 2>/dev/null || true
}
cleanup() { stop_group "$C_PGID"; stop_group "$VLLM_PGID"; }
trap cleanup EXIT INT TERM

wait_http() {  # url timeout_s pid_group -> 0 when up, 1 on timeout or process exit
  local url=$1 timeout=$2 pgid=$3
  for _ in $(seq "$timeout"); do
    curl -sf -o /dev/null "$url" && return 0
    kill -0 -- "-$pgid" 2>/dev/null || return 1
    sleep 1
  done
  return 1
}

wait_gpu_free() {
  for _ in $(seq 120); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    (( used < 2000 )) && return 0
    sleep 1
  done
  echo "warning: GPU memory still in use (${used} MiB) after stopping vLLM" >&2
}

while IFS='|' read -r NAME MNBT MNS GMU KVD; do
  DIR="$OUT/$NAME"
  mkdir -p "$DIR"
  FLAGS=(
    --host 127.0.0.1 --port "$VLLM_PORT"
    --served-model-name "$SERVED"
    --max-model-len "$MAX_MODEL_LEN"
    --limit-mm-per-prompt "{\"image\":$MAX_IMAGES,\"video\":0}"
    "${PROFILE_VLLM_ARGS[@]}"
    --max-num-batched-tokens "$MNBT"
    --max-num-seqs "$MNS"
    --gpu-memory-utilization "$GMU"
    --kv-cache-dtype "$KVD"
  )
  if [[ -n "$HF_REVISION" ]]; then FLAGS+=(--revision "$HF_REVISION"); fi
  printf '%q ' vllm serve "$MODEL_REPO" "${FLAGS[@]}" > "$DIR/launch.sh"; echo >> "$DIR/launch.sh"
  python - "$DIR/server.json" "$NAME" "$MODEL_REPO" "$SERVED" "$MNBT" "$MNS" "$GMU" "$KVD" \
    "$VLLM_VERSION" "$GPU" "$(cat "$DIR/launch.sh")" "$PROFILE_NAME" "$HF_REVISION" \
    "$MAX_MODEL_LEN" "$MAX_IMAGES" <<'PY'
import json, sys
(out, name, repo, served, mnbt, mns, gmu, kvd, ver, gpu, cmd, profile, revision,
 max_len, max_images) = sys.argv[1:]
args = cmd.split()
json.dump({
    "config": name, "engine": "vllm", "vllm_version": ver, "gpu": gpu,
    "model_profile": profile, "model": repo, "hf_revision": revision or None,
    "served_model_name": served,
    "max_num_batched_tokens": int(mnbt), "max_num_seqs": int(mns),
    "gpu_memory_utilization": float(gmu), "kv_cache_dtype": kvd,
    "max_model_len": int(max_len), "max_images": int(max_images),
    "prefix_caching": "--no-enable-prefix-caching" not in args,
    "seed": int(args[args.index("--seed") + 1]) if "--seed" in args else None,
    "launch_command": cmd.strip(),
}, open(out, "w"), indent=2)
PY

  echo "== $NAME: starting vLLM"
  setsid vllm serve "$MODEL_REPO" "${FLAGS[@]}" > "$DIR/vllm.log" 2>&1 &
  VLLM_PGID=$!
  if ! wait_http "localhost:$VLLM_PORT/health" "$STARTUP_TIMEOUT_S" "$VLLM_PGID"; then
    echo "== $NAME: vLLM did not start; see $DIR/vllm.log"
    tail -n 40 "$DIR/vllm.log" > "$DIR/STARTUP_FAILED.txt"
    stop_group "$VLLM_PGID"; VLLM_PGID=""; wait_gpu_free
    continue
  fi
  grep -iE "KV cache|GPU KV|Maximum concurrency" "$DIR/vllm.log" > "$DIR/kv_cache.txt" || true

  echo "== $NAME: starting C"
  setsid uv run --no-sync python -m gigacity_central.server \
    --vllm-url "http://127.0.0.1:$VLLM_PORT" --model "$SERVED" --port "$C_PORT" \
    > "$DIR/c.log" 2>&1 &
  C_PGID=$!
  wait_http "localhost:$C_PORT/health" 60 "$C_PGID" || { echo "C did not start; see $DIR/c.log" >&2; exit 1; }

  for r in $(seq "$REPEATS"); do
    echo "== $NAME: sweep $r/$REPEATS"
    # shellcheck disable=SC2086
    uv run --no-sync python packages/central/scripts/run_load_sweep.py \
      --pilot "$PILOT" --videos "$VIDEOS" --split "$SPLIT" --limit "$LIMIT" \
      --levels $LEVELS --selector "$SELECTOR" --budget "$BUDGET" \
      --url "http://127.0.0.1:$C_PORT" --model "$SERVED" \
      --server-config "$DIR/server.json" --out "$DIR/sweep-r$r"
  done

  stop_group "$C_PGID"; C_PGID=""
  stop_group "$VLLM_PGID"; VLLM_PGID=""
  wait_gpu_free
done <<< "$CONFIGS"

uv run --no-sync python packages/central/scripts/compile_server_configs.py "$OUT" | tee "$OUT/RESULTS.md"
echo "done: $OUT/RESULTS.md"
