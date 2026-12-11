#!/usr/bin/env bash
# Self-contained 1-server federated DiLoCo end-to-end test harness.
#
# Spawns temporary local coordinator services on 127.0.0.1 (DARL + BlobStore +
# HTTP/FedMom aggregator) so you can test the FULL federated training stack
# (Qwen3-0.6B + FSDP2 + DARL leasing/settle + checkpoint-before-commit + blob
# delta streaming + FedMom Nesterov outer step + held-out eval) on a single
# GPU host (GH200 j21n14, RTX PRO 6000 r3n3, L40S, or login-gpu1) even while
# the central VM is down.
#
# Usage:
#   ./scripts/liza/run_local_federated_test.sh
#   PWW_SIF=/nfs/vast/projects/${USER}/ProjectWorldWide/containers/pww-titan-gh200-aarch64.sif \
#       SITE_LABEL=gh200 SEQ_LEN=2048 ./scripts/liza/run_local_federated_test.sh
#   PWW_SIF="" PYTHON_BIN=/data/scratch/${USER}/ProjectWorldWide/venv/bin/python \
#       SITE_LABEL=r3n3 ./scripts/liza/run_local_federated_test.sh
set -euo pipefail

PWW_ROOT="${PWW_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ARCH="$(uname -m)"
SITE_LABEL="${SITE_LABEL:-liza-${ARCH}}"

# Where to store big/shared files (data, tokenizer, run staging).
if [[ -z "${DATA_ROOT:-}" ]]; then
    if [[ -d "/data/${USER}/ProjectWorldWide" && -w "/data/${USER}/ProjectWorldWide" ]]; then
        DATA_ROOT="/data/${USER}/ProjectWorldWide"
    elif [[ -d "/nfs/vast/projects/${USER}" && -w "/nfs/vast/projects/${USER}" ]]; then
        DATA_ROOT="/nfs/vast/projects/${USER}/ProjectWorldWide"
    else
        DATA_ROOT="/tmp/pww-${USER}"
    fi
fi

# Container auto-selection (set PWW_SIF="" to run natively with PYTHON_BIN).
if [[ -z "${PWW_SIF+set}" ]]; then
    if [[ "${ARCH}" == "aarch64" && -r "/nfs/vast/projects/${USER}/ProjectWorldWide/containers/pww-titan-gh200-aarch64.sif" ]]; then
        PWW_SIF="/nfs/vast/projects/${USER}/ProjectWorldWide/containers/pww-titan-gh200-aarch64.sif"
    elif [[ -r "${DATA_ROOT}/containers/pww-titan-${ARCH}.sif" ]]; then
        PWW_SIF="${DATA_ROOT}/containers/pww-titan-${ARCH}.sif"
    else
        PWW_SIF=""
    fi
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
TOKENIZER_REPO="${TOKENIZER_REPO:-Qwen/Qwen3-0.6B}"
TOKENIZER_DIR="${TOKENIZER_DIR:-${DATA_ROOT}/data/tokenizers/qwen3-0.6b}"
SEQ_LEN="${SEQ_LEN:-512}"
SHARDS_DIR="${SHARDS_DIR:-${DATA_ROOT}/data/c4_test-qwen3-${SEQ_LEN}}"
LOCAL_BATCH="${LOCAL_BATCH:-2}"
NPROC="${NPROC:-1}"
INNER_STEPS="${INNER_STEPS:-4}"
NUM_ROUNDS="${NUM_ROUNDS:-2}"
TOTAL_STEPS="${TOTAL_STEPS:-$(( INNER_STEPS * NUM_ROUNDS ))}"
BLOCK_SIZE="${BLOCK_SIZE:-16}"
PROTOCOL="${PROTOCOL:-http}"
TRANSPORT="${TRANSPORT:-blob}"
GLOBAL_WIRE_DTYPE="${GLOBAL_WIRE_DTYPE:-bfloat16}"
DELTA_WIRE_DTYPE="${DELTA_WIRE_DTYPE:-bfloat16}"
SOLO_MOMENTUM="${SOLO_MOMENTUM:-0.0}"
MOMENTUM_WARMUP_ROUNDS="${MOMENTUM_WARMUP_ROUNDS:-0}"
MAX_OUTER_REL="${MAX_OUTER_REL:-0.5}"
INNER_MOMENTUM_DECAY="${INNER_MOMENTUM_DECAY:-0.5}"
REJOIN_WARMUP_STEPS="${REJOIN_WARMUP_STEPS:-0}"
WORK_DIR="${WORK_DIR:-${DATA_ROOT}/runs/local-fed-${SITE_LABEL}-$(date +%Y%m%d-%H%M%S)}"

mkdir -p "${DATA_ROOT}/data" "${DATA_ROOT}/cache/huggingface" "${DATA_ROOT}/cache/torch" \
         "${DATA_ROOT}/cache/triton" "${WORK_DIR}"/{darl,blobs,global_state,dump,logs}

export PYTHONPATH="${PWW_ROOT}/src:${PWW_ROOT}/third_party/torchtitan${PYTHONPATH:+:${PYTHONPATH}}"
export APPTAINERENV_PYTHONPATH="${PYTHONPATH}"
export SINGULARITYENV_PYTHONPATH="${PYTHONPATH}"
export HF_HOME="${DATA_ROOT}/cache/huggingface"
export TORCH_HOME="${DATA_ROOT}/cache/torch"
export TRITON_CACHE_DIR="${DATA_ROOT}/cache/triton"
export APPTAINERENV_HF_HOME="${HF_HOME}"
export APPTAINERENV_TORCH_HOME="${TORCH_HOME}"
export APPTAINERENV_TRITON_CACHE_DIR="${TRITON_CACHE_DIR}"

run_py() {
    if [[ -n "${PWW_SIF}" ]]; then
        local binds=()
        [[ -d /data ]] && binds+=(--bind /data)
        [[ -d /nfs/vast ]] && binds+=(--bind /nfs/vast)
        apptainer exec --nv "${binds[@]}" "${PWW_SIF}" python3 "$@"
    else
        "${PYTHON_BIN}" "$@"
    fi
}

echo "=============================================================="
echo "Local 1-server federated DiLoCo test"
echo "  host        : $(hostname) (${ARCH})"
echo "  site_label  : ${SITE_LABEL}"
echo "  container   : ${PWW_SIF:-<native ${PYTHON_BIN}>}"
echo "  data_root   : ${DATA_ROOT}"
echo "  work_dir    : ${WORK_DIR}"
echo "  topology    : nproc=${NPROC}, seq_len=${SEQ_LEN}, local_batch=${LOCAL_BATCH}"
echo "  schedule    : ${NUM_ROUNDS} rounds x ${INNER_STEPS} inner steps = ${TOTAL_STEPS} steps"
echo "  protocol    : ${PROTOCOL} / ${TRANSPORT} (delta=${DELTA_WIRE_DTYPE}, global=${GLOBAL_WIRE_DTYPE})"
echo "=============================================================="

# 1. Stage tokenizer once if absent
if [[ ! -f "${TOKENIZER_DIR}/tokenizer.json" ]]; then
    echo "[1/5] Downloading fast tokenizer ${TOKENIZER_REPO} -> ${TOKENIZER_DIR}"
    mkdir -p "${TOKENIZER_DIR}"
    run_py - "${TOKENIZER_REPO}" "${TOKENIZER_DIR}" <<'PY'
import sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
tok.save_pretrained(sys.argv[2])
print("saved tokenizer:", len(tok), "tokens")
PY
else
    echo "[1/5] Using cached tokenizer at ${TOKENIZER_DIR}"
fi

# 2. Tokenize bundled offline c4_test fixture once if absent
if [[ ! -f "${SHARDS_DIR}/manifest.json" ]]; then
    echo "[2/5] Tokenizing bundled c4_test -> ${SHARDS_DIR} (seq_len=${SEQ_LEN})"
    run_py -m pww.titan.tokenize_corpus \
        --dataset c4_test \
        --dataset-path "${PWW_ROOT}/third_party/torchtitan/tests/assets/c4_test" \
        --tokenizer "${TOKENIZER_DIR}" \
        --seq-len "${SEQ_LEN}" \
        --out "${SHARDS_DIR}"
else
    echo "[2/5] Using cached shards at ${SHARDS_DIR}"
fi

NUM_WINDOWS="$(run_py -c "import json; print(json.load(open('${SHARDS_DIR}/manifest.json'))['num_windows'])")"
echo "      manifest num_windows = ${NUM_WINDOWS}"

# 3. Pick 3 free localhost ports + ephemeral token
read -r DARL_PORT BLOB_PORT FLOWER_PORT RDZV_PORT < <(run_py -c '
import socket
socks, ports = [], []
for _ in range(4):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    ports.append(s.getsockname()[1])
    socks.append(s)
for s in socks:
    s.close()
print(*ports)
')
export DARL_TOKEN="$(run_py -c 'import secrets; print(secrets.token_urlsafe(18))')"
export APPTAINERENV_DARL_TOKEN="${DARL_TOKEN}"
export SINGULARITYENV_DARL_TOKEN="${DARL_TOKEN}"

PIDS=()
cleanup() {
    local rc=$?
    for pid in "${PIDS[@]:-}"; do
        kill -TERM "${pid}" 2>/dev/null || true
    done
    wait "${PIDS[@]:-}" 2>/dev/null || true
    exit "${rc}"
}
trap cleanup EXIT

echo "[3/5] Starting temporary local services on 127.0.0.1 (darl=${DARL_PORT}, blob=${BLOB_PORT}, round=${FLOWER_PORT})"

run_py -m pww.darl.server \
    --host 127.0.0.1 \
    --port "${DARL_PORT}" \
    --num-samples "${NUM_WINDOWS}" \
    --block-size "${BLOCK_SIZE}" \
    --seed 42 \
    --state-dir "${WORK_DIR}/darl" \
    > "${WORK_DIR}/logs/darl.log" 2>&1 &
PIDS+=($!)

run_py -m pww.central.blobstore \
    --host 127.0.0.1 \
    --port "${BLOB_PORT}" \
    --root "${WORK_DIR}/blobs" \
    > "${WORK_DIR}/logs/blobstore.log" 2>&1 &
PIDS+=($!)

run_py -m pww.central.server \
    --host 127.0.0.1 \
    --port "${FLOWER_PORT}" \
    --protocol "${PROTOCOL}" \
    --transport "${TRANSPORT}" \
    --min-clients 1 \
    --num-rounds "${NUM_ROUNDS}" \
    --round-timeout 600 \
    --darl-port "${DARL_PORT}" \
    --darl-settle \
    --num-samples "${NUM_WINDOWS}" \
    --block-size "${BLOCK_SIZE}" \
    --state-dir "${WORK_DIR}/global_state" \
    --global-wire-dtype "${GLOBAL_WIRE_DTYPE}" \
    --blob-root "${WORK_DIR}/blobs" \
    --blob-url "http://127.0.0.1:${BLOB_PORT}" \
    --run-id "local-fed" \
    --server-learning-rate 0.7 \
    --server-momentum 0.9 \
    --solo-momentum "${SOLO_MOMENTUM}" \
    --momentum-warmup-rounds "${MOMENTUM_WARMUP_ROUNDS}" \
    --max-outer-rel "${MAX_OUTER_REL}" \
    > "${WORK_DIR}/logs/aggregator.log" 2>&1 &
AGG_PID=$!
PIDS+=("${AGG_PID}")

# Wait for DARL, BlobStore, and HTTP round server health checks
for endpoint in \
    "http://127.0.0.1:${DARL_PORT}/health" \
    "http://127.0.0.1:${BLOB_PORT}/health" \
    "http://127.0.0.1:${FLOWER_PORT}/health"; do
    ok=0
    for _ in $(seq 1 40); do
        if curl -sf -m 2 -H "X-DARL-Token: ${DARL_TOKEN}" "${endpoint}" >/dev/null 2>&1; then
            ok=1
            break
        fi
        sleep 0.5
    done
    if [[ "${ok}" != "1" ]]; then
        echo "ERROR: ${endpoint} did not come up. Logs:" >&2
        tail -n 30 "${WORK_DIR}"/logs/*.log >&2
        exit 1
    fi
done
echo "      all 3 local coordinator services healthy!"

# 4. Run federated trainer on local GPU(s)
echo "[4/5] Launching federated Qwen3-0.6B training (${NPROC} GPU rank(s), ${NUM_ROUNDS} outer rounds)..."
cd "${PWW_ROOT}"
run_py -m torch.distributed.run \
    --nnodes=1 \
    --nproc-per-node="${NPROC}" \
    --rdzv-backend=c10d \
    --rdzv-endpoint="127.0.0.1:${RDZV_PORT}" \
    --role rank --tee 3 \
    -m pww.titan.train \
    --job.config-file "${PWW_ROOT}/configs/titan/qwen3_0.6b_smoke.toml" \
    --job.dump_folder "${WORK_DIR}/dump" \
    --debug.seed "${SEED:-42}" \
    --model.hf_assets_path "${TOKENIZER_DIR}" \
    --training.dataset_path "${SHARDS_DIR}" \
    --training.seq_len "${SEQ_LEN}" \
    --training.local_batch_size "${LOCAL_BATCH}" \
    --training.steps "${TOTAL_STEPS}" \
    --lr_scheduler.decay_type linear \
    --checkpoint.interval "${INNER_STEPS}" \
    --validation.dataset_path "${PWW_ROOT}/third_party/torchtitan/tests/assets/c4_test" \
    --validation.seq_len "${SEQ_LEN}" \
    --validation.local_batch_size "${LOCAL_BATCH}" \
    --validation.steps 1 \
    --darl.url "http://127.0.0.1:${DARL_PORT}" \
    --darl.site "${SITE_LABEL}" \
    --darl.inner_steps "${INNER_STEPS}" \
    --darl.block_size "${BLOCK_SIZE}" \
    --flower.enable \
    --flower.protocol "${PROTOCOL}" \
    --flower.transport "${TRANSPORT}" \
    --flower.wire_dtype "${DELTA_WIRE_DTYPE}" \
    --flower.inner_momentum_decay "${INNER_MOMENTUM_DECAY}" \
    --flower.rejoin_warmup_steps "${REJOIN_WARMUP_STEPS}" \
    --flower.server_address "127.0.0.1:${FLOWER_PORT}" \
    2>&1 | tee "${WORK_DIR}/logs/client.log"

wait "${AGG_PID}" || true

# 5. Verify durable global state, DARL ledger, and print perf/latency summary
echo "[5/5] Verifying merged global state, DARL ledger, and perf/latency summary..."
DARL_STATUS="$(curl -sf -H "X-DARL-Token: ${DARL_TOKEN}" "http://127.0.0.1:${DARL_PORT}/status")"
run_py - "${WORK_DIR}/global_state/meta.json" "${NUM_ROUNDS}" "${DARL_STATUS}" \
    "${WORK_DIR}/logs/client.log" "${WORK_DIR}/logs/aggregator.log" <<'PY'
import json, re, sys
from pathlib import Path

meta = json.load(open(sys.argv[1]))
expected_rounds = int(sys.argv[2])
darl = json.loads(sys.argv[3])
client_log = Path(sys.argv[4]).read_text(errors="replace")
agg_log = Path(sys.argv[5]).read_text(errors="replace")

print("GlobalState meta:", json.dumps({
    "round": meta["round"],
    "global_step": meta["global_step"],
    "total_tokens": meta["total_tokens"],
    "clusters": meta["clusters"],
}, indent=2))
print("DARL status     :", json.dumps({
    "committed": darl.get("committed"),
    "leased": darl.get("leased"),
    "pending": darl.get("pending"),
    "quarantined": darl.get("quarantined"),
}, indent=2))

uploads = re.findall(r"uploaded \S+delta\S+: ([0-9.]+) GiB in ([0-9.]+)s", client_log)
downloads = re.findall(r"downloaded \S+(?:global|gdelta)\S+: ([0-9.]+) GiB in ([0-9.]+)s", client_log)
merges = re.findall(r"round (\d+) merged from \d+ cluster\(s\) in ([0-9.]+)s", agg_log)
train_losses = re.findall(r"Training loss ([0-9.]+)", agg_log)
eval_losses = re.findall(r"held-out loss ([0-9.]+)", agg_log)

up_gib = sum(float(b) for b, _ in uploads) / max(1, len(uploads))
dn_gib = sum(float(b) for b, _ in downloads) / max(1, len(downloads))
rt_gib = up_gib + dn_gib
merge_s = sum(float(t) for _, t in merges) / max(1, len(merges))
wan_1g = rt_gib * (2**30) * 8 / 1e9
wan_10g = wan_1g / 10.0

print("\n--- Performance & Latency Summary (per round avg) ---")
print(f"  delta upload     : {up_gib:.3f} GiB  (samples: {uploads})")
print(f"  global download  : {dn_gib:.3f} GiB  (samples: {downloads})")
print(f"  round-trip wire  : {rt_gib:.3f} GiB  (projected WAN: {wan_1g:.1f}s @ 1 Gbps | {wan_10g:.1f}s @ 10 Gbps)")
print(f"  server merge     : {merge_s:.2f}s     (per round: {merges})")
print(f"  train loss       : {' -> '.join(train_losses)}")
print(f"  eval loss        : {' -> '.join(eval_losses)}")

assert meta["round"] >= expected_rounds, f"expected >= {expected_rounds} merged rounds, got {meta['round']}"
assert meta["total_tokens"] > 0, "expected >0 merged tokens"
assert darl.get("committed", 0) > 0, f"expected committed DARL blocks > 0, got {darl}"
assert darl.get("quarantined", 0) == 0, f"unexpected quarantined blocks: {darl}"
print("\nPASS: 1-server local federated DiLoCo end-to-end test succeeded!")
PY
