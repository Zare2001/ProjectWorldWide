#!/bin/bash
#SBATCH --job-name=pww-gh200-ab-conv
#SBATCH --partition=tutti
#SBATCH --constraint=nvidia_grace
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# Matched-seed A/B convergence benchmark on GH200 (j21n14).
# Compares 4 arms over identical 50 steps (5 rounds x 10 inner steps, 409,600 tokens,
# Qwen3-0.6B, seq_len=2048, local_batch=4, seed=42, lr=3e-4, warmup=5, linear decay 0.5):
#   Arm A: Centralized baseline (flower.enable=false)
#   Arm B: Old 1-site federated (solo_momentum=0.9, max_outer_rel=0.0, inner_decay=1.0, bf16/bf16)
#   Arm C: Fixed 1-site federated (solo_momentum=0.0, max_outer_rel=0.5, inner_decay=1.0, bf16/bf16)
#   Arm D: Fixed 1-site federated + int8 wire (solo_momentum=0.0, max_outer_rel=0.5, inner_decay=0.5, int8/int8_delta)
set -euo pipefail

export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "${USER}" | cut -d: -f6)}"
PWW_ROOT="${PWW_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
SHARED_ROOT="${PWW_SHARED_ROOT:-/nfs/vast/projects/${USER}/ProjectWorldWide}"
PWW_SIF="${PWW_SIF:-${SHARED_ROOT}/containers/pww-titan-gh200-aarch64.sif}"

TOKENIZER_DIR="${SHARED_ROOT}/data/tokenizers/qwen3-0.6b"
SHARDS_DIR="${SHARED_ROOT}/data/c4_test-qwen3-2048"
SEQ_LEN=2048
LOCAL_BATCH=4
INNER_STEPS=10
NUM_ROUNDS=5
TOTAL_STEPS=50
BLOCK_SIZE=16
SEED=42
STAMP="$(date +%Y%m%d-%H%M%S)"
BENCH_DIR="${SHARED_ROOT}/runs/ab-conv-gh200-${STAMP}"
mkdir -p "${BENCH_DIR}" "${SHARED_ROOT}/cache/huggingface" "${SHARED_ROOT}/cache/torch" "${SHARED_ROOT}/cache/triton"

export PYTHONPATH="${PWW_ROOT}/src:${PWW_ROOT}/third_party/torchtitan${PYTHONPATH:+:${PYTHONPATH}}"
export APPTAINERENV_PYTHONPATH="${PYTHONPATH}"
export HF_HOME="${SHARED_ROOT}/cache/huggingface"
export TORCH_HOME="${SHARED_ROOT}/cache/torch"
export TRITON_CACHE_DIR="${SHARED_ROOT}/cache/triton"
export APPTAINERENV_HF_HOME="${HF_HOME}"
export APPTAINERENV_TORCH_HOME="${TORCH_HOME}"
export APPTAINERENV_TRITON_CACHE_DIR="${TRITON_CACHE_DIR}"

run_py() {
    apptainer exec --nv --bind /nfs/vast "${PWW_SIF}" python3 "$@"
}

nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
NUM_WINDOWS="$(run_py -c "import json; print(json.load(open('${SHARDS_DIR}/manifest.json'))['num_windows'])")"
echo "Bench dir: ${BENCH_DIR} | num_windows=${NUM_WINDOWS} | steps=${TOTAL_STEPS} (${NUM_ROUNDS}x${INNER_STEPS})"

pick_ports() {
    run_py -c '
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
'
}

wait_health() {
    local token="$1"
    shift
    for endpoint in "$@"; do
        local ok=0
        for _ in $(seq 1 40); do
            if curl -sf -m 2 -H "X-DARL-Token: ${token}" "${endpoint}" >/dev/null 2>&1; then
                ok=1
                break
            fi
            sleep 0.5
        done
        if [[ "${ok}" != "1" ]]; then
            echo "ERROR: ${endpoint} unhealthy" >&2
            return 1
        fi
    done
}

# =========================================================================
# Arm A: Centralized Baseline (flower.enable=false, same DARL data order)
# =========================================================================
run_centralized() {
    local arm_dir="${BENCH_DIR}/arm_a_centralized"
    mkdir -p "${arm_dir}"/{darl,dump,logs}
    read -r DARL_PORT _ _ RDZV_PORT < <(pick_ports)
    local token
    token="$(run_py -c 'import secrets; print(secrets.token_urlsafe(18))')"
    export DARL_TOKEN="${token}" APPTAINERENV_DARL_TOKEN="${token}"

    echo ""
    echo "================ ARM A: CENTRALIZED BASELINE ================"
    local t0
    t0="$(date +%s)"
    run_py -m pww.darl.server \
        --host 127.0.0.1 --port "${DARL_PORT}" \
        --num-samples "${NUM_WINDOWS}" --block-size "${BLOCK_SIZE}" --seed 42 \
        --state-dir "${arm_dir}/darl" > "${arm_dir}/logs/darl.log" 2>&1 &
    local darl_pid=$!
    wait_health "${token}" "http://127.0.0.1:${DARL_PORT}/health"

    cd "${PWW_ROOT}"
    run_py -m torch.distributed.run \
        --nnodes=1 --nproc-per-node=1 \
        --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:${RDZV_PORT}" \
        --role rank --tee 3 \
        -m pww.titan.train \
        --job.config-file "${PWW_ROOT}/configs/titan/qwen3_0.6b_smoke.toml" \
        --job.dump_folder "${arm_dir}/dump" \
        --debug.seed "${SEED}" \
        --model.hf_assets_path "${TOKENIZER_DIR}" \
        --training.dataset_path "${SHARDS_DIR}" \
        --training.seq_len "${SEQ_LEN}" \
        --training.local_batch_size "${LOCAL_BATCH}" \
        --training.steps "${TOTAL_STEPS}" \
        --lr_scheduler.warmup_steps 5 \
        --lr_scheduler.decay_ratio 0.5 \
        --lr_scheduler.decay_type linear \
        --checkpoint.interval "${TOTAL_STEPS}" \
        --validation.dataset_path "${PWW_ROOT}/third_party/torchtitan/tests/assets/c4_test" \
        --validation.seq_len "${SEQ_LEN}" \
        --validation.local_batch_size "${LOCAL_BATCH}" \
        --validation.freq "${INNER_STEPS}" \
        --validation.steps 2 \
        --darl.url "http://127.0.0.1:${DARL_PORT}" \
        --darl.site "gh200-central" \
        --darl.inner_steps "${INNER_STEPS}" \
        --darl.block_size "${BLOCK_SIZE}" \
        --darl.commit_policy "consumption" \
        > "${arm_dir}/logs/client.log" 2>&1
    kill -TERM "${darl_pid}" 2>/dev/null || true
    wait "${darl_pid}" 2>/dev/null || true
    local t1
    t1="$(date +%s)"
    echo "Arm A finished in $((t1 - t0))s"
}

# =========================================================================
# Federated Arm Runner
# =========================================================================
run_fed_arm() {
    local label="$1"
    local solo_mom="$2"
    local max_outer_rel="$3"
    local inner_decay="$4"
    local delta_wire="$5"
    local global_wire="$6"

    local arm_dir="${BENCH_DIR}/${label}"
    mkdir -p "${arm_dir}"/{darl,blobs,global_state,dump,logs}
    read -r DARL_PORT BLOB_PORT FLOWER_PORT RDZV_PORT < <(pick_ports)
    local token
    token="$(run_py -c 'import secrets; print(secrets.token_urlsafe(18))')"
    export DARL_TOKEN="${token}" APPTAINERENV_DARL_TOKEN="${token}"

    echo ""
    echo "================ ${label} ================"
    echo "  solo_momentum=${solo_mom}, max_outer_rel=${max_outer_rel}, inner_decay=${inner_decay}, wire=${delta_wire}/${global_wire}"
    local t0
    t0="$(date +%s)"

    run_py -m pww.darl.server \
        --host 127.0.0.1 --port "${DARL_PORT}" \
        --num-samples "${NUM_WINDOWS}" --block-size "${BLOCK_SIZE}" --seed 42 \
        --state-dir "${arm_dir}/darl" > "${arm_dir}/logs/darl.log" 2>&1 &
    local darl_pid=$!

    run_py -m pww.central.blobstore \
        --host 127.0.0.1 --port "${BLOB_PORT}" \
        --root "${arm_dir}/blobs" > "${arm_dir}/logs/blobstore.log" 2>&1 &
    local blob_pid=$!

    run_py -m pww.central.server \
        --host 127.0.0.1 --port "${FLOWER_PORT}" \
        --protocol http --transport blob \
        --min-clients 1 --num-rounds "${NUM_ROUNDS}" --round-timeout 600 \
        --darl-port "${DARL_PORT}" --darl-settle \
        --num-samples "${NUM_WINDOWS}" --block-size "${BLOCK_SIZE}" \
        --state-dir "${arm_dir}/global_state" \
        --global-wire-dtype "${global_wire}" \
        --blob-root "${arm_dir}/blobs" \
        --blob-url "http://127.0.0.1:${BLOB_PORT}" \
        --run-id "${label}" \
        --server-learning-rate 0.7 --server-momentum 0.9 \
        --solo-momentum "${solo_mom}" \
        --max-outer-rel "${max_outer_rel}" \
        > "${arm_dir}/logs/aggregator.log" 2>&1 &
    local agg_pid=$!

    wait_health "${token}" \
        "http://127.0.0.1:${DARL_PORT}/health" \
        "http://127.0.0.1:${BLOB_PORT}/health" \
        "http://127.0.0.1:${FLOWER_PORT}/health"

    cd "${PWW_ROOT}"
    run_py -m torch.distributed.run \
        --nnodes=1 --nproc-per-node=1 \
        --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:${RDZV_PORT}" \
        --role rank --tee 3 \
        -m pww.titan.train \
        --job.config-file "${PWW_ROOT}/configs/titan/qwen3_0.6b_smoke.toml" \
        --job.dump_folder "${arm_dir}/dump" \
        --debug.seed "${SEED}" \
        --model.hf_assets_path "${TOKENIZER_DIR}" \
        --training.dataset_path "${SHARDS_DIR}" \
        --training.seq_len "${SEQ_LEN}" \
        --training.local_batch_size "${LOCAL_BATCH}" \
        --training.steps "${TOTAL_STEPS}" \
        --lr_scheduler.warmup_steps 5 \
        --lr_scheduler.decay_ratio 0.5 \
        --lr_scheduler.decay_type linear \
        --checkpoint.interval "${TOTAL_STEPS}" \
        --validation.dataset_path "${PWW_ROOT}/third_party/torchtitan/tests/assets/c4_test" \
        --validation.seq_len "${SEQ_LEN}" \
        --validation.local_batch_size "${LOCAL_BATCH}" \
        --validation.steps 2 \
        --darl.url "http://127.0.0.1:${DARL_PORT}" \
        --darl.site "gh200" \
        --darl.inner_steps "${INNER_STEPS}" \
        --darl.block_size "${BLOCK_SIZE}" \
        --darl.commit_policy "consumption" \
        --flower.enable \
        --flower.protocol http --flower.transport blob \
        --flower.wire_dtype "${delta_wire}" \
        --flower.inner_momentum_decay "${inner_decay}" \
        --flower.server_address "127.0.0.1:${FLOWER_PORT}" \
        > "${arm_dir}/logs/client.log" 2>&1

    wait "${agg_pid}" || true
    kill -TERM "${darl_pid}" "${blob_pid}" 2>/dev/null || true
    wait "${darl_pid}" "${blob_pid}" 2>/dev/null || true
    local t1
    t1="$(date +%s)"
    echo "${label} finished in $((t1 - t0))s"
}

run_centralized
run_fed_arm "arm_b_old_fed_bf16"    "0.9" "0.0" "1.0" "bfloat16" "bfloat16"
run_fed_arm "arm_c_fixed_fed_bf16"  "0.0" "0.5" "1.0" "bfloat16" "bfloat16"
run_fed_arm "arm_d_fixed_fed_int8"  "0.0" "0.5" "0.5" "int8"     "int8_delta"

echo ""
echo "=================================================================="
echo "  MATCHED-SEED A/B CONVERGENCE SUMMARY (Qwen3-0.6B, GH200, 50 steps)"
echo "=================================================================="
run_py - "${BENCH_DIR}" <<'PY'
import re, sys
from pathlib import Path

ansi = re.compile(r"\x1b\[[0-9;]*m")
root = Path(sys.argv[1])

def parse_central(arm_dir: Path):
    txt = ansi.sub("", (arm_dir / "logs/client.log").read_text(errors="replace"))
    evals = re.findall(r"validate step:\s*(\d+)\s+loss:\s*([0-9.]+)", txt)
    steps = re.findall(r"step:\s*(\d+)\s+loss:\s*([0-9.]+)", txt)
    return {
        "evals": [(int(s), float(l)) for s, l in evals],
        "final_step_loss": float(steps[-1][1]) if steps else float("nan"),
    }

def parse_fed(arm_dir: Path):
    agg = ansi.sub("", (arm_dir / "logs/aggregator.log").read_text(errors="replace"))
    cli = ansi.sub("", (arm_dir / "logs/client.log").read_text(errors="replace"))
    evals = [float(x) for x in re.findall(r"held-out loss ([0-9.]+)", agg)]
    trains = [float(x) for x in re.findall(r"Training loss ([0-9.]+)", agg)]
    drifts = [float(x) for x in re.findall(r"drift ([0-9.]+)", agg)]
    ups = [float(x) for x in re.findall(r"uploaded \S+delta\S+: ([0-9.]+) GiB", cli)]
    dns = [float(x) for x in re.findall(r"downloaded \S+(?:global|gdelta)\S+: ([0-9.]+) GiB", cli)]
    clips = re.findall(r"clipped (\d+)/(\d+) tensor", agg)
    return {
        "evals": list(zip([10, 20, 30, 40, 50], evals)),
        "trains": trains,
        "drifts": drifts,
        "up_gib": sum(ups) / max(1, len(ups)),
        "dn_gib": sum(dns) / max(1, len(dns)),
        "clips": clips,
    }

a = parse_central(root / "arm_a_centralized")
b = parse_fed(root / "arm_b_old_fed_bf16")
c = parse_fed(root / "arm_c_fixed_fed_bf16")
d = parse_fed(root / "arm_d_fixed_fed_int8")

def fmt_evals(pairs):
    return " -> ".join(f"{l:.4f}" for _, l in pairs)

print(f"Arm A (Centralized)        eval@10..50: {fmt_evals(a['evals'])}")
print(f"Arm B (Old Fed solo=0.9)   eval@10..50: {fmt_evals(b['evals'])}")
print(f"                           train/rd   : {' -> '.join(f'{x:.4f}' for x in b['trains'])}")
print(f"                           drift/rd   : {' -> '.join(f'{x:.3f}' for x in b['drifts'])}")
print(f"                           wire/rd    : up {b['up_gib']:.3f} + dn {b['dn_gib']:.3f} = {b['up_gib']+b['dn_gib']:.3f} GiB")
print(f"Arm C (Fixed Fed bf16)     eval@10..50: {fmt_evals(c['evals'])}")
print(f"                           train/rd   : {' -> '.join(f'{x:.4f}' for x in c['trains'])}")
print(f"                           drift/rd   : {' -> '.join(f'{x:.3f}' for x in c['drifts'])}")
print(f"                           clips      : {c['clips']}")
print(f"                           wire/rd    : up {c['up_gib']:.3f} + dn {c['dn_gib']:.3f} = {c['up_gib']+c['dn_gib']:.3f} GiB")
print(f"Arm D (Fixed Fed int8+0.5) eval@10..50: {fmt_evals(d['evals'])}")
print(f"                           train/rd   : {' -> '.join(f'{x:.4f}' for x in d['trains'])}")
print(f"                           drift/rd   : {' -> '.join(f'{x:.3f}' for x in d['drifts'])}")
print(f"                           clips      : {d['clips']}")
print(f"                           wire/rd    : up {d['up_gib']:.3f} + dn {d['dn_gib']:.3f} = {d['up_gib']+d['dn_gib']:.3f} GiB")
PY
