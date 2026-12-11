#!/bin/bash
#SBATCH --job-name=pww-gh200-real-c4
#SBATCH --partition=tutti
#SBATCH --constraint=nvidia_grace
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# Real C4 (5.65B token corpus, OpenEuroLLM 128k, 2,756,597 windows) + true held-out
# c4-validation (512 windows) 3-arm comparison on GH200 (j21n14).
#
# All 3 arms run identical 500 steps (10 rounds x H=50, global batch=32 = 65,536 tok/step,
# 32.8M real C4 tokens, lr=4.5e-4, warmup=50, LINEAR decay over last 20% to 0.01x) and
# log directly to Trackio (project: pww-gh200-real-c4-v2):
#   Arm 1: centralized-c4-500-lin20  (flower=off, lbs=8, gbs=32, inner_wd=0.1, excl_1d=true)
#   Arm 2: old-2site-c4-500-lin20    (min_clients=2, lbs=4/gbs=16 x2, solo_mom=0.9, inner_wd=0.1, bf16)
#   Arm 3: v2-2site-c4-500-lin20     (min_clients=2, lbs=4/gbs=16 x2, solo_mom=0.0, mom_warm=2,
#                                     clip=0.5, outer_wd=0.1, inner_wd=0.0, inner_decay=0.5,
#                                     rejoin=10, int8/int8_delta)
set -euo pipefail

export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "${USER}" | cut -d: -f6)}"
PWW_ROOT="${PWW_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
SHARED_ROOT="${PWW_SHARED_ROOT:-/nfs/vast/projects/${USER}/ProjectWorldWide}"
PWW_SIF="${PWW_SIF:-${SHARED_ROOT}/containers/pww-titan-gh200-aarch64.sif}"

TOKENIZER_DIR="${SHARED_ROOT}/data/tokenizers/tokenizer-128k"
SHARDS_DIR="${SHARED_ROOT}/data/c4-oellm128k-2048"
VAL_DIR="${SHARED_ROOT}/data/c4-validation"
SEQ_LEN=2048
BLOCK_SIZE=1024
INNER_STEPS=50
NUM_ROUNDS=10
TOTAL_STEPS=500
SEED=42
STAMP="$(date +%Y%m%d-%H%M%S)"
BENCH_DIR="${SHARED_ROOT}/runs/real-c4-2site-gh200-${STAMP}"
TRACKIO_DIR="${SHARED_ROOT}/trackio"
TRACKIO_PROJECT="${TRACKIO_PROJECT:-pww-gh200-real-c4-v2}"
mkdir -p "${BENCH_DIR}" "${TRACKIO_DIR}" "${SHARED_ROOT}/cache/huggingface" "${SHARED_ROOT}/cache/torch" "${SHARED_ROOT}/cache/triton"

export PYTHONPATH="${PWW_ROOT}/src:${PWW_ROOT}/third_party/torchtitan${PYTHONPATH:+:${PYTHONPATH}}"
export APPTAINERENV_PYTHONPATH="${PYTHONPATH}"
export HF_HOME="${SHARED_ROOT}/cache/huggingface"
export TORCH_HOME="${SHARED_ROOT}/cache/torch"
export TRITON_CACHE_DIR="${SHARED_ROOT}/cache/triton"
export TRACKIO_DIR
export APPTAINERENV_HF_HOME="${HF_HOME}"
export APPTAINERENV_TORCH_HOME="${TORCH_HOME}"
export APPTAINERENV_TRITON_CACHE_DIR="${TRITON_CACHE_DIR}"
export APPTAINERENV_TRACKIO_DIR="${TRACKIO_DIR}"

run_py() {
    apptainer exec --nv --bind /nfs/vast "${PWW_SIF}" python3 "$@"
}

nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
NUM_WINDOWS="$(run_py -c "import json; print(json.load(open('${SHARDS_DIR}/manifest.json'))['num_windows'])")"
echo "Bench dir  : ${BENCH_DIR}"
echo "Trackio dir: ${TRACKIO_DIR} (project=${TRACKIO_PROJECT})"
echo "Corpus     : ${SHARDS_DIR} (${NUM_WINDOWS} windows, OpenEuroLLM 128k)"
echo "Validation : ${VAL_DIR} (c4_local, 512 held-out windows)"
echo "Schedule   : ${TOTAL_STEPS} steps (${NUM_ROUNDS}xH=${INNER_STEPS}), gb=32, lr=4.5e-4, linear last 20%"

pick_ports() {
    run_py -c '
import socket
socks, ports = [], []
for _ in range(5):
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
# Arm 1: Centralized Baseline on Real C4 (gb=32, 500 steps, linear 20%)
# =========================================================================
run_centralized() {
    local label="centralized-c4-500-lin20-${STAMP}"
    local arm_dir="${BENCH_DIR}/arm1_centralized"
    mkdir -p "${arm_dir}"/{darl,dump,logs}
    read -r DARL_PORT _ _ RDZV_PORT _ < <(pick_ports)
    local token
    token="$(run_py -c 'import secrets; print(secrets.token_urlsafe(18))')"
    export DARL_TOKEN="${token}" APPTAINERENV_DARL_TOKEN="${token}"

    echo ""
    echo "================ ARM 1: ${label} ================"
    local t0
    t0="$(date +%s)"
    run_py -m pww.darl.server \
        --host 127.0.0.1 --port "${DARL_PORT}" \
        --num-samples "${NUM_WINDOWS}" --block-size "${BLOCK_SIZE}" --seed 42 \
        --state-dir "${arm_dir}/darl" > "${arm_dir}/logs/darl.log" 2>&1 &
    local darl_pid=$!
    wait_health "${token}" "http://127.0.0.1:${DARL_PORT}/health"

    cd "${PWW_ROOT}"
    APPTAINERENV_PWW_TRACKER="trackio" \
    APPTAINERENV_TRACKIO_PROJECT="${TRACKIO_PROJECT}" \
    APPTAINERENV_TRACKIO_RUN_NAME="${label}" \
    run_py -m torch.distributed.run \
        --nnodes=1 --nproc-per-node=1 \
        --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:${RDZV_PORT}" \
        --role rank --tee 3 \
        -m pww.titan.train \
        --job.config-file "${PWW_ROOT}/configs/titan/qwen3_0.6b_c4_central.toml" \
        --job.dump_folder "${arm_dir}/dump" \
        --debug.seed "${SEED}" \
        --model.hf_assets_path "${TOKENIZER_DIR}" \
        --optimizer.lr 4.5e-4 \
        --optimizer.weight_decay 0.1 \
        --lr_scheduler.warmup_steps 50 \
        --lr_scheduler.decay_ratio 0.2 \
        --lr_scheduler.decay_type linear \
        --lr_scheduler.min_lr_factor 0.01 \
        --training.dataset_path "${SHARDS_DIR}" \
        --training.seq_len "${SEQ_LEN}" \
        --training.local_batch_size 8 \
        --training.global_batch_size 32 \
        --training.steps "${TOTAL_STEPS}" \
        --metrics.log_freq 10 \
        --checkpoint.no-enable \
        --validation.enable \
        --validation.dataset c4_local \
        --validation.dataset_path "${VAL_DIR}" \
        --validation.seq_len "${SEQ_LEN}" \
        --validation.local_batch_size 8 \
        --validation.freq "${INNER_STEPS}" \
        --validation.steps 64 \
        --titan.exclude-1d-weight-decay \
        --darl.url "http://127.0.0.1:${DARL_PORT}" \
        --darl.site "gh200-central" \
        --darl.inner_steps "${INNER_STEPS}" \
        --darl.block_size "${BLOCK_SIZE}" \
        --darl.commit_policy "consumption" \
        > "${arm_dir}/logs/client.log" 2>&1

    kill -TERM "${darl_pid}" 2>/dev/null || true
    wait "${darl_pid}" 2>/dev/null || true
    echo "Arm 1 finished in $(( $(date +%s) - t0 ))s"
}

# =========================================================================
# True 2-Site Runner on Real C4 (gh200-a + gh200-b, 16 seqs/site -> gb=32)
# =========================================================================
run_2site_arm() {
    local dir_name="$1"
    local run_name="$2"
    local solo_mom="$3"
    local mom_warmup="$4"
    local max_outer_rel="$5"
    local outer_wd="$6"
    local inner_wd="$7"
    local excl_1d="$8"
    local inner_decay="$9"
    local rejoin_warm="${10}"
    local delta_wire="${11}"
    local global_wire="${12}"

    local arm_dir="${BENCH_DIR}/${dir_name}"
    mkdir -p "${arm_dir}"/{darl,blobs,global_state,dump_a,dump_b,logs}
    read -r DARL_PORT BLOB_PORT FLOWER_PORT RDZV_A RDZV_B < <(pick_ports)
    local token
    token="$(run_py -c 'import secrets; print(secrets.token_urlsafe(18))')"
    export DARL_TOKEN="${token}" APPTAINERENV_DARL_TOKEN="${token}"

    echo ""
    echo "================ ${run_name} (2 SITES ON REAL C4) ================"
    echo "  solo_mom=${solo_mom} warm=${mom_warmup} clip=${max_outer_rel} owd=${outer_wd} iwd=${inner_wd} excl1d=${excl_1d} decay=${inner_decay} rejoin=${rejoin_warm} wire=${delta_wire}/${global_wire}"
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
        --min-clients 2 --num-rounds "${NUM_ROUNDS}" --round-timeout 900 \
        --darl-port "${DARL_PORT}" --darl-settle \
        --num-samples "${NUM_WINDOWS}" --block-size "${BLOCK_SIZE}" \
        --state-dir "${arm_dir}/global_state" \
        --global-wire-dtype "${global_wire}" \
        --blob-root "${arm_dir}/blobs" \
        --blob-url "http://127.0.0.1:${BLOB_PORT}" \
        --run-id "${dir_name}" \
        --server-learning-rate 0.7 --server-momentum 0.9 \
        --solo-momentum "${solo_mom}" \
        --momentum-warmup-rounds "${mom_warmup}" \
        --max-outer-rel "${max_outer_rel}" \
        --outer-weight-decay "${outer_wd}" \
        --tracker trackio \
        --wandb-project "${TRACKIO_PROJECT}" \
        --wandb-run-name "${run_name}" \
        > "${arm_dir}/logs/aggregator.log" 2>&1 &
    local agg_pid=$!

    wait_health "${token}" \
        "http://127.0.0.1:${DARL_PORT}/health" \
        "http://127.0.0.1:${BLOB_PORT}/health" \
        "http://127.0.0.1:${FLOWER_PORT}/health"

    local excl_flag="--titan.no-exclude-1d-weight-decay"
    if [[ "${excl_1d}" == "true" ]]; then
        excl_flag="--titan.exclude-1d-weight-decay"
    fi

    launch_site() {
        local site_id="$1"
        local dump_dir="$2"
        local rdzv_port="$3"
        local seed_val="$4"
        local log_file="$5"
        cd "${PWW_ROOT}"
        APPTAINERENV_PWW_TRACKER="none" \
        run_py -m torch.distributed.run \
            --nnodes=1 --nproc-per-node=1 \
            --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:${rdzv_port}" \
            --role rank --tee 3 \
            -m pww.titan.train \
            --job.config-file "${PWW_ROOT}/configs/titan/qwen3_0.6b_c4_diloco_v2.toml" \
            --job.dump_folder "${dump_dir}" \
            --debug.seed "${seed_val}" \
            --model.hf_assets_path "${TOKENIZER_DIR}" \
            --optimizer.lr 4.5e-4 \
            --optimizer.weight_decay "${inner_wd}" \
            --lr_scheduler.warmup_steps 50 \
            --lr_scheduler.decay_ratio 0.2 \
            --lr_scheduler.decay_type linear \
            --lr_scheduler.min_lr_factor 0.01 \
            --training.dataset_path "${SHARDS_DIR}" \
            --training.seq_len "${SEQ_LEN}" \
            --training.local_batch_size 4 \
            --training.global_batch_size 16 \
            --training.steps "${TOTAL_STEPS}" \
            --metrics.log_freq 10 \
            --checkpoint.no-enable \
            --validation.enable \
            --validation.dataset c4_local \
            --validation.dataset_path "${VAL_DIR}" \
            --validation.seq_len "${SEQ_LEN}" \
            --validation.local_batch_size 4 \
            --validation.steps 128 \
            "${excl_flag}" \
            --darl.url "http://127.0.0.1:${DARL_PORT}" \
            --darl.site "${site_id}" \
            --darl.inner_steps "${INNER_STEPS}" \
            --darl.block_size "${BLOCK_SIZE}" \
            --darl.commit_policy "consumption" \
            --flower.enable \
            --flower.protocol http --flower.transport blob \
            --flower.wire_dtype "${delta_wire}" \
            --flower.inner_momentum_decay "${inner_decay}" \
            --flower.rejoin_warmup_steps "${rejoin_warm}" \
            --flower.server_address "127.0.0.1:${FLOWER_PORT}" \
            > "${log_file}" 2>&1
    }

    launch_site "gh200-a" "${arm_dir}/dump_a" "${RDZV_A}" "42"  "${arm_dir}/logs/site_a.log" &
    local pid_a=$!
    launch_site "gh200-b" "${arm_dir}/dump_b" "${RDZV_B}" "137" "${arm_dir}/logs/site_b.log" &
    local pid_b=$!

    wait "${pid_a}" || echo "WARN: site_a exited non-zero"
    wait "${pid_b}" || echo "WARN: site_b exited non-zero"
    wait "${agg_pid}" || true

    curl -sf -H "X-DARL-Token: ${token}" "http://127.0.0.1:${DARL_PORT}/status" \
        > "${arm_dir}/logs/darl_status.json" || true

    kill -TERM "${darl_pid}" "${blob_pid}" 2>/dev/null || true
    wait "${darl_pid}" "${blob_pid}" 2>/dev/null || true
    echo "${run_name} finished in $(( $(date +%s) - t0 ))s"
}

run_centralized
run_2site_arm "arm2_old_2site" "old-2site-c4-500-lin20-${STAMP}" "0.9" "0" "0.0" "0.0" "0.1" "false" "1.0" "0"  "bfloat16" "bfloat16"
run_2site_arm "arm3_v2_2site"  "v2-2site-c4-500-lin20-${STAMP}"  "0.0" "2" "0.5" "0.1" "0.0" "true"  "0.5" "10" "int8"     "int8_delta"

echo ""
echo "=================================================================="
echo "  REAL C4 HELD-OUT PERPLEXITY SUMMARY (500 steps, 512 val windows)"
echo "=================================================================="
run_py - "${BENCH_DIR}" "${TRACKIO_DIR}" <<'PY'
import json, math, re, sys
from pathlib import Path

ansi = re.compile(r"\x1b\[[0-9;]*m")
root = Path(sys.argv[1])
trackio_dir = Path(sys.argv[2])

def parse_central(arm_dir: Path):
    txt = ansi.sub("", (arm_dir / "logs/client.log").read_text(errors="replace"))
    evals = [(int(s), float(l)) for s, l in re.findall(r"validate step:\s*(\d+)\s+loss:\s*([0-9.]+)", txt)]
    return [(s, l, math.exp(min(20.0, l))) for s, l in evals if s % 50 == 0]

def parse_2site(arm_dir: Path):
    agg = ansi.sub("", (arm_dir / "logs/aggregator.log").read_text(errors="replace"))
    sa = ansi.sub("", (arm_dir / "logs/site_a.log").read_text(errors="replace"))
    sb = ansi.sub("", (arm_dir / "logs/site_b.log").read_text(errors="replace"))
    evals = [float(x) for x in re.findall(r"held-out loss ([0-9.]+)", agg)]
    ppls = [math.exp(min(20.0, x)) for x in evals]
    trains = [float(x) for x in re.findall(r"Training loss ([0-9.]+)", agg)]
    drifts = [float(x) for x in re.findall(r"drift ([0-9.]+)", agg)]
    ups = [float(x) for x in re.findall(r"uploaded \S+delta\S+: ([0-9.]+) GiB", sa + "\n" + sb)]
    dns = [float(x) for x in re.findall(r"downloaded \S+(?:global|gdelta)\S+: ([0-9.]+) GiB", sa + "\n" + sb)]
    meta = json.loads((arm_dir / "global_state/meta.json").read_text()) if (arm_dir / "global_state/meta.json").is_file() else {}
    return {
        "evals": evals, "ppls": ppls, "trains": trains, "drifts": drifts,
        "up": sum(ups) / max(1, len(ups)), "dn": sum(dns) / max(1, len(dns)),
        "meta_step": meta.get("global_step"), "meta_tok": meta.get("total_tokens", 0),
        "clusters": {k: v.get("rounds_contributed") for k, v in (meta.get("clusters") or {}).items()},
    }

a1 = parse_central(root / "arm1_centralized")
a2 = parse_2site(root / "arm2_old_2site")
a3 = parse_2site(root / "arm3_v2_2site")

print("Step |  Centralized PPL (loss)  |  Old 2-Site PPL (loss)   |  V2 2-Site PPL (loss)")
print("-----+--------------------------+--------------------------+-------------------------")
for i in range(10):
    st = (i + 1) * 50
    c_str = f"{a1[i][2]:7.2f} ({a1[i][1]:.4f})" if i < len(a1) else "    -           "
    o_str = f"{a2['ppls'][i]:7.2f} ({a2['evals'][i]:.4f})" if i < len(a2['evals']) else "    -           "
    v_str = f"{a3['ppls'][i]:7.2f} ({a3['evals'][i]:.4f})" if i < len(a3['evals']) else "    -           "
    print(f"{st:4d} | {c_str:24s} | {o_str:24s} | {v_str:24s}")

print(f"\nOld 2-Site: clusters={a2['clusters']} tok={a2['meta_tok']:,} wire={a2['up']+a2['dn']:.3f} GiB/rd")
print(f"V2  2-Site: clusters={a3['clusters']} tok={a3['meta_tok']:,} wire={a3['up']+a3['dn']:.3f} GiB/rd")
PY
