#!/bin/bash
#SBATCH --job-name=pww-gh200-c4-2k
#SBATCH --partition=tutti
#SBATCH --constraint=nvidia_grace
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# Compiled 3-arm real-C4 benchmark on GH200 (2,000 steps = 131.1M tokens, H=100,
# gb=32, lr=4.5e-4, warmup=100, LINEAR last-20% cooldown, AC=none + torch.compile).
#
# Logs online to W&B project "pww-qwen-0.6b" AND locally to Trackio (NFS) via
# PWW_TRACKER=both:
#   Arm 1: centralized-c4-2k-lin20      (lbs=8, gb=32, inner_wd=0.1, excl1d=true)
#   Arm 2: v2-2site-c4-2k-lin20         (2 sites x lbs=8/gb=16, 20xH=100, outer_wd=0.1, int8/int8_delta)
#   Arm 3: v2-dclt-2site-c4-2k-lin20    (Arm 2 + QSR h0=100..250 + Jensen gauge lo=0.015/hi=0.06)
set -euo pipefail

export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "${USER}" | cut -d: -f6)}"
PWW_ROOT="${PWW_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
SHARED_ROOT="${PWW_SHARED_ROOT:-/nfs/vast/projects/${USER}/ProjectWorldWide}"
PWW_SIF="${PWW_SIF:-${SHARED_ROOT}/containers/pww-titan-gh200-aarch64.sif}"

# Load project-scoped W&B credentials (never echo secret values).
if [[ -r "${PWW_ROOT}/.pww_secrets.env" ]]; then
    # shellcheck disable=SC1091
    source "${PWW_ROOT}/.pww_secrets.env"
fi
export WANDB_PROJECT="pww-qwen-0.6b"
export WANDB_MODE="online"
export TRACKIO_PROJECT="pww-qwen-0.6b"

TOKENIZER_DIR="${SHARED_ROOT}/data/tokenizers/tokenizer-128k"
SHARDS_DIR="${SHARED_ROOT}/data/c4-oellm128k-2048"
VAL_DIR="${SHARED_ROOT}/data/c4-validation"
SEQ_LEN=2048
BLOCK_SIZE=1024
INNER_STEPS=100
NUM_ROUNDS=20
TOTAL_STEPS=2000
WARMUP_STEPS=100
SEED=42
STAMP="$(date +%Y%m%d-%H%M%S)"
BENCH_DIR="${SHARED_ROOT}/runs/real-c4-2k-3arm-gh200-${STAMP}"
TRACKIO_DIR="${SHARED_ROOT}/trackio"
mkdir -p "${BENCH_DIR}" "${TRACKIO_DIR}" \
    "${SHARED_ROOT}/cache/huggingface" \
    "${SHARED_ROOT}/cache/torch" \
    "${SHARED_ROOT}/cache/triton" \
    "${SHARED_ROOT}/cache/torchinductor"

export PYTHONPATH="${PWW_ROOT}/src:${PWW_ROOT}/third_party/torchtitan${PYTHONPATH:+:${PYTHONPATH}}"
export APPTAINERENV_PYTHONPATH="${PYTHONPATH}"
export HF_HOME="${SHARED_ROOT}/cache/huggingface"
export TORCH_HOME="${SHARED_ROOT}/cache/torch"
export TRITON_CACHE_DIR="${SHARED_ROOT}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${SHARED_ROOT}/cache/torchinductor"
export TRACKIO_DIR
export PYTORCH_ALLOC_CONF="expandable_segments:True"

export APPTAINERENV_HF_HOME="${HF_HOME}"
export APPTAINERENV_TORCH_HOME="${TORCH_HOME}"
export APPTAINERENV_TRITON_CACHE_DIR="${TRITON_CACHE_DIR}"
export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR}"
export APPTAINERENV_TRACKIO_DIR="${TRACKIO_DIR}"
export APPTAINERENV_PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF}"
export APPTAINERENV_WANDB_API_KEY="${WANDB_API_KEY:-}"
export APPTAINERENV_WANDB_BASE_URL="${WANDB_BASE_URL:-}"
export APPTAINERENV_WANDB_PROJECT="${WANDB_PROJECT}"
export APPTAINERENV_WANDB_MODE="${WANDB_MODE}"

run_py() {
    apptainer exec --nv --bind /nfs/vast "${PWW_SIF}" python3 "$@"
}

nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
NUM_WINDOWS="$(run_py -c "import json; print(json.load(open('${SHARDS_DIR}/manifest.json'))['num_windows'])")"
echo "Bench dir  : ${BENCH_DIR}"
echo "W&B project: ${WANDB_PROJECT} (base=${WANDB_BASE_URL:-default}, mode=${WANDB_MODE})"
echo "Trackio dir: ${TRACKIO_DIR} (project=${TRACKIO_PROJECT}, local only)"
echo "Corpus     : ${SHARDS_DIR} (${NUM_WINDOWS} windows, OpenEuroLLM 128k)"
echo "Validation : ${VAL_DIR} (c4_local, 512 held-out windows)"
echo "Schedule   : ${TOTAL_STEPS} steps (20xH=${INNER_STEPS}), gb=32, lr=4.5e-4, warmup=${WARMUP_STEPS}, linear last 20%, AC=none + compile=true"

if [[ -n "${WANDB_BASE_URL:-}" ]]; then
    wb_code="$(curl -sS -m 10 -o /dev/null -w '%{http_code}' "${WANDB_BASE_URL}/healthz" 2>/dev/null || echo 000)"
    echo "W&B egress : ${WANDB_BASE_URL}/healthz -> HTTP ${wb_code}"
fi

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
            echo "ERROR: endpoint failed health check: ${endpoint}" >&2
            return 1
        fi
    done
}

# =========================================================================
# Arm 1: Compiled Centralized Baseline on Real C4 (2,000 steps, gb=32)
# =========================================================================
run_centralized() {
    local label="centralized-c4-2k-lin20-${STAMP}"
    local arm_dir="${BENCH_DIR}/arm1_centralized"
    mkdir -p "${arm_dir}"/{darl,dump,logs,wandb}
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
    APPTAINERENV_PWW_TRACKER="both" \
    APPTAINERENV_WANDB_RUN_NAME="${label}" \
    APPTAINERENV_WANDB_DIR="${arm_dir}/wandb" \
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
        --activation_checkpoint.mode none \
        --compile.enable \
        --optimizer.lr 4.5e-4 \
        --optimizer.weight_decay 0.1 \
        --lr_scheduler.warmup_steps "${WARMUP_STEPS}" \
        --lr_scheduler.decay_ratio 0.2 \
        --lr_scheduler.decay_type linear \
        --lr_scheduler.min_lr_factor 0.01 \
        --training.dataset_path "${SHARDS_DIR}" \
        --training.seq_len "${SEQ_LEN}" \
        --training.local_batch_size 8 \
        --training.global_batch_size 32 \
        --training.steps "${TOTAL_STEPS}" \
        --metrics.log_freq 25 \
        --metrics.enable_wandb \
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
        --darl.site central \
        --darl.inner_steps "${INNER_STEPS}" \
        --darl.block_size "${BLOCK_SIZE}" \
        > "${arm_dir}/logs/train.log" 2>&1

    kill "${darl_pid}" 2>/dev/null || true
    wait "${darl_pid}" 2>/dev/null || true
    echo "Arm 1 finished in $(($(date +%s) - t0))s"
}

# =========================================================================
# Arms 2 & 3: Compiled 2-Site DiLoCo v2 / DCLT v2 on Real C4 (2,000 steps)
# =========================================================================
run_2site_arm() {
    local arm_dir="$1"
    local label="$2"
    local mode="$3"          # diloco | dclt
    local max_rounds="$4"

    mkdir -p "${arm_dir}"/{darl,blobs,global_state,dump_a,dump_b,logs,wandb}
    read -r DARL_PORT BLOB_PORT FLWR_PORT RDZV_A RDZV_B < <(pick_ports)
    local token
    token="$(run_py -c 'import secrets; print(secrets.token_urlsafe(18))')"
    export DARL_TOKEN="${token}" APPTAINERENV_DARL_TOKEN="${token}"

    local dclt_args=()
    if [[ "${mode}" == "dclt" ]]; then
        dclt_args=(
            --qsr-h0 "${INNER_STEPS}"
            --qsr-max 250
            --qsr-warmup-steps "${WARMUP_STEPS}"
            --jensen-lo 0.015
            --jensen-hi 0.06
            --jensen-warmup-rounds 3
            --pure-eval-every 0
        )
    fi

    echo ""
    echo "================ ${label} (mode=${mode}, max_rounds=${max_rounds}) ================"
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
    wait_health "${token}" \
        "http://127.0.0.1:${DARL_PORT}/health" \
        "http://127.0.0.1:${BLOB_PORT}/health"

    # Central aggregator logs to BOTH W&B online (pww-qwen-0.6b) and local Trackio.
    APPTAINERENV_PWW_TRACKER="both" \
    APPTAINERENV_WANDB_DIR="${arm_dir}/wandb" \
    APPTAINERENV_TRACKIO_PROJECT="${TRACKIO_PROJECT}" \
    APPTAINERENV_TRACKIO_RUN_NAME="${label}" \
    run_py -m pww.central.server \
        --host 127.0.0.1 --port "${FLWR_PORT}" \
        --protocol http --transport blob \
        --blob-root "${arm_dir}/blobs" \
        --blob-url "http://127.0.0.1:${BLOB_PORT}" \
        --state-dir "${arm_dir}/global_state" \
        --run-id "${label}" \
        --storage-dtype float32 \
        --global-wire-dtype int8_delta \
        --num-rounds "${max_rounds}" \
        --min-clients 2 \
        --round-timeout 900 \
        --server-learning-rate 0.7 \
        --server-momentum 0.9 \
        --solo-momentum 0.0 \
        --momentum-warmup-rounds 3 \
        --max-outer-rel 0.5 \
        --outer-weight-decay 0.1 \
        --keep-rounds 2 \
        --darl-port "${DARL_PORT}" \
        --darl-settle \
        --tracker both \
        --wandb-project "${WANDB_PROJECT}" \
        --wandb-run-name "${label}" \
        "${dclt_args[@]}" \
        > "${arm_dir}/logs/aggregator.log" 2>&1 &
    local srv_pid=$!
    wait_health "${token}" "http://127.0.0.1:${FLWR_PORT}/health"

    launch_site() {
        local site_id="$1"
        local rdzv_port="$2"
        local dump_dir="$3"
        local seed_val="$4"
        local log_file="$5"
        cd "${PWW_ROOT}"
        APPTAINERENV_PWW_TRACKER="none" \
        APPTAINERENV_WANDB_MODE="disabled" \
        run_py -m torch.distributed.run \
            --nnodes=1 --nproc-per-node=1 \
            --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:${rdzv_port}" \
            --role rank --tee 3 \
            -m pww.titan.train \
            --job.config-file "${PWW_ROOT}/configs/titan/qwen3_0.6b_c4_diloco_v2.toml" \
            --job.dump_folder "${dump_dir}" \
            --debug.seed "${seed_val}" \
            --model.hf_assets_path "${TOKENIZER_DIR}" \
            --activation_checkpoint.mode none \
            --compile.enable \
            --optimizer.lr 4.5e-4 \
            --optimizer.weight_decay 0.0 \
            --lr_scheduler.warmup_steps "${WARMUP_STEPS}" \
            --lr_scheduler.decay_ratio 0.2 \
            --lr_scheduler.decay_type linear \
            --lr_scheduler.min_lr_factor 0.01 \
            --training.dataset_path "${SHARDS_DIR}" \
            --training.seq_len "${SEQ_LEN}" \
            --training.local_batch_size 8 \
            --training.global_batch_size 16 \
            --training.steps "${TOTAL_STEPS}" \
            --metrics.log_freq 50 \
            --metrics.no-enable_wandb \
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
            --darl.site "${site_id}" \
            --darl.inner_steps "${INNER_STEPS}" \
            --darl.block_size "${BLOCK_SIZE}" \
            --darl.commit_policy "consumption" \
            --flower.enable \
            --flower.server_address "127.0.0.1:${FLWR_PORT}" \
            --flower.transport blob \
            --flower.protocol http \
            --flower.wire_dtype int8 \
            --flower.inner_momentum_decay 0.5 \
            --flower.rejoin_warmup_steps 10 \
            > "${log_file}" 2>&1
    }

    launch_site "gh200-a" "${RDZV_A}" "${arm_dir}/dump_a" "42"  "${arm_dir}/logs/site_a.log" &
    local pid_a=$!
    launch_site "gh200-b" "${RDZV_B}" "${arm_dir}/dump_b" "137" "${arm_dir}/logs/site_b.log" &
    local pid_b=$!

    local rc_a=0 rc_b=0 rc_srv=0
    if [[ "${mode}" == "diloco" ]]; then
        wait "${srv_pid}" || rc_srv=$?
        wait "${pid_a}" || rc_a=$?
        wait "${pid_b}" || rc_b=$?
    else
        # DCLT has dynamic H, so clients finish when reaching training.steps=2000;
        # wait for both sites, let server finish final merge/eval, then SIGINT cleanly.
        wait "${pid_a}" || rc_a=$?
        wait "${pid_b}" || rc_b=$?
        sleep 12
        if kill -0 "${srv_pid}" 2>/dev/null; then
            kill -INT "${srv_pid}" 2>/dev/null || true
        fi
        wait "${srv_pid}" 2>/dev/null || rc_srv=$?
    fi

    curl -sf -H "X-DARL-Token: ${token}" "http://127.0.0.1:${DARL_PORT}/status" \
        > "${arm_dir}/logs/darl_status.json" 2>/dev/null || true
    kill "${blob_pid}" "${darl_pid}" 2>/dev/null || true
    wait "${blob_pid}" "${darl_pid}" 2>/dev/null || true

    echo "${label} finished in $(($(date +%s) - t0))s (rc: srv=${rc_srv} a=${rc_a} b=${rc_b})"
}

if [[ -n "${ARM1_LOG:-}" && -r "${ARM1_LOG}" ]]; then
    echo ""
    echo "================ ARM 1: reusing completed log ${ARM1_LOG} ================"
    mkdir -p "${BENCH_DIR}/arm1_centralized/logs"
    ln -sf "${ARM1_LOG}" "${BENCH_DIR}/arm1_centralized/logs/train.log"
else
    run_centralized
fi
run_2site_arm "${BENCH_DIR}/arm2_v2_2site" "v2-2site-c4-2k-lin20-${STAMP}" "diloco" "${NUM_ROUNDS}"
run_2site_arm "${BENCH_DIR}/arm3_v2_dclt"  "v2-dclt-2site-c4-2k-lin20-${STAMP}" "dclt" 28

# =========================================================================
# Final Summary Table (Real C4 Held-Out Perplexity)
# =========================================================================
run_py - "${BENCH_DIR}" <<'PY'
import math, re, sys
from pathlib import Path

bench = Path(sys.argv[1])

def parse_central(log_path: Path) -> dict[int, float]:
    out = {}
    for line in log_path.read_text(errors="replace").splitlines():
        m = re.search(r"validate step:\s*(\d+)\s+loss:\s*([0-9.]+)", line, re.I)
        if m:
            s = int(m.group(1))
            if s > 1:
                out[s] = float(m.group(2))
    return out

def parse_agg(log_path: Path):
    evals = {}
    step = 0
    clusters = {}
    tot_tok = 0
    h_sched = []
    jensen = []
    for line in log_path.read_text(errors="replace").splitlines():
        m_step = re.search(r"global_step=(\d+)", line)
        if m_step:
            step = int(m_step.group(1))
        m_ev = re.search(r"Eval loss\s+([0-9.]+)\s+\(ppl\s+([0-9.]+)\)", line)
        if m_ev:
            evals[step] = float(m_ev.group(1))
        m_cl = re.search(r"cluster\(s\)\s+\[([^\]]+)\].*?\|\s+([\d,]+)\s+total tokens", line)
        if m_cl:
            for c in [x.strip() for x in m_cl.group(1).split(",")]:
                clusters[c] = clusters.get(c, 0) + 1
            tot_tok = int(m_cl.group(2).replace(",", ""))
        m_h = re.search(r"H=(\d+)", line)
        if "QSR" in line and m_h:
            h_sched.append(int(m_h.group(1)))
        m_j = re.search(r"Jensen gauge:.*?gap\s+([+-]?[0-9.]+)", line)
        if m_j:
            jensen.append(float(m_j.group(1)))
    return evals, clusters, tot_tok, h_sched, jensen

def blob_wire_gib(log_path: Path) -> float:
    total_b = 0
    n_put = 0
    for line in log_path.read_text(errors="replace").splitlines():
        m = re.search(r"\"(PUT|GET) /blobs/[^\"]+\" 20[01] (\d+)", line)
        if m:
            total_b += int(m.group(2))
            if m.group(1) == "PUT":
                n_put += 1
    rounds = max(1, n_put // 2)
    return (total_b / (1024**3)) / rounds

c_eval = parse_central(bench / "arm1_centralized/logs/train.log")
v2_eval, v2_cl, v2_tok, _, _ = parse_agg(bench / "arm2_v2_2site/logs/aggregator.log")
dc_eval, dc_cl, dc_tok, dc_h, dc_j = parse_agg(bench / "arm3_v2_dclt/logs/aggregator.log")

print("\n================================================================================")
print("  REAL C4 2,000-STEP HELD-OUT PERPLEXITY SUMMARY (512 val windows, compiled)")
print("================================================================================")
print(f"{'Step':>5} | {'Centralized PPL (loss)':<24} | {'V2 2-Site PPL (loss)':<24} | {'V2 DCLT 2-Site PPL (loss)'}")
print("-" * 88)
all_steps = sorted(set(c_eval) | set(v2_eval) | set(dc_eval))
for s in all_steps:
    def fmt(d):
        if s not in d:
            return "-"
        v = d[s]
        return f"{math.exp(min(20, v)):7.2f} ({v:.4f})"
    print(f"{s:>5} | {fmt(c_eval):<24} | {fmt(v2_eval):<24} | {fmt(dc_eval)}")

print("")
print(f"V2 2-Site : clusters={v2_cl} tok={v2_tok:,} wire={blob_wire_gib(bench / 'arm2_v2_2site/logs/blobstore.log'):.3f} GiB/rd")
print(f"V2 DCLT   : clusters={dc_cl} tok={dc_tok:,} wire={blob_wire_gib(bench / 'arm3_v2_dclt/logs/blobstore.log'):.3f} GiB/rd")
if dc_j:
    print(f"DCLT Jensen gaps ({len(dc_j)} rounds): min={min(dc_j):+.4f} max={max(dc_j):+.4f} last={dc_j[-1]:+.4f}")
PY
