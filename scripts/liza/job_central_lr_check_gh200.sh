#!/bin/bash
#SBATCH --job-name=pww-gh200-cent-lr
#SBATCH --partition=tutti
#SBATCH --constraint=nvidia_grace
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# Centralized real-C4 LR check on GH200 (2,000 steps = 131.1M tokens, gb=32,
# warmup=100, LINEAR last-20% cooldown, AC=none + compile=true, rewound 512 val windows).
# Logs online to W&B project "pww-qwen-0.6b" and locally to Trackio.
set -euo pipefail

export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "${USER}" | cut -d: -f6)}"
PWW_ROOT="${PWW_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
SHARED_ROOT="${PWW_SHARED_ROOT:-/nfs/vast/projects/${USER}/ProjectWorldWide}"
PWW_SIF="${PWW_SIF:-${SHARED_ROOT}/containers/pww-titan-gh200-aarch64.sif}"

if [[ -r "${PWW_ROOT}/.pww_secrets.env" ]]; then
    # shellcheck disable=SC1091
    source "${PWW_ROOT}/.pww_secrets.env"
fi
export WANDB_PROJECT="pww-qwen-0.6b"
export WANDB_MODE="online"
export TRACKIO_PROJECT="pww-qwen-0.6b"

LR="${LR:-6.0e-4}"
LR_TAG="${LR_TAG:-lr6e4}"
TOKENIZER_DIR="${SHARED_ROOT}/data/tokenizers/tokenizer-128k"
SHARDS_DIR="${SHARED_ROOT}/data/c4-oellm128k-2048"
VAL_DIR="${SHARED_ROOT}/data/c4-validation"
STAMP="$(date +%Y%m%d-%H%M%S)"
LABEL="centralized-c4-2k-lin20-${LR_TAG}-${STAMP}"
RUN_DIR="${SHARED_ROOT}/runs/${LABEL}"
TRACKIO_DIR="${SHARED_ROOT}/trackio"
mkdir -p "${RUN_DIR}"/{darl,dump,logs,wandb} "${TRACKIO_DIR}" \
    "${SHARED_ROOT}/cache/huggingface" "${SHARED_ROOT}/cache/torch" \
    "${SHARED_ROOT}/cache/triton" "${SHARED_ROOT}/cache/torchinductor"

export PYTHONPATH="${PWW_ROOT}/src:${PWW_ROOT}/third_party/torchtitan${PYTHONPATH:+:${PYTHONPATH}}"
export APPTAINERENV_PYTHONPATH="${PYTHONPATH}"
export APPTAINERENV_HF_HOME="${SHARED_ROOT}/cache/huggingface"
export APPTAINERENV_TORCH_HOME="${SHARED_ROOT}/cache/torch"
export APPTAINERENV_TRITON_CACHE_DIR="${SHARED_ROOT}/cache/triton"
export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="${SHARED_ROOT}/cache/torchinductor"
export APPTAINERENV_TRACKIO_DIR="${TRACKIO_DIR}"
export APPTAINERENV_PYTORCH_ALLOC_CONF="expandable_segments:True"
export APPTAINERENV_WANDB_API_KEY="${WANDB_API_KEY:-}"
export APPTAINERENV_WANDB_BASE_URL="${WANDB_BASE_URL:-}"
export APPTAINERENV_WANDB_PROJECT="${WANDB_PROJECT}"
export APPTAINERENV_WANDB_MODE="${WANDB_MODE}"

run_py() {
    apptainer exec --nv --bind /nfs/vast "${PWW_SIF}" python3 "$@"
}

NUM_WINDOWS="$(run_py -c "import json; print(json.load(open('${SHARDS_DIR}/manifest.json'))['num_windows'])")"
read -r DARL_PORT RDZV_PORT < <(run_py -c '
import socket
s1, s2 = socket.socket(), socket.socket()
s1.bind(("127.0.0.1", 0)); s2.bind(("127.0.0.1", 0))
p1, p2 = s1.getsockname()[1], s2.getsockname()[1]
s1.close(); s2.close()
print(p1, p2)
')
TOKEN="$(run_py -c 'import secrets; print(secrets.token_urlsafe(18))')"
export DARL_TOKEN="${TOKEN}" APPTAINERENV_DARL_TOKEN="${TOKEN}"

echo "Label      : ${LABEL} (lr=${LR})"
echo "Run dir    : ${RUN_DIR}"
echo "W&B project: ${WANDB_PROJECT} (online) | Trackio: ${TRACKIO_DIR} (local)"

run_py -m pww.darl.server \
    --host 127.0.0.1 --port "${DARL_PORT}" \
    --num-samples "${NUM_WINDOWS}" --block-size 1024 --seed 42 \
    --state-dir "${RUN_DIR}/darl" > "${RUN_DIR}/logs/darl.log" 2>&1 &
DARL_PID=$!
trap 'kill "${DARL_PID}" 2>/dev/null || true' EXIT

for _ in $(seq 1 40); do
    if curl -sf -m 2 -H "X-DARL-Token: ${TOKEN}" "http://127.0.0.1:${DARL_PORT}/health" >/dev/null 2>&1; then
        break
    fi
    sleep 0.5
done

T0="$(date +%s)"
cd "${PWW_ROOT}"
APPTAINERENV_PWW_TRACKER="both" \
APPTAINERENV_WANDB_RUN_NAME="${LABEL}" \
APPTAINERENV_WANDB_DIR="${RUN_DIR}/wandb" \
APPTAINERENV_TRACKIO_PROJECT="${TRACKIO_PROJECT}" \
APPTAINERENV_TRACKIO_RUN_NAME="${LABEL}" \
run_py -m torch.distributed.run \
    --nnodes=1 --nproc-per-node=1 \
    --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:${RDZV_PORT}" \
    --role rank --tee 3 \
    -m pww.titan.train \
    --job.config-file "${PWW_ROOT}/configs/titan/qwen3_0.6b_c4_central.toml" \
    --job.dump_folder "${RUN_DIR}/dump" \
    --debug.seed 42 \
    --model.hf_assets_path "${TOKENIZER_DIR}" \
    --activation_checkpoint.mode none \
    --compile.enable \
    --optimizer.lr "${LR}" \
    --optimizer.weight_decay 0.1 \
    --lr_scheduler.warmup_steps 100 \
    --lr_scheduler.decay_ratio 0.2 \
    --lr_scheduler.decay_type linear \
    --lr_scheduler.min_lr_factor 0.01 \
    --training.dataset_path "${SHARDS_DIR}" \
    --training.seq_len 2048 \
    --training.local_batch_size 8 \
    --training.global_batch_size 32 \
    --training.steps 2000 \
    --metrics.log_freq 25 \
    --metrics.enable_wandb \
    --checkpoint.no-enable \
    --validation.enable \
    --validation.dataset c4_local \
    --validation.dataset_path "${VAL_DIR}" \
    --validation.seq_len 2048 \
    --validation.local_batch_size 8 \
    --validation.freq 100 \
    --validation.steps 64 \
    --titan.exclude-1d-weight-decay \
    --darl.url "http://127.0.0.1:${DARL_PORT}" \
    --darl.site central \
    --darl.inner_steps 100 \
    --darl.block_size 1024 \
    > "${RUN_DIR}/logs/train.log" 2>&1

echo "Finished ${LABEL} in $(($(date +%s) - T0))s"
run_py - "${RUN_DIR}/logs/train.log" <<'PY'
import math, re, sys
from pathlib import Path
ansi = re.compile(r"\x1b\[[0-9;]*m")
txt = ansi.sub("", Path(sys.argv[1]).read_text(errors="replace"))
for m in re.finditer(r"validate step:\s*(\d+)\s+loss:\s*([0-9.]+)", txt, re.I):
    s, v = int(m.group(1)), float(m.group(2))
    if s > 1:
        print(f"  step {s:4d}: loss={v:.4f}  PPL={math.exp(min(20, v)):.2f}")
PY
