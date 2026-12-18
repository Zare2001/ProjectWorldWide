#!/bin/bash
#SBATCH --job-name=pww-l40s-titan
#SBATCH --partition=tutti
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# torchtitan (Qwen3 0.6B DiLoCo v2) + DARL + central FedMom on SURF Liza j20n3, 4 x L40S.
#
# Usage:
#   mkdir -p logs
#   DARL_TOKEN=... CENTRAL_IP=145.38.206.143 sbatch scripts/liza/job_titan_diloco_l40s.sh
#
# For a run longer than the 4 h tutti limit use scripts/liza/start_l40s_lane.sh,
# which chains this script (the #SBATCH lines below then do not apply).
#
# Runs FSDP over 4 ranks with AC=none + torch.compile (calibrated at 101.9K tok/s,
# 35.0 GiB/rank, lbs=8, seq_len=2048; job 279723, 86% of 4 x the 1-GPU rate). All large caches, checkpoints, and Trackio
# data live under /nfs/vast/projects/$USER/ProjectWorldWide to keep $HOME clean.
set -euo pipefail

export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "${USER}" | cut -d: -f6)}"
PWW_ROOT="${PWW_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
SHARED_ROOT="${PWW_SHARED_ROOT:-/nfs/vast/projects/${USER}/ProjectWorldWide}"
# Liza has no sites/<site>.sh, so env.sh (sourced again inside the container by
# run_train.sh) falls back to sites/central.sh and its VM scratch path, which is
# read-only here. Point every derived dir (HF/torch/triton caches, tmp) at VAST.
export PWW_SCRATCH="${PWW_SCRATCH:-${SHARED_ROOT}}"
# Group-writable outputs, so either collaborator's link can resume the other's files
# when SHARED_ROOT is shared through a common group (setgid dirs carry the group).
umask 002
PWW_SIF="${PWW_SIF:-${SHARED_ROOT}/containers/pww-titan-x86_64.sif}"

CENTRAL_IP="${CENTRAL_IP:-145.38.206.143}"
PWW_DARL_PORT="${PWW_DARL_PORT:-29510}"
CONFIG="${CONFIG:-${PWW_ROOT}/configs/titan/qwen3_0.6b_c4_diloco_v2_28b.toml}"
TOKENIZER="${TOKENIZER:-${SHARED_ROOT}/data/tokenizers/tokenizer-128k}"
SHARDS="${SHARDS:-${SHARED_ROOT}/data/c4-oellm128k-2048}"
VAL_DIR="${VAL_DIR:-${SHARED_ROOT}/data/c4-validation}"
SITE_NAME="${SITE_NAME:-l40s}"
REPLICA="${REPLICA:-}"

export PWW_DUMP="${PWW_DUMP:-${SHARED_ROOT}/outputs/qwen3-0.6b-c4-diloco-v2-28b-l40s}"
export TRACKIO_DIR="${TRACKIO_DIR:-${SHARED_ROOT}/trackio}"
export PWW_TRACKER="${PWW_TRACKER:-trackio}"
export HF_HOME="${SHARED_ROOT}/cache/huggingface"
export TORCH_HOME="${SHARED_ROOT}/cache/torch"
export TRITON_CACHE_DIR="${SHARED_ROOT}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${SHARED_ROOT}/cache/torchinductor"

mkdir -p "${PWW_DUMP}" "${TRACKIO_DIR}" "${HF_HOME}" "${TORCH_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"

for required in "${PWW_SIF}" "${CONFIG}" "${TOKENIZER}/tokenizer.json" "${SHARDS}"; do
    [[ -e "${required}" ]] || { echo "ERROR: missing ${required}" >&2; exit 1; }
done

if [[ -z "${DARL_TOKEN:-}" ]]; then
    echo "ERROR: DARL_TOKEN is empty and the coordinator enforces it. Pass the value" \
         "from runs/darl/token on the central node at submit time." >&2
    exit 1
fi

# Reachability and auth check before launching inside the container.
darl_probe="$(curl -sS -m 20 -o /dev/null -w '%{http_code}' \
    -H "X-DARL-Token: ${DARL_TOKEN}" \
    "http://${CENTRAL_IP}:${PWW_DARL_PORT}/health" 2>/dev/null)" || true
[[ "${darl_probe}" =~ ^[0-9]{3}$ ]] || darl_probe=000
case "${darl_probe}" in
    200) echo "darl: coordinator reachable from $(hostname), token accepted" ;;
    401) echo "ERROR: the coordinator rejected this DARL_TOKEN." >&2; exit 1 ;;
    *)   echo "ERROR: http://${CENTRAL_IP}:${PWW_DARL_PORT}/health answered ${darl_probe}." >&2
         exit 1 ;;
esac

# A chained successor re-registers under the same cluster id; wait (on the host, before
# any GPU process) until the coordinator no longer sees the predecessor as live.
CLUSTER_ID="${SITE_NAME}${REPLICA:+-${REPLICA}}"
python3 "${PWW_ROOT}/scripts/titan/wait_darl_free.py" \
    --url "http://${CENTRAL_IP}:${PWW_DARL_PORT}" --cluster "${CLUSTER_ID}" \
    || { echo "ERROR: cluster id ${CLUSTER_ID} is held by another live job" >&2; exit 1; }

# Where the training process records its DARL incarnation, so this script can hand its
# leases back if it ends abnormally (see the end of this file). On the dump folder
# because that is visible at the same path inside the container.
PWW_DARL_INCARNATION_FILE="${PWW_DUMP:-${TMPDIR:-/tmp}}/.darl-incarnation-${CLUSTER_ID}"
mkdir -p "$(dirname "${PWW_DARL_INCARNATION_FILE}")" 2>/dev/null || true
rm -f "${PWW_DARL_INCARNATION_FILE}"
export PWW_DARL_INCARNATION_FILE
export SINGULARITYENV_PWW_DARL_INCARNATION_FILE="${PWW_DARL_INCARNATION_FILE}"
export APPTAINERENV_PWW_DARL_INCARNATION_FILE="${PWW_DARL_INCARNATION_FILE}"

export APPTAINERENV_DARL_TOKEN="${DARL_TOKEN}"
export APPTAINERENV_PWW_DUMP="${PWW_DUMP}"
export APPTAINERENV_PWW_TRACKER="${PWW_TRACKER}"
export APPTAINERENV_TRACKIO_DIR="${TRACKIO_DIR}"
export APPTAINERENV_HF_HOME="${HF_HOME}"
export APPTAINERENV_TORCH_HOME="${TORCH_HOME}"
export APPTAINERENV_TRITON_CACHE_DIR="${TRITON_CACHE_DIR}"
export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR}"
export APPTAINERENV_PYTHONPATH="${PWW_ROOT}/src:${PWW_ROOT}/third_party/torchtitan${PYTHONPATH:+:${PYTHONPATH}}"

REPLICA_ARGS=()
if [[ -n "${REPLICA}" ]]; then
    REPLICA_ARGS=(--replica "${REPLICA}")
fi

VAL_ARGS=()
if [[ -d "${VAL_DIR}" ]]; then
    VAL_ARGS=(
        --validation.enable
        --validation.dataset c4_local
        --validation.dataset_path "${VAL_DIR}"
        --validation.seq_len 2048
        --validation.local_batch_size 8
        --validation.steps 64
    )
fi

# Forward SIGTERM so the leader rank releases its DARL leases cleanly before exit.
# Send SIGTERM to this job's torchrun, wherever it is. The launcher shell is not the
# training: torchrun sits under the container starter, and every rank is its own
# session, so neither a step-wide `scancel --signal=TERM` nor `kill $TRAIN_PID`
# reaches them (measured on LUMI: the ranks trained on for the whole grace period and
# were SIGKILLed by the step teardown). torchrun forwards a TERM to its workers, the
# leader hands its DARL leases back and exits, and the rest follow. Scoped to this
# Slurm step where possible, so another job of the same user on the node is left alone.
pww_term_training() {
    local pids="" p
    if command -v scontrol >/dev/null 2>&1 && [ -n "${SLURM_JOB_ID:-}" ]; then
        pids="$(scontrol listpids "${SLURM_JOB_ID}${SLURM_STEP_ID:+.${SLURM_STEP_ID}}" 2>/dev/null \
                | awk 'NR>1 {print $1}' || true)"
    fi
    if [ -z "${pids}" ]; then
        pids="$(pgrep -u "$(id -u)" -f 'torch\.distributed\.run' 2>/dev/null || true)"
    fi
    for p in ${pids}; do
        # No pipe: under `set -o pipefail` a pipeline here could fail on SIGPIPE.
        if grep -qa 'torch\.distributed\.run' "/proc/${p}/cmdline" 2>/dev/null; then
            kill -TERM "${p}" 2>/dev/null || true
        fi
    done
}
trap 'echo "SIGTERM -- forwarding to the training step"; kill -TERM ${TRAIN_PID:-0} 2>/dev/null || true; pww_term_training' TERM

cd "${PWW_ROOT}"
apptainer exec --nv --bind /nfs/vast "${PWW_SIF}" \
    "${PWW_ROOT}/scripts/titan/run_train.sh" \
    --config "${CONFIG}" \
    --tokenizer "${TOKENIZER}" \
    --shards "${SHARDS}" \
    --central "${CENTRAL_IP}" \
    --site "${SITE_NAME}" \
    "${REPLICA_ARGS[@]}" \
    --nproc 4 \
    -- \
    --activation_checkpoint.mode none \
    --compile.enable \
    "${VAL_ARGS[@]}" \
    "$@" &
TRAIN_PID=$!
# `wait` returns the moment a trapped signal arrives, not when the child has gone.
# Falling off the end here ended the Slurm step about 1 s after a SIGTERM, which
# SIGKILLed every rank before the leader's handler could hand its DARL blocks back
# (measured on LUMI: step gone 1.6 s after scancel --signal=TERM, no release line,
# and the relaunch waited on the dead lease). So keep waiting until the launcher and
# every training rank have really exited, bounded so a hung rank cannot hold the node.
rc=0
wait "${TRAIN_PID}" || rc=$?
# Under Slurm's KillWait (30 s on LUMI): a script still waiting when the SIGKILL
# arrives never reaches the release below.
grace_end=$(( $(date +%s) + ${PWW_TERM_GRACE_S:-20} ))
while { kill -0 "${TRAIN_PID}" 2>/dev/null || pgrep -u "$(id -u)" -f "pww\.titan\.train" >/dev/null 2>&1; } \
        && [ "$(date +%s)" -lt "${grace_end}" ]; do
    # Every command here is written so it cannot trip `set -e`: this loop and the
    # release after it are exactly the part that must not be skipped. (127 = the
    # launcher was already reaped; that is not a status.)
    r=0
    wait "${TRAIN_PID}" 2>/dev/null || r=$?
    if [ "${r}" -ne 127 ]; then rc=${r}; fi
    sleep 1 || true
done
# The training process is gone. If it did not end cleanly, hand its leases back now:
# its own SIGTERM/exit release is best effort and loses the race with the teardown.
if [ "${rc}" -ne 0 ]; then
    python3 "${PWW_ROOT}/scripts/titan/wait_darl_free.py" \
        --url "http://${CENTRAL_IP}:${PWW_DARL_PORT}" --cluster "${CLUSTER_ID}" \
        --release-incarnation-file "${PWW_DARL_INCARNATION_FILE}" || true
fi
exit "${rc}"
