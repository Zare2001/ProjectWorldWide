#!/bin/bash
#SBATCH --job-name=pww-etp-titan
#SBATCH --partition=tutti
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# torchtitan (Qwen3 0.6B DiLoCo v2) + DARL + central FedMom on ETP.
#
# The header asks for the L40S node (j20n3, 4 x L40S):
#
#   mkdir -p logs
#   DARL_TOKEN=... sbatch scripts/etp/job_titan_diloco.sh
#
# The GH200 node (j21n14, 1 x GH200) takes the same script with another header:
#
#   DARL_TOKEN=... sbatch --constraint=nvidia_grace --gres=none \
#       --gpus-per-node=1 --cpus-per-task=16 --mem=128G scripts/etp/job_titan_diloco.sh
#
# Both nodes in the same run: give each job a REPLICA (l40s, gh200), or they register
# under the same cluster id and corrupt each other's leases.
#
# The tutti partition caps a job at 4 hours. For a longer run, chain this script the
# way scripts/liza/start_l40s_lane.sh chains its own.
#
# This script itself has NOT run on the machine. Its header, image path and flags are
# those of scripts/liza/job_titan_diloco_l40s.sh and job_titan_diloco_gh200.sh, which
# did; what it adds is the etp site file and the shared data directory.
# Submit a short job first and read its first lines.
#
# One task owns the allocation and torchrun forks the ranks inside the container.

set -euo pipefail

export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "${USER}" | cut -d: -f6)}"
: "${PWW_ROOT:=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
if [[ ! -r "${PWW_ROOT}/env.sh" ]]; then
    echo "ERROR: no env.sh under PWW_ROOT=${PWW_ROOT}" >&2
    exit 1
fi
export PWW_ROOT
export PWW_SITE=etp
source "${PWW_ROOT}/env.sh"

NPROC="${NPROC:-${SLURM_GPUS_ON_NODE:-${PWW_GPUS_PER_NODE}}}"
CENTRAL_IP="${CENTRAL_IP:-145.38.206.143}"
PWW_DARL_PORT="${PWW_DARL_PORT:-29510}"
CONFIG="${CONFIG:-${PWW_ROOT}/configs/titan/qwen3_0.6b_c4_diloco_v2_28b.toml}"
TOKENIZER="${TOKENIZER:-${PWW_DATA_DIR}/tokenizers/tokenizer-128k}"
SITE_NAME="${SITE_NAME:-etp}"
REPLICA="${REPLICA:-}"

# The tokenised corpus has had two directory names. Take whichever is here; the
# coordinator checks the window count and tokenizer hash, not the name.
if [[ -z "${SHARDS:-}" ]]; then
    for candidate in c4-oellm128k-2048 c4-tokenizer-128k-2048; do
        if [[ -d "${PWW_DATA_DIR}/${candidate}" ]]; then
            SHARDS="${PWW_DATA_DIR}/${candidate}"
            break
        fi
    done
    SHARDS="${SHARDS:-${PWW_DATA_DIR}/c4-oellm128k-2048}"
fi

# Checkpoints and caches go to shared storage, not into the repository or $HOME.
export PWW_DUMP="${PWW_DUMP:-${PWW_OUTPUT_DIR}/qwen3-0.6b-c4-diloco-v2-28b-etp${REPLICA:+-${REPLICA}}}"
export PWW_TRACKER="${PWW_TRACKER:-trackio}"
export TRACKIO_DIR="${TRACKIO_DIR:-${PWW_SCRATCH}/trackio}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${PWW_CACHE_DIR}/torchinductor}"

for required in "${PWW_CONTAINER}" "${CONFIG}" "${TOKENIZER}/tokenizer.json" "${SHARDS}"; do
    if [[ ! -e "${required}" ]]; then
        echo "ERROR: missing ${required}" >&2
        if [[ "${required}" == "${PWW_CONTAINER}" ]]; then
            echo "  set PWW_CONTAINER to the $(uname -m) image for this node. Images under" \
                 "${PWW_SCRATCH}/containers:" >&2
            ls -1 "${PWW_SCRATCH}/containers"/*.sif 2>/dev/null | sed 's/^/    /' >&2 \
                || echo "    (none)" >&2
        fi
        exit 1
    fi
done

mkdir -p "${PWW_DUMP}" "${TRACKIO_DIR}" "${PWW_TMPDIR}" "${HF_HOME}" "${TORCH_HOME}" \
         "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"

if [[ -z "${DARL_TOKEN:-}" ]]; then
    echo "ERROR: DARL_TOKEN is empty and the coordinator enforces it. Pass the value" \
         "from runs/darl/token on the central node at submit time." >&2
    exit 1
fi

# ETP nodes reach the central node directly; a proxy is used only if one is named.
PROXY_ARGS=()
if [[ -n "${PWW_HTTP_PROXY}" ]]; then
    export http_proxy="${PWW_HTTP_PROXY}" https_proxy="${PWW_HTTP_PROXY}"
    export HTTP_PROXY="${PWW_HTTP_PROXY}" HTTPS_PROXY="${PWW_HTTP_PROXY}"
    export no_proxy="${PWW_NO_PROXY}" NO_PROXY="${PWW_NO_PROXY}"
    PROXY_ARGS=(--darl.use_proxy)
    echo "proxy: http_proxy=${http_proxy} no_proxy=${no_proxy}"
else
    echo "proxy: none, connecting to the central node directly"
fi

# Reachability and auth, before the ranks claim the GPUs.
darl_probe="$(curl -sS -m 20 -o /dev/null -w '%{http_code}' \
    -H "X-DARL-Token: ${DARL_TOKEN}" \
    "http://${CENTRAL_IP}:${PWW_DARL_PORT}/health" 2>/dev/null)" || true
[[ "${darl_probe}" =~ ^[0-9]{3}$ ]] || darl_probe=000
case "${darl_probe}" in
    200) echo "darl: coordinator reachable from $(hostname), token accepted" ;;
    401) echo "ERROR: the coordinator rejected this DARL_TOKEN." >&2; exit 1 ;;
    *)   echo "ERROR: http://${CENTRAL_IP}:${PWW_DARL_PORT}/health answered ${darl_probe}" \
              "through ${http_proxy:-<no proxy>}. The run cannot work without it." >&2
         exit 1 ;;
esac

# A chained successor re-registers under the same cluster id; wait (on the host, before
# any GPU process) until the coordinator no longer sees the predecessor as live. Without
# this, a link that starts while the walltime-killed predecessor's leases are still
# running out their TTL is refused (ClusterBusy) and the whole link is lost.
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

# Both nodes were calibrated without activation checkpointing and with torch.compile:
# GH200 98.6K tok/s at 34.6 GiB, 4 x L40S 101.9K tok/s at 35.0 GiB per rank. Without
# compile the L40S runs out of memory at this batch size.
NODE_ARGS=(--activation_checkpoint.mode none --compile.enable)

REPLICA_ARGS=()
if [[ -n "${REPLICA}" ]]; then
    REPLICA_ARGS=(--replica "${REPLICA}")
fi

echo "etp: node flavour ${PWW_ETP_NODE} on $(hostname) ($(uname -m)), ${NPROC} rank(s)," \
     "image ${PWW_CONTAINER}"

# Forward SIGTERM so the leader rank can release its DARL leases before the kill.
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
apptainer exec --nv --bind "${PWW_APPTAINER_BIND}" "${PWW_CONTAINER}" \
    "${PWW_ROOT}/scripts/titan/run_train.sh" \
    --config "${CONFIG}" \
    --tokenizer "${TOKENIZER}" \
    --shards "${SHARDS}" \
    --central "${CENTRAL_IP}" \
    --site "${SITE_NAME}" \
    ${REPLICA_ARGS[@]+"${REPLICA_ARGS[@]}"} \
    --nproc "${NPROC}" \
    -- \
    --flower.transport blob --flower.protocol http \
    ${PROXY_ARGS[@]+"${PROXY_ARGS[@]}"} \
    ${NODE_ARGS[@]+"${NODE_ARGS[@]}"} \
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
