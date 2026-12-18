#!/bin/bash
#SBATCH --job-name=pww-frontier-titan
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# torchtitan (Qwen3) + DARL + central FedMom on Frontier (AMD MI250X, 8 GCDs).
#
#   mkdir -p logs
#   DARL_TOKEN=... sbatch -A <project> --time=16:00:00 scripts/frontier/job_titan_diloco.sh
#
# NOT verified on the machine from this repository: the August 2026 script lived in
# another checkout and this one is written from the Snellius script and the header
# of the August Frontier logs. Submit a short job first and read its first lines.
#
# One task that owns the whole node; torchrun forks the eight ranks, as on Snellius.
# The ranks are started through srun so the script works whether Slurm runs it on a
# compute node or on a batch node.

set -euo pipefail

: "${PWW_ROOT:=${SLURM_SUBMIT_DIR}}"
if [[ ! -r "${PWW_ROOT}/env.sh" ]]; then
    echo "ERROR: no env.sh under PWW_ROOT=${PWW_ROOT}" >&2
    exit 1
fi
export PWW_SITE=frontier
source "${PWW_ROOT}/env.sh"

if [[ ! -r "${PWW_TITAN_VENV}/bin/activate" ]]; then
    echo "ERROR: no torchtitan venv at ${PWW_TITAN_VENV}" >&2
    echo "build it once from a login node: ./scripts/titan/setup_venv_frontier.sh" >&2
    exit 1
fi

# Outgoing HTTP from a compute node goes through the OLCF proxy.
export http_proxy="${PWW_HTTP_PROXY}" https_proxy="${PWW_HTTP_PROXY}"
export HTTP_PROXY="${PWW_HTTP_PROXY}" HTTPS_PROXY="${PWW_HTTP_PROXY}"
export no_proxy="${PWW_NO_PROXY}" NO_PROXY="${PWW_NO_PROXY}"

CENTRAL_IP="${CENTRAL_IP:-145.38.206.143}"
CONFIG="${CONFIG:-${PWW_ROOT}/configs/titan/qwen3_0.6b_c4_diloco_v2_28b.toml}"
TOKENIZER="${TOKENIZER:-${PWW_DATA_DIR}/tokenizers/tokenizer-128k}"
SHARDS="${SHARDS:-${PWW_DATA_DIR}/c4-tokenizer-128k-2048}"
# Checkpoints go to scratch, not into the repository.
export PWW_DUMP="${PWW_DUMP:-${PWW_OUTPUT_DIR}/qwen3-0.6b-c4-diloco}"

for required in "${TOKENIZER}/tokenizer.json" "${SHARDS}"; do
    [[ -e "${required}" ]] || { echo "ERROR: missing ${required}" >&2; exit 1; }
done

if [[ -z "${DARL_TOKEN:-}" ]]; then
    echo "ERROR: DARL_TOKEN is empty and the coordinator enforces it. Pass the value" \
         "from runs/darl/token on the central node at submit time." >&2
    exit 1
fi

# Reachability and auth through the proxy, before the ranks claim the GPUs.
darl_probe="$(curl -sS -m 20 -o /dev/null -w '%{http_code}' \
    -H "X-DARL-Token: ${DARL_TOKEN}" \
    "http://${CENTRAL_IP}:${PWW_DARL_PORT:-29510}/health" 2>/dev/null)" || true
[[ "${darl_probe}" =~ ^[0-9]{3}$ ]] || darl_probe=000
case "${darl_probe}" in
    200) echo "darl: coordinator reachable from $(hostname), token accepted" ;;
    401) echo "ERROR: the coordinator rejected this DARL_TOKEN." >&2; exit 1 ;;
    *)   echo "ERROR: http://${CENTRAL_IP}:${PWW_DARL_PORT:-29510}/health answered" \
              "${darl_probe} through ${http_proxy}. The run cannot work without it." >&2
         exit 1 ;;
esac
echo "proxy: http_proxy=${http_proxy} no_proxy=${no_proxy}"

# A chained successor re-registers under the same cluster id; wait (on the host, before
# any GPU process) until the coordinator no longer sees the predecessor as live.
CLUSTER_ID="frontier${REPLICA:+-${REPLICA}}"
python3 "${PWW_ROOT}/scripts/titan/wait_darl_free.py" \
    --url "http://${CENTRAL_IP}:${PWW_DARL_PORT:-29510}" --cluster "${CLUSTER_ID}" \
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

srun --nodes=1 --ntasks=1 --cpus-per-task=56 --gpus-per-node=8 --gpu-bind=none \
    "${PWW_ROOT}/scripts/titan/run_train.sh" \
    --config "${CONFIG}" \
    --tokenizer "${TOKENIZER}" \
    --shards "${SHARDS}" \
    --central "${CENTRAL_IP}" \
    --site frontier \
    --nproc "${PWW_GPUS_PER_NODE}" \
    -- --darl.use_proxy --flower.transport blob --flower.protocol http "$@" &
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
        --url "http://${CENTRAL_IP}:${PWW_DARL_PORT:-29510}" --cluster "${CLUSTER_ID}" \
        --release-incarnation-file "${PWW_DARL_INCARNATION_FILE}" || true
fi
exit "${rc}"
