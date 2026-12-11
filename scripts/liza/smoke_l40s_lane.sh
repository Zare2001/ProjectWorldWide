#!/bin/bash
#SBATCH --job-name=pww-l40s-smoke
#SBATCH --partition=tutti
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# End-to-end smoke test of the PRODUCTION L40S site path before a long run:
# scripts/liza/job_titan_diloco_l40s.sh -> run_train.sh -> 4-rank FSDP, compile,
# checkpointing, HTTP rounds + blob transport, against a throwaway central stack on
# this node started from configs/central_aggregator_v2_28b.yaml (target shrunk).
#
#   sbatch scripts/liza/smoke_l40s_lane.sh
#
# Phase 1 is killed with SIGTERM part-way (what a 4 h walltime does to a chain link);
# phase 2 restarts the same site from its checkpoint and must run on until the
# server's --target-tokens stops the federation. PASS needs both.
set -euo pipefail

export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "${USER}" | cut -d: -f6)}"
PWW_ROOT="${PWW_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
SHARED_ROOT="${PWW_SHARED_ROOT:-/nfs/vast/projects/${USER}/ProjectWorldWide}"
PWW_SIF="${PWW_SIF:-${SHARED_ROOT}/containers/pww-titan-x86_64.sif}"
SHARDS_DIR="${SHARED_ROOT}/data/c4-oellm128k-2048"
STAMP="$(date +%Y%m%d-%H%M%S)"
SMOKE_DIR="${SHARED_ROOT}/runs/l40s-smoke-${STAMP}"
H="${SMOKE_H:-20}"
# 64 seq floor x 2048 x H=20 = 2.6M tokens per round -> about 4 rounds.
TARGET="${SMOKE_TARGET:-10500000}"
PHASE1_S="${SMOKE_PHASE1_S:-480}"

mkdir -p "${SMOKE_DIR}"/{darl,blobs,global_state,dump,logs}
cd "${PWW_ROOT}"

run_py() {
    apptainer exec --bind /nfs/vast "${PWW_SIF}" \
        env PYTHONPATH="${PWW_ROOT}/src:${PWW_ROOT}/third_party/torchtitan" python3 "$@"
}

wait_health() {
    local token="$1"; shift
    for endpoint in "$@"; do
        for _ in $(seq 1 60); do
            curl -sf -m 2 -H "X-DARL-Token: ${token}" "${endpoint}" >/dev/null 2>&1 && continue 2
            sleep 0.5
        done
        echo "ERROR: endpoint failed health check: ${endpoint}" >&2
        return 1
    done
}

read -r DARL_PORT BLOB_PORT FLWR_PORT < <(run_py -c '
import socket
socks = [socket.socket() for _ in range(3)]
for s in socks: s.bind(("127.0.0.1", 0))
print(*[s.getsockname()[1] for s in socks])
for s in socks: s.close()
')
TOKEN="$(run_py -c 'import secrets; print(secrets.token_urlsafe(18))')"
export DARL_TOKEN="${TOKEN}" APPTAINERENV_DARL_TOKEN="${TOKEN}"
NUM_WINDOWS="$(run_py -c "import json; print(json.load(open('${SHARDS_DIR}/manifest.json'))['num_windows'])")"

export DARL_PORT FLWR_PORT SMOKE_DIR H PWW_ROOT
echo "smoke dir : ${SMOKE_DIR}"
echo "ports     : darl ${DARL_PORT} blob ${BLOB_PORT} rounds ${FLWR_PORT}"
echo "plan      : H=${H}, target ${TARGET} tokens, phase 1 killed after ${PHASE1_S}s"

run_py -m pww.darl.server \
    --host 127.0.0.1 --port "${DARL_PORT}" \
    --num-samples "${NUM_WINDOWS}" --block-size 1024 --seed 42 --epochs 4 \
    --state-dir "${SMOKE_DIR}/darl" > "${SMOKE_DIR}/logs/darl.log" 2>&1 &
PIDS=($!)
run_py -m pww.central.blobstore \
    --host 127.0.0.1 --port "${BLOB_PORT}" \
    --root "${SMOKE_DIR}/blobs" > "${SMOKE_DIR}/logs/blobstore.log" 2>&1 &
PIDS+=($!)
trap 'kill "${PIDS[@]}" 2>/dev/null || true' EXIT
wait_health "${TOKEN}" "http://127.0.0.1:${DARL_PORT}/health" "http://127.0.0.1:${BLOB_PORT}/health"

run_py -m pww.central.server \
    --config "${PWW_ROOT}/configs/central_aggregator_v2_28b.yaml" \
    --host 127.0.0.1 --port "${FLWR_PORT}" \
    --blob-root "${SMOKE_DIR}/blobs" \
    --blob-url "http://127.0.0.1:${BLOB_PORT}" \
    --state-dir "${SMOKE_DIR}/global_state" \
    --run-id "l40s-smoke-${STAMP}" \
    --darl-port "${DARL_PORT}" \
    --darl-settle \
    --target-tokens "${TARGET}" \
    --eval-every-tokens 5242880 \
    --tracker none \
    > "${SMOKE_DIR}/logs/aggregator.log" 2>&1 &
SRV_PID=$!
PIDS+=("${SRV_PID}")
wait_health "${TOKEN}" "http://127.0.0.1:${FLWR_PORT}/health"

site() {  # $1 = log file; remaining = extra args. Exactly the production job script.
    local log="$1"; shift
    CENTRAL_IP=127.0.0.1 PWW_DARL_PORT="${DARL_PORT}" PWW_FLOWER_PORT="${FLWR_PORT}" \
    PWW_DUMP="${SMOKE_DIR}/dump" PWW_TRACKER=none \
        bash "${PWW_ROOT}/scripts/liza/job_titan_diloco_l40s.sh" \
        --darl.inner_steps "${H}" \
        --checkpoint.interval "${H}" \
        --validation.steps 8 \
        "$@" > "${log}" 2>&1
}

echo ""; echo ">>> phase 1 (killed after ${PHASE1_S}s)"
set +e
PWW_FRESH_RUN=1 timeout -s TERM -k 120 "${PHASE1_S}" bash -c "$(declare -f site); site '${SMOKE_DIR}/logs/site_phase1.log'"
rc1=$?
set -e
echo "phase 1 exit ${rc1} (124 = killed by timeout as intended)"
grep -E "round|checkpoint|Saving|Finished saving" "${SMOKE_DIR}/logs/site_phase1.log" | grep -v "^\s*$" | tail -5 || true

echo ""; echo ">>> phase 2 (resume, must run to target)"
set +e
timeout -s TERM -k 120 1500 bash -c "$(declare -f site); site '${SMOKE_DIR}/logs/site_phase2.log'"
rc2=$?
set -e
echo "phase 2 exit ${rc2}"

sleep 5
echo ""
echo "=== aggregator (last lines) ==="
grep -E -i "round [0-9]+|merged|target|cum_tokens|stop|eval|error|Traceback" "${SMOKE_DIR}/logs/aggregator.log" | tail -25
echo ""
echo "=== site phase 2: resume / accum / lr / step lines ==="
grep -E -i "resum|loading checkpoint|restor|grad_accum|accum|lr_mult|step: +[0-9]+ |error|Traceback" \
    "${SMOKE_DIR}/logs/site_phase2.log" | sed 's/\x1b\[[0-9;]*m//g' | tail -25

pass=1
grep -q -E "Traceback" "${SMOKE_DIR}/logs/site_phase2.log" && pass=0
grep -q -E "Traceback" "${SMOKE_DIR}/logs/aggregator.log" && pass=0
[[ "${rc2}" == "0" ]] || pass=0
echo ""
if [[ "${pass}" == "1" ]]; then echo "SMOKE PASS"; else echo "SMOKE FAIL (logs in ${SMOKE_DIR}/logs)"; fi
