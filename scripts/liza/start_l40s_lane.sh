#!/bin/bash
# Submit ONE standing L40S lane on Liza (j20n3, all 4 L40S) that follows the federation.
#
# Run once from a Liza login node; it submits one job and exits:
#
#   cd ~/ProjectWorldWide && mkdir -p logs
#   DARL_TOKEN=<token from the central VM> ./scripts/liza/start_l40s_lane.sh
#
# Liza's tutti partition caps a job at 4 h, so a multi-day run is a chain of 4 h links
# (scripts/titan/job_chain_link.sh). Each link asks the central node first:
#   * run live   -> trains (resuming this lane's checkpoint) and queues the next link to
#                   begin ~15 min before this one ends; it then waits for the GPUs
#   * no run / run finished -> no training; retries after PWW_CHAIN_BACKOFF_MIN and
#                   ends the chain after PWW_CHAIN_MAX_IDLE idle links in a row
#   * closed     -> the chain ends
#
# The FIRST link starts fresh (PWW_FRESH_RUN=1: an old checkpoint in PWW_DUMP is moved
# aside, never deleted); every later link resumes. Stop at any time with
#   touch logs/chain-${PWW_CHAIN_LANE:-liza-l40s}.stop     # and scancel to cut it short
set -euo pipefail

PWW_ROOT="${PWW_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PWW_ROOT}"
mkdir -p logs

: "${DARL_TOKEN:?set DARL_TOKEN to the central node token (runs/darl/token there)}"
LANE="${PWW_CHAIN_LANE:-liza-l40s}"
LINKS="${PWW_CHAIN_LINKS:-30}"             # 30 x 4 h = 5 days; the run ends it sooner
MAX_IDLE="${PWW_CHAIN_MAX_IDLE:-3}"
BACKOFF_MIN="${PWW_CHAIN_BACKOFF_MIN:-20}"
LEAD_S="${PWW_CHAIN_LEAD_S:-900}"
WALLTIME="${PWW_LANE_WALLTIME:-04:00:00}"  # tutti limit
CENTRAL_IP="${CENTRAL_IP:-${PWW_CENTRAL_IP:-145.38.206.143}}"
FLOWER_PORT="${PWW_FLOWER_PORT:-29511}"
CONFIG="${CONFIG:-${PWW_ROOT}/configs/titan/qwen3_0.6b_c4_diloco_v2_28b.toml}"
NAME="pww-${LANE}"

if [[ -e "logs/chain-${LANE}.stop" ]]; then
    echo "logs/chain-${LANE}.stop exists: remove it first if you want this lane to chain" >&2
    exit 1
fi
[[ -r "${CONFIG}" ]] || { echo "no such config: ${CONFIG}" >&2; exit 1; }

CHAIN_ARGS="-p|tutti|-N|1|-n|1|--gres=gpu:l40s:4|--cpus-per-task=32|--mem=256G|-t|${WALLTIME}|-J|${NAME}"
CHAIN_ARGS="${CHAIN_ARGS}|--output=logs/%x-%j.out|--error=logs/%x-%j.out"

echo "lane      : ${LANE} (4 x L40S x ${WALLTIME}, <= ${LINKS} links)"
echo "config    : ${CONFIG}"
echo "central   : http://${CENTRAL_IP}:${FLOWER_PORT}"
echo "idle      : retry every ${BACKOFF_MIN} min, give up after ${MAX_IDLE} idle links in a row"
echo "stop with : touch ${PWW_ROOT}/logs/chain-${LANE}.stop"

# shellcheck disable=SC2086
sbatch ${CHAIN_ARGS//|/ } \
    --export="ALL,PWW_CHAIN_STANDING=1,PWW_CHAIN_LINKS=${LINKS},PWW_CHAIN_LANE=${LANE},\
PWW_CHAIN_SCRIPT=scripts/liza/job_titan_diloco_l40s.sh,PWW_CHAIN_ARGS=${CHAIN_ARGS},\
PWW_CHAIN_LEAD_S=${LEAD_S},PWW_CHAIN_MAX_IDLE=${MAX_IDLE},PWW_CHAIN_BACKOFF_MIN=${BACKOFF_MIN},\
CENTRAL_IP=${CENTRAL_IP},PWW_CENTRAL_IP=${CENTRAL_IP},PWW_FLOWER_PORT=${FLOWER_PORT},\
CONFIG=${CONFIG},PWW_CHAIN_IDLE=0,PWW_FRESH_RUN=1,PWW_FRESH_DELETE=0" \
    scripts/titan/job_chain_link.sh
