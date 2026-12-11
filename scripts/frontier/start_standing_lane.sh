#!/bin/bash
# Submit ONE standing Frontier lane that follows the federation by itself.
#
# Run once, by the Frontier account holder, on a Frontier login node (it submits one
# job and exits -- nothing keeps running on the login node):
#
#   cd /path/to/ProjectWorldWide && mkdir -p logs
#   DARL_TOKEN=<token from the central node> ./scripts/frontier/start_standing_lane.sh
#
# What happens next, with nobody logging in:
#   * every link is a <=2 h job on `batch` (Frontier's limit for 1-91 nodes); before
#     training it asks the central node whether a run is live (src/pww/lane_probe.py)
#   * run live      -> trains, joins the run (fresh if it is a NEW run), and queues the
#                      next link to begin ~15 min before this one ends
#   * no run        -> exits within seconds; next try in PWW_CHAIN_BACKOFF_MIN minutes
#   * closed        -> the chain ends (the central node closed the federation)
#   * PWW_CHAIN_MAX_IDLE idle links in a row, or PWW_CHAIN_LINKS links in total ->
#     the chain ends by itself
#
# Stop it at any time (the running link finishes, nothing new is queued):
#   touch logs/chain-${PWW_CHAIN_LANE:-frontier-a}.stop      # and scancel to cut it short
#
# The account holder decides everything that costs allocation: this lane's shape
# (nodes, walltime), how many links, how long it may sit idle. The central node can
# only say "train now", "not now" or "over".
set -euo pipefail

PWW_ROOT="${PWW_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PWW_ROOT}"
mkdir -p logs

: "${DARL_TOKEN:?set DARL_TOKEN to the central node token (runs/darl/token there)}"
ACCOUNT="${PWW_ACCOUNT:-csc752}"
NODES="${PWW_LANE_NODES:-1}"
WALLTIME="${PWW_LANE_WALLTIME:-02:00:00}"   # batch, 1-91 nodes: 2 h max
LANE="${PWW_CHAIN_LANE:-frontier-a}"
LINKS="${PWW_CHAIN_LINKS:-200}"
MAX_IDLE="${PWW_CHAIN_MAX_IDLE:-24}"
BACKOFF_MIN="${PWW_CHAIN_BACKOFF_MIN:-45}"
LEAD_S="${PWW_CHAIN_LEAD_S:-900}"           # successor begins 15 min before the end
CENTRAL_IP="${CENTRAL_IP:-${PWW_CENTRAL_IP:-145.38.206.143}}"
FLOWER_PORT="${PWW_FLOWER_PORT:-29511}"
PROXY="${PWW_HTTP_PROXY:-http://proxy.ccs.ornl.gov:3128}"
# Which training config every link runs; must match the central aggregator's pairing.
CONFIG="${CONFIG:-${PWW_ROOT}/configs/titan/qwen3_0.6b_c4_diloco_v2_28b.toml}"
[[ -r "${CONFIG}" ]] || { echo "no such config: ${CONFIG}" >&2; exit 1; }
NAME="pww-${LANE}"

if [[ -e "logs/chain-${LANE}.stop" ]]; then
    echo "logs/chain-${LANE}.stop exists: remove it first if you want this lane to chain" >&2
    exit 1
fi

# The successor's sbatch flags, '|'-separated (see job_chain_link.sh). The debug QOS
# forbids job chaining on Frontier, so this is always the batch partition.
CHAIN_ARGS="-A|${ACCOUNT}|-p|batch|-N|${NODES}|-t|${WALLTIME}|-J|${NAME}"
CHAIN_ARGS="${CHAIN_ARGS}|--output=logs/%x-%j.out|--error=logs/%x-%j.out"

echo "lane      : ${LANE} (${NODES} node(s) x ${WALLTIME}, account ${ACCOUNT}, <= ${LINKS} links)"
echo "config    : ${CONFIG}"
echo "central   : http://${CENTRAL_IP}:${FLOWER_PORT} via ${PROXY}"
echo "idle      : retry every ${BACKOFF_MIN} min, give up after ${MAX_IDLE} idle links in a row"
echo "stop with : touch ${PWW_ROOT}/logs/chain-${LANE}.stop"

# shellcheck disable=SC2086
sbatch ${CHAIN_ARGS//|/ } \
    --export="ALL,PWW_CHAIN_STANDING=1,PWW_CHAIN_LINKS=${LINKS},PWW_CHAIN_LANE=${LANE},\
PWW_CHAIN_SCRIPT=scripts/frontier/job_titan_diloco.sh,PWW_CHAIN_ARGS=${CHAIN_ARGS},\
PWW_CHAIN_LEAD_S=${LEAD_S},PWW_CHAIN_MAX_IDLE=${MAX_IDLE},PWW_CHAIN_BACKOFF_MIN=${BACKOFF_MIN},\
PWW_CHAIN_USE_PROXY=1,PWW_HTTP_PROXY=${PROXY},CENTRAL_IP=${CENTRAL_IP},\
PWW_CENTRAL_IP=${CENTRAL_IP},PWW_FLOWER_PORT=${FLOWER_PORT},PWW_CHAIN_IDLE=0,\
CONFIG=${CONFIG},REPLICA=${LANE#frontier-}" \
    scripts/titan/job_chain_link.sh
