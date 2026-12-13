#!/bin/bash
# One link of a chained lane: submit the successor, then become the training job.
#
# Submitted by `python3 -m pww.plan` (see src/pww/plan/emit.py), never by hand. It
# carries no #SBATCH directives of its own -- every shape flag is on the sbatch
# command line, copied verbatim from the probe row that measured the queue wait, so
# that the walltime a wait was measured at is the walltime that gets requested.
#
# WHY SELF-RESUBMISSION AND NOT --dependency
# ------------------------------------------
# A job held by --dependency=afterany/singleton is NOT eligible for backfill and
# accrues no eligible-time priority, which forfeits precisely the advantage that
# motivates short jobs: Slurm's backfill scheduler starts a 1 h job in a hole a 40 h
# job cannot fit. Submitting the successor from inside the predecessor, with
# --begin=now+(T-lead), leaves it pending-and-eligible from its begin time, so its
# queue wait runs concurrently with the predecessor's compute.
#
# The successor is submitted BEFORE training starts, not after, so a job that is
# killed at walltime -- or that dies -- has already queued its replacement. The same
# structure is already in production in this tree at
# slurm-scanner-main/collector/slurm_probe_loop.sh.
#
# STOPPING
# --------
#   touch logs/chain-<lane>.stop      # this link finishes, nothing more is submitted
# The sentinel is checked before every resubmission. Remove it to resume chaining.
#
# STANDING LANES (PWW_CHAIN_STANDING=1)
# -------------------------------------
# A lane that is submitted once and then follows the federation by itself, for a
# site where nobody can (or may) submit per run and no watcher can live on a login
# node -- e.g. Frontier, where only the account holder may submit. Before resubmitting,
# each link asks the central node (src/pww/lane_probe.py, GET /run):
#
#   ACTIVE   train. If the run's id differs from the one this lane last trained in,
#            this link starts fresh (PWW_FRESH_RUN=1, checkpoint MOVED aside, never
#            deleted) and joins the new run. Successor queued as usual.
#   IDLE     no run, or central unreachable: don't train; queue the successor at
#            now+PWW_CHAIN_BACKOFF_MIN (default 45) and exit within seconds. After
#            PWW_CHAIN_MAX_IDLE (default 24) idle links IN A ROW the chain ends.
#   CLOSED   the central node closed the federation: submit nothing further.
#   REFUSED  bad token: submit nothing further (retrying cannot fix it).
#
# The account holder keeps every limit: they submit the lane, fix its shape and
# links (PWW_CHAIN_LINKS), its idle budget, and can stop it with the stop file. The
# central node can only say "train now", "not now" or "over".
#   PWW_CHAIN_PROBE_URL   default http://${PWW_CENTRAL_IP}:${PWW_FLOWER_PORT}
#   PWW_CHAIN_USE_PROXY=1 probe through PWW_HTTP_PROXY / http_proxy (Frontier, LUMI)
#
# WHAT IT DELIBERATELY DOES NOT PROPAGATE
# ---------------------------------------
#   PWW_FRESH_RUN / PWW_FRESH_DELETE   they belong to the FIRST link only. Copied
#                                      onto a successor they delete the lane's
#                                      checkpoint, which is the one thing a lane
#                                      exists to keep: every later link resumes the
#                                      lane's own model, AdamW moments, LR schedule
#                                      and dataloader, and therefore pays no
#                                      cold-join transient.
#   WANDB_RUN_NAME                     left unset so run_train.sh appends the Slurm
#                                      job id and the links are distinguishable.
#   SLURM_*                            sbatch reads SLURM_* environment variables as
#                                      if they were command-line options, so a job's
#                                      own geometry would leak into the successor's
#                                      request. Unset for the sbatch call only.
set -euo pipefail

# NOT from BASH_SOURCE. Slurm stages the batch script as
# /var/spool/slurmd/job<id>/slurm_script, so dirname/../.. resolves to /var/spool and
# every relative path below breaks -- the link would exit 2 without training AND
# without submitting its successor, silently ending the lane. Same idiom as
# scripts/{snellius,lumi}/job_titan_diloco.sh: the submit directory is what Slurm
# guarantees, and BASH_SOURCE is only a fallback for a direct (non-Slurm) invocation.
: "${PWW_ROOT:=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
if [[ ! -r "${PWW_ROOT}/env.sh" ]]; then
    echo "ERROR: no env.sh under PWW_ROOT=${PWW_ROOT} (SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-unset});" \
         "submit from the checkout or export PWW_ROOT" >&2
    exit 2
fi
export PWW_ROOT
cd "${PWW_ROOT}"

LINKS="${PWW_CHAIN_LINKS:-1}"
LANE="${PWW_CHAIN_LANE:-lane}"
SCRIPT="${PWW_CHAIN_SCRIPT:-}"
LEAD_S="${PWW_CHAIN_LEAD_S:-0}"
STOP="${PWW_CHAIN_STOP:-${PWW_ROOT}/logs/chain-${LANE}.stop}"
STANDING="${PWW_CHAIN_STANDING:-0}"
IDLE_N="${PWW_CHAIN_IDLE:-0}"
MAX_IDLE="${PWW_CHAIN_MAX_IDLE:-24}"
BACKOFF_MIN="${PWW_CHAIN_BACKOFF_MIN:-45}"
PROBE_URL="${PWW_CHAIN_PROBE_URL:-http://${PWW_CENTRAL_IP:-${CENTRAL_IP:-145.38.206.143}}:${PWW_FLOWER_PORT:-29511}}"
RUN_FILE="${PWW_ROOT}/logs/chain-${LANE}.run_id"

[[ -n "${SCRIPT}" ]] || { echo "PWW_CHAIN_SCRIPT is required" >&2; exit 2; }
[[ -x "${SCRIPT}" || -r "${SCRIPT}" ]] || { echo "no such job script: ${SCRIPT}" >&2; exit 2; }

# The sbatch flags for the successor, '|'-separated. Not space-separated: --export
# values with spaces survive the shell only by luck and not every Slurm build
# round-trips them, so the planner joins the verbatim probe args on '|' and they are
# split back here. IFS is scoped to the read.
IFS='|' read -r -a CHAIN_ARGS <<< "${PWW_CHAIN_ARGS:-}"

# Filled in by resubmit(): the successor's job id and this link's walltime, so that a
# link which ends early can pull its successor forward (see the end of this file).
SUCCESSOR=""
WALL_S=0

# resubmit [BEGIN_MINUTES] [NEXT_IDLE]: queue the successor. Without BEGIN_MINUTES
# it begins one walltime (minus the lead) from now; NEXT_IDLE is the successor's
# count of consecutive idle links (standing lanes only).
resubmit() {
    local begin_override="${1:-}" next_idle="${2:-0}"
    local remaining=$(( LINKS - 1 ))
    [[ "${remaining}" -ge 1 ]] || { echo "chain ${LANE}: last link, nothing to submit"; return 0; }
    if [[ -e "${STOP}" ]]; then
        echo "chain ${LANE}: ${STOP} exists, stopping the chain here"
        return 0
    fi
    [[ "${#CHAIN_ARGS[@]}" -gt 0 ]] || { echo "chain ${LANE}: no PWW_CHAIN_ARGS, cannot resubmit" >&2; return 0; }

    # When to start the successor. Read out of the -t we were submitted with rather
    # than from Slurm, so this works identically on both sites and in a dry run: the
    # link is T long and we are at its very beginning.
    local walltime="" i
    for (( i = 0; i < ${#CHAIN_ARGS[@]}; i++ )); do
        [[ "${CHAIN_ARGS[i]}" == "-t" || "${CHAIN_ARGS[i]}" == "--time" ]] && walltime="${CHAIN_ARGS[i+1]}"
    done
    local secs
    secs="$(awk -v t="${walltime}" 'BEGIN{
        n = split(t, d, "-"); rest = (n == 2 ? d[2] : d[1]); days = (n == 2 ? d[1] : 0)
        m = split(rest, p, ":")
        if (m == 3)      s = p[1]*3600 + p[2]*60 + p[3]
        else if (m == 2) s = (days ? p[1]*3600 + p[2]*60 : p[1]*60 + p[2])
        else             s = (days ? p[1]*3600 : p[1]*60)
        print s + days*86400 }')"
    [[ "${secs}" -gt 0 ]] 2>/dev/null || { echo "chain ${LANE}: cannot read -t from PWW_CHAIN_ARGS" >&2; return 0; }
    WALL_S="${secs}"
    local begin_min=$(( (secs - LEAD_S + 59) / 60 ))
    [[ -n "${begin_override}" ]] && begin_min="${begin_override}"
    [[ "${begin_min}" -ge 1 ]] || begin_min=1

    # ALL, so the successor inherits the submitting environment (PATH, module state,
    # PWW_ROOT) -- but the sbatch call below runs under `env -u` for every variable
    # that must NOT cross, and the two flags that would destroy the lane are ALSO
    # pinned to 0 at the end of this list, after ALL, so the later assignment wins
    # whatever the ambient environment says. Getting this wrong is not a nicety:
    # PWW_FRESH_RUN=1 reaching link 2 makes run_train.sh rm -rf the lane's DCP
    # checkpoint, so every link restarts from a random init with cold AdamW moments
    # and a restarted LR warmup -- i.e. a chained plan trains nothing.
    # The lane's identity (REPLICA, PWW_DUMP) is what makes the successor resume THIS
    # lane's checkpoint rather than another lane's.
    local exports="ALL"
    local var
    for var in DARL_TOKEN CONFIG PWW_DARL_PORT PWW_FLOWER_PORT PWW_GRAD_ACCUM \
               PWW_VAL_WINDOWS REPLICA PWW_DUMP ENABLE_WANDB WANDB_PROJECT \
               WANDB_API_KEY PWW_CHAIN_SCRIPT PWW_CHAIN_LANE PWW_CHAIN_ARGS \
               PWW_CHAIN_LEAD_S PWW_CHAIN_STOP PWW_CHAIN_STANDING PWW_CHAIN_MAX_IDLE \
               PWW_CHAIN_BACKOFF_MIN PWW_CHAIN_PROBE_URL PWW_CHAIN_USE_PROXY \
               PWW_HTTP_PROXY PWW_CENTRAL_IP PWW_FLOWER_PORT CENTRAL_IP; do
        [[ -n "${!var:-}" ]] && exports="${exports},${var}=${!var}"
    done
    exports="${exports},PWW_CHAIN_LINKS=${remaining}"
    # Explicitly OFF, and last, so it beats anything ALL carried in.
    exports="${exports},PWW_FRESH_RUN=0,PWW_FRESH_DELETE=0,PWW_CHAIN_IDLE=${next_idle}"

    echo "chain ${LANE}: submitting link $(( remaining )) more, --begin=now+${begin_min}minutes"
    # The checkout's copy, not "$0": under Slurm "$0" is the node-local spool copy,
    # which is not the file the operator can edit and is not guaranteed to exist on
    # the node that runs the successor.
    local self="${PWW_ROOT}/scripts/titan/job_chain_link.sh"
    [[ -r "${self}" ]] || self="$0"
    local out
    if out="$(env -u SLURM_JOB_ID -u SLURM_JOBID -u SLURM_NNODES -u SLURM_NTASKS \
        -u SLURM_NTASKS_PER_NODE -u SLURM_CPUS_PER_TASK -u SLURM_GPUS_PER_NODE \
        -u SLURM_MEM_PER_CPU -u SLURM_MEM_PER_NODE -u SLURM_JOB_PARTITION \
        -u SLURM_TIMELIMIT -u SLURM_JOB_NAME -u SLURM_EXPORT_ENV \
        -u PWW_FRESH_RUN -u PWW_FRESH_DELETE -u WANDB_RUN_NAME \
        sbatch --parsable "${CHAIN_ARGS[@]}" \
               --begin="now+${begin_min}minutes" \
               --export="${exports}" \
               "${self}")"; then
        # --parsable prints "id" or "id;cluster". Take the id from that line only and
        # pass anything else sbatch printed through, rather than mistaking it for one.
        local line
        while IFS= read -r line; do
            if [[ "${line}" =~ ^[0-9]+(\;.*)?$ ]]; then
                SUCCESSOR="${line%%;*}"
            else
                printf '%s\n' "${line}"
            fi
        done <<< "${out}"
        echo "Submitted batch job ${SUCCESSOR:-<id not printed>}"
    else
        echo "chain ${LANE}: sbatch failed; this link still runs" >&2
    fi
}

if [[ "${STANDING}" == "1" ]]; then
    probe_args=(--url "${PROBE_URL}")
    probe_env=()
    if [[ "${PWW_CHAIN_USE_PROXY:-0}" == "1" ]]; then
        probe_args+=(--use-proxy)
        proxy="${PWW_HTTP_PROXY:-${http_proxy:-}}"
        [[ -n "${proxy}" ]] && probe_env=(http_proxy="${proxy}" https_proxy="${proxy}")
    fi
    probe_out="$(env ${probe_env[@]+"${probe_env[@]}"} python3 "${PWW_ROOT}/src/pww/lane_probe.py" \
                 "${probe_args[@]}")" && probe_rc=0 || probe_rc=$?
    echo "chain ${LANE}: central at ${PROBE_URL} says ${probe_out:-<nothing>} (rc ${probe_rc})"
    case "${probe_rc}" in
        0)
            run_id="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("run_id",""))' \
                      "${probe_out}" 2>/dev/null || true)"
            last_run=""
            [[ -r "${RUN_FILE}" ]] && last_run="$(cat "${RUN_FILE}")"
            if [[ -n "${run_id}" && -n "${last_run}" && "${run_id}" != "${last_run}" ]]; then
                # A NEW run: this lane's checkpoint belongs to the old one. Moved aside
                # by run_train.sh (.superseded), never deleted -- and for this link only;
                # resubmit() pins PWW_FRESH_RUN=0 for the successor.
                echo "chain ${LANE}: run changed (${last_run} -> ${run_id}); starting this link fresh"
                export PWW_FRESH_RUN=1 PWW_FRESH_DELETE=0
            fi
            [[ -n "${run_id}" ]] && printf '%s\n' "${run_id}" > "${RUN_FILE}"
            resubmit "" 0
            ;;
        11)
            echo "chain ${LANE}: the federation is closed; submitting nothing further"
            exit 0
            ;;
        12)
            echo "chain ${LANE}: the central node refused this lane's token; stopping the chain" >&2
            exit 0
            ;;
        *)
            next=$(( IDLE_N + 1 ))
            if [[ "${next}" -gt "${MAX_IDLE}" ]]; then
                echo "chain ${LANE}: ${IDLE_N} idle links in a row (max ${MAX_IDLE}); ending the chain"
            else
                echo "chain ${LANE}: no run to join (idle ${next}/${MAX_IDLE}); next try in ${BACKOFF_MIN} min"
                resubmit "${BACKOFF_MIN}" "${next}"
            fi
            exit 0
            ;;
    esac
else
    resubmit
fi
echo "chain ${LANE}: link starting (${LINKS} remaining including this one) -> ${SCRIPT}"

# Nothing queued behind this link: nothing to pull forward, so hand over the process.
if [[ -z "${SUCCESSOR}" || "${WALL_S}" -le 0 ]]; then
    exec "${SCRIPT}"
fi

# PULLING THE SUCCESSOR FORWARD
# -----------------------------
# The successor was queued above with --begin=now+(T-lead), on the assumption that this
# link trains for its whole walltime. When it dies early instead (a crash, an NCCL
# watchdog), the lane would sit idle until that begin time -- observed: 13:32 -> 17:07
# on 12 Dec, 3.5 h of nothing. So the training script runs as a child, and if it exits
# well before the walltime WITHOUT this link having been sent SIGTERM, the successor's
# start is moved to now. A SIGTERM means walltime or a deliberate scancel: neither
# should start the successor early. The stop file is respected as well.
link_t0="$(date +%s)"
termed=0
"${SCRIPT}" &
child=$!
# Forwarded, not just noted: under `exec` the script received Slurm's SIGTERM itself,
# and its own trap releases the DARL leases before the kill.
trap 'termed=1; kill -TERM "${child}" 2>/dev/null' TERM INT
set +e
while :; do
    wait "${child}"
    rc=$?
    # wait returns early (>128) when a trapped signal arrives; keep waiting until the
    # child has really gone, then rc is its exit status.
    kill -0 "${child}" 2>/dev/null || break
done
set -e
elapsed=$(( $(date +%s) - link_t0 ))
if [[ "${termed}" == "0" && ! -e "${STOP}" ]] && (( elapsed < WALL_S - LEAD_S )); then
    echo "chain ${LANE}: link ended after ${elapsed}s (rc ${rc}), long before its" \
         "${WALL_S}s walltime; starting successor ${SUCCESSOR} now instead of at its begin time"
    scontrol update JobId="${SUCCESSOR}" StartTime=now \
        || echo "chain ${LANE}: could not move ${SUCCESSOR} forward; it starts at its begin time" >&2
fi
exit "${rc}"
