# ETP (SURF Experimental Technologies Platform) -- NVIDIA, CUDA, Apptainer.
#
# Two node flavours, chosen by the architecture this file is sourced on:
#
#   l40s    j20n3    4 x L40S (48 GB), x86_64     4 ranks
#   gh200   j21n14   1 x GH200 (98 GB), aarch64   1 rank
#
# The same machine scripts/liza/ calls Liza. This file has NOT been sourced on it:
# the storage layout, partition, images and rank counts are those of the scripts
# there that ran (jobs 279621 on j21n14, 279723 on j20n3). Check the summary that
# every job prints, and override anything that is wrong from the environment --
# every value below is a default, not a constant.

# ETP jobs are submitted without an accounting project (scripts/liza/ passes none).
export PWW_ACCOUNT="${PWW_ACCOUNT:-none}"
export PWW_PARTITION="${PWW_PARTITION:-tutti}"

# Shared VAST storage: visible from the login node and from both compute nodes.
# /data is node-local on ETP and $HOME is quota-limited, so neither can hold the
# corpus, the checkpoints or the container.
# Your own /nfs/vast/projects/$USER when you have one; otherwise the shared
# prjs0211 project directory, which is group-writable and already holds both images.
if [[ -z "${PWW_SCRATCH:-}" ]]; then
    if [[ -d "/nfs/vast/projects/${USER}" ]]; then
        PWW_SCRATCH="/nfs/vast/projects/${USER}/ProjectWorldWide"
    else
        PWW_SCRATCH="/nfs/vast/projects/thomaso/ProjectWorldWide"
    fi
fi
export PWW_SCRATCH
# The tokenised corpus, tokenizer and validation split are the copy taken from
# Frontier, byte-identical to the other sites' (configs/c4-oellm128k-2048.SHA256SUMS
# lists its files). Use this copy, not the separately tokenised one in
# ${PWW_SCRATCH}/data: its tokenizer.json differs, which changes the manifest digest
# every site must agree on. Read-only for everyone else, which is all a training job
# needs; everything written stays under PWW_SCRATCH.
export PWW_DATA_DIR="${PWW_DATA_DIR:-/nfs/vast/projects/thomaso/ProjectWorldWide/frontier_data/data}"
# "outputs", not the "runs" env.sh would derive: the layout scripts/liza/ created.
export PWW_OUTPUT_DIR="${PWW_OUTPUT_DIR:-${PWW_SCRATCH}/outputs}"

# --- Node flavour -------------------------------------------------------------
# The image is architecture-specific, so the flavour follows `uname -m` unless
# PWW_ETP_NODE says otherwise.
if [[ -z "${PWW_ETP_NODE:-}" ]]; then
    if [[ "$(uname -m)" == "aarch64" ]]; then PWW_ETP_NODE=gh200; else PWW_ETP_NODE=l40s; fi
fi
export PWW_ETP_NODE

case "${PWW_ETP_NODE}" in
    gh200)
        export PWW_GPUS_PER_NODE="${PWW_GPUS_PER_NODE:-1}"
        export PWW_CPUS_PER_TASK="${PWW_CPUS_PER_TASK:-16}"
        PWW_CONTAINER_DEFAULT="${PWW_SCRATCH}/containers/pww-titan-gh200-aarch64.sif"
        ;;
    l40s)
        export PWW_GPUS_PER_NODE="${PWW_GPUS_PER_NODE:-4}"
        export PWW_CPUS_PER_TASK="${PWW_CPUS_PER_TASK:-8}"
        PWW_CONTAINER_DEFAULT="${PWW_SCRATCH}/containers/pww-titan-x86_64.sif"
        ;;
    *)
        echo "ProjectWorldWide: PWW_ETP_NODE=${PWW_ETP_NODE} is not l40s or gh200" >&2
        return 1 2>/dev/null || exit 1
        ;;
esac

export PWW_ACCELERATOR=cuda
export PWW_GPU_VISIBLE_VAR=CUDA_VISIBLE_DEVICES

# --- Network ------------------------------------------------------------------
# Login and compute nodes reach the central node directly: all three ports answered
# from the login node and two compute nodes with no proxy set. ETP still uses the
# blob transport and the HTTP round protocol, because a federation shares one
# transport and Frontier needs that one. PWW_HTTP_PROXY stays empty unless a node
# turns out to need a proxy; the job script probes the coordinator before the ranks
# start and refuses to continue if it cannot be reached.
export PWW_HTTP_PROXY="${PWW_HTTP_PROXY:-${http_proxy:-${HTTP_PROXY:-}}}"
export PWW_NO_PROXY="${PWW_NO_PROXY:-localhost,127.0.0.1,::1}"

# --- Environment: container ---------------------------------------------------
# Both images are built from containers/titan-cuda.def (torch 2.9.1+cu128):
#   scripts/liza/build_titan_container_l40s.sh    x86_64, for the L40S node
#   scripts/liza/build_titan_container_gh200.sh   aarch64, for the GH200 node
# Point PWW_CONTAINER at an image that lives somewhere else.
export PWW_CONTAINER="${PWW_CONTAINER:-${PWW_CONTAINER_DEFAULT}}"

# Paths the container must see. The repository is added because it may live in a
# directory Apptainer does not bind by default.
if [[ -z "${PWW_APPTAINER_BIND:-}" ]]; then
    if [[ "${PWW_SCRATCH}" == /nfs/vast/* ]]; then
        PWW_APPTAINER_BIND="/nfs/vast"
    else
        PWW_APPTAINER_BIND="${PWW_SCRATCH}"
    fi
    [[ "${PWW_ROOT}" == "${PWW_APPTAINER_BIND}"/* ]] || PWW_APPTAINER_BIND+=",${PWW_ROOT}"
fi
export PWW_APPTAINER_BIND

# scripts/etp/job_titan_diloco.sh runs run_train.sh INSIDE the container, and
# run_train.sh sources this file again there. Nothing is left to enter at that
# point, and there is no apptainer binary in the image to enter it with.
if [[ -n "${APPTAINER_CONTAINER:-}${SINGULARITY_CONTAINER:-}" ]]; then
    PWW_LAUNCH=()
else
    PWW_LAUNCH=(apptainer exec --nv --bind "${PWW_APPTAINER_BIND}" "${PWW_CONTAINER}")
fi

# One task forks the ranks itself, so there is no per-rank mask to hand out.
pww_cpu_bind() {
    echo "cores"
}

# --- Deployment ---------------------------------------------------------------
pww_titan_env() {
    if [[ "${PWW_ETP_NODE}" == "gh200" ]]; then
        printf 'container\t%s\tsbatch scripts/liza/build_titan_container_gh200.sh\n' "${PWW_CONTAINER}"
    else
        printf 'container\t%s\tsbatch scripts/liza/build_titan_container_l40s.sh\n' "${PWW_CONTAINER}"
    fi
}
