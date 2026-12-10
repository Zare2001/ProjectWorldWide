#!/bin/bash
#SBATCH --job-name=pww-build-gh200-sif
#SBATCH --partition=tutti
#SBATCH --constraint=nvidia_grace
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# Build the aarch64 GH200 Apptainer image natively on j21n14 (Grace Hopper).
#
#   sbatch scripts/liza/build_titan_container_gh200.sh
#
# Why a SLURM job on j21n14: login-gpu1 is x86_64 with no qemu-aarch64 binfmt,
# so %post for an aarch64 image must run natively on an aarch64 node.
#
# Output defaults to shared VAST storage (/nfs/vast/projects/$USER/ProjectWorldWide)
# because /data is node-local on Liza and $HOME is quota-limited. After the
# build completes you can keep it on VAST (visible on j21n14 + login-gpu1 + r3n3)
# or copy it to login-gpu1:/data/$USER/ProjectWorldWide/containers/.
set -euo pipefail

export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "${USER}" | cut -d: -f6)}"
PWW_ROOT="${PWW_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
SHARED_ROOT="${PWW_SHARED_ROOT:-/nfs/vast/projects/${USER}/ProjectWorldWide}"
DEF="${PWW_ROOT}/containers/titan-cuda.def"
OUT="${OUT:-${SHARED_ROOT}/containers/pww-titan-gh200-aarch64.sif}"

[[ "$(uname -m)" == "aarch64" ]] || {
    echo "ERROR: expected aarch64 (GH200 / j21n14), got $(uname -m)" >&2
    exit 1
}
[[ -r "${DEF}" ]] || { echo "ERROR: missing definition ${DEF}" >&2; exit 1; }

mkdir -p "$(dirname "${OUT}")" "${SHARED_ROOT}/cache/apptainer" "${PWW_ROOT}/logs"

# Stage build temp in /dev/shm (480 GB RAM on j21n14) for fast squashfs packing.
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${SHARED_ROOT}/cache/apptainer}"
export APPTAINER_TMPDIR="$(mktemp -d "/dev/shm/apptainer-build-${SLURM_JOB_ID:-$$}-XXXXXX")"
trap 'rm -rf "${APPTAINER_TMPDIR}"' EXIT

unset SINGULARITY_BIND SINGULARITY_BINDPATH APPTAINER_BIND APPTAINER_BINDPATH

echo "host       : $(hostname) ($(uname -m))"
echo "definition : ${DEF}"
echo "output     : ${OUT}"
echo "cachedir   : ${APPTAINER_CACHEDIR}"
echo "tmpdir     : ${APPTAINER_TMPDIR}"
echo

if [[ -e "${OUT}" ]]; then
    echo "${OUT} already exists; backing up"
    mv "${OUT}" "${OUT}.$(date +%Y%m%d%H%M%S).bak"
fi

apptainer build --fakeroot "${OUT}" "${DEF}"

echo
echo "Built ${OUT}:"
ls -lh "${OUT}"
echo
echo "Quick GPU check on GH200:"
apptainer exec --nv "${OUT}" python3 -c \
    "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
