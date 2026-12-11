#!/bin/bash
#SBATCH --job-name=pww-build-x86-sif
#SBATCH --partition=tutti
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# Build the x86_64 CUDA Apptainer image on ONE L40S of j20n3 (does not claim the node).
#
#   sbatch scripts/liza/build_titan_container_l40s.sh
#
# Same containers/titan-cuda.def as the GH200 image (flwr pinned to match it), written
# to shared VAST so it is visible from the login node, j20n3 and j21n14.
set -euo pipefail

export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "${USER}" | cut -d: -f6)}"
PWW_ROOT="${PWW_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
SHARED_ROOT="${PWW_SHARED_ROOT:-/nfs/vast/projects/${USER}/ProjectWorldWide}"
DEF="${PWW_ROOT}/containers/titan-cuda.def"
OUT="${OUT:-${SHARED_ROOT}/containers/pww-titan-x86_64.sif}"

[[ "$(uname -m)" == "x86_64" ]] || { echo "ERROR: expected x86_64, got $(uname -m)" >&2; exit 1; }
[[ -r "${DEF}" ]] || { echo "ERROR: missing definition ${DEF}" >&2; exit 1; }
mkdir -p "$(dirname "${OUT}")" "${SHARED_ROOT}/cache/apptainer" "${PWW_ROOT}/logs"

export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${SHARED_ROOT}/cache/apptainer}"
export APPTAINER_TMPDIR="$(mktemp -d "/dev/shm/apptainer-build-${SLURM_JOB_ID:-$$}-XXXXXX")"
trap 'rm -rf "${APPTAINER_TMPDIR}"' EXIT
unset SINGULARITY_BIND SINGULARITY_BINDPATH APPTAINER_BIND APPTAINER_BINDPATH

echo "host       : $(hostname) ($(uname -m)), GPU(s): ${CUDA_VISIBLE_DEVICES:-?}"
echo "definition : ${DEF}"
echo "output     : ${OUT}"

if [[ -e "${OUT}" ]]; then
    echo "${OUT} already exists; backing up"
    mv "${OUT}" "${OUT}.$(date +%Y%m%d%H%M%S).bak"
fi

apptainer build --fakeroot "${OUT}" "${DEF}"
ls -lh "${OUT}"

echo "Quick GPU check:"
apptainer exec --nv "${OUT}" python3 -c \
    "import torch, flwr; print(torch.__version__, flwr.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
