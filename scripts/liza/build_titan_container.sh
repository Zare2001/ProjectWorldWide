#!/usr/bin/env bash
# Build the x86_64 CUDA Apptainer image (RTX PRO 6000 Blackwell / L40S / TITAN RTX)
# from containers/titan-cuda.def, keeping the image and all build caches/tmp under
# /data/$USER/ProjectWorldWide (off the 300G home quota).
#
#   ./scripts/liza/build_titan_container.sh
#   OUT=/nfs/vast/projects/$USER/ProjectWorldWide/containers/pww-titan-x86_64.sif \
#       ./scripts/liza/build_titan_container.sh
set -euo pipefail

PWW_ROOT="${PWW_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DATA_ROOT="${PWW_DATA_ROOT:-/data/${USER}/ProjectWorldWide}"
ARCH="$(uname -m)"

DEF="${PWW_ROOT}/containers/titan-cuda.def"
OUT="${OUT:-${DATA_ROOT}/containers/pww-titan-${ARCH}.sif}"

[[ -r "${DEF}" ]] || { echo "ERROR: missing definition ${DEF}" >&2; exit 1; }
mkdir -p "$(dirname "${OUT}")" "${DATA_ROOT}/cache/apptainer" "${DATA_ROOT}/tmp"

export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${DATA_ROOT}/cache/apptainer}"
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-$(mktemp -d "${DATA_ROOT}/tmp/apptainer-build-XXXXXX")}"
trap 'rm -rf "${APPTAINER_TMPDIR}"' EXIT

unset SINGULARITY_BIND SINGULARITY_BINDPATH APPTAINER_BIND APPTAINER_BINDPATH

echo "arch       : ${ARCH}"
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
