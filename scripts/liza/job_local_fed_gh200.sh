#!/bin/bash
#SBATCH --job-name=pww-gh200-local-fed
#SBATCH --partition=tutti
#SBATCH --constraint=nvidia_grace
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# Self-contained 1-server federated DiLoCo test on GH200 (j21n14).
# Spawns temporary DARL + BlobStore + HTTP/FedMom aggregator on 127.0.0.1 inside
# the allocation, runs Qwen3-0.6B federated rounds on GH200, and verifies merges
# and DARL settlement.
#
#   sbatch scripts/liza/job_local_fed_gh200.sh
#   sbatch --dependency=afterok:279602 scripts/liza/job_local_fed_gh200.sh
set -euo pipefail

export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "${USER}" | cut -d: -f6)}"
PWW_ROOT="${PWW_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
SHARED_ROOT="${PWW_SHARED_ROOT:-/nfs/vast/projects/${USER}/ProjectWorldWide}"

export PWW_SIF="${PWW_SIF:-${SHARED_ROOT}/containers/pww-titan-gh200-aarch64.sif}"
export DATA_ROOT="${DATA_ROOT:-${SHARED_ROOT}}"
export SITE_LABEL="${SITE_LABEL:-gh200}"
export SEQ_LEN="${SEQ_LEN:-2048}"
export LOCAL_BATCH="${LOCAL_BATCH:-4}"
export INNER_STEPS="${INNER_STEPS:-5}"
export NUM_ROUNDS="${NUM_ROUNDS:-2}"

nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
"${PWW_ROOT}/scripts/liza/run_local_federated_test.sh"
