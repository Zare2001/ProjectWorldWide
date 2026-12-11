#!/bin/bash
#SBATCH --job-name=pww-l40s-sweep
#SBATCH --partition=tutti
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# Fast 6-point throughput sweep on ONE L40S of j20n3 (48 GB GDDR6, PCIe), real C4
# (Qwen3 0.6B, OpenEuroLLM 128k, seq_len=2048). Claims one GPU, not the node.
#
#   sbatch scripts/liza/job_sweep_l40s.sh
#
# Same points as job_sweep_gh200.sh, resized for 48 GB: the GH200 needed 34.6 GiB
# at lbs=8/AC=none compiled, so lbs=12+ is dropped and lbs=4 added.
# Every point uses global_batch_size == local_batch_size (grad_accum=1) for 30 steps
# so steady-state metrics (steps 15..30) reflect true hardware step throughput.
set -euo pipefail

export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "${USER}" | cut -d: -f6)}"
PWW_ROOT="${PWW_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
SHARED_ROOT="${PWW_SHARED_ROOT:-/nfs/vast/projects/${USER}/ProjectWorldWide}"
PWW_SIF="${PWW_SIF:-${SHARED_ROOT}/containers/pww-titan-x86_64.sif}"

TOKENIZER_DIR="${SHARED_ROOT}/data/tokenizers/tokenizer-128k"
SHARDS_DIR="${SHARED_ROOT}/data/c4-oellm128k-2048"
STAMP="$(date +%Y%m%d-%H%M%S)"
SWEEP_DIR="${SHARED_ROOT}/runs/l40s-sweep-${STAMP}"
mkdir -p "${SWEEP_DIR}"/{darl,logs} \
    "${SHARED_ROOT}/cache/huggingface" \
    "${SHARED_ROOT}/cache/torch" \
    "${SHARED_ROOT}/cache/triton" \
    "${SHARED_ROOT}/cache/torchinductor"

export PYTHONPATH="${PWW_ROOT}/src:${PWW_ROOT}/third_party/torchtitan${PYTHONPATH:+:${PYTHONPATH}}"
export APPTAINERENV_PYTHONPATH="${PYTHONPATH}"
export HF_HOME="${SHARED_ROOT}/cache/huggingface"
export TORCH_HOME="${SHARED_ROOT}/cache/torch"
export TRITON_CACHE_DIR="${SHARED_ROOT}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${SHARED_ROOT}/cache/torchinductor"
export APPTAINERENV_HF_HOME="${HF_HOME}"
export APPTAINERENV_TORCH_HOME="${TORCH_HOME}"
export APPTAINERENV_TRITON_CACHE_DIR="${TRITON_CACHE_DIR}"
export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR}"
export APPTAINERENV_PWW_TRACKER="none"

run_py() {
    apptainer exec --nv --bind /nfs/vast "${PWW_SIF}" python3 "$@"
}

nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
NUM_WINDOWS="$(run_py -c "import json; print(json.load(open('${SHARDS_DIR}/manifest.json'))['num_windows'])")"
echo "Sweep dir : ${SWEEP_DIR}"
echo "Corpus    : ${SHARDS_DIR} (${NUM_WINDOWS} windows)"

# Start one shared DARL server for realistic dataloader pressure.
read -r DARL_PORT RDZV_BASE < <(run_py -c '
import socket
s1, s2 = socket.socket(), socket.socket()
s1.bind(("127.0.0.1", 0)); s2.bind(("127.0.0.1", 0))
p1, p2 = s1.getsockname()[1], s2.getsockname()[1]
s1.close(); s2.close()
print(p1, p2)
')
TOKEN="$(run_py -c 'import secrets; print(secrets.token_urlsafe(18))')"
export DARL_TOKEN="${TOKEN}" APPTAINERENV_DARL_TOKEN="${TOKEN}"

run_py -m pww.darl.server \
    --host 127.0.0.1 --port "${DARL_PORT}" \
    --num-samples "${NUM_WINDOWS}" --block-size 1024 --seed 42 \
    --state-dir "${SWEEP_DIR}/darl" > "${SWEEP_DIR}/logs/darl.log" 2>&1 &
DARL_PID=$!
trap 'kill "${DARL_PID}" 2>/dev/null || true' EXIT

for _ in $(seq 1 40); do
    if curl -sf -m 2 -H "X-DARL-Token: ${TOKEN}" "http://127.0.0.1:${DARL_PORT}/health" >/dev/null 2>&1; then
        break
    fi
    sleep 0.5
done

# Point runner: run_point <id> <ac_mode> <lbs> <compile_bool>
RESULTS_FILE="${SWEEP_DIR}/results.tsv"
printf "id\tac\tlbs\tcompile\tstatus\tsteady_tps\tsteady_seq_s\tsteady_tflops\tpeak_gib\tstep_s\twall_s\n" > "${RESULTS_FILE}"

run_point() {
    local pid="$1"
    local ac="$2"
    local lbs="$3"
    local comp="$4"
    local log="${SWEEP_DIR}/logs/${pid}.log"
    local dump="${SWEEP_DIR}/dump_${pid}"
    mkdir -p "${dump}"

    local rdzv_port
    rdzv_port="$(run_py -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); p=s.getsockname()[1]; s.close(); print(p)')"

    local comp_flag="--compile.no-enable"
    if [[ "${comp}" == "true" ]]; then
        comp_flag="--compile.enable"
    fi

    echo ""
    echo ">>> [${pid}] ac=${ac} lbs=${lbs} compile=${comp}"
    local t0 t1 rc
    t0="$(date +%s)"
    cd "${PWW_ROOT}"
    set +e
    run_py -m torch.distributed.run \
        --nnodes=1 --nproc-per-node=1 \
        --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:${rdzv_port}" \
        --role rank --tee 3 \
        -m pww.titan.train \
        --job.config-file "${PWW_ROOT}/configs/titan/qwen3_0.6b_c4_central.toml" \
        --job.dump_folder "${dump}" \
        --debug.seed 42 \
        --model.hf_assets_path "${TOKENIZER_DIR}" \
        --activation_checkpoint.mode "${ac}" \
        "${comp_flag}" \
        --training.dataset_path "${SHARDS_DIR}" \
        --training.seq_len 2048 \
        --training.local_batch_size "${lbs}" \
        --training.global_batch_size "${lbs}" \
        --training.steps 30 \
        --metrics.log_freq 5 \
        --checkpoint.no-enable \
        --validation.no-enable \
        --darl.url "http://127.0.0.1:${DARL_PORT}" \
        --darl.site "sweep-${pid}" \
        --darl.inner_steps 30 \
        --darl.block_size 1024 \
        > "${log}" 2>&1
    rc=$?
    set -e
    t1="$(date +%s)"
    local wall=$((t1 - t0))

    run_py - "${pid}" "${ac}" "${lbs}" "${comp}" "${rc}" "${wall}" "${log}" "${RESULTS_FILE}" <<'PY'
import re, sys

pid, ac, lbs_s, comp, rc_s, wall_s, log_path, out_tsv = sys.argv[1:]
lbs, rc, wall = int(lbs_s), int(rc_s), int(wall_s)
txt = open(log_path, errors="replace").read()

# TorchTitan log line format:
# step: 15  loss: 11.7916  grad_norm:  1.1538  memory: 42.40GiB(43.32%)  tps: 59,717  tflops: 289.11  mfu: 29.23%
pat = re.compile(
    r"step:\s*(\d+).*?memory:\s*([0-9.]+)GiB.*?tps:\s*([0-9,]+).*?tflops:\s*([0-9.]+)",
    re.IGNORECASE,
)
rows = []
for m in pat.finditer(txt):
    step = int(m.group(1))
    mem = float(m.group(2))
    tps = float(m.group(3).replace(",", ""))
    tflops = float(m.group(4))
    rows.append((step, mem, tps, tflops))

steady = [r for r in rows if r[0] >= 15]
if rc != 0 or not steady:
    status = "OOM" if ("OutOfMemoryError" in txt or "CUDA out of memory" in txt) else f"ERR({rc})"
    print(f"  STATUS={status} wall={wall}s")
    for line in txt.splitlines()[-12:]:
        print("   ", line)
    with open(out_tsv, "a") as f:
        f.write(f"{pid}\t{ac}\t{lbs}\t{comp}\t{status}\t0\t0\t0\t0\t0\t{wall}\n")
else:
    avg_tps = sum(r[2] for r in steady) / len(steady)
    avg_tflops = sum(r[3] for r in steady) / len(steady)
    peak_mem = max(r[1] for r in rows)
    seq_s = avg_tps / 2048.0
    step_s = (lbs * 2048.0) / avg_tps
    h_5b = (5_000_000_000.0 / avg_tps) / 3600.0
    print(
        f"  OK  tps={avg_tps:,.0f} tok/s  seq/s={seq_s:.1f}  tflops={avg_tflops:.1f}  "
        f"mem={peak_mem:.2f} GiB  step={step_s:.3f}s  5B_est={h_5b:.1f}h  wall={wall}s"
    )
    with open(out_tsv, "a") as f:
        f.write(
            f"{pid}\t{ac}\t{lbs}\t{comp}\tOK\t{avg_tps:.0f}\t{seq_s:.2f}\t"
            f"{avg_tflops:.2f}\t{peak_mem:.2f}\t{step_s:.4f}\t{wall}\n"
        )
PY
}

# Eager points first: they fail fast and tell us what fits in 48 GB
run_point "p1_sel_lbs8_eager"  "selective" 8 "false"
run_point "p2_none_lbs4_eager" "none"      4 "false"
run_point "p3_none_lbs8_eager" "none"      8 "false"

# Compiled points (the GH200 winner was compile + AC=none)
run_point "p4_sel_lbs8_comp"   "selective" 8 "true"
run_point "p5_none_lbs4_comp"  "none"      4 "true"
run_point "p6_none_lbs8_comp"  "none"      8 "true"

# Quick check: does torch.compile add _orig_mod. to named_parameters() or state_dict()?
echo ""
echo "=== CHECKING COMPILE PARAMETER KEYS ==="
run_py - <<'PY'
import torch, torch.nn as nn
m = nn.ModuleDict({"0": nn.Linear(4, 4)})
m["0"] = torch.compile(m["0"])
print("named_parameters:", [k for k, _ in m.named_parameters()])
print("state_dict      :", list(m.state_dict().keys()))
PY

echo ""
echo "=================================================================================================="
echo "  L40S THROUGHPUT SWEEP SUMMARY (Qwen3 0.6B, 128k vocab, seq_len=2048, real C4)"
echo "=================================================================================================="
column -t -s $'\t' "${RESULTS_FILE}"
echo ""
run_py - "${RESULTS_FILE}" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1]), delimiter="\t"))
ok = [r for r in rows if r["status"] == "OK"]
if ok:
    best = max(ok, key=lambda r: float(r["steady_tps"]))
    tps = float(best["steady_tps"])
    h5b = (5e9 / tps) / 3600.0
    print(f"WINNER: {best['id']}  ac={best['ac']} lbs={best['lbs']} compile={best['compile']}")
    print(f"        {tps:,.0f} tok/s ({float(best['steady_seq_s']):.1f} seq/s, {best['steady_tflops']} TFLOP/s, "
          f"{best['peak_gib']} GiB, {best['step_s']} s/step) -> ~{h5b:.1f}h for 5B tokens")
PY
