#!/bin/bash
#SBATCH --job-name=pww-gh200-v2-trackio
#SBATCH --partition=tutti
#SBATCH --constraint=nvidia_grace
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# Matched-seed 3-arm GH200 validation of Fix #4 (decoupled outer WD + 1D exclusion)
# and the full v2 recipe, logged directly into Hugging Face Trackio.
set -euo pipefail

export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "${USER}" | cut -d: -f6)}"
PWW_ROOT="${PWW_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
SHARED_ROOT="${PWW_SHARED_ROOT:-/nfs/vast/projects/${USER}/ProjectWorldWide}"
PWW_SIF="${PWW_SIF:-${SHARED_ROOT}/containers/pww-titan-gh200-aarch64.sif}"

TOKENIZER_DIR="${SHARED_ROOT}/data/tokenizers/qwen3-0.6b"
SHARDS_DIR="${SHARED_ROOT}/data/c4_test-qwen3-2048"
SEQ_LEN=2048
LOCAL_BATCH=4
INNER_STEPS=10
NUM_ROUNDS=10
TOTAL_STEPS=100
BLOCK_SIZE=16
SEED=42
STAMP="$(date +%Y%m%d-%H%M%S)"
BENCH_DIR="${SHARED_ROOT}/runs/v2-trackio-gh200-${STAMP}"
TRACKIO_DIR="${SHARED_ROOT}/trackio"
TRACKIO_PROJECT="${TRACKIO_PROJECT:-pww-gh200-v2-ab}"
mkdir -p "${BENCH_DIR}" "${TRACKIO_DIR}" "${SHARED_ROOT}/cache/huggingface" "${SHARED_ROOT}/cache/torch" "${SHARED_ROOT}/cache/triton"

export PYTHONPATH="${PWW_ROOT}/src:${PWW_ROOT}/third_party/torchtitan${PYTHONPATH:+:${PYTHONPATH}}"
export APPTAINERENV_PYTHONPATH="${PYTHONPATH}"
export HF_HOME="${SHARED_ROOT}/cache/huggingface"
export TORCH_HOME="${SHARED_ROOT}/cache/torch"
export TRITON_CACHE_DIR="${SHARED_ROOT}/cache/triton"
export TRACKIO_DIR
export APPTAINERENV_HF_HOME="${HF_HOME}"
export APPTAINERENV_TORCH_HOME="${TORCH_HOME}"
export APPTAINERENV_TRITON_CACHE_DIR="${TRITON_CACHE_DIR}"
export APPTAINERENV_TRACKIO_DIR="${TRACKIO_DIR}"

run_py() {
    apptainer exec --nv --bind /nfs/vast "${PWW_SIF}" python3 "$@"
}

nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
NUM_WINDOWS="$(run_py -c "import json; print(json.load(open('${SHARDS_DIR}/manifest.json'))['num_windows'])")"
echo "Bench dir  : ${BENCH_DIR}"
echo "Trackio dir: ${TRACKIO_DIR} (project=${TRACKIO_PROJECT})"
echo "Geometry   : num_windows=${NUM_WINDOWS} | steps=${TOTAL_STEPS} (${NUM_ROUNDS}x${INNER_STEPS})"

pick_ports() {
    run_py -c '
import socket
socks, ports = [], []
for _ in range(4):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    ports.append(s.getsockname()[1])
    socks.append(s)
for s in socks:
    s.close()
print(*ports)
'
}

wait_health() {
    local token="$1"
    shift
    for endpoint in "$@"; do
        local ok=0
        for _ in $(seq 1 40); do
            if curl -sf -m 2 -H "X-DARL-Token: ${token}" "${endpoint}" >/dev/null 2>&1; then
                ok=1
                break
            fi
            sleep 0.5
        done
        if [[ "${ok}" != "1" ]]; then
            echo "ERROR: ${endpoint} unhealthy" >&2
            return 1
        fi
    done
}

run_centralized() {
    local label="centralized-hot-excl1d-${STAMP}"
    local arm_dir="${BENCH_DIR}/arm1_centralized"
    mkdir -p "${arm_dir}"/{darl,dump,logs}
    read -r DARL_PORT _ _ RDZV_PORT < <(pick_ports)
    local token
    token="$(run_py -c 'import secrets; print(secrets.token_urlsafe(18))')"
    export DARL_TOKEN="${token}" APPTAINERENV_DARL_TOKEN="${token}"

    echo ""
    echo "================ ARM 1: ${label} ================"
    local t0
    t0="$(date +%s)"
    run_py -m pww.darl.server \
        --host 127.0.0.1 --port "${DARL_PORT}" \
        --num-samples "${NUM_WINDOWS}" --block-size "${BLOCK_SIZE}" --seed 42 \
        --state-dir "${arm_dir}/darl" > "${arm_dir}/logs/darl.log" 2>&1 &
    local darl_pid=$!
    wait_health "${token}" "http://127.0.0.1:${DARL_PORT}/health"

    cd "${PWW_ROOT}"
    APPTAINERENV_PWW_TRACKER="trackio" \
    APPTAINERENV_TRACKIO_PROJECT="${TRACKIO_PROJECT}" \
    APPTAINERENV_TRACKIO_RUN_NAME="${label}" \
    run_py -m torch.distributed.run \
        --nnodes=1 --nproc-per-node=1 \
        --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:${RDZV_PORT}" \
        --role rank --tee 3 \
        -m pww.titan.train \
        --job.config-file "${PWW_ROOT}/configs/titan/qwen3_0.6b_smoke.toml" \
        --job.dump_folder "${arm_dir}/dump" \
        --debug.seed "${SEED}" \
        --model.hf_assets_path "${TOKENIZER_DIR}" \
        --optimizer.lr 4.5e-4 \
        --optimizer.weight_decay 0.1 \
        --lr_scheduler.warmup_steps 10 \
        --lr_scheduler.decay_ratio 0.5 \
        --lr_scheduler.decay_type linear \
        --lr_scheduler.min_lr_factor 0.05 \
        --training.dataset_path "${SHARDS_DIR}" \
        --training.seq_len "${SEQ_LEN}" \
        --training.local_batch_size "${LOCAL_BATCH}" \
        --training.steps "${TOTAL_STEPS}" \
        --checkpoint.interval "${TOTAL_STEPS}" \
        --validation.dataset_path "${PWW_ROOT}/third_party/torchtitan/tests/assets/c4_test" \
        --validation.seq_len "${SEQ_LEN}" \
        --validation.local_batch_size "${LOCAL_BATCH}" \
        --validation.freq "${INNER_STEPS}" \
        --validation.steps 2 \
        --titan.exclude-1d-weight-decay \
        --darl.url "http://127.0.0.1:${DARL_PORT}" \
        --darl.site "gh200-central" \
        --darl.inner_steps "${INNER_STEPS}" \
        --darl.block_size "${BLOCK_SIZE}" \
        --darl.commit_policy "consumption" \
        > "${arm_dir}/logs/client.log" 2>&1

    kill -TERM "${darl_pid}" 2>/dev/null || true
    wait "${darl_pid}" 2>/dev/null || true
    local t1
    t1="$(date +%s)"
    echo "Arm 1 finished in $((t1 - t0))s"
}

run_fed_arm() {
    local dir_name="$1"
    local run_name="$2"
    local mom_warmup="$3"
    local max_outer_rel="$4"
    local outer_wd="$5"
    local inner_wd="$6"
    local excl_1d="$7"
    local inner_decay="$8"
    local delta_wire="$9"
    local global_wire="${10}"

    local arm_dir="${BENCH_DIR}/${dir_name}"
    mkdir -p "${arm_dir}"/{darl,blobs,global_state,dump,logs}
    read -r DARL_PORT BLOB_PORT FLOWER_PORT RDZV_PORT < <(pick_ports)
    local token
    token="$(run_py -c 'import secrets; print(secrets.token_urlsafe(18))')"
    export DARL_TOKEN="${token}" APPTAINERENV_DARL_TOKEN="${token}"

    echo ""
    echo "================ ${run_name} ================"
    echo "  eta=0.7, beta=0.9 (solo_full_step=False) | mom_warm=${mom_warmup} clip=${max_outer_rel} outer_wd=${outer_wd} inner_wd=${inner_wd} excl_1d=${excl_1d} inner_decay=${inner_decay} wire=${delta_wire}/${global_wire}"
    local t0
    t0="$(date +%s)"

    run_py -m pww.darl.server \
        --host 127.0.0.1 --port "${DARL_PORT}" \
        --num-samples "${NUM_WINDOWS}" --block-size "${BLOCK_SIZE}" --seed 42 \
        --state-dir "${arm_dir}/darl" > "${arm_dir}/logs/darl.log" 2>&1 &
    local darl_pid=$!

    run_py -m pww.central.blobstore \
        --host 127.0.0.1 --port "${BLOB_PORT}" \
        --root "${arm_dir}/blobs" > "${arm_dir}/logs/blobstore.log" 2>&1 &
    local blob_pid=$!

    run_py -m pww.central.server \
        --host 127.0.0.1 --port "${FLOWER_PORT}" \
        --protocol http --transport blob \
        --min-clients 1 --num-rounds "${NUM_ROUNDS}" --round-timeout 600 \
        --darl-port "${DARL_PORT}" --darl-settle \
        --num-samples "${NUM_WINDOWS}" --block-size "${BLOCK_SIZE}" \
        --state-dir "${arm_dir}/global_state" \
        --global-wire-dtype "${global_wire}" \
        --blob-root "${arm_dir}/blobs" \
        --blob-url "http://127.0.0.1:${BLOB_PORT}" \
        --run-id "${dir_name}" \
        --server-learning-rate 0.7 --server-momentum 0.9 \
        --no-solo-full-step \
        --momentum-warmup-rounds "${mom_warmup}" \
        --max-outer-rel "${max_outer_rel}" \
        --outer-weight-decay "${outer_wd}" \
        --tracker trackio \
        --wandb-project "${TRACKIO_PROJECT}" \
        --wandb-run-name "${run_name}" \
        > "${arm_dir}/logs/aggregator.log" 2>&1 &
    local agg_pid=$!

    wait_health "${token}" \
        "http://127.0.0.1:${DARL_PORT}/health" \
        "http://127.0.0.1:${BLOB_PORT}/health" \
        "http://127.0.0.1:${FLOWER_PORT}/health"

    local excl_flag="--titan.no-exclude-1d-weight-decay"
    if [[ "${excl_1d}" == "true" ]]; then
        excl_flag="--titan.exclude-1d-weight-decay"
    fi

    cd "${PWW_ROOT}"
    APPTAINERENV_PWW_TRACKER="none" \
    run_py -m torch.distributed.run \
        --nnodes=1 --nproc-per-node=1 \
        --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:${RDZV_PORT}" \
        --role rank --tee 3 \
        -m pww.titan.train \
        --job.config-file "${PWW_ROOT}/configs/titan/qwen3_0.6b_smoke.toml" \
        --job.dump_folder "${arm_dir}/dump" \
        --debug.seed "${SEED}" \
        --model.hf_assets_path "${TOKENIZER_DIR}" \
        --optimizer.lr 4.5e-4 \
        --optimizer.weight_decay "${inner_wd}" \
        --lr_scheduler.warmup_steps 10 \
        --lr_scheduler.decay_ratio 0.5 \
        --lr_scheduler.decay_type linear \
        --lr_scheduler.min_lr_factor 0.05 \
        --training.dataset_path "${SHARDS_DIR}" \
        --training.seq_len "${SEQ_LEN}" \
        --training.local_batch_size "${LOCAL_BATCH}" \
        --training.steps "${TOTAL_STEPS}" \
        --checkpoint.interval "${TOTAL_STEPS}" \
        --validation.dataset_path "${PWW_ROOT}/third_party/torchtitan/tests/assets/c4_test" \
        --validation.seq_len "${SEQ_LEN}" \
        --validation.local_batch_size "${LOCAL_BATCH}" \
        --validation.steps 2 \
        "${excl_flag}" \
        --darl.url "http://127.0.0.1:${DARL_PORT}" \
        --darl.site "gh200" \
        --darl.inner_steps "${INNER_STEPS}" \
        --darl.block_size "${BLOCK_SIZE}" \
        --darl.commit_policy "consumption" \
        --flower.enable \
        --flower.protocol http --flower.transport blob \
        --flower.wire_dtype "${delta_wire}" \
        --flower.inner_momentum_decay "${inner_decay}" \
        --flower.server_address "127.0.0.1:${FLOWER_PORT}" \
        > "${arm_dir}/logs/client.log" 2>&1

    wait "${agg_pid}" || true
    kill -TERM "${darl_pid}" "${blob_pid}" 2>/dev/null || true
    wait "${darl_pid}" "${blob_pid}" 2>/dev/null || true
    local t1
    t1="$(date +%s)"
    echo "${run_name} finished in $((t1 - t0))s"
}

run_centralized
run_fed_arm "arm2_old_inner_wd" "old-fedmom-eta07-inner-wd-${STAMP}" "0" "0.0" "0.0" "0.1" "false" "1.0" "bfloat16" "bfloat16"
run_fed_arm "arm3_v2_outer_wd"  "v2-fedmom-outer-wd-int8-${STAMP}"   "2" "0.5" "0.1" "0.0" "true"  "0.5" "int8"     "int8_delta"

echo ""
echo "=================================================================="
echo "  GH200 V2 OUTER-WD + TRACKIO VALIDATION SUMMARY (100 steps)"
echo "=================================================================="
run_py - "${BENCH_DIR}" "${TRACKIO_DIR}" "${TRACKIO_PROJECT}" <<'PY'
import json, re, sqlite3, sys
from pathlib import Path

ansi = re.compile(r"\x1b\[[0-9;]*m")
root = Path(sys.argv[1])
trackio_dir = Path(sys.argv[2])
project = sys.argv[3]

def parse_central(arm_dir: Path):
    txt = ansi.sub("", (arm_dir / "logs/client.log").read_text(errors="replace"))
    evals = [(int(s), float(l)) for s, l in re.findall(r"validate step:\s*(\d+)\s+loss:\s*([0-9.]+)", txt)]
    return [(s, l) for s, l in evals if s % 10 == 0]

def parse_fed(arm_dir: Path):
    agg = ansi.sub("", (arm_dir / "logs/aggregator.log").read_text(errors="replace"))
    cli = ansi.sub("", (arm_dir / "logs/client.log").read_text(errors="replace"))
    evals = [float(x) for x in re.findall(r"held-out loss ([0-9.]+)", agg)]
    drifts = [float(x) for x in re.findall(r"drift ([0-9.]+)", agg)]
    ups = [float(x) for x in re.findall(r"uploaded \S+delta\S+: ([0-9.]+) GiB", cli)]
    dns = [float(x) for x in re.findall(r"downloaded \S+(?:global|gdelta)\S+: ([0-9.]+) GiB", cli)]
    return {
        "evals": list(zip(range(10, 10 * len(evals) + 1, 10), evals)),
        "drifts": drifts,
        "wire": (sum(ups) / max(1, len(ups))) + (sum(dns) / max(1, len(dns))),
    }

a1 = parse_central(root / "arm1_centralized")
a2 = parse_fed(root / "arm2_old_inner_wd")
a3 = parse_fed(root / "arm3_v2_outer_wd")

print("Arm 1 (Centralized hot+excl1d)  eval@10..100:", " -> ".join(f"{l:.4f}" for _, l in a1))
print("Arm 2 (Old FedMom inner_wd=0.1) eval@10..100:", " -> ".join(f"{l:.4f}" for _, l in a2["evals"]))
print("                                wire        :", f"{a2['wire']:.3f} GiB/rd")
print("Arm 3 (V2 FedMom outer_wd+int8) eval@10..100:", " -> ".join(f"{l:.4f}" for _, l in a3["evals"]))
print("                                wire        :", f"{a3['wire']:.3f} GiB/rd")

# Summarize Trackio records (works for both NFS JSONL inbox and SQLite DB)
inbox = trackio_dir / "inbox"
if inbox.is_dir():
    run_counts = {}
    for jf in sorted(inbox.rglob("*.jsonl")):
        for line in jf.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            rn = rec.get("run_name") or rec.get("name") or jf.parent.name
            run_counts[rn] = run_counts.get(rn, 0) + 1
    print(f"\nTrackio NFS inbox ({inbox}): {len(run_counts)} run(s)")
    for rn, cnt in sorted(run_counts.items()):
        print(f"  {rn:50s} records={cnt}")
db_path = trackio_dir / f"{project}.db"
if db_path.is_file():
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT run_name, COUNT(*), MAX(step) FROM metrics GROUP BY run_name ORDER BY run_name").fetchall()
    print(f"\nTrackio SQLite ({db_path}):")
    for rname, cnt, max_s in rows:
        print(f"  {rname:50s} rows={cnt} max_step={max_s}")
    conn.close()
PY
