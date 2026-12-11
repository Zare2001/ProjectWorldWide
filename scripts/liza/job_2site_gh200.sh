#!/bin/bash
#SBATCH --job-name=pww-gh200-2site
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

# True 2-site federated DiLoCo & DCLT benchmark on a single GH200 (98 GB HBM3).
# Spawns TWO independent torchrun site processes (gh200-a, gh200-b) sharing the GH200
# (~22 GB VRAM each at local_batch=2), leasing disjoint DARL blocks and synchronizing
# via a local HTTP/BlobStore/FedMom coordinator with --min-clients 2.
#
# All 4 arms use LINEAR LR decay (lr=4.5e-4, warmup=10, decay_ratio=0.5, min_lr=0.05)
# at matched global batch = 4 sequences/step (8,192 tok/step) and log to Trackio:
#   Arm 1: centralized-gb4-linear       (flower=off, batch=4, inner_wd=0.1, excl_1d=true)
#   Arm 2: old-2site-bf16-linear        (min_clients=2, batch=2+2, solo_mom=0.9, inner_wd=0.1, bf16)
#   Arm 3: v2-2site-int8-linear         (min_clients=2, batch=2+2, solo_mom=0.0, mom_warm=2,
#                                        clip=0.5, outer_wd=0.1, inner_wd=0.0, inner_decay=0.5,
#                                        rejoin_warm=5, int8/int8_delta)
#   Arm 4: v2-2site-dclt-qsr-linear     (same as Arm 3 + QSR h0=10..15 + Jensen gauge)
set -euo pipefail

export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "${USER}" | cut -d: -f6)}"
PWW_ROOT="${PWW_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
SHARED_ROOT="${PWW_SHARED_ROOT:-/nfs/vast/projects/${USER}/ProjectWorldWide}"
PWW_SIF="${PWW_SIF:-${SHARED_ROOT}/containers/pww-titan-gh200-aarch64.sif}"

TOKENIZER_DIR="${SHARED_ROOT}/data/tokenizers/qwen3-0.6b"
SHARDS_DIR="${SHARED_ROOT}/data/c4_test-qwen3-2048"
SEQ_LEN=2048
BLOCK_SIZE=4
SEED=42
STAMP="$(date +%Y%m%d-%H%M%S)"
BENCH_DIR="${SHARED_ROOT}/runs/2site-gh200-${STAMP}"
TRACKIO_DIR="${SHARED_ROOT}/trackio"
TRACKIO_PROJECT="${TRACKIO_PROJECT:-pww-gh200-2site-linear}"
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
echo "Corpus     : ${SHARDS_DIR} (${NUM_WINDOWS} windows, block_size=${BLOCK_SIZE})"

pick_ports() {
    run_py -c '
import socket
socks, ports = [], []
for _ in range(5):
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

# =========================================================================
# Arm 1: Centralized Baseline (gb=4, 100 steps, linear decay)
# =========================================================================
run_centralized() {
    local label="centralized-gb4-linear-${STAMP}"
    local arm_dir="${BENCH_DIR}/arm1_centralized"
    mkdir -p "${arm_dir}"/{darl,dump,logs}
    read -r DARL_PORT _ _ RDZV_PORT _ < <(pick_ports)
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
        --training.local_batch_size 4 \
        --training.steps 100 \
        --checkpoint.interval 100 \
        --validation.dataset_path "${PWW_ROOT}/third_party/torchtitan/tests/assets/c4_test" \
        --validation.seq_len "${SEQ_LEN}" \
        --validation.local_batch_size 4 \
        --validation.freq 10 \
        --validation.steps 2 \
        --titan.exclude-1d-weight-decay \
        --darl.url "http://127.0.0.1:${DARL_PORT}" \
        --darl.site "gh200-central" \
        --darl.inner_steps 10 \
        --darl.block_size "${BLOCK_SIZE}" \
        --darl.commit_policy "consumption" \
        > "${arm_dir}/logs/client.log" 2>&1

    kill -TERM "${darl_pid}" 2>/dev/null || true
    wait "${darl_pid}" 2>/dev/null || true
    echo "Arm 1 finished in $(( $(date +%s) - t0 ))s"
}

# =========================================================================
# 2-Site Federated Runner (gh200-a + gh200-b in parallel on same GH200!)
# =========================================================================
run_2site_arm() {
    local dir_name="$1"
    local run_name="$2"
    local num_rounds="$3"
    local total_steps="$4"
    local solo_mom="$5"
    local mom_warmup="$6"
    local max_outer_rel="$7"
    local outer_wd="$8"
    local inner_wd="$9"
    local excl_1d="${10}"
    local inner_decay="${11}"
    local rejoin_warm="${12}"
    local delta_wire="${13}"
    local global_wire="${14}"
    local qsr_h0="${15}"

    local arm_dir="${BENCH_DIR}/${dir_name}"
    mkdir -p "${arm_dir}"/{darl,blobs,global_state,dump_a,dump_b,logs}
    read -r DARL_PORT BLOB_PORT FLOWER_PORT RDZV_A RDZV_B < <(pick_ports)
    local token
    token="$(run_py -c 'import secrets; print(secrets.token_urlsafe(18))')"
    export DARL_TOKEN="${token}" APPTAINERENV_DARL_TOKEN="${token}"

    echo ""
    echo "================ ${run_name} (2 SITES ON GH200) ================"
    echo "  rounds=${num_rounds} steps=${total_steps} | solo_mom=${solo_mom} warm=${mom_warmup} clip=${max_outer_rel} owd=${outer_wd} iwd=${inner_wd} decay=${inner_decay} rejoin=${rejoin_warm} wire=${delta_wire}/${global_wire} qsr=${qsr_h0}"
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

    local extra_agg=()
    if [[ "${qsr_h0}" != "0" ]]; then
        extra_agg+=(--qsr-h0 "${qsr_h0}" --qsr-max 15 --qsr-warmup-steps 10 --jensen-warmup-rounds 2 --pure-eval-every 0)
    fi

    run_py -m pww.central.server \
        --host 127.0.0.1 --port "${FLOWER_PORT}" \
        --protocol http --transport blob \
        --min-clients 2 --num-rounds "${num_rounds}" --round-timeout 600 \
        --darl-port "${DARL_PORT}" --darl-settle \
        --num-samples "${NUM_WINDOWS}" --block-size "${BLOCK_SIZE}" \
        --state-dir "${arm_dir}/global_state" \
        --global-wire-dtype "${global_wire}" \
        --blob-root "${arm_dir}/blobs" \
        --blob-url "http://127.0.0.1:${BLOB_PORT}" \
        --run-id "${dir_name}" \
        --server-learning-rate 0.7 --server-momentum 0.9 \
        --solo-momentum "${solo_mom}" \
        --momentum-warmup-rounds "${mom_warmup}" \
        --max-outer-rel "${max_outer_rel}" \
        --outer-weight-decay "${outer_wd}" \
        --tracker trackio \
        --wandb-project "${TRACKIO_PROJECT}" \
        --wandb-run-name "${run_name}" \
        "${extra_agg[@]}" \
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

    launch_site() {
        local site_id="$1"
        local dump_dir="$2"
        local rdzv_port="$3"
        local seed_val="$4"
        local log_file="$5"
        cd "${PWW_ROOT}"
        APPTAINERENV_PWW_TRACKER="none" \
        run_py -m torch.distributed.run \
            --nnodes=1 --nproc-per-node=1 \
            --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:${rdzv_port}" \
            --role rank --tee 3 \
            -m pww.titan.train \
            --job.config-file "${PWW_ROOT}/configs/titan/qwen3_0.6b_smoke.toml" \
            --job.dump_folder "${dump_dir}" \
            --debug.seed "${seed_val}" \
            --model.hf_assets_path "${TOKENIZER_DIR}" \
            --optimizer.lr 4.5e-4 \
            --optimizer.weight_decay "${inner_wd}" \
            --lr_scheduler.warmup_steps 10 \
            --lr_scheduler.decay_ratio 0.5 \
            --lr_scheduler.decay_type linear \
            --lr_scheduler.min_lr_factor 0.05 \
            --training.dataset_path "${SHARDS_DIR}" \
            --training.seq_len "${SEQ_LEN}" \
            --training.local_batch_size 2 \
            --training.steps "${total_steps}" \
            --checkpoint.interval "${total_steps}" \
            --validation.dataset_path "${PWW_ROOT}/third_party/torchtitan/tests/assets/c4_test" \
            --validation.seq_len "${SEQ_LEN}" \
            --validation.local_batch_size 2 \
            --validation.steps 4 \
            "${excl_flag}" \
            --darl.url "http://127.0.0.1:${DARL_PORT}" \
            --darl.site "${site_id}" \
            --darl.inner_steps 10 \
            --darl.block_size "${BLOCK_SIZE}" \
            --darl.commit_policy "consumption" \
            --flower.enable \
            --flower.protocol http --flower.transport blob \
            --flower.wire_dtype "${delta_wire}" \
            --flower.inner_momentum_decay "${inner_decay}" \
            --flower.rejoin_warmup_steps "${rejoin_warm}" \
            --flower.server_address "127.0.0.1:${FLOWER_PORT}" \
            > "${log_file}" 2>&1
    }

    # Spawn Site A (seed 42) and Site B (seed 137 -> distinct init & data blocks!) concurrently
    launch_site "gh200-a" "${arm_dir}/dump_a" "${RDZV_A}" "42"  "${arm_dir}/logs/site_a.log" &
    local pid_a=$!
    launch_site "gh200-b" "${arm_dir}/dump_b" "${RDZV_B}" "137" "${arm_dir}/logs/site_b.log" &
    local pid_b=$!

    wait "${pid_a}" || echo "WARN: site_a exited non-zero"
    wait "${pid_b}" || echo "WARN: site_b exited non-zero"
    wait "${agg_pid}" || true

    # Capture final DARL status before stopping coordinator
    curl -sf -H "X-DARL-Token: ${token}" "http://127.0.0.1:${DARL_PORT}/status" \
        > "${arm_dir}/logs/darl_status.json" || true

    kill -TERM "${darl_pid}" "${blob_pid}" 2>/dev/null || true
    wait "${darl_pid}" "${blob_pid}" 2>/dev/null || true
    echo "${run_name} finished in $(( $(date +%s) - t0 ))s"
}

run_centralized
run_2site_arm "arm2_old_2site"  "old-2site-bf16-linear-${STAMP}"     "10" "100" "0.9" "0" "0.0" "0.0" "0.1" "false" "1.0" "0" "bfloat16" "bfloat16"   "0"
run_2site_arm "arm3_v2_2site"   "v2-2site-int8-linear-${STAMP}"      "10" "100" "0.0" "2" "0.5" "0.1" "0.0" "true"  "0.5" "5" "int8"     "int8_delta" "0"
run_2site_arm "arm4_v2_dclt"    "v2-2site-dclt-qsr-linear-${STAMP}"  "8"  "150" "0.0" "2" "0.5" "0.1" "0.0" "true"  "0.5" "5" "int8"     "int8_delta" "10"

echo ""
echo "=================================================================="
echo "  TRUE 2-SITE ON GH200 SUMMARY (LINEAR DECAY, TRACKIO LOGGED)"
echo "=================================================================="
run_py - "${BENCH_DIR}" "${TRACKIO_DIR}" <<'PY'
import json, re, sys
from pathlib import Path

ansi = re.compile(r"\x1b\[[0-9;]*m")
root = Path(sys.argv[1])
trackio_dir = Path(sys.argv[2])

def parse_central(arm_dir: Path):
    txt = ansi.sub("", (arm_dir / "logs/client.log").read_text(errors="replace"))
    evals = [(int(s), float(l)) for s, l in re.findall(r"validate step:\s*(\d+)\s+loss:\s*([0-9.]+)", txt)]
    return [(s, l) for s, l in evals if s % 10 == 0]

def parse_2site(arm_dir: Path):
    agg = ansi.sub("", (arm_dir / "logs/aggregator.log").read_text(errors="replace"))
    sa = ansi.sub("", (arm_dir / "logs/site_a.log").read_text(errors="replace"))
    sb = ansi.sub("", (arm_dir / "logs/site_b.log").read_text(errors="replace"))
    evals = [float(x) for x in re.findall(r"held-out loss ([0-9.]+)", agg)]
    trains = [float(x) for x in re.findall(r"Training loss ([0-9.]+)", agg)]
    merges = re.findall(r"round (\d+) merged from (\d+) cluster\(s\) in ([0-9.]+)s", agg)
    jensen = re.findall(r"Jensen gauge.*gap ([+-]?[0-9.]+)", agg)
    rejoins = re.findall(r"applying (\d+)-step local rejoin LR ramp", sa + "\n" + sb)
    ups = [float(x) for x in re.findall(r"uploaded \S+delta\S+: ([0-9.]+) GiB", sa + "\n" + sb)]
    dns = [float(x) for x in re.findall(r"downloaded \S+(?:global|gdelta)\S+: ([0-9.]+) GiB", sa + "\n" + sb)]
    darl_p = arm_dir / "logs/darl_status.json"
    darl = json.loads(darl_p.read_text()) if darl_p.is_file() else {}
    meta_p = arm_dir / "global_state/meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
    return {
        "evals": evals,
        "trains": trains,
        "merges": merges,
        "jensen": jensen,
        "rejoins": rejoins,
        "up": sum(ups) / max(1, len(ups)),
        "dn": sum(dns) / max(1, len(dns)),
        "darl": {k: darl.get(k) for k in ("committed", "leased", "pending", "quarantined")},
        "meta_step": meta.get("global_step"),
        "meta_tok": meta.get("total_tokens"),
        "clusters": {k: v.get("rounds_contributed") for k, v in (meta.get("clusters") or {}).items()},
    }

a1 = parse_central(root / "arm1_centralized")
print("Arm 1 (Centralized gb=4 linear) eval@10..100:", " -> ".join(f"{l:.4f}" for _, l in a1))

for label, dname in [
    ("Arm 2 (Old 2-Site bf16)", "arm2_old_2site"),
    ("Arm 3 (V2  2-Site int8)", "arm3_v2_2site"),
    ("Arm 4 (V2  2-Site DCLT)", "arm4_v2_dclt"),
]:
    r = parse_2site(root / dname)
    print(f"\n{label}:")
    print(f"  eval loss  : {' -> '.join(f'{x:.4f}' for x in r['evals'])}")
    print(f"  train loss : {' -> '.join(f'{x:.4f}' for x in r['trains'])}")
    print(f"  clusters   : {r['clusters']} | global_step={r['meta_step']} | total_tokens={r['meta_tok']:,}")
    print(f"  wire/site  : up {r['up']:.3f} + dn {r['dn']:.3f} = {r['up']+r['dn']:.3f} GiB/rd | rejoin_ramps={r['rejoins']}")
    print(f"  DARL       : {r['darl']}")
    if r["jensen"]:
        print(f"  Jensen gaps: {r['jensen']}")

inbox = trackio_dir / "inbox"
if inbox.is_dir():
    print(f"\nTrackio inbox ({inbox}): {len(list(inbox.iterdir()))} total run dirs")
PY
