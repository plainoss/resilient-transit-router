#!/usr/bin/env bash
# Stage 3B Remote GPU Live-Only Training Runner: s3_l4_live_only_v1 || s3_l3_live_only_v1
# Target VM: Nebius eu-south1 `gpu-rtx6000-a` (1gpu-24vcpu-218gb, ~$1.80/hr, SOFT_CAP_USD=3.50, HARD_CAP_USD=4.50)
#
# Required env vars (real runs):
#   R2_STAGE_PREFIX    e.g. r2:<bucket>/stage3_live_2024_2025
#   VM_CREATED_EPOCH   cloud VM creation unix timestamp (NEVER script relaunch time!)
# Optional env vars:
#   HOURLY_USD         default 1.80
#   SOFT_CAP_USD       default 3.50
#   HARD_CAP_USD       default 4.50
#   AGG_MODE           default scatter_max (padded_reducemax | scatter_max | softcap_add)
#   EPOCHS             default 12
#   PARALLEL_ARMS      default 2 (s3_l4_live_only_v1 || s3_l3_live_only_v1 if RAM >= 130 GiB)
#   STAGGER_SEC        default 60 (delay before launching 2nd concurrent arm)
#   DRY_RUN            set to 1 (or pass --dry-run) for $0 local print-only check
#
# Usage:
#   bash pipeline/phase2/run_stage3_live_gpu.sh --dry-run
#   R2_STAGE_PREFIX=... VM_CREATED_EPOCH=... bash pipeline/phase2/run_stage3_live_gpu.sh

set -euo pipefail

DRY_RUN="${DRY_RUN:-0}"
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      echo "Usage: $0 [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

if [ "$DRY_RUN" = "1" ]; then
  R2_STAGE_PREFIX="${R2_STAGE_PREFIX:-r2:<bucket>/stage3_live_2024_2025}"
  VM_CREATED_EPOCH="${VM_CREATED_EPOCH:-0}"
else
  R2_STAGE_PREFIX="${R2_STAGE_PREFIX:?R2_STAGE_PREFIX must be set (e.g. r2:<bucket>/stage3_live_2024_2025)}"
  VM_CREATED_EPOCH="${VM_CREATED_EPOCH:?VM_CREATED_EPOCH must be set to cloud created_at epoch}"
  if ! [[ "$VM_CREATED_EPOCH" =~ ^[0-9]+$ ]] || [ "$VM_CREATED_EPOCH" -le 0 ]; then
    echo "REFUSING TO RUN: VM_CREATED_EPOCH must be a positive unix timestamp." >&2
    exit 2
  fi
fi

WORK="${WORK:-${HOME}/rtr_stage3_gpu}"
OUT_DIR="${WORK}/out"
LOG_DIR="${WORK}/logs/stage3_gpu"
HOURLY_USD="${HOURLY_USD:-1.80}"
SOFT_CAP_USD="${SOFT_CAP_USD:-3.50}"
HARD_CAP_USD="${HARD_CAP_USD:-4.50}"
AGG_MODE="${AGG_MODE:-scatter_max}"
EPOCHS="${EPOCHS:-12}"
EVAL_SNAPS_PER_BATCH="${EVAL_SNAPS_PER_BATCH:-2}"
PARALLEL_ARMS="${PARALLEL_ARMS:-2}"
STAGGER_SEC="${STAGGER_SEC:-60}"
MIN_FREE_RAM_GIB_PARALLEL="${MIN_FREE_RAM_GIB_PARALLEL:-130}"
AUTO_POWEROFF="${AUTO_POWEROFF:-0}"

CACHE_LIVE_DIR="${WORK}/data/processed/gnn_cache_live"
FEAT_LIVE_DIR="${WORK}/data/processed/features_live"
SNAP_V7_DIR="${WORK}/data/processed/snapshots_v7"
MANIFEST_SCALER_REL="data/processed/gnn_cache_live/scaler_stats.pt"

GPU_MON_PID=""
ACTIVE_PIDS=()
BUDGET_STOP_FILE="${WORK}/.budget_stop_gpu"

run_cmd() {
  if [ "$DRY_RUN" = "1" ]; then
    printf '[dry-run] %q' "$1"; shift
    for a in "$@"; do printf ' %q' "$a"; done
    printf '\n'
    return 0
  fi
  "$@"
}

budget_elapsed_usd() {
  if [ "$DRY_RUN" = "1" ]; then
    echo "0.0000"
    return 0
  fi
  python3 -c "import time; print(round((max(0.0, time.time() - ${VM_CREATED_EPOCH}) / 3600.0) * ${HOURLY_USD}, 4))"
}

check_budget() {
  local label="$1"
  local spend
  spend="$(budget_elapsed_usd)"
  echo "[budget][$(date -u +%H:%M:%SZ)] stage=${label} spend=\$${spend} / soft_cap=\$${SOFT_CAP_USD} (hard=\$${HARD_CAP_USD})"
  if [ "$DRY_RUN" = "1" ]; then
    return 0
  fi
  python3 -c "import sys; sys.exit(0 if float('${spend}') < float('${SOFT_CAP_USD}') else 1)"
}

remaining_sec() {
  if [ "$DRY_RUN" = "1" ]; then
    echo "7000"
    return 0
  fi
  python3 -c "import time; max_s=(${SOFT_CAP_USD}/${HOURLY_USD})*3600.0; print(max(60, int(max_s - (time.time() - ${VM_CREATED_EPOCH}))))"
}

free_ram_gib() {
  if [ "$DRY_RUN" = "1" ]; then
    echo "200"
    return 0
  fi
  free -g 2>/dev/null | awk '/^Mem:/ {print $7}' || echo "0"
}

rclone_copy_safe() {
  local src="$1" dst="$2"
  shift 2
  run_cmd timeout --signal=TERM "$(remaining_sec)" rclone copy \
    --s3-no-check-bucket --retries 5 --low-level-retries 10 \
    --exclude ".env*" --exclude "*secret*" --exclude "*credentials*" --exclude "*.key" --exclude "*.pem" \
    --exclude "*rclone*" \
    "$@" "$src" "$dst"
}

wait_pid_checked() {
  local pid="$1" label="$2" rc=0
  wait "$pid" || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "[ERROR] Background arm '${label}' (pid=${pid}) failed rc=${rc}!" >&2
    return "$rc"
  fi
  echo "[OK] Background arm '${label}' (pid=${pid}) exited cleanly."
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  for pid in "${ACTIVE_PIDS[@]:-}"; do
    if [ -n "$pid" ]; then
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  if [ -n "${GPU_MON_PID}" ]; then
    pkill -TERM -P "$GPU_MON_PID" 2>/dev/null || true
    kill -TERM "$GPU_MON_PID" 2>/dev/null || true
  fi
  if [ "$DRY_RUN" != "1" ]; then
    # Always wipe R2 credentials and stray secrets on exit
    rm -f "${HOME}/.config/rclone/rclone.conf" "${WORK}/.rclone.conf" "${WORK}/.env"* "${BUDGET_STOP_FILE}" || true
    if [ "$AUTO_POWEROFF" = "1" ]; then
      echo "[stage3-gpu] Safe shutdown (rc=${rc})..."
      sudo -n shutdown -h now || true
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

echo "=== Stage 3B GPU Live-Only Training (gpu-rtx6000-a, \$${HOURLY_USD}/hr, soft_cap=\$${SOFT_CAP_USD}, agg=${AGG_MODE}, epochs=${EPOCHS}, parallel=${PARALLEL_ARMS}, dry_run=${DRY_RUN}) ==="
run_cmd mkdir -p "$WORK" "$OUT_DIR" "$LOG_DIR" "${WORK}/data/processed"

if [ "$DRY_RUN" != "1" ]; then
  # 30s GPU/VRAM/RAM telemetry logger + 10-min <20% GPU idle watchdog + hard budget guard
  (
    idle_streak=0
    while true; do
      ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      gpu_stat="$(nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw --format=csv,noheader,nounits 2>/dev/null || echo 'na,na,na,na,na')"
      ram_stat="$(free -m 2>/dev/null | awk '/^Mem:/ {print $3","$2}' || echo 'na,na')"
      spend="$(budget_elapsed_usd)"
      echo "${ts},${gpu_stat},${ram_stat},${spend}" >> "${LOG_DIR}/telemetry.csv"

      util="$(echo "${gpu_stat}" | cut -d',' -f1 | tr -d ' ')"
      if [[ "${util}" =~ ^[0-9]+$ ]] && [ "${util}" -lt 20 ]; then
        idle_streak=$((idle_streak + 1))
        if [ "${idle_streak}" -eq 20 ]; then
          echo "[watchdog][${ts}][WARN] GPU utilization <20% for 10 consecutive minutes (${idle_streak}x30s)!" | tee -a "${LOG_DIR}/watchdog.log"
        fi
      else
        idle_streak=0
      fi

      over="$(python3 -c "s=float('${spend}'); print('hard' if s>=${HARD_CAP_USD} else ('soft' if s>=${SOFT_CAP_USD} else '0'))")"
      if [ "$over" != "0" ]; then
        echo "[watchdog][${ts}] ${over} BUDGET LIMIT HIT: spend=\$${spend} soft=\$${SOFT_CAP_USD} hard=\$${HARD_CAP_USD}" | tee -a "${LOG_DIR}/watchdog.log" >&2
        echo "$over" > "$BUDGET_STOP_FILE"
        kill -TERM $$ 2>/dev/null || true
        break
      fi
      sleep 30
    done
  ) &
  GPU_MON_PID=$!

  echo "[boot][$(date -u +%H:%M:%SZ)] Host GPU:"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi
check_budget "start"

# 1. Install rclone + libgomp1 if missing & pull staged Stage 3A live-only bundle from R2
if [ "$DRY_RUN" != "1" ] && { ! command -v rclone >/dev/null 2>&1 || ! dpkg -s libgomp1 >/dev/null 2>&1; }; then
  echo "[setup] Installing rclone and libgomp1..."
  sudo apt-get update -qq && sudo apt-get install -y -qq rclone curl unzip libgomp1 >/dev/null
fi

echo "[pull] Pulling code_pipeline.tar.gz + staged live-only artifacts from ${R2_STAGE_PREFIX}..."
rclone_copy_safe "${R2_STAGE_PREFIX%/}/code_pipeline.tar.gz" "${WORK}/" --transfers 4
run_cmd timeout --signal=TERM "$(remaining_sec)" tar -xzf "${WORK}/code_pipeline.tar.gz" -C "${WORK}/"
rclone_copy_safe "${R2_STAGE_PREFIX%/}/gnn_cache_live/" "${CACHE_LIVE_DIR}/" --transfers 16 --checkers 16
rclone_copy_safe "${R2_STAGE_PREFIX%/}/features_live/" "${FEAT_LIVE_DIR}/" --transfers 16 --checkers 16
rclone_copy_safe "${R2_STAGE_PREFIX%/}/snapshots_v7/" "${SNAP_V7_DIR}/" \
  --exclude "_aux_*.parquet" --exclude ".bv_v5_work/**" --transfers 8 --checkers 16

if [ "$DRY_RUN" != "1" ]; then
  for req in \
    "${CACHE_LIVE_DIR}/cache_manifest.json" \
    "${CACHE_LIVE_DIR}/scaler_stats.pt" \
    "${SNAP_V7_DIR}/snapshots_train_v5.parquet" \
    "${SNAP_V7_DIR}/snapshots_val.parquet" \
    "${SNAP_V7_DIR}/snapshots_test.parquet" \
    "${FEAT_LIVE_DIR}/features_train_v5.parquet" \
    "${FEAT_LIVE_DIR}/features_val.parquet" \
    "${FEAT_LIVE_DIR}/features_test.parquet"; do
    if [ ! -f "$req" ]; then
      echo "[ERROR] Missing required staged artifact: ${req}" >&2
      exit 1
    fi
  done
  du -sh "${WORK}/data/processed/"*
fi
check_budget "after_pull"

# 2. Setup CUDA Python environment
if [ "$DRY_RUN" = "1" ]; then
  PY_BIN="${WORK}/.venv/bin/python"
  run_cmd uv venv "${WORK}/.venv" --python 3.12
  run_cmd timeout --signal=TERM "$(remaining_sec)" uv pip install --python "$PY_BIN" torch --index-url https://download.pytorch.org/whl/cu128
  run_cmd timeout --signal=TERM "$(remaining_sec)" uv pip install --python "$PY_BIN" numpy pyarrow pandas scipy scikit-learn psutil onnx onnxscript onnxruntime-gpu
else
  cd "$WORK"
  if ! command -v uv >/dev/null 2>&1; then
    timeout --signal=TERM "$(remaining_sec)" bash -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
    export PATH="${HOME}/.local/bin:${PATH}"
  fi
  if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    if [ ! -x "${WORK}/.venv/bin/python" ]; then
      uv venv --system-site-packages "${WORK}/.venv"
    fi
    PY_BIN="${WORK}/.venv/bin/python"
  else
    if [ ! -x "${WORK}/.venv/bin/python" ]; then
      uv venv "${WORK}/.venv" --python 3.12
    fi
    PY_BIN="${WORK}/.venv/bin/python"
    timeout --signal=TERM "$(remaining_sec)" uv pip install --python "$PY_BIN" torch --index-url https://download.pytorch.org/whl/cu128
  fi
  echo "[env] Using PY_BIN=${PY_BIN}"
  timeout --signal=TERM "$(remaining_sec)" uv pip install --python "$PY_BIN" --break-system-packages numpy pyarrow pandas scipy scikit-learn psutil onnx onnxscript onnxruntime-gpu
fi
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${WORK}${PYTHONPATH:+:${PYTHONPATH}}"

# 3. Hard pre-flight assertions on live-only schema & train_rtrm_bakeoff compatibility
if [ "$DRY_RUN" = "1" ]; then
  echo "[dry-run] assert cache_manifest/scaler_stats: 78 num_cols, 26 mask_cols, edge_types==['trip_next'], edge_attr_dims=={'trip_next': 1}, len(owner_vocab)<=80, x_mask_missing_is_one==false, prior_mode=='none', pair_margin_semantics=='scheduled_only'"
  echo "[dry-run] pre-flight check: train_rtrm_bakeoff._slice_chunk_batch supports trip_next-only 1-dim chunks"
else
  "$PY_BIN" -c "
import json, torch
m = json.load(open('${CACHE_LIVE_DIR}/cache_manifest.json'))
s = torch.load('${CACHE_LIVE_DIR}/scaler_stats.pt', map_location='cpu', weights_only=True)
assert len(s['num_cols']) == 78, f\"Expected 78 num_cols, got {len(s['num_cols'])}\"
assert len(s['nullable_cols']) == 26, f\"Expected 26 mask_cols, got {len(s['nullable_cols'])}\"
assert len(s['cat_cols']) == 3, f\"Expected 3 cat_cols, got {len(s['cat_cols'])}\"
assert m.get('edge_types') == ['trip_next'], f\"Expected ['trip_next'], got {m.get('edge_types')}\"
assert m.get('edge_attr_dims') == {'trip_next': 1}, f\"Expected {{'trip_next': 1}}, got {m.get('edge_attr_dims')}\"
assert len(s['owner_vocab']) <= 80, f\"Expected owner_vocab <= 80, got {len(s['owner_vocab'])}\"
assert m.get('pair_margin_semantics') == 'scheduled_only', f\"Bad pair_margin_semantics: {m.get('pair_margin_semantics')}\"
assert m.get('x_mask_missing_is_one') is False, f\"Bad x_mask_missing_is_one: {m.get('x_mask_missing_is_one')}\"
assert m.get('prior_mode') == 'none', f\"Bad prior_mode: {m.get('prior_mode')}\"
print(f\"[verify] live-only schema OK: num={len(s['num_cols'])}, mask={len(s['nullable_cols'])}, edge={m['edge_attr_dims']}, owner={len(s['owner_vocab'])}, pair_margin=scheduled_only\")

# Fast 0.01s compatibility check against train_rtrm_bakeoff._slice_chunk_batch
import numpy as np
from pipeline.phase2 import train_rtrm_bakeoff as tb
ch_dummy = {
    'n_snaps': 1, 'n_nodes': 2,
    'node_ptr': torch.tensor([0, 2], dtype=torch.int64),
    'row_idx': torch.tensor([0, 1], dtype=torch.int32),
    'edge_index': {'trip_next': torch.tensor([[0], [1]], dtype=torch.int32)},
    'edge_attr': {'trip_next': torch.tensor([[5.0]], dtype=torch.float16)},
    'edge_ptr': {'trip_next': torch.tensor([0, 1], dtype=torch.int64)},
}
st_dummy = {
    'x_num': np.zeros((2, 78), dtype=np.float32),
    'x_mask': np.ones((2, 26), dtype=np.float32),
    'x_cat': np.zeros((2, 3), dtype=np.int64),
    'y_obs_up': np.zeros(2, dtype=np.float32),
    'y_pb0': np.ones(2, dtype=np.float32),
}
feed = tb._slice_chunk_batch(ch_dummy, st_dummy, None, 0, 1, 'scatter_max', pair_margin_is_scheduled=True, edge_types=['trip_next'], edge_attr_dim=1)
assert feed['edge_attr'].shape == (1, 1), f\"train_rtrm_bakeoff._slice_chunk_batch produced edge_attr shape {feed['edge_attr'].shape}; expected (1, 1) — patch _slice_chunk_batch/_eval_transfers_test_chunks to use manifest edge_types & edge_attr_dims!\"
print('[verify] train_rtrm_bakeoff._slice_chunk_batch live-only compat OK')
"
fi
check_budget "after_env"

# 4. Run live-only arms (s3_l4_live_only_v1 || s3_l3_live_only_v1, prior_mode=none)
run_arm() {
  local run_tag="$1"
  local arm="$2"
  local epochs="$3"
  local arm_out="${OUT_DIR}/${run_tag}"
  run_cmd mkdir -p "$arm_out"
  echo "[arm:${run_tag}][$(date -u +%H:%M:%SZ)] Starting (arm=${arm}, prior_mode=none, epochs=${epochs}, agg=${AGG_MODE})..."
  if [ "$DRY_RUN" = "1" ]; then
    run_cmd timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u pipeline/phase2/train_rtrm_bakeoff.py \
      --run-tag "${run_tag}" \
      --arm "${arm}" \
      --prior-mode none \
      --agg-mode "${AGG_MODE}" \
      --device cuda \
      --cache-dir "${CACHE_LIVE_DIR}" \
      --features-dir "${FEAT_LIVE_DIR}" \
      --snapshots-dir "${SNAP_V7_DIR}" \
      --out-dir "${arm_out}" \
      --out-json "${arm_out}/${run_tag}.json" \
      --epochs "${epochs}" \
      --eval-snaps-per-batch "${EVAL_SNAPS_PER_BATCH}" \
      --save-checkpoint \
      --export-onnx \
      --write-manifest \
      --manifest-scaler-path "${MANIFEST_SCALER_REL}"
    run_cmd "$PY_BIN" pipeline/ci/check_onnx_safety.py "${arm_out}/${run_tag}.onnx"
    return 0
  fi

  timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u pipeline/phase2/train_rtrm_bakeoff.py \
    --run-tag "${run_tag}" \
    --arm "${arm}" \
    --prior-mode none \
    --agg-mode "${AGG_MODE}" \
    --device cuda \
    --cache-dir "${CACHE_LIVE_DIR}" \
    --features-dir "${FEAT_LIVE_DIR}" \
    --snapshots-dir "${SNAP_V7_DIR}" \
    --out-dir "${arm_out}" \
    --out-json "${arm_out}/${run_tag}.json" \
    --epochs "${epochs}" \
    --eval-snaps-per-batch "${EVAL_SNAPS_PER_BATCH}" \
    --save-checkpoint \
    --export-onnx \
    --write-manifest \
    --manifest-scaler-path "${MANIFEST_SCALER_REL}" \
    2>&1 | tee "${LOG_DIR}/${run_tag}.log"

  local onnx_file="${arm_out}/${run_tag}.onnx"
  if [ -f "pipeline/ci/check_onnx_safety.py" ] && [ -f "${onnx_file}" ]; then
    echo "[arm:${run_tag}] Running pipeline/ci/check_onnx_safety.py on ${onnx_file}..."
    "$PY_BIN" pipeline/ci/check_onnx_safety.py "${onnx_file}" 2>&1 | tee -a "${LOG_DIR}/${run_tag}.log"
  fi
  "$PY_BIN" -c "import torch; torch.cuda.empty_cache() if torch.cuda.is_available() else None" || true
  check_budget "after_${run_tag}"
}

USE_PARALLEL=0
if [ "${PARALLEL_ARMS}" = "2" ]; then
  avail_gib="$(free_ram_gib)"
  if [ "${avail_gib:-0}" -ge "${MIN_FREE_RAM_GIB_PARALLEL}" ]; then
    USE_PARALLEL=1
  else
    echo "[warn] PARALLEL_ARMS=2 requested but free RAM=${avail_gib}GiB < ${MIN_FREE_RAM_GIB_PARALLEL}GiB; falling back to sequential."
  fi
fi

if [ "$USE_PARALLEL" = "1" ] && [ "$DRY_RUN" != "1" ]; then
  echo "[parallel] Launching s3_l4_live_only_v1 || s3_l3_live_only_v1 (stagger=${STAGGER_SEC}s, free_ram=$(free_ram_gib)GiB)..."
  run_arm "s3_l4_live_only_v1" "scratch_l4" "${EPOCHS}" &
  pid_l4=$!; ACTIVE_PIDS+=("$pid_l4")
  sleep "${STAGGER_SEC}"
  run_arm "s3_l3_live_only_v1" "cond_l3" "${EPOCHS}" &
  pid_l3=$!; ACTIVE_PIDS+=("$pid_l3")
  par_rc=0
  wait_pid_checked "$pid_l4" "s3_l4_live_only_v1" || par_rc=$?
  wait_pid_checked "$pid_l3" "s3_l3_live_only_v1" || par_rc=$?
  [ "$par_rc" -ne 0 ] && exit "$par_rc"
else
  run_arm "s3_l4_live_only_v1" "scratch_l4" "${EPOCHS}"
  run_arm "s3_l3_live_only_v1" "cond_l3" "${EPOCHS}"
fi

# 5. Write STAGE3_GPU_DONE marker & upload outputs/logs to R2
if [ "$DRY_RUN" = "1" ]; then
  echo "[dry-run] write ${OUT_DIR}/STAGE3_GPU_DONE"
else
  cat > "${OUT_DIR}/STAGE3_GPU_DONE" <<EOF
{
  "stage": "stage3_live_gpu_train",
  "completed_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "estimated_spend_usd": $(budget_elapsed_usd),
  "agg_mode": "${AGG_MODE}",
  "epochs": ${EPOCHS},
  "parallel_arms": ${PARALLEL_ARMS},
  "prior_mode": "none",
  "schema_version": "live_only_v1",
  "arms": ["s3_l4_live_only_v1", "s3_l3_live_only_v1"]
}
EOF
  ls -lh "${OUT_DIR}/" "${OUT_DIR}"/*/
fi

check_budget "before_r2_upload"
rclone_copy_safe "$OUT_DIR" "${R2_STAGE_PREFIX%/}/out" --transfers 8 --checkers 16
rclone_copy_safe "$LOG_DIR" "${R2_STAGE_PREFIX%/}/logs/stage3_gpu" --transfers 4 --checkers 8

echo "[done][$(date -u +%H:%M:%SZ)] STAGE 3B GPU LIVE-ONLY TRAINING COMPLETE! Final est spend=\$$(budget_elapsed_usd)"
