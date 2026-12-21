#!/usr/bin/env bash
set -euo pipefail

# Phase 2A Remote GPU Runner: Unified `.rtrm` DF-ST-GSN Bake-Off
# Target VM: Nebius eu-south1 `gpu-rtx6000-a` ($1.80/hr, $20.00 hard cap, est. ~$11.80)
#
# Required env vars:
#   R2_PREFIX          e.g. r2:<bucket>/phase2a_rtrm
#   VM_CREATED_EPOCH   cloud VM creation unix timestamp (NEVER script relaunch time!)
# Optional env vars:
#   HOURLY_USD         default 1.80
#   SOFT_CAP_USD       default 20.00
#   AGG_MODE           default scatter_max (padded_reducemax | scatter_max | softcap_add)

WORK="${HOME}/rtr_phase2a"
OUT_DIR="${WORK}/out"
LOG_DIR="${WORK}/logs"
R2_PREFIX="${R2_PREFIX:?R2_PREFIX must be set (e.g. r2:<bucket>/phase2a_rtrm)}"
VM_CREATED_EPOCH="${VM_CREATED_EPOCH:?VM_CREATED_EPOCH must be set to cloud created_at epoch}"
HOURLY_USD="${HOURLY_USD:-1.80}"
SOFT_CAP_USD="${SOFT_CAP_USD:-20.00}"
AGG_MODE="${AGG_MODE:-scatter_max}"

mkdir -p "$WORK" "$OUT_DIR" "$LOG_DIR" "${WORK}/data/processed"

cleanup() {
  # Ensure R2 credentials and any stray secrets are always wiped on exit
  rm -f "${HOME}/.config/rclone/rclone.conf" "${WORK}/.rclone.conf" "${WORK}/.env"* || true
  if [ -n "${GPU_MON_PID:-}" ]; then kill "$GPU_MON_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT

budget_elapsed_usd() {
  python3 -c "import time; print(round(((time.time() - ${VM_CREATED_EPOCH}) / 3600.0) * ${HOURLY_USD}, 4))"
}

check_budget() {
  local label="$1"
  local spend
  spend="$(budget_elapsed_usd)"
  echo "[budget][$(date -u +%H:%M:%SZ)] stage=${label} spend=\$${spend} / soft_cap=\$${SOFT_CAP_USD}"
  python3 -c "import sys; sys.exit(0 if float('${spend}') < float('${SOFT_CAP_USD}') else 1)"
}

remaining_sec() {
  python3 -c "import time; max_s=(${SOFT_CAP_USD}/${HOURLY_USD})*3600.0; print(max(60, int(max_s - (time.time() - ${VM_CREATED_EPOCH}))))"
}

# Start 30s GPU/VRAM/RAM telemetry logger + 10-min <20% GPU idle watchdog
(
  idle_streak=0
  while true; do
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    gpu_stat="$(nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw --format=csv,noheader,nounits 2>/dev/null || echo 'na,na,na,na,na')"
    ram_stat="$(free -m 2>/dev/null | awk '/^Mem:/ {print $3","$2}' || echo 'na,na')"
    echo "${ts},${gpu_stat},${ram_stat}" >> "${LOG_DIR}/telemetry.csv"

    util="$(echo "${gpu_stat}" | cut -d',' -f1 | tr -d ' ')"
    if [[ "${util}" =~ ^[0-9]+$ ]] && [ "${util}" -lt 20 ]; then
      idle_streak=$((idle_streak + 1))
      if [ "${idle_streak}" -eq 20 ]; then
        echo "[watchdog][${ts}][WARN] GPU utilization <20% for 10 consecutive minutes (${idle_streak}x30s)!" | tee -a "${LOG_DIR}/watchdog.log"
      fi
    else
      idle_streak=0
    fi
    sleep 30
  done
) &
GPU_MON_PID=$!

echo "[boot][$(date -u +%H:%M:%SZ)] Host GPU:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
check_budget "start"

# 1. Install rclone if missing & pull staged bundle from R2 at datacenter speed
if ! command -v rclone >/dev/null 2>&1; then
  echo "[setup] Installing rclone..."
  sudo apt-get update -qq && sudo apt-get install -y -qq rclone curl unzip >/dev/null
fi

echo "[pull][$(date -u +%H:%M:%SZ)] Pulling code + staged data from R2..."
rclone copy "${R2_PREFIX}/code_pipeline.tar.gz" "${WORK}/" --transfers 4
tar -xzf "${WORK}/code_pipeline.tar.gz" -C "${WORK}/"
rclone copy "${R2_PREFIX}/gnn_cache_v2/" "${WORK}/data/processed/gnn_cache_v2/" --transfers 16 --checkers 16
rclone copy "${R2_PREFIX}/features_v2/" "${WORK}/data/processed/features_v2/" --transfers 16 --checkers 16
rclone copy "${R2_PREFIX}/snapshots_v2/" "${WORK}/data/processed/snapshots_v2/" --transfers 8

# Immediately delete R2 credentials after pull completes
rm -f "${HOME}/.config/rclone/rclone.conf" "${WORK}/.rclone.conf"
echo "[pull][$(date -u +%H:%M:%SZ)] Pull complete & R2 creds deleted!"
for req in snapshots_train_v2.parquet snapshots_val.parquet snapshots_test.parquet transfers_test.parquet; do
  if [ ! -f "${WORK}/data/processed/snapshots_v2/${req}" ]; then
    echo "[ERROR] Missing required snapshot parquet: ${WORK}/data/processed/snapshots_v2/${req}" >&2
    exit 1
  fi
done
du -sh "${WORK}/data/processed/"*
check_budget "after_pull"

# 2. Setup Python environment
cd "${WORK}"
if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  PY_BIN="$(command -v python3)"
else
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
  fi
  uv venv "${WORK}/.venv" --python 3.12
  PY_BIN="${WORK}/.venv/bin/python"
  uv pip install --python "$PY_BIN" torch --index-url https://download.pytorch.org/whl/cu128
fi
echo "[env] Using PY_BIN=${PY_BIN}"
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$PY_BIN" numpy pyarrow scipy scikit-learn lightgbm psutil onnx onnxscript onnxruntime-gpu
else
  "$PY_BIN" -m pip install --break-system-packages numpy pyarrow scipy scikit-learn lightgbm psutil onnx onnxscript onnxruntime-gpu
fi
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=4
export PYTHONPATH="${WORK}"
check_budget "after_env"

# 3. Sequential Phase 2A bake-off arms (each writes its own milestone JSON for rsync -a --partial)
REF_OBS_UP_AUC=""

run_arm() {
  local arm="$1"
  local epochs="$2"
  local prior_mode="${3:-none}"
  local do_export="${4:-1}"
  local tag="${arm}_${prior_mode}_${AGG_MODE}"
  local extra_args=()
  if [ "${do_export}" -eq 1 ]; then
    extra_args+=("--export-onnx")
  fi
  if [ -n "${REF_OBS_UP_AUC}" ]; then
    extra_args+=("--ref-obs-up-auc" "${REF_OBS_UP_AUC}")
  fi
  echo "[arm:${tag}][$(date -u +%H:%M:%SZ)] Starting (epochs=${epochs}, prior_mode=${prior_mode})..."
  timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u pipeline/phase2/train_rtrm_bakeoff.py \
    --arm "${arm}" \
    --prior-mode "${prior_mode}" \
    --agg-mode "${AGG_MODE}" \
    --device cuda \
    --cache-dir "${WORK}/data/processed/gnn_cache_v2" \
    --epochs "${epochs}" \
    --eval-snaps-per-batch 2 \
    "${extra_args[@]}" \
    --out-json "${OUT_DIR}/${tag}.json" \
    2>&1 | tee "${LOG_DIR}/${tag}.log"
  local onnx_file="${OUT_DIR}/${arm}_${AGG_MODE}.onnx"
  if [ "${do_export}" -eq 1 ] && [ -f "pipeline/ci/check_onnx_safety.py" ] && [ -f "${onnx_file}" ]; then
    echo "[arm:${tag}] Running pipeline/ci/check_onnx_safety.py on ${onnx_file}..."
    "$PY_BIN" pipeline/ci/check_onnx_safety.py "${onnx_file}" 2>&1 | tee -a "${LOG_DIR}/${tag}.log"
  fi
  "$PY_BIN" -c "import torch; torch.cuda.empty_cache() if torch.cuda.is_available() else None" || true
  check_budget "after_${tag}"
}

# Arm 1: A0b tie-breaker (fair 16ep head-to-head: lgb_prior vs zero_prior_plr; zero_prior_plr IS scratch_l4, no duplicate run!)
run_arm "a0b_tiebreaker" 16 "lgb_prior" 0
REF_OBS_UP_AUC="$("$PY_BIN" -c "import json; d=json.load(open('${OUT_DIR}/a0b_tiebreaker_lgb_prior_${AGG_MODE}.json')); print(d['cancel_obs_up_auc'])")"
echo "[gate-g3] Captured ref_obs_up_auc=${REF_OBS_UP_AUC} from a0b_tiebreaker lgb_prior"
run_arm "a0b_tiebreaker" 16 "none" 1

# Arm 2: v7-distilled L4_d192
run_arm "v7_distilled_l4" 16 "none" 1

# Arm 3: CPU-fast L3_d128
run_arm "cond_l3" 15 "none" 1

# Arm 4 (conditional): L6_d256 only if remaining budget allows
run_arm "cond_l6" 15 "none" 1

echo "[done][$(date -u +%H:%M:%SZ)] PHASE 2A BAKE-OFF COMPLETE! Final est spend=\$$(budget_elapsed_usd)"
ls -lh "${OUT_DIR}/"
touch "${OUT_DIR}/ALL_DONE"
