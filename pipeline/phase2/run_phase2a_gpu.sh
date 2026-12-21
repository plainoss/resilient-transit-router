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
rclone copy "${R2_PREFIX}/snapshots/" "${WORK}/data/processed/snapshots/" --transfers 8

# Immediately delete R2 credentials after pull completes
rm -f "${HOME}/.config/rclone/rclone.conf" "${WORK}/.rclone.conf"
echo "[pull][$(date -u +%H:%M:%SZ)] Pull complete & R2 creds deleted!"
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
  uv pip install --python "$PY_BIN" --quiet numpy pyarrow scipy scikit-learn lightgbm psutil onnx onnxscript onnxruntime-gpu 2>&1 || true
else
  "$PY_BIN" -m pip install -q --break-system-packages numpy pyarrow scipy scikit-learn lightgbm psutil onnx onnxscript onnxruntime-gpu 2>&1 || true
fi
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=4
export PYTHONPATH="${WORK}"
check_budget "after_env"

# 3. Sequential Phase 2A bake-off arms (each writes its own milestone JSON for rsync -a --partial)
run_arm() {
  local arm="$1"
  local epochs="$2"
  echo "[arm:${arm}][$(date -u +%H:%M:%SZ)] Starting (agg_mode=${AGG_MODE}, epochs=${epochs})..."
  timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u pipeline/phase2/train_rtrm_bakeoff.py \
    --arm "${arm}" \
    --agg-mode "${AGG_MODE}" \
    --device cuda \
    --cache-dir "${WORK}/data/processed/gnn_cache_v2" \
    --epochs "${epochs}" \
    --eval-snaps-per-batch 8 \
    --export-onnx \
    --out-json "${OUT_DIR}/${arm}_${AGG_MODE}.json" \
    2>&1 | tee "${LOG_DIR}/${arm}_${AGG_MODE}.log"
  local onnx_file="${OUT_DIR}/${arm}_${AGG_MODE}.onnx"
  if [ -f "pipeline/ci/check_onnx_safety.py" ] && [ -f "${onnx_file}" ]; then
    echo "[arm:${arm}] Running pipeline/ci/check_onnx_safety.py on ${onnx_file}..."
    "$PY_BIN" pipeline/ci/check_onnx_safety.py "${onnx_file}" 2>&1 | tee -a "${LOG_DIR}/${arm}_${AGG_MODE}.log"
  fi
  "$PY_BIN" -c "import torch; torch.cuda.empty_cache() if torch.cuda.is_available() else None" || true
  check_budget "after_${arm}"
}

run_arm "a0b_tiebreaker" 20
run_arm "v7_distilled_l4" 15
run_arm "scratch_l4" 20
run_arm "cond_l3" 15
run_arm "cond_l6" 15

echo "[done][$(date -u +%H:%M:%SZ)] PHASE 2A BAKE-OFF COMPLETE! Final est spend=\$$(budget_elapsed_usd)"
ls -lh "${OUT_DIR}/"
touch "${OUT_DIR}/ALL_DONE"
