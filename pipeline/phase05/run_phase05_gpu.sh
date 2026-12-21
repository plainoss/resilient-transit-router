#!/usr/bin/env bash
set -euo pipefail

# Remote runner for Phase 0.5 Option A GPU tie-breaker & CUDA ONNX bench.
# Runs: (1) PyTorch CUDA (FP32/BF16/FP16) + ONNX Runtime CUDA EP (FP32) latency bench
#       (2) full-43ch A0b tie-breaker (lgb_prior vs zero_prior_plr vs zero_prior_plr_k16)
# Requires R2_PREFIX, VM_CREATED_EPOCH, HOURLY_USD, and SOFT_CAP_USD via env.

WORK="${HOME}/rtr_phase05"
OUT_DIR="${WORK}/out"
LOG_DIR="${WORK}/logs"
R2_PREFIX="${R2_PREFIX:?R2_PREFIX must be set (e.g. r2:<bucket>/phase05_a0b)}"
HOURLY_USD="${HOURLY_USD:-1.80}"
SOFT_CAP_USD="${SOFT_CAP_USD:-4.50}"
VM_CREATED_EPOCH="${VM_CREATED_EPOCH:?VM_CREATED_EPOCH must be set to cloud created_at epoch}"

mkdir -p "$WORK" "$OUT_DIR" "$LOG_DIR" "${WORK}/data/processed/snapshots_v2"

cleanup() {
  rm -f "${HOME}/.config/rclone/rclone.conf" "${WORK}/.rclone.conf" || true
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

# Start 30s GPU telemetry logger
(
  while true; do
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    stat="$(nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw --format=csv,noheader,nounits 2>/dev/null || echo 'na')"
    echo "${ts},${stat}" >> "${LOG_DIR}/gpu_util.csv"
    sleep 30
  done
) &
GPU_MON_PID=$!

echo "[boot][$(date -u +%H:%M:%SZ)] GPU info:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
check_budget "start"

# 1. Install rclone if missing & pull staged bundle from R2 at datacenter speed
if ! command -v rclone >/dev/null 2>&1; then
  echo "[setup] Installing rclone..."
  sudo apt-get update -qq && sudo apt-get install -y -qq rclone curl unzip >/dev/null
fi

echo "[pull][$(date -u +%H:%M:%SZ)] Pulling code + 3.5G data from R2..."
rclone copy "${R2_PREFIX}/code_pipeline.tar.gz" "${WORK}/" --transfers 4
tar -xzf "${WORK}/code_pipeline.tar.gz" -C "${WORK}/"
rclone copy "${R2_PREFIX}/gnn_cache_v2/" "${WORK}/data/processed/gnn_cache_v2/" --transfers 16 --checkers 16
rclone copy "${R2_PREFIX}/features_v2/" "${WORK}/data/processed/features_v2/" --transfers 16 --checkers 16
rclone copy "${R2_PREFIX}/snapshots/" "${WORK}/data/processed/snapshots/" --transfers 8
for f in snapshots_val.parquet snapshots_test.parquet transfers_test.parquet knockon_slice_test.parquet; do
  ln -sf "../snapshots/${f}" "${WORK}/data/processed/snapshots_v2/${f}"
done
# Immediately remove R2 credentials once pull completes
rm -f "${HOME}/.config/rclone/rclone.conf" "${WORK}/.rclone.conf"
echo "[pull][$(date -u +%H:%M:%SZ)] Pull complete & R2 creds deleted!"
du -sh "${WORK}/data/processed/"*
check_budget "after_pull"

# 2. Setup Python environment (reuse system/torch if CUDA works, else uv venv)
cd "${WORK}"
PY_BIN=""
if python3 -c "import torch; assert torch.cuda.is_available(); print('sys_torch', torch.__version__)" 2>/dev/null; then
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
"$PY_BIN" -c "
import torch, pyarrow, numpy, scipy, sklearn
print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'avail:', torch.cuda.is_available())
try:
    import onnx, onnxruntime as ort
    print('onnx:', onnx.__version__, 'ort:', ort.__version__, 'providers:', ort.get_available_providers())
except Exception as e:
    print('onnx/ort check:', e)
"
check_budget "after_env"

# 3. Job 1: Full-43ch A0b tie-breaker (use remaining-budget timeout guard)
ALL_CHUNKS="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42"
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=4
export PYTHONPATH="${WORK}"

echo "[job1][$(date -u +%H:%M:%SZ)] Running CUDA ONNX + PyTorch latency benchmark FIRST (~3-5 min, small & decisive)..."
timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u pipeline/phase05/onnx_spike/bench_cuda.py \
  --out-json "${OUT_DIR}/onnx_cuda_bench.json" \
  --tmp-dir /tmp/onnx_cuda_bench \
  2>&1 | tee "${LOG_DIR}/onnx_cuda_bench.log" || echo "[job1][WARN] bench_cuda exited non-zero"
rm -rf /tmp/onnx_cuda_bench
check_budget "after_onnx_cuda_bench"

echo "[job2][$(date -u +%H:%M:%SZ)] Running A0b full-43ch tie-breaker: lgb_prior (10ep)..."
timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u pipeline/phase05/a0b_spike.py \
  --device cuda --amp-bf16 \
  --arms lgb_prior \
  --chunks "${ALL_CHUNKS}" \
  --epochs 10 --snaps-per-batch 4 --eval-spb 8 \
  --lr 3e-4 --weight-decay 2e-4 --ema-decay 0.995 --seed 42 \
  --mc-draws 2000 --log-every 250 \
  --out-json "${OUT_DIR}/a0b_gpu_lgb_prior.json" \
  2>&1 | tee "${LOG_DIR}/a0b_lgb_prior.log"
check_budget "after_lgb_prior"

echo "[job3][$(date -u +%H:%M:%SZ)] Running A0b full-43ch tie-breaker: zero_prior_plr (k=8, 20ep)..."
timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u pipeline/phase05/a0b_spike.py \
  --device cuda --amp-bf16 \
  --arms zero_prior_plr \
  --chunks "${ALL_CHUNKS}" \
  --epochs 20 --snaps-per-batch 4 --eval-spb 8 \
  --lr 3e-4 --weight-decay 2e-4 --ema-decay 0.995 --seed 42 \
  --mc-draws 2000 --log-every 250 \
  --out-json "${OUT_DIR}/a0b_gpu_zero_plr_k8.json" \
  2>&1 | tee "${LOG_DIR}/a0b_zero_plr_k8.log"
check_budget "after_zero_plr_k8"

echo "[job4][$(date -u +%H:%M:%SZ)] Running A0b full-43ch tie-breaker: zero_prior_plr_k16 (k=16, 20ep)..."
timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u pipeline/phase05/a0b_spike.py \
  --device cuda --amp-bf16 \
  --arms zero_prior_plr_k16 \
  --chunks "${ALL_CHUNKS}" \
  --epochs 20 --snaps-per-batch 4 --eval-spb 8 \
  --lr 3e-4 --weight-decay 2e-4 --ema-decay 0.995 --seed 42 \
  --mc-draws 2000 --log-every 250 \
  --out-json "${OUT_DIR}/a0b_gpu_zero_plr_k16.json" \
  2>&1 | tee "${LOG_DIR}/a0b_zero_plr_k16.log"
check_budget "after_zero_plr_k16"

echo "[done][$(date -u +%H:%M:%SZ)] ALL PHASE 0.5 GPU JOBS COMPLETE! Final est spend=\$$(budget_elapsed_usd)"
ls -lh "${OUT_DIR}/"
touch "${OUT_DIR}/ALL_DONE"
