#!/usr/bin/env bash
# Stage 2A Remote CPU Prep Runner: 2024+2025 snapshots -> features -> LGB-only iter5/6 -> gnn_cache_v7 (pure CPU/DuckDB)
# Target VM: Nebius eu-south1 `cpu-d3` (32vcpu-128gb, ~$1.10/hr, SOFT_CAP_USD=5.60, hard cap $6.00)
#
# Required env vars (real runs):
#   R2_STAGE_PREFIX    e.g. r2:<bucket>/stage2_2024_2025
#   R2_RAW_PREFIX      e.g. r2:<bucket>/raw_2024_2025
#   VM_CREATED_EPOCH   cloud VM creation unix timestamp (NEVER script relaunch time!)
# Optional env vars:
#   HOURLY_USD         default 1.10
#   SOFT_CAP_USD       default 5.60
#   HARD_CAP_USD       default 6.00
#   CPU_JOBS           default 32
#   DUCKDB_MEM         default 96GB
#   DRY_RUN            set to 1 (or pass --dry-run) for $0 local print-only check
#
# Usage:
#   bash pipeline/phase2/run_stage2_cpu_prep.sh --dry-run
#   R2_STAGE_PREFIX=... R2_RAW_PREFIX=... VM_CREATED_EPOCH=... bash pipeline/phase2/run_stage2_cpu_prep.sh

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
  R2_STAGE_PREFIX="${R2_STAGE_PREFIX:-r2:<bucket>/stage2_2024_2025}"
  R2_RAW_PREFIX="${R2_RAW_PREFIX:-r2:<bucket>/raw_2024_2025}"
  VM_CREATED_EPOCH="${VM_CREATED_EPOCH:-0}"
else
  R2_STAGE_PREFIX="${R2_STAGE_PREFIX:?R2_STAGE_PREFIX must be set (e.g. r2:<bucket>/stage2_2024_2025)}"
  R2_RAW_PREFIX="${R2_RAW_PREFIX:?R2_RAW_PREFIX must be set (e.g. r2:<bucket>/raw_2024_2025)}"
  VM_CREATED_EPOCH="${VM_CREATED_EPOCH:?VM_CREATED_EPOCH must be set to cloud created_at epoch}"
  if ! [[ "$VM_CREATED_EPOCH" =~ ^[0-9]+$ ]] || [ "$VM_CREATED_EPOCH" -le 0 ]; then
    echo "REFUSING TO RUN: VM_CREATED_EPOCH must be a positive unix timestamp." >&2
    exit 2
  fi
fi

WORK="${WORK:-${HOME}/rtr_stage2_cpu}"
LOG_DIR="${WORK}/logs/stage2_cpu"
HOURLY_USD="${HOURLY_USD:-1.10}"
SOFT_CAP_USD="${SOFT_CAP_USD:-5.60}"
HARD_CAP_USD="${HARD_CAP_USD:-6.00}"
CPU_JOBS="${CPU_JOBS:-32}"
LGB_JOBS="${LGB_JOBS:-$(( CPU_JOBS > 6 ? CPU_JOBS - 4 : CPU_JOBS ))}"
DUCKDB_MEM="${DUCKDB_MEM:-96GB}"
GNN_MAX_CACHE_GIB="${GNN_MAX_CACHE_GIB:-12.0}"
AUTO_POWEROFF="${AUTO_POWEROFF:-0}"

# Isolated v7 paths (never touch frozen models/, models_v4/, models_v5/, models_v6/, benchmarks*/)
RAW_2YR_DIR="${RAW_2YR_DIR:-${WORK}/data/raw_2024_2025}"
SNAP_V7_DIR="${SNAP_V7_DIR:-${WORK}/data/processed/snapshots_v7}"
FEAT_V7_DIR="${FEAT_V7_DIR:-${WORK}/data/processed/features_v7}"
MODELS_V7_DIR="${MODELS_V7_DIR:-${WORK}/data/processed/models_v7}"
CACHE_V7_DIR="${CACHE_V7_DIR:-${WORK}/data/processed/gnn_cache_v7}"
BENCH_V7_DIR="${BENCH_V7_DIR:-${WORK}/data/processed/benchmarks_v7}"

# Lean v7 hyperparameters matching pipeline/cloud/nebius_run_v7_lean.sh
MODALITY_DROPOUT_P="${MODALITY_DROPOUT_P:-0.25}"
MAX_TRAIN_ROWS_V7="${MAX_TRAIN_ROWS_V7:-20000000}"
GBDT_OOF_FOLDS="${GBDT_OOF_FOLDS:-2}"
LGB_MAX_BIN="${LGB_MAX_BIN:-127}"
FV_LGB_ROUNDS="${FV_LGB_ROUNDS:-900}"
RV_LGB_ROUNDS="${RV_LGB_ROUNDS:-700}"
CANCEL_LGB_ROUNDS="${CANCEL_LGB_ROUNDS:-700}"
ITER5_LGB_SAFETY_MIN="${ITER5_LGB_SAFETY_MIN:-45}"
ITER6_FV_LGB_ROUNDS="${ITER6_FV_LGB_ROUNDS:-220}"
ITER6_RV_LGB_ROUNDS="${ITER6_RV_LGB_ROUNDS:-180}"
ITER6_FULL_CAP_S="${ITER6_FULL_CAP_S:-600.0}"
ITER6_OOF_CAP_S="${ITER6_OOF_CAP_S:-300.0}"

MON_PID=""
BUDGET_STOP_FILE="${WORK}/.budget_stop_cpu"
COMPLETED_CLEANLY=0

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
    echo "18327"
    return 0
  fi
  python3 -c "import time; max_s=(${SOFT_CAP_USD}/${HOURLY_USD})*3600.0; print(max(60, int(max_s - (time.time() - ${VM_CREATED_EPOCH}))))"
}

rclone_copy_safe() {
  local src="$1" dst="$2"
  shift 2
  run_cmd timeout --signal=TERM "$(remaining_sec)" rclone copy \
    --exclude ".env*" --exclude "*secret*" --exclude "*credentials*" --exclude "*.key" --exclude "*.pem" \
    --exclude ".duckdb_tmp/**" \
    "$@" "$src" "$dst"
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [ -n "${MON_PID}" ]; then
    kill "$MON_PID" 2>/dev/null || true
  fi
  if [ "$DRY_RUN" != "1" ]; then
    # Always wipe R2 credentials and stray secrets on exit
    rm -f "${HOME}/.config/rclone/rclone.conf" "${WORK}/.rclone.conf" "${WORK}/.env"* "${BUDGET_STOP_FILE}" || true
    if [ "$AUTO_POWEROFF" = "1" ]; then
      echo "[stage2-cpu] Safe shutdown (rc=${rc})..."
      sudo -n shutdown -h now || true
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

echo "=== Stage 2A CPU Prep (cpu-d3, \$${HOURLY_USD}/hr, soft_cap=\$${SOFT_CAP_USD}, dry_run=${DRY_RUN}) ==="
run_cmd mkdir -p "$WORK" "$LOG_DIR" "$RAW_2YR_DIR" "$SNAP_V7_DIR" "$FEAT_V7_DIR" "$MODELS_V7_DIR" "$CACHE_V7_DIR" "$BENCH_V7_DIR"

if [ "$DRY_RUN" != "1" ]; then
  # 30s RAM/disk telemetry logger + soft/hard budget watchdog anchored to VM_CREATED_EPOCH
  (
    while true; do
      ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      ram_stat="$(free -m 2>/dev/null | awk '/^Mem:/ {print $3","$2}' || echo 'na,na')"
      disk_stat="$(df -BG "$WORK" 2>/dev/null | awk 'NR==2 {print $4}' | tr -d 'G' || echo 'na')"
      spend="$(budget_elapsed_usd)"
      echo "${ts},${ram_stat},${disk_stat},${spend}" >> "${LOG_DIR}/telemetry.csv"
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
  MON_PID=$!
fi

check_budget "start"

# 1. Install rclone + libgomp1 if missing, pull code_pipeline.tar.gz + raw 2024/2025 tarballs
if [ "$DRY_RUN" != "1" ] && { ! command -v rclone >/dev/null 2>&1 || ! dpkg -s libgomp1 >/dev/null 2>&1; }; then
  echo "[setup] Installing rclone and libgomp1..."
  sudo apt-get update -qq && sudo apt-get install -y -qq rclone curl tar unzip libgomp1 >/dev/null
fi

echo "[pull] Pulling code_pipeline.tar.gz from ${R2_STAGE_PREFIX}..."
rclone_copy_safe "${R2_STAGE_PREFIX%/}/code_pipeline.tar.gz" "${WORK}/" --transfers 4
run_cmd timeout --signal=TERM "$(remaining_sec)" tar -xzf "${WORK}/code_pipeline.tar.gz" -C "${WORK}/"

echo "[pull] Pulling raw 2024/2025 tarballs from ${R2_RAW_PREFIX}..."
rclone_copy_safe "${R2_RAW_PREFIX%/}/2024.tar" "${RAW_2YR_DIR}/" --transfers 8 --checkers 16
rclone_copy_safe "${R2_RAW_PREFIX%/}/2025.tar" "${RAW_2YR_DIR}/" --transfers 8 --checkers 16

count_year_parquets() {
  local yr="$1"
  [ -d "$RAW_2YR_DIR" ] || { echo "0"; return 0; }
  find "$RAW_2YR_DIR" -type f -name "${yr}-*.parquet" ! -name '._*' 2>/dev/null | wc -l | tr -d ' '
}

if [ "$DRY_RUN" = "1" ]; then
  run_cmd timeout --signal=TERM "$(remaining_sec)" tar -xf "${RAW_2YR_DIR}/2024.tar" -C "${RAW_2YR_DIR}"
  run_cmd timeout --signal=TERM "$(remaining_sec)" tar -xf "${RAW_2YR_DIR}/2025.tar" -C "${RAW_2YR_DIR}"
else
  n24="$(count_year_parquets 2024)"
  n25="$(count_year_parquets 2025)"
  if [ "${n24:-0}" -lt 300 ]; then
    echo "[unpack] Unpacking 2024.tar..."
    timeout --signal=TERM "$(remaining_sec)" tar -xf "${RAW_2YR_DIR}/2024.tar" -C "${RAW_2YR_DIR}"
  fi
  if [ "${n25:-0}" -lt 300 ]; then
    echo "[unpack] Unpacking 2025.tar..."
    timeout --signal=TERM "$(remaining_sec)" tar -xf "${RAW_2YR_DIR}/2025.tar" -C "${RAW_2YR_DIR}"
  fi
  n24="$(count_year_parquets 2024)"
  n25="$(count_year_parquets 2025)"
  if [ "${n24:-0}" -lt 300 ] || [ "${n25:-0}" -lt 300 ]; then
    echo "[ERROR] Incomplete raw corpus in ${RAW_2YR_DIR} (2024=${n24}, 2025=${n25}; expected >=300 each)." >&2
    exit 1
  fi
  echo "[unpack] Verified raw corpus: 2024=${n24} parquets, 2025=${n25} parquets"
fi
check_budget "after_pull"

# 2. Setup CPU Python environment via uv
if [ "$DRY_RUN" = "1" ]; then
  PY_BIN="${WORK}/.venv/bin/python"
  run_cmd uv venv "${WORK}/.venv" --python 3.12
  run_cmd timeout --signal=TERM "$(remaining_sec)" uv pip install --python "$PY_BIN" duckdb pyarrow pandas lightgbm numpy scipy scikit-learn psutil
  run_cmd timeout --signal=TERM "$(remaining_sec)" uv pip install --python "$PY_BIN" torch --index-url https://download.pytorch.org/whl/cpu
else
  cd "$WORK"
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
  fi
  if [ ! -x "${WORK}/.venv/bin/python" ]; then
    uv venv "${WORK}/.venv" --python 3.12
  fi
  PY_BIN="${WORK}/.venv/bin/python"
  timeout --signal=TERM "$(remaining_sec)" uv pip install --python "$PY_BIN" duckdb pyarrow pandas lightgbm numpy scipy scikit-learn psutil
  timeout --signal=TERM "$(remaining_sec)" uv pip install --python "$PY_BIN" torch --index-url https://download.pytorch.org/whl/cpu
fi
export PYTHONPATH="${WORK}${PYTHONPATH:+:${PYTHONPATH}}"
export KMP_DUPLICATE_LIB_OK=TRUE
check_budget "after_env"

# 3. snapshots_v7 (min_rv_frac=0.55 default)
check_budget "before_snapshots_v7"
if [ "$DRY_RUN" != "1" ] && [ -f "${SNAP_V7_DIR}/snapshots_train_v5.parquet" ] && [ -f "${SNAP_V7_DIR}/snapshots_test.parquet" ]; then
  echo "[resume] Reusing snapshots_v7"
else
  run_cmd timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u -m pipeline.build_snapshots_v5 \
    --input-path "$RAW_2YR_DIR" --output-dir "$SNAP_V7_DIR" \
    --eb-out-path "${SNAP_V7_DIR}/poc_eb_causal_v7.json" \
    --train-start 2024-01-01 --train-end 2025-12-03 \
    --val-start 2025-12-04 --val-end 2025-12-16 \
    --test-start 2025-12-17 --test-end 2025-12-31 \
    --max-train-rows "$MAX_TRAIN_ROWS_V7" \
    --memory-limit "$DUCKDB_MEM" --threads "$CPU_JOBS"
fi

# 4. features_v7 (build_features_v5)
check_budget "before_features_v7"
if [ "$DRY_RUN" != "1" ] && [ -f "${FEAT_V7_DIR}/feature_manifest_v5.json" ] && [ -f "${FEAT_V7_DIR}/features_train_v5.parquet" ]; then
  echo "[resume] Reusing features_v7"
else
  run_cmd timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u -m pipeline.models.build_features_v5 \
    --snap-dir "$SNAP_V7_DIR" --out-dir "$FEAT_V7_DIR" \
    --eb-path "${SNAP_V7_DIR}/poc_eb_causal_v7.json" \
    --memory-limit "$DUCKDB_MEM" --threads "$CPU_JOBS"
fi

# 5. LGB-only iter5 specialists (cancel_lgbm.txt, fv_delay_lgbm.txt, rv_delay_lgbm.txt)
check_budget "before_iter5_lgb"
if [ "$DRY_RUN" != "1" ] && [ -f "${MODELS_V7_DIR}/iter5/_parts/lgb/lgb_meta.json" ]; then
  echo "[resume] Reusing iter5 _parts/lgb"
else
  OMP_NUM_THREADS="$LGB_JOBS" MKL_NUM_THREADS="$LGB_JOBS" \
    run_cmd timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u -m pipeline.models.train_iter5_specialists \
      --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "${FEAT_V7_DIR}/feature_manifest_v5.json" \
      --models-dir "$MODELS_V7_DIR" --results-path "${BENCH_V7_DIR}/iter5_results.json" \
      --n-jobs "$LGB_JOBS" --device cpu --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
      --lgb-max-bin "$LGB_MAX_BIN" --model-families lgb --skip-ablation \
      --modality-dropout-p "$MODALITY_DROPOUT_P" \
      --fv-lgb-rounds "$FV_LGB_ROUNDS" --fv-lgb-max-min "$ITER5_LGB_SAFETY_MIN" \
      --rv-lgb-rounds "$RV_LGB_ROUNDS" --rv-lgb-max-min "$ITER5_LGB_SAFETY_MIN" \
      --cancel-lgb-rounds "$CANCEL_LGB_ROUNDS" --cancel-lgb-max-min "$ITER5_LGB_SAFETY_MIN"
fi

# 6. LGB-only iter6 ordinal CRPS
check_budget "before_iter6_lgb"
if [ "$DRY_RUN" != "1" ] && [ -f "${MODELS_V7_DIR}/iter6/_parts/lgb/lgb_meta.json" ]; then
  echo "[resume] Reusing iter6 _parts/lgb"
else
  OMP_NUM_THREADS="$LGB_JOBS" MKL_NUM_THREADS="$LGB_JOBS" \
    run_cmd timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u -m pipeline.models.train_iter6_ordinal_crps \
      --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "${FEAT_V7_DIR}/feature_manifest_v5.json" \
      --models-dir "$MODELS_V7_DIR" --results-path "${BENCH_V7_DIR}/iter6_results.json" \
      --n-jobs "$LGB_JOBS" --device cpu --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
      --lgb-max-bin "$LGB_MAX_BIN" --model-families lgb \
      --modality-dropout-p "$MODALITY_DROPOUT_P" \
      --fv-lgb-rounds "$ITER6_FV_LGB_ROUNDS" --fv-lgb-full-cap-s "$ITER6_FULL_CAP_S" --fv-lgb-oof-cap-s "$ITER6_OOF_CAP_S" \
      --rv-lgb-rounds "$ITER6_RV_LGB_ROUNDS" --rv-lgb-full-cap-s "$ITER6_FULL_CAP_S" --rv-lgb-oof-cap-s "$ITER6_OOF_CAP_S"
fi

# 7. Merge LGB-only priors into models_v7/{iter5,iter6}
check_budget "before_merge_lgb_only_priors"
if [ "$DRY_RUN" != "1" ] && [ -f "${MODELS_V7_DIR}/iter5/preds/test_delay_logits.npy" ] && [ -f "${MODELS_V7_DIR}/iter6/preds/test_delay_logits.npy" ]; then
  echo "[resume] Reusing merged LGB-only iter5/iter6 priors"
else
  OMP_NUM_THREADS="$LGB_JOBS" MKL_NUM_THREADS="$LGB_JOBS" \
    run_cmd timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u -m pipeline.models.merge_lgb_only_priors \
      --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "${FEAT_V7_DIR}/feature_manifest_v5.json" \
      --models-dir "$MODELS_V7_DIR" --bench-dir "$BENCH_V7_DIR" \
      --modality-dropout-p "$MODALITY_DROPOUT_P"
fi

# 8. Build gnn_cache_v7 ON cpu-d3 (100% pure CPU/DuckDB — never idle the GPU!)
check_budget "before_gnn_cache_v7"
if [ "$DRY_RUN" != "1" ] && [ -f "${CACHE_V7_DIR}/cache_manifest.json" ] && [ -f "${CACHE_V7_DIR}/scaler_stats.pt" ]; then
  echo "[resume] Reusing gnn_cache_v7"
else
  OMP_NUM_THREADS="$CPU_JOBS" MKL_NUM_THREADS="$CPU_JOBS" \
    run_cmd timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u -m pipeline.models.build_gnn_graphs_v2 \
      --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "${FEAT_V7_DIR}/feature_manifest_v5.json" \
      --cache-dir "$CACHE_V7_DIR" --models-dir "$MODELS_V7_DIR" \
      --memory-limit "$DUCKDB_MEM" --threads "$CPU_JOBS" --max-cache-gib "$GNN_MAX_CACHE_GIB" \
      --device cpu --blocked-cv
fi

# 9. Explicit --verify-only pass (verify_cache_zero_leakage_v2: enforces scheduled-only pair_margin!)
check_budget "before_verify_gnn_cache_v7"
run_cmd timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u -m pipeline.models.build_gnn_graphs_v2 \
  --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "${FEAT_V7_DIR}/feature_manifest_v5.json" \
  --cache-dir "$CACHE_V7_DIR" --models-dir "$MODELS_V7_DIR" \
  --max-cache-gib "$GNN_MAX_CACHE_GIB" --device cpu --verify-only

# 10. Upload staged artifacts to R2 (exclude */preds/*, _parts/*, _aux_*.parquet, .bv_v5_work/**, .duckdb_tmp/*, .env*)
check_budget "before_r2_upload"
rclone_copy_safe "$CACHE_V7_DIR" "${R2_STAGE_PREFIX%/}/gnn_cache_v7" --transfers 16 --checkers 16
rclone_copy_safe "$FEAT_V7_DIR" "${R2_STAGE_PREFIX%/}/features_v7" --transfers 16 --checkers 16
rclone_copy_safe "$SNAP_V7_DIR" "${R2_STAGE_PREFIX%/}/snapshots_v7" \
  --exclude "_aux_*.parquet" --exclude ".bv_v5_work/**" --transfers 8 --checkers 16
rclone_copy_safe "${MODELS_V7_DIR}/iter5" "${R2_STAGE_PREFIX%/}/models_v7/iter5" \
  --exclude "preds/**" --exclude "_parts/**" --transfers 8 --checkers 16
rclone_copy_safe "${MODELS_V7_DIR}/iter6" "${R2_STAGE_PREFIX%/}/models_v7/iter6" \
  --exclude "preds/**" --exclude "_parts/**" --transfers 8 --checkers 16
rclone_copy_safe "$BENCH_V7_DIR" "${R2_STAGE_PREFIX%/}/benchmarks_v7" --transfers 8 --checkers 16
rclone_copy_safe "$LOG_DIR" "${R2_STAGE_PREFIX%/}/logs/stage2_cpu" --transfers 4 --checkers 8

# 11. Verify pair_margin_semantics & emit/upload STAGE2_CPU_DONE marker
if [ "$DRY_RUN" = "1" ]; then
  echo "[dry-run] assert cache_manifest.json['pair_margin_semantics'] == 'scheduled_only'"
  echo "[dry-run] write ${WORK}/STAGE2_CPU_DONE and upload -> ${R2_STAGE_PREFIX%/}/STAGE2_CPU_DONE"
else
  "$PY_BIN" -c "
import json
m = json.load(open('${CACHE_V7_DIR}/cache_manifest.json'))
sem = m.get('pair_margin_semantics')
assert sem == 'scheduled_only', f'Refusing to emit STAGE2_CPU_DONE: pair_margin_semantics={sem!r}'
print('[verify] Confirmed cache_manifest.json pair_margin_semantics=scheduled_only')
"
  cat > "${WORK}/STAGE2_CPU_DONE" <<EOF
{
  "stage": "stage2_cpu_prep",
  "completed_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "estimated_spend_usd": $(budget_elapsed_usd),
  "pair_margin_semantics": "scheduled_only",
  "artifacts": [
    "gnn_cache_v7",
    "features_v7",
    "snapshots_v7",
    "models_v7/iter5",
    "models_v7/iter6",
    "benchmarks_v7"
  ]
}
EOF
  timeout --signal=TERM "$(remaining_sec)" rclone copyto "${WORK}/STAGE2_CPU_DONE" "${R2_STAGE_PREFIX%/}/STAGE2_CPU_DONE"
fi

COMPLETED_CLEANLY=1
echo "[done][$(date -u +%H:%M:%SZ)] STAGE 2A CPU PREP COMPLETE! Est spend=\$$(budget_elapsed_usd)"
