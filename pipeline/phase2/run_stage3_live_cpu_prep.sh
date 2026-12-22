#!/usr/bin/env bash
# Stage 3A Remote CPU Prep Runner: 2024+2025 snapshots -> features -> live-only cache (NO LGB iter5/iter6!)
# Target VM: Nebius eu-south1 `cpu-d3` (32vcpu-128gb, ~$1.10/hr, SOFT_CAP_USD=3.50, HARD_CAP_USD=4.50)
#
# Required env vars (real runs):
#   R2_STAGE_PREFIX    e.g. r2:<bucket>/stage3_live_2024_2025
#   R2_RAW_PREFIX      e.g. r2:<bucket>/raw_2024_2025
#   VM_CREATED_EPOCH   cloud VM creation unix timestamp (NEVER script relaunch time!)
# Optional env vars:
#   HOURLY_USD         default 1.10
#   SOFT_CAP_USD       default 3.50
#   HARD_CAP_USD       default 4.50
#   CPU_JOBS           default 32
#   DUCKDB_MEM         default 96GB
#   DRY_RUN            set to 1 (or pass --dry-run) for $0 local print-only check
#
# Usage:
#   bash pipeline/phase2/run_stage3_live_cpu_prep.sh --dry-run
#   R2_STAGE_PREFIX=... R2_RAW_PREFIX=... VM_CREATED_EPOCH=... bash pipeline/phase2/run_stage3_live_cpu_prep.sh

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
  R2_RAW_PREFIX="${R2_RAW_PREFIX:-r2:<bucket>/raw_2024_2025}"
  VM_CREATED_EPOCH="${VM_CREATED_EPOCH:-0}"
else
  R2_STAGE_PREFIX="${R2_STAGE_PREFIX:?R2_STAGE_PREFIX must be set (e.g. r2:<bucket>/stage3_live_2024_2025)}"
  R2_RAW_PREFIX="${R2_RAW_PREFIX:?R2_RAW_PREFIX must be set (e.g. r2:<bucket>/raw_2024_2025)}"
  VM_CREATED_EPOCH="${VM_CREATED_EPOCH:?VM_CREATED_EPOCH must be set to cloud created_at epoch}"
  if ! [[ "$VM_CREATED_EPOCH" =~ ^[0-9]+$ ]] || [ "$VM_CREATED_EPOCH" -le 0 ]; then
    echo "REFUSING TO RUN: VM_CREATED_EPOCH must be a positive unix timestamp." >&2
    exit 2
  fi
fi

WORK="${WORK:-${HOME}/rtr_stage3_cpu}"
LOG_DIR="${WORK}/logs/stage3_cpu"
HOURLY_USD="${HOURLY_USD:-1.10}"
SOFT_CAP_USD="${SOFT_CAP_USD:-3.50}"
HARD_CAP_USD="${HARD_CAP_USD:-4.50}"
CPU_JOBS="${CPU_JOBS:-32}"
DUCKDB_MEM="${DUCKDB_MEM:-96GB}"
MAX_TRAIN_ROWS_V7="${MAX_TRAIN_ROWS_V7:-20000000}"
AUTO_POWEROFF="${AUTO_POWEROFF:-0}"

# Isolated Stage 3 paths (never touch frozen models*/benchmarks*)
RAW_2YR_DIR="${RAW_2YR_DIR:-${WORK}/data/raw_2024_2025}"
SNAP_V7_DIR="${SNAP_V7_DIR:-${WORK}/data/processed/snapshots_v7}"
FEAT_V7_DIR="${FEAT_V7_DIR:-${WORK}/data/processed/features_v7}"
FEAT_LIVE_DIR="${FEAT_LIVE_DIR:-${WORK}/data/processed/features_live}"
CACHE_LIVE_DIR="${CACHE_LIVE_DIR:-${WORK}/data/processed/gnn_cache_live}"
SCHEMA_PATH="${SCHEMA_PATH:-pipeline/phase2/live_only_schema_v1.json}"

MON_PID=""
BUDGET_STOP_FILE="${WORK}/.budget_stop_cpu"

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
    echo "11455"
    return 0
  fi
  python3 -c "import time; max_s=(${SOFT_CAP_USD}/${HOURLY_USD})*3600.0; print(max(60, int(max_s - (time.time() - ${VM_CREATED_EPOCH}))))"
}

rclone_copy_safe() {
  local src="$1" dst="$2"
  shift 2
  run_cmd timeout --signal=TERM "$(remaining_sec)" rclone copy \
    --s3-no-check-bucket --retries 5 --low-level-retries 10 \
    --exclude ".env*" --exclude "*secret*" --exclude "*credentials*" --exclude "*.key" --exclude "*.pem" \
    --exclude "*rclone*" --exclude ".duckdb_tmp/**" \
    "$@" "$src" "$dst"
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [ -n "${MON_PID}" ]; then
    kill "$MON_PID" 2>/dev/null || true
  fi
  if [ "$DRY_RUN" != "1" ]; then
    rm -f "${HOME}/.config/rclone/rclone.conf" "${WORK}/.rclone.conf" "${WORK}/.env"* "${BUDGET_STOP_FILE}" || true
    if [ "$AUTO_POWEROFF" = "1" ]; then
      echo "[stage3-cpu] Safe shutdown (rc=${rc})..."
      sudo -n shutdown -h now || true
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

echo "=== Stage 3A Live-Only CPU Prep (cpu-d3, \$${HOURLY_USD}/hr, soft_cap=\$${SOFT_CAP_USD}, dry_run=${DRY_RUN}) ==="
run_cmd mkdir -p "$WORK" "$LOG_DIR" "$RAW_2YR_DIR" "$SNAP_V7_DIR" "$FEAT_V7_DIR" "$FEAT_LIVE_DIR" "$CACHE_LIVE_DIR"

if [ "$DRY_RUN" != "1" ]; then
  # 30s RAM/disk telemetry + soft/hard budget watchdog anchored to VM_CREATED_EPOCH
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

# 2. Setup CPU Python environment via uv (no LightGBM needed for live-only!)
if [ "$DRY_RUN" = "1" ]; then
  PY_BIN="${WORK}/.venv/bin/python"
  run_cmd uv venv "${WORK}/.venv" --python 3.12
  run_cmd timeout --signal=TERM "$(remaining_sec)" uv pip install --python "$PY_BIN" duckdb pyarrow pandas numpy scipy scikit-learn psutil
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
  timeout --signal=TERM "$(remaining_sec)" uv pip install --python "$PY_BIN" duckdb pyarrow pandas numpy scipy scikit-learn psutil
  timeout --signal=TERM "$(remaining_sec)" uv pip install --python "$PY_BIN" torch --index-url https://download.pytorch.org/whl/cpu
fi
export PYTHONPATH="${WORK}${PYTHONPATH:+:${PYTHONPATH}}"
export KMP_DUPLICATE_LIB_OK=TRUE
check_budget "after_env"

# 3. snapshots_v7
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

# 4. features_v7 (build_features_v5) — LGB iter5/iter6 intentionally SKIPPED!
check_budget "before_features_v7"
if [ "$DRY_RUN" != "1" ] && [ -f "${FEAT_V7_DIR}/feature_manifest_v5.json" ] && [ -f "${FEAT_V7_DIR}/features_train_v5.parquet" ]; then
  echo "[resume] Reusing features_v7"
else
  run_cmd timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u -m pipeline.models.build_features_v5 \
    --snap-dir "$SNAP_V7_DIR" --out-dir "$FEAT_V7_DIR" \
    --eb-path "${SNAP_V7_DIR}/poc_eb_causal_v7.json" \
    --memory-limit "$DUCKDB_MEM" --threads "$CPU_JOBS"
fi

# 5. Build gnn_cache_live + features_live (78 num, 26 mask, 3 cat, trip_next-only 1-dim run_min, 70-token owner_vocab)
check_budget "before_gnn_cache_live"
if [ "$DRY_RUN" != "1" ] && [ -f "${CACHE_LIVE_DIR}/cache_manifest.json" ] && [ -f "${CACHE_LIVE_DIR}/scaler_stats.pt" ]; then
  echo "[resume] Reusing gnn_cache_live"
else
  OMP_NUM_THREADS="$CPU_JOBS" MKL_NUM_THREADS="$CPU_JOBS" \
    run_cmd timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u pipeline/phase2/build_live_only_cache.py \
      --schema-path "$SCHEMA_PATH" \
      --snap-dir "$SNAP_V7_DIR" \
      --feat-dir "$FEAT_V7_DIR" \
      --out-feat-dir "$FEAT_LIVE_DIR" \
      --cache-dir "$CACHE_LIVE_DIR" \
      --memory-limit "$DUCKDB_MEM" \
      --threads "$CPU_JOBS"
fi

# 6. Explicit --verify-only pass (scheduled-only pair_margin + exact live schema assertions)
check_budget "before_verify_gnn_cache_live"
run_cmd timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u pipeline/phase2/build_live_only_cache.py \
  --schema-path "$SCHEMA_PATH" \
  --snap-dir "$SNAP_V7_DIR" \
  --feat-dir "$FEAT_LIVE_DIR" \
  --out-feat-dir "$FEAT_LIVE_DIR" \
  --cache-dir "$CACHE_LIVE_DIR" \
  --verify-only

# 7. Upload staged artifacts to R2 (skip features_v7 & models_v7 — live-only!)
check_budget "before_r2_upload"
rclone_copy_safe "$CACHE_LIVE_DIR" "${R2_STAGE_PREFIX%/}/gnn_cache_live" --transfers 16 --checkers 16
rclone_copy_safe "$FEAT_LIVE_DIR" "${R2_STAGE_PREFIX%/}/features_live" --transfers 16 --checkers 16
rclone_copy_safe "$SNAP_V7_DIR" "${R2_STAGE_PREFIX%/}/snapshots_v7" \
  --exclude "_aux_*.parquet" --exclude ".bv_v5_work/**" --transfers 8 --checkers 16
rclone_copy_safe "$LOG_DIR" "${R2_STAGE_PREFIX%/}/logs/stage3_cpu" --transfers 4 --checkers 8

# 8. Assert live schema contract & emit/upload STAGE3_CPU_DONE marker
if [ "$DRY_RUN" = "1" ]; then
  echo "[dry-run] assert cache_manifest.json: 78 num, 26 mask, trip_next-only 1-dim, owner_vocab==70, x_mask_missing_is_one=false, prior_mode=none, pair_margin_semantics=scheduled_only"
  echo "[dry-run] write ${WORK}/STAGE3_CPU_DONE and upload -> ${R2_STAGE_PREFIX%/}/STAGE3_CPU_DONE"
else
  "$PY_BIN" -c "
import json, torch
m = json.load(open('${CACHE_LIVE_DIR}/cache_manifest.json'))
s = torch.load('${CACHE_LIVE_DIR}/scaler_stats.pt', map_location='cpu', weights_only=True)
assert m.get('pair_margin_semantics') == 'scheduled_only', m.get('pair_margin_semantics')
assert m.get('edge_types') == ['trip_next'], m.get('edge_types')
assert m.get('edge_attr_dims') == {'trip_next': 1}, m.get('edge_attr_dims')
assert m.get('x_mask_missing_is_one') is False, m.get('x_mask_missing_is_one')
assert m.get('prior_mode') == 'none', m.get('prior_mode')
assert len(s['num_cols']) == 78, len(s['num_cols'])
assert len(s['nullable_cols']) == 26, len(s['nullable_cols'])
assert len(s['cat_cols']) == 3, len(s['cat_cols'])
assert len(s['owner_vocab']) == 70, len(s['owner_vocab'])
print('[verify] Stage 3 live-only contract OK (78/26/3, trip_next:1, owner=70, scheduled_only)')
"
  cat > "${WORK}/STAGE3_CPU_DONE" <<EOF
{
  "stage": "stage3_live_cpu_prep",
  "completed_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "estimated_spend_usd": $(budget_elapsed_usd),
  "schema_version": "live_only_v1",
  "n_num_cols": 78,
  "n_mask_cols": 26,
  "n_cat_cols": 3,
  "edge_types": ["trip_next"],
  "edge_attr_dims": {"trip_next": 1},
  "owner_vocab_size": 70,
  "x_mask_missing_is_one": false,
  "prior_mode": "none",
  "pair_margin_semantics": "scheduled_only",
  "artifacts": [
    "gnn_cache_live",
    "features_live",
    "snapshots_v7"
  ]
}
EOF
  timeout --signal=TERM "$(remaining_sec)" rclone copyto "${WORK}/STAGE3_CPU_DONE" "${R2_STAGE_PREFIX%/}/STAGE3_CPU_DONE"
fi

echo "[done][$(date -u +%H:%M:%SZ)] STAGE 3A LIVE-ONLY CPU PREP COMPLETE! Est spend=\$$(budget_elapsed_usd)"
