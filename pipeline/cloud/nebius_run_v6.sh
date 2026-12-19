#!/usr/bin/env bash
# Nebius Cloud Tier-3 v6 Two-Stage Smart DAG Runner (2-Year Mobilithek 2024+2025 Corpus)
#
# Architecture (Pre-Staged — DO NOT BOOT ANY VM WITHOUT USER BUDGET APPROVAL):
#   Stage 1 (CPU VM: cpu-d3 32vcpu-128gb, 350 GiB Network SSD — verified $1.056/hr = 32*$0.015 + 128*$0.0045):
#     - Pulls 2024.tar (19.18 GiB) + 2025.tar (18.57 GiB) from Cloudflare R2 at datacenter speed
#     - Runs build_snapshots_v5.py (24/24 months, train=2024-01-01..2025-12-03 [28M balanced rows],
#       val=2025-12-04..2025-12-16, test=2025-12-17..2025-12-31 for apples-to-apples Benchmark A/B with v5)
#     - Runs build_features_v5.py (200 causal features across all 6 splits)
#     - Runs CPU-only LightGBM stages decoupled from GPU VM (zero GPU idling!):
#         train_iter5_specialists --model-families lgb (--modality-dropout-p 0.5, --lgb-max-bin 127)
#         train_iter6_ordinal_crps --model-families lgb (--modality-dropout-p 0.5, --lgb-max-bin 127)
#     - Operator syncs snapshots_v6 + features_v6 + models_v6/{iter5,iter6} (LGB boosters & _parts/lgb) to R2,
#       then CPU VM auto-powers off.
#
#   Stage 2 (GPU VM: gpu-rtx6000-a 1gpu-24vcpu-218gb, 1x RTX PRO 6000 Blackwell 96 GiB VRAM — verified $1.80/hr On-Demand):
#     - Pulls snapshots_v6 + features_v6 + models_v6/{iter5,iter6} from R2 (~3 min)
#     - Wave 1A (GPU saturated): train_iter5_specialists --model-families gpu (--modality-dropout-p 0.5, CUDA XGB + GPU CB)
#     - Wave 1B (CPU+GPU overlap):
#         CPU: train_iter5_specialists --model-families merge --device cpu (exports models_v6/iter5/preds/*)
#         GPU: train_iter6_ordinal_crps --model-families gpu (--modality-dropout-p 0.5, CUDA XGB/CB)
#     - Wave 1C (CPU+GPU overlap — zero GPU idle during 18m iter6 merge!):
#         CPU: train_iter6_ordinal_crps --model-families merge --device cpu (exports models_v6/iter6/preds/*)
#         GPU: train_hurdle_moln (--modality-dropout-p 0.5, bf16 — zero dependency on iter5/iter6/gnn_cache)
#     - Wave 1D (Full-CPU DuckDB):
#         CPU: build_gnn_graphs_v2 (consumes freshly merged iter5/preds + iter6/preds -> gnn_cache_v6, --max-cache-gib 12.0)
#     - Wave 2 (Concurrent 3-GNN bf16 wave on 96 GiB VRAM):
#         iter7_gnn_v2 (--modality-dropout-p 0.5 --variogram-weight 0.12 --transfer-brier-weight 0.20)
#         seq_gnn (--hurdle-moln-head --modality-dropout-p 0.5 --variogram-weight 0.12 --transfer-brier-weight 0.20)
#         iter9_scaled_gnn (--modality-dropout-p 0.5 --variogram-weight 0.12 --transfer-brier-weight 0.20)
#     - Wave 3: train_iter9_final_ensemble.py + calibrate_v5_val.py (Val-only NN cancel stacker + seq_gnn L_16
#         + Student-t copula) + train_transfer_residual_head.py (operator hold-time residual head)
#     - Wave 4: R2 sync (via R2_UPLOAD_URI before shutdown) + mandatory AUTO_POWEROFF=1.
#
# Safety Guardrails:
#   - External VM_CREATED_EPOCH billing clock (never reset on relaunch)
#   - Hard pre-cap spend stops + GPU idle watchdog (<20% util for >=10m) + trap AUTO_POWEROFF=1
#   - Individual PID failure checking (wait_pid_checked) so no concurrent job failure is swallowed
#   - Excludes .env / credentials from all uploads & syncs

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

MODE="${1:-gpu}"  # "cpu-prep" or "gpu"
DRY_RUN="${DRY_RUN:-0}"
if [ "${2:-}" = "--dry-run" ]; then
  DRY_RUN=1
fi

if [ "$MODE" = "cpu-prep" ]; then
  STAGE_MAX_SECONDS="${STAGE_MAX_SECONDS:-21600}"
  HOURLY_RATE_USD="${HOURLY_RATE_USD:-1.056}"
  NO_NEW_JOBS_USD="${NO_NEW_JOBS_USD:-5.30}"
  SOFT_CAP_USD="${SOFT_CAP_USD:-5.80}"
  HARD_CAP_USD="${HARD_CAP_USD:-6.30}"
  CPU_JOBS="${CPU_JOBS:-32}"
  DUCKDB_MEM="${DUCKDB_MEM:-96GB}"
else
  STAGE_MAX_SECONDS="${STAGE_MAX_SECONDS:-18000}"
  HOURLY_RATE_USD="${HOURLY_RATE_USD:-1.80}"
  NO_NEW_JOBS_USD="${NO_NEW_JOBS_USD:-7.60}"
  SOFT_CAP_USD="${SOFT_CAP_USD:-8.20}"
  HARD_CAP_USD="${HARD_CAP_USD:-9.00}"
  CPU_JOBS="${CPU_JOBS:-24}"
  DUCKDB_MEM="${DUCKDB_MEM:-64GB}"
fi

GPU_IDLE_WARN_MIN="${GPU_IDLE_WARN_MIN:-10}"
GPU_IDLE_WARN_SECONDS="${GPU_IDLE_WARN_SECONDS:-$(( GPU_IDLE_WARN_MIN * 60 ))}"
WATCHDOG_INTERVAL_SEC="${WATCHDOG_INTERVAL_SEC:-30}"
VM_CREATED_EPOCH="${VM_CREATED_EPOCH:-}"
LGB_JOBS="${LGB_JOBS:-$(( CPU_JOBS > 6 ? CPU_JOBS - 4 : CPU_JOBS ))}"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/pipeline/.venv_cuda}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs/cloud_v6}"
AUTO_POWEROFF="${AUTO_POWEROFF:-1}"
R2_UPLOAD_URI="${R2_UPLOAD_URI:-}"          # e.g. r2:bucket/v6_stage1 or s3://bucket/v6_stage1 (syncs BEFORE AUTO_POWEROFF)
R2_ENDPOINT_URL="${R2_ENDPOINT_URL:-}"      # optional for aws s3 sync
RAW_TAR_2024="${RAW_TAR_2024:-}"            # optional path to 2024.tar if not unpacked in RAW_2YR_DIR
RAW_TAR_2025="${RAW_TAR_2025:-}"            # optional path to 2025.tar if not unpacked in RAW_2YR_DIR
GNN_MAX_CACHE_GIB="${GNN_MAX_CACHE_GIB:-12.0}"

# v6 Model Hyperparameters & Time Caps
MODALITY_DROPOUT_P="${MODALITY_DROPOUT_P:-0.5}"
VARIOGRAM_WEIGHT="${VARIOGRAM_WEIGHT:-0.12}"
TRANSFER_BRIER_WEIGHT="${TRANSFER_BRIER_WEIGHT:-0.20}"
MAX_TRAIN_ROWS_V6="${MAX_TRAIN_ROWS_V6:-20000000}"
TRAIN_ONLY_PRESERVE_AUX="${TRAIN_ONLY_PRESERVE_AUX:-0}"
GPU_OVERLAP_LGB="${GPU_OVERLAP_LGB:-0}"
GPU_LGB_THREADS="${GPU_LGB_THREADS:-16}"
GBDT_OOF_FOLDS="${GBDT_OOF_FOLDS:-2}"
LGB_MAX_BIN="${LGB_MAX_BIN:-127}"
ITER5_LGB_FV_MAX_MIN="${ITER5_LGB_FV_MAX_MIN:-10}"
ITER5_LGB_RV_MAX_MIN="${ITER5_LGB_RV_MAX_MIN:-10}"
ITER5_LGB_CANCEL_MAX_MIN="${ITER5_LGB_CANCEL_MAX_MIN:-7}"
ITER5_GPU_FV_MAX_MIN="${ITER5_GPU_FV_MAX_MIN:-10}"
ITER5_GPU_RV_MAX_MIN="${ITER5_GPU_RV_MAX_MIN:-10}"
ITER5_GPU_CANCEL_MAX_MIN="${ITER5_GPU_CANCEL_MAX_MIN:-7}"
GNN_FULL_EPOCHS="${GNN_FULL_EPOCHS:-8}"
SEQ_GNN_EPOCHS="${SEQ_GNN_EPOCHS:-6}"
HURDLE_MOLN_EPOCHS="${HURDLE_MOLN_EPOCHS:-12}"
ITER6_FV_LGB_FULL_CAP_S="${ITER6_FV_LGB_FULL_CAP_S:-45.0}"
ITER6_FV_LGB_OOF_CAP_S="${ITER6_FV_LGB_OOF_CAP_S:-25.0}"
ITER6_RV_LGB_FULL_CAP_S="${ITER6_RV_LGB_FULL_CAP_S:-65.0}"
ITER6_RV_LGB_OOF_CAP_S="${ITER6_RV_LGB_OOF_CAP_S:-35.0}"
ITER6_ALT_TOTAL_MAX_MIN="${ITER6_ALT_TOTAL_MAX_MIN:-25.0}"

RAW_2YR_DIR="${RAW_2YR_DIR:-$ROOT_DIR/data/raw_2024_2025}"
SNAP_V6_DIR="${SNAP_V6_DIR:-$ROOT_DIR/data/processed/snapshots_v6}"
FEAT_V6_DIR="${FEAT_V6_DIR:-$ROOT_DIR/data/processed/features_v6}"
MODELS_V6_DIR="${MODELS_V6_DIR:-$ROOT_DIR/data/processed/models_v6}"
CACHE_V6_DIR="${CACHE_V6_DIR:-$ROOT_DIR/data/processed/gnn_cache_v6}"
BENCH_V6_DIR="${BENCH_V6_DIR:-$ROOT_DIR/data/processed/benchmarks_v6}"

if [[ "$VM_CREATED_EPOCH" =~ ^[0-9]+$ ]] && [ "$VM_CREATED_EPOCH" -gt 0 ]; then
  START_EPOCH="$VM_CREATED_EPOCH"
else
  START_EPOCH="$(date +%s)"
fi
STAGE_FILE="/tmp/rtr_v6_current_stage_$$"
CURRENT_STAGE="init"
ACTIVE_PIDS=()
COMPLETED_CLEANLY=0
BUDGET_HOLD_HIT=0
WATCHDOG_PID=""

PY="${VENV_DIR}/bin/python"
if [ ! -x "$PY" ]; then
  PY="python3"
fi

set_current_stage() {
  CURRENT_STAGE="$1"
  if [ "$DRY_RUN" != "1" ]; then
    printf '%s' "$1" > "$STAGE_FILE"
  fi
}

get_current_stage() {
  if [ -r "$STAGE_FILE" ]; then
    cat "$STAGE_FILE"
  else
    printf '%s' "$CURRENT_STAGE"
  fi
}

elapsed_seconds() {
  echo $(( $(date +%s) - START_EPOCH ))
}

estimated_spend_usd() {
  python3 - "$START_EPOCH" "$HOURLY_RATE_USD" <<'PY'
import sys, time
el = max(0.0, time.time() - float(sys.argv[1]))
print(f"{(el / 3600.0) * float(sys.argv[2]):.4f}")
PY
}

budget_ok() {
  python3 - "$START_EPOCH" "$HOURLY_RATE_USD" "$NO_NEW_JOBS_USD" "$STAGE_MAX_SECONDS" <<'PY'
import sys, time
el = max(0.0, time.time() - float(sys.argv[1]))
sp = (el / 3600.0) * float(sys.argv[2])
sys.exit(0 if (sp < float(sys.argv[3]) and el < float(sys.argv[4]) * 0.92) else 1)
PY
}

sample_gpu_util_pct() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    local val
    val="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -dc '0-9')"
    if [ -n "$val" ]; then
      echo "$val"
      return 0
    fi
  fi
  echo "-1"
}

write_status_json() {
  [ "$DRY_RUN" = "1" ] && return 0
  local state="$1"
  local stage="$2"
  local note="${3:-}"
  local gpu_util="${4:--1}"
  local gpu_idle_sec="${5:-0}"
  local gpu_idle_warn="${6:-false}"
  local spend elapsed tmp_file
  spend="$(estimated_spend_usd)"
  elapsed="$(elapsed_seconds)"
  tmp_file="$(mktemp /tmp/cloud_v6_status.XXXXXX)"
  cat > "$tmp_file" <<EOF
{
  "pipeline": "v6_two_stage_smart_dag_${MODE}",
  "state": "$state",
  "stage": "$stage",
  "note": "$note",
  "start_epoch": $START_EPOCH,
  "elapsed_seconds": $elapsed,
  "stage_max_seconds": $STAGE_MAX_SECONDS,
  "estimated_spend_usd": $spend,
  "no_new_jobs_usd": $NO_NEW_JOBS_USD,
  "soft_cap_usd": $SOFT_CAP_USD,
  "hard_cap_usd": $HARD_CAP_USD,
  "gpu_util_pct": $gpu_util,
  "gpu_idle_seconds": $gpu_idle_sec,
  "gpu_idle_warn_min": $GPU_IDLE_WARN_MIN,
  "gpu_idle_warning": $gpu_idle_warn,
  "updated_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "pid": $$
}
EOF
  cp "$tmp_file" "$ROOT_DIR/.cloud_status.tmp.$$"
  mv -f "$ROOT_DIR/.cloud_status.tmp.$$" "$ROOT_DIR/cloud_status.json"
  mv -f "$tmp_file" "/tmp/cloud_status.json"
}

cleanup_and_shutdown() {
  local rc=$?
  trap - EXIT INT TERM
  local reason="${1:-exit}"
  if [ -n "$WATCHDOG_PID" ] && kill -0 "$WATCHDOG_PID" 2>/dev/null; then
    kill -TERM "$WATCHDOG_PID" 2>/dev/null || true
  fi
  pkill -TERM -P $$ 2>/dev/null || true
  for pid in "${ACTIVE_PIDS[@]:-}"; do
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  local cur_stage
  cur_stage="$(get_current_stage)"
  if [ "$COMPLETED_CLEANLY" != "1" ] && [ "$BUDGET_HOLD_HIT" != "1" ]; then
    local st="stopped"
    [ "$rc" -ne 0 ] && st="failed"
    write_status_json "$st" "$cur_stage" "${reason}_rc_${rc}"
  fi
  rm -f "$STAGE_FILE"
  if [ "$DRY_RUN" != "1" ] && [ "$AUTO_POWEROFF" = "1" ]; then
    echo "[watchdog] Triggering safe shutdown ($reason, rc=$rc)..."
    sudo -n shutdown -h now || true
  fi
  exit "$rc"
}

watchdog_loop() {
  local gpu_low_since=""
  while true; do
    sleep "$WATCHDOG_INTERVAL_SEC"
    local el sp cur_stage now_ep gpu_util gpu_idle_sec=0 gpu_idle_warn="false"
    el="$(elapsed_seconds)"
    sp="$(estimated_spend_usd)"
    cur_stage="$(get_current_stage)"
    now_ep="$(date +%s)"
    gpu_util="$(sample_gpu_util_pct)"
    if [ "$MODE" = "gpu" ] && [ "$gpu_util" -ge 0 ] 2>/dev/null; then
      if [ "$gpu_util" -lt 20 ]; then
        [ -z "$gpu_low_since" ] && gpu_low_since="$now_ep"
        gpu_idle_sec=$(( now_ep - gpu_low_since ))
        if [ "$GPU_IDLE_WARN_SECONDS" -gt 0 ] && [ "$gpu_idle_sec" -ge "$GPU_IDLE_WARN_SECONDS" ] && [ "$cur_stage" != "init" ]; then
          gpu_idle_warn="true"
          echo "[watchdog][WARN] Sustained low GPU utilization (${gpu_util}% < 20%) for ${gpu_idle_sec}s during stage=${cur_stage}" >&2
        fi
      else
        gpu_low_since=""
      fi
    fi
    write_status_json "running" "$cur_stage" "heartbeat" "$gpu_util" "$gpu_idle_sec" "$gpu_idle_warn"

    local over_cap
    over_cap="$(python3 - "$el" "$STAGE_MAX_SECONDS" "$sp" "$SOFT_CAP_USD" "$HARD_CAP_USD" <<'PY'
import sys
el, max_s, sp, soft_cap, hard_cap = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
print("hard" if sp >= hard_cap else ("soft" if (el >= max_s or sp >= soft_cap) else "0"))
PY
)"
    if [ "$over_cap" = "hard" ] || [ "$over_cap" = "soft" ]; then
      local over_cap_up
      over_cap_up="$(printf '%s' "$over_cap" | tr '[:lower:]' '[:upper:]')"
      echo "[watchdog] ${over_cap_up} LIMIT HIT: elapsed=${el}s/${STAGE_MAX_SECONDS}s spend=\$${sp}/soft=\$${SOFT_CAP_USD}/hard=\$${HARD_CAP_USD}" >&2
      pkill -TERM -P $$ 2>/dev/null || true
      kill -TERM $$ 2>/dev/null || true
      break
    fi
  done
}

wait_pid_checked() {
  local pid="$1"
  local label="$2"
  local rc=0
  wait "$pid" || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "[ERROR] Background job '$label' (pid=$pid) failed with exit code $rc!" >&2
    return "$rc"
  fi
  echo "[OK] Background job '$label' (pid=$pid) exited cleanly."
}

run_cmd() {
  if [ "$DRY_RUN" = "1" ]; then
    printf '[dry-run] %q' "$1"
    shift
    for a in "$@"; do
      printf ' %q' "$a"
    done
    printf '\n'
    return 0
  fi
  "$@"
}

unpack_raw_tars_if_needed() {
  [ "$DRY_RUN" = "1" ] && return 0
  local n_pq
  n_pq="$(find "$RAW_2YR_DIR" -type f -name '*.parquet' ! -name '._*' 2>/dev/null | wc -l | tr -d ' ')"
  if [ "${n_pq:-0}" -ge 24 ]; then
    return 0
  fi
  local t24="${RAW_TAR_2024:-$RAW_2YR_DIR/2024.tar}"
  local t25="${RAW_TAR_2025:-$RAW_2YR_DIR/2025.tar}"
  for tf in "$t24" "$t25"; do
    if [ -n "$tf" ] && [ -f "$tf" ]; then
      echo "[v6][cpu-prep] Unpacking raw archive $tf -> $RAW_2YR_DIR..."
      mkdir -p "$RAW_2YR_DIR"
      tar -xf "$tf" -C "$RAW_2YR_DIR"
    fi
  done
}

sync_dir_to_r2() {
  local src_dir="$1"
  local rel_dst="$2"
  [ -z "$R2_UPLOAD_URI" ] && return 0
  [ "$DRY_RUN" != "1" ] && [ ! -d "$src_dir" ] && return 0
  local target="${R2_UPLOAD_URI%/}/${rel_dst}"
  if [[ "$R2_UPLOAD_URI" == s3://* ]]; then
    local ep_args=()
    [ -n "$R2_ENDPOINT_URL" ] && ep_args=(--endpoint-url "$R2_ENDPOINT_URL")
    run_cmd aws s3 sync "${ep_args[@]}" \
      --exclude ".env*" --exclude "*secret*" --exclude "*credentials*" --exclude "*.key" --exclude "*.pem" \
      "$src_dir" "$target"
  else
    run_cmd rclone copy \
      --exclude ".env*" --exclude "*secret*" --exclude "*credentials*" --exclude "*.key" --exclude "*.pem" \
      --transfers 8 --checkers 16 \
      "$src_dir" "$target"
  fi
}

run_cpu_prep() {
  echo "[v6][cpu-prep] Building 24/24-month (2024+2025) snapshots -> features_v6 -> iter5/iter6 CPU LightGBM (md=$MODALITY_DROPOUT_P)"
  if [ "$DRY_RUN" != "1" ] && [ "$AUTO_POWEROFF" = "1" ] && [ -z "$R2_UPLOAD_URI" ]; then
    echo "[v6][WARN] AUTO_POWEROFF=1 with R2_UPLOAD_URI unset — set R2_UPLOAD_URI or AUTO_POWEROFF=0 so outputs are synced before shutdown!" >&2
  fi
  unpack_raw_tars_if_needed

  set_current_stage "snapshots_v6"
  if [ "$DRY_RUN" != "1" ] && [ -f "$SNAP_V6_DIR/snapshots_train_v5.parquet" ] && [ -f "$SNAP_V6_DIR/snapshots_test.parquet" ]; then
    echo "[v6][resume] Reusing pre-built snapshots_v6 under $SNAP_V6_DIR"
  else
    budget_ok || { BUDGET_HOLD_HIT=1; echo "[v6][budget] Halting before snapshots_v6"; return 1; }
    local extra_snap_args=()
    if [ "$TRAIN_ONLY_PRESERVE_AUX" = "1" ]; then
      extra_snap_args+=(--train-only-preserve-aux)
    fi
    run_cmd "$PY" -m pipeline.build_snapshots_v5 \
      --input-path "$RAW_2YR_DIR" \
      --output-dir "$SNAP_V6_DIR" \
      --eb-out-path "$SNAP_V6_DIR/poc_eb_causal_v6.json" \
      --train-start 2024-01-01 \
      --train-end 2025-12-03 \
      --val-start 2025-12-04 \
      --val-end 2025-12-16 \
      --test-start 2025-12-17 \
      --test-end 2025-12-31 \
      --max-train-rows "$MAX_TRAIN_ROWS_V6" \
      --memory-limit "$DUCKDB_MEM" \
      --threads "$CPU_JOBS" \
      "${extra_snap_args[@]}"
  fi

  set_current_stage "features_v6"
  if [ "$DRY_RUN" != "1" ] && [ -f "$FEAT_V6_DIR/feature_manifest_v5.json" ] && [ -f "$FEAT_V6_DIR/features_train_v5.parquet" ]; then
    echo "[v6][resume] Reusing pre-built features_v6 under $FEAT_V6_DIR"
  else
    budget_ok || { BUDGET_HOLD_HIT=1; echo "[v6][budget] Halting before features_v6"; return 1; }
    run_cmd "$PY" -m pipeline.models.build_features_v5 \
      --snap-dir "$SNAP_V6_DIR" \
      --out-dir "$FEAT_V6_DIR" \
      --eb-path "$SNAP_V6_DIR/poc_eb_causal_v6.json" \
      --memory-limit "$DUCKDB_MEM" \
      --threads "$CPU_JOBS"
  fi

  set_current_stage "iter5_lgb_cpu"
  if [ "$DRY_RUN" != "1" ] && [ -f "$MODELS_V6_DIR/iter5/_parts/lgb/lgb_meta.json" ]; then
    echo "[v6][resume] Reusing pre-built iter5 _parts/lgb"
  else
    budget_ok || { BUDGET_HOLD_HIT=1; echo "[v6][budget] Halting before iter5_lgb_cpu"; return 1; }
    OMP_NUM_THREADS="$LGB_JOBS" MKL_NUM_THREADS="$LGB_JOBS" \
      run_cmd "$PY" -m pipeline.models.train_iter5_specialists \
        --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
        --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter5_results.json" \
        --n-jobs "$LGB_JOBS" --device cpu --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
        --lgb-max-bin "$LGB_MAX_BIN" --model-families lgb --skip-ablation \
        --modality-dropout-p "$MODALITY_DROPOUT_P" \
        --fv-lgb-max-min "$ITER5_LGB_FV_MAX_MIN" \
        --rv-lgb-max-min "$ITER5_LGB_RV_MAX_MIN" \
        --cancel-lgb-max-min "$ITER5_LGB_CANCEL_MAX_MIN"
  fi

  set_current_stage "iter6_lgb_cpu"
  if [ "$DRY_RUN" != "1" ] && [ -f "$MODELS_V6_DIR/iter6/_parts/lgb/lgb_meta.json" ]; then
    echo "[v6][resume] Reusing pre-built iter6 _parts/lgb"
  else
    budget_ok || { BUDGET_HOLD_HIT=1; echo "[v6][budget] Halting before iter6_lgb_cpu"; return 1; }
    OMP_NUM_THREADS="$LGB_JOBS" MKL_NUM_THREADS="$LGB_JOBS" \
      run_cmd "$PY" -m pipeline.models.train_iter6_ordinal_crps \
        --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
        --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter6_results.json" \
        --n-jobs "$LGB_JOBS" --device cpu --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
        --lgb-max-bin "$LGB_MAX_BIN" --model-families lgb \
        --modality-dropout-p "$MODALITY_DROPOUT_P"
  fi

  if [ -n "$R2_UPLOAD_URI" ]; then
    set_current_stage "r2_sync_stage1"
    echo "[v6][cpu-prep] Syncing Stage 1 artifacts -> $R2_UPLOAD_URI (excluding secrets/.env)..."
    sync_dir_to_r2 "$SNAP_V6_DIR" "snapshots_v6"
    sync_dir_to_r2 "$FEAT_V6_DIR" "features_v6"
    sync_dir_to_r2 "$MODELS_V6_DIR/iter5" "models_v6/iter5"
    sync_dir_to_r2 "$MODELS_V6_DIR/iter6" "models_v6/iter6"
  fi

  COMPLETED_CLEANLY=1
  write_status_json "completed" "cpu_prep_done" "stage1_complete"
  echo "[v6][cpu-prep] Complete! Spend=\$$(estimated_spend_usd)"
}

run_gpu_train() {
  if [ "$DRY_RUN" != "1" ] && [ "$AUTO_POWEROFF" = "1" ] && [ -z "$R2_UPLOAD_URI" ]; then
    echo "[v6][WARN] AUTO_POWEROFF=1 with R2_UPLOAD_URI unset — set R2_UPLOAD_URI or AUTO_POWEROFF=0 so trained v6 models are synced before shutdown!" >&2
  fi
  echo "[v6][gpu] Starting Wave 1A: iter5 GPU (CUDA XGB + GPU CatBoost, md=$MODALITY_DROPOUT_P, overlap_lgb=$GPU_OVERLAP_LGB)"
  set_current_stage "wave1a_iter5_gpu"
  budget_ok || { BUDGET_HOLD_HIT=1; echo "[v6][budget] Halting before Wave 1A"; return 1; }
  if [ "$DRY_RUN" = "1" ]; then
    run_cmd "$PY" -m pipeline.models.train_iter5_specialists \
      --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
      --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter5_results.json" \
      --n-jobs 4 --device cuda --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
      --model-families gpu --skip-ablation --modality-dropout-p "$MODALITY_DROPOUT_P" \
      --fv-xgb-max-min "$ITER5_GPU_FV_MAX_MIN" --fv-cb-max-min "$ITER5_GPU_FV_MAX_MIN" \
      --rv-xgb-max-min "$ITER5_GPU_RV_MAX_MIN" \
      --cancel-xgb-max-min "$ITER5_GPU_CANCEL_MAX_MIN" --cancel-cb-max-min "$ITER5_GPU_CANCEL_MAX_MIN"
    if [ "$GPU_OVERLAP_LGB" = "1" ]; then
      run_cmd "$PY" -m pipeline.models.train_iter5_specialists \
        --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
        --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter5_results.json" \
        --n-jobs "$GPU_LGB_THREADS" --device cpu --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
        --lgb-max-bin "$LGB_MAX_BIN" --model-families lgb --skip-ablation \
        --modality-dropout-p "$MODALITY_DROPOUT_P" \
        --fv-lgb-max-min "$ITER5_LGB_FV_MAX_MIN" \
        --rv-lgb-max-min "$ITER5_LGB_RV_MAX_MIN" \
        --cancel-lgb-max-min "$ITER5_LGB_CANCEL_MAX_MIN"
    fi
  else
    local pid_i5_gpu="" pid_i5_lgb=""
    if [ -f "$MODELS_V6_DIR/iter5/_parts/gpu/gpu_meta.json" ] || { [ -f "$BENCH_V6_DIR/iter5_results.json" ] && [ -f "$MODELS_V6_DIR/iter5/preds/test_delay_logits.npy" ]; }; then
      echo "[v6][resume] Reusing completed iter5 GPU family"
    else
      OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        "$PY" -m pipeline.models.train_iter5_specialists \
          --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
          --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter5_results.json" \
          --n-jobs 4 --device cuda --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
          --model-families gpu --skip-ablation --modality-dropout-p "$MODALITY_DROPOUT_P" \
          --fv-xgb-max-min "$ITER5_GPU_FV_MAX_MIN" --fv-cb-max-min "$ITER5_GPU_FV_MAX_MIN" \
          --rv-xgb-max-min "$ITER5_GPU_RV_MAX_MIN" \
          --cancel-xgb-max-min "$ITER5_GPU_CANCEL_MAX_MIN" --cancel-cb-max-min "$ITER5_GPU_CANCEL_MAX_MIN" \
          >"$LOG_DIR/iter5_gpu.log" 2>&1 &
      pid_i5_gpu=$!
      ACTIVE_PIDS+=("$pid_i5_gpu")
    fi
    if [ "$GPU_OVERLAP_LGB" = "1" ] && [ ! -f "$MODELS_V6_DIR/iter5/_parts/lgb/lgb_meta.json" ]; then
      OMP_NUM_THREADS="$GPU_LGB_THREADS" MKL_NUM_THREADS="$GPU_LGB_THREADS" \
        "$PY" -m pipeline.models.train_iter5_specialists \
          --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
          --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter5_results.json" \
          --n-jobs "$GPU_LGB_THREADS" --device cpu --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
          --lgb-max-bin "$LGB_MAX_BIN" --model-families lgb --skip-ablation \
          --modality-dropout-p "$MODALITY_DROPOUT_P" \
          --fv-lgb-max-min "$ITER5_LGB_FV_MAX_MIN" \
          --rv-lgb-max-min "$ITER5_LGB_RV_MAX_MIN" \
          --cancel-lgb-max-min "$ITER5_LGB_CANCEL_MAX_MIN" \
          >"$LOG_DIR/iter5_lgb_cpu.log" 2>&1 &
      pid_i5_lgb=$!
      ACTIVE_PIDS+=("$pid_i5_lgb")
    fi
    local w1a_rc=0
    if [ -n "$pid_i5_gpu" ]; then wait_pid_checked "$pid_i5_gpu" "wave1a_iter5_gpu" || w1a_rc=$?; fi
    if [ -n "$pid_i5_lgb" ]; then wait_pid_checked "$pid_i5_lgb" "wave1a_iter5_lgb_cpu" || w1a_rc=$?; fi
    if [ "$w1a_rc" -ne 0 ]; then
      echo "[ERROR] Wave 1A failed (rc=$w1a_rc). Aborting!" >&2
      return "$w1a_rc"
    fi
  fi

  echo "[v6][gpu] Starting Wave 1B (CPU+GPU Overlap): $( [ "$GPU_OVERLAP_LGB" = "1" ] && echo "iter6 LGB (CPU)" || echo "iter5 merge (CPU)" ) || iter6 GPU (CUDA XGB/CB, md=$MODALITY_DROPOUT_P)"
  set_current_stage "wave1b_iter5_merge_iter6_gpu"
  budget_ok || { BUDGET_HOLD_HIT=1; echo "[v6][budget] Halting before Wave 1B"; return 1; }

  if [ "$DRY_RUN" = "1" ]; then
    if [ "$GPU_OVERLAP_LGB" = "1" ]; then
      run_cmd "$PY" -m pipeline.models.train_iter6_ordinal_crps \
        --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
        --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter6_results.json" \
        --n-jobs "$GPU_LGB_THREADS" --device cpu --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
        --lgb-max-bin "$LGB_MAX_BIN" --model-families lgb \
        --modality-dropout-p "$MODALITY_DROPOUT_P"
    else
      run_cmd "$PY" -m pipeline.models.train_iter5_specialists \
        --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
        --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter5_results.json" \
        --n-jobs "$LGB_JOBS" --device cpu --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
        --lgb-max-bin "$LGB_MAX_BIN" --model-families merge --skip-ablation \
        --modality-dropout-p "$MODALITY_DROPOUT_P"
    fi
    run_cmd "$PY" -m pipeline.models.train_iter6_ordinal_crps \
      --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
      --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter6_results.json" \
      --n-jobs 4 --device cuda --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
      --model-families gpu --modality-dropout-p "$MODALITY_DROPOUT_P"
  else
    local pid_i5_merge="" pid_i6_lgb="" pid_i6_gpu=""
    if [ "$GPU_OVERLAP_LGB" = "1" ]; then
      if [ ! -f "$MODELS_V6_DIR/iter6/_parts/lgb/lgb_meta.json" ]; then
        OMP_NUM_THREADS="$GPU_LGB_THREADS" MKL_NUM_THREADS="$GPU_LGB_THREADS" \
          "$PY" -m pipeline.models.train_iter6_ordinal_crps \
            --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
            --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter6_results.json" \
            --n-jobs "$GPU_LGB_THREADS" --device cpu --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
            --lgb-max-bin "$LGB_MAX_BIN" --model-families lgb \
            --fv-lgb-full-cap-s "$ITER6_FV_LGB_FULL_CAP_S" --fv-lgb-oof-cap-s "$ITER6_FV_LGB_OOF_CAP_S" \
            --rv-lgb-full-cap-s "$ITER6_RV_LGB_FULL_CAP_S" --rv-lgb-oof-cap-s "$ITER6_RV_LGB_OOF_CAP_S" \
            --modality-dropout-p "$MODALITY_DROPOUT_P" \
            >"$LOG_DIR/iter6_lgb_cpu.log" 2>&1 &
        pid_i6_lgb=$!
        ACTIVE_PIDS+=("$pid_i6_lgb")
      else
        echo "[v6][resume] Reusing completed iter6 LGB family"
      fi
    elif [ ! -f "$BENCH_V6_DIR/iter5_results.json" ] || [ ! -f "$MODELS_V6_DIR/iter5/preds/test_delay_logits.npy" ]; then
      OMP_NUM_THREADS="$LGB_JOBS" MKL_NUM_THREADS="$LGB_JOBS" \
        "$PY" -m pipeline.models.train_iter5_specialists \
          --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
          --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter5_results.json" \
          --n-jobs "$LGB_JOBS" --device cpu --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
          --lgb-max-bin "$LGB_MAX_BIN" --model-families merge --skip-ablation \
          --modality-dropout-p "$MODALITY_DROPOUT_P" \
          >"$LOG_DIR/iter5_merge.log" 2>&1 &
      pid_i5_merge=$!
      ACTIVE_PIDS+=("$pid_i5_merge")
    else
      echo "[v6][resume] Reusing completed iter5 merge"
    fi

    if [ ! -f "$MODELS_V6_DIR/iter6/_parts/gpu/gpu_meta.json" ] && { [ ! -f "$BENCH_V6_DIR/iter6_results.json" ] || [ ! -f "$MODELS_V6_DIR/iter6/preds/test_delay_logits.npy" ]; }; then
      OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        "$PY" -m pipeline.models.train_iter6_ordinal_crps \
          --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
          --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter6_results.json" \
          --n-jobs 4 --device cuda --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
          --model-families gpu --alt-total-max-min "$ITER6_ALT_TOTAL_MAX_MIN" \
          --modality-dropout-p "$MODALITY_DROPOUT_P" \
          >"$LOG_DIR/iter6_gpu.log" 2>&1 &
      pid_i6_gpu=$!
      ACTIVE_PIDS+=("$pid_i6_gpu")
    else
      echo "[v6][resume] Reusing completed iter6 GPU family"
    fi

    local w1b_rc=0
    if [ -n "$pid_i5_merge" ]; then wait_pid_checked "$pid_i5_merge" "wave1b_iter5_merge" || w1b_rc=$?; fi
    if [ -n "$pid_i6_lgb" ]; then wait_pid_checked "$pid_i6_lgb" "wave1b_iter6_lgb_cpu" || w1b_rc=$?; fi
    if [ -n "$pid_i6_gpu" ]; then wait_pid_checked "$pid_i6_gpu" "wave1b_iter6_gpu" || w1b_rc=$?; fi
    if [ "$w1b_rc" -ne 0 ]; then
      echo "[ERROR] Wave 1B failed (rc=$w1b_rc). Aborting!" >&2
      return "$w1b_rc"
    fi
  fi

  echo "[v6][gpu] Starting Wave 1C (CPU+GPU Overlap): $( [ "$GPU_OVERLAP_LGB" = "1" ] && echo "iter5+iter6 merge (CPU)" || echo "iter6 merge (CPU)" ) || Hurdle-MoLN (GPU bf16, md=$MODALITY_DROPOUT_P)"
  set_current_stage "wave1c_iter6_merge_and_moln"
  budget_ok || { BUDGET_HOLD_HIT=1; echo "[v6][budget] Halting before Wave 1C"; return 1; }

  if [ "$DRY_RUN" = "1" ]; then
    if [ "$GPU_OVERLAP_LGB" = "1" ]; then
      run_cmd "$PY" -m pipeline.models.train_iter5_specialists \
        --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
        --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter5_results.json" \
        --n-jobs "$LGB_JOBS" --device cpu --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
        --lgb-max-bin "$LGB_MAX_BIN" --model-families merge --skip-ablation \
        --modality-dropout-p "$MODALITY_DROPOUT_P"
    fi
    run_cmd "$PY" -m pipeline.models.train_iter6_ordinal_crps \
      --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
      --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter6_results.json" \
      --n-jobs "$LGB_JOBS" --device cpu --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
      --lgb-max-bin "$LGB_MAX_BIN" --model-families merge \
      --modality-dropout-p "$MODALITY_DROPOUT_P"
    run_cmd "$PY" -m pipeline.models.train_hurdle_moln \
      --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
      --gnn-cache-dir "$CACHE_V6_DIR" --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/hurdle_moln_results.json" \
      --modality-dropout-p "$MODALITY_DROPOUT_P" --blocked-cv --device cuda --epochs 12
  else
    local pid_merges="" pid_moln=""
    (
      set -euo pipefail
      if [ ! -f "$BENCH_V6_DIR/iter5_results.json" ] || [ ! -f "$MODELS_V6_DIR/iter5/preds/test_delay_logits.npy" ]; then
        OMP_NUM_THREADS="$LGB_JOBS" MKL_NUM_THREADS="$LGB_JOBS" \
          "$PY" -m pipeline.models.train_iter5_specialists \
            --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
            --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter5_results.json" \
            --n-jobs "$LGB_JOBS" --device cpu --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
            --lgb-max-bin "$LGB_MAX_BIN" --model-families merge --skip-ablation \
            --modality-dropout-p "$MODALITY_DROPOUT_P" \
            >"$LOG_DIR/iter5_merge.log" 2>&1
      fi
      if [ ! -f "$BENCH_V6_DIR/iter6_results.json" ] || [ ! -f "$MODELS_V6_DIR/iter6/preds/test_delay_logits.npy" ]; then
        OMP_NUM_THREADS="$LGB_JOBS" MKL_NUM_THREADS="$LGB_JOBS" \
          "$PY" -m pipeline.models.train_iter6_ordinal_crps \
            --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
            --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter6_results.json" \
            --n-jobs "$LGB_JOBS" --device cpu --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
            --lgb-max-bin "$LGB_MAX_BIN" --model-families merge \
            --modality-dropout-p "$MODALITY_DROPOUT_P" \
            >"$LOG_DIR/iter6_merge.log" 2>&1
      fi
    ) &
    pid_merges=$!
    ACTIVE_PIDS+=("$pid_merges")

    if [ ! -f "$BENCH_V6_DIR/hurdle_moln_results.json" ] || [ ! -f "$MODELS_V6_DIR/hurdle_moln/preds/test_delay_logits.npy" ]; then
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        "$PY" -m pipeline.models.train_hurdle_moln \
          --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
          --gnn-cache-dir "$CACHE_V6_DIR" --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/hurdle_moln_results.json" \
          --modality-dropout-p "$MODALITY_DROPOUT_P" --blocked-cv --device cuda --epochs "$HURDLE_MOLN_EPOCHS" \
          >"$LOG_DIR/hurdle_moln.log" 2>&1 &
      pid_moln=$!
      ACTIVE_PIDS+=("$pid_moln")
    else
      echo "[v6][resume] Reusing completed hurdle_moln"
    fi

    local w1c_rc=0
    if [ -n "$pid_merges" ]; then wait_pid_checked "$pid_merges" "wave1c_merges" || w1c_rc=$?; fi
    if [ -n "$pid_moln" ]; then wait_pid_checked "$pid_moln" "wave1c_hurdle_moln" || w1c_rc=$?; fi
    if [ "$w1c_rc" -ne 0 ]; then
      echo "[ERROR] Wave 1C failed (rc=$w1c_rc). Aborting before Wave 1D!" >&2
      return "$w1c_rc"
    fi
  fi

  echo "[v6][gpu] Starting Wave 1D: build_gnn_graphs_v2 (full CPU DuckDB, consumes merged iter5/6 priors -> gnn_cache_v6)"
  set_current_stage "wave1d_gnn_cache"
  if [ "$DRY_RUN" != "1" ] && [ -f "$CACHE_V6_DIR/cache_manifest.json" ] && [ -f "$CACHE_V6_DIR/scaler_stats.pt" ]; then
    echo "[v6][resume] Reusing completed gnn_cache_v6"
  else
    budget_ok || { BUDGET_HOLD_HIT=1; echo "[v6][budget] Halting before Wave 1D"; return 1; }
    OMP_NUM_THREADS="$CPU_JOBS" MKL_NUM_THREADS="$CPU_JOBS" \
      run_cmd "$PY" -m pipeline.models.build_gnn_graphs_v2 \
        --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
        --cache-dir "$CACHE_V6_DIR" --models-dir "$MODELS_V6_DIR" \
        --memory-limit "$DUCKDB_MEM" --threads "$CPU_JOBS" --max-cache-gib "$GNN_MAX_CACHE_GIB" \
        --device cuda --blocked-cv
  fi

  echo "[v6][gpu] Starting Wave 2: Concurrent 3-GNN bf16 Wave (md=$MODALITY_DROPOUT_P, vario=$VARIOGRAM_WEIGHT, tr_br=$TRANSFER_BRIER_WEIGHT)"
  set_current_stage "wave2_gnns"
  budget_ok || { BUDGET_HOLD_HIT=1; echo "[v6][budget] Halting before Wave 2"; return 1; }

  if [ "$DRY_RUN" = "1" ]; then
    run_cmd "$PY" -m pipeline.models.train_iter7_gnn_v2 \
      --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
      --cache-dir "$CACHE_V6_DIR" --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter7_results.json" \
      --full-epochs "$GNN_FULL_EPOCHS" --modality-dropout-p "$MODALITY_DROPOUT_P" \
      --variogram-weight "$VARIOGRAM_WEIGHT" --transfer-brier-weight "$TRANSFER_BRIER_WEIGHT" \
      --blocked-cv --device cuda
    run_cmd "$PY" -m pipeline.models.train_seq_gnn \
      --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
      --cache-dir "$CACHE_V6_DIR" --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/seq_gnn_results.json" \
      --epochs "$SEQ_GNN_EPOCHS" --hurdle-moln-head --modality-dropout-p "$MODALITY_DROPOUT_P" \
      --variogram-weight "$VARIOGRAM_WEIGHT" --transfer-brier-weight "$TRANSFER_BRIER_WEIGHT" \
      --blocked-cv --device cuda
    run_cmd "$PY" -m pipeline.models.train_iter9_scaled_gnn \
      --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
      --cache-dir "$CACHE_V6_DIR" --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter9_results.json" \
      --full-epochs "$GNN_FULL_EPOCHS" --modality-dropout-p "$MODALITY_DROPOUT_P" \
      --variogram-weight "$VARIOGRAM_WEIGHT" --transfer-brier-weight "$TRANSFER_BRIER_WEIGHT" \
      --blocked-cv --device cuda
  else
    local pid_i7="" pid_seq="" pid_i9=""
    if [ ! -f "$BENCH_V6_DIR/iter7_results.json" ] || [ ! -f "$MODELS_V6_DIR/iter7/preds/test_delay_logits.npy" ]; then
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
        "$PY" -m pipeline.models.train_iter7_gnn_v2 \
          --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
          --cache-dir "$CACHE_V6_DIR" --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter7_results.json" \
          --full-epochs "$GNN_FULL_EPOCHS" --modality-dropout-p "$MODALITY_DROPOUT_P" \
          --variogram-weight "$VARIOGRAM_WEIGHT" --transfer-brier-weight "$TRANSFER_BRIER_WEIGHT" \
          --blocked-cv --device cuda >"$LOG_DIR/iter7.log" 2>&1 &
      pid_i7=$!
      ACTIVE_PIDS+=("$pid_i7")
    else
      echo "[v6][resume] Reusing completed iter7"
    fi

    if [ ! -f "$BENCH_V6_DIR/seq_gnn_results.json" ] || [ ! -f "$MODELS_V6_DIR/seq_gnn/preds/test_delay_logits.npy" ]; then
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
        "$PY" -m pipeline.models.train_seq_gnn \
          --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
          --cache-dir "$CACHE_V6_DIR" --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/seq_gnn_results.json" \
          --epochs "$SEQ_GNN_EPOCHS" --hurdle-moln-head --modality-dropout-p "$MODALITY_DROPOUT_P" \
          --variogram-weight "$VARIOGRAM_WEIGHT" --transfer-brier-weight "$TRANSFER_BRIER_WEIGHT" \
          --blocked-cv --device cuda >"$LOG_DIR/seq_gnn.log" 2>&1 &
      pid_seq=$!
      ACTIVE_PIDS+=("$pid_seq")
    else
      echo "[v6][resume] Reusing completed seq_gnn"
    fi

    if [ ! -f "$BENCH_V6_DIR/iter9_results.json" ] || [ ! -f "$MODELS_V6_DIR/iter9/preds/test_delay_logits.npy" ]; then
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
        "$PY" -m pipeline.models.train_iter9_scaled_gnn \
          --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" --manifest-path "$FEAT_V6_DIR/feature_manifest_v5.json" \
          --cache-dir "$CACHE_V6_DIR" --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter9_results.json" \
          --full-epochs "$GNN_FULL_EPOCHS" --modality-dropout-p "$MODALITY_DROPOUT_P" \
          --variogram-weight "$VARIOGRAM_WEIGHT" --transfer-brier-weight "$TRANSFER_BRIER_WEIGHT" \
          --blocked-cv --device cuda >"$LOG_DIR/iter9.log" 2>&1 &
      pid_i9=$!
      ACTIVE_PIDS+=("$pid_i9")
    else
      echo "[v6][resume] Reusing completed iter9"
    fi

    local w2_rc=0
    if [ -n "$pid_i7" ]; then wait_pid_checked "$pid_i7" "wave2_iter7_gnn_v2" || w2_rc=$?; fi
    if [ -n "$pid_seq" ]; then wait_pid_checked "$pid_seq" "wave2_seq_gnn" || w2_rc=$?; fi
    if [ -n "$pid_i9" ]; then wait_pid_checked "$pid_i9" "wave2_iter9_scaled_gnn" || w2_rc=$?; fi
    if [ "$w2_rc" -ne 0 ]; then
      echo "[ERROR] Wave 2 failed (rc=$w2_rc). Aborting before Wave 3!" >&2
      return "$w2_rc"
    fi
  fi

  echo "[v6][gpu] Starting Wave 3: Ensemble + Val Calibration + Transfer Residual Head"
  set_current_stage "wave3_ensemble_calib"
  budget_ok || { BUDGET_HOLD_HIT=1; echo "[v6][budget] Halting before Wave 3"; return 1; }

  if [ "$DRY_RUN" != "1" ] && [ -f "$BENCH_V6_DIR/iter9_ens_results.json" ] && [ -f "$MODELS_V6_DIR/iter9_ens/preds/test_delay_logits.npy" ]; then
    echo "[v6][resume] Reusing completed iter9_ens"
  else
    run_cmd "$PY" -m pipeline.models.train_iter9_final_ensemble \
      --snap-dir "$SNAP_V6_DIR" --feat-dir "$FEAT_V6_DIR" \
      --gnn-cache-dir "$CACHE_V6_DIR" --models-dir "$MODELS_V6_DIR" --results-path "$BENCH_V6_DIR/iter9_ens_results.json" \
      --blocked-cv --device cuda
  fi

  if [ "$DRY_RUN" != "1" ] && [ -f "$BENCH_V6_DIR/v6_val_calib_report.json" ] && [ -f "$MODELS_V6_DIR/iter9_ens/student_t_copula_params.json" ]; then
    echo "[v6][resume] Reusing completed v6 Val calibration"
  else
    run_cmd "$PY" -m pipeline.models.calibrate_v5_val \
      --snap-dir "$SNAP_V6_DIR" --models-dir "$MODELS_V6_DIR" \
      --out-report "$BENCH_V6_DIR/v6_val_calib_report.json" --device cuda --apply
  fi

  if [ "$DRY_RUN" != "1" ] && [ -f "$MODELS_V6_DIR/iter9_ens/transfer_residual_head.pkl" ] && [ -f "$BENCH_V6_DIR/transfer_residual_head_report.json" ]; then
    echo "[v6][resume] Reusing completed transfer_residual_head"
  else
    run_cmd "$PY" -m pipeline.models.train_transfer_residual_head \
      --snap-dir "$SNAP_V6_DIR" --models-dir "$MODELS_V6_DIR" \
      --out-artifact "$MODELS_V6_DIR/iter9_ens/transfer_residual_head.pkl" \
      --out-report "$BENCH_V6_DIR/transfer_residual_head_report.json" --device cuda
  fi

  if [ -n "$R2_UPLOAD_URI" ]; then
    set_current_stage "r2_sync_stage2"
    echo "[v6][gpu] Syncing trained v6 models & benchmarks -> $R2_UPLOAD_URI (excluding secrets/.env)..."
    sync_dir_to_r2 "$MODELS_V6_DIR" "models_v6"
    sync_dir_to_r2 "$BENCH_V6_DIR" "benchmarks_v6"
    sync_dir_to_r2 "$CACHE_V6_DIR" "gnn_cache_v6"
  fi

  COMPLETED_CLEANLY=1
  write_status_json "completed" "gpu_done" "stage2_complete"
  echo "[v6][gpu] Complete! Total estimated spend=\$$(estimated_spend_usd)"
}

if [ "$DRY_RUN" != "1" ]; then
  mkdir -p "$LOG_DIR" "$SNAP_V6_DIR" "$FEAT_V6_DIR" "$MODELS_V6_DIR" "$CACHE_V6_DIR" "$BENCH_V6_DIR"
  printf '%s' "$CURRENT_STAGE" > "$STAGE_FILE"
  trap 'cleanup_and_shutdown exit' EXIT
  trap 'cleanup_and_shutdown int' INT
  trap 'cleanup_and_shutdown term' TERM
  watchdog_loop &
  WATCHDOG_PID=$!
fi

case "$MODE" in
  cpu-prep) run_cpu_prep ;;
  gpu) run_gpu_train ;;
  *) echo "Usage: $0 {cpu-prep|gpu} [--dry-run]" >&2; exit 2 ;;
esac
