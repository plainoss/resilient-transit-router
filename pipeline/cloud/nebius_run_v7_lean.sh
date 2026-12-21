#!/usr/bin/env bash
# Turn-Key Lean v7 Cloud GPU Runner (Hard Cap: $12.00 TOTAL — $6.00 CPU prep + $6.00 GPU burst)
#
# Ready to start directly once Phase 2 Gate 2 passes (or user approves) AND raw 2024-2025 tars are staged:
#   Stage 1 (CPU VM: cpu-d3 32vcpu-128gb + 350 GiB SSD @ ~$1.10/hr, hard cap $6.00):
#     USER_APPROVED_V7_CLOUD_SPEND=1 VM_CREATED_EPOCH=<epoch> R2_UPLOAD_URI=s3://<bucket>/v7 \
#       R2_ENDPOINT_URL=https://storage.eu-south1.nebius.cloud bash pipeline/cloud/nebius_run_v7_lean.sh cpu-prep
#   Stage 2 (GPU VM: gpu-rtx6000-a + ~400 GiB SSD @ ~$1.84/hr On-Demand, hard cap $6.00):
#     USER_APPROVED_V7_CLOUD_SPEND=1 VM_CREATED_EPOCH=<epoch> R2_UPLOAD_URI=s3://<bucket>/v7 \
#       R2_ENDPOINT_URL=https://storage.eu-south1.nebius.cloud bash pipeline/cloud/nebius_run_v7_lean.sh gpu
#   Local pull BEFORE deleting bucket (disk-safe — excludes ~7 GiB */preds/*; ALWAYS keep scaler/manifests/EB!):
#     aws s3 sync --endpoint-url "$R2_ENDPOINT_URL" --exclude "*/preds/*" --exclude "_parts/*" \
#       "s3://<bucket>/v7/models_v7" data/processed/models_v7
#     mkdir -p data/processed/gnn_cache_v7 data/processed/features_v7 data/processed/snapshots_v7
#     aws s3 cp --endpoint-url "$R2_ENDPOINT_URL" "s3://<bucket>/v7/gnn_cache_v7/scaler_stats.pt" data/processed/gnn_cache_v7/scaler_stats.pt
#     aws s3 cp --endpoint-url "$R2_ENDPOINT_URL" "s3://<bucket>/v7/gnn_cache_v7/cache_manifest.json" data/processed/gnn_cache_v7/cache_manifest.json
#     aws s3 cp --endpoint-url "$R2_ENDPOINT_URL" "s3://<bucket>/v7/features_v7/feature_manifest_v5.json" data/processed/features_v7/feature_manifest_v5.json
#     aws s3 cp --endpoint-url "$R2_ENDPOINT_URL" "s3://<bucket>/v7/snapshots_v7/poc_eb_causal_v7.json" data/processed/snapshots_v7/poc_eb_causal_v7.json
#
# Free $0 local modes (never boot any VM):
#   bash pipeline/cloud/nebius_run_v7_lean.sh --dry-run      # prints every exact command & guardrail
#   bash pipeline/cloud/nebius_run_v7_lean.sh --smoke-test   # runs tiny local synthetic E2E check
#
# Lean v7 Changes vs v6 (all grounded in Phase 1 findings):
#   - Deletes dead/low-weight GPU GBDT compute: drops iter5 fv_cb/fv_xgb/rv_xgb (0% weight in v5 & v6)
#     and iter6 XGB/CB (0% FV in v5 & v6; RV XGB was 0.2-0.7 in v5, 0.2 at k=12 only in v6).
#     Merges LightGBM-only priors cleanly via pipeline/models/merge_lgb_only_priors.py.
#   - Target round counts instead of tight wall-clock caps (fixes v6 iter6 RV 22-33 tree starvation).
#   - Uses build_snapshots_v5 default min_rv_frac=0.55 (45% FV / 55% RV, matching v6 stage1b).
#   - Trains all 3 GNNs (iter7, seq_gnn, iter9) to 10 epochs (not 4 mid-descent).
#   - Post-calibration overrides: copula_factor_source=seq_gnn, alpha_RV->RV=0.15, pit_calibration.RV=false.
#   - Note (S1-A audit): build_gnn_graphs_v2.py production path is 100% pure CPU/DuckDB (--device is
#     only used inside --smoke-test) and only depends on snapshots_v7, features_v7, and merged
#     iter5/iter6 priors. It can be moved onto cpu-d3 right after merge_lgb_only_priors so Stage 2
#     GPU never idles waiting on DuckDB cache construction.
#   - External VM_CREATED_EPOCH billing clock, 10-min <20% GPU idle watchdog, AUTO_POWEROFF=1 trap,
#     marker-verified artifact sync on budget stop, wait_pid_checked on every parallel job,
#     .env*/secret exclusions on all syncs.
#   - Note: AUTO_POWEROFF stops the VM OS only; Nebius keeps billing disks/buckets until CLI deletion.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

MODE="${1:-plan}"   # "plan" | "dry-run" | "smoke-test" | "cpu-prep" | "gpu"
DRY_RUN="${DRY_RUN:-0}"
if [ "$MODE" = "--dry-run" ]; then MODE="dry-run"; fi
if [ "$MODE" = "--smoke-test" ]; then MODE="smoke-test"; fi
if [ "${2:-}" = "--dry-run" ]; then DRY_RUN=1; fi

if [ "$MODE" = "cpu-prep" ]; then
  STAGE_MAX_SECONDS="${STAGE_MAX_SECONDS:-19200}"
  HOURLY_RATE_USD="${CPU_HOURLY_USD:-1.10}"
  NO_NEW_JOBS_USD="${NO_NEW_JOBS_USD:-5.20}"
  SOFT_CAP_USD="${SOFT_CAP_USD:-5.65}"
  HARD_CAP_USD="${HARD_CAP_USD:-6.00}"
  CPU_JOBS="${CPU_JOBS:-32}"
  DUCKDB_MEM="${DUCKDB_MEM:-96GB}"
else
  STAGE_MAX_SECONDS="${STAGE_MAX_SECONDS:-11400}"
  HOURLY_RATE_USD="${GPU_HOURLY_USD:-1.84}"
  NO_NEW_JOBS_USD="${NO_NEW_JOBS_USD:-5.00}"
  SOFT_CAP_USD="${SOFT_CAP_USD:-5.55}"
  HARD_CAP_USD="${HARD_CAP_USD:-6.00}"
  CPU_JOBS="${CPU_JOBS:-24}"
  DUCKDB_MEM="${DUCKDB_MEM:-64GB}"
fi

TOTAL_BUDGET_HARD_CAP_USD="12.00"
GPU_IDLE_WARN_MIN="${GPU_IDLE_WARN_MIN:-10}"
GPU_IDLE_WARN_SECONDS="$(( GPU_IDLE_WARN_MIN * 60 ))"
WATCHDOG_INTERVAL_SEC="${WATCHDOG_INTERVAL_SEC:-30}"
VM_CREATED_EPOCH="${VM_CREATED_EPOCH:-}"
LGB_JOBS="${LGB_JOBS:-$(( CPU_JOBS > 6 ? CPU_JOBS - 4 : CPU_JOBS ))}"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/pipeline/.venv_cuda}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs/cloud_v7}"
AUTO_POWEROFF="${AUTO_POWEROFF:-1}"
R2_UPLOAD_URI="${R2_UPLOAD_URI:-}"
R2_ENDPOINT_URL="${R2_ENDPOINT_URL:-}"
RAW_TAR_2024="${RAW_TAR_2024:-}"
RAW_TAR_2025="${RAW_TAR_2025:-}"
GNN_MAX_CACHE_GIB="${GNN_MAX_CACHE_GIB:-12.0}"

# Lean v7 Hyperparameters (target rounds with generous safety caps — no tree starvation)
MODALITY_DROPOUT_P="${MODALITY_DROPOUT_P:-0.25}"
VARIOGRAM_WEIGHT="${VARIOGRAM_WEIGHT:-0.12}"
TRANSFER_BRIER_WEIGHT="${TRANSFER_BRIER_WEIGHT:-0.20}"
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
GNN_FULL_EPOCHS="${GNN_FULL_EPOCHS:-10}"
SEQ_GNN_EPOCHS="${SEQ_GNN_EPOCHS:-10}"
HURDLE_MOLN_EPOCHS="${HURDLE_MOLN_EPOCHS:-14}"
COPULA_ALPHA_RVRV="${COPULA_ALPHA_RVRV:-0.15}"

# Isolated output dirs (never touch frozen models/, models_v4/, models_v5/, models_v6/, benchmarks*/)
RAW_2YR_DIR="${RAW_2YR_DIR:-$ROOT_DIR/data/raw_2024_2025}"
SNAP_V7_DIR="${SNAP_V7_DIR:-$ROOT_DIR/data/processed/snapshots_v7}"
FEAT_V7_DIR="${FEAT_V7_DIR:-$ROOT_DIR/data/processed/features_v7}"
MODELS_V7_DIR="${MODELS_V7_DIR:-$ROOT_DIR/data/processed/models_v7}"
CACHE_V7_DIR="${CACHE_V7_DIR:-$ROOT_DIR/data/processed/gnn_cache_v7}"
BENCH_V7_DIR="${BENCH_V7_DIR:-$ROOT_DIR/data/processed/benchmarks_v7}"

PY="${VENV_DIR}/bin/python"
if [ ! -x "$PY" ]; then
  if [ -x "$ROOT_DIR/pipeline/.venv/bin/python" ]; then
    PY="$ROOT_DIR/pipeline/.venv/bin/python"
  else
    PY="python3"
  fi
fi

if [[ "$VM_CREATED_EPOCH" =~ ^[0-9]+$ ]] && [ "$VM_CREATED_EPOCH" -gt 0 ]; then
  START_EPOCH="$VM_CREATED_EPOCH"
else
  START_EPOCH="$(date +%s)"
fi

STAGE_FILE="/tmp/rtr_v7_current_stage_$$"
BUDGET_STOP_FILE="/tmp/rtr_v7_budget_stop_$$"
CURRENT_STAGE="init"
ACTIVE_PIDS=()
COMPLETED_CLEANLY=0
BUDGET_HOLD_HIT=0
WATCHDOG_PID=""

set_current_stage() {
  CURRENT_STAGE="$1"
  [ "$DRY_RUN" != "1" ] && printf '%s' "$1" > "$STAGE_FILE" || true
}
get_current_stage() {
  if [ -r "$STAGE_FILE" ]; then cat "$STAGE_FILE"; else printf '%s' "$CURRENT_STAGE"; fi
}
elapsed_seconds() { echo $(( $(date +%s) - START_EPOCH )); }
estimated_spend_usd() {
  python3 - "$START_EPOCH" "$HOURLY_RATE_USD" <<'PY'
import sys, time
print(f"{(max(0.0, time.time() - float(sys.argv[1])) / 3600.0) * float(sys.argv[2]):.4f}")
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
    [ -n "$val" ] && { echo "$val"; return 0; }
  fi
  echo "-1"
}
write_status_json() {
  [ "$DRY_RUN" = "1" ] && return 0
  local state="$1" stage="$2" note="${3:-}" gpu_util="${4:--1}" gpu_idle_sec="${5:-0}" gpu_idle_warn="${6:-false}"
  local spend elapsed tmp_file
  spend="$(estimated_spend_usd)"; elapsed="$(elapsed_seconds)"
  tmp_file="$(mktemp /tmp/cloud_v7_status.XXXXXX)"
  cat > "$tmp_file" <<EOF
{
  "pipeline": "v7_lean_${MODE}",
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
  "gpu_idle_warning": $gpu_idle_warn,
  "updated_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "pid": $$
}
EOF
  cp "$tmp_file" "$ROOT_DIR/.cloud_v7_status.tmp.$$"
  mv -f "$ROOT_DIR/.cloud_v7_status.tmp.$$" "$ROOT_DIR/cloud_status.json"
  mv -f "$tmp_file" "/tmp/cloud_v7_status.json"
}
sync_completed_artifacts_best_effort() {
  [ "$DRY_RUN" = "1" ] && return 0
  [ -z "$R2_UPLOAD_URI" ] && return 0
  echo "[v7-watchdog] Best-effort sync of completed marker-verified artifacts -> $R2_UPLOAD_URI..."
  if [ "$MODE" = "cpu-prep" ]; then
    [ -f "$SNAP_V7_DIR/poc_eb_causal_v7.json" ] && [ -f "$SNAP_V7_DIR/snapshots_test.parquet" ] && sync_dir_to_r2 "$SNAP_V7_DIR" "snapshots_v7" || true
    [ -f "$FEAT_V7_DIR/feature_manifest_v5.json" ] && [ -f "$FEAT_V7_DIR/features_train_v5.parquet" ] && sync_dir_to_r2 "$FEAT_V7_DIR" "features_v7" || true
    if [ -f "$MODELS_V7_DIR/iter5/model_meta.json" ]; then
      sync_dir_to_r2 "$MODELS_V7_DIR/iter5" "models_v7/iter5" --exclude-parts || true
    elif [ -f "$MODELS_V7_DIR/iter5/_parts/lgb/lgb_meta.json" ]; then
      sync_dir_to_r2 "$MODELS_V7_DIR/iter5" "models_v7/iter5" || true
    fi
    if [ -f "$MODELS_V7_DIR/iter6/model_meta.json" ]; then
      sync_dir_to_r2 "$MODELS_V7_DIR/iter6" "models_v7/iter6" --exclude-parts || true
    elif [ -f "$MODELS_V7_DIR/iter6/_parts/lgb/lgb_meta.json" ]; then
      sync_dir_to_r2 "$MODELS_V7_DIR/iter6" "models_v7/iter6" || true
    fi
  elif [ "$MODE" = "gpu" ]; then
    [ -f "$CACHE_V7_DIR/cache_manifest.json" ] && [ -f "$CACHE_V7_DIR/scaler_stats.pt" ] && sync_dir_to_r2 "$CACHE_V7_DIR" "gnn_cache_v7" || true
    for comp in hurdle_moln iter7 seq_gnn iter9 iter9_ens; do
      [ -f "$BENCH_V7_DIR/${comp}_results.json" ] && [ -d "$MODELS_V7_DIR/$comp/preds" ] && sync_dir_to_r2 "$MODELS_V7_DIR/$comp" "models_v7/$comp" || true
    done
  fi
  [ -d "$BENCH_V7_DIR" ] && sync_dir_to_r2 "$BENCH_V7_DIR" "benchmarks_v7" || true
  [ -d "$LOG_DIR" ] && sync_dir_to_r2 "$LOG_DIR" "logs/cloud_v7" || true
}
cleanup_and_shutdown() {
  local rc=$? reason="${1:-exit}"
  trap - EXIT INT TERM
  [ -n "$WATCHDOG_PID" ] && kill -0 "$WATCHDOG_PID" 2>/dev/null && kill -TERM "$WATCHDOG_PID" 2>/dev/null || true
  pkill -TERM -P $$ 2>/dev/null || true
  for pid in "${ACTIVE_PIDS[@]:-}"; do
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && kill -TERM "$pid" 2>/dev/null || true
  done
  local cur_stage
  cur_stage="$(get_current_stage)"
  if [ -f "$BUDGET_STOP_FILE" ]; then
    BUDGET_HOLD_HIT=1
    [ "$rc" -eq 0 ] && rc=124
    write_status_json "budget_stopped" "$cur_stage" "$(cat "$BUDGET_STOP_FILE" 2>/dev/null || echo cap_hit)"
  elif [ "$COMPLETED_CLEANLY" != "1" ] && [ "$BUDGET_HOLD_HIT" != "1" ]; then
    local st="stopped"; [ "$rc" -ne 0 ] && st="failed"
    [ "$reason" = "term" ] && [ "$rc" -eq 0 ] && rc=143
    write_status_json "$st" "$cur_stage" "${reason}_rc_${rc}"
  fi
  if [ "$DRY_RUN" != "1" ] && [ -n "$R2_UPLOAD_URI" ]; then
    if [ "$COMPLETED_CLEANLY" = "1" ]; then
      [ -d "$LOG_DIR" ] && sync_dir_to_r2 "$LOG_DIR" "logs/cloud_v7" || true
    else
      sync_completed_artifacts_best_effort || true
    fi
  fi
  rm -f "$STAGE_FILE" "$BUDGET_STOP_FILE"
  if [ "$DRY_RUN" != "1" ] && [ "$AUTO_POWEROFF" = "1" ]; then
    echo "[v7-watchdog] Safe shutdown ($reason, rc=$rc)..."
    sudo -n shutdown -h now || true
  fi
  exit "$rc"
}
watchdog_loop() {
  local gpu_low_since=""
  while true; do
    sleep "$WATCHDOG_INTERVAL_SEC"
    local el sp cur_stage now_ep gpu_util gpu_idle_sec=0 gpu_idle_warn="false"
    el="$(elapsed_seconds)"; sp="$(estimated_spend_usd)"; cur_stage="$(get_current_stage)"; now_ep="$(date +%s)"
    gpu_util="$(sample_gpu_util_pct)"
    if [ "$MODE" = "gpu" ] && [ "$gpu_util" -ge 0 ] 2>/dev/null; then
      if [ "$gpu_util" -lt 20 ]; then
        [ -z "$gpu_low_since" ] && gpu_low_since="$now_ep"
        gpu_idle_sec=$(( now_ep - gpu_low_since ))
        if [ "$GPU_IDLE_WARN_SECONDS" -gt 0 ] && [ "$gpu_idle_sec" -ge "$GPU_IDLE_WARN_SECONDS" ] && [ "$cur_stage" != "init" ]; then
          gpu_idle_warn="true"
          echo "[v7-watchdog][WARN] GPU util ${gpu_util}% < 20% for ${gpu_idle_sec}s (stage=${cur_stage})" >&2
        fi
      else
        gpu_low_since=""
      fi
    fi
    write_status_json "running" "$cur_stage" "heartbeat" "$gpu_util" "$gpu_idle_sec" "$gpu_idle_warn"
    local over_cap
    over_cap="$(python3 - "$el" "$STAGE_MAX_SECONDS" "$sp" "$SOFT_CAP_USD" "$HARD_CAP_USD" <<'PY'
import sys
el, max_s, sp, soft_cap, hard_cap = map(float, sys.argv[1:6])
print("hard" if sp >= hard_cap else ("soft" if (el >= max_s or sp >= soft_cap) else "0"))
PY
)"
    if [ "$over_cap" = "hard" ] || [ "$over_cap" = "soft" ]; then
      local over_cap_upper
      over_cap_upper="$(printf '%s' "$over_cap" | tr '[:lower:]' '[:upper:]')"
      echo "[v7-watchdog] ${over_cap_upper} LIMIT HIT: elapsed=${el}s spend=\$${sp} soft=\$${SOFT_CAP_USD} hard=\$${HARD_CAP_USD}" >&2
      printf '%s_limit_hit_spend_%s' "$over_cap" "$sp" > "$BUDGET_STOP_FILE" 2>/dev/null || true
      kill -TERM $$ 2>/dev/null || true
      break
    fi
  done
}
wait_pid_checked() {
  local pid="$1" label="$2" rc=0
  wait "$pid" || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "[ERROR] Background job '$label' (pid=$pid) failed rc=$rc!" >&2
    return "$rc"
  fi
  echo "[OK] Background job '$label' (pid=$pid) exited cleanly."
}
run_cmd() {
  if [ "$DRY_RUN" = "1" ]; then
    printf '[dry-run] %q' "$1"; shift
    for a in "$@"; do printf ' %q' "$a"; done
    printf '\n'
    return 0
  fi
  "$@"
}
sync_dir_to_r2() {
  local src_dir="$1" rel_dst="$2" opt="${3:-}"
  [ -z "$R2_UPLOAD_URI" ] && return 0
  [ "$DRY_RUN" != "1" ] && [ ! -d "$src_dir" ] && return 0
  local target="${R2_UPLOAD_URI%/}/${rel_dst}"
  if [[ "$R2_UPLOAD_URI" == s3://* ]]; then
    local ep_args=(); [ -n "$R2_ENDPOINT_URL" ] && ep_args=(--endpoint-url "$R2_ENDPOINT_URL")
    local ex_args=()
    [ "$opt" = "--exclude-parts" ] && ex_args=(--exclude "_parts/*")
    run_cmd aws s3 sync "${ep_args[@]}" \
      --exclude ".env*" --exclude "*secret*" --exclude "*credentials*" --exclude "*.key" --exclude "*.pem" \
      "${ex_args[@]}" "$src_dir" "$target"
  else
    local ex_args=()
    [ "$opt" = "--exclude-parts" ] && ex_args=(--exclude "_parts/**")
    run_cmd rclone copy \
      --exclude ".env*" --exclude "*secret*" --exclude "*credentials*" --exclude "*.key" --exclude "*.pem" \
      "${ex_args[@]}" --transfers 8 --checkers 16 "$src_dir" "$target"
  fi
}
sync_dir_from_r2() {
  local rel_src="$1" dst_dir="$2" opt="${3:-}"
  [ -z "$R2_UPLOAD_URI" ] && return 0
  local src="${R2_UPLOAD_URI%/}/${rel_src}"
  if [ "$DRY_RUN" != "1" ]; then mkdir -p "$dst_dir"; fi
  if [[ "$R2_UPLOAD_URI" == s3://* ]]; then
    local ep_args=(); [ -n "$R2_ENDPOINT_URL" ] && ep_args=(--endpoint-url "$R2_ENDPOINT_URL")
    local ex_args=()
    [ "$opt" = "--exclude-parts" ] && ex_args=(--exclude "_parts/*")
    run_cmd aws s3 sync "${ep_args[@]}" \
      --exclude ".env*" --exclude "*secret*" --exclude "*credentials*" --exclude "*.key" --exclude "*.pem" \
      "${ex_args[@]}" "$src" "$dst_dir"
  else
    local ex_args=()
    [ "$opt" = "--exclude-parts" ] && ex_args=(--exclude "_parts/**")
    run_cmd rclone copy \
      --exclude ".env*" --exclude "*secret*" --exclude "*credentials*" --exclude "*.key" --exclude "*.pem" \
      "${ex_args[@]}" --transfers 8 --checkers 16 "$src" "$dst_dir"
  fi
}
count_year_parquets() {
  local yr="$1"
  if [ ! -d "$RAW_2YR_DIR" ]; then
    echo "0"
    return 0
  fi
  find "$RAW_2YR_DIR" -type f -name "${yr}-*.parquet" ! -name '._*' 2>/dev/null | wc -l | tr -d ' '
}
unpack_raw_tars_if_needed() {
  if [ "$DRY_RUN" = "1" ]; then
    [ -n "$R2_UPLOAD_URI" ] && sync_dir_from_r2 "raw_2024_2025" "$RAW_2YR_DIR"
    return 0
  fi
  local n24 n25
  n24="$(count_year_parquets 2024)"
  n25="$(count_year_parquets 2025)"
  if [ "${n24:-0}" -ge 300 ] && [ "${n25:-0}" -ge 300 ]; then
    echo "[v7][cpu-prep] Raw corpus ready: 2024=${n24} parquets, 2025=${n25} parquets"
    return 0
  fi
  local tf24="${RAW_TAR_2024:-$RAW_2YR_DIR/2024.tar}"
  local tf25="${RAW_TAR_2025:-$RAW_2YR_DIR/2025.tar}"
  if [ -n "$R2_UPLOAD_URI" ] && { { [ "${n24:-0}" -lt 300 ] && [ ! -f "$tf24" ]; } || { [ "${n25:-0}" -lt 300 ] && [ ! -f "$tf25" ]; }; }; then
    echo "[v7][cpu-prep] Pulling raw 2024-2025 tarballs from $R2_UPLOAD_URI/raw_2024_2025..."
    sync_dir_from_r2 "raw_2024_2025" "$RAW_2YR_DIR"
  fi
  if [ "${n24:-0}" -lt 300 ] && [ -f "$tf24" ]; then
    echo "[v7][cpu-prep] Unpacking $tf24 -> $RAW_2YR_DIR..."
    mkdir -p "$RAW_2YR_DIR"
    tar -xf "$tf24" -C "$RAW_2YR_DIR"
  fi
  if [ "${n25:-0}" -lt 300 ] && [ -f "$tf25" ]; then
    echo "[v7][cpu-prep] Unpacking $tf25 -> $RAW_2YR_DIR..."
    mkdir -p "$RAW_2YR_DIR"
    tar -xf "$tf25" -C "$RAW_2YR_DIR"
  fi
  n24="$(count_year_parquets 2024)"
  n25="$(count_year_parquets 2025)"
  if [ "${n24:-0}" -lt 300 ] || [ "${n25:-0}" -lt 300 ]; then
    echo "[ERROR] Incomplete raw corpus in $RAW_2YR_DIR (2024=${n24}, 2025=${n25}; expected >=300 daily Parquets each)." >&2
    return 1
  fi
  echo "[v7][cpu-prep] Verified full raw corpus: 2024=${n24} parquets, 2025=${n25} parquets"
}
apply_v7_post_overrides() {
  run_cmd "$PY" - "$MODELS_V7_DIR/iter9_ens/ensemble_config.json" "$MODELS_V7_DIR/iter9_ens/student_t_copula_params.json" "$BENCH_V7_DIR/v7_post_overrides.json" "$COPULA_ALPHA_RVRV" <<'PY'
import json, sys
from pathlib import Path
cfg_p, st_p, rep_p, alpha_rvrv = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4])
cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
if not st_p.exists():
    raise FileNotFoundError(f"Missing {st_p}; calibrate_v5_val --apply must emit student_t_copula_params.json")
st_cfg = json.loads(st_p.read_text(encoding="utf-8"))
before = {
    "copula_factor_source": cfg.get("copula_factor_source"),
    "copula_alpha_by_regime_pair": cfg.get("copula_alpha_by_regime_pair"),
    "student_t_factor_source": st_cfg.get("copula_factor_source"),
    "student_t_alpha_by_regime_pair": st_cfg.get("alpha_by_regime_pair"),
    "pit_rv": cfg.get("pit_calibration", {}).get("apply_by_regime", {}).get("RV"),
}
cfg["copula_factor_source"] = {"name": "seq_gnn", "w_iter7": 0.0, "w_iter9": 0.0, "w_seq_gnn": 1.0}
rp = dict(cfg.get("copula_alpha_by_regime_pair") or st_cfg.get("alpha_by_regime_pair") or {"FV->FV": 1.15, "FV->RV": 1.0, "RV->FV": 1.15, "RV->RV": 0.85})
rp["RV->RV"] = alpha_rvrv
cfg["copula_alpha_by_regime_pair"] = rp
cfg.setdefault("pit_calibration", {}).setdefault("apply_by_regime", {})["RV"] = False
cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

st_rp = dict(st_cfg.get("alpha_by_regime_pair") or rp)
st_rp["RV->RV"] = alpha_rvrv
st_cfg["alpha_by_regime_pair"] = st_rp
st_cfg["copula_factor_source"] = "seq_gnn"
st_p.write_text(json.dumps(st_cfg, indent=2), encoding="utf-8")

rep_p.parent.mkdir(parents=True, exist_ok=True)
rep_p.write_text(json.dumps({"before": before, "after": {
    "copula_factor_source": cfg["copula_factor_source"],
    "copula_alpha_by_regime_pair": cfg["copula_alpha_by_regime_pair"],
    "student_t_factor_source": st_cfg["copula_factor_source"],
    "student_t_alpha_by_regime_pair": st_cfg["alpha_by_regime_pair"],
    "pit_rv": False,
}}, indent=2), encoding="utf-8")
print(f"[v7][overrides] Applied seq_gnn L_16, RV->RV alpha={alpha_rvrv}, pit.RV=False -> {cfg_p} & {st_p}")
PY
}

run_cpu_prep() {
  echo "[v7][cpu-prep] Lean Stage 1: snapshots_v7 (min_rv_frac=0.55) -> features_v7 -> LGB-only iter5/iter6 (md=$MODALITY_DROPOUT_P, cap=\$$HARD_CAP_USD)"
  if [ "$DRY_RUN" != "1" ] && [ "$AUTO_POWEROFF" = "1" ] && [ -z "$R2_UPLOAD_URI" ]; then
    echo "[v7][WARN] AUTO_POWEROFF=1 with R2_UPLOAD_URI unset — set R2_UPLOAD_URI or AUTO_POWEROFF=0 so outputs are synced before shutdown!" >&2
  fi
  unpack_raw_tars_if_needed

  set_current_stage "snapshots_v7"
  if [ "$DRY_RUN" != "1" ] && [ -f "$SNAP_V7_DIR/snapshots_train_v5.parquet" ] && [ -f "$SNAP_V7_DIR/snapshots_test.parquet" ]; then
    echo "[v7][resume] Reusing snapshots_v7"
  else
    budget_ok || { BUDGET_HOLD_HIT=1; echo "[v7][budget] Halting before snapshots_v7"; return 1; }
    run_cmd "$PY" -m pipeline.build_snapshots_v5 \
      --input-path "$RAW_2YR_DIR" --output-dir "$SNAP_V7_DIR" \
      --eb-out-path "$SNAP_V7_DIR/poc_eb_causal_v7.json" \
      --train-start 2024-01-01 --train-end 2025-12-03 \
      --val-start 2025-12-04 --val-end 2025-12-16 \
      --test-start 2025-12-17 --test-end 2025-12-31 \
      --max-train-rows "$MAX_TRAIN_ROWS_V7" \
      --memory-limit "$DUCKDB_MEM" --threads "$CPU_JOBS"
  fi

  set_current_stage "features_v7"
  if [ "$DRY_RUN" != "1" ] && [ -f "$FEAT_V7_DIR/feature_manifest_v5.json" ] && [ -f "$FEAT_V7_DIR/features_train_v5.parquet" ]; then
    echo "[v7][resume] Reusing features_v7"
  else
    budget_ok || { BUDGET_HOLD_HIT=1; echo "[v7][budget] Halting before features_v7"; return 1; }
    run_cmd "$PY" -m pipeline.models.build_features_v5 \
      --snap-dir "$SNAP_V7_DIR" --out-dir "$FEAT_V7_DIR" \
      --eb-path "$SNAP_V7_DIR/poc_eb_causal_v7.json" \
      --memory-limit "$DUCKDB_MEM" --threads "$CPU_JOBS"
  fi

  set_current_stage "iter5_lgb_cpu"
  if [ "$DRY_RUN" != "1" ] && [ -f "$MODELS_V7_DIR/iter5/_parts/lgb/lgb_meta.json" ]; then
    echo "[v7][resume] Reusing iter5 _parts/lgb"
  else
    budget_ok || { BUDGET_HOLD_HIT=1; echo "[v7][budget] Halting before iter5_lgb_cpu"; return 1; }
    OMP_NUM_THREADS="$LGB_JOBS" MKL_NUM_THREADS="$LGB_JOBS" \
      run_cmd "$PY" -m pipeline.models.train_iter5_specialists \
        --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "$FEAT_V7_DIR/feature_manifest_v5.json" \
        --models-dir "$MODELS_V7_DIR" --results-path "$BENCH_V7_DIR/iter5_results.json" \
        --n-jobs "$LGB_JOBS" --device cpu --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
        --lgb-max-bin "$LGB_MAX_BIN" --model-families lgb --skip-ablation \
        --modality-dropout-p "$MODALITY_DROPOUT_P" \
        --fv-lgb-rounds "$FV_LGB_ROUNDS" --fv-lgb-max-min "$ITER5_LGB_SAFETY_MIN" \
        --rv-lgb-rounds "$RV_LGB_ROUNDS" --rv-lgb-max-min "$ITER5_LGB_SAFETY_MIN" \
        --cancel-lgb-rounds "$CANCEL_LGB_ROUNDS" --cancel-lgb-max-min "$ITER5_LGB_SAFETY_MIN"
  fi

  set_current_stage "iter6_lgb_cpu"
  if [ "$DRY_RUN" != "1" ] && [ -f "$MODELS_V7_DIR/iter6/_parts/lgb/lgb_meta.json" ]; then
    echo "[v7][resume] Reusing iter6 _parts/lgb"
  else
    budget_ok || { BUDGET_HOLD_HIT=1; echo "[v7][budget] Halting before iter6_lgb_cpu"; return 1; }
    OMP_NUM_THREADS="$LGB_JOBS" MKL_NUM_THREADS="$LGB_JOBS" \
      run_cmd "$PY" -m pipeline.models.train_iter6_ordinal_crps \
        --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "$FEAT_V7_DIR/feature_manifest_v5.json" \
        --models-dir "$MODELS_V7_DIR" --results-path "$BENCH_V7_DIR/iter6_results.json" \
        --n-jobs "$LGB_JOBS" --device cpu --blocked-cv --oof-folds "$GBDT_OOF_FOLDS" \
        --lgb-max-bin "$LGB_MAX_BIN" --model-families lgb \
        --modality-dropout-p "$MODALITY_DROPOUT_P" \
        --fv-lgb-rounds "$ITER6_FV_LGB_ROUNDS" --fv-lgb-full-cap-s "$ITER6_FULL_CAP_S" --fv-lgb-oof-cap-s "$ITER6_OOF_CAP_S" \
        --rv-lgb-rounds "$ITER6_RV_LGB_ROUNDS" --rv-lgb-full-cap-s "$ITER6_FULL_CAP_S" --rv-lgb-oof-cap-s "$ITER6_OOF_CAP_S"
  fi

  set_current_stage "merge_lgb_only_priors"
  if [ "$DRY_RUN" != "1" ] && [ -f "$MODELS_V7_DIR/iter5/preds/test_delay_logits.npy" ] && [ -f "$MODELS_V7_DIR/iter6/preds/test_delay_logits.npy" ]; then
    echo "[v7][resume] Reusing merged LGB-only iter5/iter6 priors"
  else
    budget_ok || { BUDGET_HOLD_HIT=1; echo "[v7][budget] Halting before merge_lgb_only_priors"; return 1; }
    OMP_NUM_THREADS="$LGB_JOBS" MKL_NUM_THREADS="$LGB_JOBS" \
      run_cmd "$PY" -m pipeline.models.merge_lgb_only_priors \
        --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "$FEAT_V7_DIR/feature_manifest_v5.json" \
        --models-dir "$MODELS_V7_DIR" --bench-dir "$BENCH_V7_DIR" \
        --modality-dropout-p "$MODALITY_DROPOUT_P"
  fi

  if [ -n "$R2_UPLOAD_URI" ]; then
    set_current_stage "r2_sync_stage1"
    sync_dir_to_r2 "$SNAP_V7_DIR" "snapshots_v7"
    sync_dir_to_r2 "$FEAT_V7_DIR" "features_v7"
    sync_dir_to_r2 "$MODELS_V7_DIR/iter5" "models_v7/iter5" --exclude-parts
    sync_dir_to_r2 "$MODELS_V7_DIR/iter6" "models_v7/iter6" --exclude-parts
    sync_dir_to_r2 "$BENCH_V7_DIR" "benchmarks_v7"
  fi

  COMPLETED_CLEANLY=1
  write_status_json "completed" "cpu_prep_done" "stage1_complete"
  echo "[v7][cpu-prep] Complete! Spend=\$$(estimated_spend_usd)"
}

run_gpu_train() {
  echo "[v7][gpu] Lean Stage 2: ZERO dead XGB/CB -> Wave1(gnn_cache || hurdle_moln) -> Wave2(3x GNN ${GNN_FULL_EPOCHS}ep) -> Wave3(ens + copula + overrides)"
  if [ "$DRY_RUN" != "1" ] && [ "$AUTO_POWEROFF" = "1" ] && [ -z "$R2_UPLOAD_URI" ]; then
    echo "[v7][WARN] AUTO_POWEROFF=1 with R2_UPLOAD_URI unset — set R2_UPLOAD_URI or AUTO_POWEROFF=0 so trained v7 models are synced before shutdown!" >&2
  fi
  if [ -n "$R2_UPLOAD_URI" ]; then
    set_current_stage "r2_pull_stage1"
    [ "$DRY_RUN" = "1" ] || { [ -f "$FEAT_V7_DIR/features_train_v5.parquet" ] && [ -f "$FEAT_V7_DIR/feature_manifest_v5.json" ] && [ -f "$FEAT_V7_DIR/features_test.parquet" ] || sync_dir_from_r2 "features_v7" "$FEAT_V7_DIR"; }
    [ "$DRY_RUN" = "1" ] || { [ -f "$SNAP_V7_DIR/snapshots_train_v5.parquet" ] && [ -f "$SNAP_V7_DIR/snapshots_val.parquet" ] && [ -f "$SNAP_V7_DIR/snapshots_test.parquet" ] || sync_dir_from_r2 "snapshots_v7" "$SNAP_V7_DIR"; }
    [ "$DRY_RUN" = "1" ] || { [ -f "$MODELS_V7_DIR/iter5/preds/test_delay_logits.npy" ] && [ -f "$MODELS_V7_DIR/iter5/model_meta.json" ] && [ -f "$MODELS_V7_DIR/iter5/cancel_stacker_cal.pkl" ] || sync_dir_from_r2 "models_v7/iter5" "$MODELS_V7_DIR/iter5" --exclude-parts; }
    [ "$DRY_RUN" = "1" ] || { [ -f "$MODELS_V7_DIR/iter6/preds/test_delay_logits.npy" ] && [ -f "$MODELS_V7_DIR/iter6/model_meta.json" ] && [ -f "$MODELS_V7_DIR/iter6/calibration_config.json" ] || sync_dir_from_r2 "models_v7/iter6" "$MODELS_V7_DIR/iter6" --exclude-parts; }
    [ "$DRY_RUN" = "1" ] || { [ -f "$BENCH_V7_DIR/iter5_results.json" ] && [ -f "$BENCH_V7_DIR/iter6_results.json" ] || sync_dir_from_r2 "benchmarks_v7" "$BENCH_V7_DIR"; }
  fi

  set_current_stage "wave1_cache_and_moln"
  budget_ok || { BUDGET_HOLD_HIT=1; echo "[v7][budget] Halting before Wave 1"; return 1; }
  if [ "$DRY_RUN" = "1" ]; then
    run_cmd "$PY" -m pipeline.models.build_gnn_graphs_v2 \
      --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "$FEAT_V7_DIR/feature_manifest_v5.json" \
      --cache-dir "$CACHE_V7_DIR" --models-dir "$MODELS_V7_DIR" \
      --memory-limit "$DUCKDB_MEM" --threads "$CPU_JOBS" --max-cache-gib "$GNN_MAX_CACHE_GIB" \
      --device cuda --blocked-cv
    run_cmd "$PY" -m pipeline.models.train_hurdle_moln \
      --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "$FEAT_V7_DIR/feature_manifest_v5.json" \
      --gnn-cache-dir "$CACHE_V7_DIR" --models-dir "$MODELS_V7_DIR" --results-path "$BENCH_V7_DIR/hurdle_moln_results.json" \
      --modality-dropout-p "$MODALITY_DROPOUT_P" --blocked-cv --device cuda --epochs "$HURDLE_MOLN_EPOCHS"
  else
    local pid_cache="" pid_moln=""
    if [ ! -f "$CACHE_V7_DIR/cache_manifest.json" ] || [ ! -f "$CACHE_V7_DIR/scaler_stats.pt" ]; then
      OMP_NUM_THREADS="$CPU_JOBS" MKL_NUM_THREADS="$CPU_JOBS" \
        "$PY" -m pipeline.models.build_gnn_graphs_v2 \
          --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "$FEAT_V7_DIR/feature_manifest_v5.json" \
          --cache-dir "$CACHE_V7_DIR" --models-dir "$MODELS_V7_DIR" \
          --memory-limit "$DUCKDB_MEM" --threads "$CPU_JOBS" --max-cache-gib "$GNN_MAX_CACHE_GIB" \
          --device cuda --blocked-cv >"$LOG_DIR/gnn_cache.log" 2>&1 &
      pid_cache=$!; ACTIVE_PIDS+=("$pid_cache")
    fi
    if [ ! -f "$BENCH_V7_DIR/hurdle_moln_results.json" ] || [ ! -f "$MODELS_V7_DIR/hurdle_moln/preds/test_delay_logits.npy" ]; then
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        "$PY" -m pipeline.models.train_hurdle_moln \
          --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "$FEAT_V7_DIR/feature_manifest_v5.json" \
          --gnn-cache-dir "$CACHE_V7_DIR" --models-dir "$MODELS_V7_DIR" --results-path "$BENCH_V7_DIR/hurdle_moln_results.json" \
          --modality-dropout-p "$MODALITY_DROPOUT_P" --blocked-cv --device cuda --epochs "$HURDLE_MOLN_EPOCHS" \
          >"$LOG_DIR/hurdle_moln.log" 2>&1 &
      pid_moln=$!; ACTIVE_PIDS+=("$pid_moln")
    fi
    local w1_rc=0
    [ -n "$pid_cache" ] && { wait_pid_checked "$pid_cache" "wave1_gnn_cache" || w1_rc=$?; }
    [ -n "$pid_moln" ] && { wait_pid_checked "$pid_moln" "wave1_hurdle_moln" || w1_rc=$?; }
    [ "$w1_rc" -ne 0 ] && { echo "[ERROR] Wave 1 failed (rc=$w1_rc)." >&2; return "$w1_rc"; }
  fi

  set_current_stage "wave2_3gnns"
  budget_ok || { BUDGET_HOLD_HIT=1; echo "[v7][budget] Halting before Wave 2"; return 1; }
  if [ "$DRY_RUN" = "1" ]; then
    run_cmd "$PY" -m pipeline.models.train_iter7_gnn_v2 \
      --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "$FEAT_V7_DIR/feature_manifest_v5.json" \
      --cache-dir "$CACHE_V7_DIR" --models-dir "$MODELS_V7_DIR" --results-path "$BENCH_V7_DIR/iter7_results.json" \
      --full-epochs "$GNN_FULL_EPOCHS" --modality-dropout-p "$MODALITY_DROPOUT_P" \
      --variogram-weight "$VARIOGRAM_WEIGHT" --transfer-brier-weight "$TRANSFER_BRIER_WEIGHT" \
      --blocked-cv --device cuda
    run_cmd "$PY" -m pipeline.models.train_seq_gnn \
      --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "$FEAT_V7_DIR/feature_manifest_v5.json" \
      --cache-dir "$CACHE_V7_DIR" --models-dir "$MODELS_V7_DIR" --results-path "$BENCH_V7_DIR/seq_gnn_results.json" \
      --epochs "$SEQ_GNN_EPOCHS" --hurdle-moln-head --modality-dropout-p "$MODALITY_DROPOUT_P" \
      --variogram-weight "$VARIOGRAM_WEIGHT" --transfer-brier-weight "$TRANSFER_BRIER_WEIGHT" \
      --blocked-cv --device cuda
    run_cmd "$PY" -m pipeline.models.train_iter9_scaled_gnn \
      --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "$FEAT_V7_DIR/feature_manifest_v5.json" \
      --cache-dir "$CACHE_V7_DIR" --models-dir "$MODELS_V7_DIR" --results-path "$BENCH_V7_DIR/iter9_results.json" \
      --full-epochs "$GNN_FULL_EPOCHS" --modality-dropout-p "$MODALITY_DROPOUT_P" \
      --variogram-weight "$VARIOGRAM_WEIGHT" --transfer-brier-weight "$TRANSFER_BRIER_WEIGHT" \
      --blocked-cv --device cuda
  else
    local pid_i7="" pid_seq="" pid_i9=""
    if [ ! -f "$BENCH_V7_DIR/iter7_results.json" ] || [ ! -f "$MODELS_V7_DIR/iter7/preds/test_delay_logits.npy" ]; then
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
        "$PY" -m pipeline.models.train_iter7_gnn_v2 \
          --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "$FEAT_V7_DIR/feature_manifest_v5.json" \
          --cache-dir "$CACHE_V7_DIR" --models-dir "$MODELS_V7_DIR" --results-path "$BENCH_V7_DIR/iter7_results.json" \
          --full-epochs "$GNN_FULL_EPOCHS" --modality-dropout-p "$MODALITY_DROPOUT_P" \
          --variogram-weight "$VARIOGRAM_WEIGHT" --transfer-brier-weight "$TRANSFER_BRIER_WEIGHT" \
          --blocked-cv --device cuda >"$LOG_DIR/iter7.log" 2>&1 &
      pid_i7=$!; ACTIVE_PIDS+=("$pid_i7")
    fi
    if [ ! -f "$BENCH_V7_DIR/seq_gnn_results.json" ] || [ ! -f "$MODELS_V7_DIR/seq_gnn/preds/test_delay_logits.npy" ]; then
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
        "$PY" -m pipeline.models.train_seq_gnn \
          --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "$FEAT_V7_DIR/feature_manifest_v5.json" \
          --cache-dir "$CACHE_V7_DIR" --models-dir "$MODELS_V7_DIR" --results-path "$BENCH_V7_DIR/seq_gnn_results.json" \
          --epochs "$SEQ_GNN_EPOCHS" --hurdle-moln-head --modality-dropout-p "$MODALITY_DROPOUT_P" \
          --variogram-weight "$VARIOGRAM_WEIGHT" --transfer-brier-weight "$TRANSFER_BRIER_WEIGHT" \
          --blocked-cv --device cuda >"$LOG_DIR/seq_gnn.log" 2>&1 &
      pid_seq=$!; ACTIVE_PIDS+=("$pid_seq")
    fi
    if [ ! -f "$BENCH_V7_DIR/iter9_results.json" ] || [ ! -f "$MODELS_V7_DIR/iter9/preds/test_delay_logits.npy" ]; then
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
        "$PY" -m pipeline.models.train_iter9_scaled_gnn \
          --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" --manifest-path "$FEAT_V7_DIR/feature_manifest_v5.json" \
          --cache-dir "$CACHE_V7_DIR" --models-dir "$MODELS_V7_DIR" --results-path "$BENCH_V7_DIR/iter9_results.json" \
          --full-epochs "$GNN_FULL_EPOCHS" --modality-dropout-p "$MODALITY_DROPOUT_P" \
          --variogram-weight "$VARIOGRAM_WEIGHT" --transfer-brier-weight "$TRANSFER_BRIER_WEIGHT" \
          --blocked-cv --device cuda >"$LOG_DIR/iter9.log" 2>&1 &
      pid_i9=$!; ACTIVE_PIDS+=("$pid_i9")
    fi
    local w2_rc=0
    [ -n "$pid_i7" ] && { wait_pid_checked "$pid_i7" "wave2_iter7" || w2_rc=$?; }
    [ -n "$pid_seq" ] && { wait_pid_checked "$pid_seq" "wave2_seq_gnn" || w2_rc=$?; }
    [ -n "$pid_i9" ] && { wait_pid_checked "$pid_i9" "wave2_iter9" || w2_rc=$?; }
    [ "$w2_rc" -ne 0 ] && { echo "[ERROR] Wave 2 failed (rc=$w2_rc)." >&2; return "$w2_rc"; }
  fi

  set_current_stage "wave3_ensemble_calib"
  budget_ok || { BUDGET_HOLD_HIT=1; echo "[v7][budget] Halting before Wave 3"; return 1; }
  run_cmd "$PY" -m pipeline.models.train_iter9_final_ensemble \
    --snap-dir "$SNAP_V7_DIR" --feat-dir "$FEAT_V7_DIR" \
    --gnn-cache-dir "$CACHE_V7_DIR" --models-dir "$MODELS_V7_DIR" \
    --results-path "$BENCH_V7_DIR/iter9_ens_results.json" --blocked-cv --device cuda
  run_cmd "$PY" -m pipeline.models.calibrate_v5_val \
    --snap-dir "$SNAP_V7_DIR" --models-dir "$MODELS_V7_DIR" \
    --out-report "$BENCH_V7_DIR/v7_val_calib_report.json" --device cuda --apply
  apply_v7_post_overrides
  run_cmd "$PY" -m pipeline.models.train_transfer_residual_head \
    --snap-dir "$SNAP_V7_DIR" --models-dir "$MODELS_V7_DIR" \
    --out-artifact "$MODELS_V7_DIR/iter9_ens/transfer_residual_head.pkl" \
    --out-report "$BENCH_V7_DIR/transfer_residual_head_report.json" --device cuda

  if [ -n "$R2_UPLOAD_URI" ]; then
    set_current_stage "r2_sync_stage2"
    sync_dir_to_r2 "$MODELS_V7_DIR" "models_v7"
    sync_dir_to_r2 "$BENCH_V7_DIR" "benchmarks_v7"
    sync_dir_to_r2 "$CACHE_V7_DIR" "gnn_cache_v7"
  fi

  COMPLETED_CLEANLY=1
  write_status_json "completed" "gpu_done" "stage2_complete"
  echo "[v7][gpu] Complete! Total spend=\$$(estimated_spend_usd)"
}

if [ "$MODE" = "plan" ] || [ "$MODE" = "dry-run" ]; then
  DRY_RUN=1
  CPU_CAP="${CPU_HARD_CAP_USD:-6.00}"
  GPU_CAP="${GPU_HARD_CAP_USD:-6.00}"
  echo "=== Lean v7 Turn-Key Cloud Plan (Hard Cap \$${TOTAL_BUDGET_HARD_CAP_USD}: CPU \$${CPU_CAP} + GPU \$${GPU_CAP} — NOT EXECUTED) ==="
  MODE="cpu-prep"; HOURLY_RATE_USD="${CPU_HOURLY_USD:-1.10}"; HARD_CAP_USD="$CPU_CAP"; STAGE_MAX_SECONDS="${CPU_STAGE_MAX_SECONDS:-19200}"; CPU_JOBS=32; DUCKDB_MEM="96GB"; LGB_JOBS=28
  run_cpu_prep
  echo ""
  MODE="gpu"; HOURLY_RATE_USD="${GPU_HOURLY_USD:-1.84}"; HARD_CAP_USD="$GPU_CAP"; STAGE_MAX_SECONDS="${GPU_STAGE_MAX_SECONDS:-11400}"; CPU_JOBS=24; DUCKDB_MEM="64GB"; LGB_JOBS=20
  run_gpu_train
  exit 0
fi

if [ "$MODE" = "smoke-test" ]; then
  echo "[v7-smoke] Running \$0 local end-to-end synthetic check (snapshots -> features -> LGB-only iter5/iter6 -> merge_lgb_only_priors)..."
  TMP_DIR="$(mktemp -d /tmp/v7_lean_smoke.XXXXXX)"
  trap 'rm -rf "$TMP_DIR"' EXIT
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
    "$PY" - "$TMP_DIR" <<'PY'
import json, subprocess, sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1])
root = Path.cwd()
sys.path.insert(0, str(root))
from pipeline.build_snapshots_v5 import build_snapshots_v5, generate_synthetic_bv_dataset
from pipeline.models.build_features_v5 import run_build_v5

raw_dir = out / "raw_bv"
snap_dir = out / "snapshots_v7"
feat_dir = out / "features_v7"
models_dir = out / "models_v7"
bench_dir = out / "benchmarks_v7"
bench_dir.mkdir(parents=True, exist_ok=True)

generate_synthetic_bv_dataset(raw_dir, all_12_months=True)
build_snapshots_v5(
    input_path=raw_dir, output_dir=snap_dir, eb_out_path=snap_dir / "poc_eb_causal_v7.json",
    max_train_rows=100_000, is_smoke=True, memory_limit="2GB", threads=2, check_disk=False,
)
run_build_v5(
    out_dir=feat_dir, snapshots_dir=snap_dir, eb_path=snap_dir / "poc_eb_causal_v7.json",
    memory_limit="2GB", threads=2, chunk_size=1000, check_disk=False,
)
man = str(feat_dir / "feature_manifest_v5.json")
env = __import__("os").environ.copy()
env["SKIP_DISK_CHECK"] = "1"
subprocess.run([
    sys.executable, "-m", "pipeline.models.train_iter5_specialists",
    "--snap-dir", str(snap_dir), "--feat-dir", str(feat_dir), "--manifest-path", man,
    "--models-dir", str(models_dir), "--results-path", str(bench_dir / "iter5_results.json"),
    "--n-jobs", "2", "--device", "cpu", "--blocked-cv", "--oof-folds", "2",
    "--lgb-max-bin", "127", "--model-families", "lgb", "--skip-ablation",
    "--modality-dropout-p", "0.25",
    "--fv-lgb-rounds", "4", "--rv-lgb-rounds", "4", "--cancel-lgb-rounds", "4",
], check=True, env=env)
subprocess.run([
    sys.executable, "-m", "pipeline.models.train_iter6_ordinal_crps",
    "--snap-dir", str(snap_dir), "--feat-dir", str(feat_dir), "--manifest-path", man,
    "--models-dir", str(models_dir), "--results-path", str(bench_dir / "iter6_results.json"),
    "--n-jobs", "2", "--device", "cpu", "--blocked-cv", "--oof-folds", "2",
    "--lgb-max-bin", "127", "--model-families", "lgb",
    "--modality-dropout-p", "0.25",
    "--fv-lgb-rounds", "4", "--rv-lgb-rounds", "4",
], check=True, env=env)
subprocess.run([
    sys.executable, "-m", "pipeline.models.merge_lgb_only_priors",
    "--snap-dir", str(snap_dir), "--feat-dir", str(feat_dir), "--manifest-path", man,
    "--models-dir", str(models_dir), "--bench-dir", str(bench_dir),
    "--modality-dropout-p", "0.25",
], check=True, env=env)

for comp in ("iter5", "iter6"):
    for fn in ("train_oof_delay_logits.npy", "val_delay_logits.npy", "test_delay_logits.npy", "test_cancel_logits.npy"):
        p = models_dir / comp / "preds" / fn
        assert p.exists(), f"Missing {p}"
        arr = np.load(p)
        assert np.all(np.isfinite(arr)), f"Non-finite in {p}"
assert (models_dir / "iter5" / "cancel_stacker_cal.pkl").exists()
assert (models_dir / "iter6" / "calibration_config.json").exists()
m5 = json.loads((models_dir / "iter5" / "model_meta.json").read_text())
assert m5["lgb_only"] is True and m5["fv_blend"]["weights"]["fv_cb"] == 0.0 and m5["fv_blend"]["weights"]["fv_xgb"] == 0.0
vm5 = m5["val_metrics"]
assert vm5["fv_val"]["models"] == ["fv_lgb"] and vm5["fv_val"]["weights_dict"] == {"fv_lgb": 1.0}
assert vm5["rv_val"]["models"] == ["rv_lgb"] and vm5["rv_val"]["weights_dict"] == {"rv_lgb": 1.0}
assert "fv_lgb" in vm5["fv_val"]["temps_dict"] and "rv_lgb" in vm5["rv_val"]["temps_dict"]

# Verify _Iter5Tier loads the LGB-only artifact and produces non-uniform delay PMFs
from pipeline.rt_inference_daemon import _Iter5Tier
import pyarrow.parquet as pq
t5 = _Iter5Tier(models_dir / "iter5", n_threads=2)
assert t5.try_load(), "_Iter5Tier.try_load() failed on LGB-only iter5 output!"
tbl_te = pq.read_table(feat_dir / "features_test.parquet", columns=t5.feature_cols)
n_chk = min(32, tbl_te.num_rows)
fdict = {c: tbl_te.column(c).slice(0, n_chk).to_numpy(zero_copy_only=False).astype(np.float32) for c in t5.feature_cols}
pmf20, p_can, _, _ = t5.predict(fdict, n_chk, np.full(n_chk, 0.01, dtype=np.float32))
assert pmf20.shape == (n_chk, 20) and np.all(np.isfinite(pmf20))
assert np.max(np.abs(pmf20 - 0.05)) > 1e-3, "PMF fell back to uniform 1/20!"
assert np.all(np.isfinite(p_can))
print("[v7-smoke] PASS: full LGB-only iter5 -> iter6 -> merge_lgb_only_priors + _Iter5Tier live load verified at $0!")
PY
  exit 0
fi

# Real cloud modes strictly gated behind explicit user approval + true VM_CREATED_EPOCH billing clock
if [ "${USER_APPROVED_V7_CLOUD_SPEND:-0}" != "1" ]; then
  echo "REFUSING TO RUN CLOUD STAGE '$MODE': USER_APPROVED_V7_CLOUD_SPEND!=1." >&2
  echo "Phase 3 requires Gate 2 pass AND explicit user approval before booting any VM." >&2
  exit 2
fi
if ! [[ "$VM_CREATED_EPOCH" =~ ^[0-9]+$ ]] || [ "$VM_CREATED_EPOCH" -le 0 ]; then
  echo "REFUSING TO RUN CLOUD STAGE '$MODE': VM_CREATED_EPOCH must be set to the VM cloud creation timestamp." >&2
  exit 2
fi

if [ "$DRY_RUN" != "1" ]; then
  mkdir -p "$LOG_DIR" "$SNAP_V7_DIR" "$FEAT_V7_DIR" "$MODELS_V7_DIR" "$CACHE_V7_DIR" "$BENCH_V7_DIR" "$RAW_2YR_DIR"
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
  *) echo "Usage: $0 {plan|--dry-run|--smoke-test|cpu-prep|gpu}" >&2; exit 2 ;;
esac
