#!/usr/bin/env bash
# Nebius Cloud Autonomous v5 5-Wave Smart GPU DAG Runner ($10.00 Soft / $12.00 Hard Cap)
# Coordinates CPU + Blackwell GPU overlap (Hurdle-MoLN + iter5/iter6 CPU-LGB/CUDA-XGB/CB ->
# GNN graph cache -> concurrent 3-GNN bf16 wave -> iter9_ens + Student-t copula + Benchmark B)
# with external VM_CREATED_EPOCH billing clock, GPU idle watchdog, atomic cloud_status.json,
# STAGE_FILE heartbeats, and AUTO_POWEROFF=1 guardrail.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

# ---------------------------------------------------------------------------
# Configuration & Guardrails
# ---------------------------------------------------------------------------
STAGE_MAX_SECONDS="${STAGE_MAX_SECONDS:-21600}"
HOURLY_RATE_USD="${HOURLY_RATE_USD:-1.80}"
NO_NEW_JOBS_USD="${NO_NEW_JOBS_USD:-8.50}"
SOFT_CAP_USD="${SOFT_CAP_USD:-10.00}"
HARD_CAP_USD="${HARD_CAP_USD:-12.00}"
GPU_IDLE_WARN_MIN="${GPU_IDLE_WARN_MIN:-10}"
GPU_IDLE_WARN_SECONDS="${GPU_IDLE_WARN_SECONDS:-$(( GPU_IDLE_WARN_MIN * 60 ))}"
WATCHDOG_INTERVAL_SEC="${WATCHDOG_INTERVAL_SEC:-30}"
VM_CREATED_EPOCH="${VM_CREATED_EPOCH:-}"
CPU_JOBS="${CPU_JOBS:-24}"
LGB_JOBS="${LGB_JOBS:-$(( CPU_JOBS > 6 ? CPU_JOBS - 4 : CPU_JOBS ))}"
DUCKDB_MEM="${DUCKDB_MEM:-48GB}"
CUDA_INDEX_URL="${CUDA_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/pipeline/.venv_cuda}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs/cloud_v5}"
RAW_TAR_2025="${RAW_TAR_2025:-}"
RAW_2025_MIN_BYTES="${RAW_2025_MIN_BYTES:-104857600}"
RAW_PARQUET_DIR="${RAW_PARQUET_DIR:-$ROOT_DIR/data/raw_2025}"
AUTO_POWEROFF="${AUTO_POWEROFF:-1}"
GNN_FULL_EPOCHS="${GNN_FULL_EPOCHS:-8}"
SEQ_GNN_EPOCHS="${SEQ_GNN_EPOCHS:-6}"

SNAP_V5_DIR="${SNAP_V5_DIR:-$ROOT_DIR/data/processed/snapshots_v5}"
FEAT_V5_DIR="${FEAT_V5_DIR:-$ROOT_DIR/data/processed/features_v5}"
MODELS_V5_DIR="${MODELS_V5_DIR:-$ROOT_DIR/data/processed/models_v5}"
CACHE_V5_DIR="${CACHE_V5_DIR:-$ROOT_DIR/data/processed/gnn_cache_v5}"
BENCH_V5_DIR="${BENCH_V5_DIR:-$ROOT_DIR/data/processed/benchmarks_v5}"

V4_FEAT_DIR="${V4_FEAT_DIR:-$ROOT_DIR/data/processed/features_v4}"
V4_SNAP_DIR="${V4_SNAP_DIR:-$ROOT_DIR/data/processed/snapshots_v2}"
V4_CACHE_DIR="${V4_CACHE_DIR:-$ROOT_DIR/data/processed/gnn_cache_v4}"
V4_BENCH_DIR="${V4_BENCH_DIR:-$ROOT_DIR/data/processed/benchmarks_v4}"

mkdir -p "$LOG_DIR" "$MODELS_V5_DIR" "$CACHE_V5_DIR" "$BENCH_V5_DIR"

if [[ "$VM_CREATED_EPOCH" =~ ^[0-9]+$ ]] && [ "$VM_CREATED_EPOCH" -gt 0 ]; then
  START_EPOCH="$VM_CREATED_EPOCH"
else
  START_EPOCH="$(date +%s)"
fi
STAGE_FILE="/tmp/rtr_v5_current_stage_$$"
CURRENT_STAGE="init"
printf '%s' "$CURRENT_STAGE" > "$STAGE_FILE"
ACTIVE_PIDS=()
COMPLETED_CLEANLY=0
BUDGET_HOLD_HIT=0

set_current_stage() {
  CURRENT_STAGE="$1"
  printf '%s' "$1" > "$STAGE_FILE"
}

get_current_stage() {
  if [ -r "$STAGE_FILE" ]; then
    cat "$STAGE_FILE"
  else
    printf '%s' "$CURRENT_STAGE"
  fi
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

# ---------------------------------------------------------------------------
# Status Heartbeat & Spend Watchdog
# ---------------------------------------------------------------------------
elapsed_seconds() {
  echo $(( $(date +%s) - START_EPOCH ))
}

estimated_spend_usd() {
  python3 - "$START_EPOCH" "$HOURLY_RATE_USD" <<'PY'
import sys, time
elapsed = max(0.0, time.time() - float(sys.argv[1]))
rate = float(sys.argv[2])
print(f"{(elapsed / 3600.0) * rate:.4f}")
PY
}

budget_allows_new_job() {
  python3 - "$START_EPOCH" "$HOURLY_RATE_USD" "$NO_NEW_JOBS_USD" "$STAGE_MAX_SECONDS" <<'PY'
import sys, time
elapsed = max(0.0, time.time() - float(sys.argv[1]))
rate = float(sys.argv[2])
no_new = float(sys.argv[3])
max_sec = float(sys.argv[4])
spend = (elapsed / 3600.0) * rate
sys.exit(0 if (spend < no_new and elapsed < max_sec * 0.92) else 1)
PY
}

write_status_json() {
  local state="$1"
  local stage="$2"
  local note="${3:-}"
  local gpu_util="${4:--1}"
  local gpu_idle_sec="${5:-0}"
  local gpu_idle_warn="${6:-false}"
  local spend
  spend="$(estimated_spend_usd)"
  local elapsed
  elapsed="$(elapsed_seconds)"
  local tmp_file
  tmp_file="$(mktemp /tmp/cloud_status.XXXXXX)"
  cat > "$tmp_file" <<EOF
{
  "pipeline": "v5_5wave_smart_dag",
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
  local root_tmp="$ROOT_DIR/.cloud_status.tmp.$$"
  cp "$tmp_file" "$root_tmp"
  mv -f "$root_tmp" "$ROOT_DIR/cloud_status.json"
  mv -f "$tmp_file" "/tmp/cloud_status.json"
}

cleanup_and_shutdown() {
  local rc=$?
  trap - EXIT INT TERM
  local reason="${1:-exit}"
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
    if [ "$rc" -ne 0 ]; then
      st="failed"
    fi
    write_status_json "$st" "$cur_stage" "${reason}_rc_${rc}"
  fi
  rm -f "$STAGE_FILE"
  if [ "$AUTO_POWEROFF" = "1" ]; then
    echo "[watchdog] Triggering safe shutdown ($reason, rc=$rc)..."
    sudo -n shutdown -h now || true
  fi
  exit "$rc"
}

watchdog_loop() {
  local gpu_low_since=""
  local warn_threshold_sec="$GPU_IDLE_WARN_SECONDS"
  while true; do
    sleep "$WATCHDOG_INTERVAL_SEC"
    local el
    el="$(elapsed_seconds)"
    local sp
    sp="$(estimated_spend_usd)"
    local cur_stage
    cur_stage="$(get_current_stage)"
    local now_ep
    now_ep="$(date +%s)"
    local gpu_util
    gpu_util="$(sample_gpu_util_pct)"
    local gpu_idle_sec=0
    local gpu_idle_warn="false"
    if [ "$gpu_util" -ge 0 ] 2>/dev/null; then
      if [ "$gpu_util" -lt 20 ]; then
        if [ -z "$gpu_low_since" ]; then
          gpu_low_since="$now_ep"
        fi
        gpu_idle_sec=$(( now_ep - gpu_low_since ))
        if [ "$warn_threshold_sec" -gt 0 ] && [ "$gpu_idle_sec" -ge "$warn_threshold_sec" ] && [ "$cur_stage" != "init" ] && [ "$cur_stage" != "bootstrap_venv" ] && [ "$cur_stage" != "prep_v5_data" ]; then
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

# ---------------------------------------------------------------------------
# Bootstrap Linux CUDA .venv & Helpers
# ---------------------------------------------------------------------------
bootstrap_cuda_venv() {
  set_current_stage "bootstrap_venv"
  write_status_json "running" "$CURRENT_STAGE" "bootstrapping Linux CUDA venv"
  if [ ! -d "$VENV_DIR" ]; then
    if command -v uv >/dev/null 2>&1; then
      uv venv "$VENV_DIR" --python 3.12 || uv venv "$VENV_DIR"
    else
      python3 -m venv "$VENV_DIR"
    fi
  fi
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  if ! python -c "import torch, lightgbm, xgboost, catboost, duckdb, polars, pyarrow, scipy, sklearn; assert torch.cuda.is_available() or '${FORCE_CPU:-0}' == '1'" >/dev/null 2>&1; then
    if command -v uv >/dev/null 2>&1; then
      uv pip install --python "$VENV_DIR/bin/python" --upgrade pip
      uv pip install --python "$VENV_DIR/bin/python" torch --index-url "$CUDA_INDEX_URL"
      uv pip install --python "$VENV_DIR/bin/python" \
        duckdb polars pyarrow pandas numpy scipy scikit-learn \
        lightgbm xgboost catboost requests tqdm pytest ruff
    else
      pip install --upgrade pip
      pip install torch --index-url "$CUDA_INDEX_URL"
      pip install duckdb polars pyarrow pandas numpy scipy scikit-learn \
        lightgbm xgboost catboost requests tqdm pytest ruff
    fi
  fi
  export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONUNBUFFERED=1
  export OMP_NUM_THREADS="$CPU_JOBS"
  export MKL_NUM_THREADS="$CPU_JOBS"
  python -c "import torch, lightgbm, xgboost, catboost, duckdb; print('[venv] torch=', torch.__version__, 'cuda=', torch.cuda.is_available())"
}

run_stage() {
  local stage_name="$1"
  shift
  if ! budget_allows_new_job; then
    echo "[budget] Skipping stage $stage_name (no-new-jobs threshold \$$NO_NEW_JOBS_USD or stage time limit reached)"
    BUDGET_HOLD_HIT=1
    write_status_json "budget_hold" "$stage_name" "skipped due to budget/time cap"
    return 1
  fi
  set_current_stage "$stage_name"
  write_status_json "running" "$stage_name" "started"
  echo "=== [STAGE: $stage_name] $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  "$@" 2>&1 | tee "$LOG_DIR/${stage_name}.log"
  write_status_json "running" "$stage_name" "completed"
}

require_budget_or_hold() {
  local stage_name="$1"
  if ! budget_allows_new_job; then
    echo "[budget] Halting before $stage_name (no-new-jobs threshold \$$NO_NEW_JOBS_USD or stage time limit reached)"
    BUDGET_HOLD_HIT=1
    write_status_json "budget_hold" "$stage_name" "skipped due to budget/time cap"
    return 1
  fi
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

verify_and_prepare_v5_data() {
  set_current_stage "prep_v5_data"
  write_status_json "running" "$CURRENT_STAGE" "checking prebuilt snapshots_v5 + features_v5 or raw 2025.tar"

  if [ -f "$FEAT_V5_DIR/feature_manifest_v5.json" ] && \
     [ -f "$FEAT_V5_DIR/features_train_v5.parquet" ] && \
     [ -f "$FEAT_V5_DIR/features_test.parquet" ] && \
     [ -f "$SNAP_V5_DIR/snapshots_test.parquet" ]; then
    echo "[v5_data] Reusing pre-built snapshots_v5 ($SNAP_V5_DIR) and features_v5 ($FEAT_V5_DIR)"
    if [ -f "$ROOT_DIR/pipeline/tests/test_features_v5_leakage.py" ]; then
      run_stage "verify_v5_leakage" pytest -q "$ROOT_DIR/pipeline/tests/test_features_v5_leakage.py"
    fi
    return 0
  fi

  if [ -n "$RAW_TAR_2025" ]; then
    echo "[v5_data] Verifying raw archive completeness: $RAW_TAR_2025"
    if [ ! -f "$RAW_TAR_2025" ]; then
      echo "[ERROR] RAW_TAR_2025 not found: $RAW_TAR_2025" >&2
      return 1
    fi
    local tar_bytes
    tar_bytes="$(stat -c%s "$RAW_TAR_2025" 2>/dev/null || stat -f%z "$RAW_TAR_2025")"
    if [ "$tar_bytes" -lt "$RAW_2025_MIN_BYTES" ]; then
      echo "[ERROR] RAW_TAR_2025 truncated ($tar_bytes bytes < $RAW_2025_MIN_BYTES bytes)" >&2
      return 1
    fi
    local n_entries
    n_entries="$(tar -tf "$RAW_TAR_2025" | wc -l | tr -d ' ')"
    if [ "$n_entries" -lt 10 ]; then
      echo "[ERROR] RAW_TAR_2025 appears incomplete ($n_entries entries)" >&2
      return 1
    fi
    mkdir -p "$RAW_PARQUET_DIR"
    tar -xf "$RAW_TAR_2025" -C "$RAW_PARQUET_DIR"
  fi

  if [ ! -f "$SNAP_V5_DIR/snapshots_test.parquet" ] || [ ! -f "$SNAP_V5_DIR/snapshots_train_v5.parquet" ]; then
    if [ ! -d "$RAW_PARQUET_DIR" ]; then
      echo "[ERROR] Missing RAW_PARQUET_DIR ($RAW_PARQUET_DIR) and RAW_TAR_2025 is unset/missing!" >&2
      return 1
    fi
    run_stage "build_snapshots_v5" \
      python -m pipeline.build_snapshots_v5 \
        --input-path "$RAW_PARQUET_DIR" \
        --output-dir "$SNAP_V5_DIR" \
        --threads "$CPU_JOBS" \
        --memory-limit "$DUCKDB_MEM"
  fi

  if [ ! -f "$FEAT_V5_DIR/feature_manifest_v5.json" ] || [ ! -f "$FEAT_V5_DIR/features_train_v5.parquet" ]; then
    run_stage "build_features_v5" \
      python -m pipeline.models.build_features_v5 \
        --snapshots-dir "$SNAP_V5_DIR" \
        --out-dir "$FEAT_V5_DIR" \
        --threads "$CPU_JOBS" \
        --memory-limit "$DUCKDB_MEM"
  fi

  if [ -f "$ROOT_DIR/pipeline/tests/test_features_v5_leakage.py" ]; then
    run_stage "verify_v5_leakage" pytest -q "$ROOT_DIR/pipeline/tests/test_features_v5_leakage.py"
  fi
}

# ---------------------------------------------------------------------------
# Main 5-Wave Cloud Pipeline
# ---------------------------------------------------------------------------
main() {
  trap 'cleanup_and_shutdown "signal_or_exit"' EXIT INT TERM
  write_status_json "starting" "init" "launching v5 watchdog"
  watchdog_loop &
  WATCHDOG_PID=$!
  ACTIVE_PIDS+=("$WATCHDOG_PID")

  bootstrap_cuda_venv

  run_stage "cuda_smoke_precheck" python - <<'PY'
import torch, xgboost as xgb, catboost as cb, lightgbm as lgb, duckdb, numpy as np
assert torch.cuda.is_available(), "CUDA not available!"
dev = torch.device("cuda")
print("[cuda_precheck] GPU:", torch.cuda.get_device_name(0), "bf16:", torch.cuda.is_bf16_supported(), flush=True)
x = torch.randn(512, 64, device=dev)
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    y = (x @ x.T).sum()
assert torch.isfinite(y), "bf16 matmul NaN/Inf"
X = np.random.randn(256, 16).astype(np.float32)
yt = np.random.randint(0, 2, size=256)
xm = xgb.XGBClassifier(n_estimators=4, tree_method="hist", device="cuda")
xm.fit(X, yt)
assert xm.predict_proba(X).shape == (256, 2)
cm = cb.CatBoostClassifier(iterations=4, task_type="GPU", verbose=0)
cm.fit(X, yt)
assert cm.predict_proba(X).shape == (256, 2)
lm = lgb.LGBMClassifier(n_estimators=4, n_jobs=8, verbose=-1)
lm.fit(X, yt)
assert lm.predict_proba(X).shape == (256, 2)
print("[cuda_precheck] ALL OK (PyTorch bf16 + XGB CUDA + CatBoost GPU + LightGBM + DuckDB)", duckdb.__version__, flush=True)
PY

  verify_and_prepare_v5_data

  # -------------------------------------------------------------------------
  # WAVE 1 (GPU + CPU Overlap):
  #   GPU: train_hurdle_moln (bf16) + iter5 GPU (CUDA XGB/CatBoost, <=8m/fam)
  #   CPU: iter5 CPU LightGBM (--lgb-max-bin 127, 2-fold OOF, <=8m/fam)
  #   Then: iter5 --model-families merge
  # -------------------------------------------------------------------------
  local need_moln=0
  local need_i5=0
  if [ ! -f "$BENCH_V5_DIR/hurdle_moln_results.json" ] || [ ! -f "$MODELS_V5_DIR/hurdle_moln/preds/test_delay_logits.npy" ]; then
    need_moln=1
  else
    echo "[resume][wave1] Reusing completed hurdle_moln_v5"
  fi
  if [ ! -f "$BENCH_V5_DIR/iter5_results.json" ] || [ ! -f "$MODELS_V5_DIR/iter5/preds/test_delay_logits.npy" ]; then
    need_i5=1
  else
    echo "[resume][wave1] Reusing completed iter5_v5"
  fi

  if [ "$need_moln" = "1" ] || [ "$need_i5" = "1" ]; then
    require_budget_or_hold "wave1_gpu_cpu_overlap"
    set_current_stage "wave1_gpu_cpu_overlap"
    write_status_json "running" "$CURRENT_STAGE" "hurdle_moln(bf16) + iter5_gpu(CUDA) || iter5_lgb(CPU)"

    local moln_pid="" i5_gpu_pid="" i5_lgb_pid=""
    if [ "$need_moln" = "1" ]; then
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        python -m pipeline.models.train_hurdle_moln \
          --snap-dir "$SNAP_V5_DIR" \
          --features-dir "$FEAT_V5_DIR" \
          --models-dir "$MODELS_V5_DIR" \
          --results-path "$BENCH_V5_DIR/hurdle_moln_results.json" \
          --device cuda \
          --blocked-cv \
          > "$LOG_DIR/wave1_hurdle_moln.log" 2>&1 &
      moln_pid=$!
      ACTIVE_PIDS+=("$moln_pid")
    fi

    if [ "$need_i5" = "1" ]; then
      if [ ! -f "$MODELS_V5_DIR/iter5/_parts/gpu/gpu_meta.json" ]; then
        OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
          python -m pipeline.models.train_iter5_specialists \
            --snap-dir "$SNAP_V5_DIR" \
            --features-dir "$FEAT_V5_DIR" \
            --models-dir "$MODELS_V5_DIR" \
            --results-path "$BENCH_V5_DIR/iter5_results.json" \
            --n-jobs 4 \
            --device cuda \
            --blocked-cv \
            --oof-folds 2 \
            --model-families gpu \
            --skip-ablation \
            --fv-xgb-max-min 8 \
            --fv-cb-max-min 8 \
            --rv-xgb-max-min 8 \
            --cancel-xgb-max-min 6 \
            --cancel-cb-max-min 6 \
            > "$LOG_DIR/wave1_iter5_gpu.log" 2>&1 &
        i5_gpu_pid=$!
        ACTIVE_PIDS+=("$i5_gpu_pid")
      else
        echo "[resume][wave1] Reusing prebuilt iter5 _parts/gpu"
      fi

      if [ ! -f "$MODELS_V5_DIR/iter5/_parts/lgb/lgb_meta.json" ]; then
        OMP_NUM_THREADS="$LGB_JOBS" MKL_NUM_THREADS="$LGB_JOBS" \
          python -m pipeline.models.train_iter5_specialists \
            --snap-dir "$SNAP_V5_DIR" \
            --features-dir "$FEAT_V5_DIR" \
            --models-dir "$MODELS_V5_DIR" \
            --results-path "$BENCH_V5_DIR/iter5_results.json" \
            --n-jobs "$LGB_JOBS" \
            --device cpu \
            --blocked-cv \
            --oof-folds 2 \
            --lgb-max-bin 127 \
            --model-families lgb \
            --skip-ablation \
            --fv-lgb-max-min 8 \
            --rv-lgb-max-min 8 \
            --cancel-lgb-max-min 6 \
            > "$LOG_DIR/wave1_iter5_lgb.log" 2>&1 &
        i5_lgb_pid=$!
        ACTIVE_PIDS+=("$i5_lgb_pid")
      else
        echo "[resume][wave1] Reusing prebuilt iter5 _parts/lgb"
      fi
    fi

    local wave1_rc=0
    if [ -n "$moln_pid" ]; then wait_pid_checked "$moln_pid" "wave1_hurdle_moln" || wave1_rc=$?; fi
    if [ -n "$i5_gpu_pid" ]; then wait_pid_checked "$i5_gpu_pid" "wave1_iter5_gpu" || wave1_rc=$?; fi
    if [ -n "$i5_lgb_pid" ]; then wait_pid_checked "$i5_lgb_pid" "wave1_iter5_lgb" || wave1_rc=$?; fi
    if [ "$wave1_rc" -ne 0 ]; then
      echo "[ERROR] Wave 1 failed (rc=$wave1_rc). Aborting before Wave 2!" >&2
      return "$wave1_rc"
    fi

    if [ "$need_i5" = "1" ]; then
      run_stage "wave1_iter5_merge" \
        python -m pipeline.models.train_iter5_specialists \
          --snap-dir "$SNAP_V5_DIR" \
          --features-dir "$FEAT_V5_DIR" \
          --models-dir "$MODELS_V5_DIR" \
          --results-path "$BENCH_V5_DIR/iter5_results.json" \
          --n-jobs "$CPU_JOBS" \
          --device cuda \
          --blocked-cv \
          --oof-folds 2 \
          --lgb-max-bin 127 \
          --model-families merge \
          --skip-ablation
    fi
  fi

  # -------------------------------------------------------------------------
  # WAVE 2 (GPU + CPU Overlap):
  #   GPU: iter6 CUDA XGBoost/CatBoost || CPU: iter6 LightGBM (--lgb-max-bin 127)
  #   Then: iter6 --model-families merge
  # -------------------------------------------------------------------------
  if [ -f "$BENCH_V5_DIR/iter6_results.json" ] && [ -f "$MODELS_V5_DIR/iter6/preds/test_delay_logits.npy" ]; then
    echo "[resume][wave2] Reusing completed iter6_v5"
  else
    require_budget_or_hold "wave2_iter6_overlap"
    set_current_stage "wave2_iter6_overlap"
    write_status_json "running" "$CURRENT_STAGE" "iter6 GPU(CUDA XGB/CB) || iter6 CPU(LGB max_bin=127)"

    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
      python -m pipeline.models.train_iter6_ordinal_crps \
        --snap-dir "$SNAP_V5_DIR" \
        --features-dir "$FEAT_V5_DIR" \
        --models-dir "$MODELS_V5_DIR" \
        --results-path "$BENCH_V5_DIR/iter6_results.json" \
        --n-jobs 4 \
        --device cuda \
        --blocked-cv \
        --oof-folds 2 \
        --model-families gpu \
        > "$LOG_DIR/wave2_iter6_gpu.log" 2>&1 &
    local i6_gpu_pid=$!
    ACTIVE_PIDS+=("$i6_gpu_pid")

    local i6_lgb_pid=""
    if [ ! -f "$MODELS_V5_DIR/iter6/_parts/lgb/lgb_meta.json" ]; then
      OMP_NUM_THREADS="$LGB_JOBS" MKL_NUM_THREADS="$LGB_JOBS" \
        python -m pipeline.models.train_iter6_ordinal_crps \
          --snap-dir "$SNAP_V5_DIR" \
          --features-dir "$FEAT_V5_DIR" \
          --models-dir "$MODELS_V5_DIR" \
          --results-path "$BENCH_V5_DIR/iter6_results.json" \
          --n-jobs "$LGB_JOBS" \
          --device cpu \
          --blocked-cv \
          --oof-folds 2 \
          --lgb-max-bin 127 \
          --model-families lgb \
          > "$LOG_DIR/wave2_iter6_lgb.log" 2>&1 &
      i6_lgb_pid=$!
      ACTIVE_PIDS+=("$i6_lgb_pid")
    else
      echo "[resume][wave2] Reusing prebuilt iter6 _parts/lgb"
    fi

    wait_pid_checked "$i6_gpu_pid" "wave2_iter6_gpu"
    if [ -n "$i6_lgb_pid" ]; then wait_pid_checked "$i6_lgb_pid" "wave2_iter6_lgb"; fi

    run_stage "wave2_iter6_merge" \
      python -m pipeline.models.train_iter6_ordinal_crps \
        --snap-dir "$SNAP_V5_DIR" \
        --features-dir "$FEAT_V5_DIR" \
        --models-dir "$MODELS_V5_DIR" \
        --results-path "$BENCH_V5_DIR/iter6_results.json" \
        --n-jobs "$CPU_JOBS" \
        --device cuda \
        --blocked-cv \
        --oof-folds 2 \
        --lgb-max-bin 127 \
        --model-families merge
  fi

  # -------------------------------------------------------------------------
  # WAVE 3: Build GNN Graph Cache v5
  # -------------------------------------------------------------------------
  if [ -f "$CACHE_V5_DIR/cache_manifest.json" ] && [ -f "$CACHE_V5_DIR/scaler_stats.pt" ]; then
    echo "[resume][wave3] Reusing completed $CACHE_V5_DIR"
  else
    run_stage "wave3_build_gnn_graphs_v5" \
      python -m pipeline.models.build_gnn_graphs_v2 \
        --snap-dir "$SNAP_V5_DIR" \
        --features-dir "$FEAT_V5_DIR" \
        --models-dir "$MODELS_V5_DIR" \
        --gnn-cache-dir "$CACHE_V5_DIR" \
        --threads "$CPU_JOBS" \
        --memory-limit "$DUCKDB_MEM" \
        --device cuda \
        --blocked-cv
  fi

  # -------------------------------------------------------------------------
  # WAVE 4: Concurrent 3-Model GPU Wave on 96 GB VRAM bf16
  #   train_iter7_gnn_v2 + train_iter9_scaled_gnn + train_seq_gnn concurrently
  #   Fails loudly if any exits non-zero.
  # -------------------------------------------------------------------------
  local need_i7=0 need_i9=0 need_seq=0
  if [ ! -f "$BENCH_V5_DIR/iter7_results.json" ] || [ ! -f "$MODELS_V5_DIR/iter7/preds/test_delay_logits.npy" ]; then
    need_i7=1
  else
    echo "[resume][wave4] Reusing completed iter7_v5"
  fi
  if [ ! -f "$BENCH_V5_DIR/iter9_results.json" ] || [ ! -f "$MODELS_V5_DIR/iter9/preds/test_delay_logits.npy" ]; then
    need_i9=1
  else
    echo "[resume][wave4] Reusing completed iter9_v5"
  fi
  if [ ! -f "$BENCH_V5_DIR/seq_gnn_results.json" ] || [ ! -f "$MODELS_V5_DIR/seq_gnn/preds/test_delay_logits.npy" ]; then
    need_seq=1
  else
    echo "[resume][wave4] Reusing completed seq_gnn_v5"
  fi

  if [ "$need_i7" = "1" ] || [ "$need_i9" = "1" ] || [ "$need_seq" = "1" ]; then
    require_budget_or_hold "wave4_3gnn_concurrent_bf16"
    set_current_stage "wave4_3gnn_concurrent_bf16"
    write_status_json "running" "$CURRENT_STAGE" "iter7 + iter9 + seq_gnn concurrent on bf16 GPU"

    local i7_pid="" i9_pid="" seq_pid=""
    if [ "$need_i7" = "1" ]; then
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
        python -m pipeline.models.train_iter7_gnn_v2 \
          --snap-dir "$SNAP_V5_DIR" \
          --features-dir "$FEAT_V5_DIR" \
          --models-dir "$MODELS_V5_DIR" \
          --gnn-cache-dir "$CACHE_V5_DIR" \
          --results-path "$BENCH_V5_DIR/iter7_results.json" \
          --full-epochs "$GNN_FULL_EPOCHS" \
          --device cuda \
          --blocked-cv \
          > "$LOG_DIR/wave4_iter7_gnn_v2.log" 2>&1 &
      i7_pid=$!
      ACTIVE_PIDS+=("$i7_pid")
    fi

    if [ "$need_i9" = "1" ]; then
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
        python -m pipeline.models.train_iter9_scaled_gnn \
          --snap-dir "$SNAP_V5_DIR" \
          --features-dir "$FEAT_V5_DIR" \
          --models-dir "$MODELS_V5_DIR" \
          --gnn-cache-dir "$CACHE_V5_DIR" \
          --results-path "$BENCH_V5_DIR/iter9_results.json" \
          --full-epochs "$GNN_FULL_EPOCHS" \
          --device cuda \
          --blocked-cv \
          > "$LOG_DIR/wave4_iter9_scaled_gnn.log" 2>&1 &
      i9_pid=$!
      ACTIVE_PIDS+=("$i9_pid")
    fi

    if [ "$need_seq" = "1" ]; then
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
        python -m pipeline.models.train_seq_gnn \
          --snap-dir "$SNAP_V5_DIR" \
          --features-dir "$FEAT_V5_DIR" \
          --models-dir "$MODELS_V5_DIR" \
          --gnn-cache-dir "$CACHE_V5_DIR" \
          --results-path "$BENCH_V5_DIR/seq_gnn_results.json" \
          --epochs "$SEQ_GNN_EPOCHS" \
          --device cuda \
          --blocked-cv \
          --hurdle-moln-head \
          > "$LOG_DIR/wave4_seq_gnn.log" 2>&1 &
      seq_pid=$!
      ACTIVE_PIDS+=("$seq_pid")
    fi

    local wave4_rc=0
    if [ -n "$i7_pid" ]; then wait_pid_checked "$i7_pid" "wave4_iter7_gnn_v2" || wave4_rc=$?; fi
    if [ -n "$i9_pid" ]; then wait_pid_checked "$i9_pid" "wave4_iter9_scaled_gnn" || wave4_rc=$?; fi
    if [ -n "$seq_pid" ]; then wait_pid_checked "$seq_pid" "wave4_seq_gnn" || wave4_rc=$?; fi
    if [ "$wave4_rc" -ne 0 ]; then
      echo "[ERROR] Wave 4 failed (rc=$wave4_rc). Aborting before Wave 5!" >&2
      return "$wave4_rc"
    fi
  fi

  # -------------------------------------------------------------------------
  # WAVE 5: Iter9 Final Ensemble -> Student-t Copula -> Benchmark B vs Frozen v4
  # -------------------------------------------------------------------------
  if [ -f "$BENCH_V5_DIR/iter9_ens_results.json" ] && [ -f "$MODELS_V5_DIR/iter9_ens/preds/test_delay_logits.npy" ]; then
    echo "[resume][wave5] Reusing completed iter9_ens_v5"
  else
    run_stage "wave5_iter9_final_ensemble" \
      python -m pipeline.models.train_iter9_final_ensemble \
        --snap-dir "$SNAP_V5_DIR" \
        --features-dir "$FEAT_V5_DIR" \
        --models-dir "$MODELS_V5_DIR" \
        --gnn-cache-dir "$CACHE_V5_DIR" \
        --results-path "$BENCH_V5_DIR/iter9_ens_results.json" \
        --device cuda \
        --blocked-cv
  fi

  if [ -f "$MODELS_V5_DIR/iter9_ens/student_t_copula_params.json" ]; then
    echo "[resume][wave5] Reusing completed student_t_copula"
  else
    run_stage "wave5_tune_student_t_copula" \
      python -m pipeline.models.tune_student_t_copula \
        --snap-dir "$SNAP_V5_DIR" \
        --features-dir "$FEAT_V5_DIR" \
        --models-dir "$MODELS_V5_DIR" \
        --gnn-cache-dir "$CACHE_V5_DIR" \
        --source-model iter9_ens \
        --device cuda \
        --blocked-cv
  fi

  if [ -d "$V4_FEAT_DIR" ] && [ -d "$V4_SNAP_DIR" ]; then
    run_stage "wave5_benchmark_b_vs_v4" \
      python -m pipeline.models.eval_v5_on_frozen_v4 \
        --v5-models-dir "$MODELS_V5_DIR" \
        --v5-manifest-path "$FEAT_V5_DIR/feature_manifest_v5.json" \
        --v4-feat-dir "$V4_FEAT_DIR" \
        --v4-snap-dir "$V4_SNAP_DIR" \
        --v4-results-json "$V4_BENCH_DIR/iter9_ens_results.json" \
        --v4-gnn-cache-dir "$V4_CACHE_DIR" \
        --out-path "$BENCH_V5_DIR/benchmark_b_vs_v4.json" \
        --device cuda
  else
    echo "[wave5][WARN] Skipping Benchmark B (missing $V4_FEAT_DIR or $V4_SNAP_DIR)"
  fi

  set_current_stage "complete"
  write_status_json "completed" "complete" "v5 5-wave pipeline finished cleanly"
  COMPLETED_CLEANLY=1
  echo "[complete] v5 5-wave pipeline finished in $(elapsed_seconds)s (est spend=\$$(estimated_spend_usd))"
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  if [ "${1:-}" = "--tmux" ]; then
    shift
    script_abs="$ROOT_DIR/pipeline/cloud/nebius_run_v5.sh"
    tmux_cmd=""
    for var in STAGE_MAX_SECONDS HOURLY_RATE_USD NO_NEW_JOBS_USD SOFT_CAP_USD HARD_CAP_USD GPU_IDLE_WARN_MIN WATCHDOG_INTERVAL_SEC VM_CREATED_EPOCH CPU_JOBS LGB_JOBS DUCKDB_MEM CUDA_INDEX_URL VENV_DIR LOG_DIR RAW_TAR_2025 RAW_2025_MIN_BYTES RAW_PARQUET_DIR AUTO_POWEROFF GNN_FULL_EPOCHS SEQ_GNN_EPOCHS SNAP_V5_DIR FEAT_V5_DIR MODELS_V5_DIR CACHE_V5_DIR BENCH_V5_DIR V4_FEAT_DIR V4_SNAP_DIR V4_CACHE_DIR V4_BENCH_DIR; do
      tmux_cmd+="${var}=$(printf '%q' "${!var}") "
    done
    tmux_cmd+="bash $(printf '%q' "$script_abs")"
    for arg in "$@"; do
      tmux_cmd+=" $(printf '%q' "$arg")"
    done
    exec tmux new-session -d -s rtr_cloud_v5 "$tmux_cmd"
  fi
  main "$@"
fi
