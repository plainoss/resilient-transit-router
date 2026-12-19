#!/usr/bin/env bash
# Nebius Cloud Autonomous Training Queue (Batch A -> Batch B -> Batch C)
# Pre-coordinated CPU (24-vCPU DuckDB/GBDT/eval) + GPU (Blackwell bf16/CUDA) pipeline
# with STAGE_MAX_SECONDS watchdog, $13.50 no-new-jobs / $15.00 soft-cap spend guardrails,
# and atomic JSON heartbeats at /tmp/cloud_status.json and ./cloud_status.json.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

# ---------------------------------------------------------------------------
# Configuration & Guardrails
# ---------------------------------------------------------------------------
STAGE_MAX_SECONDS="${STAGE_MAX_SECONDS:-36000}"
HOURLY_RATE_USD="${HOURLY_RATE_USD:-1.80}"
BATCH_C_MAX_START_USD="${BATCH_C_MAX_START_USD:-10.00}"
NO_NEW_JOBS_USD="${NO_NEW_JOBS_USD:-13.50}"
SOFT_CAP_USD="${SOFT_CAP_USD:-15.00}"
HARD_CAP_USD="${HARD_CAP_USD:-20.00}"
GPU_IDLE_WARN_MIN="${GPU_IDLE_WARN_MIN:-10}"
GPU_IDLE_WARN_SECONDS="${GPU_IDLE_WARN_SECONDS:-$(( GPU_IDLE_WARN_MIN * 60 ))}"
WATCHDOG_INTERVAL_SEC="${WATCHDOG_INTERVAL_SEC:-30}"
VM_CREATED_EPOCH="${VM_CREATED_EPOCH:-}"
CPU_JOBS="${CPU_JOBS:-24}"
DUCKDB_MEM="${DUCKDB_MEM:-48GB}"
CUDA_INDEX_URL="${CUDA_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/pipeline/.venv_cuda}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs/cloud}"
MOBILITHEK_DIR="${MOBILITHEK_DIR:-}"
ENABLE_BATCH_C="${ENABLE_BATCH_C:-0}"
AUTO_POWEROFF="${AUTO_POWEROFF:-0}"

FEAT_V4_DIR="$ROOT_DIR/data/processed/features_v4"
MODELS_V4_DIR="$ROOT_DIR/data/processed/models_v4"
CACHE_V4_DIR="$ROOT_DIR/data/processed/gnn_cache_v4"
BENCH_V4_DIR="$ROOT_DIR/data/processed/benchmarks_v4"

mkdir -p "$LOG_DIR" "$MODELS_V4_DIR" "$BENCH_V4_DIR"

if [[ "$VM_CREATED_EPOCH" =~ ^[0-9]+$ ]] && [ "$VM_CREATED_EPOCH" -gt 0 ]; then
  START_EPOCH="$VM_CREATED_EPOCH"
else
  START_EPOCH="$(date +%s)"
fi
STAGE_FILE="/tmp/rtr_current_stage_$$"
CURRENT_STAGE="init"
printf '%s' "$CURRENT_STAGE" > "$STAGE_FILE"
ACTIVE_PIDS=()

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
  local reason="${1:-exit}"
  pkill -TERM -P $$ 2>/dev/null || true
  for pid in "${ACTIVE_PIDS[@]:-}"; do
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  local cur_stage
  cur_stage="$(get_current_stage)"
  write_status_json "stopped" "$cur_stage" "$reason"
  rm -f "$STAGE_FILE"
  if [ "$AUTO_POWEROFF" = "1" ]; then
    echo "[watchdog] Triggering safe shutdown ($reason)..."
    sudo -n shutdown -h now || true
  fi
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
        if [ "$warn_threshold_sec" -gt 0 ] && [ "$gpu_idle_sec" -ge "$warn_threshold_sec" ] && [ "$cur_stage" != "init" ] && [ "$cur_stage" != "bootstrap_venv" ]; then
          gpu_idle_warn="true"
          echo "[watchdog][WARN] Sustained low GPU utilization (${gpu_util}% < 20%) for ${gpu_idle_sec}s during stage=${cur_stage}" >&2
        fi
      else
        gpu_low_since=""
      fi
    fi
    write_status_json "running" "$cur_stage" "heartbeat" "$gpu_util" "$gpu_idle_sec" "$gpu_idle_warn"

    local over_cap
    over_cap="$(python3 - "$el" "$STAGE_MAX_SECONDS" "$sp" "$SOFT_CAP_USD" <<'PY'
import sys
el, max_s, sp, cap = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
print("1" if (el >= max_s or sp >= cap) else "0")
PY
)"
    if [ "$over_cap" = "1" ]; then
      echo "[watchdog] LIMIT HIT: elapsed=${el}s/${STAGE_MAX_SECONDS}s spend=\$${sp}/\$${SOFT_CAP_USD}" >&2
      kill -TERM $$ 2>/dev/null || true
      break
    fi
  done
}

# ---------------------------------------------------------------------------
# Bootstrap Linux CUDA .venv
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
    write_status_json "budget_hold" "$stage_name" "skipped due to budget/time cap"
    return 1
  fi
  set_current_stage "$stage_name"
  write_status_json "running" "$stage_name" "started"
  echo "=== [STAGE: $stage_name] $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  "$@" 2>&1 | tee "$LOG_DIR/${stage_name}.log"
  write_status_json "running" "$stage_name" "completed"
}

# ---------------------------------------------------------------------------
# Main Cloud Queue (Batch A -> Batch B -> Batch C)
# ---------------------------------------------------------------------------
main() {
  trap 'cleanup_and_shutdown "signal_or_exit"' EXIT INT TERM
  write_status_json "starting" "init" "launching watchdog"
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

  # ---- BATCH A: Features v4 -> Iter5/Iter6 (GPU XGB/CB) -> GNN Cache v4 -> Iter7/Iter9 (bf16) -> Iter9 Ens ----
  local mob_flag=()
  if [ -n "$MOBILITHEK_DIR" ] && [ -d "$MOBILITHEK_DIR" ]; then
    mob_flag=(--mobilithek-dir "$MOBILITHEK_DIR")
  fi

  if [ -f "$FEAT_V4_DIR/feature_manifest_v4.json" ] && [ -f "$FEAT_V4_DIR/features_train_v4.parquet" ] && [ -f "$FEAT_V4_DIR/features_sample_routes_test.parquet" ]; then
    echo "[resume] Reusing completed $FEAT_V4_DIR (feature_manifest_v4.json present)"
  else
    run_stage "batchA_build_features_v4" \
      python -m pipeline.models.build_features_v4 \
        --out-dir "$FEAT_V4_DIR" \
        --threads "$CPU_JOBS" \
        --memory-limit "$DUCKDB_MEM" \
        "${mob_flag[@]}"

    run_stage "batchA_verify_v4_leakage" \
      pytest -q pipeline/test_features_v4_leakage.py
  fi

  run_stage "batchA_verify_v4_5month_sanity" \
    python - "$FEAT_V4_DIR" <<'PY'
import sys, duckdb
feat_dir = sys.argv[1]
con = duckdb.connect()
for split in ("val", "test"):
    p = f"{feat_dir}/features_{split}.parquet"
    r = con.execute(f"""
        SELECT
            AVG(CAST(umlauf_matched AS DOUBLE)),
            AVG(CASE WHEN hub_late_60m IS NOT NULL THEN 1.0 ELSE 0.0 END),
            AVG(CASE WHEN d_obs_origin IS NOT NULL THEN 1.0 ELSE 0.0 END),
            AVG(CAST(dist_km AS DOUBLE)),
            STDDEV_POP(CAST(roll_delay_anom_24h AS DOUBLE)),
            AVG(CAST(rem_dwell_slack_ahead_min AS DOUBLE))
        FROM read_parquet('{p}')
    """).fetchone()
    uml, hub60, dobs, dist, anom_sd, rds = [float(x or 0.0) for x in r]
    print(
        f"[5month_sanity][{split}] umlauf={uml:.4f} hub60_cov={hub60:.4f} "
        f"dobs_orig_cov={dobs:.4f} dist_km={dist:.2f} anom_sd={anom_sd:.4f} rds={rds:.4f}",
        flush=True,
    )
    assert uml > 0.65, f"{split}: umlauf_matched={uml:.4f} <= 0.65"
    assert hub60 > 0.85, f"{split}: hub_late_60m cov={hub60:.4f} <= 0.85"
    assert dobs > 0.15, f"{split}: d_obs_origin cov={dobs:.4f} <= 0.15"
    assert dist > 30.0, f"{split}: dist_km={dist:.2f} <= 30.0"
    assert anom_sd > 0.05, f"{split}: roll_delay_anom_24h std={anom_sd:.4f} <= 0.05"
    assert rds > 0.0, f"{split}: rem_dwell_slack_ahead_min={rds:.4f} <= 0.0"
print("[5month_sanity] ALL 5-MONTH SANITY ASSERTIONS PASSED.", flush=True)
PY

  local moln_pid=""
  if [ ! -f "$BENCH_V4_DIR/hurdle_moln_results.json" ] && budget_allows_new_job; then
    echo "=== [OVERLAP: batchB_hurdle_moln (GPU) alongside batchA_iter5_v4] $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    python -m pipeline.models.train_hurdle_moln \
      --features-dir "$FEAT_V4_DIR" \
      --models-dir "$MODELS_V4_DIR" \
      --results-path "$BENCH_V4_DIR/hurdle_moln_results.json" \
      --device cuda \
      --blocked-cv \
      > "$LOG_DIR/batchB_hurdle_moln.log" 2>&1 &
    moln_pid=$!
    ACTIVE_PIDS+=("$moln_pid")
  fi

  if [ -f "$BENCH_V4_DIR/iter5_results.json" ] && [ -f "$MODELS_V4_DIR/iter5/preds/test_delay_logits.npy" ]; then
    echo "[resume] Reusing completed batchA_iter5_v4"
  else
    run_stage "batchA_iter5_v4" \
      python -m pipeline.models.train_iter5_specialists \
        --features-dir "$FEAT_V4_DIR" \
        --models-dir "$MODELS_V4_DIR" \
        --results-path "$BENCH_V4_DIR/iter5_results.json" \
        --n-jobs "$CPU_JOBS" \
        --device cuda \
        --blocked-cv \
        --skip-ablation \
        --fv-lgb-max-min 10 \
        --fv-xgb-max-min 6 \
        --rv-lgb-max-min 10 \
        --rv-xgb-max-min 6
  fi

  if [ -n "$moln_pid" ]; then
    wait "$moln_pid" || true
  fi

  if [ -f "$BENCH_V4_DIR/iter6_results.json" ] && [ -f "$MODELS_V4_DIR/iter6/preds/test_delay_logits.npy" ]; then
    echo "[resume] Reusing completed batchA_iter6_v4"
  else
    run_stage "batchA_iter6_v4" \
      python -m pipeline.models.train_iter6_ordinal_crps \
        --features-dir "$FEAT_V4_DIR" \
        --models-dir "$MODELS_V4_DIR" \
        --results-path "$BENCH_V4_DIR/iter6_results.json" \
        --n-jobs "$CPU_JOBS" \
        --device cuda \
        --blocked-cv
  fi

  if [ -f "$CACHE_V4_DIR/cache_manifest.json" ] && [ -f "$CACHE_V4_DIR/scaler_stats.pt" ]; then
    echo "[resume] Reusing completed batchA_build_gnn_cache_v4"
  else
    run_stage "batchA_build_gnn_cache_v4" \
      python -m pipeline.models.build_gnn_graphs_v2 \
        --features-dir "$FEAT_V4_DIR" \
        --models-dir "$MODELS_V4_DIR" \
        --gnn-cache-dir "$CACHE_V4_DIR" \
        --threads "$CPU_JOBS" \
        --memory-limit "$DUCKDB_MEM" \
        --device cuda \
        --blocked-cv
  fi

  if [ -f "$BENCH_V4_DIR/iter7_results.json" ] && [ -f "$MODELS_V4_DIR/iter7/preds/test_delay_logits.npy" ]; then
    echo "[resume] Reusing completed batchA_iter7_v4"
  else
    run_stage "batchA_iter7_v4" \
      python -m pipeline.models.train_iter7_gnn_v2 \
        --features-dir "$FEAT_V4_DIR" \
        --models-dir "$MODELS_V4_DIR" \
        --gnn-cache-dir "$CACHE_V4_DIR" \
        --results-path "$BENCH_V4_DIR/iter7_results.json" \
        --device cuda \
        --blocked-cv
  fi

  if [ -f "$BENCH_V4_DIR/iter9_results.json" ] && [ -f "$MODELS_V4_DIR/iter9/preds/test_delay_logits.npy" ]; then
    echo "[resume] Reusing completed batchA_iter9_v4"
  else
    run_stage "batchA_iter9_v4" \
      python -m pipeline.models.train_iter9_scaled_gnn \
        --features-dir "$FEAT_V4_DIR" \
        --models-dir "$MODELS_V4_DIR" \
        --gnn-cache-dir "$CACHE_V4_DIR" \
        --results-path "$BENCH_V4_DIR/iter9_results.json" \
        --device cuda \
        --blocked-cv
  fi

  run_stage "batchA_iter9_ens_v4" \
    python -m pipeline.models.train_iter9_final_ensemble \
      --features-dir "$FEAT_V4_DIR" \
      --models-dir "$MODELS_V4_DIR" \
      --gnn-cache-dir "$CACHE_V4_DIR" \
      --results-path "$BENCH_V4_DIR/iter9_ens_results.json" \
      --device cuda \
      --blocked-cv

  # ---- BATCH B: Overlapping GPU (Hurdle-MoLN -> Seq-GNN) + CPU/GPU (Student-t Copula -> Restack) ----
  if budget_allows_new_job; then
    set_current_stage "batchB_parallel"
    write_status_json "running" "$CURRENT_STAGE" "overlapping GPU Hurdle-MoLN/Seq-GNN + Student-t Copula"

    # Background CPU/light-GPU Student-t copula tuning on Batch A Iter9 Ens while Hurdle-MoLN trains on GPU
    (
      python -m pipeline.models.tune_student_t_copula \
        --features-dir "$FEAT_V4_DIR" \
        --models-dir "$MODELS_V4_DIR" \
        --source-model iter9_ens \
        --device cpu \
        --blocked-cv \
        > "$LOG_DIR/batchB_student_t_copula.log" 2>&1
    ) &
    local copula_pid=$!
    ACTIVE_PIDS+=("$copula_pid")

    if [ -f "$BENCH_V4_DIR/hurdle_moln_results.json" ] && [ -f "$MODELS_V4_DIR/hurdle_moln/preds/test_delay_logits.npy" ]; then
      echo "[resume] Reusing completed batchB_hurdle_moln"
    else
      run_stage "batchB_hurdle_moln" \
        python -m pipeline.models.train_hurdle_moln \
          --features-dir "$FEAT_V4_DIR" \
          --models-dir "$MODELS_V4_DIR" \
          --results-path "$BENCH_V4_DIR/hurdle_moln_results.json" \
          --device cuda \
          --blocked-cv || true
    fi

    wait "$copula_pid" || true

    if budget_allows_new_job; then
      run_stage "batchB_seq_gnn" \
        python -m pipeline.models.train_seq_gnn \
          --features-dir "$FEAT_V4_DIR" \
          --models-dir "$MODELS_V4_DIR" \
          --gnn-cache-dir "$CACHE_V4_DIR" \
          --results-path "$BENCH_V4_DIR/seq_gnn_results.json" \
          --device cuda \
          --blocked-cv \
          --hurdle-moln-head || true
    fi

    if budget_allows_new_job; then
      run_stage "batchB_iter9_ens_restack" \
        python -m pipeline.models.train_iter9_final_ensemble \
          --features-dir "$FEAT_V4_DIR" \
          --models-dir "$MODELS_V4_DIR" \
          --gnn-cache-dir "$CACHE_V4_DIR" \
          --results-path "$BENCH_V4_DIR/iter9_ens_batchB_results.json" \
          --device cuda \
          --blocked-cv || true

      if budget_allows_new_job; then
        run_stage "batchB_student_t_copula_final" \
          python -m pipeline.models.tune_student_t_copula \
            --features-dir "$FEAT_V4_DIR" \
            --models-dir "$MODELS_V4_DIR" \
            --gnn-cache-dir "$CACHE_V4_DIR" \
            --source-model iter9_ens \
            --device cuda \
            --blocked-cv || true
      fi
    fi
  fi

  # ---- BATCH C: Moonshot Multi-Season Archive + v5 Retrain (only if spend <= $10.00) ----
  local batch_c_ok
  batch_c_ok="$(python3 - "$(estimated_spend_usd)" "$BATCH_C_MAX_START_USD" <<'PY'
import sys
print("1" if float(sys.argv[1]) <= float(sys.argv[2]) else "0")
PY
)"
  if [ "$ENABLE_BATCH_C" = "1" ] && [ "$batch_c_ok" = "1" ] && budget_allows_new_job; then
    run_stage "batchC_fetch_multiseason" \
      python -m pipeline.cloud.fetch_multiseason_cloud \
        "${mob_flag[@]}" || true

    FEAT_V5_DIR="$ROOT_DIR/data/processed/features_v5"
    MODELS_V5_DIR="$ROOT_DIR/data/processed/models_v5"
    CACHE_V5_DIR="$ROOT_DIR/data/processed/gnn_cache_v5"
    BENCH_V5_DIR="$ROOT_DIR/data/processed/benchmarks_v5"
    mkdir -p "$MODELS_V5_DIR" "$BENCH_V5_DIR"

    if budget_allows_new_job; then
      run_stage "batchC_build_features_v5" \
        python -m pipeline.models.build_features_v4 \
          --out-dir "$FEAT_V5_DIR" \
          --threads "$CPU_JOBS" \
          --memory-limit "$DUCKDB_MEM" \
          --auto-discover-months \
          --dwd-path "$ROOT_DIR/data/processed/dwd_weather.parquet" \
          "${mob_flag[@]}" || true
    fi
    if budget_allows_new_job && [ -f "$FEAT_V5_DIR/features_test.parquet" ]; then
      run_stage "batchC_iter5_v5" \
        python -m pipeline.models.train_iter5_specialists \
          --features-dir "$FEAT_V5_DIR" --models-dir "$MODELS_V5_DIR" \
          --results-path "$BENCH_V5_DIR/iter5_results.json" --n-jobs "$CPU_JOBS" --device cuda --blocked-cv || true
    fi
    if budget_allows_new_job && [ -f "$MODELS_V5_DIR/iter5/preds/test_delay_logits.npy" ]; then
      run_stage "batchC_iter6_v5" \
        python -m pipeline.models.train_iter6_ordinal_crps \
          --features-dir "$FEAT_V5_DIR" --models-dir "$MODELS_V5_DIR" \
          --results-path "$BENCH_V5_DIR/iter6_results.json" --n-jobs "$CPU_JOBS" --device cuda --blocked-cv || true
    fi
    if budget_allows_new_job && [ -f "$FEAT_V5_DIR/features_test.parquet" ]; then
      run_stage "batchC_gnn_v5" bash -c '
        set -euo pipefail
        python -m pipeline.models.build_gnn_graphs_v2 --features-dir "'"$FEAT_V5_DIR"'" --models-dir "'"$MODELS_V5_DIR"'" --gnn-cache-dir "'"$CACHE_V5_DIR"'" --threads "'"$CPU_JOBS"'" --memory-limit "'"$DUCKDB_MEM"'" --device cuda --blocked-cv
        python -m pipeline.models.train_iter7_gnn_v2 --features-dir "'"$FEAT_V5_DIR"'" --models-dir "'"$MODELS_V5_DIR"'" --gnn-cache-dir "'"$CACHE_V5_DIR"'" --results-path "'"$BENCH_V5_DIR/iter7_results.json"'" --device cuda --blocked-cv
        python -m pipeline.models.train_iter9_scaled_gnn --features-dir "'"$FEAT_V5_DIR"'" --models-dir "'"$MODELS_V5_DIR"'" --gnn-cache-dir "'"$CACHE_V5_DIR"'" --results-path "'"$BENCH_V5_DIR/iter9_results.json"'" --device cuda --blocked-cv
      ' || true
    fi
    if budget_allows_new_job && [ -d "$MODELS_V5_DIR/iter9" ]; then
      run_stage "batchC_iter9_ens_v5" \
        python -m pipeline.models.train_iter9_final_ensemble \
          --features-dir "$FEAT_V5_DIR" --models-dir "$MODELS_V5_DIR" --gnn-cache-dir "$CACHE_V5_DIR" \
          --results-path "$BENCH_V5_DIR/iter9_ens_results.json" --device cuda --blocked-cv || true
    fi
    if budget_allows_new_job && [ -d "$MODELS_V5_DIR/iter9_ens" ]; then
      run_stage "batchC_student_t_v5" \
        python -m pipeline.models.tune_student_t_copula \
          --features-dir "$FEAT_V5_DIR" --models-dir "$MODELS_V5_DIR" --gnn-cache-dir "$CACHE_V5_DIR" \
          --source-model iter9_ens --device cuda --blocked-cv || true
    fi
  else
    echo "[budget] Skipping Batch C Moonshot (spend=\$$(estimated_spend_usd) > \$$BATCH_C_MAX_START_USD or budget/disabled)"
  fi

  set_current_stage "complete"
  write_status_json "completed" "complete" "all permitted batches finished cleanly"
  echo "[complete] Cloud queue finished in $(elapsed_seconds)s (est spend=\$$(estimated_spend_usd))"
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  if [ "${1:-}" = "--tmux" ]; then
    shift
    exec tmux new-session -d -s rtr_cloud \
      "STAGE_MAX_SECONDS=$STAGE_MAX_SECONDS HOURLY_RATE_USD=$HOURLY_RATE_USD VM_CREATED_EPOCH=$VM_CREATED_EPOCH GPU_IDLE_WARN_MIN=$GPU_IDLE_WARN_MIN AUTO_POWEROFF=$AUTO_POWEROFF ENABLE_BATCH_C=$ENABLE_BATCH_C bash $0 $*"
  fi
  main "$@"
fi
