#!/usr/bin/env bash
# Stage 2B Remote GPU Bake-Off Runner: 3 focused 12-ep `.rtrm` arms on 2024+2025 `gnn_cache_v7`
# Target VM: Nebius eu-south1 `gpu-rtx6000-a` (1gpu-24vcpu-218gb, ~$1.80/hr, SOFT_CAP_USD=12.00, hard cap $14.00)
#
# Required env vars (real runs):
#   R2_STAGE_PREFIX    e.g. r2:<bucket>/stage2_2024_2025
#   VM_CREATED_EPOCH   cloud VM creation unix timestamp (NEVER script relaunch time!)
# Optional env vars:
#   HOURLY_USD         default 1.80
#   SOFT_CAP_USD       default 12.00
#   HARD_CAP_USD       default 14.00
#   AGG_MODE           default scatter_max (padded_reducemax | scatter_max | softcap_add)
#   EPOCHS             default 12
#   PARALLEL_ARMS      default 1 (set to 2 to run s2_l4_lgb_prior || s2_l3_lgb_prior concurrently if RAM >= 130 GiB)
#   STAGGER_SEC        default 60 (delay before launching 2nd concurrent arm)
#   DRY_RUN            set to 1 (or pass --dry-run) for $0 local print-only check
#
# Usage:
#   bash pipeline/phase2/run_stage2_gpu.sh --dry-run
#   R2_STAGE_PREFIX=... VM_CREATED_EPOCH=... bash pipeline/phase2/run_stage2_gpu.sh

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
  VM_CREATED_EPOCH="${VM_CREATED_EPOCH:-0}"
else
  R2_STAGE_PREFIX="${R2_STAGE_PREFIX:?R2_STAGE_PREFIX must be set (e.g. r2:<bucket>/stage2_2024_2025)}"
  VM_CREATED_EPOCH="${VM_CREATED_EPOCH:?VM_CREATED_EPOCH must be set to cloud created_at epoch}"
  if ! [[ "$VM_CREATED_EPOCH" =~ ^[0-9]+$ ]] || [ "$VM_CREATED_EPOCH" -le 0 ]; then
    echo "REFUSING TO RUN: VM_CREATED_EPOCH must be a positive unix timestamp." >&2
    exit 2
  fi
fi

WORK="${WORK:-${HOME}/rtr_stage2_gpu}"
OUT_DIR="${WORK}/out"
LOG_DIR="${WORK}/logs"
HOURLY_USD="${HOURLY_USD:-1.80}"
SOFT_CAP_USD="${SOFT_CAP_USD:-12.00}"
HARD_CAP_USD="${HARD_CAP_USD:-14.00}"
AGG_MODE="${AGG_MODE:-scatter_max}"
EPOCHS="${EPOCHS:-12}"
EVAL_SNAPS_PER_BATCH="${EVAL_SNAPS_PER_BATCH:-2}"
PARALLEL_ARMS="${PARALLEL_ARMS:-1}"
STAGGER_SEC="${STAGGER_SEC:-60}"
MIN_FREE_RAM_GIB_PARALLEL="${MIN_FREE_RAM_GIB_PARALLEL:-130}"
AUTO_POWEROFF="${AUTO_POWEROFF:-0}"

CACHE_V7_DIR="${WORK}/data/processed/gnn_cache_v7"
FEAT_V7_DIR="${WORK}/data/processed/features_v7"
SNAP_V7_DIR="${WORK}/data/processed/snapshots_v7"
MODELS_V7_DIR="${WORK}/data/processed/models_v7"
CANCEL_LGBM_PATH="${MODELS_V7_DIR}/iter5/cancel_lgbm.txt"
CANCEL_LGBM_META="${MODELS_V7_DIR}/iter5/model_meta.json"
MANIFEST_SCALER_REL="data/processed/gnn_cache_v7/scaler_stats.pt"
MANIFEST_CANCEL_REL="data/processed/models_v7/iter5/cancel_lgbm.txt"
MANIFEST_CANCEL_META_REL="data/processed/models_v7/iter5/model_meta.json"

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
    echo "24000"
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
    rm -f "${HOME}/.config/rclone/rclone.conf" "${WORK}/.rclone.conf" "${WORK}/.env"* "${BUDGET_STOP_FILE}" || true
    if [ "$AUTO_POWEROFF" = "1" ]; then
      echo "[stage2-gpu] Safe shutdown (rc=${rc})..."
      sudo -n shutdown -h now || true
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

echo "=== Stage 2B GPU Bake-Off (gpu-rtx6000-a, \$${HOURLY_USD}/hr, soft_cap=\$${SOFT_CAP_USD}, agg=${AGG_MODE}, epochs=${EPOCHS}, parallel=${PARALLEL_ARMS}, dry_run=${DRY_RUN}) ==="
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

# 1. Install rclone + libgomp1 if missing & pull staged Stage 2A bundle from R2 at datacenter speed
if [ "$DRY_RUN" != "1" ] && { ! command -v rclone >/dev/null 2>&1 || ! dpkg -s libgomp1 >/dev/null 2>&1; }; then
  echo "[setup] Installing rclone and libgomp1..."
  sudo apt-get update -qq && sudo apt-get install -y -qq rclone curl unzip libgomp1 >/dev/null
fi

echo "[pull] Pulling code_pipeline.tar.gz + staged v7 artifacts from ${R2_STAGE_PREFIX}..."
run_cmd timeout --signal=TERM "$(remaining_sec)" rclone copy "${R2_STAGE_PREFIX%/}/code_pipeline.tar.gz" "${WORK}/" --transfers 4
run_cmd timeout --signal=TERM "$(remaining_sec)" tar -xzf "${WORK}/code_pipeline.tar.gz" -C "${WORK}/"
run_cmd timeout --signal=TERM "$(remaining_sec)" rclone copy "${R2_STAGE_PREFIX%/}/gnn_cache_v7/" "${CACHE_V7_DIR}/" --transfers 16 --checkers 16
run_cmd timeout --signal=TERM "$(remaining_sec)" rclone copy "${R2_STAGE_PREFIX%/}/features_v7/" "${FEAT_V7_DIR}/" --transfers 16 --checkers 16
run_cmd timeout --signal=TERM "$(remaining_sec)" rclone copy "${R2_STAGE_PREFIX%/}/snapshots_v7/" "${SNAP_V7_DIR}/" \
  --exclude "_aux_*.parquet" --exclude ".bv_v5_work/**" --transfers 8 --checkers 16
run_cmd timeout --signal=TERM "$(remaining_sec)" rclone copy "${R2_STAGE_PREFIX%/}/models_v7/iter5/" "${MODELS_V7_DIR}/iter5/" \
  --exclude "preds/**" --exclude "_parts/**" --transfers 8 --checkers 16

# Immediately delete R2 credentials after pull completes
if [ "$DRY_RUN" != "1" ]; then
  rm -f "${HOME}/.config/rclone/rclone.conf" "${WORK}/.rclone.conf"
  echo "[pull][$(date -u +%H:%M:%SZ)] Pull complete & R2 creds deleted!"
  for req in \
    "${CACHE_V7_DIR}/cache_manifest.json" \
    "${CACHE_V7_DIR}/scaler_stats.pt" \
    "${SNAP_V7_DIR}/snapshots_train_v5.parquet" \
    "${SNAP_V7_DIR}/snapshots_val.parquet" \
    "${SNAP_V7_DIR}/snapshots_test.parquet" \
    "${SNAP_V7_DIR}/transfers_test.parquet" \
    "${SNAP_V7_DIR}/knockon_slice_test.parquet" \
    "${FEAT_V7_DIR}/features_train_v5.parquet" \
    "${FEAT_V7_DIR}/features_val.parquet" \
    "${FEAT_V7_DIR}/features_test.parquet" \
    "${FEAT_V7_DIR}/features_transfers_test.parquet" \
    "${CANCEL_LGBM_PATH}"; do
    if [ ! -f "$req" ]; then
      echo "[ERROR] Missing required staged artifact: ${req}" >&2
      exit 1
    fi
  done
  python3 -c "
import json
m = json.load(open('${CACHE_V7_DIR}/cache_manifest.json'))
sem = m.get('pair_margin_semantics')
assert sem == 'scheduled_only', f'Refusing to train on non-scheduled cache: pair_margin_semantics={sem!r}'
print('[verify] cache_manifest pair_margin_semantics=scheduled_only, feature_store=', m.get('feature_store'), 'snapshot_store=', m.get('snapshot_store'))
"
  du -sh "${WORK}/data/processed/"*
else
  run_cmd rm -f "${HOME}/.config/rclone/rclone.conf" "${WORK}/.rclone.conf"
fi
check_budget "after_pull"

# 2. Setup CUDA Python environment
if [ "$DRY_RUN" = "1" ]; then
  PY_BIN="${WORK}/.venv/bin/python"
  run_cmd uv venv "${WORK}/.venv" --python 3.12
  run_cmd timeout --signal=TERM "$(remaining_sec)" uv pip install --python "$PY_BIN" torch --index-url https://download.pytorch.org/whl/cu128
  run_cmd timeout --signal=TERM "$(remaining_sec)" uv pip install --python "$PY_BIN" numpy pyarrow pandas scipy scikit-learn lightgbm psutil onnx onnxscript onnxruntime-gpu
else
  cd "$WORK"
  if ! command -v uv >/dev/null 2>&1; then
    timeout --signal=TERM "$(remaining_sec)" bash -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
    export PATH="${HOME}/.local/bin:${PATH}"
  fi
  if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    # Inherit preinstalled system CUDA torch cleanly inside a venv to avoid PEP 668 conflicts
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
  if command -v uv >/dev/null 2>&1; then
    timeout --signal=TERM "$(remaining_sec)" uv pip install --python "$PY_BIN" --break-system-packages numpy pyarrow pandas scipy scikit-learn lightgbm psutil onnx onnxscript onnxruntime-gpu
  else
    timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -m pip install --break-system-packages numpy pyarrow pandas scipy scikit-learn lightgbm psutil onnx onnxscript onnxruntime-gpu
  fi
fi
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${WORK}${PYTHONPATH:+:${PYTHONPATH}}"
check_budget "after_env"

# 3. Focused 12-ep Stage 2B arms
REF_OBS_UP_AUC=""

run_arm() {
  local run_tag="$1"
  local arm="$2"
  local prior_mode="$3"
  local epochs="$4"
  local arm_out="${OUT_DIR}/${run_tag}"
  local extra_args=()
  if [ -n "${REF_OBS_UP_AUC}" ]; then
    extra_args+=("--ref-obs-up-auc" "${REF_OBS_UP_AUC}")
  fi
  run_cmd mkdir -p "$arm_out"
  echo "[arm:${run_tag}][$(date -u +%H:%M:%SZ)] Starting (arm=${arm}, prior_mode=${prior_mode}, epochs=${epochs}, agg=${AGG_MODE})..."
  if [ "$DRY_RUN" = "1" ]; then
    run_cmd timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u pipeline/phase2/train_rtrm_bakeoff.py \
      --run-tag "${run_tag}" \
      --arm "${arm}" \
      --prior-mode "${prior_mode}" \
      --agg-mode "${AGG_MODE}" \
      --device cuda \
      --cache-dir "${CACHE_V7_DIR}" \
      --features-dir "${FEAT_V7_DIR}" \
      --snapshots-dir "${SNAP_V7_DIR}" \
      --out-dir "${arm_out}" \
      --out-json "${arm_out}/${run_tag}.json" \
      --epochs "${epochs}" \
      --eval-snaps-per-batch "${EVAL_SNAPS_PER_BATCH}" \
      --save-checkpoint \
      --export-onnx \
      --write-manifest \
      --cancel-lgbm-fallback "${MANIFEST_CANCEL_REL}" \
      --cancel-lgbm-meta "${MANIFEST_CANCEL_META_REL}" \
      --manifest-scaler-path "${MANIFEST_SCALER_REL}" \
      "${extra_args[@]}"
    run_cmd "$PY_BIN" pipeline/ci/check_onnx_safety.py "${arm_out}/${run_tag}.onnx"
    return 0
  fi

  timeout --signal=TERM "$(remaining_sec)" "$PY_BIN" -u pipeline/phase2/train_rtrm_bakeoff.py \
    --run-tag "${run_tag}" \
    --arm "${arm}" \
    --prior-mode "${prior_mode}" \
    --agg-mode "${AGG_MODE}" \
    --device cuda \
    --cache-dir "${CACHE_V7_DIR}" \
    --features-dir "${FEAT_V7_DIR}" \
    --snapshots-dir "${SNAP_V7_DIR}" \
    --out-dir "${arm_out}" \
    --out-json "${arm_out}/${run_tag}.json" \
    --epochs "${epochs}" \
    --eval-snaps-per-batch "${EVAL_SNAPS_PER_BATCH}" \
    --save-checkpoint \
    --export-onnx \
    --write-manifest \
    --cancel-lgbm-fallback "${MANIFEST_CANCEL_REL}" \
    --cancel-lgbm-meta "${MANIFEST_CANCEL_META_REL}" \
    --manifest-scaler-path "${MANIFEST_SCALER_REL}" \
    "${extra_args[@]}" \
    2>&1 | tee "${LOG_DIR}/${run_tag}.log"

  local onnx_file="${arm_out}/${run_tag}.onnx"
  if [ -f "pipeline/ci/check_onnx_safety.py" ] && [ -f "${onnx_file}" ]; then
    echo "[arm:${run_tag}] Running pipeline/ci/check_onnx_safety.py on ${onnx_file}..."
    "$PY_BIN" pipeline/ci/check_onnx_safety.py "${onnx_file}" 2>&1 | tee -a "${LOG_DIR}/${run_tag}.log"
  fi
  "$PY_BIN" -c "import torch; torch.cuda.empty_cache() if torch.cuda.is_available() else None" || true
  check_budget "after_${run_tag}"
}

capture_ref_auc() {
  local json_path="${OUT_DIR}/s2_l4_lgb_prior/s2_l4_lgb_prior.json"
  if [ "$DRY_RUN" = "1" ]; then
    REF_OBS_UP_AUC=""
    return 0
  fi
  if [ -f "$json_path" ]; then
    REF_OBS_UP_AUC="$("$PY_BIN" -c "import json; d=json.load(open('${json_path}')); print(d['cancel_obs_up_auc'])")"
    echo "[gate-g3] Captured ref_obs_up_auc=${REF_OBS_UP_AUC} from s2_l4_lgb_prior"
  fi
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
  # Note: s2_l3_lgb_prior runs concurrently with s2_l4_lgb_prior before ref_obs_up_auc is captured,
  # so its inline gate_g3_check omits ref_obs_up_auc; re-evaluate it from saved JSONs against
  # s2_l4_lgb_prior/s2_l4_lgb_prior.json["cancel_obs_up_auc"] after completion.
  echo "[parallel] Launching s2_l4_lgb_prior || s2_l3_lgb_prior (stagger=${STAGGER_SEC}s, free_ram=$(free_ram_gib)GiB)..."
  echo "[parallel][note] s2_l3_lgb_prior inline gate_g3_check runs without ref_obs_up_auc; re-score against s2_l4_lgb_prior JSON post-run."
  run_arm "s2_l4_lgb_prior" "a0b_tiebreaker" "lgb_prior" "${EPOCHS}" &
  pid_a1=$!; ACTIVE_PIDS+=("$pid_a1")
  sleep "${STAGGER_SEC}"
  run_arm "s2_l3_lgb_prior" "cond_l3" "lgb_prior" "${EPOCHS}" &
  pid_a3=$!; ACTIVE_PIDS+=("$pid_a3")
  par_rc=0
  wait_pid_checked "$pid_a1" "s2_l4_lgb_prior" || par_rc=$?
  wait_pid_checked "$pid_a3" "s2_l3_lgb_prior" || par_rc=$?
  [ "$par_rc" -ne 0 ] && exit "$par_rc"
  capture_ref_auc
  run_arm "s2_l4_can_only" "scratch_l4" "none" "${EPOCHS}"
else
  # Default clean sequential order (Arm 1 -> capture ref AUC -> Arm 2 -> Arm 3)
  run_arm "s2_l4_lgb_prior" "a0b_tiebreaker" "lgb_prior" "${EPOCHS}"
  capture_ref_auc
  run_arm "s2_l4_can_only" "scratch_l4" "none" "${EPOCHS}"
  run_arm "s2_l3_lgb_prior" "cond_l3" "lgb_prior" "${EPOCHS}"
fi

if [ "$DRY_RUN" = "1" ]; then
  echo "[dry-run] write ${OUT_DIR}/STAGE2_GPU_DONE"
else
  cat > "${OUT_DIR}/STAGE2_GPU_DONE" <<EOF
{
  "stage": "stage2_gpu_bakeoff",
  "completed_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "estimated_spend_usd": $(budget_elapsed_usd),
  "agg_mode": "${AGG_MODE}",
  "epochs": ${EPOCHS},
  "parallel_arms": ${PARALLEL_ARMS},
  "arms": ["s2_l4_lgb_prior", "s2_l4_can_only", "s2_l3_lgb_prior"]
}
EOF
  ls -lh "${OUT_DIR}/" "${OUT_DIR}"/*/
fi

echo "[done][$(date -u +%H:%M:%SZ)] STAGE 2B GPU BAKE-OFF COMPLETE! Final est spend=\$$(budget_elapsed_usd)"
