"""Phase 3 Iteration 5: Dedicated FV vs RV Multi-Family Specialists + Unbiased 2-Fold OOF GBDTs on Feature Store v2.

Trains regime-specialized distributional delay ensembles and a 3-family cancellation
stacker on Causal Feature Store v2 (11,029,182 Train rows Jul–Nov 18, 140 causal features):

  1. Val Ablation (1/4 Train subsample evaluated strictly on Val 1.45M):
     - Tests (a) with_wx_temp_c vs drop_wx_temp_c, and (b) train_sample_weight vs uniform 1.0.
     - Commits empirically to whichever configuration achieves lower Val CRPS.

  2. Dedicated Long-Distance (FV, is_regional == 0, ~3.95M rows) Specialists:
     - FV LightGBM (num_leaves=95, lr=0.045, early stop on Val[FV]) + 2-fold date-grouped OOF
     - FV XGBoost hist (max_depth=7, lr=0.05, early stop on Val[FV]) + 2-fold date-grouped OOF
     - FV CatBoost MultiClass (depth=6, lr=0.06, oblivious trees, speed-capped <= 25m)
     - Keeps unclamped h_arr_min + h_arr_log1p + h_arr_clamped_210 + h_over_210 (optional --h-fv-cap).

  3. Dedicated Regional (RV, is_regional == 1, ~7.08M rows) Specialists:
     - RV LightGBM (num_leaves=111, lr=0.055, early stop on Val[RV]) + 2-fold date-grouped OOF
     - RV XGBoost hist (max_depth=7, lr=0.06, early stop on Val[RV]) + 2-fold date-grouped OOF

  4. Regime-Specific Log-Linear Ensemble Weights + Temperature Scaling (strictly on Val):
     - Separate log-linear mixture weights and temperature scaling fit on Val[FV] and Val[RV].

  5. Upgraded 3-Family Cancel Ensemble (LightGBM + XGBoost + CatBoost on all 11.03M rows):
     - Unbiased 2-fold date-grouped OOF cancel logits across all 3 families.
     - 5-fold GroupKFold(service_date) LogisticRegression meta-stacker + Platt/Isotonic calibration on Val.

  6. Artifact Export & Full Frozen Held-Out Benchmark:
     - Exports merged float16 [N, 20] delay logits & [N] cancel logits (train_oof + 7 SPLIT_PREFIXES)
       under data/processed/models/iter5/preds/ plus individual model checkpoints & model_meta.json.
     - Evaluates on all 4 frozen held-out datasets -> data/processed/benchmarks/iter5_results.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
try:
    import xgboost as xgb
except ImportError:
    xgb = None  # type: ignore[assignment]
try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None  # type: ignore[assignment,misc]
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

from pipeline.eval_harness import ece_10bin
from pipeline.models.common import (
    ALL_CATEGORICAL_COLS,
    BENCH_DIR,
    BIN_CENTERS,
    MODELS_DIR,
    NUM_BINS,
    PHASE2_BASELINES_PATH,
    ROOT,
    apply_temperature_to_logits,
    apply_v6_tabular_modality_dropout,
    compute_pmf_crps,
    compute_pmf_logloss,
    configure_snap_paths,
    delay_to_bin,
    load_aligned_eval_datasets,
    make_pmf_bundle,
    resolve_tabular_modality_dropout_indices,
    score_and_save_model,
    tune_pmf_temperature,
)

PROC_DIR = ROOT / "data" / "processed"
FEAT_V2_DIR = PROC_DIR / "features_v2"
SNAP_V2_DIR = PROC_DIR / "snapshots_v2"
MANIFEST_V2_PATH = FEAT_V2_DIR / "feature_manifest_v2.json"

FEATURE_V2_FILES = {
    "train": FEAT_V2_DIR / "features_train_v2.parquet",
    "val": FEAT_V2_DIR / "features_val.parquet",
    "test": FEAT_V2_DIR / "features_test.parquet",
    "knockon_slice_test": FEAT_V2_DIR / "features_knockon_slice_test.parquet",
    "transfers_test": FEAT_V2_DIR / "features_transfers_test.parquet",
    "sample_routes_test": FEAT_V2_DIR / "features_sample_routes_test.parquet",
}

SNAPSHOT_V2_FILES = {
    "train": SNAP_V2_DIR / "snapshots_train_v2.parquet",
    "val": SNAP_V2_DIR / "snapshots_val.parquet",
    "test": SNAP_V2_DIR / "snapshots_test.parquet",
    "knockon_slice_test": SNAP_V2_DIR / "knockon_slice_test.parquet",
    "transfers_test": SNAP_V2_DIR / "transfers_test.parquet",
    "sample_routes_test": SNAP_V2_DIR / "sample_routes_test.parquet",
}

ITER5_MODEL_DIR = MODELS_DIR / "iter5"
ITER5_PREDS_DIR = ITER5_MODEL_DIR / "preds"
ITER5_RESULTS_PATH = BENCH_DIR / "iter5_results.json"

MIN_FREE_BYTES = 10 * 1024**3


def _schema_major(ver: Any) -> int:
    try:
        return int(str(ver).strip().split(".")[0])
    except (ValueError, IndexError):
        return 2


def configure_paths(
    feat_dir: Path | None = None,
    manifest_path: Path | None = None,
    models_dir: Path | None = None,
    results_path: Path | None = None,
    snap_dir: Path | None = None,
) -> None:
    global SNAP_V2_DIR, FEAT_V2_DIR, MANIFEST_V2_PATH, ITER5_MODEL_DIR, ITER5_PREDS_DIR, ITER5_RESULTS_PATH
    if snap_dir is not None:
        SNAP_V2_DIR = Path(snap_dir)
        snap_train_p = None
        for cand_s in ("snapshots_train_v5.parquet", "snapshots_train_v2.parquet", "snapshots_train.parquet"):
            cand_sp = SNAP_V2_DIR / cand_s
            if cand_sp.exists():
                snap_train_p = cand_sp
                break
        if snap_train_p is None:
            snap_train_p = SNAP_V2_DIR / "snapshots_train.parquet"
        SNAPSHOT_V2_FILES.update(
            {
                "train": snap_train_p,
                "val": SNAP_V2_DIR / "snapshots_val.parquet",
                "test": SNAP_V2_DIR / "snapshots_test.parquet",
                "knockon_slice_test": SNAP_V2_DIR / "knockon_slice_test.parquet",
                "transfers_test": SNAP_V2_DIR / "transfers_test.parquet",
                "sample_routes_test": SNAP_V2_DIR / "sample_routes_test.parquet",
            }
        )
        configure_snap_paths(SNAP_V2_DIR)
    if feat_dir is not None:
        FEAT_V2_DIR = Path(feat_dir)
        train_p = None
        for cand_name in (
            "features_train_v5.parquet",
            "features_train_v4.parquet",
            "features_train_v3.parquet",
            "features_train_v2.parquet",
        ):
            cand_p = FEAT_V2_DIR / cand_name
            if cand_p.exists():
                train_p = cand_p
                break
        if train_p is None:
            train_p = FEAT_V2_DIR / "features_train_v2.parquet"
        FEATURE_V2_FILES.update(
            {
                "train": train_p,
                "val": FEAT_V2_DIR / "features_val.parquet",
                "test": FEAT_V2_DIR / "features_test.parquet",
                "knockon_slice_test": FEAT_V2_DIR / "features_knockon_slice_test.parquet",
                "transfers_test": FEAT_V2_DIR / "features_transfers_test.parquet",
                "sample_routes_test": FEAT_V2_DIR / "features_sample_routes_test.parquet",
            }
        )
        if manifest_path is None:
            for cand_m in (
                "feature_manifest_v5.json",
                "feature_manifest_v4.json",
                "feature_manifest_v3.json",
                "feature_manifest_v2.json",
            ):
                cand_mp = FEAT_V2_DIR / cand_m
                if cand_mp.exists():
                    MANIFEST_V2_PATH = cand_mp
                    break
            else:
                MANIFEST_V2_PATH = FEAT_V2_DIR / "feature_manifest_v2.json"
    if manifest_path is not None:
        MANIFEST_V2_PATH = Path(manifest_path)
    if models_dir is not None:
        ITER5_MODEL_DIR = Path(models_dir) / "iter5"
        ITER5_PREDS_DIR = ITER5_MODEL_DIR / "preds"
    if results_path is not None:
        ITER5_RESULTS_PATH = Path(results_path)


def _resolve_gbdt_cuda(device_arg: str = "auto") -> bool:
    """Return True if XGBoost/CatBoost should target CUDA GPU."""
    if device_arg == "cuda":
        return True
    if device_arg in ("cpu", "mps"):
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _fit_catboost_safe(
    cb_kwargs: dict[str, Any],
    X_tr: Any,
    y_tr: np.ndarray,
    *,
    use_gpu: bool = False,
    sample_weight: np.ndarray | None = None,
    eval_set: tuple[Any, np.ndarray] | None = None,
    early_stopping_rounds: int | None = None,
    verbose: Any = None,
) -> CatBoostClassifier:
    """Fit CatBoostClassifier on GPU when enabled, cleanly falling back to CPU on unsupported configs."""
    if CatBoostClassifier is None:
        raise ImportError("catboost is required when training or evaluating CatBoost families")
    fit_kw: dict[str, Any] = {}
    if sample_weight is not None:
        fit_kw["sample_weight"] = sample_weight
    if eval_set is not None:
        fit_kw["eval_set"] = eval_set
    if early_stopping_rounds is not None:
        fit_kw["early_stopping_rounds"] = early_stopping_rounds
    if verbose is not None:
        fit_kw["verbose"] = verbose

    if use_gpu:
        gpu_kw = {k: v for k, v in cb_kwargs.items() if k not in ("rsm", "thread_count")}
        gpu_kw["task_type"] = "GPU"
        try:
            cb_gpu = CatBoostClassifier(**gpu_kw)
            cb_gpu.fit(X_tr, y_tr, **fit_kw)
            return cb_gpu
        except Exception as exc:
            print(f"[iter5][catboost] GPU fallback to CPU ({type(exc).__name__}: {exc})", flush=True)

    cb_cpu = CatBoostClassifier(**cb_kwargs)
    cb_cpu.fit(X_tr, y_tr, **fit_kw)
    return cb_cpu


# ---------------------------------------------------------------------------
# Helpers: Alignment, Memory-Safe Loading, Callbacks, Math
# ---------------------------------------------------------------------------


def _check_disk_budget() -> float:
    free = shutil.disk_usage(ROOT).free
    free_gib = free / (1024**3)
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f"Free disk {free_gib:.2f} GiB < 10 GiB minimum budget")
    return free_gib


def _load_manifest_v2() -> dict[str, Any]:
    with MANIFEST_V2_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _assert_v2_key_alignment(
    split_name: str,
    feat_path: Path,
    snap_path: Path,
    key_cols: list[str],
) -> None:
    tf = pq.read_table(feat_path, columns=key_cols)
    ts = pq.read_table(snap_path, columns=key_cols)
    if tf.num_rows != ts.num_rows:
        raise AssertionError(f"{split_name}: row count mismatch feat={tf.num_rows} vs snap={ts.num_rows}")
    for col in key_cols:
        a = tf[col].to_numpy(zero_copy_only=False)
        b = ts[col].to_numpy(zero_copy_only=False)
        if a.dtype.kind == "M":
            a = a.astype("datetime64[us]")
            b = b.astype("datetime64[us]")
        if not np.array_equal(a, b):
            raise AssertionError(f"{split_name}: key column '{col}' misaligned between features_v2 and snapshots_v2")


def _load_v2_float32_matrix(
    feat_path: Path,
    feature_cols: list[str],
    nullable_cols: frozenset[str],
    suffix: str = "",
    max_rows: int | None = None,
    h_fv_cap: float | None = None,
    row_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Load selected feature columns as contiguous float32 matrix preserving np.nan on nullable_cols (streaming by row-group)."""
    cols_in_file = [f"{c}{suffix}" for c in feature_cols]
    pf = pq.ParquetFile(feat_path)
    total_rows = int(pf.metadata.num_rows)
    n_in = total_rows if max_rows is None else min(total_rows, int(max_rows))
    if row_mask is not None:
        rm = np.asarray(row_mask[:n_in], dtype=bool)
        n_out = int(rm.sum())
    else:
        rm = None
        n_out = n_in
    f = len(feature_cols)
    X = np.empty((n_out, f), dtype=np.float32)
    in_off = 0
    out_off = 0
    for rg_idx in range(pf.num_row_groups):
        if in_off >= n_in:
            break
        rg_rows = int(pf.metadata.row_group(rg_idx).num_rows)
        m_in = min(rg_rows, n_in - in_off)
        if rm is not None:
            m_rg = rm[in_off : in_off + m_in]
            k_out = int(m_rg.sum())
            if k_out == 0:
                in_off += m_in
                continue
        else:
            m_rg = None
            k_out = m_in
        tbl_rg = pf.read_row_group(rg_idx, columns=cols_in_file)
        if m_in < tbl_rg.num_rows:
            tbl_rg = tbl_rg.slice(0, m_in)
        for j, (base_col, file_col) in enumerate(zip(feature_cols, cols_in_file)):
            arr = tbl_rg[file_col].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            if np.any(np.isinf(arr)):
                raise AssertionError(f"{feat_path.name}.{file_col}: +/-Inf detected in feature column")
            nan_mask = np.isnan(arr)
            if np.any(nan_mask) and base_col not in nullable_cols:
                raise AssertionError(
                    f"{feat_path.name}.{file_col}: unexpected {int(nan_mask.sum())} NaNs in non-nullable column"
                )
            X[out_off : out_off + k_out, j] = arr if m_rg is None else arr[m_rg]
        in_off += m_in
        out_off += k_out
        del tbl_rg
    del pf
    pa.default_memory_pool().release_unused()

    if h_fv_cap is not None and "is_regional" in feature_cols and "h_arr_min" in feature_cols:
        reg_idx = feature_cols.index("is_regional")
        h_idx = feature_cols.index("h_arr_min")
        fv_mask = X[:, reg_idx] == 0
        if np.any(fv_mask):
            h_capped = np.minimum(X[fv_mask, h_idx], np.float32(h_fv_cap)).astype(np.float32)
            X[fv_mask, h_idx] = h_capped
            if "h_arr_log1p" in feature_cols:
                hl_idx = feature_cols.index("h_arr_log1p")
                X[fv_mask, hl_idx] = np.log1p(np.maximum(np.float32(0.0), h_capped)).astype(np.float32)
    return X


def build_date_grouped_2folds(dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (fold_id in {0, 1}, is_internal_es in {0, 1}) strictly within <= 2026-11-18."""
    uniq = np.sort(np.unique(dates))
    date_to_fold = {d: int(i % 2) for i, d in enumerate(uniq)}
    # Within each fold's training complement (other fold), hold out ~12.5% evenly spaced days for internal ES
    fold_dates = {0: [d for i, d in enumerate(uniq) if i % 2 == 0], 1: [d for i, d in enumerate(uniq) if i % 2 == 1]}
    es_dates: set[str] = set()
    for f_id in (0, 1):
        fd = fold_dates[f_id]
        step = max(2, min(8, len(fd)))
        for j, d in enumerate(fd):
            if len(fd) >= 4 and (j % step == step - 1):
                es_dates.add(d)
    folds = np.array([date_to_fold[d] for d in dates], dtype=np.int8)
    is_es = np.array([d in es_dates for d in dates], dtype=bool)
    return folds, is_es


def build_blocked_3folds(
    dates: np.ndarray,
    manifest_blocks: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (fold_id in {0, 1, 2}, is_internal_es) using 3 contiguous temporal blocks."""
    uniq = np.sort(np.unique(dates))
    n_u = len(uniq)
    if n_u < 3:
        return build_date_grouped_2folds(dates)
    date_to_fold: dict[str, int] = {}
    if manifest_blocks and len(manifest_blocks) == 3:
        # Use manifest blocks if they cleanly partition all dates in `uniq`
        assigned = {}
        for blk in manifest_blocks:
            bid = int(blk.get("block_id", len(assigned)))
            s_d = str(blk.get("train_start") or blk.get("val_start") or "")
            e_d = str(blk.get("train_end") or blk.get("val_end") or "")
            if s_d and e_d:
                for d in uniq:
                    if s_d <= d <= e_d:
                        assigned[d] = bid
        if len(assigned) == n_u and len(set(assigned.values())) == 3:
            date_to_fold = assigned
    if not date_to_fold:
        b1 = n_u // 3
        b2 = (2 * n_u) // 3
        for i, d in enumerate(uniq):
            date_to_fold[d] = 0 if i < b1 else (1 if i < b2 else 2)
    es_dates: set[str] = set()
    for f_id in (0, 1, 2):
        fd = [d for d in uniq if date_to_fold[d] == f_id]
        step = max(2, min(8, len(fd)))
        for j, d in enumerate(fd):
            if len(fd) >= 4 and (j % step == step - 1):
                es_dates.add(d)
        if not any(d in es_dates for d in fd) and len(fd) >= 2:
            es_dates.add(fd[-1])
    folds = np.array([date_to_fold[d] for d in dates], dtype=np.int8)
    is_es = np.array([d in es_dates for d in dates], dtype=bool)
    return folds, is_es


def _lgb_time_cap_cb(max_seconds: float | None, eval_name: str = "val") -> Any:
    t0 = time.time()
    best = {"iter": 1, "loss": float("inf")}

    def _cb(env: Any) -> None:
        for data_name, metric_name, val, _ in env.evaluation_result_list:
            if data_name == eval_name and val < best["loss"]:
                best["loss"] = float(val)
                best["iter"] = int(env.iteration) + 1
        if max_seconds is not None and (time.time() - t0) > max_seconds:
            raise lgb.callback.EarlyStopException(max(0, best["iter"] - 1), env.evaluation_result_list)

    _cb.order = 40
    return _cb


class _XgbTimeCapCallback(xgb.callback.TrainingCallback if xgb is not None else object):
    def __init__(self, max_seconds: float | None) -> None:
        if xgb is None:
            raise ImportError("xgboost is required when training or evaluating XGBoost families")
        super().__init__()
        self.max_seconds = max_seconds
        self.t0 = time.time()

    def after_iteration(self, model: Any, epoch: int, evals_log: Any) -> bool:
        if self.max_seconds is not None and (time.time() - self.t0) > self.max_seconds:
            print(f"  [xgb][time_cap] Reached {self.max_seconds:.0f}s budget at epoch {epoch}; stopping cleanly.", flush=True)
            return True
        return False


def _to_catboost_df(X: np.ndarray, feature_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    data: dict[str, np.ndarray] = {}
    cat_set = set(cat_cols)
    for j, col in enumerate(feature_cols):
        data[col] = X[:, j].astype(np.int32) if col in cat_set else X[:, j]
    return pd.DataFrame(data)


def _logit_np(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=1, keepdims=True)
    x_s = x - m
    return x_s - np.log(np.sum(np.exp(x_s), axis=1, keepdims=True))


def _eval_pmf_metrics(
    pmf_nc: np.ndarray,
    y_delay_nc: np.ndarray,
    y_bin_nc: np.ndarray | None = None,
) -> dict[str, float]:
    yb = delay_to_bin(y_delay_nc) if y_bin_nc is None else y_bin_nc
    crps = compute_pmf_crps(pmf_nc, y_delay_nc)
    ll = compute_pmf_logloss(pmf_nc, yb)
    mean_d = pmf_nc @ BIN_CENTERS
    mae = float(np.mean(np.abs(mean_d - y_delay_nc)))
    bias = float(np.mean(mean_d - y_delay_nc))
    p_gt6 = pmf_nc[:, 6:].sum(axis=1)
    p_gt15 = pmf_nc[:, 9:].sum(axis=1)
    br6 = float(np.mean((p_gt6 - (y_delay_nc > 6.0)) ** 2))
    br15 = float(np.mean((p_gt15 - (y_delay_nc > 15.0)) ** 2))
    cdf = np.cumsum(pmf_nc, axis=1)
    cdf[:, -1] = 1.0
    q90 = BIN_CENTERS[np.argmax(cdf >= 0.90, axis=1)]
    cov90 = float(np.mean(y_delay_nc <= q90))
    return {
        "crps_min": round(crps, 5),
        "mae_min": round(mae, 5),
        "bias_min": round(bias, 5),
        "logloss": round(ll, 5),
        "brier_gt6": round(br6, 5),
        "brier_gt15": round(br15, 5),
        "cov_le_q90": round(cov90, 4),
    }


def _predict_lgb_logits(
    gbm: lgb.Booster,
    X: np.ndarray,
    chunk_size: int = 250_000,
    num_iteration: int | None = None,
) -> np.ndarray:
    n = len(X)
    out = np.empty((n, NUM_BINS), dtype=np.float32)
    if n == 0:
        return out
    n_iter = num_iteration if num_iteration is not None else (gbm.best_iteration if gbm.best_iteration > 0 else None)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        out[start:end] = gbm.predict(X[start:end], raw_score=True, num_iteration=n_iter).astype(np.float32)
    return out


def _predict_lgb_binary_logits(
    gbm: lgb.Booster,
    X: np.ndarray,
    chunk_size: int = 250_000,
    num_iteration: int | None = None,
) -> np.ndarray:
    n = len(X)
    out = np.empty(n, dtype=np.float32)
    if n == 0:
        return out
    n_iter = num_iteration if num_iteration is not None else (gbm.best_iteration if gbm.best_iteration > 0 else None)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        out[start:end] = gbm.predict(X[start:end], raw_score=True, num_iteration=n_iter).astype(np.float32)
    return out


def _predict_xgb_logits(bst: xgb.Booster, X: np.ndarray, chunk_size: int = 250_000) -> np.ndarray:
    n = len(X)
    out = np.empty((n, NUM_BINS), dtype=np.float32)
    if n == 0:
        return out
    try:
        it_range = (0, int(bst.best_iteration) + 1)
    except AttributeError:
        it_range = (0, int(bst.num_boosted_rounds()))
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        out[start:end] = bst.inplace_predict(X[start:end], predict_type="margin", iteration_range=it_range).astype(np.float32)
    return out


def _predict_xgb_binary_logits(bst: xgb.Booster, X: np.ndarray, chunk_size: int = 250_000) -> np.ndarray:
    n = len(X)
    out = np.empty(n, dtype=np.float32)
    if n == 0:
        return out
    try:
        it_range = (0, int(bst.best_iteration) + 1)
    except AttributeError:
        it_range = (0, int(bst.num_boosted_rounds()))
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        out[start:end] = bst.inplace_predict(X[start:end], predict_type="margin", iteration_range=it_range).astype(np.float32)
    return out


def _predict_cb_multiclass_logits(cb: CatBoostClassifier, X: np.ndarray, chunk_size: int = 250_000) -> np.ndarray:
    n = len(X)
    out = np.empty((n, NUM_BINS), dtype=np.float32)
    if n == 0:
        return out
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        raw = cb.predict(X[start:end], prediction_type="RawFormulaVal")
        out[start:end] = np.asarray(raw, dtype=np.float32)
    return out


def _predict_cb_binary_logits(
    cb: CatBoostClassifier,
    X: np.ndarray,
    feature_cols: list[str],
    cat_cols: list[str],
    chunk_size: int = 250_000,
) -> np.ndarray:
    n = len(X)
    out = np.empty(n, dtype=np.float32)
    if n == 0:
        return out
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        df_blk = _to_catboost_df(X[start:end], feature_cols, cat_cols)
        probs = np.clip(cb.predict_proba(df_blk)[:, 1], 1e-6, 1.0 - 1e-6)
        out[start:end] = _logit_np(probs).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Regime-Specific Log-Linear Ensemble + Temperature Tuning
# ---------------------------------------------------------------------------


def _combine_log_linear(
    logits_list: list[np.ndarray],
    temps: list[float],
    weights: list[float],
    post_temp: float = 1.0,
) -> np.ndarray:
    """Log-linear pooling: log_softmax(sum_m w_m * log_softmax(logits_m / T_m) / post_temp)."""
    n = len(logits_list[0])
    if n == 0:
        return np.empty((0, NUM_BINS), dtype=np.float32)
    acc = np.zeros((n, NUM_BINS), dtype=np.float64)
    for lgt, t_m, w_m in zip(logits_list, temps, weights):
        if w_m <= 0.0:
            continue
        lp = _log_softmax_np(np.asarray(lgt, dtype=np.float64) / max(1e-4, float(t_m)))
        acc += float(w_m) * lp
    out = _log_softmax_np(acc / max(1e-4, float(post_temp)))
    return np.clip(out, -25.0, 0.0).astype(np.float32)


def fit_regime_log_linear_ensemble(
    val_logits_dict: dict[str, np.ndarray],
    y_delay_val_reg: np.ndarray,
    y_canceled_val_reg: np.ndarray,
    regime_name: str,
) -> dict[str, Any]:
    """Fit per-model temperatures, simplex log-linear weights, and post-blend temperature on Val[regime]."""
    names = list(val_logits_dict.keys())
    nc = y_canceled_val_reg == 0
    yd_nc = y_delay_val_reg[nc]
    yb_nc = delay_to_bin(yd_nc)

    temps: list[float] = []
    single_metrics: dict[str, dict[str, float]] = {}
    lp_cal_nc: list[np.ndarray] = []

    for nm in names:
        lgt = val_logits_dict[nm]
        t_m, _ = tune_pmf_temperature(lgt, y_delay_val_reg, y_canceled_val_reg, is_logits=True, sample_cap=300_000)
        temps.append(float(t_m))
        pmf_m = apply_temperature_to_logits(lgt[nc], t_m)
        m_stats = _eval_pmf_metrics(pmf_m, yd_nc, yb_nc)
        m_stats["T"] = round(float(t_m), 4)
        single_metrics[nm] = m_stats
        lp_cal_nc.append(_log_softmax_np(np.asarray(lgt[nc], dtype=np.float64) / t_m))
        print(f"[iter5][{regime_name}][Val] {nm:<14s} T={t_m:.4f} | CRPS={m_stats['crps_min']:.5f} LogLoss={m_stats['logloss']:.5f} Br>6={m_stats['brier_gt6']:.5f}", flush=True)

    best_single_idx = min(range(len(names)), key=lambda i: single_metrics[names[i]]["crps_min"])
    k = len(names)

    # Subsample up to 250k for fast weight search, then tune post_T on full Val[regime]
    n_nc = len(yd_nc)
    step = max(1, n_nc // 250_000)
    lp_sub = [arr[::step] for arr in lp_cal_nc]
    yd_sub = yd_nc[::step]

    def _eval_w(w_arr: np.ndarray) -> float:
        acc = np.zeros_like(lp_sub[0])
        for wi, lpi in zip(w_arr, lp_sub):
            if wi > 1e-6:
                acc += wi * lpi
        pmf = apply_temperature_to_logits(acc, 1.0)
        return compute_pmf_crps(pmf, yd_sub)

    best_w = np.zeros(k, dtype=np.float64)
    best_w[best_single_idx] = 1.0
    best_crps_sub = _eval_w(best_w)

    # Coarse simplex grid
    if k == 2:
        grid = [np.array([a, 1.0 - a]) for a in np.linspace(0.0, 1.0, 21)]
    else:
        grid = []
        vals = np.linspace(0.0, 1.0, 11)
        for a in vals:
            for b in vals:
                c = 1.0 - a - b
                if c >= -1e-9:
                    grid.append(np.array([a, b, max(0.0, c)]))
    for w_cand in grid:
        c_val = _eval_w(w_cand)
        if c_val < best_crps_sub - 1e-6:
            best_crps_sub = c_val
            best_w = w_cand.copy()

    # Continuous softmax refinement via Nelder-Mead
    if k >= 2:
        x0 = np.log(np.maximum(best_w, 1e-3))

        def _obj(z: np.ndarray) -> float:
            ez = np.exp(z - np.max(z))
            return _eval_w(ez / np.sum(ez))

        res = minimize(_obj, x0, method="Nelder-Mead", options={"maxiter": 60, "xatol": 1e-2, "fatol": 1e-5})
        ez = np.exp(res.x - np.max(res.x))
        w_opt = ez / np.sum(ez)
        if _eval_w(w_opt) < best_crps_sub - 1e-6:
            best_w = w_opt

    # Tune post-blend temperature on full Val[regime]
    raw_mix_all = _combine_log_linear(
        [val_logits_dict[nm] for nm in names], temps, best_w.tolist(), post_temp=1.0
    )
    post_t, _ = tune_pmf_temperature(raw_mix_all, y_delay_val_reg, y_canceled_val_reg, is_logits=True, sample_cap=300_000)
    final_lp_nc = _log_softmax_np(np.asarray(raw_mix_all[nc], dtype=np.float64) / post_t)
    final_pmf_nc = np.exp(final_lp_nc)
    blend_metrics = _eval_pmf_metrics(final_pmf_nc, yd_nc, yb_nc)

    # Guardrail: if blend fails to beat best single model on full Val[regime], fall back to best single
    best_single_name = names[best_single_idx]
    if blend_metrics["crps_min"] > single_metrics[best_single_name]["crps_min"] + 1e-5:
        best_w = np.zeros(k, dtype=np.float64)
        best_w[best_single_idx] = 1.0
        post_t = 1.0
        blend_metrics = dict(single_metrics[best_single_name])

    weights_dict = {nm: round(float(wi), 4) for nm, wi in zip(names, best_w)}
    temps_dict = {nm: round(float(ti), 4) for nm, ti in zip(names, temps)}
    print(
        f"[iter5][{regime_name}][Blend Val] weights={weights_dict} post_T={post_t:.4f} | "
        f"CRPS={blend_metrics['crps_min']:.5f} MAE={blend_metrics['mae_min']:.5f} "
        f"LogLoss={blend_metrics['logloss']:.5f} Br>6={blend_metrics['brier_gt6']:.5f}",
        flush=True,
    )
    return {
        "models": names,
        "temps": temps,
        "temps_dict": temps_dict,
        "weights": [float(x) for x in best_w],
        "weights_dict": weights_dict,
        "post_temp": float(post_t),
        "single_metrics": single_metrics,
        "blend_metrics": blend_metrics,
    }


# ---------------------------------------------------------------------------
# 3-Family Cancel Meta-Stacker + GroupKFold Calibrator
# ---------------------------------------------------------------------------


def fit_cancel_stacker_and_calibrator(
    z_val_dict: dict[str, np.ndarray],
    y_val_can: np.ndarray,
    val_groups: np.ndarray | None,
) -> dict[str, Any]:
    names = list(z_val_dict.keys())
    Z_val = np.column_stack([np.clip(z_val_dict[nm], -15.0, 15.0) for nm in names]).astype(np.float64)

    single_metrics: dict[str, dict[str, float]] = {}
    for j, nm in enumerate(names):
        p_j = np.clip(_sigmoid_np(Z_val[:, j]), 1e-6, 1.0 - 1e-6)
        single_metrics[nm] = {
            "brier": round(float(brier_score_loss(y_val_can, p_j)), 6),
            "logloss": round(float(log_loss(y_val_can, p_j)), 6),
            "roc_auc": round(float(roc_auc_score(y_val_can, p_j)), 5),
            "ece_10bin": round(ece_10bin(y_val_can, p_j), 6),
        }
        print(f"[iter5][cancel][Val] {nm:<12s} | {single_metrics[nm]}", flush=True)

    if val_groups is not None and len(np.unique(val_groups)) >= 3:
        n_groups = len(np.unique(val_groups))
        splitter = list(GroupKFold(n_splits=min(5, n_groups)).split(Z_val, y_val_can, groups=val_groups))
        cv_mode = f"GroupKFold(service_date, k={min(5, n_groups)})"
    else:
        splitter = list(KFold(n_splits=5, shuffle=True, random_state=42).split(Z_val))
        cv_mode = "KFold(k=5)"

    best_alpha = 1.0
    best_score = (999.0, 999.0)
    best_oof_p = np.zeros(len(y_val_can), dtype=np.float64)
    alpha_sweep: list[dict[str, Any]] = []

    for alpha_val in (0.01, 0.1, 1.0, 10.0, 100.0):
        oof_p = np.empty(len(y_val_can), dtype=np.float64)
        for tr_idx, va_idx in splitter:
            lr = LogisticRegression(alpha=alpha_val, solver="lbfgs", max_iter=500)
            lr.fit(Z_val[tr_idx], y_val_can[tr_idx])
            oof_p[va_idx] = np.clip(lr.predict_proba(Z_val[va_idx])[:, 1], 1e-6, 1.0 - 1e-6)
        br = float(brier_score_loss(y_val_can, oof_p))
        ll = float(log_loss(y_val_can, oof_p))
        alpha_sweep.append({"alpha": alpha_val, "brier": round(br, 6), "logloss": round(ll, 6)})
        if (round(br, 6), ll) < best_score:
            best_score = (round(br, 6), ll)
            best_alpha = alpha_val
            best_oof_p = oof_p

    stacker = LogisticRegression(alpha=best_alpha, solver="lbfgs", max_iter=500)
    stacker.fit(Z_val, y_val_can)

    # Calibrator comparison on OOF meta-probabilities (raw vs platt vs isotonic)
    x_logit = _logit_np(best_oof_p)[:, None]
    oof_platt = np.empty_like(best_oof_p)
    oof_iso = np.empty_like(best_oof_p)
    for tr_idx, va_idx in splitter:
        lr_c = LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=500)
        lr_c.fit(x_logit[tr_idx], y_val_can[tr_idx])
        oof_platt[va_idx] = np.clip(lr_c.predict_proba(x_logit[va_idx])[:, 1], 1e-6, 1.0 - 1e-6)

        iso = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
        iso.fit(best_oof_p[tr_idx], y_val_can[tr_idx])
        oof_iso[va_idx] = np.clip(iso.predict(best_oof_p[va_idx]), 1e-6, 1.0 - 1e-6)

    candidates = {"raw": best_oof_p, "platt": oof_platt, "isotonic": oof_iso}
    cal_metrics: dict[str, dict[str, float]] = {}
    for cname, probs in candidates.items():
        cal_metrics[cname] = {
            "brier": round(float(brier_score_loss(y_val_can, probs)), 6),
            "logloss": round(float(log_loss(y_val_can, probs)), 6),
            "ece_10bin": round(ece_10bin(y_val_can, probs), 6),
            "roc_auc": round(float(roc_auc_score(y_val_can, probs)), 5),
        }

    raw_brier = cal_metrics["raw"]["brier"]
    raw_auc = cal_metrics["raw"]["roc_auc"]
    eligible = [
        k
        for k, m in cal_metrics.items()
        if not (k == "isotonic" and (m["brier"] > raw_brier or m["roc_auc"] < raw_auc - 1e-3))
    ]
    best_cal_name = min(eligible, key=lambda k: (round(cal_metrics[k]["brier"], 5), cal_metrics[k]["logloss"]))

    if best_cal_name == "platt":
        calibrator: Any = LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=500)
        calibrator.fit(x_logit, y_val_can)
    elif best_cal_name == "isotonic":
        calibrator = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
        calibrator.fit(best_oof_p, y_val_can)
    else:
        calibrator = None

    coefs = {nm: round(float(c), 5) for nm, c in zip(names, stacker.coef_[0])}
    print(
        f"[iter5][cancel][Stacker Val] cv={cv_mode} alpha={best_alpha} coefs={coefs} intercept={float(stacker.intercept_[0]):.4f} | "
        f"cal={best_cal_name} | {cal_metrics[best_cal_name]}",
        flush=True,
    )
    return {
        "model_names": names,
        "stacker": stacker,
        "stacker_alpha": best_alpha,
        "stacker_coefs": coefs,
        "stacker_intercept": float(stacker.intercept_[0]),
        "cal_method": best_cal_name,
        "calibrator": calibrator,
        "cv_mode": cv_mode,
        "single_metrics": single_metrics,
        "alpha_sweep": alpha_sweep,
        "cal_comparison": cal_metrics,
    }


def apply_cancel_stacker_and_calibrator(
    z_dict: dict[str, np.ndarray],
    cancel_obj: dict[str, Any],
) -> np.ndarray:
    names = cancel_obj["model_names"]
    Z = np.column_stack([np.clip(z_dict[nm], -15.0, 15.0) for nm in names]).astype(np.float64)
    p_meta = np.clip(cancel_obj["stacker"].predict_proba(Z)[:, 1], 1e-6, 1.0 - 1e-6)
    method = cancel_obj["cal_method"]
    cal = cancel_obj["calibrator"]
    if method == "platt" and cal is not None:
        return np.clip(cal.predict_proba(_logit_np(p_meta)[:, None])[:, 1], 1e-6, 1.0 - 1e-6)
    if method == "isotonic" and cal is not None:
        return np.clip(cal.predict(p_meta), 1e-6, 1.0 - 1e-6)
    return p_meta


# ---------------------------------------------------------------------------
# Regime Routing Helper (FV vs RV -> Combined [N, 20] Log-Probs)
# ---------------------------------------------------------------------------


def predict_routed_delay_logits(
    X: np.ndarray,
    reg_col_idx: int,
    fv_models: dict[str, Any],
    rv_models: dict[str, Any],
    fv_blend_cfg: dict[str, Any],
    rv_blend_cfg: dict[str, Any],
    *,
    rv_col_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Route is_regional == 0 -> FV specialists, is_regional == 1 -> RV specialists (with optional RV feature gating)."""
    n = len(X)
    out = np.empty((n, NUM_BINS), dtype=np.float32)
    is_reg = X[:, reg_col_idx] >= 0.5
    fv_mask = ~is_reg
    rv_mask = is_reg

    if np.any(fv_mask):
        X_fv = np.ascontiguousarray(X[fv_mask])
        fv_logits = [
            _predict_lgb_logits(fv_models["lgb"], X_fv),
            _predict_xgb_logits(fv_models["xgb"], X_fv),
            _predict_cb_multiclass_logits(fv_models["cb"], X_fv),
        ]
        out[fv_mask] = _combine_log_linear(
            fv_logits, fv_blend_cfg["temps"], fv_blend_cfg["weights"], fv_blend_cfg["post_temp"]
        )
        del X_fv, fv_logits

    if np.any(rv_mask):
        X_rv = np.ascontiguousarray(X[rv_mask][:, rv_col_mask] if rv_col_mask is not None else X[rv_mask])
        rv_logits = [
            _predict_lgb_logits(rv_models["lgb"], X_rv),
            _predict_xgb_logits(rv_models["xgb"], X_rv),
        ]
        out[rv_mask] = _combine_log_linear(
            rv_logits, rv_blend_cfg["temps"], rv_blend_cfg["weights"], rv_blend_cfg["post_temp"]
        )
        del X_rv, rv_logits

    return out


# ---------------------------------------------------------------------------
# Smoke Test (~30s, zero writes to iter5/)
# ---------------------------------------------------------------------------


def run_smoke_test(args: argparse.Namespace) -> None:
    t0 = time.time()
    print("[iter5][smoke] Running end-to-end smoke test (zero writes to iter5/ or benchmarks/)...", flush=True)
    manifest = _load_manifest_v2()
    base_cols = list(manifest["all_cols"])
    nullable_cols = frozenset(manifest["nullable_cols"])
    assert len(base_cols) >= 140, f"Expected >= 140 feature cols, got {len(base_cols)}"

    # Load 24k Val rows (has both FV and RV) + verify transfers_test & sample_routes_test loading
    n_smoke = 24_000
    X_all = _load_v2_float32_matrix(
        FEATURE_V2_FILES["val"], base_cols, nullable_cols, max_rows=n_smoke, h_fv_cap=args.h_fv_cap
    )
    snap_va = pq.read_table(
        SNAPSHOT_V2_FILES["val"], columns=["service_date", "y_delay_min", "y_canceled"]
    ).slice(0, n_smoke)
    y_d = snap_va["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32)
    y_c = snap_va["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
    dates = snap_va["service_date"].to_pandas().astype(str).to_numpy()
    folds, _ = build_date_grouped_2folds(dates)
    assert set(dates[folds == 0]).isdisjoint(set(dates[folds == 1])), "2-fold date overlap!"

    # Verify multi-leg feature loading & alignment check
    _assert_v2_key_alignment("sample_routes_test", FEATURE_V2_FILES["sample_routes_test"], SNAPSHOT_V2_FILES["sample_routes_test"], ["itinerary_id", "leg_idx"])
    X_sr_arr = _load_v2_float32_matrix(FEATURE_V2_FILES["sample_routes_test"], base_cols, nullable_cols, suffix="_arr", h_fv_cap=args.h_fv_cap)
    X_sr_dep = _load_v2_float32_matrix(FEATURE_V2_FILES["sample_routes_test"], base_cols, nullable_cols, suffix="_dep", h_fv_cap=args.h_fv_cap)
    n_sr = pq.ParquetFile(FEATURE_V2_FILES["sample_routes_test"]).metadata.num_rows
    assert X_sr_arr.shape == (n_sr, len(base_cols)) and X_sr_dep.shape == (n_sr, len(base_cols))

    # Split 16k train / 8k val
    X_tr, X_va = X_all[:16_000], X_all[16_000:]
    yd_tr, yd_va = y_d[:16_000], y_d[16_000:]
    yc_tr, yc_va = y_c[:16_000], y_c[16_000:]
    yb_tr = delay_to_bin(yd_tr)
    dates_va = dates[16_000:]
    w_tr = np.ones(len(X_tr), dtype=np.float32)
    reg_idx = base_cols.index("is_regional")
    cat_cols = [c for c in ALL_CATEGORICAL_COLS if c in base_cols]
    cat_idx = [base_cols.index(c) for c in cat_cols]

    # Ensure both FV and RV exist in smoke split
    if not np.any(X_tr[:, reg_idx] == 0):
        X_tr[:1000, reg_idx] = 0.0
    if not np.any(X_va[:, reg_idx] == 0):
        X_va[:500, reg_idx] = 0.0
    assert np.any(X_tr[:, reg_idx] == 0) and np.any(X_tr[:, reg_idx] == 1)

    # 1. Ablation check (with vs without wx_temp_c)
    nc_tr = yc_tr == 0
    nc_va = yc_va == 0
    keep_no_wx = np.array([c != "wx_temp_c" for c in base_cols], dtype=bool)
    d_p = lgb.Dataset(X_tr[nc_tr][:, keep_no_wx], label=yb_tr[nc_tr], categorical_feature=[i for i, c in enumerate([c for c in base_cols if c != "wx_temp_c"]) if c in cat_cols])
    gbm_p = lgb.train({"objective": "multiclass", "num_class": NUM_BINS, "num_leaves": 31, "n_jobs": min(4, args.n_jobs), "verbose": -1}, d_p, num_boost_round=3)
    assert _predict_lgb_logits(gbm_p, X_va[nc_va][:, keep_no_wx]).shape == (int(nc_va.sum()), NUM_BINS)

    # 2 + 3. Concurrent LGB (CPU) + XGB/CB (GPU/CUDA) mini-fit smoke check
    fv_tr_nc = (X_tr[:, reg_idx] == 0) & nc_tr
    fv_va_all = X_va[:, reg_idx] == 0
    fv_tr_all = X_tr[:, reg_idx] == 0
    md_p = float(getattr(args, "modality_dropout_p", 0.0))
    X_fv_tr_nc = apply_v6_tabular_modality_dropout(
        X_tr[fv_tr_nc], base_cols, nullable_cols, p=md_p, seed=42, in_place=True
    )

    synth_dates = np.array([f"2025-10-{1 + (i % 16):02d}" for i in range(len(X_tr))])
    oof_folds, oof_es = build_date_grouped_2folds(synth_dates)
    assert set(synth_dates[oof_folds == 0]).isdisjoint(set(synth_dates[oof_folds == 1]))
    assert np.any((oof_folds != 0) & oof_es) and np.any((oof_folds != 1) & oof_es)
    oof_probe = np.empty((len(X_tr), NUM_BINS), dtype=np.float32)
    for fid in (0, 1):
        tr_m = (oof_folds != fid) & (~oof_es) & nc_tr
        es_m = (oof_folds != fid) & oof_es & nc_tr
        va_m = oof_folds == fid
        d_f = lgb.Dataset(X_tr[tr_m], label=yb_tr[tr_m], categorical_feature=cat_idx)
        de_f = lgb.Dataset(X_tr[es_m], label=yb_tr[es_m], categorical_feature=cat_idx, reference=d_f)
        m_f = lgb.train({"objective": "multiclass", "num_class": NUM_BINS, "num_leaves": 15, "max_bin": args.lgb_max_bin, "n_jobs": min(4, args.n_jobs), "verbose": -1}, d_f, num_boost_round=4, valid_sets=[de_f], valid_names=["es"])
        oof_probe[va_m] = _predict_lgb_logits(m_f, X_tr[va_m])
    assert np.all(np.isfinite(oof_probe))

    use_cuda = _resolve_gbdt_cuda(getattr(args, "device", "auto"))
    lgb_p = {"objective": "multiclass", "num_class": NUM_BINS, "num_leaves": 31, "max_bin": args.lgb_max_bin, "n_jobs": min(4, args.n_jobs), "verbose": -1}

    def _smoke_fv_lgb():
        d_fv = lgb.Dataset(X_fv_tr_nc, label=yb_tr[fv_tr_nc], weight=w_tr[fv_tr_nc], categorical_feature=cat_idx)
        return lgb.train(lgb_p, d_fv, num_boost_round=4)

    def _smoke_fv_gpu():
        dx_fv = xgb.QuantileDMatrix(X_fv_tr_nc, label=yb_tr[fv_tr_nc], weight=w_tr[fv_tr_nc], missing=np.nan, max_bin=64)
        fv_xgb_p = {"objective": "multi:softprob", "num_class": NUM_BINS, "tree_method": "hist", "max_bin": 64, "max_depth": 4, "nthread": min(4, args.n_jobs)}
        if use_cuda:
            fv_xgb_p["device"] = "cuda"
        m_x = xgb.train(fv_xgb_p, dx_fv, num_boost_round=4)
        m_c = _fit_catboost_safe(
            {"iterations": 4, "depth": 4, "learning_rate": 0.1, "loss_function": "MultiClass", "classes_count": NUM_BINS, "border_count": 64, "thread_count": min(4, args.n_jobs), "allow_writing_files": False, "verbose": 0},
            X_fv_tr_nc,
            yb_tr[fv_tr_nc],
            use_gpu=use_cuda,
            sample_weight=w_tr[fv_tr_nc],
        )
        return m_x, m_c

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_lgb = pool.submit(_smoke_fv_lgb)
        f_gpu = pool.submit(_smoke_fv_gpu)
        fv_lgb = f_lgb.result()
        fv_xgb, fv_cb = f_gpu.result()

    fv_blend = fit_regime_log_linear_ensemble(
        {
            "fv_lgb": _predict_lgb_logits(fv_lgb, X_va[fv_va_all]),
            "fv_xgb": _predict_xgb_logits(fv_xgb, X_va[fv_va_all]),
            "fv_cb": _predict_cb_multiclass_logits(fv_cb, X_va[fv_va_all]),
        },
        yd_va[fv_va_all], yc_va[fv_va_all], "FV-smoke",
    )

    # 3. RV specialists (LGBM + XGB, verifying optional RV gating & blocked 3-fold CV)
    rv_gated_set = frozenset(manifest.get("rv_gated_cols", ("wx_temp_c", "ferien_pop_share", "dow_sin", "dow_cos")))
    rv_col_mask = np.array([c not in rv_gated_set for c in base_cols], dtype=bool)
    rv_active_cols = [c for c, keep in zip(base_cols, rv_col_mask) if keep]
    rv_cat_idx = [rv_active_cols.index(c) for c in cat_cols if c in rv_active_cols]
    folds_b3, _ = build_blocked_3folds(dates)
    assert len(np.unique(folds_b3)) >= 2

    rv_tr_nc = (X_tr[:, reg_idx] == 1) & nc_tr
    rv_va_all = X_va[:, reg_idx] == 1
    d_rv = lgb.Dataset(X_tr[rv_tr_nc][:, rv_col_mask], label=yb_tr[rv_tr_nc], weight=w_tr[rv_tr_nc], categorical_feature=rv_cat_idx)
    rv_lgb = lgb.train(lgb_p, d_rv, num_boost_round=4)
    dx_rv = xgb.QuantileDMatrix(X_tr[rv_tr_nc][:, rv_col_mask], label=yb_tr[rv_tr_nc], weight=w_tr[rv_tr_nc], missing=np.nan, max_bin=64)
    rv_xgb_p = {"objective": "multi:softprob", "num_class": NUM_BINS, "tree_method": "hist", "max_bin": 64, "max_depth": 4, "nthread": min(4, args.n_jobs)}
    if use_cuda:
        rv_xgb_p["device"] = "cuda"
    rv_xgb = xgb.train(rv_xgb_p, dx_rv, num_boost_round=4)
    rv_blend = fit_regime_log_linear_ensemble(
        {
            "rv_lgb": _predict_lgb_logits(rv_lgb, X_va[rv_va_all][:, rv_col_mask]),
            "rv_xgb": _predict_xgb_logits(rv_xgb, X_va[rv_va_all][:, rv_col_mask]),
        },
        yd_va[rv_va_all], yc_va[rv_va_all], "RV-smoke",
    )

    # Test routing including empty-FV slice (like knockon_slice_test)
    routed_sr = predict_routed_delay_logits(
        X_sr_arr, reg_idx, {"lgb": fv_lgb, "xgb": fv_xgb, "cb": fv_cb}, {"lgb": rv_lgb, "xgb": rv_xgb}, fv_blend, rv_blend,
        rv_col_mask=rv_col_mask,
    )
    X_empty_fv = X_va[rv_va_all][:500]
    routed_rv_only = predict_routed_delay_logits(
        X_empty_fv, reg_idx, {"lgb": fv_lgb, "xgb": fv_xgb, "cb": fv_cb}, {"lgb": rv_lgb, "xgb": rv_xgb}, fv_blend, rv_blend,
        rv_col_mask=rv_col_mask,
    )
    assert routed_sr.shape == (n_sr, NUM_BINS) and np.all(np.isfinite(routed_sr))
    assert routed_rv_only.shape == (min(500, int(rv_va_all.sum())), NUM_BINS) and np.all(np.isfinite(routed_rv_only))

    # 4. 3-family Cancel + meta-stacker + calibrator
    c_lgb = lgb.train({"objective": "binary", "num_leaves": 15, "n_jobs": min(4, args.n_jobs), "verbose": -1}, lgb.Dataset(X_tr, label=yc_tr.astype(np.int32), categorical_feature=cat_idx), num_boost_round=4)
    c_xgb_p = {"objective": "binary:logistic", "tree_method": "hist", "max_bin": 64, "max_depth": 4, "nthread": min(4, args.n_jobs)}
    if use_cuda:
        c_xgb_p["device"] = "cuda"
    c_xgb = xgb.train(c_xgb_p, xgb.QuantileDMatrix(X_tr, label=yc_tr.astype(np.int32), missing=np.nan, max_bin=64), num_boost_round=4)
    c_cb = _fit_catboost_safe(
        {"iterations": 4, "depth": 4, "loss_function": "Logloss", "cat_features": cat_cols, "thread_count": min(4, args.n_jobs), "allow_writing_files": False, "verbose": 0},
        _to_catboost_df(X_tr, base_cols, cat_cols),
        yc_tr.astype(np.int32),
        use_gpu=use_cuda,
    )

    z_va = {
        "lgb": _predict_lgb_binary_logits(c_lgb, X_va),
        "xgb": _predict_xgb_binary_logits(c_xgb, X_va),
        "cb": _predict_cb_binary_logits(c_cb, X_va, base_cols, cat_cols),
    }
    can_obj = fit_cancel_stacker_and_calibrator(z_va, yc_va.astype(np.int32), val_groups=dates_va)
    p_can_sr = apply_cancel_stacker_and_calibrator(
        {
            "lgb": _predict_lgb_binary_logits(c_lgb, X_sr_arr),
            "xgb": _predict_xgb_binary_logits(c_xgb, X_sr_arr),
            "cb": _predict_cb_binary_logits(c_cb, X_sr_arr, base_cols, cat_cols),
        },
        can_obj,
    )
    bundle_sr = make_pmf_bundle(apply_temperature_to_logits(routed_sr, 1.0), p_can_sr, centers=BIN_CENTERS)

    # 5. Export float16 check in /tmp/iter5_smoke
    tmp_out = Path("/tmp/iter5_smoke")
    shutil.rmtree(tmp_out, ignore_errors=True)
    tmp_out.mkdir(parents=True, exist_ok=True)
    d16 = np.clip(routed_sr, -25.0, 0.0).astype(np.float16)
    c16 = np.clip(_logit_np(p_can_sr), -15.0, 15.0).astype(np.float16)
    assert d16.dtype == np.float16 and c16.dtype == np.float16
    assert np.all(np.isfinite(d16)) and np.all(np.isfinite(c16))
    np.save(tmp_out / "sample_routes_test_delay_logits.npy", d16)
    np.save(tmp_out / "sample_routes_test_cancel_logits.npy", c16)
    shutil.rmtree(tmp_out, ignore_errors=True)

    assert len(bundle_sr.p_cancel) == n_sr and np.any(fv_tr_all)
    print(f"[iter5][smoke] ALL CHECKS PASSED in {time.time() - t0:.2f}s!", flush=True)


# ---------------------------------------------------------------------------
# Full Phase B Iteration 5 Training & Evaluation Pipeline
# ---------------------------------------------------------------------------


def run_full_pipeline(args: argparse.Namespace) -> None:
    t_all = time.time()
    free_gib = _check_disk_budget()
    print(f"[iter5] Starting Overnight Phase B Iter 5 Specialists (free disk={free_gib:.2f} GiB, n_jobs={args.n_jobs}, h_fv_cap={args.h_fv_cap})", flush=True)

    manifest = _load_manifest_v2()
    base_cols: list[str] = list(manifest["all_cols"])
    nullable_cols = frozenset(manifest["nullable_cols"])
    assert len(base_cols) >= 140, f"Expected >= 140 feature cols, got {len(base_cols)}"

    # 1. Verify 1:1 alignment across all 6 parquets (and EvalDatasets during merge/all)
    t_al = time.time()
    _assert_v2_key_alignment("train_v2", FEATURE_V2_FILES["train"], SNAPSHOT_V2_FILES["train"], ["id", "t_now_utc"])
    _assert_v2_key_alignment("val", FEATURE_V2_FILES["val"], SNAPSHOT_V2_FILES["val"], ["id", "t_now_utc"])
    _assert_v2_key_alignment("test", FEATURE_V2_FILES["test"], SNAPSHOT_V2_FILES["test"], ["id", "t_now_utc"])
    _assert_v2_key_alignment("knockon_slice_test", FEATURE_V2_FILES["knockon_slice_test"], SNAPSHOT_V2_FILES["knockon_slice_test"], ["id", "t_now_utc"])
    _assert_v2_key_alignment("transfers_test", FEATURE_V2_FILES["transfers_test"], SNAPSHOT_V2_FILES["transfers_test"], ["id_A", "id_B", "t_now_utc"])
    _assert_v2_key_alignment("sample_routes_test", FEATURE_V2_FILES["sample_routes_test"], SNAPSHOT_V2_FILES["sample_routes_test"], ["itinerary_id", "leg_idx"])
    model_families = getattr(args, "model_families", "all")
    if model_families in ("all", "merge"):
        eval_ds = load_aligned_eval_datasets(
            snap_dir=SNAPSHOT_V2_FILES["test"].parent,
            feat_dir=FEATURE_V2_FILES["test"].parent,
        )
        for name, df_ev, fn, kcols in [
            ("test", eval_ds.snapshots_test, FEATURE_V2_FILES["test"], ["id", "h_arr_min"]),
            ("knockon", eval_ds.knockon_test, FEATURE_V2_FILES["knockon_slice_test"], ["id", "h_arr_min"]),
            ("transfers", eval_ds.transfers_test, FEATURE_V2_FILES["transfers_test"], ["id_A", "id_B", "t_now_utc"]),
            ("sample_routes", eval_ds.sample_routes_test, FEATURE_V2_FILES["sample_routes_test"], ["itinerary_id", "leg_idx"]),
        ]:
            tf = pq.read_table(fn, columns=kcols)
            assert len(df_ev) == tf.num_rows, f"EvalDatasets.{name} len mismatch"
            for k in kcols:
                a = df_ev[k].to_numpy()
                b = tf[k].to_numpy(zero_copy_only=False)
                if a.dtype.kind == "M":
                    a, b = a.astype("datetime64[us]"), b.astype("datetime64[us]")
                elif a.dtype.kind == "f":
                    a, b = a.astype(np.float32), b.astype(np.float32)
                assert np.array_equal(a, b), f"EvalDatasets.{name} key mismatch on {k}"
        del eval_ds
        gc.collect()
    print(f"[iter5] Verified 1:1 alignment across all 6 Parquets (stage={model_families}) in {time.time() - t_al:.2f}s", flush=True)
    pa.default_memory_pool().release_unused()

    # 2. Load Train metadata + Val in float32 (stream Train feature subsets on demand to keep peak RSS <= 18 GiB)
    t_ld = time.time()
    snap_tr = pq.read_table(SNAPSHOT_V2_FILES["train"], columns=["service_date", "y_delay_min", "y_canceled", "train_sample_weight"])
    train_dates = snap_tr["service_date"].to_pandas().astype(str).to_numpy()
    y_delay_train = snap_tr["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32)
    y_canceled_train = snap_tr["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
    y_bin_train = delay_to_bin(y_delay_train)
    train_sample_weight = snap_tr["train_sample_weight"].to_numpy(zero_copy_only=False).astype(np.float32)
    del snap_tr
    is_reg_tr = pq.read_table(FEATURE_V2_FILES["train"], columns=["is_regional"])["is_regional"].to_numpy(zero_copy_only=False).astype(np.int8)
    n_train_rows = len(train_dates)

    X_val = _load_v2_float32_matrix(FEATURE_V2_FILES["val"], base_cols, nullable_cols, h_fv_cap=args.h_fv_cap)
    snap_va = pq.read_table(SNAPSHOT_V2_FILES["val"], columns=["service_date", "y_delay_min", "y_canceled"])
    val_dates = snap_va["service_date"].to_pandas().astype(str).to_numpy()
    y_delay_val = snap_va["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32)
    y_canceled_val = snap_va["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
    y_bin_val = delay_to_bin(y_delay_val)
    del snap_va
    pa.default_memory_pool().release_unused()
    gc.collect()

    use_cuda = _resolve_gbdt_cuda(getattr(args, "device", "auto"))
    use_blocked_cv = bool(getattr(args, "blocked_cv", False))
    md_p = float(getattr(args, "modality_dropout_p", 0.0))
    if md_p < 0.0 or md_p > 1.0:
        raise ValueError(f"--modality-dropout-p must be in [0.0, 1.0], got {md_p}")
    oof_folds_arg = int(getattr(args, "oof_folds", 0))
    n_oof_folds = oof_folds_arg if oof_folds_arg in (2, 3) else (3 if use_blocked_cv else 2)
    if n_oof_folds == 3:
        train_folds, train_is_es = build_blocked_3folds(train_dates, manifest_blocks=manifest.get("blocked_cv_3blocks"))
    else:
        train_folds, train_is_es = build_date_grouped_2folds(train_dates)
    assert set(train_dates[train_folds == 0]).isdisjoint(set(train_dates[train_folds == 1]))
    nc_tr = y_canceled_train == 0
    nc_va = y_canceled_val == 0
    print(
        f"[iter5] Loaded Train meta={n_train_rows:,} (nc={int(nc_tr.sum()):,}), Val={X_val.shape} (nc={int(nc_va.sum()):,}) "
        f"| use_cuda={use_cuda}, blocked_cv={use_blocked_cv}, oof_folds={n_oof_folds}, lgb_max_bin={args.lgb_max_bin}, "
        f"md_p={md_p}, stage={model_families} in {time.time() - t_ld:.2f}s",
        flush=True,
    )
    for f_id in range(n_oof_folds):
        m_f = train_folds == f_id
        m_es = (train_folds != f_id) & train_is_es
        print(
            f"[iter5] {n_oof_folds}-Fold Date-Grouped OOF Fold {f_id}: {int(m_f.sum()):,} rows, "
            f"{len(np.unique(train_dates[m_f]))} days | zero-Val-peek internal ES days={len(np.unique(train_dates[m_es]))}",
            flush=True,
        )

    # 3. Fast Val Ablation (1/4 Train subsample evaluated strictly on Val 1.45M)
    reg_idx_base = base_cols.index("is_regional")
    # On v4+ schema, wx_temp_c + ferien_pop_share + dow are gated specifically on RV while kept on FV
    rv_gated_cols = frozenset(manifest.get("rv_gated_cols", ()))
    is_v4_schema = _schema_major(manifest.get("schema_version", "2.0")) >= 4
    parts_dir = ITER5_MODEL_DIR / "_parts"
    ablation_cache_p = parts_dir / "ablation.json"
    if args.skip_ablation or is_v4_schema:
        drop_wx_temp = False
        use_sample_weight = True
        ablation_log: dict[str, Any] = {
            "skipped": True,
            "reason": "v4_plus_rv_gating" if is_v4_schema else "skip_ablation_flag",
            "drop_wx_temp_c": False,
            "rv_gated_cols": sorted(rv_gated_cols),
            "use_sample_weight": True,
        }
    elif model_families == "merge" and ablation_cache_p.exists():
        ablation_log = json.loads(ablation_cache_p.read_text(encoding="utf-8"))
        drop_wx_temp = bool(ablation_log["drop_wx_temp_c"])
        use_sample_weight = bool(ablation_log["use_sample_weight"])
    elif model_families == "gpu" and ablation_cache_p.exists():
        ablation_log = json.loads(ablation_cache_p.read_text(encoding="utf-8"))
        drop_wx_temp = bool(ablation_log["drop_wx_temp_c"])
        use_sample_weight = bool(ablation_log["use_sample_weight"])
    else:
        t_ab = time.time()
        nc_idx = np.where(nc_tr)[0]
        sub_idx = nc_idx[::4]
        sub_mask = np.zeros(n_train_rows, dtype=bool)
        sub_mask[sub_idx] = True
        X_sub = _load_v2_float32_matrix(
            FEATURE_V2_FILES["train"], base_cols, nullable_cols, h_fv_cap=args.h_fv_cap, row_mask=sub_mask
        )
        yb_sub = y_bin_train[sub_mask]
        w_sub_weighted = train_sample_weight[sub_mask]
        w_sub_uniform = np.ones(int(sub_mask.sum()), dtype=np.float32)

        X_va_nc = np.ascontiguousarray(X_val[nc_va])
        yd_va_nc = y_delay_val[nc_va]
        yb_va_nc = y_bin_val[nc_va]
        va_fv_nc = X_va_nc[:, reg_idx_base] == 0
        va_rv_nc = ~va_fv_nc

        cols_no_wx = [c for c in base_cols if c != "wx_temp_c"]
        keep_no_wx = np.array([c != "wx_temp_c" for c in base_cols], dtype=bool)

        def _run_ablation_probe(X_tr_p: np.ndarray, X_va_p: np.ndarray, col_list: list[str], w_p: np.ndarray, tag: str) -> dict[str, Any]:
            tp = time.time()
            cidx = [col_list.index(c) for c in ALL_CATEGORICAL_COLS if c in col_list]
            params = {
                "objective": "multiclass",
                "num_class": NUM_BINS,
                "metric": "multi_logloss",
                "learning_rate": 0.095,
                "num_leaves": 95,
                "min_data_in_leaf": 200,
                "cat_smooth": 50.0,
                "min_data_per_group": 200,
                "lambda_l2": 5.0,
                "feature_fraction": 0.7,
                "bagging_fraction": 0.75,
                "bagging_freq": 1,
                "max_bin": 255,
                "n_jobs": args.n_jobs,
                "seed": 42,
                "verbose": -1,
            }
            dtr_p = lgb.Dataset(X_tr_p, label=yb_sub, weight=w_p, categorical_feature=cidx, free_raw_data=True)
            dva_p = lgb.Dataset(X_va_p, label=yb_va_nc, categorical_feature=cidx, reference=dtr_p, free_raw_data=False)
            gbm_p = lgb.train(
                params,
                dtr_p,
                num_boost_round=85,
                valid_sets=[dva_p],
                valid_names=["val"],
                callbacks=[lgb.early_stopping(12, verbose=False)],
            )
            lgt_va = _predict_lgb_logits(gbm_p, X_va_p)
            pmf_va = apply_temperature_to_logits(lgt_va, 1.0)
            m = _eval_pmf_metrics(pmf_va, yd_va_nc, yb_va_nc)
            m["fv_crps_min"] = round(compute_pmf_crps(pmf_va[va_fv_nc], yd_va_nc[va_fv_nc]), 5)
            m["rv_crps_min"] = round(compute_pmf_crps(pmf_va[va_rv_nc], yd_va_nc[va_rv_nc]), 5)
            m["best_iter"] = int(gbm_p.best_iteration)
            m["seconds"] = round(time.time() - tp, 2)
            print(
                f"[iter5][ablation] {tag:<26s} | Val CRPS={m['crps_min']:.5f} (FV={m['fv_crps_min']:.5f}, RV={m['rv_crps_min']:.5f}) "
                f"LogLoss={m['logloss']:.5f} (iter={m['best_iter']}, {m['seconds']:.1f}s)",
                flush=True,
            )
            del dtr_p, dva_p, gbm_p, lgt_va, pmf_va
            gc.collect()
            return m

        print(f"[iter5][ablation] Running Val ablation on {int(sub_mask.sum()):,} (1/4) Train rows -> Val {len(yd_va_nc):,}...", flush=True)
        m_with_wx = _run_ablation_probe(X_sub, X_va_nc, base_cols, w_sub_weighted, "with_wx_temp_c+weighted")
        del X_sub, X_va_nc
        gc.collect()

        X_sub_no_wx = _load_v2_float32_matrix(
            FEATURE_V2_FILES["train"], cols_no_wx, nullable_cols, h_fv_cap=args.h_fv_cap, row_mask=sub_mask
        )
        X_va_nc_no_wx = np.ascontiguousarray(X_val[nc_va][:, keep_no_wx])
        m_drop_wx = _run_ablation_probe(X_sub_no_wx, X_va_nc_no_wx, cols_no_wx, w_sub_weighted, "drop_wx_temp_c+weighted")
        drop_wx_temp = bool(m_drop_wx["crps_min"] < m_with_wx["crps_min"])

        if drop_wx_temp:
            win_X_tr = X_sub_no_wx
            win_X_va = X_va_nc_no_wx
            win_cols = cols_no_wx
            win_m_weighted = m_drop_wx
        else:
            del X_sub_no_wx, X_va_nc_no_wx
            gc.collect()
            win_X_tr = _load_v2_float32_matrix(
                FEATURE_V2_FILES["train"], base_cols, nullable_cols, h_fv_cap=args.h_fv_cap, row_mask=sub_mask
            )
            win_X_va = np.ascontiguousarray(X_val[nc_va])
            win_cols = base_cols
            win_m_weighted = m_with_wx

        m_uniform = _run_ablation_probe(win_X_tr, win_X_va, win_cols, w_sub_uniform, "winner_wx+uniform_1.0")
        use_sample_weight = not bool(m_uniform["crps_min"] < win_m_weighted["crps_min"])
        ablation_log = {
            "n_subsample_rows": int(sub_mask.sum()),
            "with_wx_temp_c_weighted": m_with_wx,
            "drop_wx_temp_c_weighted": m_drop_wx,
            "drop_wx_temp_c": drop_wx_temp,
            "winner_wx_uniform_1.0": m_uniform,
            "use_sample_weight": use_sample_weight,
            "elapsed_seconds": round(time.time() - t_ab, 2),
        }
        del win_X_tr, win_X_va, w_sub_weighted, w_sub_uniform
        gc.collect()
        print(
            f"[iter5][ablation] COMMITTED: drop_wx_temp_c={drop_wx_temp}, use_sample_weight={use_sample_weight} "
            f"({ablation_log['elapsed_seconds']:.1f}s)",
            flush=True,
        )

    if drop_wx_temp:
        keep_mask = np.array([c != "wx_temp_c" for c in base_cols], dtype=bool)
        active_cols = [c for c in base_cols if c != "wx_temp_c"]
        X_val = np.ascontiguousarray(X_val[:, keep_mask])
        gc.collect()
    else:
        active_cols = list(base_cols)

    reg_idx = active_cols.index("is_regional")
    cat_cols = [c for c in ALL_CATEGORICAL_COLS if c in active_cols]
    cat_col_indices = [active_cols.index(c) for c in cat_cols]
    w_train = train_sample_weight if use_sample_weight else np.ones(n_train_rows, dtype=np.float32)

    ITER5_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ITER5_PREDS_DIR.mkdir(parents=True, exist_ok=True)
    parts_lgb_dir = parts_dir / "lgb"
    parts_gpu_dir = parts_dir / "gpu"
    parts_lgb_dir.mkdir(parents=True, exist_ok=True)
    parts_gpu_dir.mkdir(parents=True, exist_ok=True)
    if not ablation_cache_p.exists():
        tmp_ab = parts_dir / f".ablation.{os.getpid()}.tmp"
        tmp_ab.write_text(json.dumps(ablation_log, indent=2), encoding="utf-8")
        os.replace(tmp_ab, ablation_cache_p)

    fv_tr_all = is_reg_tr == 0
    fv_tr_nc = fv_tr_all & nc_tr
    fv_va_all = X_val[:, reg_idx] == 0
    fv_va_nc = fv_va_all & nc_va
    rv_tr_all = ~fv_tr_all
    assert int(fv_tr_all.sum()) > 0 and int(rv_tr_all.sum()) > 0, (
        f"[iter5] Degenerate train split missing FV or RV rows: fv={int(fv_tr_all.sum())}, rv={int(rv_tr_all.sum())}"
    )
    rv_tr_nc = rv_tr_all & nc_tr
    rv_va_all = ~fv_va_all
    rv_va_nc = rv_va_all & nc_va

    if rv_gated_cols:
        rv_active_cols = [c for c in active_cols if c not in rv_gated_cols]
        rv_col_mask: np.ndarray | None = np.array([c not in rv_gated_cols for c in active_cols], dtype=bool)
        rv_cat_indices = [rv_active_cols.index(c) for c in cat_cols if c in rv_active_cols]
        print(f"[iter5][RV] Gating out {sorted(rv_gated_cols)} -> {len(rv_active_cols)} RV features", flush=True)
    else:
        rv_active_cols = list(active_cols)
        rv_col_mask = None
        rv_cat_indices = list(cat_col_indices)

    def _run_lgb_family(X_val_mat: np.ndarray) -> None:
        print("\n[iter5][LGB] === Training CPU LightGBM Family (FV + RV + Cancel) ===", flush=True)
        # FV LGB
        X_fv_tr_all = _load_v2_float32_matrix(
            FEATURE_V2_FILES["train"], active_cols, nullable_cols, h_fv_cap=args.h_fv_cap, row_mask=fv_tr_all
        )
        fv_all_nc = nc_tr[fv_tr_all]
        X_fv_tr_nc = np.ascontiguousarray(X_fv_tr_all[fv_all_nc])
        yb_fv_tr_nc = y_bin_train[fv_tr_nc]
        w_fv_tr_nc = w_train[fv_tr_nc]
        folds_fv_tr_nc = train_folds[fv_tr_nc]
        es_fv_tr_nc = train_is_es[fv_tr_nc]
        X_fv_va_all = np.ascontiguousarray(X_val_mat[fv_va_all])
        X_fv_va_nc = np.ascontiguousarray(X_val_mat[fv_va_nc])
        yb_fv_va_nc = y_bin_val[fv_va_nc]

        fv_lgb_params = {
            "objective": "multiclass",
            "num_class": NUM_BINS,
            "metric": "multi_logloss",
            "learning_rate": args.fv_lgb_lr,
            "num_leaves": 95,
            "min_data_in_leaf": 200,
            "cat_smooth": 50.0,
            "min_data_per_group": 200,
            "lambda_l2": 5.0,
            "feature_fraction": 0.7,
            "bagging_fraction": 0.75,
            "bagging_freq": 1,
            "max_bin": args.lgb_max_bin,
            "n_jobs": args.n_jobs,
            "seed": 42,
            "verbose": -1,
        }
        t_fv_lgb_oof = time.time()
        oof_fv_lgb_logits = np.empty((int(fv_tr_all.sum()), NUM_BINS), dtype=np.float32)
        fv_all_folds = train_folds[fv_tr_all]
        fv_lgb_oof_iters: list[int] = []
        for f_id in range(n_oof_folds):
            tr_m = (folds_fv_tr_nc != f_id) & (~es_fv_tr_nc)
            es_m = (folds_fv_tr_nc != f_id) & es_fv_tr_nc
            va_m = fv_all_folds == f_id
            X_tr_f = apply_v6_tabular_modality_dropout(
                X_fv_tr_nc[tr_m], active_cols, nullable_cols, p=md_p, seed=42 + f_id, in_place=True
            )
            dtr_f = lgb.Dataset(X_tr_f, label=yb_fv_tr_nc[tr_m], weight=w_fv_tr_nc[tr_m], categorical_feature=cat_col_indices, free_raw_data=True)
            del X_tr_f
            des_f = lgb.Dataset(X_fv_tr_nc[es_m], label=yb_fv_tr_nc[es_m], weight=w_fv_tr_nc[es_m], categorical_feature=cat_col_indices, reference=dtr_f, free_raw_data=True)
            gbm_f = lgb.train(
                {**fv_lgb_params, "seed": 42 + f_id},
                dtr_f,
                num_boost_round=args.fv_lgb_rounds,
                valid_sets=[des_f],
                valid_names=["es"],
                callbacks=[lgb.early_stopping(25, verbose=False), lgb.log_evaluation(50), _lgb_time_cap_cb(args.fv_lgb_max_min * 30.0, eval_name="es")],
            )
            fv_lgb_oof_iters.append(int(gbm_f.best_iteration))
            X_fv_pred_f = np.ascontiguousarray(X_fv_tr_all[fv_all_folds == f_id])
            oof_fv_lgb_logits[va_m] = _predict_lgb_logits(gbm_f, X_fv_pred_f)
            print(f"[iter5][FV][lgb_oof] Fold {f_id}: best_iter={gbm_f.best_iteration}, pred_rows={int(va_m.sum()):,} (zero-Val-peek)", flush=True)
            del dtr_f, des_f, gbm_f, X_fv_pred_f
            gc.collect()
        fv_lgb_oof_s = round(time.time() - t_fv_lgb_oof, 2)
        del X_fv_tr_all
        gc.collect()

        t_fv_lgb = time.time()
        apply_v6_tabular_modality_dropout(X_fv_tr_nc, active_cols, nullable_cols, p=md_p, seed=1042, in_place=True)
        dtr_fv = lgb.Dataset(X_fv_tr_nc, label=yb_fv_tr_nc, weight=w_fv_tr_nc, categorical_feature=cat_col_indices, free_raw_data=True)
        dva_fv = lgb.Dataset(X_fv_va_nc, label=yb_fv_va_nc, categorical_feature=cat_col_indices, reference=dtr_fv, free_raw_data=False)
        fv_lgb = lgb.train(
            fv_lgb_params,
            dtr_fv,
            num_boost_round=args.fv_lgb_rounds,
            valid_sets=[dva_fv],
            valid_names=["val"],
            callbacks=[lgb.early_stopping(25, verbose=True), lgb.log_evaluation(50), _lgb_time_cap_cb(args.fv_lgb_max_min * 60.0)],
        )
        fv_lgb_s = round(time.time() - t_fv_lgb, 2)
        fv_lgb_best_iter = int(fv_lgb.best_iteration)
        fv_lgb.save_model(str(ITER5_MODEL_DIR / "fv_delay_lgbm.txt"), num_iteration=fv_lgb_best_iter)
        val_fv_lgb_logits = _predict_lgb_logits(fv_lgb, X_fv_va_all, num_iteration=fv_lgb_best_iter)
        fv_lgb_gains = sorted(
            [(active_cols[i], round(float(g), 2)) for i, g in enumerate(fv_lgb.feature_importance(importance_type="gain"))],
            key=lambda x: x[1],
            reverse=True,
        )[:25]
        np.save(parts_lgb_dir / "oof_fv_lgb_logits.npy", oof_fv_lgb_logits)
        np.save(parts_lgb_dir / "val_fv_lgb_logits.npy", val_fv_lgb_logits)
        del dtr_fv, dva_fv, fv_lgb, X_fv_tr_nc, X_fv_va_all, X_fv_va_nc, oof_fv_lgb_logits, val_fv_lgb_logits
        gc.collect()
        print(f"[iter5][FV][lgb] Saved fv_delay_lgbm.txt (best_iter={fv_lgb_best_iter}, {fv_lgb_s}s)", flush=True)

        # RV LGB
        X_rv_tr_all = _load_v2_float32_matrix(
            FEATURE_V2_FILES["train"], rv_active_cols, nullable_cols, h_fv_cap=args.h_fv_cap, row_mask=rv_tr_all
        )
        rv_all_nc = nc_tr[rv_tr_all]
        yb_rv_tr_all = y_bin_train[rv_tr_all]
        w_rv_tr_all = w_train[rv_tr_all]
        rv_all_folds = train_folds[rv_tr_all]
        rv_all_es = train_is_es[rv_tr_all]
        X_rv_va_all = np.ascontiguousarray(X_val_mat[rv_va_all][:, rv_col_mask] if rv_col_mask is not None else X_val_mat[rv_va_all])
        X_rv_va_nc = np.ascontiguousarray(X_val_mat[rv_va_nc][:, rv_col_mask] if rv_col_mask is not None else X_val_mat[rv_va_nc])
        yb_rv_va_nc = y_bin_val[rv_va_nc]

        rv_lgb_params = {
            "objective": "multiclass",
            "num_class": NUM_BINS,
            "metric": "multi_logloss",
            "learning_rate": args.rv_lgb_lr,
            "num_leaves": 111,
            "min_data_in_leaf": 250,
            "cat_smooth": 50.0,
            "min_data_per_group": 250,
            "lambda_l2": 5.0,
            "feature_fraction": 0.65,
            "bagging_fraction": 0.7,
            "bagging_freq": 1,
            "max_bin": args.lgb_max_bin,
            "n_jobs": args.n_jobs,
            "seed": 42,
            "verbose": -1,
        }
        t_rv_lgb_oof = time.time()
        oof_rv_lgb_logits = np.empty((len(X_rv_tr_all), NUM_BINS), dtype=np.float32)
        rv_lgb_oof_iters: list[int] = []
        for f_id in range(n_oof_folds):
            tr_m = rv_all_nc & (rv_all_folds != f_id) & (~rv_all_es)
            es_m = rv_all_nc & (rv_all_folds != f_id) & rv_all_es
            va_m = rv_all_folds == f_id
            X_tr_f = apply_v6_tabular_modality_dropout(
                X_rv_tr_all[tr_m], rv_active_cols, nullable_cols, p=md_p, seed=242 + f_id, in_place=True
            )
            dtr_f = lgb.Dataset(X_tr_f, label=yb_rv_tr_all[tr_m], weight=w_rv_tr_all[tr_m], categorical_feature=rv_cat_indices, free_raw_data=True)
            del X_tr_f
            des_f = lgb.Dataset(X_rv_tr_all[es_m], label=yb_rv_tr_all[es_m], weight=w_rv_tr_all[es_m], categorical_feature=rv_cat_indices, reference=dtr_f, free_raw_data=True)
            gbm_f = lgb.train(
                {**rv_lgb_params, "seed": 242 + f_id},
                dtr_f,
                num_boost_round=args.rv_lgb_rounds,
                valid_sets=[des_f],
                valid_names=["es"],
                callbacks=[lgb.early_stopping(25, verbose=False), lgb.log_evaluation(50), _lgb_time_cap_cb(args.rv_lgb_max_min * 30.0, eval_name="es")],
            )
            rv_lgb_oof_iters.append(int(gbm_f.best_iteration))
            oof_rv_lgb_logits[va_m] = _predict_lgb_logits(gbm_f, X_rv_tr_all[va_m])
            print(f"[iter5][RV][lgb_oof] Fold {f_id}: best_iter={gbm_f.best_iteration}, pred_rows={int(va_m.sum()):,} (zero-Val-peek)", flush=True)
            del dtr_f, des_f, gbm_f
            gc.collect()
        rv_lgb_oof_s = round(time.time() - t_rv_lgb_oof, 2)

        t_rv_lgb = time.time()
        X_rv_full = apply_v6_tabular_modality_dropout(
            X_rv_tr_all[rv_all_nc], rv_active_cols, nullable_cols, p=md_p, seed=1242, in_place=True
        )
        dtr_rv = lgb.Dataset(X_rv_full, label=yb_rv_tr_all[rv_all_nc], weight=w_rv_tr_all[rv_all_nc], categorical_feature=rv_cat_indices, free_raw_data=True)
        del X_rv_full
        dva_rv = lgb.Dataset(X_rv_va_nc, label=yb_rv_va_nc, categorical_feature=rv_cat_indices, reference=dtr_rv, free_raw_data=False)
        rv_lgb = lgb.train(
            rv_lgb_params,
            dtr_rv,
            num_boost_round=args.rv_lgb_rounds,
            valid_sets=[dva_rv],
            valid_names=["val"],
            callbacks=[lgb.early_stopping(25, verbose=True), lgb.log_evaluation(50), _lgb_time_cap_cb(args.rv_lgb_max_min * 60.0)],
        )
        rv_lgb_s = round(time.time() - t_rv_lgb, 2)
        rv_lgb_best_iter = int(rv_lgb.best_iteration)
        rv_lgb.save_model(str(ITER5_MODEL_DIR / "rv_delay_lgbm.txt"), num_iteration=rv_lgb_best_iter)
        val_rv_lgb_logits = _predict_lgb_logits(rv_lgb, X_rv_va_all, num_iteration=rv_lgb_best_iter)
        rv_lgb_gains = sorted(
            [(rv_active_cols[i], round(float(g), 2)) for i, g in enumerate(rv_lgb.feature_importance(importance_type="gain"))],
            key=lambda x: x[1],
            reverse=True,
        )[:25]
        np.save(parts_lgb_dir / "oof_rv_lgb_logits.npy", oof_rv_lgb_logits)
        np.save(parts_lgb_dir / "val_rv_lgb_logits.npy", val_rv_lgb_logits)
        del X_rv_tr_all, dtr_rv, dva_rv, rv_lgb, X_rv_va_all, X_rv_va_nc, oof_rv_lgb_logits, val_rv_lgb_logits
        gc.collect()
        print(f"[iter5][RV][lgb] Saved rv_delay_lgbm.txt (best_iter={rv_lgb_best_iter}, {rv_lgb_s}s)", flush=True)

        # Cancel LGB
        X_train = _load_v2_float32_matrix(FEATURE_V2_FILES["train"], active_cols, nullable_cols, h_fv_cap=args.h_fv_cap)
        yc_tr_i = y_canceled_train.astype(np.int32)
        yc_va_i = y_canceled_val.astype(np.int32)
        c_lgb_params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.06,
            "num_leaves": 63,
            "min_data_in_leaf": 200,
            "cat_smooth": 50.0,
            "min_data_per_group": 200,
            "lambda_l2": 5.0,
            "feature_fraction": 0.7,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "max_bin": args.lgb_max_bin,
            "n_jobs": args.n_jobs,
            "seed": 42,
            "verbose": -1,
        }
        t_clgb = time.time()
        oof_c_lgb = np.empty(len(X_train), dtype=np.float32)
        c_lgb_oof_iters: list[int] = []
        for f_id in range(n_oof_folds):
            tr_m = (train_folds != f_id) & (~train_is_es)
            es_m = (train_folds != f_id) & train_is_es
            va_m = train_folds == f_id
            X_tr_f = apply_v6_tabular_modality_dropout(
                X_train[tr_m], active_cols, nullable_cols, p=md_p, seed=342 + f_id, in_place=True
            )
            dtr_c = lgb.Dataset(X_tr_f, label=yc_tr_i[tr_m], weight=w_train[tr_m], categorical_feature=cat_col_indices, free_raw_data=True)
            del X_tr_f
            des_c = lgb.Dataset(X_train[es_m], label=yc_tr_i[es_m], weight=w_train[es_m], categorical_feature=cat_col_indices, reference=dtr_c, free_raw_data=True)
            mc_f = lgb.train(
                {**c_lgb_params, "seed": 42 + f_id},
                dtr_c,
                num_boost_round=args.cancel_lgb_rounds,
                valid_sets=[des_c],
                valid_names=["es"],
                callbacks=[lgb.early_stopping(25, verbose=False), lgb.log_evaluation(50), _lgb_time_cap_cb(args.cancel_lgb_max_min * 30.0, eval_name="es")],
            )
            c_lgb_oof_iters.append(int(mc_f.best_iteration))
            oof_c_lgb[va_m] = _predict_lgb_binary_logits(mc_f, X_train[va_m])
            del dtr_c, des_c, mc_f
            gc.collect()

        apply_v6_tabular_modality_dropout(X_train, active_cols, nullable_cols, p=md_p, seed=1342, in_place=True)
        dtr_c_all = lgb.Dataset(X_train, label=yc_tr_i, weight=w_train, categorical_feature=cat_col_indices, free_raw_data=True)
        dva_c_all = lgb.Dataset(X_val_mat, label=yc_va_i, categorical_feature=cat_col_indices, reference=dtr_c_all, free_raw_data=False)
        c_lgb = lgb.train(
            c_lgb_params,
            dtr_c_all,
            num_boost_round=args.cancel_lgb_rounds,
            valid_sets=[dva_c_all],
            valid_names=["val"],
            callbacks=[lgb.early_stopping(25, verbose=True), lgb.log_evaluation(50), _lgb_time_cap_cb(args.cancel_lgb_max_min * 60.0)],
        )
        c_lgb_best_iter = int(c_lgb.best_iteration)
        c_lgb.save_model(str(ITER5_MODEL_DIR / "cancel_lgbm.txt"), num_iteration=c_lgb_best_iter)
        z_val_c_lgb = _predict_lgb_binary_logits(c_lgb, X_val_mat, num_iteration=c_lgb_best_iter)
        c_lgb_s = round(time.time() - t_clgb, 2)
        np.save(parts_lgb_dir / "oof_c_lgb.npy", oof_c_lgb)
        np.save(parts_lgb_dir / "z_val_c_lgb.npy", z_val_c_lgb)
        del X_train, dtr_c_all, dva_c_all, c_lgb, oof_c_lgb, z_val_c_lgb
        gc.collect()
        print(f"[iter5][cancel][lgb] best_iter={c_lgb_best_iter}, oof_iters={c_lgb_oof_iters} ({c_lgb_s}s)", flush=True)

        lgb_meta = {
            "modality_dropout_p": md_p,
            "fv_lgb_best_iter": fv_lgb_best_iter,
            "fv_lgb_oof_iters": fv_lgb_oof_iters,
            "fv_lgb_s": fv_lgb_s,
            "fv_lgb_oof_s": fv_lgb_oof_s,
            "fv_lgb_gains": fv_lgb_gains,
            "rv_lgb_best_iter": rv_lgb_best_iter,
            "rv_lgb_oof_iters": rv_lgb_oof_iters,
            "rv_lgb_s": rv_lgb_s,
            "rv_lgb_oof_s": rv_lgb_oof_s,
            "rv_lgb_gains": rv_lgb_gains,
            "c_lgb_best_iter": c_lgb_best_iter,
            "c_lgb_oof_iters": c_lgb_oof_iters,
            "c_lgb_s": c_lgb_s,
        }
        (parts_lgb_dir / "lgb_meta.json").write_text(json.dumps(lgb_meta, indent=2), encoding="utf-8")

    def _run_gpu_family(X_val_mat: np.ndarray) -> None:
        gpu_nthread = min(4, args.n_jobs) if (use_cuda and model_families == "all") else args.n_jobs
        print(f"\n[iter5][GPU] === Training CUDA XGBoost + CatBoost Family (use_cuda={use_cuda}, nthread={gpu_nthread}) ===", flush=True)
        # FV XGB + CB
        X_fv_tr_all = _load_v2_float32_matrix(
            FEATURE_V2_FILES["train"], active_cols, nullable_cols, h_fv_cap=args.h_fv_cap, row_mask=fv_tr_all
        )
        fv_all_nc = nc_tr[fv_tr_all]
        X_fv_tr_nc = np.ascontiguousarray(X_fv_tr_all[fv_all_nc])
        yb_fv_tr_nc = y_bin_train[fv_tr_nc]
        w_fv_tr_nc = w_train[fv_tr_nc]
        folds_fv_tr_nc = train_folds[fv_tr_nc]
        es_fv_tr_nc = train_is_es[fv_tr_nc]
        X_fv_va_all = np.ascontiguousarray(X_val_mat[fv_va_all])
        X_fv_va_nc = np.ascontiguousarray(X_val_mat[fv_va_nc])
        yb_fv_va_nc = y_bin_val[fv_va_nc]
        fv_all_folds = train_folds[fv_tr_all]

        fv_xgb_params = {
            "objective": "multi:softprob",
            "num_class": NUM_BINS,
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "max_bin": 255,
            "max_depth": 7,
            "learning_rate": args.fv_xgb_lr,
            "subsample": 0.75,
            "colsample_bytree": 0.7,
            "reg_lambda": 5.0,
            "min_child_weight": 200.0,
            "nthread": gpu_nthread,
            "seed": 42,
        }
        if use_cuda:
            fv_xgb_params["device"] = "cuda"
        t_fv_xgb_oof = time.time()
        oof_fv_xgb_logits = np.empty((int(fv_tr_all.sum()), NUM_BINS), dtype=np.float32)
        fv_xgb_oof_iters: list[int] = []
        for f_id in range(n_oof_folds):
            tr_m = (folds_fv_tr_nc != f_id) & (~es_fv_tr_nc)
            es_m = (folds_fv_tr_nc != f_id) & es_fv_tr_nc
            va_m = fv_all_folds == f_id
            X_tr_f = apply_v6_tabular_modality_dropout(
                X_fv_tr_nc[tr_m], active_cols, nullable_cols, p=md_p, seed=142 + f_id, in_place=True
            )
            dx_tr = xgb.QuantileDMatrix(X_tr_f, label=yb_fv_tr_nc[tr_m], weight=w_fv_tr_nc[tr_m], missing=np.nan, max_bin=255)
            del X_tr_f
            dx_es = xgb.QuantileDMatrix(X_fv_tr_nc[es_m], label=yb_fv_tr_nc[es_m], weight=w_fv_tr_nc[es_m], ref=dx_tr, missing=np.nan, max_bin=255)
            bst_f = xgb.train(
                {**fv_xgb_params, "seed": 142 + f_id},
                dx_tr,
                num_boost_round=args.fv_xgb_rounds,
                evals=[(dx_es, "es")],
                early_stopping_rounds=20,
                callbacks=[_XgbTimeCapCallback(args.fv_xgb_max_min * 30.0)],
                verbose_eval=50,
            )
            fv_xgb_oof_iters.append(int(bst_f.best_iteration) + 1)
            X_fv_pred_f = np.ascontiguousarray(X_fv_tr_all[fv_all_folds == f_id])
            oof_fv_xgb_logits[va_m] = _predict_xgb_logits(bst_f, X_fv_pred_f)
            print(f"[iter5][FV][xgb_oof] Fold {f_id}: best_iter={int(bst_f.best_iteration)+1}, pred_rows={int(va_m.sum()):,} (zero-Val-peek)", flush=True)
            del dx_tr, dx_es, bst_f, X_fv_pred_f
            gc.collect()
        fv_xgb_oof_s = round(time.time() - t_fv_xgb_oof, 2)
        del X_fv_tr_all
        gc.collect()

        t_fv_xgb = time.time()
        apply_v6_tabular_modality_dropout(X_fv_tr_nc, active_cols, nullable_cols, p=md_p, seed=1142, in_place=True)
        dx_fv_tr = xgb.QuantileDMatrix(X_fv_tr_nc, label=yb_fv_tr_nc, weight=w_fv_tr_nc, missing=np.nan, max_bin=255)
        dx_fv_va = xgb.QuantileDMatrix(X_fv_va_nc, label=yb_fv_va_nc, ref=dx_fv_tr, missing=np.nan, max_bin=255)
        fv_xgb = xgb.train(
            fv_xgb_params,
            dx_fv_tr,
            num_boost_round=args.fv_xgb_rounds,
            evals=[(dx_fv_va, "val")],
            early_stopping_rounds=20,
            callbacks=[_XgbTimeCapCallback(args.fv_xgb_max_min * 60.0)],
            verbose_eval=50,
        )
        fv_xgb_s = round(time.time() - t_fv_xgb, 2)
        fv_xgb_best_iter = int(fv_xgb.best_iteration) + 1
        fv_xgb.save_model(str(ITER5_MODEL_DIR / "fv_delay_xgb.ubj"))
        val_fv_xgb_logits = _predict_xgb_logits(fv_xgb, X_fv_va_all)
        del dx_fv_tr, dx_fv_va, fv_xgb
        gc.collect()
        print(f"[iter5][FV][xgb] Saved fv_delay_xgb.ubj (best_iter={fv_xgb_best_iter}, {fv_xgb_s}s)", flush=True)

        # FV CatBoost
        t_cb_bench = time.time()
        n_cb_b = min(500_000, len(X_fv_tr_nc))
        cb_bench_kw = {
            "iterations": 50,
            "depth": 6,
            "learning_rate": args.fv_cb_lr,
            "loss_function": "MultiClass",
            "classes_count": NUM_BINS,
            "border_count": 128,
            "rsm": 0.7,
            "bootstrap_type": "Bernoulli",
            "subsample": 0.65,
            "thread_count": gpu_nthread,
            "random_seed": 42,
            "allow_writing_files": False,
            "verbose": 0,
        }
        cb_bench = _fit_catboost_safe(
            cb_bench_kw,
            X_fv_tr_nc[:n_cb_b],
            yb_fv_tr_nc[:n_cb_b],
            use_gpu=use_cuda,
            sample_weight=w_fv_tr_nc[:n_cb_b],
        )
        cb_bench_50r_s = time.time() - t_cb_bench
        del cb_bench
        sec_per_iter_full = (cb_bench_50r_s / 50.0) * (len(X_fv_tr_nc) / max(1, n_cb_b))
        cb_iters_cap = min(args.fv_cb_rounds, max(60, int((args.fv_cb_max_min * 60.0) / max(0.1, sec_per_iter_full))))
        print(
            f"[iter5][FV][cb_bench] 50r on {n_cb_b:,} rows: {cb_bench_50r_s:.2f}s "
            f"(est {sec_per_iter_full:.2f}s/iter full) -> capped iterations={cb_iters_cap} (budget <= {args.fv_cb_max_min:.1f}m)",
            flush=True,
        )

        t_fv_cb = time.time()
        fv_cb_kw = {
            "iterations": cb_iters_cap,
            "depth": 6,
            "learning_rate": args.fv_cb_lr,
            "l2_leaf_reg": 5.0,
            "loss_function": "MultiClass",
            "classes_count": NUM_BINS,
            "eval_metric": "MultiClass",
            "border_count": 128,
            "rsm": 0.7,
            "bootstrap_type": "Bernoulli",
            "subsample": 0.65,
            "thread_count": gpu_nthread,
            "random_seed": 42,
            "allow_writing_files": False,
            "verbose": 50,
        }
        fv_cb = _fit_catboost_safe(
            fv_cb_kw,
            X_fv_tr_nc,
            yb_fv_tr_nc,
            use_gpu=use_cuda,
            sample_weight=w_fv_tr_nc,
            eval_set=(X_fv_va_nc, yb_fv_va_nc),
            early_stopping_rounds=25,
            verbose=50,
        )
        fv_cb_s = round(time.time() - t_fv_cb, 2)
        fv_cb_best_iter = int(fv_cb.get_best_iteration())
        fv_cb.save_model(str(ITER5_MODEL_DIR / "fv_delay_catboost.cbm"))
        val_fv_cb_logits = _predict_cb_multiclass_logits(fv_cb, X_fv_va_all)
        np.save(parts_gpu_dir / "oof_fv_xgb_logits.npy", oof_fv_xgb_logits)
        np.save(parts_gpu_dir / "val_fv_xgb_logits.npy", val_fv_xgb_logits)
        np.save(parts_gpu_dir / "val_fv_cb_logits.npy", val_fv_cb_logits)
        del fv_cb, X_fv_tr_nc, yb_fv_tr_nc, w_fv_tr_nc, folds_fv_tr_nc, es_fv_tr_nc, X_fv_va_all, X_fv_va_nc, yb_fv_va_nc
        del oof_fv_xgb_logits, val_fv_xgb_logits, val_fv_cb_logits
        gc.collect()
        print(f"[iter5][FV][cb] Saved fv_delay_catboost.cbm (best_iter={fv_cb_best_iter}, {fv_cb_s}s)", flush=True)

        # RV XGB
        X_rv_tr_all = _load_v2_float32_matrix(
            FEATURE_V2_FILES["train"], rv_active_cols, nullable_cols, h_fv_cap=args.h_fv_cap, row_mask=rv_tr_all
        )
        rv_all_nc = nc_tr[rv_tr_all]
        yb_rv_tr_all = y_bin_train[rv_tr_all]
        w_rv_tr_all = w_train[rv_tr_all]
        rv_all_folds = train_folds[rv_tr_all]
        rv_all_es = train_is_es[rv_tr_all]
        X_rv_va_all = np.ascontiguousarray(X_val_mat[rv_va_all][:, rv_col_mask] if rv_col_mask is not None else X_val_mat[rv_va_all])
        X_rv_va_nc = np.ascontiguousarray(X_val_mat[rv_va_nc][:, rv_col_mask] if rv_col_mask is not None else X_val_mat[rv_va_nc])
        yb_rv_va_nc = y_bin_val[rv_va_nc]

        rv_xgb_params = {
            "objective": "multi:softprob",
            "num_class": NUM_BINS,
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "max_bin": 255,
            "max_depth": 7,
            "learning_rate": args.rv_xgb_lr,
            "subsample": 0.7,
            "colsample_bytree": 0.65,
            "reg_lambda": 5.0,
            "min_child_weight": 250.0,
            "nthread": gpu_nthread,
            "seed": 42,
        }
        if use_cuda:
            rv_xgb_params["device"] = "cuda"
        t_rv_xgb_oof = time.time()
        oof_rv_xgb_logits = np.empty((len(X_rv_tr_all), NUM_BINS), dtype=np.float32)
        rv_xgb_oof_iters: list[int] = []
        for f_id in range(n_oof_folds):
            tr_m = rv_all_nc & (rv_all_folds != f_id) & (~rv_all_es)
            es_m = rv_all_nc & (rv_all_folds != f_id) & rv_all_es
            va_m = rv_all_folds == f_id
            X_tr_f = apply_v6_tabular_modality_dropout(
                X_rv_tr_all[tr_m], rv_active_cols, nullable_cols, p=md_p, seed=342 + f_id, in_place=True
            )
            dx_tr = xgb.QuantileDMatrix(X_tr_f, label=yb_rv_tr_all[tr_m], weight=w_rv_tr_all[tr_m], missing=np.nan, max_bin=255)
            del X_tr_f
            dx_es = xgb.QuantileDMatrix(X_rv_tr_all[es_m], label=yb_rv_tr_all[es_m], weight=w_rv_tr_all[es_m], ref=dx_tr, missing=np.nan, max_bin=255)
            bst_f = xgb.train(
                {**rv_xgb_params, "seed": 342 + f_id},
                dx_tr,
                num_boost_round=args.rv_xgb_rounds,
                evals=[(dx_es, "es")],
                early_stopping_rounds=20,
                callbacks=[_XgbTimeCapCallback(args.rv_xgb_max_min * 30.0)],
                verbose_eval=50,
            )
            rv_xgb_oof_iters.append(int(bst_f.best_iteration) + 1)
            oof_rv_xgb_logits[va_m] = _predict_xgb_logits(bst_f, X_rv_tr_all[va_m])
            print(f"[iter5][RV][xgb_oof] Fold {f_id}: best_iter={int(bst_f.best_iteration)+1}, pred_rows={int(va_m.sum()):,} (zero-Val-peek)", flush=True)
            del dx_tr, dx_es, bst_f
            gc.collect()
        rv_xgb_oof_s = round(time.time() - t_rv_xgb_oof, 2)

        t_rv_xgb = time.time()
        X_rv_full = apply_v6_tabular_modality_dropout(
            X_rv_tr_all[rv_all_nc], rv_active_cols, nullable_cols, p=md_p, seed=1342, in_place=True
        )
        dx_rv_tr = xgb.QuantileDMatrix(X_rv_full, label=yb_rv_tr_all[rv_all_nc], weight=w_rv_tr_all[rv_all_nc], missing=np.nan, max_bin=255)
        del X_rv_full, X_rv_tr_all, yb_rv_tr_all, w_rv_tr_all, rv_all_nc, rv_all_folds, rv_all_es
        gc.collect()
        dx_rv_va = xgb.QuantileDMatrix(X_rv_va_nc, label=yb_rv_va_nc, ref=dx_rv_tr, missing=np.nan, max_bin=255)
        rv_xgb = xgb.train(
            rv_xgb_params,
            dx_rv_tr,
            num_boost_round=args.rv_xgb_rounds,
            evals=[(dx_rv_va, "val")],
            early_stopping_rounds=20,
            callbacks=[_XgbTimeCapCallback(args.rv_xgb_max_min * 60.0)],
            verbose_eval=50,
        )
        rv_xgb_s = round(time.time() - t_rv_xgb, 2)
        rv_xgb_best_iter = int(rv_xgb.best_iteration) + 1
        rv_xgb.save_model(str(ITER5_MODEL_DIR / "rv_delay_xgb.ubj"))
        val_rv_xgb_logits = _predict_xgb_logits(rv_xgb, X_rv_va_all)
        np.save(parts_gpu_dir / "oof_rv_xgb_logits.npy", oof_rv_xgb_logits)
        np.save(parts_gpu_dir / "val_rv_xgb_logits.npy", val_rv_xgb_logits)
        del dx_rv_tr, dx_rv_va, rv_xgb, X_rv_va_all, X_rv_va_nc, yb_rv_va_nc, oof_rv_xgb_logits, val_rv_xgb_logits
        gc.collect()
        print(f"[iter5][RV][xgb] Saved rv_delay_xgb.ubj (best_iter={rv_xgb_best_iter}, {rv_xgb_s}s)", flush=True)

        # Cancel XGB + CB
        X_train = _load_v2_float32_matrix(FEATURE_V2_FILES["train"], active_cols, nullable_cols, h_fv_cap=args.h_fv_cap)
        yc_tr_i = y_canceled_train.astype(np.int32)
        yc_va_i = y_canceled_val.astype(np.int32)

        c_xgb_params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "max_bin": 255,
            "max_depth": 6,
            "learning_rate": 0.06,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "reg_lambda": 5.0,
            "min_child_weight": 200.0,
            "nthread": gpu_nthread,
            "seed": 42,
        }
        if use_cuda:
            c_xgb_params["device"] = "cuda"
        t_cxgb = time.time()
        oof_c_xgb = np.empty(len(X_train), dtype=np.float32)
        c_xgb_oof_iters: list[int] = []
        for f_id in range(n_oof_folds):
            tr_m = (train_folds != f_id) & (~train_is_es)
            es_m = (train_folds != f_id) & train_is_es
            va_m = train_folds == f_id
            X_tr_f = apply_v6_tabular_modality_dropout(
                X_train[tr_m], active_cols, nullable_cols, p=md_p, seed=442 + f_id, in_place=True
            )
            dx_c_tr = xgb.QuantileDMatrix(X_tr_f, label=yc_tr_i[tr_m], weight=w_train[tr_m], missing=np.nan, max_bin=255)
            del X_tr_f
            dx_c_es = xgb.QuantileDMatrix(X_train[es_m], label=yc_tr_i[es_m], weight=w_train[es_m], ref=dx_c_tr, missing=np.nan, max_bin=255)
            xc_f = xgb.train(
                {**c_xgb_params, "seed": 142 + f_id},
                dx_c_tr,
                num_boost_round=args.cancel_xgb_rounds,
                evals=[(dx_c_es, "es")],
                early_stopping_rounds=25,
                callbacks=[_XgbTimeCapCallback(args.cancel_xgb_max_min * 30.0)],
                verbose_eval=50,
            )
            c_xgb_oof_iters.append(int(xc_f.best_iteration) + 1)
            oof_c_xgb[va_m] = _predict_xgb_binary_logits(xc_f, X_train[va_m])
            del dx_c_tr, dx_c_es, xc_f
            gc.collect()

        if md_p > 0.0:
            md_null_idx_c, md_zero_idx_c = resolve_tabular_modality_dropout_indices(active_cols, nullable_cols)

            class _ChunkCancelXgbIter(xgb.DataIter):
                def __init__(
                    self,
                    X_src: np.ndarray,
                    y_src: np.ndarray,
                    w_src: np.ndarray,
                    chunk_rows: int = 400_000,
                ) -> None:
                    super().__init__()
                    self._X = X_src
                    self._y = y_src
                    self._w = w_src
                    self._chunk = chunk_rows
                    self._pos = 0
                    self._rng = np.random.default_rng(1442)

                def next(self, input_data: Any) -> int:
                    if self._pos >= len(self._X):
                        return 0
                    end = min(len(self._X), self._pos + self._chunk)
                    x_b = np.array(self._X[self._pos : end], copy=True)
                    if md_null_idx_c or md_zero_idx_c:
                        drop_rows = self._rng.random(len(x_b)) < md_p
                        if np.any(drop_rows):
                            for j in md_null_idx_c:
                                x_b[drop_rows, j] = np.nan
                            for j in md_zero_idx_c:
                                x_b[drop_rows, j] = 0.0
                    y_b = self._y[self._pos : end]
                    w_b = self._w[self._pos : end]
                    self._pos = end
                    input_data(data=x_b, label=y_b, weight=w_b)
                    return 1

                def reset(self) -> None:
                    self._pos = 0
                    self._rng = np.random.default_rng(1442)

            dx_c_all = xgb.QuantileDMatrix(
                _ChunkCancelXgbIter(X_train, yc_tr_i, w_train), missing=np.nan, max_bin=255
            )
        else:
            dx_c_all = xgb.QuantileDMatrix(X_train, label=yc_tr_i, weight=w_train, missing=np.nan, max_bin=255)
        dx_c_va = xgb.QuantileDMatrix(X_val_mat, label=yc_va_i, ref=dx_c_all, missing=np.nan, max_bin=255)
        c_xgb = xgb.train(
            c_xgb_params,
            dx_c_all,
            num_boost_round=args.cancel_xgb_rounds,
            evals=[(dx_c_va, "val")],
            early_stopping_rounds=25,
            callbacks=[_XgbTimeCapCallback(args.cancel_xgb_max_min * 60.0)],
            verbose_eval=50,
        )
        c_xgb_best_iter = int(c_xgb.best_iteration) + 1
        c_xgb.save_model(str(ITER5_MODEL_DIR / "cancel_xgb.ubj"))
        z_val_c_xgb = _predict_xgb_binary_logits(c_xgb, X_val_mat)
        c_xgb_s = round(time.time() - t_cxgb, 2)
        np.save(parts_gpu_dir / "oof_c_xgb.npy", oof_c_xgb)
        np.save(parts_gpu_dir / "z_val_c_xgb.npy", z_val_c_xgb)
        del dx_c_all, dx_c_va, c_xgb, oof_c_xgb, z_val_c_xgb
        gc.collect()
        print(f"[iter5][cancel][xgb] best_iter={c_xgb_best_iter}, oof_iters={c_xgb_oof_iters} ({c_xgb_s}s)", flush=True)

        # Cancel CatBoost
        t_ccb = time.time()
        t_ccb_bench = time.time()
        n_ccb_b = min(1_000_000, n_train_rows)
        df_ccb_b = _to_catboost_df(X_train[:n_ccb_b], active_cols, cat_cols)
        cb_c_bench = _fit_catboost_safe(
            {
                "iterations": 30,
                "depth": 6,
                "learning_rate": 0.08,
                "l2_leaf_reg": 5.0,
                "border_count": 128,
                "rsm": 0.7,
                "loss_function": "Logloss",
                "cat_features": cat_cols,
                "thread_count": gpu_nthread,
                "random_seed": 42,
                "allow_writing_files": False,
                "verbose": 0,
            },
            df_ccb_b,
            yc_tr_i[:n_ccb_b],
            use_gpu=use_cuda,
            sample_weight=w_train[:n_ccb_b],
        )
        ccb_bench_s = time.time() - t_ccb_bench
        del df_ccb_b, cb_c_bench
        ccb_sec_per_iter = (ccb_bench_s / 30.0) * (n_train_rows / max(1, n_ccb_b))
        ccb_full_cap = min(args.cancel_cb_rounds, max(60, int((args.cancel_cb_max_min * 60.0) / max(0.1, ccb_sec_per_iter))))
        oof_cb_max_iters = min(args.cancel_cb_rounds, 220, max(50, int((args.cancel_cb_max_min * 30.0) / max(0.05, ccb_sec_per_iter * 0.45))))
        print(f"[iter5][cancel][cb_bench] 30r on {n_ccb_b:,}: {ccb_bench_s:.2f}s -> full_cap={ccb_full_cap}, oof_cap={oof_cb_max_iters}", flush=True)

        df_can_va = _to_catboost_df(X_val_mat, active_cols, cat_cols)
        oof_c_cb = np.empty(n_train_rows, dtype=np.float32)
        c_cb_oof_iters: list[int] = []
        for f_id in range(n_oof_folds):
            tr_m = (train_folds != f_id) & (~train_is_es)
            es_m = (train_folds != f_id) & train_is_es
            va_m = train_folds == f_id
            X_tr_f = apply_v6_tabular_modality_dropout(
                X_train[tr_m], active_cols, nullable_cols, p=md_p, seed=542 + f_id, in_place=True
            )
            df_tr_f = _to_catboost_df(X_tr_f, active_cols, cat_cols)
            del X_tr_f
            df_es_f = _to_catboost_df(X_train[es_m], active_cols, cat_cols)
            cb_f = _fit_catboost_safe(
                {
                    "iterations": oof_cb_max_iters,
                    "depth": 6,
                    "learning_rate": 0.08,
                    "l2_leaf_reg": 5.0,
                    "border_count": 128,
                    "rsm": 0.7,
                    "loss_function": "Logloss",
                    "eval_metric": "Logloss",
                    "cat_features": cat_cols,
                    "thread_count": gpu_nthread,
                    "random_seed": 42 + f_id,
                    "allow_writing_files": False,
                    "verbose": 50,
                },
                df_tr_f,
                yc_tr_i[tr_m],
                use_gpu=use_cuda,
                sample_weight=w_train[tr_m],
                eval_set=(df_es_f, yc_tr_i[es_m]),
                early_stopping_rounds=25,
                verbose=50,
            )
            c_cb_oof_iters.append(int(cb_f.get_best_iteration()))
            oof_c_cb[va_m] = _predict_cb_binary_logits(cb_f, X_train[va_m], active_cols, cat_cols)
            del df_tr_f, df_es_f, cb_f
            gc.collect()

        apply_v6_tabular_modality_dropout(X_train, active_cols, nullable_cols, p=md_p, seed=1542, in_place=True)
        df_can_tr = _to_catboost_df(X_train, active_cols, cat_cols)
        del X_train
        gc.collect()
        c_cb = _fit_catboost_safe(
            {
                "iterations": ccb_full_cap,
                "depth": 6,
                "learning_rate": 0.08,
                "l2_leaf_reg": 5.0,
                "border_count": 128,
                "rsm": 0.7,
                "loss_function": "Logloss",
                "eval_metric": "Logloss",
                "cat_features": cat_cols,
                "thread_count": gpu_nthread,
                "random_seed": 42,
                "allow_writing_files": False,
                "verbose": 50,
            },
            df_can_tr,
            yc_tr_i,
            use_gpu=use_cuda,
            sample_weight=w_train,
            eval_set=(df_can_va, yc_va_i),
            early_stopping_rounds=25,
            verbose=50,
        )
        c_cb_best_iter = int(c_cb.get_best_iteration())
        c_cb.save_model(str(ITER5_MODEL_DIR / "cancel_catboost.cbm"))
        probs_va_cb = np.clip(c_cb.predict_proba(df_can_va)[:, 1], 1e-6, 1.0 - 1e-6)
        z_val_c_cb = _logit_np(probs_va_cb).astype(np.float32)
        c_cb_s = round(time.time() - t_ccb, 2)
        np.save(parts_gpu_dir / "oof_c_cb.npy", oof_c_cb)
        np.save(parts_gpu_dir / "z_val_c_cb.npy", z_val_c_cb)
        del df_can_tr, df_can_va, c_cb, oof_c_cb, z_val_c_cb
        gc.collect()
        print(f"[iter5][cancel][cb] best_iter={c_cb_best_iter}, oof_iters={c_cb_oof_iters} ({c_cb_s}s)", flush=True)

        gpu_meta = {
            "modality_dropout_p": md_p,
            "fv_xgb_best_iter": fv_xgb_best_iter,
            "fv_xgb_oof_iters": fv_xgb_oof_iters,
            "fv_xgb_s": fv_xgb_s,
            "fv_xgb_oof_s": fv_xgb_oof_s,
            "cb_bench_50r_s": round(cb_bench_50r_s, 2),
            "cb_iters_cap": cb_iters_cap,
            "fv_cb_best_iter": fv_cb_best_iter,
            "fv_cb_s": fv_cb_s,
            "rv_xgb_best_iter": rv_xgb_best_iter,
            "rv_xgb_oof_iters": rv_xgb_oof_iters,
            "rv_xgb_s": rv_xgb_s,
            "rv_xgb_oof_s": rv_xgb_oof_s,
            "c_xgb_best_iter": c_xgb_best_iter,
            "c_xgb_oof_iters": c_xgb_oof_iters,
            "c_xgb_s": c_xgb_s,
            "c_cb_best_iter": c_cb_best_iter,
            "c_cb_oof_iters": c_cb_oof_iters,
            "c_cb_s": c_cb_s,
        }
        (parts_gpu_dir / "gpu_meta.json").write_text(json.dumps(gpu_meta, indent=2), encoding="utf-8")

    if model_families == "lgb":
        _run_lgb_family(X_val)
        print(f"[iter5] LGB family stage complete in {round(time.time() - t_all, 2)}s!", flush=True)
        return
    if model_families == "gpu":
        _run_gpu_family(X_val)
        print(f"[iter5] GPU family stage complete in {round(time.time() - t_all, 2)}s!", flush=True)
        return
    if model_families == "all":
        if use_cuda:
            print("[iter5] Launching CPU LightGBM + GPU XGB/CatBoost concurrently (ThreadPoolExecutor)...", flush=True)
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_lgb = pool.submit(_run_lgb_family, X_val)
                fut_gpu = pool.submit(_run_gpu_family, X_val)
                fut_lgb.result()
                fut_gpu.result()
        else:
            _run_lgb_family(X_val)
            _run_gpu_family(X_val)

    # ------------------------------------------------------------------
    # 6. Merge Stage: Val Blending, Cancel Stacker, Held-Out Eval & Export
    # ------------------------------------------------------------------
    print("\n[iter5][merge] === Merging LGB + GPU Families, Fitting Val Blends & Evaluating ===", flush=True)
    lgb_meta = json.loads((parts_lgb_dir / "lgb_meta.json").read_text(encoding="utf-8"))
    gpu_meta = json.loads((parts_gpu_dir / "gpu_meta.json").read_text(encoding="utf-8"))
    lgb_md_p = float(lgb_meta.get("modality_dropout_p", md_p))
    gpu_md_p = float(gpu_meta.get("modality_dropout_p", md_p))
    if abs(lgb_md_p - gpu_md_p) > 1e-6:
        raise ValueError(
            f"[iter5][merge] Mismatched modality_dropout_p between LGB ({lgb_md_p}) and GPU ({gpu_md_p}) parts!"
        )
    effective_md_p = lgb_md_p
    if md_p > 0.0 and abs(md_p - effective_md_p) > 1e-6:
        raise ValueError(
            f"[iter5][merge] CLI --modality-dropout-p ({md_p}) disagrees with trained parts ({effective_md_p})!"
        )

    val_fv_lgb_logits = np.load(parts_lgb_dir / "val_fv_lgb_logits.npy")
    val_fv_xgb_logits = np.load(parts_gpu_dir / "val_fv_xgb_logits.npy")
    val_fv_cb_logits = np.load(parts_gpu_dir / "val_fv_cb_logits.npy")
    fv_blend_cfg = fit_regime_log_linear_ensemble(
        {"fv_lgb": val_fv_lgb_logits, "fv_xgb": val_fv_xgb_logits, "fv_cb": val_fv_cb_logits},
        y_delay_val[fv_va_all],
        y_canceled_val[fv_va_all],
        "FV-3fam",
    )
    fv_oof_blend_cfg = fit_regime_log_linear_ensemble(
        {"fv_lgb": val_fv_lgb_logits, "fv_xgb": val_fv_xgb_logits},
        y_delay_val[fv_va_all],
        y_canceled_val[fv_va_all],
        "FV-2fam-OOF",
    )
    val_fv_lp = _combine_log_linear(
        [val_fv_lgb_logits, val_fv_xgb_logits, val_fv_cb_logits],
        fv_blend_cfg["temps"],
        fv_blend_cfg["weights"],
        fv_blend_cfg["post_temp"],
    )
    val_fv_pmf = np.exp(val_fv_lp.astype(np.float64))
    X_fv_va_all = np.ascontiguousarray(X_val[fv_va_all])
    h_fv_va = X_fv_va_all[:, active_cols.index("h_arr_min")]
    fv_va_horizon_slices: dict[str, Any] = {}
    for s_name, s_mask in [
        ("ge_120m", (h_fv_va >= 120.0) & (y_canceled_val[fv_va_all] == 0)),
        ("gt_150m", (h_fv_va > 150.0) & (y_canceled_val[fv_va_all] == 0)),
        ("gt_210m", (h_fv_va > 210.0) & (y_canceled_val[fv_va_all] == 0)),
    ]:
        cnt = int(s_mask.sum())
        if cnt > 0:
            fv_va_horizon_slices[s_name] = {
                "n": cnt,
                **_eval_pmf_metrics(val_fv_pmf[s_mask], y_delay_val[fv_va_all][s_mask]),
            }
        else:
            fv_va_horizon_slices[s_name] = {"n": 0}
    print(f"[iter5][FV][Val horizon slices] {fv_va_horizon_slices}", flush=True)
    del X_fv_va_all, val_fv_lgb_logits, val_fv_xgb_logits, val_fv_cb_logits, val_fv_pmf

    val_rv_lgb_logits = np.load(parts_lgb_dir / "val_rv_lgb_logits.npy")
    val_rv_xgb_logits = np.load(parts_gpu_dir / "val_rv_xgb_logits.npy")
    rv_blend_cfg = fit_regime_log_linear_ensemble(
        {"rv_lgb": val_rv_lgb_logits, "rv_xgb": val_rv_xgb_logits},
        y_delay_val[rv_va_all],
        y_canceled_val[rv_va_all],
        "RV-2fam",
    )
    val_rv_lp = _combine_log_linear(
        [val_rv_lgb_logits, val_rv_xgb_logits],
        rv_blend_cfg["temps"],
        rv_blend_cfg["weights"],
        rv_blend_cfg["post_temp"],
    )
    del val_rv_lgb_logits, val_rv_xgb_logits

    val_delay_lp = np.empty((len(X_val), NUM_BINS), dtype=np.float32)
    val_delay_lp[fv_va_all] = val_fv_lp
    val_delay_lp[rv_va_all] = val_rv_lp
    val_delay_pmf_nc = np.exp(val_delay_lp[nc_va].astype(np.float64))
    val_delay_overall = _eval_pmf_metrics(val_delay_pmf_nc, y_delay_val[nc_va], y_bin_val[nc_va])
    print(f"[iter5][Merged Delay][Val overall] {val_delay_overall}", flush=True)
    del X_val, val_fv_lp, val_rv_lp, val_delay_pmf_nc

    oof_fv_lgb_logits = np.load(parts_lgb_dir / "oof_fv_lgb_logits.npy")
    oof_fv_xgb_logits = np.load(parts_gpu_dir / "oof_fv_xgb_logits.npy")
    oof_rv_lgb_logits = np.load(parts_lgb_dir / "oof_rv_lgb_logits.npy")
    oof_rv_xgb_logits = np.load(parts_gpu_dir / "oof_rv_xgb_logits.npy")

    train_oof_delay_lp = np.empty((n_train_rows, NUM_BINS), dtype=np.float32)
    train_oof_delay_lp[fv_tr_all] = _combine_log_linear(
        [oof_fv_lgb_logits, oof_fv_xgb_logits],
        fv_oof_blend_cfg["temps"],
        fv_oof_blend_cfg["weights"],
        fv_oof_blend_cfg["post_temp"],
    )
    train_oof_delay_lp[rv_tr_all] = _combine_log_linear(
        [oof_rv_lgb_logits, oof_rv_xgb_logits],
        rv_blend_cfg["temps"],
        rv_blend_cfg["weights"],
        rv_blend_cfg["post_temp"],
    )
    del oof_fv_lgb_logits, oof_fv_xgb_logits, oof_rv_lgb_logits, oof_rv_xgb_logits
    gc.collect()

    assert np.all(np.isfinite(train_oof_delay_lp)) and np.all(np.isfinite(val_delay_lp))
    train_oof_delay_f16 = np.clip(train_oof_delay_lp, -25.0, 0.0).astype(np.float16)
    val_delay_f16 = np.clip(val_delay_lp, -25.0, 0.0).astype(np.float16)
    assert np.all(np.isfinite(train_oof_delay_f16)) and np.all(np.isfinite(val_delay_f16))
    np.save(ITER5_PREDS_DIR / "train_oof_delay_logits.npy", train_oof_delay_f16)
    np.save(ITER5_PREDS_DIR / "val_delay_logits.npy", val_delay_f16)
    del train_oof_delay_lp, train_oof_delay_f16, val_delay_lp, val_delay_f16
    gc.collect()

    yc_va_i = y_canceled_val.astype(np.int32)
    z_val_c_lgb = np.load(parts_lgb_dir / "z_val_c_lgb.npy")
    z_val_c_xgb = np.load(parts_gpu_dir / "z_val_c_xgb.npy")
    z_val_c_cb = np.load(parts_gpu_dir / "z_val_c_cb.npy")
    oof_c_lgb = np.load(parts_lgb_dir / "oof_c_lgb.npy")
    oof_c_xgb = np.load(parts_gpu_dir / "oof_c_xgb.npy")
    oof_c_cb = np.load(parts_gpu_dir / "oof_c_cb.npy")

    cancel_obj = fit_cancel_stacker_and_calibrator(
        {"lgb": z_val_c_lgb, "xgb": z_val_c_xgb, "cb": z_val_c_cb},
        yc_va_i,
        val_groups=val_dates,
    )
    with (ITER5_MODEL_DIR / "cancel_stacker_cal.pkl").open("wb") as f:
        pickle.dump(cancel_obj, f)

    p_oof_can = apply_cancel_stacker_and_calibrator({"lgb": oof_c_lgb, "xgb": oof_c_xgb, "cb": oof_c_cb}, cancel_obj)
    p_val_can = apply_cancel_stacker_and_calibrator({"lgb": z_val_c_lgb, "xgb": z_val_c_xgb, "cb": z_val_c_cb}, cancel_obj)
    train_oof_can_f16 = np.clip(_logit_np(p_oof_can), -15.0, 15.0).astype(np.float16)
    val_can_f16 = np.clip(_logit_np(p_val_can), -15.0, 15.0).astype(np.float16)
    assert np.all(np.isfinite(train_oof_can_f16)) and np.all(np.isfinite(val_can_f16))
    np.save(ITER5_PREDS_DIR / "train_oof_cancel_logits.npy", train_oof_can_f16)
    np.save(ITER5_PREDS_DIR / "val_cancel_logits.npy", val_can_f16)

    del oof_c_lgb, oof_c_xgb, oof_c_cb, z_val_c_lgb, z_val_c_xgb, z_val_c_cb
    del p_oof_can, p_val_can, train_oof_can_f16, val_can_f16
    gc.collect()

    # Load saved family models for held-out inference
    fv_lgb = lgb.Booster(model_file=str(ITER5_MODEL_DIR / "fv_delay_lgbm.txt"))
    fv_xgb = xgb.Booster()
    fv_xgb.load_model(str(ITER5_MODEL_DIR / "fv_delay_xgb.ubj"))
    fv_cb = CatBoostClassifier()
    fv_cb.load_model(str(ITER5_MODEL_DIR / "fv_delay_catboost.cbm"))
    rv_lgb = lgb.Booster(model_file=str(ITER5_MODEL_DIR / "rv_delay_lgbm.txt"))
    rv_xgb = xgb.Booster()
    rv_xgb.load_model(str(ITER5_MODEL_DIR / "rv_delay_xgb.ubj"))
    c_lgb = lgb.Booster(model_file=str(ITER5_MODEL_DIR / "cancel_lgbm.txt"))
    c_xgb = xgb.Booster()
    c_xgb.load_model(str(ITER5_MODEL_DIR / "cancel_xgb.ubj"))
    c_cb = CatBoostClassifier()
    c_cb.load_model(str(ITER5_MODEL_DIR / "cancel_catboost.cbm"))

    fv_lgb_best_iter = lgb_meta["fv_lgb_best_iter"]
    fv_lgb_oof_iters = lgb_meta["fv_lgb_oof_iters"]
    fv_lgb_s = lgb_meta["fv_lgb_s"]
    fv_lgb_oof_s = lgb_meta["fv_lgb_oof_s"]
    fv_lgb_gains = lgb_meta["fv_lgb_gains"]
    rv_lgb_best_iter = lgb_meta["rv_lgb_best_iter"]
    rv_lgb_oof_iters = lgb_meta["rv_lgb_oof_iters"]
    rv_lgb_s = lgb_meta["rv_lgb_s"]
    rv_lgb_oof_s = lgb_meta["rv_lgb_oof_s"]
    rv_lgb_gains = lgb_meta["rv_lgb_gains"]
    c_lgb_best_iter = lgb_meta["c_lgb_best_iter"]
    c_lgb_oof_iters = lgb_meta["c_lgb_oof_iters"]
    c_lgb_s = lgb_meta["c_lgb_s"]

    fv_xgb_best_iter = gpu_meta["fv_xgb_best_iter"]
    fv_xgb_oof_iters = gpu_meta["fv_xgb_oof_iters"]
    fv_xgb_s = gpu_meta["fv_xgb_s"]
    fv_xgb_oof_s = gpu_meta["fv_xgb_oof_s"]
    cb_bench_50r_s = gpu_meta["cb_bench_50r_s"]
    cb_iters_cap = gpu_meta["cb_iters_cap"]
    fv_cb_best_iter = gpu_meta["fv_cb_best_iter"]
    fv_cb_s = gpu_meta["fv_cb_s"]
    rv_xgb_best_iter = gpu_meta["rv_xgb_best_iter"]
    rv_xgb_oof_iters = gpu_meta["rv_xgb_oof_iters"]
    rv_xgb_s = gpu_meta["rv_xgb_s"]
    rv_xgb_oof_s = gpu_meta["rv_xgb_oof_s"]
    c_xgb_best_iter = gpu_meta["c_xgb_best_iter"]
    c_xgb_oof_iters = gpu_meta["c_xgb_oof_iters"]
    c_xgb_s = gpu_meta["c_xgb_s"]
    c_cb_best_iter = gpu_meta["c_cb_best_iter"]
    c_cb_oof_iters = gpu_meta["c_cb_oof_iters"]
    c_cb_s = gpu_meta["c_cb_s"]

    # ------------------------------------------------------------------
    # 7. Held-Out Split Inference, float16 Export & Frozen Benchmark
    # ------------------------------------------------------------------
    print("\n[iter5][eval] Loading held-out v2 feature splits & exporting float16 preds/...", flush=True)
    fv_models = {"lgb": fv_lgb, "xgb": fv_xgb, "cb": fv_cb}
    rv_models = {"lgb": rv_lgb, "xgb": rv_xgb}

    def _infer_and_export_split(
        split_key: str,
        prefix: str,
        suffix: str = "",
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        X_sp = _load_v2_float32_matrix(
            FEATURE_V2_FILES[split_key], active_cols, nullable_cols, suffix=suffix, h_fv_cap=args.h_fv_cap
        )
        delay_lp = predict_routed_delay_logits(
            X_sp, reg_idx, fv_models, rv_models, fv_blend_cfg, rv_blend_cfg, rv_col_mask=rv_col_mask
        )
        p_can = apply_cancel_stacker_and_calibrator(
            {
                "lgb": _predict_lgb_binary_logits(c_lgb, X_sp),
                "xgb": _predict_xgb_binary_logits(c_xgb, X_sp),
                "cb": _predict_cb_binary_logits(c_cb, X_sp, active_cols, cat_cols),
            },
            cancel_obj,
        )
        d16 = np.clip(delay_lp, -25.0, 0.0).astype(np.float16)
        c16 = np.clip(_logit_np(p_can), -15.0, 15.0).astype(np.float16)
        assert np.all(np.isfinite(d16)) and np.all(np.isfinite(c16))
        dp = ITER5_PREDS_DIR / f"{prefix}_delay_logits.npy"
        cp = ITER5_PREDS_DIR / f"{prefix}_cancel_logits.npy"
        np.save(dp, d16)
        np.save(cp, c16)
        del X_sp, d16, c16
        gc.collect()
        return delay_lp, p_can, {
            "delay_file": dp.name,
            "delay_shape": [len(delay_lp), NUM_BINS],
            "cancel_file": cp.name,
            "cancel_shape": [len(p_can)],
            "dtype": "float16",
        }

    test_lp, p_test_can, test_man = _infer_and_export_split("test", "test")
    ko_lp, p_ko_can, ko_man = _infer_and_export_split("knockon_slice_test", "knockon_slice_test")
    trA_lp, p_trA_can, trA_man = _infer_and_export_split("transfers_test", "transfers_test_A", suffix="_A")
    trB_lp, p_trB_can, trB_man = _infer_and_export_split("transfers_test", "transfers_test_B", suffix="_B")
    sr_arr_lp, p_sr_arr_can, sr_arr_man = _infer_and_export_split("sample_routes_test", "sample_routes_test", suffix="_arr")
    sr_dep_lp, p_sr_dep_can, sr_dep_man = _infer_and_export_split("sample_routes_test", "sample_routes_test_dep", suffix="_dep")

    preds_manifest = {
        "train_oof": {
            "delay_file": "train_oof_delay_logits.npy",
            "delay_shape": [len(y_delay_train), NUM_BINS],
            "cancel_file": "train_oof_cancel_logits.npy",
            "cancel_shape": [len(y_delay_train)],
            "dtype": "float16",
        },
        "val": {
            "delay_file": "val_delay_logits.npy",
            "delay_shape": [len(y_delay_val), NUM_BINS],
            "cancel_file": "val_cancel_logits.npy",
            "cancel_shape": [len(y_delay_val)],
            "dtype": "float16",
        },
        "test": test_man,
        "knockon_slice_test": ko_man,
        "transfers_test_A": trA_man,
        "transfers_test_B": trB_man,
        "sample_routes_test": sr_arr_man,
        "sample_routes_test_dep": sr_dep_man,
    }

    val_metrics = {
        "n_val_total": int(len(y_delay_val)),
        "n_val_noncanceled": int(nc_va.sum()),
        "delay_overall": val_delay_overall,
        "fv_val": {k: v for k, v in fv_blend_cfg.items() if k != "weights"} | {"horizon_slices": fv_va_horizon_slices},
        "fv_oof_2fam_val": {k: v for k, v in fv_oof_blend_cfg.items() if k != "weights"},
        "rv_val": {k: v for k, v in rv_blend_cfg.items() if k != "weights"},
        "cancel_val": {
            "cv_mode": cancel_obj["cv_mode"],
            "stacker_alpha": cancel_obj["stacker_alpha"],
            "stacker_coefs": cancel_obj["stacker_coefs"],
            "stacker_intercept": cancel_obj["stacker_intercept"],
            "cal_method": cancel_obj["cal_method"],
            "single_metrics": cancel_obj["single_metrics"],
            "cal_comparison": cancel_obj["cal_comparison"],
            "selected_brier": cancel_obj["cal_comparison"][cancel_obj["cal_method"]]["brier"],
            "selected_roc_auc": cancel_obj["cal_comparison"][cancel_obj["cal_method"]]["roc_auc"],
            "selected_ece_10bin": cancel_obj["cal_comparison"][cancel_obj["cal_method"]]["ece_10bin"],
        },
    }

    free_gib_after = _check_disk_budget()
    meta_payload = {
        "model_name": "iter5_fv_rv_specialists",
        "feature_store": str(FEAT_V2_DIR.name),
        "n_features": len(active_cols),
        "feature_cols": active_cols,
        "cat_cols": cat_cols,
        "h_fv_cap": args.h_fv_cap,
        "modality_dropout_p": effective_md_p,
        "drop_wx_temp_c": drop_wx_temp,
        "use_sample_weight": use_sample_weight,
        "ablation": ablation_log,
        "fv": {
            "n_train_all": int(fv_tr_all.sum()),
            "n_train_nc": int(fv_tr_nc.sum()),
            "lgb_best_iter": fv_lgb_best_iter,
            "lgb_oof_iters": fv_lgb_oof_iters,
            "lgb_train_s": fv_lgb_s,
            "lgb_oof_s": fv_lgb_oof_s,
            "xgb_best_iter": fv_xgb_best_iter,
            "xgb_oof_iters": fv_xgb_oof_iters,
            "xgb_train_s": fv_xgb_s,
            "xgb_oof_s": fv_xgb_oof_s,
            "cb_bench_50r_s": round(cb_bench_50r_s, 2),
            "cb_iters_cap": cb_iters_cap,
            "cb_best_iter": fv_cb_best_iter,
            "cb_train_s": fv_cb_s,
            "top25_lgb_gain_features": fv_lgb_gains,
        },
        "rv": {
            "n_train_all": int(rv_tr_all.sum()),
            "n_train_nc": int(rv_tr_nc.sum()),
            "lgb_best_iter": rv_lgb_best_iter,
            "lgb_oof_iters": rv_lgb_oof_iters,
            "lgb_train_s": rv_lgb_s,
            "lgb_oof_s": rv_lgb_oof_s,
            "xgb_best_iter": rv_xgb_best_iter,
            "xgb_oof_iters": rv_xgb_oof_iters,
            "xgb_train_s": rv_xgb_s,
            "xgb_oof_s": rv_xgb_oof_s,
            "top25_lgb_gain_features": rv_lgb_gains,
        },
        "cancel": {
            "lgb_best_iter": c_lgb_best_iter,
            "lgb_oof_iters": c_lgb_oof_iters,
            "lgb_s": c_lgb_s,
            "xgb_best_iter": c_xgb_best_iter,
            "xgb_oof_iters": c_xgb_oof_iters,
            "xgb_s": c_xgb_s,
            "cb_best_iter": c_cb_best_iter,
            "cb_oof_iters": c_cb_oof_iters,
            "cb_s": c_cb_s,
        },
        "val_metrics": val_metrics,
        "preds_manifest": preds_manifest,
        "free_disk_after_gib": round(free_gib_after, 2),
        "total_seconds_before_eval": round(time.time() - t_all, 2),
    }
    with (ITER5_MODEL_DIR / "model_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)

    test_bundle = make_pmf_bundle(apply_temperature_to_logits(test_lp, 1.0), p_test_can, centers=BIN_CENTERS)
    ko_bundle = make_pmf_bundle(apply_temperature_to_logits(ko_lp, 1.0), p_ko_can, centers=BIN_CENTERS)
    tr_A_bundle = make_pmf_bundle(apply_temperature_to_logits(trA_lp, 1.0), p_trA_can, centers=BIN_CENTERS)
    tr_B_bundle = make_pmf_bundle(apply_temperature_to_logits(trB_lp, 1.0), p_trB_can, centers=BIN_CENTERS)
    sr_arr_bundle = make_pmf_bundle(apply_temperature_to_logits(sr_arr_lp, 1.0), p_sr_arr_can, centers=BIN_CENTERS)
    sr_dep_bundle = make_pmf_bundle(apply_temperature_to_logits(sr_dep_lp, 1.0), p_sr_dep_can, centers=BIN_CENTERS)

    eval_ds = load_aligned_eval_datasets(
        snap_dir=SNAPSHOT_V2_FILES["test"].parent,
        feat_dir=FEATURE_V2_FILES["test"].parent,
    )
    payload = score_and_save_model(
        name="iter5_fv_rv_specialists",
        test_bundle=test_bundle,
        ko_bundle=ko_bundle,
        tr_A_bundle=tr_A_bundle,
        tr_B_bundle=tr_B_bundle,
        sr_bundle=(sr_arr_bundle, sr_dep_bundle),
        out_path=ITER5_RESULTS_PATH,
        eval_datasets=eval_ds,
        val_metrics=val_metrics,
        extra_meta={
            "feature_store": str(FEAT_V2_DIR.name),
            "n_features": len(active_cols),
            "h_fv_cap": args.h_fv_cap,
            "modality_dropout_p": effective_md_p,
            "drop_wx_temp_c": drop_wx_temp,
            "use_sample_weight": use_sample_weight,
            "fv_weights": fv_blend_cfg["weights_dict"],
            "rv_weights": rv_blend_cfg["weights_dict"],
            "cancel_coefs": cancel_obj["stacker_coefs"],
            "cancel_cal_method": cancel_obj["cal_method"],
            "total_seconds": round(time.time() - t_all, 2),
        },
        baseline_json_path=PHASE2_BASELINES_PATH,
    )

    # Print explicit comparison vs iter2 and iter4 (including FV vs RV slices!)
    h5 = payload["headline"]
    sg5 = payload["results"]["snapshots_test"]["by_service_group"]
    print("\n=== ITER 5 VS PRIOR ITERATIONS (TEST HEADLINE + FV/RV) ===", flush=True)
    print(
        f"{'Model':<26} | {'CRPS':>6} | {'FV_CRPS':>7} | {'RV_CRPS':>7} | {'MAE':>6} | {'BrCan':>7} | "
        f"{'KOCRPS':>6} | {'TrBr':>7} | {'TrAUC':>6} | {'E2ECRPS':>7}",
        flush=True,
    )
    print("-" * 108, flush=True)
    for label, rpath in [
        ("iter2_gbdt", BENCH_DIR / "iter2_results.json"),
        ("iter4_ensemble", BENCH_DIR / "iter4_results.json"),
    ]:
        if rpath.exists():
            with rpath.open("r", encoding="utf-8") as f:
                rp = json.load(f)
            rh = rp["headline"]
            rsg = rp["results"]["snapshots_test"]["by_service_group"]
            print(
                f"{label:<26} | {rh['crps_min']:>6.4f} | {rsg['long_distance']['crps_min']:>7.4f} | "
                f"{rsg['regional']['crps_min']:>7.4f} | {rh['mae_min']:>6.4f} | {rh['brier_cancel']:>7.5f} | "
                f"{rh['ko_crps_min']:>6.4f} | {rh['tr_brier']:>7.5f} | {rh['tr_roc_auc']:>6.4f} | {rh['e2e_dur_crps_min']:>7.4f}",
                flush=True,
            )
    print(
        f"{'iter5_fv_rv_specialists':<26} | {h5['crps_min']:>6.4f} | {sg5['long_distance']['crps_min']:>7.4f} | "
        f"{sg5['regional']['crps_min']:>7.4f} | {h5['mae_min']:>6.4f} | {h5['brier_cancel']:>7.5f} | "
        f"{h5['ko_crps_min']:>6.4f} | {h5['tr_brier']:>7.5f} | {h5['tr_roc_auc']:>6.4f} | {h5['e2e_dur_crps_min']:>7.4f}",
        flush=True,
    )
    print(f"[iter5] Complete in {round(time.time() - t_all, 2)}s!", flush=True)
    shutil.rmtree(parts_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-jobs", type=int, default=8, help="CPU thread count for GBDTs (default: 8)")
    parser.add_argument("--lgb-max-bin", type=int, default=255, help="LightGBM max_bin (default: 255; v5 uses 127)")
    parser.add_argument("--oof-folds", type=int, default=0, choices=[0, 2, 3], help="OOF folds (0=auto: 3 if blocked-cv else 2)")
    parser.add_argument("--model-families", default="all", choices=["all", "gpu", "lgb", "merge"], help="Which model families/stage to run (default: all)")
    parser.add_argument("--h-fv-cap", type=float, default=None, help="Optional horizon cap for FV rows (default: None / unclamped)")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip Val ablation and keep wx_temp_c + train_sample_weight")

    # FV hyperparameters + clean per-model wall-clock caps
    parser.add_argument("--fv-lgb-rounds", type=int, default=650)
    parser.add_argument("--fv-lgb-lr", type=float, default=0.045)
    parser.add_argument("--fv-lgb-max-min", type=float, default=15.0)
    parser.add_argument("--fv-xgb-rounds", type=int, default=500)
    parser.add_argument("--fv-xgb-lr", type=float, default=0.05)
    parser.add_argument("--fv-xgb-max-min", type=float, default=14.0)
    parser.add_argument("--fv-cb-rounds", type=int, default=650)
    parser.add_argument("--fv-cb-lr", type=float, default=0.06)
    parser.add_argument("--fv-cb-max-min", type=float, default=16.0)

    # RV hyperparameters + clean per-model wall-clock caps
    parser.add_argument("--rv-lgb-rounds", type=int, default=600)
    parser.add_argument("--rv-lgb-lr", type=float, default=0.065)
    parser.add_argument("--rv-lgb-max-min", type=float, default=14.0)
    parser.add_argument("--rv-xgb-rounds", type=int, default=450)
    parser.add_argument("--rv-xgb-lr", type=float, default=0.07)
    parser.add_argument("--rv-xgb-max-min", type=float, default=13.0)

    # Cancel ensemble rounds
    parser.add_argument("--cancel-lgb-rounds", type=int, default=400)
    parser.add_argument("--cancel-lgb-max-min", type=float, default=8.0)
    parser.add_argument("--cancel-xgb-rounds", type=int, default=350)
    parser.add_argument("--cancel-xgb-max-min", type=float, default=8.0)
    parser.add_argument("--cancel-cb-rounds", type=int, default=350)
    parser.add_argument("--cancel-cb-max-min", type=float, default=8.0)

    parser.add_argument("--feat-dir", "--features-dir", dest="feat_dir", type=Path, default=None, help="Optional features directory (e.g. features_v3, features_v4, features_v5)")
    parser.add_argument("--snap-dir", "--snapshots-dir", dest="snap_dir", type=Path, default=None, help="Optional snapshots directory (e.g. snapshots_v2, snapshots_v5)")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Optional feature manifest JSON path")
    parser.add_argument("--models-dir", type=Path, default=None, help="Optional models root directory (e.g. models_v3, models_v4, models_v5)")
    parser.add_argument("--gnn-cache-dir", type=Path, default=None, help="Optional GNN cache dir (accepted for CLI consistency)")
    parser.add_argument("--results-path", type=Path, default=None, help="Optional benchmark output JSON path")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="Compute device (cuda enables GPU for XGB/CatBoost)")
    parser.add_argument("--modality-dropout-p", type=float, default=0.0, help="v6 modality dropout prob on message_codes & ris_vel during training (default: 0.0; v6 uses 0.5)")
    parser.add_argument("--blocked-cv", action="store_true", help="Use 3-block temporal OOF CV instead of alternating 2-fold")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast end-to-end smoke test (~30s)")
    args = parser.parse_args()

    configure_paths(
        feat_dir=args.feat_dir,
        manifest_path=args.manifest_path,
        models_dir=args.models_dir,
        results_path=args.results_path,
        snap_dir=args.snap_dir,
    )

    if args.smoke_test:
        run_smoke_test(args)
    else:
        run_full_pipeline(args)


if __name__ == "__main__":
    main()
