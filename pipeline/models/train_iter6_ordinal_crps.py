"""Phase 3 Iteration 6: Direct-CRPS Ordinal Cumulative Threshold GBDTs on Feature Store v2.

Trains regime-split (FV vs RV) 19-threshold cumulative survival models S_k(x) = P(Y > e_k | x)
over BIN_EDGES[1:-1] = [0.5, 1.5, ..., 180.5] with:
  1. Features & Leakage-Free Splits:
     - features_v2 (139 active float32 cols after verified drop_wx_temp_c=True, uniform sample_weight=1.0).
     - Strict 1:1 key alignment across all 6 v2 Parquets and 4 EvalDatasets.
     - 2-fold date-grouped OOF (Train <= 2026-11-18: 71d Fold 0 / 70d Fold 1, 8 internal Train-only ES days,
       zero Val peeking for train_oof!).
  2. Memory & Runtime Guardrails:
     - Sequential FV -> RV training; deletes FV train/val matrices + X_train before RV training.
     - Stores intermediate OOF/Val threshold logits in compact float16 arrays and saves/deletes each
       threshold Booster immediately (peak RSS <= 14-16 GB).
     - Reuses constructed LightGBM Dataset / XGBoost QuantileDMatrix across thresholds via set_label().
  3. Dual-Family 19-Threshold Survival Heads:
     - Family 1 (LightGBM binary): all 19 thresholds k=0..18 + 2-fold OOF for both FV & RV.
     - Optional conditional hazard heads P(Y > e_k | Y > e_{k-1}, x) for tail k=13..18.
     - Family 2 (XGBoost binary:logistic hist or CatBoost Logloss, selected via 500k-row micro-benchmark):
       8 highest-CRPS-weight thresholds [0.5, 2.5, 4.5, 6.5, 11.5, 15.5, 26.5, 45.5]
       (indices [0, 2, 4, 5, 7, 8, 10, 12]) + 2-fold OOF for FV & RV, capped <= 25 min total.
  4. Exact Vectorized PAVA + Direct-CRPS Val Calibration:
     - Per-threshold Val Brier blending on the 8 dual-family thresholds.
     - Val comparison of pure PAVA survival vs conditional hazard tail chaining for k >= 13.
     - Exact suffix-min DP PAVA enforcing 1 >= S_0 >= S_1 >= ... >= S_18 >= 0.
     - Regime-separate Direct-CRPS optimization of (a_surv, b_surv, c_tail, T_pmf) on Val
       keeping Val Cov90 within [0.895, 0.915].
  5. Cancellation Logits & Frozen Held-Out Evaluation:
     - Verifies and re-exports split-matched iter5 float16 cancel logits cleanly (zero split mixing).
     - Evaluates all 4 frozen held-out datasets -> data/processed/benchmarks/iter6_results.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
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
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from pipeline.models.common import (
    ALL_CATEGORICAL_COLS,
    BENCH_DIR,
    BIN_CENTERS,
    BIN_EDGES,
    MODELS_DIR,
    NUM_BINS,
    PHASE2_BASELINES_PATH,
    ROOT,
    apply_temperature_to_logits,
    apply_temperature_to_probs,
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

ITER5_PREDS_DIR = MODELS_DIR / "iter5" / "preds"
ITER6_MODEL_DIR = MODELS_DIR / "iter6"
ITER6_PREDS_DIR = ITER6_MODEL_DIR / "preds"
ITER6_RESULTS_PATH = BENCH_DIR / "iter6_results.json"

THRESHOLDS = np.asarray(BIN_EDGES[1:-1], dtype=np.float64)
NUM_THRESHOLDS = len(THRESHOLDS)  # 19 cutpoints e_0 .. e_18
assert NUM_THRESHOLDS == NUM_BINS - 1 == 19

# 8 highest-CRPS-weight thresholds: [0.5, 2.5, 4.5, 6.5, 11.5, 15.5, 26.5, 45.5]
ALT_THRESH_INDICES = [0, 2, 4, 5, 7, 8, 10, 12]
ALT_THRESH_POS = {k: i for i, k in enumerate(ALT_THRESH_INDICES)}
TAIL_COND_START = 13  # k = 13..18 (>60.5m .. >180.5m)

# Normalized log-threshold positions for tail tilt calibration
_LOG_THRESH_U = np.log1p(THRESHOLDS) / np.log1p(THRESHOLDS[-1])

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
    global SNAP_V2_DIR, FEAT_V2_DIR, MANIFEST_V2_PATH, ITER5_PREDS_DIR, ITER6_MODEL_DIR, ITER6_PREDS_DIR, ITER6_RESULTS_PATH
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
        mdir = Path(models_dir)
        ITER5_PREDS_DIR = mdir / "iter5" / "preds"
        ITER6_MODEL_DIR = mdir / "iter6"
        ITER6_PREDS_DIR = ITER6_MODEL_DIR / "preds"
    if results_path is not None:
        ITER6_RESULTS_PATH = Path(results_path)


def _resolve_gbdt_cuda(device_arg: str = "auto") -> bool:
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
    eval_set: tuple[Any, np.ndarray] | None = None,
    early_stopping_rounds: int | None = None,
    verbose: Any = False,
) -> CatBoostClassifier:
    if CatBoostClassifier is None:
        raise ImportError("catboost is required when training or evaluating CatBoost families")
    fit_kw: dict[str, Any] = {"verbose": verbose}
    if eval_set is not None:
        fit_kw["eval_set"] = eval_set
    if early_stopping_rounds is not None:
        fit_kw["early_stopping_rounds"] = early_stopping_rounds
    if use_gpu:
        gpu_kw = {k: v for k, v in cb_kwargs.items() if k not in ("rsm", "thread_count")}
        gpu_kw["task_type"] = "GPU"
        try:
            cb_gpu = CatBoostClassifier(**gpu_kw)
            cb_gpu.fit(X_tr, y_tr, **fit_kw)
            return cb_gpu
        except Exception as exc:
            print(f"[iter6][catboost] GPU fallback to CPU ({type(exc).__name__}: {exc})", flush=True)
    cb_cpu = CatBoostClassifier(**cb_kwargs)
    cb_cpu.fit(X_tr, y_tr, **fit_kw)
    return cb_cpu


# ---------------------------------------------------------------------------
# System, Alignment & Memory Helpers
# ---------------------------------------------------------------------------


def _peak_rss_gib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024**3)
    return float(rss) / (1024**2)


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
    return X


def build_date_grouped_2folds(dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (fold_id in {0, 1}, is_internal_es in {0, 1}) strictly within <= 2026-11-18."""
    uniq = np.sort(np.unique(dates))
    date_to_fold = {d: int(i % 2) for i, d in enumerate(uniq)}
    fold_dates = {
        0: [d for i, d in enumerate(uniq) if i % 2 == 0],
        1: [d for i, d in enumerate(uniq) if i % 2 == 1],
    }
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
        date_to_fold = {d: (0 if i < b1 else (1 if i < b2 else 2)) for i, d in enumerate(uniq)}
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


# ---------------------------------------------------------------------------
# Math: Logit/Sigmoid, Exact Vectorized PAVA, Survival -> PMF, Metrics
# ---------------------------------------------------------------------------


def _logit_np(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def pava_nonincreasing(S: np.ndarray, chunk_size: int = 100_000) -> np.ndarray:
    """Exact L2 isotonic projection onto {1 >= S_0 >= S_1 >= ... >= S_{K-1} >= 0}.

    Uses the exact Greatest Convex Minorant suffix-min DP formula:
        F_hat[:, j] = max_{a <= j} min_{b >= j+1} (Y[:, b] - Y[:, a]) / (b - a)
    on F = 1 - S, then maps back S_hat = clip(1 - F_hat, 0, 1).
    Runs in ~1.8s per 1M x 19 rows with machine-precision exactness (~1e-15).
    """
    n, k = S.shape
    out = np.empty((n, k), dtype=np.float64)
    if n == 0:
        return out
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        m = end - start
        F = 1.0 - np.asarray(S[start:end], dtype=np.float64)
        Y = np.zeros((m, k + 1), dtype=np.float64)
        np.cumsum(F, axis=1, out=Y[:, 1:])
        f_hat = np.full((m, k), -np.inf, dtype=np.float64)
        for a in range(k):
            b_lens = np.arange(1, k - a + 1, dtype=np.float64)[None, :]
            s_ab = (Y[:, a + 1 :] - Y[:, a : a + 1]) / b_lens
            suf_min = np.minimum.accumulate(s_ab[:, ::-1], axis=1)[:, ::-1]
            np.maximum(f_hat[:, a:], suf_min, out=f_hat[:, a:])
        out[start:end] = np.clip(1.0 - f_hat, 0.0, 1.0)
    return out


def survival_to_pmf(S_mono: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Convert monotonic survival (N, 19) -> normalized 20-bin PMF (N, 20) clamped >= eps."""
    n, k = S_mono.shape
    assert k == NUM_THRESHOLDS
    pmf = np.empty((n, NUM_BINS), dtype=np.float64)
    if n == 0:
        return pmf
    pmf[:, 0] = 1.0 - S_mono[:, 0]
    pmf[:, 1:NUM_THRESHOLDS] = S_mono[:, :-1] - S_mono[:, 1:]
    pmf[:, NUM_THRESHOLDS] = S_mono[:, -1]
    np.maximum(pmf, eps * (1.0 + 25.0 * eps), out=pmf)
    pmf /= np.sum(pmf, axis=1, keepdims=True)
    return pmf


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


# ---------------------------------------------------------------------------
# Binary GBDT Training & Prediction Helpers (With Constant Fallback & Caps)
# ---------------------------------------------------------------------------


def _lgb_time_cap_cb(max_seconds: float | None, eval_name: str = "val") -> Any:
    t0 = time.time()
    best = {"iter": 1, "loss": float("inf")}

    def _cb(env: Any) -> None:
        for data_name, _, val, _ in env.evaluation_result_list:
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
            return True
        return False


def _predict_lgb_binary_logits(
    gbm: lgb.Booster | float,
    X: np.ndarray,
    chunk_size: int = 300_000,
) -> np.ndarray:
    n = len(X)
    out = np.empty(n, dtype=np.float32)
    if n == 0:
        return out
    if isinstance(gbm, (int, float)):
        out.fill(np.float32(gbm))
        return out
    n_iter = gbm.best_iteration if gbm.best_iteration > 0 else None
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        out[start:end] = gbm.predict(X[start:end], raw_score=True, num_iteration=n_iter).astype(np.float32)
    return out


def _predict_xgb_binary_logits(
    bst: xgb.Booster | float,
    X: np.ndarray,
    chunk_size: int = 300_000,
) -> np.ndarray:
    n = len(X)
    out = np.empty(n, dtype=np.float32)
    if n == 0:
        return out
    if isinstance(bst, (int, float)):
        out.fill(np.float32(bst))
        return out
    try:
        it_range = (0, int(bst.best_iteration) + 1)
    except AttributeError:
        it_range = (0, int(bst.num_boosted_rounds()))
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        out[start:end] = bst.inplace_predict(X[start:end], predict_type="margin", iteration_range=it_range).astype(np.float32)
    return out


def _predict_cb_binary_logits(
    cb: CatBoostClassifier | float,
    X: np.ndarray,
    chunk_size: int = 300_000,
) -> np.ndarray:
    n = len(X)
    out = np.empty(n, dtype=np.float32)
    if n == 0:
        return out
    if isinstance(cb, (int, float)):
        out.fill(np.float32(cb))
        return out
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        raw = cb.predict(X[start:end], prediction_type="RawFormulaVal")
        out[start:end] = np.asarray(raw, dtype=np.float32)
    return out


def _train_lgb_binary_head(
    dtr: lgb.Dataset,
    des: lgb.Dataset,
    y_tr: np.ndarray,
    y_es: np.ndarray,
    params: dict[str, Any],
    num_boost_round: int,
    es_name: str,
    max_sec: float | None,
    early_stopping_rounds: int = 25,
) -> tuple[lgb.Booster | float, int]:
    n_pos = int(y_tr.sum())
    if n_pos == 0 or n_pos == len(y_tr):
        const_p = np.clip(float(np.mean(y_tr)), 1e-6, 1.0 - 1e-6)
        return float(_logit_np(np.array([const_p]))[0]), 0
    dtr.set_label(y_tr)
    des.set_label(y_es)
    # Adapt min_data_in_leaf for rare extreme tail thresholds so trees can still split cleanly
    p_run = dict(params)
    if n_pos < 2500:
        p_run["min_data_in_leaf"] = max(20, min(int(params.get("min_data_in_leaf", 100)), max(20, n_pos // 6)))
        p_run["num_leaves"] = min(int(params.get("num_leaves", 63)), 31)
    gbm = lgb.train(
        p_run,
        dtr,
        num_boost_round=num_boost_round,
        valid_sets=[des],
        valid_names=[es_name],
        callbacks=[
            lgb.early_stopping(early_stopping_rounds, verbose=False),
            _lgb_time_cap_cb(max_sec, eval_name=es_name),
        ],
    )
    best_it = int(gbm.best_iteration) if gbm.best_iteration > 0 else int(gbm.current_iteration())
    return gbm, best_it


def _train_xgb_binary_head(
    dx_tr: xgb.QuantileDMatrix,
    dx_es: xgb.QuantileDMatrix,
    y_tr: np.ndarray,
    y_es: np.ndarray,
    params: dict[str, Any],
    num_boost_round: int,
    es_name: str,
    max_sec: float | None,
    early_stopping_rounds: int = 20,
) -> tuple[xgb.Booster | float, int]:
    n_pos = int(y_tr.sum())
    if n_pos == 0 or n_pos == len(y_tr):
        const_p = np.clip(float(np.mean(y_tr)), 1e-6, 1.0 - 1e-6)
        return float(_logit_np(np.array([const_p]))[0]), 0
    dx_tr.set_label(y_tr)
    dx_es.set_label(y_es)
    bst = xgb.train(
        params,
        dx_tr,
        num_boost_round=num_boost_round,
        evals=[(dx_es, es_name)],
        early_stopping_rounds=early_stopping_rounds,
        callbacks=[_XgbTimeCapCallback(max_sec)],
        verbose_eval=False,
    )
    try:
        best_it = int(bst.best_iteration) + 1
    except AttributeError:
        best_it = int(bst.num_boosted_rounds())
    return bst, best_it


def _save_const_or_lgb(model: lgb.Booster | float, path: Path) -> None:
    if isinstance(model, (int, float)):
        path.with_suffix(".const.json").write_text(json.dumps({"const_logit": float(model)}), encoding="utf-8")
    else:
        n_iter = model.best_iteration if model.best_iteration > 0 else None
        model.save_model(str(path), num_iteration=n_iter)


def _load_const_or_lgb(path: Path) -> lgb.Booster | float:
    cpath = path.with_suffix(".const.json")
    if cpath.exists():
        return float(json.loads(cpath.read_text(encoding="utf-8"))["const_logit"])
    return lgb.Booster(model_file=str(path))


def _save_const_or_xgb(model: xgb.Booster | float, path: Path) -> None:
    if isinstance(model, (int, float)):
        path.with_suffix(".const.json").write_text(json.dumps({"const_logit": float(model)}), encoding="utf-8")
    else:
        model.save_model(str(path))


def _load_const_or_xgb(path: Path) -> xgb.Booster | float:
    cpath = path.with_suffix(".const.json")
    if cpath.exists():
        return float(json.loads(cpath.read_text(encoding="utf-8"))["const_logit"])
    bst = xgb.Booster()
    bst.load_model(str(path))
    return bst


def _save_const_or_cb(model: CatBoostClassifier | float, path: Path) -> None:
    if isinstance(model, (int, float)):
        path.with_suffix(".const.json").write_text(json.dumps({"const_logit": float(model)}), encoding="utf-8")
    else:
        model.save_model(str(path))


def _load_const_or_cb(path: Path) -> CatBoostClassifier | float:
    cpath = path.with_suffix(".const.json")
    if cpath.exists():
        return float(json.loads(cpath.read_text(encoding="utf-8"))["const_logit"])
    cb = CatBoostClassifier()
    cb.load_model(str(path))
    return cb


# ---------------------------------------------------------------------------
# Family 2 Micro-Benchmark (XGBoost hist vs CatBoost on 500k real rows)
# ---------------------------------------------------------------------------


def run_alt_family_micro_benchmark(
    X_train: np.ndarray,
    y_bin_train: np.ndarray,
    nc_tr: np.ndarray,
    cat_col_indices: list[int],
    n_jobs: int,
    sub_loaded: bool = False,
    use_cuda: bool = False,
) -> dict[str, Any]:
    """Benchmark XGBoost binary:logistic hist vs CatBoost Logloss on 500k rows (threshold k=5: >6.5m)."""
    t0 = time.time()
    if sub_loaded:
        X_sub = X_train
        n_pick = len(X_sub)
        y_sub = (y_bin_train > 5).astype(np.int32)
    else:
        nc_idx = np.where(nc_tr)[0]
        n_pick = min(500_000, len(nc_idx))
        step = max(1, len(nc_idx) // n_pick)
        sub_idx = nc_idx[::step][:n_pick]
        X_sub = np.ascontiguousarray(X_train[sub_idx])
        y_sub = (y_bin_train[sub_idx] > 5).astype(np.int32)

    n_tr = int(0.8 * len(X_sub))
    X_b_tr, X_b_va = X_sub[:n_tr], X_sub[n_tr:]
    y_b_tr, y_b_va = y_sub[:n_tr], y_sub[n_tr:]

    # Reference LightGBM on same 400k -> 100k slice
    t_l = time.time()
    d_tr = lgb.Dataset(X_b_tr, label=y_b_tr, categorical_feature=cat_col_indices, free_raw_data=True).construct()
    d_va = lgb.Dataset(X_b_va, label=y_b_va, categorical_feature=cat_col_indices, reference=d_tr, free_raw_data=True).construct()
    m_lgb = lgb.train(
        {
            "objective": "binary",
            "metric": "binary_logloss",
            "num_leaves": 63,
            "min_data_in_leaf": 100,
            "feature_fraction": 0.75,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "learning_rate": 0.06,
            "lambda_l2": 5.0,
            "max_bin": 255,
            "n_jobs": n_jobs,
            "seed": 42,
            "verbose": -1,
        },
        d_tr,
        num_boost_round=120,
        valid_sets=[d_va],
        callbacks=[lgb.early_stopping(20, verbose=False)],
    )
    p_lgb = np.clip(_sigmoid_np(_predict_lgb_binary_logits(m_lgb, X_b_va)), 1e-6, 1.0 - 1e-6)
    lgb_s = time.time() - t_l
    lgb_br = float(brier_score_loss(y_b_va, p_lgb))
    lgb_ll = float(log_loss(y_b_va, p_lgb, labels=[0, 1]))
    del d_tr, d_va, m_lgb

    # Candidate A: XGBoost binary:logistic hist
    t_x = time.time()
    dx_tr = xgb.QuantileDMatrix(X_b_tr, label=y_b_tr, missing=np.nan, max_bin=255)
    dx_va = xgb.QuantileDMatrix(X_b_va, label=y_b_va, ref=dx_tr, missing=np.nan, max_bin=255)
    bench_xgb_p: dict[str, Any] = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "max_bin": 255,
        "max_depth": 7,
        "learning_rate": 0.06,
        "subsample": 0.8,
        "colsample_bytree": 0.75,
        "reg_lambda": 5.0,
        "min_child_weight": 100.0,
        "nthread": n_jobs,
        "seed": 42,
    }
    if use_cuda:
        bench_xgb_p["device"] = "cuda"
    m_xgb = xgb.train(
        bench_xgb_p,
        dx_tr,
        num_boost_round=120,
        evals=[(dx_va, "val")],
        early_stopping_rounds=20,
        verbose_eval=False,
    )
    p_xgb = np.clip(_sigmoid_np(_predict_xgb_binary_logits(m_xgb, X_b_va)), 1e-6, 1.0 - 1e-6)
    xgb_s = time.time() - t_x
    xgb_br = float(brier_score_loss(y_b_va, p_xgb))
    xgb_ll = float(log_loss(y_b_va, p_xgb, labels=[0, 1]))
    best_xgb_alpha = min(
        np.linspace(0.0, 0.7, 15),
        key=lambda a: float(brier_score_loss(y_b_va, (1.0 - a) * p_lgb + a * p_xgb)),
    )
    xgb_blend_br = float(brier_score_loss(y_b_va, (1.0 - best_xgb_alpha) * p_lgb + best_xgb_alpha * p_xgb))
    del dx_tr, dx_va, m_xgb

    # Candidate B: CatBoost Logloss (float32 matrix)
    t_c = time.time()
    m_cb = _fit_catboost_safe(
        {
            "iterations": 120,
            "depth": 6,
            "learning_rate": 0.08,
            "l2_leaf_reg": 5.0,
            "loss_function": "Logloss",
            "border_count": 128,
            "rsm": 0.7,
            "bootstrap_type": "Bernoulli",
            "subsample": 0.8,
            "thread_count": n_jobs,
            "random_seed": 42,
            "allow_writing_files": False,
            "verbose": 0,
        },
        X_b_tr,
        y_b_tr,
        use_gpu=use_cuda,
        eval_set=(X_b_va, y_b_va),
        early_stopping_rounds=20,
        verbose=False,
    )
    p_cb = np.clip(_sigmoid_np(_predict_cb_binary_logits(m_cb, X_b_va)), 1e-6, 1.0 - 1e-6)
    cb_s = time.time() - t_c
    cb_br = float(brier_score_loss(y_b_va, p_cb))
    cb_ll = float(log_loss(y_b_va, p_cb, labels=[0, 1]))
    best_cb_alpha = min(
        np.linspace(0.0, 0.7, 15),
        key=lambda a: float(brier_score_loss(y_b_va, (1.0 - a) * p_lgb + a * p_cb)),
    )
    cb_blend_br = float(brier_score_loss(y_b_va, (1.0 - best_cb_alpha) * p_lgb + best_cb_alpha * p_cb))
    del m_cb, X_sub, X_b_tr, X_b_va
    gc.collect()

    # Select stronger blend Brier (XGB also gets QuantileDMatrix reuse across 8 heads)
    chosen = "xgb" if xgb_blend_br <= cb_blend_br + 5e-5 else "cb"
    res = {
        "n_rows_bench": int(n_pick),
        "lgb": {"seconds": round(lgb_s, 2), "brier": round(lgb_br, 6), "logloss": round(lgb_ll, 6)},
        "xgb": {
            "seconds": round(xgb_s, 2),
            "brier": round(xgb_br, 6),
            "logloss": round(xgb_ll, 6),
            "blend_alpha": round(float(best_xgb_alpha), 3),
            "blend_brier": round(xgb_blend_br, 6),
        },
        "cb": {
            "seconds": round(cb_s, 2),
            "brier": round(cb_br, 6),
            "logloss": round(cb_ll, 6),
            "blend_alpha": round(float(best_cb_alpha), 3),
            "blend_brier": round(cb_blend_br, 6),
        },
        "chosen_alt_family": chosen,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print(
        f"[iter6][bench] 500k k=5 (>6.5m): LGB={lgb_s:.1f}s(Br={lgb_br:.5f}) | "
        f"XGB={xgb_s:.1f}s(Br={xgb_br:.5f},blend={xgb_blend_br:.5f}) | "
        f"CB={cb_s:.1f}s(Br={cb_br:.5f},blend={cb_blend_br:.5f}) -> CHOSEN={chosen.upper()}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Regime Training (LGBM 19 thresholds + Tail Conditional + Alt Family 8 thresholds)
# ---------------------------------------------------------------------------


def train_regime_heads(
    regime: str,
    X_tr_nc: np.ndarray,
    yb_tr_nc: np.ndarray,
    folds_tr_nc: np.ndarray,
    es_tr_nc: np.ndarray,
    X_tr_can: np.ndarray,
    folds_tr_can: np.ndarray,
    tr_nc_global_idx: np.ndarray,
    tr_can_global_idx: np.ndarray,
    X_va_all: np.ndarray,
    X_va_nc: np.ndarray,
    yb_va_nc: np.ndarray,
    va_global_idx: np.ndarray,
    train_oof_lgb_logits: np.ndarray | None,
    val_lgb_logits: np.ndarray | None,
    train_oof_alt_logits: np.ndarray | None,
    val_alt_logits: np.ndarray | None,
    cat_col_indices: list[int],
    alt_family: str,
    args: argparse.Namespace,
    alt_regime_budget_s: float,
    use_cuda: bool = False,
    family_mode: str = "all",
    alt_n_jobs: int | None = None,
    feature_cols: list[str] | None = None,
    nullable_cols: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Train 19 LGBM binary + 6 tail conditional heads and/or 8 alt-family heads for one regime."""
    t_reg = time.time()
    pfx = regime.lower()
    is_fv = pfx == "fv"
    n_oof_folds = int(max(1, folds_tr_nc.max())) + 1
    run_lgb = family_mode in ("all", "lgb")
    run_alt = family_mode in ("all", "gpu")
    lgb_max_bin = int(getattr(args, "lgb_max_bin", 255))
    gpu_nthread = int(alt_n_jobs if alt_n_jobs is not None else args.n_jobs)
    md_p = float(getattr(args, "modality_dropout_p", 0.0))
    if md_p < 0.0 or md_p > 1.0:
        raise ValueError(f"--modality-dropout-p must be in [0.0, 1.0], got {md_p}")
    md_null_idx, md_zero_idx = (
        resolve_tabular_modality_dropout_indices(feature_cols, nullable_cols)
        if (md_p > 0.0 and feature_cols is not None)
        else ([], [])
    )

    lgb_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": args.fv_lgb_lr if is_fv else args.rv_lgb_lr,
        "num_leaves": args.fv_lgb_leaves if is_fv else args.rv_lgb_leaves,
        "min_data_in_leaf": 100,
        "cat_smooth": 50.0,
        "min_data_per_group": 150,
        "lambda_l2": 5.0,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "max_bin": lgb_max_bin,
        "n_jobs": args.n_jobs,
        "seed": 42,
        "verbose": -1,
    }
    lgb_rounds = args.fv_lgb_rounds if is_fv else args.rv_lgb_rounds
    lgb_full_cap = args.fv_lgb_full_cap_s if is_fv else args.rv_lgb_full_cap_s
    lgb_oof_cap = args.fv_lgb_oof_cap_s if is_fv else args.rv_lgb_oof_cap_s

    lgb_oof_iters: list[list[int]] = [[] for _ in range(n_oof_folds)]
    lgb_full_iters: list[int] = []
    cond_iters: list[int] = []
    lgb_oof_s = 0.0
    lgb_full_s = 0.0
    cond_s = 0.0
    reg_oof_map: np.ndarray | None = None
    oof_cond_logits: np.ndarray | None = None
    val_cond_logits: np.ndarray | None = None

    if run_lgb:
        assert train_oof_lgb_logits is not None and val_lgb_logits is not None
        # 1a. LGBM Zero-Val-Peek OOF (reuse constructed Dataset per fold across all 19 thresholds!)
        t_oof = time.time()
        for f_id in range(n_oof_folds):
            tr_m = (folds_tr_nc != f_id) & (~es_tr_nc)
            es_m = (folds_tr_nc != f_id) & es_tr_nc
            pred_nc_m = folds_tr_nc == f_id
            pred_can_m = folds_tr_can == f_id

            X_f_tr = np.ascontiguousarray(X_tr_nc[tr_m])
            if md_p > 0.0 and feature_cols is not None:
                apply_v6_tabular_modality_dropout(
                    X_f_tr, feature_cols, nullable_cols, p=md_p, seed=1000 + f_id, in_place=True
                )
            X_f_es = np.ascontiguousarray(X_tr_nc[es_m])
            X_f_pred_nc = X_tr_nc[pred_nc_m]
            X_f_pred_can = X_tr_can[pred_can_m]
            idx_nc_out = tr_nc_global_idx[pred_nc_m]
            idx_can_out = tr_can_global_idx[pred_can_m]
            yb_f_tr = yb_tr_nc[tr_m]
            yb_f_es = yb_tr_nc[es_m]

            dtr_f = lgb.Dataset(
                X_f_tr,
                label=(yb_f_tr > 0).astype(np.int32),
                categorical_feature=cat_col_indices,
                params={"max_bin": lgb_max_bin},
                free_raw_data=True,
            ).construct()
            des_f = lgb.Dataset(
                X_f_es,
                label=(yb_f_es > 0).astype(np.int32),
                categorical_feature=cat_col_indices,
                params={"max_bin": lgb_max_bin},
                reference=dtr_f,
                free_raw_data=True,
            ).construct()
            del X_f_tr, X_f_es
            gc.collect()

            for k in range(NUM_THRESHOLDS):
                tk = time.time()
                y_k_tr = (yb_f_tr > k).astype(np.int32)
                y_k_es = (yb_f_es > k).astype(np.int32)
                m_k, best_it = _train_lgb_binary_head(
                    dtr_f,
                    des_f,
                    y_k_tr,
                    y_k_es,
                    {**lgb_params, "seed": 1000 + f_id * 100 + k},
                    lgb_rounds,
                    "es",
                    lgb_oof_cap,
                )
                lgb_oof_iters[f_id].append(best_it)
                p_nc = _predict_lgb_binary_logits(m_k, X_f_pred_nc)
                train_oof_lgb_logits[idx_nc_out, k] = np.clip(p_nc, -15.0, 15.0).astype(np.float16)
                if len(X_f_pred_can) > 0:
                    p_can = _predict_lgb_binary_logits(m_k, X_f_pred_can)
                    train_oof_lgb_logits[idx_can_out, k] = np.clip(p_can, -15.0, 15.0).astype(np.float16)
                del m_k
                if k in (0, 5, 8, 12, 18):
                    print(
                        f"[iter6][{regime}][lgb_oof][f{f_id}] k={k:02d} (>{THRESHOLDS[k]:.1f}m) "
                        f"pos={int(y_k_tr.sum()):,} iter={best_it} ({time.time() - tk:.1f}s)",
                        flush=True,
                    )
            del dtr_f, des_f
            gc.collect()
        lgb_oof_s = round(time.time() - t_oof, 2)

        # 1b. LGBM Full Regime (19 thresholds, Val ES, saved immediately to disk)
        t_full = time.time()
        X_full_lgb = (
            apply_v6_tabular_modality_dropout(X_tr_nc, feature_cols, nullable_cols, p=md_p, seed=42, in_place=False)
            if (md_p > 0.0 and feature_cols is not None)
            else X_tr_nc
        )
        dtr_full = lgb.Dataset(
            X_full_lgb,
            label=(yb_tr_nc > 0).astype(np.int32),
            categorical_feature=cat_col_indices,
            params={"max_bin": lgb_max_bin},
            free_raw_data=True,
        ).construct()
        if md_p > 0.0 and feature_cols is not None:
            del X_full_lgb
            gc.collect()
        dva_full = lgb.Dataset(
            X_va_nc,
            label=(yb_va_nc > 0).astype(np.int32),
            categorical_feature=cat_col_indices,
            params={"max_bin": lgb_max_bin},
            reference=dtr_full,
            free_raw_data=True,
        ).construct()

        for k in range(NUM_THRESHOLDS):
            tk = time.time()
            y_k_tr = (yb_tr_nc > k).astype(np.int32)
            y_k_va = (yb_va_nc > k).astype(np.int32)
            m_k, best_it = _train_lgb_binary_head(
                dtr_full,
                dva_full,
                y_k_tr,
                y_k_va,
                {**lgb_params, "seed": 42 + k},
                lgb_rounds,
                "val",
                lgb_full_cap,
            )
            lgb_full_iters.append(best_it)
            _save_const_or_lgb(m_k, ITER6_MODEL_DIR / f"{pfx}_k{k:02d}_lgb.txt")
            z_va = _predict_lgb_binary_logits(m_k, X_va_all)
            val_lgb_logits[va_global_idx, k] = np.clip(z_va, -15.0, 15.0).astype(np.float16)
            del m_k
            print(
                f"[iter6][{regime}][lgb_full] k={k:02d} (>{THRESHOLDS[k]:.1f}m) "
                f"pos={int(y_k_tr.sum()):,} iter={best_it} ({time.time() - tk:.1f}s)",
                flush=True,
            )
        del dtr_full, dva_full
        gc.collect()
        lgb_full_s = round(time.time() - t_full, 2)

        # 1c. Tail Conditional Hazard Heads k=13..18: P(Y > e_k | Y > e_{k-1}, x)
        # Very fast (~1-3s per head) because conditioned on {Y > e_{k-1}}; used for Val comparison vs pure PAVA!
        t_cond = time.time()
        n_cond = NUM_THRESHOLDS - TAIL_COND_START
        oof_cond_logits = np.zeros((len(tr_nc_global_idx) + len(tr_can_global_idx), n_cond), dtype=np.float16)
        # Map global idx -> local regime position for conditional OOF storage
        reg_oof_map = np.full(len(train_oof_lgb_logits), -1, dtype=np.int32)
        reg_all_global = np.concatenate([tr_nc_global_idx, tr_can_global_idx])
        reg_oof_map[reg_all_global] = np.arange(len(reg_all_global), dtype=np.int32)
        val_cond_logits = np.zeros((len(X_va_all), n_cond), dtype=np.float16)

        for ci, k in enumerate(range(TAIL_COND_START, NUM_THRESHOLDS)):
            # Train OOF conditional heads
            for f_id in range(n_oof_folds):
                parent_tr = (folds_tr_nc != f_id) & (~es_tr_nc) & (yb_tr_nc > (k - 1))
                parent_es = (folds_tr_nc != f_id) & es_tr_nc & (yb_tr_nc > (k - 1))
                pred_nc_m = folds_tr_nc == f_id
                pred_can_m = folds_tr_can == f_id
                y_c_tr = (yb_tr_nc[parent_tr] > k).astype(np.int32)
                y_c_es = (yb_tr_nc[parent_es] > k).astype(np.int32)
                if len(y_c_tr) < 50 or int(y_c_tr.sum()) < 10 or int(y_c_tr.sum()) == len(y_c_tr) or len(y_c_es) < 10:
                    const_p = np.clip(float(np.mean(y_c_tr)) if len(y_c_tr) > 0 else 0.5, 1e-6, 1.0 - 1e-6)
                    const_l = float(_logit_np(np.array([const_p]))[0])
                    oof_cond_logits[reg_oof_map[tr_nc_global_idx[pred_nc_m]], ci] = np.float16(const_l)
                    if np.any(pred_can_m):
                        oof_cond_logits[reg_oof_map[tr_can_global_idx[pred_can_m]], ci] = np.float16(const_l)
                    continue
                X_c_tr_f = np.ascontiguousarray(X_tr_nc[parent_tr])
                if md_p > 0.0 and feature_cols is not None:
                    apply_v6_tabular_modality_dropout(
                        X_c_tr_f, feature_cols, nullable_cols, p=md_p, seed=2000 + f_id * 50 + k, in_place=True
                    )
                d_c_tr = lgb.Dataset(
                    X_c_tr_f,
                    label=y_c_tr,
                    categorical_feature=cat_col_indices,
                    params={"max_bin": lgb_max_bin},
                    free_raw_data=True,
                ).construct()
                del X_c_tr_f
                d_c_es = lgb.Dataset(
                    np.ascontiguousarray(X_tr_nc[parent_es]),
                    label=y_c_es,
                    categorical_feature=cat_col_indices,
                    params={"max_bin": lgb_max_bin},
                    reference=d_c_tr,
                    free_raw_data=True,
                ).construct()
                mc_f, _ = _train_lgb_binary_head(
                    d_c_tr,
                    d_c_es,
                    y_c_tr,
                    y_c_es,
                    {**lgb_params, "num_leaves": 31, "learning_rate": 0.05, "seed": 2000 + f_id * 50 + k},
                    200,
                    "es",
                    15.0,
                    early_stopping_rounds=20,
                )
                oof_cond_logits[reg_oof_map[tr_nc_global_idx[pred_nc_m]], ci] = np.clip(
                    _predict_lgb_binary_logits(mc_f, X_tr_nc[pred_nc_m]), -15.0, 15.0
                ).astype(np.float16)
                if np.any(pred_can_m):
                    oof_cond_logits[reg_oof_map[tr_can_global_idx[pred_can_m]], ci] = np.clip(
                        _predict_lgb_binary_logits(mc_f, X_tr_can[pred_can_m]), -15.0, 15.0
                    ).astype(np.float16)
                del d_c_tr, d_c_es, mc_f

            # Full conditional head
            p_tr_m = yb_tr_nc > (k - 1)
            p_va_m = yb_va_nc > (k - 1)
            y_c_tr = (yb_tr_nc[p_tr_m] > k).astype(np.int32)
            y_c_va = (yb_va_nc[p_va_m] > k).astype(np.int32)
            if len(y_c_tr) < 50 or int(y_c_tr.sum()) < 10 or int(y_c_tr.sum()) == len(y_c_tr) or len(y_c_va) < 10:
                const_p = np.clip(float(np.mean(y_c_tr)) if len(y_c_tr) > 0 else 0.5, 1e-6, 1.0 - 1e-6)
                mc_full: lgb.Booster | float = float(_logit_np(np.array([const_p]))[0])
                c_it = 0
            else:
                X_c_tr_full = np.ascontiguousarray(X_tr_nc[p_tr_m])
                if md_p > 0.0 and feature_cols is not None:
                    apply_v6_tabular_modality_dropout(
                        X_c_tr_full, feature_cols, nullable_cols, p=md_p, seed=3000 + k, in_place=True
                    )
                d_c_tr = lgb.Dataset(
                    X_c_tr_full,
                    label=y_c_tr,
                    categorical_feature=cat_col_indices,
                    params={"max_bin": lgb_max_bin},
                    free_raw_data=True,
                ).construct()
                del X_c_tr_full
                d_c_va = lgb.Dataset(
                    np.ascontiguousarray(X_va_nc[p_va_m]),
                    label=y_c_va,
                    categorical_feature=cat_col_indices,
                    params={"max_bin": lgb_max_bin},
                    reference=d_c_tr,
                    free_raw_data=True,
                ).construct()
                mc_full, c_it = _train_lgb_binary_head(
                    d_c_tr,
                    d_c_va,
                    y_c_tr,
                    y_c_va,
                    {**lgb_params, "num_leaves": 31, "learning_rate": 0.05, "seed": 3000 + k},
                    200,
                    "val",
                    20.0,
                    early_stopping_rounds=20,
                )
                del d_c_tr, d_c_va
            cond_iters.append(c_it)
            _save_const_or_lgb(mc_full, ITER6_MODEL_DIR / f"{pfx}_k{k:02d}_cond_lgb.txt")
            val_cond_logits[:, ci] = np.clip(_predict_lgb_binary_logits(mc_full, X_va_all), -15.0, 15.0).astype(np.float16)
            del mc_full
        gc.collect()
        cond_s = round(time.time() - t_cond, 2)
        print(f"[iter6][{regime}][cond_tail k=13..18] iters={cond_iters} ({cond_s:.1f}s)", flush=True)

    # 2. Family 2 Diversity Heads on ALT_THRESH_INDICES (8 highest-CRPS-weight thresholds)
    alt_oof_iters: list[list[int]] = [[] for _ in range(n_oof_folds)]
    alt_full_iters: list[int] = []
    alt_s = 0.0
    if run_alt:
        assert train_oof_alt_logits is not None and val_alt_logits is not None
        t_alt = time.time()
        alt_budget_deadline = t_alt + alt_regime_budget_s
        alt_full_cap = args.fv_alt_full_cap_s if is_fv else args.rv_alt_full_cap_s
        alt_oof_cap = args.fv_alt_oof_cap_s if is_fv else args.rv_alt_oof_cap_s
        alt_rounds = args.fv_alt_rounds if is_fv else args.rv_alt_rounds

        if alt_family == "xgb":
            xgb_max_bin = 128 if len(X_tr_nc) > 3_000_000 else 255

            class _ChunkMatrixIter(xgb.DataIter):
                def __init__(
                    self,
                    X_src: np.ndarray,
                    idx: np.ndarray | None,
                    y_src: np.ndarray,
                    chunk_rows: int = 400_000,
                    drop_p: float = 0.0,
                    drop_seed: int = 42,
                ) -> None:
                    super().__init__()
                    self._X = X_src
                    self._idx = idx
                    self._y = y_src
                    self._n = len(idx) if idx is not None else len(X_src)
                    self._chunk = chunk_rows
                    self._pos = 0
                    self._drop_p = float(drop_p)
                    self._drop_seed = int(drop_seed)
                    self._rng = np.random.default_rng(self._drop_seed)

                def next(self, input_data) -> int:
                    if self._pos >= self._n:
                        return 0
                    end = min(self._n, self._pos + self._chunk)
                    if self._idx is not None:
                        sl = self._idx[self._pos : end]
                        x_b = np.ascontiguousarray(self._X[sl])
                        y_b = self._y[sl]
                    else:
                        x_b = self._X[self._pos : end]
                        if self._drop_p > 0.0 and (md_null_idx or md_zero_idx):
                            x_b = np.array(x_b, copy=True)
                        y_b = self._y[self._pos : end]
                    if self._drop_p > 0.0 and (md_null_idx or md_zero_idx):
                        drop_rows = self._rng.random(len(x_b)) < self._drop_p
                        if np.any(drop_rows):
                            for j in md_null_idx:
                                x_b[drop_rows, j] = np.nan
                            for j in md_zero_idx:
                                x_b[drop_rows, j] = 0.0
                    self._pos = end
                    input_data(data=x_b, label=y_b)
                    return 1

                def reset(self) -> None:
                    self._pos = 0
                    self._rng = np.random.default_rng(self._drop_seed)

            xgb_params: dict[str, Any] = {
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "tree_method": "hist",
                "max_bin": xgb_max_bin,
                "max_depth": 7,
                "learning_rate": args.fv_alt_lr if is_fv else args.rv_alt_lr,
                "subsample": 0.8,
                "colsample_bytree": 0.75,
                "reg_lambda": 5.0,
                "min_child_weight": 100.0,
                "nthread": gpu_nthread,
                "seed": 42,
            }
            if use_cuda:
                xgb_params["device"] = "cuda"
            # OOF Folds (chunked DataIter avoids allocating multi-GiB X_f_tr copies)
            for f_id in range(n_oof_folds):
                tr_idx = np.where((folds_tr_nc != f_id) & (~es_tr_nc))[0]
                es_idx = np.where((folds_tr_nc != f_id) & es_tr_nc)[0]
                pred_nc_m = folds_tr_nc == f_id
                pred_can_m = folds_tr_can == f_id

                X_f_pred_nc = X_tr_nc[pred_nc_m]
                X_f_pred_can = X_tr_can[pred_can_m]
                idx_nc_out = tr_nc_global_idx[pred_nc_m]
                idx_can_out = tr_can_global_idx[pred_can_m]
                yb_f_tr = yb_tr_nc[tr_idx]
                yb_f_es = yb_tr_nc[es_idx]

                dx_tr = xgb.QuantileDMatrix(
                    _ChunkMatrixIter(
                        X_tr_nc, tr_idx, (yb_tr_nc > 0).astype(np.int32), drop_p=md_p, drop_seed=4100 + f_id
                    ),
                    missing=np.nan,
                    max_bin=xgb_max_bin,
                )
                dx_es = xgb.QuantileDMatrix(
                    _ChunkMatrixIter(X_tr_nc, es_idx, (yb_tr_nc > 0).astype(np.int32)),
                    ref=dx_tr,
                    missing=np.nan,
                    max_bin=xgb_max_bin,
                )

                for pos, k in enumerate(ALT_THRESH_INDICES):
                    rem = alt_budget_deadline - time.time()
                    eff_cap = max(5.0, min(alt_oof_cap, rem / max(1, (n_oof_folds - f_id) * (len(ALT_THRESH_INDICES) - pos) + len(ALT_THRESH_INDICES))))
                    y_k_tr = (yb_f_tr > k).astype(np.int32)
                    y_k_es = (yb_f_es > k).astype(np.int32)
                    m_x, best_it = _train_xgb_binary_head(
                        dx_tr,
                        dx_es,
                        y_k_tr,
                        y_k_es,
                        {**xgb_params, "seed": 4100 + f_id * 100 + k},
                        alt_rounds,
                        "es",
                        eff_cap,
                    )
                    alt_oof_iters[f_id].append(best_it)
                    train_oof_alt_logits[idx_nc_out, pos] = np.clip(
                        _predict_xgb_binary_logits(m_x, X_f_pred_nc), -15.0, 15.0
                    ).astype(np.float16)
                    if len(X_f_pred_can) > 0:
                        train_oof_alt_logits[idx_can_out, pos] = np.clip(
                            _predict_xgb_binary_logits(m_x, X_f_pred_can), -15.0, 15.0
                        ).astype(np.float16)
                    del m_x
                del dx_tr, dx_es, X_f_pred_nc, X_f_pred_can
                gc.collect()

            # Full Regime XGB (chunked QuantileDMatrix keeps peak RSS <= 18 GiB)
            dx_full = xgb.QuantileDMatrix(
                _ChunkMatrixIter(X_tr_nc, None, (yb_tr_nc > 0).astype(np.int32), drop_p=md_p, drop_seed=5000),
                missing=np.nan,
                max_bin=xgb_max_bin,
            )
            dx_va = xgb.QuantileDMatrix(X_va_nc, label=(yb_va_nc > 0).astype(np.int32), ref=dx_full, missing=np.nan, max_bin=xgb_max_bin)
            for pos, k in enumerate(ALT_THRESH_INDICES):
                tk = time.time()
                rem = alt_budget_deadline - time.time()
                eff_cap = max(6.0, min(alt_full_cap, rem / max(1, len(ALT_THRESH_INDICES) - pos)))
                y_k_tr = (yb_tr_nc > k).astype(np.int32)
                y_k_va = (yb_va_nc > k).astype(np.int32)
                m_x, best_it = _train_xgb_binary_head(
                    dx_full,
                    dx_va,
                    y_k_tr,
                    y_k_va,
                    {**xgb_params, "seed": 5000 + k},
                    alt_rounds,
                    "val",
                    eff_cap,
                )
                alt_full_iters.append(best_it)
                _save_const_or_xgb(m_x, ITER6_MODEL_DIR / f"{pfx}_k{k:02d}_xgb.ubj")
                val_alt_logits[va_global_idx, pos] = np.clip(
                    _predict_xgb_binary_logits(m_x, X_va_all), -15.0, 15.0
                ).astype(np.float16)
                del m_x
                print(
                    f"[iter6][{regime}][xgb_full] k={k:02d} (>{THRESHOLDS[k]:.1f}m) iter={best_it} ({time.time() - tk:.1f}s)",
                    flush=True,
                )
            del dx_full, dx_va
            gc.collect()
        else:
            # CatBoost binary diversity heads (capped by estimated seconds per iter)
            n_b = min(400_000, len(X_tr_nc))
            tb = time.time()
            cb_b = _fit_catboost_safe(
                {
                    "iterations": 25,
                    "depth": 6,
                    "learning_rate": 0.08,
                    "loss_function": "Logloss",
                    "border_count": 128,
                    "rsm": 0.7,
                    "bootstrap_type": "Bernoulli",
                    "subsample": 0.8,
                    "thread_count": gpu_nthread,
                    "random_seed": 42,
                    "allow_writing_files": False,
                    "verbose": 0,
                },
                X_tr_nc[:n_b],
                (yb_tr_nc[:n_b] > 5).astype(np.int32),
                use_gpu=use_cuda,
            )
            sec_per_it_full = ((time.time() - tb) / 25.0) * (len(X_tr_nc) / max(1, n_b))
            del cb_b
            cb_full_iters_cap = min(alt_rounds, max(40, int(alt_full_cap / max(0.05, sec_per_it_full))))
            cb_oof_iters_cap = min(alt_rounds, max(35, int(alt_oof_cap / max(0.03, sec_per_it_full * 0.45))))

            for f_id in range(n_oof_folds):
                tr_m = (folds_tr_nc != f_id) & (~es_tr_nc)
                es_m = (folds_tr_nc != f_id) & es_tr_nc
                pred_nc_m = folds_tr_nc == f_id
                pred_can_m = folds_tr_can == f_id
                X_f_tr, X_f_es = np.ascontiguousarray(X_tr_nc[tr_m]), np.ascontiguousarray(X_tr_nc[es_m])
                if md_p > 0.0 and feature_cols is not None:
                    apply_v6_tabular_modality_dropout(
                        X_f_tr, feature_cols, nullable_cols, p=md_p, seed=4100 + f_id, in_place=True
                    )
                yb_f_tr, yb_f_es = yb_tr_nc[tr_m], yb_tr_nc[es_m]
                idx_nc_out, idx_can_out = tr_nc_global_idx[pred_nc_m], tr_can_global_idx[pred_can_m]

                for pos, k in enumerate(ALT_THRESH_INDICES):
                    rem = alt_budget_deadline - time.time()
                    rem_heads = max(1, (n_oof_folds - f_id) * (len(ALT_THRESH_INDICES) - pos) + len(ALT_THRESH_INDICES))
                    eff_oof_iters = min(
                        cb_oof_iters_cap,
                        max(20, int((rem / rem_heads) / max(0.03, sec_per_it_full * 0.45))),
                    )
                    y_k_tr = (yb_f_tr > k).astype(np.int32)
                    y_k_es = (yb_f_es > k).astype(np.int32)
                    if int(y_k_tr.sum()) == 0 or int(y_k_tr.sum()) == len(y_k_tr):
                        c_l = float(_logit_np(np.array([np.clip(float(np.mean(y_k_tr)), 1e-6, 1.0 - 1e-6)]))[0])
                        train_oof_alt_logits[idx_nc_out, pos] = np.float16(c_l)
                        if np.any(pred_can_m):
                            train_oof_alt_logits[idx_can_out, pos] = np.float16(c_l)
                        alt_oof_iters[f_id].append(0)
                        continue
                    cb_f = _fit_catboost_safe(
                        {
                            "iterations": eff_oof_iters,
                            "depth": 6,
                            "learning_rate": 0.08,
                            "l2_leaf_reg": 5.0,
                            "loss_function": "Logloss",
                            "border_count": 128,
                            "rsm": 0.7,
                            "bootstrap_type": "Bernoulli",
                            "subsample": 0.8,
                            "thread_count": gpu_nthread,
                            "random_seed": 4100 + f_id * 100 + k,
                            "allow_writing_files": False,
                            "verbose": 0,
                        },
                        X_f_tr,
                        y_k_tr,
                        use_gpu=use_cuda,
                        eval_set=(X_f_es, y_k_es),
                        early_stopping_rounds=20,
                        verbose=False,
                    )
                    alt_oof_iters[f_id].append(int(cb_f.get_best_iteration()))
                    train_oof_alt_logits[idx_nc_out, pos] = np.clip(
                        _predict_cb_binary_logits(cb_f, X_tr_nc[pred_nc_m]), -15.0, 15.0
                    ).astype(np.float16)
                    if np.any(pred_can_m):
                        train_oof_alt_logits[idx_can_out, pos] = np.clip(
                            _predict_cb_binary_logits(cb_f, X_tr_can[pred_can_m]), -15.0, 15.0
                        ).astype(np.float16)
                    del cb_f
                del X_f_tr, X_f_es
                gc.collect()

            X_cb_full = (
                apply_v6_tabular_modality_dropout(X_tr_nc, feature_cols, nullable_cols, p=md_p, seed=5000, in_place=False)
                if (md_p > 0.0 and feature_cols is not None)
                else X_tr_nc
            )
            for pos, k in enumerate(ALT_THRESH_INDICES):
                tk = time.time()
                rem = alt_budget_deadline - tk
                eff_full_iters = min(
                    cb_full_iters_cap,
                    max(25, int((rem / max(1, len(ALT_THRESH_INDICES) - pos)) / max(0.05, sec_per_it_full))),
                )
                y_k_tr = (yb_tr_nc > k).astype(np.int32)
                y_k_va = (yb_va_nc > k).astype(np.int32)
                if int(y_k_tr.sum()) == 0 or int(y_k_tr.sum()) == len(y_k_tr):
                    cb_m: CatBoostClassifier | float = float(
                        _logit_np(np.array([np.clip(float(np.mean(y_k_tr)), 1e-6, 1.0 - 1e-6)]))[0]
                    )
                    best_it = 0
                else:
                    cb_m = _fit_catboost_safe(
                        {
                            "iterations": eff_full_iters,
                            "depth": 6,
                            "learning_rate": 0.08,
                            "l2_leaf_reg": 5.0,
                            "loss_function": "Logloss",
                            "border_count": 128,
                            "rsm": 0.7,
                            "bootstrap_type": "Bernoulli",
                            "subsample": 0.8,
                            "thread_count": gpu_nthread,
                            "random_seed": 5000 + k,
                            "allow_writing_files": False,
                            "verbose": 0,
                        },
                        X_cb_full,
                        y_k_tr,
                        use_gpu=use_cuda,
                        eval_set=(X_va_nc, y_k_va),
                        early_stopping_rounds=20,
                        verbose=False,
                    )
                    best_it = int(cb_m.get_best_iteration())
                alt_full_iters.append(best_it)
                _save_const_or_cb(cb_m, ITER6_MODEL_DIR / f"{pfx}_k{k:02d}_cb.cbm")
                val_alt_logits[va_global_idx, pos] = np.clip(
                    _predict_cb_binary_logits(cb_m, X_va_all), -15.0, 15.0
                ).astype(np.float16)
                del cb_m
                print(
                    f"[iter6][{regime}][cb_full] k={k:02d} (>{THRESHOLDS[k]:.1f}m) iter={best_it} ({time.time() - tk:.1f}s)",
                    flush=True,
                )
            if md_p > 0.0 and feature_cols is not None:
                del X_cb_full
            gc.collect()

        alt_s = round(time.time() - t_alt, 2)
    return {
        "regime": regime,
        "lgb_oof_s": lgb_oof_s,
        "lgb_full_s": lgb_full_s,
        "cond_tail_s": cond_s,
        "alt_s": alt_s,
        "total_s": round(time.time() - t_reg, 2),
        "lgb_full_iters": lgb_full_iters,
        "lgb_oof_iters": lgb_oof_iters,
        "cond_iters": cond_iters,
        "alt_family": alt_family,
        "alt_full_iters": alt_full_iters,
        "alt_oof_iters": alt_oof_iters,
        "reg_oof_map": reg_oof_map,
        "oof_cond_logits": oof_cond_logits,
        "val_cond_logits": val_cond_logits,
    }


# ---------------------------------------------------------------------------
# Val Threshold Blending, Tail Chaining Selection, PAVA & Direct-CRPS Calibration
# ---------------------------------------------------------------------------


def _apply_regime_survival_to_pmf(
    z_lgb: np.ndarray,
    z_alt: np.ndarray,
    z_cond: np.ndarray | None,
    alphas: list[float],
    beta_cond_tail: float,
    a_surv: float,
    b_surv: float,
    c_tail: float,
    t_pmf: float,
    chunk_size: int = 200_000,
) -> np.ndarray:
    """Convert raw threshold logits -> blended survival -> calibration -> exact PAVA -> 20-bin PMF."""
    n = len(z_lgb)
    pmf_out = np.empty((n, NUM_BINS), dtype=np.float64)
    if n == 0:
        return pmf_out

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        S = _sigmoid_np(z_lgb[start:end].astype(np.float64))
        for pos, k in enumerate(ALT_THRESH_INDICES):
            ak = float(alphas[pos])
            if ak > 0.0:
                S_a = _sigmoid_np(z_alt[start:end, pos].astype(np.float64))
                S[:, k] = (1.0 - ak) * S[:, k] + ak * S_a

        if z_cond is not None and beta_cond_tail > 0.0:
            S_cond = S[:, TAIL_COND_START - 1].copy()
            for ci, k in enumerate(range(TAIL_COND_START, NUM_THRESHOLDS)):
                h_k = _sigmoid_np(z_cond[start:end, ci].astype(np.float64))
                S_cond = S_cond * h_k
                S[:, k] = (1.0 - beta_cond_tail) * S[:, k] + beta_cond_tail * S_cond

        if abs(a_surv - 1.0) > 1e-6 or abs(b_surv) > 1e-6 or abs(c_tail) > 1e-6:
            z_cal = a_surv * _logit_np(S) + b_surv + c_tail * _LOG_THRESH_U[None, :]
            S = _sigmoid_np(z_cal)

        S_mono = pava_nonincreasing(S, chunk_size=chunk_size)
        pmf_blk = survival_to_pmf(S_mono, eps=1e-7)
        if abs(t_pmf - 1.0) > 1e-6:
            pmf_blk = apply_temperature_to_probs(pmf_blk, t_pmf, eps=1e-7)
            np.maximum(pmf_blk, 1e-7, out=pmf_blk)
            pmf_blk /= np.sum(pmf_blk, axis=1, keepdims=True)
        pmf_out[start:end] = pmf_blk
    return pmf_out


def fit_regime_survival_calibration_on_val(
    regime: str,
    val_z_lgb_reg: np.ndarray,
    val_z_alt_reg: np.ndarray,
    val_z_cond_reg: np.ndarray | None,
    y_delay_val_reg: np.ndarray,
    y_canceled_val_reg: np.ndarray,
) -> dict[str, Any]:
    """Fit per-threshold dual-family alpha_k, tail chaining beta, and Direct-CRPS calibration on Val[regime]."""
    nc = y_canceled_val_reg == 0
    yd_nc = np.asarray(y_delay_val_reg[nc], dtype=np.float64)
    yb_nc = delay_to_bin(yd_nc)

    z_lgb_nc = val_z_lgb_reg[nc]
    z_alt_nc = val_z_alt_reg[nc]
    z_cond_nc = val_z_cond_reg[nc] if val_z_cond_reg is not None else None

    # 1. Fit alpha_k in [0, 1] on Val Brier score for each of the 8 dual-family thresholds
    alphas: list[float] = []
    thresh_blend_log: dict[str, Any] = {}
    alpha_grid = np.linspace(0.0, 1.0, 41)
    for pos, k in enumerate(ALT_THRESH_INDICES):
        y_k = (yb_nc > k).astype(np.float64)
        s_l = np.clip(_sigmoid_np(z_lgb_nc[:, k].astype(np.float64)), 1e-6, 1.0 - 1e-6)
        s_a = np.clip(_sigmoid_np(z_alt_nc[:, pos].astype(np.float64)), 1e-6, 1.0 - 1e-6)
        br_l = float(np.mean((s_l - y_k) ** 2))
        br_a = float(np.mean((s_a - y_k) ** 2))
        best_a = 0.0
        best_br = br_l
        for a_cand in alpha_grid:
            s_b = (1.0 - a_cand) * s_l + a_cand * s_a
            br_b = float(np.mean((s_b - y_k) ** 2))
            if br_b < best_br - 1e-7:
                best_br = br_b
                best_a = float(a_cand)
        s_best = np.clip((1.0 - best_a) * s_l + best_a * s_a, 1e-6, 1.0 - 1e-6)
        alphas.append(round(best_a, 4))
        thresh_blend_log[f"k{k:02d}_gt{THRESHOLDS[k]}"] = {
            "alpha_alt": round(best_a, 4),
            "lgb_brier": round(br_l, 6),
            "alt_brier": round(br_a, 6),
            "blend_brier": round(best_br, 6),
            "lgb_logloss": round(float(log_loss(y_k, s_l, labels=[0, 1])), 6),
            "blend_logloss": round(float(log_loss(y_k, s_best, labels=[0, 1])), 6),
        }
    print(f"[iter6][{regime}][Val Blend] alphas={dict(zip(ALT_THRESH_INDICES, alphas))}", flush=True)

    # 2. Compare pure PAVA unconditional survival vs conditional hazard chaining for k >= 13
    beta_candidates = [0.0, 0.25, 0.5, 0.75, 1.0] if z_cond_nc is not None else [0.0]
    beta_scores: dict[str, Any] = {}
    best_beta = 0.0
    best_beta_crps = float("inf")
    for b_cand in beta_candidates:
        pmf_b = _apply_regime_survival_to_pmf(z_lgb_nc, z_alt_nc, z_cond_nc, alphas, b_cand, 1.0, 0.0, 0.0, 1.0)
        m_b = _eval_pmf_metrics(pmf_b, yd_nc, yb_nc)
        beta_scores[f"beta_{b_cand:.2f}"] = m_b
        if m_b["crps_min"] < best_beta_crps - 1e-6:
            best_beta_crps = m_b["crps_min"]
            best_beta = float(b_cand)
    print(f"[iter6][{regime}][Val Tail Cond] best_beta={best_beta:.2f} -> {beta_scores[f'beta_{best_beta:.2f}']}", flush=True)

    # 3. Uncalibrated PAVA PMF baseline + 1D temperature baseline
    pmf_raw = _apply_regime_survival_to_pmf(z_lgb_nc, z_alt_nc, z_cond_nc, alphas, best_beta, 1.0, 0.0, 0.0, 1.0)
    raw_metrics = _eval_pmf_metrics(pmf_raw, yd_nc, yb_nc)
    t_1d, _ = tune_pmf_temperature(pmf_raw, y_delay_val_reg[nc], np.zeros(len(yd_nc), dtype=np.int8), is_logits=False, sample_cap=300_000)
    pmf_1d = apply_temperature_to_probs(pmf_raw, t_1d, eps=1e-7)
    pmf_1d /= np.sum(pmf_1d, axis=1, keepdims=True)
    t1d_metrics = _eval_pmf_metrics(pmf_1d, yd_nc, yb_nc)
    del pmf_raw, pmf_1d

    # 4. Direct-CRPS 4-parameter calibration (a_surv, b_surv, c_tail, T_pmf) subject to Cov90 in [0.895, 0.915]
    n_nc = len(yd_nc)
    step = max(1, n_nc // 250_000)
    zl_sub = z_lgb_nc[::step]
    za_sub = z_alt_nc[::step]
    zc_sub = z_cond_nc[::step] if z_cond_nc is not None else None
    yd_sub = yd_nc[::step]

    def _eval_params_sub(theta: np.ndarray) -> float:
        a_s = float(np.clip(theta[0], 0.55, 1.45))
        b_s = float(np.clip(theta[1], -0.45, 0.45))
        c_t = float(np.clip(theta[2], -0.45, 0.45))
        t_p = float(np.clip(theta[3], 0.65, 1.50))
        # Soft bounds penalty
        bound_pen = (
            10.0 * max(0.0, abs(theta[0] - a_s))
            + 10.0 * max(0.0, abs(theta[1] - b_s))
            + 10.0 * max(0.0, abs(theta[2] - c_t))
            + 10.0 * max(0.0, abs(theta[3] - t_p))
        )
        pmf_c = _apply_regime_survival_to_pmf(zl_sub, za_sub, zc_sub, alphas, best_beta, a_s, b_s, c_t, t_p, chunk_size=260_000)
        crps = compute_pmf_crps(pmf_c, yd_sub)
        cdf = np.cumsum(pmf_c, axis=1)
        cdf[:, -1] = 1.0
        q90 = BIN_CENTERS[np.argmax(cdf >= 0.90, axis=1)]
        cov90 = float(np.mean(yd_sub <= q90))
        cov_pen = 0.0
        if cov90 < 0.895:
            cov_pen = 10.0 * (0.895 - cov90 + 0.005)
        elif cov90 > 0.915:
            cov_pen = 10.0 * (cov90 - 0.915 + 0.005)
        return crps + cov_pen + bound_pen

    candidates_theta = [
        (1.0, 0.0, 0.0, 1.0),
        (1.0, 0.0, 0.0, float(t_1d)),
    ]
    for init in [np.array([1.0, 0.0, 0.0, float(t_1d)]), np.array([0.92, 0.05, 0.05, 1.05])]:
        res = minimize(
            _eval_params_sub,
            init,
            method="Nelder-Mead",
            options={"maxiter": 75, "xatol": 5e-3, "fatol": 1e-5},
        )
        candidates_theta.append(
            (
                round(float(np.clip(res.x[0], 0.55, 1.45)), 4),
                round(float(np.clip(res.x[1], -0.45, 0.45)), 4),
                round(float(np.clip(res.x[2], -0.45, 0.45)), 4),
                round(float(np.clip(res.x[3], 0.65, 1.50)), 4),
            )
        )

    # Evaluate all candidates on 100% of Val[regime]
    best_cand = (1.0, 0.0, 0.0, float(t_1d))
    best_metrics = t1d_metrics
    valid_cands: list[tuple[tuple[float, float, float, float], dict[str, float]]] = []
    all_cands: list[tuple[tuple[float, float, float, float], dict[str, float]]] = []

    for th in dict.fromkeys(candidates_theta):
        pmf_f = _apply_regime_survival_to_pmf(z_lgb_nc, z_alt_nc, z_cond_nc, alphas, best_beta, *th)
        m_f = _eval_pmf_metrics(pmf_f, yd_nc, yb_nc)
        all_cands.append((th, m_f))
        if 0.895 <= m_f["cov_le_q90"] <= 0.915:
            valid_cands.append((th, m_f))
        del pmf_f

    if valid_cands:
        best_cand, best_metrics = min(valid_cands, key=lambda item: item[1]["crps_min"])
    else:
        # Fallback sweep on b_surv / T_pmf if initial candidates fell slightly outside [0.895, 0.915]
        for b_try in (-0.12, -0.06, 0.0, 0.06, 0.12, 0.18):
            for t_try in (0.90, 1.00, 1.10, 1.20):
                th = (1.0, b_try, 0.0, t_try)
                pmf_f = _apply_regime_survival_to_pmf(z_lgb_nc, z_alt_nc, z_cond_nc, alphas, best_beta, *th)
                m_f = _eval_pmf_metrics(pmf_f, yd_nc, yb_nc)
                all_cands.append((th, m_f))
                if 0.895 <= m_f["cov_le_q90"] <= 0.915:
                    valid_cands.append((th, m_f))
                del pmf_f
        if valid_cands:
            best_cand, best_metrics = min(valid_cands, key=lambda item: item[1]["crps_min"])
        else:
            best_cand, best_metrics = min(
                all_cands,
                key=lambda item: (max(0.0, 0.895 - item[1]["cov_le_q90"], item[1]["cov_le_q90"] - 0.915), item[1]["crps_min"]),
            )

    print(
        f"[iter6][{regime}][Val Calibration] BEFORE=(CRPS={raw_metrics['crps_min']:.5f}, Cov90={raw_metrics['cov_le_q90']:.4f}, "
        f"Bias={raw_metrics['bias_min']:+.4f}) | 1D_T({t_1d:.3f})=(CRPS={t1d_metrics['crps_min']:.5f}, Cov90={t1d_metrics['cov_le_q90']:.4f}) | "
        f"AFTER(a={best_cand[0]}, b={best_cand[1]}, c={best_cand[2]}, T={best_cand[3]})="
        f"(CRPS={best_metrics['crps_min']:.5f}, MAE={best_metrics['mae_min']:.5f}, Bias={best_metrics['bias_min']:+.4f}, "
        f"Br>6={best_metrics['brier_gt6']:.5f}, Br>15={best_metrics['brier_gt15']:.5f}, Cov90={best_metrics['cov_le_q90']:.4f})",
        flush=True,
    )
    return {
        "regime": regime,
        "alphas": alphas,
        "alt_thresh_indices": ALT_THRESH_INDICES,
        "thresh_blend_log": thresh_blend_log,
        "best_beta_cond_tail": best_beta,
        "tail_cond_comparison": beta_scores,
        "uncalibrated_metrics": raw_metrics,
        "temp_1d": float(t_1d),
        "temp_1d_metrics": t1d_metrics,
        "cal_params": {
            "a_surv": best_cand[0],
            "b_surv": best_cand[1],
            "c_tail": best_cand[2],
            "t_pmf": best_cand[3],
        },
        "calibrated_metrics": best_metrics,
    }


def _routed_survival_to_log_pmf(
    is_reg: np.ndarray,
    z_lgb: np.ndarray,
    z_alt: np.ndarray,
    z_cond_fv: np.ndarray | None,
    z_cond_rv: np.ndarray | None,
    fv_cal_cfg: dict[str, Any],
    rv_cal_cfg: dict[str, Any],
    reg_oof_map_fv: np.ndarray | None = None,
    reg_oof_map_rv: np.ndarray | None = None,
) -> np.ndarray:
    """Apply FV/RV calibration + PAVA -> (N, 20) float32 log-probabilities in memory-safe chunks."""
    n = len(is_reg)
    out = np.empty((n, NUM_BINS), dtype=np.float32)
    fv_idx = np.where(~is_reg)[0]
    rv_idx = np.where(is_reg)[0]

    for idx_arr, z_c, oof_map, cfg in [
        (fv_idx, z_cond_fv, reg_oof_map_fv, fv_cal_cfg),
        (rv_idx, z_cond_rv, reg_oof_map_rv, rv_cal_cfg),
    ]:
        if len(idx_arr) == 0:
            continue
        cp = cfg["cal_params"]
        for start in range(0, len(idx_arr), 250_000):
            sl = idx_arr[start : start + 250_000]
            zc_sl = None
            if z_c is not None:
                zc_sl = z_c[oof_map[sl]] if oof_map is not None else z_c[sl]
            pmf = _apply_regime_survival_to_pmf(
                z_lgb[sl],
                z_alt[sl],
                zc_sl,
                cfg["alphas"],
                cfg["best_beta_cond_tail"],
                cp["a_surv"],
                cp["b_surv"],
                cp["c_tail"],
                cp["t_pmf"],
                chunk_size=250_000,
            )
            out[sl] = np.clip(np.log(np.maximum(pmf, 1e-7)), -25.0, 0.0).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Held-Out Inference Loading Saved Threshold Checkpoints One-by-One
# ---------------------------------------------------------------------------


def predict_split_from_saved_models(
    X_split: np.ndarray,
    reg_col_idx: int,
    alt_family: str,
    fv_cal_cfg: dict[str, Any],
    rv_cal_cfg: dict[str, Any],
    *,
    rv_col_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Score a held-out split by loading each saved threshold Booster one-by-one (tiny RAM)."""
    n = len(X_split)
    is_reg = X_split[:, reg_col_idx] >= 0.5
    fv_mask = ~is_reg
    rv_mask = is_reg
    out = np.empty((n, NUM_BINS), dtype=np.float32)

    for pfx, mask, cfg in [("fv", fv_mask, fv_cal_cfg), ("rv", rv_mask, rv_cal_cfg)]:
        if not np.any(mask):
            continue
        X_sub = np.ascontiguousarray(X_split[mask][:, rv_col_mask] if (pfx == "rv" and rv_col_mask is not None) else X_split[mask])
        m_n = len(X_sub)
        z_lgb = np.empty((m_n, NUM_THRESHOLDS), dtype=np.float16)
        z_alt = np.empty((m_n, len(ALT_THRESH_INDICES)), dtype=np.float16)

        for k in range(NUM_THRESHOLDS):
            m_k = _load_const_or_lgb(ITER6_MODEL_DIR / f"{pfx}_k{k:02d}_lgb.txt")
            z_lgb[:, k] = np.clip(_predict_lgb_binary_logits(m_k, X_sub), -15.0, 15.0).astype(np.float16)
            del m_k

        for pos, k in enumerate(ALT_THRESH_INDICES):
            if alt_family == "xgb":
                m_a = _load_const_or_xgb(ITER6_MODEL_DIR / f"{pfx}_k{k:02d}_xgb.ubj")
                z_alt[:, pos] = np.clip(_predict_xgb_binary_logits(m_a, X_sub), -15.0, 15.0).astype(np.float16)
            else:
                m_a = _load_const_or_cb(ITER6_MODEL_DIR / f"{pfx}_k{k:02d}_cb.cbm")
                z_alt[:, pos] = np.clip(_predict_cb_binary_logits(m_a, X_sub), -15.0, 15.0).astype(np.float16)
            del m_a

        z_cond = None
        if cfg["best_beta_cond_tail"] > 0.0:
            n_cond = NUM_THRESHOLDS - TAIL_COND_START
            z_cond = np.empty((m_n, n_cond), dtype=np.float16)
            for ci, k in enumerate(range(TAIL_COND_START, NUM_THRESHOLDS)):
                mc = _load_const_or_lgb(ITER6_MODEL_DIR / f"{pfx}_k{k:02d}_cond_lgb.txt")
                z_cond[:, ci] = np.clip(_predict_lgb_binary_logits(mc, X_sub), -15.0, 15.0).astype(np.float16)
                del mc

        cp = cfg["cal_params"]
        pmf_sub = _apply_regime_survival_to_pmf(
            z_lgb,
            z_alt,
            z_cond,
            cfg["alphas"],
            cfg["best_beta_cond_tail"],
            cp["a_surv"],
            cp["b_surv"],
            cp["c_tail"],
            cp["t_pmf"],
            chunk_size=250_000,
        )
        out[mask] = np.clip(np.log(np.maximum(pmf_sub, 1e-7)), -25.0, 0.0).astype(np.float32)
        del X_sub, z_lgb, z_alt, z_cond, pmf_sub
    return out


# ---------------------------------------------------------------------------
# Smoke Test (~30s, zero writes to iter6/ or benchmarks/)
# ---------------------------------------------------------------------------


def run_smoke_test(args: argparse.Namespace) -> None:
    t0 = time.time()
    print("[iter6][smoke] Running end-to-end smoke test (zero writes to iter6/ or benchmarks/)...", flush=True)

    # 1. Verify exact vectorized PAVA against sklearn on random/adversarial curves
    from sklearn.isotonic import isotonic_regression

    rng = np.random.default_rng(123)
    S_adv = rng.uniform(-0.1, 1.1, size=(1000, NUM_THRESHOLDS))
    S_pava = pava_nonincreasing(S_adv, chunk_size=300)
    S_sk = np.array([np.clip(1.0 - isotonic_regression(1.0 - r, increasing=True), 0.0, 1.0) for r in S_adv])
    assert np.max(np.abs(S_pava - S_sk)) < 1e-11, "PAVA mismatch vs sklearn!"
    assert np.min(S_pava[:, :-1] - S_pava[:, 1:]) >= -1e-12, "PAVA non-monotonic!"
    pmf_adv = survival_to_pmf(S_pava)
    assert pmf_adv.shape == (1000, NUM_BINS) and np.all(pmf_adv >= 1e-7) and np.max(np.abs(pmf_adv.sum(axis=1) - 1.0)) < 1e-9

    # 2. Verify build_date_grouped_2folds matches 141d -> 71d / 70d and 8 ES days
    dates_141 = np.array([f"2026-07-{i+1:02d}" if i < 31 else f"2026-08-{i-30:02d}" if i < 62 else f"2026-09-{i-61:02d}" if i < 92 else f"2026-10-{i-91:02d}" if i < 123 else f"2026-11-{i-122:02d}" for i in range(141)])
    f141, es141 = build_date_grouped_2folds(dates_141)
    assert len(np.unique(dates_141[f141 == 0])) == 71 and len(np.unique(dates_141[f141 == 1])) == 70
    assert len(np.unique(dates_141[(f141 != 0) & es141])) == 8 and len(np.unique(dates_141[(f141 != 1) & es141])) == 8
    assert set(dates_141[f141 == 0]).isdisjoint(set(dates_141[f141 == 1]))

    # 3. Verify feature manifest & RV gating / legacy drop_wx_temp_c=True
    manifest = _load_manifest_v2()
    base_cols = list(manifest["all_cols"])
    nullable_cols = frozenset(manifest["nullable_cols"])
    assert len(base_cols) >= 140
    is_v4_schema = _schema_major(manifest.get("schema_version", "2.0")) >= 4
    active_cols = list(base_cols) if is_v4_schema else [c for c in base_cols if c != "wx_temp_c"]
    reg_idx = active_cols.index("is_regional")
    cat_cols = [c for c in ALL_CATEGORICAL_COLS if c in active_cols]
    cat_col_indices = [active_cols.index(c) for c in cat_cols]
    use_cuda = _resolve_gbdt_cuda(getattr(args, "device", "auto"))

    # 4. Load 24k Val rows + sample_routes_test
    n_smoke = 24_000
    X_all = _load_v2_float32_matrix(FEATURE_V2_FILES["val"], active_cols, nullable_cols, max_rows=n_smoke)
    snap_va = pq.read_table(SNAPSHOT_V2_FILES["val"], columns=["service_date", "y_delay_min", "y_canceled"]).slice(0, n_smoke)
    y_d = snap_va["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32)
    y_c = snap_va["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
    _assert_v2_key_alignment("sample_routes_test", FEATURE_V2_FILES["sample_routes_test"], SNAPSHOT_V2_FILES["sample_routes_test"], ["itinerary_id", "leg_idx"])
    X_sr_arr = _load_v2_float32_matrix(FEATURE_V2_FILES["sample_routes_test"], active_cols, nullable_cols, suffix="_arr")
    n_sr = int(X_sr_arr.shape[0])
    assert n_sr > 0 and X_sr_arr.shape[1] == len(active_cols)

    X_tr, X_va = X_all[:16_000], X_all[16_000:]
    yd_tr, yd_va = y_d[:16_000], y_d[16_000:]
    yc_tr, yc_va = y_c[:16_000], y_c[16_000:]
    yb_tr, yb_va = delay_to_bin(yd_tr), delay_to_bin(yd_va)
    if not np.any(X_tr[:, reg_idx] == 0):
        X_tr[:2000, reg_idx] = 0.0
    if not np.any(X_va[:, reg_idx] == 0):
        X_va[:1000, reg_idx] = 0.0

    # Synthetic 16-day 2-fold OOF check
    synth_dates = np.array([f"2026-10-{1 + (i % 16):02d}" for i in range(len(X_tr))])
    oof_folds, oof_es = build_date_grouped_2folds(synth_dates)

    # 5. Train miniature 19-threshold LGB + 8-threshold XGB in temp dir and test save/load/PAVA/calibration
    tmp_dir = Path("/tmp/iter6_smoke")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    global ITER6_MODEL_DIR
    orig_model_dir = ITER6_MODEL_DIR
    ITER6_MODEL_DIR = tmp_dir

    try:
        # Micro-benchmark check & blocked 3-fold sanity check
        f_b3, _ = build_blocked_3folds(synth_dates)
        assert len(np.unique(f_b3)) == 3
        nc_tr = yc_tr == 0
        bench = run_alt_family_micro_benchmark(X_tr, yb_tr, nc_tr, cat_col_indices, min(4, args.n_jobs), use_cuda=use_cuda)
        assert bench["chosen_alt_family"] in ("xgb", "cb")

        train_oof_lgb = np.zeros((len(X_tr), NUM_THRESHOLDS), dtype=np.float16)
        val_lgb = np.zeros((len(X_va), NUM_THRESHOLDS), dtype=np.float16)
        train_oof_alt = np.zeros((len(X_tr), len(ALT_THRESH_INDICES)), dtype=np.float16)
        val_alt = np.zeros((len(X_va), len(ALT_THRESH_INDICES)), dtype=np.float16)

        smoke_args = argparse.Namespace(**vars(args))
        smoke_args.fv_lgb_rounds = 4
        smoke_args.rv_lgb_rounds = 4
        smoke_args.fv_alt_rounds = 4
        smoke_args.rv_alt_rounds = 4
        smoke_args.fv_lgb_leaves = 15
        smoke_args.rv_lgb_leaves = 15

        reg_logs = {}
        reg_oof_maps = {}
        reg_cond_oof = {}
        reg_cond_val = {}
        va_masks = {}
        for r_val, r_name in [(0, "FV"), (1, "RV")]:
            tr_all_m = (X_tr[:, reg_idx] == r_val)
            tr_nc_m = tr_all_m & nc_tr
            tr_can_m = tr_all_m & (~nc_tr)
            va_all_m = X_va[:, reg_idx] == r_val
            va_nc_m = va_all_m & (yc_va == 0)
            va_masks[r_name] = va_all_m

            X_reg_tr_nc = np.ascontiguousarray(X_tr[tr_nc_m])
            X_reg_tr_can = np.ascontiguousarray(X_tr[tr_can_m])
            X_reg_va_all = np.ascontiguousarray(X_va[va_all_m])
            X_reg_va_nc = np.ascontiguousarray(X_va[va_nc_m])
            yb_reg_tr_nc = yb_tr[tr_nc_m]
            f_reg_tr_nc = oof_folds[tr_nc_m]
            es_reg_tr_nc = oof_es[tr_nc_m]
            f_reg_tr_can = oof_folds[tr_can_m]
            idx_reg_tr_nc = np.where(tr_nc_m)[0]
            idx_reg_tr_can = np.where(tr_can_m)[0]
            yb_reg_va_nc = yb_va[va_nc_m]
            idx_reg_va = np.where(va_all_m)[0]

            if r_name == "FV":
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fut_lgb = pool.submit(
                        train_regime_heads,
                        regime=r_name,
                        X_tr_nc=X_reg_tr_nc,
                        yb_tr_nc=yb_reg_tr_nc,
                        folds_tr_nc=f_reg_tr_nc,
                        es_tr_nc=es_reg_tr_nc,
                        X_tr_can=X_reg_tr_can,
                        folds_tr_can=f_reg_tr_can,
                        tr_nc_global_idx=idx_reg_tr_nc,
                        tr_can_global_idx=idx_reg_tr_can,
                        X_va_all=X_reg_va_all,
                        X_va_nc=X_reg_va_nc,
                        yb_va_nc=yb_reg_va_nc,
                        va_global_idx=idx_reg_va,
                        train_oof_lgb_logits=train_oof_lgb,
                        val_lgb_logits=val_lgb,
                        train_oof_alt_logits=None,
                        val_alt_logits=None,
                        cat_col_indices=cat_col_indices,
                        alt_family="xgb",
                        args=smoke_args,
                        alt_regime_budget_s=120.0,
                        use_cuda=use_cuda,
                        family_mode="lgb",
                        feature_cols=active_cols,
                        nullable_cols=nullable_cols,
                    )
                    fut_gpu = pool.submit(
                        train_regime_heads,
                        regime=r_name,
                        X_tr_nc=X_reg_tr_nc,
                        yb_tr_nc=yb_reg_tr_nc,
                        folds_tr_nc=f_reg_tr_nc,
                        es_tr_nc=es_reg_tr_nc,
                        X_tr_can=X_reg_tr_can,
                        folds_tr_can=f_reg_tr_can,
                        tr_nc_global_idx=idx_reg_tr_nc,
                        tr_can_global_idx=idx_reg_tr_can,
                        X_va_all=X_reg_va_all,
                        X_va_nc=X_reg_va_nc,
                        yb_va_nc=yb_reg_va_nc,
                        va_global_idx=idx_reg_va,
                        train_oof_lgb_logits=None,
                        val_lgb_logits=None,
                        train_oof_alt_logits=train_oof_alt,
                        val_alt_logits=val_alt,
                        cat_col_indices=cat_col_indices,
                        alt_family="xgb",
                        args=smoke_args,
                        alt_regime_budget_s=120.0,
                        use_cuda=use_cuda,
                        family_mode="gpu",
                        alt_n_jobs=min(2, args.n_jobs),
                        feature_cols=active_cols,
                        nullable_cols=nullable_cols,
                    )
                    info = fut_lgb.result()
                    g_info = fut_gpu.result()
                info["alt_s"] = g_info["alt_s"]
                info["alt_full_iters"] = g_info["alt_full_iters"]
                info["alt_oof_iters"] = g_info["alt_oof_iters"]
            else:
                info = train_regime_heads(
                    regime=r_name,
                    X_tr_nc=X_reg_tr_nc,
                    yb_tr_nc=yb_reg_tr_nc,
                    folds_tr_nc=f_reg_tr_nc,
                    es_tr_nc=es_reg_tr_nc,
                    X_tr_can=X_reg_tr_can,
                    folds_tr_can=f_reg_tr_can,
                    tr_nc_global_idx=idx_reg_tr_nc,
                    tr_can_global_idx=idx_reg_tr_can,
                    X_va_all=X_reg_va_all,
                    X_va_nc=X_reg_va_nc,
                    yb_va_nc=yb_reg_va_nc,
                    va_global_idx=idx_reg_va,
                    train_oof_lgb_logits=train_oof_lgb,
                    val_lgb_logits=val_lgb,
                    train_oof_alt_logits=train_oof_alt,
                    val_alt_logits=val_alt,
                    cat_col_indices=cat_col_indices,
                    alt_family="xgb",
                    args=smoke_args,
                    alt_regime_budget_s=120.0,
                    use_cuda=use_cuda,
                    family_mode="all",
                    feature_cols=active_cols,
                    nullable_cols=nullable_cols,
                )
            reg_logs[r_name] = info
            reg_oof_maps[r_name] = info["reg_oof_map"]
            reg_cond_oof[r_name] = info["oof_cond_logits"]
            reg_cond_val[r_name] = info["val_cond_logits"]

        fv_cal = fit_regime_survival_calibration_on_val(
            "FV-smoke",
            val_lgb[va_masks["FV"]],
            val_alt[va_masks["FV"]],
            reg_cond_val["FV"],
            yd_va[va_masks["FV"]],
            yc_va[va_masks["FV"]],
        )
        rv_cal = fit_regime_survival_calibration_on_val(
            "RV-smoke",
            val_lgb[va_masks["RV"]],
            val_alt[va_masks["RV"]],
            reg_cond_val["RV"],
            yd_va[va_masks["RV"]],
            yc_va[va_masks["RV"]],
        )

        val_cond_fv_full = np.zeros((len(X_va), NUM_THRESHOLDS - TAIL_COND_START), dtype=np.float16)
        val_cond_fv_full[va_masks["FV"]] = reg_cond_val["FV"]
        val_cond_rv_full = np.zeros((len(X_va), NUM_THRESHOLDS - TAIL_COND_START), dtype=np.float16)
        val_cond_rv_full[va_masks["RV"]] = reg_cond_val["RV"]
        val_lp = _routed_survival_to_log_pmf(
            X_va[:, reg_idx] >= 0.5,
            val_lgb,
            val_alt,
            val_cond_fv_full,
            val_cond_rv_full,
            fv_cal,
            rv_cal,
        )
        assert val_lp.shape == (len(X_va), NUM_BINS) and np.all(np.isfinite(val_lp))

        oof_lp = _routed_survival_to_log_pmf(
            X_tr[:, reg_idx] >= 0.5,
            train_oof_lgb,
            train_oof_alt,
            reg_cond_oof["FV"],
            reg_cond_oof["RV"],
            fv_cal,
            rv_cal,
            reg_oof_map_fv=reg_oof_maps["FV"],
            reg_oof_map_rv=reg_oof_maps["RV"],
        )
        assert oof_lp.shape == (len(X_tr), NUM_BINS) and np.all(np.isfinite(oof_lp))

        # Test empty-FV slice (RV only) & mixed sample_routes_test from saved models
        sr_lp = predict_split_from_saved_models(X_sr_arr, reg_idx, "xgb", fv_cal, rv_cal)
        rv_only_lp = predict_split_from_saved_models(X_va[va_masks["RV"]][:300], reg_idx, "xgb", fv_cal, rv_cal)
        fv_only_lp = predict_split_from_saved_models(X_va[va_masks["FV"]][:300], reg_idx, "xgb", fv_cal, rv_cal)
        assert sr_lp.shape == (n_sr, NUM_BINS) and np.all(np.isfinite(sr_lp))
        assert rv_only_lp.shape == (300, NUM_BINS) and np.all(np.isfinite(rv_only_lp))
        assert fv_only_lp.shape == (300, NUM_BINS) and np.all(np.isfinite(fv_only_lp))

        # Verify iter5 cancel_logits exist & finite
        c_sr_path = ITER5_PREDS_DIR / "sample_routes_test_cancel_logits.npy"
        if c_sr_path.exists():
            c_sr = np.load(c_sr_path)
            assert c_sr.shape == (n_sr,) and c_sr.dtype == np.float16 and np.all(np.isfinite(c_sr))
        else:
            c_sr = np.full(n_sr, -4.0, dtype=np.float16)
        bundle_sr = make_pmf_bundle(
            apply_temperature_to_logits(sr_lp, 1.0),
            1.0 / (1.0 + np.exp(-c_sr.astype(np.float64))),
            centers=BIN_CENTERS,
        )
        assert len(bundle_sr.p_cancel) == n_sr
        d16 = np.clip(sr_lp, -25.0, 0.0).astype(np.float16)
        assert d16.dtype == np.float16 and np.all(np.isfinite(d16))
        print(f"[iter6][smoke] ALL CHECKS PASSED in {time.time() - t0:.2f}s (peak RSS={_peak_rss_gib():.2f} GiB)!", flush=True)
    finally:
        ITER6_MODEL_DIR = orig_model_dir
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Full Phase C Iteration 6 Training & Evaluation Pipeline
# ---------------------------------------------------------------------------


def run_full_pipeline(args: argparse.Namespace) -> None:
    t_all = time.time()
    free_gib = _check_disk_budget()
    print(
        f"[iter6] Starting Overnight Phase C Iter 6 Direct-CRPS Ordinal Threshold GBDTs "
        f"(free disk={free_gib:.2f} GiB, n_jobs={args.n_jobs}, peak_rss={_peak_rss_gib():.2f} GiB)",
        flush=True,
    )

    manifest = _load_manifest_v2()
    base_cols: list[str] = list(manifest["all_cols"])
    nullable_cols = frozenset(manifest["nullable_cols"])
    assert len(base_cols) >= 140, f"Expected >= 140 feature cols, got {len(base_cols)}"

    # Iter 5 verified Val ablation: drop_wx_temp_c=True on v2/v3; v4/v5 keep wx_temp_c on FV & gate rv_gated_cols on RV
    is_v4_schema = _schema_major(manifest.get("schema_version", "2.0")) >= 4
    rv_gated_cols = frozenset(manifest.get("rv_gated_cols", ()))
    active_cols = list(base_cols) if is_v4_schema else [c for c in base_cols if c != "wx_temp_c"]
    reg_idx = active_cols.index("is_regional")
    cat_cols = [c for c in ALL_CATEGORICAL_COLS if c in active_cols]
    cat_col_indices = [active_cols.index(c) for c in cat_cols]
    if rv_gated_cols:
        rv_active_cols = [c for c in active_cols if c not in rv_gated_cols]
        rv_col_mask: np.ndarray | None = np.array([c not in rv_gated_cols for c in active_cols], dtype=bool)
        rv_cat_indices = [rv_active_cols.index(c) for c in cat_cols if c in rv_active_cols]
    else:
        rv_active_cols = list(active_cols)
        rv_col_mask = None
        rv_cat_indices = list(cat_col_indices)
    use_cuda = _resolve_gbdt_cuda(getattr(args, "device", "auto"))
    use_blocked_cv = bool(getattr(args, "blocked_cv", False))
    md_p = float(getattr(args, "modality_dropout_p", 0.0))
    if md_p < 0.0 or md_p > 1.0:
        raise ValueError(f"--modality-dropout-p must be in [0.0, 1.0], got {md_p}")
    model_families = str(getattr(args, "model_families", "all"))
    oof_folds_arg = int(getattr(args, "oof_folds", 0))
    n_oof_folds = oof_folds_arg if oof_folds_arg in (2, 3) else (3 if use_blocked_cv else 2)

    # 1. Verify 1:1 alignment across all 6 parquets (and 4 EvalDatasets in all/merge)
    t_al = time.time()
    _assert_v2_key_alignment("train_v2", FEATURE_V2_FILES["train"], SNAPSHOT_V2_FILES["train"], ["id", "t_now_utc"])
    _assert_v2_key_alignment("val", FEATURE_V2_FILES["val"], SNAPSHOT_V2_FILES["val"], ["id", "t_now_utc"])
    if model_families in ("all", "merge"):
        _assert_v2_key_alignment("test", FEATURE_V2_FILES["test"], SNAPSHOT_V2_FILES["test"], ["id", "t_now_utc"])
        _assert_v2_key_alignment("knockon_slice_test", FEATURE_V2_FILES["knockon_slice_test"], SNAPSHOT_V2_FILES["knockon_slice_test"], ["id", "t_now_utc"])
        _assert_v2_key_alignment("transfers_test", FEATURE_V2_FILES["transfers_test"], SNAPSHOT_V2_FILES["transfers_test"], ["id_A", "id_B", "t_now_utc"])
        _assert_v2_key_alignment("sample_routes_test", FEATURE_V2_FILES["sample_routes_test"], SNAPSHOT_V2_FILES["sample_routes_test"], ["itinerary_id", "leg_idx"])
        eval_ds = load_aligned_eval_datasets(snap_dir=SNAP_V2_DIR, feat_dir=FEAT_V2_DIR)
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
        print(f"[iter6] Verified 1:1 alignment across all 6 Parquets + 4 EvalDatasets in {time.time() - t_al:.2f}s", flush=True)
        del eval_ds
        gc.collect()
        pa.default_memory_pool().release_unused()
    else:
        print(f"[iter6][{model_families}] Verified train/val key alignment in {time.time() - t_al:.2f}s", flush=True)

    # 2. Load Train metadata & Val; stream Train FV/RV splits on demand to keep peak RSS <= 18 GiB
    t_ld = time.time()
    snap_tr = pq.read_table(SNAPSHOT_V2_FILES["train"], columns=["service_date", "y_delay_min", "y_canceled"])
    train_dates = snap_tr["service_date"].to_pandas().astype(str).to_numpy()
    y_delay_train = snap_tr["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32)
    y_canceled_train = snap_tr["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
    y_bin_train = delay_to_bin(y_delay_train)
    del snap_tr
    is_reg_tr = pq.read_table(FEATURE_V2_FILES["train"], columns=["is_regional"])["is_regional"].to_numpy(zero_copy_only=False).astype(np.float32) >= 0.5

    snap_va = pq.read_table(SNAPSHOT_V2_FILES["val"], columns=["service_date", "y_delay_min", "y_canceled"])
    y_delay_val = snap_va["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32)
    y_canceled_val = snap_va["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
    y_bin_val = delay_to_bin(y_delay_val)
    del snap_va
    if model_families == "merge":
        X_val = None
        is_reg_va = pq.read_table(FEATURE_V2_FILES["val"], columns=["is_regional"])["is_regional"].to_numpy(zero_copy_only=False).astype(np.float32) >= 0.5
        n_val = len(is_reg_va)
    else:
        X_val = _load_v2_float32_matrix(FEATURE_V2_FILES["val"], active_cols, nullable_cols)
        is_reg_va = X_val[:, reg_idx] >= 0.5
        n_val = len(X_val)
    pa.default_memory_pool().release_unused()
    gc.collect()

    if n_oof_folds == 3:
        train_folds, train_is_es = build_blocked_3folds(train_dates, manifest_blocks=manifest.get("blocked_cv_3blocks"))
    else:
        train_folds, train_is_es = build_date_grouped_2folds(train_dates)
    assert set(train_dates[train_folds == 0]).isdisjoint(set(train_dates[train_folds == 1]))
    nc_tr = y_canceled_train == 0
    nc_va = y_canceled_val == 0
    n_train = len(train_dates)
    print(
        f"[iter6][{model_families}] Loaded Train meta={n_train:,} (nc={int(nc_tr.sum()):,}), Val={n_val:,} (nc={int(nc_va.sum()):,}) "
        f"| use_cuda={use_cuda}, blocked_cv={use_blocked_cv}, oof_folds={n_oof_folds}, lgb_max_bin={args.lgb_max_bin}, md_p={md_p} "
        f"in {time.time() - t_ld:.2f}s | peak_rss={_peak_rss_gib():.2f} GiB",
        flush=True,
    )
    for f_id in range(n_oof_folds):
        m_f = train_folds == f_id
        m_es = (train_folds != f_id) & train_is_es
        print(
            f"[iter6] {n_oof_folds}-Fold OOF Fold {f_id}: {int(m_f.sum()):,} rows, {len(np.unique(train_dates[m_f]))} days | "
            f"zero-Val-peek internal ES days={len(np.unique(train_dates[m_es]))}",
            flush=True,
        )
    del train_dates

    ITER6_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ITER6_PREDS_DIR.mkdir(parents=True, exist_ok=True)
    parts_dir = ITER6_MODEL_DIR / "_parts"
    lgb_parts_dir = parts_dir / "lgb"
    gpu_parts_dir = parts_dir / "gpu"

    if model_families == "merge":
        with (lgb_parts_dir / "lgb_meta.json").open("r", encoding="utf-8") as f:
            lgb_meta = json.load(f)
        with (gpu_parts_dir / "gpu_meta.json").open("r", encoding="utf-8") as f:
            gpu_meta = json.load(f)
        lgb_md_p = float(lgb_meta.get("modality_dropout_p", md_p))
        gpu_md_p = float(gpu_meta.get("modality_dropout_p", md_p))
        if abs(lgb_md_p - gpu_md_p) > 1e-6:
            raise ValueError(
                f"[iter6][merge] Mismatched modality_dropout_p between LGB ({lgb_md_p}) and GPU ({gpu_md_p}) parts!"
            )
        effective_md_p = lgb_md_p
        if md_p > 0.0 and abs(md_p - effective_md_p) > 1e-6:
            raise ValueError(
                f"[iter6][merge] CLI --modality-dropout-p ({md_p}) disagrees with trained parts ({effective_md_p})!"
            )
        train_oof_lgb_logits = np.load(lgb_parts_dir / "train_oof_lgb_logits.npy")
        val_lgb_logits = np.load(lgb_parts_dir / "val_lgb_logits.npy")
        train_oof_alt_logits = np.load(gpu_parts_dir / "train_oof_alt_logits.npy")
        val_alt_logits = np.load(gpu_parts_dir / "val_alt_logits.npy")
        alt_family = str(gpu_meta["alt_family"])
        bench_res = gpu_meta["bench_res"]
        fv_info = {
            **lgb_meta["fv"],
            "alt_family": alt_family,
            "alt_s": gpu_meta["fv"]["alt_s"],
            "alt_full_iters": gpu_meta["fv"]["alt_full_iters"],
            "alt_oof_iters": gpu_meta["fv"]["alt_oof_iters"],
            "reg_oof_map": np.load(lgb_parts_dir / "fv_reg_oof_map.npy"),
            "oof_cond_logits": np.load(lgb_parts_dir / "fv_oof_cond_logits.npy"),
            "val_cond_logits": np.load(lgb_parts_dir / "fv_val_cond_logits.npy"),
        }
        rv_info = {
            **lgb_meta["rv"],
            "alt_family": alt_family,
            "alt_s": gpu_meta["rv"]["alt_s"],
            "alt_full_iters": gpu_meta["rv"]["alt_full_iters"],
            "alt_oof_iters": gpu_meta["rv"]["alt_oof_iters"],
            "reg_oof_map": np.load(lgb_parts_dir / "rv_reg_oof_map.npy"),
            "oof_cond_logits": np.load(lgb_parts_dir / "rv_oof_cond_logits.npy"),
            "val_cond_logits": np.load(lgb_parts_dir / "rv_val_cond_logits.npy"),
        }
        fv_va_all = ~is_reg_va
        rv_va_all = is_reg_va
    else:
        effective_md_p = md_p
        assert X_val is not None
        alt_family = "xgb"
        bench_res: dict[str, Any] = {"skipped_for_lgb_stage": True}
        if model_families in ("gpu", "all"):
            # 3. Micro-benchmark Family 2 on 500k rows (streamed without full X_train)
            nc_idx = np.where(nc_tr)[0]
            n_pick = min(500_000, len(nc_idx))
            step = max(1, len(nc_idx) // n_pick)
            sub_idx = nc_idx[::step][:n_pick]
            sub_mask = np.zeros(n_train, dtype=bool)
            sub_mask[sub_idx] = True
            X_sub_bench = _load_v2_float32_matrix(FEATURE_V2_FILES["train"], active_cols, nullable_cols, row_mask=sub_mask)
            bench_n_jobs = min(4, args.n_jobs) if (use_cuda and model_families == "all") else args.n_jobs
            bench_res = run_alt_family_micro_benchmark(
                X_sub_bench, y_bin_train[sub_mask], nc_tr[sub_mask], cat_col_indices, bench_n_jobs, sub_loaded=True, use_cuda=use_cuda
            )
            del X_sub_bench, sub_mask, sub_idx, nc_idx
            gc.collect()
            alt_family = bench_res["chosen_alt_family"]

        train_oof_lgb_logits = np.empty((n_train, NUM_THRESHOLDS), dtype=np.float16) if model_families in ("lgb", "all") else None
        val_lgb_logits = np.empty((n_val, NUM_THRESHOLDS), dtype=np.float16) if model_families in ("lgb", "all") else None
        train_oof_alt_logits = np.empty((n_train, len(ALT_THRESH_INDICES)), dtype=np.float16) if model_families in ("gpu", "all") else None
        val_alt_logits = np.empty((n_val, len(ALT_THRESH_INDICES)), dtype=np.float16) if model_families in ("gpu", "all") else None

        # Global Family 2 wall-clock cap <= 25 min (1500s) across both FV & RV
        alt_total_budget_s = args.alt_total_max_min * 60.0

        def _train_regime_dispatch(
            *,
            regime: str,
            X_tr_nc: np.ndarray,
            yb_tr_nc: np.ndarray,
            folds_tr_nc: np.ndarray,
            es_tr_nc: np.ndarray,
            X_tr_can: np.ndarray,
            folds_tr_can: np.ndarray,
            tr_nc_global_idx: np.ndarray,
            tr_can_global_idx: np.ndarray,
            X_va_all: np.ndarray,
            X_va_nc: np.ndarray,
            yb_va_nc: np.ndarray,
            va_global_idx: np.ndarray,
            regime_cat_idx: list[int],
            regime_feature_cols: list[str],
            alt_budget: float,
            oof_lgb_buf: np.ndarray | None,
            va_lgb_buf: np.ndarray | None,
            oof_alt_buf: np.ndarray | None,
            va_alt_buf: np.ndarray | None,
        ) -> dict[str, Any]:
            if model_families == "all" and use_cuda:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fut_lgb = pool.submit(
                        train_regime_heads,
                        regime=regime,
                        X_tr_nc=X_tr_nc,
                        yb_tr_nc=yb_tr_nc,
                        folds_tr_nc=folds_tr_nc,
                        es_tr_nc=es_tr_nc,
                        X_tr_can=X_tr_can,
                        folds_tr_can=folds_tr_can,
                        tr_nc_global_idx=tr_nc_global_idx,
                        tr_can_global_idx=tr_can_global_idx,
                        X_va_all=X_va_all,
                        X_va_nc=X_va_nc,
                        yb_va_nc=yb_va_nc,
                        va_global_idx=va_global_idx,
                        train_oof_lgb_logits=oof_lgb_buf,
                        val_lgb_logits=va_lgb_buf,
                        train_oof_alt_logits=None,
                        val_alt_logits=None,
                        cat_col_indices=regime_cat_idx,
                        alt_family=alt_family,
                        args=args,
                        alt_regime_budget_s=alt_budget,
                        use_cuda=False,
                        family_mode="lgb",
                        feature_cols=regime_feature_cols,
                        nullable_cols=nullable_cols,
                    )
                    fut_gpu = pool.submit(
                        train_regime_heads,
                        regime=regime,
                        X_tr_nc=X_tr_nc,
                        yb_tr_nc=yb_tr_nc,
                        folds_tr_nc=folds_tr_nc,
                        es_tr_nc=es_tr_nc,
                        X_tr_can=X_tr_can,
                        folds_tr_can=folds_tr_can,
                        tr_nc_global_idx=tr_nc_global_idx,
                        tr_can_global_idx=tr_can_global_idx,
                        X_va_all=X_va_all,
                        X_va_nc=X_va_nc,
                        yb_va_nc=yb_va_nc,
                        va_global_idx=va_global_idx,
                        train_oof_lgb_logits=None,
                        val_lgb_logits=None,
                        train_oof_alt_logits=oof_alt_buf,
                        val_alt_logits=va_alt_buf,
                        cat_col_indices=regime_cat_idx,
                        alt_family=alt_family,
                        args=args,
                        alt_regime_budget_s=alt_budget,
                        use_cuda=use_cuda,
                        family_mode="gpu",
                        alt_n_jobs=min(4, args.n_jobs),
                        feature_cols=regime_feature_cols,
                        nullable_cols=nullable_cols,
                    )
                    l_info = fut_lgb.result()
                    g_info = fut_gpu.result()
                l_info["alt_s"] = g_info["alt_s"]
                l_info["alt_full_iters"] = g_info["alt_full_iters"]
                l_info["alt_oof_iters"] = g_info["alt_oof_iters"]
                return l_info
            return train_regime_heads(
                regime=regime,
                X_tr_nc=X_tr_nc,
                yb_tr_nc=yb_tr_nc,
                folds_tr_nc=folds_tr_nc,
                es_tr_nc=es_tr_nc,
                X_tr_can=X_tr_can,
                folds_tr_can=folds_tr_can,
                tr_nc_global_idx=tr_nc_global_idx,
                tr_can_global_idx=tr_can_global_idx,
                X_va_all=X_va_all,
                X_va_nc=X_va_nc,
                yb_va_nc=yb_va_nc,
                va_global_idx=va_global_idx,
                train_oof_lgb_logits=oof_lgb_buf,
                val_lgb_logits=va_lgb_buf,
                train_oof_alt_logits=oof_alt_buf,
                val_alt_logits=va_alt_buf,
                cat_col_indices=regime_cat_idx,
                alt_family=alt_family,
                args=args,
                alt_regime_budget_s=alt_budget,
                use_cuda=use_cuda,
                family_mode=model_families,
                feature_cols=regime_feature_cols,
                nullable_cols=nullable_cols,
            )

        # 4. Train FV (is_regional == 0) completely and delete FV matrices BEFORE loading RV
        print(f"\n[iter6][FV][{model_families}] === Training Regime Heads (FV, is_regional == 0) ===", flush=True)
        fv_tr_all = ~is_reg_tr
        fv_tr_nc = fv_tr_all & nc_tr
        fv_tr_can = fv_tr_all & (~nc_tr)
        fv_va_all = ~is_reg_va
        fv_va_nc = fv_va_all & nc_va

        X_fv_tr_nc = _load_v2_float32_matrix(FEATURE_V2_FILES["train"], active_cols, nullable_cols, row_mask=fv_tr_nc)
        X_fv_tr_can = _load_v2_float32_matrix(FEATURE_V2_FILES["train"], active_cols, nullable_cols, row_mask=fv_tr_can)
        X_fv_va_all = np.ascontiguousarray(X_val[fv_va_all])
        X_fv_va_nc = np.ascontiguousarray(X_val[fv_va_nc])
        print(
            f"[iter6][FV] Train nc={len(X_fv_tr_nc):,} can={len(X_fv_tr_can):,} | "
            f"Val all={len(X_fv_va_all):,} nc={len(X_fv_va_nc):,} | peak_rss={_peak_rss_gib():.2f} GiB",
            flush=True,
        )

        fv_info = _train_regime_dispatch(
            regime="FV",
            X_tr_nc=X_fv_tr_nc,
            yb_tr_nc=y_bin_train[fv_tr_nc],
            folds_tr_nc=train_folds[fv_tr_nc],
            es_tr_nc=train_is_es[fv_tr_nc],
            X_tr_can=X_fv_tr_can,
            folds_tr_can=train_folds[fv_tr_can],
            tr_nc_global_idx=np.where(fv_tr_nc)[0],
            tr_can_global_idx=np.where(fv_tr_can)[0],
            X_va_all=X_fv_va_all,
            X_va_nc=X_fv_va_nc,
            yb_va_nc=y_bin_val[fv_va_nc],
            va_global_idx=np.where(fv_va_all)[0],
            regime_cat_idx=cat_col_indices,
            regime_feature_cols=active_cols,
            alt_budget=alt_total_budget_s * 0.42,
            oof_lgb_buf=train_oof_lgb_logits,
            va_lgb_buf=val_lgb_logits,
            oof_alt_buf=train_oof_alt_logits,
            va_alt_buf=val_alt_logits,
        )
        alt_used_fv = fv_info["alt_s"]
        del X_fv_tr_nc, X_fv_tr_can, X_fv_va_all, X_fv_va_nc
        gc.collect()
        print(f"[iter6][FV] Freed FV matrices; peak_rss={_peak_rss_gib():.2f} GiB (alt_used={alt_used_fv:.1f}s)", flush=True)

        # 5. Load RV (is_regional == 1) matrices cleanly without holding full X_train!
        print(f"\n[iter6][RV][{model_families}] === Loading RV Matrices cleanly (peak RSS <= 18 GiB) ===", flush=True)
        rv_tr_all = is_reg_tr
        rv_tr_nc = rv_tr_all & nc_tr
        rv_tr_can = rv_tr_all & (~nc_tr)
        rv_va_all = is_reg_va
        rv_va_nc = rv_va_all & nc_va

        X_rv_va_all = np.ascontiguousarray(X_val[rv_va_all][:, rv_col_mask] if rv_col_mask is not None else X_val[rv_va_all])
        X_rv_va_nc = np.ascontiguousarray(X_val[rv_va_nc][:, rv_col_mask] if rv_col_mask is not None else X_val[rv_va_nc])
        del X_val
        gc.collect()

        X_rv_tr_nc = _load_v2_float32_matrix(FEATURE_V2_FILES["train"], rv_active_cols, nullable_cols, row_mask=rv_tr_nc)
        X_rv_tr_can = _load_v2_float32_matrix(FEATURE_V2_FILES["train"], rv_active_cols, nullable_cols, row_mask=rv_tr_can)
        gc.collect()
        print(
            f"[iter6][RV] Train nc={len(X_rv_tr_nc):,} can={len(X_rv_tr_can):,} | "
            f"Val all={len(X_rv_va_all):,} nc={len(X_rv_va_nc):,} | peak_rss={_peak_rss_gib():.2f} GiB",
            flush=True,
        )

        rv_alt_remaining = max(120.0, alt_total_budget_s - alt_used_fv)
        rv_info = _train_regime_dispatch(
            regime="RV",
            X_tr_nc=X_rv_tr_nc,
            yb_tr_nc=y_bin_train[rv_tr_nc],
            folds_tr_nc=train_folds[rv_tr_nc],
            es_tr_nc=train_is_es[rv_tr_nc],
            X_tr_can=X_rv_tr_can,
            folds_tr_can=train_folds[rv_tr_can],
            tr_nc_global_idx=np.where(rv_tr_nc)[0],
            tr_can_global_idx=np.where(rv_tr_can)[0],
            X_va_all=X_rv_va_all,
            X_va_nc=X_rv_va_nc,
            yb_va_nc=y_bin_val[rv_va_nc],
            va_global_idx=np.where(rv_va_all)[0],
            regime_cat_idx=rv_cat_indices,
            regime_feature_cols=rv_active_cols,
            alt_budget=rv_alt_remaining,
            oof_lgb_buf=train_oof_lgb_logits,
            va_lgb_buf=val_lgb_logits,
            oof_alt_buf=train_oof_alt_logits,
            va_alt_buf=val_alt_logits,
        )
        del X_rv_tr_nc, X_rv_tr_can, X_rv_va_all, X_rv_va_nc
        gc.collect()
        print(f"[iter6][RV] Freed RV matrices; peak_rss={_peak_rss_gib():.2f} GiB", flush=True)

        if model_families == "lgb":
            lgb_parts_dir.mkdir(parents=True, exist_ok=True)
            assert train_oof_lgb_logits is not None and val_lgb_logits is not None
            np.save(lgb_parts_dir / "train_oof_lgb_logits.npy", train_oof_lgb_logits)
            np.save(lgb_parts_dir / "val_lgb_logits.npy", val_lgb_logits)
            for pfx, info in (("fv", fv_info), ("rv", rv_info)):
                np.save(lgb_parts_dir / f"{pfx}_reg_oof_map.npy", info.pop("reg_oof_map"))
                np.save(lgb_parts_dir / f"{pfx}_oof_cond_logits.npy", info.pop("oof_cond_logits"))
                np.save(lgb_parts_dir / f"{pfx}_val_cond_logits.npy", info.pop("val_cond_logits"))
            with (lgb_parts_dir / "lgb_meta.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "modality_dropout_p": md_p,
                        "fv": fv_info,
                        "rv": rv_info,
                        "lgb_max_bin": args.lgb_max_bin,
                        "n_oof_folds": n_oof_folds,
                    },
                    f,
                    indent=2,
                )
            print(f"[iter6][lgb] Saved LGB family parts -> {lgb_parts_dir} in {round(time.time() - t_all, 2)}s", flush=True)
            return

        if model_families == "gpu":
            gpu_parts_dir.mkdir(parents=True, exist_ok=True)
            assert train_oof_alt_logits is not None and val_alt_logits is not None
            np.save(gpu_parts_dir / "train_oof_alt_logits.npy", train_oof_alt_logits)
            np.save(gpu_parts_dir / "val_alt_logits.npy", val_alt_logits)
            for info in (fv_info, rv_info):
                info.pop("reg_oof_map", None)
                info.pop("oof_cond_logits", None)
                info.pop("val_cond_logits", None)
            with (gpu_parts_dir / "gpu_meta.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "modality_dropout_p": md_p,
                        "alt_family": alt_family,
                        "bench_res": bench_res,
                        "fv": fv_info,
                        "rv": rv_info,
                    },
                    f,
                    indent=2,
                )
            print(f"[iter6][gpu] Saved GPU family ({alt_family}) parts -> {gpu_parts_dir} in {round(time.time() - t_all, 2)}s", flush=True)
            return

    # 6. Val Blending, Tail Conditional Check, Exact PAVA & Direct-CRPS Calibration
    print("\n[iter6][Cal] === Fitting Val Threshold Blends & Direct-CRPS Calibration ===", flush=True)
    fv_cal_cfg = fit_regime_survival_calibration_on_val(
        "FV",
        val_lgb_logits[fv_va_all],
        val_alt_logits[fv_va_all],
        fv_info["val_cond_logits"],
        y_delay_val[fv_va_all],
        y_canceled_val[fv_va_all],
    )
    rv_cal_cfg = fit_regime_survival_calibration_on_val(
        "RV",
        val_lgb_logits[rv_va_all],
        val_alt_logits[rv_va_all],
        rv_info["val_cond_logits"],
        y_delay_val[rv_va_all],
        y_canceled_val[rv_va_all],
    )

    # Build full Val delay log-probs & compute overall Val metrics
    val_cond_fv_full = np.zeros((n_val, NUM_THRESHOLDS - TAIL_COND_START), dtype=np.float16)
    val_cond_fv_full[fv_va_all] = fv_info["val_cond_logits"]
    val_cond_rv_full = np.zeros((n_val, NUM_THRESHOLDS - TAIL_COND_START), dtype=np.float16)
    val_cond_rv_full[rv_va_all] = rv_info["val_cond_logits"]

    val_delay_lp = _routed_survival_to_log_pmf(
        is_reg_va,
        val_lgb_logits,
        val_alt_logits,
        val_cond_fv_full,
        val_cond_rv_full,
        fv_cal_cfg,
        rv_cal_cfg,
    )
    val_pmf_nc = np.exp(val_delay_lp[nc_va].astype(np.float64))
    val_delay_overall = _eval_pmf_metrics(val_pmf_nc, y_delay_val[nc_va], y_bin_val[nc_va])
    print(
        f"[iter6][Val Overall] CRPS={val_delay_overall['crps_min']:.5f} (vs Iter5=2.28371) | "
        f"FV_CRPS={fv_cal_cfg['calibrated_metrics']['crps_min']:.5f} (vs Iter5=5.75648) | "
        f"RV_CRPS={rv_cal_cfg['calibrated_metrics']['crps_min']:.5f} (vs Iter5=1.93340) | "
        f"Cov90={val_delay_overall['cov_le_q90']:.4f}",
        flush=True,
    )
    del val_pmf_nc, val_cond_fv_full, val_cond_rv_full, val_lgb_logits, val_alt_logits

    assert np.all(np.isfinite(val_delay_lp))
    val_delay_f16 = np.clip(val_delay_lp, -25.0, 0.0).astype(np.float16)
    assert np.all(np.isfinite(val_delay_f16))
    np.save(ITER6_PREDS_DIR / "val_delay_logits.npy", val_delay_f16)
    del val_delay_lp, val_delay_f16
    gc.collect()

    # Build Train OOF delay log-probs & save immediately
    train_oof_delay_lp = _routed_survival_to_log_pmf(
        is_reg_tr,
        train_oof_lgb_logits,
        train_oof_alt_logits,
        fv_info["oof_cond_logits"],
        rv_info["oof_cond_logits"],
        fv_cal_cfg,
        rv_cal_cfg,
        reg_oof_map_fv=fv_info["reg_oof_map"],
        reg_oof_map_rv=rv_info["reg_oof_map"],
    )
    del train_oof_lgb_logits, train_oof_alt_logits
    for info in (fv_info, rv_info):
        info.pop("reg_oof_map", None)
        info.pop("oof_cond_logits", None)
        info.pop("val_cond_logits", None)
    gc.collect()

    assert np.all(np.isfinite(train_oof_delay_lp))
    train_oof_delay_f16 = np.clip(train_oof_delay_lp, -25.0, 0.0).astype(np.float16)
    assert np.all(np.isfinite(train_oof_delay_f16))
    np.save(ITER6_PREDS_DIR / "train_oof_delay_logits.npy", train_oof_delay_f16)
    del train_oof_delay_lp, train_oof_delay_f16
    gc.collect()

    # 7. Load, verify & re-export split-matched Iter 5 cancel logits (zero Test/Val mixing!)
    def _load_and_export_cancel(prefix: str, expected_len: int) -> np.ndarray:
        src = ITER5_PREDS_DIR / f"{prefix}_cancel_logits.npy"
        arr = np.load(src)
        assert arr.shape == (expected_len,), f"{src.name} shape {arr.shape} != ({expected_len},)"
        assert arr.dtype == np.float16 and np.all(np.isfinite(arr))
        np.save(ITER6_PREDS_DIR / f"{prefix}_cancel_logits.npy", arr)
        return 1.0 / (1.0 + np.exp(-np.clip(arr.astype(np.float64), -15.0, 15.0)))

    _load_and_export_cancel("train_oof", n_train)
    p_val_can = _load_and_export_cancel("val", n_val)
    val_cancel_metrics = {
        "source": "iter5_calibrated_3fam_cancel",
        "brier": round(float(brier_score_loss(y_canceled_val, p_val_can)), 6),
        "logloss": round(float(log_loss(y_canceled_val, np.clip(p_val_can, 1e-6, 1.0 - 1e-6))), 6),
        "roc_auc": round(float(roc_auc_score(y_canceled_val, p_val_can)), 5),
    }
    print(f"[iter6][cancel][Val verified] {val_cancel_metrics}", flush=True)
    del p_val_can

    # Save calibration config
    with (ITER6_MODEL_DIR / "calibration_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "alt_family": alt_family,
                "alt_thresh_indices": ALT_THRESH_INDICES,
                "thresholds": [float(x) for x in THRESHOLDS],
                "fv": fv_cal_cfg,
                "rv": rv_cal_cfg,
            },
            f,
            indent=2,
        )

    # 8. Held-Out Split Inference from Saved Threshold Models & float16 Export
    print("\n[iter6][eval] Running held-out v2 split inference & exporting float16 preds/...", flush=True)

    def _infer_and_export_split(split_key: str, prefix: str, suffix: str = "") -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        X_sp = _load_v2_float32_matrix(FEATURE_V2_FILES[split_key], active_cols, nullable_cols, suffix=suffix)
        delay_lp = predict_split_from_saved_models(
            X_sp, reg_idx, alt_family, fv_cal_cfg, rv_cal_cfg, rv_col_mask=rv_col_mask
        )
        p_can = _load_and_export_cancel(prefix, len(X_sp))
        d16 = np.clip(delay_lp, -25.0, 0.0).astype(np.float16)
        assert np.all(np.isfinite(d16))
        dp = ITER6_PREDS_DIR / f"{prefix}_delay_logits.npy"
        np.save(dp, d16)
        del X_sp, d16
        gc.collect()
        return delay_lp, p_can, {
            "delay_file": dp.name,
            "delay_shape": [len(delay_lp), NUM_BINS],
            "cancel_file": f"{prefix}_cancel_logits.npy",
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
            "delay_shape": [n_train, NUM_BINS],
            "cancel_file": "train_oof_cancel_logits.npy",
            "cancel_shape": [n_train],
            "dtype": "float16",
        },
        "val": {
            "delay_file": "val_delay_logits.npy",
            "delay_shape": [n_val, NUM_BINS],
            "cancel_file": "val_cancel_logits.npy",
            "cancel_shape": [n_val],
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
        "n_val_total": int(n_val),
        "n_val_noncanceled": int(nc_va.sum()),
        "delay_overall": val_delay_overall,
        "fv_val": fv_cal_cfg,
        "rv_val": rv_cal_cfg,
        "cancel_val": val_cancel_metrics,
    }

    free_gib_after = _check_disk_budget()
    meta_payload = {
        "model_name": "iter6_ordinal_crps",
        "feature_store": str(FEAT_V2_DIR.name),
        "n_features": len(active_cols),
        "modality_dropout_p": effective_md_p,
        "feature_cols": active_cols,
        "cat_cols": cat_cols,
        "drop_wx_temp_c": not is_v4_schema,
        "use_sample_weight": False,
        "num_thresholds": NUM_THRESHOLDS,
        "thresholds": [float(x) for x in THRESHOLDS],
        "alt_family_benchmark": bench_res,
        "alt_family": alt_family,
        "alt_thresh_indices": ALT_THRESH_INDICES,
        "fv": fv_info,
        "rv": rv_info,
        "val_metrics": val_metrics,
        "preds_manifest": preds_manifest,
        "peak_rss_gib": round(_peak_rss_gib(), 2),
        "free_disk_after_gib": round(free_gib_after, 2),
        "total_seconds_before_eval": round(time.time() - t_all, 2),
    }
    with (ITER6_MODEL_DIR / "model_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)

    test_bundle = make_pmf_bundle(apply_temperature_to_logits(test_lp, 1.0), p_test_can, centers=BIN_CENTERS)
    ko_bundle = make_pmf_bundle(apply_temperature_to_logits(ko_lp, 1.0), p_ko_can, centers=BIN_CENTERS)
    tr_A_bundle = make_pmf_bundle(apply_temperature_to_logits(trA_lp, 1.0), p_trA_can, centers=BIN_CENTERS)
    tr_B_bundle = make_pmf_bundle(apply_temperature_to_logits(trB_lp, 1.0), p_trB_can, centers=BIN_CENTERS)
    sr_arr_bundle = make_pmf_bundle(apply_temperature_to_logits(sr_arr_lp, 1.0), p_sr_arr_can, centers=BIN_CENTERS)
    sr_dep_bundle = make_pmf_bundle(apply_temperature_to_logits(sr_dep_lp, 1.0), p_sr_dep_can, centers=BIN_CENTERS)

    eval_ds = load_aligned_eval_datasets(snap_dir=SNAP_V2_DIR, feat_dir=FEAT_V2_DIR)
    payload = score_and_save_model(
        name="iter6_ordinal_crps",
        test_bundle=test_bundle,
        ko_bundle=ko_bundle,
        tr_A_bundle=tr_A_bundle,
        tr_B_bundle=tr_B_bundle,
        sr_bundle=(sr_arr_bundle, sr_dep_bundle),
        out_path=ITER6_RESULTS_PATH,
        eval_datasets=eval_ds,
        val_metrics=val_metrics,
        extra_meta={
            "feature_store": str(FEAT_V2_DIR.name),
            "n_features": len(active_cols),
            "modality_dropout_p": effective_md_p,
            "drop_wx_temp_c": not is_v4_schema,
            "use_sample_weight": False,
            "alt_family": alt_family,
            "fv_cal_params": fv_cal_cfg["cal_params"],
            "rv_cal_params": rv_cal_cfg["cal_params"],
            "fv_best_beta_cond_tail": fv_cal_cfg["best_beta_cond_tail"],
            "rv_best_beta_cond_tail": rv_cal_cfg["best_beta_cond_tail"],
            "peak_rss_gib": round(_peak_rss_gib(), 2),
            "total_seconds": round(time.time() - t_all, 2),
        },
        baseline_json_path=PHASE2_BASELINES_PATH,
    )
    shutil.rmtree(parts_dir, ignore_errors=True)

    h6 = payload["headline"]
    sg6 = payload["results"]["snapshots_test"]["by_service_group"]
    print("\n=== ITER 6 VS PRIOR ITERATIONS (TEST HEADLINE + FV/RV) ===", flush=True)
    print(
        f"{'Model':<26} | {'CRPS':>6} | {'FV_CRPS':>7} | {'RV_CRPS':>7} | {'MAE':>6} | {'Br>6':>7} | {'Br>15':>7} | "
        f"{'Cov90':>6} | {'KOCRPS':>6} | {'TrBr':>7} | {'TrAUC':>6} | {'E2ECRPS':>7}",
        flush=True,
    )
    print("-" * 124, flush=True)
    for label, rpath in [
        ("iter2_gbdt", BENCH_DIR / "iter2_results.json"),
        ("iter4_ensemble", BENCH_DIR / "iter4_results.json"),
        ("iter5_fv_rv_specialists", BENCH_DIR / "iter5_results.json"),
    ]:
        if rpath.exists():
            with rpath.open("r", encoding="utf-8") as f:
                rp = json.load(f)
            rh = rp["headline"]
            rsg = rp["results"]["snapshots_test"]["by_service_group"]
            print(
                f"{label:<26} | {rh['crps_min']:>6.4f} | {rsg['long_distance']['crps_min']:>7.4f} | "
                f"{rsg['regional']['crps_min']:>7.4f} | {rh['mae_min']:>6.4f} | {rh['brier_gt6']:>7.5f} | "
                f"{rh['brier_gt15']:>7.5f} | {rh['cov_le_q90']:>6.4f} | {rh['ko_crps_min']:>6.4f} | "
                f"{rh['tr_brier']:>7.5f} | {rh['tr_roc_auc']:>6.4f} | {rh['e2e_dur_crps_min']:>7.4f}",
                flush=True,
            )
    print(
        f"{'iter6_ordinal_crps':<26} | {h6['crps_min']:>6.4f} | {sg6['long_distance']['crps_min']:>7.4f} | "
        f"{sg6['regional']['crps_min']:>7.4f} | {h6['mae_min']:>6.4f} | {h6['brier_gt6']:>7.5f} | "
        f"{h6['brier_gt15']:>7.5f} | {h6['cov_le_q90']:>6.4f} | {h6['ko_crps_min']:>6.4f} | "
        f"{h6['tr_brier']:>7.5f} | {h6['tr_roc_auc']:>6.4f} | {h6['e2e_dur_crps_min']:>7.4f}",
        flush=True,
    )
    print(f"[iter6] Complete in {round(time.time() - t_all, 2)}s (peak_rss={_peak_rss_gib():.2f} GiB)!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-jobs", type=int, default=8, help="CPU thread count for GBDTs (default: 8)")

    # Family 1 (LightGBM Binary 19 thresholds)
    parser.add_argument("--fv-lgb-rounds", type=int, default=450)
    parser.add_argument("--fv-lgb-lr", type=float, default=0.06)
    parser.add_argument("--fv-lgb-leaves", type=int, default=63)
    parser.add_argument("--fv-lgb-full-cap-s", type=float, default=45.0)
    parser.add_argument("--fv-lgb-oof-cap-s", type=float, default=25.0)

    parser.add_argument("--rv-lgb-rounds", type=int, default=450)
    parser.add_argument("--rv-lgb-lr", type=float, default=0.07)
    parser.add_argument("--rv-lgb-leaves", type=int, default=95)
    parser.add_argument("--rv-lgb-full-cap-s", type=float, default=65.0)
    parser.add_argument("--rv-lgb-oof-cap-s", type=float, default=35.0)

    # Family 2 (8 high-leverage thresholds, capped <= 25 min total)
    parser.add_argument("--fv-alt-rounds", type=int, default=350)
    parser.add_argument("--fv-alt-lr", type=float, default=0.06)
    parser.add_argument("--fv-alt-full-cap-s", type=float, default=32.0)
    parser.add_argument("--fv-alt-oof-cap-s", type=float, default=18.0)

    parser.add_argument("--rv-alt-rounds", type=int, default=350)
    parser.add_argument("--rv-alt-lr", type=float, default=0.07)
    parser.add_argument("--rv-alt-full-cap-s", type=float, default=44.0)
    parser.add_argument("--rv-alt-oof-cap-s", type=float, default=24.0)
    parser.add_argument("--alt-total-max-min", type=float, default=25.0)

    parser.add_argument("--lgb-max-bin", type=int, default=255, help="LightGBM max_bin (default: 255; v5 uses 127)")
    parser.add_argument("--oof-folds", type=int, default=0, choices=[0, 2, 3], help="OOF folds (0=auto: 3 if --blocked-cv else 2)")
    parser.add_argument(
        "--model-families",
        default="all",
        choices=["all", "gpu", "lgb", "merge"],
        help="Run all families (concurrent when CUDA), only gpu (XGB/CB), only lgb, or merge saved _parts",
    )
    parser.add_argument("--snap-dir", "--snapshots-dir", dest="snap_dir", type=Path, default=None, help="Optional snapshots directory (e.g. snapshots_v5, snapshots_v2)")
    parser.add_argument("--feat-dir", "--features-dir", dest="feat_dir", type=Path, default=None, help="Optional features directory (e.g. features_v3, features_v4, features_v5)")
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
