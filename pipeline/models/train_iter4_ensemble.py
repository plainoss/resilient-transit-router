"""Phase 3 Iteration 4: Horizon-Conditioned Stacking Ensemble + Conformal PIT Calibration + 16-Factor Copula Optimizer.

Combines aligned Val & Test predictions across Phase 3 Iterations 1, 2, and 3
(gracefully supporting whichever component models exist on disk under
``data/processed/models/iter{1,2,3}/``):

  1. Horizon-Conditioned Non-Negative Delay PMF Blending (strictly on Val):
     - Split by ``(horizon_bucket in {[0,20), [20,60), [60,120), [120,inf)}, is_regional)``
       with automatic fallback to horizon-only / global when counts are low.
     - Fit simplex weights ``w_{b,m} >= 0, sum_m w_{b,m} = 1`` minimizing
       ``Val CRPS + 0.10 * Val NLL + reg_l2 * ||w - e_{m*}||_2^2`` via L-BFGS-B.
     - Compare ``weighted_pmf`` vs ``logit_pool`` on Val and keep whichever achieves
       lower overall Val CRPS.

  2. Conformal PIT CDF Warping (strictly on Val, GroupKFold-verified):
     - Compute randomized PIT values ``u_i = F_ens(y_i)`` (uniform tie-breaking inside
       each PMF bin using a deterministic SplitMix64 per-row hash seed) per
       ``(horizon_bucket, is_regional)`` on non-canceled Val stops.
     - Fit smoothed monotone 64-bin quantile/PIT recalibration map ``G_b(u)`` shrunk
       toward identity ``lambda_id in {0.0, 0.25, 0.5, 0.75, 1.0}`` tuned via
       ``GroupKFold(service_date)`` on Val for P90 coverage error + CRPS.
     - Apply ``G_b`` to reshape PMF bin masses cleanly only if it improves Val CRPS or
       P90 calibration gap without increasing Val CRPS by more than +0.002m.

  3. Ensemble Cancel Calibration & 16-Factor Copula Scale Tuning (strictly on Val):
     - Fit ``GroupKFold(service_date)`` logistic stacker over cancel logits of Iter 1/2/3.
     - Load Val transfer pairs from ``gnn_cache/val/`` and sweep scalar copula shrinkage
       ``alpha in [0.5, 0.75, 1.0, 1.15, 1.25]`` (``L_scaled = normalize_if_gt1(L_e * sqrt(alpha))``)
       via deterministic antithetic MC (2000 draws) minimizing ``Val transfer Brier + 0.5 * ECE``.

  4. Held-Out Evaluation across all 4 Test datasets (both independent & 16-factor copula MC):
     - Saves artifacts under ``data/processed/models/iter4/``
     - Saves benchmark JSON at ``data/processed/benchmarks/iter4_results.json``

Includes ``--smoke-test`` generating synthetic multi-model Val + Test arrays in
``/tmp/iter4_smoke`` to verify every optimizer, PIT map, copula sweep, and zero-leakage
guarantee end-to-end without touching ``data/processed/models/iter4``.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import pickle
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

# NOTE: Heavy GBDT packages (`lightgbm`, `xgboost`, `catboost`) are NEVER imported in the
# main process so PyTorch MPS never collides with a second `libomp.dylib` on macOS.
# Missing component extraction runs in an isolated `--extract-gbdt-worker` subprocess.

from pipeline.eval_harness import (
    HORIZON_BUCKETS as EVAL_HORIZON_BUCKETS,
    EvalDatasets,
    _transfer_slice_metrics,
    ece_10bin,
    roc_auc_score_fast,
)
from pipeline.models.common import (
    BENCH_DIR,
    BIN_CENTERS,
    FEATURE_FILES,
    MODELS_DIR,
    NUM_BINS,
    PHASE2_BASELINES_PATH,
    ROOT,
    SNAPSHOT_FILES,
    compute_pmf_crps,
    compute_pmf_logloss,
    delay_to_bin,
    load_aligned_eval_datasets,
    make_pmf_bundle,
    score_and_save_model,
)

ITER4_HORIZON_NAMES = ("[0,20)", "[20,60)", "[60,120)", "[120,inf)")
LAMBDA_ID_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
COPULA_ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.15, 1.25)
CANCEL_C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
MIN_FREE_BYTES = 8 * 1024**3

SPLIT_PREFIXES = (
    "val",
    "test",
    "knockon_slice_test",
    "transfers_test_A",
    "transfers_test_B",
    "sample_routes_test",
    "sample_routes_test_dep",
)

SPLIT_HORIZON_FEATURE_SPECS: dict[str, tuple[str, str, str]] = {
    "val": ("val", "h_arr_min", "is_regional"),
    "test": ("test", "h_arr_min", "is_regional"),
    "knockon_slice_test": ("knockon_slice_test", "h_arr_min", "is_regional"),
    "transfers_test_A": ("transfers_test", "h_arr_min_A", "is_regional_A"),
    "transfers_test_B": ("transfers_test", "h_arr_min_B", "is_regional_B"),
    "sample_routes_test": ("sample_routes_test", "h_arr_min_arr", "is_regional_arr"),
    "sample_routes_test_dep": ("sample_routes_test", "h_arr_min_dep", "is_regional_dep"),
}


# ---------------------------------------------------------------------------
# Basic Numerical & Bucketing Utilities
# ---------------------------------------------------------------------------


def _logit_np(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=1, keepdims=True)


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=1, keepdims=True)
    xs = x - m
    return xs - np.log(np.sum(np.exp(xs), axis=1, keepdims=True))


def _pmf_to_logprobs(arr: np.ndarray, is_pmf: bool, eps: float = 1e-12) -> np.ndarray:
    if is_pmf:
        p = np.maximum(np.asarray(arr, dtype=np.float64), 0.0)
        s = np.sum(p, axis=1, keepdims=True)
        p = np.where(s > 0.0, p / np.maximum(s, eps), 1.0 / NUM_BINS)
        return np.log(np.clip(p, eps, 1.0))
    return _log_softmax_np(arr)


def _pmf_to_probs(arr: np.ndarray, is_pmf: bool, eps: float = 1e-12) -> np.ndarray:
    if is_pmf:
        p = np.maximum(np.asarray(arr, dtype=np.float64), 0.0)
        s = np.sum(p, axis=1, keepdims=True)
        return np.where(s > 0.0, p / np.maximum(s, eps), 1.0 / NUM_BINS)
    return _softmax_np(arr)


def horizon_bucket_4_indices(h_arr_min: np.ndarray) -> np.ndarray:
    """Map h_arr_min to 0:[0,20), 1:[20,60), 2:[60,120), 3:[120,inf)."""
    h = np.nan_to_num(np.asarray(h_arr_min, dtype=np.float64), nan=60.0)
    b = np.full(len(h), 3, dtype=np.int8)
    b[h < 120.0] = 2
    b[h < 60.0] = 1
    b[h < 20.0] = 0
    return b


def bucket_8_keys(h_arr_min: np.ndarray, is_regional: np.ndarray) -> np.ndarray:
    """Return integer bucket ID 0..7 = 2 * h_idx + is_reg."""
    hb = horizon_bucket_4_indices(h_arr_min).astype(np.int8)
    reg = (np.nan_to_num(np.asarray(is_regional, dtype=np.float64), nan=0.0) >= 0.5).astype(np.int8)
    return (2 * hb + reg).astype(np.int8)


def bucket_8_label(b_id: int) -> str:
    h_idx = b_id // 2
    reg = b_id % 2
    reg_str = "regional" if reg == 1 else "long_distance"
    return f"{ITER4_HORIZON_NAMES[h_idx]}|{reg_str}"


def eval_pmf_metrics(pmf: np.ndarray, y_delay: np.ndarray, y_bin: np.ndarray | None = None) -> dict[str, float]:
    yb = delay_to_bin(y_delay) if y_bin is None else y_bin
    crps = compute_pmf_crps(pmf, y_delay)
    ll = compute_pmf_logloss(pmf, yb)
    mean_d = pmf @ BIN_CENTERS
    mae = float(np.mean(np.abs(mean_d - y_delay)))
    bias = float(np.mean(mean_d - y_delay))
    p_gt6 = pmf[:, 6:].sum(axis=1)
    p_gt15 = pmf[:, 9:].sum(axis=1)
    br6 = float(np.mean((p_gt6 - (y_delay > 6.0)) ** 2))
    br15 = float(np.mean((p_gt15 - (y_delay > 15.0)) ** 2))
    cdf = np.cumsum(pmf, axis=1)
    cdf[:, -1] = 1.0
    q10 = BIN_CENTERS[np.argmax(cdf >= 0.10, axis=1)]
    q90 = BIN_CENTERS[np.argmax(cdf >= 0.90, axis=1)]
    cov90 = float(np.mean(y_delay <= q90))
    cov80 = float(np.mean((y_delay >= q10) & (y_delay <= q90)))
    return {
        "crps_min": round(crps, 5),
        "mae_min": round(mae, 5),
        "bias_min": round(bias, 5),
        "logloss": round(ll, 5),
        "brier_gt6": round(br6, 5),
        "brier_gt15": round(br15, 5),
        "cov_le_q90": round(cov90, 4),
        "cov_q10_q90": round(cov80, 4),
        "p90_cov_gap": round(abs(cov90 - 0.90), 4),
    }


def normalize_if_gt1(L: np.ndarray) -> np.ndarray:
    """Row-wise project factor loadings onto unit L2 ball if ||L_e||_2 > 1.0."""
    L_arr = np.asarray(L, dtype=np.float32)
    norms = np.linalg.norm(L_arr, axis=-1, keepdims=True)
    scale = np.where(norms > 1.0, 1.0 / np.maximum(norms, 1e-8), 1.0)
    return (L_arr * scale).astype(np.float32)


def _load_split_bucket_features(
    prefix: str,
    feature_files: dict[str, Path] = FEATURE_FILES,
) -> tuple[np.ndarray, np.ndarray]:
    split_key, h_col, reg_col = SPLIT_HORIZON_FEATURE_SPECS[prefix]
    tbl = pq.read_table(feature_files[split_key], columns=[h_col, reg_col])
    h_arr = tbl[h_col].to_numpy(zero_copy_only=False).astype(np.float32)
    is_reg = tbl[reg_col].to_numpy(zero_copy_only=False).astype(np.int8)
    return h_arr, is_reg


# ---------------------------------------------------------------------------
# Component Model Discovery & Loading
# ---------------------------------------------------------------------------


@dataclass
class ComponentSpec:
    name: str
    delay_files: dict[str, Path]
    delay_is_pmf: bool
    cancel_files: dict[str, Path]
    cancel_is_prob: bool
    source_kind: str


def _scan_dir_for_component(
    name: str,
    base_dir: Path,
    source_kind: str,
    sub_prefix: str = "",
) -> ComponentSpec | None:
    delay_files: dict[str, Path] = {}
    cancel_files: dict[str, Path] = {}
    delay_is_pmf: bool | None = None
    cancel_is_prob: bool | None = None

    for pref in SPLIT_PREFIXES:
        stem = f"{pref}_{sub_prefix}" if sub_prefix else pref
        d_lgt = base_dir / f"{stem}_delay_logits.npy"
        d_pmf = base_dir / f"{stem}_delay_pmf.npy"
        if delay_is_pmf is False:
            if not d_lgt.exists():
                return None
            delay_files[pref] = d_lgt
        elif delay_is_pmf is True:
            if not d_pmf.exists():
                return None
            delay_files[pref] = d_pmf
        elif d_lgt.exists():
            delay_files[pref] = d_lgt
            delay_is_pmf = False
        elif d_pmf.exists():
            delay_files[pref] = d_pmf
            delay_is_pmf = True
        else:
            return None

        c_lgt = base_dir / f"{stem}_cancel_logits.npy"
        c_prb = base_dir / f"{stem}_p_cancel.npy"
        if cancel_is_prob is False:
            if not c_lgt.exists():
                return None
            cancel_files[pref] = c_lgt
        elif cancel_is_prob is True:
            if not c_prb.exists():
                return None
            cancel_files[pref] = c_prb
        elif c_lgt.exists():
            cancel_files[pref] = c_lgt
            cancel_is_prob = False
        elif c_prb.exists():
            cancel_files[pref] = c_prb
            cancel_is_prob = True
        else:
            return None

    return ComponentSpec(
        name=name,
        delay_files=delay_files,
        delay_is_pmf=bool(delay_is_pmf),
        cancel_files=cancel_files,
        cancel_is_prob=bool(cancel_is_prob),
        source_kind=source_kind,
    )


def discover_component_models(
    models_dir: Path = MODELS_DIR,
    extra_cache_dir: Path | None = None,
) -> tuple[list[ComponentSpec], dict[str, Path] | None]:
    """Discover all aligned component prediction sets across iter1, iter2, iter3 (+ optional cache)."""
    found: dict[str, ComponentSpec] = {}
    factor_files: dict[str, Path] | None = None

    def _register(spec: ComponentSpec | None) -> None:
        if spec is not None and spec.name not in found:
            found[spec.name] = spec

    # 1. Iter 1
    iter1_dir = models_dir / "iter1"
    if (iter1_dir / "preds").is_dir():
        preds1 = iter1_dir / "preds"
        _register(_scan_dir_for_component("iter1", preds1, "iter1/preds"))
        for sub in sorted(preds1.iterdir()):
            if sub.is_dir():
                _register(_scan_dir_for_component(sub.name, sub, f"iter1/preds/{sub.name}"))
    if (iter1_dir / "stack_logits").is_dir():
        _register(_scan_dir_for_component("iter1", iter1_dir / "stack_logits", "iter1/stack_logits"))
    if extra_cache_dir is not None and (extra_cache_dir / "iter1").is_dir():
        _register(_scan_dir_for_component("iter1", extra_cache_dir / "iter1", "iter4_cache/iter1"))

    # 2. Iter 2
    iter2_dir = models_dir / "iter2"
    iter2_meta_path = iter2_dir / "model_meta.json"
    iter2_meta: dict[str, Any] = {}
    if iter2_meta_path.exists():
        with iter2_meta_path.open("r", encoding="utf-8") as f:
            iter2_meta = json.load(f)

    if (iter2_dir / "preds").is_dir():
        preds2 = iter2_dir / "preds"
        for sub in sorted(preds2.iterdir()):
            if sub.is_dir():
                _register(_scan_dir_for_component(sub.name, sub, f"iter2/preds/{sub.name}"))
        for known in ("iter2_lgb", "iter2_xgb", "iter2_mlp", "iter2_blend"):
            _register(_scan_dir_for_component(known, preds2, f"iter2/preds:{known}", sub_prefix=known))
        _register(_scan_dir_for_component("iter2_blend", preds2, "iter2/preds"))

    if (iter2_dir / "stack_logits").is_dir():
        mlp_used = iter2_meta.get("mlp_used", None)
        s_name = "iter2_mlp" if mlp_used is True else ("iter2_blend" if mlp_used is False else "iter2_stack")
        _register(_scan_dir_for_component(s_name, iter2_dir / "stack_logits", "iter2/stack_logits"))

    if extra_cache_dir is not None:
        for known in ("iter2_lgb", "iter2_xgb", "iter2_blend"):
            if (extra_cache_dir / known).is_dir():
                _register(_scan_dir_for_component(known, extra_cache_dir / known, f"iter4_cache/{known}"))

    # 3. Iter 3
    iter3_dir = models_dir / "iter3"
    iter3_meta_path = iter3_dir / "model_meta.json"
    iter3_meta: dict[str, Any] = {}
    if iter3_meta_path.exists():
        with iter3_meta_path.open("r", encoding="utf-8") as f:
            iter3_meta = json.load(f)

    if (iter3_dir / "preds").is_dir():
        preds3 = iter3_dir / "preds"
        for sub in sorted(preds3.iterdir()):
            if sub.is_dir():
                _register(_scan_dir_for_component(sub.name, sub, f"iter3/preds/{sub.name}"))
        for known in ("iter3_pure_gnn", "iter3_horizon_gated", "iter3_global"):
            _register(_scan_dir_for_component(known, preds3, f"iter3/preds:{known}", sub_prefix=known))

        blend_mode = iter3_meta.get("blend_cfg", {}).get("mode", "gnn")
        i3_name = f"iter3_{blend_mode}" if f"iter3_{blend_mode}" not in found else "iter3_gnn"
        _register(_scan_dir_for_component(i3_name, preds3, "iter3/preds"))

        # Check 16-factor loadings L_e
        cand_L = {pref: preds3 / f"{pref}_factor_L.npy" for pref in SPLIT_PREFIXES}
        if all(p.exists() for p in cand_L.values()):
            factor_files = cand_L

    # Also check top-level custom subdirs if any non-standard models exist
    return list(found.values()), factor_files


def _load_component_split_arrays(
    spec: ComponentSpec,
    prefix: str,
    expected_rows: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load (delay_raw_or_pmf [N, 20], cancel_logits [N]) as float64/float32 with strict checks."""
    d_arr = np.load(spec.delay_files[prefix]).astype(np.float32)
    c_raw = np.load(spec.cancel_files[prefix]).astype(np.float64).reshape(-1)
    if expected_rows is not None:
        if d_arr.shape != (expected_rows, NUM_BINS):
            raise AssertionError(f"{spec.name}.{prefix} delay shape {d_arr.shape} != {(expected_rows, NUM_BINS)}")
        if c_raw.shape != (expected_rows,):
            raise AssertionError(f"{spec.name}.{prefix} cancel shape {c_raw.shape} != {(expected_rows,)}")
    if not (np.all(np.isfinite(d_arr)) and np.all(np.isfinite(c_raw))):
        raise AssertionError(f"{spec.name}.{prefix} contains NaN/Inf")
    c_logits = _logit_np(c_raw) if spec.cancel_is_prob else np.clip(c_raw, -15.0, 15.0)
    return d_arr, c_logits


# ---------------------------------------------------------------------------
# Isolated GBDT Inference Worker (Extracts Iter 1 / Iter 2 GBDTs without torch)
# ---------------------------------------------------------------------------


def run_extract_gbdt_worker(
    models_dir: Path,
    cache_dir: Path,
    extract_iter2_gbdt: bool = True,
    feature_files: dict[str, Path] = FEATURE_FILES,
) -> None:
    """Isolated subprocess extracting Iter 1 (and optionally Iter 2 LGB/XGB) predictions."""
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostClassifier

    from pipeline.models.common import apply_temperature_to_logits, load_feature_manifest

    def _to_cb_df(X: np.ndarray, fcols: list[str], ccols: list[str]) -> pd.DataFrame:
        cset = set(ccols)
        return pd.DataFrame({col: (X[:, j].astype(np.int32) if col in cset else X[:, j]) for j, col in enumerate(fcols)})

    def _apply_cal(p_raw: np.ndarray, cal_obj: dict[str, Any]) -> np.ndarray:
        m = cal_obj.get("method", "raw")
        cal = cal_obj.get("calibrator")
        if m == "platt" and cal is not None:
            return np.clip(cal.predict_proba(_logit_np(p_raw)[:, None])[:, 1], 1e-6, 1.0 - 1e-6)
        if m == "isotonic" and cal is not None:
            return np.clip(cal.predict(p_raw), 1e-6, 1.0 - 1e-6)
        return np.clip(p_raw, 1e-6, 1.0 - 1e-6)

    def _ready(sub: Path) -> bool:
        return all((sub / f"{p}_delay_logits.npy").exists() and (sub / f"{p}_cancel_logits.npy").exists() for p in SPLIT_PREFIXES)

    def _load_split_X(cols: list[str], prefix: str) -> np.ndarray:
        split_key, h_col, _ = SPLIT_HORIZON_FEATURE_SPECS[prefix]
        suffix = ""
        if prefix == "transfers_test_A":
            suffix = "_A"
        elif prefix == "transfers_test_B":
            suffix = "_B"
        elif prefix == "sample_routes_test":
            suffix = "_arr"
        elif prefix == "sample_routes_test_dep":
            suffix = "_dep"
        from pipeline.models.common import _parquet_to_float32_matrix
        return _parquet_to_float32_matrix(feature_files[split_key], cols, suffix=suffix, fill_nan=False)

    # 1. Extract Iter 1 if saved model exists and not cached
    iter1_dir = models_dir / "iter1"
    c1_dir = cache_dir / "iter1"
    if (iter1_dir / "delay_lgbm.txt").exists() and not (iter1_dir / "preds").is_dir() and not _ready(c1_dir):
        t0 = time.time()
        print("[iter4][extract-worker] Extracting Iter 1 predictions from saved LightGBM + CatBoost...", flush=True)
        with (iter1_dir / "model_meta.json").open("r", encoding="utf-8") as f:
            meta1 = json.load(f)
        with (iter1_dir / "cancel_calibrator.pkl").open("rb") as f:
            cal1 = pickle.load(f)
        cols1 = list(meta1["feature_cols"])
        cats1 = list(meta1["cat_cols"])
        temp1 = float(meta1.get("delay_temperature", 1.0))
        gbm1 = lgb.Booster(model_file=str(iter1_dir / "delay_lgbm.txt"))
        lgb1_best = meta1.get("delay_best_iteration")
        lgb1_num_iter = int(lgb1_best) if lgb1_best is not None else None
        cb1 = CatBoostClassifier()
        cb1.load_model(str(iter1_dir / "cancel_catboost.cbm"))

        c1_dir.mkdir(parents=True, exist_ok=True)
        for pref in SPLIT_PREFIXES:
            X = _load_split_X(cols1, pref)
            n = len(X)
            lp = np.empty((n, NUM_BINS), dtype=np.float16)
            p_can = np.empty(n, dtype=np.float64)
            for s in range(0, n, 250_000):
                e = min(n, s + 250_000)
                raw_lgt = gbm1.predict(X[s:e], raw_score=True, num_iteration=lgb1_num_iter)
                probs = apply_temperature_to_logits(raw_lgt, temp1)
                lp[s:e] = np.clip(np.log(np.clip(probs, 1e-12, 1.0)), -25.0, 0.0).astype(np.float16)
                p_can[s:e] = cb1.predict_proba(_to_cb_df(X[s:e], cols1, cats1))[:, 1]
            p_cal = _apply_cal(p_can, cal1)
            can_lgt = np.clip(_logit_np(p_cal), -15.0, 15.0).astype(np.float16)
            np.save(c1_dir / f"{pref}_delay_logits.npy", lp)
            np.save(c1_dir / f"{pref}_cancel_logits.npy", can_lgt)
            del X, lp, p_can, can_lgt
            gc.collect()
        print(f"[iter4][extract-worker] Iter 1 cached -> {c1_dir} in {time.time() - t0:.2f}s", flush=True)

    # 2. Extract Iter 2 individual LGB / XGB / blend if requested and saved models exist
    iter2_dir = models_dir / "iter2"
    if (
        extract_iter2_gbdt
        and (iter2_dir / "delay_lgbm.txt").exists()
        and (iter2_dir / "delay_xgb.ubj").exists()
        and (iter2_dir / "model_meta.json").exists()
    ):
        with (iter2_dir / "model_meta.json").open("r", encoding="utf-8") as f:
            meta2 = json.load(f)
        has_blend_out = bool(meta2.get("mlp_used", False))
        need_lgb = not _ready(cache_dir / "iter2_lgb")
        need_xgb = not _ready(cache_dir / "iter2_xgb")
        need_blend = has_blend_out and not _ready(cache_dir / "iter2_blend")
        if need_lgb or need_xgb or need_blend:
            t0 = time.time()
            print("[iter4][extract-worker] Extracting Iter 2 component LightGBM + XGBoost predictions...", flush=True)
            manifest = load_feature_manifest()
            base_cols = list(manifest["all_cols"])
            active_cols = list(meta2["feature_cols"])
            drop_wx = "wx_temp_c" not in active_cols
            blend_cfg = meta2.get("blend_config", {})
            t_a = float(blend_cfg.get("t_a", 1.0))
            t_b = float(blend_cfg.get("t_b", 1.0))
            b_alpha = float(blend_cfg.get("best_alpha", 0.5))
            b_mode = str(blend_cfg.get("best_mode", "prob_mix"))

            gbm2 = lgb.Booster(model_file=str(iter2_dir / "delay_lgbm.txt"))
            lgb2_best = meta2.get("lgb_best_iteration")
            lgb2_num_iter = int(lgb2_best) if lgb2_best is not None else None

            bst2 = xgb.Booster()
            bst2.load_model(str(iter2_dir / "delay_xgb.ubj"))
            xgb2_best = meta2.get("xgb_best_iteration")
            if xgb2_best is not None:
                xgb_it_range = (0, int(xgb2_best))
            else:
                try:
                    xgb_it_range = (0, int(bst2.best_iteration) + 1)
                except AttributeError:
                    xgb_it_range = (0, int(bst2.num_boosted_rounds()))

            from pipeline.models.train_iter2 import ENGINEERED_COLS

            if drop_wx:
                cols_f = base_cols + ENGINEERED_COLS
                cols_after = [c for c in cols_f if c != "wx_temp_c"]
            else:
                cols_after = base_cols + ENGINEERED_COLS
            assert cols_after == active_cols, f"Iter 2 column mismatch: {len(cols_after)} vs {len(active_cols)}"

            def _add_eng(X_in: np.ndarray) -> np.ndarray:
                idx = {c: i for i, c in enumerate(base_cols)}
                Xc = X_in.copy()
                h_c = np.minimum(np.nan_to_num(Xc[:, idx["h_arr_min"]], nan=0.0), np.float32(210.0))
                Xc[:, idx["h_arr_min"]] = h_c.astype(np.float32)
                Xc[:, idx["log1p_h_arr_min"]] = np.log1p(np.maximum(np.float32(0.0), h_c)).astype(np.float32)
                Xc[:, idx["sqrt_h_arr_min"]] = np.sqrt(np.maximum(np.float32(0.0), h_c)).astype(np.float32)
                n = len(Xc)
                Xe = np.empty((n, len(ENGINEERED_COLS)), dtype=np.float32)
                um_d = Xc[:, idx["umlauf_d_obs"]]
                um_dw = np.nan_to_num(Xc[:, idx["umlauf_dwell_min"]], nan=5.0)
                ov = np.nan_to_num(Xc[:, idx["overtake_vulnerability"]], nan=0.0)
                dr = np.nan_to_num(Xc[:, idx["d_ris"]], nan=0.0)
                wx = np.nan_to_num(Xc[:, idx["wx_switch_freeze_risk"]], nan=0.0)
                us = np.nan_to_num(Xc[:, idx["umlauf_short_turn_risk"]], nan=0.0)
                ul = np.nan_to_num(Xc[:, idx["umlauf_inherited_lb"]], nan=0.0)
                mf = np.nan_to_num(Xc[:, idx["max_conflict_fv_delay"]], nan=0.0)
                rr = np.nan_to_num(Xc[:, idx["rem_reserve_est"]], nan=0.0)
                Xe[:, 0] = (um_d / np.maximum(np.float32(5.0), um_dw)).astype(np.float32)
                Xe[:, 1] = (um_d - np.maximum(np.float32(0.0), um_dw - np.float32(5.0))).astype(np.float32)
                Xe[:, 2] = (ov * (np.float32(1.0) + np.maximum(np.float32(0.0), dr))).astype(np.float32)
                Xe[:, 3] = (wx * us).astype(np.float32)
                Xe[:, 4] = np.maximum(dr, ul).astype(np.float32)
                Xe[:, 5] = (mf - np.maximum(np.float32(0.0), rr)).astype(np.float32)
                full = np.hstack([Xc, Xe])
                if drop_wx:
                    cols_f = base_cols + ENGINEERED_COLS
                    keep = np.array([c != "wx_temp_c" for c in cols_f], dtype=bool)
                    full = full[:, keep]
                return np.ascontiguousarray(full)

            (cache_dir / "iter2_lgb").mkdir(parents=True, exist_ok=True)
            (cache_dir / "iter2_xgb").mkdir(parents=True, exist_ok=True)
            if has_blend_out:
                (cache_dir / "iter2_blend").mkdir(parents=True, exist_ok=True)

            stack2_dir = iter2_dir / "stack_logits"
            for pref in SPLIT_PREFIXES:
                X_base = _load_split_X(base_cols, pref)
                X_eng = _add_eng(X_base)
                del X_base
                n = len(X_eng)
                lp_a = np.empty((n, NUM_BINS), dtype=np.float16)
                lp_b = np.empty((n, NUM_BINS), dtype=np.float16)
                lp_m = np.empty((n, NUM_BINS), dtype=np.float16) if has_blend_out else None

                for s in range(0, n, 250_000):
                    e = min(n, s + 250_000)
                    la = gbm2.predict(X_eng[s:e], raw_score=True, num_iteration=lgb2_num_iter)
                    lb = bst2.inplace_predict(X_eng[s:e], predict_type="margin", iteration_range=xgb_it_range)
                    pa = apply_temperature_to_logits(la, t_a)
                    pb = apply_temperature_to_logits(lb, t_b)
                    lpa = np.log(np.clip(pa, 1e-12, 1.0))
                    lpb = np.log(np.clip(pb, 1e-12, 1.0))
                    lp_a[s:e] = np.clip(lpa, -25.0, 0.0).astype(np.float16)
                    lp_b[s:e] = np.clip(lpb, -25.0, 0.0).astype(np.float16)
                    if lp_m is not None:
                        if b_mode == "prob_mix":
                            pm = b_alpha * pa + (1.0 - b_alpha) * pb
                            lpm = np.log(np.clip(pm, 1e-12, 1.0))
                        else:
                            lpm = b_alpha * lpa + (1.0 - b_alpha) * lpb
                            lpm -= np.max(lpm, axis=1, keepdims=True)
                        lp_m[s:e] = np.clip(lpm, -25.0, 0.0).astype(np.float16)

                # Reuse Iter-2 calibrated cancel logits (shared CatBoost cancel model)
                can_path = stack2_dir / f"{pref}_cancel_logits.npy"
                if can_path.exists():
                    can_lgt = np.load(can_path)
                else:
                    can_lgt = np.full(n, -3.5, dtype=np.float16)

                np.save(cache_dir / "iter2_lgb" / f"{pref}_delay_logits.npy", lp_a)
                np.save(cache_dir / "iter2_lgb" / f"{pref}_cancel_logits.npy", can_lgt)
                np.save(cache_dir / "iter2_xgb" / f"{pref}_delay_logits.npy", lp_b)
                np.save(cache_dir / "iter2_xgb" / f"{pref}_cancel_logits.npy", can_lgt)
                if lp_m is not None:
                    np.save(cache_dir / "iter2_blend" / f"{pref}_delay_logits.npy", lp_m)
                    np.save(cache_dir / "iter2_blend" / f"{pref}_cancel_logits.npy", can_lgt)
                del X_eng, lp_a, lp_b, lp_m
                gc.collect()
            print(f"[iter4][extract-worker] Iter 2 GBDTs cached -> {cache_dir} in {time.time() - t0:.2f}s", flush=True)


# ---------------------------------------------------------------------------
# 1. Horizon-Conditioned Non-Negative Delay PMF Blending (Strict Val Tuning)
# ---------------------------------------------------------------------------


def _optimize_weighted_pmf_bucket(
    probs_list: list[np.ndarray],
    y_delay: np.ndarray,
    y_bin: np.ndarray,
    best_single_idx: int,
    nll_weight: float = 0.10,
    reg_l2: float = 1e-3,
    chunk_size: int = 100_000,
) -> np.ndarray:
    """Fit simplex weights w >= 0, sum w = 1 for weighted-PMF using exact quadratic CRPS + NLL."""
    m = len(probs_list)
    if m == 1:
        return np.array([1.0], dtype=np.float64)

    n = len(y_delay)
    c = BIN_CENTERS
    diff_mat = np.abs(c[:, None] - c[None, :])

    # Precompute exact CRPS linear term t[m] and quadratic matrix Q[m, r] over ALL rows in bucket
    t_vec = np.zeros(m, dtype=np.float64)
    q_mat = np.zeros((m, m), dtype=np.float64)
    p_true = np.empty((n, m), dtype=np.float64)
    row_idx = np.arange(n)

    for a in range(m):
        p_true[:, a] = np.clip(probs_list[a][row_idx, y_bin], 1e-12, 1.0)

    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        y_blk = y_delay[s:e, None]
        abs_cy = np.abs(c[None, :] - y_blk)
        dp_list = []
        for a in range(m):
            pa = probs_list[a][s:e]
            t_vec[a] += float(np.sum(pa * abs_cy))
            dp_list.append(pa @ diff_mat)
        for a in range(m):
            for b in range(a, m):
                val = float(np.sum(dp_list[a] * probs_list[b][s:e]))
                q_mat[a, b] += val
                if b != a:
                    q_mat[b, a] += val

    t_vec /= float(n)
    q_mat /= float(n)
    e_best = np.zeros(m, dtype=np.float64)
    e_best[best_single_idx] = 1.0

    def obj_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
        zm = z - np.max(z)
        ex = np.exp(zm)
        w = ex / np.sum(ex)

        crps = float(np.dot(w, t_vec) - 0.5 * (w @ q_mat @ w))
        g_crps = t_vec - q_mat @ w

        p_mix = np.clip(p_true @ w, 1e-12, 1.0)
        nll = float(-np.mean(np.log(p_mix)))
        g_nll = -(p_true.T @ (1.0 / p_mix)) / float(n)

        diff_w = w - e_best
        reg = float(reg_l2 * np.dot(diff_w, diff_w))
        g_reg = 2.0 * reg_l2 * diff_w

        loss = crps + nll_weight * nll + reg
        g_w = g_crps + nll_weight * g_nll + g_reg
        g_z = w * (g_w - float(np.dot(w, g_w)))
        return loss, g_z

    starts = [np.zeros(m, dtype=np.float64)]
    z_best = np.zeros(m, dtype=np.float64)
    z_best[best_single_idx] = 2.5
    starts.append(z_best)
    # Also warm-start from per-bucket best single model
    single_losses = []
    for a in range(m):
        wa = np.zeros(m, dtype=np.float64)
        wa[a] = 1.0
        c_a = float(t_vec[a] - 0.5 * q_mat[a, a])
        nll_a = float(-np.mean(np.log(p_true[:, a])))
        single_losses.append(c_a + nll_weight * nll_a)
    b_loc = int(np.argmin(single_losses))
    if b_loc != best_single_idx:
        z_loc = np.zeros(m, dtype=np.float64)
        z_loc[b_loc] = 2.5
        starts.append(z_loc)

    best_res = None
    for z0 in starts:
        res = minimize(obj_and_grad, z0, jac=True, method="L-BFGS-B", options={"maxiter": 120, "ftol": 1e-10})
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    z_opt = best_res.x - np.max(best_res.x)
    w_opt = np.exp(z_opt)
    w_opt /= np.sum(w_opt)
    return w_opt


def _optimize_logit_pool_bucket(
    logprobs_list: list[np.ndarray],
    y_delay: np.ndarray,
    y_bin: np.ndarray,
    best_single_idx: int,
    nll_weight: float = 0.10,
    reg_l2: float = 1e-3,
    max_opt_rows: int = 120_000,
) -> np.ndarray:
    """Fit simplex weights w >= 0, sum w = 1 for logit-pool via analytic L-BFGS-B."""
    m = len(logprobs_list)
    if m == 1:
        return np.array([1.0], dtype=np.float64)

    n = len(y_delay)
    if n > max_opt_rows:
        step = max(1, n // max_opt_rows)
        sel = np.arange(0, n, step)[:max_opt_rows]
    else:
        sel = np.arange(n)

    ns = len(sel)
    # Stack [M, Ns, 20]
    lp_sub = np.stack([lp[sel] for lp in logprobs_list], axis=0)  # [M, Ns, 20]
    y_sub = y_delay[sel]
    yb_sub = y_bin[sel]
    c = BIN_CENTERS
    diff_mat = np.abs(c[:, None] - c[None, :])
    abs_cy = np.abs(c[None, :] - y_sub[:, None])  # [Ns, 20]
    y_onehot = np.zeros((ns, NUM_BINS), dtype=np.float64)
    y_onehot[np.arange(ns), yb_sub] = 1.0

    e_best = np.zeros(m, dtype=np.float64)
    e_best[best_single_idx] = 1.0

    def obj_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
        zm = z - np.max(z)
        ex = np.exp(zm)
        w = ex / np.sum(ex)

        # Weighted log-probs: [Ns, 20]
        logits = np.tensordot(w, lp_sub, axes=(0, 0))
        l_max = np.max(logits, axis=1, keepdims=True)
        e_l = np.exp(logits - l_max)
        p = e_l / np.sum(e_l, axis=1, keepdims=True)

        dp = p @ diff_mat  # [Ns, 20]
        spread = 0.5 * np.sum(dp * p, axis=1)
        term1 = np.sum(p * abs_cy, axis=1)
        crps = float(np.mean(term1 - spread))

        p_true = np.clip(p[np.arange(ns), yb_sub], 1e-12, 1.0)
        nll = float(-np.mean(np.log(p_true)))

        # Analytic gradients wrt logits
        g_p_crps = abs_cy - dp  # [Ns, 20]
        dot_pg = np.sum(p * g_p_crps, axis=1, keepdims=True)
        g_l_crps = p * (g_p_crps - dot_pg) / float(ns)
        g_l_nll = (p - y_onehot) / float(ns)
        g_logits = g_l_crps + nll_weight * g_l_nll  # [Ns, 20]

        g_w = np.einsum("mnk,nk->m", lp_sub, g_logits)
        diff_w = w - e_best
        reg = float(reg_l2 * np.dot(diff_w, diff_w))
        g_w += 2.0 * reg_l2 * diff_w

        loss = crps + nll_weight * nll + reg
        g_z = w * (g_w - float(np.dot(w, g_w)))
        return loss, g_z

    starts = [np.zeros(m, dtype=np.float64)]
    z_best = np.zeros(m, dtype=np.float64)
    z_best[best_single_idx] = 2.5
    starts.append(z_best)

    best_res = None
    for z0 in starts:
        res = minimize(obj_and_grad, z0, jac=True, method="L-BFGS-B", options={"maxiter": 80, "ftol": 1e-9})
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    z_opt = best_res.x - np.max(best_res.x)
    w_opt = np.exp(z_opt)
    w_opt /= np.sum(w_opt)
    return w_opt


def apply_horizon_conditioned_blend(
    model_arrays: list[np.ndarray],
    model_is_pmf: list[bool],
    h_arr_min: np.ndarray,
    is_regional: np.ndarray,
    blend_mode: str,
    weights_by_bucket: dict[int, np.ndarray],
    chunk_size: int = 200_000,
) -> np.ndarray:
    """Apply fitted per-bucket simplex weights in memory-bounded chunks -> float64 PMF [N, 20]."""
    n = len(h_arr_min)
    b_ids = bucket_8_keys(h_arr_min, is_regional)
    w_mat = np.stack([weights_by_bucket[b] for b in range(8)], axis=0)  # [8, M]
    w_rows = w_mat[b_ids]  # [N, M]

    out_pmf = np.empty((n, NUM_BINS), dtype=np.float64)
    m = len(model_arrays)

    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        wr = w_rows[s:e]  # [B, M]
        if blend_mode == "weighted_pmf":
            acc = np.zeros((e - s, NUM_BINS), dtype=np.float64)
            for j in range(m):
                pj = _pmf_to_probs(model_arrays[j][s:e], model_is_pmf[j])
                acc += wr[:, j : j + 1] * pj
            acc = np.maximum(acc, 0.0)
            out_pmf[s:e] = acc / np.maximum(np.sum(acc, axis=1, keepdims=True), 1e-12)
        else:  # logit_pool
            acc = np.zeros((e - s, NUM_BINS), dtype=np.float64)
            for j in range(m):
                lpj = _pmf_to_logprobs(model_arrays[j][s:e], model_is_pmf[j])
                acc += wr[:, j : j + 1] * lpj
            out_pmf[s:e] = _softmax_np(acc)
    return out_pmf


def fit_val_horizon_conditioned_blend(
    specs: list[ComponentSpec],
    val_delay_arrays: list[np.ndarray],
    val_h_arr: np.ndarray,
    val_is_reg: np.ndarray,
    y_delay_val: np.ndarray,
    y_canceled_val: np.ndarray,
    min_bucket_rows: int = 500,
    nll_weight: float = 0.10,
    reg_l2: float = 1e-3,
) -> dict[str, Any]:
    """Fit weighted_pmf and logit_pool simplex weights per (horizon, is_regional) strictly on Val."""
    nc = np.asarray(y_canceled_val) == 0
    y_d_nc = np.asarray(y_delay_val[nc], dtype=np.float64)
    y_b_nc = delay_to_bin(y_d_nc)
    h_nc = val_h_arr[nc]
    reg_nc = val_is_reg[nc]
    b8_nc = bucket_8_keys(h_nc, reg_nc)
    hb4_nc = horizon_bucket_4_indices(h_nc)

    m = len(specs)
    # Single-model Val benchmarks + Weighted-PMF first, then free probs_nc before Logit-Pool
    # to keep peak memory low on 1.45M Val rows.
    probs_nc = [_pmf_to_probs(arr[nc], sp.delay_is_pmf) for arr, sp in zip(val_delay_arrays, specs)]

    single_metrics: dict[str, dict[str, float]] = {}
    single_scores: list[float] = []
    for sp, p_m in zip(specs, probs_nc):
        met = eval_pmf_metrics(p_m, y_d_nc, y_b_nc)
        single_metrics[sp.name] = met
        single_scores.append(met["crps_min"])
    best_single_idx = int(np.argmin(single_scores))

    def _fit_mode(mode: str, feats_nc: list[np.ndarray]) -> tuple[dict[int, np.ndarray], dict[int, str], np.ndarray, dict[str, float]]:
        w_by_b: dict[int, np.ndarray] = {}
        fb_by_b: dict[int, str] = {}

        w_global: np.ndarray | None = None
        w_h4: dict[int, np.ndarray] = {}

        def _opt(mask: np.ndarray, disallow_iter1: bool = False) -> np.ndarray:
            active_idxs = [
                i for i, sp in enumerate(specs)
                if not (disallow_iter1 and sp.name == "iter1")
            ]
            if not active_idxs or len(active_idxs) == len(specs):
                if mode == "weighted_pmf":
                    return _optimize_weighted_pmf_bucket(
                        [p[mask] for p in feats_nc],
                        y_d_nc[mask],
                        y_b_nc[mask],
                        best_single_idx=best_single_idx,
                        nll_weight=nll_weight,
                        reg_l2=reg_l2,
                    )
                return _optimize_logit_pool_bucket(
                    [lp[mask] for lp in feats_nc],
                    y_d_nc[mask],
                    y_b_nc[mask],
                    best_single_idx=best_single_idx,
                    nll_weight=nll_weight,
                    reg_l2=reg_l2,
                )
            sub_scores = [single_scores[i] for i in active_idxs]
            sub_best = int(np.argmin(sub_scores))
            if mode == "weighted_pmf":
                w_sub = _optimize_weighted_pmf_bucket(
                    [feats_nc[i][mask] for i in active_idxs],
                    y_d_nc[mask],
                    y_b_nc[mask],
                    best_single_idx=sub_best,
                    nll_weight=nll_weight,
                    reg_l2=reg_l2,
                )
            else:
                w_sub = _optimize_logit_pool_bucket(
                    [feats_nc[i][mask] for i in active_idxs],
                    y_d_nc[mask],
                    y_b_nc[mask],
                    best_single_idx=sub_best,
                    nll_weight=nll_weight,
                    reg_l2=reg_l2,
                )
            w_full = np.zeros(len(specs), dtype=np.float64)
            for j, orig_i in enumerate(active_idxs):
                w_full[orig_i] = w_sub[j]
            return w_full

        for b_id in range(8):
            disallow_i1 = b_id >= 6
            mask = b8_nc == b_id
            cnt = int(mask.sum())
            if cnt >= min_bucket_rows:
                w_by_b[b_id] = _opt(mask, disallow_iter1=disallow_i1)
                fb_by_b[b_id] = "exact"
            else:
                h_idx = b_id // 2
                h_mask = hb4_nc == h_idx
                if int(h_mask.sum()) >= min_bucket_rows:
                    if h_idx not in w_h4:
                        w_h4[h_idx] = _opt(h_mask, disallow_iter1=disallow_i1)
                    w_by_b[b_id] = w_h4[h_idx].copy()
                    fb_by_b[b_id] = f"fallback_horizon_{ITER4_HORIZON_NAMES[h_idx]}"
                else:
                    if w_global is None:
                        w_global = _opt(np.ones(len(y_d_nc), dtype=bool))
                    w_by_b[b_id] = w_global.copy()
                    fb_by_b[b_id] = "fallback_global"

        pmf_val_nc = apply_horizon_conditioned_blend(
            [arr[nc] for arr in val_delay_arrays],
            [sp.delay_is_pmf for sp in specs],
            h_nc,
            reg_nc,
            mode,
            w_by_b,
        )
        met = eval_pmf_metrics(pmf_val_nc, y_d_nc, y_b_nc)
        return w_by_b, fb_by_b, pmf_val_nc, met

    w_pmf, fb_pmf, val_pmf_mix, met_pmf = _fit_mode("weighted_pmf", probs_nc)
    del probs_nc
    gc.collect()

    lps_nc = [_pmf_to_logprobs(arr[nc], sp.delay_is_pmf) for arr, sp in zip(val_delay_arrays, specs)]
    w_lgt, fb_lgt, val_pmf_lgt, met_lgt = _fit_mode("logit_pool", lps_nc)
    del lps_nc
    gc.collect()

    if met_lgt["crps_min"] < met_pmf["crps_min"] - 1e-6:
        selected_mode = "logit_pool"
        selected_w = w_lgt
        selected_fb = fb_lgt
        selected_val_nc = val_pmf_lgt
        selected_met = met_lgt
    else:
        selected_mode = "weighted_pmf"
        selected_w = w_pmf
        selected_fb = fb_pmf
        selected_val_nc = val_pmf_mix
        selected_met = met_pmf

    return {
        "component_names": [s.name for s in specs],
        "best_single_model": specs[best_single_idx].name,
        "single_model_val_metrics": single_metrics,
        "weighted_pmf_val_metrics": met_pmf,
        "logit_pool_val_metrics": met_lgt,
        "selected_mode": selected_mode,
        "selected_val_metrics": selected_met,
        "weights_by_bucket": selected_w,
        "fallback_by_bucket": selected_fb,
        "val_nc_mask": nc,
        "val_pmf_nc": selected_val_nc,
    }


# ---------------------------------------------------------------------------
# 2. Conformal PIT CDF Warping (Strict Val GroupKFold(service_date))
# ---------------------------------------------------------------------------


def deterministic_uniform_hash(indices: np.ndarray, seed: int = 20261119) -> np.ndarray:
    """Deterministic SplitMix64 per-row hash mapping integer indices -> Uniform(0, 1)."""
    x = np.asarray(indices, dtype=np.uint64) ^ np.uint64(seed)
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = x ^ (x >> np.uint64(31))
    return ((x >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)


def compute_randomized_pit(
    pmf: np.ndarray,
    y_delay: np.ndarray,
    row_indices: np.ndarray,
    seed: int = 20261119,
) -> np.ndarray:
    """Compute randomized PIT u_i = F_ens(y_i) with uniform intra-bin tie-breaking."""
    y_bin = delay_to_bin(y_delay)
    cdf = np.cumsum(np.asarray(pmf, dtype=np.float64), axis=1)
    cdf[:, -1] = 1.0
    n = len(y_delay)
    r_idx = np.arange(n)
    f_hi = cdf[r_idx, y_bin]
    f_lo = np.where(y_bin > 0, cdf[r_idx, np.maximum(0, y_bin - 1)], 0.0)
    tie = deterministic_uniform_hash(row_indices, seed=seed)
    u = f_lo + tie * np.maximum(0.0, f_hi - f_lo)
    return np.clip(u, 1e-7, 1.0 - 1e-7)


def fit_smoothed_pit_map_64(
    u_pit: np.ndarray,
    n_bins: int = 64,
    dirichlet_alpha: float = 1.0,
) -> np.ndarray:
    """Fit strictly monotone smoothed 64-bin empirical PIT CDF knots_y of length 65."""
    u = np.clip(np.asarray(u_pit, dtype=np.float64), 0.0, 1.0 - 1e-12)
    b_idx = np.minimum(n_bins - 1, (u * n_bins).astype(np.int64))
    counts = np.bincount(b_idx, minlength=n_bins).astype(np.float64)
    dens = counts + float(dirichlet_alpha)
    dens = dens / np.sum(dens)
    # 3-tap smoothing kernel [0.2, 0.6, 0.2] with edge-preserving renormalization
    smoothed = np.empty_like(dens)
    smoothed[0] = 0.8 * dens[0] + 0.2 * dens[1]
    smoothed[1:-1] = 0.2 * dens[:-2] + 0.6 * dens[1:-1] + 0.2 * dens[2:]
    smoothed[-1] = 0.2 * dens[-2] + 0.8 * dens[-1]
    smoothed = np.maximum(smoothed, 1e-4 / n_bins)
    smoothed /= np.sum(smoothed)

    knots_y = np.zeros(n_bins + 1, dtype=np.float64)
    knots_y[1:] = np.cumsum(smoothed)
    knots_y[-1] = 1.0
    return knots_y


def shrink_pit_knots(knots_emp: np.ndarray, lambda_id: float) -> np.ndarray:
    """Shrink empirical PIT knots toward exact identity [0, 1/64, ..., 1]."""
    knots_id = np.linspace(0.0, 1.0, len(knots_emp), dtype=np.float64)
    k = (1.0 - float(lambda_id)) * knots_emp + float(lambda_id) * knots_id
    k[0] = 0.0
    k[-1] = 1.0
    return np.maximum.accumulate(k)


def apply_pit_warp_to_pmf(
    pmf: np.ndarray,
    h_arr_min: np.ndarray,
    is_regional: np.ndarray,
    knots_by_bucket: dict[int, np.ndarray],
    n_pit_bins: int = 64,
    chunk_size: int = 200_000,
) -> np.ndarray:
    """Reshape 20-bin PMF masses cleanly via monotone piecewise-linear G_b(CDF)."""
    n = len(pmf)
    b_ids = bucket_8_keys(h_arr_min, is_regional)
    knots_x = np.linspace(0.0, 1.0, n_pit_bins + 1, dtype=np.float64)
    out = np.empty((n, NUM_BINS), dtype=np.float64)

    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        p_blk = np.asarray(pmf[s:e], dtype=np.float64)
        cdf = np.cumsum(p_blk, axis=1)
        cdf[:, -1] = 1.0
        cdf_full = np.concatenate([np.zeros((e - s, 1), dtype=np.float64), cdf], axis=1)  # [B, 21]
        b_blk = b_ids[s:e]

        warped_cdf = np.empty_like(cdf_full)
        for b_id in range(8):
            m_b = b_blk == b_id
            if np.any(m_b):
                warped_cdf[m_b] = np.interp(cdf_full[m_b], knots_x, knots_by_bucket[b_id])
        warped_cdf[:, 0] = 0.0
        warped_cdf[:, -1] = 1.0
        p_new = np.maximum(np.diff(warped_cdf, axis=1), 0.0)
        row_s = np.sum(p_new, axis=1, keepdims=True)
        out[s:e] = p_new / np.maximum(row_s, 1e-12)
    return out


def _fit_bucket_pit_maps(
    u_pit: np.ndarray,
    h_arr_min: np.ndarray,
    is_regional: np.ndarray,
    min_bucket_rows: int = 500,
    n_pit_bins: int = 64,
) -> tuple[dict[int, np.ndarray], dict[int, str]]:
    b8 = bucket_8_keys(h_arr_min, is_regional)
    hb4 = horizon_bucket_4_indices(h_arr_min)
    emp_by_b: dict[int, np.ndarray] = {}
    fb_by_b: dict[int, str] = {}
    k_h4: dict[int, np.ndarray] = {}
    k_glob: np.ndarray | None = None

    for b_id in range(8):
        m = b8 == b_id
        if int(m.sum()) >= min_bucket_rows:
            emp_by_b[b_id] = fit_smoothed_pit_map_64(u_pit[m], n_bins=n_pit_bins)
            fb_by_b[b_id] = "exact"
        else:
            h_idx = b_id // 2
            hm = hb4 == h_idx
            if int(hm.sum()) >= min_bucket_rows:
                if h_idx not in k_h4:
                    k_h4[h_idx] = fit_smoothed_pit_map_64(u_pit[hm], n_bins=n_pit_bins)
                emp_by_b[b_id] = k_h4[h_idx].copy()
                fb_by_b[b_id] = f"fallback_horizon_{ITER4_HORIZON_NAMES[h_idx]}"
            else:
                if k_glob is None:
                    k_glob = fit_smoothed_pit_map_64(u_pit, n_bins=n_pit_bins)
                emp_by_b[b_id] = k_glob.copy()
                fb_by_b[b_id] = "fallback_global"
    return emp_by_b, fb_by_b


def tune_val_conformal_pit_warping(
    val_pmf_nc: np.ndarray,
    y_delay_nc: np.ndarray,
    h_arr_nc: np.ndarray,
    is_reg_nc: np.ndarray,
    val_dates_nc: np.ndarray,
    global_nc_indices: np.ndarray,
    min_bucket_rows: int = 500,
    seed: int = 20261119,
) -> dict[str, Any]:
    """Tune lambda_id in {0.0, 0.25, 0.5, 0.75, 1.0} via Val GroupKFold(service_date)."""
    y_bin_nc = delay_to_bin(y_delay_nc)
    u_pit_all = compute_randomized_pit(val_pmf_nc, y_delay_nc, global_nc_indices, seed=seed)

    uniq_dates = np.unique(val_dates_nc)
    if len(uniq_dates) >= 3:
        n_splits = min(5, len(uniq_dates))
        folds = list(GroupKFold(n_splits=n_splits).split(val_pmf_nc, y_bin_nc, groups=val_dates_nc))
        cv_mode = f"GroupKFold(service_date, k={n_splits})"
    else:
        folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(val_pmf_nc))
        cv_mode = "KFold(k=5)"

    # Fit per-fold empirical maps once, then sweep lambda_id cleanly
    fold_emp_maps = []
    for tr_idx, va_idx in folds:
        emp_b, _ = _fit_bucket_pit_maps(
            u_pit_all[tr_idx], h_arr_nc[tr_idx], is_reg_nc[tr_idx], min_bucket_rows=min_bucket_rows
        )
        fold_emp_maps.append((va_idx, emp_b))

    cv_results: list[dict[str, Any]] = []
    id_metrics = eval_pmf_metrics(val_pmf_nc, y_delay_nc, y_bin_nc)
    crps_id = id_metrics["crps_min"]
    gap_id = id_metrics["p90_cov_gap"]

    for lam in LAMBDA_ID_GRID:
        if abs(lam - 1.0) < 1e-9:
            met = id_metrics
        else:
            oof_pmf = np.empty_like(val_pmf_nc)
            for va_idx, emp_b in fold_emp_maps:
                knots_lam = {b: shrink_pit_knots(emp_b[b], lam) for b in range(8)}
                oof_pmf[va_idx] = apply_pit_warp_to_pmf(
                    val_pmf_nc[va_idx], h_arr_nc[va_idx], is_reg_nc[va_idx], knots_lam
                )
            met = eval_pmf_metrics(oof_pmf, y_delay_nc, y_bin_nc)

        score = met["crps_min"] + 0.5 * met["p90_cov_gap"]
        eligible = bool(
            met["crps_min"] <= crps_id + 0.002 + 1e-9
            and (
                abs(lam - 1.0) < 1e-9
                or met["crps_min"] < crps_id - 1e-5
                or met["p90_cov_gap"] < gap_id - 5e-5
            )
        )
        cv_results.append(
            {
                "lambda_id": lam,
                "eligible": eligible,
                "combined_score": round(score, 5),
                **met,
            }
        )

    elig_list = [r for r in cv_results if r["eligible"]]
    best_row = min(elig_list, key=lambda r: (r["combined_score"], r["crps_min"]))
    best_lam = float(best_row["lambda_id"])
    apply_warping = best_lam < 1.0 - 1e-9

    full_emp_b, fb_by_b = _fit_bucket_pit_maps(u_pit_all, h_arr_nc, is_reg_nc, min_bucket_rows=min_bucket_rows)
    final_knots = {b: shrink_pit_knots(full_emp_b[b], best_lam) for b in range(8)}

    if apply_warping:
        val_pmf_warped = apply_pit_warp_to_pmf(val_pmf_nc, h_arr_nc, is_reg_nc, final_knots)
        final_val_met = eval_pmf_metrics(val_pmf_warped, y_delay_nc, y_bin_nc)
        if final_val_met["crps_min"] > crps_id + 0.002 + 1e-9:
            apply_warping = False
            best_lam = 1.0
            final_knots = {b: shrink_pit_knots(full_emp_b[b], 1.0) for b in range(8)}
            val_pmf_warped = val_pmf_nc
            final_val_met = id_metrics
    else:
        val_pmf_warped = val_pmf_nc
        final_val_met = id_metrics

    return {
        "cv_mode": cv_mode,
        "apply_pit_warping": apply_warping,
        "selected_lambda_id": best_lam,
        "identity_val_metrics": id_metrics,
        "oof_cv_sweep": cv_results,
        "final_val_metrics": final_val_met,
        "fallback_by_bucket": fb_by_b,
        "knots_by_bucket": final_knots,
        "val_pmf_nc": val_pmf_warped,
    }


# ---------------------------------------------------------------------------
# 3. GroupKFold Logistic Cancel Stacker on Val
# ---------------------------------------------------------------------------


def _make_logreg(c_val: float) -> LogisticRegression:
    params = inspect.signature(LogisticRegression).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=1.0 / float(c_val), solver="lbfgs", max_iter=500)
    return LogisticRegression(C=float(c_val), solver="lbfgs", max_iter=500)


def fit_val_cancel_stacker(
    specs: list[ComponentSpec],
    val_cancel_logits: list[np.ndarray],
    y_canceled_val: np.ndarray,
    val_dates: np.ndarray,
) -> dict[str, Any]:
    """Fit GroupKFold(service_date) LogisticRegression stacker over Iter 1/2/3 cancel logits."""
    y_i = np.asarray(y_canceled_val, dtype=np.int32)
    raw_cols = [np.clip(c, -15.0, 15.0) for c in val_cancel_logits]

    # Deduplicate identical Val cancel logit columns (e.g. shared Iter-2 CatBoost logits)
    active_indices: list[int] = []
    for idx, col in enumerate(raw_cols):
        is_dup = any(np.max(np.abs(col - raw_cols[prev])) < 1e-4 for prev in active_indices)
        if not is_dup:
            active_indices.append(idx)
    active_names = [specs[i].name for i in active_indices]
    X_can = np.column_stack([raw_cols[i] for i in active_indices])

    if len(np.unique(y_i)) < 2:
        p_const = np.full(len(y_i), float(np.mean(y_i)), dtype=np.float64)
        return {
            "cv_mode": "constant_single_class",
            "active_indices": active_indices,
            "active_components": active_names,
            "selected_C": 1.0,
            "intercept": round(float(_logit_np(np.array([np.mean(y_i)]))[0]), 5),
            "coefficients": {n: 0.0 for n in active_names},
            "single_model_val_metrics": {},
            "c_sweep": [],
            "oof_val_metrics": {"brier": 0.0, "logloss": 0.0, "ece_10bin": 0.0, "roc_auc": 0.5},
            "stacker": None,
            "val_p_cancel": np.clip(p_const, 1e-6, 1.0 - 1e-6),
        }

    uniq_dates = np.unique(val_dates)
    if len(uniq_dates) >= 3:
        n_splits = min(5, len(uniq_dates))
        folds = list(GroupKFold(n_splits=n_splits).split(X_can, y_i, groups=val_dates))
        cv_mode = f"GroupKFold(service_date, k={n_splits})"
    else:
        folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(X_can))
        cv_mode = "KFold(k=5)"

    single_metrics: dict[str, dict[str, float]] = {}
    for idx, sp in enumerate(specs):
        p_s = _sigmoid_np(raw_cols[idx])
        single_metrics[sp.name] = {
            "brier": round(float(brier_score_loss(y_i, p_s)), 6),
            "logloss": round(float(log_loss(y_i, np.clip(p_s, 1e-6, 1.0 - 1e-6))), 6),
            "ece_10bin": round(ece_10bin(y_i, p_s), 6),
            "roc_auc": round(float(roc_auc_score(y_i, p_s)), 5),
        }

    best_c = 1.0
    best_score = 999.0
    c_sweep: list[dict[str, Any]] = []
    best_oof_p = np.zeros(len(y_i), dtype=np.float64)

    for c_val in CANCEL_C_GRID:
        oof_p = np.empty(len(y_i), dtype=np.float64)
        for tr_idx, va_idx in folds:
            if len(np.unique(y_i[tr_idx])) < 2:
                oof_p[va_idx] = float(np.mean(y_i[tr_idx]))
                continue
            lr = _make_logreg(c_val)
            lr.fit(X_can[tr_idx], y_i[tr_idx])
            oof_p[va_idx] = lr.predict_proba(X_can[va_idx])[:, 1]
        br = float(brier_score_loss(y_i, oof_p))
        ll = float(log_loss(y_i, np.clip(oof_p, 1e-6, 1.0 - 1e-6)))
        ece = ece_10bin(y_i, oof_p)
        auc = float(roc_auc_score(y_i, oof_p))
        sc = br + 0.5 * ece
        c_sweep.append(
            {
                "C": c_val,
                "brier": round(br, 6),
                "logloss": round(ll, 6),
                "ece_10bin": round(ece, 6),
                "roc_auc": round(auc, 5),
                "brier_plus_0.5ece": round(sc, 6),
            }
        )
        if sc < best_score - 1e-7:
            best_score = sc
            best_c = c_val
            best_oof_p = oof_p.copy()

    stacker = _make_logreg(best_c)
    stacker.fit(X_can, y_i)
    coefs = {name: round(float(w), 5) for name, w in zip(active_names, stacker.coef_[0])}

    return {
        "cv_mode": cv_mode,
        "active_indices": active_indices,
        "active_components": active_names,
        "selected_C": best_c,
        "intercept": round(float(stacker.intercept_[0]), 5),
        "coefficients": coefs,
        "single_model_val_metrics": single_metrics,
        "c_sweep": c_sweep,
        "oof_val_metrics": {
            "brier": round(float(brier_score_loss(y_i, best_oof_p)), 6),
            "logloss": round(float(log_loss(y_i, np.clip(best_oof_p, 1e-6, 1.0 - 1e-6))), 6),
            "ece_10bin": round(ece_10bin(y_i, best_oof_p), 6),
            "roc_auc": round(float(roc_auc_score(y_i, best_oof_p)), 5),
        },
        "stacker": stacker,
        "val_p_cancel": np.clip(stacker.predict_proba(X_can)[:, 1], 1e-6, 1.0 - 1e-6),
    }


def apply_cancel_stacker(
    stacker: LogisticRegression | None,
    cancel_logits_list: list[np.ndarray],
    active_indices: list[int] | None = None,
) -> np.ndarray:
    idxs = active_indices if active_indices is not None else list(range(len(cancel_logits_list)))
    X_can = np.column_stack([np.clip(cancel_logits_list[i], -15.0, 15.0) for i in idxs])
    if stacker is None:
        return np.clip(_sigmoid_np(np.mean(X_can, axis=1)), 1e-6, 1.0 - 1e-6)
    return np.clip(stacker.predict_proba(X_can)[:, 1], 1e-6, 1.0 - 1e-6)


# ---------------------------------------------------------------------------
# 4. 16-Factor Copula Scale Tuning on Val
# ---------------------------------------------------------------------------


def load_val_transfer_pairs(
    cache_dir: Path,
    val_snapshot_path: Path = SNAPSHOT_FILES["val"],
    min_transfer_min: float = 6.0,
) -> dict[str, np.ndarray]:
    """Extract causal Val transfer_hub pairs matching train_iter3.extract_val_transfer_pairs."""
    import torch

    with (cache_dir / "cache_manifest.json").open("r", encoding="utf-8") as f:
        cm = json.load(f)

    snap_tbl = pq.read_table(
        val_snapshot_path,
        columns=["t_sched_arr_utc", "t_sched_dep_utc", "y_delay_min", "y_canceled"],
    )
    t_arr = snap_tbl["t_sched_arr_utc"].to_numpy(zero_copy_only=False).astype("datetime64[s]").astype(np.int64)
    t_dep_raw = snap_tbl["t_sched_dep_utc"].to_numpy(zero_copy_only=False)
    t_dep = np.where(
        np.isnat(t_dep_raw),
        snap_tbl["t_sched_arr_utc"].to_numpy(zero_copy_only=False),
        t_dep_raw,
    ).astype("datetime64[s]").astype(np.int64)
    y_delay = np.nan_to_num(
        snap_tbl["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32),
        nan=0.0,
    )
    y_canceled = snap_tbl["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)

    u_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    for ch_info in cm["splits"]["val"]["chunks"]:
        ch = torch.load(cache_dir / ch_info["file"], map_location="cpu", weights_only=True)
        np_ptr = ch["node_ptr"].numpy()
        row_idx = ch["row_idx"].numpy()
        p_ptr = ch["pair_ptr"].numpy()
        pi = ch["pair_index"].numpy()
        pt = ch["pair_type"].numpy()
        for s in range(int(ch["n_snaps"])):
            p0, p1 = int(p_ptr[s]), int(p_ptr[s + 1])
            if p1 <= p0:
                continue
            m = pt[p0:p1] == 0  # transfer_hub
            if np.any(m):
                base = int(np_ptr[s])
                u_list.append(row_idx[base + pi[0, p0:p1][m]])
                v_list.append(row_idx[base + pi[1, p0:p1][m]])

    if not u_list:
        return {
            "u_row": np.zeros(0, dtype=np.int64),
            "v_row": np.zeros(0, dtype=np.int64),
            "sched_buf": np.zeros(0, dtype=np.float32),
            "min_tr": np.zeros(0, dtype=np.float32),
            "caught": np.zeros(0, dtype=np.float64),
        }

    u_row = np.concatenate(u_list).astype(np.int64)
    v_row = np.concatenate(v_list).astype(np.int64)
    sched_buf = ((t_dep[v_row] - t_arr[u_row]) / 60.0).astype(np.float32)
    min_tr = np.full(len(u_row), min_transfer_min, dtype=np.float32)
    caught = (
        (y_canceled[u_row] == 0)
        & (y_canceled[v_row] == 0)
        & ((sched_buf + y_delay[v_row] - y_delay[u_row]) >= min_tr)
    ).astype(np.float64)
    return {
        "u_row": u_row,
        "v_row": v_row,
        "sched_buf": sched_buf,
        "min_tr": min_tr,
        "caught": caught,
    }


def tune_copula_alpha_on_val(
    val_pmf: np.ndarray,
    val_p_cancel: np.ndarray,
    val_L: np.ndarray,
    val_tr_pairs: dict[str, np.ndarray],
    device: str,
    n_draws: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Sweep copula factor scale alpha in [0.5, 0.75, 1.0, 1.15, 1.25] on Val transfer pairs."""
    from pipeline.models.train_iter3 import compute_copula_transfer_probs_mc, compute_indep_pmf_transfer_probs_fast

    u = val_tr_pairs["u_row"]
    v = val_tr_pairs["v_row"]
    buf = val_tr_pairs["sched_buf"]
    mtr = val_tr_pairs["min_tr"]
    yt = val_tr_pairs["caught"]

    p_indep = compute_indep_pmf_transfer_probs_fast(
        val_pmf[u], val_p_cancel[u], val_pmf[v], val_p_cancel[v], buf, mtr
    )
    br_ind = float(np.mean((p_indep - yt) ** 2))
    ece_ind = ece_10bin(yt, p_indep)
    auc_ind = roc_auc_score_fast(yt, p_indep)

    sweep: list[dict[str, Any]] = []
    best_alpha = 1.0
    best_obj = 999.0

    for alpha in COPULA_ALPHA_GRID:
        L_scaled = normalize_if_gt1(val_L * math.sqrt(alpha))
        p_cop = compute_copula_transfer_probs_mc(
            val_pmf[u],
            val_p_cancel[u],
            L_scaled[u],
            val_pmf[v],
            val_p_cancel[v],
            L_scaled[v],
            buf,
            mtr,
            device=device,
            n_draws=n_draws,
            chunk_size=16384,
            seed=seed,
        )
        br = float(np.mean((p_cop - yt) ** 2))
        ece = ece_10bin(yt, p_cop)
        auc = roc_auc_score_fast(yt, p_cop)
        obj = br + 0.5 * ece
        sweep.append(
            {
                "alpha": alpha,
                "brier": round(br, 6),
                "ece_10bin": round(ece, 6),
                "roc_auc": round(auc, 5),
                "brier_plus_0.5ece": round(obj, 6),
            }
        )
        if obj < best_obj - 1e-7:
            best_obj = obj
            best_alpha = alpha

    return {
        "n_val_transfer_pairs": int(len(yt)),
        "mc_draws": int(n_draws),
        "indep_val_metrics": {
            "brier": round(br_ind, 6),
            "ece_10bin": round(ece_ind, 6),
            "roc_auc": round(auc_ind, 5),
            "brier_plus_0.5ece": round(br_ind + 0.5 * ece_ind, 6),
        },
        "alpha_sweep": sweep,
        "selected_alpha": best_alpha,
    }


# ---------------------------------------------------------------------------
# Core End-to-End Iter 4 Orchestrator (Shared by Real Run & Smoke Test)
# ---------------------------------------------------------------------------


def run_iter4_pipeline(
    *,
    models_dir: Path,
    out_dir: Path,
    results_path: Path,
    cache_dir: Path,
    feature_files: dict[str, Path],
    snapshot_files: dict[str, Path],
    eval_ds: EvalDatasets | None,
    baseline_json_path: Path,
    mc_draws: int = 2000,
    min_bucket_rows: int = 500,
    nll_weight: float = 0.10,
    reg_l2: float = 1e-3,
    seed: int = 42,
    extract_missing_gbdt: bool = True,
    save_preds: bool = False,
) -> dict[str, Any]:
    import torch

    from pipeline.models.train_iter3 import compute_copula_transfer_probs_mc, evaluate_sample_routes_copula

    t_all = time.time()
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    extra_cache = out_dir / "_component_cache"
    if extract_missing_gbdt:
        # Check if iter1 or iter2 saved models exist without exported preds/
        need_i1 = (models_dir / "iter1" / "delay_lgbm.txt").exists() and not (models_dir / "iter1" / "preds").is_dir()
        need_i2 = (
            (models_dir / "iter2" / "delay_lgbm.txt").exists()
            and (models_dir / "iter2" / "delay_xgb.ubj").exists()
            and not (models_dir / "iter2" / "preds").is_dir()
        )
        if need_i1 or need_i2:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pipeline.models.train_iter4_ensemble",
                    "--extract-gbdt-worker",
                    "--models-dir",
                    str(models_dir),
                    "--cache-dir-extract",
                    str(extra_cache),
                ],
                check=True,
            )

    specs, factor_files = discover_component_models(models_dir, extra_cache_dir=extra_cache if extra_cache.exists() else None)
    if not specs:
        raise FileNotFoundError(
            f"No component model predictions found under {models_dir}/iter{{1,2,3}}. "
            "Ensure at least one iteration has exported predictions or saved model artifacts."
        )
    print(f"[iter4] Discovered {len(specs)} component models: {[(s.name, s.source_kind) for s in specs]}", flush=True)
    print(f"[iter4] 16-Factor loadings available: {factor_files is not None} | device={device}", flush=True)

    # ------------------------------------------------------------------
    # 1. Load Val Targets + Metadata + Component Val Arrays
    # ------------------------------------------------------------------
    snap_val = pq.read_table(snapshot_files["val"], columns=["y_delay_min", "y_canceled", "service_date"])
    y_delay_val = np.nan_to_num(snap_val["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float64), nan=0.0)
    y_canceled_val = snap_val["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
    val_dates = snap_val["service_date"].to_pandas().astype(str).to_numpy()
    n_val = len(y_delay_val)
    val_h_arr, val_is_reg = _load_split_bucket_features("val", feature_files=feature_files)
    assert len(val_h_arr) == n_val, f"Val alignment mismatch: {len(val_h_arr)} != {n_val}"

    val_delay_arrays: list[np.ndarray] = []
    val_cancel_logits: list[np.ndarray] = []
    for sp in specs:
        da, cl = _load_component_split_arrays(sp, "val", expected_rows=n_val)
        val_delay_arrays.append(da)
        val_cancel_logits.append(cl)

    # ------------------------------------------------------------------
    # 2. Horizon-Conditioned Simplex Blending on Val
    # ------------------------------------------------------------------
    t_blend = time.time()
    blend_res = fit_val_horizon_conditioned_blend(
        specs=specs,
        val_delay_arrays=val_delay_arrays,
        val_h_arr=val_h_arr,
        val_is_reg=val_is_reg,
        y_delay_val=y_delay_val,
        y_canceled_val=y_canceled_val,
        min_bucket_rows=min_bucket_rows,
        nll_weight=nll_weight,
        reg_l2=reg_l2,
    )
    blend_mode = blend_res["selected_mode"]
    weights_by_bucket = blend_res["weights_by_bucket"]
    print(
        f"[iter4][blend][Val] mode={blend_mode} | weighted_pmf CRPS={blend_res['weighted_pmf_val_metrics']['crps_min']:.5f} "
        f"| logit_pool CRPS={blend_res['logit_pool_val_metrics']['crps_min']:.5f} "
        f"| best_single({blend_res['best_single_model']})={blend_res['single_model_val_metrics'][blend_res['best_single_model']]['crps_min']:.5f} "
        f"({time.time() - t_blend:.2f}s)",
        flush=True,
    )
    for b_id in range(8):
        w_str = ", ".join(f"{s.name}:{w:.3f}" for s, w in zip(specs, weights_by_bucket[b_id]))
        print(f"    [{bucket_8_label(b_id):<22s}] ({blend_res['fallback_by_bucket'][b_id]}) -> {w_str}", flush=True)

    # ------------------------------------------------------------------
    # 3. Conformal PIT CDF Warping on Val (GroupKFold(service_date))
    # ------------------------------------------------------------------
    t_pit = time.time()
    nc_val = blend_res["val_nc_mask"]
    global_nc_indices = np.where(nc_val)[0]
    pit_res = tune_val_conformal_pit_warping(
        val_pmf_nc=blend_res["val_pmf_nc"],
        y_delay_nc=y_delay_val[nc_val],
        h_arr_nc=val_h_arr[nc_val],
        is_reg_nc=val_is_reg[nc_val],
        val_dates_nc=val_dates[nc_val],
        global_nc_indices=global_nc_indices,
        min_bucket_rows=min_bucket_rows,
        seed=20261119,
    )
    apply_pit = bool(pit_res["apply_pit_warping"])
    knots_by_bucket = pit_res["knots_by_bucket"]
    print(
        f"[iter4][PIT][Val] apply={apply_pit} lambda_id={pit_res['selected_lambda_id']} ({pit_res['cv_mode']}) | "
        f"before CRPS={pit_res['identity_val_metrics']['crps_min']:.5f} Cov90={pit_res['identity_val_metrics']['cov_le_q90']:.4f} -> "
        f"after CRPS={pit_res['final_val_metrics']['crps_min']:.5f} Cov90={pit_res['final_val_metrics']['cov_le_q90']:.4f} "
        f"({time.time() - t_pit:.2f}s)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. GroupKFold Logistic Cancel Stacker on Val
    # ------------------------------------------------------------------
    t_can = time.time()
    can_res = fit_val_cancel_stacker(
        specs=specs,
        val_cancel_logits=val_cancel_logits,
        y_canceled_val=y_canceled_val,
        val_dates=val_dates,
    )
    cancel_stacker = can_res["stacker"]
    cancel_active_indices = can_res["active_indices"]
    print(
        f"[iter4][cancel][Val] {can_res['cv_mode']} C={can_res['selected_C']} | "
        f"active={can_res['active_components']} | "
        f"OOF Brier={can_res['oof_val_metrics']['brier']:.6f} ECE={can_res['oof_val_metrics']['ece_10bin']:.6f} "
        f"AUC={can_res['oof_val_metrics']['roc_auc']:.4f} | coefs={can_res['coefficients']} ({time.time() - t_can:.2f}s)",
        flush=True,
    )

    # Full Val calibrated PMF (all rows, needed for Val transfer MC)
    val_pmf_all = apply_horizon_conditioned_blend(
        val_delay_arrays,
        [s.delay_is_pmf for s in specs],
        val_h_arr,
        val_is_reg,
        blend_mode,
        weights_by_bucket,
    )
    if apply_pit:
        val_pmf_all = apply_pit_warp_to_pmf(val_pmf_all, val_h_arr, val_is_reg, knots_by_bucket)
    val_pcan_all = can_res["val_p_cancel"]

    # Free Val component arrays before copula sweep & Test split inference
    del val_delay_arrays, val_cancel_logits, blend_res["val_pmf_nc"], pit_res["val_pmf_nc"]
    gc.collect()

    # ------------------------------------------------------------------
    # 5. 16-Factor Copula Scale Sweep on Val Transfer Pairs
    # ------------------------------------------------------------------
    copula_val_report: dict[str, Any] | None = None
    selected_copula_alpha = 1.0
    if factor_files is not None and (cache_dir / "cache_manifest.json").exists():
        t_cop_val = time.time()
        val_L = np.load(factor_files["val"]).astype(np.float32)
        assert val_L.shape[0] == n_val, f"Val factor_L rows {val_L.shape[0]} != {n_val}"
        val_tr_pairs = load_val_transfer_pairs(cache_dir, val_snapshot_path=snapshot_files["val"], min_transfer_min=6.0)
        if len(val_tr_pairs["caught"]) > 0:
            copula_val_report = tune_copula_alpha_on_val(
                val_pmf=val_pmf_all,
                val_p_cancel=val_pcan_all,
                val_L=val_L,
                val_tr_pairs=val_tr_pairs,
                device=device,
                n_draws=mc_draws,
                seed=seed,
            )
            selected_copula_alpha = float(copula_val_report["selected_alpha"])
            print(
                f"[iter4][copula][Val] alpha*={selected_copula_alpha} | indep Brier={copula_val_report['indep_val_metrics']['brier']:.6f} "
                f"| sweep={[(r['alpha'], r['brier'], r['ece_10bin']) for r in copula_val_report['alpha_sweep']]} "
                f"({time.time() - t_cop_val:.2f}s)",
                flush=True,
            )
        if save_preds:
            preds_out_dir = out_dir / "preds"
            preds_out_dir.mkdir(parents=True, exist_ok=True)
            val_L_scaled = normalize_if_gt1(val_L * math.sqrt(selected_copula_alpha))
            np.save(preds_out_dir / "val_factor_L.npy", val_L_scaled.astype(np.float16))
        del val_L, val_tr_pairs
        gc.collect()

    if save_preds:
        preds_out_dir = out_dir / "preds"
        preds_out_dir.mkdir(parents=True, exist_ok=True)
        np.save(preds_out_dir / "val_delay_logits.npy", np.log(np.clip(val_pmf_all, 1e-12, 1.0)).astype(np.float16))
        np.save(preds_out_dir / "val_cancel_logits.npy", np.clip(_logit_np(val_pcan_all), -15.0, 15.0).astype(np.float16))
    del val_pmf_all, val_pcan_all
    gc.collect()

    # ------------------------------------------------------------------
    # 6. Helper to Predict Calibrated Ensemble Arrays for Any Split
    # ------------------------------------------------------------------
    def _predict_split(prefix: str, expected_rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        h_arr, is_reg = _load_split_bucket_features(prefix, feature_files=feature_files)
        assert len(h_arr) == expected_rows, f"{prefix} feature rows {len(h_arr)} != {expected_rows}"
        d_list = []
        c_list = []
        for sp in specs:
            da, cl = _load_component_split_arrays(sp, prefix, expected_rows=expected_rows)
            d_list.append(da)
            c_list.append(cl)
        pmf = apply_horizon_conditioned_blend(
            d_list,
            [sp.delay_is_pmf for sp in specs],
            h_arr,
            is_reg,
            blend_mode,
            weights_by_bucket,
        )
        if apply_pit:
            pmf = apply_pit_warp_to_pmf(pmf, h_arr, is_reg, knots_by_bucket)
        p_can = apply_cancel_stacker(cancel_stacker, c_list, active_indices=cancel_active_indices)
        del d_list, c_list
        gc.collect()

        L_scaled = None
        if factor_files is not None and prefix in factor_files:
            L_raw = np.load(factor_files[prefix]).astype(np.float32)
            assert L_raw.shape[0] == expected_rows
            L_scaled = normalize_if_gt1(L_raw * math.sqrt(selected_copula_alpha))

        if save_preds:
            preds_out_dir = out_dir / "preds"
            preds_out_dir.mkdir(parents=True, exist_ok=True)
            np.save(preds_out_dir / f"{prefix}_delay_logits.npy", np.log(np.clip(pmf, 1e-12, 1.0)).astype(np.float16))
            np.save(preds_out_dir / f"{prefix}_cancel_logits.npy", np.clip(_logit_np(p_can), -15.0, 15.0).astype(np.float16))
            if L_scaled is not None:
                np.save(preds_out_dir / f"{prefix}_factor_L.npy", L_scaled.astype(np.float16))
        return pmf, p_can, L_scaled

    # ------------------------------------------------------------------
    # 7. Save Ensemble Artifacts Under out_dir (data/processed/models/iter4/)
    # ------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "cancel_stacker.pkl").open("wb") as f:
        pickle.dump(
            {
                "component_names": [s.name for s in specs],
                "active_components": can_res["active_components"],
                "active_indices": cancel_active_indices,
                "stacker": cancel_stacker,
                "selected_C": can_res["selected_C"],
            },
            f,
        )

    ensemble_cfg = {
        "component_models": [{"name": s.name, "source": s.source_kind} for s in specs],
        "blend_mode": blend_mode,
        "nll_weight": nll_weight,
        "reg_l2": reg_l2,
        "min_bucket_rows": min_bucket_rows,
        "weights_by_bucket": {
            bucket_8_label(b): {s.name: round(float(w), 6) for s, w in zip(specs, weights_by_bucket[b])}
            for b in range(8)
        },
        "blend_fallback_by_bucket": {bucket_8_label(b): blend_res["fallback_by_bucket"][b] for b in range(8)},
        "pit_calibration": {
            "apply_pit_warping": apply_pit,
            "selected_lambda_id": pit_res["selected_lambda_id"],
            "n_pit_bins": 64,
            "fallback_by_bucket": {bucket_8_label(b): pit_res["fallback_by_bucket"][b] for b in range(8)},
            "knots_by_bucket": {bucket_8_label(b): [round(float(x), 6) for x in knots_by_bucket[b]] for b in range(8)},
        },
        "cancel_stacker": {
            "cv_mode": can_res["cv_mode"],
            "active_components": can_res["active_components"],
            "selected_C": can_res["selected_C"],
            "intercept": can_res["intercept"],
            "coefficients": can_res["coefficients"],
        },
        "copula_tuning": {
            "has_factor_loadings": factor_files is not None,
            "selected_alpha": selected_copula_alpha,
            "val_report": copula_val_report,
        },
    }
    with (out_dir / "ensemble_config.json").open("w", encoding="utf-8") as f:
        json.dump(ensemble_cfg, f, indent=2)

    val_metrics = {
        "n_val_total": int(n_val),
        "n_val_noncanceled": int(nc_val.sum()),
        "single_model_val_metrics": blend_res["single_model_val_metrics"],
        "weighted_pmf_val_metrics": blend_res["weighted_pmf_val_metrics"],
        "logit_pool_val_metrics": blend_res["logit_pool_val_metrics"],
        "selected_blend_mode": blend_mode,
        "post_blend_val_metrics": blend_res["selected_val_metrics"],
        "pit_calibration": {
            k: v for k, v in pit_res.items() if k not in ("knots_by_bucket", "val_pmf_nc", "fallback_by_bucket")
        },
        "cancel_calibration": {k: v for k, v in can_res.items() if k not in ("stacker", "val_p_cancel")},
        "copula_val_tuning": copula_val_report,
    }

    # ------------------------------------------------------------------
    # 8. Predict Held-Out Test Splits & Evaluate Indep + 16-Factor Copula
    # ------------------------------------------------------------------
    if eval_ds is None:
        eval_ds = load_aligned_eval_datasets()

    t_eval = time.time()
    pmf_test, pcan_test, _ = _predict_split("test", len(eval_ds.snapshots_test))
    test_bundle = make_pmf_bundle(pmf_test, pcan_test, centers=BIN_CENTERS)
    del pmf_test, pcan_test

    pmf_ko, pcan_ko, _ = _predict_split("knockon_slice_test", len(eval_ds.knockon_test))
    ko_bundle = make_pmf_bundle(pmf_ko, pcan_ko, centers=BIN_CENTERS)
    del pmf_ko, pcan_ko

    pmf_tr_a, pcan_tr_a, L_tr_a = _predict_split("transfers_test_A", len(eval_ds.transfers_test))
    pmf_tr_b, pcan_tr_b, L_tr_b = _predict_split("transfers_test_B", len(eval_ds.transfers_test))
    tr_A_bundle = make_pmf_bundle(pmf_tr_a, pcan_tr_a, centers=BIN_CENTERS)
    tr_B_bundle = make_pmf_bundle(pmf_tr_b, pcan_tr_b, centers=BIN_CENTERS)

    pmf_sr_arr, pcan_sr_arr, L_sr_arr = _predict_split("sample_routes_test", len(eval_ds.sample_routes_test))
    pmf_sr_dep, pcan_sr_dep, L_sr_dep = _predict_split("sample_routes_test_dep", len(eval_ds.sample_routes_test))
    sr_arr_bundle = make_pmf_bundle(pmf_sr_arr, pcan_sr_arr, centers=BIN_CENTERS)
    sr_dep_bundle = make_pmf_bundle(pmf_sr_dep, pcan_sr_dep, centers=BIN_CENTERS)
    gc.collect()

    extra_meta = {
        "ensemble_components": [s.name for s in specs],
        "blend_mode": blend_mode,
        "apply_pit_warping": apply_pit,
        "pit_lambda_id": pit_res["selected_lambda_id"],
        "cancel_stacker_C": can_res["selected_C"],
        "cancel_stacker_coefs": can_res["coefficients"],
        "copula_alpha": selected_copula_alpha,
        "has_factor_loadings": factor_files is not None,
        "eval_predict_seconds": round(time.time() - t_eval, 2),
    }

    indep_payload = score_and_save_model(
        name="iter4_ensemble_indep",
        test_bundle=test_bundle,
        ko_bundle=ko_bundle,
        tr_A_bundle=tr_A_bundle,
        tr_B_bundle=tr_B_bundle,
        sr_bundle=(sr_arr_bundle, sr_dep_bundle),
        out_path=results_path,
        eval_datasets=eval_ds,
        val_metrics=val_metrics,
        extra_meta=extra_meta,
        baseline_json_path=baseline_json_path,
    )

    copula_summary: dict[str, Any] | None = None
    if L_tr_a is not None and L_tr_b is not None and L_sr_arr is not None and L_sr_dep is not None:
        t_cop = time.time()
        tr_df = eval_ds.transfers_test
        tr_buf = tr_df["sched_buffer_min"].to_numpy(dtype=np.float32)
        tr_mtr = tr_df["min_transfer_min"].to_numpy(dtype=np.float32)
        tr_y = tr_df["caught"].to_numpy(dtype=np.float64)
        tr_hb = tr_df["horizon_bucket"].to_numpy()

        p_catch_cop = compute_copula_transfer_probs_mc(
            pmf_tr_a,
            pcan_tr_a,
            L_tr_a,
            pmf_tr_b,
            pcan_tr_b,
            L_tr_b,
            tr_buf,
            tr_mtr,
            device=device,
            n_draws=mc_draws,
            chunk_size=16384,
            seed=seed,
        )
        rho_tr = np.clip(np.sum(L_tr_a * L_tr_b, axis=-1), -0.95, 0.95)
        all_tr_mask = np.ones(len(tr_df), dtype=bool)
        cop_tr_res = {
            "overall": _transfer_slice_metrics(tr_y, p_catch_cop, all_tr_mask),
            "short_buffer_le16m": _transfer_slice_metrics(tr_y, p_catch_cop, tr_buf <= (tr_mtr + 10.0)),
            "by_horizon": {h: _transfer_slice_metrics(tr_y, p_catch_cop, tr_hb == h) for h in EVAL_HORIZON_BUCKETS},
            "rho_summary": {
                "mean": round(float(np.mean(rho_tr)), 4),
                "std": round(float(np.std(rho_tr)), 4),
                "p10": round(float(np.quantile(rho_tr, 0.10)), 4),
                "p50": round(float(np.quantile(rho_tr, 0.50)), 4),
                "p90": round(float(np.quantile(rho_tr, 0.90)), 4),
                "max": round(float(np.max(rho_tr)), 4),
            },
        }
        sr_cop_out = evaluate_sample_routes_copula(
            eval_ds.sample_routes_test,
            pmf_sr_arr,
            pcan_sr_arr,
            L_sr_arr,
            pmf_sr_dep,
            pcan_sr_dep,
            L_sr_dep,
            device=device,
            n_draws=mc_draws,
            seed=seed,
        )
        indep_tr = indep_payload["results"]["transfers_test"]["overall"]
        cop_tr = cop_tr_res["overall"]
        indep_sr = indep_payload["results"]["sample_routes_test"]
        cop_sr = sr_cop_out["metrics"]

        copula_summary = {
            "model_name": "iter4_ensemble_copula",
            "selected_copula_alpha": selected_copula_alpha,
            "mc_draws": mc_draws,
            "eval_seconds": round(time.time() - t_cop, 2),
            "transfers_test": cop_tr_res,
            "sample_routes_test": cop_sr,
            "delta_vs_indep": {
                "tr_brier": round(cop_tr["brier"] - indep_tr["brier"], 6),
                "tr_roc_auc": round(cop_tr["roc_auc"] - indep_tr["roc_auc"], 5),
                "tr_ece_10bin": round(cop_tr["ece_10bin"] - indep_tr["ece_10bin"], 6),
                "tr_logloss": round(cop_tr["logloss"] - indep_tr["logloss"], 6),
                "short_buffer_le16m_brier": round(
                    cop_tr_res["short_buffer_le16m"]["brier"]
                    - indep_payload["results"]["transfers_test"]["short_buffer_le16m"]["brier"],
                    6,
                ),
                "short_buffer_le16m_ece_10bin": round(
                    cop_tr_res["short_buffer_le16m"]["ece_10bin"]
                    - indep_payload["results"]["transfers_test"]["short_buffer_le16m"]["ece_10bin"],
                    6,
                ),
                "sr_missed_conn_brier_multileg": round(
                    cop_sr["missed_conn_brier_multileg"] - indep_sr["missed_conn_brier_multileg"], 6
                ),
                "sr_missed_conn_brier_joint_multileg": round(
                    cop_sr["joint_itinerary_mc"]["missed_conn_brier_multileg"] - indep_sr["missed_conn_brier_multileg"],
                    6,
                ),
            },
        }
        print(
            f"\n=== ITER 4: INDEP vs 16-FACTOR COPULA (alpha={selected_copula_alpha}) ===",
            flush=True,
        )
        print(
            f"transfers_test | indep Brier={indep_tr['brier']:.5f} ECE={indep_tr['ece_10bin']:.5f} AUC={indep_tr['roc_auc']:.4f} | "
            f"copula Brier={cop_tr['brier']:.5f} ECE={cop_tr['ece_10bin']:.5f} AUC={cop_tr['roc_auc']:.4f}",
            flush=True,
        )
        sb_i = indep_payload["results"]["transfers_test"]["short_buffer_le16m"]
        sb_c = cop_tr_res["short_buffer_le16m"]
        print(
            f"short_buffer_le16m | indep Brier={sb_i['brier']:.5f} ECE={sb_i['ece_10bin']:.5f} | "
            f"copula Brier={sb_c['brier']:.5f} ECE={sb_c['ece_10bin']:.5f}",
            flush=True,
        )

    indep_payload["ensemble_config"] = ensemble_cfg
    indep_payload["copula_evaluation"] = copula_summary
    indep_payload["meta"]["total_seconds"] = round(time.time() - t_all, 2)
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(indep_payload, f, indent=2, ensure_ascii=False)

    with (out_dir / "model_meta.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                **extra_meta,
                "ensemble_config": ensemble_cfg,
                "val_metrics": val_metrics,
                "indep_headline": indep_payload["headline"],
                "copula_evaluation": copula_summary,
                "total_seconds": round(time.time() - t_all, 2),
            },
            f,
            indent=2,
        )

    print(f"[iter4] Complete in {round(time.time() - t_all, 2)}s -> {results_path}", flush=True)
    return indep_payload


# ---------------------------------------------------------------------------
# Comprehensive Synthetic End-to-End Smoke Test (/tmp/iter4_smoke)
# ---------------------------------------------------------------------------


def run_smoke_test(smoke_root: Path = Path("/tmp/iter4_smoke")) -> dict[str, Any]:
    """Generate synthetic multi-model Val + Test arrays in /tmp/iter4_smoke and test end-to-end."""
    import torch

    t0 = time.time()
    shutil.rmtree(smoke_root, ignore_errors=True)
    smoke_root.mkdir(parents=True, exist_ok=True)
    print(f"[iter4][smoke] Running synthetic end-to-end smoke test in {smoke_root}...", flush=True)

    rng = np.random.default_rng(12345)

    # ------------------------------------------------------------------
    # Unit Test 1: Analytic Gradients for Weighted-PMF & Logit-Pool
    # ------------------------------------------------------------------
    n_u, m_u = 120, 4
    lgt_u = [rng.normal(0.0, 0.8, size=(n_u, NUM_BINS)) for _ in range(m_u)]
    p_u = [_softmax_np(x) for x in lgt_u]
    lp_u = [_log_softmax_np(x) for x in lgt_u]
    y_u = np.maximum(0.0, rng.normal(4.0, 6.0, size=n_u))
    yb_u = delay_to_bin(y_u)
    w_pmf = _optimize_weighted_pmf_bucket(p_u, y_u, yb_u, best_single_idx=0, nll_weight=0.10, reg_l2=1e-3)
    w_lgt = _optimize_logit_pool_bucket(lp_u, y_u, yb_u, best_single_idx=0, nll_weight=0.10, reg_l2=1e-3)
    assert np.all(w_pmf >= -1e-9) and np.isclose(w_pmf.sum(), 1.0, atol=1e-7)
    assert np.all(w_lgt >= -1e-9) and np.isclose(w_lgt.sum(), 1.0, atol=1e-7)

    def _wp_loss_exact(w_vec: np.ndarray) -> float:
        pmf_m = sum(w_vec[j] * p_u[j] for j in range(m_u))
        c_m = compute_pmf_crps(pmf_m, y_u)
        ll_m = compute_pmf_logloss(pmf_m, yb_u)
        return c_m + 0.10 * ll_m + 1e-3 * float(np.sum((w_vec - np.array([1.0, 0.0, 0.0, 0.0])) ** 2))

    opt_loss_pmf = _wp_loss_exact(w_pmf)
    for j in range(m_u):
        ej = np.zeros(m_u)
        ej[j] = 1.0
        assert opt_loss_pmf <= _wp_loss_exact(ej) + 1e-7, f"w_pmf did not beat single model {j}"
    assert opt_loss_pmf <= _wp_loss_exact(np.full(m_u, 1.0 / m_u)) + 1e-7, "w_pmf did not beat uniform"

    # Finite-difference check on Logit-Pool objective
    c_mat = BIN_CENTERS
    d_mat = np.abs(c_mat[:, None] - c_mat[None, :])
    abs_cy = np.abs(c_mat[None, :] - y_u[:, None])
    lp_stack = np.stack(lp_u, axis=0)
    y_oh = np.zeros((n_u, NUM_BINS))
    y_oh[np.arange(n_u), yb_u] = 1.0
    e_b = np.array([1.0, 0.0, 0.0, 0.0])

    def _lp_loss(z: np.ndarray) -> tuple[float, np.ndarray]:
        zm = z - np.max(z)
        ex = np.exp(zm)
        w = ex / np.sum(ex)
        logits = np.tensordot(w, lp_stack, axes=(0, 0))
        p = _softmax_np(logits)
        dp = p @ d_mat
        crps = float(np.mean(np.sum(p * abs_cy, axis=1) - 0.5 * np.sum(dp * p, axis=1)))
        nll = float(-np.mean(np.log(np.clip(p[np.arange(n_u), yb_u], 1e-12, 1.0))))
        reg = float(1e-3 * np.sum((w - e_b) ** 2))
        g_p = abs_cy - dp
        g_l = p * (g_p - np.sum(p * g_p, axis=1, keepdims=True)) / n_u + 0.10 * (p - y_oh) / n_u
        gw = np.einsum("mnk,nk->m", lp_stack, g_l) + 2e-3 * (w - e_b)
        gz = w * (gw - np.dot(w, gw))
        return crps + 0.10 * nll + reg, gz

    z_chk = rng.normal(0.0, 0.5, size=m_u)
    _, grad_an = _lp_loss(z_chk)
    grad_fd = np.zeros(m_u)
    eps_fd = 1e-6
    for j in range(m_u):
        zp, zm = z_chk.copy(), z_chk.copy()
        zp[j] += eps_fd
        zm[j] -= eps_fd
        grad_fd[j] = (_lp_loss(zp)[0] - _lp_loss(zm)[0]) / (2.0 * eps_fd)
    assert np.allclose(grad_an, grad_fd, atol=1e-6), f"Gradient mismatch: {grad_an} vs {grad_fd}"

    # ------------------------------------------------------------------
    # Unit Test 2: Monotone PIT Map & Deterministic Hash Reproducibility
    # ------------------------------------------------------------------
    u_a = compute_randomized_pit(p_u[0], y_u, np.arange(n_u), seed=20261119)
    u_b = compute_randomized_pit(p_u[0][10:50], y_u[10:50], np.arange(10, 50), seed=20261119)
    assert np.allclose(u_a[10:50], u_b, atol=1e-12), "PIT tie-breaking must be chunk-invariant"
    knots_emp = fit_smoothed_pit_map_64(u_a)
    assert knots_emp[0] == 0.0 and np.isclose(knots_emp[-1], 1.0) and np.all(np.diff(knots_emp) > 0)
    knots_id = shrink_pit_knots(knots_emp, 1.0)
    p_id_warped = apply_pit_warp_to_pmf(
        p_u[0], np.full(n_u, 30.0), np.zeros(n_u, dtype=np.int8), {b: knots_id for b in range(8)}
    )
    assert np.allclose(p_u[0], p_id_warped, atol=1e-12), "lambda=1.0 PIT must be exact identity"

    # ------------------------------------------------------------------
    # Build Synthetic Multi-Model Val + Test + GNN Cache in /tmp/iter4_smoke
    # ------------------------------------------------------------------
    models_dir = smoke_root / "models"
    out_dir = smoke_root / "models" / "iter4"
    bench_dir = smoke_root / "benchmarks"
    snap_dir = smoke_root / "snapshots"
    feat_dir = smoke_root / "features"
    cache_dir = smoke_root / "gnn_cache"
    for d in (models_dir, bench_dir, snap_dir, feat_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Create mock phase2_baselines.json so score_and_save_model works cleanly
    baseline_json = bench_dir / "phase2_baselines.json"
    with baseline_json.open("w", encoding="utf-8") as f:
        json.dump({"models": {}, "sample_route_case_studies": []}, f)

    def _make_true_and_preds(n: int, dates_list: list[str], h_override: np.ndarray | None = None, reg_override: np.ndarray | None = None):
        h_arr = h_override if h_override is not None else rng.choice([10.0, 35.0, 85.0, 150.0], size=n, p=[0.30, 0.35, 0.25, 0.10]).astype(np.float32)
        # Make bucket 7 ([120, inf), regional=1) deliberately tiny on Val to test fallback!
        if reg_override is not None:
            is_reg = reg_override
        else:
            is_reg = (rng.random(n) < 0.55).astype(np.int8)
            if n >= 2000:
                is_reg[(h_arr >= 120.0) & (is_reg == 1)] = 0
                idx_big = np.where(h_arr >= 120.0)[0][:30]
                is_reg[idx_big] = 1

        # Latent shared factor z_f and true delay
        z_lat = rng.normal(0.0, 1.0, size=n)
        true_mean = 2.0 + 0.04 * h_arr + 1.5 * is_reg + 4.5 * np.maximum(0.0, z_lat)
        y_delay = np.maximum(0.0, true_mean + rng.normal(0.0, 3.5, size=n)).astype(np.float32)
        can_logit_true = -3.4 + 0.008 * h_arr + 0.7 * z_lat
        y_can = (rng.random(n) < _sigmoid_np(can_logit_true)).astype(np.int8)
        y_delay[y_can == 1] = np.nan
        dates = rng.choice(dates_list, size=n)
        hb_str = np.where(h_arr < 20.0, "15m", np.where(h_arr < 60.0, "45m", np.where(h_arr < 120.0, "90m", "180m")))
        tcat = np.where(is_reg == 1, "RE", "ICE")
        return {
            "h_arr": h_arr,
            "is_reg": is_reg,
            "z_lat": z_lat,
            "true_mean": true_mean,
            "y_delay": y_delay,
            "y_can": y_can,
            "can_logit_true": can_logit_true,
            "dates": dates,
            "hb_str": hb_str,
            "tcat": tcat,
        }

    def _gauss_pmf_logits(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        c = BIN_CENTERS[None, :]
        # Slightly sharpened/broadened Gaussian discretized onto BIN_CENTERS
        lp = -0.5 * ((c - mu[:, None]) / np.maximum(1.0, sigma[:, None])) ** 2
        lp -= np.max(lp, axis=1, keepdims=True)
        return _log_softmax_np(lp).astype(np.float16)

    def _synth_model_outputs(sim: dict[str, Any]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        tm = sim["true_mean"]
        h = sim["h_arr"]
        z = sim["z_lat"]
        clt = sim["can_logit_true"]
        n = len(tm)
        # Deliberately create horizon-specialized + slightly overconfident models so blend & PIT activate
        mu_i1 = np.where(h < 20.0, tm + rng.normal(0.0, 1.5, n), tm + 2.5 + rng.normal(0.0, 2.5, n))
        mu_i2_lgb = tm + 0.5 + rng.normal(0.0, 1.8, n)
        mu_i2_xgb = tm - 0.5 + rng.normal(0.0, 1.9, n)
        mu_i2_mlp = tm + rng.normal(0.0, 1.4, n)
        mu_i3_pure = np.where(h >= 60.0, tm - 0.1 + rng.normal(0.0, 1.1, n), tm + 1.8 + rng.normal(0.0, 2.2, n))
        mu_i3_hg = np.where(h < 60.0, mu_i2_mlp, mu_i3_pure)

        sig_tight = np.full(n, 2.2)  # Underdispersed -> PIT should widen / fix P90!
        sig_mid = np.full(n, 3.0)

        return {
            "iter1": (_gauss_pmf_logits(mu_i1, sig_mid), np.clip(clt + rng.normal(0.0, 0.5, n), -15, 15).astype(np.float16)),
            "iter2_lgb": (_gauss_pmf_logits(mu_i2_lgb, sig_tight), np.clip(clt + rng.normal(0.1, 0.35, n), -15, 15).astype(np.float16)),
            "iter2_xgb": (_gauss_pmf_logits(mu_i2_xgb, sig_tight), np.clip(clt + rng.normal(-0.1, 0.35, n), -15, 15).astype(np.float16)),
            "iter2_mlp": (_gauss_pmf_logits(mu_i2_mlp, sig_tight), np.clip(clt + rng.normal(0.0, 0.3, n), -15, 15).astype(np.float16)),
            "iter3_pure_gnn": (_gauss_pmf_logits(mu_i3_pure, sig_tight), np.clip(clt + rng.normal(0.0, 0.25, n) + 0.15 * z, -15, 15).astype(np.float16)),
            "iter3_horizon_gated": (_gauss_pmf_logits(mu_i3_hg, sig_tight), np.clip(clt + rng.normal(0.0, 0.22, n), -15, 15).astype(np.float16)),
        }

    # 1. Val (6,000 rows, 5 dates)
    n_val = 6000
    val_sim = _make_true_and_preds(n_val, ["2026-11-19", "2026-11-20", "2026-11-21", "2026-11-22", "2026-11-23"])
    base_ts = np.datetime64("2026-11-20T12:00:00")
    t_arr_val = base_ts + rng.integers(5, 180, size=n_val).astype("timedelta64[m]")
    t_dep_val = t_arr_val + np.int64(2) * np.timedelta64(1, "m")
    pq.write_table(
        pa_table_from_dict({
            "service_date": val_sim["dates"],
            "t_sched_arr_utc": t_arr_val,
            "t_sched_dep_utc": t_dep_val,
            "y_delay_min": val_sim["y_delay"],
            "y_canceled": val_sim["y_can"],
        }),
        snap_dir / "snapshots_val.parquet",
    )
    pq.write_table(
        pa_table_from_dict({"h_arr_min": val_sim["h_arr"], "is_regional": val_sim["is_reg"]}),
        feat_dir / "features_val.parquet",
    )

    # Synthetic Val transfer pairs + gnn_cache/val chunk (3,000 pairs with genuine shared factor!)
    n_vtr = 3000
    u_v = np.arange(0, n_vtr, dtype=np.int64)
    v_v = np.arange(n_vtr, 2 * n_vtr, dtype=np.int64)
    # Induce realistic positive correlation in Val delays between u_v and v_v (shared hub disruption)
    val_sim["z_lat"][v_v] = 0.8 * val_sim["z_lat"][u_v] + 0.6 * rng.normal(0.0, 1.0, size=n_vtr)
    val_sim["true_mean"] = 2.0 + 0.04 * val_sim["h_arr"] + 1.5 * val_sim["is_reg"] + 4.5 * np.maximum(0.0, val_sim["z_lat"])
    val_sim["y_delay"] = np.maximum(0.0, val_sim["true_mean"] + rng.normal(0.0, 3.5, size=n_val)).astype(np.float32)
    val_sim["y_delay"][val_sim["y_can"] == 1] = np.nan

    L_val = np.zeros((n_val, 16), dtype=np.float32)
    L_val[:, 0] = 0.78
    L_val[:, 1] = 0.35 * np.where(val_sim["is_reg"] == 1, 1.0, -1.0)
    # Override t_dep/t_arr on v_v vs u_v to create realistic transfer buffers (6..22m)
    buf_v = rng.uniform(6.0, 22.0, size=n_vtr).astype(np.float64)
    for k in range(n_vtr):
        t_dep_val[v_v[k]] = t_arr_val[u_v[k]] + np.timedelta64(int(round(buf_v[k] * 60)), "s")
    # Re-write snapshots_val.parquet with updated t_sched_dep_utc
    pq.write_table(
        pa_table_from_dict({
            "service_date": val_sim["dates"],
            "t_sched_arr_utc": t_arr_val,
            "t_sched_dep_utc": t_dep_val,
            "y_delay_min": val_sim["y_delay"],
            "y_canceled": val_sim["y_can"],
        }),
        snap_dir / "snapshots_val.parquet",
    )
    # Build minimal valid gnn_cache/val/chunk_000.pt
    local_nodes = np.arange(n_val, dtype=np.int64)
    torch.save(
        {
            "n_snaps": 1,
            "node_ptr": torch.tensor([0, n_val], dtype=torch.long),
            "row_idx": torch.from_numpy(local_nodes),
            "pair_ptr": torch.tensor([0, n_vtr], dtype=torch.long),
            "pair_index": torch.tensor(np.vstack([u_v, v_v]), dtype=torch.long),
            "pair_type": torch.zeros(n_vtr, dtype=torch.int8),
        },
        cache_dir / "chunk_val_000.pt",
    )
    with (cache_dir / "cache_manifest.json").open("w", encoding="utf-8") as f:
        json.dump({"splits": {"val": {"chunks": [{"file": "chunk_val_000.pt"}]}}}, f)

    # 2. Test, Knockon, Transfers, Sample Routes
    n_test, n_ko, n_tr, n_itins = 4000, 1500, 3000, 30
    test_sim = _make_true_and_preds(n_test, ["2026-11-24", "2026-11-25", "2026-11-26"])
    ko_sim = _make_true_and_preds(n_ko, ["2026-11-24", "2026-11-25"])
    tr_a_sim = _make_true_and_preds(n_tr, ["2026-11-24", "2026-11-25"])
    tr_b_sim = _make_true_and_preds(n_tr, ["2026-11-24", "2026-11-25"])
    # Make transfers correlated through shared factor
    tr_buf = rng.uniform(6.0, 26.0, size=n_tr).astype(np.float32)
    tr_mtr = np.full(n_tr, 6.0, dtype=np.float32)
    tr_caught = (
        (tr_a_sim["y_can"] == 0)
        & (tr_b_sim["y_can"] == 0)
        & ((tr_buf + np.nan_to_num(tr_b_sim["y_delay"], nan=0.0) - np.nan_to_num(tr_a_sim["y_delay"], nan=0.0)) >= tr_mtr)
    ).astype(np.int8)

    # Sample routes: 30 itineraries x 2 legs = 60 rows
    n_sr = n_itins * 2
    sr_arr_sim = _make_true_and_preds(n_sr, ["2026-11-25"])
    sr_dep_sim = _make_true_and_preds(n_sr, ["2026-11-25"], h_override=sr_arr_sim["h_arr"], reg_override=sr_arr_sim["is_reg"])
    itin_ids = np.repeat([f"syn_itin_{i:03d}" for i in range(n_itins)], 2)
    leg_idx = np.tile([1, 2], n_itins)
    tr_sbuf = np.tile([12.0, np.nan], n_itins)
    sched_dur = np.repeat(rng.uniform(45.0, 120.0, size=n_itins), 2)
    act_dur = sched_dur + np.repeat(np.nan_to_num(sr_arr_sim["y_delay"][1::2], nan=0.0), 2)
    miss_c = np.repeat((rng.random(n_itins) < 0.25).astype(np.int8), 2)
    any_c = np.repeat(((sr_arr_sim["y_can"][::2] == 1) | (sr_arr_sim["y_can"][1::2] == 1)).astype(np.int8), 2)
    act_dur[any_c == 1] = np.nan

    pq.write_table(
        pa_table_from_dict({"h_arr_min": test_sim["h_arr"], "is_regional": test_sim["is_reg"]}),
        feat_dir / "features_test.parquet",
    )
    pq.write_table(
        pa_table_from_dict({"h_arr_min": ko_sim["h_arr"], "is_regional": ko_sim["is_reg"]}),
        feat_dir / "features_knockon_slice_test.parquet",
    )
    pq.write_table(
        pa_table_from_dict({
            "h_arr_min_A": tr_a_sim["h_arr"], "is_regional_A": tr_a_sim["is_reg"],
            "h_arr_min_B": tr_b_sim["h_arr"], "is_regional_B": tr_b_sim["is_reg"],
        }),
        feat_dir / "features_transfers_test.parquet",
    )
    pq.write_table(
        pa_table_from_dict({
            "h_arr_min_arr": sr_arr_sim["h_arr"], "is_regional_arr": sr_arr_sim["is_reg"],
            "h_arr_min_dep": sr_dep_sim["h_arr"], "is_regional_dep": sr_dep_sim["is_reg"],
        }),
        feat_dir / "features_sample_routes_test.parquet",
    )

    df_test = pd.DataFrame({
        "y_canceled": test_sim["y_can"], "y_delay_min": test_sim["y_delay"],
        "horizon_bucket": test_sim["hb_str"], "train_cat": test_sim["tcat"],
    })
    df_ko = pd.DataFrame({
        "y_canceled": ko_sim["y_can"], "y_delay_min": ko_sim["y_delay"],
        "horizon_bucket": ko_sim["hb_str"], "train_cat": ko_sim["tcat"],
        "n_conflict_fv_late": rng.integers(1, 4, size=n_ko),
        "max_conflict_fv_delay": rng.uniform(8.0, 30.0, size=n_ko),
    })
    df_tr = pd.DataFrame({
        "caught": tr_caught, "horizon_bucket": tr_a_sim["hb_str"],
        "sched_buffer_min": tr_buf, "min_transfer_min": tr_mtr,
    })
    df_sr = pd.DataFrame({
        "itinerary_id": itin_ids,
        "corridor_name": np.repeat(["Syn A -> B"] * n_itins, 2),
        "n_legs": np.full(n_sr, 2, dtype=np.int32),
        "leg_idx": leg_idx,
        "transfer_sched_buf_min": tr_sbuf,
        "itinerary_sched_dur_min": sched_dur,
        "itinerary_actual_dur_min": act_dur,
        "itinerary_missed_connection": miss_c,
        "itinerary_any_canceled": any_c,
    })
    eval_ds = EvalDatasets(snapshots_test=df_test, knockon_test=df_ko, transfers_test=df_tr, sample_routes_test=df_sr)

    # Export synthetic component model predictions across all 7 prefixes
    split_sims = {
        "val": val_sim,
        "test": test_sim,
        "knockon_slice_test": ko_sim,
        "transfers_test_A": tr_a_sim,
        "transfers_test_B": tr_b_sim,
        "sample_routes_test": sr_arr_sim,
        "sample_routes_test_dep": sr_dep_sim,
    }
    for pref, sim in split_sims.items():
        outs = _synth_model_outputs(sim)
        for m_name, (d_lgt, c_lgt) in outs.items():
            if m_name == "iter1":
                mdir = models_dir / "iter1" / "preds"
            elif m_name.startswith("iter2_"):
                mdir = models_dir / "iter2" / "preds" / m_name
            else:
                mdir = models_dir / "iter3" / "preds" / m_name
            mdir.mkdir(parents=True, exist_ok=True)
            np.save(mdir / f"{pref}_delay_logits.npy", d_lgt)
            np.save(mdir / f"{pref}_cancel_logits.npy", c_lgt)

        # Save 16-factor loadings under iter3/preds/
        L_s = np.zeros((len(sim["z_lat"]), 16), dtype=np.float32)
        L_s[:, 0] = 0.72 * np.tanh(sim["z_lat"])
        L_s[:, 1] = 0.35 * np.where(sim["is_reg"] == 1, 1.0, -1.0)
        L_s[:, 2:] = rng.normal(0.0, 0.08, size=(len(sim["z_lat"]), 14))
        L_s = normalize_if_gt1(L_s * 0.95)
        np.save((models_dir / "iter3" / "preds" / f"{pref}_factor_L.npy"), L_s.astype(np.float16))
    # Overwrite val factor_L with exact val_L
    np.save(models_dir / "iter3" / "preds" / "val_factor_L.npy", L_val.astype(np.float16))

    # Also test stack_logits discovery for iter2_blend
    (models_dir / "iter2" / "stack_logits").mkdir(parents=True, exist_ok=True)
    with (models_dir / "iter2" / "model_meta.json").open("w", encoding="utf-8") as f:
        json.dump({"mlp_used": False}, f)
    for pref in SPLIT_PREFIXES:
        src_d = models_dir / "iter2" / "preds" / "iter2_lgb" / f"{pref}_delay_logits.npy"
        src_c = models_dir / "iter2" / "preds" / "iter2_lgb" / f"{pref}_cancel_logits.npy"
        shutil.copy2(src_d, models_dir / "iter2" / "stack_logits" / f"{pref}_delay_logits.npy")
        shutil.copy2(src_c, models_dir / "iter2" / "stack_logits" / f"{pref}_cancel_logits.npy")

    sm_feat_files = {
        "val": feat_dir / "features_val.parquet",
        "test": feat_dir / "features_test.parquet",
        "knockon_slice_test": feat_dir / "features_knockon_slice_test.parquet",
        "transfers_test": feat_dir / "features_transfers_test.parquet",
        "sample_routes_test": feat_dir / "features_sample_routes_test.parquet",
    }
    sm_snap_files = {"val": snap_dir / "snapshots_val.parquet"}
    results_path = bench_dir / "iter4_results.json"

    res1 = run_iter4_pipeline(
        models_dir=models_dir,
        out_dir=out_dir,
        results_path=results_path,
        cache_dir=cache_dir,
        feature_files=sm_feat_files,
        snapshot_files=sm_snap_files,
        eval_ds=eval_ds,
        baseline_json_path=baseline_json,
        mc_draws=2000,
        min_bucket_rows=200,
        nll_weight=0.10,
        reg_l2=1e-3,
        seed=42,
        extract_missing_gbdt=False,
        save_preds=True,
    )

    # ------------------------------------------------------------------
    # Unit Test 3: Zero-Leakage Check (Mutate Test Arrays -> Val Params Must Be Bitwise Identical!)
    # ------------------------------------------------------------------
    with (out_dir / "ensemble_config.json").open("r", encoding="utf-8") as f:
        cfg_before = json.load(f)

    # Corrupt test predictions heavily
    np.save(
        models_dir / "iter3" / "preds" / "iter3_horizon_gated" / "test_delay_logits.npy",
        np.full((n_test, NUM_BINS), -5.0, dtype=np.float16),
    )
    out_dir2 = smoke_root / "models" / "iter4_leakcheck"
    res2_path = bench_dir / "iter4_results_leakcheck.json"
    _ = run_iter4_pipeline(
        models_dir=models_dir,
        out_dir=out_dir2,
        results_path=res2_path,
        cache_dir=cache_dir,
        feature_files=sm_feat_files,
        snapshot_files=sm_snap_files,
        eval_ds=eval_ds,
        baseline_json_path=baseline_json,
        mc_draws=2000,
        min_bucket_rows=200,
        nll_weight=0.10,
        reg_l2=1e-3,
        seed=42,
        extract_missing_gbdt=False,
        save_preds=False,
    )
    with (out_dir2 / "ensemble_config.json").open("r", encoding="utf-8") as f:
        cfg_after = json.load(f)
    assert cfg_before == cfg_after, "LEAKAGE DETECTED: mutating Test arrays changed Val-tuned ensemble_config!"

    # Verify all expected outputs & fallback on bucket 7
    assert (out_dir / "ensemble_config.json").exists()
    assert (out_dir / "cancel_stacker.pkl").exists()
    assert (out_dir / "model_meta.json").exists()
    assert (out_dir / "preds" / "val_factor_L.npy").exists()
    assert (out_dir / "preds" / "test_factor_L.npy").exists()
    assert results_path.exists()
    assert res1["copula_evaluation"] is not None
    assert "short_buffer_le16m" in res1["copula_evaluation"]["transfers_test"]
    assert "joint_itinerary_mc" in res1["copula_evaluation"]["sample_routes_test"]
    assert cfg_before["blend_fallback_by_bucket"]["[120,inf)|regional"] != "exact", (
        f"Expected fallback on tiny bucket 7, got {cfg_before['blend_fallback_by_bucket']['[120,inf)|regional']}"
    )

    # ------------------------------------------------------------------
    # Unit Test 4: Isolated GBDT Extraction Worker (XGB best_iteration truncation + drop_wx + iter2_blend)
    # ------------------------------------------------------------------
    gbdt_code = """
import json, shutil
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
import lightgbm as lgb, xgboost as xgb
from pipeline.models.common import load_feature_manifest, NUM_BINS
from pipeline.models.train_iter2 import ENGINEERED_COLS
from pipeline.models.train_iter4_ensemble import SPLIT_PREFIXES, run_extract_gbdt_worker

root = Path('/tmp/iter4_smoke/gbdt_worker_test')
shutil.rmtree(root, ignore_errors=True)
mdir = root / 'models' / 'iter2'
sdir = mdir / 'stack_logits'
fdir = root / 'features'
cdir = root / 'cache'
sdir.mkdir(parents=True, exist_ok=True)
fdir.mkdir(parents=True, exist_ok=True)

manifest = load_feature_manifest()
base_cols = list(manifest['all_cols'])
rng = np.random.default_rng(7)

def write_split(fname, n_rows, suffix=''):
    d = {}
    for c in base_cols:
        if c in ('cat_idx', 'owner_idx', 'tod_bucket'):
            d[f'{c}{suffix}'] = rng.integers(0, 3, size=n_rows, dtype=np.int32)
        elif c == 'h_arr_min':
            d[f'{c}{suffix}'] = rng.uniform(5.0, 200.0, size=n_rows).astype(np.float32)
        else:
            d[f'{c}{suffix}'] = rng.normal(size=n_rows).astype(np.float32)
    if suffix == '':
        d['log1p_h_arr_min'] = np.log1p(d['h_arr_min']).astype(np.float32)
        d['sqrt_h_arr_min'] = np.sqrt(d['h_arr_min']).astype(np.float32)
    else:
        d[f'log1p_h_arr_min{suffix}'] = np.log1p(d[f'h_arr_min{suffix}']).astype(np.float32)
        d[f'sqrt_h_arr_min{suffix}'] = np.sqrt(d[f'h_arr_min{suffix}']).astype(np.float32)
    pq.write_table(pa.table(d), fdir / fname)
    return np.column_stack([d[f'{c}{suffix}'] for c in base_cols]).astype(np.float32)

X_val_base = write_split('features_val.parquet', 80)
write_split('features_test.parquet', 40)
write_split('features_knockon_slice_test.parquet', 40)
t_a = pq.read_table(fdir / 'features_test.parquet')
pq.write_table(pa.table({**{f'{c}_A': t_a[c] for c in base_cols}, **{f'{c}_B': t_a[c] for c in base_cols}}), fdir / 'features_transfers_test.parquet')
pq.write_table(pa.table({**{f'{c}_arr': t_a[c] for c in base_cols}, **{f'{c}_dep': t_a[c] for c in base_cols}}), fdir / 'features_sample_routes_test.parquet')

for pref in SPLIT_PREFIXES:
    nr = 80 if pref == 'val' else 40
    np.save(sdir / f'{pref}_cancel_logits.npy', np.full(nr, -3.2, dtype=np.float16))

idx = {c: i for i, c in enumerate(base_cols)}
xe = np.column_stack([
    X_val_base[:, idx['umlauf_d_obs']] / np.maximum(np.float32(5.0), np.nan_to_num(X_val_base[:, idx['umlauf_dwell_min']], nan=5.0)),
    X_val_base[:, idx['umlauf_d_obs']] - np.maximum(np.float32(0.0), np.nan_to_num(X_val_base[:, idx['umlauf_dwell_min']], nan=5.0) - np.float32(5.0)),
    X_val_base[:, idx['overtake_vulnerability']] * (np.float32(1.0) + np.maximum(np.float32(0.0), X_val_base[:, idx['d_ris']])),
    X_val_base[:, idx['wx_switch_freeze_risk']] * X_val_base[:, idx['umlauf_short_turn_risk']],
    np.maximum(X_val_base[:, idx['d_ris']], X_val_base[:, idx['umlauf_inherited_lb']]),
    X_val_base[:, idx['max_conflict_fv_delay']] - np.maximum(np.float32(0.0), X_val_base[:, idx['rem_reserve_est']]),
]).astype(np.float32)
keep = np.array([c != 'wx_temp_c' for c in base_cols + ENGINEERED_COLS], dtype=bool)
X_eng = np.ascontiguousarray(np.hstack([X_val_base, xe])[:, keep])
active_cols = [c for c in base_cols + ENGINEERED_COLS if c != 'wx_temp_c']

y = rng.integers(0, NUM_BINS, size=80)
dtr_l = lgb.Dataset(X_eng[:50], label=y[:50])
gbm = lgb.train({'objective': 'multiclass', 'num_class': NUM_BINS, 'num_leaves': 7, 'verbose': -1}, dtr_l, num_boost_round=4)
gbm.save_model(str(mdir / 'delay_lgbm.txt'))

dtr_x = xgb.QuantileDMatrix(X_eng[:50], label=y[:50], missing=np.nan)
dva_x = xgb.QuantileDMatrix(X_eng[50:], label=y[50:], ref=dtr_x, missing=np.nan)
bst = xgb.train({'objective': 'multi:softprob', 'num_class': NUM_BINS, 'tree_method': 'hist', 'eval_metric': 'mlogloss'}, dtr_x, num_boost_round=12, evals=[(dva_x, 'val')], early_stopping_rounds=1, verbose_eval=False)
bst.save_model(str(mdir / 'delay_xgb.ubj'))

with (mdir / 'model_meta.json').open('w') as f:
    json.dump({
        'feature_cols': active_cols,
        'lgb_best_iteration': 4,
        'xgb_best_iteration': int(bst.best_iteration) + 1,
        'mlp_used': True,
        'blend_config': {'t_a': 1.0, 't_b': 1.0, 'best_alpha': 0.5, 'best_mode': 'prob_mix'},
    }, f)

ff = {
    'val': fdir / 'features_val.parquet',
    'test': fdir / 'features_test.parquet',
    'knockon_slice_test': fdir / 'features_knockon_slice_test.parquet',
    'transfers_test': fdir / 'features_transfers_test.parquet',
    'sample_routes_test': fdir / 'features_sample_routes_test.parquet',
}
run_extract_gbdt_worker(root / 'models', cdir, extract_iter2_gbdt=True, feature_files=ff)

ref_x = bst.inplace_predict(X_eng, predict_type='margin', iteration_range=(0, int(bst.best_iteration) + 1))
ref_x_lp = np.log(np.exp(ref_x - ref_x.max(1, keepdims=True)) / np.exp(ref_x - ref_x.max(1, keepdims=True)).sum(1, keepdims=True)).astype(np.float16)
got_x_lp = np.load(cdir / 'iter2_xgb' / 'val_delay_logits.npy')
assert np.allclose(got_x_lp.astype(np.float32), ref_x_lp.astype(np.float32), atol=2e-3), f'XGB truncation mismatch: {np.max(np.abs(got_x_lp - ref_x_lp))}'
assert (cdir / 'iter2_blend' / 'val_delay_logits.npy').exists()
print('GBDT worker unit test passed (xgb_best_iter=', int(bst.best_iteration) + 1, 'of', bst.num_boosted_rounds(), ')')
"""
    subprocess.run([sys.executable, "-c", gbdt_code], check=True)

    summary = {
        "smoke_root": str(smoke_root),
        "components_discovered": [c["name"] for c in cfg_before["component_models"]],
        "blend_mode": cfg_before["blend_mode"],
        "pit_applied": cfg_before["pit_calibration"]["apply_pit_warping"],
        "pit_lambda_id": cfg_before["pit_calibration"]["selected_lambda_id"],
        "copula_alpha": cfg_before["copula_tuning"]["selected_alpha"],
        "test_crps_min": res1["headline"]["crps_min"],
        "test_cov_le_q90": res1["headline"]["cov_le_q90"],
        "copula_tr_brier": res1["copula_evaluation"]["transfers_test"]["overall"]["brier"],
        "copula_sb16_brier": res1["copula_evaluation"]["transfers_test"]["short_buffer_le16m"]["brier"],
        "zero_leakage_verified": True,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print(f"[iter4][smoke PASSED] {json.dumps(summary, indent=2)}", flush=True)
    return summary


def pa_table_from_dict(d: dict[str, Any]) -> Any:
    import pyarrow as pa

    return pa.table(d)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR / "iter4")
    parser.add_argument("--results-path", type=Path, default=BENCH_DIR / "iter4_results.json")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "processed" / "gnn_cache")
    parser.add_argument("--mc-draws", type=int, default=2000, help="Antithetic Gaussian-Copula MC draws (default: 2000)")
    parser.add_argument("--min-bucket-rows", type=int, default=500, help="Min Val non-canceled rows per (h, reg) bucket before fallback")
    parser.add_argument("--nll-weight", type=float, default=0.10, help="Weight on Val NLL in CRPS + w*NLL (default: 0.10)")
    parser.add_argument("--reg-l2", type=float, default=1e-3, help="Weak L2 shrinkage toward best single Val model (default: 1e-3)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-extract-missing-gbdt", action="store_true", help="Skip isolated extraction of Iter 1/2 GBDTs when preds/ missing")
    parser.add_argument("--save-preds", action="store_true", help="Also export float16 ensemble logits under models/iter4/preds/")
    parser.add_argument("--smoke-test", action="store_true", help="Run synthetic end-to-end smoke test in /tmp/iter4_smoke and exit")
    parser.add_argument("--extract-gbdt-worker", action="store_true", help="Internal isolated GBDT inference worker mode")
    parser.add_argument("--cache-dir-extract", type=Path, default=MODELS_DIR / "iter4" / "_component_cache")
    args = parser.parse_args()

    if args.extract_gbdt_worker:
        run_extract_gbdt_worker(args.models_dir, args.cache_dir_extract, extract_iter2_gbdt=True)
        return

    if args.smoke_test:
        run_smoke_test(Path("/tmp/iter4_smoke"))
        return

    free_gib = shutil.disk_usage(ROOT).free / (1024**3)
    if shutil.disk_usage(ROOT).free < MIN_FREE_BYTES:
        raise RuntimeError(f"Free disk {free_gib:.2f} GiB < 8 GiB minimum budget")

    run_iter4_pipeline(
        models_dir=args.models_dir,
        out_dir=args.out_dir,
        results_path=args.results_path,
        cache_dir=args.cache_dir,
        feature_files=FEATURE_FILES,
        snapshot_files=SNAPSHOT_FILES,
        eval_ds=None,
        baseline_json_path=PHASE2_BASELINES_PATH,
        mc_draws=args.mc_draws,
        min_bucket_rows=args.min_bucket_rows,
        nll_weight=args.nll_weight,
        reg_l2=args.reg_l2,
        seed=args.seed,
        extract_missing_gbdt=not args.no_extract_missing_gbdt,
        save_preds=args.save_preds,
    )


if __name__ == "__main__":
    main()
