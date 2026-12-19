"""Overnight Phase E Step 1: Iter 8 Regime-Aware Super-Ensemble + Conformal PIT + Cancel Meta-Stacker + Exact Discrete Copula.

Combines the 4 aligned, complementary models sharing identical Val (1,446,136) and
held-out Test/KO/Transfers/SampleRoutes splits:
  - iter2: v1 118-col LGBM + XGB GBDT (data/processed/models/iter2/stack_logits/ or preds/)
  - iter5: v2 139-col FV / RV Specialists (data/processed/models/iter5/preds/)
  - iter6: v2 19-threshold Direct-CRPS Ordinal GBDTs + PAVA (data/processed/models/iter6/preds/)
  - iter7: 3.63M-param Multi-Epoch Het-ST-GATv2 v2 + 16-factor loadings L (data/processed/models/iter7/preds/)

Strictly Out-of-Sample & Zero-Leakage Protocol:
  1. Nested 5-Fold GroupKFold(service_date) on Val (2026-11-19..23):
     - Compare Linear PMF blending vs Log-Linear pooling.
     - Compare hierarchical stratification granularities with L2 shrinkage toward parent:
         S0: (FV, RV)
         S1: (FV/RV x horizon_bucket {<=30, 30..90, 90..150, >150}) -> shrunk toward S0
         S2: (FV/RV x horizon_bucket x has_obs_upstream)            -> shrunk toward S1
         S3: (FV/RV x horizon_bucket x has_obs_upstream x is_ko)    -> shrunk toward S2
     - Select stratification with lowest 5-fold Val GroupKFold OOF CRPS; verify iter2
       inclusion and >150m high-horizon guard strictly on Val GroupKFold OOF.
     - Refit winning configuration on full Val.
  2. Regime-Separate Temperature (T_FV, T_RV) & Conformal PIT Calibration (Val GroupKFold):
     - Tune T_FV, T_RV strictly OOF on Val GroupKFold (keep T_r = 1.0 unless OOF CRPS improves).
     - Test smooth 64-bin monotone PIT warp g_r(u) independently for FV and RV on Val GroupKFold.
     - Accept Gate: keep PIT warp for regime r only if OOF CRPS strictly improves (or changes
       < +0.0002 while reducing |Cov90 - 0.90| by >= 0.01) AND LogLoss does not spike (> +0.002).
  3. Cancel Meta-Stacker (5-Fold GroupKFold(service_date) on Val):
     - Deduplicate identical cancel columns (iter5 == iter6), compare feature sets and C grid,
       and compare raw vs Platt vs Isotonic strictly OOF on Val GroupKFold.
  4. Exact Discrete Inverse-CDF 16-Factor Copula (BIN_CENTERS) + Val alpha(h):
     - Tune horizon-specific alpha(h) in COPULA_ALPHA_GRID <= 1.0 strictly on Val transfer pairs
       (brier objective), assert alpha=0 exact discrete convolution parity (< 0.0002), and
       verify 3-leg joint MC on Val chains.
  5. Memory-bounded (<= 12 GiB RSS) streaming inference & float16 export under
     data/processed/models/iter8/ + full held-out evaluation -> data/processed/benchmarks/iter8_results.json.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import pickle
import resource
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

from pipeline.eval_harness import (
    HORIZON_BUCKETS as EVAL_HORIZON_BUCKETS,
    EvalDatasets,
    _transfer_slice_metrics,
    ece_10bin,
    roc_auc_score_fast,
)
from pipeline.models.build_gnn_graphs_v2 import FEATURE_V2_FILES
from pipeline.models.common import (
    BENCH_DIR,
    BIN_CENTERS,
    FEATURE_FILES,
    MODELS_DIR,
    NUM_BINS,
    PHASE2_BASELINES_PATH,
    ROOT,
    SNAPSHOT_FILES,
    apply_temperature_to_probs,
    compute_pmf_crps,
    compute_pmf_logloss,
    delay_to_bin,
    load_aligned_eval_datasets,
    make_pmf_bundle,
    score_and_save_model,
)
from pipeline.models.train_iter3 import compute_indep_pmf_transfer_probs_fast
from pipeline.models.train_iter4_ensemble import (
    SPLIT_PREFIXES,
    compute_randomized_pit,
    fit_smoothed_pit_map_64,
    shrink_pit_knots,
)
from pipeline.models.train_iter7_gnn_v2 import (
    COPULA_ALPHA_GRID,
    COPULA_HORIZON_NAMES,
    build_val_multileg_chains_from_snapshots,
    build_val_transfer_pairs_from_snapshots,
    compute_discrete_copula_transfer_probs_mc,
    evaluate_sample_routes_discrete_copula,
    evaluate_val_multileg_joint_mc,
    scale_factor_L_by_horizon,
    tune_horizon_copula_alpha_on_val,
)

ITER8_MODEL_DIR = MODELS_DIR / "iter8"
ITER8_PREDS_DIR = ITER8_MODEL_DIR / "preds"
ITER8_RESULTS_PATH = BENCH_DIR / "iter8_results.json"

HORIZON_4_NAMES = ("<=30m", "30_90m", "90_150m", ">150m")
TEMP_GRID = (0.92, 0.95, 0.97, 0.98, 1.00, 1.02, 1.03, 1.05, 1.08, 1.10)
LAMBDA_ID_GRID = (1.0, 0.75, 0.50, 0.25, 0.0)
CANCEL_C_GRID = (0.003, 0.01, 0.1, 1.0, 10.0, 100.0)
MIN_FREE_BYTES = 8 * 1024**3

SPLIT_V2_FEATURE_SPECS: dict[str, tuple[str, str]] = {
    "val": ("val", ""),
    "test": ("test", ""),
    "knockon_slice_test": ("knockon_slice_test", ""),
    "transfers_test_A": ("transfers_test", "_A"),
    "transfers_test_B": ("transfers_test", "_B"),
    "sample_routes_test": ("sample_routes_test", "_arr"),
    "sample_routes_test_dep": ("sample_routes_test", "_dep"),
}


def _peak_rss_gib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024**3)
    return float(rss) / (1024**2)


def _check_disk_budget() -> float:
    free = shutil.disk_usage(ROOT).free
    free_gib = free / (1024**3)
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f"Free disk {free_gib:.2f} GiB < 8 GiB minimum budget")
    return free_gib


def _logit_np(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logits_to_probs_f64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _logits_to_logprobs_f64(logits: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = _logits_to_probs_f64(logits)
    return np.log(np.clip(p, eps, 1.0))


def _make_logreg(c_val: float) -> LogisticRegression:
    params = inspect.signature(LogisticRegression).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=1.0 / float(c_val), solver="lbfgs", max_iter=500)
    return LogisticRegression(C=float(c_val), solver="lbfgs", max_iter=500)


# ---------------------------------------------------------------------------
# Component Model Discovery & Regime Feature Loading
# ---------------------------------------------------------------------------


@dataclass
class Iter8Component:
    name: str
    delay_files: dict[str, Path]
    cancel_files: dict[str, Path]
    source_dir: str


def _scan_component(name: str, base_dir: Path) -> Iter8Component | None:
    if not base_dir.is_dir():
        return None
    d_files: dict[str, Path] = {}
    c_files: dict[str, Path] = {}
    for pref in SPLIT_PREFIXES:
        dp = base_dir / f"{pref}_delay_logits.npy"
        cp = base_dir / f"{pref}_cancel_logits.npy"
        if not (dp.exists() and cp.exists()):
            return None
        d_files[pref] = dp
        c_files[pref] = cp
    return Iter8Component(name=name, delay_files=d_files, cancel_files=c_files, source_dir=str(base_dir))


def _verify_v1_v2_key_parity(
    feature_files_v1: dict[str, Path],
    feature_files_v2: dict[str, Path],
) -> tuple[bool, str]:
    """Verify 1:1 primary-key row parity between v1 (iter2) and v2 (iter5/6/7) feature splits."""
    checks = (
        ("val", ["id", "t_now_utc"]),
        ("test", ["id", "t_now_utc"]),
        ("knockon_slice_test", ["id", "t_now_utc"]),
        ("transfers_test", ["id_A", "id_B", "t_now_utc"]),
        ("sample_routes_test", ["itinerary_id", "leg_idx"]),
    )
    for split_key, kcols in checks:
        p1 = feature_files_v1.get(split_key)
        p2 = feature_files_v2.get(split_key)
        if p1 is None or p2 is None or not p1.exists() or not p2.exists():
            return False, f"missing feature parquet for {split_key}"
        t1 = pq.read_table(p1, columns=kcols)
        t2 = pq.read_table(p2, columns=kcols)
        if t1.num_rows != t2.num_rows:
            return False, f"row count mismatch on {split_key}: v1={t1.num_rows} vs v2={t2.num_rows}"
        for c in kcols:
            a = t1[c].to_numpy(zero_copy_only=False)
            b = t2[c].to_numpy(zero_copy_only=False)
            if a.dtype.kind == "M":
                a = a.astype("datetime64[us]")
                b = b.astype("datetime64[us]")
            if not np.array_equal(a, b):
                return False, f"key column '{c}' misaligned on {split_key}"
    return True, "ok"


def discover_iter8_components(
    models_dir: Path = MODELS_DIR,
    check_v1_v2_keys: bool | None = None,
) -> tuple[list[Iter8Component], dict[str, Path]]:
    """Discover aligned iter2, iter5, iter6, iter7 prediction directories + iter7 factor_L.

    Checks 1:1 row/split parity across all 7 prefixes. Skips iter2 cleanly if missing or unaligned;
    raises on missing/unaligned iter5, iter6, iter7, or factor_L.
    """
    req_specs: list[Iter8Component] = []
    for name in ("iter5", "iter6", "iter7"):
        sp = _scan_component(name, models_dir / name / "preds")
        if sp is None:
            raise FileNotFoundError(f"Missing required aligned prediction files under {models_dir / name / 'preds'}")
        req_specs.append(sp)

    factor_dir = models_dir / "iter7" / "preds"
    factor_files = {pref: factor_dir / f"{pref}_factor_L.npy" for pref in SPLIT_PREFIXES}
    for pref, fp in factor_files.items():
        if not fp.exists():
            raise FileNotFoundError(f"Missing iter7 factor_L file: {fp}")

    # Verify 1:1 row shape parity across required iter5/iter6/iter7 + factor_L
    expected_rows_by_pref: dict[str, int] = {}
    for pref in SPLIT_PREFIXES:
        shapes = [np.load(sp.delay_files[pref], mmap_mode="r").shape for sp in req_specs]
        c_shapes = [np.load(sp.cancel_files[pref], mmap_mode="r").shape for sp in req_specs]
        f_shape = np.load(factor_files[pref], mmap_mode="r").shape
        n0 = shapes[0][0]
        if any(sh != (n0, NUM_BINS) for sh in shapes):
            raise AssertionError(f"Delay shape mismatch on {pref}: {dict(zip([s.name for s in req_specs], shapes))}")
        if any(sh != (n0,) for sh in c_shapes):
            raise AssertionError(f"Cancel shape mismatch on {pref}: {dict(zip([s.name for s in req_specs], c_shapes))}")
        if f_shape[0] != n0 or f_shape[1] != 16:
            raise AssertionError(f"Factor_L shape mismatch on {pref}: {f_shape} vs ({n0}, 16)")
        expected_rows_by_pref[pref] = n0

    # Check iter2 (preds/ first, then stack_logits/); skip if missing or unaligned
    specs: list[Iter8Component] = []
    c2 = _scan_component("iter2", models_dir / "iter2" / "preds")
    if c2 is None:
        c2 = _scan_component("iter2", models_dir / "iter2" / "stack_logits")

    if c2 is not None:
        c2_ok = True
        c2_reason = ""
        do_key_check = (models_dir == MODELS_DIR) if check_v1_v2_keys is None else bool(check_v1_v2_keys)
        if do_key_check:
            ok_keys, msg_keys = _verify_v1_v2_key_parity(FEATURE_FILES, FEATURE_V2_FILES)
            if not ok_keys:
                c2_ok = False
                c2_reason = f"v1/v2 feature key parity failed ({msg_keys})"
        if c2_ok:
            for pref in SPLIT_PREFIXES:
                n_exp = expected_rows_by_pref[pref]
                d_arr = np.load(c2.delay_files[pref], mmap_mode="r")
                c_arr = np.load(c2.cancel_files[pref], mmap_mode="r")
                if d_arr.shape != (n_exp, NUM_BINS) or c_arr.shape != (n_exp,):
                    c2_ok = False
                    c2_reason = f"shape mismatch on {pref}: delay={d_arr.shape}, cancel={c_arr.shape} vs n={n_exp}"
                    break
                if not (np.all(np.isfinite(d_arr)) and np.all(np.isfinite(c_arr))):
                    c2_ok = False
                    c2_reason = f"non-finite values in {pref}"
                    break
        if c2_ok:
            specs.append(c2)
        else:
            print(f"[iter8][WARN] Skipping iter2 due to parity failure: {c2_reason}", flush=True)
    else:
        print("[iter8][INFO] iter2 predictions not found; continuing with iter5/iter6/iter7.", flush=True)

    specs.extend(req_specs)
    return specs, factor_files


def load_split_regime_features(
    prefix: str,
    feature_files: dict[str, Path] = FEATURE_V2_FILES,
) -> dict[str, np.ndarray]:
    """Load lightweight regime/stratification columns for a split."""
    split_key, sfx = SPLIT_V2_FEATURE_SPECS[prefix]
    fpath = feature_files[split_key]
    schema_cols = set(pq.ParquetFile(fpath).schema_arrow.names)

    req = [f"h_arr_min{sfx}", f"is_regional{sfx}"]
    opt_obs = f"has_obs_upstream{sfx}"
    opt_ko = f"knockon_upstream_ice_late{sfx}"
    cols = list(req)
    if opt_obs in schema_cols:
        cols.append(opt_obs)
    if opt_ko in schema_cols:
        cols.append(opt_ko)

    tbl = pq.read_table(fpath, columns=cols)
    n = tbl.num_rows
    h_arr = np.nan_to_num(
        tbl[f"h_arr_min{sfx}"].to_numpy(zero_copy_only=False).astype(np.float32), nan=60.0
    )
    is_reg = (
        np.nan_to_num(tbl[f"is_regional{sfx}"].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0) >= 0.5
    ).astype(np.int8)
    has_obs = (
        (np.nan_to_num(tbl[opt_obs].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0) >= 0.5).astype(np.int8)
        if opt_obs in schema_cols
        else np.zeros(n, dtype=np.int8)
    )
    is_ko = (
        (np.nan_to_num(tbl[opt_ko].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0) >= 0.5).astype(np.int8)
        if opt_ko in schema_cols
        else np.zeros(n, dtype=np.int8)
    )
    return {
        "h_arr_min": h_arr,
        "is_regional": is_reg,
        "has_obs_upstream": has_obs,
        "is_knockon": is_ko,
    }


def horizon_4_bucket(h_arr_min: np.ndarray) -> np.ndarray:
    """0: <=30m, 1: (30, 90]m, 2: (90, 150]m, 3: >150m."""
    h = np.nan_to_num(np.asarray(h_arr_min, dtype=np.float32), nan=60.0)
    b = np.full(len(h), 3, dtype=np.int8)
    b[h <= 150.0] = 2
    b[h <= 90.0] = 1
    b[h <= 30.0] = 0
    return b


def build_strat_keys(level: str, reg_feats: dict[str, np.ndarray]) -> np.ndarray:
    """Map rows to integer stratification bucket IDs for S0, S1, S2, or S3."""
    r = reg_feats["is_regional"].astype(np.int16)
    if level == "S0":
        return r
    h = horizon_4_bucket(reg_feats["h_arr_min"]).astype(np.int16)
    if level == "S1":
        return 4 * r + h
    obs = reg_feats["has_obs_upstream"].astype(np.int16)
    if level == "S2":
        return 8 * r + 2 * h + obs
    if level == "S3":
        ko = reg_feats["is_knockon"].astype(np.int16)
        return 16 * r + 4 * h + 2 * obs + ko
    raise ValueError(f"Unknown stratification level: {level}")


def strat_num_buckets(level: str) -> int:
    return {"S0": 2, "S1": 8, "S2": 16, "S3": 32}[level]


def strat_key_label(level: str, key: int) -> str:
    if level == "S0":
        return "RV" if key == 1 else "FV"
    if level == "S1":
        r, h = divmod(key, 4)
        return f"{'RV' if r else 'FV'}|{HORIZON_4_NAMES[h]}"
    if level == "S2":
        r = key // 8
        rem = key % 8
        h, o = divmod(rem, 2)
        return f"{'RV' if r else 'FV'}|{HORIZON_4_NAMES[h]}|obs={o}"
    if level == "S3":
        r = key // 16
        rem = key % 16
        h = rem // 4
        rem2 = rem % 4
        o, k = divmod(rem2, 2)
        return f"{'RV' if r else 'FV'}|{HORIZON_4_NAMES[h]}|obs={o}|ko={k}"
    raise ValueError(level)


# ---------------------------------------------------------------------------
# 1. Exact Simplex Optimizers (Linear PMF & Log-Linear) + Hierarchical Fit
# ---------------------------------------------------------------------------


def optimize_linear_pmf_bucket(
    probs_list: list[np.ndarray],
    idx: np.ndarray,
    y_delay: np.ndarray,
    y_bin: np.ndarray,
    w_prior: np.ndarray,
    reg_l2: float = 2e-3,
    nll_weight: float = 0.05,
    chunk_size: int = 100_000,
    min_iter56_h150: float = 0.0,
    iter56_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Fit simplex weights w >= 0, sum w = 1 minimizing CRPS + nll_weight*NLL + reg_l2*||w - w_prior||^2."""
    m = len(probs_list)
    if m == 1:
        return np.array([1.0], dtype=np.float64)
    nm = len(idx)
    if nm == 0:
        return w_prior.copy()

    c = BIN_CENTERS
    diff_mat = np.abs(c[:, None] - c[None, :])
    t_vec = np.zeros(m, dtype=np.float64)
    q_mat = np.zeros((m, m), dtype=np.float64)

    for s in range(0, nm, chunk_size):
        sl = idx[s : min(nm, s + chunk_size)]
        abs_cy = np.abs(c[None, :] - y_delay[sl, None])
        dp_list = []
        p_sl = [np.asarray(probs_list[a][sl], dtype=np.float64) for a in range(m)]
        for a in range(m):
            t_vec[a] += float(np.sum(p_sl[a] * abs_cy))
            dp_list.append(p_sl[a] @ diff_mat)
        for a in range(m):
            for b in range(a, m):
                val = float(np.sum(dp_list[a] * p_sl[b]))
                q_mat[a, b] += val
                if b != a:
                    q_mat[b, a] += val

    t_vec /= float(nm)
    q_mat /= float(nm)

    p_true = None
    if nll_weight > 0.0:
        p_true = np.column_stack(
            [np.clip(probs_list[a][idx, y_bin[idx]].astype(np.float64), 1e-12, 1.0) for a in range(m)]
        )

    def obj_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
        zm = z - np.max(z)
        ex = np.exp(zm)
        w = ex / np.sum(ex)

        crps = float(np.dot(w, t_vec) - 0.5 * (w @ q_mat @ w))
        g_w = t_vec - q_mat @ w

        if p_true is not None:
            p_mix = np.clip(p_true @ w, 1e-12, 1.0)
            crps += nll_weight * float(-np.mean(np.log(p_mix)))
            g_w = g_w - nll_weight * (p_true.T @ (1.0 / p_mix)) / float(nm)

        diff = w - w_prior
        reg = float(reg_l2 * np.dot(diff, diff))
        g_w = g_w + 2.0 * reg_l2 * diff

        # Optional smooth penalty if sum(w[iter5, iter6]) < min_iter56_h150
        if min_iter56_h150 > 0.0 and iter56_mask is not None:
            s56 = float(np.sum(w[iter56_mask]))
            if s56 < min_iter56_h150:
                gap = min_iter56_h150 - s56
                pen = 5.0 * gap * gap
                crps += pen
                g_w = g_w - 10.0 * gap * iter56_mask.astype(np.float64)

        g_z = w * (g_w - float(np.dot(w, g_w)))
        return crps + reg, g_z

    # Always include uniform start so softmax gradients never vanish at 0
    starts = [np.zeros(m, dtype=np.float64), np.log(np.clip(w_prior, 0.02, 1.0))]
    best_idx_p = int(np.argmax(w_prior))
    z_peak = np.zeros(m, dtype=np.float64)
    z_peak[best_idx_p] = 2.5
    starts.append(z_peak)

    best_res = None
    for z0 in starts:
        res = minimize(obj_and_grad, z0, jac=True, method="L-BFGS-B", options={"maxiter": 120, "ftol": 1e-11})
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    z_opt = best_res.x - np.max(best_res.x)
    w_opt = np.exp(z_opt)
    w_opt /= np.sum(w_opt)
    if min_iter56_h150 > 0.0 and iter56_mask is not None and np.any(iter56_mask):
        s56 = float(np.sum(w_opt[iter56_mask]))
        if s56 < min_iter56_h150 - 1e-6:
            # Exact projection onto {w >= 0, sum w = 1, sum_{56} w >= min_iter56_h150}
            rem_mask = ~iter56_mask
            s_rem = float(np.sum(w_opt[rem_mask]))
            if s56 > 1e-12:
                w_opt[iter56_mask] *= min_iter56_h150 / s56
            else:
                w_opt[iter56_mask] = min_iter56_h150 / float(np.sum(iter56_mask))
            if s_rem > 1e-12:
                w_opt[rem_mask] *= (1.0 - min_iter56_h150) / s_rem
            else:
                w_opt[rem_mask] = (1.0 - min_iter56_h150) / float(max(1, np.sum(rem_mask)))
            w_opt /= np.sum(w_opt)
    return w_opt


def optimize_logit_pool_bucket(
    logprobs_list: list[np.ndarray],
    idx: np.ndarray,
    y_delay: np.ndarray,
    y_bin: np.ndarray,
    w_prior: np.ndarray,
    reg_l2: float = 2e-3,
    nll_weight: float = 0.05,
    max_opt_rows: int = 120_000,
) -> np.ndarray:
    """Fit simplex weights w >= 0, sum w = 1 for Log-Linear pooling via analytic L-BFGS-B."""
    m = len(logprobs_list)
    if m == 1:
        return np.array([1.0], dtype=np.float64)
    if len(idx) == 0:
        return w_prior.copy()

    if len(idx) > max_opt_rows:
        step = max(1, len(idx) // max_opt_rows)
        sel = idx[::step][:max_opt_rows]
    else:
        sel = idx

    ns = len(sel)
    lp_sub = np.stack([np.asarray(lp[sel], dtype=np.float64) for lp in logprobs_list], axis=0)
    y_sub = y_delay[sel]
    yb_sub = y_bin[sel]
    c = BIN_CENTERS
    diff_mat = np.abs(c[:, None] - c[None, :])
    abs_cy = np.abs(c[None, :] - y_sub[:, None])
    y_onehot = np.zeros((ns, NUM_BINS), dtype=np.float64)
    y_onehot[np.arange(ns), yb_sub] = 1.0

    def obj_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
        zm = z - np.max(z)
        ex = np.exp(zm)
        w = ex / np.sum(ex)

        logits = np.tensordot(w, lp_sub, axes=(0, 0))
        lm = np.max(logits, axis=1, keepdims=True)
        el = np.exp(logits - lm)
        p = el / np.sum(el, axis=1, keepdims=True)

        dp = p @ diff_mat
        crps = float(np.mean(np.sum(p * abs_cy, axis=1) - 0.5 * np.sum(dp * p, axis=1)))
        p_true = np.clip(p[np.arange(ns), yb_sub], 1e-12, 1.0)
        nll = float(-np.mean(np.log(p_true)))

        g_p = abs_cy - dp
        g_l = p * (g_p - np.sum(p * g_p, axis=1, keepdims=True)) / float(ns)
        if nll_weight > 0.0:
            g_l = g_l + nll_weight * (p - y_onehot) / float(ns)
        g_w = np.einsum("mnk,nk->m", lp_sub, g_l)

        diff = w - w_prior
        reg = float(reg_l2 * np.dot(diff, diff))
        g_w = g_w + 2.0 * reg_l2 * diff
        g_z = w * (g_w - float(np.dot(w, g_w)))
        return crps + nll_weight * nll + reg, g_z

    starts = [np.zeros(m, dtype=np.float64), np.log(np.clip(w_prior, 0.02, 1.0))]
    best_res = None
    for z0 in starts:
        res = minimize(obj_and_grad, z0, jac=True, method="L-BFGS-B", options={"maxiter": 80, "ftol": 1e-9})
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    z_opt = best_res.x - np.max(best_res.x)
    w_opt = np.exp(z_opt)
    w_opt /= np.sum(w_opt)
    return w_opt


def fit_hierarchical_weights(
    arrays_list: list[np.ndarray],
    train_idx: np.ndarray,
    reg_feats: dict[str, np.ndarray],
    y_delay: np.ndarray,
    y_bin: np.ndarray,
    best_single_idx: int,
    max_level: str,
    blend_mode: str,
    reg_l2: float = 2e-3,
    nll_weight: float = 0.05,
    min_bucket_rows: int = 500,
    min_iter56_h150: float = 0.0,
    iter56_mask: np.ndarray | None = None,
) -> dict[str, dict[int, np.ndarray]]:
    """Fit hierarchical S0 -> S1 -> S2 -> S3 weights up to max_level with L2 shrinkage to parent."""
    m = len(arrays_list)
    e_best = np.zeros(m, dtype=np.float64)
    e_best[best_single_idx] = 1.0

    def _opt(idx_sub: np.ndarray, w_prior: np.ndarray, floor_56: float = 0.0) -> np.ndarray:
        if len(idx_sub) < min_bucket_rows:
            return w_prior.copy()
        if blend_mode == "linear_pmf":
            return optimize_linear_pmf_bucket(
                arrays_list,
                idx_sub,
                y_delay,
                y_bin,
                w_prior=w_prior,
                reg_l2=reg_l2,
                nll_weight=nll_weight,
                min_iter56_h150=floor_56,
                iter56_mask=iter56_mask,
            )
        return optimize_logit_pool_bucket(
            arrays_list,
            idx_sub,
            y_delay,
            y_bin,
            w_prior=w_prior,
            reg_l2=reg_l2,
            nll_weight=nll_weight,
        )

    out: dict[str, dict[int, np.ndarray]] = {}

    # S0: r in {0, 1}
    k0 = build_strat_keys("S0", reg_feats)[train_idx]
    w0: dict[int, np.ndarray] = {}
    for key in range(2):
        sub = train_idx[k0 == key]
        w0[key] = _opt(sub, e_best)
    out["S0"] = w0
    if max_level == "S0":
        return out

    # S1: (r, h4) -> shrunk toward S0[r]
    k1 = build_strat_keys("S1", reg_feats)[train_idx]
    w1: dict[int, np.ndarray] = {}
    for key in range(8):
        parent = key // 4
        h_idx = key % 4
        sub = train_idx[k1 == key]
        fl = min_iter56_h150 if h_idx == 3 else 0.0
        w1[key] = _opt(sub, w0[parent], floor_56=fl)
    out["S1"] = w1
    if max_level == "S1":
        return out

    # S2: (r, h4, obs) -> shrunk toward S1[key // 2]
    k2 = build_strat_keys("S2", reg_feats)[train_idx]
    w2: dict[int, np.ndarray] = {}
    for key in range(16):
        parent = key // 2
        h_idx = (key % 8) // 2
        sub = train_idx[k2 == key]
        fl = min_iter56_h150 if h_idx == 3 else 0.0
        w2[key] = _opt(sub, w1[parent], floor_56=fl)
    out["S2"] = w2
    if max_level == "S2":
        return out

    # S3: (r, h4, obs, ko) -> shrunk toward S2[key // 2]
    k3 = build_strat_keys("S3", reg_feats)[train_idx]
    w3: dict[int, np.ndarray] = {}
    for key in range(32):
        parent = key // 2
        h_idx = (key % 16) // 4
        sub = train_idx[k3 == key]
        fl = min_iter56_h150 if h_idx == 3 else 0.0
        w3[key] = _opt(sub, w2[parent], floor_56=fl)
    out["S3"] = w3
    return out


def apply_stratified_blend(
    delay_logits_list: list[np.ndarray],
    reg_feats: dict[str, np.ndarray],
    level: str,
    blend_mode: str,
    weights_by_key: dict[int, np.ndarray],
    row_indices: np.ndarray | None = None,
    chunk_size: int = 200_000,
) -> np.ndarray:
    """Apply hierarchical simplex weights to raw delay_logits -> float64 PMF [N_sub, 20]."""
    keys_all = build_strat_keys(level, reg_feats)
    if row_indices is not None:
        keys = keys_all[row_indices]
    else:
        keys = keys_all

    n = len(keys)
    n_b = strat_num_buckets(level)
    w_mat = np.stack([weights_by_key[k] for k in range(n_b)], axis=0)  # [B, M]
    w_rows = w_mat[keys]  # [N, M]
    m = len(delay_logits_list)
    out_pmf = np.empty((n, NUM_BINS), dtype=np.float64)

    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        sl = row_indices[s:e] if row_indices is not None else slice(s, e)
        wr = w_rows[s:e]
        if blend_mode == "linear_pmf":
            acc = np.zeros((e - s, NUM_BINS), dtype=np.float64)
            for j in range(m):
                pj = _logits_to_probs_f64(delay_logits_list[j][sl])
                acc += wr[:, j : j + 1] * pj
            acc = np.maximum(acc, 0.0)
            out_pmf[s:e] = acc / np.maximum(np.sum(acc, axis=1, keepdims=True), 1e-12)
        else:
            acc = np.zeros((e - s, NUM_BINS), dtype=np.float64)
            for j in range(m):
                lpj = _logits_to_logprobs_f64(delay_logits_list[j][sl])
                acc += wr[:, j : j + 1] * lpj
            out_pmf[s:e] = _logits_to_probs_f64(acc)
    return out_pmf


def apply_stratified_blend_from_precomputed(
    precomp_list: list[np.ndarray],
    keys: np.ndarray,
    level: str,
    blend_mode: str,
    weights_by_key: dict[int, np.ndarray],
    row_indices: np.ndarray,
) -> np.ndarray:
    """Fast OOF application using precomputed float32 probs (linear_pmf) or logprobs (logit_pool)."""
    n_b = strat_num_buckets(level)
    w_mat = np.stack([weights_by_key[k] for k in range(n_b)], axis=0)
    w_rows = w_mat[keys[row_indices]]
    m = len(precomp_list)
    n = len(row_indices)
    acc = np.zeros((n, NUM_BINS), dtype=np.float64)
    for j in range(m):
        acc += w_rows[:, j : j + 1] * precomp_list[j][row_indices]
    if blend_mode == "linear_pmf":
        acc = np.maximum(acc, 0.0)
        return acc / np.maximum(np.sum(acc, axis=1, keepdims=True), 1e-12)
    return _logits_to_probs_f64(acc)


def eval_pmf_detailed(
    pmf: np.ndarray,
    y_delay: np.ndarray,
    y_bin: np.ndarray,
    is_reg: np.ndarray,
    h_arr: np.ndarray | None = None,
) -> dict[str, Any]:
    crps = compute_pmf_crps(pmf, y_delay)
    ll = compute_pmf_logloss(pmf, y_bin)
    mean_d = pmf @ BIN_CENTERS
    mae = float(np.mean(np.abs(mean_d - y_delay)))
    br6 = float(np.mean((pmf[:, 6:].sum(axis=1) - (y_delay > 6.0)) ** 2))
    br15 = float(np.mean((pmf[:, 9:].sum(axis=1) - (y_delay > 15.0)) ** 2))
    cdf = np.cumsum(pmf, axis=1)
    cdf[:, -1] = 1.0
    q90 = BIN_CENTERS[np.argmax(cdf >= 0.90, axis=1)]
    cov90 = float(np.mean(y_delay <= q90))

    fv_m = is_reg == 0
    rv_m = is_reg == 1
    fv_crps = compute_pmf_crps(pmf[fv_m], y_delay[fv_m]) if np.any(fv_m) else 0.0
    rv_crps = compute_pmf_crps(pmf[rv_m], y_delay[rv_m]) if np.any(rv_m) else 0.0
    fv_cov90 = float(np.mean(y_delay[fv_m] <= q90[fv_m])) if np.any(fv_m) else 0.90
    rv_cov90 = float(np.mean(y_delay[rv_m] <= q90[rv_m])) if np.any(rv_m) else 0.90
    fv_ll = compute_pmf_logloss(pmf[fv_m], y_bin[fv_m]) if np.any(fv_m) else 0.0
    rv_ll = compute_pmf_logloss(pmf[rv_m], y_bin[rv_m]) if np.any(rv_m) else 0.0
    fv_br15 = float(np.mean((pmf[fv_m, 9:].sum(axis=1) - (y_delay[fv_m] > 15.0)) ** 2)) if np.any(fv_m) else 0.0

    out: dict[str, Any] = {
        "crps_min": round(crps, 5),
        "fv_crps": round(fv_crps, 5),
        "rv_crps": round(rv_crps, 5),
        "mae_min": round(mae, 5),
        "logloss": round(ll, 5),
        "fv_logloss": round(fv_ll, 5),
        "rv_logloss": round(rv_ll, 5),
        "brier_gt6": round(br6, 5),
        "brier_gt15": round(br15, 5),
        "fv_brier_gt15": round(fv_br15, 5),
        "cov_le_q90": round(cov90, 4),
        "fv_cov_le_q90": round(fv_cov90, 4),
        "rv_cov_le_q90": round(rv_cov90, 4),
    }
    if h_arr is not None and np.any(h_arr > 150.0):
        hi_m = h_arr > 150.0
        out["gt150m_crps"] = round(compute_pmf_crps(pmf[hi_m], y_delay[hi_m]), 5)
    return out


# ---------------------------------------------------------------------------
# 2. Nested Val GroupKFold Strategy Selector
# ---------------------------------------------------------------------------


def _make_group_folds(groups: np.ndarray, n_rows: int) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    uniq = np.unique(groups)
    if len(uniq) >= 3:
        k = min(5, len(uniq))
        folds = list(GroupKFold(n_splits=k).split(np.zeros(n_rows), groups=groups))
        return folds, f"GroupKFold(service_date, k={k})"
    folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(n_rows)))
    return folds, "KFold(k=5)"


def select_blend_strategy_oof(
    specs: list[Iter8Component],
    val_delay_logits: list[np.ndarray],
    val_reg_feats_nc: dict[str, np.ndarray],
    y_delay_nc: np.ndarray,
    y_bin_nc: np.ndarray,
    dates_nc: np.ndarray,
    nc_mask: np.ndarray,
    reg_l2: float = 2e-3,
    nll_weight: float = 0.05,
    min_bucket_rows: int = 500,
) -> dict[str, Any]:
    """Run strict 5-fold Val GroupKFold(service_date) selection over mode, S0..S3, iter2, and >150m guard."""
    n_nc = len(y_delay_nc)
    is_reg_nc = val_reg_feats_nc["is_regional"]
    h_arr_nc = val_reg_feats_nc["h_arr_min"]
    folds, cv_mode = _make_group_folds(dates_nc, n_nc)

    # Precompute float32 probs for Linear PMF (4 * 110 MB ~ 440 MB)
    probs_nc = [_logits_to_probs_f64(arr[nc_mask]).astype(np.float32) for arr in val_delay_logits]

    single_metrics: dict[str, dict[str, Any]] = {}
    single_crps: list[float] = []
    for sp, pmf_s in zip(specs, probs_nc):
        met = eval_pmf_detailed(pmf_s.astype(np.float64), y_delay_nc, y_bin_nc, is_reg_nc, h_arr_nc)
        single_metrics[sp.name] = met
        single_crps.append(float(met["crps_min"]))
    best_single_idx = int(np.argmin(single_crps))

    # 2A. Linear PMF across S0, S1, S2, S3 in a single hierarchical pass per fold!
    levels = ("S0", "S1", "S2", "S3")
    keys_by_lvl = {lvl: build_strat_keys(lvl, val_reg_feats_nc) for lvl in levels}
    oof_linear: dict[str, np.ndarray] = {lvl: np.empty((n_nc, NUM_BINS), dtype=np.float64) for lvl in levels}

    for tr_idx, va_idx in folds:
        hier_w = fit_hierarchical_weights(
            probs_nc,
            tr_idx,
            val_reg_feats_nc,
            y_delay_nc,
            y_bin_nc,
            best_single_idx=best_single_idx,
            max_level="S3",
            blend_mode="linear_pmf",
            reg_l2=reg_l2,
            nll_weight=nll_weight,
            min_bucket_rows=min_bucket_rows,
        )
        for lvl in levels:
            oof_linear[lvl][va_idx] = apply_stratified_blend_from_precomputed(
                probs_nc, keys_by_lvl[lvl], lvl, "linear_pmf", hier_w[lvl], va_idx
            )

    linear_ablation: dict[str, dict[str, Any]] = {}
    for lvl in levels:
        linear_ablation[lvl] = eval_pmf_detailed(oof_linear[lvl], y_delay_nc, y_bin_nc, is_reg_nc, h_arr_nc)

    best_lin_lvl = min(levels, key=lambda l: linear_ablation[l]["crps_min"])
    best_lin_crps = linear_ablation[best_lin_lvl]["crps_min"]

    # Free non-winning linear OOF arrays early, keep best_lin_oof temporarily
    best_lin_oof = oof_linear[best_lin_lvl]
    del oof_linear, probs_nc
    gc.collect()

    # 2B. Log-Linear comparison on S0 and best_lin_lvl
    lps_nc = [_logits_to_logprobs_f64(arr[nc_mask]).astype(np.float32) for arr in val_delay_logits]
    loglin_lvls = ("S0", best_lin_lvl) if best_lin_lvl != "S0" else ("S0",)
    oof_loglin: dict[str, np.ndarray] = {lvl: np.empty((n_nc, NUM_BINS), dtype=np.float64) for lvl in loglin_lvls}
    max_ll_lvl = "S0" if best_lin_lvl == "S0" else best_lin_lvl

    for tr_idx, va_idx in folds:
        hier_w_ll = fit_hierarchical_weights(
            lps_nc,
            tr_idx,
            val_reg_feats_nc,
            y_delay_nc,
            y_bin_nc,
            best_single_idx=best_single_idx,
            max_level=max_ll_lvl,
            blend_mode="logit_pool",
            reg_l2=reg_l2,
            nll_weight=nll_weight,
            min_bucket_rows=min_bucket_rows,
        )
        for lvl in loglin_lvls:
            oof_loglin[lvl][va_idx] = apply_stratified_blend_from_precomputed(
                lps_nc, keys_by_lvl[lvl], lvl, "logit_pool", hier_w_ll[lvl], va_idx
            )

    loglin_ablation = {
        lvl: eval_pmf_detailed(oof_loglin[lvl], y_delay_nc, y_bin_nc, is_reg_nc, h_arr_nc) for lvl in loglin_lvls
    }
    best_loglin_lvl = min(loglin_lvls, key=lambda l: loglin_ablation[l]["crps_min"])
    best_loglin_crps = loglin_ablation[best_loglin_lvl]["crps_min"]

    if best_loglin_crps < best_lin_crps - 1e-5:
        selected_mode = "logit_pool"
        selected_level = best_loglin_lvl
        selected_oof_nc = oof_loglin[best_loglin_lvl]
        selected_crps = best_loglin_crps
        del best_lin_oof
    else:
        selected_mode = "linear_pmf"
        selected_level = best_lin_lvl
        selected_oof_nc = best_lin_oof
        selected_crps = best_lin_crps
    del oof_loglin, lps_nc
    gc.collect()

    # 2C. Iter2 inclusion ablation (verify on GroupKFold OOF whether iter2 helps!)
    comp_names = [s.name for s in specs]
    use_iter2 = True
    iter2_ablation: dict[str, Any] = {"tested": False}
    if "iter2" in comp_names and len(specs) >= 2:
        no2_indices = [i for i, s in enumerate(specs) if s.name != "iter2"]
        no2_specs = [specs[i] for i in no2_indices]
        no2_best_single = int(np.argmin([single_crps[i] for i in no2_indices]))
        if selected_mode == "linear_pmf":
            arr_no2 = [_logits_to_probs_f64(val_delay_logits[i][nc_mask]).astype(np.float32) for i in no2_indices]
        else:
            arr_no2 = [_logits_to_logprobs_f64(val_delay_logits[i][nc_mask]).astype(np.float32) for i in no2_indices]
        oof_no2 = np.empty((n_nc, NUM_BINS), dtype=np.float64)
        for tr_idx, va_idx in folds:
            hw_no2 = fit_hierarchical_weights(
                arr_no2,
                tr_idx,
                val_reg_feats_nc,
                y_delay_nc,
                y_bin_nc,
                best_single_idx=no2_best_single,
                max_level=selected_level,
                blend_mode=selected_mode,
                reg_l2=reg_l2,
                nll_weight=nll_weight,
                min_bucket_rows=min_bucket_rows,
            )
            oof_no2[va_idx] = apply_stratified_blend_from_precomputed(
                arr_no2, keys_by_lvl[selected_level], selected_level, selected_mode, hw_no2[selected_level], va_idx
            )
        met_no2 = eval_pmf_detailed(oof_no2, y_delay_nc, y_bin_nc, is_reg_nc, h_arr_nc)
        iter2_gain = met_no2["crps_min"] - selected_crps
        iter2_ablation = {
            "tested": True,
            "with_iter2_crps": selected_crps,
            "without_iter2_crps": met_no2["crps_min"],
            "crps_gain_from_iter2": round(iter2_gain, 5),
            "without_iter2_metrics": met_no2,
            "kept_iter2": bool(iter2_gain > 1e-6),
        }
        if iter2_gain <= 1e-6:
            use_iter2 = False
            selected_oof_nc = oof_no2
            selected_crps = met_no2["crps_min"]
        del arr_no2, oof_no2
        gc.collect()

    active_indices = list(range(len(specs))) if use_iter2 else [i for i, s in enumerate(specs) if s.name != "iter2"]
    active_specs = [specs[i] for i in active_indices]
    active_best_single = int(np.argmin([single_crps[i] for i in active_indices]))

    # 2D. >150m iter5+iter6 floor check on Val GroupKFold (only if linear_pmf and both iter5/iter6 active)
    selected_h150_floor = 0.0
    h150_guard_ablation: dict[str, Any] = {"tested": False}
    active_names = [s.name for s in active_specs]
    i56_mask = np.array([nm in ("iter5", "iter6") for nm in active_names], dtype=bool)
    if selected_mode == "linear_pmf" and selected_level != "S0" and np.any(i56_mask) and np.any(h_arr_nc > 150.0):
        arr_act = [_logits_to_probs_f64(val_delay_logits[i][nc_mask]).astype(np.float32) for i in active_indices]
        base_met = eval_pmf_detailed(selected_oof_nc, y_delay_nc, y_bin_nc, is_reg_nc, h_arr_nc)
        candidates = []
        for fl in (0.10, 0.20):
            oof_fl = np.empty((n_nc, NUM_BINS), dtype=np.float64)
            for tr_idx, va_idx in folds:
                hw_fl = fit_hierarchical_weights(
                    arr_act,
                    tr_idx,
                    val_reg_feats_nc,
                    y_delay_nc,
                    y_bin_nc,
                    best_single_idx=active_best_single,
                    max_level=selected_level,
                    blend_mode="linear_pmf",
                    reg_l2=reg_l2,
                    nll_weight=nll_weight,
                    min_bucket_rows=min_bucket_rows,
                    min_iter56_h150=fl,
                    iter56_mask=i56_mask,
                )
                oof_fl[va_idx] = apply_stratified_blend_from_precomputed(
                    arr_act, keys_by_lvl[selected_level], selected_level, "linear_pmf", hw_fl[selected_level], va_idx
                )
            met_fl = eval_pmf_detailed(oof_fl, y_delay_nc, y_bin_nc, is_reg_nc, h_arr_nc)
            candidates.append({"floor_iter56": fl, "metrics": met_fl, "oof": oof_fl})
        h150_guard_ablation = {
            "tested": True,
            "natural": base_met,
            "floors": [{"floor_iter56": c["floor_iter56"], **c["metrics"]} for c in candidates],
        }
        best_cand = min(candidates, key=lambda c: c["metrics"]["crps_min"])
        if best_cand["metrics"]["crps_min"] < base_met["crps_min"] - 1e-5:
            selected_h150_floor = float(best_cand["floor_iter56"])
            selected_oof_nc = best_cand["oof"]
        del arr_act, candidates
        gc.collect()

    # Refit final regularized weights on ALL non-canceled Val rows
    if selected_mode == "linear_pmf":
        arr_final = [_logits_to_probs_f64(val_delay_logits[i][nc_mask]).astype(np.float32) for i in active_indices]
    else:
        arr_final = [_logits_to_logprobs_f64(val_delay_logits[i][nc_mask]).astype(np.float32) for i in active_indices]
    full_idx = np.arange(n_nc, dtype=np.int64)
    final_hier_w = fit_hierarchical_weights(
        arr_final,
        full_idx,
        val_reg_feats_nc,
        y_delay_nc,
        y_bin_nc,
        best_single_idx=active_best_single,
        max_level=selected_level,
        blend_mode=selected_mode,
        reg_l2=reg_l2,
        nll_weight=nll_weight,
        min_bucket_rows=min_bucket_rows,
        min_iter56_h150=selected_h150_floor,
        iter56_mask=i56_mask,
    )
    del arr_final
    gc.collect()

    oof_selected_metrics = eval_pmf_detailed(selected_oof_nc, y_delay_nc, y_bin_nc, is_reg_nc, h_arr_nc)
    return {
        "cv_mode": cv_mode,
        "single_model_val_metrics": single_metrics,
        "best_single_model": specs[best_single_idx].name,
        "linear_pmf_oof_ablation": linear_ablation,
        "logit_pool_oof_ablation": loglin_ablation,
        "iter2_oof_ablation": iter2_ablation,
        "h150_guard_oof_ablation": h150_guard_ablation,
        "selected_mode": selected_mode,
        "selected_level": selected_level,
        "use_iter2": use_iter2,
        "active_indices": active_indices,
        "active_components": active_names,
        "selected_h150_floor": selected_h150_floor,
        "oof_selected_metrics": oof_selected_metrics,
        "weights_by_key": final_hier_w[selected_level],
        "oof_pmf_nc": selected_oof_nc,
    }


# ---------------------------------------------------------------------------
# 3. Regime-Separate Temperature + Conformal PIT Calibration (Val GroupKFold)
# ---------------------------------------------------------------------------


def apply_regime_temp_and_pit(
    pmf: np.ndarray,
    is_regional: np.ndarray,
    temp_by_regime: dict[int, float],
    apply_pit_by_regime: dict[int, bool],
    knots_by_regime: dict[int, np.ndarray],
    n_pit_bins: int = 64,
    chunk_size: int = 200_000,
) -> np.ndarray:
    """Apply regime-specific temperature T_r and optional monotone PIT warp g_r(CDF)."""
    n = len(pmf)
    out = np.empty((n, NUM_BINS), dtype=np.float64)
    knots_x = np.linspace(0.0, 1.0, n_pit_bins + 1, dtype=np.float64)

    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        p_blk = np.asarray(pmf[s:e], dtype=np.float64).copy()
        r_blk = is_regional[s:e]
        for r in (0, 1):
            mr = r_blk == r
            if not np.any(mr):
                continue
            t_r = float(temp_by_regime.get(r, 1.0))
            if abs(t_r - 1.0) > 1e-6:
                p_blk[mr] = apply_temperature_to_probs(p_blk[mr], t_r)
            if apply_pit_by_regime.get(r, False):
                cdf = np.cumsum(p_blk[mr], axis=1)
                cdf[:, -1] = 1.0
                cdf_full = np.concatenate([np.zeros((int(mr.sum()), 1), dtype=np.float64), cdf], axis=1)
                warped = np.interp(cdf_full, knots_x, knots_by_regime[r])
                warped[:, 0] = 0.0
                warped[:, -1] = 1.0
                pn = np.maximum(np.diff(warped, axis=1), 0.0)
                p_blk[mr] = pn / np.maximum(np.sum(pn, axis=1, keepdims=True), 1e-12)
        out[s:e] = p_blk
    return out


def calibrate_regime_temp_and_pit_oof(
    oof_blend_nc: np.ndarray,
    y_delay_nc: np.ndarray,
    y_bin_nc: np.ndarray,
    is_reg_nc: np.ndarray,
    dates_nc: np.ndarray,
    global_nc_indices: np.ndarray,
    h_arr_nc: np.ndarray | None = None,
    seed: int = 20261119,
) -> dict[str, Any]:
    """Tune (T_FV, T_RV) and separate Conformal PIT warps strictly via Val GroupKFold."""
    n_nc = len(y_delay_nc)
    folds, cv_mode = _make_group_folds(dates_nc, n_nc)

    def _reg_metrics(pmf_arr: np.ndarray, r: int) -> dict[str, float]:
        mr = is_reg_nc == r
        pm = pmf_arr[mr]
        ym = y_delay_nc[mr]
        ybm = y_bin_nc[mr]
        if len(ym) == 0:
            return {"crps_min": 0.0, "logloss": 0.0, "brier_gt15": 0.0, "cov_le_q90": 0.90, "p90_cov_gap": 0.0}
        cdf = np.cumsum(pm, axis=1)
        cdf[:, -1] = 1.0
        q90 = BIN_CENTERS[np.argmax(cdf >= 0.90, axis=1)]
        cov90 = float(np.mean(ym <= q90))
        return {
            "crps_min": round(compute_pmf_crps(pm, ym), 5),
            "logloss": round(compute_pmf_logloss(pm, ybm), 5),
            "brier_gt15": round(float(np.mean((pm[:, 9:].sum(axis=1) - (ym > 15.0)) ** 2)), 5),
            "cov_le_q90": round(cov90, 4),
            "p90_cov_gap": round(abs(cov90 - 0.90), 4),
        }

    # 3A. Nested OOF selection of T_r per regime
    temp_by_regime: dict[int, float] = {0: 1.0, 1: 1.0}
    oof_after_T = oof_blend_nc.copy()
    temp_report: dict[str, Any] = {}

    for r, rname in ((0, "FV"), (1, "RV")):
        mr = is_reg_nc == r
        if not np.any(mr):
            temp_report[rname] = {"selected_T": 1.0, "kept_T_scaling": False}
            continue
        base_m = _reg_metrics(oof_blend_nc, r)
        oof_t_r = np.empty((int(mr.sum()), NUM_BINS), dtype=np.float64)
        fold_Ts: list[float] = []
        # Map global nc index -> local regime index
        reg_pos = np.full(n_nc, -1, dtype=np.int64)
        reg_pos[mr] = np.arange(int(mr.sum()), dtype=np.int64)

        for tr_idx, va_idx in folds:
            tr_r = tr_idx[is_reg_nc[tr_idx] == r]
            va_r = va_idx[is_reg_nc[va_idx] == r]
            if len(va_r) == 0:
                continue
            if len(tr_r) == 0:
                oof_t_r[reg_pos[va_r]] = oof_blend_nc[va_r]
                fold_Ts.append(1.0)
                continue
            step = max(1, len(tr_r) // 120_000)
            tr_sub = tr_r[::step]
            best_t = 1.0
            best_c = float("inf")
            for t_val in TEMP_GRID:
                p_sub = apply_temperature_to_probs(oof_blend_nc[tr_sub], t_val)
                c_sub = compute_pmf_crps(p_sub, y_delay_nc[tr_sub])
                if c_sub < best_c - 1e-6:
                    best_c = c_sub
                    best_t = float(t_val)
            fold_Ts.append(best_t)
            oof_t_r[reg_pos[va_r]] = apply_temperature_to_probs(oof_blend_nc[va_r], best_t)

        oof_t_full = oof_blend_nc.copy()
        oof_t_full[mr] = oof_t_r
        after_m = _reg_metrics(oof_t_full, r)

        # Keep T_r only if OOF CRPS strictly improves without LL spike
        keep_t = bool(
            after_m["crps_min"] < base_m["crps_min"] - 1e-5
            and after_m["logloss"] <= base_m["logloss"] + 0.002
        )
        if keep_t:
            # Refit T_r on full Val regime r
            all_r = np.where(mr)[0]
            step_f = max(1, len(all_r) // 200_000)
            sub_f = all_r[::step_f]
            best_t_full = 1.0
            best_c_full = float("inf")
            for t_val in TEMP_GRID:
                c_f = compute_pmf_crps(apply_temperature_to_probs(oof_blend_nc[sub_f], t_val), y_delay_nc[sub_f])
                if c_f < best_c_full - 1e-6:
                    best_c_full = c_f
                    best_t_full = float(t_val)
            temp_by_regime[r] = best_t_full
            oof_after_T[mr] = oof_t_r
        else:
            temp_by_regime[r] = 1.0
        temp_report[rname] = {
            "base_oof": base_m,
            "temp_oof": after_m,
            "fold_Ts": fold_Ts,
            "selected_T": temp_by_regime[r],
            "kept_T_scaling": keep_t,
        }

    # 3B. Conformal PIT on top of oof_after_T (independently for FV and RV)
    u_pit_all = compute_randomized_pit(oof_after_T, y_delay_nc, global_nc_indices, seed=seed)
    knots_x = np.linspace(0.0, 1.0, 65, dtype=np.float64)
    knots_id = np.linspace(0.0, 1.0, 65, dtype=np.float64)

    apply_pit_by_regime: dict[int, bool] = {0: False, 1: False}
    knots_by_regime: dict[int, np.ndarray] = {0: knots_id.copy(), 1: knots_id.copy()}
    pit_report: dict[str, Any] = {}
    oof_final = oof_after_T.copy()

    for r, rname in ((0, "FV"), (1, "RV")):
        mr = is_reg_nc == r
        if not np.any(mr):
            pit_report[rname] = {"apply_pit": False, "selected_lambda_id": 1.0}
            continue
        before_m = _reg_metrics(oof_after_T, r)

        # Fit per-fold empirical PIT maps for regime r
        fold_emp: list[tuple[np.ndarray, np.ndarray]] = []
        for tr_idx, va_idx in folds:
            tr_r = tr_idx[is_reg_nc[tr_idx] == r]
            va_r = va_idx[is_reg_nc[va_idx] == r]
            if len(va_r) == 0:
                continue
            k_emp = fit_smoothed_pit_map_64(u_pit_all[tr_r], n_bins=64) if len(tr_r) >= 100 else knots_id.copy()
            fold_emp.append((va_r, k_emp))

        sweep_rows: list[dict[str, Any]] = []
        best_elig_lam = 1.0
        best_elig_row: dict[str, Any] | None = None
        best_elig_oof: np.ndarray | None = None

        for lam in LAMBDA_ID_GRID:
            if abs(lam - 1.0) < 1e-9:
                m_lam = before_m
                oof_lam = oof_after_T
            else:
                oof_lam = oof_after_T.copy()
                for va_r, k_emp in fold_emp:
                    k_lam = shrink_pit_knots(k_emp, lam)
                    cdf = np.cumsum(oof_after_T[va_r], axis=1)
                    cdf[:, -1] = 1.0
                    cdf_full = np.concatenate([np.zeros((len(va_r), 1), dtype=np.float64), cdf], axis=1)
                    warped = np.interp(cdf_full, knots_x, k_lam)
                    warped[:, 0] = 0.0
                    warped[:, -1] = 1.0
                    pn = np.maximum(np.diff(warped, axis=1), 0.0)
                    oof_lam[va_r] = pn / np.maximum(np.sum(pn, axis=1, keepdims=True), 1e-12)
                m_lam = _reg_metrics(oof_lam, r)

            cov_fix = before_m["p90_cov_gap"] - m_lam["p90_cov_gap"]
            ll_ok = m_lam["logloss"] <= before_m["logloss"] + 0.002
            crps_strict = m_lam["crps_min"] < before_m["crps_min"] - 1e-5
            crps_cov_gate = (m_lam["crps_min"] <= before_m["crps_min"] + 0.0002 + 1e-9) and (cov_fix >= 0.01)
            eligible = bool(ll_ok and (abs(lam - 1.0) < 1e-9 or crps_strict or crps_cov_gate))
            row = {"lambda_id": lam, "eligible": eligible, "cov90_gap_reduction": round(cov_fix, 4), **m_lam}
            sweep_rows.append(row)
            if eligible and lam < 1.0 - 1e-9:
                if best_elig_row is None or (m_lam["crps_min"], m_lam["p90_cov_gap"]) < (
                    best_elig_row["crps_min"],
                    best_elig_row["p90_cov_gap"],
                ):
                    best_elig_row = row
                    best_elig_lam = float(lam)
                    best_elig_oof = oof_lam

        if best_elig_row is not None and best_elig_oof is not None:
            apply_pit_by_regime[r] = True
            k_full = fit_smoothed_pit_map_64(u_pit_all[mr], n_bins=64)
            knots_by_regime[r] = shrink_pit_knots(k_full, best_elig_lam)
            oof_final[mr] = best_elig_oof[mr]
        else:
            apply_pit_by_regime[r] = False
            knots_by_regime[r] = knots_id.copy()

        pit_report[rname] = {
            "apply_pit": apply_pit_by_regime[r],
            "selected_lambda_id": best_elig_lam if apply_pit_by_regime[r] else 1.0,
            "before_pit_oof": before_m,
            "after_pit_oof": _reg_metrics(oof_final, r),
            "sweep": sweep_rows,
        }

    final_oof_metrics = eval_pmf_detailed(oof_final, y_delay_nc, y_bin_nc, is_reg_nc, h_arr_nc)
    return {
        "cv_mode": cv_mode,
        "temp_by_regime": temp_by_regime,
        "apply_pit_by_regime": apply_pit_by_regime,
        "knots_by_regime": knots_by_regime,
        "temp_report": temp_report,
        "pit_report": pit_report,
        "final_oof_metrics": final_oof_metrics,
        "oof_pmf_final_nc": oof_final,
    }


# ---------------------------------------------------------------------------
# 4. Cancel Meta-Stacker (GroupKFold(service_date, k=5) on Val)
# ---------------------------------------------------------------------------


def _build_cancel_feature_matrix(
    cancel_logits_list: list[np.ndarray],
    active_indices: list[int],
    reg_feats: dict[str, np.ndarray] | None,
    include_regime: bool,
) -> np.ndarray:
    cols = [np.clip(np.asarray(cancel_logits_list[i], dtype=np.float64), -15.0, 15.0) for i in active_indices]
    if include_regime and reg_feats is not None:
        h_clamped = np.clip(reg_feats["h_arr_min"].astype(np.float64), 0.0, 210.0)
        cols.extend(
            [
                reg_feats["is_regional"].astype(np.float64),
                reg_feats["has_obs_upstream"].astype(np.float64),
                np.log1p(h_clamped) / math.log1p(210.0),
            ]
        )
    return np.column_stack(cols)


def fit_val_cancel_meta_stacker(
    specs: list[Iter8Component],
    val_cancel_logits: list[np.ndarray],
    val_reg_feats: dict[str, np.ndarray],
    y_canceled_val: np.ndarray,
    val_dates: np.ndarray,
) -> dict[str, Any]:
    """Train & compare logistic cancel meta-stacker feature sets, C, and raw/Platt/Isotonic on Val GroupKFold."""
    y_i = np.asarray(y_canceled_val, dtype=np.int32)
    raw_cols = [np.clip(np.asarray(c, dtype=np.float64), -15.0, 15.0) for c in val_cancel_logits]

    # Deduplicate identical cancel logits (e.g. iter5 == iter6)
    dedup_indices: list[int] = []
    for idx, col in enumerate(raw_cols):
        if not any(np.max(np.abs(col - raw_cols[p])) < 1e-4 for p in dedup_indices):
            dedup_indices.append(idx)

    dedup_names = [specs[i].name for i in dedup_indices]
    single_metrics: dict[str, dict[str, float]] = {}
    for idx, sp in enumerate(specs):
        p_s = _sigmoid_np(raw_cols[idx])
        single_metrics[sp.name] = {
            "brier": round(float(brier_score_loss(y_i, p_s)), 6),
            "logloss": round(float(log_loss(y_i, np.clip(p_s, 1e-6, 1.0 - 1e-6))), 6),
            "ece_10bin": round(ece_10bin(y_i, p_s), 6),
            "roc_auc": round(float(roc_auc_score(y_i, p_s)) if len(np.unique(y_i)) > 1 else 0.5, 5),
        }

    if len(np.unique(y_i)) < 2:
        p_const = np.full(len(y_i), max(1e-5, float(np.mean(y_i))), dtype=np.float64)
        return {
            "cv_mode": "constant_single_class",
            "selected_feature_set": "logits_all",
            "include_regime": False,
            "active_indices": dedup_indices,
            "active_components": dedup_names,
            "selected_C": 1.0,
            "calibrator_method": "raw",
            "calibrator": None,
            "stacker": None,
            "intercept": -4.0,
            "coefficients": {n: 0.0 for n in dedup_names},
            "single_model_val_metrics": single_metrics,
            "feature_set_ablation": {},
            "calibrator_comparison": {},
            "oof_val_metrics": {"brier": 0.0, "logloss": 0.0, "ece_10bin": 0.0, "roc_auc": 0.5},
            "val_p_cancel": p_const,
        }

    folds, cv_mode = _make_group_folds(val_dates, len(y_i))

    # Candidate feature sets: (name, active_indices, include_regime)
    no2_indices = [i for i in dedup_indices if specs[i].name != "iter2"]
    cand_sets: list[tuple[str, list[int], bool]] = [("logits_all", dedup_indices, False)]
    if no2_indices and len(no2_indices) != len(dedup_indices):
        cand_sets.append(("logits_no_iter2", no2_indices, False))
    cand_sets.append(("logits_all_plus_regime", dedup_indices, True))
    if no2_indices and len(no2_indices) != len(dedup_indices):
        cand_sets.append(("logits_no_iter2_plus_regime", no2_indices, True))

    fs_ablation: dict[str, Any] = {}
    best_cfg: dict[str, Any] | None = None

    for fs_name, act_idx, inc_reg in cand_sets:
        X = _build_cancel_feature_matrix(raw_cols, act_idx, val_reg_feats, inc_reg)
        best_c_fs = 1.0
        best_oof_fs: np.ndarray | None = None
        best_key_fs = (999.0, 999.0)
        c_rows = []
        for c_val in CANCEL_C_GRID:
            oof_p = np.empty(len(y_i), dtype=np.float64)
            for tr_idx, va_idx in folds:
                if len(np.unique(y_i[tr_idx])) < 2:
                    oof_p[va_idx] = float(np.mean(y_i[tr_idx]))
                    continue
                lr = _make_logreg(c_val)
                lr.fit(X[tr_idx], y_i[tr_idx])
                oof_p[va_idx] = lr.predict_proba(X[va_idx])[:, 1]
            br = float(brier_score_loss(y_i, oof_p))
            ll = float(log_loss(y_i, np.clip(oof_p, 1e-6, 1.0 - 1e-6)))
            ece = ece_10bin(y_i, oof_p)
            auc = float(roc_auc_score(y_i, oof_p))
            c_rows.append(
                {
                    "C": c_val,
                    "brier": round(br, 6),
                    "logloss": round(ll, 6),
                    "ece_10bin": round(ece, 6),
                    "roc_auc": round(auc, 5),
                }
            )
            key = (round(br, 6), round(ll, 6))
            if key < best_key_fs:
                best_key_fs = key
                best_c_fs = float(c_val)
                best_oof_fs = oof_p

        assert best_oof_fs is not None
        br_fs = float(brier_score_loss(y_i, best_oof_fs))
        ll_fs = float(log_loss(y_i, np.clip(best_oof_fs, 1e-6, 1.0 - 1e-6)))
        fs_ablation[fs_name] = {
            "active_components": [specs[i].name for i in act_idx],
            "include_regime": inc_reg,
            "best_C": best_c_fs,
            "brier": round(br_fs, 6),
            "logloss": round(ll_fs, 6),
            "ece_10bin": round(ece_10bin(y_i, best_oof_fs), 6),
            "roc_auc": round(float(roc_auc_score(y_i, best_oof_fs)), 5),
            "c_sweep": c_rows,
        }
        if best_cfg is None or (round(br_fs, 6), round(ll_fs, 6)) < (
            round(best_cfg["brier"], 6),
            round(best_cfg["logloss"], 6),
        ):
            best_cfg = {
                "fs_name": fs_name,
                "act_idx": act_idx,
                "inc_reg": inc_reg,
                "C": best_c_fs,
                "brier": br_fs,
                "logloss": ll_fs,
                "oof_raw": best_oof_fs,
                "X": X,
            }

    assert best_cfg is not None
    oof_raw = best_cfg["oof_raw"]

    # Nested OOF comparison: raw vs Platt vs Isotonic on oof_raw
    oof_platt = np.empty_like(oof_raw)
    oof_iso = np.empty_like(oof_raw)
    x_raw_lgt = _logit_np(oof_raw)[:, None]
    for tr_idx, va_idx in folds:
        if len(np.unique(y_i[tr_idx])) < 2:
            oof_platt[va_idx] = oof_raw[va_idx]
            oof_iso[va_idx] = oof_raw[va_idx]
            continue
        lp = _make_logreg(1e6)
        lp.fit(x_raw_lgt[tr_idx], y_i[tr_idx])
        oof_platt[va_idx] = lp.predict_proba(x_raw_lgt[va_idx])[:, 1]

        iso = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
        iso.fit(oof_raw[tr_idx], y_i[tr_idx])
        oof_iso[va_idx] = iso.predict(oof_raw[va_idx])

    cal_cands = {"raw": oof_raw, "platt": oof_platt, "isotonic": oof_iso}
    cal_comp: dict[str, dict[str, float]] = {}
    for mname, probs in cal_cands.items():
        cal_comp[mname] = {
            "brier": round(float(brier_score_loss(y_i, probs)), 6),
            "logloss": round(float(log_loss(y_i, np.clip(probs, 1e-6, 1.0 - 1e-6))), 6),
            "ece_10bin": round(ece_10bin(y_i, probs), 6),
            "roc_auc": round(float(roc_auc_score(y_i, probs)), 5),
        }

    raw_br = cal_comp["raw"]["brier"]
    raw_auc = cal_comp["raw"]["roc_auc"]
    eligible_cal = [
        k
        for k, m in cal_comp.items()
        if not (k == "isotonic" and (m["brier"] > raw_br or m["roc_auc"] < raw_auc - 1e-3))
    ]
    best_cal_method = min(eligible_cal, key=lambda k: (round(cal_comp[k]["brier"], 6), cal_comp[k]["logloss"]))
    best_oof_final = cal_cands[best_cal_method]

    # Refit final stacker + optional calibrator on full Val
    stacker = _make_logreg(best_cfg["C"])
    stacker.fit(best_cfg["X"], y_i)
    p_stack_full = np.clip(stacker.predict_proba(best_cfg["X"])[:, 1], 1e-6, 1.0 - 1e-6)

    calibrator: Any = None
    if best_cal_method == "platt":
        calibrator = _make_logreg(1e6)
        calibrator.fit(_logit_np(p_stack_full)[:, None], y_i)
        p_val_final = np.clip(calibrator.predict_proba(_logit_np(p_stack_full)[:, None])[:, 1], 1e-6, 1.0 - 1e-6)
    elif best_cal_method == "isotonic":
        calibrator = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
        calibrator.fit(p_stack_full, y_i)
        p_val_final = np.clip(calibrator.predict(p_stack_full), 1e-6, 1.0 - 1e-6)
    else:
        p_val_final = p_stack_full

    feat_names = [specs[i].name for i in best_cfg["act_idx"]]
    if best_cfg["inc_reg"]:
        feat_names.extend(["is_regional", "has_obs_upstream", "norm_log1p_h"])
    coefs = {nm: round(float(w), 5) for nm, w in zip(feat_names, stacker.coef_[0])}

    return {
        "cv_mode": cv_mode,
        "selected_feature_set": best_cfg["fs_name"],
        "include_regime": best_cfg["inc_reg"],
        "active_indices": best_cfg["act_idx"],
        "active_components": [specs[i].name for i in best_cfg["act_idx"]],
        "selected_C": best_cfg["C"],
        "calibrator_method": best_cal_method,
        "calibrator": calibrator,
        "stacker": stacker,
        "intercept": round(float(stacker.intercept_[0]), 5),
        "coefficients": coefs,
        "single_model_val_metrics": single_metrics,
        "feature_set_ablation": fs_ablation,
        "calibrator_comparison": cal_comp,
        "oof_val_metrics": cal_comp[best_cal_method],
        "val_p_cancel": p_val_final,
    }


def apply_cancel_meta_stacker(
    stacker: LogisticRegression | None,
    calibrator_method: str,
    calibrator: Any,
    cancel_logits_list: list[np.ndarray],
    active_indices: list[int],
    reg_feats: dict[str, np.ndarray] | None,
    include_regime: bool,
) -> np.ndarray:
    X = _build_cancel_feature_matrix(cancel_logits_list, active_indices, reg_feats, include_regime)
    if stacker is None:
        return np.clip(_sigmoid_np(np.mean(X[:, : len(active_indices)], axis=1)), 1e-6, 1.0 - 1e-6)
    p_raw = np.clip(stacker.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
    if calibrator_method == "platt" and calibrator is not None:
        return np.clip(calibrator.predict_proba(_logit_np(p_raw)[:, None])[:, 1], 1e-6, 1.0 - 1e-6)
    if calibrator_method == "isotonic" and calibrator is not None:
        return np.clip(calibrator.predict(p_raw), 1e-6, 1.0 - 1e-6)
    return p_raw


# ---------------------------------------------------------------------------
# 5. Core Orchestrator (Shared by Full Run & Smoke Test)
# ---------------------------------------------------------------------------


def run_iter8_pipeline(
    *,
    models_dir: Path,
    out_dir: Path,
    results_path: Path,
    feature_files: dict[str, Path],
    snapshot_files: dict[str, Path],
    eval_ds: EvalDatasets | None,
    baseline_json_path: Path,
    mc_draws: int = 4000,
    min_bucket_rows: int = 500,
    nll_weight: float = 0.05,
    reg_l2: float = 2e-3,
    seed: int = 42,
    save_preds: bool = True,
) -> dict[str, Any]:
    import torch

    t_all = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    specs, factor_files = discover_iter8_components(models_dir)
    print(f"[iter8] Discovered {len(specs)} aligned models: {[(s.name, s.source_dir) for s in specs]}", flush=True)
    print(f"[iter8] Device={device} | mc_draws={mc_draws} | reg_l2={reg_l2} | nll_weight={nll_weight}", flush=True)

    # 1. Load Val targets, dates, regime features, and Val logits
    snap_val = pq.read_table(snapshot_files["val"], columns=["y_delay_min", "y_canceled", "service_date"])
    y_delay_val = np.nan_to_num(snap_val["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float64), nan=0.0)
    y_canceled_val = snap_val["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
    val_dates = snap_val["service_date"].to_pandas().astype(str).to_numpy()
    n_val = len(y_delay_val)
    nc_val = y_canceled_val == 0
    global_nc_indices = np.where(nc_val)[0]

    val_reg_feats = load_split_regime_features("val", feature_files=feature_files)
    assert len(val_reg_feats["h_arr_min"]) == n_val, "Val feature/snapshot row count mismatch"
    val_reg_feats_nc = {k: v[nc_val] for k, v in val_reg_feats.items()}
    y_delay_nc = y_delay_val[nc_val]
    y_bin_nc = delay_to_bin(y_delay_nc)
    dates_nc = val_dates[nc_val]

    val_delay_logits = [np.load(sp.delay_files["val"]) for sp in specs]
    for sp, arr in zip(specs, val_delay_logits):
        if not np.all(np.isfinite(arr)):
            raise AssertionError(f"{sp.name}.val delay logits contain NaN/Inf")

    # 2. Nested Val 5-fold GroupKFold Strategy & Model Selection
    t_blend = time.time()
    sel_res = select_blend_strategy_oof(
        specs=specs,
        val_delay_logits=val_delay_logits,
        val_reg_feats_nc=val_reg_feats_nc,
        y_delay_nc=y_delay_nc,
        y_bin_nc=y_bin_nc,
        dates_nc=dates_nc,
        nc_mask=nc_val,
        reg_l2=reg_l2,
        nll_weight=nll_weight,
        min_bucket_rows=min_bucket_rows,
    )
    blend_mode = sel_res["selected_mode"]
    strat_level = sel_res["selected_level"]
    active_indices = sel_res["active_indices"]
    active_specs = [specs[i] for i in active_indices]
    weights_by_key = sel_res["weights_by_key"]

    print(
        f"[iter8][Val GroupKFold] mode={blend_mode} level={strat_level} use_iter2={sel_res['use_iter2']} "
        f"h150_floor={sel_res['selected_h150_floor']} | OOF CRPS={sel_res['oof_selected_metrics']['crps_min']:.5f} "
        f"(FV={sel_res['oof_selected_metrics']['fv_crps']:.5f}, RV={sel_res['oof_selected_metrics']['rv_crps']:.5f}, "
        f"LL={sel_res['oof_selected_metrics']['logloss']:.5f}) ({time.time() - t_blend:.2f}s, rss={_peak_rss_gib():.2f} GiB)",
        flush=True,
    )
    for lvl in ("S0", "S1", "S2", "S3"):
        m = sel_res["linear_pmf_oof_ablation"][lvl]
        print(
            f"    [linear_pmf {lvl}] CRPS={m['crps_min']:.5f} (FV={m['fv_crps']:.5f}, RV={m['rv_crps']:.5f}, LL={m['logloss']:.5f})",
            flush=True,
        )
    for lvl, m in sel_res["logit_pool_oof_ablation"].items():
        print(
            f"    [logit_pool {lvl}] CRPS={m['crps_min']:.5f} (FV={m['fv_crps']:.5f}, RV={m['rv_crps']:.5f}, LL={m['logloss']:.5f})",
            flush=True,
        )
    for k_i in range(strat_num_buckets(strat_level)):
        w_str = ", ".join(f"{s.name}:{w:.3f}" for s, w in zip(active_specs, weights_by_key[k_i]))
        print(f"    [{strat_key_label(strat_level, k_i):<18s}] -> {w_str}", flush=True)

    # 3. Regime-Separate Temperature & Conformal PIT Calibration (Val GroupKFold)
    t_cal = time.time()
    cal_res = calibrate_regime_temp_and_pit_oof(
        oof_blend_nc=sel_res["oof_pmf_nc"],
        y_delay_nc=y_delay_nc,
        y_bin_nc=y_bin_nc,
        is_reg_nc=val_reg_feats_nc["is_regional"],
        dates_nc=dates_nc,
        global_nc_indices=global_nc_indices,
        h_arr_nc=val_reg_feats_nc["h_arr_min"],
        seed=20261119,
    )
    temp_by_regime = cal_res["temp_by_regime"]
    apply_pit_by_regime = cal_res["apply_pit_by_regime"]
    knots_by_regime = cal_res["knots_by_regime"]
    print(
        f"[iter8][Cal/PIT][Val GroupKFold] T=(FV:{temp_by_regime[0]:.2f}, RV:{temp_by_regime[1]:.2f}) | "
        f"PIT=(FV:{apply_pit_by_regime[0]}@{cal_res['pit_report']['FV']['selected_lambda_id']}, "
        f"RV:{apply_pit_by_regime[1]}@{cal_res['pit_report']['RV']['selected_lambda_id']}) | "
        f"OOF CRPS={cal_res['final_oof_metrics']['crps_min']:.5f} "
        f"FV_Cov90={cal_res['final_oof_metrics']['fv_cov_le_q90']:.4f} "
        f"RV_Cov90={cal_res['final_oof_metrics']['rv_cov_le_q90']:.4f} ({time.time() - t_cal:.2f}s)",
        flush=True,
    )

    del sel_res["oof_pmf_nc"], cal_res["oof_pmf_final_nc"]
    gc.collect()

    # Compute calibrated full-Val PMF using final refitted weights & calibrator, then free val_delay_logits
    active_val_logits = [val_delay_logits[i] for i in active_indices]
    val_pmf_all = apply_stratified_blend(
        active_val_logits, val_reg_feats, strat_level, blend_mode, weights_by_key
    )
    val_pmf_all = apply_regime_temp_and_pit(
        val_pmf_all, val_reg_feats["is_regional"], temp_by_regime, apply_pit_by_regime, knots_by_regime
    )
    del val_delay_logits, active_val_logits
    gc.collect()

    # 4. Cancel Meta-Stacker (5-fold GroupKFold on Val)
    t_can = time.time()
    val_cancel_logits = [np.load(sp.cancel_files["val"]) for sp in specs]
    for sp, arr in zip(specs, val_cancel_logits):
        if not np.all(np.isfinite(arr)):
            raise AssertionError(f"{sp.name}.val cancel logits contain NaN/Inf")
    can_res = fit_val_cancel_meta_stacker(
        specs=specs,
        val_cancel_logits=val_cancel_logits,
        val_reg_feats=val_reg_feats,
        y_canceled_val=y_canceled_val,
        val_dates=val_dates,
    )
    val_pcan_all = can_res["val_p_cancel"]
    del val_cancel_logits
    gc.collect()
    print(
        f"[iter8][Cancel][Val GroupKFold] fs={can_res['selected_feature_set']} C={can_res['selected_C']} "
        f"cal={can_res['calibrator_method']} | OOF Brier={can_res['oof_val_metrics']['brier']:.6f} "
        f"LL={can_res['oof_val_metrics']['logloss']:.6f} AUC={can_res['oof_val_metrics']['roc_auc']:.5f} "
        f"ECE={can_res['oof_val_metrics']['ece_10bin']:.6f} | coefs={can_res['coefficients']} ({time.time() - t_can:.2f}s)",
        flush=True,
    )

    # 5. Exact Discrete Inverse-CDF 16-Factor Copula alpha(h) Tuning on Val
    t_cop_val = time.time()
    val_tr_pairs = build_val_transfer_pairs_from_snapshots(
        snapshot_files["val"], min_buf_min=4.0, max_buf_min=35.0, min_transfer_min=6.0, max_pairs_per_bucket=50_000
    )
    val_L_raw = np.load(factor_files["val"]).astype(np.float32)
    assert val_L_raw.shape == (n_val, 16)
    alpha_by_h, copula_val_report = tune_horizon_copula_alpha_on_val(
        val_pmf=val_pmf_all.astype(np.float32),
        val_pcan=val_pcan_all,
        val_L=val_L_raw,
        val_tr_pairs=val_tr_pairs,
        device=device,
        n_draws=mc_draws,
        seed=seed,
    )
    val_L_scaled = scale_factor_L_by_horizon(val_L_raw, val_reg_feats["h_arr_min"], alpha_by_h, max_norm=0.98)
    del val_L_raw

    u_v, v_v = val_tr_pairs["u_row"], val_tr_pairs["v_row"]
    val_p_cop = compute_discrete_copula_transfer_probs_mc(
        val_pmf_all[u_v], val_pcan_all[u_v], val_L_scaled[u_v],
        val_pmf_all[v_v], val_pcan_all[v_v], val_L_scaled[v_v],
        val_tr_pairs["sched_buf"], val_tr_pairs["min_tr"],
        device=device, n_draws=mc_draws, chunk_size=8192, seed=seed,
    )
    val_tr_brier_cop = float(np.mean((val_p_cop - val_tr_pairs["caught"]) ** 2))
    val_tr_ece_cop = ece_10bin(val_tr_pairs["caught"], val_p_cop)
    val_tr_auc_cop = roc_auc_score_fast(val_tr_pairs["caught"], val_p_cop)
    copula_val_report["calibrated_overall"] = {
        "brier": round(val_tr_brier_cop, 6),
        "ece_10bin": round(val_tr_ece_cop, 6),
        "roc_auc": round(val_tr_auc_cop, 5),
    }

    val_chains = build_val_multileg_chains_from_snapshots(snapshot_files["val"], min_transfer_min=6.0, max_chains=4000)
    val_chain_res = evaluate_val_multileg_joint_mc(
        val_chains, val_pmf_all.astype(np.float32), val_pcan_all, val_L_scaled,
        device=device, n_draws=mc_draws, seed=seed,
    )
    copula_val_report["val_3leg_joint_mc"] = val_chain_res
    print(
        f"[iter8][Copula][Val] alpha(h)={alpha_by_h} | parity_diff={copula_val_report['alpha0_parity_check']['abs_diff']:.6f} | "
        f"TrBrier(indep/cop)={copula_val_report['indep_overall']['brier']:.6f}/{val_tr_brier_cop:.6f} | "
        f"3leg(indep/joint)={val_chain_res.get('indep_brier', 0):.6f}/{val_chain_res.get('joint_mc_brier', 0):.6f} "
        f"({time.time() - t_cop_val:.2f}s, rss={_peak_rss_gib():.2f} GiB)",
        flush=True,
    )

    preds_manifest: dict[str, Any] = {}
    preds_dir = out_dir / "preds"
    if save_preds:
        preds_dir.mkdir(parents=True, exist_ok=True)
        val_dl_f16 = np.clip(np.log(np.clip(val_pmf_all, 1e-12, 1.0)), -25.0, 0.0).astype(np.float16)
        val_cl_f16 = np.clip(_logit_np(val_pcan_all), -15.0, 15.0).astype(np.float16)
        val_l_f16 = val_L_scaled.astype(np.float16)
        np.save(preds_dir / "val_delay_logits.npy", val_dl_f16)
        np.save(preds_dir / "val_cancel_logits.npy", val_cl_f16)
        np.save(preds_dir / "val_factor_L.npy", val_l_f16)
        preds_manifest["val"] = {
            "delay_file": "val_delay_logits.npy",
            "delay_shape": list(val_dl_f16.shape),
            "cancel_file": "val_cancel_logits.npy",
            "cancel_shape": list(val_cl_f16.shape),
            "factor_file": "val_factor_L.npy",
            "factor_shape": list(val_l_f16.shape),
            "dtype": "float16",
        }
        del val_dl_f16, val_cl_f16, val_l_f16

    del val_pmf_all, val_pcan_all, val_L_scaled, val_tr_pairs, val_chains, val_reg_feats, val_reg_feats_nc
    gc.collect()

    # 6. Helper for Streaming Split Inference & Float16 Export
    def _predict_split(prefix: str, expected_rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        reg_feats = load_split_regime_features(prefix, feature_files=feature_files)
        assert len(reg_feats["h_arr_min"]) == expected_rows, f"{prefix} feature rows != {expected_rows}"

        d_active = [np.load(sp.delay_files[prefix]) for sp in active_specs]
        for sp, arr in zip(active_specs, d_active):
            assert arr.shape == (expected_rows, NUM_BINS) and np.all(np.isfinite(arr))
        pmf = apply_stratified_blend(d_active, reg_feats, strat_level, blend_mode, weights_by_key)
        del d_active
        pmf = apply_regime_temp_and_pit(
            pmf, reg_feats["is_regional"], temp_by_regime, apply_pit_by_regime, knots_by_regime
        )

        c_all = [np.load(sp.cancel_files[prefix]) for sp in specs]
        for sp, arr in zip(specs, c_all):
            assert arr.shape == (expected_rows,) and np.all(np.isfinite(arr))
        p_can = apply_cancel_meta_stacker(
            can_res["stacker"],
            can_res["calibrator_method"],
            can_res["calibrator"],
            c_all,
            can_res["active_indices"],
            reg_feats,
            can_res["include_regime"],
        )
        del c_all

        L_raw = np.load(factor_files[prefix]).astype(np.float32)
        assert L_raw.shape == (expected_rows, 16) and np.all(np.isfinite(L_raw))
        L_scaled = scale_factor_L_by_horizon(L_raw, reg_feats["h_arr_min"], alpha_by_h, max_norm=0.98)
        del L_raw, reg_feats

        if save_preds:
            preds_dir.mkdir(parents=True, exist_ok=True)
            dl_f16 = np.clip(np.log(np.clip(pmf, 1e-12, 1.0)), -25.0, 0.0).astype(np.float16)
            cl_f16 = np.clip(_logit_np(p_can), -15.0, 15.0).astype(np.float16)
            l_f16 = L_scaled.astype(np.float16)
            assert np.all(np.isfinite(dl_f16)) and np.all(np.isfinite(cl_f16)) and np.all(np.isfinite(l_f16))
            np.save(preds_dir / f"{prefix}_delay_logits.npy", dl_f16)
            np.save(preds_dir / f"{prefix}_cancel_logits.npy", cl_f16)
            np.save(preds_dir / f"{prefix}_factor_L.npy", l_f16)
            preds_manifest[prefix] = {
                "delay_file": f"{prefix}_delay_logits.npy",
                "delay_shape": list(dl_f16.shape),
                "cancel_file": f"{prefix}_cancel_logits.npy",
                "cancel_shape": list(cl_f16.shape),
                "factor_file": f"{prefix}_factor_L.npy",
                "factor_shape": list(l_f16.shape),
                "dtype": "float16",
            }
            del dl_f16, cl_f16, l_f16
        gc.collect()
        return pmf, p_can, L_scaled

    # 7. Save Val-Only Config & Cancel Stacker Before Held-Out Evaluation
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "cancel_stacker.pkl").open("wb") as f:
        pickle.dump(
            {
                "component_names": [s.name for s in specs],
                "selected_feature_set": can_res["selected_feature_set"],
                "include_regime": can_res["include_regime"],
                "active_indices": can_res["active_indices"],
                "active_components": can_res["active_components"],
                "selected_C": can_res["selected_C"],
                "calibrator_method": can_res["calibrator_method"],
                "calibrator": can_res["calibrator"],
                "stacker": can_res["stacker"],
            },
            f,
        )

    ensemble_cfg = {
        "component_models": [{"name": s.name, "source": s.source_dir} for s in specs],
        "active_components": [s.name for s in active_specs],
        "use_iter2": sel_res["use_iter2"],
        "blend_mode": blend_mode,
        "stratification_level": strat_level,
        "reg_l2": reg_l2,
        "nll_weight": nll_weight,
        "min_bucket_rows": min_bucket_rows,
        "selected_h150_floor": sel_res["selected_h150_floor"],
        "weights_by_bucket": {
            strat_key_label(strat_level, k): {s.name: round(float(w), 6) for s, w in zip(active_specs, weights_by_key[k])}
            for k in range(strat_num_buckets(strat_level))
        },
        "temperature_by_regime": {"FV": temp_by_regime[0], "RV": temp_by_regime[1]},
        "pit_calibration": {
            "apply_by_regime": {"FV": apply_pit_by_regime[0], "RV": apply_pit_by_regime[1]},
            "selected_lambda_id": {
                "FV": cal_res["pit_report"]["FV"]["selected_lambda_id"],
                "RV": cal_res["pit_report"]["RV"]["selected_lambda_id"],
            },
            "knots_by_regime": {
                "FV": [round(float(x), 6) for x in knots_by_regime[0]],
                "RV": [round(float(x), 6) for x in knots_by_regime[1]],
            },
        },
        "cancel_stacker": {
            "cv_mode": can_res["cv_mode"],
            "selected_feature_set": can_res["selected_feature_set"],
            "include_regime": can_res["include_regime"],
            "active_components": can_res["active_components"],
            "selected_C": can_res["selected_C"],
            "calibrator_method": can_res["calibrator_method"],
            "intercept": can_res["intercept"],
            "coefficients": can_res["coefficients"],
        },
        "copula_alpha_by_horizon": alpha_by_h,
    }
    with (out_dir / "ensemble_config.json").open("w", encoding="utf-8") as f:
        json.dump(ensemble_cfg, f, indent=2)

    val_metrics = {
        "n_val_total": int(n_val),
        "n_val_noncanceled": int(nc_val.sum()),
        "blend_selection": {
            "cv_mode": sel_res["cv_mode"],
            "single_model_val_metrics": sel_res["single_model_val_metrics"],
            "linear_pmf_oof_ablation": sel_res["linear_pmf_oof_ablation"],
            "logit_pool_oof_ablation": sel_res["logit_pool_oof_ablation"],
            "iter2_oof_ablation": sel_res["iter2_oof_ablation"],
            "h150_guard_oof_ablation": sel_res["h150_guard_oof_ablation"],
            "oof_selected_metrics": sel_res["oof_selected_metrics"],
        },
        "temp_and_pit_calibration": {
            "cv_mode": cal_res["cv_mode"],
            "temp_report": cal_res["temp_report"],
            "pit_report": cal_res["pit_report"],
            "final_oof_metrics": cal_res["final_oof_metrics"],
        },
        "cancel_calibration": {
            k: v for k, v in can_res.items() if k not in ("stacker", "calibrator", "val_p_cancel")
        },
        "copula_val_calibration": copula_val_report,
    }

    # 8. Held-Out Split Inference + Evaluation (Indep + Exact Discrete 16-Factor Copula)
    if eval_ds is None:
        eval_con = duckdb.connect(config={"memory_limit": "2500MB", "threads": "4"})
        try:
            eval_ds = load_aligned_eval_datasets(con=eval_con)
        finally:
            eval_con.close()
        gc.collect()

    t_eval = time.time()
    pmf_test, pcan_test, _ = _predict_split("test", len(eval_ds.snapshots_test))
    test_bundle = make_pmf_bundle(pmf_test, pcan_test, centers=BIN_CENTERS)
    del pmf_test, pcan_test
    gc.collect()

    pmf_ko, pcan_ko, _ = _predict_split("knockon_slice_test", len(eval_ds.knockon_test))
    ko_bundle = make_pmf_bundle(pmf_ko, pcan_ko, centers=BIN_CENTERS)
    del pmf_ko, pcan_ko
    gc.collect()

    pmf_tr_a, pcan_tr_a, L_tr_a = _predict_split("transfers_test_A", len(eval_ds.transfers_test))
    pmf_tr_b, pcan_tr_b, L_tr_b = _predict_split("transfers_test_B", len(eval_ds.transfers_test))
    tr_a_bundle = make_pmf_bundle(pmf_tr_a, pcan_tr_a, centers=BIN_CENTERS)
    tr_b_bundle = make_pmf_bundle(pmf_tr_b, pcan_tr_b, centers=BIN_CENTERS)

    pmf_sr_arr, pcan_sr_arr, L_sr_arr = _predict_split("sample_routes_test", len(eval_ds.sample_routes_test))
    pmf_sr_dep, pcan_sr_dep, L_sr_dep = _predict_split("sample_routes_test_dep", len(eval_ds.sample_routes_test))
    sr_arr_bundle = make_pmf_bundle(pmf_sr_arr, pcan_sr_arr, centers=BIN_CENTERS)
    sr_dep_bundle = make_pmf_bundle(pmf_sr_dep, pcan_sr_dep, centers=BIN_CENTERS)
    pred_s = round(time.time() - t_eval, 2)

    if save_preds:
        with (preds_dir / "preds_manifest.json").open("w", encoding="utf-8") as f:
            json.dump(preds_manifest, f, indent=2)

    extra_meta = {
        "ensemble_components": [s.name for s in specs],
        "active_components": [s.name for s in active_specs],
        "blend_mode": blend_mode,
        "stratification_level": strat_level,
        "use_iter2": sel_res["use_iter2"],
        "temperature_by_regime": {"FV": temp_by_regime[0], "RV": temp_by_regime[1]},
        "apply_pit_by_regime": {"FV": apply_pit_by_regime[0], "RV": apply_pit_by_regime[1]},
        "cancel_stacker_fs": can_res["selected_feature_set"],
        "cancel_stacker_C": can_res["selected_C"],
        "cancel_stacker_calibrator": can_res["calibrator_method"],
        "copula_alpha_by_horizon": alpha_by_h,
        "eval_predict_seconds": pred_s,
    }

    indep_payload = score_and_save_model(
        name="iter8_superensemble_indep",
        test_bundle=test_bundle,
        ko_bundle=ko_bundle,
        tr_A_bundle=tr_a_bundle,
        tr_B_bundle=tr_b_bundle,
        sr_bundle=(sr_arr_bundle, sr_dep_bundle),
        out_path=results_path,
        eval_datasets=eval_ds,
        val_metrics=val_metrics,
        extra_meta=extra_meta,
        baseline_json_path=baseline_json_path,
    )
    del test_bundle, ko_bundle, tr_a_bundle, tr_b_bundle, sr_arr_bundle, sr_dep_bundle
    gc.collect()

    t_cop = time.time()
    tr_df = eval_ds.transfers_test
    tr_buf = tr_df["sched_buffer_min"].to_numpy(dtype=np.float32)
    tr_mtr = tr_df["min_transfer_min"].to_numpy(dtype=np.float32)
    tr_y = tr_df["caught"].to_numpy(dtype=np.float64)
    tr_hb = tr_df["horizon_bucket"].to_numpy()

    p_catch_cop = compute_discrete_copula_transfer_probs_mc(
        pmf_tr_a, pcan_tr_a, L_tr_a,
        pmf_tr_b, pcan_tr_b, L_tr_b,
        tr_buf, tr_mtr,
        device=device, n_draws=mc_draws, chunk_size=8192, seed=seed,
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

    sr_cop_out = evaluate_sample_routes_discrete_copula(
        eval_ds.sample_routes_test,
        pmf_sr_arr, pcan_sr_arr, L_sr_arr,
        pmf_sr_dep, pcan_sr_dep, L_sr_dep,
        device=device, n_draws=mc_draws, seed=seed,
    )
    cop_eval_s = round(time.time() - t_cop, 2)

    indep_tr = indep_payload["results"]["transfers_test"]["overall"]
    cop_tr = cop_tr_res["overall"]
    indep_sr = indep_payload["results"]["sample_routes_test"]
    cop_sr = sr_cop_out["metrics"]

    copula_summary = {
        "model_name": "iter8_superensemble_discrete_copula",
        "mc_draws": mc_draws,
        "alpha_by_horizon": alpha_by_h,
        "eval_seconds": cop_eval_s,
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
            "sr_missed_conn_brier_multileg": round(
                cop_sr["missed_conn_brier_multileg"] - indep_sr["missed_conn_brier_multileg"], 6
            ),
            "sr_missed_conn_brier_joint_multileg": round(
                cop_sr["joint_itinerary_mc"]["missed_conn_brier_multileg"] - indep_sr["missed_conn_brier_multileg"], 6
            ),
        },
    }

    peak_rss = round(_peak_rss_gib(), 2)
    total_s = round(time.time() - t_all, 2)

    indep_payload["ensemble_config"] = ensemble_cfg
    indep_payload["copula_evaluation"] = copula_summary
    indep_payload["meta"]["peak_rss_gib"] = peak_rss
    indep_payload["meta"]["total_seconds"] = total_s
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(indep_payload, f, indent=2, ensure_ascii=False)

    meta_out = {
        **extra_meta,
        "ensemble_config": ensemble_cfg,
        "preds_manifest": preds_manifest,
        "val_metrics": val_metrics,
        "indep_headline": indep_payload["headline"],
        "copula_evaluation": copula_summary,
        "peak_rss_gib": peak_rss,
        "total_seconds": total_s,
    }
    with (out_dir / "model_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)

    fv_crps = indep_payload["results"]["snapshots_test"]["by_service_group"]["long_distance"]["crps_min"]
    rv_crps = indep_payload["results"]["snapshots_test"]["by_service_group"]["regional"]["crps_min"]
    fv_cov90 = indep_payload["results"]["snapshots_test"]["by_service_group"]["long_distance"]["cov_le_q90"]
    rv_cov90 = indep_payload["results"]["snapshots_test"]["by_service_group"]["regional"]["cov_le_q90"]
    print("\n=== ITER 8 SUPER-ENSEMBLE: HELD-OUT SUMMARY ===", flush=True)
    print(
        f"Test Headline | CRPS={indep_payload['headline']['crps_min']:.4f} "
        f"(FV={fv_crps:.4f} Cov90={fv_cov90:.4f}, RV={rv_crps:.4f} Cov90={rv_cov90:.4f}) "
        f"MAE={indep_payload['headline']['mae_min']:.4f} KO_CRPS={indep_payload['headline']['ko_crps_min']:.4f}",
        flush=True,
    )
    print(
        f"Transfers | indep Brier={indep_tr['brier']:.5f} AUC={indep_tr['roc_auc']:.4f} ECE={indep_tr['ece_10bin']:.5f} | "
        f"discrete_copula Brier={cop_tr['brier']:.5f} AUC={cop_tr['roc_auc']:.4f} ECE={cop_tr['ece_10bin']:.5f}",
        flush=True,
    )
    print(
        f"Sample Routes | E2E MAE={cop_sr['e2e_dur_mae_min']:.4f} CRPS={cop_sr['e2e_dur_crps_min']:.4f} | "
        f"joint_mc MissBr(ML)={cop_sr['joint_itinerary_mc']['missed_conn_brier_multileg']:.5f} "
        f"MissAUC(ML)={cop_sr['joint_itinerary_mc']['missed_conn_auc_multileg']:.4f}",
        flush=True,
    )
    print(f"[iter8] Complete in {total_s}s | peak_rss={peak_rss:.2f} GiB -> {results_path}", flush=True)
    return indep_payload


# ---------------------------------------------------------------------------
# Comprehensive Synthetic End-to-End Smoke Test (/tmp/iter8_smoke)
# ---------------------------------------------------------------------------


def run_smoke_test(smoke_root: Path = Path("/tmp/iter8_smoke")) -> dict[str, Any]:
    """Generate synthetic aligned multi-model Val + Test arrays in /tmp/iter8_smoke and test end-to-end."""
    import pyarrow as pa

    t0 = time.time()
    shutil.rmtree(smoke_root, ignore_errors=True)
    smoke_root.mkdir(parents=True, exist_ok=True)
    print(f"[iter8][smoke] Running end-to-end smoke test in {smoke_root}...", flush=True)

    rng = np.random.default_rng(202612)

    # 1. Unit Test: Analytic gradients for Linear PMF & Log-Linear optimizers
    n_u, m_u = 160, 4
    lgt_u = [rng.normal(0.0, 0.8, size=(n_u, NUM_BINS)) for _ in range(m_u)]
    p_u = [_logits_to_probs_f64(x) for x in lgt_u]
    lp_u = [_logits_to_logprobs_f64(x) for x in lgt_u]
    y_u = np.maximum(0.0, rng.normal(5.0, 6.0, size=n_u))
    yb_u = delay_to_bin(y_u)
    idx_u = np.arange(n_u, dtype=np.int64)
    w_prior_u = np.array([0.0, 0.0, 0.0, 1.0])

    w_lin = optimize_linear_pmf_bucket(p_u, idx_u, y_u, yb_u, w_prior=w_prior_u, reg_l2=1e-3, nll_weight=0.05)
    w_lp = optimize_logit_pool_bucket(lp_u, idx_u, y_u, yb_u, w_prior=w_prior_u, reg_l2=1e-3, nll_weight=0.05)
    assert np.all(w_lin >= -1e-9) and np.isclose(w_lin.sum(), 1.0, atol=1e-7)
    assert np.all(w_lp >= -1e-9) and np.isclose(w_lp.sum(), 1.0, atol=1e-7)

    def _lin_loss(w_vec: np.ndarray) -> float:
        pmf_m = sum(w_vec[j] * p_u[j] for j in range(m_u))
        return compute_pmf_crps(pmf_m, y_u) + 0.05 * compute_pmf_logloss(pmf_m, yb_u) + 1e-3 * float(np.sum((w_vec - w_prior_u) ** 2))

    opt_l = _lin_loss(w_lin)
    for j in range(m_u):
        ej = np.zeros(m_u)
        ej[j] = 1.0
        assert opt_l <= _lin_loss(ej) + 1e-6, "Linear PMF optimizer did not beat single component"
    assert opt_l <= _lin_loss(np.full(m_u, 1.0 / m_u)) + 1e-6

    # 2. Unit Test: Regime Temp + PIT lambda=1.0 exact identity
    p_id = apply_regime_temp_and_pit(
        p_u[0],
        np.array([i % 2 for i in range(n_u)], dtype=np.int8),
        {0: 1.0, 1: 1.0},
        {0: False, 1: False},
        {0: np.linspace(0.0, 1.0, 65), 1: np.linspace(0.0, 1.0, 65)},
    )
    assert np.allclose(p_u[0], p_id, atol=1e-12)

    # 3. Synthetic Full Pipeline Fixture
    models_dir = smoke_root / "models"
    out_dir = smoke_root / "models" / "iter8"
    bench_dir = smoke_root / "benchmarks"
    snap_dir = smoke_root / "snapshots"
    feat_dir = smoke_root / "features_v2"
    for d in (models_dir, bench_dir, snap_dir, feat_dir):
        d.mkdir(parents=True, exist_ok=True)

    baseline_json = bench_dir / "phase2_baselines.json"
    with baseline_json.open("w", encoding="utf-8") as f:
        json.dump({"models": {}, "sample_route_case_studies": []}, f)

    def _make_sim(n: int, dates_list: list[str], h_override: np.ndarray | None = None, reg_override: np.ndarray | None = None):
        h_arr = (
            h_override
            if h_override is not None
            else rng.choice([15.0, 50.0, 115.0, 175.0], size=n, p=[0.20, 0.30, 0.25, 0.25]).astype(np.float32)
        )
        is_reg = reg_override if reg_override is not None else (rng.random(n) < 0.70).astype(np.int8)
        has_obs = (rng.random(n) < 0.35).astype(np.int8)
        is_ko = np.where(is_reg == 1, (rng.random(n) < 0.20).astype(np.int8), np.zeros(n, dtype=np.int8))
        z_lat = rng.normal(0.0, 1.0, size=n)
        true_mean = 2.0 + 0.04 * h_arr + 1.5 * (1 - is_reg) + 4.0 * np.maximum(0.0, z_lat)
        y_delay = np.maximum(0.0, true_mean + rng.normal(0.0, 3.0, size=n)).astype(np.float32)
        can_lgt_true = -3.4 + 0.008 * h_arr + 0.6 * z_lat
        y_can = (rng.random(n) < _sigmoid_np(can_lgt_true)).astype(np.int8)
        y_delay[y_can == 1] = np.nan
        dates = rng.choice(dates_list, size=n)
        hb_str = np.where(h_arr < 20.0, "15m", np.where(h_arr < 60.0, "45m", np.where(h_arr < 120.0, "90m", "180m")))
        tcat = np.where(is_reg == 1, "RE", "ICE")
        return {
            "h_arr": h_arr,
            "is_reg": is_reg,
            "has_obs": has_obs,
            "is_ko": is_ko,
            "z_lat": z_lat,
            "true_mean": true_mean,
            "y_delay": y_delay,
            "y_can": y_can,
            "can_lgt_true": can_lgt_true,
            "dates": dates,
            "hb_str": hb_str,
            "tcat": tcat,
        }

    def _gauss_logits(mu: np.ndarray, sig: float) -> np.ndarray:
        c = BIN_CENTERS[None, :]
        lp = -0.5 * ((c - mu[:, None]) / sig) ** 2
        return np.clip(_logits_to_logprobs_f64(lp), -25.0, 0.0).astype(np.float16)

    def _synth_preds(sim: dict[str, Any]) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray]:
        tm = sim["true_mean"]
        h = sim["h_arr"]
        r = sim["is_reg"]
        z = sim["z_lat"]
        clt = sim["can_lgt_true"]
        n = len(tm)

        mu2 = tm + np.where(r == 1, rng.normal(0.0, 1.5, n), rng.normal(1.2, 2.2, n))
        mu5 = tm + np.where(h > 150.0, rng.normal(0.0, 1.2, n), rng.normal(0.5, 1.8, n))
        mu6 = tm + np.where(h > 150.0, rng.normal(0.0, 1.3, n), rng.normal(-0.4, 1.8, n))
        mu7 = tm + np.where(r == 0, rng.normal(0.0, 1.1, n), rng.normal(0.4, 1.6, n))

        # Tight sigma on FV so temperature/PIT calibration activates cleanly
        c5 = np.clip(clt + rng.normal(0.0, 0.30, n), -15, 15).astype(np.float16)
        c7 = np.clip(clt + rng.normal(0.0, 0.25, n) + 0.15 * z, -15, 15).astype(np.float16)
        c2 = np.clip(clt + rng.normal(0.1, 0.45, n), -15, 15).astype(np.float16)

        L = np.zeros((n, 16), dtype=np.float32)
        L[:, 0] = 0.72 * np.tanh(z)
        L[:, 1] = 0.30 * np.where(r == 1, 1.0, -1.0)
        L[:, 2:] = rng.normal(0.0, 0.05, size=(n, 14))
        norms = np.linalg.norm(L, axis=-1, keepdims=True)
        L = (L * np.where(norms > 0.95, 0.95 / np.maximum(norms, 1e-8), 1.0)).astype(np.float16)

        return {
            "iter2": (_gauss_logits(mu2, 2.8), c2),
            "iter5": (_gauss_logits(mu5, 2.5), c5),
            "iter6": (_gauss_logits(mu6, 2.5), c5),  # identical to iter5 cancel (tests dedup!)
            "iter7": (_gauss_logits(mu7, 2.2), c7),
        }, L

    # Build Val with realistic transfer pairs & 3-leg chains inside snapshots_val.parquet
    n_val = 6000
    val_sim = _make_sim(n_val, ["2026-11-19", "2026-11-20", "2026-11-21", "2026-11-22", "2026-11-23"])
    base_ts = np.datetime64("2026-11-20T12:00:00")
    t_now_val = np.repeat(base_ts, n_val)
    # Create 2000 arrival/departure transfer pairs at hub H0 and 500 3-leg chains H0 -> H1 -> H2
    station_keys = np.array([f"ST_{i % 6}" for i in range(n_val)])
    station_keys[:4000] = "HUB_0"
    station_keys[4000:5000] = "HUB_1"
    ride_ids = np.array([f"R_{i}" for i in range(n_val)])
    stop_seqs = np.full(n_val, 5, dtype=np.int32)
    t_arr_val = base_ts + rng.integers(10, 160, size=n_val).astype("timedelta64[m]")
    t_dep_val = t_arr_val + np.timedelta64(2, "m")

    # Correlate pairs (0..1499) -> (1500..2999) at HUB_0 with 10..20m buffers
    u_v = np.arange(0, 1500, dtype=np.int64)
    v_v = np.arange(1500, 3000, dtype=np.int64)
    val_sim["z_lat"][v_v] = 0.8 * val_sim["z_lat"][u_v] + 0.6 * rng.normal(0.0, 1.0, size=1500)
    # Build 300 3-leg chains: l2_dep (3000..3299 at HUB_0) -> l2_arr (4000..4299 at HUB_1) -> l3_dep (4500..4799 at HUB_1)
    for k in range(300):
        ride_ids[4000 + k] = ride_ids[3000 + k]
        stop_seqs[3000 + k] = 4
        stop_seqs[4000 + k] = 8
        t_dep_val[3000 + k] = t_arr_val[u_v[k]] + np.timedelta64(12, "m")
        t_arr_val[4000 + k] = t_dep_val[3000 + k] + np.timedelta64(25, "m")
        t_dep_val[4500 + k] = t_arr_val[4000 + k] + np.timedelta64(12, "m")
        station_keys[4500 + k] = "HUB_1"

    buf_v = rng.uniform(6.0, 22.0, size=1500)
    for k in range(1500):
        t_dep_val[v_v[k]] = t_arr_val[u_v[k]] + np.timedelta64(int(round(buf_v[k] * 60)), "s")

    val_sim["true_mean"] = 2.0 + 0.04 * val_sim["h_arr"] + 1.5 * (1 - val_sim["is_reg"]) + 4.0 * np.maximum(0.0, val_sim["z_lat"])
    val_sim["y_delay"] = np.maximum(0.0, val_sim["true_mean"] + rng.normal(0.0, 3.0, size=n_val)).astype(np.float32)
    val_sim["y_delay"][val_sim["y_can"] == 1] = np.nan

    pq.write_table(
        pa.table(
            {
                "id": np.array([f"ID_{i}" for i in range(n_val)]),
                "t_now_utc": t_now_val,
                "station_key": station_keys,
                "ride_instance_id": ride_ids,
                "stop_seq": stop_seqs,
                "h_arr_min": val_sim["h_arr"],
                "t_sched_arr_utc": t_arr_val,
                "t_sched_dep_utc": t_dep_val,
                "d_ris": np.zeros(n_val, dtype=np.float32),
                "is_canceled_ris": np.zeros(n_val, dtype=np.int8),
                "service_date": val_sim["dates"],
                "y_delay_min": val_sim["y_delay"],
                "y_canceled": val_sim["y_can"],
            }
        ),
        snap_dir / "snapshots_val.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "h_arr_min": val_sim["h_arr"],
                "is_regional": val_sim["is_reg"],
                "has_obs_upstream": val_sim["has_obs"],
                "knockon_upstream_ice_late": val_sim["is_ko"],
            }
        ),
        feat_dir / "features_val.parquet",
    )

    n_test, n_ko, n_tr, n_itins = 3000, 1000, 2000, 30
    test_sim = _make_sim(n_test, ["2026-11-24", "2026-11-25"])
    ko_sim = _make_sim(n_ko, ["2026-11-24", "2026-11-25"], reg_override=np.ones(n_ko, dtype=np.int8))
    tr_a_sim = _make_sim(n_tr, ["2026-11-24", "2026-11-25"])
    tr_b_sim = _make_sim(n_tr, ["2026-11-24", "2026-11-25"])
    tr_buf = rng.uniform(6.0, 26.0, size=n_tr).astype(np.float32)
    tr_mtr = np.full(n_tr, 6.0, dtype=np.float32)
    tr_caught = (
        (tr_a_sim["y_can"] == 0)
        & (tr_b_sim["y_can"] == 0)
        & ((tr_buf + np.nan_to_num(tr_b_sim["y_delay"], nan=0.0) - np.nan_to_num(tr_a_sim["y_delay"], nan=0.0)) >= tr_mtr)
    ).astype(np.int8)

    n_sr = n_itins * 2
    sr_h = rng.choice([80.0, 240.0, 420.0], size=n_sr).astype(np.float32)
    sr_arr_sim = _make_sim(n_sr, ["2026-11-25"], h_override=sr_h)
    sr_dep_sim = _make_sim(n_sr, ["2026-11-25"], h_override=np.minimum(sr_h, 200.0), reg_override=sr_arr_sim["is_reg"])

    pq.write_table(
        pa.table({"h_arr_min": test_sim["h_arr"], "is_regional": test_sim["is_reg"], "has_obs_upstream": test_sim["has_obs"], "knockon_upstream_ice_late": test_sim["is_ko"]}),
        feat_dir / "features_test.parquet",
    )
    pq.write_table(
        pa.table({"h_arr_min": ko_sim["h_arr"], "is_regional": ko_sim["is_reg"], "has_obs_upstream": ko_sim["has_obs"], "knockon_upstream_ice_late": np.ones(n_ko, dtype=np.int8)}),
        feat_dir / "features_knockon_slice_test.parquet",
    )
    pq.write_table(
        pa.table({
            "h_arr_min_A": tr_a_sim["h_arr"], "is_regional_A": tr_a_sim["is_reg"], "has_obs_upstream_A": tr_a_sim["has_obs"], "knockon_upstream_ice_late_A": tr_a_sim["is_ko"],
            "h_arr_min_B": tr_b_sim["h_arr"], "is_regional_B": tr_b_sim["is_reg"], "has_obs_upstream_B": tr_b_sim["has_obs"], "knockon_upstream_ice_late_B": tr_b_sim["is_ko"],
        }),
        feat_dir / "features_transfers_test.parquet",
    )
    pq.write_table(
        pa.table({
            "h_arr_min_arr": sr_arr_sim["h_arr"], "is_regional_arr": sr_arr_sim["is_reg"], "has_obs_upstream_arr": sr_arr_sim["has_obs"], "knockon_upstream_ice_late_arr": sr_arr_sim["is_ko"],
            "h_arr_min_dep": sr_dep_sim["h_arr"], "is_regional_dep": sr_dep_sim["is_reg"], "has_obs_upstream_dep": sr_dep_sim["has_obs"], "knockon_upstream_ice_late_dep": sr_dep_sim["is_ko"],
        }),
        feat_dir / "features_sample_routes_test.parquet",
    )

    df_test = pd.DataFrame({"y_canceled": test_sim["y_can"], "y_delay_min": test_sim["y_delay"], "horizon_bucket": test_sim["hb_str"], "train_cat": test_sim["tcat"]})
    df_ko = pd.DataFrame({
        "y_canceled": ko_sim["y_can"], "y_delay_min": ko_sim["y_delay"], "horizon_bucket": ko_sim["hb_str"], "train_cat": ko_sim["tcat"],
        "n_conflict_fv_late": rng.integers(1, 4, size=n_ko), "max_conflict_fv_delay": rng.uniform(10.0, 30.0, size=n_ko),
    })
    df_tr = pd.DataFrame({"caught": tr_caught, "horizon_bucket": tr_a_sim["hb_str"], "sched_buffer_min": tr_buf, "min_transfer_min": tr_mtr})
    itin_ids = np.repeat([f"syn_itin_{i:03d}" for i in range(n_itins)], 2)
    sched_dur = np.repeat(rng.uniform(45.0, 120.0, size=n_itins), 2)
    act_dur = sched_dur + np.repeat(np.nan_to_num(sr_arr_sim["y_delay"][1::2], nan=0.0), 2)
    any_c = np.repeat(((sr_arr_sim["y_can"][::2] == 1) | (sr_arr_sim["y_can"][1::2] == 1)).astype(np.int8), 2)
    act_dur[any_c == 1] = np.nan
    df_sr = pd.DataFrame({
        "itinerary_id": itin_ids,
        "corridor_name": np.repeat(["Syn Corridor"] * n_itins, 2),
        "n_legs": np.full(n_sr, 2, dtype=np.int32),
        "leg_idx": np.tile([1, 2], n_itins),
        "transfer_sched_buf_min": np.tile([12.0, np.nan], n_itins),
        "itinerary_sched_dur_min": sched_dur,
        "itinerary_actual_dur_min": act_dur,
        "itinerary_missed_connection": np.repeat((rng.random(n_itins) < 0.25).astype(np.int8), 2),
        "itinerary_any_canceled": any_c,
    })
    eval_ds = EvalDatasets(snapshots_test=df_test, knockon_test=df_ko, transfers_test=df_tr, sample_routes_test=df_sr)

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
        outs, L_arr = _synth_preds(sim)
        for m_name, (dl, cl) in outs.items():
            mdir = models_dir / m_name / ("stack_logits" if m_name == "iter2" else "preds")
            mdir.mkdir(parents=True, exist_ok=True)
            np.save(mdir / f"{pref}_delay_logits.npy", dl)
            np.save(mdir / f"{pref}_cancel_logits.npy", cl)
        np.save(models_dir / "iter7" / "preds" / f"{pref}_factor_L.npy", L_arr)

    sm_feat_files = {
        "val": feat_dir / "features_val.parquet",
        "test": feat_dir / "features_test.parquet",
        "knockon_slice_test": feat_dir / "features_knockon_slice_test.parquet",
        "transfers_test": feat_dir / "features_transfers_test.parquet",
        "sample_routes_test": feat_dir / "features_sample_routes_test.parquet",
    }
    sm_snap_files = {"val": snap_dir / "snapshots_val.parquet"}
    results_path = bench_dir / "iter8_results.json"

    res1 = run_iter8_pipeline(
        models_dir=models_dir,
        out_dir=out_dir,
        results_path=results_path,
        feature_files=sm_feat_files,
        snapshot_files=sm_snap_files,
        eval_ds=eval_ds,
        baseline_json_path=baseline_json,
        mc_draws=1000,
        min_bucket_rows=50,
        nll_weight=0.05,
        reg_l2=2e-3,
        seed=42,
        save_preds=True,
    )

    # 4. Zero-Leakage Check: mutate Test logits heavily & verify Val config is bitwise identical
    with (out_dir / "ensemble_config.json").open("r", encoding="utf-8") as f:
        cfg_before = json.load(f)

    np.save(models_dir / "iter7" / "preds" / "test_delay_logits.npy", np.full((n_test, NUM_BINS), -4.0, dtype=np.float16))
    out_dir2 = smoke_root / "models" / "iter8_leakcheck"
    _ = run_iter8_pipeline(
        models_dir=models_dir,
        out_dir=out_dir2,
        results_path=bench_dir / "iter8_results_leakcheck.json",
        feature_files=sm_feat_files,
        snapshot_files=sm_snap_files,
        eval_ds=eval_ds,
        baseline_json_path=baseline_json,
        mc_draws=1000,
        min_bucket_rows=50,
        nll_weight=0.05,
        reg_l2=2e-3,
        seed=42,
        save_preds=False,
    )
    with (out_dir2 / "ensemble_config.json").open("r", encoding="utf-8") as f:
        cfg_after = json.load(f)
    assert cfg_before == cfg_after, "LEAKAGE DETECTED: mutating Test arrays changed Val-tuned ensemble_config!"

    for pref in SPLIT_PREFIXES:
        assert (out_dir / "preds" / f"{pref}_delay_logits.npy").exists()
        assert (out_dir / "preds" / f"{pref}_cancel_logits.npy").exists()
        assert (out_dir / "preds" / f"{pref}_factor_L.npy").exists()
    assert (out_dir / "model_meta.json").exists() and (out_dir / "cancel_stacker.pkl").exists() and results_path.exists()
    assert res1["copula_evaluation"]["transfers_test"]["overall"]["brier"] > 0.0

    # 5. Float16 serialized roundtrip check on synthetic test split
    test_dl_f16 = np.load(out_dir / "preds" / "test_delay_logits.npy")
    test_cl_f16 = np.load(out_dir / "preds" / "test_cancel_logits.npy")
    assert test_dl_f16.dtype == np.float16 and test_cl_f16.dtype == np.float16
    test_pmf_f16 = _logits_to_probs_f64(test_dl_f16)
    nc_t = eval_ds.snapshots_test["y_canceled"].to_numpy() == 0
    y_t_nc = eval_ds.snapshots_test["y_delay_min"].to_numpy(dtype=np.float64)[nc_t]
    crps_f16 = round(compute_pmf_crps(test_pmf_f16[nc_t], y_t_nc), 4)
    assert abs(crps_f16 - res1["headline"]["crps_min"]) <= 1e-4, f"f16 roundtrip delta: {crps_f16} vs {res1['headline']['crps_min']}"

    # 6. Iter2 unaligned-skip check (must skip iter2 cleanly, while raising if iter5 mismatches)
    np.save(models_dir / "iter2" / "stack_logits" / "test_delay_logits.npy", np.zeros((10, NUM_BINS), dtype=np.float16))
    sp_skip, _ = discover_iter8_components(models_dir, check_v1_v2_keys=False)
    assert [s.name for s in sp_skip] == ["iter5", "iter6", "iter7"], f"Expected iter2 skipped, got {[s.name for s in sp_skip]}"
    np.save(models_dir / "iter5" / "preds" / "test_delay_logits.npy", np.zeros((10, NUM_BINS), dtype=np.float16))
    raised_req = False
    try:
        discover_iter8_components(models_dir, check_v1_v2_keys=False)
    except AssertionError:
        raised_req = True
    assert raised_req, "Expected AssertionError when required iter5 has shape mismatch"

    summary = {
        "smoke_root": str(smoke_root),
        "blend_mode": cfg_before["blend_mode"],
        "strat_level": cfg_before["stratification_level"],
        "use_iter2": cfg_before["use_iter2"],
        "temperature_by_regime": cfg_before["temperature_by_regime"],
        "pit_apply": cfg_before["pit_calibration"]["apply_by_regime"],
        "cancel_cal": cfg_before["cancel_stacker"],
        "copula_alpha_by_horizon": cfg_before["copula_alpha_by_horizon"],
        "test_crps_min": res1["headline"]["crps_min"],
        "copula_tr_brier": res1["copula_evaluation"]["transfers_test"]["overall"]["brier"],
        "zero_leakage_verified": True,
        "peak_rss_gib": round(_peak_rss_gib(), 2),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print(f"[iter8][smoke PASSED] {json.dumps(summary, indent=2)}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--out-dir", type=Path, default=ITER8_MODEL_DIR)
    parser.add_argument("--results-path", type=Path, default=ITER8_RESULTS_PATH)
    parser.add_argument("--mc-draws", type=int, default=4000, help="Discrete Copula MC draws (default: 4000)")
    parser.add_argument("--min-bucket-rows", type=int, default=500, help="Min Val non-canceled rows per leaf bucket")
    parser.add_argument("--nll-weight", type=float, default=0.05, help="Weight on NLL in CRPS + w*NLL (default: 0.05)")
    parser.add_argument("--reg-l2", type=float, default=2e-3, help="Hierarchical L2 shrinkage toward parent (default: 2e-3)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-save-preds", action="store_true", help="Skip saving float16 preds/*.npy")
    parser.add_argument("--smoke-test", action="store_true", help="Run synthetic end-to-end smoke test and exit")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test(Path("/tmp/iter8_smoke"))
        return

    _check_disk_budget()
    run_iter8_pipeline(
        models_dir=args.models_dir,
        out_dir=args.out_dir,
        results_path=args.results_path,
        feature_files=FEATURE_V2_FILES,
        snapshot_files=SNAPSHOT_FILES,
        eval_ds=None,
        baseline_json_path=PHASE2_BASELINES_PATH,
        mc_draws=args.mc_draws,
        min_bucket_rows=args.min_bucket_rows,
        nll_weight=args.nll_weight,
        reg_l2=args.reg_l2,
        seed=args.seed,
        save_preds=not args.no_save_preds,
    )


if __name__ == "__main__":
    main()
