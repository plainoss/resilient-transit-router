"""Experiment 1 (Phase 0A): Cross-Version v2 + v3 Regime-Weighted Blend.

Fits and validates regime-weighted delay, cancel, and copula factor_L blend weights
between frozen ``models/iter9_ens`` (v2) and ``models_v3/iter9_ens`` (v3) strictly via
3-fold ``GroupKFold(service_date)`` across ``Val`` (2026-11-19..2026-11-23), saving
``data/processed/models_v3/iter9_ens/exp1_v2v3_blend.json`` before touching any test split.

Then evaluates once on frozen ``snapshots_test.parquet``, ``knockon_slice_test.parquet``,
``transfers_test.parquet``, and ``sample_routes_test.parquet`` (including incremental
``A0 -> A1 -> A2 -> A3`` ablations and Hannover transfer calibration diagnostics),
and writes ``data/processed/benchmarks/exp1_results.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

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
from pipeline.models.train_iter7_gnn_v2 import (
    build_val_multileg_chains_from_snapshots,
    build_val_transfer_pairs_from_snapshots,
    compute_discrete_copula_transfer_probs_mc,
    evaluate_sample_routes_discrete_copula,
    evaluate_val_multileg_joint_mc,
    scale_factor_L_by_horizon,
    tune_horizon_copula_alpha_on_val,
)
from pipeline.models.train_iter8_superensemble import (
    HORIZON_4_NAMES,
    _peak_rss_gib,
    _sigmoid_np,
    eval_pmf_detailed,
    horizon_4_bucket,
)

MODELS_V3_DIR = ROOT / "data" / "processed" / "models_v3"
FEAT_V3_DIR = ROOT / "data" / "processed" / "features_v3"
DEFAULT_V2_PREDS_DIR = MODELS_DIR / "iter9_ens" / "preds"
DEFAULT_V3_PREDS_DIR = MODELS_V3_DIR / "iter9_ens" / "preds"
DEFAULT_BLEND_CFG_PATH = MODELS_V3_DIR / "iter9_ens" / "exp1_v2v3_blend.json"
DEFAULT_RESULTS_PATH = BENCH_DIR / "exp1_results.json"

FEATURE_V3_FILES: dict[str, Path] = {
    "val": FEAT_V3_DIR / "features_val.parquet",
    "test": FEAT_V3_DIR / "features_test.parquet",
    "knockon_slice_test": FEAT_V3_DIR / "features_knockon_slice_test.parquet",
    "transfers_test": FEAT_V3_DIR / "features_transfers_test.parquet",
    "sample_routes_test": FEAT_V3_DIR / "features_sample_routes_test.parquet",
}

SPLIT_FEATURE_SPECS: dict[str, tuple[str, str]] = {
    "val": ("val", ""),
    "test": ("test", ""),
    "knockon_slice_test": ("knockon_slice_test", ""),
    "transfers_test_A": ("transfers_test", "_A"),
    "transfers_test_B": ("transfers_test", "_B"),
    "sample_routes_test": ("sample_routes_test", "_arr"),
    "sample_routes_test_dep": ("sample_routes_test", "_dep"),
}

REG_L2_GRID: tuple[float, ...] = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05)
TEMP_GRID: tuple[float, ...] = (0.97, 0.98, 1.00, 1.02, 1.03)


def _logits_to_probs_f64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-12)


def _load_split_regime(prefix: str, feature_files: dict[str, Path]) -> tuple[np.ndarray, np.ndarray]:
    split_key, sfx = SPLIT_FEATURE_SPECS[prefix]
    tbl = pq.read_table(
        feature_files[split_key],
        columns=[f"is_regional{sfx}", f"h_arr_min{sfx}"],
    )
    is_reg = (
        np.nan_to_num(tbl[f"is_regional{sfx}"].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0) >= 0.5
    ).astype(np.int8)
    h_arr = np.nan_to_num(
        tbl[f"h_arr_min{sfx}"].to_numpy(zero_copy_only=False).astype(np.float32), nan=60.0
    )
    return is_reg, h_arr


def _crps_quad_stats(pa: np.ndarray, pb: np.ndarray, y: np.ndarray, chunk_size: int = 100_000) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact linear & quadratic CRPS sufficiency stats for 2-model simplex blend."""
    n = len(y)
    if n == 0:
        return np.zeros(2, dtype=np.float64), np.zeros((2, 2), dtype=np.float64)
    c = BIN_CENTERS
    diff_mat = np.abs(c[:, None] - c[None, :])
    t = np.zeros(2, dtype=np.float64)
    q = np.zeros((2, 2), dtype=np.float64)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        acy = np.abs(c[None, :] - y[s:e, None])
        p0 = np.asarray(pa[s:e], dtype=np.float64)
        p1 = np.asarray(pb[s:e], dtype=np.float64)
        t[0] += float(np.sum(p0 * acy))
        t[1] += float(np.sum(p1 * acy))
        dp0 = p0 @ diff_mat
        dp1 = p1 @ diff_mat
        q[0, 0] += float(np.sum(dp0 * p0))
        q[1, 1] += float(np.sum(dp1 * p1))
        q01 = float(np.sum(dp0 * p1))
        q[0, 1] += q01
        q[1, 0] += q01
    return t / float(n), q / float(n)


def _solve_w3_from_stats(t: np.ndarray, q: np.ndarray, w_prior: float = 0.5, reg_l2: float = 0.0) -> float:
    quad = (2.0 * q[0, 1] - q[0, 0] - q[1, 1]) + 4.0 * float(reg_l2)
    lin = (t[0] - t[1] + q[0, 1] - q[0, 0]) + 4.0 * float(reg_l2) * float(w_prior)
    return float(np.clip(lin / max(quad, 1e-12), 0.0, 1.0))


def _combine_factor_L(L2: np.ndarray, L3: np.ndarray, w3: float, max_norm: float = 0.98) -> np.ndarray:
    if w3 <= 0.0:
        out = np.asarray(L2, dtype=np.float32).copy()
    elif w3 >= 1.0:
        out = np.asarray(L3, dtype=np.float32).copy()
    else:
        out = ((1.0 - float(w3)) * np.asarray(L2, dtype=np.float32) + float(w3) * np.asarray(L3, dtype=np.float32))
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    proj = np.where(norms > max_norm, max_norm / np.maximum(norms, 1e-8), 1.0).astype(np.float32)
    return (out * proj).astype(np.float32)


def _apply_blend_delay(
    p2: np.ndarray,
    p3: np.ndarray,
    is_reg: np.ndarray,
    h_arr: np.ndarray,
    cfg: dict[str, Any],
) -> np.ndarray:
    strat = str(cfg.get("stratification_level", "S0"))
    temps = cfg.get("temperature_by_regime") or {"FV": 1.0, "RV": 1.0}
    out = np.empty_like(p2, dtype=np.float64)

    if strat == "S1" and "weights_by_bucket" in cfg:
        hb = horizon_4_bucket(h_arr)
        wb = cfg["weights_by_bucket"]
        for r_i, rn in ((0, "FV"), (1, "RV")):
            mr = is_reg == r_i
            if not np.any(mr):
                continue
            for h_i, hn in enumerate(HORIZON_4_NAMES):
                mh = mr & (hb == h_i)
                if not np.any(mh):
                    continue
                w = wb[f"{rn}|{hn}"]
                w2, w3 = float(w["v2"]), float(w["v3"])
                pm = w2 * p2[mh] + w3 * p3[mh]
                t_r = float(temps.get(rn, 1.0))
                if abs(t_r - 1.0) > 1e-6:
                    pm = apply_temperature_to_probs(pm, t_r)
                out[mh] = pm
    else:
        wr = cfg["weights_by_regime"]
        for r_i, rn in ((0, "FV"), (1, "RV")):
            mr = is_reg == r_i
            if not np.any(mr):
                continue
            w2, w3 = float(wr[rn]["v2"]), float(wr[rn]["v3"])
            pm = w2 * p2[mr] + w3 * p3[mr]
            t_r = float(temps.get(rn, 1.0))
            if abs(t_r - 1.0) > 1e-6:
                pm = apply_temperature_to_probs(pm, t_r)
            out[mr] = pm

    out = np.maximum(out, 0.0)
    out /= np.maximum(np.sum(out, axis=1, keepdims=True), 1e-12)
    return out


def _apply_blend_cancel(c2_lgt: np.ndarray, c3_lgt: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    cb = cfg["cancel_blend"]
    mode = str(cb.get("mode", "logit"))
    w2, w3 = float(cb["w_v2"]), float(cb["w_v3"])
    if mode == "prob":
        p = w2 * _sigmoid_np(c2_lgt) + w3 * _sigmoid_np(c3_lgt)
    else:
        p = _sigmoid_np(w2 * np.asarray(c2_lgt, dtype=np.float64) + w3 * np.asarray(c3_lgt, dtype=np.float64))
    return np.clip(p, 1e-6, 1.0 - 1e-6)


def fit_v2v3_blend_on_val(
    *,
    v2_preds_dir: Path,
    v3_preds_dir: Path,
    snapshot_val_path: Path,
    feature_val_path: Path,
    mc_draws: int = 4000,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Fit v2+v3 blend strictly via 3-fold GroupKFold(service_date) on Val (<= Nov 23)."""
    import torch

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    snap_val = pq.read_table(snapshot_val_path, columns=["y_delay_min", "y_canceled", "service_date"])
    y_delay_val = np.nan_to_num(snap_val["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float64), nan=0.0)
    y_can_val = snap_val["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
    val_dates = snap_val["service_date"].to_pandas().astype(str).to_numpy()
    n_val = len(y_delay_val)
    nc_val = y_can_val == 0

    is_reg_val, h_arr_val = _load_split_regime("val", {"val": feature_val_path})
    assert len(is_reg_val) == n_val, f"Val feature rows {len(is_reg_val)} != {n_val}"
    hb_val = horizon_4_bucket(h_arr_val)

    p2_val = _logits_to_probs_f64(np.load(v2_preds_dir / "val_delay_logits.npy"))
    p3_val = _logits_to_probs_f64(np.load(v3_preds_dir / "val_delay_logits.npy"))
    c2_val = np.load(v2_preds_dir / "val_cancel_logits.npy").astype(np.float64)
    c3_val = np.load(v3_preds_dir / "val_cancel_logits.npy").astype(np.float64)
    L2_val = np.load(v2_preds_dir / "val_factor_L.npy").astype(np.float32)
    L3_val = np.load(v3_preds_dir / "val_factor_L.npy").astype(np.float32)

    y_delay_nc = y_delay_val[nc_val]
    y_bin_nc = delay_to_bin(y_delay_nc)
    is_reg_nc = is_reg_val[nc_val]
    h_arr_nc = h_arr_val[nc_val]
    hb_nc = hb_val[nc_val]
    dates_nc = val_dates[nc_val]
    p2_nc = p2_val[nc_val]
    p3_nc = p3_val[nc_val]

    n_dates = len(np.unique(dates_nc))
    n_splits = min(3, n_dates)
    assert n_splits >= 2, f"Need >=2 service_date groups in Val, got {n_dates}"
    gkf = GroupKFold(n_splits=n_splits)
    folds_nc = list(gkf.split(np.zeros(len(y_delay_nc)), groups=dates_nc))

    # 1. Precompute 3-fold stats for S0 and S1
    s0_fold_stats: list[tuple[np.ndarray, np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]]]] = []
    s1_fold_stats: list[tuple[np.ndarray, np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]]]] = []
    for tr_i, va_i in folds_nc:
        d0: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        d1: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for r in (0, 1):
            mtr = tr_i[is_reg_nc[tr_i] == r]
            d0[r] = _crps_quad_stats(p2_nc[mtr], p3_nc[mtr], y_delay_nc[mtr])
            for h_i in range(4):
                mh = mtr[hb_nc[mtr] == h_i]
                d1[4 * r + h_i] = _crps_quad_stats(p2_nc[mh], p3_nc[mh], y_delay_nc[mh])
        s0_fold_stats.append((tr_i, va_i, d0))
        s1_fold_stats.append((tr_i, va_i, d1))

    full_s0_stats = {
        r: _crps_quad_stats(p2_nc[is_reg_nc == r], p3_nc[is_reg_nc == r], y_delay_nc[is_reg_nc == r])
        for r in (0, 1)
    }
    full_s1_stats = {
        4 * r + h_i: _crps_quad_stats(
            p2_nc[(is_reg_nc == r) & (hb_nc == h_i)],
            p3_nc[(is_reg_nc == r) & (hb_nc == h_i)],
            y_delay_nc[(is_reg_nc == r) & (hb_nc == h_i)],
        )
        for r in (0, 1)
        for h_i in range(4)
    }

    # Select per-regime reg_l2 for S0 on 3-fold GroupKFold OOF (shrinking toward v3-anchored prior w_prior=0.75)
    w_prior_s0 = 0.75
    s0_reg_sweep: dict[str, list[dict[str, Any]]] = {"FV": [], "RV": []}
    s0_best_reg: dict[int, float] = {0: 0.002, 1: 0.002}
    oof_s0_by_reg: dict[int, np.ndarray] = {}
    for r, rname in ((0, "FV"), (1, "RV")):
        mr = is_reg_nc == r
        best_c = float("inf")
        best_l2 = 0.002
        best_oof_r = None
        for reg_l2 in REG_L2_GRID:
            oof_r = np.empty((int(mr.sum()), NUM_BINS), dtype=np.float64)
            pos_map = np.full(len(y_delay_nc), -1, dtype=np.int64)
            pos_map[mr] = np.arange(int(mr.sum()), dtype=np.int64)
            f_ws: list[float] = []
            for _tr, va_i, d0 in s0_fold_stats:
                t_s, q_s = d0[r]
                w3 = _solve_w3_from_stats(t_s, q_s, w_prior=w_prior_s0, reg_l2=reg_l2)
                f_ws.append(round(w3, 4))
                va_r = va_i[is_reg_nc[va_i] == r]
                oof_r[pos_map[va_r]] = (1.0 - w3) * p2_nc[va_r] + w3 * p3_nc[va_r]
            cr = compute_pmf_crps(oof_r, y_delay_nc[mr])
            s0_reg_sweep[rname].append({"reg_l2": reg_l2, "oof_crps": round(cr, 6), "fold_w3": f_ws})
            if cr < best_c - 1e-7:
                best_c = cr
                best_l2 = float(reg_l2)
                best_oof_r = oof_r
        assert best_oof_r is not None
        s0_best_reg[r] = best_l2
        oof_s0_by_reg[r] = best_oof_r

    oof_s0 = np.empty_like(p2_nc)
    for r in (0, 1):
        oof_s0[is_reg_nc == r] = oof_s0_by_reg[r]
    s0_oof_met = eval_pmf_detailed(oof_s0, y_delay_nc, y_bin_nc, is_reg_nc, h_arr_nc)

    # Compare against S1 (shrunk toward S0[r])
    s1_sweep: list[dict[str, Any]] = []
    best_s1_crps = float("inf")
    best_s1_l2 = 0.01
    best_s1_oof = None
    for reg_l2 in (0.002, 0.005, 0.01, 0.02):
        oof_s1 = np.empty_like(p2_nc)
        for (_tr0, va_i, d0), (_, _, d1) in zip(s0_fold_stats, s1_fold_stats):
            for r in (0, 1):
                w_parent = _solve_w3_from_stats(*d0[r], w_prior=w_prior_s0, reg_l2=s0_best_reg[r])
                for h_i in range(4):
                    bkey = 4 * r + h_i
                    w1 = _solve_w3_from_stats(*d1[bkey], w_prior=w_parent, reg_l2=reg_l2)
                    m_va = va_i[(is_reg_nc[va_i] == r) & (hb_nc[va_i] == h_i)]
                    if len(m_va):
                        oof_s1[m_va] = (1.0 - w1) * p2_nc[m_va] + w1 * p3_nc[m_va]
        c1 = compute_pmf_crps(oof_s1, y_delay_nc)
        s1_sweep.append({"reg_l2": reg_l2, "oof_crps": round(c1, 6)})
        if c1 < best_s1_crps - 1e-7:
            best_s1_crps = c1
            best_s1_l2 = float(reg_l2)
            best_s1_oof = oof_s1
    assert best_s1_oof is not None
    s1_oof_met = eval_pmf_detailed(best_s1_oof, y_delay_nc, y_bin_nc, is_reg_nc, h_arr_nc)

    # Select S1 only if it strictly beats S0 on 3-fold GroupKFold OOF CRPS by > 1e-5
    use_s1 = bool(s1_oof_met["crps_min"] < s0_oof_met["crps_min"] - 1e-5)
    strat_level = "S1" if use_s1 else "S0"
    oof_blend_nc = best_s1_oof if use_s1 else oof_s0
    selected_oof_met = s1_oof_met if use_s1 else s0_oof_met

    # Refit final delay weights on full Val
    w3_by_regime = {
        r: _solve_w3_from_stats(*full_s0_stats[r], w_prior=w_prior_s0, reg_l2=s0_best_reg[r])
        for r in (0, 1)
    }
    weights_by_regime = {
        "FV": {"v2": round(1.0 - w3_by_regime[0], 6), "v3": round(w3_by_regime[0], 6)},
        "RV": {"v2": round(1.0 - w3_by_regime[1], 6), "v3": round(w3_by_regime[1], 6)},
    }
    weights_by_bucket: dict[str, dict[str, float]] = {}
    for r, rn in ((0, "FV"), (1, "RV")):
        for h_i, hn in enumerate(HORIZON_4_NAMES):
            if use_s1:
                w_b = _solve_w3_from_stats(*full_s1_stats[4 * r + h_i], w_prior=w3_by_regime[r], reg_l2=best_s1_l2)
            else:
                w_b = w3_by_regime[r]
            weights_by_bucket[f"{rn}|{hn}"] = {"v2": round(1.0 - w_b, 6), "v3": round(w_b, 6)}

    # 2. Check optional Regime Temperature on 3-fold GroupKFold OOF
    temp_by_regime: dict[str, float] = {"FV": 1.0, "RV": 1.0}
    temp_report: dict[str, Any] = {}
    for r, rn in ((0, "FV"), (1, "RV")):
        mr = is_reg_nc == r
        base_crps = compute_pmf_crps(oof_blend_nc[mr], y_delay_nc[mr])
        base_ll = compute_pmf_logloss(oof_blend_nc[mr], y_bin_nc[mr])
        oof_t = np.empty((int(mr.sum()), NUM_BINS), dtype=np.float64)
        pos_map = np.full(len(y_delay_nc), -1, dtype=np.int64)
        pos_map[mr] = np.arange(int(mr.sum()), dtype=np.int64)
        fold_ts: list[float] = []
        for tr_i, va_i in folds_nc:
            tr_r = tr_i[is_reg_nc[tr_i] == r]
            va_r = va_i[is_reg_nc[va_i] == r]
            step = max(1, len(tr_r) // 120_000)
            tr_sub = tr_r[::step]
            bt, bc = 1.0, float("inf")
            for tv in TEMP_GRID:
                c_sub = compute_pmf_crps(apply_temperature_to_probs(oof_blend_nc[tr_sub], tv), y_delay_nc[tr_sub])
                if c_sub < bc - 1e-6:
                    bc, bt = c_sub, float(tv)
            fold_ts.append(bt)
            oof_t[pos_map[va_r]] = apply_temperature_to_probs(oof_blend_nc[va_r], bt)
        after_crps = compute_pmf_crps(oof_t, y_delay_nc[mr])
        after_ll = compute_pmf_logloss(oof_t, y_bin_nc[mr])
        keep_t = bool(after_crps < base_crps - 2e-5 and after_ll <= base_ll + 0.002)
        if keep_t:
            all_r = np.where(mr)[0]
            sub_f = all_r[::max(1, len(all_r) // 200_000)]
            bt_f, bc_f = 1.0, float("inf")
            for tv in TEMP_GRID:
                cf = compute_pmf_crps(apply_temperature_to_probs(oof_blend_nc[sub_f], tv), y_delay_nc[sub_f])
                if cf < bc_f - 1e-6:
                    bc_f, bt_f = cf, float(tv)
            temp_by_regime[rn] = bt_f
        temp_report[rn] = {
            "base_oof_crps": round(base_crps, 5),
            "temp_oof_crps": round(after_crps, 5),
            "fold_Ts": fold_ts,
            "selected_T": temp_by_regime[rn],
            "kept_T": keep_t,
        }

    # 3. Cancel blend via 3-fold GroupKFold(service_date) on full Val
    folds_all = list(gkf.split(np.zeros(n_val), groups=val_dates))
    p2c_val = _sigmoid_np(c2_val)
    p3c_val = _sigmoid_np(c3_val)
    cancel_comp: dict[str, Any] = {}
    best_c_mode = "prob"
    best_c_brier = float("inf")
    for mode in ("logit", "prob"):
        oof_cm = np.empty(n_val, dtype=np.float64)
        fold_ws_c: list[float] = []
        for tr_i, va_i in folds_all:
            bw, bb = 0.5, float("inf")
            for w3 in np.linspace(0.0, 1.0, 101):
                pc = (
                    _sigmoid_np((1.0 - w3) * c2_val[tr_i] + w3 * c3_val[tr_i])
                    if mode == "logit"
                    else ((1.0 - w3) * p2c_val[tr_i] + w3 * p3c_val[tr_i])
                )
                br = float(brier_score_loss(y_can_val[tr_i], pc))
                if br < bb - 1e-9:
                    bb, bw = br, float(w3)
            fold_ws_c.append(round(bw, 3))
            oof_cm[va_i] = (
                _sigmoid_np((1.0 - bw) * c2_val[va_i] + bw * c3_val[va_i])
                if mode == "logit"
                else ((1.0 - bw) * p2c_val[va_i] + bw * p3c_val[va_i])
            )
        oof_br = float(brier_score_loss(y_can_val, oof_cm))
        oof_ll = float(log_loss(y_can_val, np.clip(oof_cm, 1e-6, 1.0 - 1e-6)))
        oof_auc = float(roc_auc_score(y_can_val, oof_cm)) if len(np.unique(y_can_val)) > 1 else 0.5
        cancel_comp[mode] = {
            "oof_brier": round(oof_br, 6),
            "oof_logloss": round(oof_ll, 6),
            "oof_auc": round(oof_auc, 5),
            "fold_w3": fold_ws_c,
        }
        if oof_br < best_c_brier - 1e-7:
            best_c_brier = oof_br
            best_c_mode = mode

    # Refit cancel weight on full Val for chosen mode
    bw_full, bb_full = 0.5, float("inf")
    for w3 in np.linspace(0.0, 1.0, 101):
        pc = (
            _sigmoid_np((1.0 - w3) * c2_val + w3 * c3_val)
            if best_c_mode == "logit"
            else ((1.0 - w3) * p2c_val + w3 * p3c_val)
        )
        br = float(brier_score_loss(y_can_val, pc))
        if br < bb_full - 1e-9:
            bb_full, bw_full = br, float(w3)

    blend_cfg_partial: dict[str, Any] = {
        "version": "exp1_v2v3_blend_v1",
        "fit_protocol": f"{n_splits}-fold GroupKFold(service_date) strictly on Val",
        "blend_mode": "linear_pmf",
        "stratification_level": strat_level,
        "reg_l2_by_regime": {"FV": s0_best_reg[0], "RV": s0_best_reg[1]},
        "weights_by_regime": weights_by_regime,
        "weights_by_bucket": weights_by_bucket,
        "temperature_by_regime": temp_by_regime,
        "cancel_blend": {
            "mode": best_c_mode,
            "w_v2": round(1.0 - bw_full, 6),
            "w_v3": round(bw_full, 6),
        },
    }

    val_pmf_all = _apply_blend_delay(p2_val, p3_val, is_reg_val, h_arr_val, blend_cfg_partial)
    val_pcan_all = _apply_blend_cancel(c2_val, c3_val, blend_cfg_partial)

    # 4. Select copula factor_L (v2 vs v3 vs blend) and alpha(h) strictly on Val transfers
    val_tr_pairs = build_val_transfer_pairs_from_snapshots(
        snapshot_val_path, min_buf_min=4.0, max_buf_min=35.0, min_transfer_min=6.0, max_pairs_per_bucket=50_000
    )
    val_chains = build_val_multileg_chains_from_snapshots(snapshot_val_path, min_transfer_min=6.0, max_chains=4000)
    u_v, v_v = val_tr_pairs["u_row"], val_tr_pairs["v_row"]

    factor_comp: list[dict[str, Any]] = []
    best_f_entry: dict[str, Any] | None = None
    best_alpha_h: dict[str, float] | None = None
    best_val_L_scaled: np.ndarray | None = None

    for cname, w3_L in [("v2", 0.0), ("v3", 1.0), ("blend_0.50", 0.50), ("blend_0.75", 0.75)]:
        L_raw = _combine_factor_L(L2_val, L3_val, w3=w3_L, max_norm=0.98)
        alpha_h, _cop_rep = tune_horizon_copula_alpha_on_val(
            val_pmf=val_pmf_all.astype(np.float32),
            val_pcan=val_pcan_all,
            val_L=L_raw,
            val_tr_pairs=val_tr_pairs,
            device=device,
            n_draws=mc_draws,
            seed=seed,
        )
        L_sc = scale_factor_L_by_horizon(L_raw, h_arr_val, alpha_h, max_norm=0.98)
        p_cop = compute_discrete_copula_transfer_probs_mc(
            val_pmf_all[u_v], val_pcan_all[u_v], L_sc[u_v],
            val_pmf_all[v_v], val_pcan_all[v_v], L_sc[v_v],
            val_tr_pairs["sched_buf"], val_tr_pairs["min_tr"],
            device=device, n_draws=mc_draws, chunk_size=8192, seed=seed,
        )
        tr_br = float(np.mean((p_cop - val_tr_pairs["caught"]) ** 2))
        tr_ece = ece_10bin(val_tr_pairs["caught"], p_cop)
        tr_auc = roc_auc_score_fast(val_tr_pairs["caught"], p_cop)
        ch_res = evaluate_val_multileg_joint_mc(
            val_chains, val_pmf_all.astype(np.float32), val_pcan_all, L_sc,
            device=device, n_draws=mc_draws, seed=seed,
        )
        ent = {
            "name": cname,
            "w_v2_L": round(1.0 - w3_L, 4),
            "w_v3_L": round(w3_L, 4),
            "alpha_by_horizon": alpha_h,
            "val_tr_brier": round(tr_br, 6),
            "val_tr_ece": round(tr_ece, 6),
            "val_tr_auc": round(tr_auc, 5),
            "val_3leg_joint_brier": ch_res.get("joint_mc_brier"),
        }
        factor_comp.append(ent)
        if best_f_entry is None or tr_br < float(best_f_entry["tr_br_exact"]) - 1e-7:
            best_f_entry = {**ent, "tr_br_exact": tr_br}
            best_alpha_h = alpha_h
            best_val_L_scaled = L_sc

    assert best_f_entry is not None and best_alpha_h is not None and best_val_L_scaled is not None
    blend_cfg = {
        **blend_cfg_partial,
        "copula_factor_source": {
            "selected_name": best_f_entry["name"],
            "w_v2_L": best_f_entry["w_v2_L"],
            "w_v3_L": best_f_entry["w_v3_L"],
        },
        "copula_alpha_by_horizon": best_alpha_h,
    }
    val_metrics = {
        "n_val_total": int(n_val),
        "n_val_noncanceled": int(nc_val.sum()),
        "fit_seconds": round(time.time() - t0, 2),
        "single_model_val": {
            "v2": eval_pmf_detailed(p2_nc, y_delay_nc, y_bin_nc, is_reg_nc, h_arr_nc),
            "v3": eval_pmf_detailed(p3_nc, y_delay_nc, y_bin_nc, is_reg_nc, h_arr_nc),
        },
        "s0_reg_sweep": s0_reg_sweep,
        "s0_oof_metrics": s0_oof_met,
        "s1_reg_sweep": s1_sweep,
        "s1_oof_metrics": s1_oof_met,
        "selected_oof_metrics": selected_oof_met,
        "temperature_report": temp_report,
        "cancel_single_val": {
            "v2_brier": round(float(brier_score_loss(y_can_val, p2c_val)), 6),
            "v3_brier": round(float(brier_score_loss(y_can_val, p3c_val)), 6),
        },
        "cancel_comparison": cancel_comp,
        "copula_val_comparison": factor_comp,
    }
    blend_cfg["val_oof_summary"] = {
        "crps_min": selected_oof_met["crps_min"],
        "fv_crps": selected_oof_met["fv_crps"],
        "rv_crps": selected_oof_met["rv_crps"],
        "cancel_brier": cancel_comp[best_c_mode]["oof_brier"],
        "val_tr_brier": best_f_entry["val_tr_brier"],
    }
    return blend_cfg, val_metrics, val_pmf_all, val_pcan_all, best_val_L_scaled


def _compute_hannover_transfer_metrics(
    tr_df: Any,
    p_pred: np.ndarray,
) -> dict[str, Any]:
    if "hub_station_key" not in tr_df.columns:
        return {}
    han = tr_df["hub_station_key"].to_numpy() == "hannover hbf"
    if not np.any(han):
        return {}
    y = tr_df["caught"].to_numpy(dtype=np.float64)[han]
    p = np.asarray(p_pred, dtype=np.float64)[han]
    act = float(np.mean(y))
    pred = float(np.mean(p))
    return {
        "n_pairs": int(han.sum()),
        "actual_catch_rate": round(act, 4),
        "pred_catch_rate": round(pred, 4),
        "overconfidence_pp": round((pred - act) * 100.0, 2),
        "brier": round(float(np.mean((p - y) ** 2)), 5),
        "ece_10bin": round(ece_10bin(y, p), 5),
        "roc_auc": round(roc_auc_score_fast(y, p), 4),
    }


def evaluate_exp1_once(
    *,
    blend_cfg: dict[str, Any],
    val_metrics: dict[str, Any],
    v2_preds_dir: Path,
    v3_preds_dir: Path,
    feature_files: dict[str, Path],
    eval_ds: EvalDatasets | None,
    results_path: Path,
    baseline_json_path: Path,
    mc_draws: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Single held-out evaluation of Exp 1 blend + incremental A0..A3 ablations."""
    import torch

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if eval_ds is None:
        con = duckdb.connect(config={"memory_limit": "2000MB", "threads": "4"})
        try:
            eval_ds = load_aligned_eval_datasets(con=con)
        finally:
            con.close()
        gc.collect()

    w3_L = float(blend_cfg["copula_factor_source"]["w_v3_L"])
    alpha_h = blend_cfg["copula_alpha_by_horizon"]

    def _load_and_blend(prefix: str, expected_rows: int) -> dict[str, np.ndarray]:
        is_reg, h_arr = _load_split_regime(prefix, feature_files)
        assert len(is_reg) == expected_rows, f"{prefix} feature rows {len(is_reg)} != {expected_rows}"
        p2 = _logits_to_probs_f64(np.load(v2_preds_dir / f"{prefix}_delay_logits.npy"))
        p3 = _logits_to_probs_f64(np.load(v3_preds_dir / f"{prefix}_delay_logits.npy"))
        c2_lgt = np.load(v2_preds_dir / f"{prefix}_cancel_logits.npy").astype(np.float64)
        c3_lgt = np.load(v3_preds_dir / f"{prefix}_cancel_logits.npy").astype(np.float64)
        L2 = np.load(v2_preds_dir / f"{prefix}_factor_L.npy").astype(np.float32)
        L3 = np.load(v3_preds_dir / f"{prefix}_factor_L.npy").astype(np.float32)
        assert p2.shape == (expected_rows, NUM_BINS) and p3.shape == (expected_rows, NUM_BINS)

        pmf_b = _apply_blend_delay(p2, p3, is_reg, h_arr, blend_cfg)
        pcan_b = _apply_blend_cancel(c2_lgt, c3_lgt, blend_cfg)
        L_raw = _combine_factor_L(L2, L3, w3=w3_L, max_norm=0.98)
        L_sc = scale_factor_L_by_horizon(L_raw, h_arr, alpha_h, max_norm=0.98)
        return {
            "p2": p2, "p3": p3, "c2": _sigmoid_np(c2_lgt), "c3": _sigmoid_np(c3_lgt),
            "pmf": pmf_b, "pcan": pcan_b, "L": L_sc,
        }

    test_d = _load_and_blend("test", len(eval_ds.snapshots_test))
    ko_d = _load_and_blend("knockon_slice_test", len(eval_ds.knockon_test))
    trA_d = _load_and_blend("transfers_test_A", len(eval_ds.transfers_test))
    trB_d = _load_and_blend("transfers_test_B", len(eval_ds.transfers_test))
    srA_d = _load_and_blend("sample_routes_test", len(eval_ds.sample_routes_test))
    srD_d = _load_and_blend("sample_routes_test_dep", len(eval_ds.sample_routes_test))

    # Incremental A0 -> A1 -> A2 -> A3 ablations on frozen test splits
    df_t = eval_ds.snapshots_test
    nc_t = df_t["y_canceled"].to_numpy() == 0
    y_d_t = df_t["y_delay_min"].to_numpy(dtype=np.float64)[nc_t]
    y_c_t = df_t["y_canceled"].to_numpy(dtype=np.int8)
    is_reg_t, _ = _load_split_regime("test", feature_files)
    is_reg_t_nc = is_reg_t[nc_t]

    df_ko = eval_ds.knockon_test
    nc_ko = df_ko["y_canceled"].to_numpy() == 0
    y_d_ko = df_ko["y_delay_min"].to_numpy(dtype=np.float64)[nc_ko]

    tr_df = eval_ds.transfers_test
    tr_buf = tr_df["sched_buffer_min"].to_numpy(dtype=np.float32)
    tr_mtr = tr_df["min_transfer_min"].to_numpy(dtype=np.float32)
    tr_y = tr_df["caught"].to_numpy(dtype=np.float64)
    tr_hb = tr_df["horizon_bucket"].to_numpy()

    def _snap_summary(pmf_arr: np.ndarray, pcan_arr: np.ndarray, ko_pmf: np.ndarray) -> dict[str, Any]:
        return {
            "crps_min": round(compute_pmf_crps(pmf_arr[nc_t], y_d_t), 5),
            "fv_crps_min": round(compute_pmf_crps(pmf_arr[nc_t][is_reg_t_nc == 0], y_d_t[is_reg_t_nc == 0]), 5),
            "rv_crps_min": round(compute_pmf_crps(pmf_arr[nc_t][is_reg_t_nc == 1], y_d_t[is_reg_t_nc == 1]), 5),
            "ko_crps_min": round(compute_pmf_crps(ko_pmf[nc_ko], y_d_ko), 5),
            "brier_cancel": round(float(brier_score_loss(y_c_t, pcan_arr)), 6),
        }

    p_tr_a0_v2 = compute_indep_pmf_transfer_probs_fast(trA_d["p2"], trA_d["c2"], trB_d["p2"], trB_d["c2"], tr_buf, tr_mtr)
    p_tr_a0_v3 = compute_indep_pmf_transfer_probs_fast(trA_d["p3"], trA_d["c3"], trB_d["p3"], trB_d["c3"], tr_buf, tr_mtr)
    p_tr_a1 = compute_indep_pmf_transfer_probs_fast(trA_d["pmf"], trA_d["c3"], trB_d["pmf"], trB_d["c3"], tr_buf, tr_mtr)
    p_tr_a2 = compute_indep_pmf_transfer_probs_fast(trA_d["pmf"], trA_d["pcan"], trB_d["pmf"], trB_d["pcan"], tr_buf, tr_mtr)
    p_tr_a3 = compute_discrete_copula_transfer_probs_mc(
        trA_d["pmf"], trA_d["pcan"], trA_d["L"],
        trB_d["pmf"], trB_d["pcan"], trB_d["L"],
        tr_buf, tr_mtr,
        device=device, n_draws=mc_draws, chunk_size=8192, seed=seed,
    )

    ablations = {
        "A0_v2_iter9_ens": {
            **_snap_summary(test_d["p2"], test_d["c2"], ko_d["p2"]),
            "tr_brier_indep": round(float(np.mean((p_tr_a0_v2 - tr_y) ** 2)), 5),
            "hannover_indep": _compute_hannover_transfer_metrics(tr_df, p_tr_a0_v2),
        },
        "A0_v3_iter9_ens": {
            **_snap_summary(test_d["p3"], test_d["c3"], ko_d["p3"]),
            "tr_brier_indep": round(float(np.mean((p_tr_a0_v3 - tr_y) ** 2)), 5),
            "hannover_indep": _compute_hannover_transfer_metrics(tr_df, p_tr_a0_v3),
        },
        "A1_v2v3_delay_blend_only": {
            **_snap_summary(test_d["pmf"], test_d["c3"], ko_d["pmf"]),
            "tr_brier_indep": round(float(np.mean((p_tr_a1 - tr_y) ** 2)), 5),
            "hannover_indep": _compute_hannover_transfer_metrics(tr_df, p_tr_a1),
        },
        "A2_v2v3_delay_plus_cancel_blend": {
            **_snap_summary(test_d["pmf"], test_d["pcan"], ko_d["pmf"]),
            "tr_brier_indep": round(float(np.mean((p_tr_a2 - tr_y) ** 2)), 5),
            "hannover_indep": _compute_hannover_transfer_metrics(tr_df, p_tr_a2),
        },
        "A3_v2v3_full_with_copula": {
            **_snap_summary(test_d["pmf"], test_d["pcan"], ko_d["pmf"]),
            "tr_brier_copula": round(float(np.mean((p_tr_a3 - tr_y) ** 2)), 5),
            "hannover_copula": _compute_hannover_transfer_metrics(tr_df, p_tr_a3),
        },
    }

    # Standard full evaluation payload
    payload = score_and_save_model(
        name="exp1_v2v3_blend_indep",
        test_bundle=make_pmf_bundle(test_d["pmf"], test_d["pcan"], centers=BIN_CENTERS),
        ko_bundle=make_pmf_bundle(ko_d["pmf"], ko_d["pcan"], centers=BIN_CENTERS),
        tr_A_bundle=make_pmf_bundle(trA_d["pmf"], trA_d["pcan"], centers=BIN_CENTERS),
        tr_B_bundle=make_pmf_bundle(trB_d["pmf"], trB_d["pcan"], centers=BIN_CENTERS),
        sr_bundle=(
            make_pmf_bundle(srA_d["pmf"], srA_d["pcan"], centers=BIN_CENTERS),
            make_pmf_bundle(srD_d["pmf"], srD_d["pcan"], centers=BIN_CENTERS),
        ),
        out_path=results_path,
        eval_datasets=eval_ds,
        val_metrics=val_metrics,
        extra_meta={
            "exp1_blend_config": blend_cfg,
            "v2_preds_dir": str(v2_preds_dir),
            "v3_preds_dir": str(v3_preds_dir),
        },
        baseline_json_path=baseline_json_path,
    )

    all_tr_mask = np.ones(len(tr_df), dtype=bool)
    cop_tr_res = {
        "overall": _transfer_slice_metrics(tr_y, p_tr_a3, all_tr_mask),
        "short_buffer_le16m": _transfer_slice_metrics(tr_y, p_tr_a3, tr_buf <= (tr_mtr + 10.0)),
        "by_horizon": {h: _transfer_slice_metrics(tr_y, p_tr_a3, tr_hb == h) for h in EVAL_HORIZON_BUCKETS},
        "hannover": _compute_hannover_transfer_metrics(tr_df, p_tr_a3),
    }
    sr_cop_out = evaluate_sample_routes_discrete_copula(
        eval_ds.sample_routes_test,
        srA_d["pmf"], srA_d["pcan"], srA_d["L"],
        srD_d["pmf"], srD_d["pcan"], srD_d["L"],
        device=device, n_draws=mc_draws, seed=seed,
    )

    payload["exp1_blend_config"] = blend_cfg
    payload["hannover_transfer_metrics"] = {
        "indep": _compute_hannover_transfer_metrics(tr_df, p_tr_a2),
        "discrete_copula": cop_tr_res["hannover"],
    }
    payload["ablations"] = ablations
    payload["copula_evaluation"] = {
        "model_name": "exp1_v2v3_blend_discrete_copula",
        "factor_source": blend_cfg["copula_factor_source"],
        "mc_draws": mc_draws,
        "alpha_by_horizon": alpha_h,
        "transfers_test": cop_tr_res,
        "sample_routes_test": sr_cop_out["metrics"],
    }
    payload["meta"]["total_eval_seconds"] = round(time.time() - t0, 2)
    payload["meta"]["peak_rss_gib"] = round(_peak_rss_gib(), 2)

    with results_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    fv_crps = payload["results"]["snapshots_test"]["by_service_group"]["long_distance"]["crps_min"]
    rv_crps = payload["results"]["snapshots_test"]["by_service_group"]["regional"]["crps_min"]
    han_in = payload["hannover_transfer_metrics"]["indep"]
    han_cop = payload["hannover_transfer_metrics"]["discrete_copula"]
    cop_sr = sr_cop_out["metrics"]
    print("\n=== EXP 1 (v2 + v3 BLEND) HELD-OUT SUMMARY ===", flush=True)
    print(
        f"Snapshots Test | CRPS={payload['headline']['crps_min']:.4f} "
        f"(FV={fv_crps:.4f}, RV={rv_crps:.4f}) KO_CRPS={payload['headline']['ko_crps_min']:.4f} "
        f"CancelBrier={payload['headline']['brier_cancel']:.5f}",
        flush=True,
    )
    print(
        f"Transfers | indep Brier={payload['headline']['tr_brier']:.5f} (Hannover overconf={han_in.get('overconfidence_pp', 'n/a')}pp) | "
        f"copula Brier={cop_tr_res['overall']['brier']:.5f} (Hannover overconf={han_cop.get('overconfidence_pp', 'n/a')}pp)",
        flush=True,
    )
    print(
        f"Sample Routes | E2E CRPS={cop_sr['e2e_dur_crps_min']:.4f} E2E MAE={cop_sr['e2e_dur_mae_min']:.4f}",
        flush=True,
    )
    return payload


def run_smoke_test(smoke_root: Path = Path("/tmp/exp1_blend_smoke")) -> dict[str, Any]:
    """Synthetic zero-leakage test verifying GroupKFold(service_date) fit and test isolation."""
    import pandas as pd
    import pyarrow as pa

    shutil.rmtree(smoke_root, ignore_errors=True)
    smoke_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12345)

    v2_dir = smoke_root / "v2_preds"
    v3_dir = smoke_root / "v3_preds"
    v2_dir.mkdir(parents=True, exist_ok=True)
    v3_dir.mkdir(parents=True, exist_ok=True)

    def _mk_split(n: int, dates_list: list[str], base_ts: np.datetime64):
        is_reg = (rng.random(n) < 0.7).astype(np.int8)
        h_arr = rng.choice([15.0, 60.0, 120.0, 180.0], size=n).astype(np.float32)
        z = rng.normal(0.0, 1.0, size=n)
        mu_true = 2.0 + 0.04 * h_arr + 2.0 * (1 - is_reg) + 3.0 * np.maximum(0.0, z)
        y_delay = np.maximum(0.0, mu_true + rng.normal(0.0, 2.5, size=n)).astype(np.float32)
        can_lgt = -3.5 + 0.5 * z
        y_can = (rng.random(n) < _sigmoid_np(can_lgt)).astype(np.int8)
        y_delay[y_can == 1] = np.nan
        dates = rng.choice(dates_list, size=n)
        return is_reg, h_arr, z, mu_true, y_delay, y_can, can_lgt, dates

    def _g_logits(mu: np.ndarray, sig: float) -> np.ndarray:
        lp = -0.5 * ((BIN_CENTERS[None, :] - mu[:, None]) / sig) ** 2
        lp -= np.max(lp, axis=1, keepdims=True)
        lp -= np.log(np.sum(np.exp(lp), axis=1, keepdims=True))
        return np.clip(lp, -25.0, 0.0).astype(np.float16)

    def _write_preds(prefix: str, mu: np.ndarray, z: np.ndarray, clgt: np.ndarray, is_reg: np.ndarray) -> None:
        n = len(mu)
        mu2 = mu + np.where(is_reg == 0, 1.2, 0.2) + rng.normal(0.0, 1.0, n)
        mu3 = mu + np.where(is_reg == 0, 0.2, 0.9) + rng.normal(0.0, 1.0, n)
        np.save(v2_dir / f"{prefix}_delay_logits.npy", _g_logits(mu2, 2.5))
        np.save(v3_dir / f"{prefix}_delay_logits.npy", _g_logits(mu3, 2.5))
        np.save(v2_dir / f"{prefix}_cancel_logits.npy", np.clip(clgt + rng.normal(0, 0.4, n), -15, 15).astype(np.float16))
        np.save(v3_dir / f"{prefix}_cancel_logits.npy", np.clip(clgt + rng.normal(0, 0.2, n), -15, 15).astype(np.float16))
        L = np.zeros((n, 16), dtype=np.float32)
        L[:, 0] = 0.7 * np.tanh(z)
        np.save(v2_dir / f"{prefix}_factor_L.npy", L.astype(np.float16))
        np.save(v3_dir / f"{prefix}_factor_L.npy", L.astype(np.float16))

    n_val = 2400
    is_rv, hv, zv, muv, ydv, ycv, clv, dv = _mk_split(n_val, ["2026-11-19", "2026-11-20", "2026-11-21"], np.datetime64("2026-11-20T12:00:00"))
    base_ts = np.datetime64("2026-11-20T12:00:00")
    t_arr_val = base_ts + rng.integers(10, 150, size=n_val).astype("timedelta64[m]")
    t_dep_val = t_arr_val + np.timedelta64(2, "m")
    st_keys = np.array(["HUB_0"] * 1600 + ["HUB_1"] * 800)
    rids = np.array([f"R_{i}" for i in range(n_val)])
    seqs = np.full(n_val, 5, dtype=np.int32)
    for k in range(600):
        t_dep_val[800 + k] = t_arr_val[k] + np.timedelta64(int(rng.uniform(6, 20) * 60), "s")
    snap_val_p = smoke_root / "snapshots_val.parquet"
    feat_val_p = smoke_root / "features_val.parquet"
    pq.write_table(
        pa.table({
            "id": np.array([f"ID_{i}" for i in range(n_val)]),
            "t_now_utc": np.repeat(base_ts, n_val),
            "station_key": st_keys, "ride_instance_id": rids, "stop_seq": seqs,
            "h_arr_min": hv, "t_sched_arr_utc": t_arr_val, "t_sched_dep_utc": t_dep_val,
            "d_ris": np.zeros(n_val, dtype=np.float32), "is_canceled_ris": np.zeros(n_val, dtype=np.int8),
            "service_date": dv, "y_delay_min": ydv, "y_canceled": ycv,
        }),
        snap_val_p,
    )
    pq.write_table(pa.table({"is_regional": is_rv, "h_arr_min": hv}), feat_val_p)
    _write_preds("val", muv, zv, clv, is_rv)

    n_t = 600
    is_rt, ht, zt, mut, ydt, yct, clt, _ = _mk_split(n_t, ["2026-11-24"], np.datetime64("2026-11-24T12:00:00"))
    _write_preds("test", mut, zt, clt, is_rt)
    _write_preds("knockon_slice_test", mut, zt, clt, is_rt)
    _write_preds("transfers_test_A", mut, zt, clt, is_rt)
    _write_preds("transfers_test_B", mut, zt, clt, is_rt)
    _write_preds("sample_routes_test", mut[:20], zt[:20], clt[:20], is_rt[:20])
    _write_preds("sample_routes_test_dep", mut[:20], zt[:20], clt[:20], is_rt[:20])

    pq.write_table(pa.table({"is_regional": is_rt, "h_arr_min": ht}), smoke_root / "features_test.parquet")
    pq.write_table(pa.table({"is_regional": is_rt, "h_arr_min": ht}), smoke_root / "features_knockon_slice_test.parquet")
    pq.write_table(pa.table({"is_regional_A": is_rt, "h_arr_min_A": ht, "is_regional_B": is_rt, "h_arr_min_B": ht}), smoke_root / "features_transfers_test.parquet")
    pq.write_table(pa.table({"is_regional_arr": is_rt[:20], "h_arr_min_arr": ht[:20], "is_regional_dep": is_rt[:20], "h_arr_min_dep": ht[:20]}), smoke_root / "features_sample_routes_test.parquet")

    cfg1, vm1, _, _, _ = fit_v2v3_blend_on_val(
        v2_preds_dir=v2_dir, v3_preds_dir=v3_dir,
        snapshot_val_path=snap_val_p, feature_val_path=feat_val_p,
        mc_draws=500, seed=42,
    )
    # Zero-leakage check: mutate test_delay_logits and ensure fitted Val blend config is identical
    np.save(v3_dir / "test_delay_logits.npy", np.full((n_t, NUM_BINS), -5.0, dtype=np.float16))
    cfg2, _, _, _, _ = fit_v2v3_blend_on_val(
        v2_preds_dir=v2_dir, v3_preds_dir=v3_dir,
        snapshot_val_path=snap_val_p, feature_val_path=feat_val_p,
        mc_draws=500, seed=42,
    )
    assert cfg1 == cfg2, "Zero-leakage check failed!"

    hb_t = np.where(ht < 30, "15m", "90m")
    tcat_t = np.where(is_rt == 1, "RE", "ICE")
    tr_buf = rng.uniform(6.0, 20.0, size=n_t).astype(np.float32)
    tr_mtr = np.full(n_t, 6.0, dtype=np.float32)
    eval_ds = EvalDatasets(
        snapshots_test=pd.DataFrame({"y_canceled": yct, "y_delay_min": ydt, "horizon_bucket": hb_t, "train_cat": tcat_t}),
        knockon_test=pd.DataFrame({"y_canceled": yct, "y_delay_min": ydt, "horizon_bucket": hb_t, "train_cat": tcat_t, "n_conflict_fv_late": np.ones(n_t), "max_conflict_fv_delay": np.full(n_t, 15.0)}),
        transfers_test=pd.DataFrame({"caught": (rng.random(n_t) < 0.7).astype(np.int8), "horizon_bucket": hb_t, "sched_buffer_min": tr_buf, "min_transfer_min": tr_mtr, "hub_station_key": np.where(np.arange(n_t) % 3 == 0, "hannover hbf", "berlin hbf")}),
        sample_routes_test=pd.DataFrame({"itinerary_id": np.repeat([f"s_{i}" for i in range(10)], 2), "corridor_name": np.repeat(["Syn"] * 10, 2), "n_legs": np.full(20, 2, dtype=np.int32), "leg_idx": np.tile([1, 2], 10), "transfer_sched_buf_min": np.tile([12.0, np.nan], 10), "itinerary_sched_dur_min": np.full(20, 60.0), "itinerary_actual_dur_min": np.full(20, 65.0), "itinerary_missed_connection": np.zeros(20, dtype=np.int8), "itinerary_any_canceled": np.zeros(20, dtype=np.int8)}),
    )
    base_p = smoke_root / "base.json"
    base_p.write_text(json.dumps({"models": {}, "sample_route_case_studies": []}), encoding="utf-8")
    res_p = smoke_root / "exp1_results.json"
    pay = evaluate_exp1_once(
        blend_cfg=cfg1, val_metrics=vm1, v2_preds_dir=v2_dir, v3_preds_dir=v3_dir,
        feature_files={
            "test": smoke_root / "features_test.parquet",
            "knockon_slice_test": smoke_root / "features_knockon_slice_test.parquet",
            "transfers_test": smoke_root / "features_transfers_test.parquet",
            "sample_routes_test": smoke_root / "features_sample_routes_test.parquet",
        },
        eval_ds=eval_ds, results_path=res_p, baseline_json_path=base_p, mc_draws=500, seed=42,
    )
    assert res_p.exists() and "hannover_transfer_metrics" in pay
    shutil.rmtree(smoke_root, ignore_errors=True)
    print("[exp1_blend][smoke PASSED]", json.dumps({"weights": cfg1["weights_by_regime"], "cancel": cfg1["cancel_blend"]}, indent=2))
    return cfg1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-preds-dir", type=Path, default=DEFAULT_V2_PREDS_DIR)
    parser.add_argument("--v3-preds-dir", type=Path, default=DEFAULT_V3_PREDS_DIR)
    parser.add_argument("--out-config", type=Path, default=DEFAULT_BLEND_CFG_PATH)
    parser.add_argument("--results-path", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--mc-draws", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    blend_cfg, val_metrics, _vp, _vc, _vl = fit_v2v3_blend_on_val(
        v2_preds_dir=args.v2_preds_dir,
        v3_preds_dir=args.v3_preds_dir,
        snapshot_val_path=SNAPSHOT_FILES["val"],
        feature_val_path=FEATURE_V3_FILES["val"],
        mc_draws=args.mc_draws,
        seed=args.seed,
    )
    args.out_config.parent.mkdir(parents=True, exist_ok=True)
    with args.out_config.open("w", encoding="utf-8") as f:
        json.dump(blend_cfg, f, indent=2)
    print(f"[exp1] Saved Val-fitted blend config -> {args.out_config}", flush=True)
    print(json.dumps(blend_cfg, indent=2), flush=True)

    evaluate_exp1_once(
        blend_cfg=blend_cfg,
        val_metrics=val_metrics,
        v2_preds_dir=args.v2_preds_dir,
        v3_preds_dir=args.v3_preds_dir,
        feature_files=FEATURE_V3_FILES,
        eval_ds=None,
        results_path=args.results_path,
        baseline_json_path=PHASE2_BASELINES_PATH,
        mc_draws=args.mc_draws,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
