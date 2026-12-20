"""Tier 2: Direct Pairwise Transfer-Catch Residual Head + Operator Hold-Time Features.

Trains a shallow, strongly regularized LightGBM residual logit booster strictly on
`snapshots_val.parquet` transfer pairs via 5-fold GroupKFold(service_date) (ZERO
test-set tuning!) anchored at `init_score = logit(p_copula)` from the calibrated
Student-t factor copula.

Key feature groups:
  1. Copula anchor & marginal geometry (`logit_p_copula`, `sched_buf`, `min_tr`, `slack`,
     `mean/std/q80/q90/p0/p_gt5/p_gt15/p_cancel` for incoming leg A & outgoing leg B,
     `expected_eff_margin`, `margin_z`, `pair_rho`, `norm_LA`, `norm_LB`).
  2. German rail operator hold-time (Anschluss-Wartezeitregelung) features:
     `regime_pair`, `is_fv_A/B`, `is_ice_A/B`, `is_ic_A/B`, `is_re_B`, `is_rb_B`,
     `is_sbahn_B`, `same_cat_family`, `max_hold_rule_min`, `in_hold_zone`,
     `hold_rescue_prob` (closed-form probability mass inside `[0, max_hold_rule_min]`
     shortfall), `is_late_evening`, `is_peak`, `is_weekend`, `obs_up_A/B`.

Evaluates read-only on held-out `transfers_test.parquet` (400,000 pairs) and persists
`transfer_residual_head.pkl` + `transfer_residual_head_report.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit
from sklearn.model_selection import GroupKFold

from pipeline.eval_harness import _transfer_slice_metrics
from pipeline.models.common import BIN_CENTERS

REGIME_PAIR_NAMES = ("FV->FV", "FV->RV", "RV->FV", "RV->RV")


def _regime_pair_indices(reg_a: np.ndarray, reg_b: np.ndarray) -> np.ndarray:
    return (2 * (np.asarray(reg_a) >= 0.5).astype(np.int8) + (np.asarray(reg_b) >= 0.5).astype(np.int8)).astype(np.int8)


def _scale_factor_L_by_regime_pair(
    L_a: np.ndarray,
    L_b: np.ndarray,
    reg_pair: np.ndarray,
    alpha_by_pair: dict[str, float],
    max_norm: float = 0.98,
) -> tuple[np.ndarray, np.ndarray]:
    scales = np.array([np.sqrt(max(0.0, float(alpha_by_pair[nm]))) for nm in REGIME_PAIR_NAMES], dtype=np.float32)
    sc = scales[reg_pair][:, None]

    def _proj(arr: np.ndarray) -> np.ndarray:
        out = np.asarray(arr, dtype=np.float32) * sc
        norms = np.linalg.norm(out, axis=-1, keepdims=True)
        proj = np.where(norms > max_norm, max_norm / np.maximum(norms, 1e-8), 1.0).astype(np.float32)
        return (out * proj).astype(np.float32)

    return _proj(L_a), _proj(L_b)


def _compute_copula_isolated(
    pmf_a: np.ndarray,
    pcan_a: np.ndarray,
    L_a: np.ndarray,
    pmf_b: np.ndarray,
    pcan_b: np.ndarray,
    L_b: np.ndarray,
    buf: np.ndarray,
    mtr: np.ndarray,
    *,
    nu: int,
    device_str: str,
    n_draws: int,
    seed: int,
) -> np.ndarray:
    """Run Torch MPS/CPU Student-t copula MC in a clean child process (avoids macOS OpenMP clash with LightGBM)."""
    with tempfile.TemporaryDirectory(prefix="tr_copula_") as td:
        in_p = Path(td) / "in.npz"
        out_p = Path(td) / "out.npy"
        np.savez(
            in_p,
            pmf_a=np.asarray(pmf_a, dtype=np.float32),
            pcan_a=np.asarray(pcan_a, dtype=np.float64),
            L_a=np.asarray(L_a, dtype=np.float32),
            pmf_b=np.asarray(pmf_b, dtype=np.float32),
            pcan_b=np.asarray(pcan_b, dtype=np.float64),
            L_b=np.asarray(L_b, dtype=np.float32),
            buf=np.asarray(buf, dtype=np.float32),
            mtr=np.asarray(mtr, dtype=np.float32),
        )
        env = os.environ.copy()
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{prev_pp}" if prev_pp else str(ROOT)
        cmd = [
            sys.executable,
            "-m",
            "pipeline.models.train_transfer_residual_head",
            "--copula-worker",
            str(in_p),
            str(out_p),
            "--copula-nu",
            str(int(nu)),
            "--device",
            str(device_str),
            "--mc-draws",
            str(int(n_draws)),
            "--seed",
            str(int(seed)),
        ]
        subprocess.run(cmd, check=True, cwd=str(ROOT), env=env)
        return np.load(out_p).astype(np.float64)

ROOT = Path(__file__).resolve().parent.parent.parent
FV_CATS = frozenset({"ICE", "IC", "EC", "ECE", "TGV", "RJ", "RJX", "NJ", "EN", "FLX", "D", "EST"})
ICE_CATS = frozenset({"ICE", "ECE", "TGV", "RJ", "RJX", "EST"})
IC_CATS = frozenset({"IC", "EC", "NJ", "EN", "FLX", "D"})
BC = np.asarray(BIN_CENTERS, dtype=np.float64)
BC2 = BC * BC

TRANSFER_RESIDUAL_FEATURE_NAMES: tuple[str, ...] = (
    "logit_p_copula",
    "p_copula",
    "sched_buf_min",
    "min_tr_min",
    "slack_min",
    "mean_a",
    "std_a",
    "q80_a",
    "q90_a",
    "p0_a",
    "pgt5_a",
    "pgt15_a",
    "pcan_a",
    "mean_b",
    "std_b",
    "q80_b",
    "q90_b",
    "p0_b",
    "pgt5_b",
    "pgt15_b",
    "pcan_b",
    "expected_eff_margin",
    "margin_z",
    "pair_rho",
    "norm_la",
    "norm_lb",
    "h_lead_a",
    "h_lead_b",
    "obs_up_a",
    "obs_up_b",
    "regime_pair",
    "is_fv_a",
    "is_fv_b",
    "is_ice_a",
    "is_ice_b",
    "is_ic_a",
    "is_ic_b",
    "is_re_b",
    "is_rb_b",
    "is_sbahn_b",
    "same_cat_family",
    "is_late_evening",
    "is_peak",
    "is_weekend",
    "max_hold_rule_min",
    "in_hold_zone",
    "hold_rescue_prob",
    "margin_plus_hold",
)


def _logit_safe(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _pmf_summary_stats(pmf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = np.asarray(pmf, dtype=np.float64)
    mean = p @ BC
    var = np.maximum(0.0, (p @ BC2) - mean * mean)
    std = np.sqrt(var)
    cdf = np.cumsum(p, axis=1)
    cdf[:, -1] = 1.0
    q80 = BC[np.argmax(cdf >= 0.80, axis=1)]
    q90 = BC[np.argmax(cdf >= 0.90, axis=1)]
    p0 = p[:, 0]
    pgt5 = np.sum(p[:, 5:], axis=1)
    pgt15 = np.sum(p[:, 9:], axis=1)
    return mean, std, q80, q90, p0, pgt5, pgt15


def _compute_hold_rescue_mass(
    pmf_a: np.ndarray,
    pmf_b: np.ndarray,
    slack_min: np.ndarray,
    max_hold_min: np.ndarray,
) -> np.ndarray:
    """Closed-form independent probability mass of shortfall inside `(0, max_hold_min]`."""
    n = len(slack_min)
    out = np.zeros(n, dtype=np.float64)
    active = max_hold_min > 0.25
    if not np.any(active):
        return out
    idx = np.where(active)[0]
    pa = np.asarray(pmf_a[idx], dtype=np.float64)
    pb = np.asarray(pmf_b[idx], dtype=np.float64)
    cdf_a = np.cumsum(pa, axis=1)
    cdf_a[:, -1] = 1.0
    # For each outgoing delay center b_j, shortfall in (0, H] <=> d_a in (b_j + slack, b_j + slack + H]
    sl = slack_min[idx][:, None]  # (M, 1)
    hm = max_hold_min[idx][:, None]  # (M, 1)
    lo_thr = BC[None, :] + sl  # (M, 20)
    hi_thr = lo_thr + hm  # (M, 20)
    # Approximate CDF at thresholds via bin centers searchsorted
    lo_bin = np.clip(np.searchsorted(BC, lo_thr, side="right") - 1, -1, len(BC) - 1)
    hi_bin = np.clip(np.searchsorted(BC, hi_thr, side="right") - 1, -1, len(BC) - 1)
    rows = np.arange(len(idx))[:, None]
    c_lo = np.where(lo_bin >= 0, cdf_a[rows, np.maximum(lo_bin, 0)], 0.0)
    c_hi = np.where(hi_bin >= 0, cdf_a[rows, np.maximum(hi_bin, 0)], 0.0)
    out[idx] = np.sum(pb * np.maximum(0.0, c_hi - c_lo), axis=1)
    return out


def build_transfer_residual_features(
    *,
    p_copula: np.ndarray,
    pmf_a: np.ndarray,
    pcan_a: np.ndarray,
    L_a: np.ndarray,
    pmf_b: np.ndarray,
    pcan_b: np.ndarray,
    L_b: np.ndarray,
    sched_buf_min: np.ndarray,
    min_tr_min: np.ndarray,
    is_fv_a: np.ndarray,
    is_fv_b: np.ndarray,
    cat_a: np.ndarray | None = None,
    cat_b: np.ndarray | None = None,
    h_lead_a: np.ndarray | None = None,
    h_lead_b: np.ndarray | None = None,
    obs_up_a: np.ndarray | None = None,
    obs_up_b: np.ndarray | None = None,
    tod_hour: np.ndarray | None = None,
    is_weekend: np.ndarray | None = None,
) -> np.ndarray:
    """Build deterministic causal pairwise transfer-catch + operator hold-time feature matrix."""
    n = len(p_copula)
    p_cop = np.clip(np.asarray(p_copula, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    lgt_cop = _logit_safe(p_cop)

    buf = np.asarray(sched_buf_min, dtype=np.float64)
    mtr = np.asarray(min_tr_min, dtype=np.float64)
    slack = buf - mtr

    mean_a, std_a, q80_a, q90_a, p0_a, pgt5_a, pgt15_a = _pmf_summary_stats(pmf_a)
    mean_b, std_b, q80_b, q90_b, p0_b, pgt5_b, pgt15_b = _pmf_summary_stats(pmf_b)
    pca = np.clip(np.asarray(pcan_a, dtype=np.float64), 0.0, 1.0)
    pcb = np.clip(np.asarray(pcan_b, dtype=np.float64), 0.0, 1.0)

    eff_margin = slack + mean_b - mean_a
    margin_z = eff_margin / np.sqrt(std_a * std_a + std_b * std_b + 1.0)

    la = np.asarray(L_a, dtype=np.float64)
    lb = np.asarray(L_b, dtype=np.float64)
    pair_rho = np.sum(la * lb, axis=1)
    norm_la = np.linalg.norm(la, axis=1)
    norm_lb = np.linalg.norm(lb, axis=1)

    fv_a = (np.asarray(is_fv_a) >= 0.5).astype(np.float64)
    fv_b = (np.asarray(is_fv_b) >= 0.5).astype(np.float64)
    rp = _regime_pair_indices((1.0 - fv_a).astype(np.int8), (1.0 - fv_b).astype(np.int8)).astype(np.float64)

    if cat_a is not None:
        ca_u = np.char.upper(np.asarray(cat_a, dtype=str))
        is_ice_a = np.isin(ca_u, list(ICE_CATS)).astype(np.float64)
        is_ic_a = np.isin(ca_u, list(IC_CATS)).astype(np.float64)
    else:
        ca_u = np.where(fv_a >= 0.5, "ICE", "RE")
        is_ice_a = fv_a.copy()
        is_ic_a = np.zeros(n, dtype=np.float64)

    if cat_b is not None:
        cb_u = np.char.upper(np.asarray(cat_b, dtype=str))
        is_ice_b = np.isin(cb_u, list(ICE_CATS)).astype(np.float64)
        is_ic_b = np.isin(cb_u, list(IC_CATS)).astype(np.float64)
        is_re_b = np.isin(cb_u, ["RE", "IRE", "MEX", "FEX", "RRX"]).astype(np.float64)
        is_sbahn_b = np.isin(cb_u, ["S", "DBS"]).astype(np.float64)
        is_rb_b = ((fv_b < 0.5) & (is_re_b < 0.5) & (is_sbahn_b < 0.5)).astype(np.float64)
    else:
        cb_u = np.where(fv_b >= 0.5, "ICE", "RE")
        is_ice_b = fv_b.copy()
        is_ic_b = np.zeros(n, dtype=np.float64)
        is_re_b = (1.0 - fv_b) * 0.5
        is_rb_b = (1.0 - fv_b) * 0.5
        is_sbahn_b = np.zeros(n, dtype=np.float64)

    same_cat_fam = ((fv_a == fv_b) & ((ca_u == cb_u) | (fv_a >= 0.5))).astype(np.float64)

    hl_a = np.nan_to_num(np.asarray(h_lead_a, dtype=np.float64), nan=45.0) if h_lead_a is not None else np.full(n, 45.0)
    hl_b = np.nan_to_num(np.asarray(h_lead_b, dtype=np.float64), nan=60.0) if h_lead_b is not None else np.full(n, 60.0)
    ou_a = (np.nan_to_num(np.asarray(obs_up_a, dtype=np.float64), nan=0.0) >= 0.5).astype(np.float64) if obs_up_a is not None else np.zeros(n)
    ou_b = (np.nan_to_num(np.asarray(obs_up_b, dtype=np.float64), nan=0.0) >= 0.5).astype(np.float64) if obs_up_b is not None else np.zeros(n)

    if tod_hour is not None:
        hr = np.mod(np.nan_to_num(np.asarray(tod_hour, dtype=np.float64), nan=12.0), 24.0)
        is_late_ev = ((hr >= 21.0) | (hr <= 4.0)).astype(np.float64)
        is_peak = (((hr >= 7.0) & (hr <= 9.5)) | ((hr >= 16.0) & (hr <= 19.0))).astype(np.float64)
    else:
        is_late_ev = np.zeros(n, dtype=np.float64)
        is_peak = np.zeros(n, dtype=np.float64)

    is_wknd = (np.nan_to_num(np.asarray(is_weekend, dtype=np.float64), nan=0.0) >= 0.5).astype(np.float64) if is_weekend is not None else np.zeros(n)

    # DB Anschluss-Wartezeitregelung max hold window (minutes)
    # FV->FV: 10m (15m late evening); FV->RE/RB: 5m (10m late evening); RV->RE/RB: 5m (8m late evening);
    # any->S-Bahn or RV->FV: 0m
    max_hold = np.zeros(n, dtype=np.float64)
    m_fv_fv = (fv_a >= 0.5) & (fv_b >= 0.5)
    m_fv_reg = (fv_a >= 0.5) & (fv_b < 0.5) & (is_sbahn_b < 0.5)
    m_rv_reg = (fv_a < 0.5) & (fv_b < 0.5) & (is_sbahn_b < 0.5)
    max_hold = np.where(m_fv_fv, 10.0 + 5.0 * is_late_ev, max_hold)
    max_hold = np.where(m_fv_reg, 5.0 + 5.0 * is_late_ev, max_hold)
    max_hold = np.where(m_rv_reg, 5.0 + 3.0 * is_late_ev, max_hold)

    in_hold_zone = ((eff_margin >= -max_hold) & (eff_margin <= 5.0) & (max_hold > 0.0)).astype(np.float64)
    hold_rescue = _compute_hold_rescue_mass(pmf_a, pmf_b, slack, max_hold)
    margin_plus_hold = eff_margin + max_hold

    cols = [
        lgt_cop, p_cop, buf, mtr, slack,
        mean_a, std_a, q80_a, q90_a, p0_a, pgt5_a, pgt15_a, pca,
        mean_b, std_b, q80_b, q90_b, p0_b, pgt5_b, pgt15_b, pcb,
        eff_margin, margin_z, pair_rho, norm_la, norm_lb,
        hl_a, hl_b, ou_a, ou_b,
        rp, fv_a, fv_b, is_ice_a, is_ice_b, is_ic_a, is_ic_b,
        is_re_b, is_rb_b, is_sbahn_b, same_cat_fam,
        is_late_ev, is_peak, is_wknd,
        max_hold, in_hold_zone, hold_rescue, margin_plus_hold,
    ]
    assert len(cols) == len(TRANSFER_RESIDUAL_FEATURE_NAMES)
    return np.column_stack(cols).astype(np.float32)


def predict_transfer_residual(
    artifact: dict[str, Any],
    X: np.ndarray,
    p_copula: np.ndarray,
) -> np.ndarray:
    """Apply saved LightGBM transfer-catch residual head anchored on `logit(p_copula)`."""
    lgt_base = _logit_safe(p_copula)
    gamma = float(artifact.get("gamma", 1.0))
    model_str = artifact.get("model_str")
    booster = artifact.get("_booster")
    if booster is None and model_str:
        import lightgbm as lgb

        booster = lgb.Booster(model_str=model_str)
        artifact["_booster"] = booster
    if booster is None or gamma <= 0.0:
        return np.clip(np.asarray(p_copula, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    delta = booster.predict(X, raw_score=True).astype(np.float64)
    return np.clip(expit(lgt_base + gamma * delta), 1e-6, 1.0 - 1e-6)


def _logits_to_pmf(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(1e-4, float(temp))
    z -= np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(np.sum(e, axis=1, keepdims=True), 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "data" / "processed" / "models_v5")
    parser.add_argument("--snap-dir", type=Path, default=ROOT / "data" / "processed" / "snapshots_v5")
    parser.add_argument("--out-artifact", type=Path, default=ROOT / "data" / "processed" / "models_v5" / "iter9_ens" / "transfer_residual_head.pkl")
    parser.add_argument("--out-report", type=Path, default=ROOT / "data" / "processed" / "benchmarks_v5" / "transfer_residual_head_report.json")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--mc-draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copula-worker", nargs=2, default=None, metavar=("IN_NPZ", "OUT_NPY"))
    parser.add_argument("--pairs-worker", nargs=2, default=None, metavar=("VAL_PARQUET", "OUT_NPZ"))
    parser.add_argument("--copula-nu", type=int, default=8)
    args = parser.parse_args()

    if args.pairs_worker is not None:
        from pipeline.models.train_iter7_gnn_v2 import build_val_transfer_pairs_from_snapshots

        vp = build_val_transfer_pairs_from_snapshots(Path(args.pairs_worker[0]), max_pairs_per_bucket=50_000)
        np.savez(args.pairs_worker[1], **vp)
        return

    if args.copula_worker is not None:
        from pipeline.models.het_st_gat import resolve_device
        from pipeline.models.tune_student_t_copula import compute_student_t_copula_transfer_probs_mc

        dev = resolve_device(args.device)
        z = np.load(args.copula_worker[0], allow_pickle=False)
        p_out = compute_student_t_copula_transfer_probs_mc(
            z["pmf_a"], z["pcan_a"], z["L_a"],
            z["pmf_b"], z["pcan_b"], z["L_b"],
            z["buf"], z["mtr"],
            nu=int(args.copula_nu), device=dev, n_draws=int(args.mc_draws), seed=int(args.seed),
        )
        np.save(args.copula_worker[1], p_out)
        return

    import lightgbm as lgb

    t0 = time.time()
    ens_dir = args.models_dir / "iter9_ens"
    cfg = json.loads((ens_dir / "ensemble_config.json").read_text(encoding="utf-8"))
    st_cfg = json.loads((ens_dir / "student_t_copula_params.json").read_text(encoding="utf-8"))
    nu = int(st_cfg.get("nu", 8))
    alpha_map = dict(st_cfg.get("alpha_by_regime_pair") or {k: 1.0 for k in REGIME_PAIR_NAMES})
    l_src = str((cfg.get("copula_factor_source") or {}).get("name", "seq_gnn"))
    if not (args.models_dir / l_src / "preds" / "val_factor_L.npy").exists():
        l_src = "iter7"
    t_rv = float((cfg.get("temperature_by_regime") or {}).get("RV", 1.0))

    # Load cancel stacker for exact parity with calibrated v5
    with (ens_dir / "cancel_stacker.pkl").open("rb") as f:
        can_st = pickle.load(f)

    def _eval_cancel(pref: str, idx: np.ndarray | None = None) -> np.ndarray:
        if can_st.get("method") == "nn_logit_pool":
            comps = list(can_st["active_components"])
            w = np.asarray(can_st["weights"], dtype=np.float64)
            b = float(can_st.get("intercept", 0.0))
            z = None
            for wi, nm in zip(w, comps):
                arr = np.load(args.models_dir / nm / "preds" / f"{pref}_cancel_logits.npy", mmap_mode="r")
                sub = np.clip(np.asarray(arr[idx] if idx is not None else arr, dtype=np.float64), -15.0, 15.0)
                z = (wi * sub) if z is None else (z + wi * sub)
            return np.clip(expit(z + b), 1e-6, 1.0 - 1e-6)
        arr = np.load(ens_dir / "preds" / f"{pref}_cancel_logits.npy", mmap_mode="r")
        sub = np.asarray(arr[idx] if idx is not None else arr, dtype=np.float64)
        return np.clip(expit(sub), 1e-6, 1.0 - 1e-6)

    # 1. Build Val transfer pairs strictly from snapshots_val.parquet
    val_p = args.snap_dir / "snapshots_val.parquet"
    val_df = pq.read_table(
        val_p,
        columns=["service_date", "train_cat", "h_arr_min", "has_obs_upstream", "t_sched_arr_local", "is_weekend"],
    ).to_pandas()
    with tempfile.TemporaryDirectory(prefix="tr_pairs_") as td_p:
        p_out = Path(td_p) / "pairs.npz"
        env = os.environ.copy()
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{prev_pp}" if prev_pp else str(ROOT)
        subprocess.run(
            [sys.executable, "-m", "pipeline.models.train_transfer_residual_head", "--pairs-worker", str(val_p), str(p_out)],
            check=True,
            cwd=str(ROOT),
            env=env,
        )
        with np.load(p_out, allow_pickle=False) as zp:
            val_pairs = {k: zp[k].copy() for k in zp.files}
    u = val_pairs["u_row"]
    v = val_pairs["v_row"]
    y_val = val_pairs["caught"].astype(np.float64)
    buf_val = val_pairs["sched_buf"].astype(np.float32)
    mtr_val = val_pairs["min_tr"].astype(np.float32)
    dates_val = val_df["service_date"].astype(str).to_numpy()[u]

    uniq_idx, inv_idx = np.unique(np.concatenate([u, v]), return_inverse=True)
    u_loc = inv_idx[: len(u)]
    v_loc = inv_idx[len(u) :]

    cats_all = val_df["train_cat"].astype(str).to_numpy()
    is_fv_all = np.isin(cats_all, list(FV_CATS))
    dl_full = np.load(ens_dir / "preds" / "val_delay_logits.npy", mmap_mode="r")
    L_full = np.load(args.models_dir / l_src / "preds" / "val_factor_L.npy", mmap_mode="r")

    dl_u = np.asarray(dl_full[uniq_idx], dtype=np.float64)
    pmf_u = _logits_to_pmf(dl_u, 1.0)
    if abs(t_rv - 1.0) > 1e-6:
        rv_u = ~is_fv_all[uniq_idx]
        pmf_u[rv_u] = _logits_to_pmf(dl_u[rv_u], t_rv)
    pcan_u = _eval_cancel("val", uniq_idx)
    L_u = np.asarray(L_full[uniq_idx], dtype=np.float32)

    rp_val = _regime_pair_indices((~is_fv_all[u]).astype(np.int8), (~is_fv_all[v]).astype(np.int8))
    La_val, Lb_val = _scale_factor_L_by_regime_pair(L_u[u_loc], L_u[v_loc], rp_val, alpha_map)
    p_cop_val = _compute_copula_isolated(
        pmf_u[u_loc], pcan_u[u_loc], La_val,
        pmf_u[v_loc], pcan_u[v_loc], Lb_val,
        buf_val, mtr_val, nu=nu, device_str=args.device, n_draws=args.mc_draws, seed=args.seed,
    )

    tod_hr_all = val_df["t_sched_arr_local"].dt.hour.to_numpy(dtype=np.float32)
    h_all = val_df["h_arr_min"].to_numpy(dtype=np.float32)
    obs_all = val_df["has_obs_upstream"].to_numpy(dtype=np.float32)
    wknd_all = val_df["is_weekend"].to_numpy(dtype=np.float32)

    X_val = build_transfer_residual_features(
        p_copula=p_cop_val,
        pmf_a=pmf_u[u_loc], pcan_a=pcan_u[u_loc], L_a=La_val,
        pmf_b=pmf_u[v_loc], pcan_b=pcan_u[v_loc], L_b=Lb_val,
        sched_buf_min=buf_val, min_tr_min=mtr_val,
        is_fv_a=is_fv_all[u], is_fv_b=is_fv_all[v],
        cat_a=cats_all[u], cat_b=cats_all[v],
        h_lead_a=h_all[u], h_lead_b=h_all[v],
        obs_up_a=obs_all[u], obs_up_b=obs_all[v],
        tod_hour=tod_hr_all[u], is_weekend=wknd_all[u],
    )
    init_val = _logit_safe(p_cop_val)

    # 2. Train 5-fold GroupKFold(service_date) LightGBM residual head strictly on Val
    lgb_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 250,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 5.0,
        "reg_lambda": 25.0,
        "n_jobs": 8,
        "verbose": -1,
        "seed": args.seed,
    }
    gkf = GroupKFold(n_splits=5)
    oof_delta = np.zeros(len(y_val), dtype=np.float64)
    best_iters: list[int] = []
    for tr_i, va_i in gkf.split(X_val, y_val, groups=dates_val):
        dtr = lgb.Dataset(X_val[tr_i], label=y_val[tr_i], init_score=init_val[tr_i], feature_name=list(TRANSFER_RESIDUAL_FEATURE_NAMES))
        dva = lgb.Dataset(X_val[va_i], label=y_val[va_i], init_score=init_val[va_i], reference=dtr)
        bst = lgb.train(
            lgb_params,
            dtr,
            num_boost_round=400,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        best_iters.append(int(bst.best_iteration))
        oof_delta[va_i] = bst.predict(X_val[va_i], raw_score=True, num_iteration=bst.best_iteration)

    # Tune residual damping gamma in [0, 1] strictly on Val OOF Brier
    gamma_grid = np.linspace(0.0, 1.0, 21)
    best_gamma = 0.0
    best_val_br = float(np.mean((p_cop_val - y_val) ** 2))
    for g in gamma_grid:
        pg = expit(init_val + g * oof_delta)
        br = float(np.mean((pg - y_val) ** 2))
        if br < best_val_br - 1e-7:
            best_val_br = br
            best_gamma = float(g)

    p_oof_res = np.clip(expit(init_val + best_gamma * oof_delta), 1e-6, 1.0 - 1e-6)
    val_base_m = _transfer_slice_metrics(y_val, p_cop_val, np.ones(len(y_val), dtype=bool))
    val_res_m = _transfer_slice_metrics(y_val, p_oof_res, np.ones(len(y_val), dtype=bool))
    print(f"[transfer_head] Val base={val_base_m['brier']:.6f} ECE={val_base_m['ece_10bin']:.5f} -> OOF res(gamma={best_gamma:.2f})={val_res_m['brier']:.6f} ECE={val_res_m['ece_10bin']:.5f}", flush=True)

    # Fit final booster on all Val pairs using median OOF best_iteration
    final_rounds = max(25, int(np.median(best_iters)))
    dfull = lgb.Dataset(X_val, label=y_val, init_score=init_val, feature_name=list(TRANSFER_RESIDUAL_FEATURE_NAMES))
    final_bst = lgb.train(lgb_params, dfull, num_boost_round=final_rounds)
    importances = sorted(
        zip(TRANSFER_RESIDUAL_FEATURE_NAMES, [float(x) for x in final_bst.feature_importance(importance_type="gain")]),
        key=lambda kv: kv[1],
        reverse=True,
    )[:15]
    print("[transfer_head] Top-10 gain features:", [(k, round(v, 1)) for k, v in importances[:10]], flush=True)

    artifact = {
        "version": 1,
        "source_model": "iter9_ens",
        "copula_factor_source": l_src,
        "copula_nu": nu,
        "alpha_by_regime_pair": alpha_map,
        "feature_names": list(TRANSFER_RESIDUAL_FEATURE_NAMES),
        "gamma": round(best_gamma, 4),
        "n_trees": final_rounds,
        "model_str": final_bst.model_to_string(),
        "val_oof_base": val_base_m,
        "val_oof_residual": val_res_m,
    }

    # 3. Read-only evaluation on held-out transfers_test.parquet (400,000 pairs!)
    tr_df = pq.read_table(args.snap_dir / "transfers_test.parquet").to_pandas()
    dl_a = np.load(ens_dir / "preds" / "transfers_test_A_delay_logits.npy").astype(np.float64)
    dl_b = np.load(ens_dir / "preds" / "transfers_test_B_delay_logits.npy").astype(np.float64)
    cat_a_te = tr_df["train_cat_A"].astype(str).to_numpy()
    cat_b_te = tr_df["train_cat_B"].astype(str).to_numpy()
    is_fv_a_te = np.isin(cat_a_te, list(FV_CATS))
    is_fv_b_te = np.isin(cat_b_te, list(FV_CATS))
    rp_te = _regime_pair_indices((~is_fv_a_te).astype(np.int8), (~is_fv_b_te).astype(np.int8))

    pmf_a_te = _logits_to_pmf(dl_a, 1.0)
    pmf_b_te = _logits_to_pmf(dl_b, 1.0)
    if abs(t_rv - 1.0) > 1e-6:
        pmf_a_te[~is_fv_a_te] = _logits_to_pmf(dl_a[~is_fv_a_te], t_rv)
        pmf_b_te[~is_fv_b_te] = _logits_to_pmf(dl_b[~is_fv_b_te], t_rv)
    pcan_a_te = _eval_cancel("transfers_test_A")
    pcan_b_te = _eval_cancel("transfers_test_B")
    La_te = np.load(args.models_dir / l_src / "preds" / "transfers_test_A_factor_L.npy").astype(np.float32)
    Lb_te = np.load(args.models_dir / l_src / "preds" / "transfers_test_B_factor_L.npy").astype(np.float32)
    La_te_s, Lb_te_s = _scale_factor_L_by_regime_pair(La_te, Lb_te, rp_te, alpha_map)
    buf_te = tr_df["sched_buffer_min"].to_numpy(dtype=np.float32)
    mtr_te = tr_df["min_transfer_min"].to_numpy(dtype=np.float32)

    p_cop_te = _compute_copula_isolated(
        pmf_a_te, pcan_a_te, La_te_s, pmf_b_te, pcan_b_te, Lb_te_s,
        buf_te, mtr_te, nu=nu, device_str=args.device, n_draws=args.mc_draws, seed=args.seed,
    )
    tod_hr_te = tr_df["t_now_local"].dt.hour.to_numpy(dtype=np.float32)
    h_te = tr_df["horizon_min"].to_numpy(dtype=np.float32)
    X_te = build_transfer_residual_features(
        p_copula=p_cop_te,
        pmf_a=pmf_a_te, pcan_a=pcan_a_te, L_a=La_te_s,
        pmf_b=pmf_b_te, pcan_b=pcan_b_te, L_b=Lb_te_s,
        sched_buf_min=buf_te, min_tr_min=mtr_te,
        is_fv_a=is_fv_a_te, is_fv_b=is_fv_b_te,
        cat_a=cat_a_te, cat_b=cat_b_te,
        h_lead_a=h_te, h_lead_b=h_te + buf_te,
        obs_up_a=tr_df["has_obs_upstream_A"].to_numpy(dtype=np.float32),
        obs_up_b=tr_df["has_obs_upstream_B"].to_numpy(dtype=np.float32),
        tod_hour=tod_hr_te,
        is_weekend=tr_df["is_weekend"].to_numpy(dtype=np.float32),
    )
    p_res_te = predict_transfer_residual(artifact, X_te, p_cop_te)
    y_te = tr_df["caught"].to_numpy(dtype=np.float64)

    te_base = {
        "overall": _transfer_slice_metrics(y_te, p_cop_te, np.ones(len(y_te), dtype=bool)),
        "by_regime_pair": {nm: _transfer_slice_metrics(y_te, p_cop_te, rp_te == i) for i, nm in enumerate(REGIME_PAIR_NAMES)},
    }
    te_res = {
        "overall": _transfer_slice_metrics(y_te, p_res_te, np.ones(len(y_te), dtype=bool)),
        "by_regime_pair": {nm: _transfer_slice_metrics(y_te, p_res_te, rp_te == i) for i, nm in enumerate(REGIME_PAIR_NAMES)},
    }
    print(f"[transfer_head] Read-only transfers_test: base Brier={te_base['overall']['brier']:.6f} ECE={te_base['overall']['ece_10bin']:.5f} AUC={te_base['overall']['roc_auc']:.5f} -> res Brier={te_res['overall']['brier']:.6f} ECE={te_res['overall']['ece_10bin']:.5f} AUC={te_res['overall']['roc_auc']:.5f}", flush=True)
    for nm in REGIME_PAIR_NAMES:
        print(f"  [{nm}] base Br={te_base['by_regime_pair'][nm]['brier']:.5f} ECE={te_base['by_regime_pair'][nm]['ece_10bin']:.5f} -> res Br={te_res['by_regime_pair'][nm]['brier']:.5f} ECE={te_res['by_regime_pair'][nm]['ece_10bin']:.5f}", flush=True)

    # Persist artifact (without non-picklable _booster cache)
    artifact_save = {k: v for k, v in artifact.items() if k != "_booster"}
    args.out_artifact.parent.mkdir(parents=True, exist_ok=True)
    with args.out_artifact.open("wb") as f:
        pickle.dump(artifact_save, f)

    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "artifact_path": str(args.out_artifact),
        "copula_factor_source": l_src,
        "copula_nu": nu,
        "gamma": round(best_gamma, 4),
        "n_trees": final_rounds,
        "top_features_gain": [(k, round(v, 2)) for k, v in importances],
        "val_oof_base": val_base_m,
        "val_oof_residual": val_res_m,
        "readonly_transfers_test_base": te_base,
        "readonly_transfers_test_residual": te_res,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[transfer_head] Saved artifact & report ({report['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
