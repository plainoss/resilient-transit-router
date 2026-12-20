"""Strictly Val-only blocked-CV recalibration for Model Generation v5 (`iter9_ens`).

Fits ONLY on `snapshots_val.parquet` via GroupKFold(service_date) (ZERO test-set tuning):
  1. Non-negative cancel logit pool (`w_m >= 0`, no negative collinear component weights,
     no double-penalizing `has_obs_upstream` offset) replacing unconstrained logistic stacker.
  2. RV delay temperature `T_RV` tuned via Val GroupKFold minimizing `NLL + 0.25 * CRPS`.
  3. Copula factor source selection (`iter7` vs `iter9` vs `seq_gnn`) and Student-t
     `(nu, alpha_by_regime_pair)` refit strictly on Val transfer pairs via GroupKFold(service_date).

Evaluates read-only on held-out `snapshots_test` and `transfers_test`, optionally updates
`data/processed/models_v5/iter9_ens/{ensemble_config.json,cancel_stacker.pkl,student_t_copula_params.json}`,
and writes `data/processed/benchmarks_v5/v5_val_calib_report.json`.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from pipeline.eval_harness import _transfer_slice_metrics
from pipeline.models.common import BIN_CENTERS, BIN_EDGES, compute_pmf_crps
from pipeline.models.het_st_gat import resolve_device
from pipeline.models.train_iter7_gnn_v2 import build_val_transfer_pairs_from_snapshots
from pipeline.models.tune_student_t_copula import (
    REGIME_PAIR_NAMES,
    compute_student_t_copula_transfer_probs_mc,
    regime_pair_indices,
    scale_factor_L_by_regime_pair,
    tune_student_t_on_val,
)

ROOT = Path(__file__).resolve().parent.parent.parent
FV_CATS = frozenset({"ICE", "IC", "EC", "ECE", "TGV", "RJ", "RJX", "NJ", "EN", "FLX", "D", "EST"})
CANCEL_COMPS = ("iter5", "iter7", "iter9", "hurdle_moln", "seq_gnn")
RV_TEMP_GRID = (0.98, 1.00, 1.02, 1.04, 1.06, 1.08)


def _logits_to_pmf(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(1e-4, float(temp))
    z -= np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(np.sum(e, axis=1, keepdims=True), 1e-12)


def fit_nonneg_cancel_stacker_val(
    models_dir: Path,
    y_can: np.ndarray,
    dates: np.ndarray,
    *,
    comps: tuple[str, ...] = CANCEL_COMPS,
    reg_l2: float = 1e-4,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit non-negative cancel logit pool strictly via 5-fold GroupKFold(service_date) on Val."""
    X_lgt = np.column_stack(
        [
            np.clip(np.load(models_dir / c / "preds" / "val_cancel_logits.npy").astype(np.float64), -15.0, 15.0)
            for c in comps
        ]
    )
    k = len(comps)
    u = 1.0 / float(k)

    def _fit_subset(Xt: np.ndarray, yt: np.ndarray) -> np.ndarray:
        def _obj(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:k]
            b = params[k]
            z = Xt @ w + b
            ll = float(np.mean(np.logaddexp(0.0, z) - yt * z)) + reg_l2 * float(np.sum((w - u) ** 2))
            p = expit(z)
            g_z = (p - yt) / float(len(yt))
            g_w = Xt.T @ g_z + 2.0 * reg_l2 * (w - u)
            g_b = float(np.sum(g_z))
            return ll, np.append(g_w, g_b)

        res = minimize(
            _obj,
            np.array([u] * k + [0.0], dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, 2.0)] * k + [(-2.0, 2.0)],
        )
        return res.x

    gkf = GroupKFold(n_splits=5)
    oof_p = np.empty(len(y_can), dtype=np.float64)
    fold_params: list[np.ndarray] = []
    rng = np.random.default_rng(seed)
    for tr, va in gkf.split(X_lgt, y_can, groups=dates):
        tr_sub = rng.choice(tr, size=min(1_000_000, len(tr)), replace=False)
        px = _fit_subset(X_lgt[tr_sub], y_can[tr_sub])
        fold_params.append(px)
        oof_p[va] = expit(X_lgt[va] @ px[:k] + px[k])

    full_sub = rng.choice(len(y_can), size=min(1_500_000, len(y_can)), replace=False)
    full_px = _fit_subset(X_lgt[full_sub], y_can[full_sub])
    return {
        "method": "nn_logit_pool",
        "cv_mode": "GroupKFold(service_date, k=5)",
        "active_components": list(comps),
        "weights": [round(float(x), 6) for x in full_px[:k]],
        "intercept": round(float(full_px[k]), 6),
        "include_obs_shift": False,
        "obs_upstream_logit_shift": 0.0,
        "calibrator_method": "raw",
        "calibrator": None,
        "oof_p": oof_p,
        "val_oof_brier": round(float(brier_score_loss(y_can, oof_p)), 6),
        "val_oof_logloss": round(float(log_loss(y_can, np.clip(oof_p, 1e-6, 1.0 - 1e-6))), 6),
        "val_oof_auc": round(float(roc_auc_score(y_can, oof_p)), 5),
        "fold_mean_weights": [round(float(x), 6) for x in np.mean(fold_params, axis=0)[:k]],
    }


def tune_rv_temperature_val(
    val_delay_logits: np.ndarray,
    y_delay: np.ndarray,
    y_can: np.ndarray,
    is_rv: np.ndarray,
    dates: np.ndarray,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Tune RV temperature strictly on Val GroupKFold(service_date) optimizing NLL + 0.25 * CRPS."""
    rv_nc = (y_can == 0) & is_rv
    idx = np.where(rv_nc)[0]
    rng = np.random.default_rng(seed)
    if len(idx) > 600_000:
        idx = rng.choice(idx, size=600_000, replace=False)
    dl = np.asarray(val_delay_logits[idx], dtype=np.float64)
    y = y_delay[idx]
    d_sub = dates[idx]
    edges = np.asarray(BIN_EDGES[1:-1], dtype=np.float64)
    yb = np.searchsorted(edges, y, side="right")
    bc = np.asarray(BIN_CENTERS, dtype=np.float64)

    gkf = GroupKFold(n_splits=5)
    grid_stats: list[dict[str, Any]] = []
    fold_best: list[float] = []

    pmf_by_t = {t: _logits_to_pmf(dl, t) for t in RV_TEMP_GRID}
    for t in RV_TEMP_GRID:
        pmf = pmf_by_t[t]
        crps = float(compute_pmf_crps(pmf, y))
        nll = float(-np.mean(np.log(np.clip(pmf[np.arange(len(yb)), yb], 1e-9, 1.0))))
        mean = pmf @ bc
        std = float(np.sqrt(np.maximum(0.0, (pmf @ (bc**2)) - mean**2)).mean())
        comp = nll + 0.25 * crps
        grid_stats.append(
            {
                "T_RV": t,
                "val_crps": round(crps, 6),
                "val_nll": round(nll, 6),
                "val_composite": round(comp, 6),
                "mean_pred_std": round(std, 4),
            }
        )

    for tr, _va in gkf.split(dl, y, groups=d_sub):
        best_t = min(
            RV_TEMP_GRID,
            key=lambda t: float(-np.mean(np.log(np.clip(pmf_by_t[t][tr, yb[tr]], 1e-9, 1.0))))
            + 0.25 * float(compute_pmf_crps(pmf_by_t[t][tr], y[tr])),
        )
        fold_best.append(best_t)

    selected_t = float(np.median(fold_best))
    return {
        "selected_T_RV": selected_t,
        "fold_selected": fold_best,
        "grid": grid_stats,
    }


def _should_replace_cancel_stacker(existing_val_brier: float | None, new_val_brier: float) -> bool:
    """Only replace an existing cancel stacker when the candidate strictly improves Val OOF Brier."""
    if existing_val_brier is None or not np.isfinite(existing_val_brier):
        return True
    return float(new_val_brier) < float(existing_val_brier)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "data" / "processed" / "models_v5")
    parser.add_argument("--snap-dir", type=Path, default=ROOT / "data" / "processed" / "snapshots_v5")
    parser.add_argument("--out-report", type=Path, default=ROOT / "data" / "processed" / "benchmarks_v5" / "v5_val_calib_report.json")
    parser.add_argument("--apply", action="store_true", help="Write calibrated artifacts into models_dir/iter9_ens")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--mc-draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    device = resolve_device(args.device)
    ens_dir = args.models_dir / "iter9_ens"
    val_p = args.snap_dir / "snapshots_val.parquet"

    val_df = pq.read_table(
        val_p,
        columns=["service_date", "train_cat", "h_arr_min", "has_obs_upstream", "is_canceled_ris", "y_delay_min", "y_canceled"],
    ).to_pandas()
    y_can = val_df["y_canceled"].to_numpy(dtype=np.float64)
    y_del = val_df["y_delay_min"].to_numpy(dtype=np.float64)
    dates = val_df["service_date"].astype(str).to_numpy()
    is_fv = val_df["train_cat"].astype(str).isin(FV_CATS).to_numpy()
    is_rv = ~is_fv

    print(f"[calib_v5_val] Loaded Val n={len(val_df):,} on device={device}", flush=True)

    # 1. Non-negative cancel stacker strictly on Val GroupKFold (guarded against Val Brier regression)
    can_fit = fit_nonneg_cancel_stacker_val(args.models_dir, y_can, dates, seed=args.seed)
    val_pcan_new = can_fit.pop("oof_p")
    existing_val_cl_p = ens_dir / "preds" / "val_cancel_logits.npy"
    existing_val_brier: float | None = None
    existing_val_pcan: np.ndarray | None = None
    if existing_val_cl_p.exists():
        existing_val_pcan = expit(np.load(existing_val_cl_p).astype(np.float64))
        existing_val_brier = round(float(brier_score_loss(y_can, existing_val_pcan)), 6)
    replace_cancel = _should_replace_cancel_stacker(existing_val_brier, float(can_fit["val_oof_brier"]))
    val_pcan_used = val_pcan_new if replace_cancel or existing_val_pcan is None else existing_val_pcan
    can_fit["existing_val_oof_brier"] = existing_val_brier
    can_fit["replaced_cancel_stacker"] = replace_cancel
    print(f"[calib_v5_val] NN cancel stacker (replace={replace_cancel}, existing_val_brier={existing_val_brier}): {json.dumps({k: v for k, v in can_fit.items() if k != 'calibrator'})}", flush=True)

    # 2. RV temperature strictly on Val GroupKFold
    val_dl_ens = np.load(ens_dir / "preds" / "val_delay_logits.npy", mmap_mode="r")
    rv_t_res = tune_rv_temperature_val(val_dl_ens, y_del, y_can, is_rv, dates, seed=args.seed)
    t_rv = float(rv_t_res["selected_T_RV"])
    print(f"[calib_v5_val] RV temp selected={t_rv}: {rv_t_res['grid']}", flush=True)

    # 3. Compare copula L_16 source (iter7 vs iter9 vs seq_gnn) & fit Student-t strictly on Val transfer pairs
    val_pairs = build_val_transfer_pairs_from_snapshots(val_p, max_pairs_per_bucket=50_000)
    u = val_pairs["u_row"]
    v = val_pairs["v_row"]
    uniq_idx, inv_idx = np.unique(np.concatenate([u, v]), return_inverse=True)
    u_loc = inv_idx[: len(u)]
    v_loc = inv_idx[len(u) :]
    local_pairs = {
        "u_row": u_loc,
        "v_row": v_loc,
        "sched_buf": val_pairs["sched_buf"],
        "min_tr": val_pairs["min_tr"],
        "caught": val_pairs["caught"],
    }
    dl_uniq = np.asarray(val_dl_ens[uniq_idx], dtype=np.float64)
    is_rv_uniq = is_rv[uniq_idx]
    pmf_uniq = _logits_to_pmf(dl_uniq, 1.0)
    if abs(t_rv - 1.0) > 1e-6:
        pmf_uniq[is_rv_uniq] = _logits_to_pmf(dl_uniq[is_rv_uniq], t_rv)
    pcan_uniq = val_pcan_used[uniq_idx]
    reg_uniq = is_rv_uniq.astype(np.int8)
    pair_dates = dates[u]

    src_reports: dict[str, Any] = {}
    best_src = "iter7"
    best_src_brier = float("inf")
    best_nu = 8
    best_alpha = {k: 1.0 for k in REGIME_PAIR_NAMES}
    best_val_rep: dict[str, Any] = {}

    for src_nm in ("iter7", "iter9", "seq_gnn"):
        L_full = np.load(args.models_dir / src_nm / "preds" / "val_factor_L.npy", mmap_mode="r")
        L_uniq = np.asarray(L_full[uniq_idx], dtype=np.float32)
        nu_s, alpha_s, rep_s = tune_student_t_on_val(
            val_pmf=pmf_uniq,
            val_pcan=pcan_uniq,
            val_L=L_uniq,
            val_is_reg=reg_uniq,
            val_tr_pairs=local_pairs,
            device=device,
            pair_dates=pair_dates,
            n_draws=args.mc_draws,
            seed=args.seed,
        )
        best_row = min(rep_s["nu_sweep"], key=lambda r: float(r["val_cv_brier"]))
        br_s = float(best_row["val_cv_brier"])
        src_reports[src_nm] = {
            "selected_nu": nu_s,
            "selected_alpha_by_regime_pair": alpha_s,
            "val_cv_brier": br_s,
            "val_cv_ece": float(best_row["val_cv_ece"]),
            "val_cv_auc": float(best_row["val_cv_auc"]),
        }
        print(f"[calib_v5_val] L_16 source={src_nm}: nu={nu_s} Brier={br_s:.6f} ECE={best_row['val_cv_ece']:.6f} alpha={alpha_s}", flush=True)
        if br_s < best_src_brier - 1e-7:
            best_src_brier = br_s
            best_src = src_nm
            best_nu = nu_s
            best_alpha = dict(alpha_s)
            best_val_rep = rep_s

    # 4. Read-only evaluation on held-out transfers_test (ZERO tuning!)
    tr_df = pq.read_table(args.snap_dir / "transfers_test.parquet").to_pandas()
    dl_a = np.load(ens_dir / "preds" / "transfers_test_A_delay_logits.npy").astype(np.float64)
    dl_b = np.load(ens_dir / "preds" / "transfers_test_B_delay_logits.npy").astype(np.float64)
    reg_a = (~tr_df["train_cat_A"].astype(str).isin(FV_CATS)).to_numpy(dtype=np.int8) if "train_cat_A" in tr_df.columns else (tr_df["is_regional_A"].to_numpy() > 0).astype(np.int8)
    reg_b = (~tr_df["train_cat_B"].astype(str).isin(FV_CATS)).to_numpy(dtype=np.int8) if "train_cat_B" in tr_df.columns else (tr_df["is_regional_B"].to_numpy() > 0).astype(np.int8)
    rp_te = regime_pair_indices(reg_a, reg_b)

    pmf_a = _logits_to_pmf(dl_a, 1.0)
    pmf_b = _logits_to_pmf(dl_b, 1.0)
    if abs(t_rv - 1.0) > 1e-6:
        pmf_a[reg_a == 1] = _logits_to_pmf(dl_a[reg_a == 1], t_rv)
        pmf_b[reg_b == 1] = _logits_to_pmf(dl_b[reg_b == 1], t_rv)

    if replace_cancel:
        w_can = np.asarray(can_fit["weights"], dtype=np.float64)
        b_can = float(can_fit["intercept"])
        Xa_can = np.column_stack([np.clip(np.load(args.models_dir / c / "preds" / "transfers_test_A_cancel_logits.npy").astype(np.float64), -15, 15) for c in CANCEL_COMPS])
        Xb_can = np.column_stack([np.clip(np.load(args.models_dir / c / "preds" / "transfers_test_B_cancel_logits.npy").astype(np.float64), -15, 15) for c in CANCEL_COMPS])
        pcan_a = expit(Xa_can @ w_can + b_can)
        pcan_b = expit(Xb_can @ w_can + b_can)
    else:
        pcan_a = expit(np.load(ens_dir / "preds" / "transfers_test_A_cancel_logits.npy").astype(np.float64))
        pcan_b = expit(np.load(ens_dir / "preds" / "transfers_test_B_cancel_logits.npy").astype(np.float64))

    La_te = np.load(args.models_dir / best_src / "preds" / "transfers_test_A_factor_L.npy").astype(np.float32)
    Lb_te = np.load(args.models_dir / best_src / "preds" / "transfers_test_B_factor_L.npy").astype(np.float32)
    La_s, Lb_s = scale_factor_L_by_regime_pair(La_te, Lb_te, rp_te, best_alpha)
    p_tr_te = compute_student_t_copula_transfer_probs_mc(
        pmf_a, pcan_a, La_s, pmf_b, pcan_b, Lb_s,
        tr_df["sched_buffer_min"].to_numpy(dtype=np.float32),
        tr_df["min_transfer_min"].to_numpy(dtype=np.float32),
        nu=best_nu,
        device=device,
        n_draws=args.mc_draws,
        seed=args.seed,
    )
    y_tr = tr_df["caught"].to_numpy(dtype=np.float64)
    tr_test_metrics = {
        "overall": _transfer_slice_metrics(y_tr, p_tr_te, np.ones(len(y_tr), dtype=bool)),
        "by_regime_pair": {
            nm: _transfer_slice_metrics(y_tr, p_tr_te, rp_te == i)
            for i, nm in enumerate(REGIME_PAIR_NAMES)
            if np.any(rp_te == i)
        },
    }
    print(f"[calib_v5_val] Read-only transfers_test ({best_src}, nu={best_nu}): {json.dumps(tr_test_metrics['overall'])}", flush=True)

    # Also read-only check on snapshots_test cancel Brier/LogLoss
    te_df = pq.read_table(args.snap_dir / "snapshots_test.parquet", columns=["y_canceled", "has_obs_upstream", "is_canceled_ris"]).to_pandas()
    yt_can = te_df["y_canceled"].to_numpy(dtype=np.float64)
    w_can = np.asarray(can_fit["weights"], dtype=np.float64)
    b_can = float(can_fit["intercept"])
    Xte_can = np.column_stack([np.clip(np.load(args.models_dir / c / "preds" / "test_cancel_logits.npy").astype(np.float64), -15, 15) for c in CANCEL_COMPS])
    pte_new = expit(Xte_can @ w_can + b_can)
    pte_old = expit(np.load(ens_dir / "preds" / "test_cancel_logits.npy").astype(np.float64))
    test_cancel_cmp = {
        "old_brier": round(float(brier_score_loss(yt_can, pte_old)), 6),
        "new_brier": round(float(brier_score_loss(yt_can, pte_new)), 6),
        "old_logloss": round(float(log_loss(yt_can, np.clip(pte_old, 1e-6, 1.0 - 1e-6))), 6),
        "new_logloss": round(float(log_loss(yt_can, np.clip(pte_new, 1e-6, 1.0 - 1e-6))), 6),
        "old_auc": round(float(roc_auc_score(yt_can, pte_old)), 5),
        "new_auc": round(float(roc_auc_score(yt_can, pte_new)), 5),
    }
    print(f"[calib_v5_val] Read-only snapshots_test cancel: {json.dumps(test_cancel_cmp)}", flush=True)

    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models_dir": str(args.models_dir),
        "cancel_stacker_val": {k: v for k, v in can_fit.items() if k != "calibrator"},
        "rv_temperature_val": rv_t_res,
        "copula_source_val": src_reports,
        "selected_copula_source": best_src,
        "selected_nu": best_nu,
        "selected_alpha_by_regime_pair": best_alpha,
        "readonly_transfers_test": tr_test_metrics,
        "readonly_snapshots_test_cancel": test_cancel_cmp,
        "applied": bool(args.apply),
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    if args.apply:
        cfg_p = ens_dir / "ensemble_config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg.setdefault("temperature_by_regime", {})["RV"] = round(t_rv, 4)
        cfg["copula_factor_source"] = {
            "name": best_src,
            "w_iter7": 1.0 if best_src == "iter7" else 0.0,
            "w_iter9": 1.0 if best_src == "iter9" else 0.0,
            "w_seq_gnn": 1.0 if best_src == "seq_gnn" else 0.0,
        }
        if replace_cancel:
            cfg["cancel_stacker"] = {
                "cv_mode": can_fit["cv_mode"],
                "method": "nn_logit_pool",
                "selected_feature_set": "nn_logits_all",
                "include_regime": False,
                "active_components": list(CANCEL_COMPS),
                "calibrator_method": "raw",
                "intercept": can_fit["intercept"],
                "coefficients": {nm: w for nm, w in zip(CANCEL_COMPS, can_fit["weights"])},
            }
        cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        if replace_cancel:
            with (ens_dir / "cancel_stacker.pkl").open("wb") as f:
                pickle.dump(
                    {
                        "method": "nn_logit_pool",
                        "active_components": list(CANCEL_COMPS),
                        "weights": can_fit["weights"],
                        "intercept": can_fit["intercept"],
                        "include_obs_shift": False,
                        "obs_upstream_logit_shift": 0.0,
                        "calibrator_method": "raw",
                        "calibrator": None,
                    },
                    f,
                )
        else:
            print(
                f"[calib_v5_val] Keeping existing cancel_stacker.pkl "
                f"(existing_val_brier={existing_val_brier} <= new_val_brier={can_fit['val_oof_brier']})",
                flush=True,
            )

        st_p = ens_dir / "student_t_copula_params.json"
        st_old = json.loads(st_p.read_text(encoding="utf-8")) if st_p.exists() else {}
        st_new = {
            **st_old,
            "source_model": "iter9_ens",
            "copula_factor_source": best_src,
            "nu": int(best_nu),
            "alpha_by_regime_pair": best_alpha,
            "val_tuning": best_val_rep,
            "transfers_test": tr_test_metrics,
        }
        st_p.write_text(json.dumps(st_new, indent=2), encoding="utf-8")
        print(f"[calib_v5_val] Applied calibrated configs to {ens_dir}", flush=True)

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[calib_v5_val] Saved report -> {args.out_report} ({report['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
