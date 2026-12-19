"""Merge LightGBM-only `iter5/_parts/lgb` and `iter6/_parts/lgb` priors into standard `preds/` layout.

Eliminates dead GPU XGB/CatBoost compute (0% ensemble weight in both v5 & v6) while
emitting the exact `preds/*.npy`, `model_meta.json`, `cancel_stacker_cal.pkl`, and
`calibration_config.json` contracts expected by `build_gnn_graphs_v2.py`,
`train_iter9_final_ensemble.py`, and `rt_inference_daemon.py`.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import pickle
import sys
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.models.common import (  # noqa: E402
    NUM_BINS,
    delay_to_bin,
    tune_pmf_temperature,
)
import pipeline.models.train_iter5_specialists as i5  # noqa: E402
import pipeline.models.train_iter6_ordinal_crps as i6  # noqa: E402


def _read_cols_from_manifest(manifest_path: Path) -> tuple[list[str], list[str], list[str], tuple[str, ...], bool]:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    active_cols = [str(c) for c in (man.get("all_cols") or man.get("active_cols") or man.get("feature_cols") or [])]
    nullable_cols = [str(c) for c in man.get("nullable_cols", [])]
    cat_cols = [str(c) for c in man.get("cat_cols", ["cat_idx", "owner_idx", "tod_bucket"])]
    rv_gated = tuple(str(c) for c in man.get("rv_gated_cols", ()))
    is_v4 = str(man.get("schema_version", "")).startswith(("4", "5"))
    return active_cols, nullable_cols, cat_cols, rv_gated, is_v4


def _load_snap_targets(snap_path: Path, need_dates: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    cols = ["y_delay_min", "y_canceled"]
    if need_dates:
        cols.append("service_date")
    tbl = pq.read_table(snap_path, columns=cols)
    y_d = tbl.column("y_delay_min").to_numpy(zero_copy_only=False).astype(np.float32)
    y_c = tbl.column("y_canceled").to_numpy(zero_copy_only=False).astype(np.int8)
    y_b = delay_to_bin(np.nan_to_num(y_d, nan=0.0)).astype(np.int64)
    dates = tbl.column("service_date").to_numpy(zero_copy_only=False).astype(str) if need_dates else None
    return y_d, y_c, y_b, dates


def _build_rv_col_mask(active_cols: list[str], gated: tuple[str, ...]) -> np.ndarray | None:
    if not gated:
        return None
    gset = set(gated)
    if not any(c in gset for c in active_cols):
        return None
    return np.asarray([c not in gset for c in active_cols], dtype=bool)


def _fit_single_lgb_cal_cfg(
    name: str,
    val_logits: np.ndarray,
    y_delay_val_reg: np.ndarray,
    y_canceled_val_reg: np.ndarray,
    regime_label: str,
) -> dict[str, Any]:
    """Tune a single LightGBM model temperature directly (avoiding 3-model simplex grid)."""
    nc = (y_canceled_val_reg == 0) & np.isfinite(y_delay_val_reg)
    yd_nc = y_delay_val_reg[nc]
    yb_nc = delay_to_bin(yd_nc)
    t_m, _ = tune_pmf_temperature(
        val_logits, y_delay_val_reg, y_canceled_val_reg, is_logits=True, sample_cap=300_000
    )
    t_m_f = float(t_m)
    lp_nc = i5._combine_log_linear([val_logits[nc]], [t_m_f], [1.0], post_temp=1.0)
    m_stats = i5._eval_pmf_metrics(np.exp(lp_nc.astype(np.float64)), yd_nc, yb_nc)
    m_stats["T"] = round(t_m_f, 4)
    print(
        f"[merge_lgb_only][{regime_label}][Val] {name:<8s} T={t_m_f:.4f} | "
        f"CRPS={m_stats['crps_min']:.5f} LogLoss={m_stats['logloss']:.5f} Br>6={m_stats['brier_gt6']:.5f}",
        flush=True,
    )
    return {
        "models": [name],
        "temps": [t_m_f],
        "temps_dict": {name: round(t_m_f, 4)},
        "weights": [1.0],
        "weights_dict": {name: 1.0},
        "post_temp": 1.0,
        "single_metrics": {name: m_stats},
        "blend_metrics": dict(m_stats),
    }


def _merge_iter5_lgb_only(
    *,
    snap_dir: Path,
    feat_dir: Path,
    manifest_path: Path,
    models_dir: Path,
    bench_dir: Path,
    modality_dropout_p: float | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    iter5_dir = models_dir / "iter5"
    parts_lgb = iter5_dir / "_parts" / "lgb"
    preds_dir = iter5_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    if not (parts_lgb / "lgb_meta.json").exists():
        raise FileNotFoundError(f"Missing {parts_lgb / 'lgb_meta.json'}; run train_iter5_specialists --model-families lgb first.")
    lgb_meta = json.loads((parts_lgb / "lgb_meta.json").read_text(encoding="utf-8"))
    eff_md = float(lgb_meta.get("modality_dropout_p", 0.0))
    if modality_dropout_p is not None and modality_dropout_p > 0.0 and abs(eff_md - modality_dropout_p) > 1e-6:
        raise ValueError(f"[iter5-lgb-merge] modality_dropout_p mismatch: meta={eff_md} vs cli={modality_dropout_p}")

    active_cols, nullable_cols, cat_cols, man_rv_gated, is_v4 = _read_cols_from_manifest(manifest_path)
    reg_idx = active_cols.index("is_regional")
    rv_gated = tuple(lgb_meta.get("rv_gated_cols") or man_rv_gated)
    rv_col_mask = _build_rv_col_mask(active_cols, rv_gated)

    train_feat = feat_dir / ("features_train_v5.parquet" if (feat_dir / "features_train_v5.parquet").exists() else "features_train.parquet")
    train_snap = snap_dir / ("snapshots_train_v5.parquet" if (snap_dir / "snapshots_train_v5.parquet").exists() else "snapshots_train.parquet")
    val_feat = feat_dir / "features_val.parquet"
    val_snap = snap_dir / "snapshots_val.parquet"

    is_reg_tr = pq.read_table(train_feat, columns=["is_regional"]).column("is_regional").to_numpy(zero_copy_only=False).astype(np.float32) >= 0.5
    is_reg_va = pq.read_table(val_feat, columns=["is_regional"]).column("is_regional").to_numpy(zero_copy_only=False).astype(np.float32) >= 0.5
    fv_tr, rv_tr = ~is_reg_tr, is_reg_tr
    fv_va, rv_va = ~is_reg_va, is_reg_va
    n_train, n_val = len(is_reg_tr), len(is_reg_va)

    y_d_va, y_c_va, y_b_va, val_dates = _load_snap_targets(val_snap, need_dates=True)
    nc_va = (y_c_va == 0) & np.isfinite(y_d_va)

    val_fv_lgb = np.load(parts_lgb / "val_fv_lgb_logits.npy")
    val_rv_lgb = np.load(parts_lgb / "val_rv_lgb_logits.npy")
    fv_blend_cfg = _fit_single_lgb_cal_cfg("fv_lgb", val_fv_lgb, y_d_va[fv_va], y_c_va[fv_va], "FV-LGB-only")
    rv_blend_cfg = _fit_single_lgb_cal_cfg("rv_lgb", val_rv_lgb, y_d_va[rv_va], y_c_va[rv_va], "RV-LGB-only")

    val_delay_lp = np.empty((n_val, NUM_BINS), dtype=np.float32)
    val_delay_lp[fv_va] = i5._combine_log_linear([val_fv_lgb], fv_blend_cfg["temps"], fv_blend_cfg["weights"], fv_blend_cfg["post_temp"])
    val_delay_lp[rv_va] = i5._combine_log_linear([val_rv_lgb], rv_blend_cfg["temps"], rv_blend_cfg["weights"], rv_blend_cfg["post_temp"])
    val_delay_metrics = i5._eval_pmf_metrics(np.exp(val_delay_lp[nc_va].astype(np.float64)), y_d_va[nc_va], y_b_va[nc_va])
    np.save(preds_dir / "val_delay_logits.npy", np.clip(val_delay_lp, -25.0, 0.0).astype(np.float16))
    del val_fv_lgb, val_rv_lgb, val_delay_lp

    oof_fv_lgb = np.load(parts_lgb / "oof_fv_lgb_logits.npy")
    oof_rv_lgb = np.load(parts_lgb / "oof_rv_lgb_logits.npy")
    oof_delay_lp = np.empty((n_train, NUM_BINS), dtype=np.float32)
    oof_delay_lp[fv_tr] = i5._combine_log_linear([oof_fv_lgb], fv_blend_cfg["temps"], fv_blend_cfg["weights"], fv_blend_cfg["post_temp"])
    oof_delay_lp[rv_tr] = i5._combine_log_linear([oof_rv_lgb], rv_blend_cfg["temps"], rv_blend_cfg["weights"], rv_blend_cfg["post_temp"])
    np.save(preds_dir / "train_oof_delay_logits.npy", np.clip(oof_delay_lp, -25.0, 0.0).astype(np.float16))
    del oof_fv_lgb, oof_rv_lgb, oof_delay_lp
    gc.collect()

    z_val_c = np.load(parts_lgb / "z_val_c_lgb.npy")
    oof_c = np.load(parts_lgb / "oof_c_lgb.npy")
    cancel_obj = i5.fit_cancel_stacker_and_calibrator({"lgb": z_val_c}, y_c_va.astype(np.int32), val_groups=val_dates)
    with (iter5_dir / "cancel_stacker_cal.pkl").open("wb") as f:
        pickle.dump(cancel_obj, f)

    p_oof_c = i5.apply_cancel_stacker_and_calibrator({"lgb": oof_c}, cancel_obj)
    p_val_c = i5.apply_cancel_stacker_and_calibrator({"lgb": z_val_c}, cancel_obj)
    np.save(preds_dir / "train_oof_cancel_logits.npy", np.clip(i5._logit_np(p_oof_c), -15.0, 15.0).astype(np.float16))
    np.save(preds_dir / "val_cancel_logits.npy", np.clip(i5._logit_np(p_val_c), -15.0, 15.0).astype(np.float16))
    val_can_metrics = {
        "brier": round(float(brier_score_loss(y_c_va, p_val_c)), 6),
        "logloss": round(float(log_loss(y_c_va, np.clip(p_val_c, 1e-6, 1.0 - 1e-6))), 6),
        "roc_auc": round(float(roc_auc_score(y_c_va, p_val_c)), 5) if len(np.unique(y_c_va)) > 1 else None,
    }
    del z_val_c, oof_c, p_oof_c, p_val_c

    fv_lgb = lgb.Booster(model_file=str(iter5_dir / "fv_delay_lgbm.txt"))
    rv_lgb = lgb.Booster(model_file=str(iter5_dir / "rv_delay_lgbm.txt"))
    c_lgb = lgb.Booster(model_file=str(iter5_dir / "cancel_lgbm.txt"))

    def _infer_export(feat_file: str, prefix: str, suffix: str = "") -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        fp = feat_dir / feat_file
        X_sp = i5._load_v2_float32_matrix(fp, active_cols, nullable_cols, suffix=suffix)
        out_lp = np.empty((len(X_sp), NUM_BINS), dtype=np.float32)
        is_r = X_sp[:, reg_idx] >= 0.5
        if np.any(~is_r):
            z_fv = i5._predict_lgb_logits(fv_lgb, np.ascontiguousarray(X_sp[~is_r]))
            out_lp[~is_r] = i5._combine_log_linear([z_fv], fv_blend_cfg["temps"], fv_blend_cfg["weights"], fv_blend_cfg["post_temp"])
        if np.any(is_r):
            X_rv = np.ascontiguousarray(X_sp[is_r][:, rv_col_mask] if rv_col_mask is not None else X_sp[is_r])
            z_rv = i5._predict_lgb_logits(rv_lgb, X_rv)
            out_lp[is_r] = i5._combine_log_linear([z_rv], rv_blend_cfg["temps"], rv_blend_cfg["weights"], rv_blend_cfg["post_temp"])
        p_can = i5.apply_cancel_stacker_and_calibrator({"lgb": i5._predict_lgb_binary_logits(c_lgb, X_sp)}, cancel_obj)
        dp = preds_dir / f"{prefix}_delay_logits.npy"
        cp = preds_dir / f"{prefix}_cancel_logits.npy"
        np.save(dp, np.clip(out_lp, -25.0, 0.0).astype(np.float16))
        np.save(cp, np.clip(i5._logit_np(p_can), -15.0, 15.0).astype(np.float16))
        del X_sp
        gc.collect()
        return out_lp, p_can, {
            "delay_file": dp.name, "delay_shape": [len(out_lp), NUM_BINS],
            "cancel_file": cp.name, "cancel_shape": [len(p_can)], "dtype": "float16",
        }

    test_lp, p_test_c, test_man = _infer_export("features_test.parquet", "test")
    ko_lp, p_ko_c, ko_man = _infer_export("features_knockon_slice_test.parquet", "knockon_slice_test")
    trA_lp, p_trA_c, trA_man = _infer_export("features_transfers_test.parquet", "transfers_test_A", suffix="_A")
    trB_lp, p_trB_c, trB_man = _infer_export("features_transfers_test.parquet", "transfers_test_B", suffix="_B")
    srA_lp, p_srA_c, srA_man = _infer_export("features_sample_routes_test.parquet", "sample_routes_test", suffix="_arr")
    srD_lp, p_srD_c, srD_man = _infer_export("features_sample_routes_test.parquet", "sample_routes_test_dep", suffix="_dep")

    preds_manifest = {
        "train_oof": {"delay_file": "train_oof_delay_logits.npy", "delay_shape": [n_train, NUM_BINS], "cancel_file": "train_oof_cancel_logits.npy", "cancel_shape": [n_train], "dtype": "float16"},
        "val": {"delay_file": "val_delay_logits.npy", "delay_shape": [n_val, NUM_BINS], "cancel_file": "val_cancel_logits.npy", "cancel_shape": [n_val], "dtype": "float16"},
        "test": test_man, "knockon_slice_test": ko_man,
        "transfers_test_A": trA_man, "transfers_test_B": trB_man,
        "sample_routes_test": srA_man, "sample_routes_test_dep": srD_man,
    }
    meta = {
        "model_name": "iter5_specialists_lgb_only",
        "feature_store": str(feat_dir.name),
        "n_features": len(active_cols),
        "feature_cols": active_cols,
        "cat_cols": cat_cols,
        "drop_wx_temp_c": not is_v4,
        "modality_dropout_p": eff_md,
        "lgb_only": True,
        "fv_blend": {**fv_blend_cfg, "weights": {"fv_lgb": 1.0, "fv_xgb": 0.0, "fv_cb": 0.0}},
        "rv_blend": {**rv_blend_cfg, "weights": {"rv_lgb": 1.0, "rv_xgb": 0.0}},
        "cancel_stacker": {
            k: v for k, v in cancel_obj.items()
            if isinstance(v, (str, int, float, bool, type(None), list, dict))
        },
        "val_metrics": {
            "n_val_total": int(n_val),
            "n_val_noncanceled": int(nc_va.sum()),
            "delay_overall": val_delay_metrics,
            "fv_val": {k: v for k, v in fv_blend_cfg.items() if k != "weights"},
            "rv_val": {k: v for k, v in rv_blend_cfg.items() if k != "weights"},
            "cancel_val": val_can_metrics,
        },
        "preds_manifest": preds_manifest,
        "merge_seconds": round(time.time() - t0, 2),
    }
    (iter5_dir / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    out_json = bench_dir / "iter5_results.json"
    out_json.write_text(json.dumps({
        "model": "iter5_specialists_lgb_only",
        "modality_dropout_p": eff_md,
        "val_metrics": meta["val_metrics"],
        "n_test_rows": int(len(test_lp)),
        "elapsed_seconds": meta["merge_seconds"],
    }, indent=2), encoding="utf-8")
    del test_lp, p_test_c, ko_lp, p_ko_c, trA_lp, p_trA_c, trB_lp, p_trB_c, srA_lp, p_srA_c, srD_lp, p_srD_c
    _ = train_snap
    print(f"[merge_lgb_only][iter5] Done in {meta['merge_seconds']}s | Val CRPS={val_delay_metrics.get('crps_min')}", flush=True)
    return meta


def _merge_iter6_lgb_only(
    *,
    snap_dir: Path,
    feat_dir: Path,
    manifest_path: Path,
    models_dir: Path,
    bench_dir: Path,
    modality_dropout_p: float | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    iter5_preds = models_dir / "iter5" / "preds"
    iter6_dir = models_dir / "iter6"
    parts_lgb = iter6_dir / "_parts" / "lgb"
    preds_dir = iter6_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    if not (parts_lgb / "lgb_meta.json").exists():
        raise FileNotFoundError(f"Missing {parts_lgb / 'lgb_meta.json'}; run train_iter6_ordinal_crps --model-families lgb first.")
    lgb_meta = json.loads((parts_lgb / "lgb_meta.json").read_text(encoding="utf-8"))
    eff_md = float(lgb_meta.get("modality_dropout_p", 0.0))
    if modality_dropout_p is not None and modality_dropout_p > 0.0 and abs(eff_md - modality_dropout_p) > 1e-6:
        raise ValueError(f"[iter6-lgb-merge] modality_dropout_p mismatch: meta={eff_md} vs cli={modality_dropout_p}")

    active_cols, nullable_cols, cat_cols, man_rv_gated, is_v4 = _read_cols_from_manifest(manifest_path)
    reg_idx = active_cols.index("is_regional")
    rv_col_mask = _build_rv_col_mask(active_cols, tuple(lgb_meta.get("rv_gated_cols") or man_rv_gated))

    train_feat = feat_dir / ("features_train_v5.parquet" if (feat_dir / "features_train_v5.parquet").exists() else "features_train.parquet")
    val_feat = feat_dir / "features_val.parquet"
    val_snap = snap_dir / "snapshots_val.parquet"

    is_reg_tr = pq.read_table(train_feat, columns=["is_regional"]).column("is_regional").to_numpy(zero_copy_only=False).astype(np.float32) >= 0.5
    is_reg_va = pq.read_table(val_feat, columns=["is_regional"]).column("is_regional").to_numpy(zero_copy_only=False).astype(np.float32) >= 0.5
    fv_va, rv_va = ~is_reg_va, is_reg_va
    n_train, n_val = len(is_reg_tr), len(is_reg_va)

    y_d_va, y_c_va, y_b_va, _ = _load_snap_targets(val_snap)
    nc_va = (y_c_va == 0) & np.isfinite(y_d_va)

    val_lgb_logits = np.load(parts_lgb / "val_lgb_logits.npy")
    train_oof_lgb_logits = np.load(parts_lgb / "train_oof_lgb_logits.npy")
    fv_val_cond = np.load(parts_lgb / "fv_val_cond_logits.npy")
    rv_val_cond = np.load(parts_lgb / "rv_val_cond_logits.npy")
    fv_oof_cond = np.load(parts_lgb / "fv_oof_cond_logits.npy")
    rv_oof_cond = np.load(parts_lgb / "rv_oof_cond_logits.npy")
    fv_oof_map = np.load(parts_lgb / "fv_reg_oof_map.npy")
    rv_oof_map = np.load(parts_lgb / "rv_reg_oof_map.npy")

    z_alt_va_zero = np.zeros((n_val, len(i6.ALT_THRESH_INDICES)), dtype=np.float16)
    z_alt_tr_zero = np.zeros((n_train, len(i6.ALT_THRESH_INDICES)), dtype=np.float16)

    fv_cal_cfg = i6.fit_regime_survival_calibration_on_val(
        "FV-LGB-only", val_lgb_logits[fv_va], z_alt_va_zero[fv_va], fv_val_cond, y_d_va[fv_va], y_c_va[fv_va]
    )
    rv_cal_cfg = i6.fit_regime_survival_calibration_on_val(
        "RV-LGB-only", val_lgb_logits[rv_va], z_alt_va_zero[rv_va], rv_val_cond, y_d_va[rv_va], y_c_va[rv_va]
    )
    # Enforce strictly zero alt-family weight for LGB-only
    fv_cal_cfg["alphas"] = [0.0] * len(i6.ALT_THRESH_INDICES)
    rv_cal_cfg["alphas"] = [0.0] * len(i6.ALT_THRESH_INDICES)

    fv_cond_va_full = np.zeros((n_val, i6.NUM_THRESHOLDS - i6.TAIL_COND_START), dtype=np.float16)
    fv_cond_va_full[fv_va] = fv_val_cond
    rv_cond_va_full = np.zeros((n_val, i6.NUM_THRESHOLDS - i6.TAIL_COND_START), dtype=np.float16)
    rv_cond_va_full[rv_va] = rv_val_cond

    val_lp = i6._routed_survival_to_log_pmf(
        is_reg_va, val_lgb_logits, z_alt_va_zero, fv_cond_va_full, rv_cond_va_full, fv_cal_cfg, rv_cal_cfg
    )
    val_metrics_delay = i6._eval_pmf_metrics(np.exp(val_lp[nc_va].astype(np.float64)), y_d_va[nc_va], y_b_va[nc_va])
    np.save(preds_dir / "val_delay_logits.npy", np.clip(val_lp, -25.0, 0.0).astype(np.float16))
    del val_lp, fv_cond_va_full, rv_cond_va_full, val_lgb_logits, z_alt_va_zero

    oof_lp = i6._routed_survival_to_log_pmf(
        is_reg_tr, train_oof_lgb_logits, z_alt_tr_zero, fv_oof_cond, rv_oof_cond,
        fv_cal_cfg, rv_cal_cfg, reg_oof_map_fv=fv_oof_map, reg_oof_map_rv=rv_oof_map,
    )
    np.save(preds_dir / "train_oof_delay_logits.npy", np.clip(oof_lp, -25.0, 0.0).astype(np.float16))
    del oof_lp, train_oof_lgb_logits, z_alt_tr_zero, fv_oof_cond, rv_oof_cond, fv_oof_map, rv_oof_map
    gc.collect()

    def _copy_cancel(prefix: str, expected_len: int) -> None:
        arr = np.load(iter5_preds / f"{prefix}_cancel_logits.npy")
        assert arr.shape == (expected_len,)
        np.save(preds_dir / f"{prefix}_cancel_logits.npy", arr)

    _copy_cancel("train_oof", n_train)
    _copy_cancel("val", n_val)

    (iter6_dir / "calibration_config.json").write_text(json.dumps({
        "alt_family": "none_lgb_only",
        "alt_thresh_indices": i6.ALT_THRESH_INDICES,
        "thresholds": [float(x) for x in i6.THRESHOLDS],
        "fv": fv_cal_cfg,
        "rv": rv_cal_cfg,
    }, indent=2), encoding="utf-8")

    def _infer_split_lgb_only(feat_file: str, prefix: str, suffix: str = "") -> dict[str, Any]:
        X_sp = i6._load_v2_float32_matrix(feat_dir / feat_file, active_cols, nullable_cols, suffix=suffix)
        is_r = X_sp[:, reg_idx] >= 0.5
        out_lp = np.empty((len(X_sp), NUM_BINS), dtype=np.float32)
        for pfx, mask, cfg in [("fv", ~is_r, fv_cal_cfg), ("rv", is_r, rv_cal_cfg)]:
            if not np.any(mask):
                continue
            X_sub = np.ascontiguousarray(X_sp[mask][:, rv_col_mask] if (pfx == "rv" and rv_col_mask is not None) else X_sp[mask])
            z_lgb = np.empty((len(X_sub), i6.NUM_THRESHOLDS), dtype=np.float16)
            for k in range(i6.NUM_THRESHOLDS):
                mk = i6._load_const_or_lgb(iter6_dir / f"{pfx}_k{k:02d}_lgb.txt")
                z_lgb[:, k] = np.clip(i6._predict_lgb_binary_logits(mk, X_sub), -15.0, 15.0).astype(np.float16)
                del mk
            z_alt = np.zeros((len(X_sub), len(i6.ALT_THRESH_INDICES)), dtype=np.float16)
            z_cond = None
            if cfg["best_beta_cond_tail"] > 0.0:
                z_cond = np.empty((len(X_sub), i6.NUM_THRESHOLDS - i6.TAIL_COND_START), dtype=np.float16)
                for ci, k in enumerate(range(i6.TAIL_COND_START, i6.NUM_THRESHOLDS)):
                    mc = i6._load_const_or_lgb(iter6_dir / f"{pfx}_k{k:02d}_cond_lgb.txt")
                    z_cond[:, ci] = np.clip(i6._predict_lgb_binary_logits(mc, X_sub), -15.0, 15.0).astype(np.float16)
                    del mc
            cp = cfg["cal_params"]
            pmf_sub = i6._apply_regime_survival_to_pmf(
                z_lgb, z_alt, z_cond, cfg["alphas"], cfg["best_beta_cond_tail"],
                cp["a_surv"], cp["b_surv"], cp["c_tail"], cp["t_pmf"], chunk_size=250_000,
            )
            out_lp[mask] = np.clip(np.log(np.maximum(pmf_sub, 1e-7)), -25.0, 0.0).astype(np.float32)
            del X_sub, z_lgb, z_alt, z_cond, pmf_sub
        dp = preds_dir / f"{prefix}_delay_logits.npy"
        np.save(dp, np.clip(out_lp, -25.0, 0.0).astype(np.float16))
        _copy_cancel(prefix, len(X_sp))
        n_rows = len(X_sp)
        del X_sp, out_lp
        gc.collect()
        return {
            "delay_file": dp.name, "delay_shape": [n_rows, NUM_BINS],
            "cancel_file": f"{prefix}_cancel_logits.npy", "cancel_shape": [n_rows], "dtype": "float16",
        }

    preds_manifest = {
        "train_oof": {"delay_file": "train_oof_delay_logits.npy", "delay_shape": [n_train, NUM_BINS], "cancel_file": "train_oof_cancel_logits.npy", "cancel_shape": [n_train], "dtype": "float16"},
        "val": {"delay_file": "val_delay_logits.npy", "delay_shape": [n_val, NUM_BINS], "cancel_file": "val_cancel_logits.npy", "cancel_shape": [n_val], "dtype": "float16"},
        "test": _infer_split_lgb_only("features_test.parquet", "test"),
        "knockon_slice_test": _infer_split_lgb_only("features_knockon_slice_test.parquet", "knockon_slice_test"),
        "transfers_test_A": _infer_split_lgb_only("features_transfers_test.parquet", "transfers_test_A", suffix="_A"),
        "transfers_test_B": _infer_split_lgb_only("features_transfers_test.parquet", "transfers_test_B", suffix="_B"),
        "sample_routes_test": _infer_split_lgb_only("features_sample_routes_test.parquet", "sample_routes_test", suffix="_arr"),
        "sample_routes_test_dep": _infer_split_lgb_only("features_sample_routes_test.parquet", "sample_routes_test_dep", suffix="_dep"),
    }

    meta = {
        "model_name": "iter6_ordinal_crps_lgb_only",
        "feature_store": str(feat_dir.name),
        "n_features": len(active_cols),
        "modality_dropout_p": eff_md,
        "lgb_only": True,
        "alt_family": "none_lgb_only",
        "feature_cols": active_cols,
        "cat_cols": cat_cols,
        "drop_wx_temp_c": not is_v4,
        "val_metrics": {"delay_overall": val_metrics_delay},
        "preds_manifest": preds_manifest,
        "merge_seconds": round(time.time() - t0, 2),
    }
    (iter6_dir / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (bench_dir / "iter6_results.json").write_text(json.dumps({
        "model": "iter6_ordinal_crps_lgb_only",
        "modality_dropout_p": eff_md,
        "val_metrics": meta["val_metrics"],
        "elapsed_seconds": meta["merge_seconds"],
    }, indent=2), encoding="utf-8")
    print(f"[merge_lgb_only][iter6] Done in {meta['merge_seconds']}s | Val CRPS={val_metrics_delay.get('crps_min')}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge LightGBM-only iter5/iter6 priors for lean v7.")
    ap.add_argument("--snap-dir", type=Path, required=True)
    ap.add_argument("--feat-dir", type=Path, required=True)
    ap.add_argument("--manifest-path", type=Path, required=True)
    ap.add_argument("--models-dir", type=Path, required=True)
    ap.add_argument("--bench-dir", type=Path, required=True)
    ap.add_argument("--modality-dropout-p", type=float, default=None)
    ap.add_argument("--stage", choices=["both", "iter5", "iter6"], default="both")
    args = ap.parse_args()

    if args.stage in ("both", "iter5"):
        _merge_iter5_lgb_only(
            snap_dir=args.snap_dir, feat_dir=args.feat_dir, manifest_path=args.manifest_path,
            models_dir=args.models_dir, bench_dir=args.bench_dir, modality_dropout_p=args.modality_dropout_p,
        )
    if args.stage in ("both", "iter6"):
        _merge_iter6_lgb_only(
            snap_dir=args.snap_dir, feat_dir=args.feat_dir, manifest_path=args.manifest_path,
            models_dir=args.models_dir, bench_dir=args.bench_dir, modality_dropout_p=args.modality_dropout_p,
        )


if __name__ == "__main__":
    main()
