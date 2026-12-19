"""Overnight Phase E Step 2B: Iter 9 Final 5-Model Super-Ensemble (Iter 2 + 5 + 6 + 7 + 9).

Extends ``train_iter8_superensemble.py``'s exact 5-fold Val ``GroupKFold(service_date)``
leakage-free stacking framework across ``[iter2, iter5, iter6, iter7, iter9]``:
  1. Nested 5-fold Val ``GroupKFold(service_date)`` selection over Linear PMF vs
     Log-Linear pooling, S0..S3 hierarchical stratification with L2 shrinkage, iter2
     inclusion, and >150m floor guard, plus Regime-Separate Temperature + Conformal PIT.
  2. Strict Val Gate against Iter 8 (OOF CRPS 2.25497): only keeps ``iter9`` in the
     final ensemble if 5-fold Val GroupKFold OOF CRPS strictly improves over both
     Iter 8 (2.25497) and the without-``iter9`` GroupKFold OOF baseline.
  3. Clean Val Transfer Copula Factor Selection: compares ``iter7`` vs ``iter9`` vs
     linear blends ``(1 - w9) * L_7 + w9 * L_9`` (norm-projected <= 0.98) strictly on
     Val transfer pairs (horizon-specific ``alpha(h) <= 1.0``, Brier objective), asserting
     ``alpha=0`` exact discrete convolution parity (< 0.0002) and checking 3-leg Val chains.
  4. Streams float16 exports under ``data/processed/models/iter9_ens/preds/`` (21 .npy files),
     verifies float16 serialized roundtrip parity across ALL 21 .npy exports, and writes
     ``data/processed/benchmarks/iter9_ens_results.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import shutil
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.eval_harness import (
    HORIZON_BUCKETS as EVAL_HORIZON_BUCKETS,
    EvalDatasets,
    _transfer_slice_metrics,
    ece_10bin,
    roc_auc_score_fast,
)
from pipeline.models.build_gnn_graphs_v2 import FEATURE_V2_FILES, SNAPSHOT_V2_FILES, configure_v2_paths
from pipeline.models.common import (
    BENCH_DIR,
    BIN_CENTERS,
    FEATURE_FILES,
    MODELS_DIR,
    NUM_BINS,
    PHASE2_BASELINES_PATH,
    SNAPSHOT_FILES,
    compute_pmf_crps,
    delay_to_bin,
    load_aligned_eval_datasets,
    make_pmf_bundle,
    score_and_save_model,
)
from pipeline.models.het_st_gat import resolve_device
from pipeline.models.train_iter4_ensemble import SPLIT_PREFIXES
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
    Iter8Component,
    _check_disk_budget,
    _logit_np,
    _logits_to_logprobs_f64,
    _logits_to_probs_f64,
    _peak_rss_gib,
    _scan_component,
    _sigmoid_np,
    _verify_v1_v2_key_parity,
    apply_cancel_meta_stacker,
    apply_regime_temp_and_pit,
    apply_stratified_blend,
    apply_stratified_blend_from_precomputed,
    build_strat_keys,
    calibrate_regime_temp_and_pit_oof,
    eval_pmf_detailed,
    fit_hierarchical_weights,
    fit_val_cancel_meta_stacker,
    load_split_regime_features,
    select_blend_strategy_oof,
    strat_key_label,
    strat_num_buckets,
)

ITER9_ENS_MODEL_DIR = MODELS_DIR / "iter9_ens"
ITER9_ENS_PREDS_DIR = ITER9_ENS_MODEL_DIR / "preds"
ITER9_ENS_RESULTS_PATH = BENCH_DIR / "iter9_ens_results.json"

ITER8_REF_OOF_CRPS = 2.25497


def discover_iter9_ens_components(
    models_dir: Path = MODELS_DIR,
    check_v1_v2_keys: bool | None = None,
) -> tuple[list[Iter8Component], dict[str, dict[str, Path]]]:
    """Discover aligned iter2, iter5, iter6, iter7, iter9 + factor_L for iter7 & iter9."""
    req_specs: list[Iter8Component] = []
    for name in ("iter5", "iter6", "iter7", "iter9"):
        sp = _scan_component(name, models_dir / name / "preds")
        if sp is None:
            raise FileNotFoundError(f"Missing required aligned prediction files under {models_dir / name / 'preds'}")
        req_specs.append(sp)

    factor_files_by_model: dict[str, dict[str, Path]] = {}
    for gnn_name in ("iter7", "iter9"):
        fdir = models_dir / gnn_name / "preds"
        fmap = {pref: fdir / f"{pref}_factor_L.npy" for pref in SPLIT_PREFIXES}
        for pref, fp in fmap.items():
            if not fp.exists():
                raise FileNotFoundError(f"Missing {gnn_name} factor_L file: {fp}")
        factor_files_by_model[gnn_name] = fmap

    expected_rows_by_pref: dict[str, int] = {}
    for pref in SPLIT_PREFIXES:
        shapes = [np.load(sp.delay_files[pref], mmap_mode="r").shape for sp in req_specs]
        c_shapes = [np.load(sp.cancel_files[pref], mmap_mode="r").shape for sp in req_specs]
        n0 = shapes[0][0]
        if any(sh != (n0, NUM_BINS) for sh in shapes):
            raise AssertionError(f"Delay shape mismatch on {pref}: {dict(zip([s.name for s in req_specs], shapes))}")
        if any(sh != (n0,) for sh in c_shapes):
            raise AssertionError(f"Cancel shape mismatch on {pref}: {dict(zip([s.name for s in req_specs], c_shapes))}")
        for gnn_name in ("iter7", "iter9"):
            f_shape = np.load(factor_files_by_model[gnn_name][pref], mmap_mode="r").shape
            if f_shape != (n0, 16):
                raise AssertionError(f"{gnn_name} factor_L shape mismatch on {pref}: {f_shape} vs ({n0}, 16)")
        expected_rows_by_pref[pref] = n0

    specs: list[Iter8Component] = []
    c2 = _scan_component("iter2", models_dir / "iter2" / "preds")
    if c2 is None:
        c2 = _scan_component("iter2", models_dir / "iter2" / "stack_logits")
    if c2 is None and models_dir != MODELS_DIR:
        c2 = _scan_component("iter2", MODELS_DIR / "iter2" / "preds")
        if c2 is None:
            c2 = _scan_component("iter2", MODELS_DIR / "iter2" / "stack_logits")

    if c2 is not None:
        c2_ok = True
        c2_reason = ""
        do_key_check = FEATURE_FILES["val"].exists() if check_v1_v2_keys is None else bool(check_v1_v2_keys)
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
            print(f"[iter9_ens][WARN] Skipping iter2 due to parity failure: {c2_reason}", flush=True)
    else:
        print("[iter9_ens][INFO] iter2 predictions not found; continuing without iter2.", flush=True)

    specs.extend(req_specs)

    # Optionally attach aligned Batch B components (hurdle_moln, seq_gnn) if present & shape/finite-verified
    for opt_name in ("hurdle_moln", "seq_gnn"):
        sp_opt = _scan_component(opt_name, models_dir / opt_name / "preds")
        if sp_opt is None:
            continue
        opt_ok = True
        for pref in SPLIT_PREFIXES:
            n_exp = expected_rows_by_pref[pref]
            d_arr = np.load(sp_opt.delay_files[pref], mmap_mode="r")
            c_arr = np.load(sp_opt.cancel_files[pref], mmap_mode="r")
            if d_arr.shape != (n_exp, NUM_BINS) or c_arr.shape != (n_exp,) or not (np.all(np.isfinite(d_arr)) and np.all(np.isfinite(c_arr))):
                opt_ok = False
                break
        if opt_ok:
            specs.append(sp_opt)
            if opt_name == "seq_gnn":
                fmap_sq = {pref: models_dir / "seq_gnn" / "preds" / f"{pref}_factor_L.npy" for pref in SPLIT_PREFIXES}
                if all(fp.exists() and np.load(fp, mmap_mode="r").shape == (expected_rows_by_pref[p], 16) for p, fp in fmap_sq.items()):
                    factor_files_by_model["seq_gnn"] = fmap_sq

    return specs, factor_files_by_model


def build_blocked_3fold_splits(dates: np.ndarray) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Build 3 contiguous temporal block CV folds over sorted unique Val dates."""
    uniq = np.sort(np.unique(dates))
    n_u = len(uniq)
    if n_u < 3:
        idx = np.arange(len(dates))
        k = max(2, min(3, len(dates)))
        folds: list[tuple[np.ndarray, np.ndarray]] = []
        for f in range(k):
            va = idx[f::k]
            tr = np.setdiff1d(idx, va, assume_unique=True)
            folds.append((tr, va))
        return folds, f"FallbackModuloCV(k={k})"
    b1 = n_u // 3
    b2 = (2 * n_u) // 3
    block_sets = [set(uniq[:b1]), set(uniq[b1:b2]), set(uniq[b2:])]
    folds = []
    for b_set in block_sets:
        va_mask = np.isin(dates, list(b_set))
        folds.append((np.where(~va_mask)[0], np.where(va_mask)[0]))
    return folds, "Blocked3BlockCV"


def select_blocked_cv_s2_meta_stacker(
    *,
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
    """3-block temporal CV meta-stacker explicitly evaluating (regime x has_obs x horizon) S2 + S1/S0 hierarchy."""
    n_nc = len(y_delay_nc)
    is_reg_nc = val_reg_feats_nc["is_regional"]
    h_arr_nc = val_reg_feats_nc["h_arr_min"]
    folds, cv_mode = build_blocked_3fold_splits(dates_nc)

    probs_nc = [_logits_to_probs_f64(arr[nc_mask]).astype(np.float32) for arr in val_delay_logits]
    lps_nc = [_logits_to_logprobs_f64(arr[nc_mask]).astype(np.float32) for arr in val_delay_logits]
    single_metrics = {
        sp.name: eval_pmf_detailed(pmf_s.astype(np.float64), y_delay_nc, y_bin_nc, is_reg_nc, h_arr_nc)
        for sp, pmf_s in zip(specs, probs_nc)
    }
    single_crps = [float(single_metrics[sp.name]["crps_min"]) for sp in specs]
    best_single_idx = int(np.argmin(single_crps))

    levels = ("S0", "S1", "S2")
    keys_by_lvl = {lvl: build_strat_keys(lvl, val_reg_feats_nc) for lvl in levels}

    best_score = float("inf")
    best_mode = "linear_pmf"
    best_lvl = "S2"
    best_oof: np.ndarray | None = None
    ablation: dict[str, dict[str, Any]] = {}

    for mode, src_arrs in [("linear_pmf", probs_nc), ("logit_pool", lps_nc)]:
        oof_by_lvl = {lvl: np.empty((n_nc, NUM_BINS), dtype=np.float64) for lvl in levels}
        for tr_idx, va_idx in folds:
            hier_w = fit_hierarchical_weights(
                src_arrs,
                tr_idx,
                val_reg_feats_nc,
                y_delay_nc,
                y_bin_nc,
                best_single_idx=best_single_idx,
                max_level="S2",
                blend_mode=mode,
                reg_l2=reg_l2,
                nll_weight=nll_weight,
                min_bucket_rows=min_bucket_rows,
            )
            for lvl in levels:
                oof_by_lvl[lvl][va_idx] = apply_stratified_blend_from_precomputed(
                    src_arrs, keys_by_lvl[lvl], lvl, mode, hier_w[lvl], va_idx
                )
        ablation[mode] = {}
        for lvl in levels:
            met = eval_pmf_detailed(oof_by_lvl[lvl], y_delay_nc, y_bin_nc, is_reg_nc, h_arr_nc)
            ablation[mode][lvl] = met
            # Prefer S2 (regime x horizon x has_obs) if within 1e-5 of S0/S1
            eff_crps = float(met["crps_min"]) - (1e-5 if lvl == "S2" else 0.0)
            if eff_crps < best_score:
                best_score = eff_crps
                best_mode = mode
                best_lvl = lvl
                best_oof = oof_by_lvl[lvl].copy()

    assert best_oof is not None
    arr_final = probs_nc if best_mode == "linear_pmf" else lps_nc
    final_hier_w = fit_hierarchical_weights(
        arr_final,
        np.arange(n_nc, dtype=np.int64),
        val_reg_feats_nc,
        y_delay_nc,
        y_bin_nc,
        best_single_idx=best_single_idx,
        max_level=best_lvl,
        blend_mode=best_mode,
        reg_l2=reg_l2,
        nll_weight=nll_weight,
        min_bucket_rows=min_bucket_rows,
    )
    oof_selected_metrics = eval_pmf_detailed(best_oof, y_delay_nc, y_bin_nc, is_reg_nc, h_arr_nc)
    return {
        "cv_mode": cv_mode,
        "single_model_val_metrics": single_metrics,
        "best_single_model": specs[best_single_idx].name,
        "linear_pmf_oof_ablation": ablation["linear_pmf"],
        "logit_pool_oof_ablation": ablation["logit_pool"],
        "iter2_oof_ablation": {"tested": False},
        "h150_guard_oof_ablation": {"tested": False},
        "selected_mode": best_mode,
        "selected_level": best_lvl,
        "use_iter2": any(s.name == "iter2" for s in specs),
        "active_indices": list(range(len(specs))),
        "active_components": [s.name for s in specs],
        "selected_h150_floor": 0.0,
        "oof_selected_metrics": oof_selected_metrics,
        "weights_by_key": final_hier_w[best_lvl],
        "oof_pmf_nc": best_oof,
    }


def _combine_raw_factor_L(
    L_iter7: np.ndarray,
    L_iter9: np.ndarray,
    w9: float,
    max_norm: float = 0.98,
) -> np.ndarray:
    """Form linear blend (1 - w9) * L_iter7 + w9 * L_iter9 projected onto ||L||_2 <= max_norm."""
    if w9 <= 0.0:
        out = np.asarray(L_iter7, dtype=np.float32).copy()
    elif w9 >= 1.0:
        out = np.asarray(L_iter9, dtype=np.float32).copy()
    else:
        out = ((1.0 - float(w9)) * np.asarray(L_iter7, dtype=np.float32) + float(w9) * np.asarray(L_iter9, dtype=np.float32))
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    proj = np.where(norms > max_norm, max_norm / np.maximum(norms, 1e-8), 1.0).astype(np.float32)
    return (out * proj).astype(np.float32)


def select_factor_L_on_val(
    *,
    val_pmf: np.ndarray,
    val_pcan: np.ndarray,
    val_h_arr: np.ndarray,
    val_L_iter7: np.ndarray,
    val_L_iter9: np.ndarray,
    val_tr_pairs: dict[str, np.ndarray],
    val_chains: dict[str, np.ndarray],
    allow_iter9: bool,
    device: Any,
    mc_draws: int,
    seed: int,
) -> dict[str, Any]:
    """Compare Iter 7 vs Iter 9 vs linear blend factor_L cleanly on Val transfer pairs."""
    candidates: list[tuple[str, float]] = [("iter7", 0.0)]
    if allow_iter9:
        candidates.extend(
            [
                ("iter9", 1.0),
                ("linear_0.25_iter9", 0.25),
                ("linear_0.50_iter9", 0.50),
                ("linear_0.75_iter9", 0.75),
            ]
        )

    u_v, v_v = val_tr_pairs["u_row"], val_tr_pairs["v_row"]
    comparison: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None
    best_alpha_by_h: dict[str, float] | None = None
    best_cop_report: dict[str, Any] | None = None
    best_val_L_scaled: np.ndarray | None = None

    for cand_name, w9 in candidates:
        L_raw = _combine_raw_factor_L(val_L_iter7, val_L_iter9, w9=w9, max_norm=0.98)
        alpha_h, cop_rep = tune_horizon_copula_alpha_on_val(
            val_pmf=val_pmf.astype(np.float32),
            val_pcan=val_pcan,
            val_L=L_raw,
            val_tr_pairs=val_tr_pairs,
            device=device,
            n_draws=mc_draws,
            seed=seed,
        )
        L_scaled = scale_factor_L_by_horizon(L_raw, val_h_arr, alpha_h, max_norm=0.98)
        del L_raw

        p_cop = compute_discrete_copula_transfer_probs_mc(
            val_pmf[u_v], val_pcan[u_v], L_scaled[u_v],
            val_pmf[v_v], val_pcan[v_v], L_scaled[v_v],
            val_tr_pairs["sched_buf"], val_tr_pairs["min_tr"],
            device=device, n_draws=mc_draws, chunk_size=8192, seed=seed,
        )
        tr_brier = float(np.mean((p_cop - val_tr_pairs["caught"]) ** 2))
        tr_ece = ece_10bin(val_tr_pairs["caught"], p_cop)
        tr_auc = roc_auc_score_fast(val_tr_pairs["caught"], p_cop)
        chain_res = evaluate_val_multileg_joint_mc(
            val_chains, val_pmf.astype(np.float32), val_pcan, L_scaled,
            device=device, n_draws=mc_draws, seed=seed,
        )
        cop_rep["calibrated_overall"] = {
            "brier": round(tr_brier, 6),
            "ece_10bin": round(tr_ece, 6),
            "roc_auc": round(tr_auc, 5),
        }
        cop_rep["val_3leg_joint_mc"] = chain_res

        entry = {
            "name": cand_name,
            "w_iter9": float(w9),
            "w_iter7": float(1.0 - w9),
            "alpha_by_horizon": alpha_h,
            "val_tr_brier": round(tr_brier, 6),
            "val_tr_ece": round(tr_ece, 6),
            "val_tr_auc": round(tr_auc, 5),
            "val_3leg_joint_brier": chain_res.get("joint_mc_brier"),
            "val_3leg_joint_auc": chain_res.get("joint_mc_auc"),
        }
        comparison.append(entry)

        if best_entry is None or tr_brier < float(best_entry["val_tr_brier_exact"]) - 1e-7:
            best_entry = {**entry, "val_tr_brier_exact": tr_brier}
            best_alpha_by_h = alpha_h
            best_cop_report = cop_rep
            best_val_L_scaled = L_scaled
        else:
            del L_scaled

    assert best_entry is not None and best_alpha_by_h is not None and best_cop_report is not None and best_val_L_scaled is not None
    best_cop_report["factor_source_comparison"] = comparison
    best_cop_report["selected_factor_source"] = {
        "name": best_entry["name"],
        "w_iter7": best_entry["w_iter7"],
        "w_iter9": best_entry["w_iter9"],
    }
    return {
        "selected_name": best_entry["name"],
        "w_iter7": best_entry["w_iter7"],
        "w_iter9": best_entry["w_iter9"],
        "alpha_by_horizon": best_alpha_by_h,
        "copula_val_report": best_cop_report,
        "val_L_scaled": best_val_L_scaled,
        "comparison": comparison,
    }


def verify_all_21_float16_exports(
    preds_dir: Path,
    ref_splits: dict[str, dict[str, np.ndarray]],
) -> dict[str, Any]:
    """Verify float16 serialized roundtrip parity across all 21 .npy files (7 prefixes x 3 arrays)."""
    report: dict[str, Any] = {"n_files_checked": 0, "all_passed": True, "by_prefix": {}}
    for pref in SPLIT_PREFIXES:
        ref = ref_splits[pref]
        exp_n = int(ref["n_rows"])

        dp = preds_dir / f"{pref}_delay_logits.npy"
        cp = preds_dir / f"{pref}_cancel_logits.npy"
        lp = preds_dir / f"{pref}_factor_L.npy"
        for p in (dp, cp, lp):
            assert p.exists(), f"Missing serialized float16 export: {p}"

        d_f16 = np.load(dp)
        c_f16 = np.load(cp)
        l_f16 = np.load(lp)
        report["n_files_checked"] += 3

        assert d_f16.dtype == np.float16 and d_f16.shape == (exp_n, NUM_BINS), f"{dp}: {d_f16.dtype} {d_f16.shape}"
        assert c_f16.dtype == np.float16 and c_f16.shape == (exp_n,), f"{cp}: {c_f16.dtype} {c_f16.shape}"
        assert l_f16.dtype == np.float16 and l_f16.shape == (exp_n, 16), f"{lp}: {l_f16.dtype} {l_f16.shape}"
        assert np.all(np.isfinite(d_f16)) and np.all(np.isfinite(c_f16)) and np.all(np.isfinite(l_f16))

        pmf_rt = _logits_to_probs_f64(d_f16)
        pcan_rt = _sigmoid_np(c_f16)
        L_rt = l_f16.astype(np.float32)

        l_norm_max = float(np.linalg.norm(L_rt, axis=-1).max()) if exp_n > 0 else 0.0
        assert l_norm_max <= 0.98 + 1e-2, f"{lp} ||L||_2 exceeded bound: {l_norm_max}"

        max_pmf_diff = float(np.max(np.abs(pmf_rt - ref["pmf"])))
        max_pcan_diff = float(np.max(np.abs(pcan_rt - ref["p_cancel"])))
        max_L_diff = float(np.max(np.abs(L_rt - ref["L"])))
        assert max_pmf_diff < 5e-3, f"{dp} PMF roundtrip diff {max_pmf_diff} >= 5e-3"
        assert max_pcan_diff < 5e-3, f"{cp} p_cancel roundtrip diff {max_pcan_diff} >= 5e-3"
        assert max_L_diff < 5e-3, f"{lp} factor_L roundtrip diff {max_L_diff} >= 5e-3"

        pref_rec: dict[str, Any] = {
            "n_rows": exp_n,
            "max_abs_pmf_diff": round(max_pmf_diff, 6),
            "max_abs_pcan_diff": round(max_pcan_diff, 6),
            "max_abs_L_diff": round(max_L_diff, 6),
            "max_L_norm": round(l_norm_max, 5),
        }
        if "y_delay_nc" in ref:
            crps_mem = compute_pmf_crps(ref["pmf"][ref["nc_mask"]], ref["y_delay_nc"])
            crps_rt = compute_pmf_crps(pmf_rt[ref["nc_mask"]], ref["y_delay_nc"])
            crps_diff = abs(crps_rt - crps_mem)
            assert crps_diff <= 1e-4, f"{dp} CRPS roundtrip delta {crps_diff:.6f} > 1e-4"
            pref_rec["crps_mem"] = round(crps_mem, 5)
            pref_rec["crps_f16_rt"] = round(crps_rt, 5)
            pref_rec["abs_crps_diff"] = round(crps_diff, 6)

        report["by_prefix"][pref] = pref_rec

    assert report["n_files_checked"] == 21
    return report


def run_iter9_ens_pipeline(
    *,
    models_dir: Path,
    out_dir: Path,
    results_path: Path,
    feature_files: dict[str, Path],
    snapshot_files: dict[str, Path],
    eval_ds: EvalDatasets | None,
    baseline_json_path: Path,
    iter8_ref_oof_crps: float | None = ITER8_REF_OOF_CRPS,
    mc_draws: int = 4000,
    min_bucket_rows: int = 500,
    nll_weight: float = 0.05,
    reg_l2: float = 2e-3,
    seed: int = 42,
    save_preds: bool = True,
    device_arg: str = "auto",
    blocked_cv: bool = False,
) -> dict[str, Any]:
    t_all = time.time()
    device = resolve_device(device_arg)

    specs, factor_files_by_model = discover_iter9_ens_components(models_dir)
    print(f"[iter9_ens] Discovered {len(specs)} aligned models: {[(s.name, s.source_dir) for s in specs]}", flush=True)
    ref_str = f"{iter8_ref_oof_crps:.5f}" if iter8_ref_oof_crps is not None else "None(compare vs without_iter9)"
    print(f"[iter9_ens] Device={device} | blocked_cv={blocked_cv} | mc_draws={mc_draws} | iter8_ref_oof_crps={ref_str}", flush=True)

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

    # 2. Nested Val Strategy & Model Selection (Blocked-CV S2 or GroupKFold, with vs without Iter 9)
    t_blend = time.time()
    selector_fn = select_blocked_cv_s2_meta_stacker if blocked_cv else select_blend_strategy_oof
    sel_5 = selector_fn(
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
    cal_5 = calibrate_regime_temp_and_pit_oof(
        oof_blend_nc=sel_5["oof_pmf_nc"],
        y_delay_nc=y_delay_nc,
        y_bin_nc=y_bin_nc,
        is_reg_nc=val_reg_feats_nc["is_regional"],
        dates_nc=dates_nc,
        global_nc_indices=global_nc_indices,
        h_arr_nc=val_reg_feats_nc["h_arr_min"],
        seed=20261119,
    )
    crps_5_final = float(cal_5["final_oof_metrics"]["crps_min"])

    # Also evaluate exact baseline without Iter 9 for strict ablation
    no9_indices = [i for i, sp in enumerate(specs) if sp.name != "iter9"]
    specs_no9 = [specs[i] for i in no9_indices]
    logits_no9 = [val_delay_logits[i] for i in no9_indices]
    sel_no9 = selector_fn(
        specs=specs_no9,
        val_delay_logits=logits_no9,
        val_reg_feats_nc=val_reg_feats_nc,
        y_delay_nc=y_delay_nc,
        y_bin_nc=y_bin_nc,
        dates_nc=dates_nc,
        nc_mask=nc_val,
        reg_l2=reg_l2,
        nll_weight=nll_weight,
        min_bucket_rows=min_bucket_rows,
    )
    cal_no9 = calibrate_regime_temp_and_pit_oof(
        oof_blend_nc=sel_no9["oof_pmf_nc"],
        y_delay_nc=y_delay_nc,
        y_bin_nc=y_bin_nc,
        is_reg_nc=val_reg_feats_nc["is_regional"],
        dates_nc=dates_nc,
        global_nc_indices=global_nc_indices,
        h_arr_nc=val_reg_feats_nc["h_arr_min"],
        seed=20261119,
    )
    crps_no9_final = float(cal_no9["final_oof_metrics"]["crps_min"])

    # Gate: only keep Iter 9 if Val OOF CRPS strictly improves over without-iter9 (and Iter 8 ref when applicable)
    beats_ref = True if iter8_ref_oof_crps is None else (crps_5_final < iter8_ref_oof_crps - 1e-6)
    keep_iter9 = bool(beats_ref and crps_5_final < crps_no9_final - 1e-6)
    iter9_oof_ablation = {
        "iter8_ref_oof_crps": iter8_ref_oof_crps,
        "without_iter9_oof_crps": crps_no9_final,
        "with_iter9_oof_crps": crps_5_final,
        "crps_gain_vs_iter8_ref": round(iter8_ref_oof_crps - crps_5_final, 5) if iter8_ref_oof_crps is not None else None,
        "crps_gain_vs_without_iter9": round(crps_no9_final - crps_5_final, 5),
        "kept_iter9": keep_iter9,
    }

    if keep_iter9:
        used_specs = specs
        used_val_delay_logits = val_delay_logits
        sel_res = sel_5
        cal_res = cal_5
        del sel_no9, cal_no9
    else:
        print(
            f"[iter9_ens][GATE] Dropping iter9: 5-model OOF CRPS={crps_5_final:.5f} did NOT strictly beat "
            f"iter8 ref={iter8_ref_oof_crps} & without_iter9={crps_no9_final:.5f}.",
            flush=True,
        )
        used_specs = specs_no9
        used_val_delay_logits = logits_no9
        sel_res = sel_no9
        cal_res = cal_no9
        del sel_5, cal_5

    del sel_res["oof_pmf_nc"], cal_res["oof_pmf_final_nc"]
    gc.collect()

    blend_mode = sel_res["selected_mode"]
    strat_level = sel_res["selected_level"]
    active_indices = sel_res["active_indices"]
    active_specs = [used_specs[i] for i in active_indices]
    weights_by_key = sel_res["weights_by_key"]
    temp_by_regime = cal_res["temp_by_regime"]
    apply_pit_by_regime = cal_res["apply_pit_by_regime"]
    knots_by_regime = cal_res["knots_by_regime"]

    print(
        f"[iter9_ens][Val GroupKFold] kept_iter9={keep_iter9} | with_iter9={crps_5_final:.5f} vs "
        f"no_iter9={crps_no9_final:.5f} vs iter8_ref={iter8_ref_oof_crps} | "
        f"mode={blend_mode} level={strat_level} use_iter2={sel_res['use_iter2']} "
        f"h150_floor={sel_res['selected_h150_floor']} ({time.time() - t_blend:.2f}s, rss={_peak_rss_gib():.2f} GiB)",
        flush=True,
    )
    for k_i in range(strat_num_buckets(strat_level)):
        w_str = ", ".join(f"{s.name}:{w:.3f}" for s, w in zip(active_specs, weights_by_key[k_i]))
        print(f"    [{strat_key_label(strat_level, k_i):<18s}] -> {w_str}", flush=True)
    print(
        f"[iter9_ens][Cal/PIT][Val GroupKFold] T=(FV:{temp_by_regime[0]:.2f}, RV:{temp_by_regime[1]:.2f}) | "
        f"PIT=(FV:{apply_pit_by_regime[0]}@{cal_res['pit_report']['FV']['selected_lambda_id']}, "
        f"RV:{apply_pit_by_regime[1]}@{cal_res['pit_report']['RV']['selected_lambda_id']}) | "
        f"final OOF CRPS={cal_res['final_oof_metrics']['crps_min']:.5f} "
        f"FV_CRPS={cal_res['final_oof_metrics']['fv_crps']:.5f} RV_CRPS={cal_res['final_oof_metrics']['rv_crps']:.5f}",
        flush=True,
    )

    active_val_logits = [used_val_delay_logits[i] for i in active_indices]
    val_pmf_all = apply_stratified_blend(
        active_val_logits, val_reg_feats, strat_level, blend_mode, weights_by_key
    )
    val_pmf_all = apply_regime_temp_and_pit(
        val_pmf_all, val_reg_feats["is_regional"], temp_by_regime, apply_pit_by_regime, knots_by_regime
    )
    del val_delay_logits, used_val_delay_logits, active_val_logits
    gc.collect()

    # 3. Cancel Meta-Stacker (5-fold GroupKFold on Val)
    t_can = time.time()
    val_cancel_logits = [np.load(sp.cancel_files["val"]) for sp in used_specs]
    for sp, arr in zip(used_specs, val_cancel_logits):
        if not np.all(np.isfinite(arr)):
            raise AssertionError(f"{sp.name}.val cancel logits contain NaN/Inf")
    can_res = fit_val_cancel_meta_stacker(
        specs=used_specs,
        val_cancel_logits=val_cancel_logits,
        val_reg_feats=val_reg_feats,
        y_canceled_val=y_canceled_val,
        val_dates=val_dates,
    )
    val_pcan_all = can_res["val_p_cancel"]
    del val_cancel_logits
    gc.collect()
    print(
        f"[iter9_ens][Cancel][Val GroupKFold] fs={can_res['selected_feature_set']} C={can_res['selected_C']} "
        f"cal={can_res['calibrator_method']} | OOF Brier={can_res['oof_val_metrics']['brier']:.6f} "
        f"LL={can_res['oof_val_metrics']['logloss']:.6f} AUC={can_res['oof_val_metrics']['roc_auc']:.5f} "
        f"coefs={can_res['coefficients']} ({time.time() - t_can:.2f}s)",
        flush=True,
    )

    # 4. Compare Iter 7 vs Iter 9 vs Linear Blend factor_L on Val Transfers
    t_cop_val = time.time()
    val_tr_pairs = build_val_transfer_pairs_from_snapshots(
        snapshot_files["val"], min_buf_min=4.0, max_buf_min=35.0, min_transfer_min=6.0, max_pairs_per_bucket=50_000
    )
    val_chains = build_val_multileg_chains_from_snapshots(snapshot_files["val"], min_transfer_min=6.0, max_chains=4000)
    val_L_7 = np.load(factor_files_by_model["iter7"]["val"]).astype(np.float32)
    val_L_9 = np.load(factor_files_by_model["iter9"]["val"]).astype(np.float32)
    assert val_L_7.shape == (n_val, 16) and val_L_9.shape == (n_val, 16)

    factor_sel = select_factor_L_on_val(
        val_pmf=val_pmf_all,
        val_pcan=val_pcan_all,
        val_h_arr=val_reg_feats["h_arr_min"],
        val_L_iter7=val_L_7,
        val_L_iter9=val_L_9,
        val_tr_pairs=val_tr_pairs,
        val_chains=val_chains,
        allow_iter9=keep_iter9,
        device=device,
        mc_draws=mc_draws,
        seed=seed,
    )
    del val_L_7, val_L_9
    w_iter9_L = float(factor_sel["w_iter9"])
    alpha_by_h = factor_sel["alpha_by_horizon"]
    copula_val_report = factor_sel["copula_val_report"]
    val_L_scaled = factor_sel["val_L_scaled"]
    print(
        f"[iter9_ens][Copula][Val] selected_factor={factor_sel['selected_name']} (w7={factor_sel['w_iter7']}, w9={w_iter9_L}) | "
        f"alpha(h)={alpha_by_h} | comparison={[(c['name'], c['val_tr_brier'], c['val_3leg_joint_brier']) for c in factor_sel['comparison']]} "
        f"({time.time() - t_cop_val:.2f}s, rss={_peak_rss_gib():.2f} GiB)",
        flush=True,
    )

    preds_manifest: dict[str, Any] = {}
    preds_dir = out_dir / "preds"
    roundtrip_refs: dict[str, dict[str, np.ndarray]] = {}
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
        roundtrip_refs["val"] = {
            "n_rows": n_val,
            "pmf": val_pmf_all,
            "p_cancel": val_pcan_all,
            "L": val_L_scaled,
            "nc_mask": nc_val,
            "y_delay_nc": y_delay_nc,
        }
        del val_dl_f16, val_cl_f16, val_l_f16

    del val_tr_pairs, val_chains, val_reg_feats, val_reg_feats_nc
    gc.collect()

    # 5. Streaming Split Inference & Float16 Export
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

        c_all = [np.load(sp.cancel_files[prefix]) for sp in used_specs]
        for sp, arr in zip(used_specs, c_all):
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

        L_7 = np.load(factor_files_by_model["iter7"][prefix]).astype(np.float32)
        L_9 = np.load(factor_files_by_model["iter9"][prefix]).astype(np.float32)
        assert L_7.shape == (expected_rows, 16) and L_9.shape == (expected_rows, 16)
        assert np.all(np.isfinite(L_7)) and np.all(np.isfinite(L_9))
        L_raw = _combine_raw_factor_L(L_7, L_9, w9=w_iter9_L, max_norm=0.98)
        L_scaled = scale_factor_L_by_horizon(L_raw, reg_feats["h_arr_min"], alpha_by_h, max_norm=0.98)
        del L_7, L_9, L_raw, reg_feats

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

    # 6. Save Config & Cancel Stacker Before Held-Out Evaluation
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "cancel_stacker.pkl").open("wb") as f:
        pickle.dump(
            {
                "component_names": [s.name for s in used_specs],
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
        "candidate_models": [{"name": s.name, "source": s.source_dir} for s in specs],
        "component_models": [{"name": s.name, "source": s.source_dir} for s in used_specs],
        "active_components": [s.name for s in active_specs],
        "kept_iter9": keep_iter9,
        "iter9_oof_ablation": iter9_oof_ablation,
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
        "copula_factor_source": {
            "name": factor_sel["selected_name"],
            "w_iter7": factor_sel["w_iter7"],
            "w_iter9": factor_sel["w_iter9"],
        },
        "copula_alpha_by_horizon": alpha_by_h,
    }
    with (out_dir / "ensemble_config.json").open("w", encoding="utf-8") as f:
        json.dump(ensemble_cfg, f, indent=2)

    val_metrics = {
        "n_val_total": int(n_val),
        "n_val_noncanceled": int(nc_val.sum()),
        "kept_iter9": keep_iter9,
        "iter9_oof_ablation": iter9_oof_ablation,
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

    # 7. Held-Out Split Inference + Evaluation + All-21 Float16 Roundtrip Check
    if eval_ds is None:
        eval_con = duckdb.connect(config={"memory_limit": "2000MB", "threads": "4"})
        try:
            eval_ds = load_aligned_eval_datasets(
                con=eval_con,
                snap_dir=snapshot_files["test"].parent,
                feat_dir=feature_files["test"].parent,
            )
        finally:
            eval_con.close()
        gc.collect()

    t_eval = time.time()
    pmf_test, pcan_test, L_test = _predict_split("test", len(eval_ds.snapshots_test))
    test_bundle = make_pmf_bundle(pmf_test, pcan_test, centers=BIN_CENTERS)
    if save_preds:
        nc_t = eval_ds.snapshots_test["y_canceled"].to_numpy() == 0
        roundtrip_refs["test"] = {
            "n_rows": len(eval_ds.snapshots_test),
            "pmf": pmf_test,
            "p_cancel": pcan_test,
            "L": L_test,
            "nc_mask": nc_t,
            "y_delay_nc": eval_ds.snapshots_test["y_delay_min"].to_numpy(dtype=np.float64)[nc_t],
        }

    pmf_ko, pcan_ko, L_ko = _predict_split("knockon_slice_test", len(eval_ds.knockon_test))
    ko_bundle = make_pmf_bundle(pmf_ko, pcan_ko, centers=BIN_CENTERS)
    if save_preds:
        nc_ko = eval_ds.knockon_test["y_canceled"].to_numpy() == 0
        roundtrip_refs["knockon_slice_test"] = {
            "n_rows": len(eval_ds.knockon_test),
            "pmf": pmf_ko,
            "p_cancel": pcan_ko,
            "L": L_ko,
            "nc_mask": nc_ko,
            "y_delay_nc": eval_ds.knockon_test["y_delay_min"].to_numpy(dtype=np.float64)[nc_ko],
        }

    pmf_tr_a, pcan_tr_a, L_tr_a = _predict_split("transfers_test_A", len(eval_ds.transfers_test))
    pmf_tr_b, pcan_tr_b, L_tr_b = _predict_split("transfers_test_B", len(eval_ds.transfers_test))
    tr_a_bundle = make_pmf_bundle(pmf_tr_a, pcan_tr_a, centers=BIN_CENTERS)
    tr_b_bundle = make_pmf_bundle(pmf_tr_b, pcan_tr_b, centers=BIN_CENTERS)
    if save_preds:
        roundtrip_refs["transfers_test_A"] = {"n_rows": len(eval_ds.transfers_test), "pmf": pmf_tr_a, "p_cancel": pcan_tr_a, "L": L_tr_a}
        roundtrip_refs["transfers_test_B"] = {"n_rows": len(eval_ds.transfers_test), "pmf": pmf_tr_b, "p_cancel": pcan_tr_b, "L": L_tr_b}

    pmf_sr_arr, pcan_sr_arr, L_sr_arr = _predict_split("sample_routes_test", len(eval_ds.sample_routes_test))
    pmf_sr_dep, pcan_sr_dep, L_sr_dep = _predict_split("sample_routes_test_dep", len(eval_ds.sample_routes_test))
    sr_arr_bundle = make_pmf_bundle(pmf_sr_arr, pcan_sr_arr, centers=BIN_CENTERS)
    sr_dep_bundle = make_pmf_bundle(pmf_sr_dep, pcan_sr_dep, centers=BIN_CENTERS)
    if save_preds:
        roundtrip_refs["sample_routes_test"] = {"n_rows": len(eval_ds.sample_routes_test), "pmf": pmf_sr_arr, "p_cancel": pcan_sr_arr, "L": L_sr_arr}
        roundtrip_refs["sample_routes_test_dep"] = {"n_rows": len(eval_ds.sample_routes_test), "pmf": pmf_sr_dep, "p_cancel": pcan_sr_dep, "L": L_sr_dep}

    pred_s = round(time.time() - t_eval, 2)

    roundtrip_report: dict[str, Any] = {"skipped": not save_preds}
    if save_preds:
        roundtrip_report = verify_all_21_float16_exports(preds_dir, roundtrip_refs)
        with (preds_dir / "preds_manifest.json").open("w", encoding="utf-8") as f:
            json.dump(preds_manifest, f, indent=2)
        print(f"[iter9_ens][roundtrip PASSED] Verified all {roundtrip_report['n_files_checked']} float16 .npy exports.", flush=True)

    del roundtrip_refs, val_pmf_all, val_pcan_all, val_L_scaled, pmf_test, pcan_test, L_test, pmf_ko, pcan_ko, L_ko
    gc.collect()

    extra_meta = {
        "ensemble_candidates": [s.name for s in specs],
        "ensemble_components": [s.name for s in used_specs],
        "active_components": [s.name for s in active_specs],
        "kept_iter9": keep_iter9,
        "iter9_oof_ablation": iter9_oof_ablation,
        "blend_mode": blend_mode,
        "stratification_level": strat_level,
        "use_iter2": sel_res["use_iter2"],
        "temperature_by_regime": {"FV": temp_by_regime[0], "RV": temp_by_regime[1]},
        "apply_pit_by_regime": {"FV": apply_pit_by_regime[0], "RV": apply_pit_by_regime[1]},
        "cancel_stacker_fs": can_res["selected_feature_set"],
        "cancel_stacker_C": can_res["selected_C"],
        "cancel_stacker_calibrator": can_res["calibrator_method"],
        "copula_factor_source": ensemble_cfg["copula_factor_source"],
        "copula_alpha_by_horizon": alpha_by_h,
        "eval_predict_seconds": pred_s,
    }

    indep_payload = score_and_save_model(
        name="iter9_ens_superensemble_indep",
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
        "model_name": "iter9_ens_superensemble_discrete_copula",
        "factor_source": ensemble_cfg["copula_factor_source"],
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
    indep_payload["float16_roundtrip_verification"] = roundtrip_report
    indep_payload["meta"]["peak_rss_gib"] = peak_rss
    indep_payload["meta"]["total_seconds"] = total_s
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(indep_payload, f, indent=2, ensure_ascii=False)

    meta_out = {
        **extra_meta,
        "ensemble_config": ensemble_cfg,
        "preds_manifest": preds_manifest,
        "float16_roundtrip_verification": roundtrip_report,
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
    print("\n=== ITER 9_ENS FINAL 5-MODEL SUPER-ENSEMBLE: HELD-OUT SUMMARY ===", flush=True)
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
    print(f"[iter9_ens] Complete in {total_s}s | peak_rss={peak_rss:.2f} GiB -> {results_path}", flush=True)
    return indep_payload


def run_smoke_test(smoke_root: Path = Path("/tmp/iter9_ens_smoke")) -> dict[str, Any]:
    """Synthetic end-to-end smoke test verifying 5-model stacking, Iter 9 gate, factor selection, zero leakage, & 21-file float16 roundtrip."""
    import pyarrow as pa

    t0 = time.time()
    shutil.rmtree(smoke_root, ignore_errors=True)
    smoke_root.mkdir(parents=True, exist_ok=True)
    print(f"[iter9_ens][smoke] Running end-to-end smoke test in {smoke_root}...", flush=True)

    rng = np.random.default_rng(20261209)
    models_dir = smoke_root / "models"
    out_dir = smoke_root / "models" / "iter9_ens"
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
            "h_arr": h_arr, "is_reg": is_reg, "has_obs": has_obs, "is_ko": is_ko, "z_lat": z_lat,
            "true_mean": true_mean, "y_delay": y_delay, "y_can": y_can, "can_lgt_true": can_lgt_true,
            "dates": dates, "hb_str": hb_str, "tcat": tcat,
        }

    def _gauss_logits(mu: np.ndarray, sig: float) -> np.ndarray:
        c = BIN_CENTERS[None, :]
        lp = -0.5 * ((c - mu[:, None]) / sig) ** 2
        return np.clip(_logits_to_logprobs_f64(lp), -25.0, 0.0).astype(np.float16)

    def _synth_preds(sim: dict[str, Any]) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
        tm = sim["true_mean"]
        h = sim["h_arr"]
        r = sim["is_reg"]
        z = sim["z_lat"]
        clt = sim["can_lgt_true"]
        n = len(tm)

        mu2 = tm + np.where(r == 1, rng.normal(0.0, 1.8, n), rng.normal(1.2, 2.4, n))
        mu5 = tm + np.where(h > 150.0, rng.normal(0.0, 1.6, n), rng.normal(0.5, 2.0, n))
        mu6 = tm + np.where(h > 150.0, rng.normal(0.0, 1.6, n), rng.normal(-0.4, 2.0, n))
        mu7 = tm + np.where(r == 0, rng.normal(0.0, 1.4, n), rng.normal(0.4, 1.7, n))
        # Make iter9 genuinely strong and complementary
        mu9 = tm + np.where(r == 0, rng.normal(0.0, 0.9, n), rng.normal(-0.2, 1.2, n))

        c5 = np.clip(clt + rng.normal(0.0, 0.30, n), -15, 15).astype(np.float16)
        c7 = np.clip(clt + rng.normal(0.0, 0.25, n) + 0.15 * z, -15, 15).astype(np.float16)
        c9 = np.clip(clt + rng.normal(0.0, 0.20, n) - 0.10 * z, -15, 15).astype(np.float16)
        c2 = np.clip(clt + rng.normal(0.1, 0.45, n), -15, 15).astype(np.float16)

        L7 = np.zeros((n, 16), dtype=np.float32)
        L7[:, 0] = 0.65 * np.tanh(z)
        L7[:, 1:] = rng.normal(0.0, 0.04, size=(n, 15))
        n7 = np.linalg.norm(L7, axis=-1, keepdims=True)
        L7 = (L7 * np.where(n7 > 0.95, 0.95 / np.maximum(n7, 1e-8), 1.0)).astype(np.float16)

        L9 = np.zeros((n, 16), dtype=np.float32)
        L9[:, 0] = 0.78 * np.tanh(z)
        L9[:, 1:] = rng.normal(0.0, 0.04, size=(n, 15))
        n9 = np.linalg.norm(L9, axis=-1, keepdims=True)
        L9 = (L9 * np.where(n9 > 0.95, 0.95 / np.maximum(n9, 1e-8), 1.0)).astype(np.float16)

        return {
            "iter2": (_gauss_logits(mu2, 2.8), c2),
            "iter5": (_gauss_logits(mu5, 2.5), c5),
            "iter6": (_gauss_logits(mu6, 2.5), c5),
            "iter7": (_gauss_logits(mu7, 2.3), c7),
            "iter9": (_gauss_logits(mu9, 2.1), c9),
        }, L7, L9

    n_val = 6000
    val_sim = _make_sim(n_val, ["2026-11-19", "2026-11-20", "2026-11-21", "2026-11-22", "2026-11-23"])
    base_ts = np.datetime64("2026-11-20T12:00:00")
    t_now_val = np.repeat(base_ts, n_val)
    station_keys = np.array([f"ST_{i % 6}" for i in range(n_val)])
    station_keys[:4000] = "HUB_0"
    station_keys[4000:5000] = "HUB_1"
    ride_ids = np.array([f"R_{i}" for i in range(n_val)])
    stop_seqs = np.full(n_val, 5, dtype=np.int32)
    t_arr_val = base_ts + rng.integers(10, 160, size=n_val).astype("timedelta64[m]")
    t_dep_val = t_arr_val + np.timedelta64(2, "m")

    u_v = np.arange(0, 1500, dtype=np.int64)
    v_v = np.arange(1500, 3000, dtype=np.int64)
    val_sim["z_lat"][v_v] = 0.8 * val_sim["z_lat"][u_v] + 0.6 * rng.normal(0.0, 1.0, size=1500)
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
                "t_now_utc": t_now_val, "station_key": station_keys, "ride_instance_id": ride_ids,
                "stop_seq": stop_seqs, "h_arr_min": val_sim["h_arr"], "t_sched_arr_utc": t_arr_val,
                "t_sched_dep_utc": t_dep_val, "d_ris": np.zeros(n_val, dtype=np.float32),
                "is_canceled_ris": np.zeros(n_val, dtype=np.int8), "service_date": val_sim["dates"],
                "y_delay_min": val_sim["y_delay"], "y_canceled": val_sim["y_can"],
            }
        ),
        snap_dir / "snapshots_val.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "h_arr_min": val_sim["h_arr"], "is_regional": val_sim["is_reg"],
                "has_obs_upstream": val_sim["has_obs"], "knockon_upstream_ice_late": val_sim["is_ko"],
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
        (tr_a_sim["y_can"] == 0) & (tr_b_sim["y_can"] == 0)
        & ((tr_buf + np.nan_to_num(tr_b_sim["y_delay"], nan=0.0) - np.nan_to_num(tr_a_sim["y_delay"], nan=0.0)) >= tr_mtr)
    ).astype(np.int8)

    n_sr = n_itins * 2
    sr_h = rng.choice([80.0, 240.0, 420.0], size=n_sr).astype(np.float32)
    sr_arr_sim = _make_sim(n_sr, ["2026-11-25"], h_override=sr_h)
    sr_dep_sim = _make_sim(n_sr, ["2026-11-25"], h_override=np.minimum(sr_h, 200.0), reg_override=sr_arr_sim["is_reg"])

    pq.write_table(pa.table({"h_arr_min": test_sim["h_arr"], "is_regional": test_sim["is_reg"], "has_obs_upstream": test_sim["has_obs"], "knockon_upstream_ice_late": test_sim["is_ko"]}), feat_dir / "features_test.parquet")
    pq.write_table(pa.table({"h_arr_min": ko_sim["h_arr"], "is_regional": ko_sim["is_reg"], "has_obs_upstream": ko_sim["has_obs"], "knockon_upstream_ice_late": np.ones(n_ko, dtype=np.int8)}), feat_dir / "features_knockon_slice_test.parquet")
    pq.write_table(pa.table({"h_arr_min_A": tr_a_sim["h_arr"], "is_regional_A": tr_a_sim["is_reg"], "has_obs_upstream_A": tr_a_sim["has_obs"], "knockon_upstream_ice_late_A": tr_a_sim["is_ko"], "h_arr_min_B": tr_b_sim["h_arr"], "is_regional_B": tr_b_sim["is_reg"], "has_obs_upstream_B": tr_b_sim["has_obs"], "knockon_upstream_ice_late_B": tr_b_sim["is_ko"]}), feat_dir / "features_transfers_test.parquet")
    pq.write_table(pa.table({"h_arr_min_arr": sr_arr_sim["h_arr"], "is_regional_arr": sr_arr_sim["is_reg"], "has_obs_upstream_arr": sr_arr_sim["has_obs"], "knockon_upstream_ice_late_arr": sr_arr_sim["is_ko"], "h_arr_min_dep": sr_dep_sim["h_arr"], "is_regional_dep": sr_dep_sim["is_reg"], "has_obs_upstream_dep": sr_dep_sim["has_obs"], "knockon_upstream_ice_late_dep": sr_dep_sim["is_ko"]}), feat_dir / "features_sample_routes_test.parquet")

    df_test = pd.DataFrame({"y_canceled": test_sim["y_can"], "y_delay_min": test_sim["y_delay"], "horizon_bucket": test_sim["hb_str"], "train_cat": test_sim["tcat"]})
    df_ko = pd.DataFrame({"y_canceled": ko_sim["y_can"], "y_delay_min": ko_sim["y_delay"], "horizon_bucket": ko_sim["hb_str"], "train_cat": ko_sim["tcat"], "n_conflict_fv_late": rng.integers(1, 4, size=n_ko), "max_conflict_fv_delay": rng.uniform(10.0, 30.0, size=n_ko)})
    df_tr = pd.DataFrame({"caught": tr_caught, "horizon_bucket": tr_a_sim["hb_str"], "sched_buffer_min": tr_buf, "min_transfer_min": tr_mtr})
    itin_ids = np.repeat([f"syn_itin_{i:03d}" for i in range(n_itins)], 2)
    sched_dur = np.repeat(rng.uniform(45.0, 120.0, size=n_itins), 2)
    act_dur = sched_dur + np.repeat(np.nan_to_num(sr_arr_sim["y_delay"][1::2], nan=0.0), 2)
    any_c = np.repeat(((sr_arr_sim["y_can"][::2] == 1) | (sr_arr_sim["y_can"][1::2] == 1)).astype(np.int8), 2)
    act_dur[any_c == 1] = np.nan
    df_sr = pd.DataFrame({"itinerary_id": itin_ids, "corridor_name": np.repeat(["Syn Corridor"] * n_itins, 2), "n_legs": np.full(n_sr, 2, dtype=np.int32), "leg_idx": np.tile([1, 2], n_itins), "transfer_sched_buf_min": np.tile([12.0, np.nan], n_itins), "itinerary_sched_dur_min": sched_dur, "itinerary_actual_dur_min": act_dur, "itinerary_missed_connection": np.repeat((rng.random(n_itins) < 0.25).astype(np.int8), 2), "itinerary_any_canceled": any_c})
    eval_ds = EvalDatasets(snapshots_test=df_test, knockon_test=df_ko, transfers_test=df_tr, sample_routes_test=df_sr)

    split_sims = {"val": val_sim, "test": test_sim, "knockon_slice_test": ko_sim, "transfers_test_A": tr_a_sim, "transfers_test_B": tr_b_sim, "sample_routes_test": sr_arr_sim, "sample_routes_test_dep": sr_dep_sim}
    for pref, sim in split_sims.items():
        outs, L7, L9 = _synth_preds(sim)
        for m_name, (dl, cl) in outs.items():
            mdir = models_dir / m_name / ("stack_logits" if m_name == "iter2" else "preds")
            mdir.mkdir(parents=True, exist_ok=True)
            np.save(mdir / f"{pref}_delay_logits.npy", dl)
            np.save(mdir / f"{pref}_cancel_logits.npy", cl)
        np.save(models_dir / "iter7" / "preds" / f"{pref}_factor_L.npy", L7)
        np.save(models_dir / "iter9" / "preds" / f"{pref}_factor_L.npy", L9)

    sm_feat_files = {"val": feat_dir / "features_val.parquet", "test": feat_dir / "features_test.parquet", "knockon_slice_test": feat_dir / "features_knockon_slice_test.parquet", "transfers_test": feat_dir / "features_transfers_test.parquet", "sample_routes_test": feat_dir / "features_sample_routes_test.parquet"}
    sm_snap_files = {"val": snap_dir / "snapshots_val.parquet"}
    results_path = bench_dir / "iter9_ens_results.json"

    res1 = run_iter9_ens_pipeline(
        models_dir=models_dir, out_dir=out_dir, results_path=results_path,
        feature_files=sm_feat_files, snapshot_files=sm_snap_files, eval_ds=eval_ds,
        baseline_json_path=baseline_json, iter8_ref_oof_crps=99.0,
        mc_draws=1000, min_bucket_rows=50, nll_weight=0.05, reg_l2=2e-3, seed=42, save_preds=True,
    )
    assert res1["ensemble_config"]["kept_iter9"] is True
    assert res1["float16_roundtrip_verification"]["n_files_checked"] == 21

    # Also verify blocked-CV (regime x has_obs x horizon) S2 meta-stacker path directly (~3s)
    specs_bcv, _ = discover_iter9_ens_components(models_dir)
    val_dl_bcv = [np.load(sp.delay_files["val"]) for sp in specs_bcv]
    snap_va_tbl = pq.read_table(sm_snap_files["val"], columns=["y_delay_min", "y_canceled", "service_date"])
    yd_va_b = np.nan_to_num(snap_va_tbl["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float64), nan=0.0)
    yc_va_b = snap_va_tbl["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
    dates_va_b = snap_va_tbl["service_date"].to_pandas().astype(str).to_numpy()
    nc_va_b = yc_va_b == 0
    rf_va_b = load_split_regime_features("val", feature_files=sm_feat_files)
    rf_va_b_nc = {k: v[nc_va_b] for k, v in rf_va_b.items()}
    res_bcv = select_blocked_cv_s2_meta_stacker(
        specs=specs_bcv,
        val_delay_logits=val_dl_bcv,
        val_reg_feats_nc=rf_va_b_nc,
        y_delay_nc=yd_va_b[nc_va_b],
        y_bin_nc=delay_to_bin(yd_va_b[nc_va_b]),
        dates_nc=dates_va_b[nc_va_b],
        nc_mask=nc_va_b,
        reg_l2=2e-3,
        nll_weight=0.05,
        min_bucket_rows=50,
    )
    assert res_bcv["selected_level"] in ("S0", "S1", "S2")
    assert res_bcv["cv_mode"] == "Blocked3BlockCV(<=Nov23)"

    # Zero-Leakage Check
    with (out_dir / "ensemble_config.json").open("r", encoding="utf-8") as f:
        cfg_before = json.load(f)
    np.save(models_dir / "iter9" / "preds" / "test_delay_logits.npy", np.full((n_test, NUM_BINS), -4.0, dtype=np.float16))
    out_dir2 = smoke_root / "models" / "iter9_ens_leakcheck"
    _ = run_iter9_ens_pipeline(
        models_dir=models_dir, out_dir=out_dir2, results_path=bench_dir / "iter9_ens_results_leakcheck.json",
        feature_files=sm_feat_files, snapshot_files=sm_snap_files, eval_ds=eval_ds,
        baseline_json_path=baseline_json, iter8_ref_oof_crps=99.0,
        mc_draws=1000, min_bucket_rows=50, nll_weight=0.05, reg_l2=2e-3, seed=42, save_preds=False,
    )
    with (out_dir2 / "ensemble_config.json").open("r", encoding="utf-8") as f:
        cfg_after = json.load(f)
    assert cfg_before == cfg_after, "LEAKAGE DETECTED: mutating Test arrays changed Val ensemble_config!"

    # Gate rejection check: set iter8_ref_oof_crps = 0.01 so gate must reject iter9
    out_dir3 = smoke_root / "models" / "iter9_ens_gatecheck"
    res3 = run_iter9_ens_pipeline(
        models_dir=models_dir, out_dir=out_dir3, results_path=bench_dir / "iter9_ens_results_gatecheck.json",
        feature_files=sm_feat_files, snapshot_files=sm_snap_files, eval_ds=eval_ds,
        baseline_json_path=baseline_json, iter8_ref_oof_crps=0.01,
        mc_draws=1000, min_bucket_rows=50, nll_weight=0.05, reg_l2=2e-3, seed=42, save_preds=False,
        blocked_cv=True,
    )
    assert res3["val_metrics"]["blend_selection"]["cv_mode"] == "Blocked3BlockCV(<=Nov23)"
    assert res3["ensemble_config"]["kept_iter9"] is False
    assert "iter9" not in res3["ensemble_config"]["active_components"]

    summary = {
        "smoke_root": str(smoke_root),
        "kept_iter9_when_improved": res1["ensemble_config"]["kept_iter9"],
        "rejected_iter9_when_not_improved": not res3["ensemble_config"]["kept_iter9"],
        "selected_factor_source": res1["ensemble_config"]["copula_factor_source"],
        "n_float16_files_verified": res1["float16_roundtrip_verification"]["n_files_checked"],
        "zero_leakage_verified": True,
        "peak_rss_gib": round(_peak_rss_gib(), 2),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print(f"[iter9_ens][smoke PASSED] {json.dumps(summary, indent=2)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--feat-dir", "--features-dir", dest="feat_dir", type=Path, default=None, help="Optional features directory (e.g. features_v3, features_v4, features_v5)")
    parser.add_argument("--snap-dir", "--snapshots-dir", dest="snap_dir", type=Path, default=None, help="Optional snapshots directory (e.g. snapshots_v2, snapshots_v5)")
    parser.add_argument("--gnn-cache-dir", type=Path, default=None, help="Optional GNN cache dir (accepted for CLI consistency)")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--results-path", type=Path, default=ITER9_ENS_RESULTS_PATH)
    parser.add_argument("--iter8-ref-oof-crps", type=float, default=None)
    parser.add_argument("--mc-draws", type=int, default=4000, help="Discrete Copula MC draws (default: 4000)")
    parser.add_argument("--min-bucket-rows", type=int, default=500, help="Min Val non-canceled rows per leaf bucket")
    parser.add_argument("--nll-weight", type=float, default=0.05, help="Weight on NLL in CRPS + w*NLL (default: 0.05)")
    parser.add_argument("--reg-l2", type=float, default=2e-3, help="Hierarchical L2 shrinkage toward parent (default: 2e-3)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="Torch device (default: auto)")
    parser.add_argument("--blocked-cv", action="store_true", help="Use 3-block temporal CV + (regime x has_obs x horizon) S2 meta-stacker")
    parser.add_argument("--no-save-preds", action="store_true", help="Skip saving float16 preds/*.npy")
    parser.add_argument("--smoke-test", action="store_true", help="Run synthetic end-to-end smoke test and exit")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test(Path("/tmp/iter9_ens_smoke"))
        return

    out_dir = args.out_dir if args.out_dir is not None else (Path(args.models_dir) / "iter9_ens")
    configure_v2_paths(feat_dir=args.feat_dir, cache_dir=args.gnn_cache_dir, models_dir=args.models_dir, snap_dir=args.snap_dir)
    eff_iter8_ref = args.iter8_ref_oof_crps if args.iter8_ref_oof_crps is not None else (None if args.snap_dir is not None else ITER8_REF_OOF_CRPS)
    _check_disk_budget()
    run_iter9_ens_pipeline(
        models_dir=args.models_dir,
        out_dir=out_dir,
        results_path=args.results_path,
        feature_files=FEATURE_V2_FILES,
        snapshot_files=SNAPSHOT_V2_FILES if args.snap_dir is not None else SNAPSHOT_FILES,
        eval_ds=None,
        baseline_json_path=PHASE2_BASELINES_PATH,
        iter8_ref_oof_crps=eff_iter8_ref,
        mc_draws=args.mc_draws,
        min_bucket_rows=args.min_bucket_rows,
        nll_weight=args.nll_weight,
        reg_l2=args.reg_l2,
        seed=args.seed,
        save_preds=not args.no_save_preds,
        device_arg=args.device,
        blocked_cv=args.blocked_cv,
    )


if __name__ == "__main__":
    main()
