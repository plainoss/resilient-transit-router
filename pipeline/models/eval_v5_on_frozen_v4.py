"""Benchmark B: Evaluate trained models_v5/ on frozen features_v4/ + snapshots_v2/ (2026-11-24..30).

Loads ``feature_manifest_v5.json`` vs ``feature_manifest_v4.json``, aligns frozen ``features_v4``
rows to exact ``v5`` feature order (remapping ``categorical_vocabs`` if vocabs changed, and
padding ``v5``-only columns with ``np.nan`` if in ``v5`` ``nullable_cols`` else ``0.0``), runs
``models_v5/`` inference for:
  - ``iter5`` (FV/RV specialists + 3-family cancel stacker)
  - ``iter6`` (19-threshold ordinal + alt heads + PAVA/Direct-CRPS calibration, reusing iter5 cancel)
  - ``hurdle_moln`` (ResMLP Hurdle-MoLN + Platt cancel calibration)
  - ``gbdt_moln_blend`` (reweighted ``iter9_ens`` over available non-GNN models + regime temp/PIT)
  - Optional GNN check (``iter7`` / ``iter9`` / ``seq_gnn``) when ``v4`` GNN cache chunks exist and
    input feature dimensions match ``v5``; otherwise records exact schema/cache reason cleanly.

Compares results against frozen ``data/processed/benchmarks_v4/iter9_ens_results.json`` (and
``iter9_ens_batchB_results.json`` / per-model ``benchmarks_v4/*_results.json`` if present) and
writes ``data/processed/benchmarks_v5/benchmark_b_vs_v4.json``.

Includes ``--smoke-test`` creating tiny synthetic ``v4`` (189 cols) and ``v5`` (200 cols)
manifests/parquets + dummy models under ``/tmp/eval_v5_b_smoke/`` and asserting exact JSON output
without touching any frozen files.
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

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import xgboost as xgb
from catboost import CatBoostClassifier

from pipeline.eval_harness import evaluate_predictions
from pipeline.models import train_iter6_ordinal_crps as iter6_mod
from pipeline.models.common import (
    ALL_CATEGORICAL_COLS,
    BIN_CENTERS,
    NUM_BINS,
    PROC_DIR,
    _extract_headline_metrics,
    load_aligned_eval_datasets,
    make_pmf_bundle,
    validate_bundle,
)
from pipeline.models.train_hurdle_moln import HurdleMoLNNet, predict_hurdle_moln
from pipeline.models.train_iter5_specialists import (
    _predict_cb_binary_logits,
    _predict_lgb_binary_logits,
    _predict_xgb_binary_logits,
    apply_cancel_stacker_and_calibrator,
    predict_routed_delay_logits,
)
from pipeline.models.train_iter8_superensemble import (
    _logits_to_probs_f64,
    apply_regime_temp_and_pit,
    apply_stratified_blend,
    strat_key_label,
    strat_num_buckets,
)

V4_SPLIT_SPECS: list[tuple[str, str, str]] = [
    ("test", "test", ""),
    ("knockon_slice_test", "knockon_slice_test", ""),
    ("transfers_test", "transfers_test_A", "_A"),
    ("transfers_test", "transfers_test_B", "_B"),
    ("sample_routes_test", "sample_routes_test", "_arr"),
    ("sample_routes_test", "sample_routes_test_dep", "_dep"),
]


def _resolve_manifest_path(feat_dir: Path, explicit: Path | None, candidates: tuple[str, ...]) -> Path:
    if explicit is not None:
        return explicit
    for cand in candidates:
        p = feat_dir / cand
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find any of {candidates} under {feat_dir}")


def _build_vocab_remap(
    manifest_v4: dict[str, Any],
    manifest_v5: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Build int64 lookup arrays mapping v4 categorical indices -> v5 indices when vocabs differ."""
    v4_vocabs = manifest_v4.get("categorical_vocabs") or {}
    v5_vocabs = manifest_v5.get("categorical_vocabs") or {}
    col_to_vkey = {
        "cat_idx": "cat_vocab",
        "owner_idx": "owner_vocab",
        "country_idx": "country_vocab",
    }
    remaps: dict[str, np.ndarray] = {}
    for col, vkey in col_to_vkey.items():
        l4 = v4_vocabs.get(vkey)
        l5 = v5_vocabs.get(vkey)
        if not l4 or not l5 or list(l4) == list(l5):
            continue
        v5_pos = {str(name): idx for idx, name in enumerate(l5)}
        unk_idx = v5_pos.get("__UNK__", 0)
        lut = np.array([v5_pos.get(str(name), unk_idx) for name in l4], dtype=np.int64)
        remaps[col] = lut
    return remaps


def align_v4_split_to_v5_matrix(
    v4_parquet_path: Path,
    manifest_v4: dict[str, Any],
    manifest_v5: dict[str, Any],
    *,
    suffix: str = "",
) -> tuple[np.ndarray, dict[str, int], dict[str, Any]]:
    """Read frozen features_v4 split and pad/reorder columns to exact manifest_v5 column order."""
    v5_cols = list(manifest_v5["all_cols"])
    v5_nullable = frozenset(manifest_v5.get("nullable_cols", ()))
    col_to_idx = {c: i for i, c in enumerate(v5_cols)}

    pf = pq.ParquetFile(v4_parquet_path)
    schema_cols = set(pf.schema_arrow.names)
    n_rows = int(pf.metadata.num_rows)

    v4_cols_present: list[tuple[int, str, str]] = []
    padded_nan: list[str] = []
    padded_zero: list[str] = []
    for j, c in enumerate(v5_cols):
        file_c = f"{c}{suffix}"
        if file_c in schema_cols:
            v4_cols_present.append((j, c, file_c))
        elif c in v5_nullable:
            padded_nan.append(c)
        else:
            padded_zero.append(c)

    X = np.zeros((n_rows, len(v5_cols)), dtype=np.float32)
    for c in padded_nan:
        X[:, col_to_idx[c]] = np.nan

    remaps = _build_vocab_remap(manifest_v4, manifest_v5)
    read_cols = [fc for _, _, fc in v4_cols_present]

    off = 0
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=read_cols)
        m = int(tbl.num_rows)
        for j, base_c, file_c in v4_cols_present:
            arr = tbl[file_c].to_numpy(zero_copy_only=False)
            if base_c in remaps:
                lut = remaps[base_c]
                idx = np.clip(np.nan_to_num(arr, nan=0.0).astype(np.int64), 0, len(lut) - 1)
                arr_f32 = lut[idx].astype(np.float32)
            else:
                arr_f32 = arr.astype(np.float32, copy=False)
                if np.any(np.isinf(arr_f32)):
                    arr_f32 = np.where(np.isinf(arr_f32), np.nan if base_c in v5_nullable else 0.0, arr_f32)
            X[off : off + m, j] = arr_f32
        off += m
        del tbl
    del pf
    pa.default_memory_pool().release_unused()

    info = {
        "n_rows": n_rows,
        "n_v4_matched_cols": len(v4_cols_present),
        "n_v5_padded_nan": len(padded_nan),
        "n_v5_padded_zero": len(padded_zero),
        "padded_nan_cols": padded_nan,
        "padded_zero_cols": padded_zero,
        "remapped_cat_cols": sorted(remaps.keys()),
    }
    return X, col_to_idx, info


def _extract_reg_feats(X_v5: np.ndarray, col_to_idx: dict[str, int]) -> dict[str, np.ndarray]:
    n = len(X_v5)
    h_arr = np.nan_to_num(X_v5[:, col_to_idx["h_arr_min"]], nan=60.0).astype(np.float32)
    is_reg = (np.nan_to_num(X_v5[:, col_to_idx["is_regional"]], nan=0.0) >= 0.5).astype(np.int8)
    has_obs = (
        (np.nan_to_num(X_v5[:, col_to_idx["has_obs_upstream"]], nan=0.0) >= 0.5).astype(np.int8)
        if "has_obs_upstream" in col_to_idx
        else np.zeros(n, dtype=np.int8)
    )
    is_ko = (
        (np.nan_to_num(X_v5[:, col_to_idx["knockon_upstream_ice_late"]], nan=0.0) >= 0.5).astype(np.int8)
        if "knockon_upstream_ice_late" in col_to_idx
        else np.zeros(n, dtype=np.int8)
    )
    return {
        "h_arr_min": h_arr,
        "is_regional": is_reg,
        "has_obs_upstream": has_obs,
        "is_knockon": is_ko,
    }


def _reconstruct_iter5_blend_cfg(val_block: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(val_block)
    if "weights" not in cfg:
        models = list(cfg["models"])
        w_dict = cfg["weights_dict"]
        cfg["weights"] = [float(w_dict[m]) for m in models]
    return cfg


def _load_iter5_artifacts(v5_models_dir: Path, manifest_v5: dict[str, Any]) -> dict[str, Any] | None:
    i5_dir = v5_models_dir / "iter5"
    meta_p = i5_dir / "model_meta.json"
    cal_p = i5_dir / "cancel_stacker_cal.pkl"
    if not meta_p.exists() or not cal_p.exists():
        return None
    with meta_p.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    with cal_p.open("rb") as f:
        cancel_obj = pickle.load(f)

    fv_lgb = lgb.Booster(model_file=str(i5_dir / "fv_delay_lgbm.txt"))
    fv_xgb = xgb.Booster()
    fv_xgb.load_model(str(i5_dir / "fv_delay_xgb.ubj"))
    fv_cb = CatBoostClassifier()
    fv_cb.load_model(str(i5_dir / "fv_delay_catboost.cbm"))

    rv_lgb = lgb.Booster(model_file=str(i5_dir / "rv_delay_lgbm.txt"))
    rv_xgb = xgb.Booster()
    rv_xgb.load_model(str(i5_dir / "rv_delay_xgb.ubj"))

    c_lgb = lgb.Booster(model_file=str(i5_dir / "cancel_lgbm.txt"))
    c_xgb = xgb.Booster()
    c_xgb.load_model(str(i5_dir / "cancel_xgb.ubj"))
    c_cb = CatBoostClassifier()
    c_cb.load_model(str(i5_dir / "cancel_catboost.cbm"))

    cols = list(meta["feature_cols"])
    rv_gated = frozenset(meta.get("ablation", {}).get("rv_gated_cols", manifest_v5.get("rv_gated_cols", ())))
    rv_col_mask = np.array([c not in rv_gated for c in cols], dtype=bool) if rv_gated else None

    return {
        "cols": cols,
        "cat_cols": list(meta["cat_cols"]),
        "reg_idx": cols.index("is_regional"),
        "rv_col_mask": rv_col_mask,
        "fv_models": {"lgb": fv_lgb, "xgb": fv_xgb, "cb": fv_cb},
        "rv_models": {"lgb": rv_lgb, "xgb": rv_xgb},
        "cancel_models": {"lgb": c_lgb, "xgb": c_xgb, "cb": c_cb},
        "fv_blend_cfg": _reconstruct_iter5_blend_cfg(meta["val_metrics"]["fv_val"]),
        "rv_blend_cfg": _reconstruct_iter5_blend_cfg(meta["val_metrics"]["rv_val"]),
        "cancel_obj": cancel_obj,
    }


def _predict_iter5_split(art: dict[str, Any], X_v5: np.ndarray, col_to_idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    sub_idx = [col_to_idx[c] for c in art["cols"]]
    X_sub = np.ascontiguousarray(X_v5[:, sub_idx])
    delay_lp = predict_routed_delay_logits(
        X_sub,
        art["reg_idx"],
        art["fv_models"],
        art["rv_models"],
        art["fv_blend_cfg"],
        art["rv_blend_cfg"],
        rv_col_mask=art["rv_col_mask"],
    )
    cm = art["cancel_models"]
    p_can = apply_cancel_stacker_and_calibrator(
        {
            "lgb": _predict_lgb_binary_logits(cm["lgb"], X_sub),
            "xgb": _predict_xgb_binary_logits(cm["xgb"], X_sub),
            "cb": _predict_cb_binary_logits(cm["cb"], X_sub, art["cols"], art["cat_cols"]),
        },
        art["cancel_obj"],
    )
    return delay_lp, p_can


def _load_iter6_artifacts(v5_models_dir: Path, manifest_v5: dict[str, Any]) -> dict[str, Any] | None:
    i6_dir = v5_models_dir / "iter6"
    meta_p = i6_dir / "model_meta.json"
    cal_p = i6_dir / "calibration_config.json"
    if not meta_p.exists() or not cal_p.exists():
        return None
    with meta_p.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    with cal_p.open("r", encoding="utf-8") as f:
        cal = json.load(f)
    cols = list(meta["feature_cols"])
    rv_gated = frozenset(manifest_v5.get("rv_gated_cols", ()))
    rv_col_mask = np.array([c not in rv_gated for c in cols], dtype=bool) if rv_gated else None
    iter6_mod.configure_paths(models_dir=v5_models_dir)
    return {
        "cols": cols,
        "reg_idx": cols.index("is_regional"),
        "alt_family": str(cal["alt_family"]),
        "fv_cal": cal["fv"],
        "rv_cal": cal["rv"],
        "rv_col_mask": rv_col_mask,
    }


def _predict_iter6_split(art: dict[str, Any], X_v5: np.ndarray, col_to_idx: dict[str, int]) -> np.ndarray:
    sub_idx = [col_to_idx[c] for c in art["cols"]]
    X_sub = np.ascontiguousarray(X_v5[:, sub_idx])
    return iter6_mod.predict_split_from_saved_models(
        X_sub,
        art["reg_idx"],
        art["alt_family"],
        art["fv_cal"],
        art["rv_cal"],
        rv_col_mask=art["rv_col_mask"],
    )


def _load_hurdle_moln_artifacts(v5_models_dir: Path, device: torch.device) -> dict[str, Any] | None:
    hm_dir = v5_models_dir / "hurdle_moln"
    ckpt_p = hm_dir / "hurdle_moln_best.pt"
    platt_p = hm_dir / "cancel_platt.pkl"
    if not ckpt_p.exists() or not platt_p.exists():
        return None
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    with platt_p.open("rb") as f:
        platt_cal = pickle.load(f)
    scaler = ckpt["scaler"]
    m_args = ckpt.get("args", {})
    model = HurdleMoLNNet(
        n_num=len(scaler["num_cols"]),
        n_mask=len(scaler["nullable_cols"]),
        cat_vocabs=[scaler["cat_vocab"][c] for c in scaler["cat_cols"]],
        d_model=int(m_args.get("d_model", 256)),
        n_blocks=int(m_args.get("n_blocks", 4)),
        n_components=int(m_args.get("n_components", 5)),
    ).to(device)
    model.load_state_dict({k: v.to(device) for k, v in ckpt["state_dict"].items()})
    model.eval()
    return {"model": model, "scaler": scaler, "platt_cal": platt_cal, "device": device}


def _predict_hurdle_moln_split(art: dict[str, Any], X_v5: np.ndarray, col_to_idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    scaler = art["scaler"]
    num_cols = list(scaler["num_cols"])
    mask_cols = list(scaler["nullable_cols"])
    cat_cols = list(scaler["cat_cols"])
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    std = np.asarray(scaler["std"], dtype=np.float32)
    n = len(X_v5)

    x_num = np.empty((n, len(num_cols)), dtype=np.float32)
    x_mask = np.empty((n, len(mask_cols)), dtype=np.float32)
    x_cat = np.empty((n, len(cat_cols)), dtype=np.int64)
    mask_idx = {c: i for i, c in enumerate(mask_cols)}

    for j, c in enumerate(num_cols):
        arr = X_v5[:, col_to_idx[c]]
        isnan = ~np.isfinite(arr)
        if c in mask_idx:
            x_mask[:, mask_idx[c]] = isnan.astype(np.float32)
        arr_clean = np.where(isnan, mean[j], arr)
        x_num[:, j] = np.clip((arr_clean - mean[j]) / std[j], -10.0, 10.0)

    for j, c in enumerate(cat_cols):
        arr = np.nan_to_num(X_v5[:, col_to_idx[c]], nan=0.0).astype(np.int64)
        vocab = int(scaler["cat_vocab"][c])
        x_cat[:, j] = np.clip(arr, 0, vocab - 1)

    pr = predict_hurdle_moln(art["model"], x_num, x_mask, x_cat, art["device"])
    z_raw = np.clip(pr["cancel_logit"], -15.0, 15.0)[:, None].astype(np.float64)
    p_can = np.clip(art["platt_cal"].predict_proba(z_raw)[:, 1], 1e-6, 1.0 - 1e-6)
    return pr["delay_logits"], p_can


def _check_gnn_compat(
    v5_models_dir: Path,
    v4_gnn_cache_dir: Path | None,
    manifest_v4: dict[str, Any],
    manifest_v5: dict[str, Any],
) -> dict[str, Any]:
    """Verify whether GNN checkpoints can run on v4 cache; never raises on schema mismatch."""
    has_i7 = (v5_models_dir / "iter7" / "iter7_best_ema.pt").exists() or (v5_models_dir / "iter7" / "iter7_gnn_v2_best.pt").exists()
    has_i9 = (v5_models_dir / "iter9" / "iter9_best_ema.pt").exists() or (v5_models_dir / "iter9" / "iter9_scaled_gnn_best.pt").exists()
    has_seq = (v5_models_dir / "seq_gnn" / "seq_gnn_best.pt").exists()
    v4_cols = set(manifest_v4["all_cols"])
    v5_cols = set(manifest_v5["all_cols"])
    added = sorted(v5_cols - v4_cols)
    removed = sorted(v4_cols - v5_cols)

    if not (has_i7 or has_i9 or has_seq):
        return {"evaluated": False, "reason": "no_v5_gnn_checkpoints_found", "added_v5_cols": len(added)}
    if v4_gnn_cache_dir is None or not (v4_gnn_cache_dir / "cache_manifest.json").exists():
        return {"evaluated": False, "reason": "v4_gnn_cache_manifest_missing", "added_v5_cols": len(added)}
    if added or removed:
        return {
            "evaluated": False,
            "reason": f"schema_differs_v5_has_{len(added)}_extra_cols_vs_v4",
            "added_v5_cols": added[:25],
            "n_added_v5_cols": len(added),
            "n_removed_cols": len(removed),
        }
    return {"evaluated": False, "reason": "v4_gnn_chunks_not_loaded_using_gbdt_moln_blend", "n_added_v5_cols": len(added)}


def _renorm_ensemble_weights(
    ens_cfg: dict[str, Any] | None,
    avail_names: list[str],
) -> tuple[str, str, dict[int, np.ndarray], dict[int, float], dict[int, bool], dict[int, list[float]]]:
    if ens_cfg is None:
        n_b = strat_num_buckets("S0")
        w_unif = np.full(len(avail_names), 1.0 / len(avail_names), dtype=np.float64)
        return "S0", "linear_pmf", {k: w_unif.copy() for k in range(n_b)}, {0: 1.0, 1: 1.0}, {0: False, 1: False}, {0: [], 1: []}

    strat_level = str(ens_cfg.get("stratification_level", "S0"))
    blend_mode = str(ens_cfg.get("blend_mode", "linear_pmf"))
    n_b = strat_num_buckets(strat_level)
    raw_wb = ens_cfg.get("weights_by_bucket", {})
    weights_by_key: dict[int, np.ndarray] = {}
    for k in range(n_b):
        lbl = strat_key_label(strat_level, k)
        bdict = raw_wb.get(lbl, {})
        w = np.array([max(0.0, float(bdict.get(nm, 0.0))) for nm in avail_names], dtype=np.float64)
        s = float(np.sum(w))
        if s <= 1e-9:
            w = np.full(len(avail_names), 1.0 / len(avail_names), dtype=np.float64)
        else:
            w = w / s
        weights_by_key[k] = w

    tr_map = ens_cfg.get("temperature_by_regime", {"FV": 1.0, "RV": 1.0})
    temps = {0: float(tr_map.get("FV", 1.0)), 1: float(tr_map.get("RV", 1.0))}
    pit_cfg = ens_cfg.get("pit_calibration", {})
    ap = pit_cfg.get("apply_by_regime", {"FV": False, "RV": False})
    kn = pit_cfg.get("knots_by_regime", {"FV": [], "RV": []})
    apply_pit = {0: bool(ap.get("FV", False)), 1: bool(ap.get("RV", False))}
    knots = {0: list(kn.get("FV", [])), 1: list(kn.get("RV", []))}
    return strat_level, blend_mode, weights_by_key, temps, apply_pit, knots


def _build_bundle_from_logits(delay_logits: np.ndarray, p_cancel: np.ndarray) -> Any:
    pmf = _logits_to_probs_f64(delay_logits)
    return make_pmf_bundle(pmf, p_cancel, centers=BIN_CENTERS)


def _evaluate_named_model(
    name: str,
    split_preds: dict[str, tuple[np.ndarray, np.ndarray]],
    eval_ds: Any,
    *,
    is_pmf: bool = False,
) -> dict[str, Any]:
    bundles: dict[str, Any] = {}
    expected_n = {
        "test": len(eval_ds.snapshots_test),
        "knockon_slice_test": len(eval_ds.knockon_test),
        "transfers_test_A": len(eval_ds.transfers_test),
        "transfers_test_B": len(eval_ds.transfers_test),
        "sample_routes_test": len(eval_ds.sample_routes_test),
        "sample_routes_test_dep": len(eval_ds.sample_routes_test),
    }
    for sp_k, (d_arr, p_can) in split_preds.items():
        b = make_pmf_bundle(d_arr, p_can, centers=BIN_CENTERS) if is_pmf else _build_bundle_from_logits(d_arr, p_can)
        validate_bundle(b, expected_n[sp_k], name=f"{name}.{sp_k}")
        bundles[sp_k] = b

    res, sr_out = evaluate_predictions(
        eval_ds,
        test_bundle=bundles["test"],
        knockon_bundle=bundles["knockon_slice_test"],
        transfer_bundles=(bundles["transfers_test_A"], bundles["transfers_test_B"]),
        sample_route_bundles=(bundles["sample_routes_test"], bundles["sample_routes_test_dep"]),
        name=name,
    )
    hl = _extract_headline_metrics(res)
    sg = res.get("snapshots_test", {}).get("by_service_group", {})
    if "long_distance" in sg:
        hl["fv_crps_min"] = float(sg["long_distance"]["crps_min"])
    if "regional" in sg:
        hl["rv_crps_min"] = float(sg["regional"]["crps_min"])
    return {
        "headline": hl,
        "results": res,
        "n_itineraries_eval": int(len(sr_out["per_itinerary"])) if sr_out is not None else 0,
    }


def _extract_v4_ref_headline(ref_path: Path) -> dict[str, Any] | None:
    if not ref_path.exists():
        return None
    with ref_path.open("r", encoding="utf-8") as f:
        p = json.load(f)
    hl = dict(p.get("headline", {}))
    sg = p.get("results", {}).get("snapshots_test", {}).get("by_service_group", {})
    if "long_distance" in sg and "fv_crps_min" not in hl:
        hl["fv_crps_min"] = float(sg["long_distance"]["crps_min"])
    if "regional" in sg and "rv_crps_min" not in hl:
        hl["rv_crps_min"] = float(sg["regional"]["crps_min"])
    return {"path": str(ref_path), "headline": hl}


def run_benchmark_b(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    v5_models_dir = Path(args.v5_models_dir)
    v4_feat_dir = Path(args.v4_feat_dir)
    v4_snap_dir = Path(args.v4_snap_dir)
    out_path = Path(args.out_path)

    v5_manifest_p = _resolve_manifest_path(
        Path(args.v5_manifest_path).parent if args.v5_manifest_path else PROC_DIR / "features_v5",
        args.v5_manifest_path,
        ("feature_manifest_v5.json",),
    )
    v4_manifest_p = _resolve_manifest_path(
        v4_feat_dir,
        args.v4_manifest_path,
        ("feature_manifest_v4.json", "feature_manifest_v3.json", "feature_manifest_v2.json"),
    )
    with v5_manifest_p.open("r", encoding="utf-8") as f:
        manifest_v5 = json.load(f)
    with v4_manifest_p.open("r", encoding="utf-8") as f:
        manifest_v4 = json.load(f)

    device = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    if device.type == "cpu":
        # Avoid macOS libomp multi-thread contention after LightGBM/XGBoost/CatBoost in the same process.
        torch.set_num_threads(1)

    i5_art = _load_iter5_artifacts(v5_models_dir, manifest_v5)
    i6_art = _load_iter6_artifacts(v5_models_dir, manifest_v5)
    hm_art = _load_hurdle_moln_artifacts(v5_models_dir, device)

    available_models = [nm for nm, art in (("iter5", i5_art), ("iter6", i6_art), ("hurdle_moln", hm_art)) if art is not None]
    if not available_models:
        raise RuntimeError(f"No evaluable v5 models (iter5/iter6/hurdle_moln) found under {v5_models_dir}")

    ens_cfg_p = v5_models_dir / "iter9_ens" / "ensemble_config.json"
    ens_cfg = json.loads(ens_cfg_p.read_text(encoding="utf-8")) if ens_cfg_p.exists() else None
    strat_level, blend_mode, weights_by_key, temps, apply_pit, knots = _renorm_ensemble_weights(ens_cfg, available_models)

    gnn_status = _check_gnn_compat(v5_models_dir, args.v4_gnn_cache_dir, manifest_v4, manifest_v5)

    v4_feat_files = {
        "test": v4_feat_dir / "features_test.parquet",
        "knockon_slice_test": v4_feat_dir / "features_knockon_slice_test.parquet",
        "transfers_test": v4_feat_dir / "features_transfers_test.parquet",
        "sample_routes_test": v4_feat_dir / "features_sample_routes_test.parquet",
    }

    split_outputs: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {nm: {} for nm in available_models}
    blend_outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    alignment_summary: dict[str, Any] = {}

    for feat_key, pred_pref, sfx in V4_SPLIT_SPECS:
        X_v5, col_to_idx, al_info = align_v4_split_to_v5_matrix(
            v4_feat_files[feat_key], manifest_v4, manifest_v5, suffix=sfx
        )
        alignment_summary[pred_pref] = al_info
        reg_feats = _extract_reg_feats(X_v5, col_to_idx)

        i5_can: np.ndarray | None = None
        if i5_art is not None:
            i5_dl, i5_can = _predict_iter5_split(i5_art, X_v5, col_to_idx)
            split_outputs["iter5"][pred_pref] = (i5_dl, i5_can)

        if i6_art is not None:
            i6_dl = _predict_iter6_split(i6_art, X_v5, col_to_idx)
            can_for_i6 = i5_can if i5_can is not None else np.full(len(X_v5), 0.02, dtype=np.float64)
            split_outputs["iter6"][pred_pref] = (i6_dl, can_for_i6)

        if hm_art is not None:
            hm_dl, hm_can = _predict_hurdle_moln_split(hm_art, X_v5, col_to_idx)
            split_outputs["hurdle_moln"][pred_pref] = (hm_dl, hm_can)

        # Weighted blend across available GBDT + MoLN models
        d_list = [split_outputs[nm][pred_pref][0] for nm in available_models]
        blend_pmf = apply_stratified_blend(d_list, reg_feats, strat_level, blend_mode, weights_by_key)
        blend_pmf = apply_regime_temp_and_pit(blend_pmf, reg_feats["is_regional"], temps, apply_pit, knots)

        # Cancel blend (weighted over iter5 + hurdle_moln if present)
        c_terms: list[np.ndarray] = []
        c_weights: list[float] = []
        for nm in available_models:
            if nm == "iter6":
                continue
            c_terms.append(split_outputs[nm][pred_pref][1])
            c_weights.append(0.35 if nm == "hurdle_moln" else 0.65)
        if not c_terms:
            c_terms = [split_outputs[available_models[0]][pred_pref][1]]
            c_weights = [1.0]
        w_sum = sum(c_weights)
        p_can_blend = sum((cw / w_sum) * ct for cw, ct in zip(c_weights, c_terms))
        blend_outputs[pred_pref] = (blend_pmf, np.clip(p_can_blend, 1e-6, 1.0 - 1e-6))

        del X_v5
        gc.collect()

    eval_ds = load_aligned_eval_datasets(snap_dir=v4_snap_dir, feat_dir=v4_feat_dir)

    evaluated_models: dict[str, Any] = {}
    for nm in available_models:
        evaluated_models[nm] = _evaluate_named_model(f"{nm}_v5_on_v4", split_outputs[nm], eval_ds, is_pmf=False)
    evaluated_models["gbdt_moln_blend"] = _evaluate_named_model(
        "gbdt_moln_blend_v5_on_v4", blend_outputs, eval_ds, is_pmf=True
    )

    v4_refs: dict[str, Any] = {}
    primary_ref = _extract_v4_ref_headline(Path(args.v4_results_json))
    if primary_ref is not None:
        v4_refs["iter9_ens_v4"] = primary_ref
    batch_b_ref = _extract_v4_ref_headline(Path(args.v4_results_json).parent / "iter9_ens_batchB_results.json")
    if batch_b_ref is not None:
        v4_refs["iter9_ens_batchB_v4"] = batch_b_ref
    for sub_nm, fn in (("iter5_v4", "iter5_results.json"), ("iter6_v4", "iter6_results.json"), ("hurdle_moln_v4", "hurdle_moln_results.json")):
        r = _extract_v4_ref_headline(Path(args.v4_results_json).parent / fn)
        if r is not None:
            v4_refs[sub_nm] = r

    headline_v5 = evaluated_models["gbdt_moln_blend"]["headline"]
    deltas_vs_v4: dict[str, dict[str, float]] = {}
    for rname, rinfo in v4_refs.items():
        rh = rinfo["headline"]
        deltas_vs_v4[rname] = {
            k: round(float(headline_v5[k]) - float(rh[k]), 5)
            for k in headline_v5
            if k in rh and isinstance(rh[k], (int, float))
        }

    payload = {
        "benchmark": "benchmark_b_v5_on_frozen_v4",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "v5_models_dir": str(v5_models_dir),
        "v5_manifest_path": str(v5_manifest_p),
        "v4_feat_dir": str(v4_feat_dir),
        "v4_snap_dir": str(v4_snap_dir),
        "v4_manifest_path": str(v4_manifest_p),
        "v5_schema_version": str(manifest_v5.get("schema_version", "unknown")),
        "v4_schema_version": str(manifest_v4.get("schema_version", "unknown")),
        "evaluated_components": available_models,
        "gnn_status": gnn_status,
        "feature_alignment_summary": alignment_summary.get("test", {}),
        "blend_config": {
            "stratification_level": strat_level,
            "blend_mode": blend_mode,
            "temps_by_regime": temps,
            "weights_by_key": {strat_key_label(strat_level, k): [round(float(x), 6) for x in w] for k, w in weights_by_key.items()},
        },
        "models_v5_on_v4": evaluated_models,
        "headline": headline_v5,
        "frozen_v4_references": v4_refs,
        "deltas_vs_frozen_v4": deltas_vs_v4,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(
        f"[eval_v5_on_frozen_v4] Saved {out_path} in {payload['elapsed_seconds']}s | "
        f"blend_CRPS={headline_v5['crps_min']:.4f} (components={available_models}, gnn={gnn_status['reason']})",
        flush=True,
    )
    return payload


def run_smoke_test(smoke_root: Path = Path("/tmp/eval_v5_b_smoke")) -> dict[str, Any]:
    """Synthetic end-to-end test: v4 (189 cols) padded to v5 (200 cols) + dummy models_v5/."""
    from sklearn.linear_model import LogisticRegression

    t0 = time.time()
    shutil.rmtree(smoke_root, ignore_errors=True)
    v4_feat = smoke_root / "features_v4"
    v4_snap = smoke_root / "snapshots_v2"
    v5_feat = smoke_root / "features_v5"
    v5_models = smoke_root / "models_v5"
    v4_bench = smoke_root / "benchmarks_v4"
    out_json = smoke_root / "benchmarks_v5" / "benchmark_b_vs_v4.json"
    for d in (v4_feat, v4_snap, v5_feat, v5_models, v4_bench, out_json.parent):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Build 189 v4 cols and 200 v5 cols (including 11 new cols: 7 nullable continuous + 4 int flags)
    base_core = ["is_regional", "h_arr_min", "d_ris", "has_obs_upstream", "knockon_upstream_ice_late", "wx_temp_c"] + list(ALL_CATEGORICAL_COLS)
    v4_extra = [f"f_v4_{i:03d}" for i in range(189 - len(base_core))]
    v4_cols = base_core + v4_extra
    assert len(v4_cols) == 189
    v5_new_null = [f"f_v5_null_{i:02d}" for i in range(7)]
    v5_new_flag = [f"f_v5_flag_{i:02d}" for i in range(4)]
    v5_cols = v4_cols + v5_new_null + v5_new_flag
    assert len(v5_cols) == 200

    v4_owner_vocab = ["__UNK__", "DB_FV", "DB_RV"]
    v5_owner_vocab = ["__UNK__", "SBB", "DB_RV", "DB_FV"]  # intentionally reordered!

    man_v4 = {
        "schema_version": "4.0",
        "all_cols": v4_cols,
        "nullable_cols": ["wx_temp_c", "f_v4_000"],
        "rv_gated_cols": ["wx_temp_c"],
        "categorical_vocabs": {"cat_vocab": ["ICE", "RE"], "owner_vocab": v4_owner_vocab, "country_vocab": ["DE"]},
    }
    man_v5 = {
        "schema_version": "5.0",
        "all_cols": v5_cols,
        "nullable_cols": ["wx_temp_c", "f_v4_000"] + v5_new_null,
        "rv_gated_cols": ["wx_temp_c"],
        "categorical_vocabs": {"cat_vocab": ["ICE", "RE"], "owner_vocab": v5_owner_vocab, "country_vocab": ["DE"]},
    }
    (v4_feat / "feature_manifest_v4.json").write_text(json.dumps(man_v4), encoding="utf-8")
    (v5_feat / "feature_manifest_v5.json").write_text(json.dumps(man_v5), encoding="utf-8")

    rng = np.random.default_rng(7)

    def _make_v4_feat_dict(n: int, sfx: str = "") -> dict[str, np.ndarray]:
        d: dict[str, np.ndarray] = {}
        for c in v4_cols:
            if c == "is_regional":
                arr = rng.integers(0, 2, size=n, dtype=np.int32).astype(np.float32)
            elif c == "h_arr_min":
                arr = rng.uniform(5.0, 180.0, size=n).astype(np.float32)
            elif c == "d_ris":
                arr = np.zeros(n, dtype=np.float32)
            elif c == "has_obs_upstream":
                arr = rng.integers(0, 2, size=n, dtype=np.int32).astype(np.float32)
            elif c == "knockon_upstream_ice_late":
                arr = np.zeros(n, dtype=np.float32)
            elif c == "owner_idx":
                arr = rng.integers(0, len(v4_owner_vocab), size=n, dtype=np.int32).astype(np.float32)
            elif c in ALL_CATEGORICAL_COLS:
                arr = rng.integers(0, 2, size=n, dtype=np.int32).astype(np.float32)
            else:
                arr = rng.normal(0.0, 1.0, size=n).astype(np.float32)
            d[f"{c}{sfx}"] = arr
        return d

    def _write_snap_and_feat(split: str, n: int) -> None:
        ts_now = pa.array([1_764_000_000_000_000] * n, type=pa.timestamp("us"))
        ts_loc = pa.array([1_764_003_600_000_000] * n, type=pa.timestamp("us"))
        if split == "transfers_test":
            fd_a = _make_v4_feat_dict(n, "_A")
            fd_b = _make_v4_feat_dict(n, "_B")
            ids_a = np.array([f"ID_A_{i}" for i in range(n)])
            ids_b = np.array([f"ID_B_{i}" for i in range(n)])
            h_min = np.nan_to_num(fd_a["h_arr_min_A"], nan=30.0).astype(np.float32)
            pq.write_table(
                pa.table({"id_A": ids_a, "id_B": ids_b, "t_now_utc": ts_now, **{k: v for k, v in (fd_a | fd_b).items()}}),
                v4_feat / f"features_{split}.parquet",
            )
            pq.write_table(
                pa.table(
                    {
                        "id_A": ids_a,
                        "id_B": ids_b,
                        "ride_instance_id_A": np.array([f"RID_A_{i}" for i in range(n)]),
                        "ride_instance_id_B": np.array([f"RID_B_{i}" for i in range(n)]),
                        "service_date": np.array(["2026-11-25"] * n),
                        "hub_station_key": np.array(["FFM"] * n),
                        "hub_lat": np.full(n, 50.1, dtype=np.float64),
                        "hub_lon": np.full(n, 8.66, dtype=np.float64),
                        "train_type_A": np.where(fd_a["is_regional_A"] >= 0.5, "RE", "ICE"),
                        "train_cat_A": np.where(fd_a["is_regional_A"] >= 0.5, "RE", "ICE"),
                        "line_A": np.array(["ICE4"] * n),
                        "train_number_A": np.array(["100"] * n),
                        "seq_A": np.full(n, 3, dtype=np.int32),
                        "train_type_B": np.where(fd_b["is_regional_B"] >= 0.5, "RE", "ICE"),
                        "train_cat_B": np.where(fd_b["is_regional_B"] >= 0.5, "RE", "ICE"),
                        "line_B": np.array(["RE50"] * n),
                        "train_number_B": np.array(["200"] * n),
                        "seq_B": np.full(n, 1, dtype=np.int32),
                        "horizon_min": h_min,
                        "horizon_bucket": np.array(["mid"] * n),
                        "t_now_utc": ts_now,
                        "t_sched_arr_A_utc": pa.array([1_764_001_800_000_000] * n, type=pa.timestamp("us")),
                        "t_sched_dep_B_utc": pa.array([1_764_002_520_000_000] * n, type=pa.timestamp("us")),
                        "sched_buffer_min": np.full(n, 12.0, dtype=np.float32),
                        "min_transfer_min": np.full(n, 6.0, dtype=np.float32),
                        "tod_bucket": np.zeros(n, dtype=np.int8),
                        "is_weekend": np.zeros(n, dtype=np.int8),
                        "has_ris_snapshot_A": np.ones(n, dtype=np.int8),
                        "d_ris_A": np.zeros(n, dtype=np.float32),
                        "is_canceled_ris_A": np.zeros(n, dtype=np.int8),
                        "has_obs_upstream_A": np.zeros(n, dtype=np.int8),
                        "d_obs_upstream_A": np.zeros(n, dtype=np.float32),
                        "has_ris_snapshot_B": np.ones(n, dtype=np.int8),
                        "d_ris_B": np.zeros(n, dtype=np.float32),
                        "is_canceled_ris_B": np.zeros(n, dtype=np.int8),
                        "has_obs_upstream_B": np.zeros(n, dtype=np.int8),
                        "d_obs_upstream_B": np.zeros(n, dtype=np.float32),
                        "ris_pred_caught": np.ones(n, dtype=np.int8),
                        "y_arr_delay_A": rng.uniform(0.0, 10.0, size=n).astype(np.float32),
                        "y_canceled_A": np.zeros(n, dtype=np.int8),
                        "y_dep_delay_B": rng.uniform(0.0, 10.0, size=n).astype(np.float32),
                        "y_canceled_B": np.zeros(n, dtype=np.int8),
                        "actual_transfer_margin_min": np.full(n, 5.0, dtype=np.float32),
                        "caught": rng.integers(0, 2, size=n, dtype=np.int8),
                    }
                ),
                v4_snap / f"{split}.parquet",
            )
        elif split == "sample_routes_test":
            n_itin = max(1, n // 2)
            itin_ids = np.repeat(np.array([f"ITIN_{i}" for i in range(n_itin)]), 2)[:n]
            leg_idx = np.tile(np.array([0, 1], dtype=np.int32), n_itin)[:n]
            fd_a = _make_v4_feat_dict(n, "_arr")
            fd_d = _make_v4_feat_dict(n, "_dep")
            pq.write_table(
                pa.table({"itinerary_id": itin_ids, "leg_idx": leg_idx, **(fd_a | fd_d)}),
                v4_feat / f"features_{split}.parquet",
            )
            pq.write_table(
                pa.table(
                    {
                        "itinerary_id": itin_ids,
                        "corridor_name": np.array(["TestCorridor"] * n),
                        "origin_station_key": np.array(["FFM"] * n),
                        "dest_station_key": np.array(["MUC"] * n),
                        "service_date": np.array(["2026-11-25"] * n),
                        "query_t_now_utc": ts_now,
                        "query_t_now_local": ts_loc,
                        "query_lead_min": np.full(n, 60.0, dtype=np.float32),
                        "n_legs": np.full(n, 2, dtype=np.int32),
                        "leg_idx": leg_idx,
                        "dep_id": np.array([f"DEP_{i}" for i in range(n)]),
                        "arr_id": np.array([f"ARR_{i}" for i in range(n)]),
                        "ride_instance_id": np.array([f"RID_SR_{i}" for i in range(n)]),
                        "dep_seq": np.full(n, 1, dtype=np.int32),
                        "arr_seq": np.full(n, 3, dtype=np.int32),
                        "from_station_key": np.array(["FFM"] * n),
                        "to_station_key": np.array(["MUC"] * n),
                        "train_type": np.where(fd_a["is_regional_arr"] >= 0.5, "RE", "ICE"),
                        "train_cat": np.where(fd_a["is_regional_arr"] >= 0.5, "RE", "ICE"),
                        "line_number": np.array(["ICE4"] * n),
                        "train_number": np.array(["100"] * n),
                        "t_sched_dep_utc": pa.array([1_764_001_800_000_000] * n, type=pa.timestamp("us")),
                        "t_sched_arr_utc": pa.array([1_764_003_600_000_000] * n, type=pa.timestamp("us")),
                        "t_actual_dep_utc": pa.array([1_764_001_920_000_000] * n, type=pa.timestamp("us")),
                        "t_actual_arr_utc": pa.array([1_764_003_780_000_000] * n, type=pa.timestamp("us")),
                        "y_dep_canceled": np.zeros(n, dtype=np.int8),
                        "y_arr_canceled": np.zeros(n, dtype=np.int8),
                        "transfer_sched_buf_min": np.where(leg_idx == 0, 12.0, np.nan).astype(np.float32),
                        "transfer_caught": np.where(leg_idx == 0, 1.0, np.nan).astype(np.float32),
                        "dep_ris_ts_utc": ts_now,
                        "arr_ris_ts_utc": ts_now,
                        "ris_snapshot_ts_utc": ts_now,
                        "d_ris_dep": np.zeros(n, dtype=np.float32),
                        "d_ris_arr": np.zeros(n, dtype=np.float32),
                        "is_dep_canceled_ris": np.zeros(n, dtype=np.int8),
                        "is_arr_canceled_ris": np.zeros(n, dtype=np.int8),
                        "t_actual_used_max_utc": pa.array([None] * n, type=pa.timestamp("us")),
                        "d_obs_upstream": np.full(n, np.nan, dtype=np.float32),
                        "v_delay": np.full(n, np.nan, dtype=np.float32),
                        "y_arr_delay_min": rng.uniform(0.0, 10.0, size=n).astype(np.float32),
                        "itinerary_sched_dur_min": np.full(n, 72.0, dtype=np.float32),
                        "itinerary_actual_dur_min": np.full(n, 75.0, dtype=np.float32),
                        "itinerary_missed_connection": np.zeros(n, dtype=np.int8),
                        "itinerary_any_canceled": np.zeros(n, dtype=np.int8),
                    }
                ),
                v4_snap / f"{split}.parquet",
            )
        else:
            fd = _make_v4_feat_dict(n, "")
            ids = np.array([f"ID_{split}_{i}" for i in range(n)])
            yc = np.zeros(n, dtype=np.int8)
            yc[: max(1, n // 20)] = 1
            yd = np.where(yc == 1, np.nan, rng.exponential(4.0, size=n)).astype(np.float32)
            pq.write_table(
                pa.table({"id": ids, "t_now_utc": ts_now, "h_arr_min": fd["h_arr_min"], **fd}),
                v4_feat / f"features_{split}.parquet",
            )
            pq.write_table(
                pa.table(
                    {
                        "id": ids,
                        "ride_instance_id": np.array([f"RID_{i}" for i in range(n)]),
                        "service_date": np.array(["2026-11-25"] * n),
                        "t_now_utc": ts_now,
                        "t_sched_arr_utc": pa.array([1_764_003_600_000_000] * n, type=pa.timestamp("us")),
                        "t_sched_dep_utc": pa.array([1_764_003_720_000_000] * n, type=pa.timestamp("us")),
                        "t_sched_arr_local": ts_loc,
                        "t_sched_dep_local": ts_loc,
                        "h_arr_min": fd["h_arr_min"],
                        "horizon_bucket": np.array(["mid"] * n),
                        "y_delay_min": yd,
                        "y_canceled": yc,
                        "y_ris_residual": np.where(yc == 1, np.nan, yd).astype(np.float32),
                        "station_key": np.array(["FFM"] * n),
                        "train_cat": np.where(fd["is_regional"] >= 0.5, "RE", "ICE"),
                        "line_number": np.array(["ICE4"] * n),
                        "train_number": np.array(["100"] * n),
                        "train_owner": np.array(["DB_FV"] * n),
                        "stop_seq": np.full(n, 3, dtype=np.int32),
                        "tod_bucket": np.zeros(n, dtype=np.int8),
                        "is_weekend": np.zeros(n, dtype=np.int8),
                        "has_ris_snapshot": np.ones(n, dtype=np.int8),
                        "d_ris": np.zeros(n, dtype=np.float32),
                        "is_canceled_ris": np.zeros(n, dtype=np.int8),
                        "has_obs_upstream": np.zeros(n, dtype=np.int8),
                        "d_obs_upstream": np.zeros(n, dtype=np.float32),
                        "n_conflict_fv_late": np.zeros(n, dtype=np.int32),
                        "max_conflict_fv_delay": np.zeros(n, dtype=np.float32),
                        "lat": np.full(n, 50.1, dtype=np.float64),
                        "lon": np.full(n, 8.66, dtype=np.float64),
                    }
                ),
                v4_snap / (f"snapshots_{split}.parquet" if split == "test" else f"{split}.parquet"),
            )

    _write_snap_and_feat("test", 120)
    _write_snap_and_feat("knockon_slice_test", 80)
    _write_snap_and_feat("transfers_test", 40)
    _write_snap_and_feat("sample_routes_test", 20)

    # Verify padding + owner remapping directly first!
    X_chk, c_map, al_chk = align_v4_split_to_v5_matrix(v4_feat / "features_test.parquet", man_v4, man_v5)
    assert X_chk.shape == (120, 200)
    assert al_chk["n_v5_padded_nan"] == 7 and al_chk["n_v5_padded_zero"] == 4
    assert all(np.all(np.isnan(X_chk[:, c_map[c]])) for c in v5_new_null)
    assert all(np.all(X_chk[:, c_map[c]] == 0.0) for c in v5_new_flag)
    assert al_chk["remapped_cat_cols"] == ["owner_idx"]
    # v4 index 1 ('DB_FV') must map to v5 index 3!
    raw_v4_own = pq.read_table(v4_feat / "features_test.parquet", columns=["owner_idx"])["owner_idx"].to_numpy()
    if np.any(raw_v4_own == 1):
        assert np.all(X_chk[raw_v4_own == 1, c_map["owner_idx"]] == 3.0)

    # 2. Train tiny dummy iter5 + hurdle_moln + ensemble_config under models_v5/
    i5_dir = v5_models / "iter5"
    i5_dir.mkdir(parents=True, exist_ok=True)
    X_syn = np.nan_to_num(rng.normal(0.0, 1.0, size=(128, 200)).astype(np.float32), nan=0.0)
    X_syn[:, c_map["is_regional"]] = np.array([0.0] * 64 + [1.0] * 64, dtype=np.float32)
    for c in ALL_CATEGORICAL_COLS:
        X_syn[:, c_map[c]] = rng.integers(0, 2, size=128).astype(np.float32)
    y_mc = rng.integers(0, NUM_BINS, size=128, dtype=np.int32)
    y_bin = np.array([1] * 16 + [0] * 112, dtype=np.int32)
    rv_cols = [c for c in v5_cols if c != "wx_temp_c"]
    rv_mask = np.array([c != "wx_temp_c" for c in v5_cols], dtype=bool)
    cat_idx_fv = [v5_cols.index(c) for c in ALL_CATEGORICAL_COLS]
    cat_idx_rv = [rv_cols.index(c) for c in ALL_CATEGORICAL_COLS]

    lgb_mc_p = {"objective": "multiclass", "num_class": NUM_BINS, "num_leaves": 7, "min_data_in_leaf": 5, "verbose": -1}
    fv_lgb = lgb.train(lgb_mc_p, lgb.Dataset(X_syn, label=y_mc, categorical_feature=cat_idx_fv), num_boost_round=2)
    fv_lgb.save_model(str(i5_dir / "fv_delay_lgbm.txt"))
    rv_lgb = lgb.train(lgb_mc_p, lgb.Dataset(X_syn[:, rv_mask], label=y_mc, categorical_feature=cat_idx_rv), num_boost_round=2)
    rv_lgb.save_model(str(i5_dir / "rv_delay_lgbm.txt"))
    c_lgb = lgb.train({"objective": "binary", "num_leaves": 7, "min_data_in_leaf": 5, "verbose": -1}, lgb.Dataset(X_syn, label=y_bin), num_boost_round=2)
    c_lgb.save_model(str(i5_dir / "cancel_lgbm.txt"))

    fv_xgb = xgb.train({"objective": "multi:softprob", "num_class": NUM_BINS, "max_depth": 2, "tree_method": "hist"}, xgb.DMatrix(X_syn, label=y_mc), num_boost_round=2)
    fv_xgb.save_model(str(i5_dir / "fv_delay_xgb.ubj"))
    rv_xgb = xgb.train({"objective": "multi:softprob", "num_class": NUM_BINS, "max_depth": 2, "tree_method": "hist"}, xgb.DMatrix(X_syn[:, rv_mask], label=y_mc), num_boost_round=2)
    rv_xgb.save_model(str(i5_dir / "rv_delay_xgb.ubj"))
    c_xgb = xgb.train({"objective": "binary:logistic", "max_depth": 2, "tree_method": "hist"}, xgb.DMatrix(X_syn, label=y_bin), num_boost_round=2)
    c_xgb.save_model(str(i5_dir / "cancel_xgb.ubj"))

    fv_cb = CatBoostClassifier(iterations=2, depth=2, loss_function="MultiClass", classes_count=NUM_BINS, allow_writing_files=False, verbose=0)
    fv_cb.fit(X_syn, y_mc)
    fv_cb.save_model(str(i5_dir / "fv_delay_catboost.cbm"))
    import pandas as pd

    df_cb = pd.DataFrame(X_syn, columns=v5_cols)
    for c in ALL_CATEGORICAL_COLS:
        df_cb[c] = df_cb[c].astype(np.int32)
    c_cb = CatBoostClassifier(iterations=2, depth=2, loss_function="Logloss", cat_features=ALL_CATEGORICAL_COLS, allow_writing_files=False, verbose=0)
    c_cb.fit(df_cb, y_bin)
    c_cb.save_model(str(i5_dir / "cancel_catboost.cbm"))

    stk = LogisticRegression(max_iter=50).fit(rng.normal(size=(64, 3)), np.array([0] * 50 + [1] * 14))
    with (i5_dir / "cancel_stacker_cal.pkl").open("wb") as f:
        pickle.dump({"model_names": ["lgb", "xgb", "cb"], "stacker": stk, "cal_method": "raw", "calibrator": None}, f)

    meta5 = {
        "feature_cols": v5_cols,
        "cat_cols": list(ALL_CATEGORICAL_COLS),
        "ablation": {"rv_gated_cols": ["wx_temp_c"]},
        "val_metrics": {
            "fv_val": {"models": ["fv_lgb", "fv_xgb", "fv_cb"], "temps": [1.0, 1.0, 1.0], "weights_dict": {"fv_lgb": 0.5, "fv_xgb": 0.3, "fv_cb": 0.2}, "post_temp": 1.0},
            "rv_val": {"models": ["rv_lgb", "rv_xgb"], "temps": [1.0, 1.0], "weights_dict": {"rv_lgb": 0.7, "rv_xgb": 0.3}, "post_temp": 1.0},
        },
    }
    (i5_dir / "model_meta.json").write_text(json.dumps(meta5), encoding="utf-8")

    # Dummy hurdle_moln
    hm_dir = v5_models / "hurdle_moln"
    hm_dir.mkdir(parents=True, exist_ok=True)
    num_cols_hm = [c for c in v5_cols if c not in ALL_CATEGORICAL_COLS]
    scaler_hm = {
        "num_cols": num_cols_hm,
        "nullable_cols": [c for c in num_cols_hm if c in man_v5["nullable_cols"]],
        "cat_cols": list(ALL_CATEGORICAL_COLS),
        "mean": np.zeros(len(num_cols_hm), dtype=np.float32),
        "std": np.ones(len(num_cols_hm), dtype=np.float32),
        "cat_vocab": {c: 8 for c in ALL_CATEGORICAL_COLS},
    }
    hm_net = HurdleMoLNNet(
        n_num=len(num_cols_hm), n_mask=len(scaler_hm["nullable_cols"]), cat_vocabs=[8] * len(ALL_CATEGORICAL_COLS), d_model=32, n_blocks=1, n_components=3
    )
    torch.save({"state_dict": hm_net.state_dict(), "scaler": scaler_hm, "args": {"d_model": 32, "n_blocks": 1, "n_components": 3}}, hm_dir / "hurdle_moln_best.pt")
    platt_hm = LogisticRegression(max_iter=50).fit(rng.normal(size=(64, 1)), np.array([0] * 50 + [1] * 14))
    with (hm_dir / "cancel_platt.pkl").open("wb") as f:
        pickle.dump(platt_hm, f)

    # Dummy iter6 (19 lgb + 8 alt xgb heads + calibration_config.json)
    i6_dir = v5_models / "iter6"
    i6_dir.mkdir(parents=True, exist_ok=True)
    y_bin_fv = np.array([1] * 16 + [0] * 112, dtype=np.int32)
    i6_fv_lgb0 = lgb.train({"objective": "binary", "num_leaves": 7, "min_data_in_leaf": 5, "verbose": -1}, lgb.Dataset(X_syn, label=y_bin_fv, categorical_feature=cat_idx_fv), num_boost_round=2)
    i6_rv_lgb0 = lgb.train({"objective": "binary", "num_leaves": 7, "min_data_in_leaf": 5, "verbose": -1}, lgb.Dataset(X_syn[:, rv_mask], label=y_bin_fv, categorical_feature=cat_idx_rv), num_boost_round=2)
    i6_fv_xgb0 = xgb.train({"objective": "binary:logistic", "max_depth": 2, "tree_method": "hist"}, xgb.DMatrix(X_syn, label=y_bin_fv), num_boost_round=2)
    i6_rv_xgb0 = xgb.train({"objective": "binary:logistic", "max_depth": 2, "tree_method": "hist"}, xgb.DMatrix(X_syn[:, rv_mask], label=y_bin_fv), num_boost_round=2)
    for k in range(iter6_mod.NUM_THRESHOLDS):
        iter6_mod._save_const_or_lgb(i6_fv_lgb0 if k == 0 else float(-0.2 - 0.15 * k), i6_dir / f"fv_k{k:02d}_lgb.txt")
        iter6_mod._save_const_or_lgb(i6_rv_lgb0 if k == 0 else float(-0.3 - 0.15 * k), i6_dir / f"rv_k{k:02d}_lgb.txt")
    for pos, k in enumerate(iter6_mod.ALT_THRESH_INDICES):
        iter6_mod._save_const_or_xgb(i6_fv_xgb0 if pos == 0 else float(-0.2 - 0.15 * k), i6_dir / f"fv_k{k:02d}_xgb.ubj")
        iter6_mod._save_const_or_xgb(i6_rv_xgb0 if pos == 0 else float(-0.3 - 0.15 * k), i6_dir / f"rv_k{k:02d}_xgb.ubj")
    i6_cal_reg = {"alphas": [0.5] * len(iter6_mod.ALT_THRESH_INDICES), "best_beta_cond_tail": 0.0, "cal_params": {"a_surv": 1.0, "b_surv": 0.0, "c_tail": 0.0, "t_pmf": 1.0}}
    (i6_dir / "calibration_config.json").write_text(json.dumps({"alt_family": "xgb", "fv": i6_cal_reg, "rv": i6_cal_reg}), encoding="utf-8")
    (i6_dir / "model_meta.json").write_text(json.dumps({"feature_cols": v5_cols}), encoding="utf-8")

    # Dummy iter9_ens ensemble_config.json (with GNN weights to test renormalization when GNN skipped!)
    ens_dir = v5_models / "iter9_ens"
    ens_dir.mkdir(parents=True, exist_ok=True)
    (ens_dir / "ensemble_config.json").write_text(
        json.dumps(
            {
                "stratification_level": "S0",
                "blend_mode": "linear_pmf",
                "weights_by_bucket": {
                    "FV": {"iter5": 0.2, "iter6": 0.2, "iter7": 0.4, "hurdle_moln": 0.2},
                    "RV": {"iter5": 0.2, "iter6": 0.2, "seq_gnn": 0.4, "hurdle_moln": 0.2},
                },
                "temperature_by_regime": {"FV": 1.0, "RV": 1.0},
                "pit_calibration": {"apply_by_regime": {"FV": False, "RV": False}, "knots_by_regime": {"FV": [], "RV": []}},
            }
        ),
        encoding="utf-8",
    )

    # Frozen v4 ref JSON
    v4_ref_p = v4_bench / "iter9_ens_results.json"
    v4_ref_p.write_text(json.dumps({"headline": {"crps_min": 2.4886, "mae_min": 3.6}, "results": {"snapshots_test": {"by_service_group": {"long_distance": {"crps_min": 5.5}, "regional": {"crps_min": 1.9}}}}}), encoding="utf-8")

    smoke_args = argparse.Namespace(
        v5_models_dir=v5_models,
        v5_manifest_path=v5_feat / "feature_manifest_v5.json",
        v4_feat_dir=v4_feat,
        v4_manifest_path=v4_feat / "feature_manifest_v4.json",
        v4_snap_dir=v4_snap,
        v4_results_json=v4_ref_p,
        v4_gnn_cache_dir=None,
        out_path=out_json,
        device="cpu",
    )
    payload = run_benchmark_b(smoke_args)
    assert out_json.exists()
    assert set(payload["evaluated_components"]) == {"iter5", "iter6", "hurdle_moln"}
    assert payload["gnn_status"]["evaluated"] is False
    assert payload["feature_alignment_summary"]["n_v5_padded_nan"] == 7
    assert payload["feature_alignment_summary"]["n_v5_padded_zero"] == 4
    assert "iter9_ens_v4" in payload["deltas_vs_frozen_v4"]
    assert np.isfinite(payload["headline"]["crps_min"])
    shutil.rmtree(smoke_root, ignore_errors=True)
    print(f"[eval_v5_on_frozen_v4][smoke PASSED] in {time.time() - t0:.2f}s (CRPS={payload['headline']['crps_min']:.4f})", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v5-models-dir", type=Path, default=PROC_DIR / "models_v5")
    parser.add_argument("--v5-manifest-path", type=Path, default=PROC_DIR / "features_v5" / "feature_manifest_v5.json")
    parser.add_argument("--v4-feat-dir", type=Path, default=PROC_DIR / "features_v4")
    parser.add_argument("--v4-manifest-path", type=Path, default=None)
    parser.add_argument("--v4-snap-dir", type=Path, default=PROC_DIR / "snapshots_v2")
    parser.add_argument("--v4-results-json", type=Path, default=PROC_DIR / "benchmarks_v4" / "iter9_ens_results.json")
    parser.add_argument("--v4-gnn-cache-dir", type=Path, default=PROC_DIR / "gnn_cache_v4")
    parser.add_argument("--out-path", type=Path, default=PROC_DIR / "benchmarks_v5" / "benchmark_b_vs_v4.json")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
    else:
        run_benchmark_b(args)


if __name__ == "__main__":
    main()
