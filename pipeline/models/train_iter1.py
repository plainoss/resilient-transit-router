"""Phase 3 Iteration 1: Tier-1 LightGBM 20-Bin Delay PMF + Calibrated CatBoost Cancellation.

Features: Tier 1 ONLY (77 cols: Causal Kinematics + IRIS <m> Causes + Causal EB Priors).
Zero Tier-2 features (no Umlauf, no OSM topology, no DWD weather, no cross-train knock-on).

Outputs:
  - Model artifacts: data/processed/models/iter1/
  - Held-out benchmark JSON: data/processed/benchmarks/iter1_results.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

from pipeline.eval_harness import ece_10bin
from pipeline.models.common import (
    BENCH_DIR,
    BIN_CENTERS,
    BIN_EDGES,
    MODELS_DIR,
    NUM_BINS,
    SNAPSHOT_FILES,
    apply_temperature_to_logits,
    compute_pmf_crps,
    compute_pmf_logloss,
    delay_to_bin,
    load_aligned_eval_datasets,
    load_feature_manifest,
    load_feature_splits,
    make_pmf_bundle,
    score_and_save_model,
    tune_pmf_temperature,
)

ITER1_MODEL_DIR = MODELS_DIR / "iter1"
ITER1_RESULTS_PATH = BENCH_DIR / "iter1_results.json"


def _to_catboost_df(
    X: np.ndarray,
    feature_cols: list[str],
    cat_cols: list[str],
) -> pd.DataFrame:
    """Convert float32 matrix to CatBoost-ready DataFrame with integer categoricals & preserved NaNs."""
    data: dict[str, np.ndarray] = {}
    cat_set = set(cat_cols)
    for j, col in enumerate(feature_cols):
        if col in cat_set:
            data[col] = X[:, j].astype(np.int32)
        else:
            data[col] = X[:, j]
    return pd.DataFrame(data)


def _predict_delay_pmf(
    gbm: lgb.Booster,
    X: np.ndarray,
    temperature: float,
    chunk_size: int = 250_000,
) -> np.ndarray:
    """Predict temperature-scaled 20-bin delay PMF in memory-safe chunks."""
    n = len(X)
    pmf = np.empty((n, NUM_BINS), dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        logits = gbm.predict(X[start:end], raw_score=True, num_iteration=gbm.best_iteration)
        probs = apply_temperature_to_logits(logits, temperature)
        pmf[start:end] = probs.astype(np.float32)
    return pmf


def _predict_cancel_raw(
    cb: CatBoostClassifier,
    X: np.ndarray,
    feature_cols: list[str],
    cat_cols: list[str],
    chunk_size: int = 250_000,
) -> np.ndarray:
    """Predict raw CatBoost cancellation probabilities in chunks."""
    n = len(X)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        df_blk = _to_catboost_df(X[start:end], feature_cols, cat_cols)
        out[start:end] = cb.predict_proba(df_blk)[:, 1]
    return np.clip(out, 1e-6, 1.0 - 1e-6)


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _benchmark_500k_10trees(
    X_train: np.ndarray,
    y_bin_train: np.ndarray,
    w_train: np.ndarray,
    cat_col_indices: list[int],
    lgb_params: dict[str, Any],
    n_bench_rows: int = 500_000,
) -> float:
    """Benchmark 10-tree 20-class LightGBM throughput on 500k rows before full training."""
    n = min(n_bench_rows, len(X_train))
    t0 = time.time()
    dbench = lgb.Dataset(
        X_train[:n],
        label=y_bin_train[:n],
        weight=w_train[:n],
        categorical_feature=cat_col_indices,
        free_raw_data=True,
    )
    lgb.train(lgb_params, dbench, num_boost_round=10)
    elapsed = time.time() - t0
    est_per_round_full = (elapsed / 10.0) * (len(X_train) / max(1, n))
    print(
        f"[iter1][bench] 10-tree 20-class LGBM on {n:,} rows: {elapsed:.2f}s "
        f"(est ~{est_per_round_full:.2f}s/round on {len(X_train):,} rows)",
        flush=True,
    )
    return round(elapsed, 2)


def _fit_best_cancel_calibrator(
    p_val_raw: np.ndarray,
    y_val_can: np.ndarray,
    val_groups: np.ndarray | None = None,
) -> tuple[str, Any, dict[str, Any]]:
    """Compare raw, Platt logistic, and Isotonic calibration via day-grouped Val CV."""
    x_logit = _logit(p_val_raw)[:, None]
    if val_groups is not None and len(np.unique(val_groups)) >= 3:
        n_groups = len(np.unique(val_groups))
        splitter = GroupKFold(n_splits=min(5, n_groups)).split(x_logit, y_val_can, groups=val_groups)
        cv_mode = f"GroupKFold(service_date, k={min(5, n_groups)})"
    else:
        splitter = KFold(n_splits=5, shuffle=True, random_state=42).split(x_logit)
        cv_mode = "KFold(k=5)"

    oof_platt = np.empty_like(p_val_raw)
    oof_iso = np.empty_like(p_val_raw)

    for tr_idx, va_idx in splitter:
        lr = LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=500)
        lr.fit(x_logit[tr_idx], y_val_can[tr_idx])
        oof_platt[va_idx] = lr.predict_proba(x_logit[va_idx])[:, 1]

        iso = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
        iso.fit(p_val_raw[tr_idx], y_val_can[tr_idx])
        oof_iso[va_idx] = iso.predict(p_val_raw[va_idx])

    candidates = {
        "raw": p_val_raw,
        "platt": oof_platt,
        "isotonic": oof_iso,
    }
    metrics_by_method: dict[str, dict[str, float]] = {}
    for mname, probs in candidates.items():
        metrics_by_method[mname] = {
            "brier": round(float(brier_score_loss(y_val_can, probs)), 6),
            "logloss": round(float(log_loss(y_val_can, np.clip(probs, 1e-6, 1.0 - 1e-6))), 6),
            "ece_10bin": round(ece_10bin(y_val_can, probs), 6),
            "roc_auc": round(float(roc_auc_score(y_val_can, probs)), 5),
        }

    # Avoid isotonic step-function overfitting if it degrades day-grouped Brier or drops AUC > 1e-3 vs raw
    raw_brier = metrics_by_method["raw"]["brier"]
    raw_auc = metrics_by_method["raw"]["roc_auc"]
    eligible = [
        k
        for k, m in metrics_by_method.items()
        if not (k == "isotonic" and (m["brier"] > raw_brier or m["roc_auc"] < raw_auc - 1e-3))
    ]
    best_name = min(
        eligible,
        key=lambda k: (round(metrics_by_method[k]["brier"], 5), metrics_by_method[k]["logloss"]),
    )

    if best_name == "platt":
        calibrator: Any = LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=500)
        calibrator.fit(x_logit, y_val_can)
    elif best_name == "isotonic":
        calibrator = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
        calibrator.fit(p_val_raw, y_val_can)
    else:
        calibrator = None

    return best_name, calibrator, {
        "cv_mode": cv_mode,
        "selected": best_name,
        "val_cv_comparison": metrics_by_method,
    }


def _apply_cancel_calibrator(p_raw: np.ndarray, method: str, calibrator: Any) -> np.ndarray:
    if method == "platt" and calibrator is not None:
        return np.clip(calibrator.predict_proba(_logit(p_raw)[:, None])[:, 1], 0.0, 1.0)
    if method == "isotonic" and calibrator is not None:
        return np.clip(calibrator.predict(p_raw), 0.0, 1.0)
    return np.clip(p_raw, 0.0, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nov-weight", type=float, default=1.5, help="Recency multiplier for Nov IRIS rows (default: 1.5)")
    parser.add_argument("--delay-rounds", type=int, default=220, help="Max boosting rounds for 20-bin LGBM (default: 220)")
    parser.add_argument("--delay-lr", type=float, default=0.095, help="Learning rate for 20-bin LGBM (default: 0.095)")
    parser.add_argument("--cancel-rounds", type=int, default=400, help="Max iterations for CatBoost cancel model (default: 400)")
    parser.add_argument("--cancel-lr", type=float, default=0.09, help="Learning rate for CatBoost cancel model (default: 0.09)")
    parser.add_argument("--n-jobs", type=int, default=8, help="Thread count (default: 8)")
    parser.add_argument("--skip-eval", action="store_true", help="Train + save models & Val metrics only without Test eval")
    args = parser.parse_args()

    t_all = time.time()
    manifest = load_feature_manifest()
    tier1_cols: list[str] = list(manifest["tier1_cols"])
    assert len(tier1_cols) == 77, f"Expected 77 Tier-1 cols, got {len(tier1_cols)}"
    print(f"[iter1] Starting Phase 3 Iteration 1 (Tier 1: {len(tier1_cols)} cols, nov_weight={args.nov_weight})", flush=True)

    eval_ds = load_aligned_eval_datasets()
    splits = load_feature_splits(
        tier1_cols,
        eval_datasets=eval_ds,
        fill_nan=False,  # Preserve np.nan on nullable continuous features for tree models
        verify_alignment=True,
        include_train=True,
        include_val=True,
    )
    assert splits.X_train is not None and splits.y_canceled_train is not None
    assert splits.y_bin_train is not None and splits.sample_weight_train is not None
    assert splits.is_nov_train is not None and splits.X_val is not None
    assert splits.y_delay_val is not None and splits.y_canceled_val is not None and splits.y_bin_val is not None

    # ------------------------------------------------------------------
    # 1. 20-Bin Delay PMF Model (LightGBM multiclass on non-canceled)
    # ------------------------------------------------------------------
    t_delay = time.time()
    nc_tr = splits.y_canceled_train == 0
    nc_va = splits.y_canceled_val == 0

    w_delay_tr = splits.sample_weight_train[nc_tr].copy()
    if args.nov_weight != 1.0:
        w_delay_tr[splits.is_nov_train[nc_tr]] *= np.float32(args.nov_weight)

    lgb_params = {
        "objective": "multiclass",
        "num_class": NUM_BINS,
        "metric": "multi_logloss",
        "learning_rate": args.delay_lr,
        "num_leaves": 63,
        "min_data_in_leaf": 200,
        "cat_smooth": 50.0,
        "min_data_per_group": 200,
        "lambda_l2": 5.0,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "max_bin": 255,
        "n_jobs": args.n_jobs,
        "seed": 42,
        "verbose": -1,
    }
    bench_500k_s = _benchmark_500k_10trees(
        splits.X_train[nc_tr],
        splits.y_bin_train[nc_tr],
        w_delay_tr,
        splits.cat_col_indices,
        lgb_params,
    )
    print(
        f"[iter1][delay] Fitting 20-bin LGBM on {int(nc_tr.sum()):,} train non-canceled rows, "
        f"{int(nc_va.sum()):,} val non-canceled rows (cats={splits.cat_cols}, lr={args.delay_lr}, max_rounds={args.delay_rounds})...",
        flush=True,
    )
    dtrain = lgb.Dataset(
        splits.X_train[nc_tr],
        label=splits.y_bin_train[nc_tr],
        weight=w_delay_tr,
        categorical_feature=splits.cat_col_indices,
        free_raw_data=True,
    )
    dval = lgb.Dataset(
        splits.X_val[nc_va],
        label=splits.y_bin_val[nc_va],
        categorical_feature=splits.cat_col_indices,
        reference=dtrain,
        free_raw_data=False,
    )
    gbm = lgb.train(
        lgb_params,
        dtrain,
        num_boost_round=args.delay_rounds,
        valid_sets=[dval],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(30, verbose=True), lgb.log_evaluation(20)],
    )
    delay_train_s = round(time.time() - t_delay, 2)
    print(f"[iter1][delay] Trained in {delay_train_s}s (best_iteration={gbm.best_iteration}).", flush=True)

    # Tune temperature scaling T strictly on Val
    val_logits_all = np.empty((len(splits.X_val), NUM_BINS), dtype=np.float64)
    for start in range(0, len(splits.X_val), 250_000):
        end = min(len(splits.X_val), start + 250_000)
        val_logits_all[start:end] = gbm.predict(
            splits.X_val[start:end], raw_score=True, num_iteration=gbm.best_iteration
        )

    best_T, temp_info = tune_pmf_temperature(
        val_logits_all,
        splits.y_delay_val,
        splits.y_canceled_val,
        is_logits=True,
        centers=BIN_CENTERS,
    )
    val_pmf_nc = apply_temperature_to_logits(val_logits_all[nc_va], best_T)
    val_crps = compute_pmf_crps(val_pmf_nc, splits.y_delay_val[nc_va])
    val_ll = compute_pmf_logloss(val_pmf_nc, splits.y_bin_val[nc_va])
    val_mean_d = val_pmf_nc @ BIN_CENTERS
    val_mae = float(np.mean(np.abs(val_mean_d - splits.y_delay_val[nc_va])))
    val_p_gt6 = val_pmf_nc[:, 6:].sum(axis=1)
    val_p_gt15 = val_pmf_nc[:, 9:].sum(axis=1)
    val_br6 = float(np.mean((val_p_gt6 - (splits.y_delay_val[nc_va] > 6.0)) ** 2))
    val_br15 = float(np.mean((val_p_gt15 - (splits.y_delay_val[nc_va] > 15.0)) ** 2))
    val_cdf = np.cumsum(val_pmf_nc, axis=1)
    val_cdf[:, -1] = 1.0
    val_q90 = BIN_CENTERS[np.argmax(val_cdf >= 0.90, axis=1)]
    val_cov90 = float(np.mean(splits.y_delay_val[nc_va] <= val_q90))
    print(
        f"[iter1][delay][Val] T={best_T:.4f} | CRPS={val_crps:.4f} MAE={val_mae:.4f} "
        f"LogLoss={val_ll:.4f} Br>6={val_br6:.5f} Br>15={val_br15:.5f} Cov<=Q90={val_cov90:.4f}",
        flush=True,
    )
    del val_logits_all, val_pmf_nc, dtrain, dval

    # ------------------------------------------------------------------
    # 2. Cancellation Classifier (CatBoost on all 5.03M rows + Val Calibration)
    # ------------------------------------------------------------------
    t_can = time.time()
    w_can_tr = splits.sample_weight_train.copy()
    if args.nov_weight != 1.0:
        w_can_tr[splits.is_nov_train] *= np.float32(args.nov_weight)

    print(
        f"[iter1][cancel] Fitting CatBoostClassifier on {len(splits.X_train):,} train rows, "
        f"{len(splits.X_val):,} val rows...",
        flush=True,
    )
    df_can_tr = _to_catboost_df(splits.X_train, tier1_cols, splits.cat_cols)
    df_can_va = _to_catboost_df(splits.X_val, tier1_cols, splits.cat_cols)

    cb_cancel = CatBoostClassifier(
        iterations=args.cancel_rounds,
        depth=6,
        learning_rate=args.cancel_lr,
        l2_leaf_reg=5.0,
        loss_function="Logloss",
        eval_metric="Logloss",
        cat_features=splits.cat_cols,
        thread_count=args.n_jobs,
        random_seed=42,
        allow_writing_files=False,
        verbose=50,
    )
    cb_cancel.fit(
        df_can_tr,
        splits.y_canceled_train.astype(np.int32),
        sample_weight=w_can_tr,
        eval_set=(df_can_va, splits.y_canceled_val.astype(np.int32)),
        early_stopping_rounds=30,
        verbose=50,
    )
    cancel_train_s = round(time.time() - t_can, 2)
    p_val_can_raw = np.clip(cb_cancel.predict_proba(df_can_va)[:, 1], 1e-6, 1.0 - 1e-6)
    del df_can_tr, df_can_va

    val_dates = pq.read_table(SNAPSHOT_FILES["val"], columns=["service_date"])["service_date"].to_pandas().astype(str).to_numpy()
    cal_method, calibrator, cal_info = _fit_best_cancel_calibrator(
        p_val_can_raw, splits.y_canceled_val.astype(np.int32), val_groups=val_dates
    )
    p_val_can_cal = _apply_cancel_calibrator(p_val_can_raw, cal_method, calibrator)
    val_can_brier = float(brier_score_loss(splits.y_canceled_val, p_val_can_cal))
    val_can_auc = float(roc_auc_score(splits.y_canceled_val, p_val_can_cal))
    val_can_ece = ece_10bin(splits.y_canceled_val, p_val_can_cal)
    print(
        f"[iter1][cancel][Val] trained in {cancel_train_s}s (best_iter={cb_cancel.get_best_iteration()}) | "
        f"cal={cal_method} | Brier={val_can_brier:.5f} AUC={val_can_auc:.4f} ECE={val_can_ece:.5f}",
        flush=True,
    )

    val_metrics = {
        "n_val_total": int(len(splits.X_val)),
        "n_val_noncanceled": int(nc_va.sum()),
        "delay_crps_min": round(val_crps, 4),
        "delay_mae_min": round(val_mae, 4),
        "delay_logloss": round(val_ll, 5),
        "delay_brier_gt6": round(val_br6, 5),
        "delay_brier_gt15": round(val_br15, 5),
        "delay_cov_le_q90": round(val_cov90, 4),
        "temperature_tuning": temp_info,
        "cancel_brier": round(val_can_brier, 5),
        "cancel_roc_auc": round(val_can_auc, 4),
        "cancel_ece_10bin": round(val_can_ece, 5),
        "cancel_calibration": cal_info,
    }

    # ------------------------------------------------------------------
    # 3. Save Model Artifacts under data/processed/models/iter1/
    # ------------------------------------------------------------------
    ITER1_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    delay_model_path = ITER1_MODEL_DIR / "delay_lgbm.txt"
    cancel_model_path = ITER1_MODEL_DIR / "cancel_catboost.cbm"
    calibrator_path = ITER1_MODEL_DIR / "cancel_calibrator.pkl"
    meta_path = ITER1_MODEL_DIR / "model_meta.json"

    gbm.save_model(str(delay_model_path), num_iteration=gbm.best_iteration)
    cb_cancel.save_model(str(cancel_model_path))
    with calibrator_path.open("wb") as f:
        pickle.dump({"method": cal_method, "calibrator": calibrator}, f)

    # Top feature importances (gain)
    gains = gbm.feature_importance(importance_type="gain")
    top_feats = sorted(
        [(tier1_cols[i], round(float(gains[i]), 2)) for i in range(len(tier1_cols))],
        key=lambda x: x[1],
        reverse=True,
    )[:20]

    meta_payload = {
        "model_name": "iter1_lgbm_t1",
        "tier": "tier1_only",
        "n_features": len(tier1_cols),
        "feature_cols": tier1_cols,
        "cat_cols": splits.cat_cols,
        "nov_weight": args.nov_weight,
        "bench_500k_10trees_seconds": bench_500k_s,
        "delay_lr": args.delay_lr,
        "delay_best_iteration": int(gbm.best_iteration),
        "delay_temperature": float(best_T),
        "delay_train_seconds": delay_train_s,
        "cancel_lr": args.cancel_lr,
        "cancel_best_iteration": int(cb_cancel.get_best_iteration()),
        "cancel_calibrator_method": cal_method,
        "cancel_train_seconds": cancel_train_s,
        "top20_gain_features": top_feats,
        "val_metrics": val_metrics,
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)
    print(f"[iter1] Saved model artifacts -> {ITER1_MODEL_DIR}", flush=True)

    if args.skip_eval:
        return

    # ------------------------------------------------------------------
    # 4. Predict & Evaluate on All 4 Held-Out Test Datasets
    # ------------------------------------------------------------------
    t_eval = time.time()
    print("[iter1] Generating predictions across test, knockon, transfers (A & B), and sample_routes (arr & dep)...", flush=True)

    def _predict_bundle(X: np.ndarray) -> Any:
        pmf = _predict_delay_pmf(gbm, X, best_T)
        p_raw = _predict_cancel_raw(cb_cancel, X, tier1_cols, splits.cat_cols)
        p_cal = _apply_cancel_calibrator(p_raw, cal_method, calibrator)
        return make_pmf_bundle(pmf, p_cal, centers=BIN_CENTERS)

    test_bundle = _predict_bundle(splits.X_test)
    ko_bundle = _predict_bundle(splits.X_ko)
    tr_A_bundle = _predict_bundle(splits.X_tr_A)
    tr_B_bundle = _predict_bundle(splits.X_tr_B)
    sr_arr_bundle = _predict_bundle(splits.X_sr_arr)
    sr_dep_bundle = _predict_bundle(splits.X_sr_dep)

    score_and_save_model(
        name="iter1_lgbm_t1",
        test_bundle=test_bundle,
        ko_bundle=ko_bundle,
        tr_A_bundle=tr_A_bundle,
        tr_B_bundle=tr_B_bundle,
        sr_bundle=(sr_arr_bundle, sr_dep_bundle),
        out_path=ITER1_RESULTS_PATH,
        eval_datasets=eval_ds,
        val_metrics=val_metrics,
        extra_meta={
            "tier": "tier1_only",
            "n_features": len(tier1_cols),
            "nov_weight": args.nov_weight,
            "bench_500k_10trees_seconds": bench_500k_s,
            "delay_lr": args.delay_lr,
            "delay_best_iteration": int(gbm.best_iteration),
            "delay_temperature": float(best_T),
            "cancel_lr": args.cancel_lr,
            "cancel_best_iteration": int(cb_cancel.get_best_iteration()),
            "cancel_calibrator_method": cal_method,
            "delay_train_seconds": delay_train_s,
            "cancel_train_seconds": cancel_train_s,
            "eval_predict_seconds": round(time.time() - t_eval, 2),
            "total_seconds": round(time.time() - t_all, 2),
            "top20_gain_features": top_feats,
        },
    )
    print(f"[iter1] Complete in {round(time.time() - t_all, 2)}s!", flush=True)


if __name__ == "__main__":
    main()
