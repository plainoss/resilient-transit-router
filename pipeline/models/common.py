"""Shared Phase 3 Modeling Utilities: 20-Bin PMF Grid, Aligned Feature Loader, and Evaluator.

Reusable across Phase 3 Iterations 1 -> 4:
  - Unified 20-bin PMF grid eliminating Bahn-Vorhersage's [-3, +30] truncation
  - Safe float32 feature loading with 0 NaNs/Infs leaked and strict 1:1 key alignment
  - Temperature scaling tuner & PredictionBundle constructors
  - Standardized evaluation wrapper against eval_harness.evaluate_predictions & phase2_baselines.json
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.eval_harness import (
    CAT_SAMPLE_WEIGHTS,
    EvalDatasets,
    PredictionBundle,
    evaluate_predictions,
    load_eval_datasets,
)

ROOT = Path(__file__).resolve().parent.parent.parent
PROC_DIR = ROOT / "data" / "processed"
SNAP_DIR = PROC_DIR / "snapshots"
DEFAULT_SNAP_DIR = SNAP_DIR
FEAT_DIR = PROC_DIR / "features"
BENCH_DIR = PROC_DIR / "benchmarks"
MODELS_DIR = PROC_DIR / "models"

MANIFEST_PATH = FEAT_DIR / "feature_manifest.json"
PHASE2_BASELINES_PATH = BENCH_DIR / "phase2_baselines.json"

SNAPSHOT_FILES = {
    "train": SNAP_DIR / "snapshots_train.parquet",
    "val": SNAP_DIR / "snapshots_val.parquet",
    "test": SNAP_DIR / "snapshots_test.parquet",
    "knockon_slice_test": SNAP_DIR / "knockon_slice_test.parquet",
    "transfers_test": SNAP_DIR / "transfers_test.parquet",
    "sample_routes_test": SNAP_DIR / "sample_routes_test.parquet",
}

FEATURE_FILES = {
    "train": FEAT_DIR / "features_train.parquet",
    "val": FEAT_DIR / "features_val.parquet",
    "test": FEAT_DIR / "features_test.parquet",
    "knockon_slice_test": FEAT_DIR / "features_knockon_slice_test.parquet",
    "transfers_test": FEAT_DIR / "features_transfers_test.parquet",
    "sample_routes_test": FEAT_DIR / "features_sample_routes_test.parquet",
}


def configure_snap_paths(snap_dir: Path | None = None) -> None:
    """Override SNAP_DIR / SNAPSHOT_FILES in-place when snap_dir is provided."""
    global SNAP_DIR
    if snap_dir is None:
        return
    SNAP_DIR = Path(snap_dir)
    train_p = None
    for cand_name in ("snapshots_train_v5.parquet", "snapshots_train_v2.parquet", "snapshots_train.parquet"):
        cand_p = SNAP_DIR / cand_name
        if cand_p.exists():
            train_p = cand_p
            break
    if train_p is None:
        train_p = SNAP_DIR / "snapshots_train.parquet"
    SNAPSHOT_FILES.update(
        {
            "train": train_p,
            "val": SNAP_DIR / "snapshots_val.parquet",
            "test": SNAP_DIR / "snapshots_test.parquet",
            "knockon_slice_test": SNAP_DIR / "knockon_slice_test.parquet",
            "transfers_test": SNAP_DIR / "transfers_test.parquet",
            "sample_routes_test": SNAP_DIR / "sample_routes_test.parquet",
        }
    )

# Unified 20-Bin Distributional PMF Grid (total delay in minutes)
BIN_EDGES = np.array(
    [
        -np.inf,
        0.5,
        1.5,
        2.5,
        3.5,
        4.5,
        6.5,
        8.5,
        11.5,
        15.5,
        20.5,
        26.5,
        35.5,
        45.5,
        60.5,
        75.5,
        95.5,
        120.5,
        150.5,
        180.5,
        np.inf,
    ],
    dtype=np.float64,
)

BIN_CENTERS = np.array(
    [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        5.5,
        7.5,
        10.0,
        13.5,
        18.0,
        23.5,
        31.0,
        40.5,
        53.0,
        68.0,
        85.5,
        108.0,
        135.5,
        165.5,
        210.0,
    ],
    dtype=np.float64,
)

NUM_BINS = len(BIN_CENTERS)
GT6_BIN_CUTOFF = 6   # sum(pmf[:, 6:]) -> centers >= 7.5 (upper edge > 6.5)
GT15_BIN_CUTOFF = 9  # sum(pmf[:, 9:]) -> centers >= 18.0 (upper edge > 15.5)

ALL_CATEGORICAL_COLS = ("cat_idx", "owner_idx", "tod_bucket")

NULLABLE_CONTINUOUS_COLS = frozenset(
    {
        "d_obs_upstream",
        "d_obs_arr_last",
        "d_obs_dep_last",
        "dwell_recovery_min",
        "ris_age_min",
        "obs_age_min",
        "iris_latest_age_min",
        "umlauf_d_obs",
        "wx_temp_c",
        "wx_wind_gust_kmh",
        "wx_wind_speed_kmh",
        "wx_precip_mm",
    }
)


def load_feature_manifest() -> dict[str, Any]:
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def delay_to_bin(y_delay: np.ndarray) -> np.ndarray:
    """Map raw delay in minutes (including negative early arrivals -> bin 0) to 0..19."""
    arr = np.asarray(y_delay, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=181.0, neginf=0.0)
    return np.digitize(arr, BIN_EDGES[1:-1], right=True).astype(np.int32)


def compute_pmf_crps(
    pmf: np.ndarray,
    y_true: np.ndarray,
    centers: np.ndarray = BIN_CENTERS,
    chunk_size: int = 200_000,
) -> float:
    """Fast exact discrete PMF CRPS matching eval_harness.compute_crps_vector."""
    c = np.asarray(centers, dtype=np.float64)
    diff_mat = np.abs(c[:, None] - c[None, :])
    y = np.asarray(y_true, dtype=np.float64)
    n = len(y)
    total = 0.0
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        p_blk = np.asarray(pmf[start:end], dtype=np.float64)
        spread = 0.5 * np.sum((p_blk @ diff_mat) * p_blk, axis=1)
        term1 = np.sum(p_blk * np.abs(c[None, :] - y[start:end, None]), axis=1)
        total += float(np.sum(term1 - spread))
    return total / max(1, n)


def compute_pmf_logloss(pmf: np.ndarray, y_bin: np.ndarray, eps: float = 1e-12) -> float:
    """Weighted-unweighted multi-class log loss on bin indices."""
    n = len(y_bin)
    idx = np.arange(n)
    p = np.clip(np.asarray(pmf, dtype=np.float64)[idx, y_bin], eps, 1.0)
    return float(-np.mean(np.log(p)))


def apply_temperature_to_logits(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply numerically stable softmax(logits / T)."""
    t = max(1e-4, float(temperature))
    scaled = np.asarray(logits, dtype=np.float64) / t
    scaled -= np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(scaled)
    return exps / np.sum(exps, axis=1, keepdims=True)


def apply_temperature_to_probs(probs: np.ndarray, temperature: float, eps: float = 1e-12) -> np.ndarray:
    """Apply temperature scaling directly to normalized probabilities p^(1/T) / Z."""
    t = float(temperature)
    if abs(t - 1.0) < 1e-6:
        p = np.asarray(probs, dtype=np.float64)
        return p / np.sum(p, axis=1, keepdims=True)
    log_p = np.log(np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0))
    return apply_temperature_to_logits(log_p, t)


def tune_pmf_temperature(
    probs_or_logits: np.ndarray,
    y_delay: np.ndarray,
    y_canceled: np.ndarray,
    is_logits: bool = False,
    centers: np.ndarray = BIN_CENTERS,
    sample_cap: int | None = None,
) -> tuple[float, dict[str, Any]]:
    """Tune softmax temperature T strictly on validation non-canceled rows minimizing CRPS."""
    nc = np.asarray(y_canceled) == 0
    arr_nc = np.asarray(probs_or_logits[nc], dtype=np.float64)
    y_nc = np.asarray(y_delay[nc], dtype=np.float64)
    yb_nc = delay_to_bin(y_nc)

    if sample_cap is not None and len(y_nc) > sample_cap:
        step = max(1, len(y_nc) // sample_cap)
        arr_sub = arr_nc[::step]
        y_sub = y_nc[::step]
        yb_sub = yb_nc[::step]
    else:
        arr_sub, y_sub, yb_sub = arr_nc, y_nc, yb_nc

    def eval_t(t_val: float) -> tuple[float, float]:
        p = (
            apply_temperature_to_logits(arr_sub, t_val)
            if is_logits
            else apply_temperature_to_probs(arr_sub, t_val)
        )
        return compute_pmf_crps(p, y_sub, centers=centers), compute_pmf_logloss(p, yb_sub)

    crps_1, ll_1 = eval_t(1.0)
    grid = [0.65, 0.75, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.25, 1.40]
    best_t = 1.0
    best_crps = crps_1
    best_ll = ll_1
    history = []
    for t_val in grid:
        c, ll = eval_t(t_val)
        history.append({"T": t_val, "crps": round(c, 5), "logloss": round(ll, 5)})
        if c < best_crps - 1e-6:
            best_t, best_crps, best_ll = t_val, c, ll

    # Fine local search around best_t
    fine_grid = np.linspace(max(0.5, best_t - 0.06), best_t + 0.06, 7)
    for t_val in fine_grid:
        t_f = round(float(t_val), 4)
        c, ll = eval_t(t_f)
        if c < best_crps - 1e-6:
            best_t, best_crps, best_ll = t_f, c, ll

    return float(best_t), {
        "best_T": float(best_t),
        "val_crps_T1": round(crps_1, 5),
        "val_logloss_T1": round(ll_1, 5),
        "val_crps_best": round(best_crps, 5),
        "val_logloss_best": round(best_ll, 5),
        "grid_history": history,
    }


def validate_bundle(bundle: PredictionBundle, expected_len: int | None = None, name: str = "bundle") -> None:
    """Assert zero NaN/Inf, valid probability simplex, valid centers/cutoffs, and valid p_cancel range."""
    p_can = np.asarray(bundle.p_cancel, dtype=np.float64)
    if expected_len is not None and len(p_can) != expected_len:
        raise ValueError(f"{name}: length mismatch {len(p_can)} != {expected_len}")
    if not np.all(np.isfinite(p_can)):
        raise ValueError(f"{name}: p_cancel contains NaN/Inf")
    if np.any((p_can < -1e-6) | (p_can > 1.0 + 1e-6)):
        raise ValueError(f"{name}: p_cancel out of [0, 1] range: [{p_can.min()}, {p_can.max()}]")

    if bundle.pmf is not None:
        pmf = np.asarray(bundle.pmf, dtype=np.float64)
        if pmf.ndim != 2:
            raise ValueError(f"{name}: pmf must be 2D, got shape {pmf.shape}")
        if expected_len is not None and len(pmf) != expected_len:
            raise ValueError(f"{name}: pmf rows {len(pmf)} != {expected_len}")
        if not np.all(np.isfinite(pmf)):
            raise ValueError(f"{name}: pmf contains NaN/Inf")
        if np.any(pmf < -1e-7):
            raise ValueError(f"{name}: pmf contains negative entries: min={pmf.min()}")
        row_sums = pmf.sum(axis=1)
        max_err = float(np.max(np.abs(row_sums - 1.0)))
        if max_err > 1e-4:
            raise ValueError(f"{name}: pmf row sums deviate from 1.0 by {max_err}")
        n_bins = pmf.shape[1]
        if bundle.centers is not None:
            c = np.asarray(bundle.centers, dtype=np.float64)
            if c.shape != (n_bins,) or not np.all(np.isfinite(c)):
                raise ValueError(f"{name}: centers invalid shape/finiteness {c.shape} vs {n_bins}")
        elif bundle.offsets is not None and bundle.center_shift is not None:
            off = np.asarray(bundle.offsets, dtype=np.float64)
            sh = np.asarray(bundle.center_shift, dtype=np.float64)
            if off.shape != (n_bins,) or not np.all(np.isfinite(off)):
                raise ValueError(f"{name}: offsets invalid shape/finiteness {off.shape} vs {n_bins}")
            if len(sh) != len(pmf) or not np.all(np.isfinite(sh)):
                raise ValueError(f"{name}: center_shift invalid length/finiteness")
        else:
            raise ValueError(f"{name}: pmf bundle must set centers or offsets+center_shift")
        if bundle.gt_bin_cutoff_6 is not None and not (0 <= bundle.gt_bin_cutoff_6 <= n_bins):
            raise ValueError(f"{name}: invalid gt_bin_cutoff_6={bundle.gt_bin_cutoff_6}")
        if bundle.gt_bin_cutoff_15 is not None and not (0 <= bundle.gt_bin_cutoff_15 <= n_bins):
            raise ValueError(f"{name}: invalid gt_bin_cutoff_15={bundle.gt_bin_cutoff_15}")

    if bundle.point_delay is not None:
        pt = np.asarray(bundle.point_delay, dtype=np.float64)
        if len(pt) != len(p_can) or not np.all(np.isfinite(pt)):
            raise ValueError(f"{name}: point_delay invalid length or NaN/Inf")
    if bundle.gaussian_mu is not None or bundle.gaussian_sigma is not None:
        if bundle.gaussian_mu is None or bundle.gaussian_sigma is None:
            raise ValueError(f"{name}: gaussian_mu and gaussian_sigma must both be set")
        mu = np.asarray(bundle.gaussian_mu, dtype=np.float64)
        sig = np.asarray(bundle.gaussian_sigma, dtype=np.float64)
        if len(mu) != len(p_can) or len(sig) != len(p_can) or not (np.all(np.isfinite(mu)) and np.all(np.isfinite(sig))):
            raise ValueError(f"{name}: gaussian_mu/sigma invalid length or NaN/Inf")
        if np.any(sig <= 0.0):
            raise ValueError(f"{name}: gaussian_sigma must be positive")
    if bundle.samples is not None:
        samp = np.asarray(bundle.samples, dtype=np.float64)
        if samp.ndim != 2 or len(samp) != len(p_can) or not np.all(np.isfinite(samp)):
            raise ValueError(f"{name}: samples invalid shape or NaN/Inf")


def make_pmf_bundle(
    pmf: np.ndarray,
    p_cancel: np.ndarray,
    centers: np.ndarray = BIN_CENTERS,
    gt6_cutoff: int = GT6_BIN_CUTOFF,
    gt15_cutoff: int = GT15_BIN_CUTOFF,
) -> PredictionBundle:
    """Normalize and validate a 20-bin PMF + cancellation PredictionBundle."""
    pmf_f = np.asarray(pmf, dtype=np.float64)
    if not np.all(np.isfinite(pmf_f)):
        raise ValueError("PMF contains NaN or Inf before bundle construction")
    pmf_f = np.maximum(pmf_f, 0.0)
    sums = pmf_f.sum(axis=1, keepdims=True)
    bad = sums[:, 0] <= 0.0
    if np.any(bad):
        pmf_f[bad] = 0.0
        pmf_f[bad, 0] = 1.0
        sums[bad] = 1.0
    pmf_f /= sums

    p_can = np.clip(np.asarray(p_cancel, dtype=np.float64), 0.0, 1.0)
    bundle = PredictionBundle(
        p_cancel=p_can,
        pmf=pmf_f,
        centers=np.asarray(centers, dtype=np.float64),
        gt_bin_cutoff_6=gt6_cutoff,
        gt_bin_cutoff_15=gt15_cutoff,
    )
    validate_bundle(bundle)
    return bundle


# ---------------------------------------------------------------------------
# Strict 1:1 Alignment & Safe Feature Matrix Loading
# ---------------------------------------------------------------------------


def _assert_parquet_key_alignment(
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
            raise AssertionError(f"{split_name}: key column '{col}' misaligned between features and snapshots")


def _reorder_df_to_match_parquet(
    df_ev: pd.DataFrame,
    feat_path: Path,
    key_cols: list[str],
    name: str,
    float_check_cols: tuple[str, str] | None = None,
) -> pd.DataFrame:
    """Reorder an EvalDatasets DataFrame (which DuckDB joins may reorder) to exact feature Parquet row order."""
    cols_to_read = list(key_cols)
    if float_check_cols is not None and float_check_cols[1] not in cols_to_read:
        cols_to_read.append(float_check_cols[1])
    tf = pq.read_table(feat_path, columns=cols_to_read).to_pandas()
    if len(df_ev) != len(tf):
        raise AssertionError(f"{name}: row count mismatch eval={len(df_ev)} vs feat={len(tf)}")

    # Check if already aligned
    already_ok = True
    for k in key_cols:
        a = df_ev[k].to_numpy()
        b = tf[k].to_numpy()
        if a.dtype.kind == "M":
            a = a.astype("datetime64[us]")
            b = b.astype("datetime64[us]")
        elif a.dtype.kind == "f":
            a = a.astype(np.float32)
            b = b.astype(np.float32)
        if not np.array_equal(a, b):
            already_ok = False
            break
    if already_ok:
        return df_ev

    def _build_key_frame(src: pd.DataFrame, with_pos: bool) -> pd.DataFrame:
        d: dict[str, Any] = {}
        for k in key_cols:
            arr = src[k].to_numpy()
            if arr.dtype.kind == "M":
                d[k] = arr.astype("datetime64[us]")
            elif arr.dtype.kind == "f":
                d[k] = arr.astype(np.float32)
            else:
                d[k] = arr
        if with_pos:
            d["_pos"] = np.arange(len(src), dtype=np.int64)
        return pd.DataFrame(d)

    ev_keys = _build_key_frame(df_ev, with_pos=True)
    tf_keys = _build_key_frame(tf, with_pos=False)
    if ev_keys.duplicated(subset=key_cols).any():
        raise AssertionError(f"{name}: duplicate keys found in EvalDatasets on {key_cols}")
    if tf_keys.duplicated(subset=key_cols).any():
        raise AssertionError(f"{name}: duplicate keys found in {feat_path.name} on {key_cols}")
    merged = tf_keys.merge(ev_keys, on=key_cols, how="left")
    if merged["_pos"].isna().any() or len(merged) != len(tf):
        n_miss = int(merged["_pos"].isna().sum())
        raise AssertionError(f"{name}: alignment failed (missing={n_miss}, len={len(merged)} vs {len(tf)})")

    pos = merged["_pos"].to_numpy(dtype=np.int64)
    aligned = df_ev.iloc[pos].reset_index(drop=True)

    if float_check_cols is not None:
        ev_c, feat_c = float_check_cols
        diff = np.max(np.abs(aligned[ev_c].to_numpy(dtype=np.float32) - tf[feat_c].to_numpy(dtype=np.float32)))
        if diff > 1e-4:
            raise AssertionError(f"{name}: alignment sanity check failed on {ev_c} vs {feat_c} (max diff={diff})")
    return aligned


def align_eval_datasets_to_features(
    ds: EvalDatasets,
    snap_dir: Path | None = None,
    feat_dir: Path | None = None,
) -> EvalDatasets:
    """Return EvalDatasets strictly 1:1 row-aligned with features_*.parquet (0 row mismatches)."""
    del snap_dir  # kept in signature for caller parity with load_aligned_eval_datasets
    fdir = Path(feat_dir) if feat_dir is not None else None
    feat_test = (fdir / "features_test.parquet") if fdir else FEATURE_FILES["test"]
    feat_ko = (fdir / "features_knockon_slice_test.parquet") if fdir else FEATURE_FILES["knockon_slice_test"]
    feat_tr = (fdir / "features_transfers_test.parquet") if fdir else FEATURE_FILES["transfers_test"]
    feat_sr = (fdir / "features_sample_routes_test.parquet") if fdir else FEATURE_FILES["sample_routes_test"]
    # Note: eval_harness.load_snapshot_split_df omits t_now_utc, while (id, h_arr_min) is 100% unique
    aligned_test = _reorder_df_to_match_parquet(
        ds.snapshots_test,
        feat_test,
        ["id", "h_arr_min"],
        "snapshots_test",
        float_check_cols=("d_ris", "d_ris"),
    )
    aligned_ko = _reorder_df_to_match_parquet(
        ds.knockon_test,
        feat_ko,
        ["id", "h_arr_min"],
        "knockon_slice_test",
        float_check_cols=("d_ris", "d_ris"),
    )
    aligned_tr = _reorder_df_to_match_parquet(
        ds.transfers_test,
        feat_tr,
        ["id_A", "id_B", "t_now_utc"],
        "transfers_test",
        float_check_cols=("d_ris_A", "d_ris_A"),
    )
    aligned_sr = _reorder_df_to_match_parquet(
        ds.sample_routes_test,
        feat_sr,
        ["itinerary_id", "leg_idx"],
        "sample_routes_test",
        float_check_cols=("d_ris_arr", "d_ris_arr"),
    )
    return EvalDatasets(
        snapshots_test=aligned_test,
        knockon_test=aligned_ko,
        transfers_test=aligned_tr,
        sample_routes_test=aligned_sr,
    )


def load_aligned_eval_datasets(
    con: duckdb.DuckDBPyConnection | None = None,
    snap_dir: Path | None = None,
    feat_dir: Path | None = None,
) -> EvalDatasets:
    """Load eval_harness EvalDatasets and align row order 1:1 with features_*.parquet."""
    eff_snap_dir = snap_dir if snap_dir is not None else (SNAP_DIR if SNAP_DIR != DEFAULT_SNAP_DIR else None)
    own_con = con is None
    c = duckdb.connect() if own_con else con
    try:
        ds = load_eval_datasets(c, snap_dir=eff_snap_dir)
    finally:
        if own_con:
            c.close()
    t0 = time.time()
    aligned = align_eval_datasets_to_features(ds, snap_dir=eff_snap_dir, feat_dir=feat_dir)
    print(f"[common] Verified & aligned all 4 EvalDatasets 1:1 to feature Parquets in {time.time() - t0:.2f}s.", flush=True)
    return aligned


def _parquet_to_float32_matrix(
    feat_path: Path,
    feature_cols: list[str],
    suffix: str = "",
    fill_nan: bool = False,
) -> np.ndarray:
    """Load selected feature columns as a contiguous float32 matrix.

    - Always forbids +/-Inf and unexpected NaNs on non-nullable columns.
    - When fill_nan=False (recommended for LightGBM/CatBoost), preserves np.nan on
      NULLABLE_CONTINUOUS_COLS so missing observations are not conflated with 0.0.
    - When fill_nan=True (for neural nets), fills missing *_age_min with -1.0 and others with 0.0.
    """
    cols_in_file = [f"{c}{suffix}" for c in feature_cols]
    tbl = pq.read_table(feat_path, columns=cols_in_file)
    n = tbl.num_rows
    f = len(feature_cols)
    X = np.empty((n, f), dtype=np.float32)
    for j, (base_col, file_col) in enumerate(zip(feature_cols, cols_in_file)):
        arr = tbl[file_col].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        if np.any(np.isinf(arr)):
            raise AssertionError(f"{feat_path.name}.{file_col}: +/-Inf detected in feature column")
        nan_mask = np.isnan(arr)
        if np.any(nan_mask):
            if base_col not in NULLABLE_CONTINUOUS_COLS:
                raise AssertionError(
                    f"{feat_path.name}.{file_col}: unexpected {int(nan_mask.sum())} NaNs in non-nullable column"
                )
            if fill_nan:
                fill_val = np.float32(-1.0 if base_col.endswith("_age_min") else 0.0)
                arr = arr.copy()
                arr[nan_mask] = fill_val
        X[:, j] = arr
    if fill_nan and not np.all(np.isfinite(X)):
        raise AssertionError(f"{feat_path.name}: non-finite values leaked into feature matrix")
    return X


@dataclass
class FeatureSplits:
    feature_cols: list[str]
    cat_cols: list[str]
    cat_col_indices: list[int]
    X_train: np.ndarray | None
    y_delay_train: np.ndarray | None
    y_canceled_train: np.ndarray | None
    y_bin_train: np.ndarray | None
    sample_weight_train: np.ndarray | None
    is_nov_train: np.ndarray | None
    X_val: np.ndarray | None
    y_delay_val: np.ndarray | None
    y_canceled_val: np.ndarray | None
    y_bin_val: np.ndarray | None
    sample_weight_val: np.ndarray | None
    X_test: np.ndarray
    X_ko: np.ndarray
    X_tr_A: np.ndarray
    X_tr_B: np.ndarray
    X_sr_arr: np.ndarray
    X_sr_dep: np.ndarray


def load_feature_splits(
    feature_cols: list[str] | None = None,
    eval_datasets: EvalDatasets | None = None,
    fill_nan: bool = False,
    verify_alignment: bool = True,
    include_train: bool = True,
    include_val: bool = True,
) -> FeatureSplits:
    """Load compact float32 feature matrices across all splits, verifying 1:1 key alignment."""
    t0 = time.time()
    manifest = load_feature_manifest()
    if feature_cols is None:
        feature_cols = list(manifest["tier1_cols"])
    else:
        feature_cols = list(feature_cols)

    cat_cols = [c for c in ALL_CATEGORICAL_COLS if c in feature_cols]
    cat_col_indices = [feature_cols.index(c) for c in cat_cols]

    if verify_alignment:
        if include_train:
            _assert_parquet_key_alignment("train", FEATURE_FILES["train"], SNAPSHOT_FILES["train"], ["id", "t_now_utc"])
        if include_val:
            _assert_parquet_key_alignment("val", FEATURE_FILES["val"], SNAPSHOT_FILES["val"], ["id", "t_now_utc"])
        _assert_parquet_key_alignment("test", FEATURE_FILES["test"], SNAPSHOT_FILES["test"], ["id", "t_now_utc"])
        _assert_parquet_key_alignment(
            "knockon_slice_test",
            FEATURE_FILES["knockon_slice_test"],
            SNAPSHOT_FILES["knockon_slice_test"],
            ["id", "t_now_utc"],
        )
        _assert_parquet_key_alignment(
            "transfers_test",
            FEATURE_FILES["transfers_test"],
            SNAPSHOT_FILES["transfers_test"],
            ["id_A", "id_B", "t_now_utc"],
        )
        _assert_parquet_key_alignment(
            "sample_routes_test",
            FEATURE_FILES["sample_routes_test"],
            SNAPSHOT_FILES["sample_routes_test"],
            ["itinerary_id", "leg_idx"],
        )

    if eval_datasets is not None:
        # Verify 1:1 row/key alignment directly with EvalDatasets
        for split_name, df_ev, fpath, kcols in [
            ("test", eval_datasets.snapshots_test, FEATURE_FILES["test"], ["id", "h_arr_min"]),
            ("knockon", eval_datasets.knockon_test, FEATURE_FILES["knockon_slice_test"], ["id", "h_arr_min"]),
            ("transfers", eval_datasets.transfers_test, FEATURE_FILES["transfers_test"], ["id_A", "id_B", "t_now_utc"]),
            ("sample_routes", eval_datasets.sample_routes_test, FEATURE_FILES["sample_routes_test"], ["itinerary_id", "leg_idx"]),
        ]:
            tf = pq.read_table(fpath, columns=kcols)
            if len(df_ev) != tf.num_rows:
                raise AssertionError(f"EvalDatasets.{split_name} length {len(df_ev)} != {tf.num_rows}")
            for k in kcols:
                a = df_ev[k].to_numpy()
                b = tf[k].to_numpy(zero_copy_only=False)
                if a.dtype.kind == "M":
                    a = a.astype("datetime64[us]")
                    b = b.astype("datetime64[us]")
                elif a.dtype.kind == "f":
                    a = a.astype(np.float32)
                    b = b.astype(np.float32)
                if not np.array_equal(a, b):
                    raise AssertionError(
                        f"EvalDatasets.{split_name} is not aligned with {fpath.name} on '{k}'. "
                        "Use load_aligned_eval_datasets() or align_eval_datasets_to_features()."
                    )

    X_train = y_delay_train = y_canceled_train = y_bin_train = sample_weight_train = is_nov_train = None
    if include_train:
        X_train = _parquet_to_float32_matrix(FEATURE_FILES["train"], feature_cols, fill_nan=fill_nan)
        snap_tr = pq.read_table(SNAPSHOT_FILES["train"], columns=["y_delay_min", "y_canceled", "train_cat"])
        y_delay_train = snap_tr["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32)
        y_canceled_train = snap_tr["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
        y_bin_train = delay_to_bin(y_delay_train)
        sample_weight_train = (
            snap_tr["train_cat"].to_pandas().map(CAT_SAMPLE_WEIGHTS).fillna(1.0).to_numpy(dtype=np.float32)
        )
        iris_col = pq.read_table(FEATURE_FILES["train"], columns=["has_iris_feed"])["has_iris_feed"].to_numpy(
            zero_copy_only=False
        )
        is_nov_train = iris_col == 1

    X_val = y_delay_val = y_canceled_val = y_bin_val = sample_weight_val = None
    if include_val:
        X_val = _parquet_to_float32_matrix(FEATURE_FILES["val"], feature_cols, fill_nan=fill_nan)
        snap_va = pq.read_table(SNAPSHOT_FILES["val"], columns=["y_delay_min", "y_canceled", "train_cat"])
        y_delay_val = snap_va["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32)
        y_canceled_val = snap_va["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
        y_bin_val = delay_to_bin(y_delay_val)
        sample_weight_val = np.ones(len(y_delay_val), dtype=np.float32)

    X_test = _parquet_to_float32_matrix(FEATURE_FILES["test"], feature_cols, fill_nan=fill_nan)
    X_ko = _parquet_to_float32_matrix(FEATURE_FILES["knockon_slice_test"], feature_cols, fill_nan=fill_nan)
    X_tr_A = _parquet_to_float32_matrix(FEATURE_FILES["transfers_test"], feature_cols, suffix="_A", fill_nan=fill_nan)
    X_tr_B = _parquet_to_float32_matrix(FEATURE_FILES["transfers_test"], feature_cols, suffix="_B", fill_nan=fill_nan)
    X_sr_arr = _parquet_to_float32_matrix(
        FEATURE_FILES["sample_routes_test"], feature_cols, suffix="_arr", fill_nan=fill_nan
    )
    X_sr_dep = _parquet_to_float32_matrix(
        FEATURE_FILES["sample_routes_test"], feature_cols, suffix="_dep", fill_nan=fill_nan
    )

    print(
        f"[common] Loaded feature splits ({len(feature_cols)} cols, cat={cat_cols}, fill_nan={fill_nan}) "
        f"in {time.time() - t0:.2f}s.",
        flush=True,
    )
    return FeatureSplits(
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        cat_col_indices=cat_col_indices,
        X_train=X_train,
        y_delay_train=y_delay_train,
        y_canceled_train=y_canceled_train,
        y_bin_train=y_bin_train,
        sample_weight_train=sample_weight_train,
        is_nov_train=is_nov_train,
        X_val=X_val,
        y_delay_val=y_delay_val,
        y_canceled_val=y_canceled_val,
        y_bin_val=y_bin_val,
        sample_weight_val=sample_weight_val,
        X_test=X_test,
        X_ko=X_ko,
        X_tr_A=X_tr_A,
        X_tr_B=X_tr_B,
        X_sr_arr=X_sr_arr,
        X_sr_dep=X_sr_dep,
    )


# ---------------------------------------------------------------------------
# Case-Study Comparison & Evaluation Wrapper
# ---------------------------------------------------------------------------


def build_model_case_studies(
    sr_df: pd.DataFrame,
    sr_out: dict[str, Any],
    model_name: str,
    baseline_json_path: Path = PHASE2_BASELINES_PATH,
) -> list[dict[str, Any]]:
    """Build side-by-side sample route case studies comparing model_name against Phase 2 baselines."""
    base_cases: list[dict[str, Any]] = []
    if baseline_json_path.exists():
        with baseline_json_path.open("r", encoding="utf-8") as f:
            base_cases = json.load(f).get("sample_route_case_studies", [])

    if not base_cases:
        return []

    idf_m = sr_out["per_itinerary"]
    arr_s = sr_out["arr_summ"]
    p_leg_catch = sr_out["p_leg_catch"]

    cases_out = []
    for c in base_cases:
        c_copy = json.loads(json.dumps(c))
        itin_id = c_copy["itinerary_id"]
        sub_m = idf_m[idf_m["itinerary_id"] == itin_id]
        if sub_m.empty:
            continue
        row_m = sub_m.iloc[0]
        c_copy["itinerary_models"][model_name] = {
            "pred_dur_min": round(float(row_m["pred_dur_min"]), 2),
            "pred_q90_dur_min": round(float(row_m["pred_q90_dur_min"]), 2),
            "p_missed_connection": round(float(row_m["missed_conn_pred"]), 4),
        }
        leg_indices = np.where(sr_df["itinerary_id"].to_numpy() == itin_id)[0]
        for pos_i, leg_dict in enumerate(c_copy["legs"]):
            if pos_i < len(leg_indices):
                idx = int(leg_indices[pos_i])
                has_buf = pd.notna(sr_df.iloc[idx]["transfer_sched_buf_min"])
                leg_dict["models"][model_name] = {
                    "pred_arr_delay_min": round(float(arr_s["mean"][idx]), 2),
                    "q90_arr_delay_min": round(float(arr_s["q90"][idx]), 2),
                    "p_transfer_catch": round(float(p_leg_catch[idx]), 4) if has_buf else None,
                }
        cases_out.append(c_copy)
    return cases_out


def _extract_headline_metrics(model_res: dict[str, Any]) -> dict[str, float]:
    ov = model_res["snapshots_test"]["overall"]
    ko = model_res["knockon_slice_test"]["overall"]
    tr = model_res["transfers_test"]["overall"]
    sr = model_res["sample_routes_test"]
    return {
        "crps_min": float(ov["crps_min"]),
        "mae_min": float(ov["mae_min"]),
        "bias_min": float(ov["bias_min"]),
        "brier_gt6": float(ov["brier_gt6"]),
        "brier_gt15": float(ov["brier_gt15"]),
        "brier_cancel": float(ov["brier_cancel"]),
        "cov_le_q90": float(ov["cov_le_q90"]),
        "cov_q10_q90": float(ov["cov_q10_q90"]),
        "ko_crps_min": float(ko["crps_min"]),
        "tr_brier": float(tr["brier"]),
        "tr_roc_auc": float(tr["roc_auc"]),
        "tr_ece_10bin": float(tr["ece_10bin"]),
        "e2e_dur_mae_min": float(sr["e2e_dur_mae_min"]),
        "e2e_dur_bias_min": float(sr["e2e_dur_bias_min"]),
        "e2e_dur_crps_min": float(sr["e2e_dur_crps_min"]),
        "missed_conn_auc_multileg": float(sr["missed_conn_auc_multileg"]),
    }


def score_and_save_model(
    name: str,
    test_bundle: PredictionBundle,
    ko_bundle: PredictionBundle,
    tr_A_bundle: PredictionBundle,
    tr_B_bundle: PredictionBundle,
    sr_bundle: PredictionBundle | tuple[PredictionBundle, PredictionBundle | None],
    out_path: Path | str,
    eval_datasets: EvalDatasets | None = None,
    val_metrics: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
    baseline_json_path: Path = PHASE2_BASELINES_PATH,
) -> dict[str, Any]:
    """Run eval_harness.evaluate_predictions, print delta table vs Phase 2 baselines, and save JSON."""
    out_p = Path(out_path)
    if eval_datasets is None:
        eval_datasets = load_aligned_eval_datasets()

    sr_pair = sr_bundle if isinstance(sr_bundle, tuple) else (sr_bundle, None)
    validate_bundle(test_bundle, len(eval_datasets.snapshots_test), name=f"{name}.test")
    validate_bundle(ko_bundle, len(eval_datasets.knockon_test), name=f"{name}.knockon")
    validate_bundle(tr_A_bundle, len(eval_datasets.transfers_test), name=f"{name}.tr_A")
    validate_bundle(tr_B_bundle, len(eval_datasets.transfers_test), name=f"{name}.tr_B")
    validate_bundle(sr_pair[0], len(eval_datasets.sample_routes_test), name=f"{name}.sr_arr")
    if sr_pair[1] is not None:
        validate_bundle(sr_pair[1], len(eval_datasets.sample_routes_test), name=f"{name}.sr_dep")

    t0 = time.time()
    result, sr_out = evaluate_predictions(
        eval_datasets,
        test_bundle=test_bundle,
        knockon_bundle=ko_bundle,
        transfer_bundles=(tr_A_bundle, tr_B_bundle),
        sample_route_bundles=sr_pair,
        name=name,
    )
    assert sr_out is not None

    headline = _extract_headline_metrics(result)
    deltas: dict[str, dict[str, float]] = {}
    baseline_headlines: dict[str, dict[str, float]] = {}
    if baseline_json_path.exists():
        with baseline_json_path.open("r", encoding="utf-8") as f:
            b_json = json.load(f)
        for bname in ("poc_eb_live", "bahn_vorhersage_xgb34", "db_ris_live"):
            if bname in b_json.get("models", {}):
                bh = _extract_headline_metrics(b_json["models"][bname])
                baseline_headlines[bname] = bh
                deltas[bname] = {k: round(headline[k] - bh[k], 5) for k in headline}

    case_studies = build_model_case_studies(
        eval_datasets.sample_routes_test, sr_out, name, baseline_json_path=baseline_json_path
    )

    payload = {
        "meta": {
            "model_name": name,
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "eval_wrapper_seconds": round(time.time() - t0, 2),
            "bin_edges": [None if math.isinf(x) else float(x) for x in BIN_EDGES],
            "bin_centers": [float(x) for x in BIN_CENTERS],
            **(extra_meta or {}),
        },
        "val_metrics": val_metrics or {},
        "results": result,
        "headline": headline,
        "deltas_vs_baselines": deltas,
        "sample_route_case_studies": case_studies,
    }

    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    # Print compact comparison table
    cols_hdr = (
        f"{'Model':<26} | {'CRPS':>6} | {'MAE':>6} | {'Br>6':>7} | {'Br>15':>7} | {'BrCan':>7} | "
        f"{'Cov90':>6} | {'KOCRPS':>6} | {'TrBr':>7} | {'TrAUC':>6} | {'TrECE':>6} | {'E2EMAE':>6}"
    )
    print("\n=== PHASE 3 BENCHMARK COMPARISON ===", flush=True)
    print(cols_hdr, flush=True)
    print("-" * len(cols_hdr), flush=True)

    def _fmt_row(lbl: str, h: dict[str, float]) -> str:
        return (
            f"{lbl:<26} | {h['crps_min']:>6.4f} | {h['mae_min']:>6.4f} | {h['brier_gt6']:>7.5f} | "
            f"{h['brier_gt15']:>7.5f} | {h['brier_cancel']:>7.5f} | {h['cov_le_q90']:>6.4f} | "
            f"{h['ko_crps_min']:>6.4f} | {h['tr_brier']:>7.5f} | {h['tr_roc_auc']:>6.4f} | "
            f"{h['tr_ece_10bin']:>6.4f} | {h['e2e_dur_mae_min']:>6.2f}"
        )

    for bname in ("poc_eb_live", "bahn_vorhersage_xgb34"):
        if bname in baseline_headlines:
            print(_fmt_row(bname, baseline_headlines[bname]), flush=True)
    print(_fmt_row(name, headline), flush=True)
    for bname in ("poc_eb_live", "bahn_vorhersage_xgb34"):
        if bname in deltas:
            d = deltas[bname]
            print(
                f"delta vs {bname:<17} | {d['crps_min']:>+6.4f} | {d['mae_min']:>+6.4f} | "
                f"{d['brier_gt6']:>+7.5f} | {d['brier_gt15']:>+7.5f} | {d['brier_cancel']:>+7.5f} | "
                f"{d['cov_le_q90']:>+6.4f} | {d['ko_crps_min']:>+6.4f} | {d['tr_brier']:>+7.5f} | "
                f"{d['tr_roc_auc']:>+6.4f} | {d['tr_ece_10bin']:>+6.4f} | {d['e2e_dur_mae_min']:>+6.2f}",
                flush=True,
            )

    if case_studies:
        sb = [c for c in case_studies if c["corridor_name"].startswith("Schifferstadt")]
        if sb:
            print("\n=== SCHIFFERSTADT -> BONDORF CASE STUDIES ===", flush=True)
            for c in sb:
                act_d = "MISSED/CAN" if c["actual_dur_min"] is None else f"{c['actual_dur_min']:.1f}m"
                m_new = c["itinerary_models"][name]
                m_eb = c["itinerary_models"].get("poc_eb_live", {})
                m_bv = c["itinerary_models"].get("bahn_vorhersage_xgb34", {})
                print(
                    f"[{c['itinerary_id']}] lead={c['query_lead_min']}m sched={c['sched_dur_min']:.1f}m "
                    f"actual={act_d} missed_act={c['missed_connection_actual']} | "
                    f"{name}={m_new['pred_dur_min']:.1f}m(q90={m_new['pred_q90_dur_min']:.1f}m,miss={100*m_new['p_missed_connection']:.1f}%) | "
                    f"poc_eb={m_eb.get('pred_dur_min', float('nan')):.1f}m(miss={100*m_eb.get('p_missed_connection', 0):.1f}%) | "
                    f"bv_xgb={m_bv.get('pred_dur_min', float('nan')):.1f}m(miss={100*m_bv.get('p_missed_connection', 0):.1f}%)",
                    flush=True,
                )
    print(f"[common] Saved evaluation results -> {out_p}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# v6 Modality Dropout (Torch-Free, Shared by GBDTs & Neural Models)
# ---------------------------------------------------------------------------


V6_MODALITY_DROPOUT_COLS: frozenset[str] = frozenset(
    {
        "has_msg_code",
        "n_msg_codes",
        "msg_infra_fault",
        "msg_rolling_stock",
        "msg_dispatch_congestion",
        "msg_weather_external",
        "msg_cancellation_notice",
        "msg_codes_hash",
        "d_ris_vel_per_h",
        "d_ris_update_count",
        "platform_changed_upstream",
        "iris_n_causes",
        "iris_has_cancel_code",
        "iris_has_tech_vehicle",
        "iris_has_infra",
        "iris_cause_age_min",
        "iris_hub_wait_conn_cnt",
    }
)


def resolve_tabular_modality_dropout_indices(
    feature_cols: Sequence[str],
    nullable_cols: frozenset[str] | set[str],
    cols_to_drop: frozenset[str] = V6_MODALITY_DROPOUT_COLS,
) -> tuple[list[int], list[int]]:
    """Return `(nullable_indices, zero_indices)` for GBDT v6 modality dropout."""
    null_idx: list[int] = []
    zero_idx: list[int] = []
    for i, c in enumerate(feature_cols):
        name = str(c)
        if name in cols_to_drop:
            if name in nullable_cols:
                null_idx.append(i)
            else:
                zero_idx.append(i)
    return null_idx, zero_idx


def apply_v6_tabular_modality_dropout(
    X: np.ndarray,
    feature_cols: Sequence[str],
    nullable_cols: frozenset[str] | set[str],
    *,
    p: float = 0.0,
    seed: int = 42,
    in_place: bool = False,
    cols_to_drop: frozenset[str] = V6_MODALITY_DROPOUT_COLS,
) -> np.ndarray:
    """Randomly mask v6 message_codes / ris_vel / IRIS columns per row for GBDT training.

    Nullable columns are masked to ``np.nan`` and non-nullable count/flag columns to ``0.0``
    so tree splits stay calibrated when live GTFS-RT lacks OpenBoards message codes.
    """
    prob = float(p)
    if prob < 0.0 or prob > 1.0:
        raise ValueError(f"modality_dropout_p must be in [0.0, 1.0], got {prob}")
    if prob == 0.0 or X.shape[0] == 0:
        return X
    null_idx, zero_idx = resolve_tabular_modality_dropout_indices(
        feature_cols, nullable_cols, cols_to_drop=cols_to_drop
    )
    if not null_idx and not zero_idx:
        return X
    out = X if in_place else np.array(X, copy=True)
    rng = np.random.default_rng(int(seed))
    drop_rows = rng.random(out.shape[0]) < prob
    if not np.any(drop_rows):
        return out
    for j in null_idx:
        out[drop_rows, j] = np.nan
    for j in zero_idx:
        out[drop_rows, j] = 0.0
    return out
