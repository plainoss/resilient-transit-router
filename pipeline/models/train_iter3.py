"""Phase 3 Iteration 3: Het-ST-GATv2 Apple Silicon MPS Training + Coupled 16-Factor Scenario Evaluation.

Trains Het-ST-GATv2 (3 heterogeneous GATv2 layers, d_model=128, ~1.19M params) on Apple Silicon MPS
over cached snapshot graphs in ``data/processed/gnn_cache/`` conditioned on Iter-2 GBDT+MLP
``stack_logits/`` priors with prior logit dropout (p=0.25) so the GNN learns genuine graph
propagation over ``trip_next``, ``umlauf``, ``overtaking_conflict``, and ``hub_window``.

Joint training objective (HetSTGATLoss):
  - 0.35 * Weighted_CE + 0.65 * Weighted_CRPS_disc (delay PMF)
  - 0.50 * Weighted_BCE (cancellation)
  - 0.15 * Pairwise Gaussian-Copula NLL + 0.05 * Differentiable Variogram Loss (p=0.5) on L_e in R^16

Val calibration & checkpointing:
  - Best checkpoint selected strictly by Val CRPS + Val Transfer Brier
  - Val-tuned temperature T + optional horizon-gated blend vs Iter-2 priors
  - GroupKFold(service_date) cancellation calibration (raw / platt / isotonic) strictly on Val

Held-out evaluation across all 4 test splits:
  - ``iter3_gnn_indep`` via ``common.score_and_save_model`` (independent marginal convolution)
  - ``iter3_gnn_copula`` via vectorized M=2,000 Gaussian-Copula Factor MC on ``transfers_test``
    (305,341 pairs) and ``sample_routes_test`` (432 itineraries)

Exports float16 logits & 16-dim factor loadings ``L_e`` under ``data/processed/models/iter3/preds/``
for Iteration 4 (Conformal Calibration & Final Ensemble).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import pickle
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

from pipeline.eval_harness import (
    HORIZON_BUCKETS,
    _transfer_slice_metrics,
    compute_bundle_summaries,
    compute_crps_vector,
    ece_10bin,
    roc_auc_score_fast,
)
from pipeline.models.common import (
    BENCH_DIR,
    BIN_CENTERS,
    BIN_EDGES,
    FEATURE_FILES,
    MODELS_DIR,
    NUM_BINS,
    ROOT,
    SNAPSHOT_FILES,
    apply_temperature_to_logits,
    compute_pmf_crps,
    compute_pmf_logloss,
    delay_to_bin,
    load_aligned_eval_datasets,
    make_pmf_bundle,
    score_and_save_model,
    tune_pmf_temperature,
)
from pipeline.models.het_st_gat import (
    CACHE_DIR,
    HetSTGATLoss,
    HetSTGATv2,
    SplitFeatureStore,
    collate_snapshot_batch,
    load_scaler_stats,
    predict_split_from_cache,
    prepare_split_feature_store,
)

ITER2_STACK_DIR = MODELS_DIR / "iter2" / "stack_logits"
ITER2_RESULTS_PATH = BENCH_DIR / "iter2_results.json"
ITER3_MODEL_DIR = MODELS_DIR / "iter3"
ITER3_PREDS_DIR = ITER3_MODEL_DIR / "preds"
ITER3_RESULTS_PATH = BENCH_DIR / "iter3_results.json"

MIN_FREE_BYTES = 10 * 1024**3

# Continuous within-bin intervals whose midpoints match BIN_CENTERS exactly:
# bin 0 (<= 0.5, center 0.0) -> [-0.5, 0.5]; bins 1..18 -> BIN_EDGES[b:b+2]; bin 19 (>180.5, center 210.0) -> [180.5, 239.5]
MC_BIN_LO = np.array([-0.5] + [float(x) for x in BIN_EDGES[1:-1]], dtype=np.float32)
MC_BIN_HI = np.array([float(x) for x in BIN_EDGES[1:-1]] + [239.5], dtype=np.float32)

REQUIRED_ITER2_PREFIXES = (
    "train_oof",
    "val",
    "test",
    "knockon_slice_test",
    "transfers_test_A",
    "transfers_test_B",
    "sample_routes_test",
    "sample_routes_test_dep",
)


def check_disk_budget() -> float:
    free = shutil.disk_usage(ROOT).free
    free_gib = free / (1024**3)
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f"Free disk {free_gib:.2f} GiB < 10 GiB minimum budget")
    return free_gib


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _logit_np(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=1, keepdims=True)
    x_s = x - m
    return x_s - np.log(np.sum(np.exp(x_s), axis=1, keepdims=True))


# ---------------------------------------------------------------------------
# Iter-2 Prior Logit Loader (Strictly Aligned 1:1 with features_*.parquet)
# ---------------------------------------------------------------------------


def verify_iter2_stack_logits_ready(stack_dir: Path = ITER2_STACK_DIR) -> bool:
    for prefix in REQUIRED_ITER2_PREFIXES:
        if not (stack_dir / f"{prefix}_delay_logits.npy").exists():
            return False
        if not (stack_dir / f"{prefix}_cancel_logits.npy").exists():
            return False
    return True


def load_prior_pair(
    prefix: str,
    expected_rows: int,
    stack_dir: Path = ITER2_STACK_DIR,
    allow_dummy: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    dp = stack_dir / f"{prefix}_delay_logits.npy"
    cp = stack_dir / f"{prefix}_cancel_logits.npy"
    if dp.exists() and cp.exists():
        d_arr = np.load(dp).astype(np.float32)
        c_arr = np.load(cp).astype(np.float32).reshape(-1)
        if d_arr.shape != (expected_rows, NUM_BINS):
            raise AssertionError(f"{dp.name} shape {d_arr.shape} != {(expected_rows, NUM_BINS)}")
        if c_arr.shape != (expected_rows,):
            raise AssertionError(f"{cp.name} shape {c_arr.shape} != {(expected_rows,)}")
        if not (np.all(np.isfinite(d_arr)) and np.all(np.isfinite(c_arr))):
            raise AssertionError(f"{prefix} stack_logits contains NaN/Inf")
        return d_arr, c_arr

    if not allow_dummy:
        raise FileNotFoundError(
            f"Missing Iter-2 stack logits for '{prefix}' at {stack_dir}. "
            "Wait for train_iter2.py to finish exporting stack_logits/ before running full Iter 3 training."
        )

    rng = np.random.default_rng(seed)
    d_raw = rng.normal(loc=0.0, scale=0.25, size=(expected_rows, NUM_BINS)).astype(np.float64)
    d_raw[:, 0] += 0.8
    d_dummy = _log_softmax_np(d_raw).astype(np.float32)
    c_dummy = np.full((expected_rows,), -3.2, dtype=np.float32)
    return d_dummy, c_dummy


def load_store_with_priors(
    split_name: str,
    scaler: dict[str, Any],
    prior_prefix: str,
    suffix: str = "",
    include_targets: bool = False,
    stack_dir: Path = ITER2_STACK_DIR,
    allow_dummy: bool = False,
    seed: int = 42,
) -> SplitFeatureStore:
    n_rows = pq.ParquetFile(FEATURE_FILES[split_name]).metadata.num_rows
    p_delay, p_cancel = load_prior_pair(
        prior_prefix, n_rows, stack_dir=stack_dir, allow_dummy=allow_dummy, seed=seed
    )
    return prepare_split_feature_store(
        split_name=split_name,
        scaler=scaler,
        suffix=suffix,
        prior_logits=p_delay,
        prior_logit_cancel=p_cancel,
        include_targets=include_targets,
    )


# ---------------------------------------------------------------------------
# Val Transfer Hub Extraction & Gaussian-Copula Factor MC
# ---------------------------------------------------------------------------


def extract_val_transfer_pairs(
    cache_dir: Path = CACHE_DIR,
    min_transfer_min: float = 6.0,
) -> dict[str, np.ndarray]:
    """Extract all causal transfer_hub pairs from gnn_cache/val/ aligned to snapshots_val.parquet."""
    with (cache_dir / "cache_manifest.json").open("r", encoding="utf-8") as f:
        cm = json.load(f)

    snap_tbl = pq.read_table(
        SNAPSHOT_FILES["val"],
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


@torch.no_grad()
def compute_copula_transfer_probs_mc(
    pmf_a: np.ndarray,
    p_can_a: np.ndarray,
    L_a: np.ndarray,
    pmf_b: np.ndarray,
    p_can_b: np.ndarray,
    L_b: np.ndarray,
    sched_buf_min: np.ndarray,
    min_transfer_min: np.ndarray,
    device: torch.device | str = "mps",
    n_draws: int = 2000,
    chunk_size: int = 16384,
    seed: int = 42,
    rho_override: float | None = None,
) -> np.ndarray:
    """Vectorized Gaussian-Copula Factor MC transfer catch probability with antithetic variates.

    For each pair (A, B):
      rho_AB = clip(dot(L_A, L_B), -0.95, 0.95)
      (z_A, z_B) = (z_A, rho_AB * z_A + sqrt(1 - rho_AB^2) * eps), plus antithetic (-z_A, -z_B)
      u_A = Phi(z_A), u_B = Phi(z_B)
      Survival coupling: survived_e = u_e < (1 - p_can_e)
      Delay inversion: u_delay_e = u_e / (1 - p_can_e) -> piecewise-linear CDF inversion of pmf_e
      Catch: survived_A & survived_B & (sched_buf + D_B - D_A >= min_transfer)
    """
    assert n_draws >= 2 and n_draws % 2 == 0, "n_draws must be an even positive integer for antithetic variates"
    n = len(sched_buf_min)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    half_m = n_draws // 2
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    bin_lo = torch.tensor(MC_BIN_LO, dtype=torch.float32, device=dev)
    bin_w = torch.tensor(MC_BIN_HI - MC_BIN_LO, dtype=torch.float32, device=dev)

    out_p = np.empty(n, dtype=np.float64)

    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        bs = e - s

        pa = torch.from_numpy(np.array(pmf_a[s:e], dtype=np.float32, copy=True)).to(dev)
        pb = torch.from_numpy(np.array(pmf_b[s:e], dtype=np.float32, copy=True)).to(dev)
        pa = pa.clamp_min(0.0)
        pb = pb.clamp_min(0.0)
        pa = pa / pa.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pb = pb / pb.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        pca = torch.from_numpy(np.array(p_can_a[s:e], dtype=np.float32, copy=True)).to(dev).clamp(0.0, 1.0 - 1e-6)
        pcb = torch.from_numpy(np.array(p_can_b[s:e], dtype=np.float32, copy=True)).to(dev).clamp(0.0, 1.0 - 1e-6)
        surv_a_thr = (1.0 - pca).unsqueeze(1)  # [B, 1]
        surv_b_thr = (1.0 - pcb).unsqueeze(1)  # [B, 1]

        if rho_override is None:
            la = torch.from_numpy(np.array(L_a[s:e], dtype=np.float32, copy=True)).to(dev)
            lb = torch.from_numpy(np.array(L_b[s:e], dtype=np.float32, copy=True)).to(dev)
            rho = (la * lb).sum(dim=-1).clamp(-0.95, 0.95)
        else:
            rho = torch.full((bs,), float(rho_override), dtype=torch.float32, device=dev)

        omr2_sqrt = torch.sqrt((1.0 - rho * rho).clamp_min(1e-4)).unsqueeze(1)
        rho_col = rho.unsqueeze(1)

        z1_half = torch.randn((bs, half_m), dtype=torch.float32, device=dev, generator=gen)
        eps_half = torch.randn((bs, half_m), dtype=torch.float32, device=dev, generator=gen)
        z2_half = rho_col * z1_half + omr2_sqrt * eps_half

        z1 = torch.cat([z1_half, -z1_half], dim=1)
        z2 = torch.cat([z2_half, -z2_half], dim=1)

        u1 = (0.5 * (1.0 + torch.erf(z1 * inv_sqrt2))).clamp(1e-6, 1.0 - 1e-6)
        u2 = (0.5 * (1.0 + torch.erf(z2 * inv_sqrt2))).clamp(1e-6, 1.0 - 1e-6)

        surv = (u1 < surv_a_thr) & (u2 < surv_b_thr)

        ud1 = (u1 / surv_a_thr.clamp_min(1e-6)).clamp(1e-6, 1.0 - 1e-6)
        ud2 = (u2 / surv_b_thr.clamp_min(1e-6)).clamp(1e-6, 1.0 - 1e-6)

        cdf_a = torch.cumsum(pa, dim=-1)
        cdf_a[:, -1] = 1.0
        cdf_a_lo = torch.cat([torch.zeros_like(cdf_a[:, :1]), cdf_a[:, :-1]], dim=-1)

        cdf_b = torch.cumsum(pb, dim=-1)
        cdf_b[:, -1] = 1.0
        cdf_b_lo = torch.cat([torch.zeros_like(cdf_b[:, :1]), cdf_b[:, :-1]], dim=-1)

        ba = torch.searchsorted(cdf_a, ud1, right=True).clamp(0, NUM_BINS - 1)
        bb = torch.searchsorted(cdf_b, ud2, right=True).clamp(0, NUM_BINS - 1)

        fa = ((ud1 - cdf_a_lo.gather(1, ba)) / pa.gather(1, ba).clamp_min(1e-7)).clamp(0.0, 1.0)
        fb = ((ud2 - cdf_b_lo.gather(1, bb)) / pb.gather(1, bb).clamp_min(1e-7)).clamp(0.0, 1.0)

        da = bin_lo[ba] + fa * bin_w[ba]
        db = bin_lo[bb] + fb * bin_w[bb]

        buf_t = torch.from_numpy(np.array(sched_buf_min[s:e], dtype=np.float32, copy=True)).to(dev).unsqueeze(1)
        mtr_t = torch.from_numpy(np.array(min_transfer_min[s:e], dtype=np.float32, copy=True)).to(dev).unsqueeze(1)
        caught = surv & ((buf_t + db - da) >= mtr_t)
        out_p[s:e] = caught.float().mean(dim=1).cpu().numpy()

    return np.clip(out_p, 0.0, 1.0)


@torch.no_grad()
def compute_indep_pmf_transfer_probs_fast(
    pmf_a: np.ndarray,
    p_can_a: np.ndarray,
    pmf_b: np.ndarray,
    p_can_b: np.ndarray,
    sched_buf_min: np.ndarray,
    min_transfer_min: np.ndarray,
    chunk_size: int = 50_000,
) -> np.ndarray:
    """Exact independent PMF convolution matching eval_harness.compute_transfer_catch_probs."""
    n = len(sched_buf_min)
    c = BIN_CENTERS
    diff_grid = c[None, :] - c[:, None]
    p_surv = (1.0 - np.asarray(p_can_a, dtype=np.float64)) * (1.0 - np.asarray(p_can_b, dtype=np.float64))
    buf = np.asarray(sched_buf_min, dtype=np.float64)
    mtr = np.asarray(min_transfer_min, dtype=np.float64)
    p_delay_ok = np.empty(n, dtype=np.float64)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        pa = np.asarray(pmf_a[s:e], dtype=np.float64)
        pb = np.asarray(pmf_b[s:e], dtype=np.float64)
        thr = (mtr[s:e] - buf[s:e])[:, None, None]
        ok = (diff_grid[None, :, :] >= thr).astype(np.float64)
        p_delay_ok[s:e] = np.einsum("ni,nij,nj->n", pa, ok, pb, optimize=True)
    return np.clip(p_surv * p_delay_ok, 0.0, 1.0)


@torch.no_grad()
def evaluate_sample_routes_copula(
    sr_df: Any,
    pmf_arr: np.ndarray,
    p_can_arr: np.ndarray,
    L_arr: np.ndarray,
    pmf_dep: np.ndarray,
    p_can_dep: np.ndarray,
    L_dep: np.ndarray,
    device: torch.device | str = "mps",
    n_draws: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate 16-factor joint scenario MC across all 432 itineraries in sample_routes_test.

    Computes both:
      1. Per-transfer copula P(catch) plugged into eval_harness's itinerary product (``1 - prod(p_leg_catch)``)
      2. Full joint 16-factor itinerary MC P(missed_connection) over multi-leg shared factors f_m ~ N(0, I_16)
    """
    dev = torch.device(device)
    n_rows = len(sr_df)
    has_tr = sr_df["transfer_sched_buf_min"].notna().to_numpy()
    idx_a = np.where(has_tr)[0]
    idx_b = idx_a + 1
    assert np.all(sr_df["itinerary_id"].to_numpy()[idx_a] == sr_df["itinerary_id"].to_numpy()[idx_b])

    buf_tr = sr_df["transfer_sched_buf_min"].to_numpy(dtype=np.float32)[idx_a]
    mtr_tr = np.full(len(idx_a), 6.0, dtype=np.float32)

    # 1. Pairwise copula P(catch) for each leg-to-leg transfer
    p_leg_catch = np.ones(n_rows, dtype=np.float64)
    if len(idx_a) > 0:
        p_leg_catch[idx_a] = compute_copula_transfer_probs_mc(
            pmf_arr[idx_a],
            p_can_arr[idx_a],
            L_arr[idx_a],
            pmf_dep[idx_b],
            p_can_dep[idx_b],
            L_dep[idx_b],
            buf_tr,
            mtr_tr,
            device=dev,
            n_draws=n_draws,
            chunk_size=max(256, len(idx_a)),
            seed=seed,
        )

    # 2. Full 16-factor joint itinerary MC across all leg endpoints (antithetic f_m ~ N(0, I_16))
    half_m = n_draws // 2
    factor_dim = int(L_arr.shape[1])
    gen = torch.Generator(device=dev).manual_seed(seed + 7)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    bin_lo = torch.tensor(MC_BIN_LO, dtype=torch.float32, device=dev)
    bin_w = torch.tensor(MC_BIN_HI - MC_BIN_LO, dtype=torch.float32, device=dev)

    def _sim_endpoints(pmf_np: np.ndarray, pcan_np: np.ndarray, L_np: np.ndarray, f_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        l_t = torch.from_numpy(np.asarray(L_np, dtype=np.float32)).to(dev)
        p_t = torch.from_numpy(np.asarray(pmf_np, dtype=np.float32)).to(dev).clamp_min(0.0)
        p_t = p_t / p_t.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pc_t = torch.from_numpy(np.asarray(pcan_np, dtype=np.float32)).to(dev).clamp(0.0, 1.0 - 1e-6)
        surv_thr = (1.0 - pc_t).unsqueeze(1)

        l_sq = (l_t * l_t).sum(dim=-1, keepdim=True).clamp(max=0.98 * 0.98)
        idio_std = torch.sqrt((1.0 - l_sq).clamp_min(1e-4))
        eps_half = torch.randn((len(pmf_np), half_m), dtype=torch.float32, device=dev, generator=gen)
        eps = torch.cat([eps_half, -eps_half], dim=1)
        z = (l_t @ f_t) + idio_std * eps
        u = (0.5 * (1.0 + torch.erf(z * inv_sqrt2))).clamp(1e-6, 1.0 - 1e-6)
        surv = u < surv_thr
        ud = (u / surv_thr.clamp_min(1e-6)).clamp(1e-6, 1.0 - 1e-6)
        cdf = torch.cumsum(p_t, dim=-1)
        cdf[:, -1] = 1.0
        cdf_lo = torch.cat([torch.zeros_like(cdf[:, :1]), cdf[:, :-1]], dim=-1)
        b = torch.searchsorted(cdf, ud, right=True).clamp(0, NUM_BINS - 1)
        frac = ((ud - cdf_lo.gather(1, b)) / p_t.gather(1, b).clamp_min(1e-7)).clamp(0.0, 1.0)
        d = bin_lo[b] + frac * bin_w[b]
        return surv, d

    f_half = torch.randn((factor_dim, half_m), dtype=torch.float32, device=dev, generator=gen)
    f_all = torch.cat([f_half, -f_half], dim=1)  # [16, M]

    surv_arr_tr, d_arr_tr = _sim_endpoints(pmf_arr[idx_a], p_can_arr[idx_a], L_arr[idx_a], f_all)
    surv_dep_tr, d_dep_tr = _sim_endpoints(pmf_dep[idx_b], p_can_dep[idx_b], L_dep[idx_b], f_all)
    buf_t = torch.from_numpy(np.array(buf_tr, dtype=np.float32, copy=True)).to(dev).unsqueeze(1)
    mtr_t = torch.from_numpy(np.array(mtr_tr, dtype=np.float32, copy=True)).to(dev).unsqueeze(1)
    caught_tr_draws = (surv_arr_tr & surv_dep_tr & ((buf_t + d_dep_tr - d_arr_tr) >= mtr_t)).cpu().numpy()

    # Map idx_a -> row in caught_tr_draws
    tr_row_to_draw_idx = {int(r): i for i, r in enumerate(idx_a)}

    arr_bundle = make_pmf_bundle(pmf_arr, p_can_arr, centers=BIN_CENTERS)
    arr_summ = compute_bundle_summaries(arr_bundle)

    itin_ids = sr_df["itinerary_id"].to_numpy()
    corridors = sr_df["corridor_name"].to_numpy()
    n_legs_arr = sr_df["n_legs"].to_numpy()
    sched_dur = sr_df["itinerary_sched_dur_min"].to_numpy(dtype=np.float64)
    act_dur = sr_df["itinerary_actual_dur_min"].to_numpy(dtype=np.float64)
    missed_conn = sr_df["itinerary_missed_connection"].to_numpy(dtype=np.float64)
    any_can = sr_df["itinerary_any_canceled"].to_numpy(dtype=np.float64)

    _, start_idx = np.unique(itin_ids, return_index=True)
    start_idx = np.sort(start_idx)
    end_idx = np.append(start_idx[1:], n_rows)

    itin_rows = []
    for s, e in zip(start_idx, end_idx):
        last = e - 1
        p_all_caught_prod = float(np.prod(p_leg_catch[s:e]))
        p_miss_prod = 1.0 - p_all_caught_prod

        # Joint multi-transfer draw check under shared f_m
        draw_indices = [tr_row_to_draw_idx[r] for r in range(s, e) if r in tr_row_to_draw_idx]
        if draw_indices:
            all_ok_draws = np.all(caught_tr_draws[draw_indices], axis=0)
            p_miss_joint = 1.0 - float(np.mean(all_ok_draws))
        else:
            p_miss_joint = 0.0

        sd = float(sched_dur[last])
        pred_dur = sd + float(arr_summ["mean"][last])
        pred_q10 = sd + float(arr_summ["q10"][last])
        pred_q90 = sd + float(arr_summ["q90"][last])
        pred_q05 = sd + float(arr_summ["q05"][last])
        pred_q95 = sd + float(arr_summ["q95"][last])
        ad = float(act_dur[last]) if not np.isnan(act_dur[last]) else np.nan
        if not np.isnan(ad):
            last_delay_act = ad - sd
            sb = make_pmf_bundle(pmf_arr[last : last + 1], p_can_arr[last : last + 1], centers=BIN_CENTERS)
            crps_d = float(
                compute_crps_vector(sb, np.array([last_delay_act]), np.array([arr_summ["spread"][last]]))[0]
            )
        else:
            crps_d = np.nan

        itin_rows.append(
            {
                "itinerary_id": str(itin_ids[last]),
                "corridor_name": str(corridors[last]),
                "n_legs": int(n_legs_arr[last]),
                "sched_dur_min": sd,
                "actual_dur_min": ad,
                "pred_dur_min": pred_dur,
                "pred_q10_dur_min": pred_q10,
                "pred_q90_dur_min": pred_q90,
                "pred_q05_dur_min": pred_q05,
                "pred_q95_dur_min": pred_q95,
                "crps_dur_min": crps_d,
                "missed_conn_actual": float(missed_conn[last]),
                "missed_conn_pred": p_miss_prod,
                "missed_conn_pred_joint": p_miss_joint,
                "any_canceled": float(any_can[last]),
            }
        )

    import pandas as pd

    idf = pd.DataFrame(itin_rows)
    comp = idf[idf["actual_dur_min"].notna()]
    ml = idf[idf["n_legs"] > 1]

    metrics = {
        "n_itineraries": int(len(idf)),
        "n_completed_with_duration": int(len(comp)),
        "e2e_dur_mae_min": round(float(np.mean(np.abs(comp["pred_dur_min"] - comp["actual_dur_min"]))), 4),
        "e2e_dur_bias_min": round(float(np.mean(comp["pred_dur_min"] - comp["actual_dur_min"])), 4),
        "e2e_dur_crps_min": round(float(np.mean(comp["crps_dur_min"])), 4),
        "e2e_dur_cov_le_q90": round(float(np.mean(comp["actual_dur_min"] <= comp["pred_q90_dur_min"])), 4),
        "missed_conn_brier_all432": round(float(np.mean((idf["missed_conn_pred"] - idf["missed_conn_actual"]) ** 2)), 5),
        "missed_conn_auc_all432": round(
            roc_auc_score_fast(idf["missed_conn_actual"].to_numpy(), idf["missed_conn_pred"].to_numpy()), 4
        ),
        "n_multileg": int(len(ml)),
        "missed_conn_actual_rate_multileg": round(float(ml["missed_conn_actual"].mean()), 4),
        "missed_conn_pred_rate_multileg": round(float(ml["missed_conn_pred"].mean()), 4),
        "missed_conn_brier_multileg": round(float(np.mean((ml["missed_conn_pred"] - ml["missed_conn_actual"]) ** 2)), 5),
        "missed_conn_auc_multileg": round(
            roc_auc_score_fast(ml["missed_conn_actual"].to_numpy(), ml["missed_conn_pred"].to_numpy()), 4
        ),
        "joint_itinerary_mc": {
            "missed_conn_brier_all432": round(
                float(np.mean((idf["missed_conn_pred_joint"] - idf["missed_conn_actual"]) ** 2)), 5
            ),
            "missed_conn_auc_all432": round(
                roc_auc_score_fast(idf["missed_conn_actual"].to_numpy(), idf["missed_conn_pred_joint"].to_numpy()), 4
            ),
            "missed_conn_pred_rate_multileg": round(float(ml["missed_conn_pred_joint"].mean()), 4),
            "missed_conn_brier_multileg": round(
                float(np.mean((ml["missed_conn_pred_joint"] - ml["missed_conn_actual"]) ** 2)), 5
            ),
            "missed_conn_auc_multileg": round(
                roc_auc_score_fast(ml["missed_conn_actual"].to_numpy(), ml["missed_conn_pred_joint"].to_numpy()), 4
            ),
        },
    }
    return {"metrics": metrics, "p_leg_catch": p_leg_catch, "per_itinerary": idf}


# ---------------------------------------------------------------------------
# Val Calibration: Horizon-Gated Delay Blend + Temperature + Cancel Calibrator
# ---------------------------------------------------------------------------


def _eval_pmf_summary(pmf_nc: np.ndarray, y_delay_nc: np.ndarray, y_bin_nc: np.ndarray) -> dict[str, float]:
    crps = compute_pmf_crps(pmf_nc, y_delay_nc)
    ll = compute_pmf_logloss(pmf_nc, y_bin_nc)
    mean_d = pmf_nc @ BIN_CENTERS
    mae = float(np.mean(np.abs(mean_d - y_delay_nc)))
    p_gt6 = pmf_nc[:, 6:].sum(axis=1)
    p_gt15 = pmf_nc[:, 9:].sum(axis=1)
    br6 = float(np.mean((p_gt6 - (y_delay_nc > 6.0)) ** 2))
    br15 = float(np.mean((p_gt15 - (y_delay_nc > 15.0)) ** 2))
    cdf = np.cumsum(pmf_nc, axis=1)
    cdf[:, -1] = 1.0
    q90 = BIN_CENTERS[np.argmax(cdf >= 0.90, axis=1)]
    cov90 = float(np.mean(y_delay_nc <= q90))
    return {
        "crps_min": round(crps, 5),
        "mae_min": round(mae, 5),
        "logloss": round(ll, 5),
        "brier_gt6": round(br6, 5),
        "brier_gt15": round(br15, 5),
        "cov_le_q90": round(cov90, 4),
    }


def _horizon_bucket_indices(h_arr_min: np.ndarray) -> np.ndarray:
    """Map h_arr_min to [0: 15m (<30), 1: 45m (<65), 2: 90m (<130), 3: 180m (>=130)]."""
    h = np.asarray(h_arr_min, dtype=np.float32)
    b = np.full(len(h), 3, dtype=np.int8)
    b[h < 130.0] = 2
    b[h < 65.0] = 1
    b[h < 30.0] = 0
    return b


def apply_delay_blend_and_temp(
    gnn_logits: np.ndarray,
    prior_logits: np.ndarray,
    h_arr_min: np.ndarray,
    blend_cfg: dict[str, Any],
    temperature: float,
) -> np.ndarray:
    """Blend normalized GNN log-probs with Iter-2 prior log-probs using Val-selected alpha(h) -> scaled logits."""
    gnn_lp = _log_softmax_np(gnn_logits)
    prior_lp = _log_softmax_np(prior_logits)
    mode = blend_cfg["mode"]
    if mode == "pure_gnn":
        blended = gnn_lp
    elif mode == "global":
        a = float(blend_cfg["alpha"])
        blended = (1.0 - a) * prior_lp + a * gnn_lp
    else:  # horizon_gated
        hb = _horizon_bucket_indices(h_arr_min)
        alphas = np.array([float(blend_cfg["alphas_by_bucket"][k]) for k in HORIZON_BUCKETS], dtype=np.float64)
        a_row = alphas[hb][:, None]
        blended = (1.0 - a_row) * prior_lp + a_row * gnn_lp

    return _log_softmax_np(blended / max(1e-4, float(temperature))).astype(np.float32)


def tune_val_delay_gating_and_temp(
    gnn_logits_val: np.ndarray,
    prior_logits_val: np.ndarray,
    h_arr_val: np.ndarray,
    y_delay_val: np.ndarray,
    y_canceled_val: np.ndarray,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Strictly on Val: compare pure GNN (alpha=1.0), global alpha blend, and horizon-gated alpha(h) + T."""
    nc = np.asarray(y_canceled_val) == 0
    gnn_lp_nc = _log_softmax_np(gnn_logits_val[nc])
    prior_lp_nc = _log_softmax_np(prior_logits_val[nc])
    y_d_nc = np.asarray(y_delay_val[nc], dtype=np.float64)
    y_b_nc = delay_to_bin(y_d_nc)
    hb_nc = _horizon_bucket_indices(h_arr_val[nc])

    # 1. Pure GNN (alpha = 1.0)
    t_pure, info_pure = tune_pmf_temperature(gnn_lp_nc, y_d_nc, np.zeros(len(y_d_nc)), is_logits=True)
    pmf_pure = apply_temperature_to_logits(gnn_lp_nc, t_pure)
    m_pure = _eval_pmf_summary(pmf_pure, y_d_nc, y_b_nc)

    # 2. Pure Prior (alpha = 0.0, for diagnostic comparison)
    pmf_prior = apply_temperature_to_logits(prior_lp_nc, 1.0)
    m_prior = _eval_pmf_summary(pmf_prior, y_d_nc, y_b_nc)

    # 3. Global alpha sweep on Val
    best_global_alpha = 1.0
    best_global_t = t_pure
    best_global_crps = m_pure["crps_min"]
    global_hist = []
    for alpha in (1.0, 0.85, 0.70, 0.50, 0.30, 0.0):
        bl = (1.0 - alpha) * prior_lp_nc + alpha * gnn_lp_nc
        t_a, info_a = tune_pmf_temperature(bl, y_d_nc, np.zeros(len(y_d_nc)), is_logits=True, sample_cap=300_000)
        pmf_a = apply_temperature_to_logits(bl, t_a)
        c_a = compute_pmf_crps(pmf_a, y_d_nc)
        global_hist.append({"alpha": alpha, "T": round(t_a, 4), "val_crps": round(c_a, 5)})
        if c_a < best_global_crps - 1e-5:
            best_global_crps = c_a
            best_global_alpha = alpha
            best_global_t = t_a

    # 4. Horizon-gated alpha(h) sweep on Val (per bucket independently at T=1.0, then tune global T)
    gated_alphas: dict[str, float] = {}
    for b_idx, b_name in enumerate(HORIZON_BUCKETS):
        bm = hb_nc == b_idx
        if not np.any(bm):
            gated_alphas[b_name] = 1.0
            continue
        best_a_b = 1.0
        best_c_b = 999.0
        for a in (1.0, 0.75, 0.50, 0.25, 0.0):
            bl_b = (1.0 - a) * prior_lp_nc[bm] + a * gnn_lp_nc[bm]
            c_b = compute_pmf_crps(apply_temperature_to_logits(bl_b, 1.0), y_d_nc[bm])
            if c_b < best_c_b - 1e-5:
                best_c_b = c_b
                best_a_b = a
        gated_alphas[b_name] = best_a_b

    a_row_nc = np.array([gated_alphas[HORIZON_BUCKETS[i]] for i in hb_nc], dtype=np.float64)[:, None]
    bl_gated = (1.0 - a_row_nc) * prior_lp_nc + a_row_nc * gnn_lp_nc
    t_gated, info_gated = tune_pmf_temperature(bl_gated, y_d_nc, np.zeros(len(y_d_nc)), is_logits=True)
    pmf_gated = apply_temperature_to_logits(bl_gated, t_gated)
    m_gated = _eval_pmf_summary(pmf_gated, y_d_nc, y_b_nc)

    # Pick strictly lowest Val CRPS, defaulting to pure_gnn unless improvement >= 1e-5
    selected_cfg: dict[str, Any] = {"mode": "pure_gnn", "alpha": 1.0}
    selected_t = float(t_pure)
    selected_metrics = m_pure
    selected_crps = m_pure["crps_min"]

    if best_global_crps < selected_crps - 1e-5 and best_global_alpha != 1.0:
        selected_cfg = {"mode": "global", "alpha": float(best_global_alpha)}
        selected_t = float(best_global_t)
        bl_g = (1.0 - best_global_alpha) * prior_lp_nc + best_global_alpha * gnn_lp_nc
        selected_metrics = _eval_pmf_summary(apply_temperature_to_logits(bl_g, selected_t), y_d_nc, y_b_nc)
        selected_crps = selected_metrics["crps_min"]

    if m_gated["crps_min"] < selected_crps - 1e-5:
        selected_cfg = {"mode": "horizon_gated", "alphas_by_bucket": gated_alphas}
        selected_t = float(t_gated)
        selected_metrics = m_gated
        selected_crps = m_gated["crps_min"]

    report = {
        "prior_only_val": m_prior,
        "pure_gnn_val": {**m_pure, "T": round(float(t_pure), 4)},
        "global_alpha_sweep": global_hist,
        "horizon_gated_val": {**m_gated, "T": round(float(t_gated), 4), "alphas": gated_alphas},
        "gnn_lift_vs_iter2_prior": {
            "pure_gnn_crps_delta": round(m_pure["crps_min"] - m_prior["crps_min"], 5),
            "horizon_gated_crps_delta": round(m_gated["crps_min"] - m_prior["crps_min"], 5),
            "selected_crps_delta": round(selected_metrics["crps_min"] - m_prior["crps_min"], 5),
            "pure_gnn_logloss_delta": round(m_pure["logloss"] - m_prior["logloss"], 5),
            "horizon_gated_logloss_delta": round(m_gated["logloss"] - m_prior["logloss"], 5),
        },
        "selected_cfg": selected_cfg,
        "selected_T": round(selected_t, 4),
        "selected_val_metrics": selected_metrics,
    }
    return selected_cfg, selected_t, report


def _fit_best_cancel_calibrator(
    p_val_raw: np.ndarray,
    y_val_can: np.ndarray,
    val_groups: np.ndarray | None = None,
) -> tuple[str, Any, dict[str, Any]]:
    x_logit = _logit_np(p_val_raw)[:, None]
    if val_groups is not None and len(np.unique(val_groups)) >= 3:
        n_groups = len(np.unique(val_groups))
        splitter = list(GroupKFold(n_splits=min(5, n_groups)).split(x_logit, y_val_can, groups=val_groups))
        cv_mode = f"GroupKFold(service_date, k={min(5, n_groups)})"
    else:
        splitter = list(KFold(n_splits=5, shuffle=True, random_state=42).split(x_logit))
        cv_mode = "KFold(k=5)"

    oof_platt = np.empty_like(p_val_raw)
    oof_iso = np.empty_like(p_val_raw)
    for tr_idx, va_idx in splitter:
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
        lr.fit(x_logit[tr_idx], y_val_can[tr_idx])
        oof_platt[va_idx] = lr.predict_proba(x_logit[va_idx])[:, 1]

        iso = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
        iso.fit(p_val_raw[tr_idx], y_val_can[tr_idx])
        oof_iso[va_idx] = iso.predict(p_val_raw[va_idx])

    candidates = {"raw": p_val_raw, "platt": oof_platt, "isotonic": oof_iso}
    metrics_by_method: dict[str, dict[str, float]] = {}
    for mname, probs in candidates.items():
        metrics_by_method[mname] = {
            "brier": round(float(brier_score_loss(y_val_can, probs)), 6),
            "logloss": round(float(log_loss(y_val_can, np.clip(probs, 1e-6, 1.0 - 1e-6))), 6),
            "ece_10bin": round(ece_10bin(y_val_can, probs), 6),
            "roc_auc": round(float(roc_auc_score(y_val_can, probs)), 5),
        }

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
        calibrator: Any = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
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
        return np.clip(calibrator.predict_proba(_logit_np(p_raw)[:, None])[:, 1], 1e-6, 1.0 - 1e-6)
    if method == "isotonic" and calibrator is not None:
        return np.clip(calibrator.predict(p_raw), 1e-6, 1.0 - 1e-6)
    return np.clip(p_raw, 1e-6, 1.0 - 1e-6)


def tune_val_cancel_blend_and_cal(
    gnn_lcan_val: np.ndarray,
    prior_lcan_val: np.ndarray,
    y_can_val: np.ndarray,
    val_dates: np.ndarray | None,
) -> tuple[float, str, Any, dict[str, Any]]:
    """Select optimal alpha_cancel on Val and fit GroupKFold(service_date) calibrator."""
    y_i = np.asarray(y_can_val, dtype=np.int32)
    best_alpha = 1.0
    best_brier = 999.0
    sweep = []
    for a in (1.0, 0.75, 0.50, 0.25, 0.0):
        l_mix = (1.0 - a) * prior_lcan_val + a * gnn_lcan_val
        p_mix = _sigmoid_np(l_mix)
        br = float(brier_score_loss(y_i, p_mix))
        sweep.append({"alpha_cancel": a, "raw_brier": round(br, 6)})
        if br < best_brier - 1e-6:
            best_brier = br
            best_alpha = a

    p_raw_best = _sigmoid_np((1.0 - best_alpha) * prior_lcan_val + best_alpha * gnn_lcan_val)
    method, calibrator, cal_info = _fit_best_cancel_calibrator(p_raw_best, y_i, val_groups=val_dates)
    p_cal = _apply_cancel_calibrator(p_raw_best, method, calibrator)
    return best_alpha, method, calibrator, {
        "alpha_cancel_sweep": sweep,
        "selected_alpha_cancel": best_alpha,
        "cancel_brier": round(float(brier_score_loss(y_i, p_cal)), 6),
        "cancel_roc_auc": round(float(roc_auc_score(y_i, p_cal)), 5),
        "cancel_ece_10bin": round(ece_10bin(y_i, p_cal), 6),
        **cal_info,
    }


# ---------------------------------------------------------------------------
# Validation Evaluation Helper (Marginal CRPS + Val Transfer Brier)
# ---------------------------------------------------------------------------


def evaluate_val_checkpoint(
    model: HetSTGATv2,
    store_val: SplitFeatureStore,
    val_tr_pairs: dict[str, np.ndarray],
    device: torch.device,
    cache_dir: Path = CACHE_DIR,
    snaps_per_batch: int = 4,
    mc_draws: int = 1000,
) -> dict[str, Any]:
    t0 = time.time()
    preds = predict_split_from_cache(
        model, "val", store_val, device=device, cache_dir=cache_dir, snaps_per_batch=snaps_per_batch, temperature=1.0
    )
    assert store_val.y_delay is not None and store_val.y_canceled is not None and store_val.y_bin is not None
    y_d = store_val.y_delay.numpy()
    y_b = store_val.y_bin.numpy()
    y_c = store_val.y_canceled.numpy()
    nc = y_c < 0.5

    pmf = preds["pmf"]
    p_can = preds["p_cancel"]
    L = preds["L"]

    val_crps = compute_pmf_crps(pmf[nc], y_d[nc])
    val_ll = compute_pmf_logloss(pmf[nc], y_b[nc])
    val_can_br = float(np.mean((p_can - y_c) ** 2))

    u = val_tr_pairs["u_row"]
    v = val_tr_pairs["v_row"]
    p_tr_indep = compute_indep_pmf_transfer_probs_fast(
        pmf[u], p_can[u], pmf[v], p_can[v], val_tr_pairs["sched_buf"], val_tr_pairs["min_tr"]
    )
    p_tr_copula = compute_copula_transfer_probs_mc(
        pmf[u], p_can[u], L[u], pmf[v], p_can[v], L[v],
        val_tr_pairs["sched_buf"], val_tr_pairs["min_tr"],
        device=device, n_draws=mc_draws, chunk_size=16384, seed=42,
    )
    yt = val_tr_pairs["caught"]
    tr_br_indep = float(np.mean((p_tr_indep - yt) ** 2))
    tr_br_cop = float(np.mean((p_tr_copula - yt) ** 2))
    tr_auc_cop = roc_auc_score_fast(yt, p_tr_copula)

    # Combined checkpoint score: Val CRPS + 10 * Val Transfer Brier (0.001 Brier == 0.01 min CRPS)
    sel_score = val_crps + 10.0 * tr_br_cop
    return {
        "val_crps": round(val_crps, 5),
        "val_logloss": round(val_ll, 5),
        "val_cancel_brier": round(val_can_br, 6),
        "val_tr_brier_indep": round(tr_br_indep, 6),
        "val_tr_brier_copula": round(tr_br_cop, 6),
        "val_tr_auc_copula": round(tr_auc_cop, 5),
        "sel_score": round(sel_score, 6),
        "eval_seconds": round(time.time() - t0, 2),
        "preds": preds,
    }


# ---------------------------------------------------------------------------
# Targeted Diagnostics (Modes 1, 2, 3 from Iter-1 SHAP Audit)
# ---------------------------------------------------------------------------


def verify_edge_type_gradients(model: HetSTGATv2) -> dict[str, dict[str, float]]:
    """Verify non-zero gradient norms for every GATv2 edge type (especially overtaking_conflict & umlauf)."""
    from pipeline.models.het_st_gat import EDGE_TYPES

    grad_report: dict[str, dict[str, float]] = {}
    for et in EDGE_TYPES:
        norms: list[float] = []
        for blk in model.blocks:
            for mod_dict in (blk.q_proj, blk.k_proj, blk.v_proj, blk.e_proj, blk.o_proj):
                for p in mod_dict[et].parameters():
                    if p.grad is not None:
                        norms.append(float(p.grad.detach().norm().item()))
            av = blk.attn_vec[et]
            if av.grad is not None:
                norms.append(float(av.grad.detach().norm().item()))
        grad_report[et] = {
            "n_grad_tensors": len(norms),
            "sum_grad_norm": round(sum(norms), 6),
            "max_grad_norm": round(max(norms) if norms else 0.0, 6),
        }
    return grad_report


@torch.no_grad()
def inspect_edge_type_gates(
    model: HetSTGATv2,
    split_name: str,
    store: SplitFeatureStore,
    device: torch.device,
    cache_dir: Path = CACHE_DIR,
    n_snaps_sample: int = 8,
) -> dict[str, Any]:
    """Measure mean type_gate softmax weights per layer over a sample of cached snapshots."""
    from pipeline.models.het_st_gat import EDGE_TYPES

    model.eval()
    with (cache_dir / "cache_manifest.json").open("r", encoding="utf-8") as f:
        cm = json.load(f)
    ch = torch.load(cache_dir / cm["splits"][split_name]["chunks"][0]["file"], map_location="cpu", weights_only=True)
    snaps = list(range(min(n_snaps_sample, int(ch["n_snaps"]))))
    batch = collate_snapshot_batch(ch, snaps, store, device=device)

    gate_means: list[list[float]] = []
    hooks = []

    def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        probs = F.softmax(out, dim=-1).mean(dim=0).detach().cpu().numpy().tolist()
        gate_means.append([round(float(x), 4) for x in probs])

    for blk in model.blocks:
        hooks.append(blk.type_gate.register_forward_hook(_hook))
    try:
        _ = model(
            batch["x_num"], batch["x_mask"], batch["x_cat"], batch["h_arr_min"],
            batch["edge_index"], batch["edge_attr"], batch["prior_logits"], batch["prior_logit_cancel"],
        )
    finally:
        for h in hooks:
            h.remove()

    return {
        "split": split_name,
        "edge_types": list(EDGE_TYPES),
        "layer_mean_gates": {f"layer_{i}": g for i, g in enumerate(gate_means)},
    }


def compute_targeted_mode_diagnostics(
    eval_ds: Any,
    pmf_test: np.ndarray,
    pmf_sr_arr: np.ndarray,
    indep_payload: dict[str, Any],
    cop_tr_res: dict[str, Any],
    edge_grad_report: dict[str, dict[str, float]],
    edge_gate_report: dict[str, Any],
) -> dict[str, Any]:
    """Compute Mode 1 (tail-bin / h>210m / LD), Mode 2 (knockon conflicts), Mode 3 (short_buffer<=16m) metrics."""
    # Mode 1: Tail-bin overfitting check (eb_std_delay >= 25 on test; h_arr_min > 210m on sample_routes_test; 1-leg & LD)
    df_test = eval_ds.snapshots_test
    eb_std_test = pq.read_table(FEATURE_FILES["test"], columns=["eb_std_delay"])["eb_std_delay"].to_numpy(
        zero_copy_only=False
    ).astype(np.float32)
    y_can_test = df_test["y_canceled"].to_numpy() == 0
    y_d_test = df_test["y_delay_min"].fillna(0.0).to_numpy(dtype=np.float64)
    mean_test = pmf_test @ BIN_CENTERS
    tail_mass_test = pmf_test[:, 17:].sum(axis=1)  # bins 17, 18, 19 (>= 120.5m)

    m_eb25 = y_can_test & (eb_std_test >= 25.0)
    eb25_stats = {
        "n_rows": int(m_eb25.sum()),
        "actual_mean_min": round(float(np.mean(y_d_test[m_eb25])), 3) if np.any(m_eb25) else None,
        "pred_mean_min": round(float(np.mean(mean_test[m_eb25])), 3) if np.any(m_eb25) else None,
        "bias_min": round(float(np.mean(mean_test[m_eb25] - y_d_test[m_eb25])), 3) if np.any(m_eb25) else None,
        "mae_min": round(float(np.mean(np.abs(mean_test[m_eb25] - y_d_test[m_eb25]))), 3) if np.any(m_eb25) else None,
        "mean_tail_mass_ge120m": round(float(np.mean(tail_mass_test[m_eb25])), 5) if np.any(m_eb25) else None,
    }

    df_sr = eval_ds.sample_routes_test
    sr_nc = df_sr["y_arr_canceled"].to_numpy() == 0
    sr_h_gt210 = sr_nc & (df_sr["h_arr_min"].to_numpy(dtype=np.float32) > 210.0)
    sr_y = df_sr["y_arr_delay_min"].fillna(0.0).to_numpy(dtype=np.float64)
    sr_pred_mean = pmf_sr_arr @ BIN_CENTERS
    sr_tail18 = pmf_sr_arr[:, 18]
    sr_tail17p = pmf_sr_arr[:, 17:].sum(axis=1)
    sr_gt210_stats = {
        "n_legs": int(sr_h_gt210.sum()),
        "actual_mean_min": round(float(np.mean(sr_y[sr_h_gt210])), 3) if np.any(sr_h_gt210) else None,
        "pred_mean_min": round(float(np.mean(sr_pred_mean[sr_h_gt210])), 3) if np.any(sr_h_gt210) else None,
        "bias_min": round(float(np.mean(sr_pred_mean[sr_h_gt210] - sr_y[sr_h_gt210])), 3) if np.any(sr_h_gt210) else None,
        "mae_min": round(float(np.mean(np.abs(sr_pred_mean[sr_h_gt210] - sr_y[sr_h_gt210]))), 3) if np.any(sr_h_gt210) else None,
        "mean_bin18_mass": round(float(np.mean(sr_tail18[sr_h_gt210])), 5) if np.any(sr_h_gt210) else None,
        "mean_tail_ge120m_mass": round(float(np.mean(sr_tail17p[sr_h_gt210])), 5) if np.any(sr_h_gt210) else None,
    }

    sr_res = indep_payload["results"]["sample_routes_test"]
    ld_res = indep_payload["results"]["snapshots_test"]["by_service_group"]["long_distance"]
    ko_res = indep_payload["results"]["knockon_slice_test"]
    indep_tr_res = indep_payload["results"]["transfers_test"]

    return {
        "mode1_tail_and_ld": {
            "test_eb_std_ge25": eb25_stats,
            "sr_h_arr_gt210m": sr_gt210_stats,
            "sr_1leg": sr_res["e2e_dur_by_n_legs"].get("1_leg", {}),
            "test_long_distance": {
                "crps_min": ld_res["crps_min"],
                "mae_min": ld_res["mae_min"],
                "bias_min": ld_res["bias_min"],
                "cov_le_q90": ld_res["cov_le_q90"],
                "cov_q10_q90": ld_res["cov_q10_q90"],
            },
        },
        "mode2_edge_attention_and_knockon": {
            "edge_type_grad_norms": edge_grad_report,
            "edge_type_gates": edge_gate_report,
            "knockon_overall": ko_res["overall"],
            "knockon_by_conflict_slice": ko_res["by_conflict_slice"],
        },
        "mode3_short_buffer_le16m": {
            "indep": indep_tr_res["short_buffer_le16m"],
            "copula": cop_tr_res["short_buffer_le16m"],
            "delta_copula_vs_indep": {
                "brier": round(cop_tr_res["short_buffer_le16m"]["brier"] - indep_tr_res["short_buffer_le16m"]["brier"], 6),
                "roc_auc": round(cop_tr_res["short_buffer_le16m"]["roc_auc"] - indep_tr_res["short_buffer_le16m"]["roc_auc"], 5),
                "ece_10bin": round(cop_tr_res["short_buffer_le16m"]["ece_10bin"] - indep_tr_res["short_buffer_le16m"]["ece_10bin"], 6),
                "logloss": round(cop_tr_res["short_buffer_le16m"]["logloss"] - indep_tr_res["short_buffer_le16m"]["logloss"], 6),
            },
        },
    }


# ---------------------------------------------------------------------------
# Fast MPS Smoke Test (Works Even Before Iter-2 stack_logits/ Exists)
# ---------------------------------------------------------------------------


def run_smoke_test(
    snaps_per_batch: int = 4,
    prior_dropout: float = 0.25,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, Any]:
    """Verify MPS training + prior dropout + 1-chunk timing + calibration + 16-factor MC on 2 chunks."""
    t_all = time.time()
    device = get_device()
    assert device.type == "mps", f"Expected Apple Silicon MPS device, got {device}"
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    has_iter2 = verify_iter2_stack_logits_ready(ITER2_STACK_DIR)
    print(f"[iter3][smoke] device={device} | iter2 stack_logits ready={has_iter2}", flush=True)

    with (cache_dir / "cache_manifest.json").open("r", encoding="utf-8") as f:
        cm = json.load(f)
    scaler = load_scaler_stats(cache_dir)

    # Load train + val feature stores (using real stack_logits if available, else synthetic priors)
    store_tr = load_store_with_priors("train", scaler, "train_oof", include_targets=True, allow_dummy=True, seed=42)
    store_va = load_store_with_priors("val", scaler, "val", include_targets=True, allow_dummy=True, seed=43)

    model = HetSTGATv2(
        n_num_features=len(scaler["num_cols"]),
        n_mask_features=len(scaler["nullable_cols"]),
        n_cat_vocab=len(scaler["cat_vocab"]),
        n_owner_vocab=len(scaler["owner_vocab"]),
        d_model=128,
        n_heads=4,
        n_layers=3,
        d_ff=256,
        factor_dim=16,
        dropout=0.1,
    ).to(device)
    criterion = HetSTGATLoss(
        ce_weight=0.35, crps_weight=0.65, cancel_weight=0.50, copula_weight=0.15, variogram_weight=0.05
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)

    # Benchmark full train chunk_000 (all 59 snapshots) + verify prior dropout & zero NaNs
    ch_tr0 = torch.load(cache_dir / cm["splits"]["train"]["chunks"][0]["file"], map_location="cpu", weights_only=True)
    n_snaps_tr0 = int(ch_tr0["n_snaps"])
    snap_batches = [
        list(range(s0, min(n_snaps_tr0, s0 + snaps_per_batch)))
        for s0 in range(0, n_snaps_tr0, snaps_per_batch)
    ]

    # Warmup 1 step (MPS shader compilation)
    model.train()
    b_w = collate_snapshot_batch(ch_tr0, snap_batches[0], store_tr, device=device)
    out_w = model(
        b_w["x_num"], b_w["x_mask"], b_w["x_cat"], b_w["h_arr_min"],
        b_w["edge_index"], b_w["edge_attr"], b_w["prior_logits"], b_w["prior_logit_cancel"],
    )
    loss_w = criterion(
        out_w, b_w["y_delay"], b_w["y_bin"], b_w["y_canceled"],
        b_w["sample_weight"], b_w["pair_index"], training=True,
    )
    loss_w["loss"].backward()
    optimizer.zero_grad(set_to_none=True)
    torch.mps.synchronize()

    step_times_ms: list[float] = []
    n_dropped = 0
    n_with_prior = 0
    losses: list[float] = []
    smoke_grad_report: dict[str, dict[str, float]] | None = None

    for step_idx, sb in enumerate(snap_batches):
        batch = collate_snapshot_batch(ch_tr0, sb, store_tr, device=device)
        # Ensure both prior-present and prior-dropped paths execute during smoke test
        if step_idx == 0:
            drop_prior = False
        elif step_idx == 1:
            drop_prior = True
        else:
            drop_prior = bool(rng.random() < prior_dropout)

        p_log = None if drop_prior else batch["prior_logits"]
        p_can = None if drop_prior else batch["prior_logit_cancel"]
        if drop_prior:
            n_dropped += 1
        else:
            n_with_prior += 1

        torch.mps.synchronize()
        ts = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        out = model(
            batch["x_num"], batch["x_mask"], batch["x_cat"], batch["h_arr_min"],
            batch["edge_index"], batch["edge_attr"], p_log, p_can,
        )
        res = criterion(
            out, batch["y_delay"], batch["y_bin"], batch["y_canceled"],
            batch["sample_weight"], batch["pair_index"], training=True,
        )
        loss = res["loss"]
        loss.backward()
        assert torch.isfinite(loss).all(), f"Non-finite loss at smoke step {step_idx}"
        assert torch.isfinite(out["logits"]).all() and torch.isfinite(out["L"]).all()
        assert float(torch.linalg.vector_norm(out["L"], dim=-1).max().item()) <= 0.98 + 1e-6
        if smoke_grad_report is None and batch["edge_index"]["overtaking_conflict"].shape[1] > 0 and batch["edge_index"]["umlauf"].shape[1] > 0:
            smoke_grad_report = verify_edge_type_gradients(model)
            for et_chk, ginfo in smoke_grad_report.items():
                assert ginfo["sum_grad_norm"] > 0.0, f"Zero gradient flow on edge type {et_chk}: {ginfo}"
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        torch.mps.synchronize()
        step_times_ms.append((time.perf_counter() - ts) * 1000.0)
        losses.append(float(loss.item()))

    assert smoke_grad_report is not None, "Did not observe batch with overtaking_conflict + umlauf edges in smoke test"
    val_gate_report = inspect_edge_type_gates(model, "val", store_va, device=device, cache_dir=cache_dir, n_snaps_sample=4)

    med_ms = float(np.median(step_times_ms))
    mean_ms = float(np.mean(step_times_ms))
    total_tr_snaps = int(cm["splits"]["train"]["n_snapshots"])
    steps_per_epoch = math.ceil(total_tr_snaps / snaps_per_batch)
    est_epoch_train_s = steps_per_epoch * (mean_ms / 1000.0)
    print(
        f"[iter3][smoke] Chunk 0 ({len(snap_batches)} steps, snaps/batch={snaps_per_batch}, "
        f"prior_on={n_with_prior}, prior_drop={n_dropped}): "
        f"median={med_ms:.1f}ms/step, mean={mean_ms:.1f}ms/step | "
        f"est 1 train epoch (~{steps_per_epoch} steps) = {est_epoch_train_s / 60.0:.2f} min",
        flush=True,
    )

    # Also test val chunk_000 forward + Val calibration + Copula MC on transfers_test & sample_routes_test
    ch_va0 = torch.load(cache_dir / cm["splits"]["val"]["chunks"][0]["file"], map_location="cpu", weights_only=True)
    model.eval()
    with torch.no_grad():
        bv = collate_snapshot_batch(ch_va0, [0, 1], store_va, device=device)
        ov = model(
            bv["x_num"], bv["x_mask"], bv["x_cat"], bv["h_arr_min"],
            bv["edge_index"], bv["edge_attr"], bv["prior_logits"], bv["prior_logit_cancel"],
        )
        assert torch.isfinite(ov["logits"]).all() and torch.isfinite(ov["L"]).all()

    # Smoke-test Val calibration functions on subset
    val_n_sub = 20_000
    assert store_va.prior_logits is not None and store_va.y_delay is not None and store_va.y_canceled is not None
    syn_gnn_lgt = store_va.prior_logits[:val_n_sub].numpy() + rng.normal(0.0, 0.05, size=(val_n_sub, NUM_BINS)).astype(np.float32)
    cfg, t_opt, cal_rep = tune_val_delay_gating_and_temp(
        syn_gnn_lgt,
        store_va.prior_logits[:val_n_sub].numpy(),
        store_va.h_arr_min[:val_n_sub].numpy(),
        store_va.y_delay[:val_n_sub].numpy(),
        store_va.y_canceled[:val_n_sub].numpy(),
    )
    blended_va = apply_delay_blend_and_temp(
        syn_gnn_lgt, store_va.prior_logits[:val_n_sub].numpy(), store_va.h_arr_min[:val_n_sub].numpy(), cfg, t_opt
    )
    assert blended_va.shape == (val_n_sub, NUM_BINS) and np.all(np.isfinite(blended_va))

    # Smoke-test transfers_test & sample_routes_test stores + Copula MC (M=2000) + rho=0 consistency check
    store_tr_a = load_store_with_priors("transfers_test", scaler, "transfers_test_A", suffix="_A", allow_dummy=True, seed=44)
    store_tr_b = load_store_with_priors("transfers_test", scaler, "transfers_test_B", suffix="_B", allow_dummy=True, seed=45)
    store_sr_arr = load_store_with_priors("sample_routes_test", scaler, "sample_routes_test", suffix="_arr", allow_dummy=True, seed=46)
    store_sr_dep = load_store_with_priors("sample_routes_test", scaler, "sample_routes_test_dep", suffix="_dep", allow_dummy=True, seed=47)

    t_sr0 = time.time()
    sr_out = predict_split_from_cache(model, "sample_routes_test", (store_sr_arr, store_sr_dep), device=device, cache_dir=cache_dir)
    assert sr_out["pmf_arr"].shape == (600, NUM_BINS) and sr_out["L_dep"].shape == (600, 16)
    eval_ds = load_aligned_eval_datasets()
    sr_cop = evaluate_sample_routes_copula(
        eval_ds.sample_routes_test,
        sr_out["pmf_arr"], sr_out["p_cancel_arr"], sr_out["L_arr"],
        sr_out["pmf_dep"], sr_out["p_cancel_dep"], sr_out["L_dep"],
        device=device, n_draws=2000, seed=42,
    )
    assert sr_cop["metrics"]["n_itineraries"] == 432

    # Benchmark M=2000 Copula MC on 30,000 transfers_test pairs + check rho=0 alignment
    tr_out = predict_split_from_cache(model, "transfers_test", (store_tr_a, store_tr_b), device=device, cache_dir=cache_dir)
    assert tr_out["pmf_A"].shape == (len(eval_ds.transfers_test), NUM_BINS)
    assert tr_out["L_A"].shape == (len(eval_ds.transfers_test), 16)
    n_mc_bench = 30_000
    buf_tr = eval_ds.transfers_test["sched_buffer_min"].to_numpy(dtype=np.float32)[:n_mc_bench]
    mtr_tr = eval_ds.transfers_test["min_transfer_min"].to_numpy(dtype=np.float32)[:n_mc_bench]
    t_mc = time.time()
    p_cop_30k = compute_copula_transfer_probs_mc(
        tr_out["pmf_A"][:n_mc_bench], tr_out["p_cancel_A"][:n_mc_bench], tr_out["L_A"][:n_mc_bench],
        tr_out["pmf_B"][:n_mc_bench], tr_out["p_cancel_B"][:n_mc_bench], tr_out["L_B"][:n_mc_bench],
        buf_tr, mtr_tr, device=device, n_draws=2000, chunk_size=16384, seed=42,
    )
    mc_30k_s = time.time() - t_mc
    p_rho0 = compute_copula_transfer_probs_mc(
        tr_out["pmf_A"][:5000], tr_out["p_cancel_A"][:5000], tr_out["L_A"][:5000],
        tr_out["pmf_B"][:5000], tr_out["p_cancel_B"][:5000], tr_out["L_B"][:5000],
        buf_tr[:5000], mtr_tr[:5000], device=device, n_draws=2000, chunk_size=5000, seed=42, rho_override=0.0,
    )
    p_indep = compute_indep_pmf_transfer_probs_fast(
        tr_out["pmf_A"][:5000], tr_out["p_cancel_A"][:5000],
        tr_out["pmf_B"][:5000], tr_out["p_cancel_B"][:5000],
        buf_tr[:5000], mtr_tr[:5000],
    )
    rho0_mae_vs_indep = float(np.mean(np.abs(p_rho0 - p_indep)))
    assert np.all(np.isfinite(p_cop_30k)) and rho0_mae_vs_indep < 0.03, f"rho0 MAE vs indep too high: {rho0_mae_vs_indep}"

    summary = {
        "device": str(device),
        "iter2_stack_logits_ready": has_iter2,
        "snaps_per_batch": snaps_per_batch,
        "chunk0_steps": len(snap_batches),
        "median_ms_per_step": round(med_ms, 2),
        "mean_ms_per_step": round(mean_ms, 2),
        "est_epoch_train_min": round(est_epoch_train_s / 60.0, 2),
        "est_3epochs_plus_eval_min": round(3.0 * est_epoch_train_s / 60.0 + 3.0, 2),
        "edge_grad_norms": smoke_grad_report,
        "val_edge_gates": val_gate_report,
        "sr_eval_sec": round(time.time() - t_sr0, 2),
        "sr_copula_brier_ml": sr_cop["metrics"]["missed_conn_brier_multileg"],
        "mc_30k_2000draws_sec": round(mc_30k_s, 2),
        "est_full_305k_mc_sec": round(mc_30k_s * (len(eval_ds.transfers_test) / n_mc_bench), 2),
        "rho0_vs_indep_mae": round(rho0_mae_vs_indep, 5),
        "total_smoke_sec": round(time.time() - t_all, 2),
    }
    print(f"[iter3][smoke PASSED] {json.dumps(summary, indent=2)}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Full Phase 3 Iteration 3 Training, Calibration, Export & Dual Evaluation
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs (default: 3)")
    parser.add_argument("--snaps-per-batch", type=int, default=4, help="Snapshots per MPS optimizer step (default: 4)")
    parser.add_argument("--lr", type=float, default=6e-4, help="Peak learning rate (default: 6e-4)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay (default: 1e-4)")
    parser.add_argument("--warmup-frac", type=float, default=0.08, help="Linear warmup fraction (default: 0.08)")
    parser.add_argument("--prior-dropout", type=float, default=0.25, help="Prior logit dropout prob on train (default: 0.25)")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient norm clip (default: 1.0)")
    parser.add_argument("--cancel-weight", type=float, default=0.50, help="HetSTGATLoss cancel weight (default: 0.50)")
    parser.add_argument("--copula-weight", type=float, default=0.15, help="HetSTGATLoss copula weight (default: 0.15)")
    parser.add_argument("--variogram-weight", type=float, default=0.05, help="HetSTGATLoss variogram weight (default: 0.05)")
    parser.add_argument("--mc-draws", type=int, default=2000, help="Gaussian-Copula Factor MC draws (default: 2000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--stack-dir", type=Path, default=ITER2_STACK_DIR)
    parser.add_argument("--smoke-test", action="store_true", help="Run fast MPS + Copula MC smoke test on 2 chunks and exit")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test(
            snaps_per_batch=args.snaps_per_batch,
            prior_dropout=args.prior_dropout,
            cache_dir=args.cache_dir,
        )
        return

    t_all = time.time()
    if args.epochs > 3:
        print(f"[iter3][pacing] Clamping --epochs={args.epochs} to 3 per Watchdog #20 pacing cap.", flush=True)
        args.epochs = 3
    free_gib = check_disk_budget()
    if not verify_iter2_stack_logits_ready(args.stack_dir):
        raise RuntimeError(
            f"Iter-2 stack_logits/ is incomplete or missing at {args.stack_dir}. "
            "Do not start Iter 3 full training until Iter 2 finishes exporting stack_logits/."
        )

    device = get_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    print(
        f"[iter3] Starting Phase 3 Iteration 3 Het-ST-GATv2 (device={device}, epochs={args.epochs}, "
        f"snaps_per_batch={args.snaps_per_batch}, lr={args.lr}, prior_dropout={args.prior_dropout}, "
        f"free_disk={free_gib:.2f} GiB)",
        flush=True,
    )

    with (args.cache_dir / "cache_manifest.json").open("r", encoding="utf-8") as f:
        cm = json.load(f)
    scaler = load_scaler_stats(args.cache_dir)

    # 1. Load Train & Val Feature Stores with Iter-2 GBDT+MLP stack_logits
    t_load = time.time()
    store_train = load_store_with_priors(
        "train", scaler, "train_oof", include_targets=True, stack_dir=args.stack_dir
    )
    store_val = load_store_with_priors(
        "val", scaler, "val", include_targets=True, stack_dir=args.stack_dir
    )
    val_tr_pairs = extract_val_transfer_pairs(args.cache_dir, min_transfer_min=6.0)
    val_dates = (
        pq.read_table(SNAPSHOT_FILES["val"], columns=["service_date"])["service_date"]
        .to_pandas()
        .astype(str)
        .to_numpy()
    )
    print(
        f"[iter3] Loaded train ({len(store_train.x_num):,} rows) & val ({len(store_val.x_num):,} rows, "
        f"{len(val_tr_pairs['caught']):,} val transfer pairs) in {time.time() - t_load:.2f}s",
        flush=True,
    )

    # 2. Initialize HetSTGATv2 + HetSTGATLoss + Cosine LR Scheduler with Warmup
    model = HetSTGATv2(
        n_num_features=len(scaler["num_cols"]),
        n_mask_features=len(scaler["nullable_cols"]),
        n_cat_vocab=len(scaler["cat_vocab"]),
        n_owner_vocab=len(scaler["owner_vocab"]),
        d_model=128,
        n_heads=4,
        n_layers=3,
        d_ff=256,
        factor_dim=16,
        dropout=0.1,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = HetSTGATLoss(
        ce_weight=0.35,
        crps_weight=0.65,
        cancel_weight=args.cancel_weight,
        copula_weight=args.copula_weight,
        variogram_weight=args.variogram_weight,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_chunks = list(cm["splits"]["train"]["chunks"])
    steps_per_epoch = sum(math.ceil(int(c["n_snaps"]) / args.snaps_per_batch) for c in train_chunks)
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = max(1, int(round(args.warmup_frac * total_steps)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    # Epoch 0 baseline (before training updates)
    ep0 = evaluate_val_checkpoint(
        model, store_val, val_tr_pairs, device=device, cache_dir=args.cache_dir, snaps_per_batch=4, mc_draws=1000
    )
    best_sel = ep0["sel_score"]
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = [
        {
            "epoch": 0,
            "val_crps": ep0["val_crps"],
            "val_logloss": ep0["val_logloss"],
            "val_cancel_brier": ep0["val_cancel_brier"],
            "val_tr_brier_indep": ep0["val_tr_brier_indep"],
            "val_tr_brier_copula": ep0["val_tr_brier_copula"],
            "val_tr_auc_copula": ep0["val_tr_auc_copula"],
            "sel_score": ep0["sel_score"],
            "eval_seconds": ep0["eval_seconds"],
        }
    ]
    print(
        f"[iter3][epoch 00 (init)] Val CRPS={ep0['val_crps']:.5f} LL={ep0['val_logloss']:.5f} "
        f"CanBr={ep0['val_cancel_brier']:.6f} TrBr(indep/cop)={ep0['val_tr_brier_indep']:.5f}/{ep0['val_tr_brier_copula']:.5f} "
        f"sel={ep0['sel_score']:.5f} ({ep0['eval_seconds']:.1f}s, params={n_params:,})",
        flush=True,
    )

    # 3. Stream Train Chunks & Train on MPS
    t_train = time.time()
    global_step = 0
    edge_grad_report: dict[str, dict[str, float]] = {}
    for ep in range(1, args.epochs + 1):
        te = time.time()
        model.train()
        chunk_order = rng.permutation(len(train_chunks))

        loss_tot_sum = 0.0
        loss_delay_sum = 0.0
        loss_can_sum = 0.0
        loss_cop_sum = 0.0
        loss_var_sum = 0.0
        n_steps_ep = 0
        n_dropped_ep = 0

        for c_idx in chunk_order:
            ch = torch.load(args.cache_dir / train_chunks[int(c_idx)]["file"], map_location="cpu", weights_only=True)
            n_snaps = int(ch["n_snaps"])
            snap_perm = rng.permutation(n_snaps)
            for s0 in range(0, n_snaps, args.snaps_per_batch):
                sb = snap_perm[s0 : min(n_snaps, s0 + args.snaps_per_batch)]
                batch = collate_snapshot_batch(ch, sb, store_train, device=device)

                drop_prior = bool(rng.random() < args.prior_dropout)
                p_log = None if drop_prior else batch["prior_logits"]
                p_can = None if drop_prior else batch["prior_logit_cancel"]
                if drop_prior:
                    n_dropped_ep += 1

                optimizer.zero_grad(set_to_none=True)
                out = model(
                    batch["x_num"], batch["x_mask"], batch["x_cat"], batch["h_arr_min"],
                    batch["edge_index"], batch["edge_attr"], p_log, p_can,
                )
                res = criterion(
                    out, batch["y_delay"], batch["y_bin"], batch["y_canceled"],
                    batch["sample_weight"], batch["pair_index"], training=True,
                )
                loss = res["loss"]
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss at epoch={ep}, step={n_steps_ep}: {loss.item()}")
                loss.backward()
                if (
                    not edge_grad_report
                    and batch["edge_index"]["overtaking_conflict"].shape[1] > 0
                    and batch["edge_index"]["umlauf"].shape[1] > 0
                ):
                    edge_grad_report = verify_edge_type_gradients(model)
                    print(f"[iter3][grad-check] {edge_grad_report}", flush=True)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()

                loss_tot_sum += float(loss.item())
                loss_delay_sum += float(res["loss_delay"].item())
                loss_can_sum += float(res["loss_cancel"].item())
                loss_cop_sum += float(res["loss_copula"].item())
                loss_var_sum += float(res["loss_vario"].item())
                n_steps_ep += 1
                global_step += 1

                if n_steps_ep % 60 == 0:
                    print(
                        f"  [ep {ep:02d} step {n_steps_ep:3d}/{steps_per_epoch}] "
                        f"loss={loss_tot_sum / n_steps_ep:.4f} (delay={loss_delay_sum / n_steps_ep:.4f}, "
                        f"can={loss_can_sum / n_steps_ep:.4f}, cop={loss_cop_sum / n_steps_ep:.4f}, "
                        f"var={loss_var_sum / n_steps_ep:.4f}) lr={scheduler.get_last_lr()[0]:.2e}",
                        flush=True,
                    )

        if device.type == "mps":
            torch.mps.synchronize()
        ep_train_s = time.time() - te

        ep_val = evaluate_val_checkpoint(
            model, store_val, val_tr_pairs, device=device, cache_dir=args.cache_dir, snaps_per_batch=4, mc_draws=1000
        )
        improved = ep_val["sel_score"] < best_sel - 1e-6
        if improved:
            best_sel = ep_val["sel_score"]
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        ep_rec = {
            "epoch": ep,
            "train_loss": round(loss_tot_sum / max(1, n_steps_ep), 5),
            "train_loss_delay": round(loss_delay_sum / max(1, n_steps_ep), 5),
            "train_loss_cancel": round(loss_can_sum / max(1, n_steps_ep), 5),
            "train_loss_copula": round(loss_cop_sum / max(1, n_steps_ep), 5),
            "train_loss_vario": round(loss_var_sum / max(1, n_steps_ep), 5),
            "prior_drop_frac": round(n_dropped_ep / max(1, n_steps_ep), 4),
            "train_seconds": round(ep_train_s, 2),
            "val_crps": ep_val["val_crps"],
            "val_logloss": ep_val["val_logloss"],
            "val_cancel_brier": ep_val["val_cancel_brier"],
            "val_tr_brier_indep": ep_val["val_tr_brier_indep"],
            "val_tr_brier_copula": ep_val["val_tr_brier_copula"],
            "val_tr_auc_copula": ep_val["val_tr_auc_copula"],
            "sel_score": ep_val["sel_score"],
            "eval_seconds": ep_val["eval_seconds"],
        }
        history.append(ep_rec)
        print(
            f"[iter3][epoch {ep:02d}] train={ep_rec['train_loss']:.4f} ({ep_train_s:.1f}s) | "
            f"Val CRPS={ep_val['val_crps']:.5f} LL={ep_val['val_logloss']:.5f} "
            f"CanBr={ep_val['val_cancel_brier']:.6f} TrBr(indep/cop)={ep_val['val_tr_brier_indep']:.5f}/{ep_val['val_tr_brier_copula']:.5f} "
            f"AUC={ep_val['val_tr_auc_copula']:.4f} sel={ep_val['sel_score']:.5f} {'*' if improved else ''}",
            flush=True,
        )

    train_total_s = round(time.time() - t_train, 2)
    model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    print(f"[iter3] Restored best checkpoint from epoch {best_epoch} (sel_score={best_sel:.6f})", flush=True)

    # Free train store to reclaim memory before full calibration & test inference
    del store_train
    gc.collect()

    # 4. Strictly-on-Val Delay Gating + Temperature + GroupKFold Cancellation Calibration
    val_raw = predict_split_from_cache(
        model, "val", store_val, device=device, cache_dir=args.cache_dir, snaps_per_batch=4, temperature=1.0
    )
    assert store_val.prior_logits is not None and store_val.prior_logit_cancel is not None
    assert store_val.y_delay is not None and store_val.y_canceled is not None
    val_prior_lgt = store_val.prior_logits.numpy()
    val_prior_lcan = store_val.prior_logit_cancel.numpy()
    val_h_arr = store_val.h_arr_min.numpy()
    val_y_delay = store_val.y_delay.numpy()
    val_y_can = store_val.y_canceled.numpy()

    blend_cfg, best_T, delay_cal_report = tune_val_delay_gating_and_temp(
        val_raw["logits"], val_prior_lgt, val_h_arr, val_y_delay, val_y_can
    )
    alpha_can, can_cal_method, can_calibrator, can_cal_report = tune_val_cancel_blend_and_cal(
        val_raw["logit_cancel"], val_prior_lcan, val_y_can, val_dates
    )

    val_lp_cal = apply_delay_blend_and_temp(val_raw["logits"], val_prior_lgt, val_h_arr, blend_cfg, best_T)
    val_pmf_cal = np.exp(val_lp_cal).astype(np.float32)
    val_pmf_cal /= val_pmf_cal.sum(axis=1, keepdims=True)
    val_pcan_raw_blend = _sigmoid_np((1.0 - alpha_can) * val_prior_lcan + alpha_can * val_raw["logit_cancel"])
    val_pcan_cal = _apply_cancel_calibrator(val_pcan_raw_blend, can_cal_method, can_calibrator)
    val_lcan_cal = np.clip(_logit_np(val_pcan_cal), -15.0, 15.0).astype(np.float16)

    # Calibrated Val Transfer Brier (indep vs copula M=2000)
    u_v, v_v = val_tr_pairs["u_row"], val_tr_pairs["v_row"]
    val_tr_p_indep = compute_indep_pmf_transfer_probs_fast(
        val_pmf_cal[u_v], val_pcan_cal[u_v], val_pmf_cal[v_v], val_pcan_cal[v_v],
        val_tr_pairs["sched_buf"], val_tr_pairs["min_tr"],
    )
    val_tr_p_cop = compute_copula_transfer_probs_mc(
        val_pmf_cal[u_v], val_pcan_cal[u_v], val_raw["L"][u_v],
        val_pmf_cal[v_v], val_pcan_cal[v_v], val_raw["L"][v_v],
        val_tr_pairs["sched_buf"], val_tr_pairs["min_tr"],
        device=device, n_draws=args.mc_draws, chunk_size=16384, seed=args.seed,
    )
    val_tr_br_indep_cal = float(np.mean((val_tr_p_indep - val_tr_pairs["caught"]) ** 2))
    val_tr_br_cop_cal = float(np.mean((val_tr_p_cop - val_tr_pairs["caught"]) ** 2))
    val_tr_auc_cop_cal = roc_auc_score_fast(val_tr_pairs["caught"], val_tr_p_cop)

    val_metrics = {
        "n_val_total": int(len(val_y_can)),
        "n_val_noncanceled": int((val_y_can < 0.5).sum()),
        "best_epoch": int(best_epoch),
        "delay_calibration": delay_cal_report,
        "cancel_calibration": can_cal_report,
        "val_transfer_indep_brier": round(val_tr_br_indep_cal, 6),
        "val_transfer_copula_brier": round(val_tr_br_cop_cal, 6),
        "val_transfer_copula_auc": round(val_tr_auc_cop_cal, 5),
        "training_history": history,
    }
    print(
        f"[iter3][Val Calibrated] delay_mode={blend_cfg['mode']} T={best_T:.4f} | "
        f"prior_CRPS={delay_cal_report['prior_only_val']['crps_min']:.5f} "
        f"pure_gnn_CRPS={delay_cal_report['pure_gnn_val']['crps_min']:.5f} "
        f"hgated_CRPS={delay_cal_report['horizon_gated_val']['crps_min']:.5f} "
        f"selected_CRPS={delay_cal_report['selected_val_metrics']['crps_min']:.5f} | "
        f"cancel={can_cal_method}(alpha={alpha_can}) Brier={can_cal_report['cancel_brier']:.6f} | "
        f"Val TrBrier(indep/cop)={val_tr_br_indep_cal:.5f}/{val_tr_br_cop_cal:.5f}",
        flush=True,
    )

    # Helper to calibrate & export any split
    def _calibrate_arrays(
        gnn_logits: np.ndarray,
        prior_logits: np.ndarray,
        h_arr: np.ndarray,
        gnn_lcan: np.ndarray,
        prior_lcan: np.ndarray,
        L_arr: np.ndarray,
    ) -> dict[str, np.ndarray]:
        lp = apply_delay_blend_and_temp(gnn_logits, prior_logits, h_arr, blend_cfg, best_T)
        pmf = np.exp(lp).astype(np.float32)
        pmf /= pmf.sum(axis=1, keepdims=True)
        p_raw_c = _sigmoid_np((1.0 - alpha_can) * prior_lcan + alpha_can * gnn_lcan)
        p_cal_c = _apply_cancel_calibrator(p_raw_c, can_cal_method, can_calibrator)
        l_can_cal = np.clip(_logit_np(p_cal_c), -15.0, 15.0)
        return {
            "delay_lp_f16": np.clip(lp, -25.0, 0.0).astype(np.float16),
            "cancel_lgt_f16": l_can_cal.astype(np.float16),
            "L_f16": L_arr.astype(np.float16),
            "pmf": pmf,
            "p_cancel": p_cal_c.astype(np.float64),
            "L": L_arr.astype(np.float32),
        }

    # 5. Predict Held-Out Splits (test, knockon_slice_test, transfers_test, sample_routes_test)
    t_pred = time.time()
    ITER3_PREDS_DIR.mkdir(parents=True, exist_ok=True)
    preds_manifest: dict[str, Any] = {}

    def _save_pred_export(prefix: str, delay_lp_f16: np.ndarray, cancel_lgt_f16: np.ndarray, L_f16: np.ndarray) -> None:
        assert np.all(np.isfinite(delay_lp_f16)) and np.all(np.isfinite(cancel_lgt_f16)) and np.all(np.isfinite(L_f16))
        dp = ITER3_PREDS_DIR / f"{prefix}_delay_logits.npy"
        cp = ITER3_PREDS_DIR / f"{prefix}_cancel_logits.npy"
        lp_f = ITER3_PREDS_DIR / f"{prefix}_factor_L.npy"
        np.save(dp, delay_lp_f16)
        np.save(cp, cancel_lgt_f16)
        np.save(lp_f, L_f16)
        preds_manifest[prefix] = {
            "delay_file": dp.name,
            "delay_shape": list(delay_lp_f16.shape),
            "cancel_file": cp.name,
            "cancel_shape": list(cancel_lgt_f16.shape),
            "factor_file": lp_f.name,
            "factor_shape": list(L_f16.shape),
            "dtype": "float16",
        }

    # Export Val
    _save_pred_export(
        "val",
        np.clip(val_lp_cal, -25.0, 0.0).astype(np.float16),
        val_lcan_cal,
        val_raw["L"].astype(np.float16),
    )
    del store_val, val_raw, val_lp_cal, val_pmf_cal, val_prior_lgt, val_prior_lcan
    gc.collect()

    # Test
    store_test = load_store_with_priors("test", scaler, "test", stack_dir=args.stack_dir)
    edge_gate_report = inspect_edge_type_gates(model, "test", store_test, device=device, cache_dir=args.cache_dir, n_snaps_sample=8)
    raw_test = predict_split_from_cache(model, "test", store_test, device=device, cache_dir=args.cache_dir, snaps_per_batch=4)
    assert store_test.prior_logits is not None and store_test.prior_logit_cancel is not None
    cal_test = _calibrate_arrays(
        raw_test["logits"], store_test.prior_logits.numpy(), store_test.h_arr_min.numpy(),
        raw_test["logit_cancel"], store_test.prior_logit_cancel.numpy(), raw_test["L"],
    )
    _save_pred_export("test", cal_test["delay_lp_f16"], cal_test["cancel_lgt_f16"], cal_test["L_f16"])
    del store_test, raw_test
    gc.collect()

    # Knock-on slice test
    store_ko = load_store_with_priors("knockon_slice_test", scaler, "knockon_slice_test", stack_dir=args.stack_dir)
    raw_ko = predict_split_from_cache(model, "knockon_slice_test", store_ko, device=device, cache_dir=args.cache_dir, snaps_per_batch=4)
    assert store_ko.prior_logits is not None and store_ko.prior_logit_cancel is not None
    cal_ko = _calibrate_arrays(
        raw_ko["logits"], store_ko.prior_logits.numpy(), store_ko.h_arr_min.numpy(),
        raw_ko["logit_cancel"], store_ko.prior_logit_cancel.numpy(), raw_ko["L"],
    )
    _save_pred_export("knockon_slice_test", cal_ko["delay_lp_f16"], cal_ko["cancel_lgt_f16"], cal_ko["L_f16"])
    del store_ko, raw_ko
    gc.collect()

    # Transfers test (A & B)
    store_tr_a = load_store_with_priors("transfers_test", scaler, "transfers_test_A", suffix="_A", stack_dir=args.stack_dir)
    store_tr_b = load_store_with_priors("transfers_test", scaler, "transfers_test_B", suffix="_B", stack_dir=args.stack_dir)
    raw_tr = predict_split_from_cache(
        model, "transfers_test", (store_tr_a, store_tr_b), device=device, cache_dir=args.cache_dir, snaps_per_batch=128
    )
    assert store_tr_a.prior_logits is not None and store_tr_a.prior_logit_cancel is not None
    assert store_tr_b.prior_logits is not None and store_tr_b.prior_logit_cancel is not None
    cal_tr_a = _calibrate_arrays(
        raw_tr["logits_A"], store_tr_a.prior_logits.numpy(), store_tr_a.h_arr_min.numpy(),
        raw_tr["logit_cancel_A"], store_tr_a.prior_logit_cancel.numpy(), raw_tr["L_A"],
    )
    cal_tr_b = _calibrate_arrays(
        raw_tr["logits_B"], store_tr_b.prior_logits.numpy(), store_tr_b.h_arr_min.numpy(),
        raw_tr["logit_cancel_B"], store_tr_b.prior_logit_cancel.numpy(), raw_tr["L_B"],
    )
    _save_pred_export("transfers_test_A", cal_tr_a["delay_lp_f16"], cal_tr_a["cancel_lgt_f16"], cal_tr_a["L_f16"])
    _save_pred_export("transfers_test_B", cal_tr_b["delay_lp_f16"], cal_tr_b["cancel_lgt_f16"], cal_tr_b["L_f16"])
    del store_tr_a, store_tr_b, raw_tr
    gc.collect()

    # Sample routes test (arr & dep)
    store_sr_arr = load_store_with_priors("sample_routes_test", scaler, "sample_routes_test", suffix="_arr", stack_dir=args.stack_dir)
    store_sr_dep = load_store_with_priors("sample_routes_test", scaler, "sample_routes_test_dep", suffix="_dep", stack_dir=args.stack_dir)
    raw_sr = predict_split_from_cache(
        model, "sample_routes_test", (store_sr_arr, store_sr_dep), device=device, cache_dir=args.cache_dir, snaps_per_batch=64
    )
    assert store_sr_arr.prior_logits is not None and store_sr_arr.prior_logit_cancel is not None
    assert store_sr_dep.prior_logits is not None and store_sr_dep.prior_logit_cancel is not None
    cal_sr_arr = _calibrate_arrays(
        raw_sr["logits_arr"], store_sr_arr.prior_logits.numpy(), store_sr_arr.h_arr_min.numpy(),
        raw_sr["logit_cancel_arr"], store_sr_arr.prior_logit_cancel.numpy(), raw_sr["L_arr"],
    )
    cal_sr_dep = _calibrate_arrays(
        raw_sr["logits_dep"], store_sr_dep.prior_logits.numpy(), store_sr_dep.h_arr_min.numpy(),
        raw_sr["logit_cancel_dep"], store_sr_dep.prior_logit_cancel.numpy(), raw_sr["L_dep"],
    )
    _save_pred_export("sample_routes_test", cal_sr_arr["delay_lp_f16"], cal_sr_arr["cancel_lgt_f16"], cal_sr_arr["L_f16"])
    _save_pred_export("sample_routes_test_dep", cal_sr_dep["delay_lp_f16"], cal_sr_dep["cancel_lgt_f16"], cal_sr_dep["L_f16"])
    del store_sr_arr, store_sr_dep, raw_sr
    gc.collect()
    pred_export_s = round(time.time() - t_pred, 2)

    # Save Model Checkpoint & Metadata
    torch.save(
        {
            "state_dict": best_state,
            "model_config": {
                "n_num_features": len(scaler["num_cols"]),
                "n_mask_features": len(scaler["nullable_cols"]),
                "n_cat_vocab": len(scaler["cat_vocab"]),
                "n_owner_vocab": len(scaler["owner_vocab"]),
                "d_model": 128,
                "n_heads": 4,
                "n_layers": 3,
                "d_ff": 256,
                "factor_dim": 16,
                "dropout": 0.1,
                "max_factor_norm": 0.98,
            },
            "blend_cfg": blend_cfg,
            "best_temperature": float(best_T),
            "alpha_cancel": float(alpha_can),
            "cancel_cal_method": can_cal_method,
        },
        ITER3_MODEL_DIR / "het_st_gat_best.pt",
    )
    with (ITER3_MODEL_DIR / "cancel_calibrator.pkl").open("wb") as f:
        pickle.dump({"alpha_cancel": alpha_can, "method": can_cal_method, "calibrator": can_calibrator}, f)
    with (ITER3_PREDS_DIR / "preds_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(preds_manifest, f, indent=2)

    # 6. Score Both Variants: iter3_gnn_indep + iter3_gnn_copula
    eval_ds = load_aligned_eval_datasets()
    test_bundle = make_pmf_bundle(cal_test["pmf"], cal_test["p_cancel"], centers=BIN_CENTERS)
    ko_bundle = make_pmf_bundle(cal_ko["pmf"], cal_ko["p_cancel"], centers=BIN_CENTERS)
    tr_a_bundle = make_pmf_bundle(cal_tr_a["pmf"], cal_tr_a["p_cancel"], centers=BIN_CENTERS)
    tr_b_bundle = make_pmf_bundle(cal_tr_b["pmf"], cal_tr_b["p_cancel"], centers=BIN_CENTERS)
    sr_arr_bundle = make_pmf_bundle(cal_sr_arr["pmf"], cal_sr_arr["p_cancel"], centers=BIN_CENTERS)
    sr_dep_bundle = make_pmf_bundle(cal_sr_dep["pmf"], cal_sr_dep["p_cancel"], centers=BIN_CENTERS)

    # 6a. Variant 1: iter3_gnn_indep via common.score_and_save_model
    extra_meta = {
        "architecture": "HetSTGATv2",
        "n_params": n_params,
        "epochs": args.epochs,
        "best_epoch": int(best_epoch),
        "snaps_per_batch": args.snaps_per_batch,
        "lr": args.lr,
        "prior_dropout": args.prior_dropout,
        "loss_weights": {
            "ce": 0.35, "crps": 0.65, "cancel": args.cancel_weight,
            "copula": args.copula_weight, "variogram": args.variogram_weight,
        },
        "blend_cfg": blend_cfg,
        "best_temperature": float(best_T),
        "alpha_cancel": float(alpha_can),
        "cancel_calibrator_method": can_cal_method,
        "train_seconds": train_total_s,
        "pred_export_seconds": pred_export_s,
    }
    indep_payload = score_and_save_model(
        name="iter3_gnn_indep",
        test_bundle=test_bundle,
        ko_bundle=ko_bundle,
        tr_A_bundle=tr_a_bundle,
        tr_B_bundle=tr_b_bundle,
        sr_bundle=(sr_arr_bundle, sr_dep_bundle),
        out_path=ITER3_RESULTS_PATH,
        eval_datasets=eval_ds,
        val_metrics=val_metrics,
        extra_meta=extra_meta,
    )

    # 6b. Variant 2: iter3_gnn_copula (16-Factor Gaussian-Copula MC, M = 2,000)
    t_cop = time.time()
    tr_df = eval_ds.transfers_test
    tr_buf = tr_df["sched_buffer_min"].to_numpy(dtype=np.float32)
    tr_mtr = tr_df["min_transfer_min"].to_numpy(dtype=np.float32)
    tr_y = tr_df["caught"].to_numpy(dtype=np.float64)
    tr_hb = tr_df["horizon_bucket"].to_numpy()

    p_catch_cop = compute_copula_transfer_probs_mc(
        cal_tr_a["pmf"], cal_tr_a["p_cancel"], cal_tr_a["L"],
        cal_tr_b["pmf"], cal_tr_b["p_cancel"], cal_tr_b["L"],
        tr_buf, tr_mtr,
        device=device, n_draws=args.mc_draws, chunk_size=16384, seed=args.seed,
    )
    rho_tr = np.clip(np.sum(cal_tr_a["L"] * cal_tr_b["L"], axis=-1), -0.95, 0.95)
    all_tr_mask = np.ones(len(tr_df), dtype=bool)
    cop_tr_res = {
        "overall": _transfer_slice_metrics(tr_y, p_catch_cop, all_tr_mask),
        "short_buffer_le16m": _transfer_slice_metrics(tr_y, p_catch_cop, tr_buf <= (tr_mtr + 10.0)),
        "by_horizon": {h: _transfer_slice_metrics(tr_y, p_catch_cop, tr_hb == h) for h in HORIZON_BUCKETS},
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
        cal_sr_arr["pmf"], cal_sr_arr["p_cancel"], cal_sr_arr["L"],
        cal_sr_dep["pmf"], cal_sr_dep["p_cancel"], cal_sr_dep["L"],
        device=device, n_draws=args.mc_draws, seed=args.seed,
    )
    cop_eval_s = round(time.time() - t_cop, 2)

    indep_tr = indep_payload["results"]["transfers_test"]["overall"]
    cop_tr = cop_tr_res["overall"]
    indep_sr = indep_payload["results"]["sample_routes_test"]
    cop_sr = sr_cop_out["metrics"]

    copula_summary = {
        "model_name": "iter3_gnn_copula",
        "mc_draws": args.mc_draws,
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
            "short_buffer_le16m_roc_auc": round(
                cop_tr_res["short_buffer_le16m"]["roc_auc"]
                - indep_payload["results"]["transfers_test"]["short_buffer_le16m"]["roc_auc"],
                5,
            ),
            "short_buffer_le16m_ece_10bin": round(
                cop_tr_res["short_buffer_le16m"]["ece_10bin"]
                - indep_payload["results"]["transfers_test"]["short_buffer_le16m"]["ece_10bin"],
                6,
            ),
            "sr_missed_conn_brier_multileg": round(
                cop_sr["missed_conn_brier_multileg"] - indep_sr["missed_conn_brier_multileg"], 6
            ),
            "sr_missed_conn_auc_multileg": round(
                cop_sr["missed_conn_auc_multileg"] - indep_sr["missed_conn_auc_multileg"], 5
            ),
            "sr_missed_conn_brier_joint_multileg": round(
                cop_sr["joint_itinerary_mc"]["missed_conn_brier_multileg"] - indep_sr["missed_conn_brier_multileg"], 6
            ),
        },
    }

    targeted_diag = compute_targeted_mode_diagnostics(
        eval_ds=eval_ds,
        pmf_test=cal_test["pmf"],
        pmf_sr_arr=cal_sr_arr["pmf"],
        indep_payload=indep_payload,
        cop_tr_res=cop_tr_res,
        edge_grad_report=edge_grad_report,
        edge_gate_report=edge_gate_report,
    )

    # Update iter3_results.json with copula_evaluation + targeted_diagnostics & save iter3 model_meta.json
    indep_payload["copula_evaluation"] = copula_summary
    indep_payload["targeted_diagnostics"] = targeted_diag
    indep_payload["meta"]["total_seconds"] = round(time.time() - t_all, 2)
    with ITER3_RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(indep_payload, f, indent=2, ensure_ascii=False)

    free_after = check_disk_budget()
    meta_out = {
        **extra_meta,
        "preds_manifest": preds_manifest,
        "val_metrics": val_metrics,
        "indep_headline": indep_payload["headline"],
        "copula_evaluation": copula_summary,
        "targeted_diagnostics": targeted_diag,
        "free_disk_after_gib": round(free_after, 2),
        "total_seconds": round(time.time() - t_all, 2),
    }
    with (ITER3_MODEL_DIR / "model_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)

    print("\n=== ITER 3: INDEP vs 16-FACTOR GAUSSIAN-COPULA MC COMPARISON ===", flush=True)
    print(
        f"transfers_test (305,341 pairs) | "
        f"indep: Brier={indep_tr['brier']:.5f} AUC={indep_tr['roc_auc']:.4f} ECE={indep_tr['ece_10bin']:.5f} LL={indep_tr['logloss']:.5f} | "
        f"copula(M={args.mc_draws}): Brier={cop_tr['brier']:.5f} AUC={cop_tr['roc_auc']:.4f} ECE={cop_tr['ece_10bin']:.5f} LL={cop_tr['logloss']:.5f} "
        f"(mean rho={cop_tr_res['rho_summary']['mean']:.4f}, p90 rho={cop_tr_res['rho_summary']['p90']:.4f})",
        flush=True,
    )
    sb_ind = targeted_diag["mode3_short_buffer_le16m"]["indep"]
    sb_cop = targeted_diag["mode3_short_buffer_le16m"]["copula"]
    print(
        f"short_buffer <= 16m | "
        f"indep: Brier={sb_ind['brier']:.5f} AUC={sb_ind['roc_auc']:.4f} ECE={sb_ind['ece_10bin']:.5f} pred={sb_ind['pred_catch_rate']:.4f} vs act={sb_ind['actual_catch_rate']:.4f} | "
        f"copula: Brier={sb_cop['brier']:.5f} AUC={sb_cop['roc_auc']:.4f} ECE={sb_cop['ece_10bin']:.5f} pred={sb_cop['pred_catch_rate']:.4f}",
        flush=True,
    )
    m1 = targeted_diag["mode1_tail_and_ld"]
    m2 = targeted_diag["mode2_edge_attention_and_knockon"]
    print(
        f"Mode 1 (Tail/LD) | test_LD: CRPS={m1['test_long_distance']['crps_min']:.4f} bias={m1['test_long_distance']['bias_min']:+.3f} "
        f"Cov90={m1['test_long_distance']['cov_le_q90']:.4f} Cov80={m1['test_long_distance']['cov_q10_q90']:.4f} | "
        f"sr_h>210m: {m1['sr_h_arr_gt210m']} | sr_1leg: {m1['sr_1leg']}",
        flush=True,
    )
    print(
        f"Mode 2 (Edge/KO) | gates={m2['edge_type_gates']['layer_mean_gates']} | "
        f"KO overall={m2['knockon_overall']['crps_min']:.4f}(bias={m2['knockon_overall']['bias_min']:+.3f}) | "
        f"n_conf>=2={m2['knockon_by_conflict_slice']['n_conflict_ge2'].get('crps_min')}",
        flush=True,
    )
    print(
        f"sample_routes_test (432 itins) | "
        f"indep: MissBr(ML)={indep_sr['missed_conn_brier_multileg']:.5f} MissAUC(ML)={indep_sr['missed_conn_auc_multileg']:.4f} | "
        f"copula: MissBr(ML)={cop_sr['missed_conn_brier_multileg']:.5f} MissAUC(ML)={cop_sr['missed_conn_auc_multileg']:.4f} | "
        f"joint_mc: MissBr(ML)={cop_sr['joint_itinerary_mc']['missed_conn_brier_multileg']:.5f} "
        f"MissAUC(ML)={cop_sr['joint_itinerary_mc']['missed_conn_auc_multileg']:.4f}",
        flush=True,
    )
    if ITER2_RESULTS_PATH.exists():
        with ITER2_RESULTS_PATH.open("r", encoding="utf-8") as f:
            i2 = json.load(f).get("headline", {})
        i3 = indep_payload["headline"]
        print(
            f"Delta vs Iter 2 | CRPS: {i3['crps_min'] - i2.get('crps_min', i3['crps_min']):+.4f} | "
            f"KO CRPS: {i3['ko_crps_min'] - i2.get('ko_crps_min', i3['ko_crps_min']):+.4f} | "
            f"TrBr(indep): {i3['tr_brier'] - i2.get('tr_brier', i3['tr_brier']):+.5f} | "
            f"TrBr(cop): {cop_tr['brier'] - i2.get('tr_brier', cop_tr['brier']):+.5f}",
            flush=True,
        )
    print(f"[iter3] Complete in {round(time.time() - t_all, 2)}s! (free disk: {free_after:.2f} GiB)", flush=True)


if __name__ == "__main__":
    main()
