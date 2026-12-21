"""Phase 0.5 Spike 4: A0 (Right-Censored Analytic Hurdle-MoLN) & A2 (Dual-Mode Cancel Head).

Runs clean, apples-to-apples comparisons on the exact same train/val/test split
(``data/processed/features/``: 5.03M train / 1.45M val / 2.05M test), backbone
(4-block ResMLP, d_model=256), epochs, batch size, optimizer, and random seed on MPS.

Experiments:
  A0 — Delay head comparison (identical backbone & data, no feed augs):
    (a) baseline_20bin: 20-bin discrete softmax head (0.35 CE + 0.65 discrete CRPS)
    (b) current_moln:   train_hurdle_moln.py shifted Hurdle-MoLN (delta=-5.0m, Dirac 0.0, uncensored, K=4)
    (c) censored_moln:  v2 right-censored analytic Hurdle-MoLN (delta=-15.0m, T_max=240.0m,
                        0.5m-wide Uniform[-0.25, +0.25] spike, explicit right-censor mass at T_max,
                        sigma in [0.05, 1.5], K=4, exact closed-form analytic CRPS)
    Plus unit verification of (c) analytic CRPS vs high-resolution quadrature (max_abs_diff < 1e-3).

  A2 — Cancel head comparison (identical backbone & data, v2 censored Hurdle-MoLN delay head):
    (1) std_no_aug: Standard single-logit cancel head, NO feed-schema parity augmentations
    (2) std_aug:    Standard single-logit cancel head, WITH Phase 0.5 feed-schema parity augmentations
    (3) dual_aug:   Dual-mode cancel head (z_can = z_intr + sigmoid(z_g) * z_feed),
                    WITH Phase 0.5 feed-schema parity augmentations
    Evaluated on: clean, pb_canceled_trips=0, obs_upstream=1 & ris_can=0,
                  obs_upstream=1 & no_cancel_feeds, and all_feeds_dropped.

Usage (macOS MPS):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  KMP_DUPLICATE_LIB_OK=TRUE python3 -m pipeline.phase05.a0_a2_spike --device mps
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import ndtr as scipy_ndtr
from scipy.stats import rankdata

# ---------------------------------------------------------------------------
# Constants (verbatim from pipeline/models/common.py — zero duckdb/sklearn dep)
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent.parent
PROC_DIR = ROOT / "data" / "processed"
FEAT_DIR = PROC_DIR / "features"
SNAP_DIR = PROC_DIR / "snapshots"
OUT_JSON = PROC_DIR / "phase05_spikes" / "a0_a2_spike.json"
TMP_CKPT_DIR = Path(".tmp/phase05_a0_a2")

BIN_EDGES = np.array(
    [
        -np.inf, 0.5, 1.5, 2.5, 3.5, 4.5, 6.5, 8.5, 11.5, 15.5, 20.5,
        26.5, 35.5, 45.5, 60.5, 75.5, 95.5, 120.5, 150.5, 180.5, np.inf,
    ],
    dtype=np.float64,
)
BIN_CENTERS = np.array(
    [
        0.0, 1.0, 2.0, 3.0, 4.0, 5.5, 7.5, 10.0, 13.5, 18.0,
        23.5, 31.0, 40.5, 53.0, 68.0, 85.5, 108.0, 135.5, 165.5, 210.0,
    ],
    dtype=np.float64,
)
NUM_BINS = len(BIN_CENTERS)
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


def delay_to_bin(y_delay: np.ndarray) -> np.ndarray:
    arr = np.asarray(y_delay, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=181.0, neginf=0.0)
    return np.digitize(arr, BIN_EDGES[1:-1], right=True).astype(np.int32)


def compute_pmf_crps(
    pmf: np.ndarray,
    y_true: np.ndarray,
    centers: np.ndarray = BIN_CENTERS,
    chunk_size: int = 200_000,
) -> float:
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

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)

# 12-point Gauss-Legendre nodes/weights on [0, 1] for exact Plackett Phi_2 integral
_GL_X_NP, _GL_W_NP = np.polynomial.legendre.leggauss(12)
_GL_U_CPU = torch.tensor(0.5 * (_GL_X_NP + 1.0), dtype=torch.float32)
_GL_W_CPU = torch.tensor(0.5 * _GL_W_NP, dtype=torch.float32)
_GL_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

# Phase 0.5 feed-schema parity augmentation probabilities
AUG_PROBS = {
    "drop_trip_cancel_flag": 0.35,
    "drop_upstream_cancels": 0.30,
    "prune_past_stops": 0.40,
    "cause_staleness_and_drop": 0.45,
}

# Columns involved in feed-schema parity augmentations & dual-mode cancel head
FEED_CANCEL_FLAG_COLS = ("is_canceled_ris", "iris_has_cancel_code", "umlauf_is_canceled_ris")
PAST_STOP_DROP_COLS = (
    "d_obs_upstream",
    "d_obs_arr_last",
    "d_obs_dep_last",
    "obs_age_min",
    "dwell_recovery_min",
    "v_delay",
)
FEED_AVAIL_COLS = (
    "is_canceled_ris",
    "iris_has_cancel_code",
    "umlauf_is_canceled_ris",
    "has_ris_snapshot",
    "has_obs_upstream",
    "has_iris_feed",
    "ris_age_min",
    "obs_age_min",
    "iris_latest_age_min",
)


# ---------------------------------------------------------------------------
# Pure-NumPy / SciPy Metric Helpers (no sklearn dependency / OpenMP conflicts)
# ---------------------------------------------------------------------------


def _norm_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x * _INV_SQRT2))


def _log_ndtr_safe(x: torch.Tensor) -> torch.Tensor:
    """MPS- and ONNX-compatible log(Phi(x)) with zero overflow/underflow.

    Uses ``erf`` for ``x >= -5.0`` and Mills-ratio asymptotic expansion for ``x < -5.0``
    (pure arithmetic + log + erf, avoiding ``aten::special_log_ndtr`` which is missing on MPS).
    """
    tail = x < -4.0
    xs = torch.where(tail, x, torch.full_like(x, -4.0))
    inv_x2 = 1.0 / (xs * xs)
    mills = 1.0 - inv_x2 * (1.0 - inv_x2 * (3.0 - inv_x2 * (15.0 - 105.0 * inv_x2)))
    log_tail = -0.5 * xs * xs - torch.log(-xs) - _LOG_SQRT_2PI + torch.log(mills.clamp(min=1e-6))
    xc = torch.where(tail, torch.full_like(x, -4.0), x)
    log_mid = torch.log(_norm_cdf(xc).clamp(min=1e-12))
    return torch.where(tail, log_tail, log_mid)


def _get_gl(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    pair = _GL_CACHE.get(device)
    if pair is None:
        pair = (_GL_U_CPU.to(device), _GL_W_CPU.to(device))
        _GL_CACHE[device] = pair
    return pair


def _biv_norm_cdf_pos(h: torch.Tensor, k: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """Exact bivariate standard normal CDF Phi_2(h, k; rho) for rho in [0, 1).

    Uses Plackett's integral identity evaluated via 12-point Gauss-Legendre quadrature
    over [0, arcsin(rho)], accurate to ~1e-9 in pure differentiable PyTorch ops (MPS-safe).
    """
    gl_u, gl_w = _get_gl(h.device)
    base = _norm_cdf(h) * _norm_cdf(k)
    theta_max = torch.asin(rho.clamp(0.0, 0.999999))
    t = theta_max.unsqueeze(-1) * gl_u
    st = torch.sin(t)
    ct2 = (torch.cos(t) ** 2).clamp(min=1e-7)
    num = h.unsqueeze(-1) ** 2 + k.unsqueeze(-1) ** 2 - 2.0 * h.unsqueeze(-1) * k.unsqueeze(-1) * st
    integ = torch.exp((-0.5 * num / ct2).clamp(min=-80.0))
    val = base + (theta_max / (2.0 * math.pi)) * torch.sum(integ * gl_w, dim=-1)
    return val.clamp(0.0, 1.0)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (float(n_pos) * float(n_neg))
    return float(auc)


def _ece_10bin_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    bins = np.minimum((p * 10.0).astype(np.int32), 9)
    ece = 0.0
    for b in range(10):
        m = bins == b
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def _binary_logloss_np(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-6) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _cancel_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_true, dtype=np.float64)
    true_rate = float(np.mean(y))
    mean_p = float(np.mean(p))
    return {
        "n": int(len(y)),
        "true_rate": round(true_rate, 6),
        "mean_p": round(mean_p, 6),
        "pred_over_true": round(mean_p / max(true_rate, 1e-9), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 6),
        "logloss": round(_binary_logloss_np(y, p), 6),
        "auc": round(_roc_auc_np(y_true, p), 5),
        "ece": round(_ece_10bin_np(y_true, p), 6),
    }


def _pit_stats(u: np.ndarray) -> dict[str, float]:
    """Compute calibration diagnostics from randomized PIT values u in [0, 1]."""
    u_s = np.sort(np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0))
    n = len(u_s)
    if n == 0:
        return {"pit_mean": 0.0, "pit_std": 0.0, "pit_ks": 0.0, "cov_80": 0.0, "cov_90": 0.0}
    # Subsample deterministically if huge for fast KS
    if n > 200_000:
        idx = np.linspace(0, n - 1, 200_000, dtype=np.int64)
        us = u_s[idx]
    else:
        us = u_s
    m = len(us)
    ecdf_hi = np.arange(1, m + 1, dtype=np.float64) / m
    ecdf_lo = np.arange(0, m, dtype=np.float64) / m
    ks = float(np.max(np.maximum(np.abs(ecdf_hi - us), np.abs(us - ecdf_lo))))
    return {
        "pit_mean": round(float(np.mean(u_s)), 4),
        "pit_std": round(float(np.std(u_s)), 4),
        "pit_ks": round(ks, 4),
        "cov_80": round(float(np.mean((u_s >= 0.10) & (u_s <= 0.90))), 4),
        "cov_90": round(float(np.mean((u_s >= 0.05) & (u_s <= 0.95))), 4),
    }


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_arg)


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _empty_cache(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Delay Head Losses & Exact Analytic CRPS
# ---------------------------------------------------------------------------


def _expected_abs_sln_minus_y_uncens(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    y_val: torch.Tensor,
    shift: float,
) -> torch.Tensor:
    """Verbatim from pipeline/models/train_hurdle_moln.py:94-116."""
    if y_val.ndim < mu.ndim:
        y_val = y_val.unsqueeze(-1)
    y_t = y_val - float(shift)
    m = torch.exp((mu + 0.5 * sigma * sigma).clamp(max=12.0))
    pos = y_t > 1e-9
    y_safe = torch.where(pos, y_t, torch.ones_like(y_t))
    z = (torch.log(y_safe) - mu) / sigma
    term_pos = y_safe * (2.0 * _norm_cdf(z) - 1.0) + m * (1.0 - 2.0 * _norm_cdf(z - sigma))
    term_nonpos = m - y_t
    return torch.where(pos, term_pos, term_nonpos)


def hurdle_moln_uncensored_crps(
    w0: torch.Tensor,
    w_mix: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    y: torch.Tensor,
    *,
    shift: float = -5.0,
    hurdle_pos: float = 0.0,
) -> torch.Tensor:
    """Current train_hurdle_moln.py exact analytic CRPS (Dirac at 0, uncensored, sigma in [1e-3, 3.0])."""
    w0_f = w0.float()
    w_f = w_mix.float()
    mu_f = mu.float()
    sig_f = sigma.float().clamp(min=1e-3, max=3.0)
    y_f = y.float()

    e_k_y = _expected_abs_sln_minus_y_uncens(mu_f, sig_f, y_f, shift=shift)
    term_data = w0_f * torch.abs(y_f - float(hurdle_pos)) + torch.sum(w_f * e_k_y, dim=-1)

    h_tensor = torch.full_like(y_f, float(hurdle_pos))
    e_k_h = _expected_abs_sln_minus_y_uncens(mu_f, sig_f, h_tensor, shift=shift)
    cross_hurdle = 2.0 * w0_f * torch.sum(w_f * e_k_h, dim=-1)

    m = torch.exp((mu_f + 0.5 * sig_f * sig_f).clamp(max=12.0))
    s2 = sig_f * sig_f
    s_ij = torch.sqrt(s2.unsqueeze(2) + s2.unsqueeze(1) + 1e-12)
    arg_i = (mu_f.unsqueeze(1) - mu_f.unsqueeze(2) - s2.unsqueeze(2)) / s_ij
    arg_j = (mu_f.unsqueeze(2) - mu_f.unsqueeze(1) - s2.unsqueeze(1)) / s_ij
    e_min = m.unsqueeze(2) * _norm_cdf(arg_i) + m.unsqueeze(1) * _norm_cdf(arg_j)
    e_abs_ij = m.unsqueeze(2) + m.unsqueeze(1) - 2.0 * e_min
    pair_ln = torch.sum((w_f.unsqueeze(2) * w_f.unsqueeze(1)) * e_abs_ij, dim=(-2, -1))

    return (term_data - 0.5 * (cross_hurdle + pair_ln)).clamp(min=0.0)


def hurdle_moln_censored_crps(
    w0: torch.Tensor,
    w_mix: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    y: torch.Tensor,
    *,
    delta: float = -15.0,
    t_max: float = 240.0,
    half_w: float = 0.25,
) -> torch.Tensor:
    """v2 exact closed-form right-censored analytic CRPS.

    Distribution:
      F(x) = w_0 * Uniform[-half_w, +half_w]
           + sum_{k=1}^K w_k * min(t_max, delta + exp(mu_k + sigma_k * Z))

    Properties:
      - Smooth 0.5m-wide interval spike around 0.0 (zero Dirac singularity; safe for sub-minute feeds).
      - Support strictly on (delta, t_max] with explicit right-censor point mass
        p_{k,cens} = 1 - Phi((ln(t_max - delta) - mu_k) / sigma_k) at t_max.
      - Strict sigma bounds [0.05, 1.5]; exact bounded E[T] in [delta, t_max] (zero exp(12) blowups).
      - Exact analytic energy-score CRPS using Plackett's bivariate normal CDF identity.
    """
    m_cap = float(t_max - delta)
    log_m_cap = math.log(m_cap)
    a0, b0 = -float(half_w), float(half_w)
    a_t, b_t = a0 - float(delta), b0 - float(delta)
    width = 2.0 * float(half_w)

    w0_f = w0.float()
    w_f = w_mix.float()
    mu_f = mu.float().clamp(-3.0, 7.0)
    sig_f = sigma.float().clamp(0.05, 1.5)
    y_f = y.float()

    # Right-censored component mean: E[V_k] = m_k * Phi(z_max - s_k) + M * (1 - Phi(z_max))
    z_max = (log_m_cap - mu_f) / sig_f
    p_cens = 1.0 - _norm_cdf(z_max)
    log_m = mu_f + 0.5 * sig_f * sig_f
    m_trunc = torch.exp((log_m + _log_ndtr_safe(z_max - sig_f)).clamp(max=40.0))
    e_v = m_trunc + m_cap * p_cens  # (B, K) strictly in (0, M]

    # Term 1a: E[|U_0 - y|] for U_0 ~ Uniform[-half_w, +half_w]
    in_u = (y_f > a0) & (y_f < b0)
    e_u0_y = torch.where(
        in_u,
        ((y_f - a0) ** 2 + (b0 - y_f) ** 2) / (2.0 * width),
        torch.abs(y_f),
    )

    # Term 1b: E[|X_k - y|] = E[|V_k - y_t|] for V_k = min(U_k, M), y_t = y - delta
    y_t = (y_f - float(delta)).unsqueeze(-1)
    y_t_c = y_t.clamp(min=1e-9, max=m_cap)
    z_y = (torch.log(y_t_c) - mu_f) / sig_f
    cdf_y = _norm_cdf(z_y)
    e_v_ind_y = torch.exp((log_m + _log_ndtr_safe(z_y - sig_f)).clamp(max=40.0))
    e_k_mid = y_t * (2.0 * cdf_y - 1.0) + e_v - 2.0 * e_v_ind_y
    e_k_y = torch.where(y_t <= 0.0, e_v - y_t, torch.where(y_t >= m_cap, y_t - e_v, e_k_mid))

    term_data = w0_f * e_u0_y + torch.sum(w_f * e_k_y, dim=-1)

    # Term 2a: Self hurdle E[|U_0 - U_0'|] = width / 3
    self_u0 = (w0_f * w0_f) * (width / 3.0)

    # Term 2b: Cross hurdle <-> censored SLN: E[|U_0 - X_k|] = E[f_0(delta + V_k)]
    z_a = (math.log(a_t) - mu_f) / sig_f
    z_b = (math.log(b_t) - mu_f) / sig_f
    cdf_a = _norm_cdf(z_a)
    cdf_b = _norm_cdf(z_b)
    p_mid = (cdf_b - cdf_a).clamp(min=0.0)
    i1_a = torch.exp((log_m + _log_ndtr_safe(z_a - sig_f)).clamp(max=40.0))
    i1_b = torch.exp((log_m + _log_ndtr_safe(z_b - sig_f)).clamp(max=40.0))
    log_m2 = 2.0 * mu_f + 2.0 * sig_f * sig_f
    i2_a = torch.exp((log_m2 + _log_ndtr_safe(z_a - 2.0 * sig_f)).clamp(max=40.0))
    i2_b = torch.exp((log_m2 + _log_ndtr_safe(z_b - 2.0 * sig_f)).clamp(max=40.0))
    d_f = float(delta)
    r1 = -d_f * cdf_a - i1_a
    r2 = ((d_f * d_f + float(half_w) ** 2) * p_mid + 2.0 * d_f * (i1_b - i1_a) + (i2_b - i2_a)) / width
    r3 = d_f * (1.0 - p_cens - cdf_b) + (m_trunc - i1_b)
    r4 = float(t_max) * p_cens
    cross_u0 = 2.0 * w0_f * torch.sum(w_f * (r1 + r2 + r3 + r4), dim=-1)

    # Term 2c: Pairwise censored SLN <-> censored SLN:
    # E[|V_i - V_j|] = E[V_i] + E[V_j] - 2 * E[min(U_i, U_j, M)]
    s2 = sig_f * sig_f
    s_ij = torch.sqrt(s2.unsqueeze(2) + s2.unsqueeze(1) + 1e-12)
    h_i = (z_max - sig_f).unsqueeze(2).expand(-1, -1, sig_f.shape[1])
    k_ij = (mu_f.unsqueeze(1) - mu_f.unsqueeze(2) - s2.unsqueeze(2)) / s_ij
    rho_i = sig_f.unsqueeze(2) / s_ij
    biv_i = _biv_norm_cdf_pos(h_i, k_ij, rho_i)
    m_i = torch.exp(log_m.clamp(max=40.0)).unsqueeze(2)
    t_i = m_i * biv_i
    e_min = t_i + t_i.transpose(1, 2) + m_cap * (p_cens.unsqueeze(2) * p_cens.unsqueeze(1))
    e_abs_ij = (e_v.unsqueeze(2) + e_v.unsqueeze(1) - 2.0 * e_min).clamp(min=0.0)
    pair_ln = torch.sum((w_f.unsqueeze(2) * w_f.unsqueeze(1)) * e_abs_ij, dim=(-2, -1))

    return (term_data - 0.5 * (self_u0 + cross_u0 + pair_ln)).clamp(min=0.0)


def discrete_20bin_crps_torch(
    pmf: torch.Tensor,
    y: torch.Tensor,
    centers: torch.Tensor,
    diff_mat: torch.Tensor,
) -> torch.Tensor:
    term1 = torch.sum(pmf * torch.abs(centers.unsqueeze(0) - y.unsqueeze(1)), dim=-1)
    spread = 0.5 * torch.sum((pmf @ diff_mat) * pmf, dim=-1)
    return (term1 - spread).clamp(min=0.0)


def moln_to_20bin_pmf_np(
    w0: np.ndarray,
    w_mix: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    *,
    shift: float,
    half_w: float,
    t_max: float | None,
    edges: np.ndarray = BIN_EDGES,
    eps: float = 1e-7,
) -> np.ndarray:
    """Project either uncensored Dirac (half_w=0) or v2 censored Uniform spike onto 20-bin grid."""
    inner = edges[1:-1].astype(np.float64)  # (19,)
    if half_w > 0.0:
        cdf_h = np.clip((inner + half_w) / (2.0 * half_w), 0.0, 1.0)[None, :]
    else:
        cdf_h = (inner >= 0.0).astype(np.float64)[None, :]

    e_s = inner - float(shift)
    pos = e_s > 1e-9
    log_es = np.log(np.where(pos, e_s, 1.0))[None, None, :]
    z = (log_es - mu[:, :, None].astype(np.float64)) / sigma[:, :, None].astype(np.float64)
    cdf_k = np.where(pos[None, None, :], scipy_ndtr(z), 0.0)
    if t_max is not None:
        cdf_k = np.where(inner[None, None, :] >= float(t_max), 1.0, cdf_k)
    cdf_inner = w0[:, None].astype(np.float64) * cdf_h + np.sum(w_mix[:, :, None].astype(np.float64) * cdf_k, axis=1)
    n = len(w0)
    cdf_all = np.concatenate([np.zeros((n, 1)), np.clip(cdf_inner, 0.0, 1.0), np.ones((n, 1))], axis=1)
    pmf = np.clip(cdf_all[:, 1:] - cdf_all[:, :-1], eps, None)
    return (pmf / pmf.sum(axis=1, keepdims=True)).astype(np.float32)


# ---------------------------------------------------------------------------
# Unit-Level Numerical Quadrature Verification for Censored Analytic CRPS
# ---------------------------------------------------------------------------


def _quad_crps_censored(
    w0: float,
    w_mix: list[float],
    mu: list[float],
    sigma: list[float],
    y: float,
    delta: float = -15.0,
    t_max: float = 240.0,
    half_w: float = 0.25,
    n_pts: int = 4000,
) -> float:
    pts_parts = [
        np.linspace(delta, -1.0, n_pts // 4),
        np.linspace(-1.0, 1.0, n_pts // 4),
        np.linspace(1.0, 30.0, n_pts // 4),
        np.linspace(30.0, t_max, n_pts // 4),
        np.array([t_max - 1e-7, t_max]),
    ]
    if delta < y < t_max:
        pts_parts.append(np.array([y - 1e-7, y, y + 1e-7]))
    t = np.unique(np.concatenate(pts_parts))
    f = w0 * np.clip((t + half_w) / (2.0 * half_w), 0.0, 1.0)
    t_s = t - delta
    for k in range(len(w_mix)):
        fk = np.where(t_s > 0.0, scipy_ndtr((np.log(np.maximum(t_s, 1e-12)) - mu[k]) / sigma[k]), 0.0)
        f = f + w_mix[k] * fk
    ind = (t >= y).astype(np.float64)
    crps = float(np.trapezoid((f - ind) ** 2, t))
    if y < delta:
        crps += delta - y
    elif y > t_max:
        crps += y - t_max
    return crps


def verify_censored_analytic_crps() -> dict[str, Any]:
    """Verify exact closed-form right-censored CRPS vs 4000-pt quadrature and gradient finiteness."""
    # Verify _log_ndtr_safe accuracy vs scipy
    from scipy.special import log_ndtr as scipy_log_ndtr

    xs_cpu = torch.linspace(-20.0, 10.0, 1001)
    log_ndtr_err = float(np.max(np.abs(_log_ndtr_safe(xs_cpu).numpy() - scipy_log_ndtr(xs_cpu.numpy()))))

    cases = [
        (0.40, [0.30, 0.15, 0.10, 0.05], [2.70, 2.80, 3.30, 4.50], [0.05, 0.30, 0.60, 1.00], 0.00),
        (0.40, [0.30, 0.15, 0.10, 0.05], [2.70, 2.80, 3.30, 4.50], [0.05, 0.30, 0.60, 1.00], 0.12),
        (0.40, [0.30, 0.15, 0.10, 0.05], [2.70, 2.80, 3.30, 4.50], [0.05, 0.30, 0.60, 1.00], -0.24),
        (0.15, [0.20, 0.25, 0.25, 0.15], [2.00, 3.00, 4.20, 5.80], [0.40, 0.80, 1.20, 1.50], 240.0),
        (0.15, [0.20, 0.25, 0.25, 0.15], [2.00, 3.00, 4.20, 5.80], [0.40, 0.80, 1.20, 1.50], 300.0),
        (0.05, [0.25, 0.25, 0.25, 0.20], [-2.00, 1.00, 3.50, 7.00], [0.05, 0.50, 1.00, 1.50], -10.0),
        (0.05, [0.25, 0.25, 0.25, 0.20], [-2.00, 1.00, 3.50, 7.00], [0.05, 0.50, 1.00, 1.50], -25.0),
        (0.90, [0.025, 0.025, 0.025, 0.025], [2.70, 2.71, 2.72, 2.73], [0.05, 0.05, 0.05, 0.05], -0.25),
        (0.00, [0.25, 0.25, 0.25, 0.25], [5.50, 6.00, 6.50, 7.00], [0.20, 0.50, 1.00, 1.50], 239.0),
        (0.35, [0.20, 0.20, 0.15, 0.10], [2.60, 2.90, 3.60, 4.80], [0.15, 0.45, 0.75, 1.10], 18.70),
        (0.20, [0.20, 0.20, 0.20, 0.20], [2.50, 3.20, 4.00, 5.20], [0.10, 0.50, 1.00, 1.50], -15.0),
        (0.50, [0.15, 0.15, 0.10, 0.10], [2.708, 2.90, 3.40, 4.10], [0.08, 0.35, 0.70, 1.20], 6.50),
    ]
    w0 = torch.tensor([c[0] for c in cases], dtype=torch.float32)
    wm = torch.tensor([c[1] for c in cases], dtype=torch.float32)
    mu = torch.tensor([c[2] for c in cases], dtype=torch.float32, requires_grad=True)
    sg = torch.tensor([c[3] for c in cases], dtype=torch.float32, requires_grad=True)
    yy = torch.tensor([c[4] for c in cases], dtype=torch.float32)
    crps_an = hurdle_moln_censored_crps(w0, wm, mu, sg, yy)
    crps_an.sum().backward()
    grads_finite = bool(torch.isfinite(mu.grad).all() and torch.isfinite(sg.grad).all())
    assert grads_finite, "Non-finite gradients in hurdle_moln_censored_crps!"

    rows = []
    diffs = []
    for i, c in enumerate(cases):
        cq = _quad_crps_censored(c[0], c[1], c[2], c[3], c[4])
        ca = float(crps_an[i].item())
        d = abs(ca - cq)
        diffs.append(d)
        rows.append({"y": c[4], "analytic": round(ca, 6), "quad_4000pt": round(cq, 6), "abs_diff": float(f"{d:.2e}")})

    max_diff = max(diffs)
    assert max_diff < 1e-3, f"Analytic vs quadrature max_abs_diff={max_diff:.2e} >= 1e-3!"
    print(f"[unit_check PASSED] n_cases={len(cases)}, max_abs_diff={max_diff:.2e}, log_ndtr_err={log_ndtr_err:.2e}, grads_finite={grads_finite}", flush=True)
    return {
        "n_cases": len(cases),
        "max_abs_diff": max_diff,
        "mean_abs_diff": float(np.mean(diffs)),
        "log_ndtr_safe_max_err_m20_p10": log_ndtr_err,
        "grads_finite": grads_finite,
        "cases": rows,
    }


# ---------------------------------------------------------------------------
# Fast Data Loading & Train-Only Scaling
# ---------------------------------------------------------------------------


def load_feature_meta() -> tuple[list[str], list[str], list[str]]:
    manifest = json.loads((FEAT_DIR / "feature_manifest.json").read_text(encoding="utf-8"))
    all_cols = list(manifest["all_cols"])
    cat_cols = [c for c in ALL_CATEGORICAL_COLS if c in all_cols]
    num_cols = [c for c in all_cols if c not in ALL_CATEGORICAL_COLS]
    nullable_cols = [c for c in num_cols if c in NULLABLE_CONTINUOUS_COLS]
    return num_cols, nullable_cols, cat_cols


def compute_scaler(
    train_path: Path,
    num_cols: list[str],
    nullable_cols: list[str],
    cat_cols: list[str],
    sample_rows: int = 400_000,
) -> dict[str, Any]:
    pf = pq.ParquetFile(train_path)
    step_rg = max(1, pf.num_row_groups // 16)
    cols = num_cols + cat_cols
    chunks: list[dict[str, np.ndarray]] = []
    acc = 0
    for rg in range(0, pf.num_row_groups, step_rg):
        tbl = pf.read_row_group(rg, columns=cols)
        chunks.append({c: tbl[c].to_numpy(zero_copy_only=False) for c in cols})
        acc += tbl.num_rows
        if acc >= sample_rows:
            break
    null_set = set(nullable_cols)
    mean = np.zeros(len(num_cols), dtype=np.float32)
    std = np.ones(len(num_cols), dtype=np.float32)
    for j, c in enumerate(num_cols):
        arr = np.concatenate([ch[c].astype(np.float32) for ch in chunks])
        if c in null_set:
            arr = arr[np.isfinite(arr)]
        else:
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if len(arr) > 0:
            mean[j] = np.float32(np.mean(arr))
            std[j] = np.float32(max(1e-4, float(np.std(arr))))
    cat_vocab = {}
    for c in cat_cols:
        arr = np.concatenate([ch[c].astype(np.int64) for ch in chunks])
        cat_vocab[c] = int(max(4, np.nanmax(arr) + 2))
    return {
        "num_cols": num_cols,
        "nullable_cols": nullable_cols,
        "cat_cols": cat_cols,
        "mean": mean,
        "std": std,
        "cat_vocab": cat_vocab,
    }


def load_split(
    feat_path: Path,
    snap_path: Path,
    scaler: dict[str, Any],
    *,
    max_rows: int | None = None,
) -> dict[str, np.ndarray]:
    num_cols = scaler["num_cols"]
    mask_cols = scaler["nullable_cols"]
    cat_cols = scaler["cat_cols"]
    mean = scaler["mean"]
    std = scaler["std"]
    mask_map = {c: i for i, c in enumerate(mask_cols)}

    pf = pq.ParquetFile(feat_path)
    n = pf.metadata.num_rows if max_rows is None else min(max_rows, pf.metadata.num_rows)
    x_num = np.empty((n, len(num_cols)), dtype=np.float32)
    x_mask = np.empty((n, len(mask_cols)), dtype=np.float32)
    x_cat = np.empty((n, len(cat_cols)), dtype=np.int64)

    read_cols = num_cols + cat_cols
    off = 0
    for rg in range(pf.num_row_groups):
        if off >= n:
            break
        tbl = pf.read_row_group(rg, columns=read_cols)
        take = min(tbl.num_rows, n - off)
        for j, c in enumerate(num_cols):
            arr = tbl[c].to_numpy(zero_copy_only=False)[:take].astype(np.float32)
            isnan = ~np.isfinite(arr)
            if c in mask_map:
                x_mask[off : off + take, mask_map[c]] = isnan.astype(np.float32)
            arr_clean = np.where(isnan, mean[j], arr)
            x_num[off : off + take, j] = np.clip((arr_clean - mean[j]) / std[j], -10.0, 10.0)
        for j, c in enumerate(cat_cols):
            arr = tbl[c].to_numpy(zero_copy_only=False)[:take].astype(np.int64)
            x_cat[off : off + take, j] = np.clip(arr, 0, scaler["cat_vocab"][c] - 1)
        off += take
        del tbl

    snap = pq.read_table(snap_path, columns=["y_delay_min", "y_canceled"]).slice(0, n)
    y_delay = np.nan_to_num(snap["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0)
    y_can = snap["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
    raw_flags = pq.read_table(
        feat_path,
        columns=["is_regional", "is_canceled_ris", "iris_has_cancel_code", "umlauf_is_canceled_ris", "has_obs_upstream"],
    ).slice(0, n)
    return {
        "x_num": x_num,
        "x_mask": x_mask,
        "x_cat": x_cat,
        "y_delay": y_delay,
        "y_can": y_can,
        "is_regional": raw_flags["is_regional"].to_numpy(zero_copy_only=False).astype(np.int8),
        "is_canceled_ris": raw_flags["is_canceled_ris"].to_numpy(zero_copy_only=False).astype(np.int8),
        "iris_has_cancel_code": raw_flags["iris_has_cancel_code"].to_numpy(zero_copy_only=False).astype(np.int8),
        "umlauf_is_canceled_ris": raw_flags["umlauf_is_canceled_ris"].to_numpy(zero_copy_only=False).astype(np.int8),
        "has_obs_upstream": raw_flags["has_obs_upstream"].to_numpy(zero_copy_only=False).astype(np.int8),
    }


# ---------------------------------------------------------------------------
# Phase 0.5 Feed-Schema Parity Augmentation Spec (Inputs Only!)
# ---------------------------------------------------------------------------


class FeedAugSpec:
    """Precomputed index & zero-z-value tensors for GPU/MPS-vectorized input augmentations."""

    def __init__(self, scaler: dict[str, Any], device: torch.device) -> None:
        num_cols = scaler["num_cols"]
        mask_cols = scaler["nullable_cols"]
        mean = scaler["mean"]
        std = scaler["std"]
        n_map = {c: i for i, c in enumerate(num_cols)}
        m_map = {c: i for i, c in enumerate(mask_cols)}

        def z_of_zero(cols: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
            idx = torch.tensor([n_map[c] for c in cols], dtype=torch.long, device=device)
            z0 = torch.tensor([float(np.clip((0.0 - mean[n_map[c]]) / std[n_map[c]], -10.0, 10.0)) for c in cols], dtype=torch.float32, device=device)
            return idx, z0

        # 1. drop_trip_cancel_flag
        self.trip_can_idx, self.trip_can_z0 = z_of_zero(["is_canceled_ris"])
        # 2. drop_upstream_cancels
        self.up_can_idx, self.up_can_z0 = z_of_zero(["umlauf_is_canceled_ris"])
        # 3. prune_past_stops
        self.past_flag_idx, self.past_flag_z0 = z_of_zero(["has_obs_upstream"])
        past_cont = [c for c in PAST_STOP_DROP_COLS if c in n_map]
        self.past_num_idx = torch.tensor([n_map[c] for c in past_cont], dtype=torch.long, device=device)
        self.past_mask_idx = torch.tensor([m_map[c] for c in past_cont if c in m_map], dtype=torch.long, device=device)
        # 4. cause_staleness_and_drop
        iris_zero_cols = [c for c in num_cols if (c.startswith("iris_") and c != "iris_latest_age_min") or c == "has_iris_feed"]
        self.iris_idx, self.iris_z0 = z_of_zero(iris_zero_cols)
        self.iris_age_num_idx = torch.tensor([n_map["iris_latest_age_min"]], dtype=torch.long, device=device)
        self.iris_age_mask_idx = torch.tensor([m_map["iris_latest_age_min"]], dtype=torch.long, device=device)

        # Dual-mode feed-flag blinding indices (all 3 explicit cancel indicators)
        self.blind_can_idx, self.blind_can_z0 = z_of_zero(list(FEED_CANCEL_FLAG_COLS))
        # Feed availability/cancel indices passed to z_g & z_feed
        self.feed_num_idx = torch.tensor([n_map[c] for c in FEED_AVAIL_COLS], dtype=torch.long, device=device)
        self.feed_mask_idx = torch.tensor([m_map[c] for c in FEED_AVAIL_COLS if c in m_map], dtype=torch.long, device=device)
        self.n_feed_dim = len(self.feed_num_idx) + len(self.feed_mask_idx)

    def apply_train_augs(
        self,
        xn: torch.Tensor,
        xm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = xn.shape[0]
        dev = xn.device
        xn = xn.clone()
        xm = xm.clone()

        # 1. drop_trip_cancel_flag (p=0.35)
        m1 = torch.rand(bsz, 1, device=dev) < AUG_PROBS["drop_trip_cancel_flag"]
        if torch.any(m1):
            xn[:, self.trip_can_idx] = torch.where(m1, self.trip_can_z0, xn[:, self.trip_can_idx])

        # 2. drop_upstream_cancels (p=0.30)
        m2 = torch.rand(bsz, 1, device=dev) < AUG_PROBS["drop_upstream_cancels"]
        if torch.any(m2):
            xn[:, self.up_can_idx] = torch.where(m2, self.up_can_z0, xn[:, self.up_can_idx])

        # 3. prune_past_stops (p=0.40)
        m3 = torch.rand(bsz, 1, device=dev) < AUG_PROBS["prune_past_stops"]
        if torch.any(m3):
            xn[:, self.past_flag_idx] = torch.where(m3, self.past_flag_z0, xn[:, self.past_flag_idx])
            xn[:, self.past_num_idx] = torch.where(m3, torch.zeros_like(xn[:, self.past_num_idx]), xn[:, self.past_num_idx])
            if len(self.past_mask_idx) > 0:
                xm[:, self.past_mask_idx] = torch.where(m3, torch.ones_like(xm[:, self.past_mask_idx]), xm[:, self.past_mask_idx])

        # 4. cause_staleness_and_drop (p=0.45)
        m4 = torch.rand(bsz, 1, device=dev) < AUG_PROBS["cause_staleness_and_drop"]
        if torch.any(m4):
            xn[:, self.iris_idx] = torch.where(m4, self.iris_z0, xn[:, self.iris_idx])
            xn[:, self.iris_age_num_idx] = torch.where(m4, torch.zeros_like(xn[:, self.iris_age_num_idx]), xn[:, self.iris_age_num_idx])
            xm[:, self.iris_age_mask_idx] = torch.where(m4, torch.ones_like(xm[:, self.iris_age_mask_idx]), xm[:, self.iris_age_mask_idx])

        return xn, xm

    def apply_eval_scenario(
        self,
        xn: torch.Tensor,
        xm: torch.Tensor,
        scenario: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if scenario == "clean":
            return xn, xm
        xn = xn.clone()
        xm = xm.clone()
        if scenario == "pb_canceled_trips_0":
            xn[:, self.trip_can_idx] = self.trip_can_z0
        elif scenario == "all_feeds_dropped":
            xn[:, self.trip_can_idx] = self.trip_can_z0
            xn[:, self.up_can_idx] = self.up_can_z0
            xn[:, self.iris_idx] = self.iris_z0
            xn[:, self.iris_age_num_idx] = 0.0
            xm[:, self.iris_age_mask_idx] = 1.0
        else:
            raise ValueError(f"Unknown eval scenario: {scenario}")
        return xn, xm

    def blind_cancel_flags(self, xn: torch.Tensor) -> torch.Tensor:
        out = xn.clone()
        out[:, self.blind_can_idx] = self.blind_can_z0
        return out

    def extract_feed_vec(self, xn: torch.Tensor, xm: torch.Tensor) -> torch.Tensor:
        return torch.cat([xn[:, self.feed_num_idx], xm[:, self.feed_mask_idx]], dim=-1)


# ---------------------------------------------------------------------------
# Shared Backbone + Interchangeable Delay & Cancel Heads
# ---------------------------------------------------------------------------


class _ResMLPBlock(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.fc2 = nn.Linear(d_model * 2, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.gelu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        return x + self.drop(h)


class SpikeModel(nn.Module):
    """Unified 4-block ResMLP (d_model=256) matching train_hurdle_moln.py with switchable heads."""

    def __init__(
        self,
        n_num: int,
        n_mask: int,
        cat_vocabs: list[int],
        *,
        delay_head: str,   # "20bin" | "moln_current" | "moln_censored"
        cancel_head: str,  # "standard" | "dual_mode"
        n_feed_dim: int = 12,
        d_model: int = 256,
        n_blocks: int = 4,
        n_components: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.delay_head = delay_head
        self.cancel_head = cancel_head
        self.n_components = n_components

        self.cat_embs = nn.ModuleList([nn.Embedding(v, 16) for v in cat_vocabs])
        in_dim = n_num + n_mask + 16 * len(cat_vocabs)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([_ResMLPBlock(d_model, dropout=dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(d_model)

        if delay_head == "20bin":
            self.delay_proj = nn.Linear(d_model, NUM_BINS)
        elif delay_head in ("moln_current", "moln_censored"):
            # hurdle_logit (1) + mix_logits (K) + mu (K) + raw_sigma (K)
            out_d = 1 + 3 * n_components
            self.delay_proj = nn.Linear(d_model, out_d)
            nn.init.zeros_(self.delay_proj.weight)
            bias = np.zeros(out_d, dtype=np.float32)
            bias[0] = -0.4  # w0 ~ 0.40
            if delay_head == "moln_current":
                # delta = -5.0m -> delays ~ [0.3, 2.5, 9, 30]
                anchors = np.log(np.array([5.3, 7.5, 14.0, 35.0][:n_components], dtype=np.float32))
                # Match physical spread (~[1.2, 2.5, 6.0, 21]m): sigma = [0.22, 0.33, 0.43, 0.60]
                raw_sig = np.array([-1.9, -1.2, -0.8, -0.4][:n_components], dtype=np.float32)
            else:
                # delta = -15.0m -> delays ~ [0.3, 2.5, 9, 30]
                anchors = np.log(np.array([15.3, 17.5, 24.0, 45.0][:n_components], dtype=np.float32))
                # Match physical spread (~[1.4, 2.8, 7.2, 27]m): sigma = [0.09, 0.16, 0.30, 0.60]
                raw_sig = np.array([-3.2, -2.1, -1.2, -0.3][:n_components], dtype=np.float32)
            bias[1 + n_components : 1 + 2 * n_components] = anchors
            bias[1 + 2 * n_components : 1 + 3 * n_components] = raw_sig
            with torch.no_grad():
                self.delay_proj.bias.copy_(torch.tensor(bias))
        else:
            raise ValueError(f"Unknown delay_head: {delay_head}")

        if cancel_head == "standard":
            self.cancel_proj = nn.Linear(d_model, 1)
            nn.init.constant_(self.cancel_proj.bias, -3.3)
        elif cancel_head == "dual_mode":
            # z_can = z_intr + sigmoid(z_g) * z_feed
            self.intr_head = nn.Linear(d_model, 1)
            nn.init.constant_(self.intr_head.bias, -3.4)
            self.gate_mlp = nn.Sequential(
                nn.Linear(n_feed_dim, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            self.feed_mlp = nn.Sequential(
                nn.Linear(d_model + n_feed_dim, 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
        else:
            raise ValueError(f"Unknown cancel_head: {cancel_head}")

    def _backbone(self, xn: torch.Tensor, xm: torch.Tensor, xc: torch.Tensor) -> torch.Tensor:
        embs = [emb(xc[:, i]) for i, emb in enumerate(self.cat_embs)]
        h = torch.cat([xn.clamp(-10.0, 10.0), xm, *embs], dim=-1)
        h = self.in_proj(h)
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)

    def forward(
        self,
        xn: torch.Tensor,
        xm: torch.Tensor,
        xc: torch.Tensor,
        *,
        aug_spec: FeedAugSpec | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.cancel_head == "dual_mode":
            assert aug_spec is not None
            # Blind explicit cancel flags inside backbone so z_intr cannot collapse on live pb_canceled_trips=0
            x_feed = aug_spec.extract_feed_vec(xn, xm)
            xn_blind = aug_spec.blind_cancel_flags(xn)
            h = self._backbone(xn_blind, xm, xc)
            z_intr = self.intr_head(h).squeeze(-1).float()
            z_g = self.gate_mlp(x_feed).squeeze(-1).float()
            z_feed = self.feed_mlp(torch.cat([h, x_feed], dim=-1)).squeeze(-1).float()
            z_can = z_intr + torch.sigmoid(z_g) * z_feed
            out: dict[str, torch.Tensor] = {
                "cancel_logit": z_can,
                "z_intr": z_intr,
                "z_gate": torch.sigmoid(z_g),
                "z_feed": z_feed,
            }
        else:
            h = self._backbone(xn, xm, xc)
            out = {"cancel_logit": self.cancel_proj(h).squeeze(-1).float()}

        raw = self.delay_proj(h).float()
        if self.delay_head == "20bin":
            out["delay_logits"] = raw
        else:
            k = self.n_components
            w0 = torch.sigmoid(raw[:, 0])
            pi = F.softmax(raw[:, 1 : 1 + k], dim=-1)
            w_mix = (1.0 - w0).unsqueeze(-1) * pi
            if self.delay_head == "moln_current":
                mu = raw[:, 1 + k : 1 + 2 * k].clamp(-3.0, 6.0)
                sigma = (F.softplus(raw[:, 1 + 2 * k : 1 + 3 * k]) + 0.08).clamp(0.08, 2.5)
            else:
                mu = raw[:, 1 + k : 1 + 2 * k].clamp(-3.0, 7.0)
                sigma = (F.softplus(raw[:, 1 + 2 * k : 1 + 3 * k]) + 0.05).clamp(0.05, 1.5)
            out["w0"] = w0
            out["w_mix"] = w_mix
            out["mu"] = mu
            out["sigma"] = sigma
        return out


# ---------------------------------------------------------------------------
# Prediction & Comprehensive Evaluation (Overall + Slices + Stability + PIT)
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_split(
    model: SpikeModel,
    data: dict[str, np.ndarray],
    aug_spec: FeedAugSpec,
    device: torch.device,
    *,
    scenario: str = "clean",
    batch_size: int = 16_384,
) -> dict[str, np.ndarray]:
    model.eval()
    x_num, x_mask, x_cat = data["x_num"], data["x_mask"], data["x_cat"]
    n = len(x_num)
    res: dict[str, np.ndarray] = {
        "cancel_logit": np.empty(n, dtype=np.float32),
    }
    if model.cancel_head == "dual_mode":
        res["z_intr"] = np.empty(n, dtype=np.float32)
        res["z_gate"] = np.empty(n, dtype=np.float32)
    if model.delay_head == "20bin":
        res["pmf"] = np.empty((n, NUM_BINS), dtype=np.float32)
    else:
        k = model.n_components
        res["w0"] = np.empty(n, dtype=np.float32)
        res["w_mix"] = np.empty((n, k), dtype=np.float32)
        res["mu"] = np.empty((n, k), dtype=np.float32)
        res["sigma"] = np.empty((n, k), dtype=np.float32)

    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        xn = torch.from_numpy(x_num[s:e]).to(device)
        xm = torch.from_numpy(x_mask[s:e]).to(device)
        xc = torch.from_numpy(x_cat[s:e]).to(device)
        xn, xm = aug_spec.apply_eval_scenario(xn, xm, scenario)
        out = model(xn, xm, xc, aug_spec=aug_spec)
        res["cancel_logit"][s:e] = out["cancel_logit"].cpu().numpy()
        if model.cancel_head == "dual_mode":
            res["z_intr"][s:e] = out["z_intr"].cpu().numpy()
            res["z_gate"][s:e] = out["z_gate"].cpu().numpy()
        if model.delay_head == "20bin":
            res["pmf"][s:e] = F.softmax(out["delay_logits"], dim=-1).cpu().numpy()
        else:
            res["w0"][s:e] = out["w0"].cpu().numpy()
            res["w_mix"][s:e] = out["w_mix"].cpu().numpy()
            res["mu"][s:e] = out["mu"].cpu().numpy()
            res["sigma"][s:e] = out["sigma"].cpu().numpy()
    return res


def _moln_cdf_at_scalar(
    w0: np.ndarray,
    w_mix: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    x: np.ndarray | float,
    *,
    shift: float,
    half_w: float,
    t_max: float | None,
) -> np.ndarray:
    xv = np.asarray(x, dtype=np.float64)
    if xv.ndim == 0:
        xv = np.full(len(w0), float(xv), dtype=np.float64)
    if half_w > 0.0:
        f0 = np.clip((xv + half_w) / (2.0 * half_w), 0.0, 1.0)
    else:
        f0 = (xv >= 0.0).astype(np.float64)
    xs = xv - float(shift)
    pos = xs > 1e-9
    log_xs = np.log(np.where(pos, xs, 1.0))[:, None]
    z = (log_xs - mu.astype(np.float64)) / sigma.astype(np.float64)
    fk = np.where(pos[:, None], scipy_ndtr(z), 0.0)
    if t_max is not None:
        fk = np.where((xv >= float(t_max))[:, None], 1.0, fk)
    return w0.astype(np.float64) * f0 + np.sum(w_mix.astype(np.float64) * fk, axis=1)


def _moln_expected_value(
    w0: np.ndarray,
    w_mix: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    *,
    shift: float,
    t_max: float | None,
) -> np.ndarray:
    mu_f = mu.astype(np.float64)
    sg_f = sigma.astype(np.float64)
    wm_f = w_mix.astype(np.float64)
    if t_max is None:
        # Exact train_hurdle_moln.py behavior (with exp clamped at 12.0!)
        m_k = np.exp(np.minimum(mu_f + 0.5 * sg_f * sg_f, 12.0))
        return np.sum(wm_f * (float(shift) + m_k), axis=1)
    # Bounded exact censored expectation: E[V_k] = m_k * Phi(z_max - s_k) + M * (1 - Phi(z_max))
    m_cap = float(t_max - shift)
    z_max = (math.log(m_cap) - mu_f) / sg_f
    p_cens = 1.0 - scipy_ndtr(z_max)
    log_m = mu_f + 0.5 * sg_f * sg_f
    from scipy.special import log_ndtr as scipy_log_ndtr

    m_trunc = np.exp(np.minimum(log_m + scipy_log_ndtr(z_max - sg_f), 40.0))
    e_v = m_trunc + m_cap * p_cens
    return np.sum(wm_f * (float(shift) + e_v), axis=1)


def _moln_median(
    w0: np.ndarray,
    w_mix: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    *,
    shift: float,
    half_w: float,
    t_max: float | None,
    n_iter: int = 24,
) -> np.ndarray:
    lo = np.full(len(w0), float(shift), dtype=np.float64)
    hi = np.full(len(w0), float(t_max) if t_max is not None else 240.0, dtype=np.float64)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        cdf = _moln_cdf_at_scalar(w0, w_mix, mu, sigma, mid, shift=shift, half_w=half_w, t_max=t_max)
        hi = np.where(cdf >= 0.5, mid, hi)
        lo = np.where(cdf < 0.5, mid, lo)
    return 0.5 * (lo + hi)


def evaluate_delay_head(
    delay_head: str,
    preds: dict[str, np.ndarray],
    data: dict[str, np.ndarray],
    device: torch.device,
    *,
    seed: int = 123,
) -> dict[str, Any]:
    """Evaluate CRPS (exact + 20-bin), MAE, Bias, Br>6, Br>15, E[T] stability, and PIT overall + slices."""
    nc = data["y_can"] == 0
    y = data["y_delay"][nc].astype(np.float64)
    reg = data["is_regional"][nc]
    n = len(y)
    rng = np.random.default_rng(seed)
    v_rand = rng.random(n)

    if delay_head == "20bin":
        pmf = preds["pmf"][nc].astype(np.float64)
        # Per-row discrete CRPS vs raw continuous y
        c = BIN_CENTERS.astype(np.float64)
        diff_mat = np.abs(c[:, None] - c[None, :])
        crps_exact = np.empty(n, dtype=np.float64)
        for s in range(0, n, 150_000):
            e = min(n, s + 150_000)
            p_b = pmf[s:e]
            spread = 0.5 * np.sum((p_b @ diff_mat) * p_b, axis=1)
            t1 = np.sum(p_b * np.abs(c[None, :] - y[s:e, None]), axis=1)
            crps_exact[s:e] = np.maximum(t1 - spread, 0.0)
        crps_20bin_vec = crps_exact
        et = pmf @ c
        # Median bin center
        cs = np.cumsum(pmf, axis=1)
        med_idx = np.argmax(cs >= 0.5, axis=1)
        med = c[med_idx]
        p_gt6 = np.sum(pmf[:, 6:], axis=1)
        p_gt15 = np.sum(pmf[:, 9:], axis=1)
        # Randomized PIT on bin CDF
        y_bin = delay_to_bin(y)
        idx = np.arange(n)
        f_hi = cs[idx, y_bin]
        f_lo = np.where(y_bin > 0, cs[idx, np.maximum(y_bin - 1, 0)], 0.0)
        u_pit = f_lo + v_rand * (f_hi - f_lo)
        mean_w0 = float(np.mean(pmf[:, 0]))
    else:
        shift = -5.0 if delay_head == "moln_current" else -15.0
        half_w = 0.0 if delay_head == "moln_current" else 0.25
        t_max = None if delay_head == "moln_current" else 240.0
        w0 = preds["w0"][nc]
        wm = preds["w_mix"][nc]
        mu = preds["mu"][nc]
        sg = preds["sigma"][nc]

        # Exact analytic CRPS in chunks on MPS/CPU
        crps_exact = np.empty(n, dtype=np.float64)
        for s in range(0, n, 65_536):
            e = min(n, s + 65_536)
            w0_t = torch.from_numpy(w0[s:e]).to(device)
            wm_t = torch.from_numpy(wm[s:e]).to(device)
            mu_t = torch.from_numpy(mu[s:e]).to(device)
            sg_t = torch.from_numpy(sg[s:e]).to(device)
            y_t = torch.from_numpy(y[s:e].astype(np.float32)).to(device)
            if delay_head == "moln_current":
                cv = hurdle_moln_uncensored_crps(w0_t, wm_t, mu_t, sg_t, y_t, shift=shift, hurdle_pos=0.0)
            else:
                cv = hurdle_moln_censored_crps(w0_t, wm_t, mu_t, sg_t, y_t, delta=shift, t_max=240.0, half_w=half_w)
            crps_exact[s:e] = cv.cpu().numpy()

        # Projected 20-bin CRPS (chunked to keep peak RAM low)
        crps_20bin_sum = 0.0
        p_gt6 = np.empty(n, dtype=np.float64)
        p_gt15 = np.empty(n, dtype=np.float64)
        et = np.empty(n, dtype=np.float64)
        med = np.empty(n, dtype=np.float64)
        u_pit = np.empty(n, dtype=np.float64)
        for s in range(0, n, 150_000):
            e = min(n, s + 150_000)
            pmf_b = moln_to_20bin_pmf_np(
                w0[s:e], wm[s:e], mu[s:e], sg[s:e], shift=shift, half_w=half_w, t_max=t_max
            )
            crps_20bin_sum += compute_pmf_crps(pmf_b, y[s:e]) * (e - s)
            et[s:e] = _moln_expected_value(w0[s:e], wm[s:e], mu[s:e], sg[s:e], shift=shift, t_max=t_max)
            med[s:e] = _moln_median(w0[s:e], wm[s:e], mu[s:e], sg[s:e], shift=shift, half_w=half_w, t_max=t_max)
            p_gt6[s:e] = 1.0 - _moln_cdf_at_scalar(w0[s:e], wm[s:e], mu[s:e], sg[s:e], 6.5, shift=shift, half_w=half_w, t_max=t_max)
            p_gt15[s:e] = 1.0 - _moln_cdf_at_scalar(w0[s:e], wm[s:e], mu[s:e], sg[s:e], 15.5, shift=shift, half_w=half_w, t_max=t_max)
            f_hi = _moln_cdf_at_scalar(w0[s:e], wm[s:e], mu[s:e], sg[s:e], y[s:e], shift=shift, half_w=half_w, t_max=t_max)
            f_lo = _moln_cdf_at_scalar(w0[s:e], wm[s:e], mu[s:e], sg[s:e], y[s:e] - 1e-6, shift=shift, half_w=half_w, t_max=t_max)
            u_pit[s:e] = f_lo + v_rand[s:e] * np.maximum(f_hi - f_lo, 0.0)
        crps_20bin_vec = None
        crps_20bin_overall = crps_20bin_sum / max(1, n)
        mean_w0 = float(np.mean(w0))

    if crps_20bin_vec is not None:
        crps_20bin_overall = float(np.mean(crps_20bin_vec))

    # Build slice metrics
    gt6_y = (y > 6.5).astype(np.float64)
    gt15_y = (y > 15.5).astype(np.float64)
    slices = {
        "all": np.ones(n, dtype=bool),
        "fv": reg == 0,
        "rv": reg == 1,
        "early_lt0": y < 0.0,
        "ontime_le05": np.abs(y) <= 0.5,
        "tail_ge15": y >= 15.0,
    }
    slice_out: dict[str, dict[str, float]] = {}
    for name, m in slices.items():
        cnt = int(np.sum(m))
        if cnt == 0:
            continue
        sm: dict[str, float] = {
            "n": cnt,
            "crps_exact": round(float(np.mean(crps_exact[m])), 5),
            "mae_mean": round(float(np.mean(np.abs(et[m] - y[m]))), 5),
            "mae_med": round(float(np.mean(np.abs(med[m] - y[m]))), 5),
            "bias_mean": round(float(np.mean(et[m] - y[m])), 5),
            "br_gt6": round(float(np.mean((p_gt6[m] - gt6_y[m]) ** 2)), 6),
            "br_gt15": round(float(np.mean((p_gt15[m] - gt15_y[m]) ** 2)), 6),
            **_pit_stats(u_pit[m]),
        }
        if name == "all":
            sm["crps_20bin_proj"] = round(float(crps_20bin_overall), 5)
            sm["crps_gap_20bin_minus_cont"] = round(float(crps_20bin_overall - np.mean(crps_exact)), 5)
            sm["mean_w0"] = round(mean_w0, 4)
        slice_out[name] = sm

    # E[T] stability diagnostics (zero exp(12) explosion check!)
    stability = {
        "et_min": round(float(np.nanmin(et)), 4),
        "et_p50": round(float(np.nanpercentile(et, 50)), 4),
        "et_p99": round(float(np.nanpercentile(et, 99)), 4),
        "et_p999": round(float(np.nanpercentile(et, 99.9)), 4),
        "et_max": round(float(np.nanmax(et)), 4),
        "n_et_gt_240": int(np.sum(et > 240.0)),
        "n_et_gt_1000": int(np.sum(et > 1000.0)),
        "n_nonfinite": int(np.sum(~np.isfinite(et))),
    }
    if delay_head != "20bin":
        sg_all = preds["sigma"][nc]
        mu_all = preds["mu"][nc]
        stability["sigma_min"] = round(float(np.min(sg_all)), 4)
        stability["sigma_max"] = round(float(np.max(sg_all)), 4)
        stability["mu_max"] = round(float(np.max(mu_all)), 4)
        stability["raw_unclamped_exp_max"] = round(float(np.max(np.minimum(mu_all + 0.5 * sg_all * sg_all, 30.0))), 3)

    return {"slices": slice_out, "et_stability": stability}


def evaluate_cancel_scenarios(
    model: SpikeModel,
    test_data: dict[str, np.ndarray],
    aug_spec: FeedAugSpec,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate cancel head across clean, pb_canceled_trips=0, obs_upstream=1 & ris_can=0, and full drop."""
    y_can = test_data["y_can"]
    rc = test_data["is_canceled_ris"]
    ic = test_data["iris_has_cancel_code"]
    uc = test_data["umlauf_is_canceled_ris"]
    ou = test_data["has_obs_upstream"]

    out: dict[str, Any] = {}
    pr_clean = predict_split(model, test_data, aug_spec, device, scenario="clean")
    p_clean = _sigmoid_np(pr_clean["cancel_logit"])
    out["clean_all"] = _cancel_metrics(y_can, p_clean)
    out["clean_rc1"] = _cancel_metrics(y_can[rc == 1], p_clean[rc == 1])
    m_ou_rc0 = (ou == 1) & (rc == 0)
    out["clean_obs_up_rc0"] = _cancel_metrics(y_can[m_ou_rc0], p_clean[m_ou_rc0])
    m_ou_nocan = (ou == 1) & (rc == 0) & (ic == 0) & (uc == 0)
    out["clean_obs_up_no_cancel_feeds"] = _cancel_metrics(y_can[m_ou_nocan], p_clean[m_ou_nocan])
    m_ou0_rc0 = (ou == 0) & (rc == 0)
    out["clean_obs_up0_rc0"] = _cancel_metrics(y_can[m_ou0_rc0], p_clean[m_ou0_rc0])
    if model.cancel_head == "dual_mode":
        p_intr = _sigmoid_np(pr_clean["z_intr"])
        out["clean_intr_only_all"] = _cancel_metrics(y_can, p_intr)
        out["clean_intr_only_obs_up_rc0"] = _cancel_metrics(y_can[m_ou_rc0], p_intr[m_ou_rc0])
        out["mean_gate_rc1"] = round(float(np.mean(pr_clean["z_gate"][rc == 1])), 4)
        out["mean_gate_rc0"] = round(float(np.mean(pr_clean["z_gate"][rc == 0])), 4)
        out["mean_gate_obs_up_rc0"] = round(float(np.mean(pr_clean["z_gate"][m_ou_rc0])), 4)

    pr_pb0 = predict_split(model, test_data, aug_spec, device, scenario="pb_canceled_trips_0")
    p_pb0 = _sigmoid_np(pr_pb0["cancel_logit"])
    out["pb_canceled_trips_0_all"] = _cancel_metrics(y_can, p_pb0)
    out["pb_canceled_trips_0_on_true_rc1"] = _cancel_metrics(y_can[rc == 1], p_pb0[rc == 1])
    out["pb_canceled_trips_0_obs_up_rc0"] = _cancel_metrics(y_can[m_ou_rc0], p_pb0[m_ou_rc0])

    pr_drop = predict_split(model, test_data, aug_spec, device, scenario="all_feeds_dropped")
    p_drop = _sigmoid_np(pr_drop["cancel_logit"])
    out["all_feeds_dropped_all"] = _cancel_metrics(y_can, p_drop)
    out["all_feeds_dropped_obs_up_rc0"] = _cancel_metrics(y_can[m_ou_rc0], p_drop[m_ou_rc0])
    return out


# ---------------------------------------------------------------------------
# Unified Training Loop (Identical Backbone, Epochs, LR, Seed across all runs)
# ---------------------------------------------------------------------------


def train_and_eval_run(
    run_name: str,
    *,
    delay_head: str,
    cancel_head: str,
    use_feed_augs: bool,
    train_data: dict[str, np.ndarray],
    train_dev: dict[str, torch.Tensor],
    val_data: dict[str, np.ndarray],
    test_data: dict[str, np.ndarray],
    scaler: dict[str, Any],
    aug_spec: FeedAugSpec,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    d_model: int,
    n_blocks: int,
    n_components: int,
    seed: int,
    eval_delay: bool,
    eval_cancel: bool,
) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = SpikeModel(
        n_num=len(scaler["num_cols"]),
        n_mask=len(scaler["nullable_cols"]),
        cat_vocabs=[scaler["cat_vocab"][c] for c in scaler["cat_cols"]],
        delay_head=delay_head,
        cancel_head=cancel_head,
        n_feed_dim=aug_spec.n_feed_dim,
        d_model=d_model,
        n_blocks=n_blocks,
        n_components=n_components,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)

    n_train = len(train_data["x_num"])
    steps_per_ep = max(1, math.ceil(n_train / batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_ep, eta_min=1e-5)

    centers_t = torch.tensor(BIN_CENTERS, dtype=torch.float32, device=device)
    diff_mat_t = torch.abs(centers_t.unsqueeze(1) - centers_t.unsqueeze(0))

    # Precompute discrete bin labels on device for 20-bin head
    y_tr_bin_d = (
        torch.from_numpy(delay_to_bin(train_data["y_delay"]).astype(np.int64)).to(device)
        if delay_head == "20bin"
        else None
    )
    xn_all = train_dev["x_num"]
    xm_all = train_dev["x_mask"]
    xc_all = train_dev["x_cat"]
    yd_all = train_dev["y_delay"]
    yc_all = train_dev["y_can"]

    print(
        f"\n=== [{run_name}] delay={delay_head} cancel={cancel_head} augs={use_feed_augs} "
        f"params={n_params:,} n_train={n_train:,} epochs={epochs} ===",
        flush=True,
    )

    best_score = float("inf")
    best_ep = 0
    best_state = None
    history = []
    cancel_w = 0.6

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        perm = torch.randperm(n_train, device=device)
        ep_delay_t = torch.zeros((), dtype=torch.float32, device=device)
        ep_can_t = torch.zeros((), dtype=torch.float32, device=device)
        n_b = 0

        for s in range(0, n_train, batch_size):
            idx = perm[s : min(n_train, s + batch_size)]
            xn = xn_all[idx]
            xm = xm_all[idx]
            xc = xc_all[idx]
            yd = yd_all[idx]
            yc = yc_all[idx]
            if use_feed_augs:
                xn, xm = aug_spec.apply_train_augs(xn, xm)
            nc = yc < 0.5

            optimizer.zero_grad(set_to_none=True)
            out = model(xn, xm, xc, aug_spec=aug_spec)

            if delay_head == "20bin":
                assert y_tr_bin_d is not None
                yb = y_tr_bin_d[idx]
                logits_nc = out["delay_logits"][nc]
                pmf_nc = F.softmax(logits_nc, dim=-1)
                ce = F.cross_entropy(logits_nc, yb[nc])
                crps_b = discrete_20bin_crps_torch(pmf_nc, yd[nc], centers_t, diff_mat_t).mean()
                d_loss = 0.35 * ce + 0.65 * crps_b
            elif delay_head == "moln_current":
                d_loss = hurdle_moln_uncensored_crps(
                    out["w0"][nc], out["w_mix"][nc], out["mu"][nc], out["sigma"][nc], yd[nc], shift=-5.0, hurdle_pos=0.0
                ).mean()
            else:
                d_loss = hurdle_moln_censored_crps(
                    out["w0"][nc], out["w_mix"][nc], out["mu"][nc], out["sigma"][nc], yd[nc], delta=-15.0, t_max=240.0, half_w=0.25
                ).mean()

            if cancel_head == "dual_mode":
                c_loss = 0.7 * F.binary_cross_entropy_with_logits(out["cancel_logit"], yc) + 0.3 * F.binary_cross_entropy_with_logits(out["z_intr"], yc)
            else:
                c_loss = F.binary_cross_entropy_with_logits(out["cancel_logit"], yc)

            loss = d_loss + cancel_w * c_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            ep_delay_t += d_loss.detach()
            ep_can_t += c_loss.detach()
            n_b += 1

        ep_delay = float(ep_delay_t.item())
        ep_can = float(ep_can_t.item())
        _sync(device)
        if device.type == "mps":
            torch.mps.empty_cache()
        # Fast Val selection metric
        val_pr = predict_split(model, val_data, aug_spec, device, scenario="clean")
        va_nc = val_data["y_can"] == 0
        if delay_head == "20bin":
            va_crps = compute_pmf_crps(val_pr["pmf"][va_nc], val_data["y_delay"][va_nc])
        else:
            shift = -5.0 if delay_head == "moln_current" else -15.0
            with torch.no_grad():
                vals = []
                w0v = val_pr["w0"][va_nc]
                wmv = val_pr["w_mix"][va_nc]
                muv = val_pr["mu"][va_nc]
                sgv = val_pr["sigma"][va_nc]
                ydv = val_data["y_delay"][va_nc]
                for s in range(0, len(ydv), 65_536):
                    e = min(len(ydv), s + 65_536)
                    if delay_head == "moln_current":
                        c_v = hurdle_moln_uncensored_crps(
                            torch.from_numpy(w0v[s:e]).to(device),
                            torch.from_numpy(wmv[s:e]).to(device),
                            torch.from_numpy(muv[s:e]).to(device),
                            torch.from_numpy(sgv[s:e]).to(device),
                            torch.from_numpy(ydv[s:e]).to(device),
                            shift=shift,
                            hurdle_pos=0.0,
                        )
                    else:
                        c_v = hurdle_moln_censored_crps(
                            torch.from_numpy(w0v[s:e]).to(device),
                            torch.from_numpy(wmv[s:e]).to(device),
                            torch.from_numpy(muv[s:e]).to(device),
                            torch.from_numpy(sgv[s:e]).to(device),
                            torch.from_numpy(ydv[s:e]).to(device),
                            delta=shift,
                            t_max=240.0,
                            half_w=0.25,
                        )
                    vals.append(float(c_v.sum().item()))
                va_crps = sum(vals) / max(1, len(ydv))

        va_pcan = _sigmoid_np(val_pr["cancel_logit"])
        va_brier = float(np.mean((va_pcan - val_data["y_can"].astype(np.float64)) ** 2))
        sel_metric = va_crps if eval_delay else (va_brier * 100.0 + 0.1 * va_crps)
        if sel_metric < best_score:
            best_score = sel_metric
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        del val_pr
        ep_s = time.time() - ep_t0
        history.append({"ep": ep, "train_delay": round(ep_delay / n_b, 5), "train_can": round(ep_can / n_b, 5), "val_crps": round(va_crps, 5), "val_can_brier": round(va_brier, 6), "sec": round(ep_s, 1)})
        print(
            f"  [ep {ep:02d}/{epochs}] ({ep_s:.1f}s) tr_d={ep_delay/n_b:.4f} tr_c={ep_can/n_b:.4f} | "
            f"val_crps={va_crps:.5f} val_can_brier={va_brier:.6f}{' *' if ep == best_ep else ''}",
            flush=True,
        )

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Evaluate on Test
    result: dict[str, Any] = {
        "run_name": run_name,
        "delay_head": delay_head,
        "cancel_head": cancel_head,
        "use_feed_augs": use_feed_augs,
        "n_params": n_params,
        "best_epoch": best_ep,
        "train_seconds": round(time.time() - t0, 1),
        "history": history,
    }
    if eval_delay:
        te_pr = predict_split(model, test_data, aug_spec, device, scenario="clean")
        result["test_delay"] = evaluate_delay_head(delay_head, te_pr, test_data, device)
        result["test_cancel_clean"] = _cancel_metrics(test_data["y_can"], _sigmoid_np(te_pr["cancel_logit"]))
        del te_pr
    if eval_cancel:
        result["test_cancel_scenarios"] = evaluate_cancel_scenarios(model, test_data, aug_spec, device)

    del model, optimizer, scheduler, best_state, y_tr_bin_d
    gc.collect()
    _empty_cache(device)
    return result


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-blocks", type=int, default=4)
    parser.add_argument("--n-components", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--train-subsample", type=int, default=None, help="Seeded uniform random subset across ALL train rows (chronologically unbiased)")
    parser.add_argument("--max-val-rows", type=int, default=None)
    parser.add_argument("--max-test-rows", type=int, default=None)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    parser.add_argument("--skip-a0", action="store_true")
    parser.add_argument("--skip-a2", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    if args.smoke_test:
        args.epochs = 1
        args.max_train_rows = 40_000
        args.max_val_rows = 10_000
        args.max_test_rows = 10_000

    device = _resolve_device(args.device)
    TMP_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[a0_a2_spike] device={device} epochs={args.epochs} bs={args.batch_size} "
        f"d={args.d_model} L={args.n_blocks} K={args.n_components} seed={args.seed}",
        flush=True,
    )

    # Step 1: Mandatory unit-level quadrature verification for right-censored analytic CRPS
    unit_check = verify_censored_analytic_crps()

    # Step 2: Load features once (exact same Train/Val/Test split for all runs)
    t_load = time.time()
    num_cols, nullable_cols, cat_cols = load_feature_meta()
    scaler = compute_scaler(FEAT_DIR / "features_train.parquet", num_cols, nullable_cols, cat_cols)
    train_data = load_split(FEAT_DIR / "features_train.parquet", SNAP_DIR / "snapshots_train.parquet", scaler, max_rows=args.max_train_rows)
    if args.train_subsample is not None and args.train_subsample < len(train_data["x_num"]):
        sub_rng = np.random.default_rng(args.seed)
        sub_idx = np.sort(sub_rng.choice(len(train_data["x_num"]), size=args.train_subsample, replace=False))
        train_data = {k: v[sub_idx] for k, v in train_data.items()}
        gc.collect()
    val_data = load_split(FEAT_DIR / "features_val.parquet", SNAP_DIR / "snapshots_val.parquet", scaler, max_rows=args.max_val_rows)
    test_data = load_split(FEAT_DIR / "features_test.parquet", SNAP_DIR / "snapshots_test.parquet", scaler, max_rows=args.max_test_rows)
    aug_spec = FeedAugSpec(scaler, device)
    print(
        f"[data loaded] {time.time() - t_load:.1f}s | train={len(train_data['x_num']):,} "
        f"val={len(val_data['x_num']):,} test={len(test_data['x_num']):,} "
        f"n_num={len(num_cols)} n_mask={len(nullable_cols)} n_cat={len(cat_cols)}",
        flush=True,
    )

    payload: dict[str, Any] = {
        "config": {
            "device": str(device),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "d_model": args.d_model,
            "n_blocks": args.n_blocks,
            "n_components": args.n_components,
            "seed": args.seed,
            "data_dir": str(FEAT_DIR),
            "n_train": int(len(train_data["x_num"])),
            "train_subsample": args.train_subsample,
            "n_val": int(len(val_data["x_num"])),
            "n_test": int(len(test_data["x_num"])),
            "aug_probs": AUG_PROBS,
            "a0_censored_spec": {"delta": -15.0, "t_max": 240.0, "half_w": 0.25, "sigma_bounds": [0.05, 1.5], "mu_bounds": [-3.0, 7.0]},
            "a0_current_spec": {"delta": -5.0, "hurdle_pos": 0.0, "uncensored": True, "sigma_bounds": [0.08, 2.5], "mu_bounds": [-3.0, 6.0]},
        },
        "unit_check_censored_crps": unit_check,
        "a0": {},
        "a2": {},
    }

    train_dev = {
        "x_num": torch.from_numpy(train_data["x_num"]).to(device),
        "x_mask": torch.from_numpy(train_data["x_mask"]).to(device),
        "x_cat": torch.from_numpy(train_data["x_cat"]).to(device),
        "y_delay": torch.from_numpy(train_data["y_delay"]).to(device),
        "y_can": torch.from_numpy(train_data["y_can"].astype(np.float32)).to(device),
    }
    common_kw = dict(
        train_data=train_data,
        train_dev=train_dev,
        val_data=val_data,
        test_data=test_data,
        scaler=scaler,
        aug_spec=aug_spec,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        d_model=args.d_model,
        n_blocks=args.n_blocks,
        n_components=args.n_components,
        seed=args.seed,
    )

    if not args.skip_a0:
        for run_name, d_head in [
            ("a_baseline_20bin", "20bin"),
            ("b_current_moln_d5", "moln_current"),
            ("c_censored_moln_d15", "moln_censored"),
        ]:
            also_a2_base = (run_name == "c_censored_moln_d15") and (not args.skip_a2)
            res = train_and_eval_run(
                f"A0/{run_name}",
                delay_head=d_head,
                cancel_head="standard",
                use_feed_augs=False,
                eval_delay=True,
                eval_cancel=also_a2_base,
                **common_kw,
            )
            payload["a0"][run_name] = res
            if also_a2_base:
                payload["a2"]["std_no_aug"] = {
                    "run_name": "A2/std_no_aug (reused A0/c_censored_moln_d15)",
                    "delay_head": "moln_censored",
                    "cancel_head": "standard",
                    "use_feed_augs": False,
                    "n_params": res["n_params"],
                    "best_epoch": res["best_epoch"],
                    "train_seconds": res["train_seconds"],
                    "test_cancel_scenarios": res["test_cancel_scenarios"],
                }
            args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if not args.skip_a2:
        a2_runs = [
            ("std_aug", "standard", True),
            ("dual_aug", "dual_mode", True),
        ]
        if args.skip_a0:
            a2_runs.insert(0, ("std_no_aug", "standard", False))
        for run_name, c_head, use_augs in a2_runs:
            payload["a2"][run_name] = train_and_eval_run(
                f"A2/{run_name}",
                delay_head="moln_censored",
                cancel_head=c_head,
                use_feed_augs=use_augs,
                eval_delay=False,
                eval_cancel=True,
                **common_kw,
            )
            args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload["total_seconds"] = round(time.time() - t_all, 1)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[a0_a2_spike COMPLETE] saved {args.out_json} in {payload['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
