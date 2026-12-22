#!/usr/bin/env python3
"""Phase 2A: Unified `.rtrm` DF-ST-GSN Training, Evaluation & ONNX Opset-18 Bake-Off.

Frozen Gate 0 architecture & training decisions baked in:
  - Right-censored analytic Hurdle-MoLN loss: delta=-15m, T_max=240m,
    sigma_min=0.02, exact Dirac spike at 0.0 (half_w=0.0).
  - Zero-init per-feed FiLM adapter (<10k params) + `floor_bias_indicator`
    (exact 0.0 init diff verified by assertions).
  - Dual-mode cancel head: `z_can = z_intr + sigmoid(z_g) * z_feed`
    with `0.25 * BCE(z_intr)` auxiliary loss + Ph0.5 parity augmentations.
    Optional single `cancel_lgbm.txt` fallback slot if pure-neural misses Gate G3
    (`obs_up=1` AUC within 0.005 of `lgb_prior`/`v7` or live Brier > 0.02188).
  - Student-t factor head: `L_k in R^{16}` with `||L_k||_2 <= 0.98`,
    learned `nu in [3.0, 30.0]`, plus pairwise `P(catch)` head.
  - Pluggable ONNX opset-18 safe aggregation modes:
    `{padded_reducemax, scatter_max, softcap_add}`.
    NEVER uses `index_reduce_` or `index_add_`.
  - `dynamo=True` opset-18 ONNX export + op-safety assertion + ORT CPU FP32
    parity & `t=8` determinism verification. No CoreML / BF16-CPU.
  - Online causal recalibration helper: strictly >= 2-4h settlement lag
    and pseudocount shrinkage `tau_eff=2000`.

Arms:
  - a0b_tiebreaker  : full-43ch `zero_prior_plr` vs `lgb_prior` on `gnn_cache_v2/`
  - v7_distilled_l4 : L4_d192 with KD from v7 teacher logits/PMF
  - scratch_l4      : L4_d192 from scratch (zero GBDT)
  - cond_l6         : L6_d256 conditional large arm
  - cond_l3         : L3_d128 conditional small arm
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

for _k, _v in (
    ("KMP_DUPLICATE_LIB_OK", "TRUE"),
    ("OMP_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
):
    os.environ.setdefault(_k, _v)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AggMode = Literal["padded_reducemax", "scatter_max", "softcap_add"]
ArmName = Literal["a0b_tiebreaker", "v7_distilled_l4", "scratch_l4", "cond_l6", "cond_l3"]

# Frozen Gate 0 constants
HURDLE_DELTA: float = -15.0
HURDLE_T_MAX: float = 240.0
HURDLE_SIGMA_MIN: float = 0.02
HURDLE_HALF_W: float = 0.0  # Exact Dirac spike at 0.0
CANCEL_INTR_AUX_WEIGHT: float = 0.25
FACTOR_DIM: int = 16
MAX_FACTOR_NORM: float = 0.98
NU_MIN: float = 3.0
NU_MAX: float = 30.0
RECALIB_MIN_LAG_HOURS: float = 4.0
RECALIB_TAU_EFF: float = 2000.0
FILM_MAX_PARAMS: int = 10_000

# Exact BIN_EDGES / BIN_CENTERS matching pipeline/models/common.py
# (with zero-duckdb fallback so slim ORT/GPU venvs can import this module directly).
try:
    from pipeline.models.common import BIN_CENTERS as _COMMON_BIN_CENTERS
    from pipeline.models.common import BIN_EDGES as _COMMON_BIN_EDGES
    from pipeline.models.common import NUM_BINS as _COMMON_NUM_BINS
except ModuleNotFoundError:
    _COMMON_BIN_EDGES = np.array(
        [
            -np.inf, 0.5, 1.5, 2.5, 3.5, 4.5, 6.5, 8.5, 11.5, 15.5, 20.5,
            26.5, 35.5, 45.5, 60.5, 75.5, 95.5, 120.5, 150.5, 180.5, np.inf,
        ],
        dtype=np.float64,
    )
    _COMMON_BIN_CENTERS = np.array(
        [
            0.0, 1.0, 2.0, 3.0, 4.0, 5.5, 7.5, 10.0, 13.5, 18.0,
            23.5, 31.0, 40.5, 53.0, 68.0, 85.5, 108.0, 135.5, 165.5, 210.0,
        ],
        dtype=np.float64,
    )
    _COMMON_NUM_BINS = len(_COMMON_BIN_CENTERS)

BIN_EDGES_V2: np.ndarray = np.asarray(_COMMON_BIN_EDGES, dtype=np.float64)
BIN_CENTERS_V2: np.ndarray = np.asarray(_COMMON_BIN_CENTERS, dtype=np.float32)
NUM_BINS_V2: int = int(_COMMON_NUM_BINS)
COPULA_NLL_WEIGHT: float = 0.10
PAIR_MARGIN_NAN_FILL: float = 0.0
PAIR_ACTUAL_MARGIN_NAN_FILL: float = -1.0
PRIOR_DELAY_DIM: int = 20
PRIOR_EXTRA_DIM: int = 9
PRIOR_IN_DIM: int = PRIOR_DELAY_DIM + 1 + PRIOR_EXTRA_DIM  # 30

# Gate G3 cancel auto-fallback thresholds
GATE_G3_OBS_UP_AUC_MARGIN: float = 0.005
GATE_G3_LIVE_BRIER_MAX: float = 0.02188

OUTPUT_NAMES = [
    "w0",
    "w_mix",
    "mu",
    "sigma",
    "z_intr",
    "z_feed",
    "z_gate",
    "z_can",
    "p_cancel",
    "factors",
    "student_nu",
]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    n_layers: int
    d_model: int
    n_heads: int
    d_ff: int
    n_num_features: int = 128
    n_mask_features: int = 12
    n_edge_features: int = 8
    n_rel_types: int = 4
    n_plr_freqs: int = 8
    n_moln_components: int = 4
    factor_dim: int = FACTOR_DIM
    max_factor_norm: float = MAX_FACTOR_NORM
    n_cat_vocab: int = 8
    n_owner_vocab: int = 256
    n_tod_vocab: int = 8
    n_feeds: int = 16
    softcap: float = 15.0
    sigma_min: float = HURDLE_SIGMA_MIN
    prior_in_dim: int = PRIOR_IN_DIM


ARM_SPECS: dict[str, ModelSpec] = {
    "a0b_tiebreaker": ModelSpec(name="L4_d192_a0b", n_layers=4, d_model=192, n_heads=6, d_ff=768),
    "v7_distilled_l4": ModelSpec(name="L4_d192_kd", n_layers=4, d_model=192, n_heads=6, d_ff=768),
    "scratch_l4": ModelSpec(name="L4_d192_scratch", n_layers=4, d_model=192, n_heads=6, d_ff=768),
    "cond_l6": ModelSpec(name="L6_d256", n_layers=6, d_model=256, n_heads=8, d_ff=1024),
    "cond_l3": ModelSpec(name="L3_d128", n_layers=3, d_model=128, n_heads=4, d_ff=512),
}

# Tiny spec used during CPU smoke tests so forward/backward/export finish in <15s and <1GB RAM.
SMOKE_SPEC = ModelSpec(
    name="L2_d64_smoke",
    n_layers=2,
    d_model=64,
    n_heads=4,
    d_ff=128,
    n_num_features=16,
    n_mask_features=4,
    n_edge_features=4,
    n_plr_freqs=4,
    n_moln_components=4,
    n_owner_vocab=32,
)


def _peak_rss_gib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(rss) / (1024**3 if sys.platform == "darwin" else 1024**2)


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(req: str) -> torch.device:
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if req == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(req)


# ---------------------------------------------------------------------------
# Numeric normal CDF helpers & Right-Censored Hurdle-MoLN CRPS (Dirac at 0)
# ---------------------------------------------------------------------------

def _norm_cdf(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))


def _log_ndtr_safe(z: torch.Tensor) -> torch.Tensor:
    return torch.special.log_ndtr(z.clamp(-25.0, 25.0))


def _biv_norm_cdf_pos(h: torch.Tensor, k: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """Fast positive-correlation bivariate normal CDF approximation (Plackett/Gauss-Legendre 6pt)."""
    # 6-point Gauss-Legendre nodes/weights on [0, 1] for integral of bivariate normal density
    nodes = torch.tensor(
        [0.03376524, 0.16939531, 0.38069041, 0.61930959, 0.83060469, 0.96623476],
        device=h.device,
        dtype=h.dtype,
    )
    weights = torch.tensor(
        [0.08566225, 0.18038079, 0.23395697, 0.23395697, 0.18038079, 0.08566225],
        device=h.device,
        dtype=h.dtype,
    )
    asin_rho = torch.asin(rho.clamp(-0.9999, 0.9999))
    base_prod = _norm_cdf(h) * _norm_cdf(k)
    acc = torch.zeros_like(base_prod)
    h2k2 = h * h + k * k
    hk = h * k
    for u, wt in zip(nodes, weights):
        theta = u * asin_rho
        s = torch.sin(theta)
        c2 = torch.cos(theta).clamp_min(1e-6) ** 2
        expo = -0.5 * (h2k2 - 2.0 * hk * s) / c2
        acc = acc + wt * torch.exp(expo.clamp(min=-60.0, max=0.0))
    return (base_prod + (asin_rho / (2.0 * math.pi)) * acc).clamp(0.0, 1.0)


def censored_hurdle_moln_crps(
    w0: torch.Tensor,
    w_mix: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    y: torch.Tensor,
    *,
    delta: float = HURDLE_DELTA,
    t_max: float = HURDLE_T_MAX,
    half_w: float = HURDLE_HALF_W,
    sigma_min: float = HURDLE_SIGMA_MIN,
) -> torch.Tensor:
    """Exact right-censored analytic Hurdle-MoLN CRPS (Dirac spike at 0.0 when half_w=0)."""
    y_f = y.float()
    w0_f = w0.squeeze(-1).float().clamp(1e-6, 1.0 - 1e-6) if w0.ndim == 2 else w0.float().clamp(1e-6, 1.0 - 1e-6)
    wm_f = w_mix.float().clamp_min(1e-7)
    mu_f = mu.float().clamp(-3.0, 7.0)
    sig_f = sigma.float().clamp(sigma_min, 1.5)
    b = max(t_max - delta, 1e-3)
    log_m_cap = math.log(b)
    d_f = float(delta)

    z_max = (log_m_cap - mu_f) / sig_f
    p_cens = 1.0 - _norm_cdf(z_max)
    log_m = mu_f + 0.5 * sig_f * sig_f
    m_trunc = torch.exp((log_m + _log_ndtr_safe(z_max - sig_f)).clamp(max=40.0))
    e_v = m_trunc + b * p_cens

    y_t = (y_f - d_f).unsqueeze(-1)
    y_t_c = y_t.clamp(min=1e-9, max=b)
    z_y = (torch.log(y_t_c) - mu_f) / sig_f
    cdf_y = _norm_cdf(z_y)
    e_v_ind_y = torch.exp((log_m + _log_ndtr_safe(z_y - sig_f)).clamp(max=40.0))
    e_k_mid = y_t * (2.0 * cdf_y - 1.0) + e_v - 2.0 * e_v_ind_y
    e_k_y = torch.where(y_t <= 0.0, e_v - y_t, torch.where(y_t >= b, y_t - e_v, e_k_mid))

    if half_w <= 0.0:
        e_u0_y = torch.abs(y_f)
        term_data = w0_f * e_u0_y + torch.sum(wm_f * e_k_y, dim=-1)
        self_u0 = torch.zeros_like(w0_f)
        y0_t = max(-d_f, 1e-9)
        z_0 = (math.log(y0_t) - mu_f) / sig_f
        cdf_0 = _norm_cdf(z_0)
        i1_0 = torch.exp((log_m + _log_ndtr_safe(z_0 - sig_f)).clamp(max=40.0))
        e_k_0 = y0_t * (2.0 * cdf_0 - 1.0) + e_v - 2.0 * i1_0
        cross_u0 = 2.0 * w0_f * torch.sum(wm_f * e_k_0, dim=-1)
    else:
        raise ValueError(f"Frozen Gate 0 mandates exact Dirac spike (half_w=0.0), got {half_w}")

    s2 = sig_f * sig_f
    s_ij = torch.sqrt(s2.unsqueeze(2) + s2.unsqueeze(1) + 1e-12)
    h_i = (z_max - sig_f).unsqueeze(2).expand(-1, -1, sig_f.shape[1])
    k_ij = (mu_f.unsqueeze(1) - mu_f.unsqueeze(2) - s2.unsqueeze(2)) / s_ij
    rho_i = sig_f.unsqueeze(2) / s_ij
    biv_i = _biv_norm_cdf_pos(h_i, k_ij, rho_i)
    m_i = torch.exp(log_m.clamp(max=40.0)).unsqueeze(2)
    t_i = m_i * biv_i
    e_min = t_i + t_i.transpose(1, 2) + b * (p_cens.unsqueeze(2) * p_cens.unsqueeze(1))
    e_abs_ij = (e_v.unsqueeze(2) + e_v.unsqueeze(1) - 2.0 * e_min).clamp(min=0.0)
    pair_ln = torch.sum((wm_f.unsqueeze(2) * wm_f.unsqueeze(1)) * e_abs_ij, dim=(-2, -1))

    return (term_data - 0.5 * (self_u0 + cross_u0 + pair_ln)).clamp(min=0.0)


def discretize_hurdle_moln_to_bins(
    w0: np.ndarray,
    w_mix: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    *,
    delta: float = HURDLE_DELTA,
    t_max: float = HURDLE_T_MAX,
    sigma_min: float = HURDLE_SIGMA_MIN,
    bin_edges: np.ndarray | None = None,
) -> np.ndarray:
    """Discretize Hurdle-MoLN CDF onto 20-bin PMF grid (`pipeline/models/common.py` `BIN_EDGES`).

    Places the exact Dirac spike of mass ``w0`` at ``y = 0.0`` into the bin containing ``0.0``
    (bin 0: ``(-inf, 0.5]``), right-censors at ``t_max`` into the top bin, and guarantees each
    row sums to ``1.0`` with zero NaNs/Infs.
    """
    from scipy.special import ndtr

    edges = BIN_EDGES_V2 if bin_edges is None else np.asarray(bin_edges, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 2:
        raise ValueError(f"bin_edges must be 1D with >=2 entries, got shape {edges.shape}")
    w0_raw = np.nan_to_num(np.asarray(w0, dtype=np.float64).reshape(-1), nan=0.0, posinf=1.0, neginf=0.0)
    w0_1d = np.clip(w0_raw, 0.0, 1.0)
    n = len(w0_1d)
    n_bins = len(edges) - 1
    if n == 0:
        return np.zeros((0, n_bins), dtype=np.float64)

    wm_raw = np.nan_to_num(np.asarray(w_mix, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    wm = np.maximum(wm_raw, 0.0)
    wm_sum = wm.sum(axis=-1, keepdims=True)
    # If all mixture weights vanish, assign remaining mass safely to the Dirac 0.0 atom (never +inf bin).
    degenerate_mix = wm_sum[:, 0] <= 1e-12
    w0_1d = np.where(degenerate_mix, 1.0, w0_1d)
    target_ln = (1.0 - w0_1d)[:, None]
    wm = np.where(wm_sum > 1e-12, wm * (target_ln / np.maximum(wm_sum, 1e-12)), 0.0)
    mu_raw = np.nan_to_num(np.asarray(mu, dtype=np.float64), nan=0.0, posinf=7.0, neginf=-3.0)
    sg_raw = np.nan_to_num(np.asarray(sigma, dtype=np.float64), nan=float(sigma_min), posinf=1.5, neginf=float(sigma_min))
    mu_f = np.clip(mu_raw, -3.0, 7.0)
    sg_f = np.clip(sg_raw, max(float(sigma_min), 1e-6), 1.5)

    # Evaluate CDF at every bin edge: shape (n, len(edges))
    cdf = np.empty((n, len(edges)), dtype=np.float64)
    cdf[:, 0] = 0.0
    cdf[:, -1] = 1.0
    for k in range(1, len(edges) - 1):
        e = float(edges[k])
        if e >= t_max:
            cdf[:, k] = 1.0
            continue
        u0_cdf = 1.0 if e >= 0.0 else 0.0
        y_t = e - float(delta)
        if y_t <= 0.0:
            ln_cdf = 0.0
        else:
            z = (math.log(y_t) - mu_f) / sg_f
            ln_cdf = np.sum(wm * ndtr(z), axis=-1)
        cdf[:, k] = np.clip(w0_1d * u0_cdf + ln_cdf, 0.0, 1.0)

    # Enforce monotonic CDF before differencing
    cdf = np.maximum.accumulate(cdf, axis=1)
    pmf = np.maximum(cdf[:, 1:] - cdf[:, :-1], 0.0)
    row_sums = pmf.sum(axis=1, keepdims=True)
    bad = row_sums[:, 0] <= 0.0
    if np.any(bad):
        pmf[bad] = 0.0
        pmf[bad, 0] = 1.0
        row_sums[bad] = 1.0
    return pmf / row_sums


def _student_t_even_cdf_torch(t: torch.Tensor, nu: int) -> torch.Tensor:
    """Exact closed-form Student-t_nu CDF for even integer nu >= 2."""
    n = nu // 2
    nu_f = float(nu)
    inv_sqrt = torch.rsqrt(nu_f + t * t)
    s = t * inv_sqrt
    c2 = nu_f * (inv_sqrt * inv_sqrt)
    acc = torch.ones_like(t)
    term = torch.ones_like(t)
    for k in range(1, n):
        term = term * ((2.0 * k - 1.0) / (2.0 * k)) * c2
        acc = acc + term
    return (0.5 + 0.5 * s * acc).clamp(1e-7, 1.0 - 1e-7)


def _student_t_cdf_on_device_torch(t: torch.Tensor, nu: float) -> torch.Tensor:
    """On-device Student-t_nu CDF with exact even-int closed form and 1/nu interpolation otherwise."""
    nu_c = float(np.clip(float(nu), NU_MIN, NU_MAX))
    if abs(nu_c - round(nu_c)) < 1e-6 and int(round(nu_c)) % 2 == 0:
        return _student_t_even_cdf_torch(t, int(round(nu_c)))
    nu_lo = max(2, 2 * int(math.floor(nu_c / 2.0)))
    nu_hi = nu_lo + 2
    # Interpolating linearly in 1/nu cuts max CDF error by 5-13x vs linear in nu.
    w_inv = (1.0 / float(nu_lo) - 1.0 / nu_c) / (1.0 / float(nu_lo) - 1.0 / float(nu_hi))
    u_lo = _student_t_even_cdf_torch(t, nu_lo)
    u_hi = _student_t_even_cdf_torch(t, nu_hi)
    return ((1.0 - w_inv) * u_lo + w_inv * u_hi).clamp(1e-7, 1.0 - 1e-7)


@torch.no_grad()
def eval_copula_transfer_mc(
    w0_a: np.ndarray,
    w_mix_a: np.ndarray,
    mu_a: np.ndarray,
    sigma_a: np.ndarray,
    p_can_a: np.ndarray,
    L_a: np.ndarray,
    w0_b: np.ndarray,
    w_mix_b: np.ndarray,
    mu_b: np.ndarray,
    sigma_b: np.ndarray,
    p_can_b: np.ndarray,
    L_b: np.ndarray,
    sched_margin_min: np.ndarray,
    *,
    nu: float = 6.0,
    mc_draws: int = 4000,
    seed: int = 42,
    chunk_size: int = 4096,
    delta: float = HURDLE_DELTA,
    t_max: float = HURDLE_T_MAX,
    sigma_min: float = HURDLE_SIGMA_MIN,
    device: torch.device | str = "cpu",
    bin_edges: np.ndarray | None = None,
    bin_centers: np.ndarray | None = None,
) -> np.ndarray:
    """Student-t factor copula MC transfer evaluator matching v7 production semantics.

    Stays 100% on-device (no CPU scipy/numpy stalls on GPU): discretizes predicted Hurdle-MoLN
    marginals onto the 20-bin ``BIN_EDGES`` grid, draws antithetic Student-t_nu uniforms driven
    by factor loadings ``L_k`` (projected to ``||L_k||_2 <= 0.98``) and ``nu`` clipped to
    ``[3.0, 30.0]`` (using exact even-int closed form or 1/nu-interpolated even-int CDF), and
    computes ``(1 - p_can_a) * (1 - p_can_b) * P(sched_margin_min + Y_B - Y_A >= 0)``.
    """
    if mc_draws < 2 or mc_draws % 2 != 0:
        raise ValueError(f"mc_draws must be an even integer >= 2, got {mc_draws}")
    sched_m = np.asarray(sched_margin_min, dtype=np.float32).reshape(-1)
    n = len(sched_m)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    nu_c = float(np.clip(float(nu), NU_MIN, NU_MAX))
    is_even_int_nu = abs(nu_c - round(nu_c)) < 1e-6 and int(round(nu_c)) % 2 == 0
    nu_int = int(round(nu_c)) if is_even_int_nu else 0

    pmf_a = discretize_hurdle_moln_to_bins(
        w0_a, w_mix_a, mu_a, sigma_a,
        delta=delta, t_max=t_max, sigma_min=sigma_min, bin_edges=bin_edges,
    )
    pmf_b = discretize_hurdle_moln_to_bins(
        w0_b, w_mix_b, mu_b, sigma_b,
        delta=delta, t_max=t_max, sigma_min=sigma_min, bin_edges=bin_edges,
    )
    pca = np.clip(np.asarray(p_can_a, dtype=np.float64).reshape(-1), 0.0, 1.0)
    pcb = np.clip(np.asarray(p_can_b, dtype=np.float64).reshape(-1), 0.0, 1.0)

    la = np.asarray(L_a, dtype=np.float32)
    lb = np.asarray(L_b, dtype=np.float32)
    la_n = np.linalg.norm(la, axis=-1, keepdims=True)
    lb_n = np.linalg.norm(lb, axis=-1, keepdims=True)
    la = la * np.where(la_n > MAX_FACTOR_NORM, MAX_FACTOR_NORM / np.maximum(la_n, 1e-8), 1.0).astype(np.float32)
    lb = lb * np.where(lb_n > MAX_FACTOR_NORM, MAX_FACTOR_NORM / np.maximum(lb_n, 1e-8), 1.0).astype(np.float32)

    dev = torch.device(device)
    centers_np = BIN_CENTERS_V2 if bin_centers is None else np.asarray(bin_centers, dtype=np.float32)
    centers_t = torch.tensor(centers_np, dtype=torch.float32, device=dev)
    n_bins = int(centers_t.shape[0])
    gen_dev = dev if dev.type in ("cuda", "mps") else torch.device("cpu")
    gen = torch.Generator(device=gen_dev).manual_seed(seed)
    fork_devices = [dev.index if dev.index is not None else 0] if dev.type == "cuda" else []
    chi2_dist = None if is_even_int_nu else torch.distributions.Chi2(torch.tensor(nu_c, dtype=torch.float32, device=dev))
    factor_dim = int(la.shape[1])
    half_m = mc_draws // 2

    out = np.empty(n, dtype=np.float64)
    for chunk_idx, s in enumerate(range(0, n, chunk_size)):
        e = min(n, s + chunk_size)
        bs = e - s
        la_t = torch.from_numpy(np.ascontiguousarray(la[s:e])).to(dev, dtype=torch.float32)
        lb_t = torch.from_numpy(np.ascontiguousarray(lb[s:e])).to(dev, dtype=torch.float32)
        cdf_a = torch.cumsum(torch.from_numpy(np.ascontiguousarray(pmf_a[s:e])).to(dev, dtype=torch.float32), dim=-1)
        cdf_b = torch.cumsum(torch.from_numpy(np.ascontiguousarray(pmf_b[s:e])).to(dev, dtype=torch.float32), dim=-1)
        cdf_a[:, -1] = 1.0
        cdf_b[:, -1] = 1.0

        sig_a = torch.sqrt((1.0 - (la_t * la_t).sum(dim=-1)).clamp(min=1e-4))[:, None]
        sig_b = torch.sqrt((1.0 - (lb_t * lb_t).sum(dim=-1)).clamp(min=1e-4))[:, None]

        z_f = torch.randn((bs, factor_dim, half_m), generator=gen, device=gen_dev, dtype=torch.float32)
        e_a = torch.randn((bs, half_m), generator=gen, device=gen_dev, dtype=torch.float32)
        e_b = torch.randn((bs, half_m), generator=gen, device=gen_dev, dtype=torch.float32)
        if is_even_int_nu:
            chi2 = torch.zeros((bs, half_m), device=gen_dev, dtype=torch.float32)
            for _ in range(nu_int // 2):
                u_c = torch.rand((bs, half_m), generator=gen, device=gen_dev, dtype=torch.float32).clamp_(min=1e-7)
                chi2.add_(-2.0 * torch.log(u_c))
            if gen_dev != dev:
                z_f, e_a, e_b, chi2 = z_f.to(dev), e_a.to(dev), e_b.to(dev), chi2.to(dev)
        else:
            assert chi2_dist is not None
            with torch.random.fork_rng(devices=fork_devices):
                torch.manual_seed(seed + 10_007 + chunk_idx)
                chi2 = chi2_dist.sample((bs, half_m))
            if gen_dev != dev:
                z_f, e_a, e_b = z_f.to(dev), e_a.to(dev), e_b.to(dev)

        inv_s = torch.rsqrt((chi2 / nu_c).clamp(min=1e-5))
        x_a_pos = (torch.bmm(la_t.unsqueeze(1), z_f).squeeze(1) + sig_a * e_a) * inv_s
        x_b_pos = (torch.bmm(lb_t.unsqueeze(1), z_f).squeeze(1) + sig_b * e_b) * inv_s
        t_a = torch.cat([x_a_pos, -x_a_pos], dim=-1)
        t_b = torch.cat([x_b_pos, -x_b_pos], dim=-1)

        u_a = _student_t_cdf_on_device_torch(t_a, nu_c)
        u_b = _student_t_cdf_on_device_torch(t_b, nu_c)

        idx_a = torch.searchsorted(cdf_a, u_a).clamp(0, n_bins - 1)
        idx_b = torch.searchsorted(cdf_b, u_b).clamp(0, n_bins - 1)
        d_a = centers_t[idx_a]
        d_b = centers_t[idx_b]

        slack = torch.from_numpy(np.ascontiguousarray(sched_m[s:e])).to(dev, dtype=torch.float32)[:, None]
        p_cond = ((slack + d_b - d_a) >= 0.0).float().mean(dim=-1).cpu().numpy().astype(np.float64)
        out[s:e] = (1.0 - pca[s:e]) * (1.0 - pcb[s:e]) * p_cond

    return np.clip(out, 0.0, 1.0)


def _biv_student_t_copula_nll_np(
    u1: np.ndarray,
    u2: np.ndarray,
    rho: np.ndarray,
    nu_val: float,
) -> float:
    """Exact scalar bivariate Student-t copula NLL for fixed uniforms (u1, u2) and rho."""
    from scipy.special import gammaln, stdtrit

    nu_f = float(np.clip(nu_val, NU_MIN, NU_MAX))
    t1 = np.clip(stdtrit(nu_f, u1), -25.0, 25.0)
    t2 = np.clip(stdtrit(nu_f, u2), -25.0, 25.0)
    r = np.clip(rho, -0.95, 0.95)
    omr2 = np.maximum(1.0 - r * r, 1e-4)
    quad = np.maximum((t1 * t1 - 2.0 * r * t1 * t2 + t2 * t2) / (nu_f * omr2), 0.0)
    c_norm = -gammaln(0.5 * (nu_f + 2.0)) - gammaln(0.5 * nu_f) + 2.0 * gammaln(0.5 * (nu_f + 1.0))
    nll = (
        c_norm
        + 0.5 * np.log(omr2)
        + 0.5 * (nu_f + 2.0) * np.log1p(quad)
        - 0.5 * (nu_f + 1.0) * (np.log1p((t1 * t1) / nu_f) + np.log1p((t2 * t2) / nu_f))
    )
    return float(np.mean(nll))


def _student_t_copula_nll_torch(
    w0: torch.Tensor,
    w_mix: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    y_delay: torch.Tensor,
    factors: torch.Tensor,
    nu: torch.Tensor,
    arr_idx: torch.Tensor,
    dep_idx: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    nu_fd_eps: float = 0.25,
) -> torch.Tensor:
    """Bivariate Student-t copula NLL supervising factor loadings ``L_k`` and ``nu`` directly.

    Computes exact analytic ``dNLL/drho`` for ``factors`` while estimating ``dNLL/dnu`` via a
    central finite-difference surrogate holding PITs ``(u1, u2)`` fixed so the implicit
    quantile Jacobian ``dF_nu^{-1}/dnu`` is included (preventing wrong-sign collapse to ``NU_MIN``).
    """
    from scipy.special import stdtrit

    if not valid_mask.any():
        return torch.zeros((), device=factors.device)

    a = arr_idx[valid_mask]
    d = dep_idx[valid_mask]
    nu_raw = nu.float().squeeze()
    rho = (factors[a].float() * factors[d].float()).sum(dim=-1).clamp(-0.95, 0.95)
    omr2 = (1.0 - rho * rho).clamp_min(1e-4)

    with torch.no_grad():
        def _pit(idx: torch.Tensor) -> torch.Tensor:
            y_v = y_delay[idx].float()
            w0_v = w0[idx].squeeze(-1).float().clamp(1e-6, 1.0 - 1e-6)
            wm_v = w_mix[idx].float()
            mu_v = mu[idx].float().clamp(-3.0, 7.0)
            sg_v = sigma[idx].float().clamp(HURDLE_SIGMA_MIN, 1.5)
            y_t = y_v - HURDLE_DELTA
            y_t_c = y_t.clamp(min=1e-9, max=HURDLE_T_MAX - HURDLE_DELTA).unsqueeze(-1)
            z_y = (torch.log(y_t_c) - mu_v) / sg_v
            ln_cdf = torch.where(y_t.unsqueeze(-1) <= 0.0, torch.zeros_like(wm_v), wm_v * _norm_cdf(z_y)).sum(dim=-1)
            cdf_hi = torch.where(
                y_v >= HURDLE_T_MAX,
                torch.ones_like(w0_v),
                w0_v * (y_v >= 0.0).float() + ln_cdf,
            ).clamp(1e-4, 1.0 - 1e-4)
            # Midpoint PIT inside the Dirac atom at 0.0
            cdf_lo = torch.where(y_v == 0.0, ln_cdf, cdf_hi).clamp(1e-4, 1.0 - 1e-4)
            return (0.5 * (cdf_lo + cdf_hi)).clamp(1e-4, 1.0 - 1e-4)

        u1 = _pit(a)
        u2 = _pit(d)
        u1_np = u1.cpu().numpy().astype(np.float64)
        u2_np = u2.cpu().numpy().astype(np.float64)
        nu_det = float(np.clip(nu_raw.detach().item(), NU_MIN, NU_MAX))
        t1 = torch.from_numpy(np.clip(stdtrit(nu_det, u1_np), -25.0, 25.0).astype(np.float32)).to(factors.device)
        t2 = torch.from_numpy(np.clip(stdtrit(nu_det, u2_np), -25.0, 25.0).astype(np.float32)).to(factors.device)

        # Total derivative dNLL/dnu at fixed (u1, u2) and rho (includes dF_nu^{-1}/dnu).
        rho_np = rho.detach().cpu().numpy().astype(np.float64)
        nu_lo = max(NU_MIN, nu_det - nu_fd_eps)
        nu_hi = min(NU_MAX, nu_det + nu_fd_eps)
        nll_lo = _biv_student_t_copula_nll_np(u1_np, u2_np, rho_np, nu_lo)
        nll_hi = _biv_student_t_copula_nll_np(u1_np, u2_np, rho_np, nu_hi)
        d_nll_d_nu = (nll_hi - nll_lo) / max(nu_hi - nu_lo, 1e-6)

    quad = (t1 * t1 - 2.0 * rho * t1 * t2 + t2 * t2) / (nu_det * omr2)
    c_norm = (
        -math.lgamma(0.5 * (nu_det + 2.0))
        - math.lgamma(0.5 * nu_det)
        + 2.0 * math.lgamma(0.5 * (nu_det + 1.0))
    )
    nll_rho = (
        c_norm
        + 0.5 * torch.log(omr2)
        + 0.5 * (nu_det + 2.0) * torch.log1p(quad.clamp_min(0.0))
        - 0.5 * (nu_det + 1.0) * (torch.log1p((t1 * t1) / nu_det) + torch.log1p((t2 * t2) / nu_det))
    ).mean()
    return nll_rho + (nu_raw - nu_raw.detach()) * float(d_nll_d_nu)


def _resolve_pair_y_catch(
    margin_sched: np.ndarray,
    y_can: np.ndarray | None,
    y_delay: np.ndarray | None,
    arr_idx: np.ndarray,
    dep_idx: np.ndarray,
    *,
    pair_actual_margin: np.ndarray | None = None,
    pair_margin_is_scheduled: bool = False,
) -> np.ndarray:
    """Compute leak-free binary transfer catch label without double-adding realized delays.

    - When ``pair_actual_margin`` is present (fixed cache): ``y_catch = (actual >= 0)``
      (and both legs non-canceled when ``y_can`` is provided).
    - When ``pair_actual_margin`` is absent: ONLY compute from ``margin_sched + y_delay[d] - y_delay[a]``
      when ``pair_margin_is_scheduled=True`` is explicitly confirmed; otherwise raise ``ValueError``
      to prevent silent double-leakage on legacy caches.
    """
    if pair_actual_margin is not None:
        caught = np.asarray(pair_actual_margin, dtype=np.float32) >= 0.0
        if y_can is not None:
            caught &= (y_can[arr_idx] < 0.5) & (y_can[dep_idx] < 0.5)
        return caught.astype(np.float32)
    if not pair_margin_is_scheduled:
        raise ValueError(
            "Cache chunk lacks 'pair_actual_margin' and is not confirmed scheduled-only. "
            "Legacy gnn_cache_v2 caches leaked realized delays/cancellations into 'pair_margin'; "
            "rebuild the cache with build_gnn_graphs_v2.py (pair_margin_semantics='scheduled_only') "
            "or pass pair_margin_is_scheduled=True only when 'pair_margin' is confirmed scheduled."
        )
    if y_delay is None or y_can is None:
        return np.ones(len(arr_idx), dtype=np.float32)
    caught = (y_can[arr_idx] < 0.5) & (y_can[dep_idx] < 0.5) & (
        (margin_sched + y_delay[dep_idx] - y_delay[arr_idx]) >= 0.0
    )
    return caught.astype(np.float32)


def _compute_copula_transfer_probs_from_heads(
    w0: torch.Tensor,
    w_mix: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    p_cancel: torch.Tensor,
    factors: torch.Tensor,
    nu: torch.Tensor,
    arr_idx: np.ndarray,
    dep_idx: np.ndarray,
    sched_margin_min: np.ndarray,
    *,
    mc_draws: int = 4000,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Slice head tensors by ``(arr_idx, dep_idx)`` and evaluate via Student-t copula MC."""
    w0_n = w0.detach().cpu().numpy()
    wm_n = w_mix.detach().cpu().numpy()
    mu_n = mu.detach().cpu().numpy()
    sg_n = sigma.detach().cpu().numpy()
    pc_n = p_cancel.detach().squeeze(-1).cpu().numpy()
    f_n = factors.detach().cpu().numpy()
    nu_val = float(nu.detach().item())
    return eval_copula_transfer_mc(
        w0_n[arr_idx], wm_n[arr_idx], mu_n[arr_idx], sg_n[arr_idx], pc_n[arr_idx], f_n[arr_idx],
        w0_n[dep_idx], wm_n[dep_idx], mu_n[dep_idx], sg_n[dep_idx], pc_n[dep_idx], f_n[dep_idx],
        sched_margin_min,
        nu=nu_val,
        mc_draws=mc_draws,
        seed=seed,
        device=device,
    )


def moln_expected_value_np(
    w0: np.ndarray, w_mix: np.ndarray, mu: np.ndarray, sigma: np.ndarray,
    *, delta: float = HURDLE_DELTA, t_max: float = HURDLE_T_MAX,
) -> np.ndarray:
    from scipy.special import ndtr
    b = max(t_max - delta, 1e-3)
    z_max = (math.log(b) - mu) / sigma
    p_cens = 1.0 - ndtr(z_max)
    m_trunc = np.exp(np.clip(mu + 0.5 * sigma * sigma, -40, 40)) * ndtr(z_max - sigma)
    e_v = m_trunc + b * p_cens
    return np.sum(w_mix * (e_v + delta), axis=-1)


def moln_cdf_scalar_np(
    w0: np.ndarray, w_mix: np.ndarray, mu: np.ndarray, sigma: np.ndarray,
    y_val: float, *, delta: float = HURDLE_DELTA, t_max: float = HURDLE_T_MAX,
) -> np.ndarray:
    """CDF P(Y <= y_val) under exact Dirac spike at 0.0 + right-censored SLN."""
    from scipy.special import ndtr
    w0_1d = w0.reshape(-1)
    if y_val >= t_max:
        return np.ones_like(w0_1d)
    u0_cdf = 1.0 if y_val >= 0.0 else 0.0
    y_t = y_val - delta
    if y_t <= 0.0:
        ln_cdf = np.zeros_like(w0_1d)
    else:
        z = (math.log(y_t) - mu) / sigma
        ln_cdf = np.sum(w_mix * ndtr(z), axis=-1)
    return np.clip(w0_1d * u0_cdf + ln_cdf, 0.0, 1.0)


def moln_quantile_np(
    w0: np.ndarray, w_mix: np.ndarray, mu: np.ndarray, sigma: np.ndarray,
    q: float = 0.90, *, delta: float = HURDLE_DELTA, t_max: float = HURDLE_T_MAX,
) -> np.ndarray:
    """Bisection quantile for Hurdle-MoLN (Dirac at 0.0)."""
    from scipy.special import ndtr
    lo = np.full(len(w0), delta, dtype=np.float64)
    hi = np.full(len(w0), t_max, dtype=np.float64)
    w0_1d = w0.reshape(-1)
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        u0_cdf = (mid >= 0.0).astype(np.float64)
        y_t = np.maximum(mid - delta, 1e-9)[:, None]
        z = (np.log(y_t) - mu) / sigma
        ln_cdf = np.sum(w_mix * ndtr(z), axis=-1)
        cdf = np.where(mid >= t_max, 1.0, w0_1d * u0_cdf + np.where(mid - delta <= 0.0, 0.0, ln_cdf))
        hi = np.where(cdf >= q, mid, hi)
        lo = np.where(cdf < q, mid, lo)
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Online Causal Recalibration Helper (strictly >= 2-4h lag, tau_eff=2000)
# ---------------------------------------------------------------------------

class OnlineCausalRecalibrator:
    """Online causal bias/temperature recalibrator with strict settlement lag & shrinkage.

    Only observations with `(now_epoch - event_settled_epoch) >= min_lag_hours * 3600`
    are eligible. Per-feed/per-regime logit offsets are shrunk toward 0 via
    pseudocount `tau_eff=2000.0`: `offset = (n / (n + tau_eff)) * raw_offset`.
    """

    def __init__(
        self,
        min_lag_hours: float = RECALIB_MIN_LAG_HOURS,
        tau_eff: float = RECALIB_TAU_EFF,
    ) -> None:
        if min_lag_hours < 2.0:
            raise ValueError(f"Settlement lag must be >= 2.0h (got {min_lag_hours})")
        self.min_lag_sec = float(min_lag_hours) * 3600.0
        self.tau_eff = float(tau_eff)
        self.offsets: dict[int, float] = {}
        self.counts: dict[int, int] = {}

    def fit_feed_offsets(
        self,
        now_epoch: float,
        event_settled_epoch: np.ndarray,
        feed_id: np.ndarray,
        pred_logits: np.ndarray,
        y_true: np.ndarray,
    ) -> dict[int, dict[str, float]]:
        eligible = (now_epoch - event_settled_epoch.astype(np.float64)) >= self.min_lag_sec
        report: dict[int, dict[str, float]] = {}
        if not np.any(eligible):
            return report

        f_el = feed_id[eligible]
        z_el = pred_logits[eligible].astype(np.float64)
        y_el = y_true[eligible].astype(np.float64)

        for fid in np.unique(f_el):
            m = f_el == fid
            n = int(np.sum(m))
            p_pred = 1.0 / (1.0 + np.exp(-np.clip(z_el[m], -20.0, 20.0)))
            mean_p = float(np.clip(np.mean(p_pred), 1e-6, 1.0 - 1e-6))
            mean_y = float(np.clip(np.mean(y_el[m]), 1e-6, 1.0 - 1e-6))
            raw_shift = math.log(mean_y / (1.0 - mean_y)) - math.log(mean_p / (1.0 - mean_p))
            shrink = n / (n + self.tau_eff)
            eff_shift = shrink * raw_shift
            self.offsets[int(fid)] = eff_shift
            self.counts[int(fid)] = n
            report[int(fid)] = {
                "n_eligible": float(n),
                "shrinkage": round(shrink, 6),
                "raw_shift": round(raw_shift, 6),
                "effective_shift": round(eff_shift, 6),
            }
        return report

    def apply(self, pred_logits: np.ndarray, feed_id: np.ndarray) -> np.ndarray:
        out = pred_logits.astype(np.float64, copy=True)
        for fid, shift in self.offsets.items():
            out[feed_id == fid] += shift
        return out


# ---------------------------------------------------------------------------
# DF-ST-GSN Architecture with Zero-Init FiLM, Dual-Mode Cancel, Student-t Factors
# ---------------------------------------------------------------------------

def apply_rope(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s_len = q.shape[2]
    d_h = q.shape[3]
    half = d_h // 2
    pos = torch.arange(s_len, device=q.device, dtype=torch.float32)
    idx = torch.arange(half, device=q.device, dtype=torch.float32)
    inv_freq = torch.pow(10000.0, -idx / float(half))
    freqs = pos.unsqueeze(1) * inv_freq.unsqueeze(0)
    cos = torch.cos(freqs).view(1, 1, s_len, half).to(q.dtype)
    sin = torch.sin(freqs).view(1, 1, s_len, half).to(q.dtype)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return _rot(q), _rot(k)


class PLRStem(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(spec.n_num_features, spec.n_plr_freqs) * 0.2)
        plr_dim = spec.n_num_features * spec.n_plr_freqs * 2
        self.plr_proj = nn.Linear(plr_dim, spec.d_model)
        self.emb_cat = nn.Embedding(spec.n_cat_vocab, 8)
        self.emb_owner = nn.Embedding(spec.n_owner_vocab, 16)
        self.emb_tod = nn.Embedding(spec.n_tod_vocab, 4)
        enc_in = spec.d_model + spec.n_mask_features + 8 + 16 + 4
        self.out_mlp = nn.Sequential(
            nn.Linear(enc_in, spec.d_model),
            nn.LayerNorm(spec.d_model),
            nn.SiLU(),
            nn.Linear(spec.d_model, spec.d_model),
        )

    def forward(self, x_num: torch.Tensor, x_mask: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        angles = (2.0 * math.pi) * x_num.float().clamp(-10.0, 10.0).unsqueeze(-1) * self.freqs.float()
        plr = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        h_num = F.silu(self.plr_proj(plr.reshape(x_num.shape[0], -1).to(self.plr_proj.weight.dtype)))
        ec = self.emb_cat(x_cat[:, 0].clamp(0, self.emb_cat.num_embeddings - 1)).to(h_num.dtype)
        eo = self.emb_owner(x_cat[:, 1].clamp(0, self.emb_owner.num_embeddings - 1)).to(h_num.dtype)
        et = self.emb_tod(x_cat[:, 2].clamp(0, self.emb_tod.num_embeddings - 1)).to(h_num.dtype)
        return self.out_mlp(torch.cat([h_num, x_mask.to(h_num.dtype), ec, eo, et], dim=-1))


class AxialTripTransformer(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.d_model = spec.d_model
        self.n_heads = spec.n_heads
        self.d_head = spec.d_model // spec.n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.norm = nn.LayerNorm(spec.d_model)
        self.qkv_proj = nn.Linear(spec.d_model, 3 * spec.d_model, bias=False)
        self.o_proj = nn.Linear(spec.d_model, spec.d_model, bias=False)

    def forward(self, h: torch.Tensor, trip_node_idx: torch.Tensor, trip_valid: torch.Tensor) -> torch.Tensor:
        n_nodes = h.shape[0]
        t_len, s_len = trip_node_idx.shape[0], trip_node_idx.shape[1]
        seq = self.norm(h)[trip_node_idx]
        qkv = self.qkv_proj(seq).view(t_len, s_len, 3, self.n_heads, self.d_head)
        q, k, v = (qkv[:, :, i].permute(0, 2, 1, 3) for i in range(3))
        q, k = apply_rope(q, k)

        attn = torch.matmul(q, k.transpose(-2, -1)).float() * self.scale
        attn = attn + (1.0 - trip_valid.float().unsqueeze(1).unsqueeze(2)) * (-1e4)
        out = torch.matmul(F.softmax(attn, dim=-1).to(v.dtype), v)
        out = self.o_proj(out.permute(0, 2, 1, 3).reshape(t_len, s_len, self.d_model))
        out = out * trip_valid.unsqueeze(-1).to(out.dtype)

        flat_idx = trip_node_idx.reshape(-1)
        flat_out = out.reshape(-1, self.d_model).float()
        delta = torch.zeros((n_nodes, self.d_model), device=h.device, dtype=torch.float32)
        delta = delta.scatter_add(0, flat_idx.unsqueeze(-1).expand(-1, self.d_model), flat_out)
        return h + delta.to(h.dtype)


class FactorizedEdgeGATv2(nn.Module):
    """ONNX opset-18 safe Edge-GATv2 (NEVER uses index_reduce_ or index_add_)."""

    def __init__(self, spec: ModelSpec, agg_mode: AggMode) -> None:
        super().__init__()
        self.agg_mode = agg_mode
        self.d_model = spec.d_model
        self.n_heads = spec.n_heads
        self.d_head = spec.d_model // spec.n_heads
        self.softcap = spec.softcap

        self.norm = nn.LayerNorm(spec.d_model)
        self.q_proj = nn.Linear(spec.d_model, spec.d_model, bias=False)
        self.k_proj = nn.Linear(spec.d_model, spec.d_model, bias=False)
        self.v_proj = nn.Linear(spec.d_model, spec.d_model, bias=False)
        self.e_proj = nn.Linear(spec.n_edge_features, spec.d_model, bias=True)
        self.rel_emb = nn.Embedding(spec.n_rel_types, spec.d_model)
        self.attn_vec = nn.Parameter(torch.randn(1, spec.n_heads, self.d_head) * 0.05)
        self.o_proj = nn.Linear(spec.d_model, spec.d_model, bias=False)

    def _forward_coo(
        self, h: torch.Tensor, edge_src: torch.Tensor, edge_dst: torch.Tensor,
        edge_type: torch.Tensor, edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        n_nodes, n_edges = h.shape[0], edge_src.shape[0]
        hh, d_h = self.n_heads, self.d_head
        h_n = self.norm(h)
        q = self.q_proj(h_n).view(n_nodes, hh, d_h)
        k = self.k_proj(h_n).view(n_nodes, hh, d_h)
        v = self.v_proj(h_n).view(n_nodes, hh, d_h)
        e_emb = (
            self.e_proj(edge_attr.to(h_n.dtype))
            + self.rel_emb(edge_type.clamp(0, self.rel_emb.num_embeddings - 1)).to(h_n.dtype)
        ).view(n_edges, hh, d_h)

        z = F.leaky_relu(q[edge_dst] + k[edge_src] + e_emb, negative_slope=0.2)
        attn_logit = (z.float() * self.attn_vec.float()).sum(dim=-1)
        idx_h = edge_dst.unsqueeze(-1).expand(-1, hh)

        if self.agg_mode == "scatter_max":
            max_dst = torch.full((n_nodes, hh), -1e9, device=h.device, dtype=torch.float32)
            max_dst = max_dst.scatter_reduce(0, idx_h, attn_logit, reduce="amax", include_self=True)
            w = torch.exp((attn_logit - max_dst[edge_dst]).clamp(-30.0, 20.0))
        elif self.agg_mode == "softcap_add":
            w = torch.exp(self.softcap * torch.tanh(attn_logit / self.softcap))
        else:
            raise ValueError(f"Unexpected COO agg_mode={self.agg_mode}")

        denom = torch.zeros((n_nodes, hh), device=h.device, dtype=torch.float32).scatter_add(0, idx_h, w)
        alpha = (w / (denom[edge_dst] + 1e-6)).unsqueeze(-1)
        msg_in = (alpha * v[edge_src].float()).reshape(n_edges, self.d_model)
        idx_d = edge_dst.unsqueeze(-1).expand(-1, self.d_model)
        msg = torch.zeros((n_nodes, self.d_model), device=h.device, dtype=torch.float32).scatter_add(0, idx_d, msg_in)
        return h + self.o_proj(msg.to(h.dtype))

    def _forward_padded(
        self, h: torch.Tensor, nbr_src: torch.Tensor, nbr_type: torch.Tensor,
        nbr_attr: torch.Tensor, nbr_mask: torch.Tensor,
    ) -> torch.Tensor:
        n_nodes, d_max = h.shape[0], nbr_src.shape[1]
        hh, d_h = self.n_heads, self.d_head
        h_n = self.norm(h)
        q = self.q_proj(h_n).view(n_nodes, 1, hh, d_h)
        k_nbr = self.k_proj(h_n).view(n_nodes, hh, d_h)[nbr_src]
        v_nbr = self.v_proj(h_n).view(n_nodes, hh, d_h)[nbr_src]
        e_emb = (
            self.e_proj(nbr_attr.to(h_n.dtype))
            + self.rel_emb(nbr_type.clamp(0, self.rel_emb.num_embeddings - 1)).to(h_n.dtype)
        ).view(n_nodes, d_max, hh, d_h)
        z = F.leaky_relu(q + k_nbr + e_emb, negative_slope=0.2)
        attn_logit = (z.float() * self.attn_vec.float().unsqueeze(1)).sum(dim=-1)
        mask = nbr_mask.float().unsqueeze(-1)
        alpha = F.softmax(attn_logit + (1.0 - mask) * (-1e4), dim=1) * mask
        msg = (alpha.to(v_nbr.dtype).unsqueeze(-1) * v_nbr).sum(dim=1)
        return h + self.o_proj(msg.reshape(n_nodes, self.d_model)).to(h.dtype)

    def forward(self, h: torch.Tensor, *edge_args: torch.Tensor) -> torch.Tensor:
        if self.agg_mode == "padded_reducemax":
            return self._forward_padded(h, *edge_args)
        return self._forward_coo(h, *edge_args)


class SwiGLUFFN(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(spec.d_model)
        self.w_gate = nn.Linear(spec.d_model, spec.d_ff, bias=False)
        self.w_up = nn.Linear(spec.d_model, spec.d_ff, bias=False)
        self.w_down = nn.Linear(spec.d_ff, spec.d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.norm(h)
        return h + self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class DFSTGSNBlock(nn.Module):
    def __init__(self, spec: ModelSpec, agg_mode: AggMode) -> None:
        super().__init__()
        self.trip_attn = AxialTripTransformer(spec)
        self.edge_gat = FactorizedEdgeGATv2(spec, agg_mode=agg_mode)
        self.ffn = SwiGLUFFN(spec)

    def forward(self, h: torch.Tensor, trip_node_idx: torch.Tensor, trip_valid: torch.Tensor, *edge_args: torch.Tensor) -> torch.Tensor:
        h = self.trip_attn(h, trip_node_idx, trip_valid)
        h = self.edge_gat(h, *edge_args)
        return self.ffn(h)


class ZeroInitFeedFiLM(nn.Module):
    """Per-feed FiLM adapter (<10k params) initialized to exact identity (gamma=0, beta=0)."""

    def __init__(self, d_model: int, n_feeds: int = 16, emb_dim: int = 8, hidden: int = 16) -> None:
        super().__init__()
        self.d_model = d_model
        self.feed_emb = nn.Embedding(n_feeds, emb_dim)
        self.net = nn.Sequential(
            nn.Linear(emb_dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * d_model),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        n_params = sum(p.numel() for p in self.parameters())
        assert n_params < FILM_MAX_PARAMS, f"ZeroInitFeedFiLM exceeds {FILM_MAX_PARAMS} params: {n_params}"

    def forward(self, h: torch.Tensor, feed_id: torch.Tensor, floor_bias_indicator: torch.Tensor) -> torch.Tensor:
        fe = self.feed_emb(feed_id.clamp(0, self.feed_emb.num_embeddings - 1)).to(h.dtype)
        fb = floor_bias_indicator.to(h.dtype).unsqueeze(-1)
        gb = self.net(torch.cat([fe, fb], dim=-1))
        gamma = gb[:, : self.d_model]
        beta = gb[:, self.d_model :]
        return (1.0 + gamma) * h + beta


class PairwiseCatchHead(nn.Module):
    """Pairwise transfer P(catch) head combining node embeddings, factor dot product & margin."""

    def __init__(self, d_model: int, hidden: int = 64) -> None:
        super().__init__()
        # Inputs: [h_arr, h_dep, |h_arr - h_dep|, factor_dot (1), margin_min (1)]
        in_dim = 3 * d_model + 2
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        h_nodes: torch.Tensor,
        factors: torch.Tensor,
        arr_idx: torch.Tensor,
        dep_idx: torch.Tensor,
        margin_min: torch.Tensor,
    ) -> torch.Tensor:
        h_a = h_nodes[arr_idx].float()
        h_d = h_nodes[dep_idx].float()
        f_dot = (factors[arr_idx].float() * factors[dep_idx].float()).sum(dim=-1, keepdim=True)
        m_feat = (margin_min.float().unsqueeze(-1) / 30.0).clamp(-5.0, 5.0)
        x = torch.cat([h_a, h_d, torch.abs(h_a - h_d), f_dot, m_feat], dim=-1)
        return self.mlp(x).squeeze(-1)


class RTRMModel(nn.Module):
    """Unified `.rtrm` DF-ST-GSN with Zero-Init FiLM, Dual-Mode Cancel, Student-t Factors & P(catch)."""

    def __init__(self, spec: ModelSpec, agg_mode: AggMode = "scatter_max", use_prior: bool = False) -> None:
        super().__init__()
        self.spec = spec
        self.agg_mode = agg_mode
        self.use_prior = use_prior

        self.stem = PLRStem(spec)
        # Optional GBDT prior injection projection (for `--prior-mode lgb_prior`).
        # Exported with an explicit 12th `prior_vec` ONNX input when `use_prior=True`.
        self.prior_proj: nn.Module | None = (
            nn.Sequential(
                nn.Linear(spec.prior_in_dim, spec.d_model),
                nn.LayerNorm(spec.d_model),
                nn.SiLU(),
            )
            if use_prior
            else None
        )
        self.blocks = nn.ModuleList([DFSTGSNBlock(spec, agg_mode=agg_mode) for _ in range(spec.n_layers)])
        self.norm_out = nn.LayerNorm(spec.d_model)
        self.film = ZeroInitFeedFiLM(spec.d_model, n_feeds=spec.n_feeds)

        m = spec.n_moln_components
        self.delay_mlp = nn.Sequential(nn.Linear(spec.d_model, spec.d_model), nn.SiLU())
        self.moln_head = nn.Linear(spec.d_model, 1 + 3 * m)
        # Dual-mode cancel: z_can = z_intr + sigmoid(z_g) * z_feed
        self.cancel_intr_head = nn.Linear(spec.d_model, 1)
        self.cancel_feed_head = nn.Linear(spec.d_model, 1)
        self.cancel_gate_head = nn.Linear(spec.d_model, 1)

        # Student-t factor head (||L_k|| <= 0.98) + learned nu in [3.0, 30.0]
        self.factor_head = nn.Sequential(
            nn.Linear(spec.d_model, spec.d_model),
            nn.SiLU(),
            nn.Linear(spec.d_model, spec.factor_dim),
        )
        # Initialized so sigmoid(0)*27 + 3 = 16.5 (reasonable heavy-tail default)
        self.raw_nu = nn.Parameter(torch.zeros(1))

        # Pairwise transfer catch head (used during training/eval; kept outside base node ONNX graph)
        self.catch_head = PairwiseCatchHead(spec.d_model)

    def encode(
        self,
        x_num: torch.Tensor,
        x_mask: torch.Tensor,
        x_cat: torch.Tensor,
        trip_node_idx: torch.Tensor,
        trip_valid: torch.Tensor,
        edge_a: torch.Tensor,
        edge_b: torch.Tensor,
        edge_c: torch.Tensor,
        edge_d: torch.Tensor,
        feed_id: torch.Tensor,
        floor_bias_indicator: torch.Tensor,
        *,
        use_film: bool = True,
        prior_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.stem(x_num, x_mask, x_cat)
        if self.prior_proj is not None and prior_vec is not None:
            h = h + self.prior_proj(prior_vec.to(h.dtype))
        for blk in self.blocks:
            h = blk(h, trip_node_idx, trip_valid, edge_a, edge_b, edge_c, edge_d)
        h_out = self.norm_out(h)
        if use_film:
            h_out = self.film(h_out, feed_id, floor_bias_indicator)
        return h_out

    def run_heads(self, h_out: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h_f = h_out.float()
        m = self.spec.n_moln_components
        z = self.delay_mlp(h_f)
        raw_moln = self.moln_head(z)
        w0 = torch.sigmoid(raw_moln[:, 0:1])
        w_mix = (1.0 - w0) * F.softmax(raw_moln[:, 1 : 1 + m], dim=-1)
        mu = raw_moln[:, 1 + m : 1 + 2 * m].clamp(-3.0, 7.0)
        sigma = (F.softplus(raw_moln[:, 1 + 2 * m : 1 + 3 * m]) + self.spec.sigma_min).clamp(self.spec.sigma_min, 1.5)

        # Dual-mode cancel head
        z_intr = self.cancel_intr_head(z)
        z_feed = self.cancel_feed_head(z)
        z_gate = self.cancel_gate_head(z)
        z_can = z_intr + torch.sigmoid(z_gate) * z_feed
        p_cancel = torch.sigmoid(z_can)

        # Student-t factor loadings capped at ||L_k||_2 <= 0.98
        f_raw = self.factor_head(h_f)
        f_norm = torch.sqrt((f_raw * f_raw).sum(dim=-1, keepdim=True) + 1e-8)
        scale = torch.clamp(f_norm, min=self.spec.max_factor_norm)
        factors = f_raw * (self.spec.max_factor_norm / scale)

        nu = NU_MIN + (NU_MAX - NU_MIN) * torch.sigmoid(self.raw_nu).expand(1)
        return w0, w_mix, mu, sigma, z_intr, z_feed, z_gate, z_can, p_cancel, factors, nu

    def forward(
        self,
        x_num: torch.Tensor,
        x_mask: torch.Tensor,
        x_cat: torch.Tensor,
        trip_node_idx: torch.Tensor,
        trip_valid: torch.Tensor,
        edge_a: torch.Tensor,
        edge_b: torch.Tensor,
        edge_c: torch.Tensor,
        edge_d: torch.Tensor,
        feed_id: torch.Tensor,
        floor_bias_indicator: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        h_out = self.encode(
            x_num, x_mask, x_cat, trip_node_idx, trip_valid,
            edge_a, edge_b, edge_c, edge_d, feed_id, floor_bias_indicator,
            use_film=True,
        )
        return self.run_heads(h_out)


class RTRMOnnxWithPrior(nn.Module):
    """ONNX export wrapper exposing `prior_vec` explicitly for `lgb_prior` models."""

    def __init__(self, model: RTRMModel) -> None:
        super().__init__()
        if not model.use_prior or model.prior_proj is None:
            raise ValueError("RTRMOnnxWithPrior requires a model with use_prior=True")
        self.model = model

    def forward(
        self,
        x_num: torch.Tensor,
        x_mask: torch.Tensor,
        x_cat: torch.Tensor,
        trip_node_idx: torch.Tensor,
        trip_valid: torch.Tensor,
        edge_a: torch.Tensor,
        edge_b: torch.Tensor,
        edge_c: torch.Tensor,
        edge_d: torch.Tensor,
        feed_id: torch.Tensor,
        floor_bias_indicator: torch.Tensor,
        prior_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        h_out = self.model.encode(
            x_num, x_mask, x_cat, trip_node_idx, trip_valid,
            edge_a, edge_b, edge_c, edge_d, feed_id, floor_bias_indicator,
            use_film=True,
            prior_vec=prior_vec,
        )
        return self.model.run_heads(h_out)


# ---------------------------------------------------------------------------
# Data synthesis (for smoke tests) & input helpers
# ---------------------------------------------------------------------------

def input_names_for(agg_mode: AggMode, *, use_prior: bool = False) -> list[str]:
    base = ["x_num", "x_mask", "x_cat", "trip_node_idx", "trip_valid"]
    edges = (
        ["nbr_src", "nbr_type", "nbr_attr", "nbr_mask"]
        if agg_mode == "padded_reducemax"
        else ["edge_src", "edge_dst", "edge_type", "edge_attr"]
    )
    names = base + edges + ["feed_id", "floor_bias_indicator"]
    if use_prior:
        names.append("prior_vec")
    return names


def make_synthetic_batch(
    spec: ModelSpec,
    agg_mode: AggMode,
    n_nodes: int = 64,
    n_edges: int = 256,
    trip_len: int = 8,
    deg_max: int = 6,
    n_pairs: int = 32,
    seed: int = 42,
    *,
    use_prior: bool = False,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_num = rng.standard_normal((n_nodes, spec.n_num_features), dtype=np.float32)
    x_mask = (rng.random((n_nodes, spec.n_mask_features)) > 0.1).astype(np.float32)
    x_cat = np.stack(
        [
            rng.integers(0, spec.n_cat_vocab, size=n_nodes, dtype=np.int64),
            rng.integers(0, spec.n_owner_vocab, size=n_nodes, dtype=np.int64),
            rng.integers(0, spec.n_tod_vocab, size=n_nodes, dtype=np.int64),
        ],
        axis=1,
    )
    n_trips = math.ceil(n_nodes / trip_len)
    padded_total = n_trips * trip_len
    idx_flat = np.arange(padded_total, dtype=np.int64)
    trip_valid = (idx_flat < n_nodes).astype(np.float32).reshape(n_trips, trip_len)
    trip_node_idx = np.minimum(idx_flat, n_nodes - 1).reshape(n_trips, trip_len)

    feed: dict[str, np.ndarray] = {
        "x_num": x_num,
        "x_mask": x_mask,
        "x_cat": x_cat,
        "trip_node_idx": trip_node_idx,
        "trip_valid": trip_valid,
        "feed_id": rng.integers(0, spec.n_feeds, size=n_nodes, dtype=np.int64),
        "floor_bias_indicator": rng.integers(0, 2, size=n_nodes).astype(np.float32),
    }
    if agg_mode == "padded_reducemax":
        feed["nbr_src"] = rng.integers(0, n_nodes, size=(n_nodes, deg_max), dtype=np.int64)
        feed["nbr_type"] = rng.integers(0, spec.n_rel_types, size=(n_nodes, deg_max), dtype=np.int64)
        feed["nbr_attr"] = rng.standard_normal((n_nodes, deg_max, spec.n_edge_features), dtype=np.float32)
        nbr_mask = (rng.random((n_nodes, deg_max)) < 0.7).astype(np.float32)
        nbr_mask[:, 0] = 1.0
        feed["nbr_mask"] = nbr_mask
    else:
        feed["edge_src"] = rng.integers(0, n_nodes, size=n_edges, dtype=np.int64)
        feed["edge_dst"] = rng.integers(0, n_nodes, size=n_edges, dtype=np.int64)
        feed["edge_type"] = rng.integers(0, spec.n_rel_types, size=n_edges, dtype=np.int64)
        feed["edge_attr"] = rng.standard_normal((n_edges, spec.n_edge_features), dtype=np.float32)

    # Synthetic targets
    y_can = (rng.random(n_nodes) < 0.08).astype(np.float32)
    y_obs_up = (rng.random(n_nodes) < 0.5).astype(np.float32)
    y_pb0 = (rng.random(n_nodes) < 0.5).astype(np.float32)
    is_fv = (rng.random(n_nodes) < 0.25).astype(np.float32)
    y_delay = np.where(
        rng.random(n_nodes) < 0.45,
        0.0,
        np.clip(rng.lognormal(mean=1.4, sigma=0.8, size=n_nodes) - 2.0, HURDLE_DELTA, HURDLE_T_MAX),
    ).astype(np.float32)
    arr_idx = rng.integers(0, n_nodes, size=n_pairs, dtype=np.int64)
    dep_idx = rng.integers(0, n_nodes, size=n_pairs, dtype=np.int64)
    margin_min = rng.uniform(2.0, 25.0, size=n_pairs).astype(np.float32)
    y_catch = (rng.random(n_pairs) < 0.82).astype(np.float32)

    feed.update(
        {
            "y_can": y_can,
            "y_obs_up": y_obs_up,
            "y_pb0": y_pb0,
            "is_fv": is_fv,
            "y_delay": y_delay,
            "arr_idx": arr_idx,
            "dep_idx": dep_idx,
            "margin_min": margin_min,
            "y_catch": y_catch,
        }
    )
    if use_prior:
        feed["prior_vec"] = rng.standard_normal((n_nodes, spec.prior_in_dim), dtype=np.float32)
    return feed


def _model_args_from_feed(
    feed: dict[str, np.ndarray],
    agg_mode: AggMode,
    device: torch.device,
    *,
    use_prior: bool = False,
) -> tuple[torch.Tensor, ...]:
    names = input_names_for(agg_mode, use_prior=use_prior)
    return tuple(torch.from_numpy(feed[n]).to(device) for n in names)


def _is_feed_num_col(name: str) -> bool:
    return (
        name.startswith(("d_obs_", "iris_"))
        or name in {
            "d_ris", "ris_age_min", "obs_age_min", "has_ris_snapshot", "has_obs_upstream",
            "is_canceled_ris", "ris_minus_eb", "has_iris_feed",
            "umlauf_d_obs", "umlauf_d_ris", "umlauf_is_canceled_ris",
        }
    )


def _feed_feature_indices(scaler: dict[str, Any]) -> tuple[list[int], list[int]]:
    num_idx = [i for i, c in enumerate(scaler["num_cols"]) if _is_feed_num_col(c)]
    mask_idx = [i for i, c in enumerate(scaler["nullable_cols"]) if _is_feed_num_col(c)]
    return num_idx, mask_idx


def apply_ph05_parity_augs(
    x_num: torch.Tensor,
    x_mask: torch.Tensor,
    floor_bias_indicator: torch.Tensor,
    p_drop_feed: float = 0.15,
    feed_num_idx: list[int] | None = None,
    feed_mask_idx: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ph0.5 feed parity augmentation: mask real feed features + masks when simulating feed drop."""
    if p_drop_feed <= 0.0:
        return x_num, x_mask, floor_bias_indicator
    drop = torch.rand(x_num.shape[0], device=x_num.device) < p_drop_feed
    if not torch.any(drop):
        return x_num, x_mask, floor_bias_indicator
    xn = x_num.clone()
    xm = x_mask.clone()
    if feed_num_idx:
        idx_n = torch.tensor(feed_num_idx, device=xn.device, dtype=torch.long)
        col_mask_n = torch.zeros(xn.shape[1], device=xn.device, dtype=torch.bool)
        col_mask_n[idx_n] = True
        xn[drop.unsqueeze(1) & col_mask_n.unsqueeze(0)] = 0.0
    if feed_mask_idx:
        idx_m = torch.tensor(feed_mask_idx, device=xm.device, dtype=torch.long)
        col_mask_m = torch.zeros(xm.shape[1], device=xm.device, dtype=torch.bool)
        col_mask_m[idx_m] = True
        xm[drop.unsqueeze(1) & col_mask_m.unsqueeze(0)] = 0.0
    fb_aug = torch.clamp(floor_bias_indicator + drop.float(), 0.0, 1.0)
    return xn, xm, fb_aug


def compute_total_loss(
    model: RTRMModel,
    feed: dict[str, np.ndarray],
    agg_mode: AggMode,
    device: torch.device,
    *,
    apply_augs: bool = True,
    teacher_kd_w: float = 0.0,
    feed_num_idx: list[int] | None = None,
    feed_mask_idx: list[int] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    args = list(_model_args_from_feed(feed, agg_mode, device))
    if apply_augs:
        args[0], args[1], args[-1] = apply_ph05_parity_augs(
            args[0], args[1], args[-1],
            feed_num_idx=feed_num_idx,
            feed_mask_idx=feed_mask_idx,
        )

    prior_vec = (
        torch.from_numpy(feed["prior_vec"]).to(device)
        if model.use_prior and "prior_vec" in feed
        else None
    )
    h_out = model.encode(*args, use_film=True, prior_vec=prior_vec)
    w0, w_mix, mu, sigma, z_intr, z_feed, z_gate, z_can, p_cancel, factors, nu = model.run_heads(h_out)

    y_can = torch.from_numpy(feed["y_can"]).to(device)
    y_delay = torch.from_numpy(feed["y_delay"]).to(device)
    nc = y_can < 0.5

    if nc.any():
        crps = censored_hurdle_moln_crps(
            w0[nc], w_mix[nc], mu[nc], sigma[nc], y_delay[nc],
            delta=HURDLE_DELTA, t_max=HURDLE_T_MAX, half_w=HURDLE_HALF_W, sigma_min=HURDLE_SIGMA_MIN,
        ).mean()
    else:
        crps = torch.zeros((), device=device)

    bce_can = F.binary_cross_entropy_with_logits(z_can.squeeze(-1), y_can)
    bce_intr = F.binary_cross_entropy_with_logits(z_intr.squeeze(-1), y_can)

    arr_idx = torch.from_numpy(feed["arr_idx"]).to(device)
    dep_idx = torch.from_numpy(feed["dep_idx"]).to(device)
    margin = torch.from_numpy(feed["margin_min"]).to(device)
    y_catch = torch.from_numpy(feed["y_catch"]).to(device)
    if arr_idx.numel() > 0:
        # Strictly scheduled margin_min enters catch_head (never pair_actual_margin).
        catch_logit = model.catch_head(h_out, factors, arr_idx, dep_idx, margin)
        bce_catch = F.binary_cross_entropy_with_logits(catch_logit, y_catch)
        valid_pairs = (y_can[arr_idx] < 0.5) & (y_can[dep_idx] < 0.5)
        loss_copula = _student_t_copula_nll_torch(
            w0, w_mix, mu, sigma, y_delay, factors, nu, arr_idx, dep_idx, valid_pairs,
        )
    else:
        bce_catch = torch.zeros((), device=device)
        loss_copula = torch.zeros((), device=device)

    total = crps + bce_can + CANCEL_INTR_AUX_WEIGHT * bce_intr + 0.25 * bce_catch + COPULA_NLL_WEIGHT * loss_copula

    # KD slot for v7_distilled_l4 (cancel logit BCE KD + delay E[Y] SmoothL1 KD)
    kd_val = 0.0
    if teacher_kd_w > 0.0:
        if "teacher_p_can" in feed:
            tp = torch.from_numpy(feed["teacher_p_can"]).to(device)
            kd_c = F.binary_cross_entropy_with_logits(z_can.squeeze(-1), tp)
            total = total + teacher_kd_w * kd_c
            kd_val += float(kd_c.detach().item())
        if "teacher_delay_exp" in feed and nc.any():
            td = torch.from_numpy(feed["teacher_delay_exp"]).to(device)[nc]
            b_cap = max(HURDLE_T_MAX - HURDLE_DELTA, 1e-3)
            z_max = (math.log(b_cap) - mu[nc].float()) / sigma[nc].float().clamp(HURDLE_SIGMA_MIN, 1.5)
            p_cens = 1.0 - _norm_cdf(z_max)
            log_m = mu[nc].float() + 0.5 * (sigma[nc].float().clamp(HURDLE_SIGMA_MIN, 1.5) ** 2)
            m_trunc = torch.exp((log_m + _log_ndtr_safe(z_max - sigma[nc].float().clamp(HURDLE_SIGMA_MIN, 1.5))).clamp(max=40.0))
            e_v = m_trunc + b_cap * p_cens
            e_pred = torch.sum(w_mix[nc].float() * (e_v + HURDLE_DELTA), dim=-1)
            kd_d = F.smooth_l1_loss(e_pred, td, beta=2.0)
            total = total + (0.2 * teacher_kd_w) * kd_d
            kd_val += float(kd_d.detach().item())

    parts = {
        "total": float(total.detach().item()),
        "crps": float(crps.detach().item()),
        "bce_can": float(bce_can.detach().item()),
        "bce_intr": float(bce_intr.detach().item()),
        "bce_catch": float(bce_catch.detach().item()),
        "loss_copula": float(loss_copula.detach().item()),
        "kd": kd_val,
        "nu": float(nu.detach().item()),
    }
    return total, parts


# ---------------------------------------------------------------------------
# Metrics (exact benchmarks_v7-compatible keys)
# ---------------------------------------------------------------------------

def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = (y_true > 0.5).astype(np.int32)
    n_pos = int(np.sum(yt))
    n_neg = int(len(yt) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(yt, y_score))
    except ImportError:
        # Exact rank-based Mann-Whitney AUC fallback (zero sklearn dependency)
        order = np.argsort(y_score, kind="mergesort")
        ranks = np.empty(len(y_score), dtype=np.float64)
        ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
        # Handle ties with average rank
        ys = y_score[order]
        i = 0
        while i < len(ys):
            j = i + 1
            while j < len(ys) and ys[j] == ys[i]:
                j += 1
            if j - i > 1:
                ranks[order[i:j]] = 0.5 * (i + 1 + j)
            i = j
        sum_pos = float(np.sum(ranks[yt == 1]))
        return float((sum_pos - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def evaluate_metrics(
    model: RTRMModel,
    feed: dict[str, np.ndarray],
    agg_mode: AggMode,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        args = _model_args_from_feed(feed, agg_mode, device)
        prior_vec = (
            torch.from_numpy(feed["prior_vec"]).to(device)
            if model.use_prior and "prior_vec" in feed
            else None
        )
        h_out = model.encode(*args, use_film=True, prior_vec=prior_vec)
        w0, w_mix, mu, sigma, z_intr, z_feed, z_gate, z_can, p_cancel, factors, nu = model.run_heads(h_out)
        arr_idx_np = feed["arr_idx"]
        dep_idx_np = feed["dep_idx"]
        margin_np = feed["margin_min"]
        if len(arr_idx_np) > 0:
            p_catch = _compute_copula_transfer_probs_from_heads(
                w0, w_mix, mu, sigma, p_cancel, factors, nu,
                arr_idx_np, dep_idx_np, margin_np,
                mc_draws=4000, seed=42, device=device,
            )
        else:
            p_catch = np.zeros(0, dtype=np.float64)

        y_can = feed["y_can"].astype(np.float64)
        y_delay = feed["y_delay"].astype(np.float64)
        is_fv = feed["is_fv"] > 0.5
        nc = y_can < 0.5

        crps_all = censored_hurdle_moln_crps(
            w0[nc], w_mix[nc], mu[nc], sigma[nc], torch.from_numpy(y_delay[nc]).to(device),
        ).cpu().numpy()
        w0_n, wm_n, mu_n, sg_n = w0[nc].cpu().numpy(), w_mix[nc].cpu().numpy(), mu[nc].cpu().numpy(), sigma[nc].cpu().numpy()
        yd_n = y_delay[nc]
        fv_nc = is_fv[nc]

        p_gt15 = 1.0 - moln_cdf_scalar_np(w0_n, wm_n, mu_n, sg_n, 15.5)
        q90 = moln_quantile_np(w0_n, wm_n, mu_n, sg_n, q=0.90)
        mean_ed = float(np.mean(moln_expected_value_np(w0_n, wm_n, mu_n, sg_n))) if len(yd_n) else 0.0
        pc = p_cancel.squeeze(-1).cpu().numpy().astype(np.float64)

        obs_up = feed["y_obs_up"] > 0.5
        pb0 = feed["y_pb0"] > 0.5
        y_catch = feed["y_catch"].astype(np.float64)

    return {
        "crps": round(float(np.mean(crps_all)), 5) if len(crps_all) else 0.0,
        "fv_crps": round(float(np.mean(crps_all[fv_nc])), 5) if np.any(fv_nc) else 0.0,
        "brier_gt15": round(float(np.mean((p_gt15 - (yd_n > 15.5).astype(np.float64)) ** 2)), 6) if len(yd_n) else 0.0,
        "cov_le_q90": round(float(np.mean(yd_n <= q90)), 5) if len(yd_n) else 0.0,
        "mean_expected_delay": round(mean_ed, 5),
        "cancel_brier": round(float(np.mean((pc - y_can) ** 2)), 6),
        "cancel_auc": round(_safe_auc(y_can, pc), 6),
        "cancel_obs_up_auc": round(_safe_auc(y_can[obs_up], pc[obs_up]), 6) if np.any(obs_up) else float("nan"),
        "cancel_pb0_auc": round(_safe_auc(y_can[pb0], pc[pb0]), 6) if np.any(pb0) else float("nan"),
        "transfer_brier": round(float(np.mean((p_catch - y_catch) ** 2)), 6),
        "transfer_auc": round(_safe_auc(y_catch, p_catch), 6),
    }


def check_cancel_fallback_gate(
    metrics: dict[str, float],
    ref_obs_up_auc: float | None,
    live_brier: float | None = None,
) -> dict[str, Any]:
    """Evaluate Gate G3 cancel auto-fallback slot rule."""
    reasons: list[str] = []
    obs_up_auc = metrics.get("cancel_obs_up_auc", float("nan"))
    if ref_obs_up_auc is not None and not math.isnan(obs_up_auc):
        if obs_up_auc < ref_obs_up_auc - GATE_G3_OBS_UP_AUC_MARGIN:
            reasons.append(f"cancel_obs_up_auc={obs_up_auc:.5f} < ref-{GATE_G3_OBS_UP_AUC_MARGIN}={ref_obs_up_auc - GATE_G3_OBS_UP_AUC_MARGIN:.5f}")
    if live_brier is not None and live_brier > GATE_G3_LIVE_BRIER_MAX:
        reasons.append(f"live_brier={live_brier:.5f} > {GATE_G3_LIVE_BRIER_MAX}")
    return {
        "trigger_cancel_lgbm_fallback": len(reasons) > 0,
        "fallback_artifact": "cancel_lgbm.txt" if reasons else None,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# ONNX opset-18 (dynamo=True) export, op-safety assertion, ORT parity & t=8 det
# ---------------------------------------------------------------------------

def assert_onnx_op_safety(onnx_path: Path) -> dict[str, Any]:
    import onnx
    import subprocess

    model = onnx.load(str(onnx_path), load_external_data=False)
    op_counts = Counter(node.op_type for node in model.graph.node)
    forbidden = [op for op in ("IndexReduce", "IndexAdd") if op_counts[op] > 0]
    assert not forbidden, f"Forbidden ONNX ops emitted: {forbidden}"
    onnx.checker.check_model(str(onnx_path))

    # Delegate static op-safety check directly to pipeline/ci/check_onnx_safety.py
    ci_gate = Path(__file__).resolve().parents[1] / "ci" / "check_onnx_safety.py"
    ci_gate_status = "missing"
    if ci_gate.exists():
        proc = subprocess.run(
            [sys.executable, str(ci_gate), str(onnx_path)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise AssertionError(f"check_onnx_safety.py failed ({proc.returncode}): {proc.stdout} {proc.stderr}")
        ci_gate_status = "pass"

    return {
        "total_nodes": len(model.graph.node),
        "op_counts_key": {k: op_counts[k] for k in ("ScatterElements", "ScatterND", "ReduceMax", "Softmax", "Sin", "Cos") if op_counts[k] > 0},
        "forbidden_ops": forbidden,
        "ci_safety_gate": ci_gate_status,
    }


def export_and_verify_onnx(
    model: RTRMModel,
    spec: ModelSpec,
    agg_mode: AggMode,
    out_path: Path,
) -> dict[str, Any]:
    import onnxruntime as ort

    model_cpu = model.eval().cpu()
    use_prior = bool(model_cpu.use_prior)
    export_module: nn.Module = RTRMOnnxWithPrior(model_cpu).eval() if use_prior else model_cpu
    out_path.parent.mkdir(parents=True, exist_ok=True)
    in_names = input_names_for(agg_mode, use_prior=use_prior)

    f_ex = make_synthetic_batch(spec, agg_mode, n_nodes=64, n_edges=256, trip_len=8, deg_max=6, seed=7, use_prior=use_prior)
    ex_args = _model_args_from_feed(f_ex, agg_mode, torch.device("cpu"), use_prior=use_prior)

    dim_n = torch.export.Dim("N", min=16, max=500_000)
    dim_t = torch.export.Dim("T", min=2, max=100_000)
    dim_s = torch.export.Dim("S", min=2, max=128)
    dim_e = torch.export.Dim("E", min=1, max=2_000_000)
    dim_d = torch.export.Dim("D", min=1, max=64)
    edge_dyn = {0: dim_n, 1: dim_d} if agg_mode == "padded_reducemax" else {0: dim_e}
    dyn_list: list[dict[int, Any]] = [
        {0: dim_n}, {0: dim_n}, {0: dim_n},
        {0: dim_t, 1: dim_s}, {0: dim_t, 1: dim_s},
        edge_dyn, edge_dyn, edge_dyn, edge_dyn,
        {0: dim_n}, {0: dim_n},
    ]
    if use_prior:
        dyn_list.append({0: dim_n})
    dyn_shapes = tuple(dyn_list)

    t0 = time.time()
    onnx_prog = torch.onnx.export(
        export_module,
        ex_args,
        input_names=in_names,
        output_names=OUTPUT_NAMES,
        dynamic_shapes=dyn_shapes,
        opset_version=18,
        dynamo=True,
        optimize=True,
        verbose=False,
    )
    assert onnx_prog is not None
    onnx_prog.save(str(out_path))
    export_sec = time.time() - t0
    safety = assert_onnx_op_safety(out_path)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(out_path), opts, providers=["CPUExecutionProvider"])

    f_test = make_synthetic_batch(spec, agg_mode, n_nodes=96, n_edges=384, trip_len=12, deg_max=6, seed=99, use_prior=use_prior)
    ort_feed = {n: f_test[n] for n in in_names}
    with torch.no_grad():
        pt_outs = [t.numpy() for t in export_module(*_model_args_from_feed(f_test, agg_mode, torch.device("cpu"), use_prior=use_prior))]
    o1 = sess.run(None, ort_feed)
    o2 = sess.run(None, ort_feed)

    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, o1))
    det_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(o1, o2))
    assert all(np.all(np.isfinite(x)) for x in o1), "Non-finite ONNX Runtime output"
    assert det_diff == 0.0, f"t=8 non-determinism detected: {det_diff}"

    return {
        "onnx_path": str(out_path.name),
        "onnx_size_mb": round(out_path.stat().st_size / (1024 * 1024), 3),
        "onnx_inputs": in_names,
        "export_sec": round(export_sec, 2),
        "ort_parity_max_diff": max_diff,
        "t8_det_diff": det_diff,
        "op_safety": safety,
    }


def _student_nu_to_even_int(raw_nu: float) -> int:
    """Round continuous student_nu to nearest even integer in [2, 30] (matches rtrm_eval_adapter.py)."""
    if not math.isfinite(raw_nu) or raw_nu < 2.0:
        return 0
    clamped = min(30.0, max(2.0, float(raw_nu)))
    even = int(round(clamped / 2.0) * 2)
    return max(2, min(30, even))


def _emit_rtrm_manifest(
    manifest_path: Path,
    *,
    run_tag: str,
    arm: str,
    prior_mode: str,
    spec: ModelSpec,
    agg_mode: AggMode,
    onnx_path: Path | None,
    ckpt_path: Path | None,
    scaler: dict[str, Any] | None,
    scaler_path_str: str | None,
    cancel_lgbm_path: str | None,
    cancel_lgbm_meta_path: str | None,
    nu_val: float,
    gate_g3: dict[str, Any],
    onnx_info: dict[str, Any],
) -> dict[str, Any]:
    """Emit a drop-in JSON manifest compatible with `pipeline/rtrm_eval_adapter.py`."""
    in_names = onnx_info.get("onnx_inputs") or input_names_for(agg_mode, use_prior=(prior_mode == "lgb_prior"))
    manifest_payload: dict[str, Any] = {
        "label": f"rtrm_{run_tag}",
        "arm": arm,
        "run_tag": run_tag,
        "spec": spec.name,
        "prior_mode": prior_mode,
        "prior_in_dim": int(spec.prior_in_dim) if prior_mode == "lgb_prior" else 0,
        "onnx_path": onnx_path.name if onnx_path is not None else None,
        "checkpoint_path": ckpt_path.name if ckpt_path is not None else None,
        "scaler_path": scaler_path_str,
        "cancel_lgbm_path": cancel_lgbm_path,
        "cancel_lgbm_meta_path": cancel_lgbm_meta_path,
        "agg_mode": agg_mode,
        "chunk_size": 4096,
        "copula_nu": _student_nu_to_even_int(float(nu_val)),
        "copula_nu_float": round(float(nu_val), 5),
        "floor_bias_indicator": 0.0,
        "feed_id": 0,
        "trip_len": 16,
        "deg_max": 8,
        "expected_num_cols": list(scaler["num_cols"]) if scaler is not None else None,
        "expected_mask_cols": list(scaler["nullable_cols"]) if scaler is not None else None,
        "cat_cols": list(scaler["cat_cols"]) if scaler is not None else None,
        "prior_extra_cols": list(scaler.get("prior_extra_cols", [])) if scaler is not None else [],
        "allow_feature_pad_slice": False,
        "x_mask_missing_is_one": False,
        "onnx_inputs": list(in_names),
        "onnx_outputs": list(OUTPUT_NAMES),
        "ort_parity_max_diff": onnx_info.get("ort_parity_max_diff"),
        "t8_det_diff": onnx_info.get("t8_det_diff"),
        "op_safety": onnx_info.get("op_safety"),
        "gate_g3_check": gate_g3,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n")
    return manifest_payload


def _save_model_checkpoint(
    ckpt_path: Path,
    model: RTRMModel,
    spec: ModelSpec,
    *,
    arm: str,
    run_tag: str,
    agg_mode: AggMode,
    prior_mode: str,
    best_val_crps: float | None,
    scaler: dict[str, Any] | None,
) -> float:
    nu_val = float((NU_MIN + (NU_MAX - NU_MIN) * torch.sigmoid(model.raw_nu)).detach().cpu().item())
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "spec": asdict(spec),
            "arm": arm,
            "run_tag": run_tag,
            "agg_mode": agg_mode,
            "prior_mode": prior_mode,
            "use_prior": bool(model.use_prior),
            "best_val_crps": best_val_crps,
            "nu": nu_val,
            "num_cols": list(scaler["num_cols"]) if scaler is not None else None,
            "nullable_cols": list(scaler["nullable_cols"]) if scaler is not None else None,
            "cat_cols": list(scaler["cat_cols"]) if scaler is not None else None,
            "prior_extra_cols": list(scaler.get("prior_extra_cols", [])) if scaler is not None else [],
        },
        ckpt_path,
    )
    return nu_val


# ---------------------------------------------------------------------------
# Smoke test & main entrypoint
# ---------------------------------------------------------------------------

def run_smoke_test(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    _set_seed(args.seed)
    device = torch.device("cpu")
    spec = SMOKE_SPEC
    agg_mode: AggMode = args.agg_mode

    print(f"[smoke] Phase 2A smoke test: arm={args.arm} agg_mode={agg_mode} device=cpu", flush=True)

    # 1. Verify all three agg modes construct & do not use forbidden ops
    agg_checks = {}
    for am in ("padded_reducemax", "scatter_max", "softcap_add"):
        m_chk = RTRMModel(spec, agg_mode=am).eval()  # type: ignore[arg-type]
        f_chk = make_synthetic_batch(spec, am, n_nodes=32, n_edges=96, trip_len=8, deg_max=6, n_pairs=16, seed=11)  # type: ignore[arg-type]
        with torch.no_grad():
            outs_chk = m_chk(*_model_args_from_feed(f_chk, am, device))  # type: ignore[arg-type]
        assert all(torch.isfinite(o).all() for o in outs_chk), f"Non-finite output in agg_mode={am}"
        agg_checks[am] = "ok"
    print(f"[smoke] agg_modes verified: {agg_checks}", flush=True)

    # 2. Primary model + Zero-init FiLM exact 0.0 identity assertion
    use_prior = args.prior_mode == "lgb_prior"
    model = RTRMModel(spec, agg_mode=agg_mode, use_prior=use_prior).to(device)
    film_params = sum(p.numel() for p in model.film.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    assert film_params < FILM_MAX_PARAMS, f"FiLM params {film_params} >= {FILM_MAX_PARAMS}"

    f_tr = make_synthetic_batch(spec, agg_mode, n_nodes=64, n_edges=256, trip_len=8, deg_max=6, n_pairs=32, seed=42, use_prior=use_prior)
    f_ev = make_synthetic_batch(spec, agg_mode, n_nodes=64, n_edges=256, trip_len=8, deg_max=6, n_pairs=32, seed=101, use_prior=use_prior)
    with torch.no_grad():
        args_tr = _model_args_from_feed(f_tr, agg_mode, device)
        pv_tr = torch.from_numpy(f_tr["prior_vec"]).to(device) if use_prior else None
        h_no_film = model.encode(*args_tr, use_film=False, prior_vec=pv_tr)
        h_with_film = model.encode(*args_tr, use_film=True, prior_vec=pv_tr)
        film_init_diff = float(torch.max(torch.abs(h_no_film - h_with_film)).item())
        assert film_init_diff == 0.0, f"FiLM init diff != 0.0: {film_init_diff}"

        outs = model.run_heads(h_with_film)
        w0, w_mix, mu, sigma, z_intr, z_feed, z_gate, z_can, p_cancel, factors, nu = outs
        assert float(sigma.min().item()) >= HURDLE_SIGMA_MIN, "sigma < sigma_min"
        assert float(torch.max(torch.abs(z_can - (z_intr + torch.sigmoid(z_gate) * z_feed))).item()) <= 1e-6
        f_norms = torch.linalg.norm(factors, dim=-1)
        assert float(f_norms.max().item()) <= MAX_FACTOR_NORM + 1e-5, f"Factor norm exceeded: {f_norms.max()}"
        assert NU_MIN <= float(nu.item()) <= NU_MAX, f"Student-t nu out of range: {nu.item()}"
    print(f"[smoke] FiLM params={film_params} (<10k) init_diff={film_init_diff} factor_norm_max={float(f_norms.max()):.4f} nu={float(nu.item()):.2f}", flush=True)

    # 3. Short forward/backward optimization steps
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    losses = []
    kd_w = 0.25 if args.arm == "v7_distilled_l4" else 0.0
    if kd_w > 0.0:
        f_tr["teacher_p_can"] = np.clip(f_tr["y_can"] * 0.8 + 0.05, 0.01, 0.99).astype(np.float32)
    for step in range(4):
        opt.zero_grad(set_to_none=True)
        loss, parts = compute_total_loss(model, f_tr, agg_mode, device, apply_augs=True, teacher_kd_w=kd_w)
        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {parts}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        losses.append(parts["total"])
    print(f"[smoke] train losses (4 steps): {[round(x, 4) for x in losses]}", flush=True)

    # 4. Online causal recalibration lag & shrinkage check
    recal = OnlineCausalRecalibrator(min_lag_hours=RECALIB_MIN_LAG_HOURS, tau_eff=RECALIB_TAU_EFF)
    now = 1_700_000_000.0
    settled = np.array([now - 3600.0, now - 5 * 3600.0, now - 6 * 3600.0])  # only last 2 eligible
    fids = np.array([0, 0, 0])
    logits = np.array([0.0, 0.0, 0.0])
    yt = np.array([1.0, 1.0, 0.0])
    recal_rep = recal.fit_feed_offsets(now, settled, fids, logits, yt)
    assert recal_rep[0]["n_eligible"] == 2.0, f"Lag filter failed: {recal_rep}"
    assert abs(recal_rep[0]["shrinkage"] - (2.0 / 2002.0)) < 1e-6
    print(f"[smoke] causal recalibrator OK: {recal_rep}", flush=True)

    # 5. Evaluate benchmarks_v7-compatible metrics
    metrics = evaluate_metrics(model, f_ev, agg_mode, device)
    gate_g3 = check_cancel_fallback_gate(metrics, ref_obs_up_auc=args.ref_obs_up_auc, live_brier=args.live_brier)

    # 6. Optional ONNX opset-18 dynamo export + parity + t=8 det check
    run_tag = args.run_tag or f"{args.arm}_{args.prior_mode}_{agg_mode}"
    out_dir = args.out_dir if args.out_dir is not None else args.out_json.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.write_manifest and not args.export_onnx:
        raise ValueError("--write-manifest requires --export-onnx so rtrm_manifest.json references a valid ONNX artifact")
    onnx_info: dict[str, Any] = {"ort_parity_max_diff": None, "t8_det_diff": None}
    ckpt_path: Path | None = None
    manifest_out_path: Path | None = None
    nu_val = float((NU_MIN + (NU_MAX - NU_MIN) * torch.sigmoid(model.raw_nu)).detach().cpu().item())
    if args.save_checkpoint:
        ckpt_path = out_dir / f"smoke_{run_tag}.pt"
        nu_val = _save_model_checkpoint(
            ckpt_path, model, spec,
            arm=args.arm, run_tag=run_tag, agg_mode=agg_mode, prior_mode=args.prior_mode,
            best_val_crps=None, scaler=None,
        )
        ckpt_path.unlink(missing_ok=True)
    if args.write_manifest and not args.export_onnx:
        raise ValueError("--write-manifest requires --export-onnx so rtrm_manifest.json references a valid ONNX artifact")
    if args.export_onnx:
        out_onnx = out_dir / f"smoke_{run_tag}.onnx"
        onnx_info = export_and_verify_onnx(model, spec, agg_mode, out_onnx)
        if args.write_manifest:
            manifest_out_path = args.manifest_out or (out_dir / f"smoke_{run_tag}_manifest.json")
            _emit_rtrm_manifest(
                manifest_out_path,
                run_tag=run_tag,
                arm=args.arm,
                prior_mode=args.prior_mode,
                spec=spec,
                agg_mode=agg_mode,
                onnx_path=out_onnx,
                ckpt_path=ckpt_path,
                scaler=None,
                scaler_path_str=args.manifest_scaler_path,
                cancel_lgbm_path=args.cancel_lgbm_fallback,
                cancel_lgbm_meta_path=args.cancel_lgbm_meta,
                nu_val=nu_val,
                gate_g3=gate_g3,
                onnx_info=onnx_info,
            )
            manifest_out_path.unlink(missing_ok=True)
        if out_onnx.exists():
            out_onnx.unlink()
        ext_data = Path(str(out_onnx) + ".data")
        if ext_data.exists():
            ext_data.unlink()
        print(f"[smoke] ONNX opset-18 verified (inputs={onnx_info['onnx_inputs']}): parity={onnx_info['ort_parity_max_diff']:.3e} t8_det={onnx_info['t8_det_diff']}", flush=True)

    payload: dict[str, Any] = {
        "arm": args.arm,
        "prior_mode": args.prior_mode,
        "spec": spec.name,
        "agg_mode": agg_mode,
        "smoke_test": True,
        "total_params": total_params,
        "film_params": film_params,
        "film_init_diff": film_init_diff,
        "hurdle_config": {
            "delta": HURDLE_DELTA,
            "t_max": HURDLE_T_MAX,
            "sigma_min": HURDLE_SIGMA_MIN,
            "half_w": HURDLE_HALF_W,
        },
        "cancel_config": {
            "dual_mode": True,
            "aux_intr_bce_weight": CANCEL_INTR_AUX_WEIGHT,
            "gate_g3_check": gate_g3,
        },
        "factor_config": {
            "dim": FACTOR_DIM,
            "max_norm": MAX_FACTOR_NORM,
            "nu_bounds": [NU_MIN, NU_MAX],
        },
        "recalib_check": recal_rep,
        "agg_checks": agg_checks,
        "loss_history": [round(x, 5) for x in losses],
        # Exact benchmarks_v7-compatible top-level metric keys
        **metrics,
        "ort_parity_max_diff": onnx_info["ort_parity_max_diff"],
        "t8_det_diff": onnx_info["t8_det_diff"],
        "onnx_inputs": onnx_info.get("onnx_inputs"),
        "peak_rss_gib": round(_peak_rss_gib(), 3),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[smoke] PASS in {payload['elapsed_sec']}s (peak_rss={payload['peak_rss_gib']} GiB) -> {args.out_json}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Real `gnn_cache_v2` chunk loader, batcher & training loop
# ---------------------------------------------------------------------------

EDGE_TYPES_V2: tuple[str, ...] = ("trip_next", "umlauf", "overtaking_conflict", "hub_window")
EDGE_ATTR_MAX_DIM: int = 6  # max(trip_next=4, umlauf=5, overtaking_conflict=6, hub_window=4)


def _resolve_data_dirs(
    cache_dir: Path,
    manifest: dict[str, Any] | None = None,
    features_dir: Path | None = None,
    snapshots_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Resolve features and snapshots directories cleanly across v2/v5/v6/v7 layouts."""
    proc_root = cache_dir.parent
    if features_dir is not None:
        feat_dir = Path(features_dir)
    elif manifest and manifest.get("feature_store") and (proc_root / str(manifest["feature_store"])).exists():
        feat_dir = proc_root / str(manifest["feature_store"])
    else:
        feat_dir = proc_root / "features_v2"

    if snapshots_dir is not None:
        snap_dir = Path(snapshots_dir)
    elif manifest and manifest.get("snapshot_store") and (proc_root / str(manifest["snapshot_store"])).exists():
        snap_dir = proc_root / str(manifest["snapshot_store"])
    else:
        snap_dir = proc_root / "snapshots_v2"
    return feat_dir, snap_dir


def _pick_first_existing(base_dir: Path, candidates: tuple[str, ...]) -> Path:
    for name in candidates:
        cand = base_dir / name
        if cand.exists():
            return cand
    return base_dir / candidates[0]


def _parquet_pair_for_split(
    cache_dir: Path,
    split: str,
    *,
    feat_dir: Path | None = None,
    snap_dir: Path | None = None,
    manifest: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    resolved_feat, resolved_snap = _resolve_data_dirs(cache_dir, manifest, feat_dir, snap_dir)
    if not resolved_snap.exists():
        raise FileNotFoundError(f"Expected snapshots directory at {resolved_snap}")
    if split == "train":
        f_p = _pick_first_existing(
            resolved_feat,
            (
                "features_train_v5.parquet",
                "features_train_v4.parquet",
                "features_train_v3.parquet",
                "features_train_v2.parquet",
                "features_train.parquet",
            ),
        )
        s_p = _pick_first_existing(
            resolved_snap,
            (
                "snapshots_train_v5.parquet",
                "snapshots_train_v2.parquet",
                "snapshots_train.parquet",
            ),
        )
    else:
        f_p = resolved_feat / f"features_{split}.parquet"
        s_p = resolved_snap / f"snapshots_{split}.parquet"
    return f_p, s_p


def _build_trip_groups_from_edges(
    n_nodes: int,
    trip_next_src: np.ndarray,
    trip_next_dst: np.ndarray,
    trip_len: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Build non-singleton trip chains from `trip_next` edges with dynamic padding width.

    Singletons (len == 1) only self-attend and are skipped from axial attention
    for major FLOP/VRAM savings. Empty batches emit a (1, 1) zero-valid dummy group.
    """
    if n_nodes == 0 or len(trip_next_src) == 0:
        return np.zeros((1, 1), dtype=np.int64), np.zeros((1, 1), dtype=np.float32)

    nxt = np.full(n_nodes, -1, dtype=np.int32)
    has_prev = np.zeros(n_nodes, dtype=bool)
    for u, v in zip(trip_next_src, trip_next_dst):
        ui, vi = int(u), int(v)
        if ui != vi and 0 <= ui < n_nodes and 0 <= vi < n_nodes and nxt[ui] == -1:
            nxt[ui] = vi
            has_prev[vi] = True

    visited = np.zeros(n_nodes, dtype=bool)
    chains: list[list[int]] = []

    def _emit_chain(start: int) -> None:
        cur = start
        buf: list[int] = []
        while cur != -1 and not visited[cur]:
            visited[cur] = True
            buf.append(cur)
            if len(buf) == trip_len:
                chains.append(buf)
                buf = []
            cur = int(nxt[cur])
        # Skip singletons (len <= 1): self-attention on a single token is a no-op
        if len(buf) >= 2:
            chains.append(buf)

    for i in range(n_nodes):
        if not has_prev[i] and not visited[i]:
            _emit_chain(i)
    for i in range(n_nodes):
        if not visited[i]:
            _emit_chain(i)

    if not chains:
        return np.zeros((1, 1), dtype=np.int64), np.zeros((1, 1), dtype=np.float32)

    s_eff = min(trip_len, max(len(c) for c in chains))
    rows_idx = np.empty((len(chains), s_eff), dtype=np.int64)
    rows_val = np.zeros((len(chains), s_eff), dtype=np.float32)
    for r, buf in enumerate(chains):
        ln = len(buf)
        rows_idx[r, :ln] = buf
        rows_val[r, :ln] = 1.0
        if ln < s_eff:
            rows_idx[r, ln:] = buf[-1]
    return rows_idx, rows_val


def _compute_teacher_delay_exp_chunked(dl_raw: np.ndarray, row_subset: np.ndarray | None = None, chunk_size: int = 200_000) -> np.ndarray:
    """Compute E_teacher[Y] using exact BIN_CENTERS_V2 in bounded memory chunks (no fp32 spike)."""
    n = len(row_subset) if row_subset is not None else dl_raw.shape[0]
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        sl = np.asarray(dl_raw[row_subset[s:e]] if row_subset is not None else dl_raw[s:e], dtype=np.float32)
        sl -= np.max(sl, axis=1, keepdims=True)
        ex = np.exp(np.clip(sl, -30.0, 0.0))
        pmf = ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-8)
        out[s:e] = pmf @ BIN_CENTERS_V2
    return out


def _load_split_arrays(
    cache_dir: Path,
    split: str,
    scaler: dict[str, Any],
    *,
    feat_dir: Path | None = None,
    snap_dir: Path | None = None,
    manifest: dict[str, Any] | None = None,
    row_subset: np.ndarray | None = None,
    with_labels: bool = True,
    require_priors: bool = False,
    load_prior_vec: bool = False,
) -> dict[str, np.ndarray]:
    """Load & standardize features/labels/priors for a split (optionally taking only `row_subset`)."""
    import pyarrow.parquet as pq

    f_path, s_path = _parquet_pair_for_split(
        cache_dir, split, feat_dir=feat_dir, snap_dir=snap_dir, manifest=manifest,
    )
    if with_labels and not s_path.exists():
        raise FileNotFoundError(f"Required snapshot label parquet missing for split={split}: {s_path}")
    num_cols: list[str] = list(scaler["num_cols"])
    nullable_cols: list[str] = list(scaler["nullable_cols"])
    cat_cols: list[str] = list(scaler["cat_cols"])
    impute = scaler["impute_vals"].numpy().astype(np.float32)
    mean = scaler["mean"].numpy().astype(np.float32)
    std = np.maximum(scaler["std"].numpy().astype(np.float32), 1e-6)

    extra_feat_cols = [c for c in ("has_obs_upstream", "is_canceled_ris") if c not in num_cols]
    read_f_cols = num_cols + cat_cols + extra_feat_cols
    tbl_f = pq.read_table(f_path, columns=read_f_cols)
    if row_subset is not None:
        tbl_f = tbl_f.take(row_subset)

    n = tbl_f.num_rows
    x_num = np.empty((n, len(num_cols)), dtype=np.float32)
    null_set = set(nullable_cols)
    null_col_pos = {c: i for i, c in enumerate(nullable_cols)}
    x_mask = np.ones((n, len(nullable_cols)), dtype=np.float32)
    for j, c in enumerate(num_cols):
        arr = tbl_f[c].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        bad = ~np.isfinite(arr)
        if c in null_set:
            x_mask[:, null_col_pos[c]] = (~bad).astype(np.float32)
        if np.any(bad):
            arr = arr.copy()
            arr[bad] = impute[j]
        x_num[:, j] = (arr - mean[j]) / std[j]
    np.clip(x_num, -10.0, 10.0, out=x_num)

    cat_arrays = []
    for c in cat_cols:
        arr = tbl_f[c].to_numpy(zero_copy_only=False)
        arr = np.nan_to_num(arr, nan=0.0).astype(np.int64)
        cat_arrays.append(np.maximum(arr, 0))
    x_cat = np.stack(cat_arrays, axis=1)

    obs_up = tbl_f["has_obs_upstream"].to_numpy(zero_copy_only=False).astype(np.float32) if "has_obs_upstream" in tbl_f.column_names else np.zeros(n, dtype=np.float32)
    is_can_ris = tbl_f["is_canceled_ris"].to_numpy(zero_copy_only=False).astype(np.float32) if "is_canceled_ris" in tbl_f.column_names else np.zeros(n, dtype=np.float32)
    del tbl_f

    out: dict[str, np.ndarray] = {
        "x_num": x_num,
        "x_mask": x_mask,
        "x_cat": x_cat,
        "y_obs_up": (obs_up > 0.5).astype(np.float32),
        "y_pb0": (is_can_ris < 0.5).astype(np.float32),
    }

    if with_labels:
        tbl_s = pq.read_table(s_path, columns=["y_delay_min", "y_canceled", "train_cat"])
        if row_subset is not None:
            tbl_s = tbl_s.take(row_subset)
        yd = tbl_s["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32)
        yd = np.nan_to_num(yd, nan=0.0)
        yc = tbl_s["y_canceled"].to_numpy(zero_copy_only=False).astype(np.float32)
        yc = (np.nan_to_num(yc, nan=0.0) > 0.5).astype(np.float32)
        tcat = tbl_s["train_cat"].to_pylist()
        is_fv = np.array([1.0 if c in ("ICE", "IC") else 0.0 for c in tcat], dtype=np.float32)
        del tbl_s
        out["y_delay"] = np.clip(yd, HURDLE_DELTA, HURDLE_T_MAX)
        out["y_can"] = yc
        out["is_fv"] = is_fv

    # Teacher prior logits (required when `require_priors=True`, e.g. v7_distilled_l4 / lgb_prior)
    prefix = "train_oof" if split == "train" else split
    c_path = cache_dir / "priors" / f"{prefix}_prior_cancel_logit.npy"
    d_path = cache_dir / "priors" / f"{prefix}_prior_delay_logits.npy"
    e_path = cache_dir / "priors" / f"{prefix}_prior_extra.npy"
    if require_priors:
        for pp in (c_path, d_path, e_path):
            if not pp.exists():
                raise FileNotFoundError(f"Required prior array missing for split={split}: {pp}")

    if c_path.exists():
        pc_log = np.load(c_path, mmap_mode="r")
        out["teacher_cancel_logit"] = np.asarray(pc_log[row_subset] if row_subset is not None else pc_log, dtype=np.float32)

    if d_path.exists():
        dl_raw = np.load(d_path, mmap_mode="r")
        out["teacher_delay_exp"] = _compute_teacher_delay_exp_chunked(dl_raw, row_subset=row_subset)
        if load_prior_vec and e_path.exists() and "teacher_cancel_logit" in out:
            pe_raw = np.load(e_path, mmap_mode="r")
            pe_arr = np.asarray(pe_raw[row_subset] if row_subset is not None else pe_raw, dtype=np.float32)
            dl_arr = np.asarray(dl_raw[row_subset] if row_subset is not None else dl_raw, dtype=np.float32)
            tc = out["teacher_cancel_logit"].reshape(-1, 1)
            out["prior_vec"] = np.concatenate([dl_arr, tc, pe_arr], axis=1).astype(np.float32)

    return out


def _coo_to_padded_nbrs(
    n_nodes: int,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_type: np.ndarray,
    edge_attr: np.ndarray,
    deg_max: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert COO edges to bounded-degree padded [N, D] neighbor tensors (zero scatter ops)."""
    nbr_src = np.arange(n_nodes, dtype=np.int64)[:, None].repeat(deg_max, axis=1)
    nbr_type = np.zeros((n_nodes, deg_max), dtype=np.int64)
    nbr_attr = np.zeros((n_nodes, deg_max, edge_attr.shape[1]), dtype=np.float32)
    nbr_mask = np.zeros((n_nodes, deg_max), dtype=np.float32)
    if len(edge_dst) == 0:
        nbr_mask[:, 0] = 1.0
        return nbr_src, nbr_type, nbr_attr, nbr_mask

    counts = np.zeros(n_nodes, dtype=np.int32)
    for k in range(len(edge_dst)):
        d = int(edge_dst[k])
        c = int(counts[d])
        if c < deg_max:
            nbr_src[d, c] = int(edge_src[k])
            nbr_type[d, c] = int(edge_type[k])
            nbr_attr[d, c] = edge_attr[k]
            nbr_mask[d, c] = 1.0
            counts[d] = c + 1
    empty = counts == 0
    if np.any(empty):
        nbr_mask[empty, 0] = 1.0
    return nbr_src, nbr_type, nbr_attr, nbr_mask


def _slice_chunk_batch(
    chunk: dict[str, Any],
    store: dict[str, np.ndarray],
    row_remap: dict[int, int] | None,
    snap_start: int,
    snap_end: int,
    agg_mode: AggMode,
    trip_len: int = 16,
    deg_max: int = 8,
    *,
    pair_margin_is_scheduled: bool = False,
    edge_types: tuple[str, ...] | list[str] = EDGE_TYPES_V2,
    edge_attr_dim: int = EDGE_ATTR_MAX_DIM,
) -> dict[str, np.ndarray]:
    """Slice snapshots `[snap_start, snap_end)` from a cache chunk with snapshot-local index offsets."""
    node_ptr = chunk["node_ptr"].numpy()
    n0, n1 = int(node_ptr[snap_start]), int(node_ptr[snap_end])
    n_nodes = n1 - n0
    ridx = chunk["row_idx"][n0:n1].numpy().astype(np.int64)
    if row_remap is not None:
        ridx = np.fromiter((row_remap[int(r)] for r in ridx), dtype=np.int64, count=n_nodes)

    srcs, dsts, types, attrs = [], [], [], []
    tn_srcs, tn_dsts = [], []
    for et_i, et in enumerate(edge_types):
        ep = chunk["edge_ptr"][et].numpy()
        ei_all = chunk["edge_index"][et]
        ea_all = chunk["edge_attr"][et]
        for s in range(snap_start, snap_end):
            e0, e1 = int(ep[s]), int(ep[s + 1])
            if e1 <= e0:
                continue
            s_off = int(node_ptr[s]) - n0
            s_end = int(node_ptr[s + 1]) - n0
            ei = ei_all[:, e0:e1].numpy().astype(np.int64) + s_off
            valid = (ei[0] >= s_off) & (ei[0] < s_end) & (ei[1] >= s_off) & (ei[1] < s_end)
            if not np.any(valid):
                continue
            ei = ei[:, valid]
            ea = ea_all[e0:e1].numpy().astype(np.float32)[valid]
            ea = np.nan_to_num(ea, nan=0.0, posinf=0.0, neginf=0.0)
            if ea.shape[1] < edge_attr_dim:
                pad = np.zeros((ea.shape[0], edge_attr_dim - ea.shape[1]), dtype=np.float32)
                ea = np.concatenate([ea, pad], axis=1)
            srcs.append(ei[0])
            dsts.append(ei[1])
            types.append(np.full(ei.shape[1], et_i, dtype=np.int64))
            attrs.append(ea[:, :edge_attr_dim])
            if et == "trip_next":
                tn_srcs.append(ei[0])
                tn_dsts.append(ei[1])

    if srcs:
        e_src = np.concatenate(srcs)
        e_dst = np.concatenate(dsts)
        e_type = np.concatenate(types)
        e_attr = np.concatenate(attrs, axis=0)
    else:
        e_src = np.zeros(0, dtype=np.int64)
        e_dst = np.zeros(0, dtype=np.int64)
        e_type = np.zeros(0, dtype=np.int64)
        e_attr = np.zeros((0, edge_attr_dim), dtype=np.float32)

    if tn_srcs:
        trip_node_idx, trip_valid = _build_trip_groups_from_edges(
            n_nodes, np.concatenate(tn_srcs), np.concatenate(tn_dsts), trip_len=trip_len
        )
    else:
        trip_node_idx, trip_valid = _build_trip_groups_from_edges(
            n_nodes, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), trip_len=trip_len
        )

    feed: dict[str, np.ndarray] = {
        "x_num": store["x_num"][ridx],
        "x_mask": store["x_mask"][ridx],
        "x_cat": store["x_cat"][ridx],
        "trip_node_idx": trip_node_idx,
        "trip_valid": trip_valid,
        "feed_id": np.zeros(n_nodes, dtype=np.int64),
        "floor_bias_indicator": (store["y_obs_up"][ridx] < 0.5).astype(np.float32),
        "y_obs_up": store["y_obs_up"][ridx],
        "y_pb0": store["y_pb0"][ridx],
    }
    if "y_delay" in store:
        feed["y_delay"] = store["y_delay"][ridx]
        feed["y_can"] = store["y_can"][ridx]
        feed["is_fv"] = store["is_fv"][ridx]
    if "teacher_cancel_logit" in store:
        tl = store["teacher_cancel_logit"][ridx]
        feed["teacher_p_can"] = (1.0 / (1.0 + np.exp(-np.clip(tl, -20.0, 20.0)))).astype(np.float32)
    if "teacher_delay_exp" in store:
        feed["teacher_delay_exp"] = store["teacher_delay_exp"][ridx]
    if "prior_vec" in store:
        feed["prior_vec"] = store["prior_vec"][ridx]

    # Pairs (transfer_hub pair_type == 0 only, with snapshot-local offsets)
    pa_l, pd_l, pm_l, pact_l = [], [], [], []
    if "pair_ptr" in chunk and chunk["pair_ptr"] is not None:
        pp = chunk["pair_ptr"].numpy()
        p_idx_all = chunk["pair_index"]
        p_mar_all = chunk["pair_margin"]
        p_act_all = chunk["pair_actual_margin"] if "pair_actual_margin" in chunk else None
        p_type_all = chunk["pair_type"] if "pair_type" in chunk else None
        for s in range(snap_start, snap_end):
            p0, p1 = int(pp[s]), int(pp[s + 1])
            if p1 <= p0:
                continue
            s_off = int(node_ptr[s]) - n0
            s_end = int(node_ptr[s + 1]) - n0
            pi = p_idx_all[:, p0:p1].numpy().astype(np.int64) + s_off
            pm = np.nan_to_num(p_mar_all[p0:p1].numpy().astype(np.float32), nan=PAIR_MARGIN_NAN_FILL)
            pvalid = (pi[0] >= s_off) & (pi[0] < s_end) & (pi[1] >= s_off) & (pi[1] < s_end)
            if p_type_all is not None:
                pvalid &= (p_type_all[p0:p1].numpy() == 0)  # transfer_hub only
            if np.any(pvalid):
                pa_l.append(pi[0, pvalid])
                pd_l.append(pi[1, pvalid])
                pm_l.append(pm[pvalid])
                if p_act_all is not None:
                    pact_l.append(
                        np.nan_to_num(p_act_all[p0:p1].numpy().astype(np.float32), nan=PAIR_ACTUAL_MARGIN_NAN_FILL)[pvalid]
                    )

    if pa_l:
        feed["arr_idx"] = np.concatenate(pa_l)
        feed["dep_idx"] = np.concatenate(pd_l)
        feed["margin_min"] = np.concatenate(pm_l)
        pair_act_arr = np.concatenate(pact_l) if pact_l else None
        if pair_act_arr is not None:
            feed["actual_margin_min"] = pair_act_arr  # label/audit only — never fed to model inputs
        feed["y_catch"] = _resolve_pair_y_catch(
            feed["margin_min"],
            feed.get("y_can"),
            feed.get("y_delay"),
            feed["arr_idx"],
            feed["dep_idx"],
            pair_actual_margin=pair_act_arr,
            pair_margin_is_scheduled=pair_margin_is_scheduled,
        )
    else:
        feed["arr_idx"] = np.zeros(0, dtype=np.int64)
        feed["dep_idx"] = np.zeros(0, dtype=np.int64)
        feed["margin_min"] = np.zeros(0, dtype=np.float32)
        feed["y_catch"] = np.zeros(0, dtype=np.float32)

    if agg_mode == "padded_reducemax":
        ns, nt, na, nm = _coo_to_padded_nbrs(n_nodes, e_src, e_dst, e_type, e_attr, deg_max=deg_max)
        feed["nbr_src"], feed["nbr_type"], feed["nbr_attr"], feed["nbr_mask"] = ns, nt, na, nm
    else:
        feed["edge_src"], feed["edge_dst"], feed["edge_type"], feed["edge_attr"] = e_src, e_dst, e_type, e_attr
    return feed


def _load_transfers_test_side_arrays(
    cache_dir: Path,
    scaler: dict[str, Any],
    *,
    feat_dir: Path | None = None,
    manifest: dict[str, Any] | None = None,
    load_prior_vec: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load leg-A (`_A`) and leg-B (`_B`) standardized arrays from `features_transfers_test.parquet`."""
    import pyarrow.parquet as pq

    resolved_feat, _ = _resolve_data_dirs(cache_dir, manifest, feat_dir, None)
    feat_path = resolved_feat / "features_transfers_test.parquet"
    num_cols: list[str] = list(scaler["num_cols"])
    nullable_cols: list[str] = list(scaler["nullable_cols"])
    cat_cols: list[str] = list(scaler["cat_cols"])
    impute = scaler["impute_vals"].numpy().astype(np.float32)
    mean = scaler["mean"].numpy().astype(np.float32)
    std = np.maximum(scaler["std"].numpy().astype(np.float32), 1e-6)
    null_set = set(nullable_cols)
    null_pos = {c: i for i, c in enumerate(nullable_cols)}

    # Check schema to avoid KeyError if a column lacks _A/_B suffix
    schema_names = set(pq.read_schema(feat_path).names)
    read_cols = []
    for suf in ("_A", "_B"):
        for c in num_cols + cat_cols + ["has_obs_upstream", "is_canceled_ris"]:
            cn = f"{c}{suf}"
            if cn in schema_names and cn not in read_cols:
                read_cols.append(cn)
    tbl = pq.read_table(feat_path, columns=read_cols)
    n = tbl.num_rows
    col_names = set(tbl.column_names)

    sides: list[dict[str, np.ndarray]] = []
    for suf in ("_A", "_B"):
        x_num = np.zeros((n, len(num_cols)), dtype=np.float32)
        x_mask = np.ones((n, len(nullable_cols)), dtype=np.float32)
        for j, c in enumerate(num_cols):
            cn = f"{c}{suf}"
            if cn not in col_names:
                x_num[:, j] = (impute[j] - mean[j]) / std[j]
                if c in null_set:
                    x_mask[:, null_pos[c]] = 0.0
                continue
            arr = tbl[cn].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            bad = ~np.isfinite(arr)
            if c in null_set:
                x_mask[:, null_pos[c]] = (~bad).astype(np.float32)
            if np.any(bad):
                arr = arr.copy()
                arr[bad] = impute[j]
            x_num[:, j] = (arr - mean[j]) / std[j]
        np.clip(x_num, -10.0, 10.0, out=x_num)

        cat_arrs = []
        for c in cat_cols:
            cn = f"{c}{suf}"
            if cn in col_names:
                a = np.nan_to_num(tbl[cn].to_numpy(zero_copy_only=False), nan=0.0).astype(np.int64)
                cat_arrs.append(np.maximum(a, 0))
            else:
                cat_arrs.append(np.zeros(n, dtype=np.int64))
        obs_up = (
            tbl[f"has_obs_upstream{suf}"].to_numpy(zero_copy_only=False).astype(np.float32)
            if f"has_obs_upstream{suf}" in col_names
            else np.zeros(n, dtype=np.float32)
        )
        side_dict: dict[str, np.ndarray] = {
            "x_num": x_num,
            "x_mask": x_mask,
            "x_cat": np.stack(cat_arrs, axis=1),
            "floor_bias_indicator": (obs_up < 0.5).astype(np.float32),
        }
        if load_prior_vec:
            side_tag = suf.lstrip("_")  # "A" or "B"
            p_dir = cache_dir / "priors"
            dl_p = p_dir / f"transfers_test_{side_tag}_prior_delay_logits.npy"
            cl_p = p_dir / f"transfers_test_{side_tag}_prior_cancel_logit.npy"
            ex_p = p_dir / f"transfers_test_{side_tag}_prior_extra.npy"
            if not (dl_p.exists() and cl_p.exists() and ex_p.exists()):
                raise FileNotFoundError(f"Missing transfers_test_{side_tag} prior arrays under {p_dir}")
            dl_arr = np.asarray(np.load(dl_p, mmap_mode="r"), dtype=np.float32)
            cl_arr = np.asarray(np.load(cl_p, mmap_mode="r"), dtype=np.float32).reshape(-1, 1)
            ex_arr = np.asarray(np.load(ex_p, mmap_mode="r"), dtype=np.float32)
            side_dict["prior_vec"] = np.concatenate([dl_arr, cl_arr, ex_arr], axis=1).astype(np.float32)
        sides.append(side_dict)
    del tbl
    return sides[0], sides[1]


def _eval_transfers_test_chunks(
    model: RTRMModel,
    cache_dir: Path,
    manifest: dict[str, Any],
    scaler: dict[str, Any],
    agg_mode: AggMode,
    device: torch.device,
    *,
    feat_dir: Path | None = None,
    snap_dir: Path | None = None,
    snaps_per_batch: int = 256,
    max_chunks: int | None = None,
    mc_draws: int = 4000,
    seed: int = 42,
) -> tuple[float, float]:
    """Evaluate real `transfers_test/chunk_*.pt` pairs via Student-t copula MC -> `(transfer_brier, transfer_auc)`."""
    if "transfers_test" not in manifest["splits"]:
        return float("nan"), float("nan")
    resolved_feat, resolved_snap = _resolve_data_dirs(cache_dir, manifest, feat_dir, snap_dir)
    feat_path = resolved_feat / "features_transfers_test.parquet"
    if not feat_path.exists():
        return float("nan"), float("nan")

    side_a, side_b = _load_transfers_test_side_arrays(
        cache_dir, scaler, feat_dir=resolved_feat, manifest=manifest, load_prior_vec=model.use_prior,
    )
    manifest_is_sched = manifest.get("pair_margin_semantics") == "scheduled_only"
    tr_snap_path = resolved_snap / "transfers_test.parquet"
    if not tr_snap_path.exists():
        tr_snap_path = cache_dir.parent / "snapshots" / "transfers_test.parquet"
    sched_margin_all: np.ndarray | None = None
    if not manifest_is_sched:
        if tr_snap_path.exists():
            import pyarrow.parquet as pq

            _tr_tbl = pq.read_table(tr_snap_path, columns=["sched_buffer_min", "min_transfer_min"])
            _sb = _tr_tbl["sched_buffer_min"].to_numpy(zero_copy_only=False).astype(np.float32)
            _mt = _tr_tbl["min_transfer_min"].to_numpy(zero_copy_only=False).astype(np.float32)
            sched_margin_all = np.nan_to_num(_sb - _mt, nan=PAIR_MARGIN_NAN_FILL).astype(np.float32)
            del _tr_tbl, _sb, _mt
        else:
            raise FileNotFoundError(f"Missing transfers_test.parquet for leak-free scheduled margin: {tr_snap_path}")
    entries = manifest["splits"]["transfers_test"]["chunks"]
    if max_chunks is not None:
        entries = entries[:max_chunks]

    model.eval()
    ty_l: list[np.ndarray] = []
    tp_l: list[np.ndarray] = []
    with torch.no_grad():
        for entry in entries:
            ch = torch.load(cache_dir / entry["file"], map_location="cpu", weights_only=True)
            n_snaps = int(ch["n_snaps"])
            node_ptr = ch["node_ptr"].numpy()
            pair_ptr = ch["pair_ptr"].numpy()
            for s0 in range(0, n_snaps, snaps_per_batch):
                s1 = min(n_snaps, s0 + snaps_per_batch)
                p0, p1 = int(pair_ptr[s0]), int(pair_ptr[s1])
                if p1 <= p0:
                    continue
                n0, n1 = int(node_ptr[s0]), int(node_ptr[s1])
                n_nodes = n1 - n0
                ridx = ch["row_idx"][n0:n1].numpy().astype(np.int64)
                fside = ch["feat_side"][n0:n1].numpy()
                m_a = fside == 0
                m_b = ~m_a

                x_num = np.empty((n_nodes, side_a["x_num"].shape[1]), dtype=np.float32)
                x_mask = np.empty((n_nodes, side_a["x_mask"].shape[1]), dtype=np.float32)
                x_cat = np.empty((n_nodes, side_a["x_cat"].shape[1]), dtype=np.int64)
                fb = np.empty(n_nodes, dtype=np.float32)
                pvec = np.empty((n_nodes, model.spec.prior_in_dim), dtype=np.float32) if model.use_prior else None
                if np.any(m_a):
                    x_num[m_a] = side_a["x_num"][ridx[m_a]]
                    x_mask[m_a] = side_a["x_mask"][ridx[m_a]]
                    x_cat[m_a] = side_a["x_cat"][ridx[m_a]]
                    fb[m_a] = side_a["floor_bias_indicator"][ridx[m_a]]
                    if pvec is not None:
                        pvec[m_a] = side_a["prior_vec"][ridx[m_a]]
                if np.any(m_b):
                    x_num[m_b] = side_b["x_num"][ridx[m_b]]
                    x_mask[m_b] = side_b["x_mask"][ridx[m_b]]
                    x_cat[m_b] = side_b["x_cat"][ridx[m_b]]
                    fb[m_b] = side_b["floor_bias_indicator"][ridx[m_b]]
                    if pvec is not None:
                        pvec[m_b] = side_b["prior_vec"][ridx[m_b]]

                srcs, dsts, types, attrs = [], [], [], []
                tn_srcs, tn_dsts = [], []
                ev_edge_types = tuple(manifest.get("edge_types") or EDGE_TYPES_V2)
                ev_attr_dims = manifest.get("edge_attr_dims") or {}
                ev_edge_attr_dim = max((int(v) for v in ev_attr_dims.values()), default=EDGE_ATTR_MAX_DIM)
                for et_i, et in enumerate(ev_edge_types):
                    ep = ch["edge_ptr"][et].numpy()
                    ei_all = ch["edge_index"][et]
                    ea_all = ch["edge_attr"][et]
                    for s in range(s0, s1):
                        e0, e1 = int(ep[s]), int(ep[s + 1])
                        if e1 <= e0:
                            continue
                        s_off = int(node_ptr[s]) - n0
                        s_end = int(node_ptr[s + 1]) - n0
                        ei = ei_all[:, e0:e1].numpy().astype(np.int64) + s_off
                        valid = (ei[0] >= s_off) & (ei[0] < s_end) & (ei[1] >= s_off) & (ei[1] < s_end)
                        if not np.any(valid):
                            continue
                        ei = ei[:, valid]
                        ea = np.nan_to_num(ea_all[e0:e1].numpy().astype(np.float32)[valid], nan=0.0, posinf=0.0, neginf=0.0)
                        if ea.shape[1] < ev_edge_attr_dim:
                            ea = np.concatenate([ea, np.zeros((ea.shape[0], ev_edge_attr_dim - ea.shape[1]), dtype=np.float32)], axis=1)
                        srcs.append(ei[0])
                        dsts.append(ei[1])
                        types.append(np.full(ei.shape[1], et_i, dtype=np.int64))
                        attrs.append(ea[:, :ev_edge_attr_dim])
                        if et == "trip_next":
                            tn_srcs.append(ei[0])
                            tn_dsts.append(ei[1])
                if srcs:
                    e_src, e_dst, e_type, e_attr = np.concatenate(srcs), np.concatenate(dsts), np.concatenate(types), np.concatenate(attrs, axis=0)
                else:
                    e_src = np.zeros(0, dtype=np.int64)
                    e_dst = np.zeros(0, dtype=np.int64)
                    e_type = np.zeros(0, dtype=np.int64)
                    e_attr = np.zeros((0, ev_edge_attr_dim), dtype=np.float32)

                if tn_srcs:
                    trip_node_idx, trip_valid = _build_trip_groups_from_edges(n_nodes, np.concatenate(tn_srcs), np.concatenate(tn_dsts), trip_len=16)
                else:
                    trip_node_idx, trip_valid = _build_trip_groups_from_edges(n_nodes, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), trip_len=16)

                feed: dict[str, np.ndarray] = {
                    "x_num": x_num,
                    "x_mask": x_mask,
                    "x_cat": x_cat,
                    "trip_node_idx": trip_node_idx,
                    "trip_valid": trip_valid,
                    "feed_id": np.zeros(n_nodes, dtype=np.int64),
                    "floor_bias_indicator": fb,
                }
                if agg_mode == "padded_reducemax":
                    feed["nbr_src"], feed["nbr_type"], feed["nbr_attr"], feed["nbr_mask"] = _coo_to_padded_nbrs(n_nodes, e_src, e_dst, e_type, e_attr)
                else:
                    feed["edge_src"], feed["edge_dst"], feed["edge_type"], feed["edge_attr"] = e_src, e_dst, e_type, e_attr

                args = _model_args_from_feed(feed, agg_mode, device)
                prior_vec_t = torch.from_numpy(pvec).to(device) if pvec is not None else None
                h_out = model.encode(*args, use_film=True, prior_vec=prior_vec_t)
                w0, w_mix, mu, sigma, _zi, _zf, _zg, _zc, p_cancel, factors, nu = model.run_heads(h_out)

                pa_l, pd_l, pm_l, py_l = [], [], [], []
                p_idx_all = ch["pair_index"]
                p_ridx_all = ch["pair_row_idx"].numpy().astype(np.int64)
                chunk_has_sched = manifest_is_sched or ("pair_actual_margin" in ch)
                if chunk_has_sched and "pair_margin" in ch:
                    p_mar_all = ch["pair_margin"].numpy().astype(np.float32)
                elif sched_margin_all is not None:
                    p_mar_all = sched_margin_all[p_ridx_all]
                else:
                    raise ValueError(
                        "transfers_test chunk lacks 'pair_actual_margin' and transfers_test.parquet is missing; "
                        "cannot guarantee leak-free scheduled margin."
                    )
                p_caught_all = ch["pair_caught"]
                for s in range(s0, s1):
                    sp0, sp1 = int(pair_ptr[s]), int(pair_ptr[s + 1])
                    if sp1 <= sp0:
                        continue
                    s_off = int(node_ptr[s]) - n0
                    s_end = int(node_ptr[s + 1]) - n0
                    pi = p_idx_all[:, sp0:sp1].numpy().astype(np.int64) + s_off
                    pm = np.nan_to_num(p_mar_all[sp0:sp1].astype(np.float32), nan=PAIR_MARGIN_NAN_FILL)
                    yc = p_caught_all[sp0:sp1].numpy().astype(np.float64)
                    pv = (pi[0] >= s_off) & (pi[0] < s_end) & (pi[1] >= s_off) & (pi[1] < s_end)
                    if np.any(pv):
                        pa_l.append(pi[0, pv])
                        pd_l.append(pi[1, pv])
                        pm_l.append(pm[pv])
                        py_l.append(yc[pv])
                if pa_l:
                    arr_np = np.concatenate(pa_l)
                    dep_np = np.concatenate(pd_l)
                    mar_np = np.concatenate(pm_l)
                    pc = _compute_copula_transfer_probs_from_heads(
                        w0, w_mix, mu, sigma, p_cancel, factors, nu,
                        arr_np, dep_np, mar_np,
                        mc_draws=mc_draws, seed=seed, device=device,
                    )
                    ty_l.append(np.concatenate(py_l))
                    tp_l.append(pc)
            del ch

    del side_a, side_b
    if not ty_l:
        return float("nan"), float("nan")
    ty = np.concatenate(ty_l)
    tp = np.concatenate(tp_l)
    return round(float(np.mean((tp - ty) ** 2)), 6), round(_safe_auc(ty, tp), 6)


def _eval_split_chunks(
    model: RTRMModel,
    cache_dir: Path,
    chunk_entries: list[dict[str, Any]],
    store: dict[str, np.ndarray],
    agg_mode: AggMode,
    device: torch.device,
    *,
    snaps_per_batch: int = 8,
    max_chunks: int | None = None,
    pair_margin_is_scheduled: bool = False,
    mc_draws: int = 4000,
    seed: int = 42,
    edge_types: tuple[str, ...] | list[str] = EDGE_TYPES_V2,
    edge_attr_dim: int = EDGE_ATTR_MAX_DIM,
) -> dict[str, float]:
    """Stream over cached chunks and compute exact aggregated metrics."""
    model.eval()
    crps_sum = 0.0
    crps_n = 0
    fv_crps_sum = 0.0
    fv_crps_n = 0
    br15_sum = 0.0
    ed_sum = 0.0
    q90_hits = 0
    can_y_l, can_p_l, obs_l, pb0_l = [], [], [], []
    tr_y_l, tr_p_l = [], []

    entries = chunk_entries[:max_chunks] if max_chunks is not None else chunk_entries
    with torch.no_grad():
        for entry in entries:
            ch = torch.load(cache_dir / entry["file"], map_location="cpu", weights_only=True)
            n_snaps = int(ch["n_snaps"])
            for s0 in range(0, n_snaps, snaps_per_batch):
                s1 = min(n_snaps, s0 + snaps_per_batch)
                feed = _slice_chunk_batch(
                    ch, store, None, s0, s1, agg_mode,
                    pair_margin_is_scheduled=pair_margin_is_scheduled,
                    edge_types=edge_types,
                    edge_attr_dim=edge_attr_dim,
                )
                args = _model_args_from_feed(feed, agg_mode, device)
                prior_vec = (
                    torch.from_numpy(feed["prior_vec"]).to(device)
                    if model.use_prior and "prior_vec" in feed
                    else None
                )
                h_out = model.encode(*args, use_film=True, prior_vec=prior_vec)
                w0, w_mix, mu, sigma, _zi, _zf, _zg, _zc, p_cancel, factors, nu = model.run_heads(h_out)

                y_can = feed["y_can"].astype(np.float64)
                y_delay = feed["y_delay"].astype(np.float64)
                is_fv = feed["is_fv"] > 0.5
                nc = y_can < 0.5
                if np.any(nc):
                    crps_b = censored_hurdle_moln_crps(
                        w0[nc], w_mix[nc], mu[nc], sigma[nc], torch.from_numpy(y_delay[nc]).to(device),
                    ).cpu().numpy()
                    crps_sum += float(np.sum(crps_b))
                    crps_n += int(len(crps_b))
                    fv_nc = is_fv[nc]
                    if np.any(fv_nc):
                        fv_crps_sum += float(np.sum(crps_b[fv_nc]))
                        fv_crps_n += int(np.sum(fv_nc))
                    w0_n = w0[nc].cpu().numpy()
                    wm_n = w_mix[nc].cpu().numpy()
                    mu_n = mu[nc].cpu().numpy()
                    sg_n = sigma[nc].cpu().numpy()
                    yd_n = y_delay[nc]
                    p_gt15 = 1.0 - moln_cdf_scalar_np(w0_n, wm_n, mu_n, sg_n, 15.5)
                    q90 = moln_quantile_np(w0_n, wm_n, mu_n, sg_n, q=0.90)
                    ed_sum += float(np.sum(moln_expected_value_np(w0_n, wm_n, mu_n, sg_n)))
                    br15_sum += float(np.sum((p_gt15 - (yd_n > 15.5).astype(np.float64)) ** 2))
                    q90_hits += int(np.sum(yd_n <= q90))

                can_y_l.append(y_can)
                can_p_l.append(p_cancel.squeeze(-1).cpu().numpy().astype(np.float64))
                obs_l.append(feed["y_obs_up"] > 0.5)
                pb0_l.append(feed["y_pb0"] > 0.5)

                if len(feed["arr_idx"]) > 0:
                    pc = _compute_copula_transfer_probs_from_heads(
                        w0, w_mix, mu, sigma, p_cancel, factors, nu,
                        feed["arr_idx"], feed["dep_idx"], feed["margin_min"],
                        mc_draws=mc_draws, seed=seed, device=device,
                    )
                    tr_y_l.append(feed["y_catch"].astype(np.float64))
                    tr_p_l.append(pc)
            del ch

    cy = np.concatenate(can_y_l)
    cp = np.concatenate(can_p_l)
    obs = np.concatenate(obs_l)
    pb0 = np.concatenate(pb0_l)

    tr_brier = float("nan")
    tr_auc = float("nan")
    if tr_y_l:
        ty = np.concatenate(tr_y_l)
        tp = np.concatenate(tr_p_l)
        tr_brier = round(float(np.mean((tp - ty) ** 2)), 6)
        tr_auc = round(_safe_auc(ty, tp), 6)

    return {
        "crps": round(crps_sum / max(1, crps_n), 5),
        "fv_crps": round(fv_crps_sum / max(1, fv_crps_n), 5),
        "brier_gt15": round(br15_sum / max(1, crps_n), 6),
        "cov_le_q90": round(q90_hits / max(1, crps_n), 5),
        "mean_expected_delay": round(ed_sum / max(1, crps_n), 5),
        "cancel_brier": round(float(np.mean((cp - cy) ** 2)), 6),
        "cancel_auc": round(_safe_auc(cy, cp), 6),
        "cancel_obs_up_auc": round(_safe_auc(cy[obs], cp[obs]), 6) if np.any(obs) else float("nan"),
        "cancel_pb0_auc": round(_safe_auc(cy[pb0], cp[pb0]), 6) if np.any(pb0) else float("nan"),
        "transfer_brier": tr_brier,
        "transfer_auc": tr_auc,
    }


def _spec_from_scaler(
    base_spec: ModelSpec,
    scaler: dict[str, Any],
    manifest: dict[str, Any] | None = None,
) -> ModelSpec:
    cat_cols = list(scaler["cat_cols"])
    if len(cat_cols) != 3:
        raise ValueError(f"Expected 3 categorical columns in scaler_stats, got {len(cat_cols)}: {cat_cols}")
    edge_attr_dims = (manifest or {}).get("edge_attr_dims") or {}
    n_edge_features = max((int(v) for v in edge_attr_dims.values()), default=EDGE_ATTR_MAX_DIM)
    edge_types = (manifest or {}).get("edge_types") or EDGE_TYPES_V2
    prior_extra_cols = scaler.get("prior_extra_cols")
    if prior_extra_cols is None and manifest is not None:
        prior_extra_cols = (manifest.get("priors") or {}).get("prior_extra_cols")
    n_prior_extra = len(prior_extra_cols) if prior_extra_cols is not None else PRIOR_EXTRA_DIM
    prior_in_dim = NUM_BINS_V2 + 1 + n_prior_extra
    return ModelSpec(
        name=base_spec.name,
        n_layers=base_spec.n_layers,
        d_model=base_spec.d_model,
        n_heads=base_spec.n_heads,
        d_ff=base_spec.d_ff,
        n_num_features=len(scaler["num_cols"]),
        n_mask_features=len(scaler["nullable_cols"]),
        n_edge_features=n_edge_features,
        n_rel_types=len(edge_types),
        n_plr_freqs=base_spec.n_plr_freqs,
        n_moln_components=base_spec.n_moln_components,
        factor_dim=base_spec.factor_dim,
        max_factor_norm=base_spec.max_factor_norm,
        n_cat_vocab=max(8, len(scaler["cat_vocab"]) + 2),
        n_owner_vocab=max(256, len(scaler["owner_vocab"]) + 2),
        n_tod_vocab=base_spec.n_tod_vocab,
        n_feeds=base_spec.n_feeds,
        softcap=base_spec.softcap,
        sigma_min=base_spec.sigma_min,
        prior_in_dim=prior_in_dim,
    )


def run_training_arm(args: argparse.Namespace) -> dict[str, Any]:
    """Full GPU/CPU training & evaluation loop over `gnn_cache_v2/` or `gnn_cache_v7/` chunks."""
    t0 = time.time()
    _set_seed(args.seed)
    device = _resolve_device(args.device)
    if not args.cache_dir.exists():
        raise FileNotFoundError(
            f"Expected staged cache directory at {args.cache_dir}. "
            "Pass --smoke-test for local $0 verification without staged data."
        )

    manifest_path = args.cache_dir / "cache_manifest.json"
    if not manifest_path.exists():
        manifest_path = args.cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    feat_dir, snap_dir = _resolve_data_dirs(
        args.cache_dir, manifest, args.features_dir, args.snapshots_dir,
    )
    pair_margin_is_scheduled = manifest.get("pair_margin_semantics") == "scheduled_only"
    edge_types = tuple(manifest.get("edge_types") or EDGE_TYPES_V2)
    scaler_file_path = args.cache_dir / manifest["scaler_file"]
    scaler = torch.load(scaler_file_path, map_location="cpu", weights_only=True)
    spec = _spec_from_scaler(ARM_SPECS[args.arm], scaler, manifest=manifest)
    use_prior = args.prior_mode == "lgb_prior"
    run_tag = args.run_tag or f"{args.arm}_{args.prior_mode}_{args.agg_mode}"
    out_dir = args.out_dir if args.out_dir is not None else args.out_json.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    model = RTRMModel(spec, agg_mode=args.agg_mode, use_prior=use_prior).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    film_params = sum(p.numel() for p in model.film.parameters())
    feed_num_idx, feed_mask_idx = _feed_feature_indices(scaler)
    require_priors = use_prior or (args.arm == "v7_distilled_l4")

    train_entries = manifest["splits"]["train"]["chunks"]
    if args.max_train_chunks is not None:
        train_entries = train_entries[: args.max_train_chunks]
    val_entries = manifest["splits"]["val"]["chunks"]
    test_entries = manifest["splits"]["test"]["chunks"]

    print(
        f"[train] tag={run_tag} arm={args.arm} prior_mode={args.prior_mode} spec={spec.name} agg_mode={args.agg_mode} "
        f"device={device} feat_dir={feat_dir} snap_dir={snap_dir} "
        f"dims=(num={spec.n_num_features}, mask={spec.n_mask_features}, cat=3, prior={spec.prior_in_dim if use_prior else 0}) "
        f"params={n_params:,} film_params={film_params} feed_mask_cols={len(feed_num_idx)}/{len(feed_mask_idx)} "
        f"train_chunks={len(train_entries)} epochs={args.epochs}",
        flush=True,
    )

    # When capped (e.g., 1-chunk local smoke), load ONLY the referenced rows to bound RAM.
    train_row_subset: np.ndarray | None = None
    row_remap: dict[int, int] | None = None
    if args.max_train_chunks is not None:
        uniq = []
        for entry in train_entries:
            ch = torch.load(args.cache_dir / entry["file"], map_location="cpu", weights_only=True)
            uniq.append(ch["row_idx"].numpy().astype(np.int64))
            del ch
        train_row_subset = np.unique(np.concatenate(uniq))
        row_remap = {int(orig): i for i, orig in enumerate(train_row_subset)}

    store_tr = _load_split_arrays(
        args.cache_dir, "train", scaler,
        feat_dir=feat_dir, snap_dir=snap_dir, manifest=manifest,
        row_subset=train_row_subset, with_labels=True,
        require_priors=require_priors, load_prior_vec=use_prior,
    )
    store_va = _load_split_arrays(
        args.cache_dir, "val", scaler,
        feat_dir=feat_dir, snap_dir=snap_dir, manifest=manifest,
        with_labels=True, require_priors=require_priors, load_prior_vec=use_prior,
    )
    store_te = _load_split_arrays(
        args.cache_dir, "test", scaler,
        feat_dir=feat_dir, snap_dir=snap_dir, manifest=manifest,
        with_labels=True, require_priors=require_priors, load_prior_vec=use_prior,
    )
    print(
        f"[data] train_rows={len(store_tr['x_num']):,} val_rows={len(store_va['x_num']):,} "
        f"test_rows={len(store_te['x_num']):,} rss={_peak_rss_gib():.2f}GiB",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    kd_w = 0.25 if args.arm == "v7_distilled_l4" else 0.0
    history: list[dict[str, Any]] = []
    best_val_crps = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        ep_loss = 0.0
        ep_steps = 0
        for entry in train_entries:
            ch = torch.load(args.cache_dir / entry["file"], map_location="cpu", weights_only=True)
            n_snaps = int(ch["n_snaps"])
            for s0 in range(0, n_snaps, args.snaps_per_batch):
                s1 = min(n_snaps, s0 + args.snaps_per_batch)
                feed = _slice_chunk_batch(
                    ch, store_tr, row_remap, s0, s1, args.agg_mode,
                    pair_margin_is_scheduled=pair_margin_is_scheduled,
                    edge_types=edge_types,
                    edge_attr_dim=spec.n_edge_features,
                )
                opt.zero_grad(set_to_none=True)
                loss, parts = compute_total_loss(
                    model, feed, args.agg_mode, device,
                    apply_augs=True, teacher_kd_w=kd_w,
                    feed_num_idx=feed_num_idx, feed_mask_idx=feed_mask_idx,
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at ep={ep} step={ep_steps}: {parts}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                ep_loss += parts["total"]
                ep_steps += 1
            del ch

        val_m = _eval_split_chunks(
            model, args.cache_dir, val_entries, store_va, args.agg_mode, device,
            snaps_per_batch=args.eval_snaps_per_batch,
            max_chunks=args.max_eval_chunks,
            pair_margin_is_scheduled=pair_margin_is_scheduled,
            edge_types=edge_types,
            edge_attr_dim=spec.n_edge_features,
        )
        ep_sec = time.time() - ep_t0
        if val_m["crps"] < best_val_crps:
            best_val_crps = val_m["crps"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append({"epoch": ep, "train_loss": round(ep_loss / max(1, ep_steps), 5), "steps": ep_steps, "val_crps": val_m["crps"], "sec": round(ep_sec, 1)})
        print(f"  [ep {ep:02d}/{args.epochs}] ({ep_sec:.1f}s) steps={ep_steps} tr_loss={ep_loss/max(1,ep_steps):.4f} val_crps={val_m['crps']:.5f} val_can_auc={val_m['cancel_auc']}", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    test_m = _eval_split_chunks(
        model, args.cache_dir, test_entries, store_te, args.agg_mode, device,
        snaps_per_batch=args.eval_snaps_per_batch,
        max_chunks=args.max_eval_chunks,
        pair_margin_is_scheduled=pair_margin_is_scheduled,
        edge_types=edge_types,
        edge_attr_dim=spec.n_edge_features,
    )
    if math.isnan(test_m["transfer_brier"]) or math.isnan(test_m["transfer_auc"]):
        tr_brier, tr_auc = _eval_transfers_test_chunks(
            model, args.cache_dir, manifest, scaler, args.agg_mode, device,
            feat_dir=feat_dir, snap_dir=snap_dir,
            snaps_per_batch=256,
            max_chunks=args.max_eval_chunks,
        )
        test_m["transfer_brier"] = tr_brier
        test_m["transfer_auc"] = tr_auc
    gate_g3 = check_cancel_fallback_gate(test_m, ref_obs_up_auc=args.ref_obs_up_auc, live_brier=args.live_brier)

    nu_val = float((NU_MIN + (NU_MAX - NU_MIN) * torch.sigmoid(model.raw_nu)).detach().cpu().item())
    ckpt_path: Path | None = None
    if args.save_checkpoint:
        ckpt_path = out_dir / f"{run_tag}.pt"
        nu_val = _save_model_checkpoint(
            ckpt_path, model, spec,
            arm=args.arm, run_tag=run_tag, agg_mode=args.agg_mode, prior_mode=args.prior_mode,
            best_val_crps=(best_val_crps if math.isfinite(best_val_crps) else None),
            scaler=scaler,
        )
        print(f"[ckpt] saved {ckpt_path} ({ckpt_path.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)

    if args.write_manifest and not args.export_onnx:
        raise ValueError("--write-manifest requires --export-onnx so rtrm_manifest.json references a valid ONNX artifact")
    onnx_info: dict[str, Any] = {"ort_parity_max_diff": None, "t8_det_diff": None}
    out_onnx: Path | None = None
    if args.export_onnx:
        out_onnx = out_dir / f"{run_tag}.onnx"
        onnx_info = export_and_verify_onnx(model, spec, args.agg_mode, out_onnx)
        print(f"[onnx] exported {out_onnx} parity={onnx_info['ort_parity_max_diff']:.3e} t8_det={onnx_info['t8_det_diff']}", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    manifest_out_path: Path | None = None
    if args.write_manifest or args.export_onnx:
        manifest_out_path = args.manifest_out or (out_dir / "rtrm_manifest.json")
        scaler_path_str = args.manifest_scaler_path or str(scaler_file_path)
        _emit_rtrm_manifest(
            manifest_out_path,
            run_tag=run_tag,
            arm=args.arm,
            prior_mode=args.prior_mode,
            spec=spec,
            agg_mode=args.agg_mode,
            onnx_path=out_onnx,
            ckpt_path=ckpt_path,
            scaler=scaler,
            scaler_path_str=scaler_path_str,
            cancel_lgbm_path=args.cancel_lgbm_fallback,
            cancel_lgbm_meta_path=args.cancel_lgbm_meta,
            nu_val=nu_val,
            gate_g3=gate_g3,
            onnx_info=onnx_info,
        )
        print(f"[manifest] saved {manifest_out_path}", flush=True)

    payload: dict[str, Any] = {
        "run_tag": run_tag,
        "arm": args.arm,
        "prior_mode": args.prior_mode,
        "spec": spec.name,
        "agg_mode": args.agg_mode,
        "smoke_test": False,
        "device": str(device),
        "features_dir": str(feat_dir.name),
        "snapshots_dir": str(snap_dir.name),
        "n_num_features": spec.n_num_features,
        "n_mask_features": spec.n_mask_features,
        "n_cat_cols": 3,
        "prior_in_dim": spec.prior_in_dim if use_prior else 0,
        "total_params": n_params,
        "film_params": film_params,
        "train_chunks": len(train_entries),
        "epochs": args.epochs,
        "best_val_crps": round(best_val_crps, 5) if math.isfinite(best_val_crps) else None,
        "student_nu": round(nu_val, 5),
        "checkpoint_path": ckpt_path.name if ckpt_path is not None else None,
        "onnx_path": out_onnx.name if out_onnx is not None else None,
        "onnx_inputs": onnx_info.get("onnx_inputs"),
        "manifest_path": manifest_out_path.name if manifest_out_path is not None else None,
        "cancel_lgbm_fallback": args.cancel_lgbm_fallback,
        "gate_g3_check": gate_g3,
        "history": history,
        **test_m,
        "ort_parity_max_diff": onnx_info["ort_parity_max_diff"],
        "t8_det_diff": onnx_info["t8_det_diff"],
        "peak_rss_gib": round(_peak_rss_gib(), 3),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[done] saved {args.out_json} (rss={payload['peak_rss_gib']}GiB, elapsed={payload['elapsed_sec']}s)", flush=True)
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arm",
        required=True,
        choices=list(ARM_SPECS.keys()),
        help="Bake-off arm to train/evaluate.",
    )
    p.add_argument(
        "--agg-mode",
        default="padded_reducemax",
        choices=["padded_reducemax", "scatter_max", "softcap_add"],
        help="ONNX opset-18 safe Edge-GATv2 aggregation mode.",
    )
    p.add_argument(
        "--prior-mode",
        default="none",
        choices=["none", "lgb_prior"],
        help="Input prior mode: 'none' (zero_prior_plr) or 'lgb_prior' (adds explicit prior_vec input).",
    )
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--cache-dir", type=Path, default=Path("data/processed/gnn_cache_v2"))
    p.add_argument("--features-dir", "--feat-dir", dest="features_dir", type=Path, default=None, help="Optional features dir (auto-resolved from cache_manifest feature_store if unset).")
    p.add_argument("--snapshots-dir", "--snap-dir", dest="snapshots_dir", type=Path, default=None, help="Optional snapshots dir (auto-resolved from cache_manifest snapshot_store if unset).")
    p.add_argument("--out-dir", type=Path, default=None, help="Optional artifact dir for .pt, .onnx, and rtrm_manifest.json (defaults to --out-json parent).")
    p.add_argument("--run-tag", type=str, default=None, help="Explicit artifact stem/tag (e.g. s2_l4_lgb_prior).")
    p.add_argument("--save-checkpoint", action="store_true", help="Save best-val-CRPS PyTorch state checkpoint (.pt).")
    p.add_argument("--write-manifest", action="store_true", help="Emit rtrm_manifest.json alongside outputs (also implied by --export-onnx).")
    p.add_argument("--manifest-out", type=Path, default=None, help="Optional explicit path for rtrm_manifest.json.")
    p.add_argument("--manifest-scaler-path", type=str, default=None, help="Portable scaler_stats.pt path written into rtrm_manifest.json.")
    p.add_argument("--cancel-lgbm-meta", type=str, default=None, help="Optional cancel_lgbm model_meta.json path recorded in rtrm_manifest.json.")
    p.add_argument("--max-train-chunks", type=int, default=None, help="Cap number of train chunks (default None = all chunks).")
    p.add_argument("--max-eval-chunks", type=int, default=None, help="Optional cap on val/test chunks for fast smoke tests.")
    p.add_argument("--snaps-per-batch", type=int, default=4)
    p.add_argument("--eval-snaps-per-batch", type=int, default=2)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ref-obs-up-auc", type=float, default=None)
    p.add_argument("--live-brier", type=float, default=None)
    p.add_argument("--cancel-lgbm-fallback", type=str, default=None, help="Optional single cancel_lgbm.txt fallback slot path.")
    p.add_argument("--smoke-test", action="store_true", help="Run fast (<30s) $0 local CPU verification.")
    p.add_argument("--export-onnx", action="store_true", help="Export dynamo=True opset-18 ONNX + verify ORT parity & t=8 determinism.")
    p.add_argument("--out-json", type=Path, default=Path(".tmp/phase2a_smoke/result.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        run_smoke_test(args)
    else:
        run_training_arm(args)


if __name__ == "__main__":
    main()
