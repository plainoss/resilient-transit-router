"""Batch B: Hurdle + Mixture of Shifted LogNormals (MoLN) Continuous Distributional Head.

Trains a residual tabular MLP with categorical/owner embeddings and ``[-10, 10]``
z-score clamping that predicts:
  1. Hurdle point-mass probability ``w_0`` at ``y = 0.0`` (capturing ~39.6% exact on-time stops),
  2. ``K`` Shifted LogNormal components ``(w_k, mu_k, sigma_k)`` with shift ``delta = -1.0`` min
     (so ``X_k = delta + exp(mu_k + sigma_k * Z)`` smoothly covers early arrivals and heavy right tails),
  3. Calibrated cancellation probability head ``p_cancel``.

Optimizes **exact closed-form continuous CRPS** analytically (zero quadrature/binning bias),
evaluates BOTH **exact continuous CRPS** and **20-bin RTRP v1 projected CRPS** across
``snapshots_test``, ``knockon_slice_test``, ``transfers_test``, and ``sample_routes_test``,
exports 21 ``float16`` ``preds/*.npy`` files (compatible with ``train_iter9_final_ensemble.py``),
and saves a clean RTRP v2 continuous-mixture weights/meta spec (``moln_rtrp_v2_spec.json``).
"""

from __future__ import annotations

import argparse
import gc
import inspect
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

from pipeline.eval_harness import ece_10bin
from pipeline.models.build_gnn_graphs_v2 import (
    FEATURE_V2_FILES,
    SNAPSHOT_V2_FILES,
    configure_v2_paths,
)
from pipeline.models.common import (
    ALL_CATEGORICAL_COLS,
    BENCH_DIR,
    BIN_CENTERS,
    BIN_EDGES,
    MODELS_DIR,
    NUM_BINS,
    PHASE2_BASELINES_PATH,
    compute_pmf_crps,
    load_aligned_eval_datasets,
    make_pmf_bundle,
    score_and_save_model,
)
from pipeline.models.het_st_gat import (
    apply_v6_modality_dropout,
    device_empty_cache,
    device_synchronize,
    resolve_device,
    resolve_modality_dropout_indices,
)

HURDLE_MODEL_DIR = MODELS_DIR / "hurdle_moln"
HURDLE_PREDS_DIR = HURDLE_MODEL_DIR / "preds"
HURDLE_RESULTS_PATH = BENCH_DIR / "hurdle_moln_results.json"

DEFAULT_SHIFT_MIN = -1.0
DEFAULT_HURDLE_POS = 0.0
DEFAULT_K = 3


def _norm_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x * (1.0 / math.sqrt(2.0))))


def _logit_np(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# Exact Closed-Form Analytic CRPS & 20-Bin CDF Projection for Hurdle-MoLN
# ---------------------------------------------------------------------------


def _expected_abs_shifted_lognorm_minus_y(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    y_val: torch.Tensor,
    shift: float = DEFAULT_SHIFT_MIN,
) -> torch.Tensor:
    """Compute E[|X - y|] for X = shift + exp(mu + sigma * Z), Z ~ N(0, 1).

    Args:
        mu: (..., K)
        sigma: (..., K) strictly positive
        y_val: (...) or (..., 1) broadcastable to mu
    """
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


def hurdle_moln_analytic_crps(
    w0: torch.Tensor,
    w_mix: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    y: torch.Tensor,
    *,
    shift: float = DEFAULT_SHIFT_MIN,
    hurdle_pos: float = DEFAULT_HURDLE_POS,
) -> torch.Tensor:
    """Exact closed-form continuous CRPS for Hurdle(hurdle_pos) + Mixture of Shifted LogNormals.

    w0: (B,) probability of hurdle mass at hurdle_pos
    w_mix: (B, K) non-negative mixture weights summing to 1 - w0
    mu: (B, K) log-scale locations
    sigma: (B, K) log-scale spreads > 0
    y: (B,) continuous observed delay
    Returns: (B,) exact CRPS per row in float32.
    """
    w0_f = w0.float()
    w_f = w_mix.float()
    mu_f = mu.float()
    sig_f = sigma.float().clamp(min=1e-3, max=3.0)
    y_f = y.float()

    # Term 1: E_F[|X - y|]
    e_k_y = _expected_abs_shifted_lognorm_minus_y(mu_f, sig_f, y_f, shift=shift)
    term_data = w0_f * torch.abs(y_f - float(hurdle_pos)) + torch.sum(w_f * e_k_y, dim=-1)

    # Term 2: 0.5 * E_{F,F}[|X - X'|]
    # Cross hurdle <-> components: 2 * sum_k w0 * w_k * E[|X_k - hurdle_pos|]
    h_tensor = torch.full_like(y_f, float(hurdle_pos))
    e_k_h = _expected_abs_shifted_lognorm_minus_y(mu_f, sig_f, h_tensor, shift=shift)
    cross_hurdle = 2.0 * w0_f * torch.sum(w_f * e_k_h, dim=-1)

    # Pairwise LogNormal <-> LogNormal: shift cancels in |X_i - X_j| = |U_i - U_j|!
    # E[|U_i - U_j|] = m_i + m_j - 2 * (m_i * Phi((mu_j - mu_i - s_i^2)/s_ij) + m_j * Phi((mu_i - mu_j - s_j^2)/s_ij))
    m = torch.exp((mu_f + 0.5 * sig_f * sig_f).clamp(max=12.0))  # (B, K)
    s2 = sig_f * sig_f  # (B, K)
    s_ij = torch.sqrt(s2.unsqueeze(2) + s2.unsqueeze(1) + 1e-12)  # (B, K, K)
    arg_i = (mu_f.unsqueeze(1) - mu_f.unsqueeze(2) - s2.unsqueeze(2)) / s_ij
    arg_j = (mu_f.unsqueeze(2) - mu_f.unsqueeze(1) - s2.unsqueeze(1)) / s_ij
    e_min = m.unsqueeze(2) * _norm_cdf(arg_i) + m.unsqueeze(1) * _norm_cdf(arg_j)
    e_abs_ij = m.unsqueeze(2) + m.unsqueeze(1) - 2.0 * e_min
    ww = w_f.unsqueeze(2) * w_f.unsqueeze(1)
    pair_ln = torch.sum(ww * e_abs_ij, dim=(-2, -1))

    crps = term_data - 0.5 * (cross_hurdle + pair_ln)
    return crps.clamp(min=0.0)


def hurdle_moln_to_20bin_pmf(
    w0: torch.Tensor,
    w_mix: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    *,
    shift: float = DEFAULT_SHIFT_MIN,
    hurdle_pos: float = DEFAULT_HURDLE_POS,
    edges: np.ndarray = BIN_EDGES,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Project continuous Hurdle-MoLN onto the exact 20-bin RTRP v1 grid via exact CDF differences."""
    device = w0.device
    w0_f = w0.float().unsqueeze(-1)  # (B, 1)
    w_f = w_mix.float().unsqueeze(-1)  # (B, K, 1)
    mu_f = mu.float().unsqueeze(-1)  # (B, K, 1)
    sig_f = sigma.float().clamp(min=1e-3, max=3.0).unsqueeze(-1)  # (B, K, 1)

    inner_edges = torch.tensor(edges[1:-1], dtype=torch.float32, device=device)  # (19,)
    # Hurdle CDF at inner edges: 1 if edge >= hurdle_pos else 0
    cdf_h = (inner_edges >= float(hurdle_pos)).float().unsqueeze(0)  # (1, 19)

    e_shifted = inner_edges - float(shift)  # (19,)
    pos = e_shifted > 1e-9
    e_safe = torch.where(pos, e_shifted, torch.ones_like(e_shifted))
    z = (torch.log(e_safe).view(1, 1, -1) - mu_f) / sig_f  # (B, K, 19)
    cdf_k = torch.where(pos.view(1, 1, -1), _norm_cdf(z), torch.zeros_like(z))

    cdf_inner = w0_f * cdf_h + torch.sum(w_f * cdf_k, dim=1)  # (B, 19)
    ones = torch.ones((cdf_inner.shape[0], 1), dtype=torch.float32, device=device)
    zeros = torch.zeros((cdf_inner.shape[0], 1), dtype=torch.float32, device=device)
    cdf_all = torch.cat([zeros, cdf_inner.clamp(0.0, 1.0), ones], dim=1)  # (B, 21)
    pmf = (cdf_all[:, 1:] - cdf_all[:, :-1]).clamp(min=eps)
    return pmf / pmf.sum(dim=-1, keepdim=True)


def sample_hurdle_moln(
    w0: np.ndarray,
    w_mix: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    n_samples: int = 20_000,
    shift: float = DEFAULT_SHIFT_MIN,
    hurdle_pos: float = DEFAULT_HURDLE_POS,
    seed: int = 42,
) -> np.ndarray:
    """Monte Carlo draw generator from Hurdle-MoLN for analytic CRPS unit verification."""
    rng = np.random.default_rng(seed)
    n = len(w0)
    probs = np.column_stack([w0, w_mix])
    probs = probs / probs.sum(axis=1, keepdims=True)
    out = np.empty((n, n_samples), dtype=np.float64)
    for i in range(n):
        comp = rng.choice(probs.shape[1], size=n_samples, p=probs[i])
        draws = np.full(n_samples, float(hurdle_pos), dtype=np.float64)
        for k in range(1, probs.shape[1]):
            mk = comp == k
            if np.any(mk):
                z = rng.normal(0.0, 1.0, size=int(mk.sum()))
                draws[mk] = float(shift) + np.exp(mu[i, k - 1] + sigma[i, k - 1] * z)
        out[i] = draws
    return out


# ---------------------------------------------------------------------------
# Tabular Feature Scaling & Dataset Loader (zero Test/Val leakage)
# ---------------------------------------------------------------------------


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    with manifest_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def compute_train_scaler(
    train_feat_path: Path,
    num_cols: list[str],
    nullable_cols: frozenset[str],
    cat_cols: list[str],
    sample_rows: int = 300_000,
) -> dict[str, Any]:
    """Compute Train-only mean/std & categorical vocab sizes using evenly strided row groups."""
    pf = pq.ParquetFile(train_feat_path)
    total = pf.metadata.num_rows
    step_rg = max(1, pf.num_row_groups // max(1, min(pf.num_row_groups, 16)))
    cols_to_read = num_cols + cat_cols

    chunks: list[dict[str, np.ndarray]] = []
    rows_acc = 0
    for rg in range(0, pf.num_row_groups, step_rg):
        tbl = pf.read_row_group(rg, columns=cols_to_read)
        d = {c: tbl[c].to_numpy(zero_copy_only=False) for c in cols_to_read}
        chunks.append(d)
        rows_acc += tbl.num_rows
        if rows_acc >= sample_rows:
            break

    mean = np.zeros(len(num_cols), dtype=np.float32)
    std = np.ones(len(num_cols), dtype=np.float32)
    for j, c in enumerate(num_cols):
        arr = np.concatenate([ch[c].astype(np.float32) for ch in chunks])
        if c in nullable_cols:
            arr = arr[np.isfinite(arr)]
        else:
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if len(arr) > 0:
            m = float(np.mean(arr))
            s = float(np.std(arr))
            mean[j] = np.float32(m)
            std[j] = np.float32(max(1e-4, s))

    cat_vocab = {}
    for c in cat_cols:
        arr = np.concatenate([ch[c].astype(np.int64) for ch in chunks])
        cat_vocab[c] = int(max(4, np.nanmax(arr) + 2))

    del pf, chunks
    return {
        "num_cols": list(num_cols),
        "nullable_cols": [c for c in num_cols if c in nullable_cols],
        "cat_cols": list(cat_cols),
        "mean": mean,
        "std": std,
        "cat_vocab": cat_vocab,
        "n_train_rows": int(total),
    }


def load_scaled_tabular_arrays(
    feat_path: Path,
    scaler: dict[str, Any],
    *,
    suffix: str = "",
    max_rows: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load (x_num z-scored clamped [-10,10], x_mask, x_cat) in compact float32/int64."""
    num_cols = scaler["num_cols"]
    mask_cols = scaler["nullable_cols"]
    cat_cols = scaler["cat_cols"]
    mean = scaler["mean"]
    std = scaler["std"]

    read_cols = [f"{c}{suffix}" for c in (num_cols + cat_cols)]
    pf = pq.ParquetFile(feat_path)
    n_total = pf.metadata.num_rows if max_rows is None else min(max_rows, pf.metadata.num_rows)

    x_num = np.empty((n_total, len(num_cols)), dtype=np.float32)
    x_mask = np.empty((n_total, len(mask_cols)), dtype=np.float32)
    x_cat = np.empty((n_total, len(cat_cols)), dtype=np.int64)

    mask_idx_map = {c: i for i, c in enumerate(mask_cols)}
    off = 0
    for rg in range(pf.num_row_groups):
        if off >= n_total:
            break
        tbl = pf.read_row_group(rg, columns=read_cols)
        take = min(tbl.num_rows, n_total - off)
        for j, c in enumerate(num_cols):
            arr = tbl[f"{c}{suffix}"].to_numpy(zero_copy_only=False)[:take].astype(np.float32)
            isnan = ~np.isfinite(arr)
            if c in mask_idx_map:
                x_mask[off : off + take, mask_idx_map[c]] = isnan.astype(np.float32)
            arr_clean = np.where(isnan, mean[j], arr)
            z = np.clip((arr_clean - mean[j]) / std[j], -10.0, 10.0)
            x_num[off : off + take, j] = z
        for j, c in enumerate(cat_cols):
            arr = tbl[f"{c}{suffix}"].to_numpy(zero_copy_only=False)[:take].astype(np.int64)
            vocab = scaler["cat_vocab"][c]
            x_cat[off : off + take, j] = np.clip(arr, 0, vocab - 1)
        off += take
        del tbl

    del pf
    return x_num, x_mask, x_cat


# ---------------------------------------------------------------------------
# Hurdle-MoLN Residual Tabular Network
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


class HurdleMoLNNet(nn.Module):
    """Residual Tabular Network predicting Hurdle + K Shifted LogNormal components + Cancel logit."""

    def __init__(
        self,
        n_num: int,
        n_mask: int,
        cat_vocabs: list[int],
        *,
        d_model: int = 256,
        n_blocks: int = 4,
        n_components: int = DEFAULT_K,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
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
        # Outputs: hurdle_logit (1) + mix_logits (K) + mu (K) + log_sigma (K) + cancel_logit (1)
        out_dim = 1 + 3 * n_components + 1
        self.head = nn.Linear(d_model, out_dim)

        # Anchor mixture centers neatly from short/on-time (~0.3m) to moderate (~3m) to tail (~15m)
        nn.init.zeros_(self.head.weight)
        init_bias = np.zeros(out_dim, dtype=np.float32)
        init_bias[0] = -0.5  # w0 ~ 0.38
        mu_anchors = np.linspace(0.2, 2.5, n_components)
        init_bias[1 + n_components : 1 + 2 * n_components] = mu_anchors
        init_bias[1 + 2 * n_components : 1 + 3 * n_components] = -0.4  # sigma ~ 0.5
        init_bias[-1] = -3.5  # p_cancel ~ 0.03
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor(init_bias))

    def forward(
        self,
        x_num: torch.Tensor,
        x_mask: torch.Tensor,
        x_cat: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x_num_c = x_num.clamp(-10.0, 10.0)
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embs)]
        h = torch.cat([x_num_c, x_mask, *embs], dim=-1)
        h = self.in_proj(h)
        for blk in self.blocks:
            h = blk(h)
        raw = self.head(self.out_norm(h))

        k = self.n_components
        hurdle_logit = raw[:, 0]
        w0 = torch.sigmoid(hurdle_logit)
        mix_logits = raw[:, 1 : 1 + k]
        pi = F.softmax(mix_logits.float(), dim=-1)
        w_mix = (1.0 - w0.float()).unsqueeze(-1) * pi
        mu = raw[:, 1 + k : 1 + 2 * k].float().clamp(-3.0, 6.0)
        sigma = (F.softplus(raw[:, 1 + 2 * k : 1 + 3 * k].float()) + 0.08).clamp(0.08, 2.5)
        cancel_logit = raw[:, -1]
        return {
            "w0": w0.float(),
            "w_mix": w_mix,
            "mu": mu,
            "sigma": sigma,
            "hurdle_logit": hurdle_logit.float(),
            "cancel_logit": cancel_logit.float(),
        }


# ---------------------------------------------------------------------------
# Inference, Calibration & Export Helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_hurdle_moln(
    model: HurdleMoLNNet,
    x_num: np.ndarray,
    x_mask: np.ndarray,
    x_cat: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 16_384,
    shift: float = DEFAULT_SHIFT_MIN,
    hurdle_pos: float = DEFAULT_HURDLE_POS,
) -> dict[str, np.ndarray]:
    """Run batched inference returning w0, w_mix, mu, sigma, 20-bin pmf & logits, and cancel_logit."""
    model.eval()
    n = len(x_num)
    k = model.n_components
    w0_out = np.empty(n, dtype=np.float32)
    w_mix_out = np.empty((n, k), dtype=np.float32)
    mu_out = np.empty((n, k), dtype=np.float32)
    sigma_out = np.empty((n, k), dtype=np.float32)
    pmf_out = np.empty((n, NUM_BINS), dtype=np.float32)
    can_out = np.empty(n, dtype=np.float32)

    use_bf16 = device.type == "cuda"
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        xn = torch.from_numpy(x_num[s:e]).to(device, non_blocking=(device.type == "cuda"))
        xm = torch.from_numpy(x_mask[s:e]).to(device, non_blocking=(device.type == "cuda"))
        xc = torch.from_numpy(x_cat[s:e]).to(device, non_blocking=(device.type == "cuda"))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(xn, xm, xc)
        pmf_b = hurdle_moln_to_20bin_pmf(
            out["w0"], out["w_mix"], out["mu"], out["sigma"], shift=shift, hurdle_pos=hurdle_pos
        )
        w0_out[s:e] = out["w0"].cpu().numpy()
        w_mix_out[s:e] = out["w_mix"].cpu().numpy()
        mu_out[s:e] = out["mu"].cpu().numpy()
        sigma_out[s:e] = out["sigma"].cpu().numpy()
        pmf_out[s:e] = pmf_b.cpu().numpy()
        can_out[s:e] = out["cancel_logit"].cpu().numpy()

    delay_logits = np.clip(np.log(np.maximum(pmf_out, 1e-7)), -25.0, 0.0).astype(np.float32)
    return {
        "w0": w0_out,
        "w_mix": w_mix_out,
        "mu": mu_out,
        "sigma": sigma_out,
        "pmf": pmf_out,
        "delay_logits": delay_logits,
        "cancel_logit": can_out,
    }


def evaluate_continuous_and_20bin_crps(
    preds: dict[str, np.ndarray],
    y_delay: np.ndarray,
    y_canceled: np.ndarray,
    *,
    shift: float = DEFAULT_SHIFT_MIN,
    hurdle_pos: float = DEFAULT_HURDLE_POS,
    is_regional: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute exact continuous CRPS (analytical) and 20-bin projected CRPS on non-canceled rows."""
    nc = y_canceled == 0
    yd_nc = np.nan_to_num(y_delay[nc].astype(np.float32), nan=0.0)
    with torch.no_grad():
        crps_vec = hurdle_moln_analytic_crps(
            torch.from_numpy(preds["w0"][nc]),
            torch.from_numpy(preds["w_mix"][nc]),
            torch.from_numpy(preds["mu"][nc]),
            torch.from_numpy(preds["sigma"][nc]),
            torch.from_numpy(yd_nc),
            shift=shift,
            hurdle_pos=hurdle_pos,
        ).numpy()
    cont_crps = float(np.mean(crps_vec))
    bin_crps = float(compute_pmf_crps(preds["pmf"][nc], yd_nc))
    out = {
        "continuous_crps_min": round(cont_crps, 5),
        "projected_20bin_crps_min": round(bin_crps, 5),
        "crps_gap_20bin_minus_cont": round(bin_crps - cont_crps, 5),
        "mean_w0_hurdle": round(float(np.mean(preds["w0"][nc])), 4),
    }
    if is_regional is not None:
        reg_nc = is_regional[nc]
        fv = reg_nc == 0
        rv = reg_nc == 1
        if np.any(fv):
            out["fv_continuous_crps_min"] = round(float(np.mean(crps_vec[fv])), 5)
            out["fv_20bin_crps_min"] = round(float(compute_pmf_crps(preds["pmf"][nc][fv], yd_nc[fv])), 5)
        if np.any(rv):
            out["rv_continuous_crps_min"] = round(float(np.mean(crps_vec[rv])), 5)
            out["rv_20bin_crps_min"] = round(float(compute_pmf_crps(preds["pmf"][nc][rv], yd_nc[rv])), 5)
    return out


def fit_val_cancel_platt(z_val: np.ndarray, y_can: np.ndarray, val_dates: np.ndarray) -> tuple[LogisticRegression, dict[str, float]]:
    """GroupKFold(service_date) Platt calibrator strictly on Val."""
    x = np.clip(z_val, -15.0, 15.0)[:, None].astype(np.float64)
    uniq = np.unique(val_dates)
    if len(uniq) >= 3:
        splitter = list(GroupKFold(n_splits=min(5, len(uniq))).split(x, y_can, groups=val_dates))
    else:
        splitter = list(KFold(n_splits=min(5, max(2, len(x))), shuffle=True, random_state=42).split(x))
    lr_params = inspect.signature(LogisticRegression).parameters
    lr_kw: dict[str, Any] = {"solver": "lbfgs", "max_iter": 500}
    lr_kw["alpha" if "alpha" in lr_params else "C"] = 1.0
    oof_p = np.empty(len(x), dtype=np.float64)
    for tr_i, va_i in splitter:
        lr = LogisticRegression(**lr_kw)
        lr.fit(x[tr_i], y_can[tr_i])
        oof_p[va_i] = np.clip(lr.predict_proba(x[va_i])[:, 1], 1e-6, 1.0 - 1e-6)
    final_lr = LogisticRegression(**lr_kw)
    final_lr.fit(x, y_can)
    metrics = {
        "val_cancel_brier": round(float(brier_score_loss(y_can, oof_p)), 6),
        "val_cancel_logloss": round(float(log_loss(y_can, oof_p)), 6),
        "val_cancel_roc_auc": round(float(roc_auc_score(y_can, oof_p)), 5),
        "val_cancel_ece": round(float(ece_10bin(y_can, oof_p)), 6),
    }
    return final_lr, metrics


# ---------------------------------------------------------------------------
# Smoke Test (~10-20s)
# ---------------------------------------------------------------------------


def run_smoke_test(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    device = resolve_device(args.device)
    use_bf16 = device.type == "cuda"
    print(f"[hurdle_moln][smoke] Running on device={device} (bf16={use_bf16})...", flush=True)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    # 1. Analytic Continuous CRPS vs 25,000-sample Monte Carlo CRPS verification
    w0_t = torch.tensor([0.40, 0.15, 0.65], dtype=torch.float32)
    pi_t = torch.tensor([[0.5, 0.35, 0.15], [0.2, 0.5, 0.3], [0.7, 0.2, 0.1]], dtype=torch.float32)
    w_mix_t = (1.0 - w0_t.unsqueeze(-1)) * pi_t
    mu_t = torch.tensor([[0.3, 1.4, 2.5], [0.6, 1.9, 3.0], [-0.1, 1.0, 2.1]], dtype=torch.float32)
    sig_t = torch.tensor([[0.4, 0.5, 0.6], [0.45, 0.55, 0.65], [0.35, 0.45, 0.5]], dtype=torch.float32)
    y_t = torch.tensor([0.0, 12.5, 3.2], dtype=torch.float32)

    crps_exact = hurdle_moln_analytic_crps(w0_t, w_mix_t, mu_t, sig_t, y_t).numpy()
    draws = sample_hurdle_moln(w0_t.numpy(), w_mix_t.numpy(), mu_t.numpy(), sig_t.numpy(), n_samples=25_000, seed=42)
    for i in range(3):
        x1 = draws[i, :12_500]
        x2 = draws[i, 12_500:]
        crps_mc = float(np.mean(np.abs(draws[i] - y_t[i].item())) - 0.5 * np.mean(np.abs(x1 - x2)))
        diff = abs(float(crps_exact[i]) - crps_mc)
        assert diff < 0.08, f"Analytic CRPS {crps_exact[i]:.4f} vs MC {crps_mc:.4f} diff={diff:.4f}"

    pmf_20 = hurdle_moln_to_20bin_pmf(w0_t, w_mix_t, mu_t, sig_t)
    assert pmf_20.shape == (3, NUM_BINS)
    assert float(torch.max(torch.abs(pmf_20.sum(dim=-1) - 1.0)).item()) < 1e-5

    # 2. Load real mini slice from val + sample_routes_test
    manifest_p = None
    for cand in ("feature_manifest_v5.json", "feature_manifest_v4.json", "feature_manifest_v3.json", "feature_manifest_v2.json"):
        p = FEATURE_V2_FILES["val"].parent / cand
        if p.exists():
            manifest_p = p
            break
    assert manifest_p is not None, "Missing feature manifest"
    manifest = _load_manifest(manifest_p)
    base_cols = list(manifest["all_cols"])
    nullable_cols = frozenset(manifest["nullable_cols"])
    cat_cols = [c for c in ALL_CATEGORICAL_COLS if c in base_cols]
    num_cols = [c for c in base_cols if c not in ALL_CATEGORICAL_COLS]

    scaler = compute_train_scaler(FEATURE_V2_FILES["val"], num_cols, nullable_cols, cat_cols, sample_rows=12_000)
    x_num, x_mask, x_cat = load_scaled_tabular_arrays(FEATURE_V2_FILES["val"], scaler, max_rows=8_000)
    assert float(np.max(np.abs(x_num))) <= 10.0 + 1e-5

    snap = pq.read_table(SNAPSHOT_V2_FILES["val"], columns=["service_date", "y_delay_min", "y_canceled"]).slice(0, 8_000)
    y_d = np.nan_to_num(snap["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0)
    y_c = snap["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
    dates = snap["service_date"].to_pandas().astype(str).to_numpy()
    reg_col = x_num[:, num_cols.index("is_regional")]

    model = HurdleMoLNNet(
        n_num=len(num_cols),
        n_mask=len(scaler["nullable_cols"]),
        cat_vocabs=[scaler["cat_vocab"][c] for c in cat_cols],
        d_model=128,
        n_blocks=2,
        n_components=DEFAULT_K,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    md_p = float(getattr(args, "modality_dropout_p", 0.0))
    md_num_idx, md_mask_idx = resolve_modality_dropout_indices(scaler["num_cols"], scaler["nullable_cols"])
    model.train()
    losses = []
    for step in range(8):
        idx = rng.integers(0, 6_000, size=512)
        xn = torch.from_numpy(x_num[idx]).to(device)
        xm = torch.from_numpy(x_mask[idx]).to(device)
        xn, xm = apply_v6_modality_dropout(xn, xm, md_num_idx, md_mask_idx, p=md_p, training=True)
        xc = torch.from_numpy(x_cat[idx]).to(device)
        yd = torch.from_numpy(y_d[idx]).to(device)
        yc = torch.from_numpy(y_c[idx].astype(np.float32)).to(device)
        nc = yc < 0.5
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(xn, xm, xc)
            crps = hurdle_moln_analytic_crps(out["w0"][nc], out["w_mix"][nc], out["mu"][nc], out["sigma"][nc], yd[nc]).mean()
            can_bce = F.binary_cross_entropy_with_logits(out["cancel_logit"], yc)
            loss = crps + 0.5 * can_bce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        assert torch.isfinite(loss)
        losses.append(float(loss.item()))

    device_synchronize(device)
    preds_va = predict_hurdle_moln(model, x_num[6_000:], x_mask[6_000:], x_cat[6_000:], device)
    eval_metrics = evaluate_continuous_and_20bin_crps(
        preds_va, y_d[6_000:], y_c[6_000:], is_regional=(reg_col[6_000:] > 0).astype(np.int8)
    )
    _, can_m = fit_val_cancel_platt(preds_va["cancel_logit"], y_c[6_000:], dates[6_000:])

    # Verify RTRP v2 spec export + sample_routes_test shape parity + PredictionBundle validation
    sr_num, sr_mask, sr_cat = load_scaled_tabular_arrays(FEATURE_V2_FILES["sample_routes_test"], scaler, suffix="_arr")
    n_sr = pq.ParquetFile(FEATURE_V2_FILES["sample_routes_test"]).metadata.num_rows
    sr_preds = predict_hurdle_moln(model, sr_num, sr_mask, sr_cat, device)
    assert sr_preds["pmf"].shape == (n_sr, NUM_BINS) and np.all(np.isfinite(sr_preds["delay_logits"]))
    sr_pcan = np.full(n_sr, 0.02, dtype=np.float64)
    _ = make_pmf_bundle(sr_preds["pmf"], sr_pcan, centers=BIN_CENTERS)
    sc_params = inspect.signature(score_and_save_model).parameters
    assert {"name", "test_bundle", "ko_bundle", "tr_A_bundle", "tr_B_bundle", "sr_bundle", "out_path"}.issubset(sc_params)

    tmp_out = Path("/tmp/hurdle_moln_smoke")
    shutil.rmtree(tmp_out, ignore_errors=True)
    tmp_out.mkdir(parents=True, exist_ok=True)
    spec_path = tmp_out / "moln_rtrp_v2_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "distribution": "hurdle_shifted_lognormal_mixture",
                "shift_min": DEFAULT_SHIFT_MIN,
                "hurdle_pos_min": DEFAULT_HURDLE_POS,
                "n_components": DEFAULT_K,
                "n_features": len(base_cols),
                "eval_metrics_smoke": eval_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    assert spec_path.exists()
    shutil.rmtree(tmp_out, ignore_errors=True)

    summary = {
        "device": str(device),
        "loss_step1": round(losses[0], 4),
        "loss_step8": round(losses[-1], 4),
        **eval_metrics,
        **can_m,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print(f"[hurdle_moln][smoke PASSED] {json.dumps(summary, indent=2)}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Full Training, Calibration & Evaluation Pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    global HURDLE_MODEL_DIR, HURDLE_PREDS_DIR, HURDLE_RESULTS_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feat-dir", "--features-dir", dest="feat_dir", type=Path, default=None)
    parser.add_argument("--snap-dir", "--snapshots-dir", dest="snap_dir", type=Path, default=None)
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--gnn-cache-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--results-path", type=Path, default=HURDLE_RESULTS_PATH)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--blocked-cv", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-blocks", type=int, default=4)
    parser.add_argument("--n-components", type=int, default=DEFAULT_K)
    parser.add_argument("--modality-dropout-p", type=float, default=0.0, help="v6 modality dropout prob on message_codes & ris_vel (default: 0.0; v6 uses 0.5)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--eval-only", action="store_true", help="Load existing hurdle_moln_best.pt + cancel_platt.pkl and re-run export/eval without retraining")
    args = parser.parse_args()

    configure_v2_paths(
        feat_dir=args.feat_dir,
        manifest_path=args.manifest_path,
        cache_dir=args.gnn_cache_dir,
        models_dir=args.models_dir,
        snap_dir=args.snap_dir,
    )
    if args.out_dir is not None:
        HURDLE_MODEL_DIR = args.out_dir
    elif args.models_dir is not None:
        HURDLE_MODEL_DIR = Path(args.models_dir) / "hurdle_moln"
    HURDLE_PREDS_DIR = HURDLE_MODEL_DIR / "preds"
    HURDLE_RESULTS_PATH = args.results_path

    if args.smoke_test:
        run_smoke_test(args)
        return

    t_all = time.time()
    device = resolve_device(args.device)
    use_bf16 = device.type == "cuda"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    manifest_p = args.manifest_path
    if manifest_p is None:
        fdir = FEATURE_V2_FILES["train"].parent
        for cand in ("feature_manifest_v5.json", "feature_manifest_v4.json", "feature_manifest_v3.json", "feature_manifest_v2.json"):
            if (fdir / cand).exists():
                manifest_p = fdir / cand
                break
    assert manifest_p is not None and manifest_p.exists(), f"Missing manifest under {FEATURE_V2_FILES['train'].parent}"
    manifest = _load_manifest(manifest_p)
    base_cols = list(manifest["all_cols"])
    nullable_cols = frozenset(manifest["nullable_cols"])
    cat_cols = [c for c in ALL_CATEGORICAL_COLS if c in base_cols]
    num_cols = [c for c in base_cols if c not in ALL_CATEGORICAL_COLS]

    if args.eval_only:
        ckpt_p = HURDLE_MODEL_DIR / "hurdle_moln_best.pt"
        assert ckpt_p.exists(), f"--eval-only requires checkpoint at {ckpt_p}"
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        best_state = ckpt["state_dict"]
        scaler = ckpt["scaler"]
        best_ep = int(ckpt.get("best_epoch", 0))
        model = HurdleMoLNNet(
            n_num=len(num_cols),
            n_mask=len(scaler["nullable_cols"]),
            cat_vocabs=[scaler["cat_vocab"][c] for c in cat_cols],
            d_model=args.d_model,
            n_blocks=args.n_blocks,
            n_components=args.n_components,
        ).to(device)
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        x_va_num, x_va_mask, x_va_cat = load_scaled_tabular_arrays(FEATURE_V2_FILES["val"], scaler)
        snap_va = pq.read_table(SNAPSHOT_V2_FILES["val"], columns=["service_date", "y_delay_min", "y_canceled"])
        y_va_d = np.nan_to_num(snap_va["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0)
        y_va_c = snap_va["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
        va_dates = snap_va["service_date"].to_pandas().astype(str).to_numpy()
        del snap_va
        va_is_reg = pq.read_table(FEATURE_V2_FILES["val"], columns=["is_regional"])["is_regional"].to_numpy(zero_copy_only=False).astype(np.int8)
        print(f"[hurdle_moln][eval-only] Loaded {ckpt_p} (best_epoch={best_ep}); evaluating Val/Test...", flush=True)
    else:
        scaler = compute_train_scaler(FEATURE_V2_FILES["train"], num_cols, nullable_cols, cat_cols)
        x_tr_num, x_tr_mask, x_tr_cat = load_scaled_tabular_arrays(FEATURE_V2_FILES["train"], scaler)
        snap_tr = pq.read_table(SNAPSHOT_V2_FILES["train"], columns=["y_delay_min", "y_canceled"])
        y_tr_d = np.nan_to_num(snap_tr["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0)
        y_tr_c = snap_tr["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
        del snap_tr

        x_va_num, x_va_mask, x_va_cat = load_scaled_tabular_arrays(FEATURE_V2_FILES["val"], scaler)
        snap_va = pq.read_table(SNAPSHOT_V2_FILES["val"], columns=["service_date", "y_delay_min", "y_canceled"])
        y_va_d = np.nan_to_num(snap_va["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0)
        y_va_c = snap_va["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)
        va_dates = snap_va["service_date"].to_pandas().astype(str).to_numpy()
        del snap_va
        va_is_reg = pq.read_table(FEATURE_V2_FILES["val"], columns=["is_regional"])["is_regional"].to_numpy(zero_copy_only=False).astype(np.int8)

        model = HurdleMoLNNet(
            n_num=len(num_cols),
            n_mask=len(scaler["nullable_cols"]),
            cat_vocabs=[scaler["cat_vocab"][c] for c in cat_cols],
            d_model=args.d_model,
            n_blocks=args.n_blocks,
            n_components=args.n_components,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
        n_train = len(x_tr_num)
        steps_per_ep = max(1, math.ceil(n_train / args.batch_size))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * steps_per_ep, eta_min=1e-5)

        md_num_idx, md_mask_idx = resolve_modality_dropout_indices(scaler["num_cols"], scaler["nullable_cols"])
        best_val_crps = float("inf")
        best_state = None
        best_ep = 0
        for ep in range(1, args.epochs + 1):
            model.train()
            perm = rng.permutation(n_train)
            ep_loss = 0.0
            n_b = 0
            for s in range(0, n_train, args.batch_size):
                idx = perm[s : min(n_train, s + args.batch_size)]
                xn = torch.from_numpy(x_tr_num[idx]).to(device, non_blocking=(device.type == "cuda"))
                xm = torch.from_numpy(x_tr_mask[idx]).to(device, non_blocking=(device.type == "cuda"))
                xn, xm = apply_v6_modality_dropout(xn, xm, md_num_idx, md_mask_idx, p=float(args.modality_dropout_p), training=True)
                xc = torch.from_numpy(x_tr_cat[idx]).to(device, non_blocking=(device.type == "cuda"))
                yd = torch.from_numpy(y_tr_d[idx]).to(device, non_blocking=(device.type == "cuda"))
                yc = torch.from_numpy(y_tr_c[idx].astype(np.float32)).to(device, non_blocking=(device.type == "cuda"))
                nc = yc < 0.5
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(xn, xm, xc)
                    crps = hurdle_moln_analytic_crps(out["w0"][nc], out["w_mix"][nc], out["mu"][nc], out["sigma"][nc], yd[nc]).mean()
                    can_bce = F.binary_cross_entropy_with_logits(out["cancel_logit"], yc)
                    loss = crps + 0.5 * can_bce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()
                ep_loss += float(loss.item())
                n_b += 1

            device_synchronize(device)
            preds_va = predict_hurdle_moln(model, x_va_num, x_va_mask, x_va_cat, device)
            val_m = evaluate_continuous_and_20bin_crps(preds_va, y_va_d, y_va_c, is_regional=va_is_reg)
            if val_m["continuous_crps_min"] < best_val_crps:
                best_val_crps = val_m["continuous_crps_min"]
                best_ep = ep
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[hurdle_moln][ep {ep:02d}/{args.epochs}] train_loss={ep_loss/max(1,n_b):.4f} | "
                f"Val contCRPS={val_m['continuous_crps_min']:.5f} 20binCRPS={val_m['projected_20bin_crps_min']:.5f} "
                f"FV={val_m.get('fv_continuous_crps_min', 0):.5f} RV={val_m.get('rv_continuous_crps_min', 0):.5f}",
                flush=True,
            )

        del x_tr_num, x_tr_mask, x_tr_cat, y_tr_d, y_tr_c
        gc.collect()
        device_empty_cache(device)

        assert best_state is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        HURDLE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        HURDLE_PREDS_DIR.mkdir(parents=True, exist_ok=True)

        torch.save({"state_dict": best_state, "scaler": scaler, "best_epoch": best_ep, "args": vars(args)}, HURDLE_MODEL_DIR / "hurdle_moln_best.pt")

    preds_va = predict_hurdle_moln(model, x_va_num, x_va_mask, x_va_cat, device)
    val_crps_metrics = evaluate_continuous_and_20bin_crps(preds_va, y_va_d, y_va_c, is_regional=va_is_reg)
    platt_cal, val_can_metrics = fit_val_cancel_platt(preds_va["cancel_logit"], y_va_c, va_dates)
    with (HURDLE_MODEL_DIR / "cancel_platt.pkl").open("wb") as f:
        pickle.dump(platt_cal, f)

    def _export_split(split_key: str, prefix: str, suffix: str = "") -> tuple[dict[str, np.ndarray], np.ndarray]:
        xn, xm, xc = load_scaled_tabular_arrays(FEATURE_V2_FILES[split_key], scaler, suffix=suffix)
        pr = predict_hurdle_moln(model, xn, xm, xc, device)
        z_raw = np.clip(pr["cancel_logit"], -15.0, 15.0)[:, None].astype(np.float64)
        p_can = np.clip(platt_cal.predict_proba(z_raw)[:, 1], 1e-6, 1.0 - 1e-6)
        d16 = np.clip(pr["delay_logits"], -25.0, 0.0).astype(np.float16)
        c16 = np.clip(_logit_np(p_can), -15.0, 15.0).astype(np.float16)
        np.save(HURDLE_PREDS_DIR / f"{prefix}_delay_logits.npy", d16)
        np.save(HURDLE_PREDS_DIR / f"{prefix}_cancel_logits.npy", c16)
        del xn, xm, xc
        return pr, p_can

    val_pcan = np.clip(platt_cal.predict_proba(np.clip(preds_va["cancel_logit"], -15, 15)[:, None])[:, 1], 1e-6, 1.0 - 1e-6)
    np.save(HURDLE_PREDS_DIR / "val_delay_logits.npy", np.clip(preds_va["delay_logits"], -25, 0).astype(np.float16))
    np.save(HURDLE_PREDS_DIR / "val_cancel_logits.npy", np.clip(_logit_np(val_pcan), -15, 15).astype(np.float16))

    pr_te, pcan_te = _export_split("test", "test")
    pr_ko, pcan_ko = _export_split("knockon_slice_test", "knockon_slice_test")
    pr_trA, pcan_trA = _export_split("transfers_test", "transfers_test_A", suffix="_A")
    pr_trB, pcan_trB = _export_split("transfers_test", "transfers_test_B", suffix="_B")
    pr_sr_arr, pcan_sr_arr = _export_split("sample_routes_test", "sample_routes_test", suffix="_arr")
    pr_sr_dep, pcan_sr_dep = _export_split("sample_routes_test", "sample_routes_test_dep", suffix="_dep")

    eval_ds = load_aligned_eval_datasets(
        snap_dir=SNAPSHOT_V2_FILES["test"].parent,
        feat_dir=FEATURE_V2_FILES["test"].parent,
    )
    te_cont = evaluate_continuous_and_20bin_crps(
        pr_te,
        eval_ds.snapshots_test["y_delay_min"].to_numpy(),
        eval_ds.snapshots_test["y_canceled"].to_numpy(),
    )
    ko_cont = evaluate_continuous_and_20bin_crps(
        pr_ko,
        eval_ds.knockon_test["y_delay_min"].to_numpy(),
        eval_ds.knockon_test["y_canceled"].to_numpy(),
    )

    spec_out = {
        "distribution": "hurdle_shifted_lognormal_mixture",
        "shift_min": DEFAULT_SHIFT_MIN,
        "hurdle_pos_min": DEFAULT_HURDLE_POS,
        "n_components": args.n_components,
        "best_epoch": best_ep,
        "weights_pt": str(HURDLE_MODEL_DIR / "hurdle_moln_best.pt"),
        "val_metrics": {**val_crps_metrics, **val_can_metrics},
        "test_continuous_vs_20bin": te_cont,
        "knockon_continuous_vs_20bin": ko_cont,
    }
    (HURDLE_MODEL_DIR / "moln_rtrp_v2_spec.json").write_text(json.dumps(spec_out, indent=2), encoding="utf-8")

    score_and_save_model(
        name="hurdle_moln",
        test_bundle=make_pmf_bundle(pr_te["pmf"], pcan_te, centers=BIN_CENTERS),
        ko_bundle=make_pmf_bundle(pr_ko["pmf"], pcan_ko, centers=BIN_CENTERS),
        tr_A_bundle=make_pmf_bundle(pr_trA["pmf"], pcan_trA, centers=BIN_CENTERS),
        tr_B_bundle=make_pmf_bundle(pr_trB["pmf"], pcan_trB, centers=BIN_CENTERS),
        sr_bundle=(
            make_pmf_bundle(pr_sr_arr["pmf"], pcan_sr_arr, centers=BIN_CENTERS),
            make_pmf_bundle(pr_sr_dep["pmf"], pcan_sr_dep, centers=BIN_CENTERS),
        ),
        out_path=HURDLE_RESULTS_PATH,
        eval_datasets=eval_ds,
        val_metrics={**val_crps_metrics, **val_can_metrics, "test_continuous_vs_20bin": te_cont, "knockon_continuous_vs_20bin": ko_cont},
        extra_meta={"rtrp_v2_spec": spec_out, "total_seconds": round(time.time() - t_all, 2)},
        baseline_json_path=PHASE2_BASELINES_PATH,
    )
    print(f"[hurdle_moln] Complete in {time.time() - t_all:.1f}s | {te_cont}", flush=True)


if __name__ == "__main__":
    main()
