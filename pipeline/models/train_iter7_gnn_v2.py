"""Overnight Phase D Step 2: Iter 7 Multi-Epoch Het-ST-GATv2 v2 + Exact Discrete Copula Fix.

Trains ``HetSTGATv2(d_model=192, n_heads=6, n_layers=4, d_ff=384, n_prior_extra=9)``
(3,625,941 params) on Apple Silicon MPS over ``data/processed/gnn_cache_v2/`` anchored as a
residual delta over the unbiased 50/50 Iter 5 + Iter 6 priors:
  - Multi-epoch training (Full Jul–Nov 18 + Oct–Nov 18 IRIS-era cosine annealing) with
    AdamW, warmup + cosine decay, gradient clipping, and EMA weight averaging.
  - Composite loss: direct discrete CRPS over BIN_CENTERS + label-smoothed CE + Cancel BCE
    + 16-factor Gaussian Copula NLL on co-occurring node pairs inside each snapshot + light
    residual delta regularization.
  - Best-Val EMA checkpoint selection (minimizing Val CRPS) + strictly-on-Val post-hoc
    regime/horizon blend & temperature scaling + GroupKFold(service_date) cancel calibration.
  - CRITICAL FIX: Exact discrete inverse-CDF sampling on BIN_CENTERS inside Gaussian-Copula
    MC (eliminating the +0.00102 Transfer Brier penalty from piecewise-linear interpolation),
    verified to < 0.0002 Brier parity vs exact discrete convolution when alpha = 0.
  - Strict zero-test-leakage horizon-specific Copula scale alpha(h) tuned exclusively on
    realistic transfer pairs constructed from ``snapshots_val.parquet`` (Nov 19–23), plus
    joint 3-leg itinerary MC verification on Val.
  - Peak CPU RSS <= 18 GiB guardrail (frees train store before test scoring).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import pickle
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.eval_harness import (
    HORIZON_BUCKETS,
    _transfer_slice_metrics,
    compute_bundle_summaries,
    compute_crps_vector,
    ece_10bin,
    roc_auc_score_fast,
)
from pipeline.models.build_gnn_graphs_v2 import (
    CACHE_V2_DIR,
    FEATURE_V2_FILES,
    PRIOR_EXTRA_COLS,
    SNAPSHOT_V2_FILES,
    configure_v2_paths,
)
from pipeline.models.common import (
    BENCH_DIR,
    BIN_CENTERS,
    MODELS_DIR,
    NUM_BINS,
    ROOT,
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
    EDGE_TYPES,
    FINITE_BIN_EDGES,
    HetSTGATv2,
    SplitFeatureStore,
    collate_snapshot_batch,
    device_empty_cache,
    device_synchronize,
    load_scaler_stats,
    predict_split_from_cache,
    prepare_split_feature_store,
    resolve_device,
)
from pipeline.models.train_iter3 import (
    compute_indep_pmf_transfer_probs_fast,
    tune_val_cancel_blend_and_cal,
    verify_edge_type_gradients,
)

ITER7_MODEL_DIR = MODELS_DIR / "iter7"
ITER7_PREDS_DIR = ITER7_MODEL_DIR / "preds"
ITER7_RESULTS_PATH = BENCH_DIR / "iter7_results.json"

COPULA_HORIZON_NAMES = ("le30m", "30_75m", "75_135m", "gt135m")
COPULA_ALPHA_GRID = (0.0, 0.15, 0.25, 0.40, 0.55, 0.70, 0.85, 1.0)
MIN_FREE_BYTES = 10 * 1024**3


def _peak_rss_gib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024**3)
    return float(rss) / (1024**2)


def check_disk_budget() -> float:
    free = shutil.disk_usage(ROOT).free
    free_gib = free / (1024**3)
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f"Free disk {free_gib:.2f} GiB < 10 GiB minimum budget")
    return free_gib


def get_device(device_arg: str = "auto") -> torch.device:
    return resolve_device(device_arg)


def _logit_np(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=1, keepdims=True)
    xs = x - m
    return xs - np.log(np.sum(np.exp(xs), axis=1, keepdims=True))


def _apply_cancel_calibrator(p_raw: np.ndarray, method: str, calibrator: Any) -> np.ndarray:
    if method == "platt" and calibrator is not None:
        return np.clip(calibrator.predict_proba(_logit_np(p_raw)[:, None])[:, 1], 1e-6, 1.0 - 1e-6)
    if method == "isotonic" and calibrator is not None:
        return np.clip(calibrator.predict(p_raw), 1e-6, 1.0 - 1e-6)
    return np.clip(p_raw, 1e-6, 1.0 - 1e-6)


def copula_horizon_bucket_indices(h_arr_min: np.ndarray) -> np.ndarray:
    """Map horizon in minutes to 0: <=30m, 1: (30,75], 2: (75,135], 3: >135m."""
    h = np.nan_to_num(np.asarray(h_arr_min, dtype=np.float32), nan=60.0)
    b = np.full(len(h), 3, dtype=np.int8)
    b[h <= 135.0] = 2
    b[h <= 75.0] = 1
    b[h <= 30.0] = 0
    return b


def scale_factor_L_by_horizon(
    L: np.ndarray,
    h_arr_min: np.ndarray,
    alpha_by_h: dict[str, float],
    max_norm: float = 0.98,
) -> np.ndarray:
    """Scale per-node 16-dim factor loadings by sqrt(alpha(h)) and project onto ||L||_2 <= max_norm."""
    L_arr = np.asarray(L, dtype=np.float32).copy()
    hb = copula_horizon_bucket_indices(h_arr_min)
    scales = np.array([math.sqrt(max(0.0, float(alpha_by_h[name]))) for name in COPULA_HORIZON_NAMES], dtype=np.float32)
    L_arr *= scales[hb][:, None]
    norms = np.linalg.norm(L_arr, axis=-1, keepdims=True)
    proj = np.where(norms > max_norm, max_norm / np.maximum(norms, 1e-8), 1.0).astype(np.float32)
    return (L_arr * proj).astype(np.float32)


# ---------------------------------------------------------------------------
# Feature Store Loader for gnn_cache_v2 (with 50/50 Iter 5+6 Priors & Extra)
# ---------------------------------------------------------------------------


def load_v2_store_with_priors(
    split_name: str,
    scaler: dict[str, Any],
    prior_prefix: str,
    suffix: str = "",
    include_targets: bool = False,
    cache_dir: Path = CACHE_V2_DIR,
) -> SplitFeatureStore:
    priors_dir = cache_dir / "priors"
    n_rows = pq.ParquetFile(FEATURE_V2_FILES[split_name]).metadata.num_rows
    p_delay = np.load(priors_dir / f"{prior_prefix}_prior_delay_logits.npy", mmap_mode="r")
    p_cancel = np.load(priors_dir / f"{prior_prefix}_prior_cancel_logit.npy", mmap_mode="r")
    p_extra = np.load(priors_dir / f"{prior_prefix}_prior_extra.npy", mmap_mode="r")
    assert p_delay.shape == (n_rows, NUM_BINS), f"{prior_prefix} prior_delay shape {p_delay.shape} != {(n_rows, NUM_BINS)}"
    assert p_cancel.shape == (n_rows,), f"{prior_prefix} prior_cancel shape {p_cancel.shape} != {(n_rows,)}"
    assert p_extra.shape == (n_rows, len(PRIOR_EXTRA_COLS)), f"{prior_prefix} prior_extra shape {p_extra.shape}"
    store = prepare_split_feature_store(
        split_name=split_name,
        scaler=scaler,
        suffix=suffix,
        prior_logits=p_delay,
        prior_logit_cancel=p_cancel,
        prior_extra=p_extra,
        include_targets=include_targets,
        feature_files=FEATURE_V2_FILES,
        snapshot_files=SNAPSHOT_V2_FILES,
    )
    del p_delay, p_cancel, p_extra

    # Guard against out-of-distribution horizon extrapolation (>210m in transfers_B / sample_routes):
    # Train/Val/Test/KO strictly satisfy 5 <= h_arr_min <= 210 and h_over_210 == 0 (scaler std=1e-4).
    num_cols = list(scaler["num_cols"])
    means = scaler["mean"].numpy()
    stds = scaler["std"].numpy()
    if "h_over_210" in num_cols:
        store.x_num[:, num_cols.index("h_over_210")] = 0.0
    if "h_arr_min" in num_cols:
        idx = num_cols.index("h_arr_min")
        store.x_num[:, idx].clamp_(max=float((210.0 - means[idx]) / stds[idx]))
    if "sqrt_h_arr_min" in num_cols:
        idx = num_cols.index("sqrt_h_arr_min")
        store.x_num[:, idx].clamp_(max=float((math.sqrt(210.0) - means[idx]) / stds[idx]))
    for log_col in ("h_arr_log1p", "log1p_h_arr_min"):
        if log_col in num_cols:
            idx = num_cols.index(log_col)
            store.x_num[:, idx].clamp_(max=float((math.log1p(210.0) - means[idx]) / stds[idx]))
    store.h_arr_min.clamp_(max=210.0)

    gc.collect()
    return store


# ---------------------------------------------------------------------------
# Composite Loss + EMA Weight Averager
# ---------------------------------------------------------------------------


class CompositeGNNv2Loss(nn.Module):
    """Direct discrete CRPS (BIN_CENTERS) + label-smoothed CE + Cancel BCE + 16-factor Gaussian-Copula NLL."""

    def __init__(
        self,
        ce_weight: float = 0.30,
        crps_weight: float = 0.70,
        label_smoothing: float = 0.02,
        cancel_weight: float = 0.40,
        copula_weight: float = 0.15,
        variogram_weight: float = 0.0,
        transfer_brier_weight: float = 0.0,
        delta_reg_weight: float = 5e-4,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.crps_weight = crps_weight
        self.label_smoothing = label_smoothing
        self.cancel_weight = cancel_weight
        self.copula_weight = copula_weight
        self.variogram_weight = variogram_weight
        self.transfer_brier_weight = transfer_brier_weight
        self.delta_reg_weight = delta_reg_weight

        centers = torch.tensor(BIN_CENTERS, dtype=torch.float32)
        diff_mat = torch.abs(centers[:, None] - centers[None, :])
        edges = torch.tensor(FINITE_BIN_EDGES, dtype=torch.float32)
        slacks = torch.tensor([0.0, 3.0, 6.0, 10.0], dtype=torch.float32)
        self.register_buffer("bin_centers", centers)
        self.register_buffer("diff_mat", diff_mat)
        self.register_buffer("bin_edges", edges)
        self.register_buffer("transfer_slacks", slacks)

    def _invert_pmf_cdf(
        self,
        probs: torch.Tensor,
        cdf_lo: torch.Tensor,
        cdf_hi: torch.Tensor,
        u: torch.Tensor,
    ) -> torch.Tensor:
        """Piecewise-linear differentiable inversion of 20-bin PMF CDF for quantiles U [P, M]."""
        b = torch.sum(u.unsqueeze(-1) >= cdf_hi.unsqueeze(1), dim=-1).clamp(0, NUM_BINS - 1)
        lo_c = cdf_lo.gather(1, b)
        p_b = probs.gather(1, b).clamp_min(1e-6)
        e_lo = self.bin_edges[:-1][b]
        e_hi = self.bin_edges[1:][b]
        frac = ((u - lo_c) / p_b).clamp(0.0, 1.0)
        return e_lo + frac * (e_hi - e_lo)

    def forward(
        self,
        out: dict[str, torch.Tensor],
        y_delay: torch.Tensor,
        y_bin: torch.Tensor,
        y_canceled: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
        pair_index: torch.Tensor | None = None,
        training: bool = True,
    ) -> dict[str, torch.Tensor]:
        logits = out["logits"]
        logit_cancel = out["logit_cancel"]
        delta_logits = out["delta_logits"]
        delta_logit_cancel = out["delta_logit_cancel"]
        L = out["L"]
        dev = logits.device

        if sample_weight is None:
            w = torch.ones_like(y_canceled, dtype=torch.float32)
        else:
            w = sample_weight.float()
        w_all = w / (w.mean() + 1e-6)

        loss_cancel = (
            F.binary_cross_entropy_with_logits(logit_cancel, y_canceled.float(), reduction="none") * w_all
        ).mean()

        nc_mask = y_canceled < 0.5
        probs = F.softmax(logits, dim=-1)
        if torch.any(nc_mask):
            logits_nc = logits[nc_mask]
            probs_nc = probs[nc_mask]
            y_b_nc = y_bin[nc_mask].long()
            y_d_nc = y_delay[nc_mask].float()
            w_nc = w[nc_mask]
            w_nc = w_nc / (w_nc.mean() + 1e-6)

            ce_vec = F.cross_entropy(
                logits_nc,
                y_b_nc,
                label_smoothing=self.label_smoothing,
                reduction="none",
            )
            loss_ce = (ce_vec * w_nc).mean()

            term1 = (probs_nc * torch.abs(self.bin_centers[None, :] - y_d_nc[:, None])).sum(dim=-1)
            spread = 0.5 * ((probs_nc @ self.diff_mat) * probs_nc).sum(dim=-1)
            crps_vec = (term1 - spread).clamp_min(0.0)
            loss_crps = (crps_vec * w_nc).mean()

            loss_delay = self.ce_weight * loss_ce + self.crps_weight * loss_crps
        else:
            loss_ce = torch.zeros((), device=dev)
            loss_crps = torch.zeros((), device=dev)
            loss_delay = torch.zeros((), device=dev)

        loss_copula = torch.zeros((), device=dev)
        loss_vario = torch.zeros((), device=dev)
        loss_tr_brier = torch.zeros((), device=dev)
        n_valid_pairs = 0
        if pair_index is not None and pair_index.shape[1] > 0:
            p_src = pair_index[0]
            p_dst = pair_index[1]
            valid_p = (y_canceled[p_src] < 0.5) & (y_canceled[p_dst] < 0.5)
            if torch.any(valid_p):
                p_src = p_src[valid_p]
                p_dst = p_dst[valid_p]
                n_valid_pairs = int(p_src.shape[0])

                probs_det = probs.detach()
                cdf = torch.cumsum(probs_det, dim=-1)
                cdf[:, -1] = 1.0
                cdf_lo = torch.cat([torch.zeros_like(cdf[:, :1]), cdf[:, :-1]], dim=-1)
                b_all = y_bin.long().clamp(0, NUM_BINS - 1)
                lo = cdf_lo.gather(1, b_all.unsqueeze(1)).squeeze(1)
                hi = cdf.gather(1, b_all.unsqueeze(1)).squeeze(1)
                eps_pit = torch.rand_like(lo) if training else torch.full_like(lo, 0.5)
                u_pit = (lo + eps_pit * (hi - lo)).clamp(1e-4, 1.0 - 1e-4)
                z_pit = math.sqrt(2.0) * torch.erfinv(2.0 * u_pit - 1.0)

                z1 = z_pit[p_src]
                z2 = z_pit[p_dst]
                rho = (L[p_src] * L[p_dst]).sum(dim=-1).clamp(-0.95, 0.95)
                one_m_r2 = (1.0 - rho * rho).clamp_min(1e-4)
                loss_copula = (
                    0.5 * torch.log(one_m_r2)
                    + (rho * rho * (z1 * z1 + z2 * z2) - 2.0 * rho * z1 * z2) / (2.0 * one_m_r2)
                ).mean()

                if self.variogram_weight > 0.0 or self.transfer_brier_weight > 0.0:
                    max_p = 4096
                    if n_valid_pairs > max_p:
                        sel = torch.randperm(n_valid_pairs, device=dev)[:max_p]
                        v_src, v_dst, v_rho, v_omr2 = p_src[sel], p_dst[sel], rho[sel], one_m_r2[sel]
                    else:
                        v_src, v_dst, v_rho, v_omr2 = p_src, p_dst, rho, one_m_r2
                    nv = int(v_src.shape[0])
                    m_s = 16
                    xi1 = torch.randn((nv, m_s), device=dev)
                    xi2 = torch.randn((nv, m_s), device=dev)
                    Z1 = xi1
                    Z2 = v_rho.unsqueeze(1) * xi1 + torch.sqrt(v_omr2).unsqueeze(1) * xi2
                    inv_s2 = 1.0 / math.sqrt(2.0)
                    U1 = (0.5 * (1.0 + torch.erf(Z1 * inv_s2))).clamp(1e-5, 1.0 - 1e-5)
                    U2 = (0.5 * (1.0 + torch.erf(Z2 * inv_s2))).clamp(1e-5, 1.0 - 1e-5)
                    # Smoothed piecewise-linear CDF inversion matching HetSTGATLoss._invert_pmf_cdf
                    probs_v = 0.99 * probs_det + (0.01 / NUM_BINS)
                    cdf_v = torch.cumsum(probs_v, dim=-1)
                    cdf_v[:, -1] = 1.0
                    cdf_v_lo = torch.cat([torch.zeros_like(cdf_v[:, :1]), cdf_v[:, :-1]], dim=-1)
                    Y1 = self._invert_pmf_cdf(probs_v[v_src], cdf_v_lo[v_src], cdf_v[v_src], U1)
                    Y2 = self._invert_pmf_cdf(probs_v[v_dst], cdf_v_lo[v_dst], cdf_v[v_dst], U2)
                    if self.variogram_weight > 0.0:
                        pred_v = torch.sqrt(torch.abs(Y1 - Y2) + 1e-4).mean(dim=-1)
                        emp_v = torch.sqrt(torch.abs(y_delay[v_src].clamp(-15.0, 240.0) - y_delay[v_dst].clamp(-15.0, 240.0)) + 1e-4)
                        loss_vario = F.mse_loss(pred_v, emp_v)
                    if self.transfer_brier_weight > 0.0:
                        yd_emp = y_delay[v_dst].clamp(-15.0, 240.0) - y_delay[v_src].clamp(-15.0, 240.0)
                        sl = self.transfer_slacks.view(1, 1, -1)
                        p_sim = torch.sigmoid(((Y2 - Y1).unsqueeze(-1) + sl) / 1.5).mean(dim=1)
                        y_emp = ((yd_emp.unsqueeze(-1) + self.transfer_slacks.view(1, -1)) >= 0.0).float()
                        loss_tr_brier = F.mse_loss(p_sim, y_emp)

        loss_reg = self.delta_reg_weight * (
            (delta_logits * delta_logits).mean() + (delta_logit_cancel * delta_logit_cancel).mean()
        )
        total = (
            loss_delay
            + self.cancel_weight * loss_cancel
            + self.copula_weight * loss_copula
            + self.variogram_weight * loss_vario
            + self.transfer_brier_weight * loss_tr_brier
            + loss_reg
        )
        return {
            "loss": total,
            "loss_delay": loss_delay.detach(),
            "loss_ce": loss_ce.detach(),
            "loss_crps": loss_crps.detach(),
            "loss_cancel": loss_cancel.detach(),
            "loss_copula": loss_copula.detach(),
            "loss_vario": loss_vario.detach(),
            "loss_tr_brier": loss_tr_brier.detach(),
            "loss_reg": loss_reg.detach(),
            "n_valid_pairs": torch.tensor(n_valid_pairs, device=dev),
        }


class ModelEMA:
    """Exponential Moving Average of model parameters with warmup decay."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }
        self._backup: dict[str, torch.Tensor] | None = None

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        one_m_d = 1.0 - d
        msd = model.state_dict()
        for k, v in msd.items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=one_m_d)
            else:
                self.shadow[k].copy_(v.detach())

    def apply_shadow(self, model: nn.Module) -> None:
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)

    def restore(self, model: nn.Module) -> None:
        if self._backup is not None:
            model.load_state_dict(self._backup, strict=True)
            self._backup = None

    def state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}


# ---------------------------------------------------------------------------
# CRITICAL FIX: Exact Discrete Inverse-CDF Copula MC on BIN_CENTERS
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_discrete_copula_transfer_probs_mc(
    pmf_a: np.ndarray,
    p_can_a: np.ndarray,
    L_a: np.ndarray,
    pmf_b: np.ndarray,
    p_can_b: np.ndarray,
    L_b: np.ndarray,
    sched_buf_min: np.ndarray,
    min_transfer_min: np.ndarray,
    device: torch.device | str = "mps",
    n_draws: int = 4000,
    chunk_size: int = 8192,
    seed: int = 42,
    rho_override: float | None = None,
) -> np.ndarray:
    """Vectorized Gaussian-Copula Factor MC with EXACT discrete inverse-CDF onto BIN_CENTERS.

    Eliminates piecewise-linear within-bin smearing so alpha=0 converges to exact discrete convolution.
    """
    assert n_draws >= 2 and n_draws % 2 == 0, "n_draws must be even for antithetic variates"
    n = len(sched_buf_min)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    half_m = n_draws // 2
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    bin_centers = torch.tensor(BIN_CENTERS, dtype=torch.float32, device=dev)

    out_p = np.empty(n, dtype=np.float64)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        bs = e - s

        pa = torch.from_numpy(np.array(pmf_a[s:e], dtype=np.float32, copy=True)).to(dev).clamp_min(0.0)
        pb = torch.from_numpy(np.array(pmf_b[s:e], dtype=np.float32, copy=True)).to(dev).clamp_min(0.0)
        pa = pa / pa.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pb = pb / pb.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        pca = torch.from_numpy(np.array(p_can_a[s:e], dtype=np.float32, copy=True)).to(dev).clamp(0.0, 1.0 - 1e-6)
        pcb = torch.from_numpy(np.array(p_can_b[s:e], dtype=np.float32, copy=True)).to(dev).clamp(0.0, 1.0 - 1e-6)
        surv_a_thr = (1.0 - pca).unsqueeze(1)
        surv_b_thr = (1.0 - pcb).unsqueeze(1)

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
        cdf_b = torch.cumsum(pb, dim=-1)
        cdf_b[:, -1] = 1.0

        ba = torch.searchsorted(cdf_a, ud1, right=False).clamp(0, NUM_BINS - 1)
        bb = torch.searchsorted(cdf_b, ud2, right=False).clamp(0, NUM_BINS - 1)

        da = bin_centers[ba]
        db = bin_centers[bb]

        buf_t = torch.from_numpy(np.array(sched_buf_min[s:e], dtype=np.float32, copy=True)).to(dev).unsqueeze(1)
        mtr_t = torch.from_numpy(np.array(min_transfer_min[s:e], dtype=np.float32, copy=True)).to(dev).unsqueeze(1)
        caught = surv & ((buf_t + db - da) >= mtr_t)
        out_p[s:e] = caught.float().mean(dim=1).cpu().numpy()
        del pa, pb, pca, pcb, surv_a_thr, surv_b_thr, rho, omr2_sqrt, rho_col, z1_half, eps_half, z2_half, z1, z2, u1, u2, surv, ud1, ud2, cdf_a, cdf_b, ba, bb, da, db, buf_t, mtr_t, caught

    device_empty_cache(dev)
    return np.clip(out_p, 0.0, 1.0)


@torch.no_grad()
def evaluate_sample_routes_discrete_copula(
    sr_df: Any,
    pmf_arr: np.ndarray,
    p_can_arr: np.ndarray,
    L_arr: np.ndarray,
    pmf_dep: np.ndarray,
    p_can_dep: np.ndarray,
    L_dep: np.ndarray,
    device: torch.device | str = "mps",
    n_draws: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate 16-factor joint scenario MC across itineraries using EXACT discrete BIN_CENTERS inverse-CDF."""
    dev = torch.device(device)
    n_rows = len(sr_df)
    has_tr = sr_df["transfer_sched_buf_min"].notna().to_numpy()
    idx_a = np.where(has_tr)[0]
    idx_b = idx_a + 1
    assert np.all(sr_df["itinerary_id"].to_numpy()[idx_a] == sr_df["itinerary_id"].to_numpy()[idx_b])

    buf_tr = sr_df["transfer_sched_buf_min"].to_numpy(dtype=np.float32)[idx_a]
    mtr_tr = np.full(len(idx_a), 6.0, dtype=np.float32)

    p_leg_catch = np.ones(n_rows, dtype=np.float64)
    if len(idx_a) > 0:
        p_leg_catch[idx_a] = compute_discrete_copula_transfer_probs_mc(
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

    half_m = n_draws // 2
    factor_dim = int(L_arr.shape[1])
    gen = torch.Generator(device=dev).manual_seed(seed + 7)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    bin_centers = torch.tensor(BIN_CENTERS, dtype=torch.float32, device=dev)

    def _sim_endpoints(
        pmf_np: np.ndarray, pcan_np: np.ndarray, L_np: np.ndarray, f_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        b = torch.searchsorted(cdf, ud, right=False).clamp(0, NUM_BINS - 1)
        d = bin_centers[b]
        return surv, d

    f_half = torch.randn((factor_dim, half_m), dtype=torch.float32, device=dev, generator=gen)
    f_all = torch.cat([f_half, -f_half], dim=1)

    surv_arr_tr, d_arr_tr = _sim_endpoints(pmf_arr[idx_a], p_can_arr[idx_a], L_arr[idx_a], f_all)
    surv_dep_tr, d_dep_tr = _sim_endpoints(pmf_dep[idx_b], p_can_dep[idx_b], L_dep[idx_b], f_all)
    buf_t = torch.from_numpy(np.array(buf_tr, dtype=np.float32, copy=True)).to(dev).unsqueeze(1)
    mtr_t = torch.from_numpy(np.array(mtr_tr, dtype=np.float32, copy=True)).to(dev).unsqueeze(1)
    caught_tr_draws = (surv_arr_tr & surv_dep_tr & ((buf_t + d_dep_tr - d_arr_tr) >= mtr_t)).cpu().numpy()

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
# Strictly-on-Val Transfer Pair & 3-Leg Itinerary Builders + alpha(h) Tuning
# ---------------------------------------------------------------------------


def build_val_transfer_pairs_from_snapshots(
    val_snap_path: Path = SNAPSHOT_V2_FILES["val"],
    min_buf_min: float = 4.0,
    max_buf_min: float = 35.0,
    min_transfer_min: float = 6.0,
    max_pairs_per_bucket: int = 50_000,
) -> dict[str, np.ndarray]:
    """Build realistic transfer pairs strictly from snapshots_val.parquet (Nov 19–23).

    Joins (A, B) at the same (station_key, t_now_utc) with sched_dep_B - sched_arr_A in [4m, 35m],
    balanced across the 4 horizon buckets {<=30m, 30..75m, 75..135m, >135m}.
    """
    con = duckdb.connect(config={"memory_limit": "2GB", "threads": "4"})
    try:
        df = con.execute(
            f"""
            WITH v AS (
                SELECT
                    CAST(file_row_number AS BIGINT) AS r_idx,
                    id,
                    t_now_utc,
                    station_key,
                    ride_instance_id,
                    h_arr_min,
                    t_sched_arr_utc,
                    t_sched_dep_utc,
                    d_ris,
                    is_canceled_ris,
                    y_delay_min,
                    y_canceled
                FROM read_parquet('{val_snap_path}', file_row_number=true)
                WHERE station_key IS NOT NULL AND station_key != ''
            ),
            raw_pairs AS (
                SELECT
                    a.r_idx AS u_row,
                    b.r_idx AS v_row,
                    CAST(a.h_arr_min AS FLOAT) AS h_arr_A,
                    CAST(b.h_arr_min AS FLOAT) AS h_arr_B,
                    CAST(EXTRACT(EPOCH FROM (b.t_sched_dep_utc - a.t_sched_arr_utc)) / 60.0 AS FLOAT) AS sched_buf,
                    CAST(CASE WHEN a.is_canceled_ris = 0 AND b.is_canceled_ris = 0
                               AND (EXTRACT(EPOCH FROM (b.t_sched_dep_utc - a.t_sched_arr_utc)) / 60.0
                                    + COALESCE(b.d_ris, 0.0) - COALESCE(a.d_ris, 0.0)) >= {min_transfer_min}
                              THEN 1 ELSE 0 END AS TINYINT) AS ris_caught,
                    CAST(CASE WHEN a.y_canceled = 0 AND b.y_canceled = 0
                               AND (EXTRACT(EPOCH FROM (b.t_sched_dep_utc - a.t_sched_arr_utc)) / 60.0
                                    + COALESCE(b.y_delay_min, 0.0) - COALESCE(a.y_delay_min, 0.0)) >= {min_transfer_min}
                              THEN 1 ELSE 0 END AS TINYINT) AS caught,
                    CASE
                        WHEN a.h_arr_min <= 30.0 THEN 0
                        WHEN a.h_arr_min <= 75.0 THEN 1
                        WHEN a.h_arr_min <= 135.0 THEN 2
                        ELSE 3
                    END AS hb_idx,
                    abs(hash(a.id || '#' || b.id || '#' || CAST(a.t_now_utc AS VARCHAR))) AS hkey
                FROM v a
                JOIN v b
                  ON a.t_now_utc = b.t_now_utc
                 AND a.station_key = b.station_key
                 AND a.ride_instance_id != b.ride_instance_id
                 AND a.t_sched_arr_utc IS NOT NULL
                 AND b.t_sched_dep_utc IS NOT NULL
                 AND EXTRACT(EPOCH FROM (b.t_sched_dep_utc - a.t_sched_arr_utc)) / 60.0
                     BETWEEN {min_buf_min} AND {max_buf_min}
            )
            SELECT u_row, v_row, h_arr_A, h_arr_B, sched_buf, ris_caught, caught, hb_idx
            FROM raw_pairs
            QUALIFY ROW_NUMBER() OVER (PARTITION BY hb_idx ORDER BY hkey) <= {max_pairs_per_bucket}
            ORDER BY hb_idx, u_row, v_row
            """
        ).df()
    finally:
        con.close()

    return {
        "u_row": df["u_row"].to_numpy(dtype=np.int64),
        "v_row": df["v_row"].to_numpy(dtype=np.int64),
        "h_arr_A": df["h_arr_A"].to_numpy(dtype=np.float32),
        "h_arr_B": df["h_arr_B"].to_numpy(dtype=np.float32),
        "sched_buf": df["sched_buf"].to_numpy(dtype=np.float32),
        "min_tr": np.full(len(df), min_transfer_min, dtype=np.float32),
        "ris_caught": df["ris_caught"].to_numpy(dtype=np.float64),
        "caught": df["caught"].to_numpy(dtype=np.float64),
        "hb_idx": df["hb_idx"].to_numpy(dtype=np.int8),
    }


def build_val_multileg_chains_from_snapshots(
    val_snap_path: Path = SNAPSHOT_V2_FILES["val"],
    min_transfer_min: float = 6.0,
    max_chains: int = 4000,
) -> dict[str, np.ndarray]:
    """Construct realistic 3-leg (2-transfer) chains strictly from snapshots_val.parquet (Nov 19–23)."""
    con = duckdb.connect(config={"memory_limit": "2GB", "threads": "4"})
    try:
        df = con.execute(
            f"""
            WITH v AS (
                SELECT
                    CAST(file_row_number AS BIGINT) AS r_idx,
                    id,
                    t_now_utc,
                    ride_instance_id,
                    stop_seq,
                    station_key,
                    t_sched_arr_utc,
                    t_sched_dep_utc,
                    y_delay_min,
                    y_canceled
                FROM read_parquet('{val_snap_path}', file_row_number=true)
                WHERE station_key IS NOT NULL AND station_key != ''
            ),
            leg2_pairs AS (
                SELECT
                    d.t_now_utc,
                    d.ride_instance_id,
                    d.r_idx AS l2_dep_row,
                    d.station_key AS hub1,
                    d.t_sched_dep_utc AS l2_dep_utc,
                    d.y_delay_min AS l2_dep_del,
                    d.y_canceled AS l2_dep_can,
                    a.r_idx AS l2_arr_row,
                    a.station_key AS hub2,
                    a.t_sched_arr_utc AS l2_arr_utc,
                    a.y_delay_min AS l2_arr_del,
                    a.y_canceled AS l2_arr_can
                FROM v d
                JOIN v a
                  ON d.t_now_utc = a.t_now_utc
                 AND d.ride_instance_id = a.ride_instance_id
                 AND d.stop_seq < a.stop_seq
                WHERE d.t_sched_dep_utc IS NOT NULL
                  AND a.t_sched_arr_utc IS NOT NULL
                QUALIFY ROW_NUMBER() OVER (PARTITION BY d.t_now_utc, d.ride_instance_id, d.stop_seq ORDER BY a.stop_seq) = 1
            )
            SELECT
                l1.r_idx AS l1_arr_row,
                l2.l2_dep_row,
                l2.l2_arr_row,
                l3.r_idx AS l3_dep_row,
                CAST(EXTRACT(EPOCH FROM (l2.l2_dep_utc - l1.t_sched_arr_utc)) / 60.0 AS FLOAT) AS buf12,
                CAST(EXTRACT(EPOCH FROM (l3.t_sched_dep_utc - l2.l2_arr_utc)) / 60.0 AS FLOAT) AS buf23,
                CAST(CASE WHEN l1.y_canceled = 0 AND l2.l2_dep_can = 0
                           AND (EXTRACT(EPOCH FROM (l2.l2_dep_utc - l1.t_sched_arr_utc)) / 60.0
                                + COALESCE(l2.l2_dep_del, 0.0) - COALESCE(l1.y_delay_min, 0.0)) >= {min_transfer_min}
                          THEN 1 ELSE 0 END AS TINYINT) AS c12,
                CAST(CASE WHEN l2.l2_arr_can = 0 AND l3.y_canceled = 0
                           AND (EXTRACT(EPOCH FROM (l3.t_sched_dep_utc - l2.l2_arr_utc)) / 60.0
                                + COALESCE(l3.y_delay_min, 0.0) - COALESCE(l2.l2_arr_del, 0.0)) >= {min_transfer_min}
                          THEN 1 ELSE 0 END AS TINYINT) AS c23
            FROM v l1
            JOIN leg2_pairs l2
              ON l1.t_now_utc = l2.t_now_utc
             AND l1.station_key = l2.hub1
             AND l1.ride_instance_id != l2.ride_instance_id
             AND l1.t_sched_arr_utc IS NOT NULL
             AND EXTRACT(EPOCH FROM (l2.l2_dep_utc - l1.t_sched_arr_utc)) / 60.0 BETWEEN 6.0 AND 35.0
            JOIN v l3
              ON l2.t_now_utc = l3.t_now_utc
             AND l2.hub2 = l3.station_key
             AND l2.ride_instance_id != l3.ride_instance_id
             AND l3.t_sched_dep_utc IS NOT NULL
             AND EXTRACT(EPOCH FROM (l3.t_sched_dep_utc - l2.l2_arr_utc)) / 60.0 BETWEEN 6.0 AND 35.0
            ORDER BY abs(hash(l1.id || '#' || l3.id || '#' || CAST(l1.t_now_utc AS VARCHAR)))
            LIMIT {max_chains}
            """
        ).df()
    finally:
        con.close()

    c12 = df["c12"].to_numpy(dtype=np.int8)
    c23 = df["c23"].to_numpy(dtype=np.int8)
    missed = ((c12 == 0) | (c23 == 0)).astype(np.float64)
    return {
        "l1_arr_row": df["l1_arr_row"].to_numpy(dtype=np.int64),
        "l2_dep_row": df["l2_dep_row"].to_numpy(dtype=np.int64),
        "l2_arr_row": df["l2_arr_row"].to_numpy(dtype=np.int64),
        "l3_dep_row": df["l3_dep_row"].to_numpy(dtype=np.int64),
        "buf12": df["buf12"].to_numpy(dtype=np.float32),
        "buf23": df["buf23"].to_numpy(dtype=np.float32),
        "min_tr": np.full(len(df), min_transfer_min, dtype=np.float32),
        "missed": missed,
    }


@torch.no_grad()
def evaluate_val_multileg_joint_mc(
    chains: dict[str, np.ndarray],
    pmf_val: np.ndarray,
    pcan_val: np.ndarray,
    L_val_scaled: np.ndarray,
    device: torch.device | str = "mps",
    n_draws: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify joint 16-factor MC Brier/AUC vs independent product on 3-leg Val chains."""
    n = len(chains["missed"])
    if n == 0:
        return {"n_chains": 0}
    r1a = chains["l1_arr_row"]
    r2d = chains["l2_dep_row"]
    r2a = chains["l2_arr_row"]
    r3d = chains["l3_dep_row"]
    b12 = chains["buf12"]
    b23 = chains["buf23"]
    mtr = chains["min_tr"]
    yt = chains["missed"]

    p12_ind = compute_indep_pmf_transfer_probs_fast(pmf_val[r1a], pcan_val[r1a], pmf_val[r2d], pcan_val[r2d], b12, mtr)
    p23_ind = compute_indep_pmf_transfer_probs_fast(pmf_val[r2a], pcan_val[r2a], pmf_val[r3d], pcan_val[r3d], b23, mtr)
    miss_ind = 1.0 - p12_ind * p23_ind

    dev = torch.device(device)
    half_m = n_draws // 2
    factor_dim = int(L_val_scaled.shape[1])
    gen = torch.Generator(device=dev).manual_seed(seed + 19)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    bin_centers = torch.tensor(BIN_CENTERS, dtype=torch.float32, device=dev)

    f_half = torch.randn((factor_dim, half_m), dtype=torch.float32, device=dev, generator=gen)
    f_all = torch.cat([f_half, -f_half], dim=1)

    def _sim(rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        lt = torch.from_numpy(np.asarray(L_val_scaled[rows], dtype=np.float32)).to(dev)
        pt = torch.from_numpy(np.asarray(pmf_val[rows], dtype=np.float32)).to(dev).clamp_min(0.0)
        pt = pt / pt.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pct = torch.from_numpy(np.asarray(pcan_val[rows], dtype=np.float32)).to(dev).clamp(0.0, 1.0 - 1e-6)
        surv_thr = (1.0 - pct).unsqueeze(1)
        l_sq = (lt * lt).sum(dim=-1, keepdim=True).clamp(max=0.98 * 0.98)
        idio_std = torch.sqrt((1.0 - l_sq).clamp_min(1e-4))
        eps_half = torch.randn((len(rows), half_m), dtype=torch.float32, device=dev, generator=gen)
        eps = torch.cat([eps_half, -eps_half], dim=1)
        z = (lt @ f_all) + idio_std * eps
        u = (0.5 * (1.0 + torch.erf(z * inv_sqrt2))).clamp(1e-6, 1.0 - 1e-6)
        surv = u < surv_thr
        ud = (u / surv_thr.clamp_min(1e-6)).clamp(1e-6, 1.0 - 1e-6)
        cdf = torch.cumsum(pt, dim=-1)
        cdf[:, -1] = 1.0
        b = torch.searchsorted(cdf, ud, right=False).clamp(0, NUM_BINS - 1)
        return surv, bin_centers[b]

    s1a, d1a = _sim(r1a)
    s2d, d2d = _sim(r2d)
    s2a, d2a = _sim(r2a)
    s3d, d3d = _sim(r3d)
    b12_t = torch.from_numpy(np.array(b12, dtype=np.float32, copy=True)).to(dev).unsqueeze(1)
    b23_t = torch.from_numpy(np.array(b23, dtype=np.float32, copy=True)).to(dev).unsqueeze(1)
    mtr_t = torch.from_numpy(np.array(mtr, dtype=np.float32, copy=True)).to(dev).unsqueeze(1)

    ok12 = s1a & s2d & ((b12_t + d2d - d1a) >= mtr_t)
    ok23 = s2a & s3d & ((b23_t + d3d - d2a) >= mtr_t)
    miss_joint = 1.0 - (ok12 & ok23).float().mean(dim=1).cpu().numpy()

    return {
        "n_chains": int(n),
        "actual_miss_rate": round(float(yt.mean()), 4),
        "indep_brier": round(float(np.mean((miss_ind - yt) ** 2)), 6),
        "indep_auc": round(roc_auc_score_fast(yt, miss_ind), 5),
        "joint_mc_brier": round(float(np.mean((miss_joint - yt) ** 2)), 6),
        "joint_mc_auc": round(roc_auc_score_fast(yt, miss_joint), 5),
    }


def tune_horizon_copula_alpha_on_val(
    val_pmf: np.ndarray,
    val_pcan: np.ndarray,
    val_L: np.ndarray,
    val_tr_pairs: dict[str, np.ndarray],
    device: torch.device | str = "mps",
    n_draws: int = 4000,
    seed: int = 42,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Tune horizon-specific alpha(h) strictly on Val transfers + verify alpha=0 exact convolution parity."""
    u = val_tr_pairs["u_row"]
    v = val_tr_pairs["v_row"]
    buf = val_tr_pairs["sched_buf"]
    mtr = val_tr_pairs["min_tr"]
    yt = val_tr_pairs["caught"]
    hb_idx = val_tr_pairs["hb_idx"]

    p_indep = compute_indep_pmf_transfer_probs_fast(
        val_pmf[u], val_pcan[u], val_pmf[v], val_pcan[v], buf, mtr
    )
    br_indep = float(np.mean((p_indep - yt) ** 2))
    ece_indep = ece_10bin(yt, p_indep)
    auc_indep = roc_auc_score_fast(yt, p_indep)

    # Explicit sanity assertion: discrete_copula(alpha=0.0, M=4000) matches exact discrete convolution Brier < 0.0002
    zero_L = np.zeros_like(val_L, dtype=np.float32)
    p_alpha0 = compute_discrete_copula_transfer_probs_mc(
        val_pmf[u], val_pcan[u], zero_L[u],
        val_pmf[v], val_pcan[v], zero_L[v],
        buf, mtr, device=device, n_draws=n_draws, chunk_size=8192, seed=seed,
    )
    br_alpha0 = float(np.mean((p_alpha0 - yt) ** 2))
    parity_diff = abs(br_alpha0 - br_indep)
    parity_tol = 0.0002 if len(yt) >= 1000 else 0.001
    assert parity_diff < parity_tol, (
        f"Discrete Copula alpha=0 parity violation vs exact discrete convolution: "
        f"brier_alpha0={br_alpha0:.6f} vs brier_indep={br_indep:.6f} (diff={parity_diff:.6f} >= {parity_tol})"
    )

    selected_alphas: dict[str, float] = {}
    bucket_reports: dict[str, Any] = {}

    for b_i, b_name in enumerate(COPULA_HORIZON_NAMES):
        mask = hb_idx == b_i
        if not np.any(mask):
            selected_alphas[b_name] = 0.0
            bucket_reports[b_name] = {"n_pairs": 0, "selected_alpha": 0.0}
            continue

        ub, vb, bufb, mtrb, ytb = u[mask], v[mask], buf[mask], mtr[mask], yt[mask]
        pi_b = p_indep[mask]
        br_i_b = float(np.mean((pi_b - ytb) ** 2))
        ece_i_b = ece_10bin(ytb, pi_b)
        auc_i_b = roc_auc_score_fast(ytb, pi_b)

        best_alpha = 0.0
        best_obj = float("inf")
        sweep = []
        for alpha in COPULA_ALPHA_GRID:
            sc = math.sqrt(alpha)
            la_b = val_L[ub] * sc
            lb_b = val_L[vb] * sc
            na = np.linalg.norm(la_b, axis=-1, keepdims=True)
            nb = np.linalg.norm(lb_b, axis=-1, keepdims=True)
            la_b = la_b * np.where(na > 0.98, 0.98 / np.maximum(na, 1e-8), 1.0)
            lb_b = lb_b * np.where(nb > 0.98, 0.98 / np.maximum(nb, 1e-8), 1.0)

            p_cop = compute_discrete_copula_transfer_probs_mc(
                val_pmf[ub], val_pcan[ub], la_b,
                val_pmf[vb], val_pcan[vb], lb_b,
                bufb, mtrb, device=device, n_draws=n_draws, chunk_size=8192, seed=seed,
            )
            br = float(np.mean((p_cop - ytb) ** 2))
            ece = ece_10bin(ytb, p_cop)
            auc = roc_auc_score_fast(ytb, p_cop)
            obj = br
            sweep.append(
                {
                    "alpha": alpha,
                    "brier": round(br, 6),
                    "ece_10bin": round(ece, 6),
                    "roc_auc": round(auc, 5),
                    "obj": round(obj, 6),
                }
            )
            if obj < best_obj - 1e-6:
                best_obj = obj
                best_alpha = float(alpha)

        selected_alphas[b_name] = best_alpha
        bucket_reports[b_name] = {
            "n_pairs": int(len(ytb)),
            "indep": {"brier": round(br_i_b, 6), "ece_10bin": round(ece_i_b, 6), "roc_auc": round(auc_i_b, 5)},
            "selected_alpha": best_alpha,
            "sweep": sweep,
        }

    report = {
        "n_val_transfer_pairs": int(len(yt)),
        "mc_draws": int(n_draws),
        "alpha0_parity_check": {
            "indep_brier": round(br_indep, 6),
            "alpha0_mc_brier": round(br_alpha0, 6),
            "abs_diff": round(parity_diff, 6),
            "passed_lt_2e4": bool(parity_diff < 0.0002),
        },
        "indep_overall": {
            "brier": round(br_indep, 6),
            "ece_10bin": round(ece_indep, 6),
            "roc_auc": round(auc_indep, 5),
        },
        "selected_alpha_by_horizon": selected_alphas,
        "by_horizon": bucket_reports,
    }
    return selected_alphas, report


# ---------------------------------------------------------------------------
# Strictly-on-Val Post-Hoc Delay Blend & Temperature Calibration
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


def _regime_horizon_bucket_8(h_arr_min: np.ndarray, is_regional: np.ndarray) -> np.ndarray:
    hb = copula_horizon_bucket_indices(h_arr_min).astype(np.int8)
    reg = (np.asarray(is_regional, dtype=np.int8) > 0).astype(np.int8)
    return (2 * hb + reg).astype(np.int8)


def tune_val_posthoc_blend_and_temp(
    gnn_logits_val: np.ndarray,
    prior_logits_val: np.ndarray,
    h_arr_val: np.ndarray,
    is_reg_val: np.ndarray,
    y_delay_val: np.ndarray,
    y_canceled_val: np.ndarray,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Tune w in [0, 1] (global & regime-horizon) + temperature T strictly on Val minimizing CRPS."""
    nc = np.asarray(y_canceled_val) == 0
    gnn_lp_nc = _log_softmax_np(gnn_logits_val[nc])
    prior_lp_nc = _log_softmax_np(prior_logits_val[nc])
    y_d_nc = np.asarray(y_delay_val[nc], dtype=np.float64)
    y_b_nc = delay_to_bin(y_d_nc)
    b8_nc = _regime_horizon_bucket_8(h_arr_val[nc], is_reg_val[nc])

    m_prior = _eval_pmf_summary(apply_temperature_to_logits(prior_lp_nc, 1.0), y_d_nc, y_b_nc)
    t_pure, _ = tune_pmf_temperature(gnn_lp_nc, y_d_nc, np.zeros(len(y_d_nc)), is_logits=True, sample_cap=350_000)
    m_pure = _eval_pmf_summary(apply_temperature_to_logits(gnn_lp_nc, t_pure), y_d_nc, y_b_nc)

    # Global w sweep
    best_global_w = 1.0
    best_global_t = t_pure
    best_global_crps = m_pure["crps_min"]
    global_hist = []
    for w in (1.0, 0.90, 0.80, 0.70, 0.60, 0.50, 0.35, 0.20, 0.0):
        bl = (1.0 - w) * prior_lp_nc + w * gnn_lp_nc
        t_w, _ = tune_pmf_temperature(bl, y_d_nc, np.zeros(len(y_d_nc)), is_logits=True, sample_cap=300_000)
        c_w = compute_pmf_crps(apply_temperature_to_logits(bl, t_w), y_d_nc)
        global_hist.append({"w": w, "T": round(t_w, 4), "val_crps": round(c_w, 5)})
        if c_w < best_global_crps - 1e-6:
            best_global_crps = c_w
            best_global_w = w
            best_global_t = t_w

    # Regime x horizon gated w sweep
    gated_ws: list[float] = []
    for b_id in range(8):
        bm = b8_nc == b_id
        if not np.any(bm):
            gated_ws.append(1.0)
            continue
        best_wb = 1.0
        best_cb = float("inf")
        for w in (1.0, 0.85, 0.70, 0.50, 0.30, 0.0):
            bl_b = (1.0 - w) * prior_lp_nc[bm] + w * gnn_lp_nc[bm]
            cb = compute_pmf_crps(apply_temperature_to_logits(bl_b, 1.0), y_d_nc[bm])
            if cb < best_cb - 1e-6:
                best_cb = cb
                best_wb = w
        gated_ws.append(best_wb)

    w_row_nc = np.array(gated_ws, dtype=np.float64)[b8_nc][:, None]
    bl_gated = (1.0 - w_row_nc) * prior_lp_nc + w_row_nc * gnn_lp_nc
    t_gated, _ = tune_pmf_temperature(bl_gated, y_d_nc, np.zeros(len(y_d_nc)), is_logits=True, sample_cap=350_000)
    m_gated = _eval_pmf_summary(apply_temperature_to_logits(bl_gated, t_gated), y_d_nc, y_b_nc)

    # Start with prior-anchored floor (w=0, T=1 -> guaranteed <= m_prior["crps_min"])
    selected_cfg: dict[str, Any] = {"mode": "global", "w": 0.0}
    selected_t = 1.0
    selected_metrics = m_prior
    selected_crps = m_prior["crps_min"]

    if m_pure["crps_min"] < selected_crps - 1e-6:
        selected_cfg = {"mode": "pure_gnn", "w": 1.0}
        selected_t = float(t_pure)
        selected_metrics = m_pure
        selected_crps = m_pure["crps_min"]

    if best_global_crps < selected_crps - 1e-6:
        selected_cfg = {"mode": "global", "w": float(best_global_w)}
        selected_t = float(best_global_t)
        bl_g = (1.0 - best_global_w) * prior_lp_nc + best_global_w * gnn_lp_nc
        selected_metrics = _eval_pmf_summary(apply_temperature_to_logits(bl_g, selected_t), y_d_nc, y_b_nc)
        selected_crps = selected_metrics["crps_min"]

    if m_gated["crps_min"] < selected_crps - 1e-6:
        selected_cfg = {"mode": "regime_horizon_gated", "w_by_bucket8": gated_ws}
        selected_t = float(t_gated)
        selected_metrics = m_gated
        selected_crps = m_gated["crps_min"]

    assert selected_metrics["crps_min"] <= m_prior["crps_min"] + 1e-6, "Val CRPS exceeded prior baseline!"

    report = {
        "prior_only_val": m_prior,
        "pure_gnn_val": {**m_pure, "T": round(float(t_pure), 4)},
        "global_w_sweep": global_hist,
        "regime_horizon_gated_val": {**m_gated, "T": round(float(t_gated), 4), "w_by_bucket8": gated_ws},
        "selected_cfg": selected_cfg,
        "selected_T": round(selected_t, 4),
        "selected_val_metrics": selected_metrics,
        "crps_delta_vs_prior": round(selected_metrics["crps_min"] - m_prior["crps_min"], 5),
    }
    return selected_cfg, selected_t, report


def apply_posthoc_delay_blend_and_temp(
    gnn_logits: np.ndarray,
    prior_logits: np.ndarray,
    h_arr_min: np.ndarray,
    is_regional: np.ndarray,
    blend_cfg: dict[str, Any],
    temperature: float,
) -> np.ndarray:
    gnn_lp = _log_softmax_np(gnn_logits)
    prior_lp = _log_softmax_np(prior_logits)
    mode = blend_cfg["mode"]
    if mode == "pure_gnn":
        blended = gnn_lp
    elif mode == "global":
        w = float(blend_cfg["w"])
        blended = (1.0 - w) * prior_lp + w * gnn_lp
    else:
        b8 = _regime_horizon_bucket_8(h_arr_min, is_regional)
        ws = np.array(blend_cfg["w_by_bucket8"], dtype=np.float64)
        w_row = ws[b8][:, None]
        blended = (1.0 - w_row) * prior_lp + w_row * gnn_lp
    return _log_softmax_np(blended / max(1e-4, float(temperature))).astype(np.float32)


def _load_is_regional_col(split_key: str, suffix: str = "") -> np.ndarray:
    col = f"is_regional{suffix}"
    return pq.read_table(FEATURE_V2_FILES[split_key], columns=[col])[col].to_numpy(zero_copy_only=False).astype(np.int8)


# ---------------------------------------------------------------------------
# Val Checkpoint Evaluation & Diagnostics (v2-compatible)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_val_checkpoint_v2(
    model: HetSTGATv2,
    store_val: SplitFeatureStore,
    val_is_reg: np.ndarray,
    val_tr_pairs: dict[str, np.ndarray],
    device: torch.device,
    cache_dir: Path = CACHE_V2_DIR,
    snaps_per_batch: int = 2,
) -> dict[str, Any]:
    t0 = time.time()
    preds = predict_split_from_cache(
        model, "val", store_val, device=device, cache_dir=cache_dir, snaps_per_batch=snaps_per_batch, temperature=1.0
    )
    device_empty_cache(device)
    assert store_val.y_delay is not None and store_val.y_canceled is not None and store_val.y_bin is not None
    y_d = store_val.y_delay.numpy()
    y_b = store_val.y_bin.numpy()
    y_c = store_val.y_canceled.numpy()
    nc = y_c < 0.5
    fv_nc = nc & (val_is_reg == 0)
    rv_nc = nc & (val_is_reg == 1)

    pmf = preds["pmf"]
    p_can = preds["p_cancel"]
    L = preds["L"]

    val_crps = compute_pmf_crps(pmf[nc], y_d[nc])
    val_fv_crps = compute_pmf_crps(pmf[fv_nc], y_d[fv_nc])
    val_rv_crps = compute_pmf_crps(pmf[rv_nc], y_d[rv_nc])
    val_ll = compute_pmf_logloss(pmf[nc], y_b[nc])
    val_can_br = float(np.mean((p_can - y_c) ** 2))

    # Fast subsampled Val transfer check (every 4th pair = 50k pairs, M=1000) for per-epoch tracking
    u = val_tr_pairs["u_row"][::4]
    v = val_tr_pairs["v_row"][::4]
    buf = val_tr_pairs["sched_buf"][::4]
    mtr = val_tr_pairs["min_tr"][::4]
    yt = val_tr_pairs["caught"][::4]
    p_tr_cop = compute_discrete_copula_transfer_probs_mc(
        pmf[u], p_can[u], L[u], pmf[v], p_can[v], L[v],
        buf, mtr, device=device, n_draws=1000, chunk_size=8192, seed=42,
    )
    tr_br_cop = float(np.mean((p_tr_cop - yt) ** 2))
    tr_auc_cop = roc_auc_score_fast(yt, p_tr_cop)

    return {
        "val_crps": round(val_crps, 5),
        "val_fv_crps": round(val_fv_crps, 5),
        "val_rv_crps": round(val_rv_crps, 5),
        "val_logloss": round(val_ll, 5),
        "val_cancel_brier": round(val_can_br, 6),
        "val_tr_brier_copula": round(tr_br_cop, 6),
        "val_tr_auc_copula": round(tr_auc_cop, 5),
        "eval_seconds": round(time.time() - t0, 2),
        "preds": preds,
    }


@torch.no_grad()
def inspect_edge_type_gates_v2(
    model: HetSTGATv2,
    split_name: str,
    store: SplitFeatureStore,
    device: torch.device,
    cache_dir: Path = CACHE_V2_DIR,
    n_snaps_sample: int = 8,
) -> dict[str, Any]:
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
            batch["x_num"],
            batch["x_mask"],
            batch["x_cat"],
            batch["h_arr_min"],
            batch["edge_index"],
            batch["edge_attr"],
            batch["prior_logits"],
            batch["prior_logit_cancel"],
            prior_extra=batch.get("prior_extra"),
        )
    finally:
        for h in hooks:
            h.remove()

    return {
        "split": split_name,
        "edge_types": list(EDGE_TYPES),
        "layer_mean_gates": {f"layer_{i}": g for i, g in enumerate(gate_means)},
    }


# ---------------------------------------------------------------------------
# Smoke Test (~20–30s)
# ---------------------------------------------------------------------------


def run_smoke_test(
    cache_dir: Path = CACHE_V2_DIR,
    device_arg: str = "auto",
    modality_dropout_p: float = 0.0,
    variogram_weight: float = 0.0,
    transfer_brier_weight: float = 0.0,
) -> dict[str, Any]:
    """Verify EMA, CUDA/MPS training step, discrete-CDF Copula alpha=0 parity, ||L||_2<=1, and export shapes."""
    t_all = time.time()
    device = resolve_device(device_arg)
    use_bf16 = device.type == "cuda"
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    cm_path = cache_dir / "cache_manifest.json"
    if not cm_path.exists():
        cm_path = cache_dir / "manifest.json"
    with cm_path.open("r", encoding="utf-8") as f:
        cm = json.load(f)
    scaler = load_scaler_stats(cache_dir)

    # 1. Load Val store (fast, 1.45M rows) + construct Val transfer pairs for discrete Copula parity check
    store_va = load_v2_store_with_priors("val", scaler, "val", include_targets=True, cache_dir=cache_dir)
    val_tr_pairs = build_val_transfer_pairs_from_snapshots(
        SNAPSHOT_V2_FILES["val"], min_buf_min=4.0, max_buf_min=35.0, min_transfer_min=6.0, max_pairs_per_bucket=5000
    )
    assert len(val_tr_pairs["caught"]) > 1000

    model = HetSTGATv2(
        n_num_features=len(scaler["num_cols"]),
        n_mask_features=len(scaler["nullable_cols"]),
        n_cat_vocab=len(scaler["cat_vocab"]),
        n_owner_vocab=len(scaler["owner_vocab"]),
        d_model=192,
        n_heads=6,
        n_layers=4,
        d_ff=384,
        factor_dim=16,
        n_prior_extra=len(PRIOR_EXTRA_COLS),
        dropout=0.1,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if len(scaler["num_cols"]) == 136:
        assert n_params == 3_625_941, f"Expected 3,625,941 params, got {n_params}"

    from pipeline.models.het_st_gat import apply_v6_modality_dropout, resolve_modality_dropout_indices

    md_num_idx, md_mask_idx = resolve_modality_dropout_indices(scaler["num_cols"], scaler["nullable_cols"])
    criterion = CompositeGNNv2Loss(
        variogram_weight=float(variogram_weight),
        transfer_brier_weight=float(transfer_brier_weight),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-4)
    ema = ModelEMA(model, decay=0.995)

    # Check Epoch 0 Val prior baseline CRPS on chunk 0
    ch_va0 = torch.load(cache_dir / cm["splits"]["val"]["chunks"][0]["file"], map_location="cpu", weights_only=True)
    model.eval()
    with torch.no_grad():
        bv0 = collate_snapshot_batch(ch_va0, [0, 1], store_va, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            ov0 = model(
                bv0["x_num"], bv0["x_mask"], bv0["x_cat"], bv0["h_arr_min"],
                bv0["edge_index"], bv0["edge_attr"], bv0["prior_logits"], bv0["prior_logit_cancel"],
                prior_extra=bv0["prior_extra"],
            )
        assert torch.allclose(ov0["logits"].float(), bv0["prior_logits"].float(), atol=0.15)

    # 2. Run 10 training steps on Val chunk 0 (fast smoke without loading 11M train rows)
    model.train()
    grad_report = None
    step_ms: list[float] = []
    for step_i in range(10):
        s0 = (step_i * 2) % int(ch_va0["n_snaps"])
        sb = [s0, min(int(ch_va0["n_snaps"]) - 1, s0 + 1)]
        batch = collate_snapshot_batch(ch_va0, sb, store_va, device=device)
        device_synchronize(device)
        ts = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            xn_in, xm_in = apply_v6_modality_dropout(
                batch["x_num"], batch["x_mask"], md_num_idx, md_mask_idx, p=float(modality_dropout_p), training=True
            )
            out = model(
                xn_in, xm_in, batch["x_cat"], batch["h_arr_min"],
                batch["edge_index"], batch["edge_attr"], batch["prior_logits"], batch["prior_logit_cancel"],
                prior_extra=batch["prior_extra"],
            )
            res = criterion(
                out, batch["y_delay"], batch["y_bin"], batch["y_canceled"],
                sample_weight=None, pair_index=batch["pair_index"], training=True,
            )
        res["loss"].backward()
        assert torch.isfinite(res["loss"]).all()
        assert torch.isfinite(out["logits"]).all() and torch.isfinite(out["L"]).all()
        l_norm_max = float(torch.linalg.vector_norm(out["L"].float(), dim=-1).max().item())
        assert l_norm_max <= 1.0, f"||L||_2 exceeded 1.0: {l_norm_max}"
        if grad_report is None and batch["edge_index"]["overtaking_conflict"].shape[1] > 0:
            grad_report = verify_edge_type_gradients(model)
            for et, gi in grad_report.items():
                assert gi["sum_grad_norm"] > 0.0, f"Zero grad on {et}"
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        ema.update(model)
        device_synchronize(device)
        step_ms.append((time.perf_counter() - ts) * 1000.0)

    ema.apply_shadow(model)
    gate_report = inspect_edge_type_gates_v2(model, "val", store_va, device=device, cache_dir=cache_dir, n_snaps_sample=4)
    ema.restore(model)

    # 3. Verify Exact Discrete Copula alpha=0 parity vs exact discrete convolution
    pmf_va = F.softmax(store_va.prior_logits, dim=-1).numpy()
    pcan_va = torch.sigmoid(store_va.prior_logit_cancel).numpy()
    u, v = val_tr_pairs["u_row"], val_tr_pairs["v_row"]
    p_ind = compute_indep_pmf_transfer_probs_fast(
        pmf_va[u], pcan_va[u], pmf_va[v], pcan_va[v], val_tr_pairs["sched_buf"], val_tr_pairs["min_tr"]
    )
    zero_L = np.zeros((len(pmf_va), 16), dtype=np.float32)
    p_mc0 = compute_discrete_copula_transfer_probs_mc(
        pmf_va[u], pcan_va[u], zero_L[u],
        pmf_va[v], pcan_va[v], zero_L[v],
        val_tr_pairs["sched_buf"], val_tr_pairs["min_tr"],
        device=device, n_draws=4000, chunk_size=8192, seed=42,
    )
    br_ind = float(np.mean((p_ind - val_tr_pairs["caught"]) ** 2))
    br_mc0 = float(np.mean((p_mc0 - val_tr_pairs["caught"]) ** 2))
    parity_diff = abs(br_mc0 - br_ind)
    assert parity_diff < 0.0002, f"Parity check failed: {parity_diff}"

    # Verify scale_factor_L_by_horizon norm bound <= 1.0 and export shapes on sample_routes_test
    syn_L = rng.normal(0.0, 0.5, size=(len(pmf_va), 16)).astype(np.float32)
    scaled_L = scale_factor_L_by_horizon(
        syn_L, store_va.h_arr_min.numpy(), {k: 1.3 for k in COPULA_HORIZON_NAMES}, max_norm=0.98
    )
    assert float(np.linalg.norm(scaled_L, axis=-1).max()) <= 0.98 + 1e-5

    del store_va, ch_va0
    gc.collect()

    store_sr_arr = load_v2_store_with_priors("sample_routes_test", scaler, "sample_routes_test", suffix="_arr", cache_dir=cache_dir)
    store_sr_dep = load_v2_store_with_priors("sample_routes_test", scaler, "sample_routes_test_dep", suffix="_dep", cache_dir=cache_dir)
    sr_out = predict_split_from_cache(model, "sample_routes_test", (store_sr_arr, store_sr_dep), device=device, cache_dir=cache_dir)
    n_sr = pq.ParquetFile(FEATURE_V2_FILES["sample_routes_test"]).metadata.num_rows
    assert sr_out["logits_arr"].shape == (n_sr, NUM_BINS) and sr_out["L_dep"].shape == (n_sr, 16)
    assert np.all(np.isfinite(sr_out["logits_arr"])) and np.all(np.isfinite(sr_out["L_dep"]))

    eval_con_sm = duckdb.connect(config={"memory_limit": "2500MB", "threads": "4"})
    try:
        eval_ds = load_aligned_eval_datasets(
            con=eval_con_sm,
            snap_dir=SNAPSHOT_V2_FILES["test"].parent,
            feat_dir=FEATURE_V2_FILES["test"].parent,
        )
    finally:
        eval_con_sm.close()
    sr_cop = evaluate_sample_routes_discrete_copula(
        eval_ds.sample_routes_test,
        sr_out["pmf_arr"], sr_out["p_cancel_arr"], sr_out["L_arr"],
        sr_out["pmf_dep"], sr_out["p_cancel_dep"], sr_out["L_dep"],
        device=device, n_draws=2000, seed=42,
    )
    assert sr_cop["metrics"]["n_itineraries"] == eval_ds.sample_routes_test["itinerary_id"].nunique()

    summary = {
        "device": str(device),
        "n_params": n_params,
        "median_ms_per_step_val_smoke": round(float(np.median(step_ms)), 2),
        "val_tr_pairs_smoke": int(len(val_tr_pairs["caught"])),
        "discrete_copula_alpha0_brier": round(br_mc0, 6),
        "exact_conv_brier": round(br_ind, 6),
        "parity_abs_diff": round(parity_diff, 6),
        "max_L_norm_scaled": round(float(np.linalg.norm(scaled_L, axis=-1).max()), 5),
        "sr_smoke_joint_brier_ml": sr_cop["metrics"]["joint_itinerary_mc"]["missed_conn_brier_multileg"],
        "val_edge_gates": gate_report,
        "peak_rss_gib": round(_peak_rss_gib(), 2),
        "elapsed_sec": round(time.time() - t_all, 2),
    }
    print(f"[iter7][smoke PASSED] {json.dumps(summary, indent=2)}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Full Multi-Epoch Training, Val Calibration & Held-Out Export
# ---------------------------------------------------------------------------


def main() -> None:
    global ITER7_MODEL_DIR, ITER7_PREDS_DIR, ITER7_RESULTS_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-epochs", type=int, default=8, help="Initial epochs on full Jul-Nov18 chunks (default: 8)")
    parser.add_argument("--iris-epochs", type=int, default=0, help="Optional final epochs on Oct-Nov18 IRIS chunks (default: 0)")
    parser.add_argument("--max-train-min", type=float, default=120.0, help="Adaptive training time budget in minutes (default: 120)")
    parser.add_argument("--snaps-per-batch", type=int, default=4, help="Snapshots per MPS optimizer step (default: 4)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate (default: 3e-4)")
    parser.add_argument("--weight-decay", type=float, default=2e-4, help="AdamW weight decay (default: 2e-4)")
    parser.add_argument("--warmup-frac", type=float, default=0.06, help="Linear warmup fraction (default: 0.06)")
    parser.add_argument("--ema-decay", type=float, default=0.995, help="EMA decay (default: 0.995)")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient norm clip (default: 1.0)")
    parser.add_argument("--mc-draws", type=int, default=4000, help="Discrete Gaussian-Copula MC draws (default: 4000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--cache-dir", "--gnn-cache-dir", dest="cache_dir", type=Path, default=CACHE_V2_DIR)
    parser.add_argument("--feat-dir", "--features-dir", dest="feat_dir", type=Path, default=None, help="Optional features directory (e.g. features_v3, features_v4, features_v5)")
    parser.add_argument("--snap-dir", "--snapshots-dir", dest="snap_dir", type=Path, default=None, help="Optional snapshots directory (e.g. snapshots_v2, snapshots_v5)")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Optional feature manifest JSON path")
    parser.add_argument("--models-dir", type=Path, default=None, help="Optional models root directory (iter7 saved under <models_dir>/iter7)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output model directory (default: data/processed/models/iter7)")
    parser.add_argument("--results-path", type=Path, default=ITER7_RESULTS_PATH, help="Output benchmark JSON path")
    parser.add_argument("--rescore-ckpt", type=Path, default=None, help="Skip training and run Val calibration + Test export/eval from saved checkpoint")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="Torch device (default: auto)")
    parser.add_argument("--modality-dropout-p", type=float, default=0.0, help="v6 modality dropout prob on message_codes & ris_vel (default: 0.0; v6 uses 0.5)")
    parser.add_argument("--variogram-weight", type=float, default=0.0, help="Variogram regularization weight on L_16 (v6 uses 0.12)")
    parser.add_argument("--transfer-brier-weight", type=float, default=0.0, help="Joint differentiable Transfer-Brier loss weight on L_16 (v6 uses 0.20)")
    parser.add_argument("--blocked-cv", action="store_true", help="Accepted for CLI consistency across cloud pipeline")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast smoke test and exit")
    args = parser.parse_args()

    if args.out_dir is not None:
        ITER7_MODEL_DIR = args.out_dir
    elif args.models_dir is not None:
        ITER7_MODEL_DIR = Path(args.models_dir) / "iter7"
    ITER7_PREDS_DIR = ITER7_MODEL_DIR / "preds"
    ITER7_RESULTS_PATH = args.results_path
    configure_v2_paths(
        feat_dir=args.feat_dir,
        manifest_path=args.manifest_path,
        cache_dir=args.cache_dir,
        models_dir=args.models_dir,
        snap_dir=args.snap_dir,
    )

    if args.smoke_test:
        run_smoke_test(
            cache_dir=args.cache_dir,
            device_arg=args.device,
            modality_dropout_p=float(args.modality_dropout_p),
            variogram_weight=float(args.variogram_weight),
            transfer_brier_weight=float(args.transfer_brier_weight),
        )
        return

    t_all = time.time()
    free_gib = check_disk_budget()
    device = resolve_device(args.device)
    use_bf16 = device.type == "cuda"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    total_epochs = args.full_epochs + args.iris_epochs
    print(
        f"[iter7] Starting HetSTGATv2 v2 (device={device}, full_epochs={args.full_epochs}, "
        f"iris_epochs={args.iris_epochs}, total={total_epochs}, max_train_min={args.max_train_min}, "
        f"snaps_per_batch={args.snaps_per_batch}, lr={args.lr}, ema_decay={args.ema_decay}, "
        f"mc_draws={args.mc_draws}, free_disk={free_gib:.2f} GiB)",
        flush=True,
    )

    cm_path = args.cache_dir / "cache_manifest.json"
    if not cm_path.exists():
        cm_path = args.cache_dir / "manifest.json"
    with cm_path.open("r", encoding="utf-8") as f:
        cm = json.load(f)
    scaler = load_scaler_stats(args.cache_dir)

    # 1. Load Val (and Train unless --rescore-ckpt is set) Feature Stores + Val Transfer Pairs & 3-Leg Chains
    t_load = time.time()
    store_val = load_v2_store_with_priors(
        "val", scaler, "val", include_targets=True, cache_dir=args.cache_dir
    )
    val_is_reg = _load_is_regional_col("val")
    val_dates = (
        pq.read_table(SNAPSHOT_V2_FILES["val"], columns=["service_date"])["service_date"]
        .to_pandas()
        .astype(str)
        .to_numpy()
    )
    val_tr_pairs = build_val_transfer_pairs_from_snapshots(
        SNAPSHOT_V2_FILES["val"], min_buf_min=4.0, max_buf_min=35.0, min_transfer_min=6.0, max_pairs_per_bucket=50_000
    )

    # 2. Initialize HetSTGATv2(d=192, H=6, L=4, d_ff=384, n_prior_extra=9)
    model = HetSTGATv2(
        n_num_features=len(scaler["num_cols"]),
        n_mask_features=len(scaler["nullable_cols"]),
        n_cat_vocab=len(scaler["cat_vocab"]),
        n_owner_vocab=len(scaler["owner_vocab"]),
        d_model=192,
        n_heads=6,
        n_layers=4,
        d_ff=384,
        factor_dim=16,
        n_prior_extra=len(PRIOR_EXTRA_COLS),
        dropout=0.1,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    train_chunks = list(cm["splits"]["train"]["chunks"])
    all_indices = list(range(len(train_chunks)))
    oct_nov_indices = [i for i, c in enumerate(train_chunks) if c["min_t_now"] >= "2026-10-01"]
    if not oct_nov_indices and all_indices:
        oct_nov_indices = all_indices[-max(1, len(all_indices) // 4) :]
    edge_grad_report: dict[str, dict[str, float]] = {}

    if args.rescore_ckpt is not None:
        ckpt_loaded = torch.load(args.rescore_ckpt, map_location="cpu", weights_only=True)
        best_state = ckpt_loaded["state_dict"]
        best_epoch = int(ckpt_loaded.get("best_epoch", 5))
        history = list(ckpt_loaded.get("history", []))
        train_total_s = float(ckpt_loaded.get("train_seconds", 0.0))
        edge_grad_report = dict(ckpt_loaded.get("edge_grad_report", {}))
        meta_fallback = args.rescore_ckpt.parent / "model_meta.json"
        if not history and meta_fallback.exists():
            with meta_fallback.open("r", encoding="utf-8") as mf:
                m_prev = json.load(mf)
            best_epoch = int(m_prev.get("best_epoch", best_epoch))
            history = list(m_prev.get("val_metrics", {}).get("training_history", []))
            train_total_s = float(m_prev.get("train_seconds", train_total_s))
            edge_grad_report = dict(m_prev.get("edge_type_grad_norms", edge_grad_report))
        print(
            f"[iter7][rescore] Loaded checkpoint {args.rescore_ckpt} (best_epoch={best_epoch}) | "
            f"val ({len(store_val.x_num):,} rows) in {time.time() - t_load:.2f}s | peak_rss={_peak_rss_gib():.2f} GiB",
            flush=True,
        )
    else:
        store_train = load_v2_store_with_priors(
            "train", scaler, "train_oof", include_targets=True, cache_dir=args.cache_dir
        )
        print(
            f"[iter7] Loaded train ({len(store_train.x_num):,} rows) & val ({len(store_val.x_num):,} rows, "
            f"{len(val_tr_pairs['caught']):,} val transfer pairs) "
            f"in {time.time() - t_load:.2f}s | peak_rss={_peak_rss_gib():.2f} GiB",
            flush=True,
        )

        from pipeline.models.het_st_gat import apply_v6_modality_dropout, resolve_modality_dropout_indices

        md_num_idx, md_mask_idx = resolve_modality_dropout_indices(scaler["num_cols"], scaler["nullable_cols"])
        criterion = CompositeGNNv2Loss(
            ce_weight=0.30,
            crps_weight=0.70,
            label_smoothing=0.02,
            cancel_weight=0.40,
            copula_weight=0.15,
            variogram_weight=float(args.variogram_weight),
            transfer_brier_weight=float(args.transfer_brier_weight),
            delta_reg_weight=5e-4,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        ema = ModelEMA(model, decay=args.ema_decay)

        print(
            f"[iter7] Chunks: {len(all_indices)} full Jul-Nov18, {len(oct_nov_indices)} Oct-Nov18 IRIS-era | params={n_params:,}",
            flush=True,
        )

        steps_full = sum(math.ceil(int(train_chunks[i]["n_snaps"]) / args.snaps_per_batch) for i in all_indices)
        steps_iris = sum(math.ceil(int(train_chunks[i]["n_snaps"]) / args.snaps_per_batch) for i in oct_nov_indices)
        total_steps = max(1, args.full_epochs * steps_full + args.iris_epochs * steps_iris)
        warmup_steps = max(1, int(round(args.warmup_frac * total_steps)))

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

        # Epoch 0 baseline (prior-anchored init)
        ep0 = evaluate_val_checkpoint_v2(
            model, store_val, val_is_reg, val_tr_pairs, device=device, cache_dir=args.cache_dir, snaps_per_batch=2
        )
        best_val_crps = ep0["val_crps"]
        best_epoch = 0
        best_state = ema.state_dict_cpu()
        history = [
            {
                "epoch": 0,
                "era": "init",
                "val_crps": ep0["val_crps"],
                "val_fv_crps": ep0["val_fv_crps"],
                "val_rv_crps": ep0["val_rv_crps"],
                "val_logloss": ep0["val_logloss"],
                "val_cancel_brier": ep0["val_cancel_brier"],
                "val_tr_brier_copula": ep0["val_tr_brier_copula"],
                "val_tr_auc_copula": ep0["val_tr_auc_copula"],
                "eval_seconds": ep0["eval_seconds"],
            }
        ]
        print(
            f"[iter7][epoch 00 (init)] Val CRPS={ep0['val_crps']:.5f} (FV={ep0['val_fv_crps']:.5f}, RV={ep0['val_rv_crps']:.5f}) "
            f"LL={ep0['val_logloss']:.5f} CanBr={ep0['val_cancel_brier']:.6f} TrBrCop={ep0['val_tr_brier_copula']:.5f} "
            f"({ep0['eval_seconds']:.1f}s)",
            flush=True,
        )

        # 3. Multi-Epoch MPS Training Loop with Time Cap
        t_train = time.time()
        max_train_sec = args.max_train_min * 60.0

        for ep in range(1, total_epochs + 1):
            elapsed_train = time.time() - t_train
            if elapsed_train > max_train_sec:
                print(f"[iter7][time-cap] Reached {elapsed_train/60:.1f} min >= {args.max_train_min} min; stopping training cleanly.", flush=True)
                break

            era_label = "full_jul_nov" if ep <= args.full_epochs else "oct_nov_iris"
            chunk_pool = all_indices if ep <= args.full_epochs else oct_nov_indices
            steps_ep_expected = steps_full if ep <= args.full_epochs else steps_iris
            chunk_order = rng.permutation(chunk_pool)

            te = time.time()
            model.train()
            loss_tot_sum = loss_delay_sum = loss_can_sum = loss_cop_sum = loss_reg_sum = 0.0
            n_steps_ep = 0

            for c_idx in chunk_order:
                ch = torch.load(args.cache_dir / train_chunks[int(c_idx)]["file"], map_location="cpu", weights_only=True)
                n_snaps = int(ch["n_snaps"])
                snap_perm = rng.permutation(n_snaps)
                for s0 in range(0, n_snaps, args.snaps_per_batch):
                    sb = snap_perm[s0 : min(n_snaps, s0 + args.snaps_per_batch)]
                    batch = collate_snapshot_batch(ch, sb, store_train, device=device)

                    optimizer.zero_grad(set_to_none=True)
                    xn_in, xm_in = apply_v6_modality_dropout(
                        batch["x_num"], batch["x_mask"], md_num_idx, md_mask_idx, p=float(args.modality_dropout_p), training=True
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        out = model(
                            xn_in,
                            xm_in,
                            batch["x_cat"],
                            batch["h_arr_min"],
                            batch["edge_index"],
                            batch["edge_attr"],
                            batch["prior_logits"],
                            batch["prior_logit_cancel"],
                            prior_extra=batch["prior_extra"],
                        )
                        res = criterion(
                            out,
                            batch["y_delay"],
                            batch["y_bin"],
                            batch["y_canceled"],
                            sample_weight=None,
                            pair_index=batch["pair_index"],
                            training=True,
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
                        print(f"[iter7][grad-check] {edge_grad_report}", flush=True)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()
                    scheduler.step()
                    ema.update(model)

                    loss_tot_sum += float(loss.item())
                    loss_delay_sum += float(res["loss_delay"].item())
                    loss_can_sum += float(res["loss_cancel"].item())
                    loss_cop_sum += float(res["loss_copula"].item())
                    loss_reg_sum += float(res["loss_reg"].item())
                    n_steps_ep += 1

                    del batch, out, res, loss
                    if n_steps_ep % 20 == 0:
                        device_empty_cache(device)

                    if n_steps_ep % 200 == 0:
                        print(
                            f"  [ep {ep:02d}/{total_epochs} {era_label} step {n_steps_ep:4d}/{steps_ep_expected}] "
                            f"loss={loss_tot_sum/n_steps_ep:.4f} (del={loss_delay_sum/n_steps_ep:.4f}, "
                            f"can={loss_can_sum/n_steps_ep:.4f}, cop={loss_cop_sum/n_steps_ep:.4f}) "
                            f"lr={scheduler.get_last_lr()[0]:.2e} rss={_peak_rss_gib():.2f}G",
                            flush=True,
                        )
                del ch
                device_empty_cache(device)
            gc.collect()

            device_synchronize(device)
            ep_train_s = time.time() - te

            # Evaluate using EMA weights!
            ema.apply_shadow(model)
            ep_val = evaluate_val_checkpoint_v2(
                model, store_val, val_is_reg, val_tr_pairs, device=device, cache_dir=args.cache_dir, snaps_per_batch=2
            )
            improved = ep_val["val_crps"] < best_val_crps - 1e-6
            if improved:
                best_val_crps = ep_val["val_crps"]
                best_epoch = ep
                best_state = ema.state_dict_cpu()
            ema.restore(model)

            ep_rec = {
                "epoch": ep,
                "era": era_label,
                "train_loss": round(loss_tot_sum / max(1, n_steps_ep), 5),
                "train_loss_delay": round(loss_delay_sum / max(1, n_steps_ep), 5),
                "train_loss_cancel": round(loss_can_sum / max(1, n_steps_ep), 5),
                "train_loss_copula": round(loss_cop_sum / max(1, n_steps_ep), 5),
                "train_seconds": round(ep_train_s, 2),
                "val_crps": ep_val["val_crps"],
                "val_fv_crps": ep_val["val_fv_crps"],
                "val_rv_crps": ep_val["val_rv_crps"],
                "val_logloss": ep_val["val_logloss"],
                "val_cancel_brier": ep_val["val_cancel_brier"],
                "val_tr_brier_copula": ep_val["val_tr_brier_copula"],
                "val_tr_auc_copula": ep_val["val_tr_auc_copula"],
                "eval_seconds": ep_val["eval_seconds"],
                "improved": bool(improved),
                "peak_rss_gib": round(_peak_rss_gib(), 2),
            }
            history.append(ep_rec)
            print(
                f"[iter7][epoch {ep:02d} {era_label}] train={ep_rec['train_loss']:.4f} ({ep_train_s:.1f}s) | "
                f"EMA Val CRPS={ep_val['val_crps']:.5f} (FV={ep_val['val_fv_crps']:.5f}, RV={ep_val['val_rv_crps']:.5f}) "
                f"LL={ep_val['val_logloss']:.5f} TrBrCop={ep_val['val_tr_brier_copula']:.5f} "
                f"AUC={ep_val['val_tr_auc_copula']:.4f} {'*' if improved else ''}",
                flush=True,
            )

        train_total_s = round(time.time() - t_train, 2)

        # Free store_train immediately before loading/scoring test splits!
        del store_train, optimizer, ema, criterion
        gc.collect()
        device_empty_cache(device)
        print(f"[iter7] Freed store_train (rss={_peak_rss_gib():.2f} GiB). Restoring best EMA epoch {best_epoch} (Val CRPS={best_val_crps:.5f})", flush=True)

    model.load_state_dict(best_state)
    model.to(device)
    model.eval()

    # 4. Strictly-on-Val Post-Hoc Calibration (Delay Blend + Temp, Cancel Calibrator, Copula alpha(h))
    val_raw = predict_split_from_cache(
        model, "val", store_val, device=device, cache_dir=args.cache_dir, snaps_per_batch=2, temperature=1.0
    )
    assert store_val.prior_logits is not None and store_val.prior_logit_cancel is not None
    assert store_val.y_delay is not None and store_val.y_canceled is not None
    val_prior_lgt = store_val.prior_logits.numpy()
    val_prior_lcan = store_val.prior_logit_cancel.numpy()
    val_h_arr = store_val.h_arr_min.numpy()
    val_y_delay = store_val.y_delay.numpy()
    val_y_can = store_val.y_canceled.numpy()

    blend_cfg, best_T, delay_cal_report = tune_val_posthoc_blend_and_temp(
        val_raw["logits"], val_prior_lgt, val_h_arr, val_is_reg, val_y_delay, val_y_can
    )
    alpha_can, can_cal_method, can_calibrator, can_cal_report = tune_val_cancel_blend_and_cal(
        val_raw["logit_cancel"], val_prior_lcan, val_y_can, val_dates
    )

    val_lp_cal = apply_posthoc_delay_blend_and_temp(
        val_raw["logits"], val_prior_lgt, val_h_arr, val_is_reg, blend_cfg, best_T
    )
    val_pmf_cal = np.exp(val_lp_cal).astype(np.float32)
    val_pmf_cal /= val_pmf_cal.sum(axis=1, keepdims=True)
    val_pcan_raw_blend = _sigmoid_np((1.0 - alpha_can) * val_prior_lcan + alpha_can * val_raw["logit_cancel"])
    val_pcan_cal = _apply_cancel_calibrator(val_pcan_raw_blend, can_cal_method, can_calibrator)
    val_lcan_cal = np.clip(_logit_np(val_pcan_cal), -15.0, 15.0).astype(np.float16)

    # Free Val store before Copula alpha(h) sweep to keep RSS minimal
    val_L_raw = val_raw["L"]
    del store_val, val_raw
    gc.collect()
    device_empty_cache(device)

    # Tune horizon-specific alpha(h) strictly on Val transfer pairs using EXACT discrete inverse-CDF MC
    alpha_by_h, copula_val_report = tune_horizon_copula_alpha_on_val(
        val_pmf=val_pmf_cal,
        val_pcan=val_pcan_cal,
        val_L=val_L_raw,
        val_tr_pairs=val_tr_pairs,
        device=device,
        n_draws=args.mc_draws,
        seed=args.seed,
    )
    val_L_scaled = scale_factor_L_by_horizon(val_L_raw, val_h_arr, alpha_by_h, max_norm=0.98)
    del val_L_raw

    # Overall calibrated Val transfer Brier & 3-leg Val chain joint MC verification
    u_v, v_v = val_tr_pairs["u_row"], val_tr_pairs["v_row"]
    val_p_cop_cal = compute_discrete_copula_transfer_probs_mc(
        val_pmf_cal[u_v], val_pcan_cal[u_v], val_L_scaled[u_v],
        val_pmf_cal[v_v], val_pcan_cal[v_v], val_L_scaled[v_v],
        val_tr_pairs["sched_buf"], val_tr_pairs["min_tr"],
        device=device, n_draws=args.mc_draws, chunk_size=8192, seed=args.seed,
    )
    val_tr_cop_brier = float(np.mean((val_p_cop_cal - val_tr_pairs["caught"]) ** 2))
    val_tr_cop_ece = ece_10bin(val_tr_pairs["caught"], val_p_cop_cal)
    val_tr_cop_auc = roc_auc_score_fast(val_tr_pairs["caught"], val_p_cop_cal)
    val_chains = build_val_multileg_chains_from_snapshots(
        SNAPSHOT_V2_FILES["val"], min_transfer_min=6.0, max_chains=4000
    )
    val_chain_res = evaluate_val_multileg_joint_mc(
        val_chains, val_pmf_cal, val_pcan_cal, val_L_scaled, device=device, n_draws=args.mc_draws, seed=args.seed
    )

    copula_val_report["calibrated_overall"] = {
        "brier": round(val_tr_cop_brier, 6),
        "ece_10bin": round(val_tr_cop_ece, 6),
        "roc_auc": round(val_tr_cop_auc, 5),
    }
    copula_val_report["val_3leg_joint_mc"] = val_chain_res

    print(
        f"[iter7][Val Calibrated] mode={blend_cfg['mode']} T={best_T:.4f} | "
        f"prior_CRPS={delay_cal_report['prior_only_val']['crps_min']:.5f} -> "
        f"selected_CRPS={delay_cal_report['selected_val_metrics']['crps_min']:.5f} | "
        f"alpha(h)={alpha_by_h} | Val TrBrier(indep/cop)={copula_val_report['indep_overall']['brier']:.6f}/{val_tr_cop_brier:.6f} | "
        f"Val 3-leg joint Brier={val_chain_res['joint_mc_brier']:.6f} AUC={val_chain_res['joint_mc_auc']:.5f}",
        flush=True,
    )

    val_metrics = {
        "n_val_total": int(len(val_y_can)),
        "n_val_noncanceled": int((val_y_can < 0.5).sum()),
        "best_epoch": int(best_epoch),
        "delay_calibration": delay_cal_report,
        "cancel_calibration": can_cal_report,
        "copula_val_calibration": copula_val_report,
        "training_history": history,
    }

    # 5. Export Predictions & Calibrated Arrays across All Splits
    ITER7_PREDS_DIR.mkdir(parents=True, exist_ok=True)
    preds_manifest: dict[str, Any] = {}

    def _calibrate_arrays(
        gnn_logits: np.ndarray,
        prior_logits: np.ndarray,
        h_arr: np.ndarray,
        is_reg: np.ndarray,
        gnn_lcan: np.ndarray,
        prior_lcan: np.ndarray,
        L_raw: np.ndarray,
        keep_L: bool = True,
    ) -> dict[str, np.ndarray]:
        lp = apply_posthoc_delay_blend_and_temp(gnn_logits, prior_logits, h_arr, is_reg, blend_cfg, best_T)
        pmf = np.exp(lp).astype(np.float32)
        pmf /= pmf.sum(axis=1, keepdims=True)
        p_raw_c = _sigmoid_np((1.0 - alpha_can) * prior_lcan + alpha_can * gnn_lcan)
        p_cal_c = _apply_cancel_calibrator(p_raw_c, can_cal_method, can_calibrator)
        l_can_cal = np.clip(_logit_np(p_cal_c), -15.0, 15.0)
        L_scaled = scale_factor_L_by_horizon(L_raw, h_arr, alpha_by_h, max_norm=0.98)
        out: dict[str, np.ndarray] = {
            "delay_lp_f16": np.clip(lp, -25.0, 0.0).astype(np.float16),
            "cancel_lgt_f16": l_can_cal.astype(np.float16),
            "L_f16": L_scaled.astype(np.float16),
            "pmf": pmf,
            "p_cancel": p_cal_c.astype(np.float64),
        }
        if keep_L:
            out["L"] = L_scaled
        return out

    def _save_pred_export(prefix: str, cal_dict: dict[str, np.ndarray]) -> None:
        delay_lp_f16 = cal_dict.pop("delay_lp_f16")
        cancel_lgt_f16 = cal_dict.pop("cancel_lgt_f16")
        L_f16 = cal_dict.pop("L_f16")
        assert np.all(np.isfinite(delay_lp_f16)) and np.all(np.isfinite(cancel_lgt_f16)) and np.all(np.isfinite(L_f16))
        dp = ITER7_PREDS_DIR / f"{prefix}_delay_logits.npy"
        cp = ITER7_PREDS_DIR / f"{prefix}_cancel_logits.npy"
        lp_f = ITER7_PREDS_DIR / f"{prefix}_factor_L.npy"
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
        {
            "delay_lp_f16": np.clip(val_lp_cal, -25.0, 0.0).astype(np.float16),
            "cancel_lgt_f16": val_lcan_cal,
            "L_f16": val_L_scaled.astype(np.float16),
        },
    )
    del val_lp_cal, val_pmf_cal, val_prior_lgt, val_prior_lcan, val_L_scaled, val_tr_pairs, val_chains
    gc.collect()
    device_empty_cache(device)

    t_pred = time.time()
    # Test
    store_test = load_v2_store_with_priors("test", scaler, "test", cache_dir=args.cache_dir)
    edge_gate_report = inspect_edge_type_gates_v2(model, "test", store_test, device=device, cache_dir=args.cache_dir, n_snaps_sample=2)
    raw_test = predict_split_from_cache(model, "test", store_test, device=device, cache_dir=args.cache_dir, snaps_per_batch=2)
    cal_test = _calibrate_arrays(
        raw_test["logits"], store_test.prior_logits.numpy(), store_test.h_arr_min.numpy(),
        _load_is_regional_col("test"), raw_test["logit_cancel"], store_test.prior_logit_cancel.numpy(), raw_test["L"],
        keep_L=False,
    )
    _save_pred_export("test", cal_test)
    del store_test, raw_test
    gc.collect()

    # Knock-on slice test
    store_ko = load_v2_store_with_priors("knockon_slice_test", scaler, "knockon_slice_test", cache_dir=args.cache_dir)
    raw_ko = predict_split_from_cache(model, "knockon_slice_test", store_ko, device=device, cache_dir=args.cache_dir, snaps_per_batch=2)
    cal_ko = _calibrate_arrays(
        raw_ko["logits"], store_ko.prior_logits.numpy(), store_ko.h_arr_min.numpy(),
        _load_is_regional_col("knockon_slice_test"), raw_ko["logit_cancel"], store_ko.prior_logit_cancel.numpy(), raw_ko["L"],
        keep_L=False,
    )
    _save_pred_export("knockon_slice_test", cal_ko)
    del store_ko, raw_ko
    gc.collect()

    # Transfers test (A & B)
    store_tr_a = load_v2_store_with_priors("transfers_test", scaler, "transfers_test_A", suffix="_A", cache_dir=args.cache_dir)
    store_tr_b = load_v2_store_with_priors("transfers_test", scaler, "transfers_test_B", suffix="_B", cache_dir=args.cache_dir)
    raw_tr = predict_split_from_cache(
        model, "transfers_test", (store_tr_a, store_tr_b), device=device, cache_dir=args.cache_dir, snaps_per_batch=128
    )
    cal_tr_a = _calibrate_arrays(
        raw_tr["logits_A"], store_tr_a.prior_logits.numpy(), store_tr_a.h_arr_min.numpy(),
        _load_is_regional_col("transfers_test", "_A"), raw_tr["logit_cancel_A"], store_tr_a.prior_logit_cancel.numpy(), raw_tr["L_A"],
    )
    cal_tr_b = _calibrate_arrays(
        raw_tr["logits_B"], store_tr_b.prior_logits.numpy(), store_tr_b.h_arr_min.numpy(),
        _load_is_regional_col("transfers_test", "_B"), raw_tr["logit_cancel_B"], store_tr_b.prior_logit_cancel.numpy(), raw_tr["L_B"],
    )
    _save_pred_export("transfers_test_A", cal_tr_a)
    _save_pred_export("transfers_test_B", cal_tr_b)
    del store_tr_a, store_tr_b, raw_tr
    gc.collect()

    # Sample routes test (arr & dep)
    store_sr_arr = load_v2_store_with_priors("sample_routes_test", scaler, "sample_routes_test", suffix="_arr", cache_dir=args.cache_dir)
    store_sr_dep = load_v2_store_with_priors("sample_routes_test", scaler, "sample_routes_test_dep", suffix="_dep", cache_dir=args.cache_dir)
    raw_sr = predict_split_from_cache(
        model, "sample_routes_test", (store_sr_arr, store_sr_dep), device=device, cache_dir=args.cache_dir, snaps_per_batch=64
    )
    cal_sr_arr = _calibrate_arrays(
        raw_sr["logits_arr"], store_sr_arr.prior_logits.numpy(), store_sr_arr.h_arr_min.numpy(),
        _load_is_regional_col("sample_routes_test", "_arr"), raw_sr["logit_cancel_arr"], store_sr_arr.prior_logit_cancel.numpy(), raw_sr["L_arr"],
    )
    cal_sr_dep = _calibrate_arrays(
        raw_sr["logits_dep"], store_sr_dep.prior_logits.numpy(), store_sr_dep.h_arr_min.numpy(),
        _load_is_regional_col("sample_routes_test", "_dep"), raw_sr["logit_cancel_dep"], store_sr_dep.prior_logit_cancel.numpy(), raw_sr["L_dep"],
    )
    _save_pred_export("sample_routes_test", cal_sr_arr)
    _save_pred_export("sample_routes_test_dep", cal_sr_dep)
    del store_sr_arr, store_sr_dep, raw_sr, model
    gc.collect()
    device_empty_cache(device)
    pred_export_s = round(time.time() - t_pred, 2)

    # Save Checkpoint & Calibrator
    ITER7_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "best_epoch": int(best_epoch),
            "history": history,
            "train_seconds": float(train_total_s),
            "edge_grad_report": edge_grad_report,
            "model_config": {
                "n_num_features": len(scaler["num_cols"]),
                "n_mask_features": len(scaler["nullable_cols"]),
                "n_cat_vocab": len(scaler["cat_vocab"]),
                "n_owner_vocab": len(scaler["owner_vocab"]),
                "d_model": 192,
                "n_heads": 6,
                "n_layers": 4,
                "d_ff": 384,
                "factor_dim": 16,
                "n_prior_extra": len(PRIOR_EXTRA_COLS),
                "dropout": 0.1,
                "max_factor_norm": 0.98,
            },
            "blend_cfg": blend_cfg,
            "best_temperature": float(best_T),
            "alpha_cancel": float(alpha_can),
            "cancel_cal_method": can_cal_method,
            "copula_alpha_by_horizon": alpha_by_h,
        },
        ITER7_MODEL_DIR / "iter7_best_ema.pt",
    )
    with (ITER7_MODEL_DIR / "cancel_calibrator.pkl").open("wb") as f:
        pickle.dump({"alpha_cancel": alpha_can, "method": can_cal_method, "calibrator": can_calibrator}, f)
    with (ITER7_PREDS_DIR / "preds_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(preds_manifest, f, indent=2)

    # 6. Held-Out Evaluation (Indep + Exact Discrete 16-Factor Copula MC)
    eval_con = duckdb.connect(config={"memory_limit": "2500MB", "threads": "4"})
    try:
        eval_ds = load_aligned_eval_datasets(
            con=eval_con,
            snap_dir=SNAPSHOT_V2_FILES["test"].parent,
            feat_dir=FEATURE_V2_FILES["test"].parent,
        )
    finally:
        eval_con.close()
    gc.collect()
    test_bundle = make_pmf_bundle(cal_test["pmf"], cal_test["p_cancel"], centers=BIN_CENTERS)
    ko_bundle = make_pmf_bundle(cal_ko["pmf"], cal_ko["p_cancel"], centers=BIN_CENTERS)
    tr_a_bundle = make_pmf_bundle(cal_tr_a["pmf"], cal_tr_a["p_cancel"], centers=BIN_CENTERS)
    tr_b_bundle = make_pmf_bundle(cal_tr_b["pmf"], cal_tr_b["p_cancel"], centers=BIN_CENTERS)
    sr_arr_bundle = make_pmf_bundle(cal_sr_arr["pmf"], cal_sr_arr["p_cancel"], centers=BIN_CENTERS)
    sr_dep_bundle = make_pmf_bundle(cal_sr_dep["pmf"], cal_sr_dep["p_cancel"], centers=BIN_CENTERS)

    extra_meta = {
        "architecture": "HetSTGATv2",
        "n_params": n_params,
        "full_epochs": args.full_epochs,
        "iris_epochs": args.iris_epochs,
        "epochs_completed": len(history) - 1,
        "best_epoch": int(best_epoch),
        "snaps_per_batch": args.snaps_per_batch,
        "lr": args.lr,
        "ema_decay": args.ema_decay,
        "blend_cfg": blend_cfg,
        "best_temperature": float(best_T),
        "alpha_cancel": float(alpha_can),
        "cancel_calibrator_method": can_cal_method,
        "copula_alpha_by_horizon": alpha_by_h,
        "edge_type_grad_norms": edge_grad_report,
        "edge_type_gates_test": edge_gate_report,
        "train_seconds": train_total_s,
        "pred_export_seconds": pred_export_s,
    }

    indep_payload = score_and_save_model(
        name="iter7_gnn_v2_indep",
        test_bundle=test_bundle,
        ko_bundle=ko_bundle,
        tr_A_bundle=tr_a_bundle,
        tr_B_bundle=tr_b_bundle,
        sr_bundle=(sr_arr_bundle, sr_dep_bundle),
        out_path=ITER7_RESULTS_PATH,
        eval_datasets=eval_ds,
        val_metrics=val_metrics,
        extra_meta=extra_meta,
    )

    t_cop = time.time()
    tr_df = eval_ds.transfers_test
    tr_buf = tr_df["sched_buffer_min"].to_numpy(dtype=np.float32)
    tr_mtr = tr_df["min_transfer_min"].to_numpy(dtype=np.float32)
    tr_y = tr_df["caught"].to_numpy(dtype=np.float64)
    tr_hb = tr_df["horizon_bucket"].to_numpy()

    p_catch_cop = compute_discrete_copula_transfer_probs_mc(
        cal_tr_a["pmf"], cal_tr_a["p_cancel"], cal_tr_a["L"],
        cal_tr_b["pmf"], cal_tr_b["p_cancel"], cal_tr_b["L"],
        tr_buf, tr_mtr,
        device=device, n_draws=args.mc_draws, chunk_size=8192, seed=args.seed,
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

    sr_cop_out = evaluate_sample_routes_discrete_copula(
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
        "model_name": "iter7_gnn_v2_discrete_copula",
        "mc_draws": args.mc_draws,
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
    free_after = check_disk_budget()
    total_s = round(time.time() - t_all, 2)

    indep_payload["copula_evaluation"] = copula_summary
    indep_payload["meta"]["peak_rss_gib"] = peak_rss
    indep_payload["meta"]["total_seconds"] = total_s
    with ITER7_RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(indep_payload, f, indent=2, ensure_ascii=False)

    meta_out = {
        **extra_meta,
        "preds_manifest": preds_manifest,
        "val_metrics": val_metrics,
        "indep_headline": indep_payload["headline"],
        "copula_evaluation": copula_summary,
        "peak_rss_gib": peak_rss,
        "free_disk_after_gib": round(free_after, 2),
        "total_seconds": total_s,
    }
    with (ITER7_MODEL_DIR / "model_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)

    print("\n=== ITER 7: INDEP vs EXACT DISCRETE 16-FACTOR COPULA MC ===", flush=True)
    print(
        f"Test Headline | CRPS={indep_payload['headline']['crps_min']:.4f} MAE={indep_payload['headline']['mae_min']:.4f} "
        f"KO_CRPS={indep_payload['headline']['ko_crps_min']:.4f} "
        f"FV={indep_payload['results']['snapshots_test']['by_service_group']['long_distance']['crps_min']:.4f} "
        f"RV={indep_payload['results']['snapshots_test']['by_service_group']['regional']['crps_min']:.4f}",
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
    print(f"[iter7] Complete in {total_s}s ({total_s/60:.2f} min) | peak_rss={peak_rss:.2f} GiB | free_disk={free_after:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
