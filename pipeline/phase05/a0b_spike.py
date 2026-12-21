"""Phase 0.5 Spike 1: A0b Zero-GBDT Ablation (HetSTGATv2 prior=0 vs GBDT prior).

Compares on `data/processed/gnn_cache_v2/`:
  - GBDT standalone (`gnn_cache_v2/priors/`: 50/50 iter5+iter6 delay + iter5 cancel)
  - Arm 1 (`lgb_prior`): exact `HetSTGATv2` stacking residually on `gnn_cache_v2/priors/`
  - Arm 2 (`zero_prior_base`): identical `HetSTGATv2` with all prior tensors zeroed
    (`prior_logits=None`, `prior_logit_cancel=None`, `prior_extra=None`, `has_prior=0`),
    `delta_reg_weight=0.0`, and pure-train scalar base-rate bias initialization
  - Arm 3 (`zero_prior_plr`): identical `HetSTGATv2` GNN backbone with `prior=None`,
    `delta_reg_weight=0.0`, base-rate bias init, plus an `asinh` + learnable periodic (PLR)
    numeric stem feeding a 2x-wider input MLP

Outputs:
  - Temp checkpoints under `.tmp/phase05_a0b/`
  - Structured results JSON under `data/processed/phase05_spikes/a0b_spike.json`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

# macOS OpenMP / BLAS guard before importing torch / sklearn / lightgbm
for _k, _v in (
    ("OMP_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
    ("KMP_DUPLICATE_LIB_OK", "TRUE"),
):
    os.environ.setdefault(_k, _v)

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pipeline.eval_harness import ece_10bin, roc_auc_score_fast  # noqa: E402
from pipeline.models.build_gnn_graphs_v2 import (  # noqa: E402
    CACHE_V2_DIR,
    FEATURE_V2_FILES,
    PRIOR_EXTRA_COLS,
    SNAPSHOT_V2_FILES,
)
from pipeline.models.common import (  # noqa: E402
    BIN_CENTERS,
    NUM_BINS,
    ROOT,
    apply_temperature_to_logits,
    compute_pmf_crps,
    compute_pmf_logloss,
    tune_pmf_temperature,
)
from pipeline.models.het_st_gat import (  # noqa: E402
    HetSTGATv2,
    SplitFeatureStore,
    collate_snapshot_batch,
    device_empty_cache,
    device_synchronize,
    load_scaler_stats,
    predict_split_from_cache,
    resolve_device,
)
from pipeline.models.train_iter3 import compute_indep_pmf_transfer_probs_fast  # noqa: E402
from pipeline.models.train_iter7_gnn_v2 import (  # noqa: E402
    CompositeGNNv2Loss,
    ModelEMA,
    _log_softmax_np,
    _sigmoid_np,
    compute_discrete_copula_transfer_probs_mc,
    load_v2_store_with_priors,
)

TMP_DIR = ROOT / ".tmp" / "phase05_a0b"
OUT_JSON = ROOT / "data" / "processed" / "phase05_spikes" / "a0b_spike.json"

DEFAULT_STRATIFIED_CHUNKS = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42]


def _peak_rss_gib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024**3)
    return float(rss) / (1024**2)


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_train_base_rate_biases(
    store_train: SplitFeatureStore,
    train_chunks: list[dict[str, Any]],
    chunk_indices: list[int],
    cache_dir: Path,
) -> tuple[torch.Tensor, float]:
    """Compute pure-train scalar class-prior biases (no GBDT) from the selected train chunks."""
    assert store_train.y_bin is not None and store_train.y_canceled is not None
    bin_counts = np.zeros(NUM_BINS, dtype=np.float64)
    n_can = 0.0
    n_tot = 0.0
    for c_idx in chunk_indices:
        ch = torch.load(cache_dir / train_chunks[c_idx]["file"], map_location="cpu", weights_only=True)
        ridx = ch["row_idx"].long()
        yc = store_train.y_canceled[ridx].numpy()
        yb = store_train.y_bin[ridx].numpy()
        nc = yc < 0.5
        if np.any(nc):
            bin_counts += np.bincount(yb[nc], minlength=NUM_BINS).astype(np.float64)
        n_can += float(yc.sum())
        n_tot += float(len(yc))
        del ch
    p_bins = (bin_counts + 1.0) / (bin_counts.sum() + float(NUM_BINS))
    delay_bias = np.log(p_bins)
    delay_bias = delay_bias - delay_bias.mean()
    p_can = float(np.clip(n_can / max(1.0, n_tot), 1e-5, 1.0 - 1e-5))
    cancel_bias = float(math.log(p_can / (1.0 - p_can)))
    return torch.tensor(delay_bias, dtype=torch.float32), cancel_bias


def _init_head_biases(model: nn.Module, delay_bias: torch.Tensor, cancel_bias: float) -> None:
    """Set scalar output biases to pure-train base rates for zero-prior neural arms."""
    inner = model.backbone if hasattr(model, "backbone") else model
    with torch.no_grad():
        inner.delay_head.bias.copy_(delay_bias.to(inner.delay_head.bias.device))
        inner.cancel_head.bias.fill_(cancel_bias)


class ZeroPriorWrapper(nn.Module):
    """Wraps HetSTGATv2 so ALL GBDT prior inputs are strictly ignored (passed as None)."""

    def __init__(self, backbone: HetSTGATv2) -> None:
        super().__init__()
        self.backbone = backbone
        self.factor_dim = backbone.factor_dim
        self.n_bins = backbone.n_bins

    def forward(
        self,
        x_num: torch.Tensor,
        x_mask: torch.Tensor,
        x_cat: torch.Tensor,
        h_arr_min: torch.Tensor,
        edge_index_dict: dict[str, torch.Tensor],
        edge_attr_dict: dict[str, torch.Tensor],
        prior_logits: torch.Tensor | None = None,
        prior_logit_cancel: torch.Tensor | None = None,
        prior_extra: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del prior_logits, prior_logit_cancel, prior_extra
        return self.backbone(
            x_num=x_num,
            x_mask=x_mask,
            x_cat=x_cat,
            h_arr_min=h_arr_min,
            edge_index_dict=edge_index_dict,
            edge_attr_dict=edge_attr_dict,
            prior_logits=None,
            prior_logit_cancel=None,
            prior_extra=None,
        )


class PLRZeroPriorHetSTGATv2(nn.Module):
    """Zero-prior HetSTGATv2 with an asinh + learnable periodic (PLR) 2x-wide numeric stem."""

    def __init__(
        self,
        n_num_features: int,
        n_mask_features: int,
        n_cat_vocab: int,
        n_owner_vocab: int,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 384,
        factor_dim: int = 16,
        n_prior_extra: int = 9,
        dropout: float = 0.1,
        k_freq: int = 8,
        plr_sigma: float = 0.5,
    ) -> None:
        super().__init__()
        self.k_freq = k_freq
        # Same GNN backbone architecture as Arm 1 & Arm 2
        self.backbone = HetSTGATv2(
            n_num_features=n_num_features,
            n_mask_features=n_mask_features,
            n_cat_vocab=n_cat_vocab,
            n_owner_vocab=n_owner_vocab,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            factor_dim=factor_dim,
            n_prior_extra=n_prior_extra,
            dropout=dropout,
        )
        self.factor_dim = self.backbone.factor_dim
        self.n_bins = self.backbone.n_bins
        # Learnable per-feature periodic frequencies over asinh-compressed numeric features
        self.plr_freqs = nn.Parameter(torch.randn(n_num_features, k_freq) * plr_sigma)
        stem_in_dim = n_num_features * (2 + 2 * k_freq) + n_mask_features
        stem_hid = 2 * d_model
        self.plr_stem = nn.Sequential(
            nn.Linear(stem_in_dim, stem_hid),
            nn.LayerNorm(stem_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(stem_hid, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        # Wider 2-layer fusion into the backbone's d_model before GNN blocks
        enc_in_dim = d_model + 8 + 16 + 4 + 16
        self.wider_input_mlp = nn.Sequential(
            nn.Linear(enc_in_dim, stem_hid),
            nn.LayerNorm(stem_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(stem_hid, d_model),
        )
        # Drop unused backbone input projections so parameter count reflects active graph accurately
        self.backbone.num_proj = nn.Identity()  # type: ignore[assignment]
        self.backbone.input_mlp = nn.Identity()  # type: ignore[assignment]

    def forward(
        self,
        x_num: torch.Tensor,
        x_mask: torch.Tensor,
        x_cat: torch.Tensor,
        h_arr_min: torch.Tensor,
        edge_index_dict: dict[str, torch.Tensor],
        edge_attr_dict: dict[str, torch.Tensor],
        prior_logits: torch.Tensor | None = None,
        prior_logit_cancel: torch.Tensor | None = None,
        prior_extra: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del prior_logits, prior_logit_cancel, prior_extra
        xn = x_num.clamp(-10.0, 10.0)
        xa = torch.asinh(xn)
        # [N, F_num, k_freq]
        angles = (2.0 * math.pi) * xa.unsqueeze(-1) * self.plr_freqs.unsqueeze(0)
        s = torch.sin(angles).flatten(1)
        c = torch.cos(angles).flatten(1)
        stem_in = torch.cat([xn, xa, s, c, x_mask], dim=-1)
        h_num = self.plr_stem(stem_in)

        b = self.backbone
        e_cat = b.emb_cat(x_cat[:, 0])
        e_own = b.emb_owner(x_cat[:, 1])
        e_tod = b.emb_tod(x_cat[:, 2])
        e_hor = b.horizon_enc(h_arr_min)

        h = self.wider_input_mlp(torch.cat([h_num, e_cat, e_own, e_tod, e_hor], dim=-1))
        for blk in b.blocks:
            h = blk(h, edge_index_dict, edge_attr_dict)

        h_out = b.norm_out(h)
        h_marg = b.marginal_mlp(h_out)
        delta_logits = b.delay_head(h_marg)
        delta_logit_cancel = b.cancel_head(h_marg).squeeze(-1)

        raw_l = b.factor_head(h_out)
        l_norm = torch.sqrt((raw_l * raw_l).sum(dim=-1, keepdim=True) + 1e-8)
        L = raw_l * (b.max_factor_norm * torch.tanh(l_norm) / l_norm)

        return {
            "logits": delta_logits,
            "delta_logits": delta_logits,
            "logit_cancel": delta_logit_cancel,
            "delta_logit_cancel": delta_logit_cancel,
            "L": L,
        }


def build_arm_model(
    arm: str,
    scaler: dict[str, Any],
    device: torch.device,
    delay_bias: torch.Tensor | None = None,
    cancel_bias: float | None = None,
) -> nn.Module:
    kw = dict(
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
    )
    if arm == "lgb_prior":
        return HetSTGATv2(**kw).to(device)
    if arm == "zero_prior_base":
        model: nn.Module = ZeroPriorWrapper(HetSTGATv2(**kw)).to(device)
    elif arm == "zero_prior_plr":
        model = PLRZeroPriorHetSTGATv2(**kw, k_freq=8, plr_sigma=0.5).to(device)
    elif arm == "zero_prior_plr_k16":
        model = PLRZeroPriorHetSTGATv2(**kw, k_freq=16, plr_sigma=0.5).to(device)
    else:
        raise ValueError(f"Unknown arm: {arm}")
    if delay_bias is not None and cancel_bias is not None:
        _init_head_biases(model, delay_bias, cancel_bias)
    return model


@torch.no_grad()
def verify_zero_prior_invariance(
    model: nn.Module,
    ch_val0: dict[str, Any],
    store_val: SplitFeatureStore,
    device: torch.device,
) -> float:
    """Confirm zero-prior arms produce bit-identical output when huge garbage priors are injected."""
    model.eval()
    batch = collate_snapshot_batch(ch_val0, [0], store_val, device=device)
    o1 = model(
        batch["x_num"],
        batch["x_mask"],
        batch["x_cat"],
        batch["h_arr_min"],
        batch["edge_index"],
        batch["edge_attr"],
        None,
        None,
        prior_extra=None,
    )
    o2 = model(
        batch["x_num"],
        batch["x_mask"],
        batch["x_cat"],
        batch["h_arr_min"],
        batch["edge_index"],
        batch["edge_attr"],
        torch.full_like(batch["prior_logits"], 999.0),
        torch.full_like(batch["prior_logit_cancel"], -999.0),
        prior_extra=torch.full_like(batch["prior_extra"], 999.0),
    )
    diff = max(
        float((o1["logits"] - o2["logits"]).abs().max().item()),
        float((o1["logit_cancel"] - o2["logit_cancel"]).abs().max().item()),
    )
    assert diff < 1e-5, f"Zero-prior invariance failed! max_abs_diff={diff}"
    return diff


def _summarize_pmf_cancel(
    pmf: np.ndarray,
    p_can: np.ndarray,
    y_delay: np.ndarray,
    y_bin: np.ndarray,
    y_cancel: np.ndarray,
    is_reg: np.ndarray | None = None,
    has_obs_up: np.ndarray | None = None,
    fast: bool = False,
) -> dict[str, Any]:
    nc = y_cancel < 0.5
    crps = compute_pmf_crps(pmf[nc], y_delay[nc])
    ll = compute_pmf_logloss(pmf[nc], y_bin[nc])
    p_gt6 = pmf[nc, 6:].sum(axis=1)
    p_gt15 = pmf[nc, 9:].sum(axis=1)
    br6 = float(np.mean((p_gt6 - (y_delay[nc] > 6.0)) ** 2))
    br15 = float(np.mean((p_gt15 - (y_delay[nc] > 15.0)) ** 2))

    can_br = float(np.mean((p_can - y_cancel) ** 2))
    can_auc = float(roc_auc_score_fast(y_cancel, p_can))
    can_ece = float(ece_10bin(y_cancel, p_can))

    out: dict[str, Any] = {
        "crps_min": round(crps, 5),
        "logloss": round(ll, 5),
        "brier_gt6": round(br6, 5),
        "brier_gt15": round(br15, 5),
        "cancel_brier": round(can_br, 6),
        "cancel_auc": round(can_auc, 5),
        "cancel_ece_10bin": round(can_ece, 6),
        "cancel_mean_pred": round(float(np.mean(p_can)), 5),
        "cancel_mean_actual": round(float(np.mean(y_cancel)), 5),
    }

    if not fast:
        mean_d = pmf[nc] @ BIN_CENTERS
        out["mae_min"] = round(float(np.mean(np.abs(mean_d - y_delay[nc]))), 5)
        out["bias_min"] = round(float(np.mean(mean_d - y_delay[nc])), 5)
        cdf = np.cumsum(pmf[nc], axis=1)
        cdf[:, -1] = 1.0
        q90 = BIN_CENTERS[np.argmax(cdf >= 0.90, axis=1)]
        out["cov_le_q90"] = round(float(np.mean(y_delay[nc] <= q90)), 4)

    if is_reg is not None:
        fv_nc = nc & (is_reg == 0)
        rv_nc = nc & (is_reg == 1)
        out["fv_crps"] = round(compute_pmf_crps(pmf[fv_nc], y_delay[fv_nc]), 5)
        out["rv_crps"] = round(compute_pmf_crps(pmf[rv_nc], y_delay[rv_nc]), 5)
        if not fast:
            out["fv_brier_gt6"] = round(
                float(np.mean((pmf[fv_nc, 6:].sum(axis=1) - (y_delay[fv_nc] > 6.0)) ** 2)), 5
            )
            out["rv_brier_gt6"] = round(
                float(np.mean((pmf[rv_nc, 6:].sum(axis=1) - (y_delay[rv_nc] > 6.0)) ** 2)), 5
            )

    if has_obs_up is not None and not fast:
        slices: dict[str, Any] = {}
        for v in (0, 1):
            m = has_obs_up == v
            m_nc = m & nc
            slices[f"obs_upstream_{v}"] = {
                "n_rows": int(m.sum()),
                "crps_min": round(compute_pmf_crps(pmf[m_nc], y_delay[m_nc]), 5),
                "cancel_mean_actual": round(float(np.mean(y_cancel[m])), 5),
                "cancel_mean_pred": round(float(np.mean(p_can[m])), 5),
                "cancel_bias": round(float(np.mean(p_can[m]) - np.mean(y_cancel[m])), 5),
                "cancel_brier": round(float(np.mean((p_can[m] - y_cancel[m]) ** 2)), 6),
                "cancel_auc": round(float(roc_auc_score_fast(y_cancel[m], p_can[m])), 5),
                "cancel_ece_10bin": round(float(ece_10bin(y_cancel[m], p_can[m])), 6),
            }
        out["obs_upstream_slices"] = slices

    return out


def _eval_transfers(
    pmf_a: np.ndarray,
    pcan_a: np.ndarray,
    L_a: np.ndarray | None,
    pmf_b: np.ndarray,
    pcan_b: np.ndarray,
    L_b: np.ndarray | None,
    tr_buf: np.ndarray,
    tr_mtr: np.ndarray,
    tr_y: np.ndarray,
    device: torch.device,
    mc_draws: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    p_ind = compute_indep_pmf_transfer_probs_fast(pmf_a, pcan_a, pmf_b, pcan_b, tr_buf, tr_mtr)
    p_ind_c = np.clip(p_ind, 1e-6, 1.0 - 1e-6)
    short_m = tr_buf <= (tr_mtr + 10.0)
    res: dict[str, Any] = {
        "indep": {
            "n_pairs": int(len(tr_y)),
            "actual_catch_rate": round(float(tr_y.mean()), 5),
            "pred_catch_rate": round(float(p_ind.mean()), 5),
            "brier": round(float(np.mean((p_ind - tr_y) ** 2)), 6),
            "roc_auc": round(float(roc_auc_score_fast(tr_y, p_ind)), 5),
            "ece_10bin": round(float(ece_10bin(tr_y, p_ind)), 6),
            "logloss": round(float(-np.mean(tr_y * np.log(p_ind_c) + (1.0 - tr_y) * np.log(1.0 - p_ind_c))), 6),
            "short_buffer_le16m_brier": round(float(np.mean((p_ind[short_m] - tr_y[short_m]) ** 2)), 6),
        }
    }
    if L_a is not None and L_b is not None:
        p_cop = compute_discrete_copula_transfer_probs_mc(
            pmf_a, pcan_a, L_a, pmf_b, pcan_b, L_b, tr_buf, tr_mtr,
            device=device, n_draws=mc_draws, chunk_size=8192, seed=seed,
        )
        rho = np.clip(np.sum(L_a * L_b, axis=-1), -0.95, 0.95)
        res["copula_mc_raw"] = {
            "mc_draws": int(mc_draws),
            "brier": round(float(np.mean((p_cop - tr_y) ** 2)), 6),
            "roc_auc": round(float(roc_auc_score_fast(tr_y, p_cop)), 5),
            "ece_10bin": round(float(ece_10bin(tr_y, p_cop)), 6),
            "short_buffer_le16m_brier": round(float(np.mean((p_cop[short_m] - tr_y[short_m]) ** 2)), 6),
            "rho_mean": round(float(rho.mean()), 4),
            "rho_p50": round(float(np.quantile(rho, 0.50)), 4),
            "rho_p90": round(float(np.quantile(rho, 0.90)), 4),
        }
    return res


@torch.no_grad()
def _eval_val_epoch(
    model: nn.Module,
    store_val: SplitFeatureStore,
    val_is_reg: np.ndarray,
    device: torch.device,
    cache_dir: Path,
    snaps_per_batch: int,
) -> dict[str, Any]:
    t0 = time.time()
    preds = predict_split_from_cache(
        model, "val", store_val, device=device, cache_dir=cache_dir, snaps_per_batch=snaps_per_batch, temperature=1.0
    )
    device_empty_cache(device)
    assert store_val.y_delay is not None and store_val.y_bin is not None and store_val.y_canceled is not None
    m = _summarize_pmf_cancel(
        preds["pmf"],
        preds["p_cancel"],
        store_val.y_delay.numpy(),
        store_val.y_bin.numpy(),
        store_val.y_canceled.numpy(),
        is_reg=val_is_reg,
        fast=True,
    )
    m["eval_seconds"] = round(time.time() - t0, 2)
    return m


def train_arm(
    arm: str,
    scaler: dict[str, Any],
    store_train: SplitFeatureStore,
    store_val: SplitFeatureStore,
    val_is_reg: np.ndarray,
    train_chunks: list[dict[str, Any]],
    chunk_indices: list[int],
    delay_bias: torch.Tensor,
    cancel_bias: float,
    ch_val0: dict[str, Any],
    device: torch.device,
    cache_dir: Path,
    epochs: int,
    snaps_per_batch: int,
    lr: float,
    weight_decay: float,
    warmup_frac: float,
    ema_decay: float,
    grad_clip: float,
    seed: int,
    log_every: int = 100,
    amp_bf16: bool = False,
    eval_spb_override: int | None = None,
    max_steps_per_ep: int | None = None,
) -> dict[str, Any]:
    _set_seed(seed)
    rng = np.random.default_rng(seed)

    if arm == "lgb_prior":
        model = build_arm_model(arm, scaler, device)
        delta_reg = 5e-4
        zero_inv_diff = None
    else:
        model = build_arm_model(arm, scaler, device, delay_bias=delay_bias, cancel_bias=cancel_bias)
        delta_reg = 0.0
        zero_inv_diff = verify_zero_prior_invariance(model, ch_val0, store_val, device)

    n_params = sum(p.numel() for p in model.parameters())
    criterion = CompositeGNNv2Loss(
        ce_weight=0.30,
        crps_weight=0.70,
        label_smoothing=0.02,
        cancel_weight=0.40,
        copula_weight=0.15,
        variogram_weight=0.0,
        transfer_brier_weight=0.0,
        delta_reg_weight=delta_reg,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    ema = ModelEMA(model, decay=ema_decay)

    steps_per_ep = sum(math.ceil(int(train_chunks[i]["n_snaps"]) / snaps_per_batch) for i in chunk_indices)
    total_steps = max(1, epochs * steps_per_ep)
    warmup_steps = max(1, int(round(warmup_frac * total_steps)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    eval_spb = eval_spb_override if eval_spb_override is not None else (1 if arm.startswith("zero_prior_plr") else 2)
    use_bf16 = bool(amp_bf16 and device.type == "cuda")

    print(
        f"\n[a0b][{arm}] Starting: params={n_params:,} | chunks={len(chunk_indices)} | "
        f"epochs={epochs} | steps/ep={steps_per_ep} | delta_reg={delta_reg} | lr={lr} | "
        f"bf16={use_bf16} | eval_spb={eval_spb} | zero_inv={zero_inv_diff}",
        flush=True,
    )

    ep0 = _eval_val_epoch(model, store_val, val_is_reg, device, cache_dir, snaps_per_batch=eval_spb)
    best_val_crps = ep0["crps_min"]
    best_epoch = 0
    best_state = ema.state_dict_cpu()
    history: list[dict[str, Any]] = [{"epoch": 0, **ep0}]
    print(
        f"[a0b][{arm}][ep 00 init] Val CRPS={ep0['crps_min']:.5f} (FV={ep0['fv_crps']:.5f}, RV={ep0['rv_crps']:.5f}) "
        f"LL={ep0['logloss']:.5f} Br6={ep0['brier_gt6']:.5f} Br15={ep0['brier_gt15']:.5f} "
        f"CanBr={ep0['cancel_brier']:.6f} CanAUC={ep0['cancel_auc']:.5f} ({ep0['eval_seconds']:.1f}s)",
        flush=True,
    )

    t_train = time.time()
    total_steps_done = 0
    for ep in range(1, epochs + 1):
        te = time.time()
        model.train()
        chunk_order = rng.permutation(chunk_indices)
        l_tot = l_del = l_can = l_cop = 0.0
        n_steps = 0

        for c_idx in chunk_order:
            ch = torch.load(cache_dir / train_chunks[int(c_idx)]["file"], map_location="cpu", weights_only=True)
            n_snaps = int(ch["n_snaps"])
            snap_perm = rng.permutation(n_snaps)
            for s0 in range(0, n_snaps, snaps_per_batch):
                sb = snap_perm[s0 : min(n_snaps, s0 + snaps_per_batch)]
                batch = collate_snapshot_batch(ch, sb, store_train, device=device)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(
                        batch["x_num"],
                        batch["x_mask"],
                        batch["x_cat"],
                        batch["h_arr_min"],
                        batch["edge_index"],
                        batch["edge_attr"],
                        batch["prior_logits"] if arm == "lgb_prior" else None,
                        batch["prior_logit_cancel"] if arm == "lgb_prior" else None,
                        prior_extra=batch["prior_extra"] if arm == "lgb_prior" else None,
                    )
                out_fp32 = {k: v.float() if torch.is_tensor(v) else v for k, v in out.items()}
                res = criterion(
                    out_fp32,
                    batch["y_delay"],
                    batch["y_bin"],
                    batch["y_canceled"],
                    sample_weight=None,
                    pair_index=batch["pair_index"],
                    training=True,
                )
                loss = res["loss"]
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss in {arm} ep={ep} step={n_steps}: {loss.item()}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                scheduler.step()
                ema.update(model)

                l_tot += float(loss.item())
                l_del += float(res["loss_delay"].item())
                l_can += float(res["loss_cancel"].item())
                l_cop += float(res["loss_copula"].item())
                n_steps += 1
                total_steps_done += 1

                del batch, out, res, loss
                if max_steps_per_ep is not None and n_steps >= max_steps_per_ep:
                    break
                if n_steps % 20 == 0:
                    device_empty_cache(device)
                if log_every > 0 and n_steps % log_every == 0:
                    print(
                        f"  [{arm} ep {ep:02d}/{epochs} step {n_steps:3d}/{steps_per_ep}] "
                        f"loss={l_tot/n_steps:.4f} (del={l_del/n_steps:.4f}, can={l_can/n_steps:.4f}, cop={l_cop/n_steps:.4f}) "
                        f"lr={scheduler.get_last_lr()[0]:.2e} dt={time.time()-te:.1f}s",
                        flush=True,
                    )
            del ch
            device_empty_cache(device)
        gc.collect()
        device_synchronize(device)
        ep_train_s = time.time() - te

        ema.apply_shadow(model)
        ep_val = _eval_val_epoch(model, store_val, val_is_reg, device, cache_dir, snaps_per_batch=eval_spb)
        improved = ep_val["crps_min"] < best_val_crps - 1e-6
        if improved:
            best_val_crps = ep_val["crps_min"]
            best_epoch = ep
            best_state = ema.state_dict_cpu()
        ema.restore(model)

        rec = {
            "epoch": ep,
            "train_loss": round(l_tot / max(1, n_steps), 5),
            "train_loss_delay": round(l_del / max(1, n_steps), 5),
            "train_loss_cancel": round(l_can / max(1, n_steps), 5),
            "train_loss_copula": round(l_cop / max(1, n_steps), 5),
            "train_seconds": round(ep_train_s, 2),
            "ms_per_step": round(ep_train_s * 1000.0 / max(1, n_steps), 1),
            **ep_val,
            "improved": bool(improved),
            "peak_rss_gib": round(_peak_rss_gib(), 2),
        }
        history.append(rec)
        print(
            f"[a0b][{arm}][ep {ep:02d}/{epochs}] train={rec['train_loss']:.4f} ({ep_train_s:.1f}s, {rec['ms_per_step']:.0f}ms/st) | "
            f"EMA Val CRPS={ep_val['crps_min']:.5f} (FV={ep_val['fv_crps']:.5f}, RV={ep_val['rv_crps']:.5f}) "
            f"LL={ep_val['logloss']:.5f} Br6={ep_val['brier_gt6']:.5f} Br15={ep_val['brier_gt15']:.5f} "
            f"CanBr={ep_val['cancel_brier']:.6f} CanAUC={ep_val['cancel_auc']:.5f} {'*' if improved else ''}",
            flush=True,
        )

    train_total_s = time.time() - t_train

    # Save lightweight best EMA checkpoint to .tmp/phase05_a0b/
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = TMP_DIR / f"{arm}_best_ema.pt"
    torch.save({"arm": arm, "state_dict": best_state, "best_epoch": best_epoch}, ckpt_path)

    # Tune pure temperature-only scaling strictly on Val (NO GBDT blending!)
    model.load_state_dict(best_state)
    model.eval()
    val_preds = predict_split_from_cache(
        model, "val", store_val, device=device, cache_dir=cache_dir, snaps_per_batch=eval_spb, temperature=1.0
    )
    assert store_val.y_delay is not None and store_val.y_canceled is not None
    nc_v = store_val.y_canceled.numpy() < 0.5
    val_lp_nc = _log_softmax_np(val_preds["logits"][nc_v])
    val_yd_nc = store_val.y_delay.numpy()[nc_v].astype(np.float64)
    best_t_only, _ = tune_pmf_temperature(val_lp_nc, val_yd_nc, np.zeros(len(val_yd_nc)), is_logits=True, sample_cap=300_000)
    val_t_crps = compute_pmf_crps(apply_temperature_to_logits(val_lp_nc, best_t_only), val_yd_nc)
    del val_preds, model, optimizer, ema, criterion, best_state
    gc.collect()
    device_empty_cache(device)

    # Detect whether validation curve was still descending meaningfully at final epoch
    ep_crps = [h["crps_min"] for h in history if h["epoch"] >= 1]
    last_delta = (ep_crps[-1] - ep_crps[-2]) if len(ep_crps) >= 2 else 0.0
    still_descending = bool(best_epoch == epochs and last_delta < -0.002)

    return {
        "arm": arm,
        "n_params": int(n_params),
        "delta_reg_weight": float(delta_reg),
        "zero_prior_invariance_diff": zero_inv_diff,
        "best_epoch": int(best_epoch),
        "best_val_crps_raw": round(float(best_val_crps), 5),
        "val_temp_only": round(float(best_t_only), 4),
        "val_crps_temp_only": round(float(val_t_crps), 5),
        "last_epoch_val_crps_delta": round(float(last_delta), 5),
        "still_descending_at_end": still_descending,
        "train_total_seconds": round(float(train_total_s), 2),
        "mean_train_sec_per_epoch": round(float(train_total_s / max(1, epochs)), 2),
        "total_steps": int(total_steps_done),
        "mean_ms_per_step": round(float(train_total_s * 1000.0 / max(1, total_steps_done)), 1),
        "ckpt_path": str(ckpt_path),
        "history": history,
    }


def _evaluate_all_test(
    arm_runs: dict[str, dict[str, Any]],
    scaler: dict[str, Any],
    device: torch.device,
    cache_dir: Path,
    mc_draws: int,
    seed: int,
) -> dict[str, Any]:
    """Load test / knockon_slice_test / transfers_test once and score GBDT + all 3 arms."""
    print("\n[a0b] Loading test, knockon_slice_test, and transfers_test for unified eval...", flush=True)
    store_test = load_v2_store_with_priors("test", scaler, "test", include_targets=True, cache_dir=cache_dir)
    test_is_reg = (
        pq.read_table(FEATURE_V2_FILES["test"], columns=["is_regional"])["is_regional"]
        .to_numpy(zero_copy_only=False)
        .astype(np.int8)
    )
    test_has_obs = (
        pq.read_table(SNAPSHOT_V2_FILES["test"], columns=["has_obs_upstream"])["has_obs_upstream"]
        .to_numpy(zero_copy_only=False)
        .astype(np.int8)
    )
    store_ko = load_v2_store_with_priors(
        "knockon_slice_test", scaler, "knockon_slice_test", include_targets=True, cache_dir=cache_dir
    )
    store_tr_a = load_v2_store_with_priors(
        "transfers_test", scaler, "transfers_test_A", suffix="_A", cache_dir=cache_dir
    )
    store_tr_b = load_v2_store_with_priors(
        "transfers_test", scaler, "transfers_test_B", suffix="_B", cache_dir=cache_dir
    )
    tr_tbl = pq.read_table(
        SNAPSHOT_V2_FILES["transfers_test"],
        columns=["sched_buffer_min", "min_transfer_min", "caught"],
    )
    tr_buf = tr_tbl["sched_buffer_min"].to_numpy(zero_copy_only=False).astype(np.float32)
    tr_mtr = tr_tbl["min_transfer_min"].to_numpy(zero_copy_only=False).astype(np.float32)
    tr_y = tr_tbl["caught"].to_numpy(zero_copy_only=False).astype(np.float64)
    del tr_tbl

    assert store_test.y_delay is not None and store_test.y_bin is not None and store_test.y_canceled is not None
    assert store_test.prior_logits is not None and store_test.prior_logit_cancel is not None
    assert store_ko.y_delay is not None and store_ko.y_bin is not None and store_ko.y_canceled is not None
    assert store_ko.prior_logits is not None and store_ko.prior_logit_cancel is not None
    assert store_tr_a.prior_logits is not None and store_tr_a.prior_logit_cancel is not None
    assert store_tr_b.prior_logits is not None and store_tr_b.prior_logit_cancel is not None

    y_d_t = store_test.y_delay.numpy()
    y_b_t = store_test.y_bin.numpy()
    y_c_t = store_test.y_canceled.numpy()
    y_d_k = store_ko.y_delay.numpy()
    y_b_k = store_ko.y_bin.numpy()
    y_c_k = store_ko.y_canceled.numpy()

    results: dict[str, Any] = {}

    # 1. GBDT standalone (exact priors stored in gnn_cache_v2/priors/: 50/50 iter5+iter6 delay, iter5 cancel)
    print("[a0b] Scoring gbdt_standalone (gnn_cache_v2/priors/)...", flush=True)
    p_d_t = F.softmax(store_test.prior_logits, dim=-1).numpy()
    p_c_t = _sigmoid_np(store_test.prior_logit_cancel.numpy())
    p_d_k = F.softmax(store_ko.prior_logits, dim=-1).numpy()
    p_c_k = _sigmoid_np(store_ko.prior_logit_cancel.numpy())
    p_d_ta = F.softmax(store_tr_a.prior_logits, dim=-1).numpy()
    p_c_ta = _sigmoid_np(store_tr_a.prior_logit_cancel.numpy())
    p_d_tb = F.softmax(store_tr_b.prior_logits, dim=-1).numpy()
    p_c_tb = _sigmoid_np(store_tr_b.prior_logit_cancel.numpy())

    gbdt_test = _summarize_pmf_cancel(
        p_d_t, p_c_t, y_d_t, y_b_t, y_c_t, is_reg=test_is_reg, has_obs_up=test_has_obs, fast=False
    )
    gbdt_ko = _summarize_pmf_cancel(p_d_k, p_c_k, y_d_k, y_b_k, y_c_k, fast=True)
    gbdt_tr = _eval_transfers(
        p_d_ta, p_c_ta, None, p_d_tb, p_c_tb, None, tr_buf, tr_mtr, tr_y, device, mc_draws=mc_draws, seed=seed
    )
    results["gbdt_standalone"] = {
        "source": "gnn_cache_v2/priors/ (50/50 iter5+iter6 delay logits, iter5 cancel logit)",
        "test": gbdt_test,
        "ko": {"crps_min": gbdt_ko["crps_min"], "cancel_brier": gbdt_ko["cancel_brier"], "cancel_auc": gbdt_ko["cancel_auc"]},
        "transfers_test": gbdt_tr,
    }
    del p_d_t, p_c_t, p_d_k, p_c_k, p_d_ta, p_c_ta, p_d_tb, p_c_tb

    # 2. Score each trained arm's best-Val EMA checkpoint (raw T=1.0, NO GBDT blend)
    nc_t = y_c_t < 0.5
    for arm, run in arm_runs.items():
        print(f"[a0b] Scoring {arm} (best_epoch={run['best_epoch']})...", flush=True)
        model = build_arm_model(arm, scaler, device)
        ck = torch.load(run["ckpt_path"], map_location="cpu", weights_only=True)
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval()
        eval_spb = 1 if arm.startswith("zero_prior_plr") else 2

        rt = predict_split_from_cache(
            model, "test", store_test, device=device, cache_dir=cache_dir, snaps_per_batch=eval_spb, temperature=1.0
        )
        m_test = _summarize_pmf_cancel(
            rt["pmf"], rt["p_cancel"], y_d_t, y_b_t, y_c_t, is_reg=test_is_reg, has_obs_up=test_has_obs, fast=False
        )
        # Also report Val-tuned temperature-only test CRPS (no GBDT blending)
        lp_nc_t = _log_softmax_np(rt["logits"][nc_t])
        t_val = float(run["val_temp_only"])
        m_test["crps_min_temp_only"] = round(
            compute_pmf_crps(apply_temperature_to_logits(lp_nc_t, t_val), y_d_t[nc_t]), 5
        )
        m_test["temp_only_T"] = round(t_val, 4)
        del rt, lp_nc_t

        rk = predict_split_from_cache(
            model, "knockon_slice_test", store_ko, device=device, cache_dir=cache_dir, snaps_per_batch=eval_spb, temperature=1.0
        )
        m_ko = _summarize_pmf_cancel(rk["pmf"], rk["p_cancel"], y_d_k, y_b_k, y_c_k, fast=True)
        del rk

        rtr = predict_split_from_cache(
            model, "transfers_test", (store_tr_a, store_tr_b), device=device, cache_dir=cache_dir, snaps_per_batch=128, temperature=1.0
        )
        m_tr = _eval_transfers(
            rtr["pmf_A"], rtr["p_cancel_A"], rtr["L_A"],
            rtr["pmf_B"], rtr["p_cancel_B"], rtr["L_B"],
            tr_buf, tr_mtr, tr_y, device, mc_draws=mc_draws, seed=seed,
        )
        del rtr, model, ck
        device_empty_cache(device)
        gc.collect()

        results[arm] = {
            "test": m_test,
            "ko": {"crps_min": m_ko["crps_min"], "cancel_brier": m_ko["cancel_brier"], "cancel_auc": m_ko["cancel_auc"]},
            "transfers_test": m_tr,
        }

    del store_test, store_ko, store_tr_a, store_tr_b
    gc.collect()
    return results


def _diff_summary(a: dict[str, Any], b: dict[str, Any]) -> dict[str, float]:
    """Return metric deltas (a - b) for key test metrics."""
    ta, tb = a["test"], b["test"]
    return {
        "crps_min": round(ta["crps_min"] - tb["crps_min"], 5),
        "fv_crps": round(ta["fv_crps"] - tb["fv_crps"], 5),
        "rv_crps": round(ta["rv_crps"] - tb["rv_crps"], 5),
        "ko_crps": round(a["ko"]["crps_min"] - b["ko"]["crps_min"], 5),
        "brier_gt6": round(ta["brier_gt6"] - tb["brier_gt6"], 5),
        "brier_gt15": round(ta["brier_gt15"] - tb["brier_gt15"], 5),
        "cancel_brier": round(ta["cancel_brier"] - tb["cancel_brier"], 6),
        "cancel_auc": round(ta["cancel_auc"] - tb["cancel_auc"], 5),
        "tr_indep_brier": round(
            a["transfers_test"]["indep"]["brier"] - b["transfers_test"]["indep"]["brier"], 6
        ),
        "tr_indep_auc": round(
            a["transfers_test"]["indep"]["roc_auc"] - b["transfers_test"]["indep"]["roc_auc"], 5
        ),
    }


def _recommend_decision(
    test_res: dict[str, Any],
    arm_runs: dict[str, dict[str, Any]],
) -> dict[str, str]:
    d21 = _diff_summary(test_res["zero_prior_base"], test_res["lgb_prior"])
    d31 = _diff_summary(test_res["zero_prior_plr"], test_res["lgb_prior"])
    best_zero_gap = min(d21["crps_min"], d31["crps_min"])
    best_zero_arm = "zero_prior_plr" if d31["crps_min"] <= d21["crps_min"] else "zero_prior_base"
    best_zero_can_auc_gap = max(d21["cancel_auc"], d31["cancel_auc"])
    best_zero_desc = arm_runs[best_zero_arm]["still_descending_at_end"]

    if best_zero_gap <= 0.005 and best_zero_can_auc_gap >= -0.003:
        rec = "drop GBDTs completely"
        reason = (
            f"{best_zero_arm} matched lgb_prior within {best_zero_gap:+.5f}m CRPS and "
            f"{best_zero_can_auc_gap:+.5f} cancel AUC with zero GBDT priors."
        )
    elif best_zero_desc and best_zero_gap <= 0.08:
        rec = "needs full GPU A0b run before deciding"
        reason = (
            f"{best_zero_arm} trails lgb_prior by {best_zero_gap:+.5f}m CRPS (cancel AUC "
            f"{best_zero_can_auc_gap:+.5f}) while still descending sharply at the final MPS epoch; "
            f"full 43-chunk / longer-epoch H100/L40S A0b run needed to settle asymptotic parity."
        )
    else:
        rec = "keep 1 lightweight LightGBM prior"
        reason = (
            f"Best zero-prior arm ({best_zero_arm}) trails lgb_prior by {best_zero_gap:+.5f}m CRPS "
            f"(cancel AUC {best_zero_can_auc_gap:+.5f}) — non-negligible gap on tabular/cancel splits."
        )
    return {"recommendation": rec, "best_zero_arm": best_zero_arm, "reason": reason}


def _load_reused_arm_from_ckpt_and_log(
    arm: str,
    ckpt_path: Path,
    log_path: Path,
    scaler: dict[str, Any],
    store_val: SplitFeatureStore,
    device: torch.device,
    cache_dir: Path,
) -> dict[str, Any]:
    """Reuse an already-completed arm checkpoint + parse its epoch history from the run log."""
    import re

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    best_epoch = int(ck["best_epoch"])
    history: list[dict[str, Any]] = []
    pat_init = re.compile(
        rf"\[a0b\]\[{re.escape(arm)}\]\[ep 00 init\] Val CRPS=([0-9.]+) \(FV=([0-9.]+), RV=([0-9.]+)\) "
        r"LL=([0-9.]+) Br6=([0-9.]+) Br15=([0-9.]+) CanBr=([0-9.]+) CanAUC=([0-9.]+) \(([0-9.]+)s\)"
    )
    pat_ep = re.compile(
        rf"\[a0b\]\[{re.escape(arm)}\]\[ep (\d+)/(\d+)\] train=([0-9.]+) \(([0-9.]+)s, ([0-9.]+)ms/st\) \| "
        r"EMA Val CRPS=([0-9.]+) \(FV=([0-9.]+), RV=([0-9.]+)\) LL=([0-9.]+) Br6=([0-9.]+) Br15=([0-9.]+) "
        r"CanBr=([0-9.]+) CanAUC=([0-9.]+)( \*|)"
    )
    for line in log_path.read_text(encoding="utf-8").splitlines():
        m0 = pat_init.search(line)
        if m0:
            history.append(
                {
                    "epoch": 0,
                    "crps_min": float(m0.group(1)),
                    "fv_crps": float(m0.group(2)),
                    "rv_crps": float(m0.group(3)),
                    "logloss": float(m0.group(4)),
                    "brier_gt6": float(m0.group(5)),
                    "brier_gt15": float(m0.group(6)),
                    "cancel_brier": float(m0.group(7)),
                    "cancel_auc": float(m0.group(8)),
                    "eval_seconds": float(m0.group(9)),
                }
            )
            continue
        me = pat_ep.search(line)
        if me:
            history.append(
                {
                    "epoch": int(me.group(1)),
                    "train_loss": float(me.group(3)),
                    "train_seconds": float(me.group(4)),
                    "ms_per_step": float(me.group(5)),
                    "crps_min": float(me.group(6)),
                    "fv_crps": float(me.group(7)),
                    "rv_crps": float(me.group(8)),
                    "logloss": float(me.group(9)),
                    "brier_gt6": float(me.group(10)),
                    "brier_gt15": float(me.group(11)),
                    "cancel_brier": float(me.group(12)),
                    "cancel_auc": float(me.group(13)),
                    "improved": bool(me.group(14).strip() == "*"),
                }
            )

    model = build_arm_model(arm, scaler, device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    eval_spb = 1 if arm.startswith("zero_prior_plr") else 2
    val_preds = predict_split_from_cache(
        model, "val", store_val, device=device, cache_dir=cache_dir, snaps_per_batch=eval_spb, temperature=1.0
    )
    assert store_val.y_delay is not None and store_val.y_canceled is not None
    nc_v = store_val.y_canceled.numpy() < 0.5
    val_lp_nc = _log_softmax_np(val_preds["logits"][nc_v])
    val_yd_nc = store_val.y_delay.numpy()[nc_v].astype(np.float64)
    best_t_only, _ = tune_pmf_temperature(val_lp_nc, val_yd_nc, np.zeros(len(val_yd_nc)), is_logits=True, sample_cap=300_000)
    val_t_crps = compute_pmf_crps(apply_temperature_to_logits(val_lp_nc, best_t_only), val_yd_nc)
    del val_preds, model, ck
    device_empty_cache(device)

    ep_recs = [h for h in history if h["epoch"] >= 1]
    ep_crps = [h["crps_min"] for h in ep_recs]
    best_val_crps = min(h["crps_min"] for h in history) if history else float("nan")
    last_delta = (ep_crps[-1] - ep_crps[-2]) if len(ep_crps) >= 2 else 0.0
    train_total_s = sum(h.get("train_seconds", 0.0) for h in ep_recs)
    n_ep = len(ep_recs)
    return {
        "arm": arm,
        "reused_from_ckpt": str(ckpt_path),
        "reused_from_log": str(log_path),
        "n_params": int(n_params),
        "delta_reg_weight": 5e-4 if arm == "lgb_prior" else 0.0,
        "zero_prior_invariance_diff": None,
        "best_epoch": best_epoch,
        "best_val_crps_raw": round(float(best_val_crps), 5),
        "val_temp_only": round(float(best_t_only), 4),
        "val_crps_temp_only": round(float(val_t_crps), 5),
        "last_epoch_val_crps_delta": round(float(last_delta), 5),
        "still_descending_at_end": bool(best_epoch == n_ep and last_delta < -0.002),
        "train_total_seconds": round(float(train_total_s), 2),
        "mean_train_sec_per_epoch": round(float(train_total_s / max(1, n_ep)), 2),
        "total_steps": int(413 * n_ep),
        "mean_ms_per_step": round(float(train_total_s * 1000.0 / max(1, 413 * n_ep)), 1),
        "ckpt_path": str(ckpt_path),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--snaps-per-batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--warmup-frac", type=float, default=0.06)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mc-draws", type=int, default=2000)
    parser.add_argument("--chunks", type=str, default=",".join(str(i) for i in DEFAULT_STRATIFIED_CHUNKS))
    parser.add_argument("--arms", type=str, default="lgb_prior,zero_prior_base,zero_prior_plr")
    parser.add_argument("--reuse-lgb-ckpt", type=Path, default=None)
    parser.add_argument("--reuse-lgb-log", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    parser.add_argument("--log-every", type=int, default=150)
    parser.add_argument("--amp-bf16", action="store_true", help="Enable CUDA bfloat16 autocast (loss in FP32)")
    parser.add_argument("--eval-spb", type=int, default=None, help="Override val snaps_per_batch")
    parser.add_argument("--max-steps-per-ep", type=int, default=None, help="Cap steps/epoch for smoke testing")
    args = parser.parse_args()

    t_all = time.time()
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    cache_dir = CACHE_V2_DIR
    chunk_indices = [int(x.strip()) for x in args.chunks.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]

    cm = json.loads((cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    train_chunks = list(cm["splits"]["train"]["chunks"])
    scaler = load_scaler_stats(cache_dir)

    print(
        f"[a0b] Phase 0.5 Spike 1 starting | device={device} | arms={arms} | "
        f"chunks={len(chunk_indices)} {chunk_indices} | epochs={args.epochs} | "
        f"spb={args.snaps_per_batch} | lr={args.lr} | seed={args.seed}",
        flush=True,
    )

    t_load = time.time()
    store_val = load_v2_store_with_priors("val", scaler, "val", include_targets=True, cache_dir=cache_dir)
    val_is_reg = (
        pq.read_table(FEATURE_V2_FILES["val"], columns=["is_regional"])["is_regional"]
        .to_numpy(zero_copy_only=False)
        .astype(np.int8)
    )
    ch_val0 = torch.load(cache_dir / cm["splits"]["val"]["chunks"][0]["file"], map_location="cpu", weights_only=True)
    store_train = load_v2_store_with_priors("train", scaler, "train_oof", include_targets=True, cache_dir=cache_dir)
    delay_bias, cancel_bias = _compute_train_base_rate_biases(store_train, train_chunks, chunk_indices, cache_dir)
    print(
        f"[a0b] Loaded train ({len(store_train.x_num):,} rows) & val ({len(store_val.x_num):,} rows) "
        f"in {time.time() - t_load:.1f}s | peak_rss={_peak_rss_gib():.2f} GiB | "
        f"train_subset cancel_bias={cancel_bias:.3f} (p={_sigmoid_np(np.array([cancel_bias]))[0]:.5f})",
        flush=True,
    )

    # Record selected chunk metadata
    selected_chunk_meta = [
        {
            "idx": i,
            "file": train_chunks[i]["file"],
            "n_snaps": int(train_chunks[i]["n_snaps"]),
            "n_nodes": int(train_chunks[i]["n_nodes"]),
            "min_t_now": train_chunks[i]["min_t_now"],
            "max_t_now": train_chunks[i]["max_t_now"],
        }
        for i in chunk_indices
    ]

    arm_runs: dict[str, dict[str, Any]] = {}
    for arm in arms:
        if arm == "lgb_prior" and args.reuse_lgb_ckpt is not None and args.reuse_lgb_log is not None:
            print(f"[a0b][lgb_prior] Reusing completed ckpt {args.reuse_lgb_ckpt} & log {args.reuse_lgb_log}...", flush=True)
            arm_runs[arm] = _load_reused_arm_from_ckpt_and_log(
                arm=arm,
                ckpt_path=args.reuse_lgb_ckpt,
                log_path=args.reuse_lgb_log,
                scaler=scaler,
                store_val=store_val,
                device=device,
                cache_dir=cache_dir,
            )
            print(
                f"[a0b][lgb_prior] Reused best_epoch={arm_runs[arm]['best_epoch']} "
                f"val_crps_raw={arm_runs[arm]['best_val_crps_raw']:.5f} "
                f"val_T={arm_runs[arm]['val_temp_only']:.4f} "
                f"({len(arm_runs[arm]['history'])} history entries)",
                flush=True,
            )
            continue
        arm_runs[arm] = train_arm(
            arm=arm,
            scaler=scaler,
            store_train=store_train,
            store_val=store_val,
            val_is_reg=val_is_reg,
            train_chunks=train_chunks,
            chunk_indices=chunk_indices,
            delay_bias=delay_bias,
            cancel_bias=cancel_bias,
            ch_val0=ch_val0,
            device=device,
            cache_dir=cache_dir,
            epochs=args.epochs,
            snaps_per_batch=args.snaps_per_batch,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_frac=args.warmup_frac,
            ema_decay=args.ema_decay,
            grad_clip=args.grad_clip,
            seed=args.seed,
            log_every=args.log_every,
            amp_bf16=args.amp_bf16,
            eval_spb_override=args.eval_spb,
            max_steps_per_ep=args.max_steps_per_ep,
        )

    # Free train & val stores before loading test/KO/transfers
    del store_train, store_val, ch_val0
    gc.collect()
    device_empty_cache(device)

    test_res = _evaluate_all_test(
        arm_runs=arm_runs,
        scaler=scaler,
        device=device,
        cache_dir=cache_dir,
        mc_draws=args.mc_draws,
        seed=args.seed,
    )

    deltas: dict[str, Any] = {}
    if "zero_prior_base" in test_res and "lgb_prior" in test_res:
        deltas["zero_prior_base_minus_lgb_prior"] = _diff_summary(test_res["zero_prior_base"], test_res["lgb_prior"])
    if "zero_prior_plr" in test_res and "lgb_prior" in test_res:
        deltas["zero_prior_plr_minus_lgb_prior"] = _diff_summary(test_res["zero_prior_plr"], test_res["lgb_prior"])
    if "zero_prior_plr" in test_res and "zero_prior_base" in test_res:
        deltas["zero_prior_plr_minus_zero_prior_base"] = _diff_summary(
            test_res["zero_prior_plr"], test_res["zero_prior_base"]
        )
    if "zero_prior_base" in test_res:
        deltas["zero_prior_base_minus_gbdt"] = _diff_summary(test_res["zero_prior_base"], test_res["gbdt_standalone"])
    if "zero_prior_plr" in test_res:
        deltas["zero_prior_plr_minus_gbdt"] = _diff_summary(test_res["zero_prior_plr"], test_res["gbdt_standalone"])
    if "lgb_prior" in test_res:
        deltas["lgb_prior_minus_gbdt"] = _diff_summary(test_res["lgb_prior"], test_res["gbdt_standalone"])

    decision = (
        _recommend_decision(test_res, arm_runs)
        if all(k in test_res for k in ("lgb_prior", "zero_prior_base", "zero_prior_plr"))
        else {"recommendation": "incomplete_arms", "reason": f"Ran arms={arms}"}
    )

    # Load published v2 reference benchmarks for context (read-only)
    published_ref: dict[str, Any] = {}
    for bname in ("iter5_results.json", "iter6_results.json", "iter7_results.json"):
        bp = ROOT / "data" / "processed" / "benchmarks" / bname
        if bp.exists():
            bd = json.loads(bp.read_text(encoding="utf-8"))
            published_ref[bname.replace("_results.json", "")] = {
                "crps_min": bd.get("headline", {}).get("crps_min"),
                "ko_crps_min": bd.get("headline", {}).get("ko_crps_min"),
                "brier_cancel": bd.get("headline", {}).get("brier_cancel"),
                "tr_brier": bd.get("headline", {}).get("tr_brier"),
                "tr_roc_auc": bd.get("headline", {}).get("tr_roc_auc"),
            }

    payload: dict[str, Any] = {
        "spike": "Phase 0.5 Spike 1: A0b Zero-GBDT Ablation",
        "config": {
            "device": str(device),
            "cache_dir": str(cache_dir),
            "n_train_chunks_used": len(chunk_indices),
            "n_train_chunks_total": len(train_chunks),
            "total_nodes_in_selected_chunks": int(sum(c["n_nodes"] for c in selected_chunk_meta)),
            "total_snaps_in_selected_chunks": int(sum(c["n_snaps"] for c in selected_chunk_meta)),
            "selected_chunks": selected_chunk_meta,
            "epochs": args.epochs,
            "snaps_per_batch": args.snaps_per_batch,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_frac": args.warmup_frac,
            "ema_decay": args.ema_decay,
            "grad_clip": args.grad_clip,
            "seed": args.seed,
            "mc_draws": args.mc_draws,
            "notes": [
                "All test metrics are pure EMA outputs (T=1.0, NO post-hoc blending with GBDT priors).",
                "delta_reg_weight=5e-4 for lgb_prior (exact iter7 residual regularizer), 0.0 for zero_prior_* arms.",
                "zero_prior_* arms initialize delay_head.bias = log(train_subset_bin_freq) and cancel_head.bias = logit(train_subset_cancel_rate) (pure train, zero GBDT).",
                "gnn_cache_v2/priors/ uses 50/50 iter5(LGB)+iter6(XGB/Cat) delay logits and iter5 cancel logit.",
            ],
        },
        "arm_runs": arm_runs,
        "results": test_res,
        "deltas": deltas,
        "decision": decision,
        "published_v2_references": published_ref,
        "peak_rss_gib": round(_peak_rss_gib(), 2),
        "total_wall_seconds": round(time.time() - t_all, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Compact stdout summary table
    print("\n=== A0b ZERO-GBDT ABLATION SUMMARY (TEST, RAW T=1.0) ===", flush=True)
    hdr = f"{'Model':<18} {'Params':>9} {'CRPS':>7} {'FV':>7} {'RV':>7} {'KO':>7} {'Br>6':>7} {'Br>15':>7} {'CanBr':>8} {'CanAUC':>7} {'TrBr':>8} {'TrAUC':>7} {'Wall':>6}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for key in ["gbdt_standalone", *arms]:
        if key not in test_res:
            continue
        t = test_res[key]["test"]
        ko = test_res[key]["ko"]["crps_min"]
        tr = test_res[key]["transfers_test"]["indep"]
        params = "-" if key == "gbdt_standalone" else f"{arm_runs[key]['n_params']/1e6:.2f}M"
        wall = "-" if key == "gbdt_standalone" else f"{arm_runs[key]['train_total_seconds']:.0f}s"
        print(
            f"{key:<18} {params:>9} {t['crps_min']:>7.4f} {t['fv_crps']:>7.4f} {t['rv_crps']:>7.4f} {ko:>7.4f} "
            f"{t['brier_gt6']:>7.5f} {t['brier_gt15']:>7.5f} {t['cancel_brier']:>8.6f} {t['cancel_auc']:>7.5f} "
            f"{tr['brier']:>8.6f} {tr['roc_auc']:>7.5f} {wall:>6}",
            flush=True,
        )
    print(f"\nDecision: {decision['recommendation']} — {decision['reason']}", flush=True)
    print(f"Saved: {args.out_json} | total_wall={payload['total_wall_seconds']:.1f}s | peak_rss={payload['peak_rss_gib']:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
