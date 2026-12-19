"""Phase 3 Iteration 2: Tier 1+2 Full Propagation + Dual GBDT + MPS Direct-CRPS Residual MLP.

Features:
  - Tier 1 (77 cols) + Tier 2 (36 cols: Umlauf Turnarounds, OSM/ORM Topology & Overtaking, Causal DWD Weather)
  - Horizon clamp: `h_arr_min` clamped at `<= 210.0m` (+ recomputed `log1p_h_arr_min`, `sqrt_h_arr_min`)
    to prevent out-of-range extrapolation bias on long-distance sample routes
  - Val Weather Drift Ablation (Watchdog #11 Guardrail): benchmarks with vs without raw `wx_temp_c`
  - Preserves `np.nan` for trees (`fill_nan=False`) + deterministic causal cross-interactions
  - Model A: Uncapped 20-bin LightGBM (num_leaves=95, max 200 rounds, early_stopping=25)
  - Model B: Diverse 2nd family XGBoost `hist` 20-class (`max_bin=255`, `max_depth=6`, `enable_categorical=False`)
  - Model C: Apple Silicon MPS Direct-CRPS+CE Residual MLP (`0.35 * Weighted_CE + 0.65 * Weighted_CRPS_disc`)
    executed in a clean isolated `--mlp-worker` subprocess (prevents macOS dual `libomp.dylib` collision
    between LightGBM/sklearn and PyTorch MPS)
  - Upgraded Cancellation: `CatBoostClassifier(iterations=350, depth=7)` on all 5.03M rows + 2-fold OOF + GroupKFold Val calibration
  - Exports compact `float16` OOF & held-out stacking logits under `data/processed/models/iter2/stack_logits/`

Outputs:
  - Model artifacts & stack_logits/: `data/processed/models/iter2/`
  - Held-out benchmark JSON: `data/processed/benchmarks/iter2_results.json`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# NOTE: Heavy ML imports (`lightgbm`, `xgboost`, `catboost`, `sklearn`, `torch`, `common`)
# are intentionally deferred so the `--mlp-worker` subprocess ONLY loads `torch` + `numpy`,
# and the main GBDT process NEVER loads `torch`, completely avoiding macOS dual-libomp deadlocks.

NUM_BINS = 20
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
BIN_CENTERS = np.array(
    [
        0.0, 1.0, 2.0, 3.0, 4.0, 5.5, 7.5, 10.0, 13.5, 18.0,
        23.5, 31.0, 40.5, 53.0, 68.0, 85.5, 108.0, 135.5, 165.5, 210.0,
    ],
    dtype=np.float64,
)
BIN_EDGES_INNER = np.array(
    [
        0.5, 1.5, 2.5, 3.5, 4.5, 6.5, 8.5, 11.5, 15.5, 20.5,
        26.5, 35.5, 45.5, 60.5, 75.5, 95.5, 120.5, 150.5, 180.5,
    ],
    dtype=np.float64,
)
ENGINEERED_COLS = [
    "umlauf_lag_ratio",
    "umlauf_net_delay",
    "overtake_x_ris",
    "freeze_x_turnaround",
    "ris_vs_umlauf_lb",
    "conflict_net_delay",
]
ENGINEERED_NULLABLE = frozenset({"umlauf_lag_ratio", "umlauf_net_delay"})
ALL_NULLABLE_COLS = NULLABLE_CONTINUOUS_COLS | ENGINEERED_NULLABLE
MIN_FREE_BYTES = 10 * 1024**3


def _np_apply_temperature_to_logits(logits: np.ndarray, temperature: float) -> np.ndarray:
    t = max(1e-4, float(temperature))
    scaled = np.asarray(logits, dtype=np.float64) / t
    scaled -= np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(scaled)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _np_compute_pmf_crps(pmf: np.ndarray, y_true: np.ndarray, chunk_size: int = 200_000) -> float:
    c = BIN_CENTERS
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


def _np_compute_pmf_logloss(pmf: np.ndarray, y_bin: np.ndarray, eps: float = 1e-12) -> float:
    n = len(y_bin)
    idx = np.arange(n)
    p = np.clip(np.asarray(pmf, dtype=np.float64)[idx, y_bin], eps, 1.0)
    return float(-np.mean(np.log(p)))


def _eval_pmf_metrics(
    pmf_nc: np.ndarray,
    y_delay_nc: np.ndarray,
    y_bin_nc: np.ndarray,
) -> dict[str, float]:
    crps = _np_compute_pmf_crps(pmf_nc, y_delay_nc)
    ll = _np_compute_pmf_logloss(pmf_nc, y_bin_nc)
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


def fit_train_scaler(
    X_train: np.ndarray,
    cols: list[str],
    cat_vocab_len: int,
    owner_vocab_len: int,
) -> dict[str, Any]:
    """Fit imputation + mean/std strictly on Train for the Residual MLP."""
    num_indices = [i for i, c in enumerate(cols) if c not in ALL_CATEGORICAL_COLS]
    num_cols = [cols[i] for i in num_indices]
    cat_indices = [cols.index(c) for c in ALL_CATEGORICAL_COLS]
    nullable_in_num = [c for c in num_cols if c in ALL_NULLABLE_COLS]

    impute_vals = np.zeros(len(num_cols), dtype=np.float32)
    means = np.zeros(len(num_cols), dtype=np.float32)
    stds = np.ones(len(num_cols), dtype=np.float32)

    for j, (col_idx, cname) in enumerate(zip(num_indices, num_cols)):
        arr = X_train[:, col_idx]
        fin = np.isfinite(arr)
        if cname.endswith("_age_min"):
            fill = np.float32(-1.0)
        elif cname.startswith("wx_"):
            fill = np.float32(np.median(arr[fin])) if np.any(fin) else np.float32(0.0)
        else:
            fill = np.float32(0.0)
        impute_vals[j] = fill
        if not np.all(fin):
            arr = arr.copy()
            arr[~fin] = fill
        m = float(np.mean(arr, dtype=np.float64))
        v = float(np.var(arr, dtype=np.float64))
        means[j] = np.float32(m)
        stds[j] = np.float32(max(1e-4, math.sqrt(v)))

    return {
        "cols": cols,
        "num_indices": num_indices,
        "num_cols": num_cols,
        "cat_indices": cat_indices,
        "nullable_cols": nullable_in_num,
        "nullable_col_indices": [cols.index(c) for c in nullable_in_num],
        "impute_vals": impute_vals,
        "mean": means,
        "std": stds,
        "cat_vocab_max": cat_vocab_len - 1,
        "owner_vocab_max": owner_vocab_len - 1,
    }


def transform_for_mlp(
    X: np.ndarray,
    scaler: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert raw feature matrix (with NaNs) to (x_num_std, x_mask, x_cat) for PyTorch MLP."""
    n = len(X)
    num_indices = scaler["num_indices"]
    impute_vals = scaler["impute_vals"]
    means = scaler["mean"]
    stds = scaler["std"]

    x_num = np.empty((n, len(num_indices)), dtype=np.float32)
    for j, col_idx in enumerate(num_indices):
        arr = X[:, col_idx]
        bad = ~np.isfinite(arr)
        if np.any(bad):
            arr = arr.copy()
            arr[bad] = impute_vals[j]
        z = (arr - means[j]) / stds[j]
        x_num[:, j] = np.clip(z, np.float32(-12.0), np.float32(12.0))

    null_indices = scaler["nullable_col_indices"]
    x_mask = np.empty((n, len(null_indices)), dtype=np.float32)
    for j, col_idx in enumerate(null_indices):
        x_mask[:, j] = (~np.isfinite(X[:, col_idx])).astype(np.float32)

    cat_indices = scaler["cat_indices"]
    x_cat = np.empty((n, 3), dtype=np.int64)
    x_cat[:, 0] = np.clip(np.nan_to_num(X[:, cat_indices[0]], nan=0.0).astype(np.int64), 0, scaler["cat_vocab_max"])
    x_cat[:, 1] = np.clip(np.nan_to_num(X[:, cat_indices[1]], nan=0.0).astype(np.int64), 0, scaler["owner_vocab_max"])
    x_cat[:, 2] = np.clip(np.nan_to_num(X[:, cat_indices[2]], nan=0.0).astype(np.int64), 0, 4)
    return x_num, x_mask, x_cat


# ---------------------------------------------------------------------------
# Isolated PyTorch MPS Worker (NEVER imports lgb/xgb/cb/sklearn/common)
# ---------------------------------------------------------------------------


def run_mlp_worker(worker_dir: Path, model_out_path: Path) -> None:
    """Execute Model C (Direct-CRPS+CE Residual MLP) in an isolated PyTorch MPS process."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResidualMLPBlock(nn.Module):
        def __init__(self, d_model: int, dropout: float = 0.15) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d_model)
            self.fc1 = nn.Linear(d_model, d_model * 2)
            self.fc2 = nn.Linear(d_model * 2, d_model)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            h = F.silu(self.fc1(h))
            h = self.drop(h)
            h = self.fc2(h)
            return x + self.drop(h)

    class ResidualCRPSMLP(nn.Module):
        def __init__(
            self,
            n_num: int,
            n_mask: int,
            n_cat_vocab: int,
            n_owner_vocab: int,
            n_bins: int = NUM_BINS,
            d_model: int = 192,
            n_blocks: int = 2,
            dropout: float = 0.15,
        ) -> None:
            super().__init__()
            self.emb_cat = nn.Embedding(n_cat_vocab, 8)
            self.emb_own = nn.Embedding(n_owner_vocab, 24)
            self.emb_tod = nn.Embedding(5, 8)

            in_dim = n_num + n_mask + n_bins + 8 + 24 + 8
            self.in_proj = nn.Sequential(
                nn.Linear(in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.blocks = nn.ModuleList([ResidualMLPBlock(d_model, dropout=dropout) for _ in range(n_blocks)])
            self.out_norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, n_bins)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

        def forward(
            self,
            x_num: torch.Tensor,
            x_mask: torch.Tensor,
            x_cat: torch.Tensor,
            prior_logits: torch.Tensor,
            return_delta: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            pr_norm = F.log_softmax(prior_logits, dim=-1)
            p_in = pr_norm.clamp(-15.0, 15.0) * 0.1
            e = torch.cat(
                [
                    x_num,
                    x_mask,
                    p_in,
                    self.emb_cat(x_cat[:, 0]),
                    self.emb_own(x_cat[:, 1]),
                    self.emb_tod(x_cat[:, 2]),
                ],
                dim=-1,
            )
            h = self.in_proj(e)
            for blk in self.blocks:
                h = blk(h)
            delta = self.head(F.silu(self.out_norm(h)))
            out = pr_norm + delta
            if return_delta:
                return out, delta
            return out

    class ProperDelayCRPSLoss(nn.Module):
        def __init__(
            self,
            ce_weight: float = 0.35,
            crps_weight: float = 0.65,
            delta_reg: float = 1e-2,
        ) -> None:
            super().__init__()
            self.ce_weight = ce_weight
            self.crps_weight = crps_weight
            self.delta_reg = delta_reg
            centers = torch.tensor(BIN_CENTERS, dtype=torch.float32)
            diff_mat = torch.abs(centers[:, None] - centers[None, :])
            self.register_buffer("bin_centers", centers)
            self.register_buffer("diff_mat", diff_mat)

        def forward(
            self,
            logits: torch.Tensor,
            y_delay: torch.Tensor,
            y_bin: torch.Tensor,
            w: torch.Tensor,
            delta: torch.Tensor | None = None,
        ) -> torch.Tensor:
            w_n = w / (w.mean() + 1e-6)
            ce = (F.cross_entropy(logits, y_bin, reduction="none") * w_n).mean()
            probs = F.softmax(logits, dim=-1)
            term1 = (probs * torch.abs(self.bin_centers[None, :] - y_delay[:, None])).sum(dim=-1)
            spread = 0.5 * ((probs @ self.diff_mat) * probs).sum(dim=-1)
            crps = ((term1 - spread).clamp_min(0.0) * w_n).mean()
            loss = self.ce_weight * ce + self.crps_weight * crps
            if delta is not None and self.delta_reg > 0.0:
                loss = loss + self.delta_reg * delta.pow(2).mean()
            return loss

    @torch.no_grad()
    def _predict_mlp(
        model: ResidualCRPSMLP,
        X: np.ndarray,
        prior_logits: np.ndarray,
        scaler: dict[str, Any],
        device: torch.device,
        batch_size: int = 32768,
    ) -> np.ndarray:
        model.eval()
        n = len(X)
        out = np.empty((n, NUM_BINS), dtype=np.float32)
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            xn, xm, xc = transform_for_mlp(X[start:end], scaler)
            logits = model(
                torch.from_numpy(xn).to(device),
                torch.from_numpy(xm).to(device),
                torch.from_numpy(xc).to(device),
                torch.from_numpy(prior_logits[start:end]).to(device),
            )
            out[start:end] = logits.cpu().numpy()
        return out

    def _fit_one_mlp(
        xn_tr: np.ndarray,
        xm_tr: np.ndarray,
        xc_tr: np.ndarray,
        pr_tr: np.ndarray,
        yd_tr: np.ndarray,
        yb_tr: np.ndarray,
        w_tr: np.ndarray,
        xn_va: np.ndarray,
        xm_va: np.ndarray,
        xc_va: np.ndarray,
        pr_va: np.ndarray,
        yd_va: np.ndarray,
        yb_va: np.ndarray,
        scaler: dict[str, Any],
        device: torch.device,
        epochs: int,
        batch_size: int,
        lr: float,
        patience: int,
        seed: int,
        tag: str,
    ) -> tuple[ResidualCRPSMLP, dict[str, Any]]:
        torch.manual_seed(seed)
        np.random.seed(seed)

        model = ResidualCRPSMLP(
            n_num=len(scaler["num_cols"]),
            n_mask=len(scaler["nullable_cols"]),
            n_cat_vocab=scaler["cat_vocab_max"] + 1,
            n_owner_vocab=scaler["owner_vocab_max"] + 1,
            n_bins=NUM_BINS,
            d_model=192,
            n_blocks=2,
            dropout=0.15,
        ).to(device)
        criterion = ProperDelayCRPSLoss(ce_weight=0.35, crps_weight=0.65, delta_reg=1e-2).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        t_xn_tr = torch.from_numpy(xn_tr)
        t_xm_tr = torch.from_numpy(xm_tr)
        t_xc_tr = torch.from_numpy(xc_tr)
        t_pr_tr = torch.from_numpy(pr_tr)
        t_yd_tr = torch.from_numpy(yd_tr.astype(np.float32, copy=False))
        t_yb_tr = torch.from_numpy(yb_tr.astype(np.int64, copy=False))
        t_w_tr = torch.from_numpy(w_tr.astype(np.float32, copy=False))

        t_xn_va = torch.from_numpy(xn_va)
        t_xm_va = torch.from_numpy(xm_va)
        t_xc_va = torch.from_numpy(xc_va)
        t_pr_va = torch.from_numpy(pr_va)

        n_tr = len(xn_tr)
        n_va = len(xn_va)

        def _eval_val() -> tuple[float, float]:
            model.eval()
            logits_va = np.empty((n_va, NUM_BINS), dtype=np.float32)
            with torch.no_grad():
                for s in range(0, n_va, 32768):
                    e = min(n_va, s + 32768)
                    out = model(
                        t_xn_va[s:e].to(device),
                        t_xm_va[s:e].to(device),
                        t_xc_va[s:e].to(device),
                        t_pr_va[s:e].to(device),
                    )
                    logits_va[s:e] = out.cpu().numpy()
            pmf_va = _np_apply_temperature_to_logits(logits_va, 1.0)
            return _np_compute_pmf_crps(pmf_va, yd_va), _np_compute_pmf_logloss(pmf_va, yb_va)

        init_crps, init_ll = _eval_val()
        best_crps = init_crps
        best_ll = init_ll
        best_epoch = 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        no_imp = 0
        history = [{"epoch": 0, "val_crps": round(init_crps, 5), "val_logloss": round(init_ll, 5)}]
        print(f"[iter2][mlp:{tag}] epoch 00 (prior) | Val CRPS={init_crps:.5f} LogLoss={init_ll:.5f}", flush=True)

        for ep in range(1, epochs + 1):
            te = time.time()
            model.train()
            perm = torch.randperm(n_tr)
            loss_sum = 0.0
            n_batches = 0
            for s in range(0, n_tr, batch_size):
                idx_b = perm[s : min(n_tr, s + batch_size)]
                optimizer.zero_grad(set_to_none=True)
                out, delta = model(
                    t_xn_tr[idx_b].to(device),
                    t_xm_tr[idx_b].to(device),
                    t_xc_tr[idx_b].to(device),
                    t_pr_tr[idx_b].to(device),
                    return_delta=True,
                )
                loss = criterion(
                    out,
                    t_yd_tr[idx_b].to(device),
                    t_yb_tr[idx_b].to(device),
                    t_w_tr[idx_b].to(device),
                    delta=delta,
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                loss_sum += float(loss.item())
                n_batches += 1

            scheduler.step()
            val_crps, val_ll = _eval_val()
            history.append(
                {
                    "epoch": ep,
                    "train_loss": round(loss_sum / max(1, n_batches), 5),
                    "val_crps": round(val_crps, 5),
                    "val_logloss": round(val_ll, 5),
                    "seconds": round(time.time() - te, 2),
                }
            )
            improved = val_crps < best_crps - 1e-5
            if improved:
                best_crps = val_crps
                best_ll = val_ll
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
            print(
                f"[iter2][mlp:{tag}] epoch {ep:02d} | train_loss={loss_sum/max(1,n_batches):.5f} "
                f"Val CRPS={val_crps:.5f} LogLoss={val_ll:.5f} {'*' if improved else ''} ({time.time()-te:.1f}s)",
                flush=True,
            )
            if no_imp >= patience:
                break

        model.load_state_dict(best_state)
        model.to(device)
        model.eval()
        return model, {
            "init_val_crps": round(init_crps, 5),
            "best_val_crps": round(best_crps, 5),
            "best_val_logloss": round(best_ll, 5),
            "best_epoch": best_epoch,
            "history": history,
        }

    t0 = time.time()
    with (worker_dir / "config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    scaler = cfg["scaler"]
    scaler["impute_vals"] = np.array(scaler["impute_vals"], dtype=np.float32)
    scaler["mean"] = np.array(scaler["mean"], dtype=np.float32)
    scaler["std"] = np.array(scaler["std"], dtype=np.float32)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[iter2][mlp-worker] Running isolated PyTorch on device={device}...", flush=True)

    X_train = np.load(worker_dir / "X_train.npy")
    X_val = np.load(worker_dir / "X_val.npy")
    train_oof_prior = np.load(worker_dir / "train_oof_prior.npy")
    val_prior = np.load(worker_dir / "val_prior.npy")
    y_delay_train = np.load(worker_dir / "y_delay_train.npy")
    y_bin_train = np.load(worker_dir / "y_bin_train.npy")
    y_canceled_train = np.load(worker_dir / "y_canceled_train.npy")
    w_delay_tr_all = np.load(worker_dir / "w_delay_tr_all.npy")
    train_folds = np.load(worker_dir / "train_folds.npy")
    y_delay_val = np.load(worker_dir / "y_delay_val.npy")
    y_bin_val = np.load(worker_dir / "y_bin_val.npy")
    y_canceled_val = np.load(worker_dir / "y_canceled_val.npy")

    nc_tr = y_canceled_train == 0
    nc_va = y_canceled_val == 0
    xn_tr_nc, xm_tr_nc, xc_tr_nc = transform_for_mlp(X_train[nc_tr], scaler)
    xn_va_nc, xm_va_nc, xc_va_nc = transform_for_mlp(X_val[nc_va], scaler)
    pr_tr_nc = train_oof_prior[nc_tr]
    pr_va_nc = val_prior[nc_va]
    yd_tr_nc = y_delay_train[nc_tr]
    yb_tr_nc = y_bin_train[nc_tr]
    w_tr_nc = w_delay_tr_all[nc_tr]
    yd_va_nc = y_delay_val[nc_va]
    yb_va_nc = y_bin_val[nc_va]

    mlp_model, mlp_info = _fit_one_mlp(
        xn_tr_nc, xm_tr_nc, xc_tr_nc, pr_tr_nc, yd_tr_nc, yb_tr_nc, w_tr_nc,
        xn_va_nc, xm_va_nc, xc_va_nc, pr_va_nc, yd_va_nc, yb_va_nc,
        scaler=scaler,
        device=device,
        epochs=int(cfg["epochs"]),
        batch_size=int(cfg["batch_size"]),
        lr=float(cfg["lr"]),
        patience=4,
        seed=42,
        tag="full",
    )

    use_mlp = mlp_info["best_val_crps"] < float(cfg["val_blend_crps"]) - 1e-5
    oof_mlp_histories = []
    if use_mlp:
        print(
            f"[iter2][mlp-worker] ACCEPTED: Val CRPS {cfg['val_blend_crps']:.5f} -> {mlp_info['best_val_crps']:.5f}",
            flush=True,
        )
        # Train 2-fold OOF Residual MLP if not smoke-skipping OOF
        if cfg.get("run_oof_mlp", True):
            oof_mlp_logits = np.empty((len(X_train), NUM_BINS), dtype=np.float32)
            nc_folds = train_folds[nc_tr]
            oof_epochs = max(2, min(8, int(mlp_info["best_epoch"]) + 1))
            for f_id in (0, 1):
                tr_f = nc_folds != f_id
                va_all_f = train_folds == f_id
                m_f, info_f = _fit_one_mlp(
                    xn_tr_nc[tr_f], xm_tr_nc[tr_f], xc_tr_nc[tr_f], pr_tr_nc[tr_f],
                    yd_tr_nc[tr_f], yb_tr_nc[tr_f], w_tr_nc[tr_f],
                    xn_va_nc, xm_va_nc, xc_va_nc, pr_va_nc, yd_va_nc, yb_va_nc,
                    scaler=scaler,
                    device=device,
                    epochs=oof_epochs,
                    batch_size=int(cfg["batch_size"]),
                    lr=float(cfg["lr"]),
                    patience=4,
                    seed=1042 + f_id,
                    tag=f"oof{f_id}",
                )
                oof_mlp_histories.append(info_f)
                oof_mlp_logits[va_all_f] = _predict_mlp(
                    m_f, X_train[va_all_f], train_oof_prior[va_all_f], scaler, device
                )
                del m_f
            np.save(worker_dir / "train_oof_mlp_logits.npy", oof_mlp_logits)
            del oof_mlp_logits

        np.save(worker_dir / "val_mlp_logits.npy", _predict_mlp(mlp_model, X_val, val_prior, scaler, device))
        for split_key in ("test", "ko", "trA", "trB", "sr_arr", "sr_dep"):
            xs = np.load(worker_dir / f"X_{split_key}.npy")
            ps = np.load(worker_dir / f"{split_key}_prior.npy")
            np.save(worker_dir / f"{split_key}_mlp_logits.npy", _predict_mlp(mlp_model, xs, ps, scaler, device))
    else:
        print(
            f"[iter2][mlp-worker] Guardrail fallback to GBDT blend (MLP CRPS={mlp_info['best_val_crps']:.5f} vs Blend={cfg['val_blend_crps']:.5f})",
            flush=True,
        )

    model_out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in mlp_model.state_dict().items()},
            "scaler": {
                **cfg["scaler"],
                "impute_vals": scaler["impute_vals"],
                "mean": scaler["mean"],
                "std": scaler["std"],
            },
            "use_mlp": use_mlp,
            "mlp_info": mlp_info,
            "mlp_oof_histories": oof_mlp_histories,
        },
        model_out_path,
    )
    with (worker_dir / "mlp_result.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "device": str(device),
                "use_mlp": use_mlp,
                "mlp_info": mlp_info,
                "mlp_oof_histories": oof_mlp_histories,
                "elapsed_seconds": round(time.time() - t0, 2),
            },
            f,
            indent=2,
        )
    print(f"[iter2][mlp-worker] Finished in {time.time() - t0:.2f}s (use_mlp={use_mlp})", flush=True)


# ---------------------------------------------------------------------------
# Main GBDT + Evaluation Pipeline (NEVER imports torch)
# ---------------------------------------------------------------------------


def run_main_pipeline(args: argparse.Namespace) -> None:
    import lightgbm as lgb
    import pandas as pd
    import pyarrow.parquet as pq
    import xgboost as xgb
    from catboost import CatBoostClassifier
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold, KFold

    from pipeline.eval_harness import ece_10bin
    from pipeline.models.common import (
        BENCH_DIR,
        MODELS_DIR,
        ROOT,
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

    ITER2_MODEL_DIR = MODELS_DIR / "iter2"
    STACK_LOGITS_DIR = ITER2_MODEL_DIR / "stack_logits"
    ITER2_RESULTS_PATH = BENCH_DIR / "iter2_results.json"

    def check_disk_budget() -> float:
        free = shutil.disk_usage(ROOT).free
        free_gib = free / (1024**3)
        if free < MIN_FREE_BYTES:
            raise RuntimeError(f"Free disk {free_gib:.2f} GiB < 10 GiB minimum budget")
        return free_gib

    def add_engineered_features(X: np.ndarray, base_cols: list[str]) -> tuple[np.ndarray, list[str]]:
        idx = {c: i for i, c in enumerate(base_cols)}
        n = len(X)
        out_cols = list(base_cols) + ENGINEERED_COLS
        X_clamped = X.copy()
        h_clamped = np.minimum(np.nan_to_num(X_clamped[:, idx["h_arr_min"]], nan=0.0), np.float32(210.0))
        X_clamped[:, idx["h_arr_min"]] = h_clamped.astype(np.float32)
        X_clamped[:, idx["log1p_h_arr_min"]] = np.log1p(np.maximum(np.float32(0.0), h_clamped)).astype(np.float32)
        X_clamped[:, idx["sqrt_h_arr_min"]] = np.sqrt(np.maximum(np.float32(0.0), h_clamped)).astype(np.float32)

        X_eng = np.empty((n, len(ENGINEERED_COLS)), dtype=np.float32)
        um_d_obs = X_clamped[:, idx["umlauf_d_obs"]]  # nullable
        um_dwell = np.nan_to_num(X_clamped[:, idx["umlauf_dwell_min"]], nan=5.0)
        overtake_v = np.nan_to_num(X_clamped[:, idx["overtake_vulnerability"]], nan=0.0)
        d_ris = np.nan_to_num(X_clamped[:, idx["d_ris"]], nan=0.0)
        wx_freeze = np.nan_to_num(X_clamped[:, idx["wx_switch_freeze_risk"]], nan=0.0)
        um_short = np.nan_to_num(X_clamped[:, idx["umlauf_short_turn_risk"]], nan=0.0)
        um_lb = np.nan_to_num(X_clamped[:, idx["umlauf_inherited_lb"]], nan=0.0)
        max_fv = np.nan_to_num(X_clamped[:, idx["max_conflict_fv_delay"]], nan=0.0)
        rem_res = np.nan_to_num(X_clamped[:, idx["rem_reserve_est"]], nan=0.0)

        X_eng[:, 0] = (um_d_obs / np.maximum(np.float32(5.0), um_dwell)).astype(np.float32)
        X_eng[:, 1] = (um_d_obs - np.maximum(np.float32(0.0), um_dwell - np.float32(5.0))).astype(np.float32)
        X_eng[:, 2] = (overtake_v * (np.float32(1.0) + np.maximum(np.float32(0.0), d_ris))).astype(np.float32)
        X_eng[:, 3] = (wx_freeze * um_short).astype(np.float32)
        X_eng[:, 4] = np.maximum(d_ris, um_lb).astype(np.float32)
        X_eng[:, 5] = (max_fv - np.maximum(np.float32(0.0), rem_res)).astype(np.float32)

        if np.any(np.isinf(X_eng)):
            raise AssertionError("Inf detected in engineered cross-interaction columns")
        for j, cname in enumerate(ENGINEERED_COLS):
            if cname not in ENGINEERED_NULLABLE and np.any(np.isnan(X_eng[:, j])):
                raise AssertionError(f"Unexpected NaN in non-nullable engineered column {cname}")

        return np.ascontiguousarray(np.hstack([X_clamped, X_eng])), out_cols

    def build_date_grouped_2folds(dates: np.ndarray) -> np.ndarray:
        uniq = np.sort(np.unique(dates))
        date_to_fold = {d: int(i % 2) for i, d in enumerate(uniq)}
        return np.array([date_to_fold[d] for d in dates], dtype=np.int8)

    def _to_catboost_df(X: np.ndarray, feature_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
        data: dict[str, np.ndarray] = {}
        cat_set = set(cat_cols)
        for j, col in enumerate(feature_cols):
            data[col] = X[:, j].astype(np.int32) if col in cat_set else X[:, j]
        return pd.DataFrame(data)

    def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
        return np.log(pc / (1.0 - pc))

    def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
        x = np.asarray(logits, dtype=np.float64)
        m = np.max(x, axis=1, keepdims=True)
        x_s = x - m
        lse = np.log(np.sum(np.exp(x_s), axis=1, keepdims=True))
        return x_s - lse

    def _predict_lgb_logits(
        gbm: lgb.Booster,
        X: np.ndarray,
        chunk_size: int = 250_000,
        num_iteration: int | None = None,
    ) -> np.ndarray:
        n = len(X)
        out = np.empty((n, NUM_BINS), dtype=np.float32)
        n_iter = num_iteration if num_iteration is not None else (gbm.best_iteration if gbm.best_iteration > 0 else None)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            out[start:end] = gbm.predict(
                X[start:end], raw_score=True, num_iteration=n_iter
            ).astype(np.float32)
        return out

    def _predict_xgb_logits(bst: xgb.Booster, X: np.ndarray, chunk_size: int = 250_000) -> np.ndarray:
        n = len(X)
        out = np.empty((n, NUM_BINS), dtype=np.float32)
        try:
            it_range = (0, int(bst.best_iteration) + 1)
        except AttributeError:
            it_range = (0, int(bst.num_boosted_rounds()))
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            out[start:end] = bst.inplace_predict(
                X[start:end], predict_type="margin", iteration_range=it_range
            ).astype(np.float32)
        return out

    def _predict_cancel_raw(
        cb: CatBoostClassifier, X: np.ndarray, feature_cols: list[str], cat_cols: list[str], chunk_size: int = 250_000
    ) -> np.ndarray:
        n = len(X)
        out = np.empty(n, dtype=np.float64)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            df_blk = _to_catboost_df(X[start:end], feature_cols, cat_cols)
            out[start:end] = cb.predict_proba(df_blk)[:, 1]
        return np.clip(out, 1e-6, 1.0 - 1e-6)

    def _fit_best_cancel_calibrator(
        p_val_raw: np.ndarray, y_val_can: np.ndarray, val_groups: np.ndarray | None = None
    ) -> tuple[str, Any, dict[str, Any]]:
        x_logit = _logit(p_val_raw)[:, None]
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
            lr = LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=500)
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
            return np.clip(calibrator.predict_proba(_logit(p_raw)[:, None])[:, 1], 1e-6, 1.0 - 1e-6)
        if method == "isotonic" and calibrator is not None:
            return np.clip(calibrator.predict(p_raw), 1e-6, 1.0 - 1e-6)
        return np.clip(p_raw, 1e-6, 1.0 - 1e-6)

    def blend_lgb_xgb_probs(
        logits_a: np.ndarray,
        logits_b: np.ndarray,
        t_a: float,
        t_b: float,
        alpha: float,
        mode: str,
        eps: float = 1e-7,
    ) -> np.ndarray:
        p_a = apply_temperature_to_logits(logits_a, t_a)
        p_b = apply_temperature_to_logits(logits_b, t_b)
        if mode == "prob_mix":
            p_mix = alpha * p_a + (1.0 - alpha) * p_b
            return np.clip(np.log(np.clip(p_mix, eps, 1.0)), -25.0, 0.0).astype(np.float32)
        lp_a = np.log(np.clip(p_a, eps, 1.0))
        lp_b = np.log(np.clip(p_b, eps, 1.0))
        lp_mix = alpha * lp_a + (1.0 - alpha) * lp_b
        lp_mix = _log_softmax_np(lp_mix)
        return np.clip(lp_mix, -25.0, 0.0).astype(np.float32)

    def tune_blend_on_val(
        val_logits_a: np.ndarray,
        val_logits_b: np.ndarray,
        y_delay_val: np.ndarray,
        y_canceled_val: np.ndarray,
    ) -> dict[str, Any]:
        nc = y_canceled_val == 0
        y_d_nc = y_delay_val[nc]
        y_b_nc = delay_to_bin(y_d_nc)
        t_a, info_a = tune_pmf_temperature(val_logits_a, y_delay_val, y_canceled_val, is_logits=True)
        t_b, info_b = tune_pmf_temperature(val_logits_b, y_delay_val, y_canceled_val, is_logits=True)

        best_cfg = {"mode": "prob_mix", "alpha": 1.0, "crps": 999.0, "logloss": 999.0}
        history = []
        for mode in ("prob_mix", "log_linear"):
            for alpha in (1.0, 0.85, 0.75, 0.65, 0.55, 0.50, 0.35, 0.0):
                if mode == "log_linear" and alpha in (1.0, 0.0):
                    continue
                lp_val = blend_lgb_xgb_probs(val_logits_a[nc], val_logits_b[nc], t_a, t_b, alpha, mode)
                pmf = apply_temperature_to_logits(lp_val, 1.0)
                c = compute_pmf_crps(pmf, y_d_nc)
                ll = compute_pmf_logloss(pmf, y_b_nc)
                history.append({"mode": mode, "alpha": alpha, "crps": round(c, 5), "logloss": round(ll, 5)})
                if c < best_cfg["crps"] - 1e-6:
                    best_cfg = {"mode": mode, "alpha": float(alpha), "crps": c, "logloss": ll}

        return {
            "t_a": float(t_a),
            "t_b": float(t_b),
            "info_a": info_a,
            "info_b": info_b,
            "best_mode": best_cfg["mode"],
            "best_alpha": best_cfg["alpha"],
            "val_crps": round(best_cfg["crps"], 5),
            "val_logloss": round(best_cfg["logloss"], 5),
            "history": history,
        }

    # Optional smoke test
    if args.smoke_test:
        t0 = time.time()
        manifest = load_feature_manifest()
        base_cols = list(manifest["all_cols"])
        from pipeline.models.common import FEATURE_FILES, _parquet_to_float32_matrix

        print("[iter2][smoke] Loading 20k Val rows...", flush=True)
        X_raw = _parquet_to_float32_matrix(FEATURE_FILES["val"], base_cols, fill_nan=False)[:20_000]
        snap_va = pq.read_table(SNAPSHOT_FILES["val"], columns=["y_delay_min", "y_canceled", "service_date"])
        y_d = snap_va["y_delay_min"].to_numpy(zero_copy_only=False).astype(np.float32)[:20_000]
        y_c = snap_va["y_canceled"].to_numpy(zero_copy_only=False).astype(np.int8)[:20_000]
        dates = snap_va["service_date"].to_pandas().astype(str).to_numpy()[:20_000]
        folds = build_date_grouped_2folds(dates)

        print("[iter2][smoke] Engineering features + horizon clamp...", flush=True)
        X_aug, cols_aug = add_engineered_features(X_raw, base_cols)
        assert len(cols_aug) == 119
        assert np.max(X_aug[:, cols_aug.index("h_arr_min")]) <= 210.0
        assert np.any(np.isnan(X_aug[:, cols_aug.index("umlauf_lag_ratio")]))
        nc = y_c == 0
        y_b = delay_to_bin(y_d)
        w = np.ones(len(X_aug), dtype=np.float32)

        print("[iter2][smoke] Testing LGBM...", flush=True)
        cat_cols = [c for c in ALL_CATEGORICAL_COLS if c in cols_aug]
        cat_idx = [cols_aug.index(c) for c in cat_cols]
        dtr = lgb.Dataset(X_aug[nc][:12_000], label=y_b[nc][:12_000], weight=w[nc][:12_000], categorical_feature=cat_idx)
        gbm = lgb.train({"objective": "multiclass", "num_class": NUM_BINS, "num_leaves": 31, "n_jobs": min(4, args.n_jobs), "verbose": -1}, dtr, num_boost_round=5)
        lgb_lgt = _predict_lgb_logits(gbm, X_aug)

        print("[iter2][smoke] Testing XGBoost...", flush=True)
        dxtr = xgb.QuantileDMatrix(X_aug[nc][:12_000], label=y_b[nc][:12_000], missing=np.nan, max_bin=255)
        bst = xgb.train({"objective": "multi:softprob", "num_class": NUM_BINS, "tree_method": "hist", "max_bin": 255, "max_depth": 4, "nthread": min(4, args.n_jobs)}, dxtr, num_boost_round=5)
        xgb_lgt = _predict_xgb_logits(bst, X_aug)
        blend = blend_lgb_xgb_probs(lgb_lgt, xgb_lgt, 1.0, 1.0, 0.5, "prob_mix")

        print("[iter2][smoke] Testing isolated MPS --mlp-worker subprocess...", flush=True)
        tmp_dir = ITER2_MODEL_DIR / "_tmp_smoke_mlp"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        scaler = fit_train_scaler(
            X_aug, cols_aug,
            len(manifest["categorical_vocabs"]["cat_vocab"]),
            len(manifest["categorical_vocabs"]["owner_vocab"]),
        )
        scaler_json = {
            **scaler,
            "impute_vals": scaler["impute_vals"].tolist(),
            "mean": scaler["mean"].tolist(),
            "std": scaler["std"].tolist(),
        }
        with (tmp_dir / "config.json").open("w", encoding="utf-8") as f:
            json.dump({"scaler": scaler_json, "epochs": 2, "batch_size": 2048, "lr": 8e-4, "val_blend_crps": 99.0, "run_oof_mlp": True}, f)
        np.save(tmp_dir / "X_train.npy", X_aug[:12_000])
        np.save(tmp_dir / "X_val.npy", X_aug[12_000:])
        np.save(tmp_dir / "train_oof_prior.npy", blend[:12_000])
        np.save(tmp_dir / "val_prior.npy", blend[12_000:])
        np.save(tmp_dir / "y_delay_train.npy", y_d[:12_000])
        np.save(tmp_dir / "y_bin_train.npy", y_b[:12_000])
        np.save(tmp_dir / "y_canceled_train.npy", y_c[:12_000])
        np.save(tmp_dir / "w_delay_tr_all.npy", w[:12_000])
        np.save(tmp_dir / "train_folds.npy", folds[:12_000])
        np.save(tmp_dir / "y_delay_val.npy", y_d[12_000:])
        np.save(tmp_dir / "y_bin_val.npy", y_b[12_000:])
        np.save(tmp_dir / "y_canceled_val.npy", y_c[12_000:])
        for sk in ("test", "ko", "trA", "trB", "sr_arr", "sr_dep"):
            np.save(tmp_dir / f"X_{sk}.npy", X_aug[12_000:12_200])
            np.save(tmp_dir / f"{sk}_prior.npy", blend[12_000:12_200])

        smoke_pt = tmp_dir / "smoke_mlp.pt"
        subprocess.run(
            [sys.executable, "-m", "pipeline.models.train_iter2", "--mlp-worker", "--worker-dir", str(tmp_dir), "--mlp-out", str(smoke_pt)],
            check=True,
        )
        oof_lgt = np.load(tmp_dir / "train_oof_mlp_logits.npy")
        val_lgt = np.load(tmp_dir / "val_mlp_logits.npy")
        assert oof_lgt.shape == (12_000, NUM_BINS) and np.all(np.isfinite(oof_lgt))
        assert val_lgt.shape == (8_000, NUM_BINS) and np.all(np.isfinite(val_lgt))
        shutil.rmtree(tmp_dir, ignore_errors=True)

        print("[iter2][smoke] Testing CatBoost + calibrator...", flush=True)
        df_cb = _to_catboost_df(X_aug[:12_000], cols_aug, cat_cols)
        cb = CatBoostClassifier(iterations=10, depth=5, cat_features=cat_cols, thread_count=min(4, args.n_jobs), allow_writing_files=False, verbose=0)
        cb.fit(df_cb, y_c[:12_000].astype(np.int32))
        p_can = _predict_cancel_raw(cb, X_aug[12_000:], cols_aug, cat_cols)
        cal_m, cal_o, _ = _fit_best_cancel_calibrator(p_can, y_c[12_000:].astype(np.int32), val_groups=dates[12_000:])
        p_cal = _apply_cancel_calibrator(p_can, cal_m, cal_o)
        assert np.all(np.isfinite(p_cal))
        print(f"[iter2][smoke] ALL CHECKS PASSED in {time.time() - t0:.2f}s!", flush=True)
        return

    # ------------------------------------------------------------------
    # Full Phase 3 Iteration 2 Run
    # ------------------------------------------------------------------
    t_all = time.time()
    free_gib = check_disk_budget()
    print(f"[iter2] Starting Phase 3 Iteration 2 (free disk: {free_gib:.2f} GiB, n_jobs={args.n_jobs})", flush=True)

    manifest = load_feature_manifest()
    base_cols: list[str] = list(manifest["all_cols"])
    assert len(base_cols) == 113, f"Expected 113 Tier 1+2 cols, got {len(base_cols)}"

    eval_ds = load_aligned_eval_datasets()
    splits = load_feature_splits(
        base_cols,
        eval_datasets=eval_ds,
        fill_nan=False,  # Preserve np.nan for trees
        verify_alignment=True,
        include_train=True,
        include_val=True,
    )
    assert splits.X_train is not None and splits.y_delay_train is not None
    assert splits.y_canceled_train is not None and splits.y_bin_train is not None
    assert splits.sample_weight_train is not None and splits.is_nov_train is not None
    assert splits.X_val is not None and splits.y_delay_val is not None
    assert splits.y_canceled_val is not None and splits.y_bin_val is not None

    t_eng = time.time()
    X_train, cols_full = add_engineered_features(splits.X_train, base_cols)
    X_val, _ = add_engineered_features(splits.X_val, base_cols)
    X_test, _ = add_engineered_features(splits.X_test, base_cols)
    X_ko, _ = add_engineered_features(splits.X_ko, base_cols)
    X_tr_A, _ = add_engineered_features(splits.X_tr_A, base_cols)
    X_tr_B, _ = add_engineered_features(splits.X_tr_B, base_cols)
    X_sr_arr, _ = add_engineered_features(splits.X_sr_arr, base_cols)
    X_sr_dep, _ = add_engineered_features(splits.X_sr_dep, base_cols)
    splits.X_train = None
    splits.X_val = None
    gc.collect()
    print(
        f"[iter2] Clamped h_arr_min<=210m & added {len(ENGINEERED_COLS)} causal cross-interactions -> "
        f"{len(cols_full)} cols in {time.time()-t_eng:.2f}s",
        flush=True,
    )

    train_dates = pq.read_table(SNAPSHOT_FILES["train"], columns=["service_date"])["service_date"].to_pandas().astype(str).to_numpy()
    val_dates = pq.read_table(SNAPSHOT_FILES["val"], columns=["service_date"])["service_date"].to_pandas().astype(str).to_numpy()
    train_folds = build_date_grouped_2folds(train_dates)
    for f_id in (0, 1):
        m_f = train_folds == f_id
        print(
            f"[iter2] Date-grouped OOF Fold {f_id}: {int(m_f.sum()):,} rows, "
            f"{len(np.unique(train_dates[m_f]))} days, nov_iris={int(splits.is_nov_train[m_f].sum()):,}",
            flush=True,
        )

    nc_tr = splits.y_canceled_train == 0
    nc_va = splits.y_canceled_val == 0

    # 1. Watchdog #11 Weather Drift Ablation + Nov Weight Check (or Resume from GBDT)
    prev_meta: dict[str, Any] | None = None
    if args.resume_from_gbdt:
        prev_meta_path = ITER2_MODEL_DIR / "model_meta.json"
        if not prev_meta_path.exists():
            raise FileNotFoundError(f"--resume-from-gbdt requires existing {prev_meta_path}")
        with prev_meta_path.open("r", encoding="utf-8") as f:
            prev_meta = json.load(f)
        if prev_meta.get("mlp_used", False):
            raise RuntimeError(
                "--resume-from-gbdt refuses to run when model_meta.json already has mlp_used=True "
                "(would double-apply MLP to train_oof_delay_logits.npy)."
            )
        if abs(float(prev_meta.get("final_temperature", 1.0)) - 1.0) > 1e-6:
            raise RuntimeError("--resume-from-gbdt requires prev final_temperature == 1.0")
        ablation_log = dict(prev_meta["weather_drift_ablation"])
        drop_wx_temp = bool(ablation_log.get("drop_wx_temp_c", False))
        nov_weight = float(prev_meta["nov_weight"])
        print(
            f"[iter2][resume] Resuming from saved GBDTs (drop_wx_temp_c={drop_wx_temp}, nov_weight={nov_weight})",
            flush=True,
        )
    elif args.skip_ablation:
        drop_wx_temp = False
        nov_weight = 1.5 if args.nov_weight is None else float(args.nov_weight)
        ablation_log: dict[str, Any] = {"skipped": True, "drop_wx_temp_c": False, "selected_nov_weight": nov_weight}
    else:
        t_ab = time.time()
        X_tr_nc_view = X_train[nc_tr]
        sub = np.arange(0, len(X_tr_nc_view), 4)
        X_sub = X_tr_nc_view[sub]
        y_sub = splits.y_bin_train[nc_tr][sub]
        w_base = splits.sample_weight_train[nc_tr][sub]
        nov_sub = splits.is_nov_train[nc_tr][sub]
        del X_tr_nc_view

        X_va_nc = X_val[nc_va]
        yd_va_nc = splits.y_delay_val[nc_va]
        yb_va_nc = splits.y_bin_val[nc_va]

        cols_no_wx = [c for c in cols_full if c != "wx_temp_c"]
        keep_wx_mask = np.array([c != "wx_temp_c" for c in cols_full], dtype=bool)
        X_sub_no_wx = np.ascontiguousarray(X_sub[:, keep_wx_mask])
        X_va_nc_no_wx = np.ascontiguousarray(X_va_nc[:, keep_wx_mask])

        def _run_probe(X_tr_p: np.ndarray, X_va_p: np.ndarray, col_list: list[str], nov_w: float, tag: str) -> dict[str, Any]:
            tp = time.time()
            w_p = w_base.copy()
            if nov_w != 1.0:
                w_p[nov_sub] *= np.float32(nov_w)
            cidx = [col_list.index(c) for c in ALL_CATEGORICAL_COLS if c in col_list]
            params = {
                "objective": "multiclass",
                "num_class": NUM_BINS,
                "metric": "multi_logloss",
                "learning_rate": 0.095,
                "num_leaves": 95,
                "min_data_in_leaf": 150,
                "cat_smooth": 50.0,
                "min_data_per_group": 150,
                "lambda_l2": 5.0,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "max_bin": 255,
                "n_jobs": args.n_jobs,
                "seed": 42,
                "verbose": -1,
            }
            dtr_p = lgb.Dataset(X_tr_p, label=y_sub, weight=w_p, categorical_feature=cidx, free_raw_data=True)
            dva_p = lgb.Dataset(X_va_p, label=yb_va_nc, categorical_feature=cidx, reference=dtr_p, free_raw_data=False)
            gbm_p = lgb.train(
                params, dtr_p, num_boost_round=100, valid_sets=[dva_p], valid_names=["val"],
                callbacks=[lgb.early_stopping(12, verbose=False)],
            )
            lgt_va = _predict_lgb_logits(gbm_p, X_va_p)
            pmf_va = apply_temperature_to_logits(lgt_va, 1.0)
            m = _eval_pmf_metrics(pmf_va, yd_va_nc, yb_va_nc)
            m["best_iter"] = int(gbm_p.best_iteration)
            m["seconds"] = round(time.time() - tp, 2)
            print(
                f"[iter2][ablation] {tag:<20s} | Val CRPS={m['crps_min']:.5f} LogLoss={m['logloss']:.5f} "
                f"Br>6={m['brier_gt6']:.5f} (iter={m['best_iter']}, {m['seconds']:.1f}s)",
                flush=True,
            )
            del dtr_p, dva_p, gbm_p, lgt_va, pmf_va
            gc.collect()
            return m

        print(f"[iter2][ablation] Running Watchdog #11 Weather Drift Ablation on {len(sub):,} (1/4) Train rows...", flush=True)
        nov_probe = 1.5 if args.nov_weight is None else float(args.nov_weight)
        m_with = _run_probe(X_sub, X_va_nc, cols_full, nov_probe, "with_wx_temp_c")
        m_without = _run_probe(X_sub_no_wx, X_va_nc_no_wx, cols_no_wx, nov_probe, "without_wx_temp_c")
        drop_wx_temp = bool(m_without["crps_min"] < m_with["crps_min"])
        win_X_tr = X_sub_no_wx if drop_wx_temp else X_sub
        win_X_va = X_va_nc_no_wx if drop_wx_temp else X_va_nc
        win_cols = cols_no_wx if drop_wx_temp else cols_full
        win_m = m_without if drop_wx_temp else m_with

        ablation_log = {
            "n_subsample_rows": int(len(sub)),
            "with_wx_temp_c": m_with,
            "without_wx_temp_c": m_without,
            "drop_wx_temp_c": drop_wx_temp,
        }
        if args.nov_weight is None:
            m_nov1 = _run_probe(win_X_tr, win_X_va, win_cols, 1.0, "nov_weight=1.0")
            nov_weight = 1.0 if m_nov1["crps_min"] < win_m["crps_min"] else 1.5
            ablation_log["nov_weight_1.5"] = win_m
            ablation_log["nov_weight_1.0"] = m_nov1
            ablation_log["selected_nov_weight"] = nov_weight
        else:
            nov_weight = float(args.nov_weight)
            ablation_log["selected_nov_weight"] = nov_weight
        ablation_log["elapsed_seconds"] = round(time.time() - t_ab, 2)
        del X_sub, X_sub_no_wx, X_va_nc, X_va_nc_no_wx
        gc.collect()
        print(f"[iter2][ablation] Decision: drop_wx_temp_c={drop_wx_temp}, nov_weight={nov_weight} ({ablation_log['elapsed_seconds']}s)", flush=True)

    if drop_wx_temp:
        keep_mask = np.array([c != "wx_temp_c" for c in cols_full], dtype=bool)
        active_cols = [c for c in cols_full if c != "wx_temp_c"]
        X_train = np.ascontiguousarray(X_train[:, keep_mask])
        X_val = np.ascontiguousarray(X_val[:, keep_mask])
        X_test = np.ascontiguousarray(X_test[:, keep_mask])
        X_ko = np.ascontiguousarray(X_ko[:, keep_mask])
        X_tr_A = np.ascontiguousarray(X_tr_A[:, keep_mask])
        X_tr_B = np.ascontiguousarray(X_tr_B[:, keep_mask])
        X_sr_arr = np.ascontiguousarray(X_sr_arr[:, keep_mask])
        X_sr_dep = np.ascontiguousarray(X_sr_dep[:, keep_mask])
        gc.collect()
    else:
        active_cols = list(cols_full)

    cat_cols = [c for c in ALL_CATEGORICAL_COLS if c in active_cols]
    cat_col_indices = [active_cols.index(c) for c in cat_cols]

    w_delay_tr_all = splits.sample_weight_train.copy()
    if nov_weight != 1.0:
        w_delay_tr_all[splits.is_nov_train] *= np.float32(nov_weight)
    w_delay_tr_nc = w_delay_tr_all[nc_tr]

    if prev_meta is not None:
        assert active_cols == list(prev_meta["feature_cols"]), "Feature column mismatch vs saved model_meta.json"
        lgb_bench_s = float(prev_meta["lgb_bench_500k_10trees_s"])
        oof_lgb_iters = list(prev_meta["lgb_oof_iters"])
        oof_lgb_s = float(prev_meta["lgb_oof_seconds"])
        lgb_best_iter = int(prev_meta["lgb_best_iteration"])
        lgb_train_s = float(prev_meta["lgb_train_seconds"])
        xgb_bench_s = float(prev_meta["xgb_bench_500k_10trees_s"])
        oof_xgb_iters = list(prev_meta["xgb_oof_iters"])
        oof_xgb_s = float(prev_meta["xgb_oof_seconds"])
        xgb_best_iter = int(prev_meta["xgb_best_iteration"])
        xgb_train_s = float(prev_meta["xgb_train_seconds"])

        gbm = lgb.Booster(model_file=str(ITER2_MODEL_DIR / "delay_lgbm.txt"))
        bst = xgb.Booster()
        bst.load_model(str(ITER2_MODEL_DIR / "delay_xgb.ubj"))

        val_logits_a = _predict_lgb_logits(gbm, X_val, num_iteration=lgb_best_iter)
        test_logits_a = _predict_lgb_logits(gbm, X_test, num_iteration=lgb_best_iter)
        ko_logits_a = _predict_lgb_logits(gbm, X_ko, num_iteration=lgb_best_iter)
        trA_logits_a = _predict_lgb_logits(gbm, X_tr_A, num_iteration=lgb_best_iter)
        trB_logits_a = _predict_lgb_logits(gbm, X_tr_B, num_iteration=lgb_best_iter)
        sr_arr_logits_a = _predict_lgb_logits(gbm, X_sr_arr, num_iteration=lgb_best_iter)
        sr_dep_logits_a = _predict_lgb_logits(gbm, X_sr_dep, num_iteration=lgb_best_iter)

        t_a_only, _ = tune_pmf_temperature(val_logits_a, splits.y_delay_val, splits.y_canceled_val, is_logits=True)
        val_metrics_a = _eval_pmf_metrics(
            apply_temperature_to_logits(val_logits_a[nc_va], t_a_only),
            splits.y_delay_val[nc_va], splits.y_bin_val[nc_va],
        )

        val_logits_b = _predict_xgb_logits(bst, X_val)
        test_logits_b = _predict_xgb_logits(bst, X_test)
        ko_logits_b = _predict_xgb_logits(bst, X_ko)
        trA_logits_b = _predict_xgb_logits(bst, X_tr_A)
        trB_logits_b = _predict_xgb_logits(bst, X_tr_B)
        sr_arr_logits_b = _predict_xgb_logits(bst, X_sr_arr)
        sr_dep_logits_b = _predict_xgb_logits(bst, X_sr_dep)

        t_b_only, _ = tune_pmf_temperature(val_logits_b, splits.y_delay_val, splits.y_canceled_val, is_logits=True)
        val_metrics_b = _eval_pmf_metrics(
            apply_temperature_to_logits(val_logits_b[nc_va], t_b_only),
            splits.y_delay_val[nc_va], splits.y_bin_val[nc_va],
        )

        blend_info = tune_blend_on_val(val_logits_a, val_logits_b, splits.y_delay_val, splits.y_canceled_val)
        b_mode = blend_info["best_mode"]
        b_alpha = blend_info["best_alpha"]
        b_ta = blend_info["t_a"]
        b_tb = blend_info["t_b"]

        val_prior = blend_lgb_xgb_probs(val_logits_a, val_logits_b, b_ta, b_tb, b_alpha, b_mode)
        test_prior = blend_lgb_xgb_probs(test_logits_a, test_logits_b, b_ta, b_tb, b_alpha, b_mode)
        ko_prior = blend_lgb_xgb_probs(ko_logits_a, ko_logits_b, b_ta, b_tb, b_alpha, b_mode)
        trA_prior = blend_lgb_xgb_probs(trA_logits_a, trA_logits_b, b_ta, b_tb, b_alpha, b_mode)
        trB_prior = blend_lgb_xgb_probs(trB_logits_a, trB_logits_b, b_ta, b_tb, b_alpha, b_mode)
        sr_arr_prior = blend_lgb_xgb_probs(sr_arr_logits_a, sr_arr_logits_b, b_ta, b_tb, b_alpha, b_mode)
        sr_dep_prior = blend_lgb_xgb_probs(sr_dep_logits_a, sr_dep_logits_b, b_ta, b_tb, b_alpha, b_mode)
        train_oof_prior = np.load(STACK_LOGITS_DIR / "train_oof_delay_logits.npy").astype(np.float32)

        val_metrics_blend = _eval_pmf_metrics(
            apply_temperature_to_logits(val_prior[nc_va], 1.0),
            splits.y_delay_val[nc_va], splits.y_bin_val[nc_va],
        )
        print(f"[iter2][Resume Blend A+B][Val] mode={b_mode} alpha={b_alpha:.2f} | {val_metrics_blend}", flush=True)
        del val_logits_a, val_logits_b, test_logits_a, test_logits_b, ko_logits_a, ko_logits_b
        del trA_logits_a, trA_logits_b, trB_logits_a, trB_logits_b
        del sr_arr_logits_a, sr_arr_logits_b, sr_dep_logits_a, sr_dep_logits_b
        gc.collect()
    else:
        # 2. Model A: Uncapped 20-Bin LightGBM + 2-Fold OOF
        lgb_params = {
            "objective": "multiclass",
            "num_class": NUM_BINS,
            "metric": "multi_logloss",
            "learning_rate": args.delay_lr,
            "num_leaves": 95,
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
        t_b = time.time()
        n_bench = min(500_000, int(nc_tr.sum()))
        dbench_lgb = lgb.Dataset(
            X_train[nc_tr][:n_bench],
            label=splits.y_bin_train[nc_tr][:n_bench],
            weight=w_delay_tr_nc[:n_bench],
            categorical_feature=cat_col_indices,
            free_raw_data=True,
        )
        lgb.train(lgb_params, dbench_lgb, num_boost_round=10)
        lgb_bench_s = round(time.time() - t_b, 2)
        del dbench_lgb
        print(f"[iter2][bench] 10-tree 20-class LightGBM on {n_bench:,} rows: {lgb_bench_s:.2f}s", flush=True)

        t_oof_lgb = time.time()
        oof_lgb_logits = np.empty((len(X_train), NUM_BINS), dtype=np.float32)
        oof_lgb_iters = []
        for f_id in (0, 1):
            tr_mask = (train_folds != f_id) & nc_tr
            va_mask = train_folds == f_id
            dtr_f = lgb.Dataset(
                X_train[tr_mask], label=splits.y_bin_train[tr_mask], weight=w_delay_tr_all[tr_mask],
                categorical_feature=cat_col_indices, free_raw_data=True,
            )
            dva_f = lgb.Dataset(
                X_val[nc_va], label=splits.y_bin_val[nc_va],
                categorical_feature=cat_col_indices, reference=dtr_f, free_raw_data=False,
            )
            gbm_f = lgb.train(
                {**lgb_params, "seed": 42 + f_id}, dtr_f, num_boost_round=args.delay_rounds,
                valid_sets=[dva_f], valid_names=["val"], callbacks=[lgb.early_stopping(25, verbose=False)],
            )
            oof_lgb_iters.append(int(gbm_f.best_iteration))
            oof_lgb_logits[va_mask] = _predict_lgb_logits(gbm_f, X_train[va_mask])
            print(f"[iter2][lgb_oof] Fold {f_id}: best_iter={gbm_f.best_iteration}, predicted {int(va_mask.sum()):,} rows", flush=True)
            del dtr_f, dva_f, gbm_f
            gc.collect()
        oof_lgb_s = round(time.time() - t_oof_lgb, 2)

        t_lgb = time.time()
        dtrain_lgb = lgb.Dataset(
            X_train[nc_tr], label=splits.y_bin_train[nc_tr], weight=w_delay_tr_nc,
            categorical_feature=cat_col_indices, free_raw_data=True,
        )
        dval_lgb = lgb.Dataset(
            X_val[nc_va], label=splits.y_bin_val[nc_va],
            categorical_feature=cat_col_indices, reference=dtrain_lgb, free_raw_data=False,
        )
        gbm = lgb.train(
            lgb_params, dtrain_lgb, num_boost_round=args.delay_rounds,
            valid_sets=[dval_lgb], valid_names=["val"],
            callbacks=[lgb.early_stopping(25, verbose=True), lgb.log_evaluation(25)],
        )
        lgb_train_s = round(time.time() - t_lgb, 2)
        lgb_best_iter = int(gbm.best_iteration)
        del dtrain_lgb, dval_lgb
        gc.collect()

        val_logits_a = _predict_lgb_logits(gbm, X_val)
        test_logits_a = _predict_lgb_logits(gbm, X_test)
        ko_logits_a = _predict_lgb_logits(gbm, X_ko)
        trA_logits_a = _predict_lgb_logits(gbm, X_tr_A)
        trB_logits_a = _predict_lgb_logits(gbm, X_tr_B)
        sr_arr_logits_a = _predict_lgb_logits(gbm, X_sr_arr)
        sr_dep_logits_a = _predict_lgb_logits(gbm, X_sr_dep)

        t_a_only, _ = tune_pmf_temperature(val_logits_a, splits.y_delay_val, splits.y_canceled_val, is_logits=True)
        val_metrics_a = _eval_pmf_metrics(
            apply_temperature_to_logits(val_logits_a[nc_va], t_a_only),
            splits.y_delay_val[nc_va], splits.y_bin_val[nc_va],
        )
        print(f"[iter2][Model A LGBM][Val] best_iter={lgb_best_iter} T={t_a_only:.4f} | {val_metrics_a}", flush=True)

        # 3. Model B: XGBoost hist 20-class (max_depth=6, max_bin=255, enable_categorical=False)
        xgb_params = {
            "objective": "multi:softprob",
            "num_class": NUM_BINS,
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "max_bin": 255,
            "max_depth": 6,
            "learning_rate": args.xgb_lr,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 5.0,
            "min_child_weight": 200.0,
            "nthread": args.n_jobs,
            "seed": 42,
        }
        t_bx = time.time()
        dbench_xgb = xgb.QuantileDMatrix(
            X_train[nc_tr][:n_bench], label=splits.y_bin_train[nc_tr][:n_bench],
            weight=w_delay_tr_nc[:n_bench], missing=np.nan, max_bin=255,
        )
        xgb.train(xgb_params, dbench_xgb, num_boost_round=10, verbose_eval=False)
        xgb_bench_s = round(time.time() - t_bx, 2)
        del dbench_xgb
        est_xgb_full_min = (xgb_bench_s / 10.0) * (len(w_delay_tr_nc) / max(1, n_bench)) * args.xgb_rounds / 60.0
        print(
            f"[iter2][bench] 10-tree 20-class XGBoost hist on {n_bench:,} rows: {xgb_bench_s:.2f}s "
            f"(upper-bound full {args.xgb_rounds}r est ~{est_xgb_full_min:.1f} min)",
            flush=True,
        )

        oof_xgb_logits: np.ndarray | None = None
        oof_xgb_iters: list[int] = []
        oof_xgb_s = 0.0
        if not args.no_oof_xgb:
            t_ox = time.time()
            oof_xgb_logits = np.empty((len(X_train), NUM_BINS), dtype=np.float32)
            for f_id in (0, 1):
                tr_mask = (train_folds != f_id) & nc_tr
                va_mask = train_folds == f_id
                dtr_xf = xgb.QuantileDMatrix(
                    X_train[tr_mask], label=splits.y_bin_train[tr_mask],
                    weight=w_delay_tr_all[tr_mask], missing=np.nan, max_bin=255,
                )
                dva_xf = xgb.QuantileDMatrix(
                    X_val[nc_va], label=splits.y_bin_val[nc_va],
                    ref=dtr_xf, missing=np.nan, max_bin=255,
                )
                bst_f = xgb.train(
                    {**xgb_params, "seed": 142 + f_id}, dtr_xf, num_boost_round=args.xgb_rounds,
                    evals=[(dva_xf, "val")], early_stopping_rounds=15, verbose_eval=25,
                )
                oof_xgb_iters.append(int(bst_f.best_iteration) + 1)
                oof_xgb_logits[va_mask] = _predict_xgb_logits(bst_f, X_train[va_mask])
                del dtr_xf, dva_xf, bst_f
                gc.collect()
            oof_xgb_s = round(time.time() - t_ox, 2)

        t_xgb = time.time()
        dtrain_xgb = xgb.QuantileDMatrix(
            X_train[nc_tr], label=splits.y_bin_train[nc_tr], weight=w_delay_tr_nc, missing=np.nan, max_bin=255,
        )
        dval_xgb = xgb.QuantileDMatrix(
            X_val[nc_va], label=splits.y_bin_val[nc_va], ref=dtrain_xgb, missing=np.nan, max_bin=255,
        )
        bst = xgb.train(
            xgb_params, dtrain_xgb, num_boost_round=args.xgb_rounds,
            evals=[(dval_xgb, "val")], early_stopping_rounds=15, verbose_eval=25,
        )
        xgb_train_s = round(time.time() - t_xgb, 2)
        xgb_best_iter = int(bst.best_iteration) + 1
        del dtrain_xgb, dval_xgb
        gc.collect()

        val_logits_b = _predict_xgb_logits(bst, X_val)
        test_logits_b = _predict_xgb_logits(bst, X_test)
        ko_logits_b = _predict_xgb_logits(bst, X_ko)
        trA_logits_b = _predict_xgb_logits(bst, X_tr_A)
        trB_logits_b = _predict_xgb_logits(bst, X_tr_B)
        sr_arr_logits_b = _predict_xgb_logits(bst, X_sr_arr)
        sr_dep_logits_b = _predict_xgb_logits(bst, X_sr_dep)

        t_b_only, _ = tune_pmf_temperature(val_logits_b, splits.y_delay_val, splits.y_canceled_val, is_logits=True)
        val_metrics_b = _eval_pmf_metrics(
            apply_temperature_to_logits(val_logits_b[nc_va], t_b_only),
            splits.y_delay_val[nc_va], splits.y_bin_val[nc_va],
        )
        print(f"[iter2][Model B XGB][Val] best_iter={xgb_best_iter} T={t_b_only:.4f} | {val_metrics_b}", flush=True)

        blend_info = tune_blend_on_val(val_logits_a, val_logits_b, splits.y_delay_val, splits.y_canceled_val)
        b_mode = blend_info["best_mode"]
        b_alpha = blend_info["best_alpha"]
        b_ta = blend_info["t_a"]
        b_tb = blend_info["t_b"]

        val_prior = blend_lgb_xgb_probs(val_logits_a, val_logits_b, b_ta, b_tb, b_alpha, b_mode)
        test_prior = blend_lgb_xgb_probs(test_logits_a, test_logits_b, b_ta, b_tb, b_alpha, b_mode)
        ko_prior = blend_lgb_xgb_probs(ko_logits_a, ko_logits_b, b_ta, b_tb, b_alpha, b_mode)
        trA_prior = blend_lgb_xgb_probs(trA_logits_a, trA_logits_b, b_ta, b_tb, b_alpha, b_mode)
        trB_prior = blend_lgb_xgb_probs(trB_logits_a, trB_logits_b, b_ta, b_tb, b_alpha, b_mode)
        sr_arr_prior = blend_lgb_xgb_probs(sr_arr_logits_a, sr_arr_logits_b, b_ta, b_tb, b_alpha, b_mode)
        sr_dep_prior = blend_lgb_xgb_probs(sr_dep_logits_a, sr_dep_logits_b, b_ta, b_tb, b_alpha, b_mode)

        if oof_xgb_logits is not None:
            train_oof_prior = blend_lgb_xgb_probs(oof_lgb_logits, oof_xgb_logits, b_ta, b_tb, b_alpha, b_mode)
        else:
            lp_a_tr = _log_softmax_np(oof_lgb_logits / b_ta)
            train_oof_prior = np.clip(lp_a_tr, -25.0, 0.0).astype(np.float32)

        val_metrics_blend = _eval_pmf_metrics(
            apply_temperature_to_logits(val_prior[nc_va], 1.0),
            splits.y_delay_val[nc_va], splits.y_bin_val[nc_va],
        )
        print(f"[iter2][Blend A+B][Val] mode={b_mode} alpha={b_alpha:.2f} | {val_metrics_blend}", flush=True)
        del val_logits_a, val_logits_b, test_logits_a, test_logits_b, ko_logits_a, ko_logits_b
        del trA_logits_a, trA_logits_b, trB_logits_a, trB_logits_b
        del sr_arr_logits_a, sr_arr_logits_b, sr_dep_logits_a, sr_dep_logits_b
        del oof_lgb_logits
        if oof_xgb_logits is not None:
            del oof_xgb_logits
        gc.collect()

    # 4. Model C: Isolated Apple Silicon MPS Direct-CRPS + CE Residual MLP
    t_mlp = time.time()
    ITER2_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp_mlp_dir = ITER2_MODEL_DIR / "_tmp_mlp"
    shutil.rmtree(tmp_mlp_dir, ignore_errors=True)
    tmp_mlp_dir.mkdir(parents=True, exist_ok=True)

    cat_vocab_len = len(manifest["categorical_vocabs"]["cat_vocab"])
    owner_vocab_len = len(manifest["categorical_vocabs"]["owner_vocab"])
    scaler = fit_train_scaler(X_train, active_cols, cat_vocab_len, owner_vocab_len)
    scaler_json = {
        **scaler,
        "impute_vals": scaler["impute_vals"].tolist(),
        "mean": scaler["mean"].tolist(),
        "std": scaler["std"].tolist(),
    }
    with (tmp_mlp_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "scaler": scaler_json,
                "epochs": args.mlp_epochs,
                "batch_size": args.mlp_batch_size,
                "lr": args.mlp_lr,
                "val_blend_crps": val_metrics_blend["crps_min"],
                "run_oof_mlp": True,
            },
            f,
        )
    np.save(tmp_mlp_dir / "X_train.npy", X_train)
    np.save(tmp_mlp_dir / "X_val.npy", X_val)
    np.save(tmp_mlp_dir / "train_oof_prior.npy", train_oof_prior)
    np.save(tmp_mlp_dir / "val_prior.npy", val_prior)
    np.save(tmp_mlp_dir / "y_delay_train.npy", splits.y_delay_train)
    np.save(tmp_mlp_dir / "y_bin_train.npy", splits.y_bin_train)
    np.save(tmp_mlp_dir / "y_canceled_train.npy", splits.y_canceled_train)
    np.save(tmp_mlp_dir / "w_delay_tr_all.npy", w_delay_tr_all)
    np.save(tmp_mlp_dir / "train_folds.npy", train_folds)
    np.save(tmp_mlp_dir / "y_delay_val.npy", splits.y_delay_val)
    np.save(tmp_mlp_dir / "y_bin_val.npy", splits.y_bin_val)
    np.save(tmp_mlp_dir / "y_canceled_val.npy", splits.y_canceled_val)
    for sk, x_arr, p_arr in [
        ("test", X_test, test_prior),
        ("ko", X_ko, ko_prior),
        ("trA", X_tr_A, trA_prior),
        ("trB", X_tr_B, trB_prior),
        ("sr_arr", X_sr_arr, sr_arr_prior),
        ("sr_dep", X_sr_dep, sr_dep_prior),
    ]:
        np.save(tmp_mlp_dir / f"X_{sk}.npy", x_arr)
        np.save(tmp_mlp_dir / f"{sk}_prior.npy", p_arr)

    mlp_ckpt_path = ITER2_MODEL_DIR / "delay_residual_mlp.pt"
    subprocess.run(
        [
            sys.executable, "-m", "pipeline.models.train_iter2",
            "--mlp-worker", "--worker-dir", str(tmp_mlp_dir), "--mlp-out", str(mlp_ckpt_path),
        ],
        check=True,
    )
    with (tmp_mlp_dir / "mlp_result.json").open("r", encoding="utf-8") as f:
        mlp_res = json.load(f)
    use_mlp = bool(mlp_res["use_mlp"])
    mlp_info = mlp_res["mlp_info"]
    oof_mlp_histories = mlp_res["mlp_oof_histories"]
    mlp_device = mlp_res["device"]
    mlp_train_s = round(time.time() - t_mlp, 2)

    if use_mlp:
        train_oof_final_raw = np.load(tmp_mlp_dir / "train_oof_mlp_logits.npy")
        val_final_raw = np.load(tmp_mlp_dir / "val_mlp_logits.npy")
        test_final_raw = np.load(tmp_mlp_dir / "test_mlp_logits.npy")
        ko_final_raw = np.load(tmp_mlp_dir / "ko_mlp_logits.npy")
        trA_final_raw = np.load(tmp_mlp_dir / "trA_mlp_logits.npy")
        trB_final_raw = np.load(tmp_mlp_dir / "trB_mlp_logits.npy")
        sr_arr_final_raw = np.load(tmp_mlp_dir / "sr_arr_mlp_logits.npy")
        sr_dep_final_raw = np.load(tmp_mlp_dir / "sr_dep_mlp_logits.npy")
        del train_oof_prior, val_prior, test_prior, ko_prior, trA_prior, trB_prior, sr_arr_prior, sr_dep_prior
    else:
        train_oof_final_raw = train_oof_prior
        val_final_raw = val_prior
        test_final_raw = test_prior
        ko_final_raw = ko_prior
        trA_final_raw = trA_prior
        trB_final_raw = trB_prior
        sr_arr_final_raw = sr_arr_prior
        sr_dep_final_raw = sr_dep_prior

    shutil.rmtree(tmp_mlp_dir, ignore_errors=True)
    gc.collect()

    best_T, temp_info = tune_pmf_temperature(
        val_final_raw, splits.y_delay_val, splits.y_canceled_val, is_logits=True, centers=BIN_CENTERS
    )
    val_pmf_nc = apply_temperature_to_logits(val_final_raw[nc_va], best_T)
    val_metrics_final = _eval_pmf_metrics(val_pmf_nc, splits.y_delay_val[nc_va], splits.y_bin_val[nc_va])
    print(f"[iter2][Final Delay][Val] T={best_T:.4f} | {val_metrics_final}", flush=True)

    # 5. Upgraded Cancellation Model (CatBoost depth=7 + 2-Fold OOF capped at 200 iters)
    import pickle

    y_can_va_i = splits.y_canceled_val.astype(np.int32)
    if prev_meta is not None:
        cb_cancel = CatBoostClassifier()
        cb_cancel.load_model(str(ITER2_MODEL_DIR / "cancel_catboost.cbm"))
        with (ITER2_MODEL_DIR / "cancel_calibrator.pkl").open("rb") as f:
            cal_obj = pickle.load(f)
        cal_method = str(cal_obj["method"])
        calibrator = cal_obj["calibrator"]
        oof_can_iters = list(prev_meta["cancel_oof_iters"])
        cancel_best_iter = int(prev_meta["cancel_best_iteration"])
        cancel_train_s = float(prev_meta["cancel_train_seconds"])
        p_val_can_raw = _predict_cancel_raw(cb_cancel, X_val, active_cols, cat_cols)
        p_val_can_cal = _apply_cancel_calibrator(p_val_can_raw, cal_method, calibrator)
        val_can_brier = float(brier_score_loss(y_can_va_i, p_val_can_cal))
        val_can_auc = float(roc_auc_score(y_can_va_i, p_val_can_cal))
        val_can_ece = ece_10bin(y_can_va_i, p_val_can_cal)
        cal_info = dict(prev_meta["val_metrics"]["cancel_calibration"])
        oof_can_logits_loaded = np.load(STACK_LOGITS_DIR / "train_oof_cancel_logits.npy").astype(np.float64)
        p_oof_can_cal = np.clip(1.0 / (1.0 + np.exp(-oof_can_logits_loaded)), 1e-6, 1.0 - 1e-6)
    else:
        t_can = time.time()
        y_can_tr_i = splits.y_canceled_train.astype(np.int32)
        df_can_va = _to_catboost_df(X_val, active_cols, cat_cols)

        oof_cancel_iters = min(args.cancel_rounds, 200)
        oof_p_can_raw = np.empty(len(X_train), dtype=np.float64)
        oof_can_iters = []
        for f_id in (0, 1):
            tr_m = train_folds != f_id
            va_m = train_folds == f_id
            df_tr_f = _to_catboost_df(X_train[tr_m], active_cols, cat_cols)
            df_va_f = _to_catboost_df(X_train[va_m], active_cols, cat_cols)
            cb_f = CatBoostClassifier(
                iterations=oof_cancel_iters, depth=7, learning_rate=args.cancel_lr, l2_leaf_reg=5.0,
                loss_function="Logloss", eval_metric="Logloss", cat_features=cat_cols,
                thread_count=args.n_jobs, random_seed=42 + f_id, allow_writing_files=False, verbose=50,
            )
            cb_f.fit(
                df_tr_f, y_can_tr_i[tr_m], sample_weight=w_delay_tr_all[tr_m],
                eval_set=(df_can_va, y_can_va_i), early_stopping_rounds=25, verbose=50,
            )
            oof_can_iters.append(int(cb_f.get_best_iteration()))
            oof_p_can_raw[va_m] = np.clip(cb_f.predict_proba(df_va_f)[:, 1], 1e-6, 1.0 - 1e-6)
            del df_tr_f, df_va_f, cb_f
            gc.collect()

        df_can_tr = _to_catboost_df(X_train, active_cols, cat_cols)
        cb_cancel = CatBoostClassifier(
            iterations=args.cancel_rounds, depth=7, learning_rate=args.cancel_lr, l2_leaf_reg=5.0,
            loss_function="Logloss", eval_metric="Logloss", cat_features=cat_cols,
            thread_count=args.n_jobs, random_seed=42, allow_writing_files=False, verbose=50,
        )
        cb_cancel.fit(
            df_can_tr, y_can_tr_i, sample_weight=w_delay_tr_all,
            eval_set=(df_can_va, y_can_va_i), early_stopping_rounds=30, verbose=50,
        )
        cancel_train_s = round(time.time() - t_can, 2)
        cancel_best_iter = int(cb_cancel.get_best_iteration())
        p_val_can_raw = np.clip(cb_cancel.predict_proba(df_can_va)[:, 1], 1e-6, 1.0 - 1e-6)
        del df_can_tr, df_can_va
        gc.collect()

        cal_method, calibrator, cal_info = _fit_best_cancel_calibrator(p_val_can_raw, y_can_va_i, val_groups=val_dates)
        p_val_can_cal = _apply_cancel_calibrator(p_val_can_raw, cal_method, calibrator)
        val_can_brier = float(brier_score_loss(y_can_va_i, p_val_can_cal))
        val_can_auc = float(roc_auc_score(y_can_va_i, p_val_can_cal))
        val_can_ece = ece_10bin(y_can_va_i, p_val_can_cal)
        p_oof_can_cal = _apply_cancel_calibrator(oof_p_can_raw, cal_method, calibrator)
        print(
            f"[iter2][cancel][Val] trained in {cancel_train_s}s (best_iter={cancel_best_iter}) | "
            f"cal={cal_method} | Brier={val_can_brier:.5f} AUC={val_can_auc:.4f} ECE={val_can_ece:.5f}",
            flush=True,
        )

    val_metrics = {
        "n_val_total": int(len(X_val)),
        "n_val_noncanceled": int(nc_va.sum()),
        "model_a_lgb_val": val_metrics_a,
        "model_b_xgb_val": val_metrics_b,
        "blend_ab_val": val_metrics_blend,
        "delay_crps_min": round(val_metrics_final["crps_min"], 4),
        "delay_mae_min": round(val_metrics_final["mae_min"], 4),
        "delay_logloss": round(val_metrics_final["logloss"], 5),
        "delay_brier_gt6": round(val_metrics_final["brier_gt6"], 5),
        "delay_brier_gt15": round(val_metrics_final["brier_gt15"], 5),
        "delay_cov_le_q90": round(val_metrics_final["cov_le_q90"], 4),
        "temperature_tuning": temp_info,
        "cancel_brier": round(val_can_brier, 5),
        "cancel_roc_auc": round(val_can_auc, 4),
        "cancel_ece_10bin": round(val_can_ece, 5),
        "cancel_calibration": cal_info,
    }

    # 6. Export Artifacts & float16 stack_logits/
    STACK_LOGITS_DIR.mkdir(parents=True, exist_ok=True)
    if prev_meta is None:
        gbm.save_model(str(ITER2_MODEL_DIR / "delay_lgbm.txt"), num_iteration=lgb_best_iter)
        bst.save_model(str(ITER2_MODEL_DIR / "delay_xgb.ubj"))
        cb_cancel.save_model(str(ITER2_MODEL_DIR / "cancel_catboost.cbm"))
        with (ITER2_MODEL_DIR / "cancel_calibrator.pkl").open("wb") as f:
            pickle.dump({"method": cal_method, "calibrator": calibrator}, f)

    def _save_logits_pair(prefix: str, raw_delay_logits: np.ndarray, p_can_cal: np.ndarray) -> dict[str, Any]:
        scaled_lp = np.clip(_log_softmax_np(raw_delay_logits / best_T), -25.0, 0.0).astype(np.float16)
        can_lgt = np.clip(_logit(p_can_cal), -15.0, 15.0).astype(np.float16)
        assert np.all(np.isfinite(scaled_lp)), f"{prefix}_delay_logits has non-finite values"
        assert np.all(np.isfinite(can_lgt)), f"{prefix}_cancel_logits has non-finite values"
        dp = STACK_LOGITS_DIR / f"{prefix}_delay_logits.npy"
        cp = STACK_LOGITS_DIR / f"{prefix}_cancel_logits.npy"
        np.save(dp, scaled_lp)
        np.save(cp, can_lgt)
        return {
            "delay_file": dp.name,
            "delay_shape": list(scaled_lp.shape),
            "cancel_file": cp.name,
            "cancel_shape": list(can_lgt.shape),
            "dtype": "float16",
        }

    p_test_can_cal = _apply_cancel_calibrator(_predict_cancel_raw(cb_cancel, X_test, active_cols, cat_cols), cal_method, calibrator)
    p_ko_can_cal = _apply_cancel_calibrator(_predict_cancel_raw(cb_cancel, X_ko, active_cols, cat_cols), cal_method, calibrator)
    p_trA_can_cal = _apply_cancel_calibrator(_predict_cancel_raw(cb_cancel, X_tr_A, active_cols, cat_cols), cal_method, calibrator)
    p_trB_can_cal = _apply_cancel_calibrator(_predict_cancel_raw(cb_cancel, X_tr_B, active_cols, cat_cols), cal_method, calibrator)
    p_sr_arr_can_cal = _apply_cancel_calibrator(_predict_cancel_raw(cb_cancel, X_sr_arr, active_cols, cat_cols), cal_method, calibrator)
    p_sr_dep_can_cal = _apply_cancel_calibrator(_predict_cancel_raw(cb_cancel, X_sr_dep, active_cols, cat_cols), cal_method, calibrator)

    stack_manifest = {
        "train_oof": _save_logits_pair("train_oof", train_oof_final_raw, p_oof_can_cal),
        "val": _save_logits_pair("val", val_final_raw, p_val_can_cal),
        "test": _save_logits_pair("test", test_final_raw, p_test_can_cal),
        "knockon_slice_test": _save_logits_pair("knockon_slice_test", ko_final_raw, p_ko_can_cal),
        "transfers_test_A": _save_logits_pair("transfers_test_A", trA_final_raw, p_trA_can_cal),
        "transfers_test_B": _save_logits_pair("transfers_test_B", trB_final_raw, p_trB_can_cal),
        "sample_routes_test": _save_logits_pair("sample_routes_test", sr_arr_final_raw, p_sr_arr_can_cal),
        "sample_routes_test_dep": _save_logits_pair("sample_routes_test_dep", sr_dep_final_raw, p_sr_dep_can_cal),
    }

    del train_oof_final_raw, val_final_raw
    gc.collect()

    if prev_meta is not None:
        top_feats = list(prev_meta["top25_lgb_gain_features"])
    else:
        gains = gbm.feature_importance(importance_type="gain")
        top_feats = sorted(
            [(active_cols[i], round(float(gains[i]), 2)) for i in range(len(active_cols))],
            key=lambda x: x[1],
            reverse=True,
        )[:25]

    free_gib_after = check_disk_budget()
    meta_payload = {
        "model_name": "iter2_t12_gbdt_crps_mlp",
        "tier": "tier1_plus_tier2_plus_engineered",
        "n_features": len(active_cols),
        "feature_cols": active_cols,
        "cat_cols": cat_cols,
        "engineered_cols": ENGINEERED_COLS,
        "horizon_clamp_max_min": 210.0,
        "nov_weight": nov_weight,
        "weather_drift_ablation": ablation_log,
        "lgb_bench_500k_10trees_s": lgb_bench_s,
        "lgb_oof_iters": oof_lgb_iters,
        "lgb_oof_seconds": oof_lgb_s,
        "lgb_best_iteration": lgb_best_iter,
        "lgb_train_seconds": lgb_train_s,
        "xgb_bench_500k_10trees_s": xgb_bench_s,
        "xgb_oof_iters": oof_xgb_iters,
        "xgb_oof_seconds": oof_xgb_s,
        "xgb_best_iteration": xgb_best_iter,
        "xgb_train_seconds": xgb_train_s,
        "blend_config": {k: v for k, v in blend_info.items() if k != "history"},
        "mlp_used": use_mlp,
        "mlp_device": mlp_device,
        "mlp_train_seconds": mlp_train_s,
        "mlp_info": mlp_info,
        "mlp_oof_histories": oof_mlp_histories,
        "final_temperature": float(best_T),
        "cancel_oof_iters": oof_can_iters,
        "cancel_best_iteration": cancel_best_iter,
        "cancel_calibrator_method": cal_method,
        "cancel_train_seconds": cancel_train_s,
        "top25_lgb_gain_features": top_feats,
        "val_metrics": val_metrics,
        "stack_logits_manifest": stack_manifest,
        "free_disk_after_gib": round(free_gib_after, 2),
    }
    with (ITER2_MODEL_DIR / "model_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)
    print(f"[iter2] Saved model artifacts + stack_logits/ -> {ITER2_MODEL_DIR} (free disk: {free_gib_after:.2f} GiB)", flush=True)

    # 7. Held-Out Evaluation across All 4 Test Datasets
    t_eval = time.time()
    test_bundle = make_pmf_bundle(apply_temperature_to_logits(test_final_raw, best_T), p_test_can_cal, centers=BIN_CENTERS)
    ko_bundle = make_pmf_bundle(apply_temperature_to_logits(ko_final_raw, best_T), p_ko_can_cal, centers=BIN_CENTERS)
    tr_A_bundle = make_pmf_bundle(apply_temperature_to_logits(trA_final_raw, best_T), p_trA_can_cal, centers=BIN_CENTERS)
    tr_B_bundle = make_pmf_bundle(apply_temperature_to_logits(trB_final_raw, best_T), p_trB_can_cal, centers=BIN_CENTERS)
    sr_arr_bundle = make_pmf_bundle(apply_temperature_to_logits(sr_arr_final_raw, best_T), p_sr_arr_can_cal, centers=BIN_CENTERS)
    sr_dep_bundle = make_pmf_bundle(apply_temperature_to_logits(sr_dep_final_raw, best_T), p_sr_dep_can_cal, centers=BIN_CENTERS)

    score_and_save_model(
        name="iter2_t12_gbdt_crps_mlp",
        test_bundle=test_bundle,
        ko_bundle=ko_bundle,
        tr_A_bundle=tr_A_bundle,
        tr_B_bundle=tr_B_bundle,
        sr_bundle=(sr_arr_bundle, sr_dep_bundle),
        out_path=ITER2_RESULTS_PATH,
        eval_datasets=eval_ds,
        val_metrics=val_metrics,
        extra_meta={
            "tier": "tier1_plus_tier2_plus_engineered",
            "n_features": len(active_cols),
            "horizon_clamp_max_min": 210.0,
            "drop_wx_temp_c": drop_wx_temp,
            "nov_weight": nov_weight,
            "lgb_best_iteration": lgb_best_iter,
            "xgb_best_iteration": xgb_best_iter,
            "blend_mode": b_mode,
            "blend_alpha_lgb": b_alpha,
            "mlp_used": use_mlp,
            "mlp_best_epoch": int(mlp_info["best_epoch"]),
            "final_temperature": float(best_T),
            "cancel_best_iteration": cancel_best_iter,
            "cancel_calibrator_method": cal_method,
            "eval_predict_seconds": round(time.time() - t_eval, 2),
            "total_seconds": round(time.time() - t_all, 2),
            "top25_lgb_gain_features": top_feats,
        },
    )
    print(f"[iter2] Complete in {round(time.time() - t_all, 2)}s!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-jobs", type=int, default=8, help="CPU thread count for GBDTs (default: 8)")
    parser.add_argument("--nov-weight", type=float, default=None, help="Override November IRIS recency weight (default: auto-ablate 1.5 vs 1.0)")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip weather drift ablation and keep all 113 base cols")
    parser.add_argument("--delay-rounds", type=int, default=200, help="Max rounds for Model A LightGBM (default: 200)")
    parser.add_argument("--delay-lr", type=float, default=0.095, help="Learning rate for Model A LightGBM (default: 0.095)")
    parser.add_argument("--xgb-rounds", type=int, default=140, help="Max rounds for Model B XGBoost hist (default: 140)")
    parser.add_argument("--xgb-lr", type=float, default=0.10, help="Learning rate for Model B XGBoost hist (default: 0.10)")
    parser.add_argument("--no-oof-xgb", action="store_true", help="Skip 2-fold OOF XGBoost and use OOF LightGBM as Train MLP prior")
    parser.add_argument("--cancel-rounds", type=int, default=350, help="Max iterations for CatBoost cancel model (default: 350)")
    parser.add_argument("--cancel-lr", type=float, default=0.095, help="Learning rate for CatBoost cancel model (default: 0.095)")
    parser.add_argument("--mlp-epochs", type=int, default=8, help="Max epochs for MPS Residual MLP (default: 8)")
    parser.add_argument("--mlp-batch-size", type=int, default=8192, help="Batch size for MPS Residual MLP (default: 8192)")
    parser.add_argument("--mlp-lr", type=float, default=2e-4, help="Learning rate for MPS Residual MLP (default: 2e-4)")
    parser.add_argument("--resume-from-gbdt", action="store_true", help="Reload saved GBDT + CatBoost models (when mlp_used=False) and re-run MPS Residual MLP + export + eval")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast end-to-end smoke test without writing iter2 artifacts")
    parser.add_argument("--mlp-worker", action="store_true", help="Internal isolated PyTorch MPS worker mode")
    parser.add_argument("--worker-dir", type=str, default="", help="Internal worker directory")
    parser.add_argument("--mlp-out", type=str, default="", help="Internal MLP checkpoint output path")
    args = parser.parse_args()

    if args.mlp_worker:
        run_mlp_worker(Path(args.worker_dir), Path(args.mlp_out))
    else:
        run_main_pipeline(args)


if __name__ == "__main__":
    main()
