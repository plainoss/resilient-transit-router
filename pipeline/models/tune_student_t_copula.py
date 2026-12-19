"""Batch B: Student-t Factor Copula & Regime-Pair Correlation Scale Tuner.

Fits:
  - Tail degrees of freedom ``nu in {4, 6, 8, 12}`` (using exact closed-form Student-t CDF
    for even integer ``nu`` running natively on CUDA/MPS/CPU),
  - Regime-pair correlation scaling ``alpha_pair`` for ``{FV->FV, FV->RV, RV->FV, RV->RV}``

strictly on ``transfers_val`` (constructed from ``snapshots_val.parquet`` via
GroupKFold(service_date) CV — ZERO Test tuning!). Then evaluates on ``transfers_test``
and ``sample_routes_test``, and emits ``student_t_copula_params.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from pipeline.eval_harness import _transfer_slice_metrics, ece_10bin, roc_auc_score_fast
from pipeline.models.build_gnn_graphs_v2 import FEATURE_V2_FILES, SNAPSHOT_V2_FILES, configure_v2_paths
from pipeline.models.common import BIN_CENTERS, MODELS_DIR, NUM_BINS, load_aligned_eval_datasets
from pipeline.models.het_st_gat import resolve_device
from pipeline.models.train_iter3 import compute_indep_pmf_transfer_probs_fast
from pipeline.models.train_iter7_gnn_v2 import build_val_transfer_pairs_from_snapshots

REGIME_PAIR_NAMES = ("FV->FV", "FV->RV", "RV->FV", "RV->RV")
NU_CANDIDATES = (4, 6, 8, 12)
ALPHA_PAIR_GRID = (0.0, 0.25, 0.50, 0.70, 0.85, 1.0, 1.15)


def student_t_even_cdf_torch(t: torch.Tensor, nu: int) -> torch.Tensor:
    """Exact closed-form Student-t_nu CDF for even integer nu in {2, 4, 6, 8, 10, 12, ...}."""
    if nu < 2 or nu % 2 != 0:
        raise ValueError(f"Expected positive even nu, got {nu}")
    n = nu // 2
    nu_f = float(nu)
    inv_sqrt = torch.rsqrt(nu_f + t * t)
    s = t * inv_sqrt
    c2 = nu_f * (inv_sqrt * inv_sqrt)

    acc = torch.ones_like(t)
    term = torch.ones_like(t)
    for k in range(1, n):
        # coeff_k / coeff_{k-1} = (2k - 1) / (2k)
        term = term * ((2.0 * k - 1.0) / (2.0 * k)) * c2
        acc = acc + term
    return (0.5 + 0.5 * s * acc).clamp(1e-7, 1.0 - 1e-7)


def regime_pair_indices(reg_a: np.ndarray, reg_b: np.ndarray) -> np.ndarray:
    """0: FV->FV, 1: FV->RV, 2: RV->FV, 3: RV->RV."""
    return (2 * (np.asarray(reg_a) >= 0.5).astype(np.int8) + (np.asarray(reg_b) >= 0.5).astype(np.int8)).astype(np.int8)


def scale_factor_L_by_regime_pair(
    L_a: np.ndarray,
    L_b: np.ndarray,
    reg_pair: np.ndarray,
    alpha_by_pair: dict[str, float],
    max_norm: float = 0.98,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale pair factor loadings by sqrt(alpha_pair) and project onto ||L||_2 <= max_norm."""
    scales = np.array([math.sqrt(max(0.0, float(alpha_by_pair[nm]))) for nm in REGIME_PAIR_NAMES], dtype=np.float32)
    sc = scales[reg_pair][:, None]

    def _proj(arr: np.ndarray) -> np.ndarray:
        out = np.asarray(arr, dtype=np.float32) * sc
        norms = np.linalg.norm(out, axis=-1, keepdims=True)
        proj = np.where(norms > max_norm, max_norm / np.maximum(norms, 1e-8), 1.0).astype(np.float32)
        return (out * proj).astype(np.float32)

    return _proj(L_a), _proj(L_b)


@torch.no_grad()
def compute_student_t_copula_transfer_probs_mc(
    pmf_a: np.ndarray,
    pcan_a: np.ndarray,
    L_a: np.ndarray,
    pmf_b: np.ndarray,
    pcan_b: np.ndarray,
    L_b: np.ndarray,
    sched_buf_min: np.ndarray,
    min_tr_min: np.ndarray,
    *,
    nu: int = 6,
    device: torch.device,
    n_draws: int = 4000,
    chunk_size: int = 8192,
    seed: int = 42,
) -> np.ndarray:
    """Exact discrete inverse-CDF Student-t_nu Factor Copula transfer catch probability."""
    n = len(pmf_a)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out

    if nu < 2 or nu % 2 != 0:
        raise ValueError(f"Expected positive even nu, got {nu}")

    centers_t = torch.tensor(BIN_CENTERS, dtype=torch.float32, device=device)
    gen_dev = device if device.type in ("cuda", "mps") else torch.device("cpu")
    gen = torch.Generator(device=gen_dev).manual_seed(seed)
    factor_dim = int(L_a.shape[1])

    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        bs = e - s
        la_t = torch.from_numpy(np.ascontiguousarray(L_a[s:e])).to(device, dtype=torch.float32)
        lb_t = torch.from_numpy(np.ascontiguousarray(L_b[s:e])).to(device, dtype=torch.float32)
        cdf_a = torch.cumsum(torch.from_numpy(np.ascontiguousarray(pmf_a[s:e])).to(device, dtype=torch.float32), dim=-1)
        cdf_b = torch.cumsum(torch.from_numpy(np.ascontiguousarray(pmf_b[s:e])).to(device, dtype=torch.float32), dim=-1)
        cdf_a[:, -1] = 1.0
        cdf_b[:, -1] = 1.0

        sig_a = torch.sqrt((1.0 - (la_t * la_t).sum(dim=-1)).clamp(min=1e-4))[:, None]
        sig_b = torch.sqrt((1.0 - (lb_t * lb_t).sum(dim=-1)).clamp(min=1e-4))[:, None]

        # Antithetic Gaussian draws + Chi2(nu)/nu scale directly on gen_dev -> Student-t_nu marginals
        half_m = n_draws // 2
        z_f = torch.randn((bs, factor_dim, half_m), generator=gen, device=gen_dev, dtype=torch.float32)
        e_a = torch.randn((bs, half_m), generator=gen, device=gen_dev, dtype=torch.float32)
        e_b = torch.randn((bs, half_m), generator=gen, device=gen_dev, dtype=torch.float32)
        chi2 = torch.zeros((bs, half_m), device=gen_dev, dtype=torch.float32)
        for _ in range(nu // 2):
            u_c = torch.rand((bs, half_m), generator=gen, device=gen_dev, dtype=torch.float32).clamp_(min=1e-7)
            chi2.add_(-2.0 * torch.log(u_c))
        if gen_dev != device:
            z_f = z_f.to(device)
            e_a = e_a.to(device)
            e_b = e_b.to(device)
            chi2 = chi2.to(device)
        inv_s = torch.rsqrt((chi2 / float(nu)).clamp(min=1e-5))

        x_a_pos = (torch.bmm(la_t.unsqueeze(1), z_f).squeeze(1) + sig_a * e_a) * inv_s
        x_b_pos = (torch.bmm(lb_t.unsqueeze(1), z_f).squeeze(1) + sig_b * e_b) * inv_s
        t_a = torch.cat([x_a_pos, -x_a_pos], dim=-1)
        t_b = torch.cat([x_b_pos, -x_b_pos], dim=-1)

        u_a = student_t_even_cdf_torch(t_a, nu)
        u_b = student_t_even_cdf_torch(t_b, nu)

        idx_a = torch.searchsorted(cdf_a, u_a).clamp(0, NUM_BINS - 1)
        idx_b = torch.searchsorted(cdf_b, u_b).clamp(0, NUM_BINS - 1)
        d_a = centers_t[idx_a]
        d_b = centers_t[idx_b]

        slack = torch.from_numpy(np.ascontiguousarray(sched_buf_min[s:e] - min_tr_min[s:e])).to(device, dtype=torch.float32)[:, None]
        p_cond = ((d_b - d_a + slack) >= 0.0).float().mean(dim=-1).cpu().numpy().astype(np.float64)
        out[s:e] = (1.0 - pcan_a[s:e]) * (1.0 - pcan_b[s:e]) * p_cond

    return np.clip(out, 1e-6, 1.0 - 1e-6)


def tune_student_t_on_val(
    *,
    val_pmf: np.ndarray,
    val_pcan: np.ndarray,
    val_L: np.ndarray,
    val_is_reg: np.ndarray,
    val_tr_pairs: dict[str, np.ndarray],
    device: torch.device,
    pair_dates: np.ndarray | None = None,
    n_draws: int = 2000,
    seed: int = 42,
) -> tuple[int, dict[str, float], dict[str, Any]]:
    """Tune (nu, alpha_by_regime_pair) strictly on Val transfer pairs via GroupKFold(service_date) / Val."""
    u = val_tr_pairs["u_row"]
    v = val_tr_pairs["v_row"]
    y = val_tr_pairs["caught"].astype(np.float64)
    buf = val_tr_pairs["sched_buf"]
    mtr = val_tr_pairs["min_tr"]
    rp = regime_pair_indices(val_is_reg[u], val_is_reg[v])

    # Split Val transfer pairs into deterministic GroupKFold(service_date) folds strictly inside Val
    if pair_dates is not None and len(np.unique(pair_dates)) >= 3:
        uniq_d = np.sort(np.unique(pair_dates))
        d_to_f = {d: int(i % 3) for i, d in enumerate(uniq_d)}
        fold_ids = np.array([d_to_f[d] for d in pair_dates], dtype=np.int8)
    else:
        fold_ids = (np.arange(len(y)) % 3).astype(np.int8)

    nu_reports: list[dict[str, Any]] = []
    best_nu = 6
    best_alpha_map = {nm: 1.0 for nm in REGIME_PAIR_NAMES}
    best_oof_brier = float("inf")

    for nu in NU_CANDIDATES:
        # Step A: tune alpha per regime-pair via 3-fold Val CV
        alpha_by_pair: dict[str, float] = {}
        oof_p = np.empty(len(y), dtype=np.float64)
        for p_idx, p_name in enumerate(REGIME_PAIR_NAMES):
            m_pair = rp == p_idx
            if int(m_pair.sum()) < 200:
                alpha_by_pair[p_name] = 1.0
                if np.any(m_pair):
                    oof_p[m_pair] = compute_student_t_copula_transfer_probs_mc(
                        val_pmf[u[m_pair]], val_pcan[u[m_pair]], val_L[u[m_pair]],
                        val_pmf[v[m_pair]], val_pcan[v[m_pair]], val_L[v[m_pair]],
                        buf[m_pair], mtr[m_pair], nu=nu, device=device, n_draws=n_draws, seed=seed,
                    )
                continue

            # Evaluate candidate alphas once on pair subset (zero leakage; exact CV split by fold_ids)
            cand_preds: dict[float, np.ndarray] = {}
            for a_try in ALPHA_PAIR_GRID:
                tmp_map = {nm: a_try for nm in REGIME_PAIR_NAMES}
                la_s, lb_s = scale_factor_L_by_regime_pair(val_L[u[m_pair]], val_L[v[m_pair]], rp[m_pair], tmp_map)
                cand_preds[a_try] = compute_student_t_copula_transfer_probs_mc(
                    val_pmf[u[m_pair]], val_pcan[u[m_pair]], la_s,
                    val_pmf[v[m_pair]], val_pcan[v[m_pair]], lb_s,
                    buf[m_pair], mtr[m_pair], nu=nu, device=device, n_draws=n_draws, seed=seed,
                )

            f_sub = fold_ids[m_pair]
            y_sub = y[m_pair]
            oof_sub = np.empty(len(y_sub), dtype=np.float64)
            chosen_fold_alphas = []
            for f_id in (0, 1, 2):
                tr_m = f_sub != f_id
                va_m = f_sub == f_id
                best_a_f = min(ALPHA_PAIR_GRID, key=lambda a: float(np.mean((cand_preds[a][tr_m] - y_sub[tr_m]) ** 2)))
                chosen_fold_alphas.append(best_a_f)
                oof_sub[va_m] = cand_preds[best_a_f][va_m]
            oof_p[m_pair] = oof_sub
            alpha_by_pair[p_name] = float(np.median(chosen_fold_alphas))

        br = float(np.mean((oof_p - y) ** 2))
        auc = roc_auc_score_fast(y, oof_p)
        ece = ece_10bin(y, oof_p)
        nu_reports.append({"nu": nu, "alpha_by_regime_pair": dict(alpha_by_pair), "val_cv_brier": round(br, 6), "val_cv_auc": round(auc, 5), "val_cv_ece": round(ece, 6)})
        print(f"[student_t][Val CV] nu={nu:2d} | Brier={br:.6f} AUC={auc:.5f} ECE={ece:.6f} | alpha={alpha_by_pair}", flush=True)
        if br < best_oof_brier - 1e-7:
            best_oof_brier = br
            best_nu = nu
            best_alpha_map = dict(alpha_by_pair)

    return best_nu, best_alpha_map, {"nu_sweep": nu_reports, "selected_nu": best_nu, "selected_alpha_by_regime_pair": best_alpha_map}


def run_smoke_test(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    device = resolve_device(args.device)
    print(f"[student_t][smoke] Running on device={device}...", flush=True)

    # 1. Verify exact closed-form even Student-t CDF against scipy.stats.t.cdf
    from scipy.stats import t as scipy_t

    grid = torch.linspace(-6.0, 6.0, 200, dtype=torch.float32)
    for nu in NU_CANDIDATES:
        ours = student_t_even_cdf_torch(grid, nu).numpy()
        ref = scipy_t.cdf(grid.numpy(), df=nu)
        max_err = float(np.max(np.abs(ours - ref)))
        assert max_err < 1e-5, f"Student-t CDF mismatch for nu={nu}: {max_err}"

    # 2. Verify alpha=0 parity vs exact discrete convolution on real Val transfer slice
    preds_dir = (args.models_dir or MODELS_DIR) / "iter9_ens" / "preds"
    if not (preds_dir / "val_delay_logits.npy").exists():
        preds_dir = (args.models_dir or MODELS_DIR) / "iter7" / "preds"
    assert (preds_dir / "val_delay_logits.npy").exists(), f"Missing Val predictions under {preds_dir}"

    val_dl = np.load(preds_dir / "val_delay_logits.npy")[:50_000].astype(np.float64)
    val_pmf = np.exp(val_dl - np.max(val_dl, axis=1, keepdims=True))
    val_pmf /= val_pmf.sum(axis=1, keepdims=True)
    val_pcan = 1.0 / (1.0 + np.exp(-np.load(preds_dir / "val_cancel_logits.npy")[:50_000].astype(np.float64)))
    val_L = np.load(preds_dir / "val_factor_L.npy")[:50_000].astype(np.float32)
    val_reg = pq.read_table(FEATURE_V2_FILES["val"], columns=["is_regional"])["is_regional"].to_numpy(zero_copy_only=False)[:50_000]
    val_dates = pq.read_table(SNAPSHOT_V2_FILES["val"], columns=["service_date"])["service_date"].to_pandas().astype(str).to_numpy()[:50_000]

    # Build 2k pairs strictly inside first 50k Val rows
    rng = np.random.default_rng(42)
    n_p = 2000
    u_r = rng.integers(0, 50_000, size=n_p)
    v_r = rng.integers(0, 50_000, size=n_p)
    buf = rng.uniform(5.0, 25.0, size=n_p).astype(np.float32)
    mtr = np.full(n_p, 6.0, dtype=np.float32)
    yt = (rng.random(n_p) < 0.7).astype(np.int8)
    val_pairs_sm = {"u_row": u_r, "v_row": v_r, "sched_buf": buf, "min_tr": mtr, "caught": yt}

    p_ind = compute_indep_pmf_transfer_probs_fast(val_pmf[u_r], val_pcan[u_r], val_pmf[v_r], val_pcan[v_r], buf, mtr)
    zL = np.zeros_like(val_L[u_r])
    p_st0 = compute_student_t_copula_transfer_probs_mc(
        val_pmf[u_r], val_pcan[u_r], zL, val_pmf[v_r], val_pcan[v_r], zL, buf, mtr, nu=6, device=device, n_draws=4000, seed=42
    )
    parity_diff = float(np.mean(np.abs(p_ind - p_st0)))
    assert parity_diff < 0.015, f"Student-t alpha=0 parity drift {parity_diff}"

    nu_best, alpha_map, rep = tune_student_t_on_val(
        val_pmf=val_pmf, val_pcan=val_pcan, val_L=val_L, val_is_reg=val_reg, val_tr_pairs=val_pairs_sm, device=device, pair_dates=val_dates[u_r], n_draws=1000
    )
    summary = {
        "device": str(device),
        "alpha0_mean_abs_diff": round(parity_diff, 6),
        "selected_nu": nu_best,
        "selected_alpha_by_regime_pair": alpha_map,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print(f"[student_t][smoke PASSED] {json.dumps(summary, indent=2)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feat-dir", "--features-dir", dest="feat_dir", type=Path, default=None)
    parser.add_argument("--snap-dir", "--snapshots-dir", dest="snap_dir", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--gnn-cache-dir", type=Path, default=None)
    parser.add_argument("--source-model", default="iter9_ens", help="Model dir under models_dir providing delay/cancel/factor_L")
    parser.add_argument("--out-path", type=Path, default=None, help="Output student_t_copula_params.json path")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--blocked-cv", action="store_true")
    parser.add_argument("--mc-draws", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    configure_v2_paths(
        feat_dir=args.feat_dir,
        cache_dir=args.gnn_cache_dir,
        models_dir=args.models_dir,
        snap_dir=args.snap_dir,
    )
    if args.smoke_test:
        run_smoke_test(args)
        return

    t0 = time.time()
    device = resolve_device(args.device)
    src_preds = Path(args.models_dir) / args.source_model / "preds"
    out_path = args.out_path or (Path(args.models_dir) / args.source_model / "student_t_copula_params.json")

    def _load_p(pref: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dl = np.load(src_preds / f"{pref}_delay_logits.npy").astype(np.float64)
        pmf = np.exp(dl - np.max(dl, axis=1, keepdims=True))
        pmf /= pmf.sum(axis=1, keepdims=True)
        pcan = 1.0 / (1.0 + np.exp(-np.clip(np.load(src_preds / f"{pref}_cancel_logits.npy").astype(np.float64), -15, 15)))
        L = np.load(src_preds / f"{pref}_factor_L.npy").astype(np.float32)
        return pmf, pcan, L

    val_pmf, val_pcan, val_L = _load_p("val")
    val_reg = pq.read_table(FEATURE_V2_FILES["val"], columns=["is_regional"])["is_regional"].to_numpy(zero_copy_only=False).astype(np.int8)
    val_dates = pq.read_table(SNAPSHOT_V2_FILES["val"], columns=["service_date"])["service_date"].to_pandas().astype(str).to_numpy()
    val_tr_pairs = build_val_transfer_pairs_from_snapshots(SNAPSHOT_V2_FILES["val"], max_pairs_per_bucket=50_000)

    best_nu, alpha_map, val_report = tune_student_t_on_val(
        val_pmf=val_pmf, val_pcan=val_pcan, val_L=val_L, val_is_reg=val_reg, val_tr_pairs=val_tr_pairs,
        device=device, pair_dates=val_dates[val_tr_pairs["u_row"]], n_draws=args.mc_draws, seed=args.seed,
    )

    # Evaluate on held-out transfers_test & sample_routes_test
    eval_ds = load_aligned_eval_datasets(
        snap_dir=SNAPSHOT_V2_FILES["test"].parent,
        feat_dir=FEATURE_V2_FILES["test"].parent,
    )
    tr_df = eval_ds.transfers_test
    pmf_a, pc_a, L_a = _load_p("transfers_test_A")
    pmf_b, pc_b, L_b = _load_p("transfers_test_B")
    reg_a = pq.read_table(FEATURE_V2_FILES["transfers_test"], columns=["is_regional_A"])["is_regional_A"].to_numpy(zero_copy_only=False)
    reg_b = pq.read_table(FEATURE_V2_FILES["transfers_test"], columns=["is_regional_B"])["is_regional_B"].to_numpy(zero_copy_only=False)
    rp_te = regime_pair_indices(reg_a, reg_b)
    La_s, Lb_s = scale_factor_L_by_regime_pair(L_a, L_b, rp_te, alpha_map)
    p_tr_st = compute_student_t_copula_transfer_probs_mc(
        pmf_a, pc_a, La_s, pmf_b, pc_b, Lb_s,
        tr_df["sched_buffer_min"].to_numpy(dtype=np.float32),
        tr_df["min_transfer_min"].to_numpy(dtype=np.float32),
        nu=best_nu, device=device, n_draws=args.mc_draws, seed=args.seed,
    )
    y_tr = tr_df["caught"].to_numpy(dtype=np.float64)
    tr_metrics = {
        "overall": _transfer_slice_metrics(y_tr, p_tr_st, np.ones(len(y_tr), dtype=bool)),
        "by_regime_pair": {
            nm: _transfer_slice_metrics(y_tr, p_tr_st, rp_te == i) for i, nm in enumerate(REGIME_PAIR_NAMES) if np.any(rp_te == i)
        },
    }

    # sample_routes_test multi-leg pair evaluation (matching eval_harness.py columns)
    sr_df = eval_ds.sample_routes_test
    pmf_sA, pc_sA, L_sA = _load_p("sample_routes_test")
    pmf_sD, pc_sD, L_sD = _load_p("sample_routes_test_dep")
    reg_sA = pq.read_table(FEATURE_V2_FILES["sample_routes_test"], columns=["is_regional_arr"])["is_regional_arr"].to_numpy(zero_copy_only=False)
    reg_sD = pq.read_table(FEATURE_V2_FILES["sample_routes_test"], columns=["is_regional_dep"])["is_regional_dep"].to_numpy(zero_copy_only=False)

    has_tr = sr_df["transfer_sched_buf_min"].notna().to_numpy()
    idx_a = np.where(has_tr)[0]
    idx_b = idx_a + 1
    if len(idx_a) > 0:
        assert np.all(sr_df["itinerary_id"].to_numpy()[idx_a] == sr_df["itinerary_id"].to_numpy()[idx_b])
        buf_sr = sr_df["transfer_sched_buf_min"].to_numpy(dtype=np.float32)[idx_a]
        mtr_sr = np.full(len(idx_a), 6.0, dtype=np.float32)
        y_sr = sr_df["transfer_caught"].to_numpy(dtype=np.float64)[idx_a]
        valid_sr = np.isfinite(y_sr)
        if np.any(valid_sr):
            ur, vr = idx_a[valid_sr], idx_b[valid_sr]
            rp_sr = regime_pair_indices(reg_sA[ur], reg_sD[vr])
            LsA, LsD = scale_factor_L_by_regime_pair(L_sA[ur], L_sD[vr], rp_sr, alpha_map)
            p_sr_st = compute_student_t_copula_transfer_probs_mc(
                pmf_sA[ur], pc_sA[ur], LsA, pmf_sD[vr], pc_sD[vr], LsD,
                buf_sr[valid_sr], mtr_sr[valid_sr],
                nu=best_nu, device=device, n_draws=args.mc_draws, seed=args.seed,
            )
            sr_pair_metrics = _transfer_slice_metrics(y_sr[valid_sr], p_sr_st, np.ones(int(valid_sr.sum()), dtype=bool))
        else:
            sr_pair_metrics = {}
    else:
        sr_pair_metrics = {}

    payload = {
        "model_name": "student_t_copula",
        "source_model": args.source_model,
        "nu": best_nu,
        "alpha_by_regime_pair": alpha_map,
        "val_tuning": val_report,
        "transfers_test": tr_metrics,
        "sample_routes_test_pairs": sr_pair_metrics,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[student_t] Saved {out_path} | transfers_test={tr_metrics['overall']}", flush=True)


if __name__ == "__main__":
    main()
