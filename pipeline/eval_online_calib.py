"""Strict chronological offline replay for causal online EWMA + Conformal PIT recalibration.

Replays `snapshots_test.parquet` + `transfers_test.parquet` (`Nov 24-25` warmup ->
`Nov 26-30` evaluation) through `RollingAnomalyRingBuffer`'s `pred_calib_hourly`
ledger (`h_lead >= 20m`, settled `arr_act <= t_now - 120s`, Bayesian shrinkage `N_0 = 200`,
regime-shift detector + `apply_pit_warp_to_pmf`).
"""

from __future__ import annotations

import argparse
import heapq
import json
import logging
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.models.common import BIN_CENTERS, compute_pmf_crps  # noqa: E402
from pipeline.rt_inference_daemon import (  # noqa: E402
    CALIB_MIN_H_LEAD_MIN,
    CALIB_SETTLE_LAG_SECS,
    CALIB_SHRINKAGE_N0,
    RTRP_BIN_CENTERS_NP,
    RTRP_NUM_BINS,
    RollingAnomalyRingBuffer,
    _apply_exp1_v2v3_blend_arrays,
    apply_online_calib_to_pmf,
    compute_pmf20_pit_and_cov90,
)

log = logging.getLogger("eval_online_calib")

PROC_DIR = ROOT / "data" / "processed"
SNAPSHOTS_TEST_PARQUET = PROC_DIR / "snapshots" / "snapshots_test.parquet"
TRANSFERS_TEST_PARQUET = PROC_DIR / "snapshots" / "transfers_test.parquet"
V2_PREDS_DIR = PROC_DIR / "models" / "iter9_ens" / "preds"
V3_PREDS_DIR = PROC_DIR / "models_v3" / "iter9_ens" / "preds"
EXP1_BLEND_JSON = PROC_DIR / "models_v3" / "iter9_ens" / "exp1_v2v3_blend.json"

WARMUP_DATES = ("2026-11-24", "2026-11-25")
EVAL_DATES = ("2026-11-26", "2026-11-27", "2026-11-28", "2026-11-29", "2026-11-30")


def _logits_to_probs(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(np.sum(e, axis=1, keepdims=True), 1e-12)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_indep_pmf_transfer_probs_fast(
    pmf_a: np.ndarray,
    p_can_a: np.ndarray,
    pmf_b: np.ndarray,
    p_can_b: np.ndarray,
    sched_buf_min: np.ndarray,
    min_transfer_min: np.ndarray,
    chunk_size: int = 50_000,
) -> np.ndarray:
    """Exact pure-NumPy independent PMF transfer catch probability (zero torch import)."""
    n = len(sched_buf_min)
    c = np.asarray(BIN_CENTERS, dtype=np.float64)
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


def _load_exp1_test_arrays(n_snap: int, is_reg_snap: np.ndarray, h_snap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    blend_cfg = json.loads(EXP1_BLEND_JSON.read_text(encoding="utf-8"))
    p2 = _logits_to_probs(np.load(V2_PREDS_DIR / "test_delay_logits.npy"))
    p3 = _logits_to_probs(np.load(V3_PREDS_DIR / "test_delay_logits.npy"))
    c2 = _sigmoid(np.load(V2_PREDS_DIR / "test_cancel_logits.npy"))
    c3 = _sigmoid(np.load(V3_PREDS_DIR / "test_cancel_logits.npy"))
    L2 = np.load(V2_PREDS_DIR / "test_factor_L.npy").astype(np.float64)
    L3 = np.load(V3_PREDS_DIR / "test_factor_L.npy").astype(np.float64)
    assert len(p2) == n_snap and len(p3) == n_snap
    pmf_b, pcan_b, _ = _apply_exp1_v2v3_blend_arrays(
        pmf_v2=p2,
        p_can_v2=c2,
        L_v2=L2,
        pmf_v3=p3,
        p_can_v3=c3,
        L_v3=L3,
        is_reg=is_reg_snap,
        h_arr_min=h_snap,
        cfg=blend_cfg,
    )
    return pmf_b, pcan_b


def _load_exp1_transfer_arrays(
    n_tr: int,
    is_reg_a: np.ndarray,
    h_a: np.ndarray,
    is_reg_b: np.ndarray,
    h_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    blend_cfg = json.loads(EXP1_BLEND_JSON.read_text(encoding="utf-8"))
    out = []
    for side, is_r, h_arr in (("A", is_reg_a, h_a), ("B", is_reg_b, h_b)):
        p2 = _logits_to_probs(np.load(V2_PREDS_DIR / f"transfers_test_{side}_delay_logits.npy"))
        p3 = _logits_to_probs(np.load(V3_PREDS_DIR / f"transfers_test_{side}_delay_logits.npy"))
        c2 = _sigmoid(np.load(V2_PREDS_DIR / f"transfers_test_{side}_cancel_logits.npy"))
        c3 = _sigmoid(np.load(V3_PREDS_DIR / f"transfers_test_{side}_cancel_logits.npy"))
        L2 = np.load(V2_PREDS_DIR / f"transfers_test_{side}_factor_L.npy").astype(np.float64)
        L3 = np.load(V3_PREDS_DIR / f"transfers_test_{side}_factor_L.npy").astype(np.float64)
        assert len(p2) == n_tr and len(p3) == n_tr
        pmf_s, pcan_s, _ = _apply_exp1_v2v3_blend_arrays(
            pmf_v2=p2,
            p_can_v2=c2,
            L_v2=L2,
            pmf_v3=p3,
            p_can_v3=c3,
            L_v3=L3,
            is_reg=is_r,
            h_arr_min=h_arr,
            cfg=blend_cfg,
        )
        out.append((pmf_s, pcan_s))
    return out[0][0], out[0][1], out[1][0], out[1][1]


def _pmf_cov90(pmf: np.ndarray, y: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    cdf = np.cumsum(pmf, axis=1)
    cdf[:, -1] = 1.0
    q90 = RTRP_BIN_CENTERS_NP[np.argmax(cdf >= 0.90, axis=1)]
    return float(np.mean(y <= q90))


def _pmf_bias(pmf: np.ndarray, y: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    pred_mean = pmf @ RTRP_BIN_CENTERS_NP
    return float(np.mean(y - pred_mean))


def _ts_to_epoch_sec(ts_series: Any) -> np.ndarray:
    arr = ts_series.to_numpy()
    if np.issubdtype(arr.dtype, np.datetime64):
        return (arr.astype("datetime64[s]").astype(np.int64))
    return arr.astype(np.int64)


def run_chronological_replay(
    *,
    pmf_raw: np.ndarray,
    t_now_sec: np.ndarray,
    t_sched_arr_sec: np.ndarray,
    h_arr_min: np.ndarray,
    y_delay_min: np.ndarray,
    y_canceled: np.ndarray,
    is_regional: np.ndarray,
    service_date: np.ndarray,
    tr_data: dict[str, Any] | None = None,
    n0: float = CALIB_SHRINKAGE_N0,
    ring_db_path: Path | None = None,
) -> dict[str, Any]:
    """Run strict chronological hourly replay and return before/after evaluation metrics."""
    t0 = time.perf_counter()
    n = len(y_delay_min)
    assert pmf_raw.shape == (n, RTRP_NUM_BINS)

    order = np.argsort(t_now_sec, kind="mergesort")
    hr_epochs = t_now_sec[order] // 3600
    uniq_hrs, split_idx = np.unique(hr_epochs, return_index=True)
    hr_slices = list(zip(uniq_hrs.tolist(), np.split(order, split_idx[1:])))

    tr_hr_map: dict[int, np.ndarray] = {}
    if tr_data is not None:
        tr_tnow = tr_data["t_now_sec"]
        tr_ord = np.argsort(tr_tnow, kind="mergesort")
        tr_hrs = tr_tnow[tr_ord] // 3600
        u_tr_hrs, tr_sp = np.unique(tr_hrs, return_index=True)
        for h_ep, idx_arr in zip(u_tr_hrs.tolist(), np.split(tr_ord, tr_sp[1:])):
            tr_hr_map[int(h_ep)] = idx_arr

    pmf_cal = pmf_raw.copy()
    tr_pmf_a_cal = tr_data["pmf_a"].copy() if tr_data is not None else None
    tr_pmf_b_cal = tr_data["pmf_b"].copy() if tr_data is not None else None

    rb = RollingAnomalyRingBuffer(ring_db_path)
    # Min-heap of settled arrival timestamps: (arr_act_ts, row_idx)
    pending_heap: list[tuple[int, int]] = []
    shift_events: list[dict[str, Any]] = []
    pred_means_raw = pmf_raw @ RTRP_BIN_CENTERS_NP
    arr_act_all = t_sched_arr_sec + np.rint(y_delay_min * 60.0).astype(np.int64)
    p_lo_all, p_hi_all, c90_all = compute_pmf20_pit_and_cov90(pmf_raw, y_delay_min)

    try:
        for h_ep, idx_hr in hr_slices:
            hr_start_ts = int(h_ep) * 3600
            settle_cutoff = hr_start_ts - CALIB_SETTLE_LAG_SECS

            # 1. Settle strictly past arrivals (arr_act_ts <= t_now_hr_start - 120s)
            batch_idx_list: list[int] = []
            batch_arr_list: list[int] = []
            while pending_heap and pending_heap[0][0] <= settle_cutoff:
                arr_ts, r_idx = heapq.heappop(pending_heap)
                batch_arr_list.append(arr_ts)
                batch_idx_list.append(r_idx)

            if batch_idx_list:
                to_ingest = [
                    (
                        f"rep_{r_idx}",
                        int(arr_ts // 3600),
                        int(arr_ts),
                        int(hr_start_ts),
                        "RV" if is_regional[r_idx] >= 0.5 else "FV",
                        float(h_arr_min[r_idx]),
                        float(y_delay_min[r_idx]),
                        float(pred_means_raw[r_idx]),
                        float(p_lo_all[r_idx]),
                        float(p_hi_all[r_idx]),
                        float(c90_all[r_idx]),
                    )
                    for arr_ts, r_idx in zip(batch_arr_list, batch_idx_list)
                ]
                rb.ingest_calib_outcomes(to_ingest, cur_hour_epoch=int(h_ep))

            # 2. Query strictly causal online calibration parameters (hours <= h_ep - 1)
            cparams = rb.compute_online_calib_params(int(h_ep), n0=n0)
            for r_nm in ("FV", "RV"):
                if cparams[r_nm]["regime_shift"]:
                    shift_events.append(
                        {
                            "hour_epoch": int(h_ep),
                            "regime": r_nm,
                            "z_shift": cparams[r_nm]["z_shift"],
                            "ewma_shift_min": cparams[r_nm]["ewma_shift_min"],
                            "n_eff": cparams[r_nm]["n_eff"],
                        }
                    )

            # 3. Apply causal online calibration to current hour's snapshot predictions (h >= 20m)
            pmf_cal[idx_hr] = apply_online_calib_to_pmf(
                pmf_raw[idx_hr],
                h_arr_min[idx_hr],
                is_regional[idx_hr],
                cparams,
            )

            # 4. Apply same causal params to transfer pairs in this hour
            if tr_data is not None and int(h_ep) in tr_hr_map and tr_pmf_a_cal is not None and tr_pmf_b_cal is not None:
                t_idx = tr_hr_map[int(h_ep)]
                tr_pmf_a_cal[t_idx] = apply_online_calib_to_pmf(
                    tr_data["pmf_a"][t_idx],
                    tr_data["h_a"][t_idx],
                    tr_data["is_reg_a"][t_idx],
                    cparams,
                )
                tr_pmf_b_cal[t_idx] = apply_online_calib_to_pmf(
                    tr_data["pmf_b"][t_idx],
                    tr_data["h_b"][t_idx],
                    tr_data["is_reg_b"][t_idx],
                    cparams,
                )

            # 5. Enqueue non-canceled h_lead >= 20m events for future settlement
            nc_elig = (y_canceled[idx_hr] == 0) & (h_arr_min[idx_hr] >= CALIB_MIN_H_LEAD_MIN)
            elig_idx = idx_hr[nc_elig]
            for r_idx in elig_idx.tolist():
                heapq.heappush(pending_heap, (int(arr_act_all[r_idx]), r_idx))
    finally:
        rb.close()

    # Compute metrics strictly on eval days (Nov 26..30) and shift day (Nov 27)
    eval_mask = np.isin(service_date, EVAL_DATES) & (y_canceled == 0)
    nov27_mask = (service_date == "2026-11-27") & (y_canceled == 0)
    fv_mask = is_regional < 0.5
    h20_mask = h_arr_min >= CALIB_MIN_H_LEAD_MIN

    def _slice_stats(mask: np.ndarray) -> dict[str, Any]:
        if not np.any(mask):
            return {}
        y_s = y_delay_min[mask]
        crps_b = compute_pmf_crps(pmf_raw[mask], y_s, centers=BIN_CENTERS)
        crps_a = compute_pmf_crps(pmf_cal[mask], y_s, centers=BIN_CENTERS)
        cov_b = _pmf_cov90(pmf_raw[mask], y_s)
        cov_a = _pmf_cov90(pmf_cal[mask], y_s)
        bias_b = _pmf_bias(pmf_raw[mask], y_s)
        bias_a = _pmf_bias(pmf_cal[mask], y_s)
        return {
            "n": int(np.sum(mask)),
            "crps_before": round(crps_b, 5),
            "crps_after": round(crps_a, 5),
            "crps_delta": round(crps_a - crps_b, 5),
            "cov90_before": round(cov_b, 4),
            "cov90_after": round(cov_a, 4),
            "bias_before": round(bias_b, 4),
            "bias_after": round(bias_a, 4),
        }

    daily: dict[str, Any] = {}
    for sd in sorted(set(service_date.tolist())):
        dm = (service_date == sd) & (y_canceled == 0)
        daily[sd] = {
            "all": _slice_stats(dm),
            "fv_h20": _slice_stats(dm & fv_mask & h20_mask),
            "rv_h20": _slice_stats(dm & (~fv_mask) & h20_mask),
        }

    tr_metrics: dict[str, Any] = {}
    if tr_data is not None and tr_pmf_a_cal is not None and tr_pmf_b_cal is not None:
        tr_eval = np.isin(tr_data["service_date"], EVAL_DATES)
        tr_han = tr_eval & (tr_data["hub_station_key"] == "hannover hbf")
        if np.any(tr_eval):
            p_tr_b = compute_indep_pmf_transfer_probs_fast(
                tr_data["pmf_a"][tr_eval],
                tr_data["pcan_a"][tr_eval],
                tr_data["pmf_b"][tr_eval],
                tr_data["pcan_b"][tr_eval],
                tr_data["sched_buffer_min"][tr_eval],
                tr_data["min_transfer_min"][tr_eval],
            )
            p_tr_a = compute_indep_pmf_transfer_probs_fast(
                tr_pmf_a_cal[tr_eval],
                tr_data["pcan_a"][tr_eval],
                tr_pmf_b_cal[tr_eval],
                tr_data["pcan_b"][tr_eval],
                tr_data["sched_buffer_min"][tr_eval],
                tr_data["min_transfer_min"][tr_eval],
            )
            y_tr = tr_data["caught"][tr_eval]
            tr_metrics["eval_overall"] = {
                "n": int(np.sum(tr_eval)),
                "brier_before": round(float(np.mean((p_tr_b - y_tr) ** 2)), 5),
                "brier_after": round(float(np.mean((p_tr_a - y_tr) ** 2)), 5),
            }
            if np.any(tr_han):
                han_local = tr_data["hub_station_key"][tr_eval] == "hannover hbf"
                y_h = y_tr[han_local]
                pb_h = p_tr_b[han_local]
                pa_h = p_tr_a[han_local]
                act_h = float(np.mean(y_h))
                tr_metrics["hannover_eval"] = {
                    "n_pairs": int(len(y_h)),
                    "actual_catch_rate": round(act_h, 4),
                    "pred_before": round(float(np.mean(pb_h)), 4),
                    "pred_after": round(float(np.mean(pa_h)), 4),
                    "overconf_pp_before": round((float(np.mean(pb_h)) - act_h) * 100.0, 2),
                    "overconf_pp_after": round((float(np.mean(pa_h)) - act_h) * 100.0, 2),
                    "brier_before": round(float(np.mean((pb_h - y_h) ** 2)), 5),
                    "brier_after": round(float(np.mean((pa_h - y_h) ** 2)), 5),
                }

    return {
        "n0": n0,
        "warmup_dates": list(WARMUP_DATES),
        "eval_dates": list(EVAL_DATES),
        "eval_overall": _slice_stats(eval_mask),
        "eval_h20": _slice_stats(eval_mask & h20_mask),
        "nov27_all": _slice_stats(nov27_mask),
        "nov27_fv": _slice_stats(nov27_mask & fv_mask),
        "nov27_fv_h20": _slice_stats(nov27_mask & fv_mask & h20_mask),
        "daily": daily,
        "transfers": tr_metrics,
        "regime_shift_triggers": len(shift_events),
        "sample_shift_events": shift_events[:10],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def run_synthetic_smoke() -> dict[str, Any]:
    """Fast self-contained synthetic replay verifying regime spike correction & zero divergence."""
    rng = np.random.default_rng(123)
    n_days = 7
    per_day = 1200
    n = n_days * per_day
    base_ts = 1_795_564_800  # 2026-11-24T00:00:00Z
    dates_list = list(WARMUP_DATES) + list(EVAL_DATES)
    sd_arr = np.repeat(dates_list, per_day)
    t_now = base_ts + np.arange(n, dtype=np.int64) * (86400 // per_day)
    h_arr = rng.uniform(25.0, 120.0, size=n).astype(np.float64)
    t_sched = t_now + (h_arr * 60.0).astype(np.int64)
    is_reg = (rng.random(n) >= 0.35).astype(np.float32)
    y_can = np.zeros(n, dtype=np.int8)

    # Raw baseline predicts ~2.6m mean delay with realistic tail support, while Nov 27 FV spikes by +8m
    pmf = np.zeros((n, RTRP_NUM_BINS), dtype=np.float64)
    pmf[:, 0] = 0.45
    pmf[:, 2] = 0.25
    pmf[:, 4] = 0.15
    pmf[:, 6] = 0.08
    pmf[:, 9] = 0.05
    pmf[:, 12] = 0.02
    y_d = np.where(rng.random(n) < 0.45, 0.0, rng.exponential(4.0, size=n))
    spike = (sd_arr == "2026-11-27") & (is_reg < 0.5)
    y_d[spike] += 8.0

    with tempfile.TemporaryDirectory() as td:
        res = run_chronological_replay(
            pmf_raw=pmf,
            t_now_sec=t_now,
            t_sched_arr_sec=t_sched,
            h_arr_min=h_arr,
            y_delay_min=y_d,
            y_canceled=y_can,
            is_regional=is_reg,
            service_date=sd_arr,
            ring_db_path=Path(td) / "smoke_ring.sqlite",
        )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n0", type=float, default=CALIB_SHRINKAGE_N0)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if args.synthetic_smoke:
        res = run_synthetic_smoke()
        print(json.dumps(res, indent=2), flush=True)
        return

    log.info("Loading snapshots_test.parquet + transfers_test.parquet + Exp1 v2+v3 predictions...")
    st = pq.read_table(
        SNAPSHOTS_TEST_PARQUET,
        columns=[
            "service_date",
            "t_now_utc",
            "t_sched_arr_utc",
            "h_arr_min",
            "y_delay_min",
            "y_canceled",
            "train_cat",
        ],
    ).to_pandas()
    n_snap = len(st)
    is_reg = st["train_cat"].isin(["RE", "RB", "S"]).to_numpy(dtype=np.float32)
    h_snap = st["h_arr_min"].to_numpy(dtype=np.float64)
    pmf_raw, _pcan_raw = _load_exp1_test_arrays(n_snap, is_reg, h_snap)

    tr = pq.read_table(
        TRANSFERS_TEST_PARQUET,
        columns=[
            "service_date",
            "hub_station_key",
            "t_now_utc",
            "t_sched_arr_A_utc",
            "t_sched_dep_B_utc",
            "train_cat_A",
            "train_cat_B",
            "sched_buffer_min",
            "min_transfer_min",
            "caught",
        ],
    ).to_pandas()
    n_tr = len(tr)
    tr_tnow = _ts_to_epoch_sec(tr["t_now_utc"])
    h_a = np.clip((_ts_to_epoch_sec(tr["t_sched_arr_A_utc"]) - tr_tnow) / 60.0, 5.0, 210.0)
    h_b = np.clip((_ts_to_epoch_sec(tr["t_sched_dep_B_utc"]) - tr_tnow) / 60.0, 5.0, 210.0)
    is_reg_a = tr["train_cat_A"].isin(["RE", "RB", "S"]).to_numpy(dtype=np.float32)
    is_reg_b = tr["train_cat_B"].isin(["RE", "RB", "S"]).to_numpy(dtype=np.float32)
    pmf_a, pcan_a, pmf_b, pcan_b = _load_exp1_transfer_arrays(n_tr, is_reg_a, h_a, is_reg_b, h_b)

    tr_data = {
        "service_date": tr["service_date"].astype(str).to_numpy(),
        "hub_station_key": tr["hub_station_key"].astype(str).to_numpy(),
        "t_now_sec": tr_tnow,
        "h_a": h_a,
        "h_b": h_b,
        "is_reg_a": is_reg_a,
        "is_reg_b": is_reg_b,
        "pmf_a": pmf_a,
        "pcan_a": pcan_a,
        "pmf_b": pmf_b,
        "pcan_b": pcan_b,
        "sched_buffer_min": tr["sched_buffer_min"].to_numpy(dtype=np.float64),
        "min_transfer_min": tr["min_transfer_min"].to_numpy(dtype=np.float64),
        "caught": tr["caught"].to_numpy(dtype=np.float64),
    }

    with tempfile.TemporaryDirectory() as td:
        res = run_chronological_replay(
            pmf_raw=pmf_raw,
            t_now_sec=_ts_to_epoch_sec(st["t_now_utc"]),
            t_sched_arr_sec=_ts_to_epoch_sec(st["t_sched_arr_utc"]),
            h_arr_min=h_snap,
            y_delay_min=st["y_delay_min"].to_numpy(dtype=np.float64),
            y_canceled=st["y_canceled"].to_numpy(dtype=np.int8),
            is_regional=is_reg,
            service_date=st["service_date"].astype(str).to_numpy(),
            tr_data=tr_data,
            n0=float(args.n0),
            ring_db_path=Path(td) / "replay_ring.sqlite",
        )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
