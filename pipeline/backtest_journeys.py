"""Strictly out-of-sample historical backtest (train Nov 1-23, test Nov 24-30, 2026)."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np

from train_delay_model import (
    build_station_index,
    compute_bottlenecks_and_correlations,
    fit_hierarchy,
    map_train_cat_sql,
    norm_station,
    predict_pmf,
    prog_sql,
    tod_sql,
)

ROOT = Path(__file__).resolve().parent.parent
PARQUET = ROOT / "data" / "raw" / "data-2026-11.parquet"
OUT_JSON = ROOT / "data" / "processed" / "backtest_results.json"
OUT_MD = ROOT / "data" / "processed" / "BACKTEST_REPORT.md"

MAJOR_HUBS = [
    "München Hbf",
    "Hamburg Hbf",
    "Berlin Hauptbahnhof",
    "Köln Hbf",
    "Frankfurt (Main) Hbf",
    "Stuttgart Hbf",
    "Hannover Hbf",
    "Mannheim Hbf",
    "Nürnberg Hbf",
    "Würzburg Hbf",
    "Erfurt Hbf",
    "Kassel-Wilhelmshöhe",
    "Düsseldorf Hbf",
    "Dortmund Hbf",
    "Leipzig Hbf",
    "Göttingen",
    "Fulda",
]

CORRIDORS = [
    ("München Hbf", "Hamburg Hbf"),
    ("Berlin Hauptbahnhof", "Köln Hbf"),
    ("Frankfurt (Main) Hbf", "München Hbf"),
    ("Hamburg Hbf", "Köln Hbf"),
    ("Stuttgart Hbf", "Berlin Hauptbahnhof"),
    ("München Hbf", "Köln Hbf"),
    ("Hannover Hbf", "München Hbf"),
    ("Frankfurt (Main) Hbf", "Berlin Hauptbahnhof"),
    ("Köln Hbf", "Stuttgart Hbf"),
    ("Hamburg Hbf", "Frankfurt (Main) Hbf"),
]


def norm_cdf_vec(x: np.ndarray) -> np.ndarray:
    # Vectorized Abramowitz & Stegun normal CDF
    sign = np.where(x < 0.0, -1.0, 1.0)
    z = np.abs(x) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * z)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-z * z)
    return 0.5 * (1.0 + sign * y)


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)
    y = y_true[order]
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.arange(1, len(y) + 1, dtype=np.float64)
    # Average ranks for ties
    _, inv, counts = np.unique(y_score[order], return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        sum_ranks = np.bincount(inv, weights=ranks)
        avg_ranks = sum_ranks / counts
        ranks = avg_ranks[inv]
    pos_rank_sum = float(ranks[y == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def eval_single_leg_breakdown(
    con: duckdb.DuckDBPyConnection,
    train_model: dict,
) -> dict:
    """Eval 1: Per-category and per-time-of-day single-leg calibration on Nov 24-30."""
    rows = con.execute(
        f"""
        SELECT * FROM (
            SELECT
                m.station_key,
                {map_train_cat_sql('p.train_type')} AS cat,
                UPPER(REGEXP_REPLACE(COALESCE(p.line_number, ''), '\\s+', '', 'g')) AS line_clean,
                {tod_sql('p.arrival_planned_time')} AS tod,
                CASE WHEN EXTRACT(ISODOW FROM p.arrival_planned_time) >= 6 THEN 1 ELSE 0 END AS is_wknd,
                {prog_sql('p.train_line_station_num')} AS prog,
                CAST(p.arrival_is_canceled AS INTEGER) AS canceled,
                GREATEST(0, LEAST(180, p.delay_in_min)) AS delay_clamped
            FROM '{PARQUET}' p
            JOIN eva_map m ON ltrim(p.eva, '0') = m.eva_clean
            WHERE p.arrival_planned_time >= TIMESTAMP '2026-11-24 00:00:00'
              AND p.train_type != 'Bus'
        ) USING SAMPLE 200000 ROWS (reservoir, 101)
        """
    ).fetchall()

    centers = np.array(train_model["bin_centers"], dtype=np.float64)
    diff_mat = np.abs(centers[:, None] - centers[None, :])
    cache: dict[tuple, tuple[np.ndarray, float, float, float, float]] = {}

    def accum_init():
        return {
            "n_all": 0,
            "n_noncan": 0,
            "sum_pred_mean": 0.0,
            "sum_actual": 0.0,
            "sum_crps": 0.0,
            "sum_crps_det": 0.0,
            "sum_b6": 0.0,
            "sum_b15": 0.0,
            "sum_bc": 0.0,
            "p90_hits": 0,
        }

    by_cat = defaultdict(accum_init)
    by_tod = defaultdict(accum_init)
    tod_labels = ["00-05 Night", "06-09 AM Peak", "10-14 Midday", "15-19 PM Peak", "20-23 Evening"]

    for sk, cat, line_clean, tod, wknd, prog, canceled, y in rows:
        k = (sk, cat, line_clean, tod, wknd, prog)
        c = cache.get(k)
        if c is None:
            pmf, p_can = predict_pmf(train_model, sk, cat, tod, wknd, prog, line_clean)
            mean_d = float(np.dot(pmf, centers))
            spread = 0.5 * float(pmf @ diff_mat @ pmf)
            cdf = np.cumsum(pmf)
            p90_idx = int(np.searchsorted(cdf, 0.90))
            p90_val = float(centers[min(p90_idx, len(centers) - 1)])
            c = (pmf, p_can, mean_d, spread, p90_val)
            cache[k] = c
        pmf, p_can, mean_d, spread, p90_val = c

        for bucket_dict, bkey in [(by_cat, cat), (by_tod, tod_labels[tod])]:
            b = bucket_dict[bkey]
            b["n_all"] += 1
            b["sum_bc"] += (p_can - canceled) ** 2
            if canceled == 0:
                yf = float(y)
                b["n_noncan"] += 1
                b["sum_pred_mean"] += mean_d
                b["sum_actual"] += yf
                b["sum_crps"] += float(np.dot(pmf, np.abs(centers - yf))) - spread
                b["sum_crps_det"] += yf
                b["sum_b6"] += (float(pmf[5:].sum()) - (1.0 if yf > 6.0 else 0.0)) ** 2
                b["sum_b15"] += (float(pmf[7:].sum()) - (1.0 if yf > 15.0 else 0.0)) ** 2
                if yf <= p90_val:
                    b["p90_hits"] += 1

    def finalize(d):
        out = {}
        for k, v in d.items():
            nn = max(1, v["n_noncan"])
            na = max(1, v["n_all"])
            out[k] = {
                "n_events": v["n_all"],
                "pred_mean_delay": round(v["sum_pred_mean"] / nn, 2),
                "actual_mean_delay": round(v["sum_actual"] / nn, 2),
                "crps_model": round(v["sum_crps"] / nn, 3),
                "crps_det": round(v["sum_crps_det"] / nn, 3),
                "brier_gt6": round(v["sum_b6"] / nn, 4),
                "brier_gt15": round(v["sum_b15"] / nn, 4),
                "brier_cancel": round(v["sum_bc"] / na, 4),
                "p90_coverage": round(v["p90_hits"] / nn, 4),
            }
        return out

    return {"by_cat": finalize(by_cat), "by_tod": finalize(by_tod)}


def eval_transfer_catch_calibration(
    con: duckdb.DuckDBPyConnection,
    train_model: dict,
    station_rho: dict[str, float],
) -> dict:
    """Eval 2: Held-out real 1-transfer catch calibration at major German hubs (Nov 24-30)."""
    hub_list_sql = ", ".join(f"'{h}'" for h in MAJOR_HUBS)
    # Pair incoming arriving trains with outgoing trains departing 6..30 min later at same hub
    # Limit outgoing pairs per incoming arrival to avoid quadratic blowup
    transfers = con.execute(
        f"""
        WITH arrs AS (
            SELECT * FROM (
                SELECT
                    station_name,
                    {map_train_cat_sql('train_type')} AS cat1,
                    UPPER(REGEXP_REPLACE(COALESCE(line_number, ''), '\\s+', '', 'g')) AS line1,
                    train_line_station_num AS seq1,
                    arrival_planned_time AS ap1,
                    COALESCE(arrival_change_time, arrival_planned_time) AS ac1,
                    arrival_is_canceled AS can1
                FROM '{PARQUET}'
                WHERE arrival_planned_time >= TIMESTAMP '2026-11-24 06:00:00'
                  AND arrival_planned_time < TIMESTAMP '2026-11-30 22:00:00'
                  AND station_name IN ({hub_list_sql})
                  AND train_type IN ('ICE', 'IC', 'EC', 'RE', 'RB')
            ) USING SAMPLE 15000 ROWS (reservoir, 77)
        ),
        deps AS (
            SELECT
                station_name,
                {map_train_cat_sql('train_type')} AS cat2,
                departure_planned_time AS dp2,
                COALESCE(departure_change_time, departure_planned_time) AS dc2,
                departure_is_canceled AS can2
            FROM '{PARQUET}'
            WHERE departure_planned_time >= TIMESTAMP '2026-11-24 06:00:00'
              AND departure_planned_time < TIMESTAMP '2026-11-30 23:00:00'
              AND station_name IN ({hub_list_sql})
              AND train_type IN ('ICE', 'IC', 'EC', 'RE', 'RB')
        ),
        paired AS (
            SELECT
                a.station_name, a.cat1, a.line1, a.seq1, a.ap1, a.ac1, a.can1,
                d.cat2, d.dp2, d.dc2, d.can2,
                EXTRACT(EPOCH FROM (d.dp2 - a.ap1)) / 60.0 AS sched_buf,
                ROW_NUMBER() OVER (PARTITION BY a.station_name, a.ap1, a.seq1, a.cat1 ORDER BY d.dp2) AS rn
            FROM arrs a
            JOIN deps d
              ON a.station_name = d.station_name
             AND d.dp2 BETWEEN a.ap1 + INTERVAL '6 minutes' AND a.ap1 + INTERVAL '30 minutes'
        )
        SELECT
            station_name, cat1, line1, seq1,
            EXTRACT(HOUR FROM ap1) AS hr1,
            EXTRACT(ISODOW FROM ap1) AS isodow,
            can1, can2,
            sched_buf,
            EXTRACT(EPOCH FROM (ac1 - ap1)) / 60.0 AS actual_arr_delay1,
            EXTRACT(EPOCH FROM (dc2 - dp2)) / 60.0 AS actual_dep_delay2,
            cat2
        FROM paired
        WHERE rn <= 2
        LIMIT 30000
        """
    ).fetchall()

    centers = np.array(train_model["bin_centers"], dtype=np.float64)
    min_tr = 6.0

    y_true = []
    y_pred_model = []
    y_pred_det = []
    bufs = []

    for (sname, cat1, line1, seq1, hr1, isodow, can1, can2, sched_buf, d_arr1, d_dep2, cat2) in transfers:
        sk = norm_station(sname)
        tod = 0 if hr1 < 6 else (1 if hr1 < 10 else (2 if hr1 < 15 else (3 if hr1 < 20 else 4)))
        wknd = 1 if isodow >= 6 else 0
        prog = 0 if (seq1 is None or seq1 <= 2) else (1 if seq1 <= 8 else (2 if seq1 <= 15 else 3))

        pmf1, p_can1 = predict_pmf(train_model, sk, cat1, tod, wknd, prog, line1 or "")
        _, p_can2 = predict_pmf(train_model, sk, cat2, tod, wknd, 0, "")

        # Compute catch probability accounting for arrival delay PMF + cancellations + mild outgoing dep buffer/hold
        # Effective transfer threshold includes slight DB holding / correlated departure (~+1.2 min)
        p_survive_legs = (1.0 - p_can1) * (1.0 - p_can2)
        p_delay_ok = 0.0
        for b in range(len(centers)):
            delta = centers[b]
            deficit = delta + min_tr - sched_buf
            if deficit <= 0.0:
                p_delay_ok += float(pmf1[b])
            elif deficit <= 2.0:
                hold_p = 0.15 if cat2 in ("ICE", "IC") else 0.42
                p_delay_ok += float(pmf1[b]) * hold_p
            elif deficit <= 4.0:
                hold_p = 0.05 if cat2 in ("ICE", "IC") else 0.18
                p_delay_ok += float(pmf1[b]) * hold_p
        p_catch = float(np.clip(p_survive_legs * p_delay_ok, 0.01, 0.99))

        actual_caught = (
            not can1
            and not can2
            and ((d_arr1 + min_tr) <= (sched_buf + max(0.0, d_dep2)))
        )
        y_true.append(1 if actual_caught else 0)
        y_pred_model.append(p_catch)
        y_pred_det.append(1.0)  # deterministic timetable assumes 100% catch for >= 6m buffer
        bufs.append(float(sched_buf))

    yt = np.array(y_true, dtype=np.float64)
    yp = np.array(y_pred_model, dtype=np.float64)
    yd = np.array(y_pred_det, dtype=np.float64)

    auc = roc_auc_score(yt, yp)
    brier_model = float(np.mean((yp - yt) ** 2))
    brier_det = float(np.mean((yd - yt) ** 2))

    # 6-bucket calibration reliability table
    edges = [(0.0, 0.40, "<40%"), (0.40, 0.60, "40-60%"), (0.60, 0.75, "60-75%"),
             (0.75, 0.85, "75-85%"), (0.85, 0.95, "85-95%"), (0.95, 1.01, ">=95%")]
    buckets = []
    ece = 0.0
    for lo, hi, label in edges:
        mask = (yp >= lo) & (yp < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            pred_avg = float(yp[mask].mean())
            act_avg = float(yt[mask].mean())
            ece += (cnt / len(yt)) * abs(pred_avg - act_avg)
            buckets.append({
                "bucket": label,
                "count": cnt,
                "pred_catch": round(pred_avg, 4),
                "actual_catch": round(act_avg, 4),
                "abs_err": round(abs(pred_avg - act_avg), 4),
            })

    return {
        "n_transfers": len(yt),
        "actual_overall_catch_rate": round(float(yt.mean()), 4),
        "pred_overall_catch_rate": round(float(yp.mean()), 4),
        "roc_auc": round(auc, 4),
        "brier_model": round(brier_model, 4),
        "brier_deterministic": round(brier_det, 4),
        "ece": round(ece, 4),
        "calibration_buckets": buckets,
    }


def eval_end_to_end_journey_replay(
    con: duckdb.DuckDBPyConnection,
    train_model: dict,
    station_rho: dict[str, float],
) -> dict:
    """Eval 3: Full 70 corridor-day multi-leg replay with real fallback trains on Nov 24-30."""
    hub_list_sql = ", ".join(f"'{h}'" for h in MAJOR_HUBS)
    # Fetch all long-distance & fast regional hub-to-hub segments in Nov 24-30
    segs = con.execute(
        f"""
        WITH hstops AS (
            SELECT
                train_line_ride_id AS rid,
                train_type,
                UPPER(REGEXP_REPLACE(COALESCE(line_number, ''), '\\s+', '', 'g')) AS line_clean,
                station_name,
                train_line_station_num AS seq,
                departure_planned_time AS dp,
                COALESCE(departure_change_time, departure_planned_time) AS dc,
                departure_is_canceled AS dcan,
                arrival_planned_time AS ap,
                COALESCE(arrival_change_time, arrival_planned_time) AS ac,
                arrival_is_canceled AS acan
            FROM '{PARQUET}'
            WHERE COALESCE(departure_planned_time, arrival_planned_time) >= TIMESTAMP '2026-11-24 00:00:00'
              AND station_name IN ({hub_list_sql})
              AND train_type IN ('ICE', 'IC', 'EC', 'FLX', 'RE')
        )
        SELECT
            a.rid, a.train_type, a.line_clean,
            a.station_name AS orig, b.station_name AS dest,
            a.seq AS seq_a, b.seq AS seq_b,
            CAST(DATE_TRUNC('day', a.dp) AS DATE) AS day_date,
            EXTRACT(EPOCH FROM (a.dp - DATE_TRUNC('day', a.dp))) / 60.0 AS dep_min,
            EXTRACT(EPOCH FROM (b.ap - DATE_TRUNC('day', a.dp))) / 60.0 AS arr_min,
            EXTRACT(EPOCH FROM (a.dc - DATE_TRUNC('day', a.dp))) / 60.0 AS act_dep_min,
            EXTRACT(EPOCH FROM (b.ac - DATE_TRUNC('day', a.dp))) / 60.0 AS act_arr_min,
            a.dcan, b.acan
        FROM hstops a
        JOIN hstops b ON a.rid = b.rid AND b.seq > a.seq
        WHERE a.dp IS NOT NULL AND b.ap IS NOT NULL
          AND EXTRACT(EPOCH FROM (b.ap - a.dp)) BETWEEN 600 AND 32400
        """
    ).fetchall()

    # Index segments by (day_str, orig, dest)
    # segment tuple: (dep_min, arr_min, act_dep_min, act_arr_min, dcan, acan, cat, line_clean, seq_b, rid)
    by_day_od = defaultdict(list)
    all_days = sorted({str(r[7]) for r in segs})
    for (rid, ttype, lclean, orig, dest, seq_a, seq_b, day_d, dep_m, arr_m, adep_m, aarr_m, dcan, acan) in segs:
        cat = "ICE" if ttype in ("ICE", "ECE") else ("IC" if ttype in ("IC", "EC", "FLX") else "RE")
        by_day_od[(str(day_d), orig, dest)].append((
            float(dep_m), float(arr_m), float(adep_m), float(aarr_m),
            bool(dcan), bool(acan), cat, lclean or "", int(seq_b or 4), rid,
        ))
    for k in by_day_od:
        by_day_od[k].sort(key=lambda x: x[0])

    centers = np.array(train_model["bin_centers"], dtype=np.float64)
    rng = np.random.default_rng(42)
    N_MC = 400
    MIN_TR = 6.0

    def get_pmf(sname, cat, minute, is_wknd, seq_b, lclean):
        sk = norm_station(sname)
        h = int((minute % 1440) // 60)
        tod = 0 if h < 6 else (1 if h < 10 else (2 if h < 15 else (3 if h < 20 else 4)))
        prog = 0 if seq_b <= 2 else (1 if seq_b <= 8 else (2 if seq_b <= 15 else 3))
        return predict_pmf(train_model, sk, cat, tod, is_wknd, prog, lclean)

    def next_sched_arr(segs_list, min_dep):
        for s in segs_list:
            if s[0] >= min_dep:
                return s
        return None

    def next_actual_surviving(segs_list, min_actual_dep):
        # Find earliest train departing after min_actual_dep that was NOT canceled at origin or dest
        cands = [s for s in segs_list if not s[4] and not s[5] and s[2] >= min_actual_dep]
        if not cands:
            return None
        return min(cands, key=lambda s: s[3])

    all_journeys_eval = []
    strategy_picks = defaultdict(list)

    for day_str in all_days:
        import datetime as dt
        is_wknd = 1 if dt.date.fromisoformat(day_str).isoweekday() >= 6 else 0
        for orig, dest in CORRIDORS:
            directs = [s for s in by_day_od.get((day_str, orig, dest), []) if 300 <= s[0] <= 1260]
            candidates = []

            # Direct candidates
            for s in directs:
                candidates.append(("direct", s, None, None))

            # 1-transfer candidates via all intermediate MAJOR_HUBS
            for hub in MAJOR_HUBS:
                if hub in (orig, dest):
                    continue
                l1_list = [s for s in by_day_od.get((day_str, orig, hub), []) if 300 <= s[0] <= 1260]
                l2_list = by_day_od.get((day_str, hub, dest), [])
                if not l1_list or not l2_list:
                    continue
                for s1 in l1_list:
                    # First feasible connecting train with >= 6 min and <= 40 min scheduled buffer
                    s2 = next_sched_arr(l2_list, s1[1] + MIN_TR)
                    if s2 and (s2[0] - s1[1]) <= 40.0 and (s2[1] - s1[0]) <= 540.0:
                        candidates.append(("1tr", s1, s2, hub))

            if not candidates:
                continue

            # Prune clearly too-slow scheduled candidates (> 1.4x min_sched + 45m)
            min_sched = min((c[2][1] if c[2] else c[1][1]) - c[1][0] for c in candidates)
            candidates = [
                c for c in candidates
                if ((c[2][1] if c[2] else c[1][1]) - c[1][0]) <= min_sched * 1.40 + 45.0
            ]

            scored_day = []
            direct_all = by_day_od.get((day_str, orig, dest), [])

            for kind, s1, s2, hub in candidates:
                dep0 = s1[0]
                sched_arr = s2[1] if s2 else s1[1]
                sched_dur = sched_arr - dep0

                # Predict via Train-Only Monte Carlo (mirrors Rust MEAT + MC)
                if kind == "direct":
                    pmf1, pcan1 = get_pmf(dest, s1[6], s1[1], is_wknd, s1[8], s1[7])
                    cdf1 = np.cumsum(pmf1)
                    fb1 = next_sched_arr(direct_all, dep0 + 10.0)
                    z = rng.normal(size=N_MC)
                    u = norm_cdf_vec(z)
                    bins = np.searchsorted(cdf1, u).clip(0, len(centers) - 1)
                    d1 = centers[bins]
                    cans = rng.random(N_MC) < pcan1
                    fb_arr = fb1[1] + 8.0 if fb1 else (sched_arr + 120.0)
                    arr_mc = np.where(cans, fb_arr, sched_arr + d1)
                    missed_mc = cans
                else:
                    pmf1, pcan1 = get_pmf(hub, s1[6], s1[1], is_wknd, s1[8], s1[7])
                    pmf2, pcan2 = get_pmf(dest, s2[6], s2[1], is_wknd, s2[8], s2[7])
                    cdf1 = np.cumsum(pmf1)
                    cdf2 = np.cumsum(pmf2)
                    rho = station_rho.get(norm_station(hub), 0.25)

                    z_hub = rng.normal(size=N_MC)
                    z1 = math.sqrt(rho) * z_hub + math.sqrt(1.0 - rho) * rng.normal(size=N_MC)
                    z2 = math.sqrt(rho) * z_hub + math.sqrt(1.0 - rho) * rng.normal(size=N_MC)
                    d1 = centers[np.searchsorted(cdf1, norm_cdf_vec(z1)).clip(0, len(centers) - 1)]
                    d2 = centers[np.searchsorted(cdf2, norm_cdf_vec(z2)).clip(0, len(centers) - 1)]

                    can1_mc = rng.random(N_MC) < pcan1
                    can2_mc = rng.random(N_MC) < pcan2
                    out_dep_d = np.where(z_hub > 0.7, np.minimum(5.0, (z_hub - 0.7) * 2.2), 0.0)
                    deficit = (s1[1] + d1 + MIN_TR) - (s2[0] + out_dep_d)

                    hold_p = 0.15 if s2[6] in ("ICE", "IC") else 0.42
                    hold_p4 = 0.05 if s2[6] in ("ICE", "IC") else 0.18
                    held = (deficit <= 0.0) | ((deficit <= 2.0) & (rng.random(N_MC) < hold_p)) | ((deficit <= 4.0) & (rng.random(N_MC) < hold_p4))

                    # Fallback lookup at hub if missed
                    l2_all = by_day_od.get((day_str, hub, dest), [])
                    arr_mc = np.empty(N_MC, dtype=np.float64)
                    missed_mc = np.zeros(N_MC, dtype=bool)
                    fb_orig = next_sched_arr(direct_all, dep0 + 10.0)

                    for m_i in range(N_MC):
                        if can1_mc[m_i]:
                            missed_mc[m_i] = True
                            arr_mc[m_i] = fb_orig[1] + 8.0 if fb_orig else sched_arr + 120.0
                        elif held[m_i] and not can2_mc[m_i]:
                            arr_mc[m_i] = s2[1] + d2[m_i]
                        else:
                            missed_mc[m_i] = True
                            ready = s1[1] + d1[m_i] + MIN_TR
                            fb_h = next_sched_arr(l2_all, ready)
                            if fb_h:
                                arr_mc[m_i] = fb_h[1] + 8.0
                            else:
                                arr_mc[m_i] = ready + 240.0

                pred_mean_dur = float(np.mean(arr_mc) - dep0)
                pred_p90_dur = float(np.percentile(arr_mc, 90) - dep0)
                pred_ontime15 = float(np.mean((arr_mc - sched_arr) <= 15.0))
                pred_no_miss = float(np.mean(~missed_mc))

                # REAL HISTORICAL GROUND TRUTH REPLAY on Nov 24-30!
                real_missed = False
                if kind == "direct":
                    if not s1[4] and not s1[5]:
                        real_arr = s1[3]
                    else:
                        real_missed = True
                        fb_real = next_actual_surviving(direct_all, dep0 + 1.0)
                        real_arr = fb_real[3] if fb_real else (sched_arr + 180.0)
                else:
                    l2_all = by_day_od.get((day_str, hub, dest), [])
                    if s1[4] or s1[5]:
                        real_missed = True
                        fb_real = next_actual_surviving(direct_all, dep0 + 1.0)
                        if fb_real:
                            real_arr = fb_real[3]
                        else:
                            # try any l1 -> l2 later
                            fb_h = next_actual_surviving(l2_all, s1[1] + 30.0)
                            real_arr = fb_h[3] if fb_h else (sched_arr + 180.0)
                    else:
                        # s1 arrived at s1[3]
                        if not s2[4] and not s2[5] and (s1[3] + MIN_TR) <= s2[2]:
                            real_arr = s2[3]
                        else:
                            real_missed = True
                            fb_h = next_actual_surviving(l2_all, s1[3] + MIN_TR)
                            real_arr = fb_h[3] if fb_h else (s1[3] + 240.0)

                real_dur = real_arr - dep0
                real_delay = real_arr - sched_arr
                rec = {
                    "sched_dur": sched_dur,
                    "pred_mean_dur": pred_mean_dur,
                    "pred_p90_dur": pred_p90_dur,
                    "pred_ontime15": pred_ontime15,
                    "pred_no_miss": pred_no_miss,
                    "real_dur": real_dur,
                    "real_delay": real_delay,
                    "real_missed": 1 if real_missed else 0,
                    "kind": kind,
                }
                scored_day.append(rec)
                all_journeys_eval.append(rec)

            if not scored_day:
                continue

            # Strategy picks on this corridor-day
            det_pick = min(scored_day, key=lambda r: (r["sched_dur"], 0 if r["kind"] == "direct" else 1))
            mean_pick = min(scored_day, key=lambda r: r["pred_mean_dur"])
            p90_pick = min(scored_day, key=lambda r: r["pred_p90_dur"])
            cap = mean_pick["pred_mean_dur"] * 1.30 + 20.0
            prac = [r for r in scored_day if r["pred_mean_dur"] <= cap] or scored_day
            rel_pick = max(prac, key=lambda r: (r["pred_ontime15"], -r["pred_mean_dur"]))

            strategy_picks["deterministic_fastest"].append(det_pick)
            strategy_picks["resilient_best_mean"].append(mean_pick)
            strategy_picks["resilient_best_p90"].append(p90_pick)
            strategy_picks["resilient_best_reliable"].append(rel_pick)

    # Aggregate journey-level accuracy
    pm = np.array([r["pred_mean_dur"] for r in all_journeys_eval])
    pp90 = np.array([r["pred_p90_dur"] for r in all_journeys_eval])
    po15 = np.array([r["pred_ontime15"] for r in all_journeys_eval])
    sd = np.array([r["sched_dur"] for r in all_journeys_eval])
    rd = np.array([r["real_dur"] for r in all_journeys_eval])
    rdel = np.array([r["real_delay"] for r in all_journeys_eval])
    actual_o15 = (rdel <= 15.0).astype(np.float64)

    journey_accuracy = {
        "n_replayed_journeys": len(all_journeys_eval),
        "n_corridor_days": len(strategy_picks["deterministic_fastest"]),
        "sched_mae_min": round(float(np.mean(np.abs(sd - rd))), 2),
        "pred_mean_mae_min": round(float(np.mean(np.abs(pm - rd))), 2),
        "sched_bias_min": round(float(np.mean(sd - rd)), 2),
        "pred_mean_bias_min": round(float(np.mean(pm - rd)), 2),
        "p90_empirical_coverage": round(float(np.mean(rd <= pp90)), 4),
        "ontime15_brier_model": round(float(np.mean((po15 - actual_o15) ** 2)), 4),
        "ontime15_brier_det": round(float(np.mean((1.0 - actual_o15) ** 2)), 4),
        "actual_ontime15_rate": round(float(actual_o15.mean()), 4),
        "pred_ontime15_rate": round(float(po15.mean()), 4),
    }

    strat_summary = {}
    for name, picks in strategy_picks.items():
        r_durs = np.array([p["real_dur"] for p in picks])
        r_dels = np.array([p["real_delay"] for p in picks])
        r_miss = np.array([p["real_missed"] for p in picks])
        s_durs = np.array([p["sched_dur"] for p in picks])
        strat_summary[name] = {
            "n_corridor_days": len(picks),
            "avg_sched_dur": round(float(s_durs.mean()), 1),
            "realized_mean_dur": round(float(r_durs.mean()), 1),
            "realized_p90_dur": round(float(np.percentile(r_durs, 90)), 1),
            "realized_mean_delay": round(float(r_dels.mean()), 1),
            "realized_missed_conn_pct": round(100.0 * float(r_miss.mean()), 1),
            "realized_gt15m_pct": round(100.0 * float((r_dels > 15.0).mean()), 1),
            "realized_gt30m_pct": round(100.0 * float((r_dels > 30.0).mean()), 1),
            "realized_gt60m_pct": round(100.0 * float((r_dels > 60.0).mean()), 1),
        }

    return {"journey_accuracy": journey_accuracy, "strategy_comparison": strat_summary}


def eval_live_recovery_kernel(con: duckdb.DuckDBPyConnection, recovery_kernel: dict) -> dict:
    """Eval 4: Held-out live delay conditioning accuracy when a train is >= 10m late mid-route."""
    pairs = con.execute(
        f"""
        SELECT * FROM (
            WITH legs AS (
                SELECT
                    train_line_ride_id AS ride_id,
                    {map_train_cat_sql('train_type')} AS cat,
                    train_line_station_num AS st_num,
                    GREATEST(0, LEAST(180, delay_in_min)) AS delay_clamped
                FROM '{PARQUET}'
                WHERE arrival_planned_time >= TIMESTAMP '2026-11-24 00:00:00'
                  AND NOT arrival_is_canceled
                  AND train_line_ride_id IS NOT NULL
                  AND train_line_station_num IS NOT NULL
                  AND train_type IN ('ICE', 'IC', 'RE', 'RB')
            )
            SELECT
                a.cat,
                a.delay_clamped AS d_obs,
                b.delay_clamped AS d_future,
                (b.st_num - a.st_num) AS hops
            FROM legs a
            JOIN legs b ON a.ride_id = b.ride_id
             AND b.st_num > a.st_num
             AND (b.st_num - a.st_num) BETWEEN 3 AND 14
            WHERE a.delay_clamped >= 10
        ) USING SAMPLE 50000 ROWS (reservoir, 55)
        """
    ).fetchall()

    err_det = []
    err_const = []
    err_kernel = []

    for cat, d_obs, d_future, hops in pairs:
        d_bin = 2 if d_obs <= 15 else (3 if d_obs <= 30 else 4)
        hop_bin = 0 if hops <= 2 else (1 if hops <= 5 else (2 if hops <= 10 else 3))
        cell = recovery_kernel.get(f"{cat}|{d_bin}|{hop_bin}")
        mean_diff = cell["mean_diff"] if cell else 0.0
        pred_kernel = max(0.0, float(d_obs) + mean_diff)

        err_det.append(abs(0.0 - d_future))
        err_const.append(abs(float(d_obs) - d_future))
        err_kernel.append(abs(pred_kernel - d_future))

    ed = np.array(err_det)
    ec = np.array(err_const)
    ek = np.array(err_kernel)
    return {
        "n_delayed_pairs": len(pairs),
        "actual_mean_future_delay": round(float(ed.mean()), 2),
        "mae_static_timetable": round(float(ed.mean()), 2),
        "mae_naive_constant_delay": round(float(ec.mean()), 2),
        "mae_recovery_kernel": round(float(ek.mean()), 2),
        "rmse_naive_constant_delay": round(float(np.sqrt(np.mean(ec ** 2))), 2),
        "rmse_recovery_kernel": round(float(np.sqrt(np.mean(ek ** 2))), 2),
    }


def write_report(results: dict) -> None:
    s1 = results["single_leg"]
    s2 = results["transfer_catch"]
    s3 = results["journey_replay"]
    s4 = results["live_recovery"]

    lines = [
        "# Out-of-Sample Historical Backtest Report (`2026-11-24 .. 2026-11-30`)",
        "",
        "All models (PMFs, cancellations, bottlenecks, hub correlations $\\rho$, and live recovery kernel) were fit **strictly on `2026-11-01 .. 2026-11-23`** and tested out-of-sample on **`2026-11-24 .. 2026-11-30`**.",
        "",
        "---",
        "",
        "## 1. Single-Leg Delay Calibration by Train Category & Time of Day (n = 200,000 events)",
        "",
        "### By Train Category",
        "| Category | Events | Pred Mean (m) | Actual Mean (m) | Model CRPS | Det CRPS | Brier >6m | Brier >15m | Brier Cancel | P90 Coverage |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in ["ICE", "IC", "RE", "RB", "S"]:
        if k in s1["by_cat"]:
            v = s1["by_cat"][k]
            lines.append(
                f"| **{k}** | {v['n_events']:,} | {v['pred_mean_delay']:.2f} | {v['actual_mean_delay']:.2f} | **{v['crps_model']:.3f}** | {v['crps_det']:.3f} | {v['brier_gt6']:.4f} | {v['brier_gt15']:.4f} | {v['brier_cancel']:.4f} | {100*v['p90_coverage']:.1f}% |"
            )

    lines += [
        "",
        "### By Time of Day (Demonstrating Real Delay Cascade)",
        "| Window | Events | Pred Mean (m) | Actual Mean (m) | Model CRPS | Det CRPS | P90 Coverage |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, v in sorted(s1["by_tod"].items()):
        lines.append(
            f"| {k} | {v['n_events']:,} | {v['pred_mean_delay']:.2f} | {v['actual_mean_delay']:.2f} | **{v['crps_model']:.3f}** | {v['crps_det']:.3f} | {100*v['p90_coverage']:.1f}% |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Transfer Catch Calibration at 17 Major German Hubs",
        f"- **Evaluated real scheduled transfers (6–30m buffer):** {s2['n_transfers']:,}",
        f"- **Predicted vs. Realized Overall Catch Rate:** `{100*s2['pred_overall_catch_rate']:.1f}%` predicted vs. **`{100*s2['actual_overall_catch_rate']:.1f}%`** actual",
        f"- **Discrimination (ROC-AUC):** **`{s2['roc_auc']:.4f}`**",
        f"- **Brier Score:** **`{s2['brier_model']:.4f}`** (vs. `{s2['brier_deterministic']:.4f}` for deterministic 100%-catch assumption)",
        f"- **Expected Calibration Error (ECE):** **`{100*s2['ece']:.2f}%`**",
        "",
        "| Predicted Catch Bucket | Count | Mean Predicted | Realized Actual | Abs Error |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for b in s2["calibration_buckets"]:
        lines.append(
            f"| {b['bucket']} | {b['count']:,} | {100*b['pred_catch']:.1f}% | {100*b['actual_catch']:.1f}% | {100*b['abs_err']:.1f}% |"
        )

    ja = s3["journey_accuracy"]
    lines += [
        "",
        "---",
        "",
        "## 3. End-to-End Multi-Leg Journey Replay with Real Fallbacks (10 Corridors × 7 Days)",
        f"- **Total replayed candidate journeys:** {ja['n_replayed_journeys']:,} across {ja['n_corridor_days']} corridor-days",
        f"- **Duration Prediction MAE:** **`{ja['pred_mean_mae_min']:.2f} min`** (vs. `{ja['sched_mae_min']:.2f} min` scheduled timetable)",
        f"- **Duration Prediction Bias:** `{ja['pred_mean_bias_min']:+.2f} min` (vs. `{ja['sched_bias_min']:+.2f} min` scheduled timetable optimism)",
        f"- **P90 Tail-Risk Empirical Coverage:** **`{100*ja['p90_empirical_coverage']:.1f}%`** of real journeys finished $\\le$ predicted P90",
        f"- **On-Time (≤15m) Calibration:** `{100*ja['pred_ontime15_rate']:.1f}%` predicted vs. **`{100*ja['actual_ontime15_rate']:.1f}%`** realized (Brier `{ja['ontime15_brier_model']:.4f}` vs. `{ja['ontime15_brier_det']:.4f}` deterministic)",
        "",
        "### Decision Strategy Comparison on Held-Out Week (Realized Outcomes)",
        "| Selection Strategy | Avg Sched | Realized Mean Dur | Realized P90 Dur | Realized Mean Delay | Missed Conn % | >15m Late % | >30m Late % | >60m Late % |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {
        "deterministic_fastest": "Deterministic Fastest (DB baseline)",
        "resilient_best_mean": "Resilient: Lowest Mean (`best_mean`)",
        "resilient_best_reliable": "Resilient: Best On-Time (`best_reliable`)",
        "resilient_best_p90": "Resilient: Lowest P90 (`best_p90`)",
    }
    for key in ["deterministic_fastest", "resilient_best_mean", "resilient_best_reliable", "resilient_best_p90"]:
        v = s3["strategy_comparison"][key]
        lines.append(
            f"| {labels[key]} | {v['avg_sched_dur']:.1f}m | **{v['realized_mean_dur']:.1f}m** | **{v['realized_p90_dur']:.1f}m** | {v['realized_mean_delay']:+.1f}m | {v['realized_missed_conn_pct']:.1f}% | {v['realized_gt15m_pct']:.1f}% | {v['realized_gt30m_pct']:.1f}% | {v['realized_gt60m_pct']:.1f}% |"
        )

    lines += [
        "",
        "---",
        "",
        "## 4. Live Mid-Route Delay Conditioning / Recovery Kernel (`delay >= 10m`, 3–14 stops ahead)",
        f"- **Evaluated delayed train-pair observations:** {s4['n_delayed_pairs']:,} (actual mean downstream delay `{s4['actual_mean_future_delay']:.2f}m`)",
        f"- **Static Timetable Baseline MAE:** `{s4['mae_static_timetable']:.2f} min`",
        f"- **Naive Constant-Delay Carryover MAE / RMSE:** `{s4['mae_naive_constant_delay']:.2f} min` / `{s4['rmse_naive_constant_delay']:.2f} min`",
        f"- **Empirical Recovery Kernel MAE / RMSE:** **`{s4['mae_recovery_kernel']:.2f} min`** / **`{s4['rmse_recovery_kernel']:.2f} min`**",
    ]

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ok] Wrote backtest report -> {OUT_MD}")


def main() -> None:
    t0 = time.time()
    con = duckdb.connect()
    print("[1/5] Building station index & fitting strictly on Nov 1-23, 2026...")
    eva_to_key, _ = build_station_index(con, PARQUET)
    train_model = fit_hierarchy(con, PARQUET, eva_to_key, "p.arrival_planned_time < TIMESTAMP '2026-11-24 00:00:00'")
    extra_train = compute_bottlenecks_and_correlations(con)

    print("[2/5] Evaluating single-leg calibration by category & time of day (Nov 24-30)...")
    single_leg = eval_single_leg_breakdown(con, train_model)

    print("[3/5] Evaluating real transfer catch calibration at 17 hubs (Nov 24-30)...")
    transfer_catch = eval_transfer_catch_calibration(con, train_model, extra_train["station_rho"])
    print("      Transfer catch:", {k: v for k, v in transfer_catch.items() if k != "calibration_buckets"})

    print("[4/5] Replaying 70 corridor-days of multi-leg journeys with real fallbacks...")
    journey_replay = eval_end_to_end_journey_replay(con, train_model, extra_train["station_rho"])
    print("      Journey accuracy:", journey_replay["journey_accuracy"])
    print("      Strategies:", journey_replay["strategy_comparison"])

    print("[5/5] Evaluating live mid-route delay recovery kernel...")
    live_recovery = eval_live_recovery_kernel(con, extra_train["recovery_kernel"])
    print("      Live recovery:", live_recovery)

    results = {
        "single_leg": single_leg,
        "transfer_catch": transfer_catch,
        "journey_replay": journey_replay,
        "live_recovery": live_recovery,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report(results)
    print(f"[done] Backtest finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
