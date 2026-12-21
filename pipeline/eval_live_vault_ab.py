"""True apples-to-apples Live Vault Replay A/B Benchmark (`v0`, `db_ris_live`, `v3`, `v4`, `v5`).

Replays vaulted chronological GTFS-RT frames (`data/live/audit_vault/frames/*.pb.zlib`)
using the actual live causal inference stack (`run_inference_cycle` + `read_rtrp_snapshot`)
on 100% future unseen frames, intersects all 5 systems on the exact same `(frame_id, event_key)`
set, evaluates marginal & sliced delay/cancel accuracy plus 2,000-draw Student-t / Gaussian
copula transfer-catch accuracy, and computes 1,000-resample paired cluster bootstrap CIs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
import gc
import json
import math
import os
from pathlib import Path
import resource
import shutil
import sqlite3
import subprocess
import sys
import time
from typing import Any
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.eval_openboards_shadow import (  # noqa: E402
    _BIN_CENTERS_NP,
    _fast_roc_auc,
    _per_row_crps,
)
from pipeline.models.common import NUM_BINS  # noqa: E402

MODELS_V3_DIR = ROOT / "data" / "processed" / "models_v3"
MODELS_V4_DIR = ROOT / "data" / "processed" / "models_v4"
MODELS_V5_DIR = ROOT / "data" / "processed" / "models_v5"
MODELS_V6_DIR = ROOT / "data" / "processed" / "models_v6"
MODELS_V7_DIR = ROOT / "data" / "processed" / "models_v7"

AUDIT_DB_PATH = ROOT / "data" / "live" / "eval_audit.sqlite"
RING_DB_PATH = ROOT / "data" / "live" / "ring_buffer.sqlite"
DEFAULT_OB40_DIR = ROOT / "data" / "live" / "audit_vault" / "openboards_40hub"
DEFAULT_OUT_PATH = ROOT / "data" / "processed" / "benchmarks_v5" / "live_vault_ab_v3_v4_v5.json"
DEFAULT_TMP_ROOT = Path("/tmp/live_vault_replay")

_WORKER_ACTIVE_TIDS: set[str] | None = None


def _scan_ob40_archive(ob40_dir: Path) -> list[tuple[int, Path]]:
    """Return sorted `(snapshot_ts, path)` index for archived `ob40_<ts>.json.zlib` snapshots."""
    if not ob40_dir.exists():
        return []
    out: list[tuple[int, Path]] = []
    for p in ob40_dir.glob("ob40_*.json.zlib"):
        stem = p.name[5:].split(".", 1)[0]
        try:
            ts_val = int(stem)
        except ValueError:
            continue
        out.append((ts_val, p))
    out.sort(key=lambda x: x[0])
    return out


def _find_causal_ob_snapshot(
    captured_ts: int,
    ob_vault_path: str | None,
    ob40_index: list[tuple[int, Path]],
    max_age_sec: int = 900,
) -> tuple[Path | None, str]:
    """Select the freshest strictly causal (`<= captured_ts`) OpenBoards snapshot."""
    best_p: Path | None = None
    best_age = max_age_sec + 1
    for ts_val, p in ob40_index:
        if ts_val > captured_ts:
            break
        age = captured_ts - ts_val
        if age <= max_age_sec and age <= best_age and p.exists():
            best_p = p
            best_age = age
    if best_p is not None:
        return best_p, "openboards_40hub"

    if ob_vault_path:
        vp = Path(ob_vault_path)
        if not vp.is_absolute():
            vp = ROOT / vp
        if vp.exists():
            return vp, "audit_vault_ob"
    return None, "none"


def _worker_init(active_raw_tids: set[str]) -> None:
    global _WORKER_ACTIVE_TIDS
    _WORKER_ACTIVE_TIDS = active_raw_tids


def _worker_decode_frame(task: tuple[int, str, str, list[str]]) -> tuple[int, Any]:
    from pipeline.rt_inference_daemon import decode_gtfs_rt_pb

    idx, pb_path_str, target_yyyymmdd, extra_list = task
    pb_path = Path(pb_path_str)
    if not pb_path.is_absolute():
        pb_path = ROOT / pb_path
    if not pb_path.exists():
        return idx, None
    raw = zlib.decompress(pb_path.read_bytes())
    feed = decode_gtfs_rt_pb(
        raw,
        target_yyyymmdd=target_yyyymmdd,
        valid_raw_trip_ids=_WORKER_ACTIVE_TIDS,
        extra_yyyymmdd=set(extra_list),
    )
    return idx, feed


def _scalar_to_pmf20(delays: np.ndarray) -> np.ndarray:
    """Convert point delays `[N]` to `[N, 20]` probability mass linear-interpolated on BIN_CENTERS."""
    d = np.asarray(delays, dtype=np.float64)
    n = len(d)
    pmf = np.zeros((n, NUM_BINS), dtype=np.float64)
    if n == 0:
        return pmf
    centers = _BIN_CENTERS_NP
    lo_mask = d <= centers[0]
    hi_mask = d >= centers[-1]
    pmf[lo_mask, 0] = 1.0
    pmf[hi_mask, -1] = 1.0
    mid = ~(lo_mask | hi_mask)
    if np.any(mid):
        dm = d[mid]
        hi_idx = np.searchsorted(centers, dm, side="right").clip(1, NUM_BINS - 1)
        lo_idx = hi_idx - 1
        c_lo = centers[lo_idx]
        c_hi = centers[hi_idx]
        w_hi = np.clip((dm - c_lo) / np.maximum(c_hi - c_lo, 1e-6), 0.0, 1.0)
        rows = np.where(mid)[0]
        pmf[rows, lo_idx] = 1.0 - w_hi
        pmf[rows, hi_idx] = w_hi
    return pmf


def _ece_10bin(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = float(len(y))
    for i in range(10):
        if i == 9:
            m = (p >= bins[i]) & (p <= bins[i + 1])
        else:
            m = (p >= bins[i]) & (p < bins[i + 1])
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
    return float(ece)


def _select_eval_indices(captured_ts_list: list[int], n_frames: int) -> list[int]:
    first_ts = captured_ts_list[0]
    last_ts = captured_ts_list[-1]
    lo_ts = first_ts + 1800
    hi_ts = last_ts - 9000
    elig = [i for i, ts in enumerate(captured_ts_list) if lo_ts <= ts <= hi_ts]
    if len(elig) < max(3, min(n_frames, 3)):
        # Relax end margin slightly only if vault span is tight
        elig = [i for i, ts in enumerate(captured_ts_list) if first_ts + 900 <= ts <= last_ts - 3600]
    if not elig:
        raise RuntimeError(f"No eligible eval frames in vault span {first_ts}..{last_ts}")
    k = min(max(1, int(n_frames)), len(elig))
    pos = np.linspace(0, len(elig) - 1, num=k, dtype=int)
    chosen = sorted({elig[int(p)] for p in pos})
    return chosen


def _prepare_vault_and_gt(
    *,
    n_frames: int,
    threads: int,
    tmp_root: Path,
    min_frame_id: int | None = None,
) -> tuple[
    list[tuple[int, int, str, int, str]],
    list[int],
    Any,
    dict[str, tuple[float, int, int, int, int]],
    list[dict[str, Any]],
    dict[int, dict[str, tuple[float, float, float, float, int, int, int, float, int, str, float, float]]],
    dict[str, Any],
]:
    """Decode all vaulted frames once, extract settled GT, causal warmups, and eval candidate metadata."""
    from pipeline.rt_inference_daemon import (
        BERLIN_TZ,
        CALIB_SETTLE_LAG_SECS,
        GtfsDayCache,
        _build_trip_rt_state,
        _clamp_live_delay,
        _extract_train_num,
        _trip_ris_rev_key,
    )

    t0 = time.time()
    con = sqlite3.connect(f"file:{AUDIT_DB_PATH}?mode=ro", uri=True)
    ob_vault_by_fid: dict[int, str | None] = {}
    try:
        cols = {str(c[1]) for c in con.execute("PRAGMA table_info(frames)").fetchall()}
        has_ob_col = "ob_vault_path" in cols
        split_filter = "AND COALESCE(frame_split, 0) = 0" if "frame_split" in cols else ""
        sql_cols = (
            "frame_id, captured_ts, service_date, feed_timestamp, pb_vault_path, ob_vault_path"
            if has_ob_col
            else "frame_id, captured_ts, service_date, feed_timestamp, pb_vault_path"
        )
        raw_rows = con.execute(
            f"""
            SELECT {sql_cols}
            FROM frames
            WHERE pb_vault_path IS NOT NULL
              {split_filter}
            ORDER BY captured_ts ASC
            """
        ).fetchall()
    finally:
        con.close()

    rows: list[tuple[int, int, str, int, str]] = []
    for r in raw_rows:
        rows.append((int(r[0]), int(r[1]), str(r[2]), int(r[3]), str(r[4])))
        if len(r) > 5 and r[5]:
            ob_vault_by_fid[int(r[0])] = str(r[5])

    if len(rows) < 5:
        raise RuntimeError(f"Expected vaulted frames in {AUDIT_DB_PATH}, found {len(rows)}")

    # Filter out frames whose vault blob was pruned by live_audit_collector retention
    rows = [
        r for r in rows
        if (Path(r[4]) if Path(r[4]).is_absolute() else (ROOT / r[4])).exists()
        and (min_frame_id is None or int(r[0]) >= int(min_frame_id))
    ]
    if len(rows) < 5:
        raise RuntimeError(f"Expected existing vault blobs on disk, found {len(rows)}")

    captured_list = [int(r[1]) for r in rows]
    eval_indices = _select_eval_indices(captured_list, n_frames)
    eval_idx_set = set(eval_indices)
    max_eval_idx = max(eval_indices)
    first_ts = captured_list[0]
    last_ts = captured_list[-1]
    settle_cutoff_ts = last_ts - CALIB_SETTLE_LAG_SECS

    print(
        f"[vault] Found {len(rows)} frames spanning {(last_ts - first_ts) / 3600.0:.2f}h "
        f"({first_ts}..{last_ts}); selected {len(eval_indices)} eval frames "
        f"[{eval_indices[0]}..{eval_indices[-1]}]",
        flush=True,
    )

    gtfs_cache = GtfsDayCache()
    service_dates = sorted({datetime.fromisoformat(r[2]).date() for r in rows})
    active_raw_tids: set[str] = set()
    trips_by_date: dict[str, list[Any]] = {}
    for sdate in service_dates:
        trips_cur = gtfs_cache.ensure_loaded(sdate, need_next_day=True, need_prev_day=True)
        trips_by_date[sdate.isoformat()] = trips_cur
        for tr in trips_cur:
            active_raw_tids.add(tr.raw_trip_id)

    # Include extra day trips just in case first/last frame spans midnight
    for sdate in (service_dates[0] - timedelta(days=1), service_dates[-1] + timedelta(days=1)):
        try:
            trips_extra = gtfs_cache.ensure_loaded(sdate, need_next_day=True, need_prev_day=True)
            for tr in trips_extra:
                active_raw_tids.add(tr.raw_trip_id)
        except Exception:
            pass

    tasks: list[tuple[int, str, str, list[str]]] = []
    for idx, (_fid, _cts, sdate_iso, _fts, pb_p) in enumerate(rows):
        d = datetime.fromisoformat(sdate_iso).date()
        extra = [
            (d - timedelta(days=1)).strftime("%Y%m%d"),
            (d + timedelta(days=1)).strftime("%Y%m%d"),
        ]
        tasks.append((idx, str(pb_p), d.strftime("%Y%m%d"), extra))

    n_workers = max(1, min(4, int(threads)))
    print(f"[vault] Decoding {len(rows)} .pb.zlib frames across {n_workers} worker(s)...", flush=True)
    decoded_feeds: dict[int, Any] = {}
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_worker_init,
        initargs=(active_raw_tids,),
    ) as ex:
        for idx, feed in ex.map(_worker_decode_frame, tasks, chunksize=8):
            decoded_feeds[idx] = feed
            if (idx + 1) % 80 == 0 or (idx + 1) == len(rows):
                print(f"[vault]   decoded {idx + 1}/{len(rows)} ({time.time() - t0:.1f}s)", flush=True)

    pb_cache_dir = tmp_root / "pb_cache"
    pb_cache_dir.mkdir(parents=True, exist_ok=True)
    for idx in eval_indices:
        fid, _cts, _sd, _fts, pb_p = rows[idx]
        src_p = Path(pb_p) if Path(pb_p).is_absolute() else (ROOT / pb_p)
        dst_p = pb_cache_dir / f"frame_{fid}.pb"
        if not dst_p.exists():
            dst_p.write_bytes(zlib.decompress(src_p.read_bytes()))

    # Extract realized settled GT over all frames + deduped incremental causal warmups up to max_eval_idx
    gt_map: dict[str, tuple[float, int, int, int, int]] = {}
    warmup_records: list[dict[str, Any]] = []
    eval_meta_by_fid: dict[
        int, dict[str, tuple[float, float, float, float, int, int, int, float, int, str, float, float]]
    ] = {}

    seen_ring_eks: set[str] = set()
    seen_eva_eks: set[str] = set()
    last_ris_sent: dict[str, tuple[int, float]] = {}

    day_midnight_cache: dict[str, int] = {}
    for d in service_dates + [service_dates[0] - timedelta(days=1), service_dates[-1] + timedelta(days=1)]:
        day_midnight_cache[d.isoformat()] = int(
            datetime(d.year, d.month, d.day, tzinfo=BERLIN_TZ).timestamp()
        )

    for idx, (fid, captured_ts, sdate_iso, _fts, _pb_p) in enumerate(rows):
        rt_feed = decoded_feeds.pop(idx)
        if rt_feed is None:
            continue
        dt_utc = datetime.fromtimestamp(int(captured_ts), tz=timezone.utc)
        dt_berlin = dt_utc.astimezone(BERLIN_TZ)
        service_date = dt_berlin.date()
        prev_service_date = service_date - timedelta(days=1)
        svc_date_iso = service_date.isoformat()
        prev_date_iso = prev_service_date.isoformat()
        cur_yyyymmdd = service_date.strftime("%Y%m%d")
        prev_yyyymmdd = prev_service_date.strftime("%Y%m%d")
        now_min = dt_berlin.hour * 60.0 + dt_berlin.minute + dt_berlin.second / 60.0
        cutoff_min = now_min - 1.5
        need_prev_day = now_min < 240.0
        svc_day_midnight = day_midnight_cache[svc_date_iso]
        cur_hour_epoch = int((int(captured_ts) - 90) // 3600)
        cur_day_epoch = int((int(captured_ts) - 90) // 86400)

        trips = gtfs_cache.ensure_loaded(service_date, need_next_day=True, need_prev_day=need_prev_day)
        rt_updates = rt_feed.updates_by_raw_trip
        rt_updates_by_dt = rt_feed.updates_by_date_trip

        ring_obs: list[tuple[str, int, str, str, str, float | None, bool]] = []
        eva_obs: list[tuple[str, int, str, str, bool]] = []
        ris_updates: list[tuple[str, int, float, int, bool]] = []
        is_eval_frame = idx in eval_idx_set
        eval_dict: dict[
            str, tuple[float, float, float, float, int, int, int, float, int, str, float, float]
        ] | None = {} if is_eval_frame else None

        for trip in trips:
            if trip.service_day_offset == 0:
                upd = (
                    rt_updates_by_dt.get((cur_yyyymmdd, trip.raw_trip_id))
                    or rt_updates_by_dt.get((None, trip.raw_trip_id))
                    or rt_updates.get(trip.raw_trip_id)
                )
            elif trip.service_day_offset < 0:
                upd = rt_updates_by_dt.get((prev_yyyymmdd, trip.raw_trip_id)) or rt_updates_by_dt.get(
                    (None, trip.raw_trip_id)
                )
            else:
                upd = None

            rt_st = _build_trip_rt_state(upd, trip, now_min) if (upd is not None and is_eval_frame) else None
            n_st = len(trip.stop_ids)
            trip_svc_iso = svc_date_iso if trip.service_day_offset >= 0 else prev_date_iso
            trip_base_iid = (
                trip.internal_id[:-2]
                if (trip.service_day_offset < 0 and trip.internal_id.endswith("-1"))
                else trip.internal_id
            )
            tnum_trip = _extract_train_num(trip.raw_trip_id) or (
                None if trip.is_regional else _extract_train_num(trip.line_clean)
            )
            tnum_trip_s = str(tnum_trip) if tnum_trip is not None else ""

            if upd is not None:
                s_arr_map = upd.stop_arr_delays
                q_arr_map = upd.seq_arr_delays
                s_dep_map = upd.stop_dep_delays
                q_dep_map = upd.seq_dep_delays
                has_explicit_ts = upd.timestamp is not None and int(upd.timestamp) >= 1_000_000_000
                trip_ris_ts = (
                    int(upd.timestamp)
                    if has_explicit_ts
                    else (
                        int(rt_feed.timestamp)
                        if (rt_feed.timestamp is not None and int(rt_feed.timestamp) >= 1_000_000_000)
                        else int(captured_ts)
                    )
                )
                cur_d_prop: float | None = float(upd.trip_delay_min) if upd.trip_delay_min is not None else None
                skipped_stops_u = upd.skipped_stops
                skipped_seqs_u = upd.skipped_seqs

                for pos in range(n_st):
                    am = trip.arr_mins[pos]
                    sk = trip.station_keys[pos]
                    sid = trip.stop_ids[pos]
                    par = trip.parent_ids[pos]
                    gseq = trip.gtfs_seqs[pos]
                    ev_k = f"{trip_svc_iso}|{trip_base_iid}|{pos}"
                    sched_arr_ts = int(svc_day_midnight + am * 60)
                    is_pos_canceled = upd.canceled or (sid in skipped_stops_u) or (par in skipped_stops_u) or (gseq in skipped_seqs_u)

                    ad = (
                        s_arr_map[sid]
                        if sid in s_arr_map
                        else (s_arr_map[par] if par in s_arr_map else q_arr_map.get(gseq))
                    )
                    dd = (
                        s_dep_map[sid]
                        if sid in s_dep_map
                        else (s_dep_map[par] if par in s_dep_map else q_dep_map.get(gseq))
                    )
                    if ad is not None:
                        cur_d_prop = float(ad)
                    dr_w_val = cur_d_prop
                    has_direct_w = (ad is not None) or (dd is not None)
                    if dd is not None:
                        cur_d_prop = float(dd)

                    # Settled Ground Truth accumulation (lock latest inside [t+15m, t+45m], cap overwrite <= 60m)
                    if is_pos_canceled:
                        sched_lag = int(captured_ts) - sched_arr_ts
                        if (
                            am <= cutoff_min
                            and sched_arr_ts <= settle_cutoff_ts
                            and CALIB_SETTLE_LAG_SECS <= sched_lag <= 3600
                            and ((ev_k not in gt_map) or sched_lag <= 2700)
                        ):
                            gt_map[ev_k] = (0.0, 1, int(captured_ts), sched_arr_ts, 0 if trip.is_regional else 1)
                            if need_prev_day and trip.service_day_offset == 0 and trip.dep_mins[0] <= 300:
                                alt_k = f"{prev_date_iso}|{trip.internal_id}+1|{pos}"
                                if (alt_k not in gt_map) or sched_lag <= 2700:
                                    gt_map[alt_k] = (0.0, 1, int(captured_ts), sched_arr_ts, 0 if trip.is_regional else 1)
                        if idx <= max_eval_idx and am <= cutoff_min:
                            if sk and ev_k not in seen_ring_eks:
                                seen_ring_eks.add(ev_k)
                                hr_ep = int((svc_day_midnight + am * 60) // 3600)
                                ring_obs.append((ev_k, hr_ep, trip.train_cat, trip.line_clean, sk, None, True))
                            eva_pos = par or sid
                            if eva_pos and tnum_trip_s and ev_k not in seen_eva_eks:
                                seen_eva_eks.add(ev_k)
                                d_ep = int((svc_day_midnight + am * 60.0) // 86400)
                                eva_obs.append((ev_k, d_ep, eva_pos, tnum_trip_s, True))
                    elif ad is not None:
                        arr_act = float(am) + float(ad)
                        arr_act_ts = int(svc_day_midnight + arr_act * 60.0)
                        settle_lag = int(captured_ts) - arr_act_ts
                        ad_c = max(-15.0, min(240.0, float(ad)))
                        if (
                            arr_act <= cutoff_min
                            and arr_act_ts <= settle_cutoff_ts
                            and CALIB_SETTLE_LAG_SECS <= settle_lag <= 3600
                            and ((ev_k not in gt_map) or settle_lag <= 2700)
                        ):
                            gt_map[ev_k] = (ad_c, 0, int(captured_ts), sched_arr_ts, 0 if trip.is_regional else 1)
                            if need_prev_day and trip.service_day_offset == 0 and trip.dep_mins[0] <= 300:
                                alt_k = f"{prev_date_iso}|{trip.internal_id}+1|{pos}"
                                if (alt_k not in gt_map) or settle_lag <= 2700:
                                    gt_map[alt_k] = (
                                        ad_c,
                                        0,
                                        int(captured_ts),
                                        sched_arr_ts,
                                        0 if trip.is_regional else 1,
                                    )
                        if idx <= max_eval_idx and arr_act <= cutoff_min:
                            if sk and ev_k not in seen_ring_eks:
                                seen_ring_eks.add(ev_k)
                                hr_ep = int((svc_day_midnight + arr_act * 60.0) // 3600)
                                ring_obs.append(
                                    (ev_k, hr_ep, trip.train_cat, trip.line_clean, sk, ad_c, False)
                                )
                            eva_pos = par or sid
                            if eva_pos and tnum_trip_s and ev_k not in seen_eva_eks:
                                seen_eva_eks.add(ev_k)
                                d_ep = int((svc_day_midnight + arr_act * 60.0) // 86400)
                                eva_obs.append((ev_k, d_ep, eva_pos, tnum_trip_s, False))

                    # Warmup RIS revision updates (strictly <= captured_ts)
                    if idx <= max_eval_idx and trip.service_day_offset >= 0 and (not is_pos_canceled) and (dr_w_val is not None):
                        dr_cl = float(_clamp_live_delay(float(dr_w_val)))
                        if (abs(dr_cl) >= 1.0) or has_direct_w or (upd.trip_delay_min is not None):
                            rev_k = _trip_ris_rev_key(service_date, trip, gseq)
                            prev_sent = last_ris_sent.get(rev_k)
                            if prev_sent is None or trip_ris_ts > prev_sent[0] or abs(dr_cl - prev_sent[1]) > 1e-6:
                                last_ris_sent[rev_k] = (trip_ris_ts, dr_cl)
                                ris_updates.append((rev_k, trip_ris_ts, dr_cl, 0, has_explicit_ts))

            # Save eval candidate metadata at this eval frame t_k for db_ris_live, slices & transfers
            if eval_dict is not None and trip.service_day_offset >= 0:
                for pos in range(n_st):
                    am = float(trip.arr_mins[pos])
                    dm = float(trip.dep_mins[pos])
                    h_lead = am - now_min
                    if h_lead < 5.0 or h_lead > 240.0:
                        continue
                    ev_k = f"{trip_svc_iso}|{trip_base_iid}|{pos}"
                    is_can_ris = 1 if (rt_st is not None and rt_st.is_canceled[pos]) else 0
                    dr_val = (
                        float(_clamp_live_delay(float(rt_st.d_ris[pos])))
                        if (rt_st is not None and not is_can_ris and rt_st.d_ris[pos] is not None)
                        else 0.0
                    )
                    has_ris = (
                        1
                        if (
                            rt_st is not None
                            and (
                                is_can_ris == 1
                                or (
                                    rt_st.d_ris[pos] is not None
                                    and (
                                        abs(dr_val) >= 1.0
                                        or (bool(rt_st.has_direct_obs[pos]) if rt_st.has_direct_obs is not None else False)
                                        or (upd is not None and upd.trip_delay_min is not None)
                                    )
                                )
                            )
                        )
                        else 0
                    )
                    d_obs_up = (
                        float(rt_st.d_obs_up[pos])
                        if (rt_st is not None and rt_st.d_obs_up[pos] is not None)
                        else math.nan
                    )
                    has_obs_up = 1 if (not math.isnan(d_obs_up)) else 0
                    sched_arr_ts = int(svc_day_midnight + am * 60.0)
                    sched_dep_ts = int(svc_day_midnight + dm * 60.0)
                    rtrp_key = f"{trip.internal_id}|{pos}"
                    eval_dict[rtrp_key] = (
                        dr_val,
                        float(d_obs_up),
                        h_lead,
                        am % 1440.0,
                        has_ris,
                        has_obs_up,
                        is_can_ris,
                        0.0 if trip.is_regional else 1.0,
                        int(fid),
                        ev_k,
                        float(sched_arr_ts),
                        float(sched_dep_ts),
                    )
                    # Note: eva_s / pos bounds stored separately in lightweight lookup if needed

        if idx <= max_eval_idx:
            warmup_records.append(
                {
                    "idx": idx,
                    "frame_id": int(fid),
                    "captured_ts": int(captured_ts),
                    "service_date": sdate_iso,
                    "cur_hour_epoch": cur_hour_epoch,
                    "cur_day_epoch": cur_day_epoch,
                    "ob_vault_path": ob_vault_by_fid.get(int(fid)),
                    "ring_obs": ring_obs,
                    "eva_obs": eva_obs,
                    "ris_updates": ris_updates,
                }
            )
        if eval_dict is not None:
            eval_meta_by_fid[int(fid)] = eval_dict

    # Also store stop geometry tags (eva_s, pos, n_st, trip_base_iid) cleanly for transfers across GTFS active trips
    # Keyed by f"{trip.internal_id}|{pos}" via helper map on gtfs_cache when building transfers later.
    # Cross-check GT vs ring_buffer.sqlite shadow_openboards_ab
    crosscheck: dict[str, Any] = {"available": RING_DB_PATH.exists()}
    if RING_DB_PATH.exists():
        con_r = sqlite3.connect(f"file:{RING_DB_PATH}?mode=ro", uri=True)
        try:
            r_rows = con_r.execute(
                """
                SELECT DISTINCT event_id, y_delay_min, y_canceled, slice_tag
                FROM shadow_openboards_ab
                WHERE settled_ts IS NOT NULL AND cycle_ts >= ? AND cycle_ts <= ?
                """,
                (first_ts - 600, last_ts + 600),
            ).fetchall()
        finally:
            con_r.close()
        n_ring = len(r_rows)
        n_matched = 0
        can_agree = 0
        nc_errs: list[float] = []
        cause_errs: list[float] = []
        bf_errs: list[float] = []
        for ev_id, ry_d, ry_c, st_tag in r_rows:
            gt_rec = gt_map.get(ev_id)
            if gt_rec is None:
                continue
            n_matched += 1
            gy_d, gy_c, *_ = gt_rec
            if int(gy_c) == int(ry_c):
                can_agree += 1
                if int(gy_c) == 0 and ry_d is not None:
                    e = abs(float(gy_d) - float(ry_d))
                    nc_errs.append(e)
                    if st_tag == "missing_gtfsrt_backfill":
                        bf_errs.append(e)
                    else:
                        cause_errs.append(e)
        errs_np = np.asarray(nc_errs, dtype=np.float64)
        cause_np = np.asarray(cause_errs, dtype=np.float64)
        bf_np = np.asarray(bf_errs, dtype=np.float64)
        crosscheck = {
            "available": True,
            "n_ring_settled_events": n_ring,
            "n_matched_in_gt": n_matched,
            "match_rate": round(n_matched / max(1, n_ring), 5),
            "cancel_agree_rate": round(can_agree / max(1, n_matched), 5),
            "n_noncanceled_compared": int(len(errs_np)),
            "noncanceled_mae_min": round(float(np.mean(errs_np)), 4) if len(errs_np) else None,
            "within_1m_pct": round(float(np.mean(errs_np <= 1.0)), 5) if len(errs_np) else None,
            "cause_or_plat_n": int(len(cause_np)),
            "cause_or_plat_mae_min": round(float(np.mean(cause_np)), 4) if len(cause_np) else None,
            "backfill_n": int(len(bf_np)),
            "backfill_mae_min": round(float(np.mean(bf_np)), 4) if len(bf_np) else None,
        }
        print(
            f"[vault] GT cross-check vs shadow_openboards_ab: matched {n_matched}/{n_ring} "
            f"({crosscheck['match_rate']:.1%}), cancel_agree={crosscheck['cancel_agree_rate']:.4f}, "
            f"MAE={crosscheck['noncanceled_mae_min']}m "
            f"(cause_or_plat={crosscheck['cause_or_plat_mae_min']}m n={crosscheck['cause_or_plat_n']}, "
            f"backfill={crosscheck['backfill_mae_min']}m n={crosscheck['backfill_n']})",
            flush=True,
        )

    print(
        f"[vault] Ground truth built: {len(gt_map):,} settled events in {time.time() - t0:.1f}s",
        flush=True,
    )
    return rows, eval_indices, gtfs_cache, gt_map, warmup_records, eval_meta_by_fid, crosscheck


def _run_generation_replay(
    *,
    gen_name: str,
    model_dir: Path,
    eval_indices: list[int],
    gtfs_cache: Any,
    gt_map: dict[str, tuple[float, int, int, int, int]],
    warmup_records: list[dict[str, Any]],
    eval_meta_by_fid: dict[int, dict[str, Any]],
    threads: int,
    tmp_root: Path,
    use_openboards: bool = True,
    ob40_dir: Path = DEFAULT_OB40_DIR,
    max_age_sec: int = 900,
    enable_online_calib: bool = False,
    ob_exposure_out: dict[tuple[int, str], int] | None = None,
    zero_const_offline_cols: bool = False,
    promote_ob_real_upstream: bool = False,
    rtrm_spec: Any = None,
) -> tuple[dict[tuple[int, str], tuple[np.ndarray, float, np.ndarray]], dict[str, Any]]:
    from pipeline.openboards_poller import OpenBoardsPoller
    from pipeline.rt_inference_daemon import (
        DaemonState,
        LiveModelEngine,
        ReferenceStores,
        RollingAnomalyRingBuffer,
        _update_ris_rev_dict,
        read_rtrp_snapshot,
        run_inference_cycle,
    )

    t0 = time.time()
    eval_idx_set = set(eval_indices)
    max_eval_idx = max(eval_indices)
    ob40_index = _scan_ob40_archive(ob40_dir) if use_openboards else []
    ob_sources: dict[str, int] = {}
    ob_records_loaded_total = 0
    ob_frames_hydrated = 0
    ring_path = tmp_root / f"{gen_name}_ring.sqlite"
    if ring_path.exists():
        ring_path.unlink()

    ring_buf = RollingAnomalyRingBuffer(db_path=ring_path)
    state = DaemonState(ring_buffer=ring_buf)
    if rtrm_spec is not None:
        from pipeline.rtrm_eval_adapter import RtrmModelEngine

        engine: Any = RtrmModelEngine(spec=rtrm_spec, n_threads=threads)
    else:
        engine = LiveModelEngine(models_dir=model_dir, n_threads=threads)
    ref_stores = ReferenceStores()
    preds: dict[tuple[int, str], tuple[np.ndarray, float, np.ndarray]] = {}
    cycle_secs: list[float] = []

    try:
        tier = engine.load()
        is_v7 = bool(getattr(engine, "is_v7", False))
        is_v6 = is_v7 or bool(getattr(engine, "is_v6", False))
        is_v5 = is_v6 or (engine.schema_version == "5.0") or bool(engine.is_v5)
        ref_stores.load(
            prefer_v2=(tier in ("iter9_ens", "iter8", "iter5")),
            prefer_v5=is_v5,
            prefer_v6=is_v6,
            prefer_v7=is_v7,
        )
        meta = {
            "gen_name": gen_name,
            "models_dir": str(model_dir),
            "active_tier": engine.active_tier,
            "schema_version": engine.schema_version,
            "has_v2_blend": bool(engine.has_v2_blend),
            "copula_nu": (
                int(engine.copula_nu)
                if (rtrm_spec is None or rtrm_spec.copula_nu is not None)
                else None
            ),
            "copula_alpha_by_regime_pair": dict(getattr(engine, "copula_alpha_by_regime_pair", {
                "FV->FV": 1.0, "FV->RV": 1.0, "RV->FV": 1.0, "RV->RV": 1.0
            })),
            "is_v4": bool(engine.is_v4),
            "is_v5": bool(engine.is_v5),
            "is_v6": bool(getattr(engine, "is_v6", False)),
            "is_v7": bool(getattr(engine, "is_v7", False)),
            "has_iter7": bool(engine.has_iter7),
            "has_iter9": bool(engine.has_iter9),
            "has_hurdle_moln": bool(engine.has_hurdle_moln),
            "has_seq_gnn": bool(engine.has_seq_gnn),
        }
        if rtrm_spec is not None:
            try:
                rel_onnx = rtrm_spec.onnx_path.relative_to(ROOT).as_posix()
            except ValueError:
                rel_onnx = rtrm_spec.onnx_path.name
            meta["rtrm_onnx_path"] = rel_onnx
            meta["rtrm_agg_mode"] = str(rtrm_spec.agg_mode)
            meta["rtrm_chunk_size"] = int(rtrm_spec.chunk_size)
            meta["rtrm_has_cancel_lgbm"] = bool(rtrm_spec.cancel_lgbm_path is not None)
            meta["copula_nu_mode"] = "manifest" if rtrm_spec.copula_nu is not None else "auto_from_onnx"
        print(f"[{gen_name}] Loaded {meta}", flush=True)

        pb_cache_dir = tmp_root / "pb_cache"
        rtrp_tmp_dir = tmp_root / "rtrp_tmp"
        rtrp_tmp_dir.mkdir(parents=True, exist_ok=True)

        for rec in warmup_records:
            idx = int(rec["idx"])
            if idx > max_eval_idx:
                break
            cts = int(rec["captured_ts"])
            if rec["ring_obs"]:
                ring_buf.ingest_observations(rec["ring_obs"], int(rec["cur_hour_epoch"]))
            if rec["eva_obs"]:
                ring_buf.ingest_eva_tn_observations(rec["eva_obs"], cur_day_epoch=int(rec["cur_day_epoch"]))

            if idx in eval_idx_set:
                fid = int(rec["frame_id"])
                pb_path = pb_cache_dir / f"frame_{fid}.pb"
                out_rtrp = rtrp_tmp_dir / f"{gen_name}_f{fid}.rtrp"
                snap_p, ob_src = (
                    _find_causal_ob_snapshot(cts, rec.get("ob_vault_path"), ob40_index, max_age_sec=max_age_sec)
                    if use_openboards
                    else (None, "disabled")
                )
                ob_sources[ob_src] = ob_sources.get(ob_src, 0) + 1
                ob_loaded = 0
                if use_openboards and snap_p is not None:
                    ob_poller = OpenBoardsPoller(replay_only=True)
                    ob_loaded = ob_poller.load_replay_snapshot(
                        snap_p.read_bytes(), max_ts=cts, clear_existing=True
                    )
                    state.openboards_poller = ob_poller if ob_loaded > 0 else None
                    if ob_loaded > 0:
                        ob_frames_hydrated += 1
                        ob_records_loaded_total += ob_loaded
                else:
                    state.openboards_poller = None

                prev_zero_env = os.environ.get("RTRP_ZERO_CONST_OFFLINE_COLS")
                if zero_const_offline_cols:
                    os.environ["RTRP_ZERO_CONST_OFFLINE_COLS"] = "1"
                elif "RTRP_ZERO_CONST_OFFLINE_COLS" in os.environ:
                    del os.environ["RTRP_ZERO_CONST_OFFLINE_COLS"]
                t_c = time.time()
                try:
                    summary = run_inference_cycle(
                        out_path=out_rtrp,
                        gtfs_cache=gtfs_cache,
                        ref_stores=ref_stores,
                        model_engine=engine,
                        state=state,
                        gtfs_rt_path=pb_path,
                        reload_url=None,
                        horizon_min=240,
                        lookback_min=15,
                        max_events=150_000,
                        now_utc=datetime.fromtimestamp(cts, tz=timezone.utc),
                        refresh_gtfs_rt=False,
                        fetch_weather=False,
                        enable_db_fchg=False,
                        enable_strecken_info=False,
                        enable_openboards=bool(use_openboards and state.openboards_poller is not None),
                        enable_online_calib=bool(enable_online_calib),
                        openboards_archive_dir=None,
                        promote_ob_real_upstream=bool(promote_ob_real_upstream),
                    )
                finally:
                    if prev_zero_env is None:
                        os.environ.pop("RTRP_ZERO_CONST_OFFLINE_COLS", None)
                    else:
                        os.environ["RTRP_ZERO_CONST_OFFLINE_COLS"] = prev_zero_env
                dt_c = time.time() - t_c
                cycle_secs.append(dt_c)
                snap = read_rtrp_snapshot(out_rtrp)
                if out_rtrp.exists():
                    out_rtrp.unlink()

                cand_meta = eval_meta_by_fid[fid]
                ob_polled_evas: set[str] = set()
                if ob_exposure_out is not None and state.openboards_poller is not None:
                    with state.openboards_poller._lock:
                        ob_polled_evas = set(state.openboards_poller.updates_by_eva.keys())
                ob_direct_rkeys: set[str] = set()
                ob_touched_tids: set[str] = set()
                if ob_polled_evas and ob_exposure_out is not None:
                    sdate_f = datetime.fromtimestamp(cts, tz=timezone.utc).astimezone(
                        __import__("pipeline.rt_inference_daemon", fromlist=["BERLIN_TZ"]).BERLIN_TZ
                    ).date()
                    trips_f = gtfs_cache.ensure_loaded(sdate_f, need_next_day=True, need_prev_day=True)
                    for tr in trips_f:
                        touched = False
                        for pos_i in range(len(tr.stop_ids)):
                            sk_i = tr.station_keys[pos_i]
                            ev_i = ref_stores.station_eva_map.get(sk_i, "") if sk_i else ""
                            if ev_i and ev_i in ob_polled_evas:
                                ob_direct_rkeys.add(f"{tr.internal_id}|{pos_i}")
                                touched = True
                        if touched:
                            ob_touched_tids.add(tr.internal_id)
                kept = 0
                for tid_key, ev_list in snap.trips.items():
                    for ev in ev_list:
                        rkey = f"{tid_key}|{ev.stop_seq}"
                        c_info = cand_meta.get(rkey)
                        if c_info is None:
                            continue
                        ev_k = c_info[9]
                        if ev_k not in gt_map:
                            continue
                        pmf_f16 = (np.asarray(ev.pmf_q16, dtype=np.float32) / 65535.0).astype(np.float16)
                        L_f16 = (np.asarray(ev.factor_loadings_q8, dtype=np.float32) / 127.0).astype(np.float16)
                        preds[(fid, rkey)] = (pmf_f16, float(ev.p_cancel), L_f16)
                        if ob_exposure_out is not None and ob_polled_evas:
                            if rkey in ob_direct_rkeys:
                                ob_exposure_out[(fid, rkey)] = 2
                            elif tid_key in ob_touched_tids:
                                ob_exposure_out[(fid, rkey)] = max(ob_exposure_out.get((fid, rkey), 0), 1)
                        kept += 1

                print(
                    f"[{gen_name}] frame={fid} ({len(cycle_secs)}/{len(eval_indices)}) "
                    f"rtrp_ev={snap.n_events:,} kept_gt={kept:,} inf={summary.get('inference_seconds')}s "
                    f"wall={dt_c:.1f}s copula_nu={snap.copula_nu} ob={ob_src}({ob_loaded})",
                    flush=True,
                )
            else:
                # Warmup RIS revisions causally between eval frames
                dirty_pairs: list[tuple[str, Any]] = []
                if rec["ris_updates"]:
                    exp_upd = [(rk, rts, dr, p_c) for rk, rts, dr, p_c, is_exp in rec["ris_updates"] if is_exp]
                    imp_upd = [(rk, rts, dr, p_c) for rk, rts, dr, p_c, is_exp in rec["ris_updates"] if not is_exp]
                    if exp_upd:
                        _update_ris_rev_dict(state.ris_revs, exp_upd, cts, explicit_ts=True, dirty_out=dirty_pairs)
                    if imp_upd:
                        _update_ris_rev_dict(state.ris_revs, imp_upd, cts, explicit_ts=False, dirty_out=dirty_pairs)
                    if dirty_pairs:
                        ring_buf.flush_ris_revisions(dirty_pairs, cts)
                if len(state.ris_revs) > 250_000:
                    cutoff_rev = int(cts) - 48 * 3600
                    state.ris_revs = {k: v for k, v in state.ris_revs.items() if v[1] >= cutoff_rev}

        if rtrm_spec is not None:
            meta["copula_nu"] = int(engine.copula_nu)
            meta["rtrm_total_edges_seen"] = int(getattr(engine, "total_edges_seen", 0))
            meta["rtrm_dropped_cross_chunk_edges"] = int(
                getattr(engine, "total_dropped_cross_chunk_edges", 0)
            )
        meta["total_seconds"] = round(time.time() - t0, 2)
        meta["mean_cycle_seconds"] = round(float(np.mean(cycle_secs)), 2) if cycle_secs else None
        meta["n_predictions_kept"] = len(preds)
        meta["use_openboards"] = bool(use_openboards)
        meta["ob_frames_hydrated"] = ob_frames_hydrated
        meta["ob_records_loaded_total"] = ob_records_loaded_total
        meta["ob_sources"] = ob_sources
        return preds, meta
    finally:
        engine.close()
        ring_buf.close()
        del engine, ref_stores, state
        gc.collect()


def _build_transfer_pairs(
    common_keys: list[tuple[int, str]],
    key_to_row: dict[tuple[int, str], int],
    eval_meta_by_fid: dict[int, dict[str, Any]],
    gtfs_cache: Any,
    rows_sql: list[tuple[int, int, str, int, str]],
    gt_map: dict[str, tuple[float, int, int, int, int]],
    *,
    min_buf_min: float = 6.0,
    max_buf_min: float = 30.0,
    min_tr_min: float = 5.0,
    max_pairs: int = 120_000,
) -> dict[str, np.ndarray]:
    from pipeline.rt_inference_daemon import BERLIN_TZ

    fid_to_service_date = {
        int(r[0]): datetime.fromtimestamp(int(r[1]), tz=timezone.utc).astimezone(BERLIN_TZ).date()
        for r in rows_sql
    }
    stop_lookup_by_sdate: dict[str, dict[str, tuple[str, int, int, str]]] = {}
    for _fid, sdate in fid_to_service_date.items():
        sd_iso = sdate.isoformat()
        if sd_iso in stop_lookup_by_sdate:
            continue
        lkp: dict[str, tuple[str, int, int, str]] = {}
        trips = gtfs_cache.ensure_loaded(sdate, need_next_day=True, need_prev_day=False)
        for tr in trips:
            n_st = len(tr.stop_ids)
            base_iid = (
                tr.internal_id[:-2]
                if (tr.service_day_offset < 0 and tr.internal_id.endswith("-1"))
                else tr.internal_id
            )
            for pos in range(n_st):
                st_key = tr.station_keys[pos] or tr.parent_ids[pos] or tr.stop_ids[pos]
                if st_key:
                    lkp[f"{tr.internal_id}|{pos}"] = (st_key, pos, n_st, f"{sd_iso}|{base_iid}")
        stop_lookup_by_sdate[sd_iso] = lkp

    # Group candidate row indices by (fid, station_key) into arrivals (pos > 0) and departures (pos < n_st - 1)
    arr_by_hub: dict[tuple[int, str], list[tuple[int, float, str, float, int]]] = {}
    dep_by_hub: dict[tuple[int, str], list[tuple[int, float, str, float, int]]] = {}
    for fid, rkey in common_keys:
        row_idx = key_to_row[(fid, rkey)]
        sd_iso = fid_to_service_date[fid].isoformat()
        st_info = stop_lookup_by_sdate[sd_iso].get(rkey)
        if st_info is None:
            continue
        st_key, pos, n_st, trip_cluster = st_info
        c_meta = eval_meta_by_fid[fid][rkey]
        is_fv = 1 if c_meta[7] >= 0.5 else 0
        sched_arr_ts = float(c_meta[10])
        sched_dep_ts = float(c_meta[11])
        if pos > 0:
            arr_by_hub.setdefault((fid, st_key), []).append((row_idx, sched_arr_ts, trip_cluster, c_meta[0], is_fv))
        if pos < n_st - 1:
            dep_by_hub.setdefault((fid, st_key), []).append((row_idx, sched_dep_ts, trip_cluster, c_meta[0], is_fv))

    u_rows: list[int] = []
    v_rows: list[int] = []
    bufs: list[float] = []
    mtrs: list[float] = []
    caughts: list[int] = []
    is_fva: list[int] = []
    is_fvb: list[int] = []
    clusters: list[str] = []

    for hub_k, arrs in arr_by_hub.items():
        deps = dep_by_hub.get(hub_k)
        if not deps:
            continue
        arrs.sort(key=lambda x: x[1])
        deps.sort(key=lambda x: x[1])
        j_start = 0
        n_deps = len(deps)
        fid = hub_k[0]
        for u_idx, t_arr, t_cid_a, _dr_a, fva in arrs:
            while j_start < n_deps and ((deps[j_start][1] - t_arr) / 60.0) < min_buf_min:
                j_start += 1
            j = j_start
            while j < n_deps:
                v_idx, t_dep, t_cid_b, _dr_b, fvb = deps[j]
                buf = (t_dep - t_arr) / 60.0
                if buf > max_buf_min:
                    break
                j += 1
                if t_cid_a == t_cid_b:
                    continue
                ev_ka = eval_meta_by_fid[fid][common_keys[u_idx][1]][9]
                ev_kb = eval_meta_by_fid[fid][common_keys[v_idx][1]][9]
                y_da, y_ca, *_ = gt_map[ev_ka]
                y_db, y_cb, *_ = gt_map[ev_kb]
                caught = 1 if (y_ca == 0 and y_cb == 0 and (buf + float(y_db) - float(y_da)) >= min_tr_min) else 0
                u_rows.append(u_idx)
                v_rows.append(v_idx)
                bufs.append(buf)
                mtrs.append(min_tr_min)
                caughts.append(caught)
                is_fva.append(fva)
                is_fvb.append(fvb)
                clusters.append(t_cid_a)

    n_pairs = len(u_rows)
    if n_pairs > max_pairs:
        # Stratify across all 4 regime pairs (FV->FV, FV->RV, RV->FV, RV->RV)
        # so scarce FV-involving pairs are kept in full before subsampling RV->RV.
        rp_arr = np.array(
            [2 * (1 - is_fva[k]) + (1 - is_fvb[k]) for k in range(n_pairs)],
            dtype=np.int8,
        )
        sel_parts: list[np.ndarray] = []
        remaining = max_pairs
        buckets = [np.flatnonzero(rp_arr == c) for c in (0, 1, 2, 3)]
        order = sorted(range(4), key=lambda c: len(buckets[c]))
        for pos_i, c in enumerate(order):
            b = buckets[c]
            nb = len(b)
            if nb == 0:
                continue
            rem_buckets = max(1, 4 - pos_i)
            quota = remaining // rem_buckets
            if nb <= max(quota, remaining if pos_i == len(order) - 1 else 0):
                chosen = b
            else:
                cap = remaining if pos_i == len(order) - 1 else max(quota, min(nb, max_pairs // 4))
                cap = min(nb, max(0, cap), remaining)
                idx = np.linspace(0, nb - 1, cap, dtype=np.int64) if cap > 0 else np.empty(0, dtype=np.int64)
                chosen = b[idx]
            sel_parts.append(chosen)
            remaining -= len(chosen)
        sel = np.sort(np.concatenate(sel_parts)) if sel_parts else np.arange(0, dtype=np.int64)
    else:
        sel = np.arange(n_pairs, dtype=np.int64)

    _, cluster_ids = np.unique(np.asarray(clusters, dtype=object)[sel], return_inverse=True)
    return {
        "u_row": np.asarray(u_rows, dtype=np.int64)[sel],
        "v_row": np.asarray(v_rows, dtype=np.int64)[sel],
        "sched_buf": np.asarray(bufs, dtype=np.float32)[sel],
        "min_tr": np.asarray(mtrs, dtype=np.float32)[sel],
        "caught": np.asarray(caughts, dtype=np.int8)[sel],
        "is_fv_a": np.asarray(is_fva, dtype=np.int8)[sel],
        "is_fv_b": np.asarray(is_fvb, dtype=np.int8)[sel],
        "cluster_id": cluster_ids.astype(np.int32),
        "n_raw_pairs": np.asarray([n_pairs], dtype=np.int64),
    }


def _compute_marginals_table(
    pmf: np.ndarray,
    pcan: np.ndarray,
    y_delay: np.ndarray,
    y_can: np.ndarray,
    mask: np.ndarray,
    *,
    is_point: bool = False,
    point_delay: np.ndarray | None = None,
) -> dict[str, Any]:
    n_tot = int(np.sum(mask))
    if n_tot == 0:
        return {"n_total": 0, "n_nc": 0, "n_can": 0}
    yc_m = y_can[mask].astype(np.float64)
    pc_m = np.clip(pcan[mask].astype(np.float64), 0.0, 1.0)
    n_can = int(np.sum(yc_m == 1))
    can_brier = float(np.mean((pc_m - yc_m) ** 2))
    can_auc = _fast_roc_auc(yc_m.astype(np.int64), pc_m)

    nc_mask = mask & (y_can == 0) & np.isfinite(y_delay)
    n_nc = int(np.sum(nc_mask))
    if n_nc == 0:
        return {
            "n_total": n_tot,
            "n_nc": 0,
            "n_can": n_can,
            "cancel_brier": round(can_brier, 6),
            "cancel_auc": round(can_auc, 5) if can_auc is not None else None,
        }

    pmf_nc = pmf[nc_mask].astype(np.float64)
    y_nc = y_delay[nc_mask].astype(np.float64)
    if is_point and point_delay is not None:
        pred_mean = point_delay[nc_mask].astype(np.float64)
        pred_std = np.zeros_like(pred_mean)
        crps_vec = np.abs(pred_mean - y_nc)
        p_gt5 = (pred_mean > 5.5).astype(np.float64)
        p_gt15 = (pred_mean > 15.5).astype(np.float64)
    else:
        crps_vec = _per_row_crps(pmf_nc, y_nc)
        pred_mean = pmf_nc @ _BIN_CENTERS_NP
        pred_var = np.sum(pmf_nc * ((_BIN_CENTERS_NP[None, :] - pred_mean[:, None]) ** 2), axis=1)
        pred_std = np.sqrt(np.maximum(pred_var, 0.0))
        # BIN_CENTERS: bins 0..6 cover <=6.5m; 0..9 cover <=15.5m (exact edges matching RTRP)
        p_gt5 = np.sum(pmf_nc[:, 7:], axis=1)
        p_gt15 = np.sum(pmf_nc[:, 10:], axis=1)

    err = pred_mean - y_nc
    y_gt5 = (y_nc > 5.5).astype(np.float64)
    y_gt15 = (y_nc > 15.5).astype(np.float64)
    return {
        "n_total": n_tot,
        "n_nc": n_nc,
        "n_can": n_can,
        "mean_y_nc": round(float(np.mean(y_nc)), 4),
        "mean_pred_delay": round(float(np.mean(pred_mean)), 4),
        "mean_pred_std": round(float(np.mean(pred_std)), 4),
        "cancel_rate": round(float(np.mean(yc_m)), 5),
        "mean_p_cancel": round(float(np.mean(pc_m)), 5),
        "crps": round(float(np.mean(crps_vec)), 4),
        "mae": round(float(np.mean(np.abs(err))), 4),
        "bias": round(float(np.mean(err)), 4),
        "rmse": round(float(math.sqrt(float(np.mean(err * err)))), 4),
        "cancel_brier": round(can_brier, 6),
        "cancel_auc": round(can_auc, 5) if can_auc is not None else None,
        "brier_gt5": round(float(np.mean((p_gt5 - y_gt5) ** 2)), 5),
        "brier_gt15": round(float(np.mean((p_gt15 - y_gt15) ** 2)), 5),
        "ece_gt15": round(_ece_10bin(y_gt15, p_gt15), 5),
    }


def _paired_cluster_bootstrap(
    diff_vals: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Paired cluster bootstrap over distinct trip clusters (vectorized cluster sums)."""
    n = len(diff_vals)
    if n == 0 or n_boot <= 0:
        return {"delta": None, "ci95": None, "p_value": None, "n_rows": n, "n_clusters": 0}
    _, compact_ids = np.unique(cluster_ids, return_inverse=True)
    n_cl = int(np.max(compact_ids)) + 1
    cl_sum = np.bincount(compact_ids, weights=diff_vals, minlength=n_cl).astype(np.float64)
    cl_cnt = np.bincount(compact_ids, minlength=n_cl).astype(np.float64)
    obs_delta = float(np.sum(cl_sum) / max(1.0, float(np.sum(cl_cnt))))

    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_boot, dtype=np.float64)
    chunk = min(n_boot, max(1, 2_000_000 // max(1, n_cl)))
    pos = 0
    while pos < n_boot:
        b = min(chunk, n_boot - pos)
        draw = rng.integers(0, n_cl, size=(b, n_cl))
        num = np.sum(cl_sum[draw], axis=1)
        den = np.maximum(1.0, np.sum(cl_cnt[draw], axis=1))
        boot_deltas[pos : pos + b] = num / den
        pos += b

    lo, hi = np.percentile(boot_deltas, [2.5, 97.5])
    # Two-sided bootstrap p-value relative to 0
    p_pos = float(np.mean(boot_deltas <= 0.0))
    p_neg = float(np.mean(boot_deltas >= 0.0))
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "delta": round(obs_delta, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "p_value": round(float(p_val), 5),
        "n_rows": n,
        "n_clusters": n_cl,
    }


def _torch_student_t_even_cdf(t: Any, nu: int) -> Any:
    import torch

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


def _mc_copula_transfer_probs_torch(
    pmf_a: np.ndarray,
    pcan_a: np.ndarray,
    L_a: np.ndarray,
    pmf_b: np.ndarray,
    pcan_b: np.ndarray,
    L_b: np.ndarray,
    sched_buf_min: np.ndarray,
    min_tr_min: np.ndarray,
    *,
    nu: int,
    device: Any,
    n_draws: int = 2000,
    chunk_size: int = 8192,
    seed: int = 42,
) -> np.ndarray:
    """Pure-PyTorch Student-t_nu / Gaussian Factor Copula MC (zero lightgbm/sklearn imports)."""
    import torch

    n = len(pmf_a)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out

    centers_t = torch.tensor(_BIN_CENTERS_NP, dtype=torch.float32, device=device)
    gen_dev = device if device.type in ("cuda", "mps") else torch.device("cpu")
    gen = torch.Generator(device=gen_dev).manual_seed(seed)
    factor_dim = int(L_a.shape[1])
    half_m = n_draws // 2
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    with torch.no_grad():
        for s in range(0, n, chunk_size):
            e = min(n, s + chunk_size)
            bs = e - s
            pa = torch.from_numpy(np.ascontiguousarray(pmf_a[s:e])).to(device, dtype=torch.float32).clamp_min(0.0)
            pb = torch.from_numpy(np.ascontiguousarray(pmf_b[s:e])).to(device, dtype=torch.float32).clamp_min(0.0)
            pa = pa / pa.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            pb = pb / pb.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            cdf_a = torch.cumsum(pa, dim=-1)
            cdf_b = torch.cumsum(pb, dim=-1)
            cdf_a[:, -1] = 1.0
            cdf_b[:, -1] = 1.0

            la_t = torch.from_numpy(np.ascontiguousarray(L_a[s:e])).to(device, dtype=torch.float32)
            lb_t = torch.from_numpy(np.ascontiguousarray(L_b[s:e])).to(device, dtype=torch.float32)

            if nu >= 2 and nu % 2 == 0:
                sig_a = torch.sqrt((1.0 - (la_t * la_t).sum(dim=-1)).clamp(min=1e-4))[:, None]
                sig_b = torch.sqrt((1.0 - (lb_t * lb_t).sum(dim=-1)).clamp(min=1e-4))[:, None]
                z_f = torch.randn((bs, factor_dim, half_m), generator=gen, device=gen_dev, dtype=torch.float32)
                e_a = torch.randn((bs, half_m), generator=gen, device=gen_dev, dtype=torch.float32)
                e_b = torch.randn((bs, half_m), generator=gen, device=gen_dev, dtype=torch.float32)
                chi2 = torch.zeros((bs, half_m), device=gen_dev, dtype=torch.float32)
                for _ in range(nu // 2):
                    u_c = torch.rand((bs, half_m), generator=gen, device=gen_dev, dtype=torch.float32).clamp_(min=1e-7)
                    chi2.add_(-2.0 * torch.log(u_c))
                if gen_dev != device:
                    z_f, e_a, e_b, chi2 = z_f.to(device), e_a.to(device), e_b.to(device), chi2.to(device)
                inv_s = torch.rsqrt((chi2 / float(nu)).clamp(min=1e-5))
                x_a_pos = (torch.bmm(la_t.unsqueeze(1), z_f).squeeze(1) + sig_a * e_a) * inv_s
                x_b_pos = (torch.bmm(lb_t.unsqueeze(1), z_f).squeeze(1) + sig_b * e_b) * inv_s
                t_a = torch.cat([x_a_pos, -x_a_pos], dim=-1)
                t_b = torch.cat([x_b_pos, -x_b_pos], dim=-1)
                u_a = _torch_student_t_even_cdf(t_a, nu)
                u_b = _torch_student_t_even_cdf(t_b, nu)
                surv_joint = (1.0 - pcan_a[s:e]) * (1.0 - pcan_b[s:e])
                idx_a = torch.searchsorted(cdf_a, u_a).clamp(0, NUM_BINS - 1)
                idx_b = torch.searchsorted(cdf_b, u_b).clamp(0, NUM_BINS - 1)
                d_a = centers_t[idx_a]
                d_b = centers_t[idx_b]
                slack = torch.from_numpy(np.ascontiguousarray(sched_buf_min[s:e] - min_tr_min[s:e])).to(
                    device, dtype=torch.float32
                )[:, None]
                p_cond = ((d_b - d_a + slack) >= 0.0).float().mean(dim=-1).cpu().numpy().astype(np.float64)
                out[s:e] = surv_joint * p_cond
            else:
                rho = (la_t * lb_t).sum(dim=-1).clamp(-0.95, 0.95)
                omr2_sqrt = torch.sqrt((1.0 - rho * rho).clamp_min(1e-4)).unsqueeze(1)
                rho_col = rho.unsqueeze(1)
                z1_half = torch.randn((bs, half_m), dtype=torch.float32, device=gen_dev, generator=gen).to(device)
                eps_half = torch.randn((bs, half_m), dtype=torch.float32, device=gen_dev, generator=gen).to(device)
                z2_half = rho_col * z1_half + omr2_sqrt * eps_half
                z1 = torch.cat([z1_half, -z1_half], dim=1)
                z2 = torch.cat([z2_half, -z2_half], dim=1)
                u1 = (0.5 * (1.0 + torch.erf(z1 * inv_sqrt2))).clamp(1e-6, 1.0 - 1e-6)
                u2 = (0.5 * (1.0 + torch.erf(z2 * inv_sqrt2))).clamp(1e-6, 1.0 - 1e-6)
                pca = torch.from_numpy(np.ascontiguousarray(pcan_a[s:e])).to(device, dtype=torch.float32).clamp(0.0, 1.0 - 1e-6)[:, None]
                pcb = torch.from_numpy(np.ascontiguousarray(pcan_b[s:e])).to(device, dtype=torch.float32).clamp(0.0, 1.0 - 1e-6)[:, None]
                surv_a = 1.0 - pca
                surv_b = 1.0 - pcb
                surv = (u1 < surv_a) & (u2 < surv_b)
                ud1 = (u1 / surv_a.clamp_min(1e-6)).clamp(1e-6, 1.0 - 1e-6)
                ud2 = (u2 / surv_b.clamp_min(1e-6)).clamp(1e-6, 1.0 - 1e-6)
                idx_a = torch.searchsorted(cdf_a, ud1, right=False).clamp(0, NUM_BINS - 1)
                idx_b = torch.searchsorted(cdf_b, ud2, right=False).clamp(0, NUM_BINS - 1)
                da = centers_t[idx_a]
                db = centers_t[idx_b]
                slack = torch.from_numpy(np.ascontiguousarray(sched_buf_min[s:e] - min_tr_min[s:e])).to(
                    device, dtype=torch.float32
                )[:, None]
                out[s:e] = (surv & ((db - da + slack) >= 0.0)).float().mean(dim=-1).cpu().numpy().astype(np.float64)

    return np.clip(out, 1e-6, 1.0 - 1e-6)


def _score_payload_subprocess(payload_dir: Path, out_path: Path, n_boot: int, seed: int) -> None:
    """Isolated Torch MPS/CPU scoring phase (never shares process with LightGBM/XGBoost)."""
    import torch

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

    t0 = time.time()
    meta_json = json.loads((payload_dir / "payload_meta.json").read_text(encoding="utf-8"))
    z = np.load(payload_dir / "score_payload.npz", allow_pickle=False)

    y_delay = z["y_delay"].astype(np.float64)
    y_can = z["y_can"].astype(np.int64)
    d_ris = z["d_ris"].astype(np.float64)
    has_ris = z["has_ris"] >= 0.5
    is_can_ris = z["is_can_ris"] >= 0.5
    has_obs_up = z["has_obs_up"] >= 0.5
    d_obs_up = z["d_obs_up"].astype(np.float64)
    h_lead = z["h_lead"].astype(np.float64)
    tod_min = z["tod_min"].astype(np.float64)
    is_fv = z["is_fv"] >= 0.5
    cluster_id = z["cluster_id"].astype(np.int32)

    n = len(y_delay)
    # System PMFs + Cancel probabilities
    systems: dict[str, dict[str, Any]] = {}
    zeros_d = np.zeros(n, dtype=np.float64)
    systems["v0_timetable"] = {
        "pmf": _scalar_to_pmf20(zeros_d),
        "p_can": np.zeros(n, dtype=np.float64),
        "L": None,
        "copula_nu": 0,
        "is_point": True,
        "point_delay": zeros_d,
    }
    ris_point = np.where(is_can_ris, 0.0, np.where(has_ris, d_ris, 0.0))
    systems["db_ris_live"] = {
        "pmf": _scalar_to_pmf20(ris_point),
        "p_can": is_can_ris.astype(np.float64),
        "L": None,
        "copula_nu": 0,
        "is_point": True,
        "point_delay": ris_point,
    }

    eval_gens = tuple(k for k in meta_json["models"].keys())
    for gen in eval_gens:
        pmf_g = z[f"{gen}_pmf"].astype(np.float64)
        pmf_g = np.maximum(pmf_g, 0.0)
        pmf_g /= np.maximum(pmf_g.sum(axis=1, keepdims=True), 1e-12)
        pcan_g = np.clip(z[f"{gen}_pcan"].astype(np.float64), 0.0, 1.0)
        L_g = z[f"{gen}_L"].astype(np.float32)
        nu_g = int(meta_json["models"][gen]["copula_nu"])
        alpha_rp_g = meta_json["models"][gen].get("copula_alpha_by_regime_pair") or {
            "FV->FV": 1.0, "FV->RV": 1.0, "RV->FV": 1.0, "RV->RV": 1.0
        }
        systems[gen] = {
            "pmf": pmf_g,
            "p_can": pcan_g,
            "L": L_g,
            "copula_nu": nu_g,
            "copula_alpha_by_regime_pair": alpha_rp_g,
            "is_point": False,
            "point_delay": None,
        }

    # Build stratified masks
    all_mask = np.ones(n, dtype=bool)
    slices: dict[str, np.ndarray] = {
        "overall": all_mask,
        "FV": is_fv,
        "RV": ~is_fv,
        "h_5_30m": (h_lead >= 5.0) & (h_lead <= 30.0),
        "h_30_90m": (h_lead > 30.0) & (h_lead <= 90.0),
        "h_90_210m": (h_lead > 90.0) & (h_lead <= 210.0),
        "obs_upstream": has_obs_up,
        "unobserved": ~has_obs_up,
        "delayed_ris": has_ris & (d_ris >= 5.0) & (~is_can_ris),
        "ontime_ris": (~has_ris) | ((~is_can_ris) & (d_ris <= 1.0)),
        "ice_recovery_candidates": is_fv & has_obs_up & (d_obs_up >= 10.0) & (~is_can_ris) & (d_ris <= d_obs_up - 2.0),
        "blowups_y15": (y_can == 0) & np.isfinite(y_delay) & (y_delay >= 15.0),
        "afternoon_evening_rush": (tod_min >= 13 * 60) & (tod_min < 21 * 60),
        "night": (tod_min >= 21 * 60) | (tod_min < 5 * 60),
        "early_morning": (tod_min >= 5 * 60) & (tod_min < 8 * 60),
    }
    if "ob_exposure" in z.files:
        ob_exp = z["ob_exposure"].astype(np.int8)
        slices["ob_direct_hub"] = ob_exp == 2
        slices["ob_propagated_trip"] = ob_exp == 1
        slices["ob_unexposed_control"] = ob_exp == 0

    slice_results: dict[str, dict[str, Any]] = {}
    per_sys_crps: dict[str, np.ndarray] = {}
    per_sys_brier_can: dict[str, np.ndarray] = {}

    nc_global = (y_can == 0) & np.isfinite(y_delay)
    for sys_name, sd in systems.items():
        if sd["is_point"]:
            crps_all = np.abs(sd["point_delay"] - y_delay)
        else:
            crps_all = np.zeros(n, dtype=np.float64)
            crps_all[nc_global] = _per_row_crps(sd["pmf"][nc_global], y_delay[nc_global])
        per_sys_crps[sys_name] = crps_all
        per_sys_brier_can[sys_name] = (sd["p_can"] - y_can.astype(np.float64)) ** 2

        slice_results[sys_name] = {}
        for sl_name, sl_mask in slices.items():
            slice_results[sys_name][sl_name] = _compute_marginals_table(
                sd["pmf"],
                sd["p_can"],
                y_delay,
                y_can,
                sl_mask,
                is_point=sd["is_point"],
                point_delay=sd["point_delay"],
            )

    # Transfer-Catch Evaluation via 2,000-draw Student-t / Gaussian Factor Copula MC
    u_row = z["tr_u_row"].astype(np.int64)
    v_row = z["tr_v_row"].astype(np.int64)
    sched_buf = z["tr_sched_buf"].astype(np.float64)
    min_tr = z["tr_min_tr"].astype(np.float64)
    caught = z["tr_caught"].astype(np.int64)
    tr_fva = z["tr_is_fv_a"] >= 0.5
    tr_fvb = z["tr_is_fv_b"] >= 0.5
    tr_cluster = z["tr_cluster_id"].astype(np.int32)
    n_tr = len(caught)

    tr_slices = {
        "overall": np.ones(n_tr, dtype=bool),
        "FV->RV": tr_fva & (~tr_fvb),
        "FV->FV": tr_fva & tr_fvb,
        "RV->RV": (~tr_fva) & (~tr_fvb),
        "RV->FV": (~tr_fva) & tr_fvb,
    }

    transfer_results: dict[str, dict[str, Any]] = {}
    per_sys_tr_brier: dict[str, np.ndarray] = {}

    if n_tr > 0:
        for sys_name, sd in systems.items():
            La_scaled_eval: np.ndarray | None = None
            Lb_scaled_eval: np.ndarray | None = None
            if sys_name == "v0_timetable":
                p_tr = np.full(n_tr, 1.0 - 1e-6, dtype=np.float64)
            elif sys_name == "db_ris_live":
                da = ris_point[u_row]
                db = ris_point[v_row]
                ca = is_can_ris[u_row]
                cb = is_can_ris[v_row]
                ok = (~ca) & (~cb) & ((sched_buf + db - da) >= min_tr)
                p_tr = np.where(ok, 1.0 - 1e-6, 1e-6)
            else:
                nu = int(sd["copula_nu"])
                La_tr = sd["L"][u_row]
                Lb_tr = sd["L"][v_row]
                amap = sd.get("copula_alpha_by_regime_pair")
                if isinstance(amap, dict) and any(abs(float(amap.get(k, 1.0)) - 1.0) > 1e-6 for k in ("FV->FV", "FV->RV", "RV->FV", "RV->RV")):
                    rp_idx = (2 * (~is_fv[u_row]).astype(np.int8) + (~is_fv[v_row]).astype(np.int8)).astype(np.int8)
                    sc_tbl = np.array(
                        [math.sqrt(max(0.0, float(amap.get(k, 1.0)))) for k in ("FV->FV", "FV->RV", "RV->FV", "RV->RV")],
                        dtype=np.float32,
                    )
                    sc = sc_tbl[rp_idx][:, None]
                    La_s = La_tr * sc
                    Lb_s = Lb_tr * sc
                    na = np.linalg.norm(La_s, axis=-1, keepdims=True)
                    nb = np.linalg.norm(Lb_s, axis=-1, keepdims=True)
                    La_tr = np.where(na > 0.98, La_s * (0.98 / np.maximum(na, 1e-8)), La_s).astype(np.float32)
                    Lb_tr = np.where(nb > 0.98, Lb_s * (0.98 / np.maximum(nb, 1e-8)), Lb_s).astype(np.float32)
                La_scaled_eval = La_tr
                Lb_scaled_eval = Lb_tr
                p_tr = _mc_copula_transfer_probs_torch(
                    sd["pmf"][u_row],
                    sd["p_can"][u_row],
                    La_tr,
                    sd["pmf"][v_row],
                    sd["p_can"][v_row],
                    Lb_tr,
                    sched_buf,
                    min_tr,
                    nu=nu,
                    device=device,
                    n_draws=2000,
                    seed=seed,
                )
                if sys_name in ("v5", "v6", "v7"):
                    np.save(payload_dir / f"{sys_name}_tr_p_copula.npy", p_tr.astype(np.float64))
                    np.save(payload_dir / f"{sys_name}_tr_La.npy", La_tr.astype(np.float32))
                    np.save(payload_dir / f"{sys_name}_tr_Lb.npy", Lb_tr.astype(np.float32))
            per_sys_tr_brier[sys_name] = (p_tr - caught.astype(np.float64)) ** 2
            sys_tr_map: dict[str, Any] = {}
            macro_briers: list[float] = []
            macro_aucs: list[float] = []
            for ts_name, ts_mask in tr_slices.items():
                nt = int(np.sum(ts_mask))
                if nt == 0:
                    sys_tr_map[ts_name] = {"n": 0}
                    continue
                yt = caught[ts_mask]
                pt = p_tr[ts_mask]
                br_t = float(np.mean((pt - yt) ** 2))
                auc_t = _fast_roc_auc(yt, pt)
                entry_tr: dict[str, Any] = {
                    "n": nt,
                    "caught_rate": round(float(np.mean(yt)), 5),
                    "mean_pred_caught": round(float(np.mean(pt)), 5),
                    "brier": round(br_t, 6),
                    "auc": round(auc_t, 5) if auc_t is not None else None,
                    "ece": round(_ece_10bin(yt, pt), 5),
                }
                if sd["L"] is not None:
                    L_mat = sd["L"].astype(np.float64)
                    pair_rho_raw = np.sum(L_mat[u_row[ts_mask]] * L_mat[v_row[ts_mask]], axis=-1)
                    entry_tr["mean_pair_rho_raw"] = round(float(np.mean(pair_rho_raw)), 4)
                    if La_scaled_eval is not None and Lb_scaled_eval is not None:
                        pair_rho_post = np.sum(
                            La_scaled_eval[ts_mask].astype(np.float64) * Lb_scaled_eval[ts_mask].astype(np.float64),
                            axis=-1,
                        )
                        entry_tr["mean_pair_rho"] = round(float(np.mean(pair_rho_post)), 4)
                    else:
                        entry_tr["mean_pair_rho"] = entry_tr["mean_pair_rho_raw"]
                sys_tr_map[ts_name] = entry_tr
                if ts_name != "overall":
                    macro_briers.append(br_t)
                    if auc_t is not None:
                        macro_aucs.append(auc_t)
            sys_tr_map["macro_4pair"] = {
                "n_regimes_present": len(macro_briers),
                "brier": round(float(np.mean(macro_briers)), 6) if macro_briers else None,
                "auc": round(float(np.mean(macro_aucs)), 5) if macro_aucs else None,
            }
            transfer_results[sys_name] = sys_tr_map
    else:
        for sys_name in systems:
            transfer_results[sys_name] = {"overall": {"n": 0}}
            per_sys_tr_brier[sys_name] = np.zeros(0, dtype=np.float64)

    # Paired Cluster Bootstrap CIs (1,000 resamples by (service_date, trip_id))
    comparisons_all = [
        ("v7_vs_v6", "v7", "v6"),
        ("v7_vs_v5", "v7", "v5"),
        ("v7_vs_v4", "v7", "v4"),
        ("v7_vs_v3", "v7", "v3"),
        ("v7_vs_db_ris_live", "v7", "db_ris_live"),
        ("v6_vs_v5", "v6", "v5"),
        ("v6_vs_v4", "v6", "v4"),
        ("v6_vs_v3", "v6", "v3"),
        ("v6_vs_db_ris_live", "v6", "db_ris_live"),
        ("v5_vs_v4", "v5", "v4"),
        ("v5_vs_v3", "v5", "v3"),
        ("v4_vs_v3", "v4", "v3"),
        ("v5_vs_db_ris_live", "v5", "db_ris_live"),
    ]
    for g_ab in ("v5", "v6", "v7", "v4", "v3"):
        comparisons_all.append((f"{g_ab}_ob_on_vs_off", f"{g_ab}_ob_on", f"{g_ab}_ob_off"))
        comparisons_all.append((f"{g_ab}_zero_const_vs_base", f"{g_ab}_zero_const", f"{g_ab}_base"))
        comparisons_all.append((f"{g_ab}_zc_obreal_vs_base", f"{g_ab}_zc_obreal", f"{g_ab}_base"))
        comparisons_all.append((f"{g_ab}_zc_obreal_vs_zc", f"{g_ab}_zc_obreal", f"{g_ab}_zero_const"))
    # Opt-in `.rtrm` comparisons against present baseline systems (and each other)
    explicit_rtrm = list((meta_json.get("meta") or {}).get("rtrm_labels") or [])
    rtrm_sys_names: list[str] = []
    for cand_s in explicit_rtrm + [s for s in eval_gens if s == "rtrm" or s.startswith("rtrm_")]:
        if cand_s in systems and cand_s not in rtrm_sys_names:
            rtrm_sys_names.append(cand_s)
    for g_r in rtrm_sys_names:
        for ref_s in ("v7", "v6", "v5", "v4", "v3", "db_ris_live"):
            comparisons_all.append((f"{g_r}_vs_{ref_s}", g_r, ref_s))
    for i_r in range(len(rtrm_sys_names)):
        for j_r in range(i_r + 1, len(rtrm_sys_names)):
            comparisons_all.append((f"{rtrm_sys_names[j_r]}_vs_{rtrm_sys_names[i_r]}", rtrm_sys_names[j_r], rtrm_sys_names[i_r]))
    comparisons = [(n, b, a) for (n, b, a) in comparisons_all if b in systems and a in systems]
    bootstrap_results: dict[str, dict[str, Any]] = {}
    fv_nc_mask = nc_global & is_fv
    rv_nc_mask = nc_global & (~is_fv)

    for cmp_name, b_sys, a_sys in comparisons:
        cmp_out: dict[str, Any] = {}
        cmp_out["overall_crps"] = _paired_cluster_bootstrap(
            per_sys_crps[b_sys][nc_global] - per_sys_crps[a_sys][nc_global],
            cluster_id[nc_global],
            n_boot=n_boot,
            seed=seed + 1,
        )
        cmp_out["fv_crps"] = _paired_cluster_bootstrap(
            per_sys_crps[b_sys][fv_nc_mask] - per_sys_crps[a_sys][fv_nc_mask],
            cluster_id[fv_nc_mask],
            n_boot=n_boot,
            seed=seed + 2,
        )
        cmp_out["rv_crps"] = _paired_cluster_bootstrap(
            per_sys_crps[b_sys][rv_nc_mask] - per_sys_crps[a_sys][rv_nc_mask],
            cluster_id[rv_nc_mask],
            n_boot=n_boot,
            seed=seed + 3,
        )
        cmp_out["cancel_brier"] = _paired_cluster_bootstrap(
            per_sys_brier_can[b_sys] - per_sys_brier_can[a_sys],
            cluster_id,
            n_boot=n_boot,
            seed=seed + 4,
        )
        if n_tr > 0:
            cmp_out["transfer_brier"] = _paired_cluster_bootstrap(
                per_sys_tr_brier[b_sys] - per_sys_tr_brier[a_sys],
                tr_cluster,
                n_boot=n_boot,
                seed=seed + 5,
            )
        if "ob_exposure" in z.files:
            ob_exp = z["ob_exposure"].astype(np.int8)
            for ob_sl_name, ob_code in (("ob_direct_crps", 2), ("ob_propagated_crps", 1), ("ob_control_crps", 0)):
                m_ob = nc_global & (ob_exp == ob_code)
                if np.any(m_ob):
                    cmp_out[ob_sl_name] = _paired_cluster_bootstrap(
                        per_sys_crps[b_sys][m_ob] - per_sys_crps[a_sys][m_ob],
                        cluster_id[m_ob],
                        n_boot=n_boot,
                        seed=seed + 10 + ob_code,
                    )
                    m_ob_c = ob_exp == ob_code
                    cmp_out[ob_sl_name.replace("_crps", "_can_brier")] = _paired_cluster_bootstrap(
                        per_sys_brier_can[b_sys][m_ob_c] - per_sys_brier_can[a_sys][m_ob_c],
                        cluster_id[m_ob_c],
                        n_boot=n_boot,
                        seed=seed + 20 + ob_code,
                    )
        bootstrap_results[cmp_name] = cmp_out

    report = {
        **meta_json,
        "scoring_device": str(device),
        "n_boot": int(n_boot),
        "scoring_seconds": round(time.time() - t0, 2),
        "marginals": slice_results,
        "transfers": transfer_results,
        "paired_cluster_bootstrap": bootstrap_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[score] Wrote benchmark JSON -> {out_path} in {time.time() - t0:.2f}s", flush=True)


def _print_summary(report_path: Path) -> None:
    d = json.loads(report_path.read_text(encoding="utf-8"))
    cov = d["dataset_coverage"]
    print(
        f"\n=== Live Vault Replay Benchmark ({cov['n_frames_evaluated']} frames, "
        f"{cov['n_common_events']:,} common events, {cov['n_transfers_evaluated']:,} transfers) ===",
        flush=True,
    )
    print(
        "System          | CRPS(All) |   FV CRPS |   RV CRPS |  MAE(All) |  Bias | CancelBrier |  P>15Br |  TrBrier | Macro4Br |  TrAUC |  TrECE |  rho",
        flush=True,
    )
    print("-" * 136, flush=True)
    sys_order = [
        s for s in ("v0_timetable", "db_ris_live", "v3", "v4", "v5", "v6", "v7") if s in d["marginals"]
    ] + [s for s in d["marginals"] if s not in ("v0_timetable", "db_ris_live", "v3", "v4", "v5", "v6", "v7")]
    for sys_name in sys_order:
        m = d["marginals"][sys_name]["overall"]
        mfv = d["marginals"][sys_name]["FV"]
        mrv = d["marginals"][sys_name]["RV"]
        tr = d["transfers"][sys_name].get("overall", {})
        m4 = d["transfers"][sys_name].get("macro_4pair", {})
        m4_br = m4.get("brier")
        m4_str = f"{m4_br:.5f}" if isinstance(m4_br, (int, float)) else "  n/a  "
        rho_v = tr.get("mean_pair_rho")
        rho_str = f"{rho_v:.4f}" if isinstance(rho_v, (int, float)) else "  n/a "
        label = sys_name
        if sys_name == "v3" and d["models"].get("v3", {}).get("has_v2_blend"):
            label = "v3(exp1_v2v3)"
        print(
            f"{label:15s} |   {m.get('crps', 0):7.4f} |   {mfv.get('crps', 0):7.4f} |   {mrv.get('crps', 0):7.4f} |   "
            f"{m.get('mae', 0):7.4f} | {m.get('bias', 0):+5.2f} |     {m.get('cancel_brier', 0):.5f} | "
            f"{m.get('brier_gt15', 0):.5f} |  {tr.get('brier', 0.0):.5f} |  {m4_str} | {tr.get('auc', 0.0):.4f} | {tr.get('ece', 0.0):.5f} | {rho_str}",
            flush=True,
        )
    print("\n--- Paired Cluster Bootstrap (Delta = B - A, <0 means B better) ---", flush=True)
    for cname, metrics in d["paired_cluster_bootstrap"].items():
        oc = metrics["overall_crps"]
        fc = metrics["fv_crps"]
        rc = metrics["rv_crps"]
        cb = metrics["cancel_brier"]
        tb = metrics.get("transfer_brier", {})
        print(
            f"  {cname:18s}: CRPS {oc['delta']:+.4f} {oc['ci95']} (p={oc['p_value']:.4f}) | "
            f"FV {fc['delta']:+.4f} | RV {rc['delta']:+.4f} | CanBr {cb['delta']:+.5f} | "
            f"TrBr {tb.get('delta', 0):+.5f} (p={tb.get('p_value', 1):.4f})",
            flush=True,
        )


def _resolve_requested_gens(
    *,
    gens_arg: str | None,
    rtrm_specs: list[Path] | None,
    include_v6: bool,
    include_v7: bool,
) -> list[tuple[str, Path, Any]]:
    """Resolve requested generations into `(label, model_dir, rtrm_spec_or_None)` tuples."""
    gen_dir_map = {
        "v3": MODELS_V3_DIR,
        "v4": MODELS_V4_DIR,
        "v5": MODELS_V5_DIR,
        "v6": MODELS_V6_DIR,
        "v7": MODELS_V7_DIR,
    }
    reserved_labels = set(gen_dir_map) | {"v0_timetable", "db_ris_live"}
    spec_map: dict[str, Any] = {}
    loaded_specs: list[Any] = []
    if rtrm_specs:
        from pipeline.rtrm_eval_adapter import load_rtrm_spec_manifest

        for sp_path in rtrm_specs:
            sp = load_rtrm_spec_manifest(sp_path)
            if sp.label in reserved_labels:
                raise ValueError(
                    f"--rtrm-spec label {sp.label!r} collides with reserved generation name; "
                    f"choose a distinct label (e.g. 'rtrm_{sp.label}')."
                )
            if sp.label in spec_map:
                raise ValueError(f"Duplicate --rtrm-spec label: {sp.label!r}")
            spec_map[sp.label] = sp
            loaded_specs.append(sp)

    gens: list[tuple[str, Path, Any]] = []
    if gens_arg:
        from pipeline.rtrm_eval_adapter import parse_rtrm_gen_entry

        req_gens = [g.strip() for g in gens_arg.split(",") if g.strip()]
        seen_labels: set[str] = set()
        for g in req_gens:
            if g in gen_dir_map:
                label, mdir, sp_obj = g, gen_dir_map[g], None
            else:
                parsed = parse_rtrm_gen_entry(g, spec_map=spec_map)
                if parsed is None:
                    raise ValueError(
                        f"Unknown generation in --gens: {g!r} "
                        f"(expected subset of {sorted(gen_dir_map)} or rtrm:<onnx_or_manifest>)"
                    )
                label, sp_obj = parsed
                if label in reserved_labels:
                    raise ValueError(
                        f".rtrm generation label {label!r} collides with reserved generation name."
                    )
                mdir = sp_obj.onnx_path.parent
            if label in seen_labels:
                raise ValueError(f"Duplicate generation label in --gens: {label!r}")
            seen_labels.add(label)
            gens.append((label, mdir, sp_obj))
    else:
        gens = [
            ("v3", MODELS_V3_DIR, None),
            ("v4", MODELS_V4_DIR, None),
            ("v5", MODELS_V5_DIR, None),
        ]
        if include_v6:
            gens.append(("v6", MODELS_V6_DIR, None))
        if include_v7:
            gens.append(("v7", MODELS_V7_DIR, None))
        for sp in loaded_specs:
            gens.append((sp.label, sp.onnx_path.parent, sp))
    return gens


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Vault Replay Apples-to-Apples A/B Benchmark")
    parser.add_argument("--n-frames", type=int, default=12, help="Number of evenly spaced eval frames (default: 12)")
    parser.add_argument("--threads", type=int, default=4, help="Worker/GBDT threads per model (default: 4)")
    parser.add_argument("--smoke-test", action="store_true", help="Run compact 3-frame smoke replay into /tmp")
    parser.add_argument("--out", type=Path, default=None, help="Output benchmark JSON path")
    parser.add_argument("--n-boot", type=int, default=1000, help="Cluster bootstrap resamples (default: 1000)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--no-openboards", action="store_true", help="Disable causal OpenBoards archive hydration")
    parser.add_argument("--openboards-ab", action="store_true", help="Run each selected generation with OB=on and OB=off and report direct/propagated/control slices")
    parser.add_argument("--min-frame-id", type=int, default=None, help="Filter vault frames to frame_id >= MIN_FRAME_ID (e.g. 626)")
    parser.add_argument("--max-age-sec", type=int, default=900, help="Max age (seconds) for causal ob40 snapshot matching (default: 900)")
    parser.add_argument("--save-payload", type=Path, default=None, help="Persist score_payload.npz + payload_meta.json to this directory for fast offline calibration sweeps")
    parser.add_argument("--enable-online-calib", action="store_true", help="Enable causal online calibration during replay")
    parser.add_argument("--zero-const-offline", action="store_true", help="Zero out constant-offline (std < 1e-3) GNN features to prevent +10sigma saturation")
    parser.add_argument("--promote-ob-real-upstream", action="store_true", help="Promote strictly upstream OpenBoards tt==REAL delays into d_obs_upstream")
    parser.add_argument("--parity-ab", action="store_true", help="Run v6 (or --gens) comparing baseline vs zero_const vs zero_const+ob_real_up")
    parser.add_argument("--include-v6", action="store_true", help="Also evaluate models_v6 alongside v3, v4, v5")
    parser.add_argument("--include-v7", action="store_true", help="Also evaluate models_v7 alongside v3, v4, v5")
    parser.add_argument("--gens", type=str, default=None, help="Comma-separated subset of generations to evaluate (e.g. v5,v6,v7,rtrm:<model.onnx>)")
    parser.add_argument("--rtrm-spec", action="append", type=Path, default=None, help="Opt-in .rtrm JSON manifest (repeatable; references onnx_path, optional cancel_lgbm.txt, scaler_stats.pt, agg_mode, chunk_size, copula_nu, floor_bias_indicator)")
    parser.add_argument("--score-only-dir", type=Path, default=None, help="Internal subprocess Torch scoring mode")
    args = parser.parse_args()

    out_path = args.out
    if out_path is None:
        out_path = (
            Path("/tmp/smoke_live_vault_ab.json")
            if args.smoke_test
            else DEFAULT_OUT_PATH
        )

    if args.score_only_dir is not None:
        _score_payload_subprocess(args.score_only_dir, out_path, args.n_boot, args.seed)
        return

    n_frames = 3 if args.smoke_test else max(1, int(args.n_frames))
    n_boot = min(100, args.n_boot) if args.smoke_test else int(args.n_boot)
    tmp_root = DEFAULT_TMP_ROOT
    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    try:
        rows_sql, eval_indices, gtfs_cache, gt_map, warmup_records, eval_meta_by_fid, crosscheck = (
            _prepare_vault_and_gt(
                n_frames=n_frames,
                threads=args.threads,
                tmp_root=tmp_root,
                min_frame_id=args.min_frame_id,
            )
        )

        gens = _resolve_requested_gens(
            gens_arg=args.gens,
            rtrm_specs=args.rtrm_spec,
            include_v6=args.include_v6,
            include_v7=args.include_v7,
        )
        gen_names: list[str] = []
        rtrm_labels_run: list[str] = []
        gen_preds: dict[str, dict[tuple[int, str], tuple[np.ndarray, float, np.ndarray]]] = {}
        gen_meta: dict[str, dict[str, Any]] = {}
        ob_exposure_map: dict[tuple[int, str], int] = {}
        for gen_name, model_dir, rtrm_spec in gens:
            if args.parity_ab:
                run_variants_p = [
                    (f"{gen_name}_base", True, False, False),
                    (f"{gen_name}_zero_const", True, True, False),
                    (f"{gen_name}_zc_obreal", True, True, True),
                ]
            elif args.openboards_ab:
                run_variants_p = [
                    (f"{gen_name}_ob_on", True, bool(args.zero_const_offline), bool(args.promote_ob_real_upstream)),
                    (f"{gen_name}_ob_off", False, bool(args.zero_const_offline), bool(args.promote_ob_real_upstream)),
                ]
            else:
                run_variants_p = [
                    (gen_name, not args.no_openboards, bool(args.zero_const_offline), bool(args.promote_ob_real_upstream)),
                ]
            for run_label, use_ob, zc_flag, obreal_flag in run_variants_p:
                gen_names.append(run_label)
                if rtrm_spec is not None:
                    rtrm_labels_run.append(run_label)
                p_map, m_dict = _run_generation_replay(
                    gen_name=run_label,
                    model_dir=model_dir,
                    eval_indices=eval_indices,
                    gtfs_cache=gtfs_cache,
                    gt_map=gt_map,
                    warmup_records=warmup_records,
                    eval_meta_by_fid=eval_meta_by_fid,
                    threads=args.threads,
                    tmp_root=tmp_root,
                    use_openboards=use_ob,
                    max_age_sec=args.max_age_sec,
                    enable_online_calib=args.enable_online_calib,
                    ob_exposure_out=(ob_exposure_map if use_ob else None),
                    zero_const_offline_cols=zc_flag,
                    promote_ob_real_upstream=obreal_flag,
                    rtrm_spec=rtrm_spec,
                )
                gen_preds[run_label] = p_map
                gen_meta[run_label] = m_dict

        # Intersect ALL ML models + settled GT
        key_sets = {g: set(gen_preds[g].keys()) for g in gen_names}
        common_set = set.intersection(*key_sets.values())
        common_keys = sorted(common_set)
        n_common = len(common_keys)
        max_gen_n = max((len(s) for s in key_sets.values()), default=1) or 1
        cov_pct = n_common / max_gen_n
        counts_str = ", ".join(f"{g}={len(key_sets[g]):,}" for g in gen_names)
        print(
            f"[intersect] {counts_str}, common={n_common:,} ({cov_pct:.2%} of max)",
            flush=True,
        )
        if n_common == 0:
            raise RuntimeError(f"Empty intersection across {', '.join(gen_names)}!")

        key_to_row = {k: idx for idx, k in enumerate(common_keys)}

        # Pack numpy arrays for subprocess scoring
        y_delay = np.empty(n_common, dtype=np.float32)
        y_can = np.empty(n_common, dtype=np.int8)
        d_ris = np.empty(n_common, dtype=np.float32)
        d_obs_up = np.empty(n_common, dtype=np.float32)
        h_lead = np.empty(n_common, dtype=np.float32)
        tod_min = np.empty(n_common, dtype=np.float32)
        has_ris = np.empty(n_common, dtype=np.int8)
        has_obs_up = np.empty(n_common, dtype=np.int8)
        is_can_ris = np.empty(n_common, dtype=np.int8)
        is_fv = np.empty(n_common, dtype=np.int8)
        trip_cluster_strs: list[str] = []

        for idx, (fid, rkey) in enumerate(common_keys):
            c_m = eval_meta_by_fid[fid][rkey]
            ev_k = c_m[9]
            gt_rec = gt_map[ev_k]
            y_delay[idx] = float(gt_rec[0])
            y_can[idx] = int(gt_rec[1])
            d_ris[idx] = float(c_m[0])
            d_obs_up[idx] = float(c_m[1])
            h_lead[idx] = float(c_m[2])
            tod_min[idx] = float(c_m[3])
            has_ris[idx] = int(c_m[4])
            has_obs_up[idx] = int(c_m[5])
            is_can_ris[idx] = int(c_m[6])
            is_fv[idx] = 1 if c_m[7] >= 0.5 else 0
            svc_iso, base_iid, _ = ev_k.rsplit("|", 2)
            trip_cluster_strs.append(f"{svc_iso}|{base_iid}")

        _, cluster_ids = np.unique(np.asarray(trip_cluster_strs, dtype=object), return_inverse=True)

        tr_data = _build_transfer_pairs(
            common_keys,
            key_to_row,
            eval_meta_by_fid,
            gtfs_cache,
            rows_sql,
            gt_map,
        )

        npz_kwargs: dict[str, Any] = {
            "y_delay": y_delay,
            "y_can": y_can,
            "d_ris": d_ris,
            "d_obs_up": d_obs_up,
            "h_lead": h_lead,
            "tod_min": tod_min,
            "has_ris": has_ris,
            "has_obs_up": has_obs_up,
            "is_can_ris": is_can_ris,
            "is_fv": is_fv,
            "cluster_id": cluster_ids.astype(np.int32),
            "tr_u_row": tr_data["u_row"],
            "tr_v_row": tr_data["v_row"],
            "tr_sched_buf": tr_data["sched_buf"],
            "tr_min_tr": tr_data["min_tr"],
            "tr_caught": tr_data["caught"],
            "tr_is_fv_a": tr_data["is_fv_a"],
            "tr_is_fv_b": tr_data["is_fv_b"],
            "tr_cluster_id": tr_data["cluster_id"],
        }
        if ob_exposure_map:
            ob_exp_arr = np.array([ob_exposure_map.get(k, 0) for k in common_keys], dtype=np.int8)
            npz_kwargs["ob_exposure"] = ob_exp_arr

        for gen in gen_names:
            pmf_arr = np.empty((n_common, NUM_BINS), dtype=np.float16)
            pcan_arr = np.empty(n_common, dtype=np.float32)
            L_arr = np.empty((n_common, 16), dtype=np.float16)
            pmap = gen_preds[gen]
            for idx, k in enumerate(common_keys):
                pf, pc, lf = pmap[k]
                pmf_arr[idx] = pf
                pcan_arr[idx] = pc
                L_arr[idx] = lf
            npz_kwargs[f"{gen}_pmf"] = pmf_arr
            npz_kwargs[f"{gen}_pcan"] = pcan_arr
            npz_kwargs[f"{gen}_L"] = L_arr

        # Free large prediction dicts before spawning scoring subprocess
        del gen_preds
        gc.collect()

        np.savez(tmp_root / "score_payload.npz", **npz_kwargs)
        ru = resource.getrusage(resource.RUSAGE_SELF)
        peak_rss_gib = ru.ru_maxrss / (1024.0**3) if sys.platform == "darwin" else ru.ru_maxrss / (1024.0**2)
        eval_fids = [int(rows_sql[i][0]) for i in eval_indices]
        eval_ts = [int(rows_sql[i][1]) for i in eval_indices]
        payload_meta = {
            "meta": {
                "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
                "vault_total_frames": len(rows_sql),
                "vault_first_ts": int(rows_sql[0][1]),
                "vault_last_ts": int(rows_sql[-1][1]),
                "vault_span_hours": round((rows_sql[-1][1] - rows_sql[0][1]) / 3600.0, 2),
                "eval_frame_ids": eval_fids,
                "eval_captured_ts": eval_ts,
                "smoke_test": bool(args.smoke_test),
                "wall_seconds_before_score": round(time.time() - t_start, 2),
                "parent_peak_rss_gib": round(peak_rss_gib, 3),
                **({"rtrm_labels": rtrm_labels_run} if rtrm_labels_run else {}),
            },
            "ground_truth_crosscheck": crosscheck,
            "models": gen_meta,
            "dataset_coverage": {
                "n_frames_evaluated": len(eval_indices),
                **{f"n_{g}_raw": len(key_sets[g]) for g in gen_names if g in key_sets},
                "n_common_events": n_common,
                "intersection_coverage_vs_max": round(cov_pct, 5),
                "n_common_noncanceled": int(np.sum(y_can == 0)),
                "n_common_canceled": int(np.sum(y_can == 1)),
                "n_unique_trips": int(np.max(cluster_ids) + 1) if n_common > 0 else 0,
                "n_raw_transfer_pairs": int(tr_data["n_raw_pairs"][0]),
                "n_transfers_evaluated": int(len(tr_data["caught"])),
            },
        }
        (tmp_root / "payload_meta.json").write_text(json.dumps(payload_meta, indent=2), encoding="utf-8")
        if args.save_payload is not None:
            args.save_payload.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tmp_root / "score_payload.npz", args.save_payload / "score_payload.npz")
            shutil.copy2(tmp_root / "payload_meta.json", args.save_payload / "payload_meta.json")
            print(f"[payload] Saved reusable replay payload -> {args.save_payload}", flush=True)

        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--score-only-dir",
            str(tmp_root),
            "--out",
            str(out_path),
            "--n-boot",
            str(n_boot),
            "--seed",
            str(args.seed),
        ]
        sub_env = os.environ.copy()
        sub_env["OMP_NUM_THREADS"] = "1"
        sub_env["MKL_NUM_THREADS"] = "1"
        sub_env["OPENBLAS_NUM_THREADS"] = "1"
        sub_env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        subprocess.run(cmd, env=sub_env, check=True)
        # Optional Tier-2 direct pairwise transfer-catch residual head evaluation (parent process, LightGBM-safe)
        for gen_h, m_dir_h in (("v5", MODELS_V5_DIR), ("v6", MODELS_V6_DIR), ("v7", MODELS_V7_DIR)):
            if gen_h not in gen_names:
                continue
            tr_head_p = m_dir_h / "iter9_ens" / "transfer_residual_head.pkl"
            pcop_p = tmp_root / f"{gen_h}_tr_p_copula.npy"
            if tr_head_p.exists() and pcop_p.exists() and len(tr_data["caught"]) > 0:
                import pickle
                from pipeline.models.train_transfer_residual_head import (
                    build_transfer_residual_features,
                    predict_transfer_residual,
                )

                with tr_head_p.open("rb") as f_th:
                    tr_art = pickle.load(f_th)
                p_cop_g = np.load(pcop_p)
                La_g = np.load(tmp_root / f"{gen_h}_tr_La.npy")
                Lb_g = np.load(tmp_root / f"{gen_h}_tr_Lb.npy")
                u_r = tr_data["u_row"]
                v_r = tr_data["v_row"]
                g_pmf_np = npz_kwargs[f"{gen_h}_pmf"].astype(np.float64)
                g_pcan_np = npz_kwargs[f"{gen_h}_pcan"].astype(np.float64)
                X_tr_live = build_transfer_residual_features(
                    p_copula=p_cop_g,
                    pmf_a=g_pmf_np[u_r],
                    pcan_a=g_pcan_np[u_r],
                    L_a=La_g,
                    pmf_b=g_pmf_np[v_r],
                    pcan_b=g_pcan_np[v_r],
                    L_b=Lb_g,
                    sched_buf_min=tr_data["sched_buf"],
                    min_tr_min=tr_data["min_tr"],
                    is_fv_a=tr_data["is_fv_a"],
                    is_fv_b=tr_data["is_fv_b"],
                    h_lead_a=h_lead[u_r],
                    h_lead_b=h_lead[v_r],
                    obs_up_a=has_obs_up[u_r],
                    obs_up_b=has_obs_up[v_r],
                    tod_hour=tod_min[u_r] / 60.0,
                )
                p_tr_head = predict_transfer_residual(tr_art, X_tr_live, p_cop_g)
                yt_all = tr_data["caught"].astype(np.int64)
                is_fa = tr_data["is_fv_a"] >= 0.5
                is_fb = tr_data["is_fv_b"] >= 0.5
                tr_sl = {
                    "overall": np.ones(len(yt_all), dtype=bool),
                    "FV->FV": is_fa & is_fb,
                    "FV->RV": is_fa & (~is_fb),
                    "RV->FV": (~is_fa) & is_fb,
                    "RV->RV": (~is_fa) & (~is_fb),
                }
                rep_j = json.loads(out_path.read_text(encoding="utf-8"))
                head_map: dict[str, Any] = {}
                for s_nm, s_m in tr_sl.items():
                    nt = int(np.sum(s_m))
                    if nt == 0:
                        head_map[s_nm] = {"n": 0}
                        continue
                    yt = yt_all[s_m]
                    pt = p_tr_head[s_m]
                    auc_t = _fast_roc_auc(yt, pt)
                    head_map[s_nm] = {
                        "n": nt,
                        "caught_rate": round(float(np.mean(yt)), 5),
                        "mean_pred_caught": round(float(np.mean(pt)), 5),
                        "brier": round(float(np.mean((pt - yt) ** 2)), 6),
                        "auc": round(auc_t, 5) if auc_t is not None else None,
                        "ece": round(_ece_10bin(yt, pt), 5),
                    }
                rep_j.setdefault("transfers", {})[f"{gen_h}_tr_head"] = head_map
                out_path.write_text(json.dumps(rep_j, indent=2), encoding="utf-8")
                print(f"[vault] {gen_h}_tr_head live transfers: overall={head_map['overall']}", flush=True)
        _print_summary(out_path)
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
