"""Phase 0.5 Spike 3: journey_uid Dec 19 Rollover & Fluegelung/Short-Turn Audit.

Strictly READ-ONLY against data/live/eval_audit.sqlite (SQLite URI mode=ro).
Evaluates:
  1. eval_audit.sqlite schema, date coverage, and Dec 19/20 rollover telemetry.
  2. Raw GTFS trip_id / stop_id / EVA stability across latest-free-20261219 rollover.
  3. Identity scheme comparison (raw trip_id vs Naive v1 round_to_2min hash vs
     Proposed v2 journey_uid with numeric +/-120s range match) across:
     - real Dec 19/20 rollover (eval_audit pre-rollover legs vs latest-free-20261219)
     - full-feed active schedule on 2026-12-20 (Sun) and 2026-12-21 (Mon)
  4. Real Fluegelung (wing-train split/merge), FV<->RV overlap, short-turns,
     partial cancellations, and midnight/DST edge cases.
  5. stop_clusters chaining risk: naive transitive union-find vs distance-bounded
     star/complete-linkage clustering (<=150m rail-rail) on GTFS stops.txt and stations.csv.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import sqlite3
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/manu/development/w69b/resilient-transit-router")
EVAL_DB_PATH = REPO_ROOT / "data/live/eval_audit.sqlite"
FV_ZIP = REPO_ROOT / "data/raw/fv_free.zip"
RV_ZIP = REPO_ROOT / "data/raw/rv_free.zip"
STATIONS_CSV = REPO_ROOT / "data/raw/stations.csv"
OUT_JSON = REPO_ROOT / "data/processed/phase05_spikes/journey_uid_audit.json"

ROLLOVER_FRAME_ID = 1657  # First frame after engine switched to latest-free-20261219 (2026-12-20 10:17:11)
EARTH_R_M = 6_371_000.0
DOW_COLS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def open_ro(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON;")
    return conn


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    rlat1, rlat2 = math.radians(lat1), math.radians(lat2)
    dlat = rlat2 - rlat1
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2.0) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_R_M * math.asin(min(1.0, math.sqrt(a)))


def parse_gtfs_time_sec(s: str) -> int | None:
    s = s.strip()
    if not s:
        return None
    parts = s.split(":")
    if len(parts) != 3:
        return None
    try:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except ValueError:
        return None


def norm_station_name(name: str | None) -> str:
    if not name:
        return ""
    s = name.strip().lower()
    s = s.replace("ß", "ss")
    s = re.sub(r"^(s\+u|s|u)\s+", "", s)
    s = s.replace("hauptbahnhof", "hbf")
    s = s.replace(" (main)", "")
    s = s.replace("(main)", "")
    s = s.replace(" am main", "")
    s = re.sub(r"\s*\(\s*", "(", s)
    s = re.sub(r"\s*\)\s*", ")", s)
    s = re.sub(r"\s*,\s*", ",", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def norm_line_token(route_short: str | None, train_cat: str | None = None) -> str:
    raw = (route_short or train_cat or "").strip().upper()
    raw = re.sub(r"\s+", "", raw)
    return raw


def infer_service_class(feed: str, route_short: str | None, train_cat: str | None = None) -> str:
    cat = (train_cat or "").strip().upper()
    if cat:
        return cat
    rs = (route_short or "").strip().upper()
    m = re.match(r"^([A-ZÄÖÜ]+)", rs)
    if m:
        return m.group(1)
    return "FV" if feed == "fv" else "RV"


def round_to_2min_sec(sec: int) -> int:
    # Standard nearest 120s bucket (round half to even in Python; integer half-up check also informative)
    return int(round(sec / 120.0)) * 120


def round_to_2min_floor_sec(sec: int) -> int:
    return (sec // 120) * 120


def sha16(parts: tuple[str, ...]) -> str:
    payload = "|".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


@dataclass
class GtfsTrip:
    feed: str
    trip_id: str
    route_id: str
    service_id: str
    agency_id: str
    agency_name: str
    route_short: str
    route_type: str
    origin_stop_id: str
    dest_stop_id: str
    origin_parent: str
    dest_parent: str
    origin_name: str
    dest_name: str
    origin_dep_sec: int
    dest_arr_sec: int
    origin_lat: float | None
    origin_lon: float | None
    dest_lat: float | None
    dest_lon: float | None
    stop_seq: list[tuple[int, str, str, int, int]]  # (seq, stop_id, parent_id, arr_sec, dep_sec)


class StopClusterer:
    """Deterministic distance-bounded star clustering (<=150m rail-rail) over GTFS stops."""

    def __init__(self, stops: dict[str, dict[str, Any]], radius_m: float = 150.0) -> None:
        self.stops = stops
        self.radius_m = radius_m
        self.stop_to_cluster: dict[str, str] = {}
        self.cluster_centers: dict[str, tuple[float, float]] = {}
        self.cluster_names: dict[str, str] = {}
        self._build()

    def _build(self) -> None:
        # Sort by stop_id for determinism; prefer parent stations (location_type=='1') first.
        items = sorted(
            self.stops.values(),
            key=lambda s: (0 if s.get("location_type") == "1" else 1, s["stop_name"], s["stop_id"]),
        )
        grid_deg = self.radius_m / 111_000.0 * 1.6
        grid: dict[tuple[int, int], list[str]] = defaultdict(list)

        for s in items:
            sid = s["stop_id"]
            lat, lon = s["lat"], s["lon"]
            if lat is None or lon is None:
                self.stop_to_cluster[sid] = f"name:{norm_station_name(s['stop_name'])}"
                continue
            gx = int(math.floor(lat / grid_deg))
            gy = int(math.floor(lon / grid_deg))
            best_cid: str | None = None
            best_d = self.radius_m + 1e-6
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for cid in grid.get((gx + dx, gy + dy), ()):
                        clat, clon = self.cluster_centers[cid]
                        d = haversine_m(lat, lon, clat, clon)
                        if d <= self.radius_m and d < best_d:
                            best_d = d
                            best_cid = cid
            if best_cid is None:
                # Stable geo-quantized fallback label (deterministic across stop_id regen)
                cid = f"cl:{round(lat, 4):.4f}:{round(lon, 4):.4f}:{sid[:3]}"
                self.cluster_centers[cid] = (lat, lon)
                self.cluster_names[cid] = s["stop_name"]
                grid[(gx, gy)].append(cid)
                self.stop_to_cluster[sid] = cid
            else:
                self.stop_to_cluster[sid] = best_cid

    def resolve(self, stop_id: str) -> str:
        return self.stop_to_cluster.get(stop_id, f"raw:{stop_id}")


def load_feed(
    zip_path: Path,
    feed: str,
    target_dates: list[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, set[str]], dict[str, GtfsTrip], dict[str, Any]]:
    meta: dict[str, Any] = {"feed": feed, "path": str(zip_path)}
    stops: dict[str, dict[str, Any]] = {}
    agencies: dict[str, str] = {}
    routes: dict[str, dict[str, str]] = {}
    active_by_date: dict[str, set[str]] = {d: set() for d in target_dates}

    with zipfile.ZipFile(zip_path) as z:
        fi = list(csv.DictReader(io.TextIOWrapper(z.open("feed_info.txt"), "utf-8-sig")))
        meta["feed_info"] = fi[0] if fi else {}

        for r in csv.DictReader(io.TextIOWrapper(z.open("agency.txt"), "utf-8-sig")):
            agencies[r["agency_id"]] = r["agency_name"]

        for r in csv.DictReader(io.TextIOWrapper(z.open("routes.txt"), "utf-8-sig")):
            routes[r["route_id"]] = r

        for r in csv.DictReader(io.TextIOWrapper(z.open("stops.txt"), "utf-8-sig")):
            lat = float(r["stop_lat"]) if r.get("stop_lat") else None
            lon = float(r["stop_lon"]) if r.get("stop_lon") else None
            stops[r["stop_id"]] = {
                "stop_id": r["stop_id"],
                "stop_name": r["stop_name"],
                "parent_station": r.get("parent_station") or "",
                "location_type": r.get("location_type") or "",
                "lat": lat,
                "lon": lon,
            }

        # calendar.txt
        cal_min, cal_max = "99999999", "00000000"
        cal_services: dict[str, set[str]] = {d: set() for d in target_dates}
        for r in csv.DictReader(io.TextIOWrapper(z.open("calendar.txt"), "utf-8-sig")):
            sdate, edate = r["start_date"], r["end_date"]
            cal_min = min(cal_min, sdate)
            cal_max = max(cal_max, edate)
            for d in target_dates:
                if sdate <= d <= edate:
                    dt = datetime.strptime(d, "%Y%m%d")
                    if r[DOW_COLS[dt.weekday()]] == "1":
                        cal_services[d].add(r["service_id"])

        for r in csv.DictReader(io.TextIOWrapper(z.open("calendar_dates.txt"), "utf-8-sig")):
            d = r["date"]
            if d in cal_services:
                if r["exception_type"] == "1":
                    cal_services[d].add(r["service_id"])
                elif r["exception_type"] == "2":
                    cal_services[d].discard(r["service_id"])

        meta["calendar_range"] = [cal_min, cal_max]
        meta["n_agencies"] = len(agencies)
        meta["n_routes"] = len(routes)
        meta["n_stops"] = len(stops)

        raw_trips: dict[str, dict[str, str]] = {}
        for r in csv.DictReader(io.TextIOWrapper(z.open("trips.txt"), "utf-8-sig")):
            tid = r["trip_id"]
            raw_trips[tid] = r
            for d in target_dates:
                if r["service_id"] in cal_services[d]:
                    active_by_date[d].add(tid)

        meta["n_trips_total"] = len(raw_trips)
        meta["active_trips_by_date"] = {d: len(v) for d, v in active_by_date.items()}

        # Parse stop_times only for trips active on at least one target_date (still scan all for counts)
        needed = set().union(*active_by_date.values())
        st_by_trip: dict[str, list[tuple[int, str, str, int, int]]] = defaultdict(list)
        n_stop_times = 0
        n_dep_ge_24h = 0
        n_dep_ge_26h = 0
        for r in csv.DictReader(io.TextIOWrapper(z.open("stop_times.txt"), "utf-8-sig")):
            n_stop_times += 1
            dep_s = parse_gtfs_time_sec(r["departure_time"])
            arr_s = parse_gtfs_time_sec(r["arrival_time"])
            if dep_s is not None and dep_s >= 86400:
                n_dep_ge_24h += 1
            if dep_s is not None and dep_s >= 93600:
                n_dep_ge_26h += 1
            tid = r["trip_id"]
            if tid in needed and dep_s is not None and arr_s is not None:
                sid = r["stop_id"]
                st_info = stops.get(sid, {})
                parent = st_info.get("parent_station") or sid
                st_by_trip[tid].append((int(r["stop_sequence"]), sid, parent, arr_s, dep_s))

        meta["n_stop_times"] = n_stop_times
        meta["n_dep_ge_24h"] = n_dep_ge_24h
        meta["n_dep_ge_26h"] = n_dep_ge_26h

    trips: dict[str, GtfsTrip] = {}
    for tid in needed:
        seq = st_by_trip.get(tid)
        if not seq or len(seq) < 2:
            continue
        seq.sort(key=lambda x: x[0])
        rt_row = raw_trips[tid]
        rt = routes.get(rt_row["route_id"], {})
        ag_id = rt.get("agency_id", "")
        o_sid, o_par, _, o_dep = seq[0][1], seq[0][2], seq[0][3], seq[0][4]
        d_sid, d_par, d_arr, _ = seq[-1][1], seq[-1][2], seq[-1][3], seq[-1][4]
        o_st = stops.get(o_par) or stops.get(o_sid) or {}
        d_st = stops.get(d_par) or stops.get(d_sid) or {}
        trips[tid] = GtfsTrip(
            feed=feed,
            trip_id=tid,
            route_id=rt_row["route_id"],
            service_id=rt_row["service_id"],
            agency_id=ag_id,
            agency_name=agencies.get(ag_id, ""),
            route_short=rt.get("route_short_name", ""),
            route_type=rt.get("route_type", "2"),
            origin_stop_id=o_sid,
            dest_stop_id=d_sid,
            origin_parent=o_par,
            dest_parent=d_par,
            origin_name=o_st.get("stop_name", ""),
            dest_name=d_st.get("stop_name", ""),
            origin_dep_sec=o_dep,
            dest_arr_sec=d_arr,
            origin_lat=o_st.get("lat"),
            origin_lon=o_st.get("lon"),
            dest_lat=d_st.get("lat"),
            dest_lon=d_st.get("lon"),
            stop_seq=seq,
        )

    return stops, active_by_date, trips, meta


def audit_eval_db(conn: sqlite3.Connection) -> dict[str, Any]:
    tables = [
        "frames",
        "itinerary_snapshots",
        "leg_snapshots",
        "transfer_snapshots",
        "settled_leg_outcomes",
        "settled_itinerary_outcomes",
        "tracked_queries",
        "tracked_itineraries",
        "collector_runs",
    ]
    row_counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}

    date_cov = []
    for r in conn.execute("""
        SELECT service_date, COALESCE(frame_split, 0) AS fs, COUNT(*),
               datetime(MIN(captured_ts), 'unixepoch', 'localtime'),
               datetime(MAX(captured_ts), 'unixepoch', 'localtime'),
               ROUND(AVG(eng_matched_trips), 1),
               MIN(eng_matched_trips), MAX(eng_matched_trips)
        FROM frames
        GROUP BY service_date, fs
        ORDER BY service_date, fs
    """):
        date_cov.append(
            {
                "service_date": r[0],
                "frame_split": r[1],
                "frames": r[2],
                "min_local_ts": r[3],
                "max_local_ts": r[4],
                "avg_eng_matched_trips": r[5],
                "min_eng_matched_trips": r[6],
                "max_eng_matched_trips": r[7],
            }
        )

    rollover_frames = []
    for r in conn.execute("""
        SELECT frame_id, run_id, datetime(captured_ts, 'unixepoch', 'localtime'),
               service_date, COALESCE(frame_split, 0), pb_trip_updates, eng_matched_trips,
               (SELECT COUNT(*) FROM leg_snapshots l WHERE l.frame_id = frames.frame_id) AS n_legs
        FROM frames
        WHERE frame_id BETWEEN 1650 AND 1664
        ORDER BY frame_id
    """):
        rollover_frames.append(
            {
                "frame_id": r[0],
                "run_id": r[1],
                "captured_local": r[2],
                "service_date": r[3],
                "frame_split": r[4],
                "pb_trip_updates": r[5],
                "eng_matched_trips": r[6],
                "n_legs": r[7],
            }
        )

    hourly_curve = []
    for r in conn.execute("""
        SELECT service_date, strftime('%H', captured_ts, 'unixepoch', 'localtime') AS hh,
               COUNT(*), ROUND(AVG(pb_trip_updates), 0), ROUND(AVG(eng_matched_trips), 0),
               MIN(eng_matched_trips), MAX(eng_matched_trips)
        FROM frames
        WHERE COALESCE(frame_split, 0) = 0
          AND ((service_date = '2026-12-19' AND strftime('%H', captured_ts, 'unixepoch', 'localtime') >= '21')
               OR (service_date = '2026-12-20' AND strftime('%H', captured_ts, 'unixepoch', 'localtime') <= '13'))
        GROUP BY service_date, hh
        ORDER BY service_date, hh
    """):
        hourly_curve.append(
            {
                "service_date": r[0],
                "hour_local": r[1],
                "frames": r[2],
                "avg_pb_trip_updates": r[3],
                "avg_eng_matched_trips": r[4],
                "min_eng_matched_trips": r[5],
                "max_eng_matched_trips": r[6],
            }
        )

    settled_tiers = {}
    for r in conn.execute("""
        SELECT service_date, tier, COUNT(*), COUNT(DISTINCT trip_id)
        FROM settled_leg_outcomes
        GROUP BY service_date, tier
        ORDER BY service_date, tier
    """):
        settled_tiers.setdefault(r[0], {})[r[1]] = {"rows": r[2], "distinct_trips": r[3]}

    midnight_and_cancel = conn.execute("""
        SELECT COUNT(*),
               SUM(COALESCE(crosses_midnight, 0)),
               SUM(CASE WHEN dep_min >= 1440 THEN 1 ELSE 0 END),
               SUM(CASE WHEN arr_min < dep_min THEN 1 ELSE 0 END),
               SUM(COALESCE(raw_pb_trip_canceled, 0)),
               SUM(COALESCE(raw_pb_all_stops_skipped, 0)),
               SUM(COALESCE(raw_pb_board_stop_skipped, 0)),
               SUM(COALESCE(raw_pb_alight_stop_skipped, 0)),
               SUM(COALESCE(ob_dep_canceled, 0)),
               SUM(COALESCE(ob_arr_canceled, 0))
        FROM leg_snapshots
    """).fetchone()

    schema_cols = {}
    for t in ("frames", "itinerary_snapshots", "leg_snapshots", "settled_leg_outcomes"):
        schema_cols[t] = [r[1] for r in conn.execute(f"PRAGMA table_info({t})")]

    return {
        "row_counts": row_counts,
        "schema_columns": schema_cols,
        "date_coverage": date_cov,
        "rollover_hourly_curve": hourly_curve,
        "rollover_boundary_frames": rollover_frames,
        "settled_leg_tiers_by_date": settled_tiers,
        "leg_snapshot_flags": {
            "total_rows": midnight_and_cancel[0],
            "crosses_midnight": midnight_and_cancel[1],
            "dep_min_ge_1440": midnight_and_cancel[2],
            "arr_min_lt_dep_min": midnight_and_cancel[3],
            "raw_pb_trip_canceled": midnight_and_cancel[4],
            "raw_pb_all_stops_skipped": midnight_and_cancel[5],
            "raw_pb_board_stop_skipped": midnight_and_cancel[6],
            "raw_pb_alight_stop_skipped": midnight_and_cancel[7],
            "ob_dep_canceled": midnight_and_cancel[8],
            "ob_arr_canceled": midnight_and_cancel[9],
            "board_skipped_only_partial": midnight_and_cancel[6] - midnight_and_cancel[5],
            "alight_skipped_only_partial": midnight_and_cancel[7] - midnight_and_cancel[5],
        },
    }


def audit_id_stability(
    conn: sqlite3.Connection,
    fv_trips: dict[str, GtfsTrip],
    rv_trips: dict[str, GtfsTrip],
    all_stops: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    # Check raw trip_id survival & silent aliasing across latest-free-20261219
    cohorts = [
        ("2026-12-17", "f.service_date='2026-12-17'"),
        ("2026-12-18", "f.service_date='2026-12-18'"),
        ("2026-12-19", "f.service_date='2026-12-19'"),
        ("2026-12-20_pre_1657", f"f.service_date='2026-12-20' AND f.frame_id < {ROLLOVER_FRAME_ID}"),
        ("2026-12-20_frame_1657", f"f.frame_id = {ROLLOVER_FRAME_ID}"),
        ("2026-12-20_post_1657", f"f.service_date='2026-12-20' AND f.frame_id > {ROLLOVER_FRAME_ID}"),
        ("2026-12-21", "f.service_date='2026-12-21'"),
    ]
    raw_trip_survival = {}
    for label, where in cohorts:
        rows = conn.execute(f"""
            SELECT DISTINCT l.trip_id, l.raw_trip_id, l.route_short, l.train_cat
            FROM leg_snapshots l JOIN frames f ON l.frame_id = f.frame_id
            WHERE {where} AND COALESCE(f.frame_split, 0) = 0
        """).fetchall()
        # Collapse by trip_id (keep first route_short)
        by_tid: dict[str, tuple[str, str, str]] = {}
        for tid, raw, rs, cat in rows:
            by_tid.setdefault(tid, (raw, rs or "", cat or ""))
        n_total = len(by_tid)
        n_id_exists = 0
        n_true_same_line = 0
        n_false_alias = 0
        alias_examples = []
        for tid, (raw, rs, _cat) in by_tid.items():
            pool = fv_trips if tid.startswith("fv:") else rv_trips
            if raw in pool:
                n_id_exists += 1
                new_rs = pool[raw].route_short
                if norm_line_token(rs) == norm_line_token(new_rs):
                    n_true_same_line += 1
                else:
                    n_false_alias += 1
                    if len(alias_examples) < 5:
                        alias_examples.append(
                            {
                                "trip_id": tid,
                                "pre_or_obs_line": rs,
                                "zip_20261219_line": new_rs,
                                "zip_20261219_od": f"{pool[raw].origin_name} -> {pool[raw].dest_name}",
                            }
                        )
        raw_trip_survival[label] = {
            "distinct_trips": n_total,
            "raw_id_exists_in_20261219_zip": n_id_exists,
            "raw_id_exists_pct": round(100.0 * n_id_exists / max(1, n_total), 2),
            "true_same_line_match": n_true_same_line,
            "true_same_line_pct": round(100.0 * n_true_same_line / max(1, n_total), 2),
            "silent_false_alias": n_false_alias,
            "alias_examples": alias_examples,
        }

    # Note: fv_trips / rv_trips only loaded active 2026-12-19..21; verify total IDs in zip too
    fv_all_routes: dict[str, str] = {}
    rv_all_routes: dict[str, str] = {}
    for zp, dest_map in ((FV_ZIP, fv_all_routes), (RV_ZIP, rv_all_routes)):
        with zipfile.ZipFile(zp) as z:
            rmap = {
                r["route_id"]: r["route_short_name"]
                for r in csv.DictReader(io.TextIOWrapper(z.open("routes.txt"), "utf-8-sig"))
            }
            for r in csv.DictReader(io.TextIOWrapper(z.open("trips.txt"), "utf-8-sig")):
                dest_map[r["trip_id"]] = rmap.get(r["route_id"], "")

    # Re-evaluate raw trip_id survival against FULL zip trips.txt (not just active dates)
    full_zip_trip_survival = {}
    for label, where in cohorts:
        rows = conn.execute(f"""
            SELECT DISTINCT l.trip_id, l.raw_trip_id, l.route_short, l.train_cat, l.from_name, l.to_name
            FROM leg_snapshots l JOIN frames f ON l.frame_id = f.frame_id
            WHERE {where} AND COALESCE(f.frame_split, 0) = 0
        """).fetchall()
        by_tid: dict[str, tuple[str, str, str, str, str]] = {}
        for tid, raw, rs, cat, fn, tn in rows:
            by_tid.setdefault(tid, (raw, rs or "", cat or "", fn or "", tn or ""))
        n_total = len(by_tid)
        n_exists = n_same_line = n_alias = 0
        samples = []
        for tid, (raw, rs, _cat, fn, tn) in by_tid.items():
            pool = fv_all_routes if tid.startswith("fv:") else rv_all_routes
            if raw in pool:
                n_exists += 1
                zrs = pool[raw]
                if norm_line_token(rs) == norm_line_token(zrs):
                    n_same_line += 1
                else:
                    n_alias += 1
                    if len(samples) < 6:
                        samples.append(f"{tid}: obs='{rs}' ({fn}->{tn}) vs zip20261219='{zrs}'")
        full_zip_trip_survival[label] = {
            "distinct_trips": n_total,
            "id_exists_in_full_zip": n_exists,
            "id_exists_pct": round(100.0 * n_exists / max(1, n_total), 2),
            "same_line_match": n_same_line,
            "same_line_pct": round(100.0 * n_same_line / max(1, n_total), 2),
            "silent_false_alias": n_alias,
            "alias_examples": samples,
        }

    # Stop ID survival vs full zip stops.txt
    pre_stops = conn.execute(f"""
        SELECT DISTINCT l.from_id, l.from_name, l.board_child_id, l.board_eva
        FROM leg_snapshots l JOIN frames f ON l.frame_id = f.frame_id
        WHERE f.service_date = '2026-12-19' AND f.frame_id < {ROLLOVER_FRAME_ID}
          AND COALESCE(f.frame_split, 0) = 0
    """).fetchall()
    n_p = len(pre_stops)
    fid_exists = sum(1 for fid, _, _, _ in pre_stops if fid in all_stops)
    fid_same_name = sum(
        1
        for fid, fn, _, _ in pre_stops
        if fid in all_stops and norm_station_name(all_stops[fid]["stop_name"]) == norm_station_name(fn)
    )
    cid_exists = sum(1 for _, _, cid, _ in pre_stops if cid and cid in all_stops)
    cid_same_name = sum(
        1
        for _, fn, cid, _ in pre_stops
        if cid and cid in all_stops and norm_station_name(all_stops[cid]["stop_name"]) == norm_station_name(fn)
    )

    # Pre vs post eval_audit shared station names: from_id vs board_eva stability
    pre_st = conn.execute(f"""
        SELECT DISTINCT from_id, from_name, board_eva
        FROM leg_snapshots l JOIN frames f ON l.frame_id = f.frame_id
        WHERE f.frame_id < {ROLLOVER_FRAME_ID} AND COALESCE(f.frame_split, 0) = 0
    """).fetchall()
    post_st = conn.execute(f"""
        SELECT DISTINCT from_id, from_name, board_eva
        FROM leg_snapshots l JOIN frames f ON l.frame_id = f.frame_id
        WHERE f.frame_id >= {ROLLOVER_FRAME_ID} AND COALESCE(f.frame_split, 0) = 0
    """).fetchall()
    pre_by_name: dict[str, set[tuple[str, str | None]]] = defaultdict(set)
    post_by_name: dict[str, set[tuple[str, str | None]]] = defaultdict(set)
    for fid, fn, eva in pre_st:
        if fn:
            pre_by_name[fn].add((fid, eva))
    for fid, fn, eva in post_st:
        if fn:
            post_by_name[fn].add((fid, eva))
    shared_names = sorted(set(pre_by_name) & set(post_by_name))
    same_fid = 0
    eva_overlap = 0
    eva_exact_set = 0
    eva_drifts = []
    for nm in shared_names:
        pf = {x[0] for x in pre_by_name[nm]}
        qf = {x[0] for x in post_by_name[nm]}
        if pf & qf:
            same_fid += 1
        pe = {x[1] for x in pre_by_name[nm] if x[1]}
        qe = {x[1] for x in post_by_name[nm] if x[1]}
        if pe & qe:
            eva_overlap += 1
        if pe == qe and pe:
            eva_exact_set += 1
        else:
            eva_drifts.append({"station": nm, "pre_evas": sorted(pe), "post_evas": sorted(qe)})

    return {
        "raw_trip_id_survival_active_dates": raw_trip_survival,
        "raw_trip_id_survival_full_zip": full_zip_trip_survival,
        "stop_id_survival_2026_12_19_vs_zip": {
            "distinct_pre_stops": n_p,
            "from_id_exists_in_zip": fid_exists,
            "from_id_exists_pct": round(100.0 * fid_exists / max(1, n_p), 2),
            "from_id_same_station_name": fid_same_name,
            "from_id_same_name_pct": round(100.0 * fid_same_name / max(1, n_p), 2),
            "board_child_id_exists_in_zip": cid_exists,
            "board_child_id_exists_pct": round(100.0 * cid_exists / max(1, n_p), 2),
            "board_child_id_same_station_name": cid_same_name,
            "board_child_id_same_name_pct": round(100.0 * cid_same_name / max(1, n_p), 2),
        },
        "eval_audit_shared_stations_pre_vs_post": {
            "shared_station_names": len(shared_names),
            "same_from_id": same_fid,
            "same_from_id_pct": round(100.0 * same_fid / max(1, len(shared_names)), 2),
            "eva_has_overlap": eva_overlap,
            "eva_overlap_pct": round(100.0 * eva_overlap / max(1, len(shared_names)), 2),
            "eva_exact_set_match": eva_exact_set,
            "eva_exact_set_pct": round(100.0 * eva_exact_set / max(1, len(shared_names)), 2),
            "eva_drift_examples": eva_drifts[:15],
            "eva_drift_count": len(eva_drifts),
        },
    }


def _strip_synthetic_suffix(name: str) -> str:
    # Handle engine synthetic platform suffixes like "München Hbf (Gl.27-36)"
    s = re.sub(r"\s*\(gl\.[^)]*\)\s*$", "", name, flags=re.IGNORECASE)
    return s


def build_stop_name_to_cluster(
    all_stops: dict[str, dict[str, Any]], clusterer: StopClusterer
) -> dict[str, set[str]]:
    m: dict[str, set[str]] = defaultdict(set)
    for sid, s in all_stops.items():
        cid = clusterer.resolve(sid)
        nm = norm_station_name(s["stop_name"])
        if nm:
            m[nm].add(cid)
        nm_base = norm_station_name(_strip_synthetic_suffix(s["stop_name"]))
        if nm_base:
            m[nm_base].add(cid)
        # Also map "(oben)" / "(tief)" stripped base for Berlin Hbf etc.
        nm_lvl = re.sub(r"\s*\((oben|tief)\)\s*$", "", nm_base)
        if nm_lvl:
            m[nm_lvl].add(cid)
    return m


def build_eva_to_clusters(
    clusterer: StopClusterer, radius_m: float = 300.0
) -> dict[str, set[str]]:
    """Map EVA/UIC codes via stations.csv coordinates to nearest GTFS stop clusters."""
    eva_coords: dict[str, list[tuple[float, float]]] = defaultdict(list)
    with STATIONS_CSV.open("r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f, delimiter=";"):
            lat_s, lon_s = row.get("latitude", ""), row.get("longitude", "")
            if not lat_s or not lon_s:
                continue
            try:
                lat, lon = float(lat_s), float(lon_s)
            except ValueError:
                continue
            for col in ("uic", "db_id"):
                code = (row.get(col) or "").strip()
                if code:
                    eva_coords[code].append((lat, lon))

    # Build spatial grid over cluster centers
    grid_deg = radius_m / 111_000.0 * 1.6
    grid: dict[tuple[int, int], list[str]] = defaultdict(list)
    for cid, (clat, clon) in clusterer.cluster_centers.items():
        grid[(int(math.floor(clat / grid_deg)), int(math.floor(clon / grid_deg)))].append(cid)

    out: dict[str, set[str]] = defaultdict(set)
    for code, coords in eva_coords.items():
        for lat, lon in coords:
            gx = int(math.floor(lat / grid_deg))
            gy = int(math.floor(lon / grid_deg))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for cid in grid.get((gx + dx, gy + dy), ()):
                        clat, clon = clusterer.cluster_centers[cid]
                        if haversine_m(lat, lon, clat, clon) <= radius_m:
                            out[code].add(cid)
    return out


def evaluate_rollover_cohort(
    conn: sqlite3.Connection,
    label: str,
    sql_where: str,
    service_date_yyyymmdd: str,
    fv_trips: dict[str, GtfsTrip],
    rv_trips: dict[str, GtfsTrip],
    fv_active: set[str],
    rv_active: set[str],
    clusterer: StopClusterer,
    name_to_clusters: dict[str, set[str]],
    eva_to_clusters: dict[str, set[str]],
    all_stops: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    # Pull one canonical routed leg per distinct observed pre-rollover trip_id
    # (prefer earliest frame, first leg_idx, avoiding synthetic ::tief ambiguity by keeping raw names)
    rows = conn.execute(f"""
        SELECT l.trip_id, l.raw_trip_id, l.route_short, l.train_cat, l.is_long_distance,
               l.from_id, l.to_id, l.from_name, l.to_name, l.board_eva, l.alight_eva,
               l.dep_min, l.arr_min, l.board_pos, l.alight_pos, l.crosses_midnight,
               l.raw_pb_all_stops_skipped, l.raw_pb_board_stop_skipped, l.raw_pb_alight_stop_skipped
        FROM leg_snapshots l JOIN frames f ON l.frame_id = f.frame_id
        WHERE {sql_where} AND COALESCE(f.frame_split, 0) = 0
        ORDER BY l.observed_ts ASC, l.leg_idx ASC
    """).fetchall()

    trips_obs: dict[str, tuple[Any, ...]] = {}
    for r in rows:
        trips_obs.setdefault(r[0], r)

    # Helpers to map observed station name + EVA -> candidate clusters (geo-EVA first, name fallback)
    def resolve_obs_clusters(name: str | None, eva: str | None) -> set[str]:
        out: set[str] = set()
        if eva:
            out |= eva_to_clusters.get(eva.strip(), set())
        if name:
            n1 = norm_station_name(name)
            out |= name_to_clusters.get(n1, set())
            n2 = norm_station_name(_strip_synthetic_suffix(name))
            out |= name_to_clusters.get(n2, set())
            n3 = re.sub(r"\((oben|tief)\)$", "", n2).strip()
            out |= name_to_clusters.get(n3, set())
        return out

    # Index active 20261219 trips by (feed, norm_line)
    by_feed_line: dict[tuple[str, str], list[tuple[GtfsTrip, dict[str, list[tuple[int, int]]]]]] = defaultdict(list)
    by_feed_pair: dict[tuple[str, str, str], list[tuple[GtfsTrip, int, int]]] = defaultdict(list)
    by_feed_raw_id: dict[tuple[str, str], GtfsTrip] = {}

    for feed, tdict, active in (("fv", fv_trips, fv_active), ("rv", rv_trips, rv_active)):
        for tid in active:
            t = tdict.get(tid)
            if not t:
                continue
            by_feed_raw_id[(feed, tid)] = t
            line = norm_line_token(t.route_short)
            cl_stops: dict[str, list[tuple[int, int]]] = defaultdict(list)
            for sq, _sid, par, _arr_s, dep_s in t.stop_seq:
                cid = clusterer.resolve(par)
                cl_stops[cid].append((sq, dep_s))
            by_feed_line[(feed, line)].append((t, cl_stops))

    # Fast index: (feed, from_cluster, to_cluster) -> list of (trip, board_dep_sec, alight_arr_sec)
    needed_clusters: set[str] = set()
    for r in trips_obs.values():
        needed_clusters |= resolve_obs_clusters(r[7], r[9])
        needed_clusters |= resolve_obs_clusters(r[8], r[10])

    for feed, tdict, active in (("fv", fv_trips, fv_active), ("rv", rv_trips, rv_active)):
        for tid in active:
            t = tdict.get(tid)
            if not t:
                continue
            hits: list[tuple[str, int, int, int]] = []  # (cluster, seq, arr_s, dep_s)
            for sq, sid, par, arr_s, dep_s in t.stop_seq:
                cid = clusterer.resolve(par)
                if cid in needed_clusters:
                    hits.append((cid, sq, arr_s, dep_s))
            for i in range(len(hits)):
                c1, s1, _, dep1 = hits[i]
                for j in range(i + 1, len(hits)):
                    c2, s2, arr2, _ = hits[j]
                    if c1 != c2:
                        by_feed_pair[(feed, c1, c2)].append((t, dep1, arr2))

    # Evaluate schemes
    n_total = len(trips_obs)
    baseline_true = 0
    baseline_alias = 0
    v1_raw_stop_match = 0
    v1_cluster_round2_match = 0
    v1_cluster_round2_collisions = 0
    v1_bucket_edge_flips = 0
    v2_exact_120_match = 0
    v2_unique_120_match = 0
    v2_collisions_120 = 0
    v2_match_by_tol = {60: 0, 120: 0, 180: 0, 300: 0}
    v2_match_relax_line = 0  # matched on stop pair + dep_sec<=120 even if line differed

    delta_dep_min_hist: Counter[int] = Counter()
    unmatched_reasons: Counter[str] = Counter()
    unmatched_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for tid, r in trips_obs.items():
        (
            _tid, raw_tid, rshort, tcat, is_ld,
            from_id, to_id, from_name, to_name,
            board_eva, alight_eva, dep_min, arr_min,
            board_pos, alight_pos, crosses_mid,
            all_skip, board_skip, alight_skip,
        ) = r
        feed = "fv" if tid.startswith("fv:") else "rv"
        line = norm_line_token(rshort, tcat)
        dep_sec = int(dep_min) * 60

        # Baseline: raw trip_id
        cand_raw = by_feed_raw_id.get((feed, raw_tid))
        if cand_raw:
            if norm_line_token(cand_raw.route_short) == line:
                baseline_true += 1
            else:
                baseline_alias += 1

        # Naive v1a: raw GTFS stop_id + round_to_2min
        # Check if (from_id, to_id) even exist in zip with matching names on same line
        if from_id in all_stops and to_id in all_stops:
            f_ok = norm_station_name(all_stops[from_id]["stop_name"]) == norm_station_name(from_name)
            t_ok = norm_station_name(all_stops[to_id]["stop_name"]) == norm_station_name(to_name)
            if f_ok and t_ok:
                # Would still need line + round_to_2min match
                v1_raw_stop_match += 1

        c1_set = resolve_obs_clusters(from_name, board_eva)
        c2_set = resolve_obs_clusters(to_name, alight_eva)
        if not c1_set or not c2_set:
            unmatched_reasons["missing_cluster_resolution"] += 1
            if len(unmatched_examples["missing_cluster_resolution"]) < 5:
                unmatched_examples["missing_cluster_resolution"].append(
                    {"trip_id": tid, "line": rshort, "from": from_name, "to": to_name}
                )
            continue

        # Gather all active 20261219 trips passing through (c1 -> c2)
        pair_cands: dict[str, tuple[GtfsTrip, int, int]] = {}
        for c1 in c1_set:
            for c2 in c2_set:
                for t, d1, a2 in by_feed_pair.get((feed, c1, c2), ()):
                    prev = pair_cands.get(t.trip_id)
                    if prev is None or abs(d1 - dep_sec) < abs(prev[1] - dep_sec):
                        pair_cands[t.trip_id] = (t, d1, a2)

        # Also check +/-1440 min wrap if dep_min >= 1440
        dep_targets = [dep_sec]
        if dep_sec >= 86400:
            dep_targets.append(dep_sec - 86400)

        def best_diff(d_cand: int) -> int:
            return min(abs(d_cand - tgt) for tgt in dep_targets)

        same_line_cands = [
            (t, d1, a2, best_diff(d1))
            for t, d1, a2 in pair_cands.values()
            if norm_line_token(t.route_short) == line
        ]
        same_line_cands.sort(key=lambda x: x[3])

        # Also check exact pair + time match with different line
        diff_line_close = [
            (t, d1, a2, best_diff(d1))
            for t, d1, a2 in pair_cands.values()
            if norm_line_token(t.route_short) != line and best_diff(d1) <= 120
        ]

        # v1b: cluster + round_to_2min
        v1b_hits = [
            x for x in same_line_cands
            if any(round_to_2min_sec(x[1]) == round_to_2min_sec(tgt) for tgt in dep_targets)
        ]
        if v1b_hits:
            v1_cluster_round2_match += 1
            if len(v1b_hits) > 1:
                v1_cluster_round2_collisions += 1

        # v2 tolerances
        for tol in (60, 120, 180, 300):
            if any(x[3] <= tol for x in same_line_cands):
                v2_match_by_tol[tol] += 1

        v2_hits = [x for x in same_line_cands if x[3] <= 120]
        if v2_hits:
            v2_exact_120_match += 1
            if len(v2_hits) == 1:
                v2_unique_120_match += 1
            else:
                v2_collisions_120 += 1
            # Bucket edge flip: matched within +/-120s (in fact <=60s schedule shift) but FAILED round_to_2min!
            if not v1b_hits:
                v1_bucket_edge_flips += 1
            best_signed_min = int(round((v2_hits[0][1] - dep_sec) / 60.0))
            delta_dep_min_hist[best_signed_min] += 1
            if diff_line_close or v2_hits:
                v2_match_relax_line += 1
            continue

        if diff_line_close:
            v2_match_relax_line += 1
            unmatched_reasons["changed_line_or_route_short"] += 1
            if len(unmatched_examples["changed_line_or_route_short"]) < 6:
                dt, d1, _a2, _diff = sorted(diff_line_close, key=lambda x: x[3])[0]
                unmatched_examples["changed_line_or_route_short"].append(
                    {
                        "trip_id": tid,
                        "obs_line": rshort,
                        "zip_line": dt.route_short,
                        "from": from_name,
                        "to": to_name,
                        "obs_dep_min": dep_min,
                        "zip_dep_min": round(d1 / 60.0, 1),
                    }
                )
        elif same_line_cands:
            best_t, best_d1, best_a2, best_s = same_line_cands[0]
            signed_min = round((best_d1 - dep_sec) / 60.0, 1)
            if best_s <= 600:
                reason = "dep_time_shift_2_to_10m"
            elif best_s <= 3600:
                reason = "dep_time_shift_10_to_60m"
            else:
                reason = "dep_time_shift_gt_60m_or_no_slot"
            unmatched_reasons[reason] += 1
            if len(unmatched_examples[reason]) < 6:
                unmatched_examples[reason].append(
                    {
                        "trip_id": tid,
                        "line": rshort,
                        "from": from_name,
                        "to": to_name,
                        "obs_dep_min": dep_min,
                        "nearest_zip_dep_min": round(best_d1 / 60.0, 1),
                        "delta_min": signed_min,
                        "obs_arr_min": arr_min,
                        "zip_arr_min": round(best_a2 / 60.0, 1),
                        "zip_od": f"{best_t.origin_name} -> {best_t.dest_name}",
                    }
                )
        else:
            # Did ANY trip on this line exist at all in 20261219?
            line_exists = bool(by_feed_line.get((feed, line)))
            reason = "od_pair_changed_or_short_turn" if line_exists else "line_missing_in_20261219_feed"
            unmatched_reasons[reason] += 1
            if len(unmatched_examples[reason]) < 6:
                unmatched_examples[reason].append(
                    {
                        "trip_id": tid,
                        "line": rshort,
                        "from": from_name,
                        "to": to_name,
                        "obs_dep_min": dep_min,
                        "line_active_trips_in_zip": len(by_feed_line.get((feed, line), ())),
                    }
                )

    return {
        "cohort": label,
        "service_date": service_date_yyyymmdd,
        "distinct_obs_trips": n_total,
        "baseline_raw_trip_id": {
            "true_same_line_matches": baseline_true,
            "match_rate_pct": round(100.0 * baseline_true / max(1, n_total), 2),
            "silent_false_aliases": baseline_alias,
        },
        "naive_v1a_raw_stop_id_round2min": {
            "matches": v1_raw_stop_match,
            "match_rate_pct": round(100.0 * v1_raw_stop_match / max(1, n_total), 2),
        },
        "naive_v1b_cluster_round2min": {
            "matches": v1_cluster_round2_match,
            "match_rate_pct": round(100.0 * v1_cluster_round2_match / max(1, n_total), 2),
            "multi_hit_collisions": v1_cluster_round2_collisions,
            "bucket_edge_flips_vs_v2_120s": v1_bucket_edge_flips,
            "bucket_edge_flip_pct_of_v2_matches": round(
                100.0 * v1_bucket_edge_flips / max(1, v2_exact_120_match), 2
            ),
        },
        "proposed_v2_cluster_range_120s": {
            "matches": v2_exact_120_match,
            "match_rate_pct": round(100.0 * v2_exact_120_match / max(1, n_total), 2),
            "unique_1to1_matches": v2_unique_120_match,
            "unique_1to1_pct": round(100.0 * v2_unique_120_match / max(1, n_total), 2),
            "multi_hit_collisions_120s": v2_collisions_120,
            "match_rate_by_tolerance_sec": {
                str(k): {"matches": v, "pct": round(100.0 * v / max(1, n_total), 2)}
                for k, v in v2_match_by_tol.items()
            },
            "relax_line_match_120s": v2_match_relax_line,
            "relax_line_match_pct": round(100.0 * v2_match_relax_line / max(1, n_total), 2),
        },
        "matched_delta_dep_min_hist": dict(sorted(delta_dep_min_hist.items())),
        "unmatched_reasons": dict(unmatched_reasons.most_common()),
        "unmatched_examples": dict(unmatched_examples),
    }


def evaluate_eval_audit_pre_vs_post_direct(
    conn: sqlite3.Connection,
    clusterer: StopClusterer,
    name_to_clusters: dict[str, set[str]],
) -> dict[str, Any]:
    """Compare pre-1657 vs post-1657 routed legs directly inside eval_audit.sqlite on 2026-12-20."""
    pre = conn.execute(f"""
        SELECT DISTINCT l.trip_id, l.route_short, l.train_cat, l.from_id, l.to_id,
                        l.from_name, l.to_name, l.board_eva, l.alight_eva, l.dep_min, l.arr_min
        FROM leg_snapshots l JOIN frames f ON l.frame_id = f.frame_id
        WHERE f.service_date = '2026-12-20' AND f.frame_id < {ROLLOVER_FRAME_ID}
          AND COALESCE(f.frame_split, 0) = 0
    """).fetchall()
    post = conn.execute(f"""
        SELECT DISTINCT l.trip_id, l.route_short, l.train_cat, l.from_id, l.to_id,
                        l.from_name, l.to_name, l.board_eva, l.alight_eva, l.dep_min, l.arr_min
        FROM leg_snapshots l JOIN frames f ON l.frame_id = f.frame_id
        WHERE f.service_date = '2026-12-20' AND f.frame_id >= {ROLLOVER_FRAME_ID}
          AND COALESCE(f.frame_split, 0) = 0
    """).fetchall()

    def key_v2(r: tuple[Any, ...]) -> tuple[str, str, str, str]:
        feed = "fv" if r[0].startswith("fv:") else "rv"
        return (
            feed,
            norm_line_token(r[1], r[2]),
            norm_station_name(_strip_synthetic_suffix(r[5] or "")),
            norm_station_name(_strip_synthetic_suffix(r[6] or "")),
        )

    post_by_v2: dict[tuple[str, str, str, str], list[tuple[Any, ...]]] = defaultdict(list)
    for r in post:
        post_by_v2[key_v2(r)].append(r)

    # Shared logical legs appearing in BOTH pre & post (within +/-120s on same line & O-D)
    pre_by_v2: dict[tuple[str, str, str, str], list[tuple[Any, ...]]] = defaultdict(list)
    for r in pre:
        pre_by_v2[key_v2(r)].append(r)

    shared_pairs = []
    same_raw_tid = 0
    same_stop_ids = 0
    same_eva = 0
    same_round2 = 0
    exact_0min = 0
    shift_1min = 0
    shift_2min = 0

    seen_pre_leg = set()
    for k, plist in pre_by_v2.items():
        qlist = post_by_v2.get(k)
        if not qlist:
            continue
        for pr in plist:
            leg_sig = (pr[0], pr[5], pr[6], pr[9])
            if leg_sig in seen_pre_leg:
                continue
            matches = [qr for qr in qlist if abs(int(qr[9]) - int(pr[9])) <= 2]
            if not matches:
                continue
            seen_pre_leg.add(leg_sig)
            best = min(matches, key=lambda qr: abs(int(qr[9]) - int(pr[9])))
            dmin = abs(int(best[9]) - int(pr[9]))
            shared_pairs.append((pr, best, dmin))
            if pr[0] == best[0]:
                same_raw_tid += 1
            if pr[3] == best[3] and pr[4] == best[4]:
                same_stop_ids += 1
            if pr[7] == best[7] and pr[8] == best[8] and pr[7] and pr[8]:
                same_eva += 1
            if round_to_2min_sec(int(pr[9]) * 60) == round_to_2min_sec(int(best[9]) * 60):
                same_round2 += 1
            if dmin == 0:
                exact_0min += 1
            elif dmin == 1:
                shift_1min += 1
            else:
                shift_2min += 1

    n = len(shared_pairs)
    return {
        "description": "Direct overlap of routed legs observed on 2026-12-20 in BOTH pre-1657 and post-1657 frames (within +/-2min)",
        "shared_leg_observations": n,
        "raw_trip_id_survived": same_raw_tid,
        "raw_trip_id_survival_pct": round(100.0 * same_raw_tid / max(1, n), 2),
        "raw_stop_ids_survived": same_stop_ids,
        "raw_stop_ids_survival_pct": round(100.0 * same_stop_ids / max(1, n), 2),
        "board_alight_eva_survived": same_eva,
        "board_alight_eva_survival_pct": round(100.0 * same_eva / max(1, n), 2),
        "round_to_2min_survived": same_round2,
        "round_to_2min_survival_pct": round(100.0 * same_round2 / max(1, n), 2),
        "dep_min_shift_breakdown": {
            "0_min": exact_0min,
            "1_min": shift_1min,
            "2_min": shift_2min,
        },
        "sample_pairs": [
            {
                "line": p[1],
                "from": p[5],
                "to": p[6],
                "pre_trip_id": p[0],
                "post_trip_id": q[0],
                "pre_stop_ids": [p[3], p[4]],
                "post_stop_ids": [q[3], q[4]],
                "pre_dep_min": p[9],
                "post_dep_min": q[9],
                "delta_min": int(q[9]) - int(p[9]),
            }
            for p, q, _ in shared_pairs[:6]
        ],
    }


def audit_full_feed_collisions_and_jitter(
    service_date: str,
    fv_trips: dict[str, GtfsTrip],
    rv_trips: dict[str, GtfsTrip],
    fv_active: set[str],
    rv_active: set[str],
    clusterer: StopClusterer,
) -> dict[str, Any]:
    active_trips: list[GtfsTrip] = [fv_trips[t] for t in fv_active if t in fv_trips] + [
        rv_trips[t] for t in rv_active if t in rv_trips
    ]
    n = len(active_trips)

    # Full-trip v2 hash (without departure time) — WITH operator_uid and WITHOUT operator_uid
    v2_groups: dict[str, list[GtfsTrip]] = defaultdict(list)
    v2_no_op_groups: dict[str, list[GtfsTrip]] = defaultdict(list)
    v1_exact_groups: dict[str, list[GtfsTrip]] = defaultdict(list)
    v1_floor_groups: dict[str, list[GtfsTrip]] = defaultdict(list)

    for t in active_trips:
        sc = infer_service_class(t.feed, t.route_short)
        ln = norm_line_token(t.route_short)
        oc = clusterer.resolve(t.origin_parent)
        dc = clusterer.resolve(t.dest_parent)
        mode_fam = "rail"
        # Keep feed separate in operator_uid namespace because agency_id '1' collides between fv and rv!
        op_ns = f"{t.feed}:{t.agency_id}"
        key_v2 = sha16((mode_fam, sc, op_ns, ln, oc, dc, service_date))
        key_v2_noop = sha16((mode_fam, sc, ln, oc, dc, service_date))
        key_v1 = sha16((mode_fam, sc, op_ns, ln, oc, dc, service_date, str(round_to_2min_sec(t.origin_dep_sec))))
        key_v1_fl = sha16((mode_fam, sc, op_ns, ln, oc, dc, service_date, str(round_to_2min_floor_sec(t.origin_dep_sec))))
        v2_groups[key_v2].append(t)
        v2_no_op_groups[key_v2_noop].append(t)
        v1_exact_groups[key_v1].append(t)
        v1_floor_groups[key_v1_fl].append(t)

    def count_time_collisions(groups: dict[str, list[GtfsTrip]], tol_sec: int) -> dict[str, Any]:
        colliding_groups = 0
        colliding_trips = 0
        exact_0s_pairs = 0
        near_1_to_tol_pairs = 0
        examples = []
        by_feed = Counter()
        for _k, ts in groups.items():
            if len(ts) < 2:
                continue
            ts_s = sorted(ts, key=lambda x: x.origin_dep_sec)
            hit_tids: set[str] = set()
            has_col = False
            for i in range(len(ts_s)):
                for j in range(i + 1, len(ts_s)):
                    dt = abs(ts_s[j].origin_dep_sec - ts_s[i].origin_dep_sec)
                    if dt <= tol_sec:
                        has_col = True
                        hit_tids.add(f"{ts_s[i].feed}:{ts_s[i].trip_id}")
                        hit_tids.add(f"{ts_s[j].feed}:{ts_s[j].trip_id}")
                        if dt == 0:
                            exact_0s_pairs += 1
                        else:
                            near_1_to_tol_pairs += 1
                        pair_feed = (
                            "cross_fv_rv"
                            if ts_s[i].feed != ts_s[j].feed
                            else f"{ts_s[i].feed}_only"
                        )
                        by_feed[pair_feed] += 1
                        if len(examples) < 10:
                            examples.append(
                                {
                                    "feed_pair": pair_feed,
                                    "line": ts_s[i].route_short,
                                    "agencies": [ts_s[i].agency_name, ts_s[j].agency_name],
                                    "origin": ts_s[i].origin_name,
                                    "dest": ts_s[i].dest_name,
                                    "dep_secs": [ts_s[i].origin_dep_sec, ts_s[j].origin_dep_sec],
                                    "delta_sec": dt,
                                    "trip_ids": [
                                        f"{ts_s[i].feed}:{ts_s[i].trip_id}",
                                        f"{ts_s[j].feed}:{ts_s[j].trip_id}",
                                    ],
                                    "n_stops": [len(ts_s[i].stop_seq), len(ts_s[j].stop_seq)],
                                }
                            )
                    else:
                        break
            if has_col:
                colliding_groups += 1
                colliding_trips += len(hit_tids)
        return {
            "colliding_groups": colliding_groups,
            "colliding_trips": colliding_trips,
            "colliding_trips_pct": round(100.0 * colliding_trips / max(1, n), 3),
            "exact_0s_pairs": exact_0s_pairs,
            "near_1_to_tol_pairs": near_1_to_tol_pairs,
            "pairs_by_feed": dict(by_feed),
            "examples": examples,
        }

    v1_coll_groups = sum(1 for ts in v1_exact_groups.values() if len(ts) > 1)
    v1_coll_trips = sum(len(ts) for ts in v1_exact_groups.values() if len(ts) > 1)
    v1_fl_coll_groups = sum(1 for ts in v1_floor_groups.values() if len(ts) > 1)
    v1_fl_coll_trips = sum(len(ts) for ts in v1_floor_groups.values() if len(ts) > 1)

    # round_to_2min bucket-edge flip sensitivity on real origin_dep_sec distribution
    jitter_sim = {}
    for dsec in (1, 15, 30, 60, 90, 120):
        flips_round_plus = sum(
            1 for t in active_trips if round_to_2min_sec(t.origin_dep_sec + dsec) != round_to_2min_sec(t.origin_dep_sec)
        )
        flips_round_minus = sum(
            1 for t in active_trips if round_to_2min_sec(t.origin_dep_sec - dsec) != round_to_2min_sec(t.origin_dep_sec)
        )
        flips_floor_plus = sum(
            1
            for t in active_trips
            if round_to_2min_floor_sec(t.origin_dep_sec + dsec) != round_to_2min_floor_sec(t.origin_dep_sec)
        )
        v2_flips = 0 if dsec <= 120 else n
        jitter_sim[f"+/-{dsec}s"] = {
            "round_half_even_plus_flip_pct": round(100.0 * flips_round_plus / max(1, n), 2),
            "round_half_even_minus_flip_pct": round(100.0 * flips_round_minus / max(1, n), 2),
            "floor_2min_plus_flip_pct": round(100.0 * flips_floor_plus / max(1, n), 2),
            "v2_range_120s_flip_pct": round(100.0 * v2_flips / max(1, n), 2),
        }

    # Distribution of origin_dep_sec mod 120 (odd vs even minutes)
    mod120 = Counter(t.origin_dep_sec % 120 for t in active_trips)

    # Note cross-feed (FV vs RV) exact overlap
    return {
        "service_date": service_date,
        "total_active_trips": n,
        "fv_active": len([t for t in active_trips if t.feed == "fv"]),
        "rv_active": len([t for t in active_trips if t.feed == "rv"]),
        "v2_unique_keys_with_op": len(v2_groups),
        "v2_unique_keys_no_op": len(v2_no_op_groups),
        "v1_round2min_collisions": {
            "colliding_groups": v1_coll_groups,
            "colliding_trips": v1_coll_trips,
            "colliding_trips_pct": round(100.0 * v1_coll_trips / max(1, n), 3),
        },
        "v1_floor2min_collisions": {
            "colliding_groups": v1_fl_coll_groups,
            "colliding_trips": v1_fl_coll_trips,
            "colliding_trips_pct": round(100.0 * v1_fl_coll_trips / max(1, n), 3),
        },
        "v2_range_120s_collisions_with_op": count_time_collisions(v2_groups, 120),
        "v2_range_120s_collisions_no_op": count_time_collisions(v2_no_op_groups, 120),
        "v2_range_60s_collisions_with_op": count_time_collisions(v2_groups, 60),
        "origin_dep_mod_120_top5": dict(mod120.most_common(5)),
        "round_to_2min_jitter_simulation": jitter_sim,
    }


def audit_fluegelung_and_short_turns(
    conn: sqlite3.Connection,
    service_date: str,
    fv_trips: dict[str, GtfsTrip],
    rv_trips: dict[str, GtfsTrip],
    fv_active: set[str],
    rv_active: set[str],
    clusterer: StopClusterer,
) -> dict[str, Any]:
    # 1. Detect wing-train splits & merges on active 2026-12-21 schedule
    # Split: same (feed, line), same origin_cluster & origin_dep within 120s, share >=2 consecutive stop clusters, DIFFERENT dest_cluster
    # Merge: same (feed, line), same dest_cluster & dest_arr within 120s, share >=2 consecutive stop clusters, DIFFERENT origin_cluster
    results_by_feed: dict[str, Any] = {}
    for feed, tdict, active in (("fv", fv_trips, fv_active), ("rv", rv_trips, rv_active)):
        by_orig: dict[tuple[str, str], list[GtfsTrip]] = defaultdict(list)
        by_dest: dict[tuple[str, str], list[GtfsTrip]] = defaultdict(list)
        for tid in active:
            t = tdict.get(tid)
            if not t:
                continue
            ln = norm_line_token(t.route_short)
            oc = clusterer.resolve(t.origin_parent)
            dc = clusterer.resolve(t.dest_parent)
            by_orig[(ln, oc)].append(t)
            by_dest[(ln, dc)].append(t)

        split_groups = []
        split_trips_set: set[str] = set()
        for (ln, oc), ts in by_orig.items():
            if len(ts) < 2:
                continue
            ts.sort(key=lambda x: x.origin_dep_sec)
            i = 0
            while i < len(ts):
                grp = [ts[i]]
                j = i + 1
                while j < len(ts) and ts[j].origin_dep_sec - ts[i].origin_dep_sec <= 120:
                    grp.append(ts[j])
                    j += 1
                dests = {clusterer.resolve(x.dest_parent) for x in grp}
                if len(grp) >= 2 and len(dests) >= 2:
                    # Verify shared prefix >= 2 clusters
                    seqs = [[clusterer.resolve(s[2]) for s in x.stop_seq] for x in grp]
                    shared_prefix = 0
                    for idx in range(min(len(s) for s in seqs)):
                        if len({s[idx] for s in seqs}) == 1:
                            shared_prefix += 1
                        else:
                            break
                    if shared_prefix >= 2:
                        split_groups.append(
                            {
                                "line": grp[0].route_short,
                                "origin": grp[0].origin_name,
                                "origin_dep_sec": grp[0].origin_dep_sec,
                                "way": len(grp),
                                "shared_prefix_stops": shared_prefix,
                                "dests": [x.dest_name for x in grp],
                                "agencies": [x.agency_name for x in grp],
                                "trip_ids": [x.trip_id for x in grp],
                            }
                        )
                        split_trips_set.update(x.trip_id for x in grp)
                i = j

        merge_groups = []
        merge_trips_set: set[str] = set()
        for (ln, dc), ts in by_dest.items():
            if len(ts) < 2:
                continue
            ts.sort(key=lambda x: x.dest_arr_sec)
            i = 0
            while i < len(ts):
                grp = [ts[i]]
                j = i + 1
                while j < len(ts) and ts[j].dest_arr_sec - ts[i].dest_arr_sec <= 120:
                    grp.append(ts[j])
                    j += 1
                origs = {clusterer.resolve(x.origin_parent) for x in grp}
                if len(grp) >= 2 and len(origs) >= 2:
                    seqs = [list(reversed([clusterer.resolve(s[2]) for s in x.stop_seq])) for x in grp]
                    shared_suffix = 0
                    for idx in range(min(len(s) for s in seqs)):
                        if len({s[idx] for s in seqs}) == 1:
                            shared_suffix += 1
                        else:
                            break
                    if shared_suffix >= 2:
                        merge_groups.append(
                            {
                                "line": grp[0].route_short,
                                "dest": grp[0].dest_name,
                                "dest_arr_sec": grp[0].dest_arr_sec,
                                "way": len(grp),
                                "shared_suffix_stops": shared_suffix,
                                "origins": [x.origin_name for x in grp],
                                "agencies": [x.agency_name for x in grp],
                                "trip_ids": [x.trip_id for x in grp],
                            }
                        )
                        merge_trips_set.update(x.trip_id for x in grp)
                i = j

        split_ways = Counter(g["way"] for g in split_groups)
        merge_ways = Counter(g["way"] for g in merge_groups)
        results_by_feed[feed] = {
            "split_groups": len(split_groups),
            "split_trips_involved": len(split_trips_set),
            "split_way_distribution": dict(sorted(split_ways.items())),
            "split_examples": sorted(split_groups, key=lambda x: (-x["way"], -x["shared_prefix_stops"]))[:8],
            "merge_groups": len(merge_groups),
            "merge_trips_involved": len(merge_trips_set),
            "merge_way_distribution": dict(sorted(merge_ways.items())),
            "merge_examples": sorted(merge_groups, key=lambda x: (-x["way"], -x["shared_suffix_stops"]))[:8],
        }

    # 2. Check cross-feed (FV vs RV) trips sharing identical origin_cluster, dest_cluster, dep_sec within +/-120s
    fv_idx: dict[tuple[str, str], list[GtfsTrip]] = defaultdict(list)
    for tid in fv_active:
        t = fv_trips.get(tid)
        if t:
            fv_idx[(clusterer.resolve(t.origin_parent), clusterer.resolve(t.dest_parent))].append(t)
    cross_feed_same_od_120s = []
    for tid in rv_active:
        t = rv_trips.get(tid)
        if not t:
            continue
        cands = fv_idx.get((clusterer.resolve(t.origin_parent), clusterer.resolve(t.dest_parent)))
        if not cands:
            continue
        for ft in cands:
            if abs(ft.origin_dep_sec - t.origin_dep_sec) <= 120:
                cross_feed_same_od_120s.append(
                    {
                        "fv_trip_id": ft.trip_id,
                        "rv_trip_id": t.trip_id,
                        "fv_line": ft.route_short,
                        "rv_line": t.route_short,
                        "fv_agency": ft.agency_name,
                        "rv_agency": t.agency_name,
                        "origin": ft.origin_name,
                        "dest": ft.dest_name,
                        "delta_sec": t.origin_dep_sec - ft.origin_dep_sec,
                    }
                )

    # 3. Real partial cancellations / short-turns in eval_audit.sqlite
    partial_cancel_trips = conn.execute("""
        SELECT trip_id, service_date, route_short, train_cat,
               COUNT(*) AS n_rows,
               SUM(COALESCE(raw_pb_all_stops_skipped, 0)) AS n_all_skip,
               SUM(COALESCE(raw_pb_board_stop_skipped, 0)) AS n_board_skip,
               SUM(COALESCE(raw_pb_alight_stop_skipped, 0)) AS n_alight_skip,
               SUM(COALESCE(ob_dep_canceled, 0)) AS n_ob_dep_can,
               SUM(COALESCE(ob_arr_canceled, 0)) AS n_ob_arr_can,
               COUNT(DISTINCT from_name) AS n_origins,
               COUNT(DISTINCT to_name) AS n_dests
        FROM leg_snapshots
        GROUP BY service_date, trip_id
        HAVING (n_board_skip > 0 OR n_alight_skip > 0) AND n_all_skip < n_rows
        ORDER BY (n_board_skip + n_alight_skip) DESC
    """).fetchall()

    mixed_settled = conn.execute("""
        SELECT service_date, trip_id, COUNT(DISTINCT tier) AS n_tiers,
               GROUP_CONCAT(DISTINCT tier) AS tiers,
               COUNT(DISTINCT alight_gtfs_seq) AS n_alights
        FROM settled_leg_outcomes
        GROUP BY service_date, trip_id
        HAVING tiers LIKE '%T3_CANCELED_OR_SKIPPED%'
           AND (tiers LIKE '%T1_SETTLED_POST_ARR%' OR tiers LIKE '%T2_LAST_SEEN_NEAR_ARR%')
        ORDER BY n_alights DESC
    """).fetchall()

    # 4. Midnight & DST exposure on active 2026-12-21 schedule
    midnight_stats = {"fv": {}, "rv": {}}
    for feed, tdict, active in (("fv", fv_trips, fv_active), ("rv", rv_trips, rv_active)):
        n_act = n_cross_mid = n_start_ge24 = n_start_ge26 = n_dst_window = 0
        for tid in active:
            t = tdict.get(tid)
            if not t:
                continue
            n_act += 1
            if t.origin_dep_sec < 86400 <= t.dest_arr_sec:
                n_cross_mid += 1
            if t.origin_dep_sec >= 86400:
                n_start_ge24 += 1
            if t.origin_dep_sec >= 93600:
                n_start_ge26 += 1
            # Any trip departing or running inside Europe/Berlin DST transition band 01:30-03:30 (or 25:30-27:30)
            if (5400 <= t.origin_dep_sec <= 12600) or (91800 <= t.origin_dep_sec <= 99000):
                n_dst_window += 1
        midnight_stats[feed] = {
            "active_trips": n_act,
            "crosses_midnight": n_cross_mid,
            "crosses_midnight_pct": round(100.0 * n_cross_mid / max(1, n_act), 2),
            "origin_dep_ge_24h": n_start_ge24,
            "origin_dep_ge_26h": n_start_ge26,
            "origin_dep_in_dst_band_0130_0330": n_dst_window,
        }

    return {
        "fluegelung_service_date": service_date,
        "by_feed": results_by_feed,
        "cross_feed_fv_rv_same_od_120s": {
            "count": len(cross_feed_same_od_120s),
            "examples": cross_feed_same_od_120s[:8],
        },
        "eval_audit_partial_cancellations": {
            "distinct_trip_days_with_partial_skip": len(partial_cancel_trips),
            "top_examples": [
                {
                    "trip_id": r[0],
                    "service_date": r[1],
                    "line": r[2],
                    "cat": r[3],
                    "rows": r[4],
                    "all_skip": r[5],
                    "board_skip": r[6],
                    "alight_skip": r[7],
                    "ob_dep_can": r[8],
                    "ob_arr_can": r[9],
                }
                for r in partial_cancel_trips[:10]
            ],
            "settled_mixed_t1t2_and_t3_trip_days": len(mixed_settled),
            "settled_mixed_examples": [
                {"service_date": r[0], "trip_id": r[1], "tiers": r[3], "distinct_alights": r[4]}
                for r in mixed_settled[:8]
            ],
        },
        "midnight_and_dst_exposure": midnight_stats,
    }


def _cluster_metrics_uf(
    pts: list[tuple[str, str, float, float]], radius_m: float
) -> dict[str, Any]:
    """Naive transitive union-find on haversine <= radius_m."""
    n = len(pts)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    grid_deg = max(radius_m, 10.0) / 111_000.0 * 1.6
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, (_sid, _nm, lat, lon) in enumerate(pts):
        gx = int(math.floor(lat / grid_deg))
        gy = int(math.floor(lon / grid_deg))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid.get((gx + dx, gy + dy), ()):
                    if haversine_m(lat, lon, pts[j][2], pts[j][3]) <= radius_m:
                        union(i, j)
        grid[(gx, gy)].append(i)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    chained_gt_r = 0
    chained_gt_2r = 0
    size_ge_5 = 0
    size_ge_10 = 0
    max_size = 0
    max_diam = 0.0
    worst: list[dict[str, Any]] = []

    for members in groups.values():
        sz = len(members)
        if sz > max_size:
            max_size = sz
        if sz >= 5:
            size_ge_5 += 1
        if sz >= 10:
            size_ge_10 += 1
        if sz < 2:
            continue
        diam = 0.0
        # Exact diameter for small/medium; sample boundary if huge
        if sz <= 60:
            for a in range(sz):
                la, loa = pts[members[a]][2], pts[members[a]][3]
                for b in range(a + 1, sz):
                    d = haversine_m(la, loa, pts[members[b]][2], pts[members[b]][3])
                    if d > diam:
                        diam = d
        else:
            lats = [pts[m][2] for m in members]
            lons = [pts[m][3] for m in members]
            diam = haversine_m(min(lats), min(lons), max(lats), max(lons))
        if diam > radius_m:
            chained_gt_r += 1
        if diam > 2.0 * radius_m:
            chained_gt_2r += 1
        if diam > max_diam:
            max_diam = diam
        if diam > 2.0 * radius_m or sz >= 8:
            worst.append(
                {
                    "size": sz,
                    "diameter_m": round(diam, 1),
                    "sample_names": sorted({pts[m][1] for m in members})[:8],
                }
            )

    worst.sort(key=lambda x: (-x["diameter_m"], -x["size"]))
    return {
        "radius_m": radius_m,
        "n_points": n,
        "n_clusters": len(groups),
        "singletons": sum(1 for g in groups.values() if len(g) == 1),
        "size_ge_5": size_ge_5,
        "size_ge_10": size_ge_10,
        "chained_diam_gt_r": chained_gt_r,
        "chained_diam_gt_2r": chained_gt_2r,
        "max_cluster_size": max_size,
        "max_diameter_m": round(max_diam, 1),
        "worst_clusters": worst[:6],
    }


def _cluster_metrics_star(
    pts: list[tuple[str, str, float, float]], radius_m: float
) -> dict[str, Any]:
    """Distance-bounded star clustering: member must be <= radius_m from seed (diam <= 2*radius_m guaranteed)."""
    ordered = sorted(pts, key=lambda x: (x[1], x[0]))
    grid_deg = max(radius_m, 10.0) / 111_000.0 * 1.6
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    centers: list[tuple[float, float]] = []
    members: list[list[int]] = []

    for i, (_sid, _nm, lat, lon) in enumerate(ordered):
        gx = int(math.floor(lat / grid_deg))
        gy = int(math.floor(lon / grid_deg))
        best_c = -1
        best_d = radius_m + 1e-6
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for cid in grid.get((gx + dx, gy + dy), ()):
                    d = haversine_m(lat, lon, centers[cid][0], centers[cid][1])
                    if d <= radius_m and d < best_d:
                        best_d = d
                        best_c = cid
        if best_c < 0:
            cid = len(centers)
            centers.append((lat, lon))
            members.append([i])
            grid[(gx, gy)].append(cid)
        else:
            members[best_c].append(i)

    max_diam = 0.0
    chained_gt_r = 0
    chained_gt_2r = 0
    for grp in members:
        if len(grp) < 2:
            continue
        diam = 0.0
        for a in range(len(grp)):
            la, loa = ordered[grp[a]][2], ordered[grp[a]][3]
            for b in range(a + 1, len(grp)):
                d = haversine_m(la, loa, ordered[grp[b]][2], ordered[grp[b]][3])
                if d > diam:
                    diam = d
        if diam > radius_m:
            chained_gt_r += 1
        if diam > 2.0 * radius_m + 0.01:
            chained_gt_2r += 1
        max_diam = max(max_diam, diam)

    return {
        "radius_m": radius_m,
        "n_points": len(ordered),
        "n_clusters": len(members),
        "singletons": sum(1 for g in members if len(g) == 1),
        "size_ge_5": sum(1 for g in members if len(g) >= 5),
        "size_ge_10": sum(1 for g in members if len(g) >= 10),
        "chained_diam_gt_r": chained_gt_r,
        "chained_diam_gt_2r": chained_gt_2r,
        "max_cluster_size": max((len(g) for g in members), default=0),
        "max_diameter_m": round(max_diam, 1),
    }


def _cluster_metrics_clique(
    pts: list[tuple[str, str, float, float]], radius_m: float
) -> dict[str, Any]:
    """Complete-linkage greedy clustering: member must be <= radius_m from ALL existing members (diam <= radius_m)."""
    ordered = sorted(pts, key=lambda x: (x[1], x[0]))
    grid_deg = max(radius_m, 10.0) / 111_000.0 * 1.6
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    members: list[list[int]] = []

    for i, (_sid, _nm, lat, lon) in enumerate(ordered):
        gx = int(math.floor(lat / grid_deg))
        gy = int(math.floor(lon / grid_deg))
        placed = False
        seen_c: set[int] = set()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for cid in grid.get((gx + dx, gy + dy), ()):
                    if cid in seen_c:
                        continue
                    seen_c.add(cid)
                    if all(haversine_m(lat, lon, ordered[m][2], ordered[m][3]) <= radius_m for m in members[cid]):
                        members[cid].append(i)
                        placed = True
                        break
                if placed:
                    break
            if placed:
                break
        if not placed:
            cid = len(members)
            members.append([i])
            grid[(gx, gy)].append(cid)

    max_diam = 0.0
    for grp in members:
        if len(grp) < 2:
            continue
        for a in range(len(grp)):
            la, loa = ordered[grp[a]][2], ordered[grp[a]][3]
            for b in range(a + 1, len(grp)):
                max_diam = max(max_diam, haversine_m(la, loa, ordered[grp[b]][2], ordered[grp[b]][3]))

    return {
        "radius_m": radius_m,
        "n_points": len(ordered),
        "n_clusters": len(members),
        "singletons": sum(1 for g in members if len(g) == 1),
        "size_ge_5": sum(1 for g in members if len(g) >= 5),
        "chained_diam_gt_r": 0 if max_diam <= radius_m + 0.01 else -1,
        "max_cluster_size": max((len(g) for g in members), default=0),
        "max_diameter_m": round(max_diam, 1),
    }


def audit_stop_clusters(
    fv_stops: dict[str, dict[str, Any]], rv_stops: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    def to_parent_pts(sdict: dict[str, dict[str, Any]], prefix: str) -> list[tuple[str, str, float, float]]:
        out = []
        for s in sdict.values():
            if s["lat"] is None or s["lon"] is None:
                continue
            if s["location_type"] == "1" or not s["parent_station"]:
                out.append((f"{prefix}:{s['stop_id']}", s["stop_name"], s["lat"], s["lon"]))
        return out

    def to_all_pts(sdict: dict[str, dict[str, Any]], prefix: str) -> list[tuple[str, str, float, float]]:
        return [
            (f"{prefix}:{s['stop_id']}", s["stop_name"], s["lat"], s["lon"])
            for s in sdict.values()
            if s["lat"] is not None and s["lon"] is not None
        ]

    # Deduplicate combined GTFS parent stops by rounded coord+name only? No — keep exact stops from both feeds!
    # Also test deduplicated unique (name, lat, lon) across FV+RV
    fv_parents = to_parent_pts(fv_stops, "fv")
    rv_parents = to_parent_pts(rv_stops, "rv")
    rv_all = to_all_pts(rv_stops, "rv")

    # Load stations.csv (DE rail stations, non-city with coords)
    de_stations = []
    with STATIONS_CSV.open("r", encoding="utf-8", errors="replace") as f:
        r = csv.DictReader(f, delimiter=";")
        for row in r:
            if row.get("country") != "DE":
                continue
            if row.get("is_city") == "t":
                continue
            lat_s, lon_s = row.get("latitude", ""), row.get("longitude", "")
            if not lat_s or not lon_s:
                continue
            try:
                de_stations.append((row["id"], row["name"], float(lat_s), float(lon_s)))
            except ValueError:
                continue

    # Union-find radius sweep on RV parent stations & DE stations.csv
    uf_sweep_rv_parents = [_cluster_metrics_uf(rv_parents, r) for r in (50, 100, 150, 250, 300, 500)]
    uf_sweep_de_csv = [_cluster_metrics_uf(de_stations, r) for r in (50, 100, 150, 250, 300, 500)]

    # Check major hub oben/tief vertical separation distance (using exact rv_free stop names)
    hub_distances = []
    for pair in [
        ("Berlin Hbf", "Berlin Hbf (tief)"),
        ("Frankfurt(Main)Hbf", "Frankfurt (Main) Hauptbahnhof tief"),
        ("Frankfurt (Main) Hauptbahnhof", "Frankfurt (Main) Hauptbahnhof tief"),
        ("München Hbf", "München Hbf (tief)"),
        ("München Hbf", "München Hbf Gl.27-36"),
        ("Stuttgart Hbf", "Stuttgart Hbf (tief)"),
        ("Hamburg Hbf", "Hamburg Hbf (S-Bahn)"),
    ]:
        a = next((s for s in rv_all if s[1] == pair[0]), None)
        b = next((s for s in rv_all if s[1] == pair[1]), None)
        if a and b:
            d = haversine_m(a[2], a[3], b[2], b[3])
            hub_distances.append(
                {
                    "a": a[1],
                    "b": b[1],
                    "distance_m": round(d, 1),
                    "would_merge_at_150m": d <= 150.0,
                }
            )

    return {
        "datasets": {
            "fv_parents": len(fv_parents),
            "rv_parents": len(rv_parents),
            "rv_all_stops_incl_platforms": len(rv_all),
            "stations_csv_de_non_city": len(de_stations),
        },
        "at_150m_comparison": {
            "fv_parents_union_find": _cluster_metrics_uf(fv_parents, 150),
            "fv_parents_star": _cluster_metrics_star(fv_parents, 150),
            "fv_parents_clique": _cluster_metrics_clique(fv_parents, 150),
            "rv_parents_union_find": _cluster_metrics_uf(rv_parents, 150),
            "rv_parents_star": _cluster_metrics_star(rv_parents, 150),
            "rv_parents_clique": _cluster_metrics_clique(rv_parents, 150),
            "rv_all_platforms_union_find": _cluster_metrics_uf(rv_all, 150),
            "rv_all_platforms_star": _cluster_metrics_star(rv_all, 150),
            "stations_csv_de_union_find": _cluster_metrics_uf(de_stations, 150),
            "stations_csv_de_star": _cluster_metrics_star(de_stations, 150),
            "stations_csv_de_clique": _cluster_metrics_clique(de_stations, 150),
        },
        "uf_radius_sweep_rv_parents": uf_sweep_rv_parents,
        "uf_radius_sweep_stations_csv_de": uf_sweep_de_csv,
        "vertical_hub_separation_check": hub_distances,
    }


def main() -> int:
    print("Loading GTFS static feeds (latest-free-20261219)...", flush=True)
    target_dates = ["20261219", "20261220", "20261221"]
    fv_stops, fv_active, fv_trips, fv_meta = load_feed(FV_ZIP, "fv", target_dates)
    rv_stops, rv_active, rv_trips, rv_meta = load_feed(RV_ZIP, "rv", target_dates)
    all_stops = {**rv_stops, **fv_stops}

    print("Building deterministic <=150m star stop clusters...", flush=True)
    parent_stops = {
        sid: s for sid, s in all_stops.items() if s["location_type"] == "1" or not s["parent_station"]
    }
    clusterer = StopClusterer(parent_stops, radius_m=150.0)
    # Also resolve child stops via their parent_station
    for sid, s in all_stops.items():
        if sid not in clusterer.stop_to_cluster and s["parent_station"]:
            clusterer.stop_to_cluster[sid] = clusterer.resolve(s["parent_station"])
    name_to_clusters = build_stop_name_to_cluster(all_stops, clusterer)
    eva_to_clusters = build_eva_to_clusters(clusterer, radius_m=300.0)

    conn = open_ro(EVAL_DB_PATH)
    try:
        print("1. Auditing eval_audit.sqlite schema & rollover telemetry...", flush=True)
        eval_inv = audit_eval_db(conn)

        print("2. Auditing raw trip_id / stop_id / EVA stability...", flush=True)
        id_stab = audit_id_stability(conn, fv_trips, rv_trips, all_stops)

        print("3. Comparing identity schemes across Dec 19 rollover...", flush=True)
        rollover_20_direct = evaluate_eval_audit_pre_vs_post_direct(conn, clusterer, name_to_clusters)
        rollover_20_vs_zip = evaluate_rollover_cohort(
            conn,
            "2026-12-20_pre_1657_vs_zip_20261220",
            f"f.service_date='2026-12-20' AND f.frame_id < {ROLLOVER_FRAME_ID}",
            "20261220",
            fv_trips,
            rv_trips,
            fv_active["20261220"],
            rv_active["20261220"],
            clusterer,
            name_to_clusters,
            eva_to_clusters,
            all_stops,
        )
        rollover_19_vs_zip = evaluate_rollover_cohort(
            conn,
            "2026-12-19_pre_rollover_vs_zip_20261219",
            f"f.service_date='2026-12-19' AND f.frame_id < {ROLLOVER_FRAME_ID}",
            "20261219",
            fv_trips,
            rv_trips,
            fv_active["20261219"],
            rv_active["20261219"],
            clusterer,
            name_to_clusters,
            eva_to_clusters,
            all_stops,
        )

        print("4. Running full-feed collision & round_to_2min jitter audit...", flush=True)
        full_feed_20 = audit_full_feed_collisions_and_jitter(
            "20261220", fv_trips, rv_trips, fv_active["20261220"], rv_active["20261220"], clusterer
        )
        full_feed_21 = audit_full_feed_collisions_and_jitter(
            "20261221", fv_trips, rv_trips, fv_active["20261221"], rv_active["20261221"], clusterer
        )

        print("5. Auditing Fluegelung, short-turns, partial cancels & midnight/DST...", flush=True)
        fluegelung = audit_fluegelung_and_short_turns(
            conn, "20261221", fv_trips, rv_trips, fv_active["20261221"], rv_active["20261221"], clusterer
        )

        print("6. Auditing stop_clusters union-find chaining risk...", flush=True)
        stop_clusters = audit_stop_clusters(fv_stops, rv_stops)
    finally:
        conn.close()

    report = {
        "meta": {
            "spike": "Phase 0.5 Spike 3: journey_uid Dec 19 Rollover & Fluegelung/Short-Turn Audit",
            "generated_at_local": datetime.now().isoformat(timespec="seconds"),
            "eval_db": str(EVAL_DB_PATH),
            "fv_feed_meta": fv_meta,
            "rv_feed_meta": rv_meta,
            "rollover_frame_id": ROLLOVER_FRAME_ID,
            "read_only_uri": True,
        },
        "eval_audit_inventory": eval_inv,
        "id_stability_audit": id_stab,
        "identity_scheme_comparison": {
            "direct_eval_audit_2026_12_20_pre_vs_post": rollover_20_direct,
            "rollover_2026_12_20_pre_vs_zip": rollover_20_vs_zip,
            "rollover_2026_12_19_pre_vs_zip": rollover_19_vs_zip,
            "full_feed_2026_12_20_sun": full_feed_20,
            "full_feed_2026_12_21_mon": full_feed_21,
        },
        "fluegelung_short_turn_midnight_audit": fluegelung,
        "stop_clusters_audit": stop_clusters,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote report to {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
