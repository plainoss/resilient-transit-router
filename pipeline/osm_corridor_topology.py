"""Build a German rail corridor topology table from static GTFS feeds and OpenStreetMap/OpenRailwayMap.

Reads:
  - data/raw/fv_free.zip
  - data/raw/rv_free.zip
  - data/processed/delay_model.json (optional, for canonical station_key alignment)

Writes:
  - data/processed/corridor_topology.parquet
"""

from __future__ import annotations

import argparse
import csv
import heapq
import io
import json
import math
import re
import time
import unicodedata
import zipfile
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"

# Public OpenRailwayMap tile servers and public Overpass instances prohibit bulk
# automated scraping and spoofed Referer/User-Agent headers. Pass a self-hosted
# endpoint via --overpass-url or enrich offline from a local Geofabrik .osm.pbf.
DEFAULT_OVERPASS_HEADERS = {
    "User-Agent": "resilient-transit-router/0.1",
}

CAT_PRIORITY = {"ICE": 5, "IC": 4, "RE": 3, "S": 2, "RB": 1}
SPEED_TIERS = np.array([50, 60, 80, 100, 120, 140, 160, 200, 230, 250, 280, 300], dtype=np.float64)


def norm_station(name: str) -> str:
    """Normalize German station names identically to train_delay_model.py and Rust."""
    if not name:
        return ""
    s = name.strip().lower()
    s = re.sub(r"^(s\+u|s|u)\s+", "", s)
    s = re.sub(r"\bhauptbahnhof\b", "hbf", s)
    s = re.sub(r"\bbahnhof\b|\bbhf\.?\b|\bbf\.?\b", "", s)
    s = re.sub(r"\s*\(tief\)|\s+tief\b", "", s)
    s = re.sub(r"\s*\(gl\.\s*[^)]+\)", "", s)
    s = s.replace("ß", "ss").replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
    s = re.sub(r"(nord|sued|ost|west)bahnhof\b", r"\1", s)
    s = re.sub(r"\bbusbf\b", "", s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    parts = s.split()
    if len(parts) >= 2 and parts[0] == parts[1]:
        parts = parts[1:]
    return " ".join(parts)


def identity_norm(raw_name: str) -> str:
    """Functional-token-preserving normalization matching engine/src/gtfs.rs for co-located parent merging."""
    s = (raw_name or "").strip().lower()
    s = s.replace("(flixtrain)", " ").replace("central station", "hbf").replace("(haltepunkt)", " ")
    s = re.sub(r"\bgl\.\s*\d+[a-z]?\b(?!\s*-)", " ", s)
    s = re.sub(r"\bhauptbahnhof\b", "hbf", s)
    s = re.sub(r"\bbahnhof\b|\bbhf\.?\b|\bbf\.?\b", "", s)
    s = s.replace("ß", "ss").replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    parts = s.split()
    if len(parts) >= 2 and parts[0] == parts[1]:
        parts = parts[1:]
    return " ".join(parts)


def is_non_rail_agency(agency_name: str) -> bool:
    """Identify pure bus/touristik operators erroneously tagged as route_type=2 in rv_free.zip."""
    low = (agency_name or "").strip().lower()
    return any(
        tok in low
        for tok in (
            "rombs touristik",
            "kurt geis",
            "gesellschaft zur förderung des öpnv regensburg",
            "omnibus",
            "busverkehr",
        )
    )


def is_bus_only_stop(stop_name: str) -> bool:
    low = (stop_name or "").strip().lower()
    return "(bus)" in low or "(sev)" in low or "omnibusbahnhof" in low


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, a)))


def latlon_to_ecef_m(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Convert (lat, lon) in degrees to 3D ECEF meters on spherical Earth."""
    r = 6371000.0
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    cos_lat = np.cos(lat_r)
    x = r * cos_lat * np.cos(lon_r)
    y = r * cos_lat * np.sin(lon_r)
    z = r * np.sin(lat_r)
    return np.column_stack((x, y, z))


def classify_route(feed: str, route_short: str) -> tuple[str, str]:
    """Classify GTFS route into (train_cat, line_clean) matching engine/src/gtfs.rs."""
    upper = (route_short or "").strip().upper()
    line_clean = re.sub(r"\s+", "", upper)
    if any(
        upper.startswith(p)
        for p in ("ICE", "ECE", "TGV", "TGD", "THA", "EST", "RJ", "RJX", "ES")
    ):
        cat = "ICE"
    elif any(
        upper.startswith(p)
        for p in ("IC", "EC", "FLX", "NJ", "EN", "BTE", "WS", "LEO", "UEX")
    ):
        cat = "IC"
    elif any(upper.startswith(p) for p in ("RE", "IRE", "MEX", "FEX", "RRX")):
        cat = "RE"
    elif (
        upper == "S"
        or (upper.startswith("S") and len(upper) > 1 and (upper[1].isdigit() or upper[1] == " "))
        or upper.startswith("BSB")
        or upper.startswith("STB")
    ):
        cat = "S"
    elif upper.startswith("RB"):
        cat = "RB"
    elif feed == "fv":
        cat = "IC"
    else:
        cat = "RB"
    return cat, line_clean


def parse_gtfs_time_min(val: str) -> float | None:
    s = (val or "").strip()
    if not s:
        return None
    parts = s.split(":")
    if len(parts) < 2:
        return None
    try:
        h = int(parts[0])
        m = int(parts[1])
        sec = int(parts[2]) if len(parts) > 2 else 0
        return h * 60.0 + m + sec / 60.0
    except ValueError:
        return None


def parse_yyyymmdd(val: str) -> date:
    n = int(val.strip())
    return date(n // 10000, (n % 10000) // 100, n % 100)


def compute_service_day_weights(z: zipfile.ZipFile) -> tuple[dict[str, int], int, dict[str, set[int]]]:
    """Compute active calendar date integers (YYYYMMDD) and weights per service_id over the feed span."""
    cal_rows = []
    if "calendar.txt" in z.namelist():
        cal_rows = list(csv.DictReader(io.StringIO(z.read("calendar.txt").decode("utf-8-sig"))))
    cal_date_rows = []
    if "calendar_dates.txt" in z.namelist():
        cal_date_rows = list(csv.DictReader(io.StringIO(z.read("calendar_dates.txt").decode("utf-8-sig"))))

    all_dates: list[date] = []
    if cal_rows:
        all_dates.extend(parse_yyyymmdd(r["start_date"]) for r in cal_rows if r.get("start_date"))
        all_dates.extend(parse_yyyymmdd(r["end_date"]) for r in cal_rows if r.get("end_date"))
    if cal_date_rows:
        all_dates.extend(parse_yyyymmdd(r["date"]) for r in cal_date_rows if r.get("date"))

    if not all_dates:
        return {}, 1, {}

    d0, d1 = min(all_dates), max(all_dates)
    n_days = max(1, (d1 - d0).days + 1)
    span_dates = [d0 + timedelta(days=i) for i in range(n_days)]
    date_ints = [int(d.strftime("%Y%m%d")) for d in span_dates]
    date_wds = [d.strftime("%A").lower() for d in span_dates]
    valid_date_set = set(date_ints)

    svc_days: dict[str, set[int]] = defaultdict(set)
    for r in cal_rows:
        sid = (r.get("service_id") or "").strip()
        if not sid:
            continue
        s_int = int(r["start_date"])
        e_int = int(r["end_date"])
        for di, wd in zip(date_ints, date_wds):
            if s_int <= di <= e_int and (r.get(wd) or "").strip() == "1":
                svc_days[sid].add(di)

    for r in cal_date_rows:
        sid = (r.get("service_id") or "").strip()
        if not sid:
            continue
        di = int(r["date"])
        if di not in valid_date_set:
            continue
        exc = (r.get("exception_type") or "").strip()
        if exc == "1":
            svc_days[sid].add(di)
        elif exc == "2":
            svc_days[sid].discard(di)

    svc_counts = {sid: len(days) for sid, days in svc_days.items()}
    return svc_counts, n_days, svc_days


def weighted_median(values: list[float], weights: list[float]) -> float:
    if not values:
        return float("nan")
    if len(values) == 1:
        return float(values[0])
    arr_v = np.asarray(values, dtype=np.float64)
    arr_w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(arr_v)
    arr_v = arr_v[order]
    arr_w = arr_w[order]
    tot = float(arr_w.sum())
    if tot <= 0:
        return float(np.median(arr_v))
    cum = np.cumsum(arr_w)
    idx = int(np.searchsorted(cum, 0.5 * tot))
    return float(arr_v[min(idx, len(arr_v) - 1)])


def load_delay_model_station_maps() -> tuple[dict[str, str], dict[str, str], dict[str, dict]]:
    dm_path = PROC_DIR / "delay_model.json"
    if not dm_path.exists():
        return {}, {}, {}
    with dm_path.open("r", encoding="utf-8") as f:
        dm = json.load(f)
    return (
        dm.get("gtfs_id_to_key", {}),
        dm.get("gtfs_norm_to_key", {}),
        dm.get("station_meta", {}),
    )


def extract_gtfs_segments(
    fv_path: Path,
    rv_path: Path,
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]]]:
    """Extract all consecutive parent-station segments and station topology from fv_free.zip + rv_free.zip."""
    gtfs_id_to_key, gtfs_norm_to_key, station_meta = load_delay_model_station_maps()

    stop_to_parent: dict[str, str] = {}
    parent_info: dict[str, dict[str, Any]] = {}
    defined_children: dict[str, set[str]] = defaultdict(set)
    used_children: dict[str, set[str]] = defaultdict(set)

    for feed, zpath in (("fv", fv_path), ("rv", rv_path)):
        with zipfile.ZipFile(zpath) as z:
            for r in csv.DictReader(io.StringIO(z.read("stops.txt").decode("utf-8-sig"))):
                sid = (r.get("stop_id") or "").strip()
                ps = (r.get("parent_station") or "").strip()
                lt = (r.get("location_type") or "").strip()
                name = (r.get("stop_name") or "").strip()
                try:
                    lat = float(r.get("stop_lat") or 0.0)
                    lon = float(r.get("stop_lon") or 0.0)
                except ValueError:
                    lat, lon = 0.0, 0.0

                if lt == "1" or not ps:
                    stop_to_parent[sid] = sid
                    if sid not in parent_info:
                        parent_info[sid] = {
                            "name": name,
                            "lat": lat,
                            "lon": lon,
                            "in_rv": feed == "rv",
                        }
                    else:
                        if feed == "rv":
                            parent_info[sid]["in_rv"] = True
                        if feed == "fv" and lat != 0.0:
                            if parent_info[sid]["name"].lower() in ("hauptbahnhof", "hbf", "") and name:
                                parent_info[sid]["name"] = name
                else:
                    stop_to_parent[sid] = ps
                    defined_children[ps].add(sid)

    # Resolve canonical station_key & clean display name per parent
    for pid, pdata in parent_info.items():
        raw_name = pdata["name"]
        gnorm = norm_station(raw_name)
        skey = gtfs_id_to_key.get(pid) or gtfs_norm_to_key.get(gnorm) or gnorm
        pdata["station_key"] = skey
        pdata["id_norm"] = identity_norm(raw_name)
        if raw_name.strip().lower() in ("hauptbahnhof", "hbf", "bahnhof", "") and skey in station_meta:
            pdata["display_name"] = station_meta[skey].get("canonical_name") or raw_name
        else:
            pdata["display_name"] = raw_name

    # Merge co-located FV-only / FlixTrain duplicate parent IDs (e.g. arwx/Bremen Hbf -> e0u5/Bremen Hauptbahnhof,
    # bh51/Erfurt Hbf -> 1mbc/Erfurt, Hauptbahnhof, 8090/Leipzig FlixTrain -> 1inw, 8ib2/Basel Bad FlixTrain -> bngq)
    parent_alias: dict[str, str] = {}
    by_id_norm: dict[str, list[str]] = defaultdict(list)
    for pid, pdata in parent_info.items():
        if pdata["id_norm"] and not is_bus_only_stop(pdata["name"]):
            by_id_norm[pdata["id_norm"]].append(pid)

    for idn, pids in by_id_norm.items():
        if len(pids) < 2:
            continue
        # Prefer canonical non-FlixTrain RV/shared parent with most defined platforms
        pids_sorted = sorted(
            pids,
            key=lambda p: (
                "flixtrain" in parent_info[p]["name"].lower(),
                not parent_info[p]["in_rv"],
                -len(defined_children[p]),
                p,
            ),
        )
        canon_pid = pids_sorted[0]
        cp = parent_info[canon_pid]
        for other in pids_sorted[1:]:
            op = parent_info[other]
            if cp["lat"] != 0.0 and op["lat"] != 0.0:
                if haversine_km(cp["lat"], cp["lon"], op["lat"], op["lon"]) <= 0.45:
                    parent_alias[other] = canon_pid
                    defined_children[canon_pid].update(defined_children[other])

    if parent_alias:
        for sid, pid in list(stop_to_parent.items()):
            if pid in parent_alias:
                stop_to_parent[sid] = parent_alias[pid]
        for old_pid in parent_alias:
            parent_info.pop(old_pid, None)

    # Station-level graph aggregators
    station_out_neighbors: dict[str, set[str]] = defaultdict(set)
    station_in_neighbors: dict[str, set[str]] = defaultdict(set)
    station_lines: dict[str, set[str]] = defaultdict(set)
    station_cats: dict[str, set[str]] = defaultdict(set)

    # Directed segment aggregators
    segments: dict[tuple[str, str], dict[str, Any]] = {}

    def get_seg(u: str, v: str) -> dict[str, Any]:
        seg = segments.get((u, v))
        if seg is None:
            seg = {
                "n_daily_runs": 0.0,
                "cat_runs": {"ICE": 0.0, "IC": 0.0, "RE": 0.0, "RB": 0.0, "S": 0.0},
                "n_gtfs_trips": 0,
                "lines": set(),
                "durations": [],
                "duration_weights": [],
                "cat_durations": defaultdict(list),
                "cat_duration_weights": defaultdict(list),
            }
            segments[(u, v)] = seg
        return seg

    # Track FV leg departure/arrival timestamps to deduplicate DB Fernverkehr (Codesharing) in RV
    fv_leg_signatures: dict[tuple[str, str, int, int], set[int]] = defaultdict(set)

    for feed, zpath in (("fv", fv_path), ("rv", rv_path)):
        with zipfile.ZipFile(zpath) as z:
            agencies = {
                (r.get("agency_id") or "").strip(): (r.get("agency_name") or "").strip()
                for r in csv.DictReader(io.StringIO(z.read("agency.txt").decode("utf-8-sig")))
            }
            routes: dict[str, tuple[str, str, bool]] = {}
            for r in csv.DictReader(io.StringIO(z.read("routes.txt").decode("utf-8-sig"))):
                rid = (r.get("route_id") or "").strip()
                rshort = (r.get("route_short_name") or r.get("route_long_name") or "").strip()
                ag_name = agencies.get((r.get("agency_id") or "").strip(), "")
                if feed == "rv" and (
                    is_non_rail_agency(ag_name)
                    or ("verkehrsverbund rhein-neckar" in ag_name.lower() and rshort == "841")
                ):
                    continue
                cat, line_clean = classify_route(feed, rshort)
                is_codeshare = feed == "rv" and ("codeshar" in ag_name.lower() or cat in ("ICE", "IC"))
                routes[rid] = (cat, line_clean or rshort or feed.upper(), is_codeshare)

            svc_counts, n_days, svc_days = compute_service_day_weights(z)

            trips_meta: dict[str, tuple[str, str, float, bool, set[int]]] = {}
            for r in csv.DictReader(io.StringIO(z.read("trips.txt").decode("utf-8-sig"))):
                tid = (r.get("trip_id") or "").strip()
                rid = (r.get("route_id") or "").strip()
                sid = (r.get("service_id") or "").strip()
                if rid not in routes:
                    continue
                cat, line_clean, is_codeshare = routes[rid]
                days = svc_days.get(sid, set())
                w = (len(days) / n_days) if n_days > 0 else 0.0
                if w <= 0.0:
                    continue
                trips_meta[tid] = (cat, line_clean, w, is_codeshare, days)

            trip_stops: dict[str, list[tuple[int, str, float, float]]] = defaultdict(list)
            for r in csv.DictReader(io.StringIO(z.read("stop_times.txt").decode("utf-8-sig"))):
                tid = (r.get("trip_id") or "").strip()
                if tid not in trips_meta:
                    continue
                raw_sid = (r.get("stop_id") or "").strip()
                pid = stop_to_parent.get(raw_sid, raw_sid)
                if pid not in parent_info:
                    continue
                if raw_sid != pid:
                    used_children[pid].add(raw_sid)
                arr_m = parse_gtfs_time_min(r.get("arrival_time", ""))
                dep_m = parse_gtfs_time_min(r.get("departure_time", ""))
                if arr_m is None and dep_m is None:
                    continue
                if arr_m is None:
                    arr_m = dep_m
                if dep_m is None:
                    dep_m = arr_m
                try:
                    seq = int(r.get("stop_sequence") or 0)
                except ValueError:
                    seq = 0
                trip_stops[tid].append((seq, pid, float(arr_m), float(dep_m)))

            for tid, rows in trip_stops.items():
                if len(rows) < 2:
                    continue
                rows.sort(key=lambda x: x[0])
                cat, line_clean, w, is_codeshare, days = trips_meta[tid]

                # Collapse consecutive stops at same parent station
                cleaned: list[tuple[str, float, float]] = []
                for _, pid, am, dm in rows:
                    if cleaned and cleaned[-1][0] == pid:
                        prev_pid, prev_am, prev_dm = cleaned[-1]
                        cleaned[-1] = (prev_pid, prev_am, max(prev_dm, dm))
                    else:
                        cleaned.append((pid, am, dm))

                if len(cleaned) < 2:
                    continue

                for pid, _, _ in cleaned:
                    if not is_bus_only_stop(parent_info[pid]["name"]):
                        station_lines[pid].add(line_clean)
                        station_cats[pid].add(cat)

                for i in range(len(cleaned) - 1):
                    u, _, dep_u = cleaned[i]
                    v, arr_v, _ = cleaned[i + 1]
                    if u == v:
                        continue
                    if is_bus_only_stop(parent_info[u]["name"]) or is_bus_only_stop(parent_info[v]["name"]):
                        continue

                    station_out_neighbors[u].add(v)
                    station_in_neighbors[v].add(u)

                    sig = (u, v, int(round(dep_u)), int(round(arr_v)))
                    eff_w = w
                    if feed == "fv":
                        fv_leg_signatures[sig].update(days)
                    elif is_codeshare and sig in fv_leg_signatures:
                        # Avoid double-counting identical physical FV train already in fv_free.zip
                        overlap = len(days & fv_leg_signatures[sig])
                        eff_w = max(0.0, (len(days) - overlap) / n_days)

                    seg = get_seg(u, v)
                    seg["n_gtfs_trips"] += 1
                    seg["lines"].add(line_clean)
                    if eff_w > 0.0:
                        seg["n_daily_runs"] += eff_w
                        seg["cat_runs"][cat] += eff_w

                    raw_dt = arr_v - dep_u
                    if 0.0 <= raw_dt <= 420.0:
                        pu, pv = parent_info[u], parent_info[v]
                        d_km = haversine_km(pu["lat"], pu["lon"], pv["lat"], pv["lon"])
                        # Filter physically impossible GTFS schedule typos (0 min across >0.4 km, >305 km/h, or regional >180 km/h)
                        if raw_dt == 0.0 and d_km > 0.4:
                            continue
                        eff_dt = max(0.5, raw_dt)
                        leg_kmh = d_km / (eff_dt / 60.0)
                        if leg_kmh > 305.0:
                            continue
                        if cat in ("RE", "RB", "S") and d_km >= 1.5 and leg_kmh > 180.0:
                            continue
                        w_dt = eff_w if eff_w > 0.0 else w
                        seg["durations"].append(eff_dt)
                        seg["duration_weights"].append(w_dt)
                        seg["cat_durations"][cat].append(eff_dt)
                        seg["cat_duration_weights"][cat].append(w_dt)

    # Filter extreme low duration glitch outliers (e.g. FLX30 Magdeburg->Hannover 39m vs 81m median)
    # and clean up unused bus-only parents
    used_pids: set[str] = set()
    for (u, v), seg in segments.items():
        used_pids.add(u)
        used_pids.add(v)
        pu, pv = parent_info[u], parent_info[v]
        d_km = haversine_km(pu["lat"], pu["lon"], pv["lat"], pv["lon"])
        if len(seg["durations"]) >= 3:
            med_all = weighted_median(seg["durations"], seg["duration_weights"])
            kept = [
                (dt, wt)
                for dt, wt in zip(seg["durations"], seg["duration_weights"])
                if not (dt < 0.55 * med_all and (d_km / (dt / 60.0)) > 170.0)
            ]
            if kept:
                seg["durations"] = [x[0] for x in kept]
                seg["duration_weights"] = [x[1] for x in kept]
        for cat_k, cdurs in list(seg["cat_durations"].items()):
            cwts = seg["cat_duration_weights"][cat_k]
            if len(cdurs) >= 3:
                cmed = weighted_median(cdurs, cwts)
                ckept = [
                    (dt, wt)
                    for dt, wt in zip(cdurs, cwts)
                    if not (dt < 0.55 * cmed and (d_km / (dt / 60.0)) > 170.0)
                ]
                if ckept:
                    seg["cat_durations"][cat_k] = [x[0] for x in ckept]
                    seg["cat_duration_weights"][cat_k] = [x[1] for x in ckept]

    # Assemble station-level metadata
    stations_meta: dict[str, dict[str, Any]] = {}
    for pid, pdata in parent_info.items():
        n_plat = len(used_children[pid]) or len(defined_children[pid]) or 1
        cats = station_cats.get(pid, set())
        has_fv = bool(cats & {"ICE", "IC"})
        has_s = "S" in cats
        in_d = len(station_in_neighbors.get(pid, set()))
        out_d = len(station_out_neighbors.get(pid, set()))
        stations_meta[pid] = {
            **pdata,
            "in_deg": in_d,
            "out_deg": out_d,
            "n_lines": len(station_lines.get(pid, set())),
            "n_platforms": n_plat,
            "has_fv": has_fv,
            "has_s": has_s,
            "has_sbahn_and_fv": has_fv and has_s,
        }

    return segments, stations_meta


def compute_nonstop_overtaking_flags(
    segments: dict[tuple[str, str], dict[str, Any]],
    stations_meta: dict[str, dict[str, Any]],
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """Identify express bypass segments and local segments overflown by nonstop FV traffic via A*."""
    rv_adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
    seg_dist: dict[tuple[str, str], float] = {}

    for (u, v), seg in segments.items():
        pu, pv = stations_meta[u], stations_meta[v]
        d_km = haversine_km(pu["lat"], pu["lon"], pv["lat"], pv["lon"])
        seg_dist[(u, v)] = d_km
        rv_runs = seg["cat_runs"]["RE"] + seg["cat_runs"]["RB"] + seg["cat_runs"]["S"]
        if rv_runs > 0:
            rv_adj[u].append((v, max(0.2, d_km)))

    express_bypass_edges: set[tuple[str, str]] = set()
    overtaken_local_edges: set[tuple[str, str]] = set()

    for (u, v), seg in segments.items():
        fv_runs = seg["cat_runs"]["ICE"] + seg["cat_runs"]["IC"]
        if fv_runs <= 0:
            continue
        d_uv = seg_dist[(u, v)]
        if d_uv < 10.0 or u not in rv_adj:
            continue

        pv = stations_meta[v]
        v_lat, v_lon = pv["lat"], pv["lon"]
        max_dist = 1.45 * d_uv
        dist_map: dict[str, tuple[float, int]] = {u: (0.0, 0)}
        parent_map: dict[str, str] = {}
        pq_heap: list[tuple[float, float, int, str]] = [(d_uv, 0.0, 0, u)]
        found = False
        visited = 0
        visited_limit = 1500

        while pq_heap and visited < visited_limit:
            _, cur_g, cur_hops, cur = heapq.heappop(pq_heap)
            visited += 1
            if cur == v:
                if cur_hops >= 2:
                    found = True
                break
            if cur_g > dist_map[cur][0] or cur_hops >= 35:
                continue
            for nxt, w_km in rv_adj.get(cur, ()):
                ng = cur_g + w_km
                nh = cur_hops + 1
                if ng > max_dist:
                    continue
                pn = stations_meta[nxt]
                h_est = haversine_km(pn["lat"], pn["lon"], v_lat, v_lon)
                if ng + h_est > max_dist:
                    continue
                prev = dist_map.get(nxt)
                if prev is None or ng < prev[0]:
                    dist_map[nxt] = (ng, nh)
                    parent_map[nxt] = cur
                    heapq.heappush(pq_heap, (ng + h_est, ng, nh, nxt))

        if found:
            express_bypass_edges.add((u, v))
            cur = v
            while cur in parent_map:
                prv = parent_map[cur]
                overtaken_local_edges.add((prv, cur))
                cur = prv

    return express_bypass_edges, overtaken_local_edges


def fetch_overpass_self_hosted(
    top_midpoints: list[tuple[float, float]],
    overpass_url: str,
    max_budget_s: float = 18.0,
) -> tuple[list[dict[str, Any]], str]:
    """Query an explicitly configured self-hosted Overpass instance."""
    t0 = time.time()
    features: list[dict[str, Any]] = []
    chunk_size = 10

    for idx in range(0, min(len(top_midpoints), 60), chunk_size):
        if time.time() - t0 > max_budget_s:
            break
        chunk = top_midpoints[idx : idx + chunk_size]
        union = "\n".join(
            f'way(around:1200,{lat:.4f},{lon:.4f})["railway"="rail"]["usage"~"main|branch"];'
            for lat, lon in chunk
        )
        q = (
            '[out:csv(::id,::lat,::lon,tracks,maxspeed,usage,electrified,highspeed,ref,name;true;"|")]'
            f"[timeout:8];(\n{union}\n);out center;"
        )
        try:
            r = requests.post(
                overpass_url,
                data={"data": q},
                headers=DEFAULT_OVERPASS_HEADERS,
                timeout=9,
            )
            if r.status_code == 200 and r.content:
                text = r.content.decode("utf-8", errors="replace")
                reader = csv.DictReader(io.StringIO(text), delimiter="|")
                for row in reader:
                    try:
                        lat = float(row.get("@lat") or 0.0)
                        lon = float(row.get("@lon") or 0.0)
                    except ValueError:
                        continue
                    if lat == 0.0:
                        continue
                    ms_raw = (row.get("maxspeed") or "").strip()
                    ms = float(ms_raw) if ms_raw.isdigit() else None
                    tr_raw = (row.get("tracks") or "").strip()
                    tr = int(tr_raw) if tr_raw.isdigit() else None
                    elec = (row.get("electrified") or "").strip()
                    features.append(
                        {
                            "props": {
                                "usage": (row.get("usage") or "main").strip(),
                                "maxspeed": ms,
                                "passenger_lines": tr,
                                "highspeed": (row.get("highspeed") or "").strip().lower() == "yes",
                                "electrification_state": "no" if elec == "no" else ("present" if elec else None),
                                "ref": (row.get("ref") or "").strip() or None,
                                "name": (row.get("name") or "").strip() or None,
                            },
                            "pts": [(lat, lon), (lat, lon)],
                        }
                    )
        except requests.RequestException as exc:
            print(f"[warn] Self-hosted Overpass chunk {idx} failed ({overpass_url}): {exc}")
            continue

    if features:
        print(f"[overpass] Fetched {len(features):,} ways from self-hosted endpoint in {time.time() - t0:.2f}s")
        return features, "overpass"
    return [], "none"


def build_orm_spatial_index(
    features: list[dict[str, Any]],
) -> tuple[cKDTree | None, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Build a 3D ECEF cKDTree over sampled OpenRailwayMap feature points with local tangents."""
    if not features:
        return None, np.empty((0, 3)), np.empty((0, 2)), []

    sample_lats: list[float] = []
    sample_lons: list[float] = []
    sample_tangents: list[tuple[float, float]] = []
    sample_fidx: list[int] = []
    feat_meta: list[dict[str, Any]] = []

    for fidx, feat in enumerate(features):
        p = feat["props"]
        pts = feat["pts"]
        # Store compact metadata per feature
        ms = p.get("maxspeed")
        try:
            ms_f = float(ms) if ms is not None else np.nan
        except (TypeError, ValueError):
            ms_f = np.nan
        pl = p.get("passenger_lines")
        try:
            pl_i = int(pl) if pl is not None else 0
        except (TypeError, ValueError):
            pl_i = 0

        feat_meta.append(
            {
                "usage": p.get("usage") or "main",
                "maxspeed": ms_f,
                "highspeed": bool(p.get("highspeed", False)),
                "passenger_lines": pl_i,
                "preferred_direction": p.get("preferred_direction"),
                "electrification_state": p.get("electrification_state"),
                "train_protection": p.get("train_protection0"),
                "ref": p.get("ref"),
                "name": p.get("name"),
                "way_length": float(p.get("way_length") or 100.0),
            }
        )

        # Sample polyline segments (every vertex pair, subdividing long spans > 1.5km)
        cos_lat0 = math.cos(math.radians(pts[0][0]))
        for i in range(len(pts) - 1):
            a_lat, a_lon = pts[i]
            b_lat, b_lon = pts[i + 1]
            dx = (b_lon - a_lon) * cos_lat0
            dy = b_lat - a_lat
            norm = math.hypot(dx, dy)
            tx, ty = (dx / norm, dy / norm) if norm > 1e-9 else (1.0, 0.0)
            seg_km = haversine_km(a_lat, a_lon, b_lat, b_lon) if norm > 1e-9 else 0.0
            n_sub = max(1, min(8, int(seg_km / 1.2) + 1))
            for k in range(n_sub):
                t = (k + 0.5) / n_sub
                sample_lats.append(a_lat + t * (b_lat - a_lat))
                sample_lons.append(a_lon + t * (b_lon - a_lon))
                sample_tangents.append((tx, ty))
                sample_fidx.append(fidx)
        if len(pts) == 2 and pts[0] == pts[1]:
            # Point fallback (Overpass center)
            sample_lats.append(pts[0][0])
            sample_lons.append(pts[0][1])
            sample_tangents.append((0.0, 0.0))
            sample_fidx.append(fidx)

    lats_arr = np.asarray(sample_lats, dtype=np.float64)
    lons_arr = np.asarray(sample_lons, dtype=np.float64)
    ecef = latlon_to_ecef_m(lats_arr, lons_arr)
    tree = cKDTree(ecef)
    tangents_arr = np.asarray(sample_tangents, dtype=np.float64)
    fidx_arr = np.asarray(sample_fidx, dtype=np.int32)
    return tree, ecef, np.column_stack((lats_arr, lons_arr, tangents_arr, fidx_arr)), feat_meta


def infer_physical_fallback(
    d_km: float,
    min_sched_run_min: float,
    has_fv: bool,
    n_ice: float,
    n_s: float,
    undir_runs: float,
    has_passing_loop: bool,
) -> dict[str, Any]:
    """Physical fallback inference when OSM/ORM geometry is unavailable."""
    implied_rail_kmh = (d_km * 1.15) / max(0.5 / 60.0, min_sched_run_min / 60.0)
    implied_rail_kmh = max(40.0, min(300.0, implied_rail_kmh))
    # Snap to standard German rail speed tier
    tier_idx = int(np.argmin(np.abs(SPEED_TIERS - implied_rail_kmh)))
    # Add modest headroom above average scheduled speed for line maxspeed
    est_maxspeed = float(SPEED_TIERS[min(len(SPEED_TIERS) - 1, tier_idx + (1 if implied_rail_kmh >= 90 else 0))])
    if n_ice > 0 and d_km >= 35.0 and (d_km / max(1e-6, min_sched_run_min / 60.0)) >= 145.0:
        est_maxspeed = max(est_maxspeed, 250.0)
        is_nbs = True
    else:
        is_nbs = est_maxspeed >= 200.0

    usage = "main" if (has_fv or undir_runs >= 45.0 or est_maxspeed >= 120.0 or n_s > 0) else "branch"
    single_track = (usage == "branch") and (not has_fv) and (undir_runs < 65.0) and (est_maxspeed <= 100.0)
    tracks = 1 if single_track else (4 if undir_runs >= 260.0 else 2)
    electrified = has_fv or n_s > 0 or undir_runs >= 50.0 or est_maxspeed >= 120.0

    return {
        "tracks": tracks,
        "maxspeed": est_maxspeed,
        "usage": usage,
        "electrified": electrified,
        "is_highspeed_nbs": is_nbs,
        "single_track_proxy": single_track,
        "osm_matched": False,
        "osm_source": "gtfs_fallback",
        "osm_line_ref": None,
        "osm_line_name": None,
        "osm_train_protection": None,
    }


def enrich_undirected_segments_with_osm(
    undirected_keys: list[tuple[str, str]],
    undirected_stats: dict[tuple[str, str], dict[str, Any]],
    stations_meta: dict[str, dict[str, Any]],
    tree: cKDTree | None,
    sample_info: np.ndarray,
    feat_meta: list[dict[str, Any]],
    osm_source: str,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Match each undirected GTFS segment to OpenRailwayMap/OSM infrastructure attributes."""
    results: dict[tuple[str, str], dict[str, Any]] = {}

    if tree is None or len(feat_meta) == 0:
        for uk in undirected_keys:
            st = undirected_stats[uk]
            results[uk] = infer_physical_fallback(
                st["haversine_km"],
                st["min_sched_run_min"],
                st["has_fv"],
                st["n_ice_runs"],
                st["n_s_runs"],
                st["undirected_n_daily_runs"],
                st["has_passing_loop"],
            )
        return results

    s_lats = sample_info[:, 0]
    s_lons = sample_info[:, 1]
    s_tx = sample_info[:, 2]
    s_ty = sample_info[:, 3]
    s_fidx = sample_info[:, 4].astype(np.int32)
    s_ecef = latlon_to_ecef_m(s_lats, s_lons)

    for uk in undirected_keys:
        u, v = uk
        st = undirected_stats[uk]
        pu, pv = stations_meta[u], stations_meta[v]
        lat1, lon1 = pu["lat"], pu["lon"]
        lat2, lon2 = pv["lat"], pv["lon"]
        d_km = st["haversine_km"]
        min_run = st["min_sched_run_min"]
        straight_kmh = d_km / max(0.5 / 60.0, min_run / 60.0)

        fallback = infer_physical_fallback(
            d_km,
            min_run,
            st["has_fv"],
            st["n_ice_runs"],
            st["n_s_runs"],
            st["undirected_n_daily_runs"],
            st["has_passing_loop"],
        )

        # Sample points along segment chord (avoiding station throats when d_km > 2 km)
        if d_km <= 2.0:
            ts = [0.25, 0.5, 0.75]
            radius_m = 800.0
            end_r = 900.0
        elif d_km <= 20.0:
            ts = [0.2, 0.35, 0.5, 0.65, 0.8]
            radius_m = max(1000.0, min(3500.0, 0.22 * d_km * 1000.0))
            end_r = 1400.0
        else:
            ts = [0.15, 0.25, 0.35, 0.45, 0.5, 0.55, 0.65, 0.75, 0.85]
            radius_m = max(4000.0, min(16000.0, 0.20 * d_km * 1000.0))
            end_r = 2500.0

        u_ecef = latlon_to_ecef_m(np.array([lat1]), np.array([lon1]))[0]
        v_ecef = latlon_to_ecef_m(np.array([lat2]), np.array([lon2]))[0]
        end_hits = tree.query_ball_point(np.vstack((u_ecef, v_ecef)), r=end_r)
        u_refs = {
            str(feat_meta[int(s_fidx[si])]["ref"] or "").strip()
            for si in end_hits[0]
            if feat_meta[int(s_fidx[si])]["ref"]
        }
        v_refs = {
            str(feat_meta[int(s_fidx[si])]["ref"] or "").strip()
            for si in end_hits[1]
            if feat_meta[int(s_fidx[si])]["ref"]
        }

        q_lats = np.array([lat1 + t * (lat2 - lat1) for t in ts], dtype=np.float64)
        q_lons = np.array([lon1 + t * (lon2 - lon1) for t in ts], dtype=np.float64)
        q_ecef = latlon_to_ecef_m(q_lats, q_lons)

        hits_nested = tree.query_ball_point(q_ecef, r=radius_m)
        if not any(hits_nested):
            results[uk] = fallback
            continue

        # Map each candidate sample to best query point hit & compute chord-perpendicular distance
        sample_q_best_d: dict[int, float] = {}
        sample_q_mask: dict[int, int] = defaultdict(int)
        for qk, sub_hits in enumerate(hits_nested):
            if not sub_hits:
                continue
            sub_arr = np.asarray(sub_hits, dtype=np.int32)
            dq = np.linalg.norm(s_ecef[sub_arr] - q_ecef[qk], axis=1)
            for si, dval in zip(sub_arr, dq):
                si_int = int(si)
                sample_q_mask[si_int] |= 1 << qk
                prev_d = sample_q_best_d.get(si_int)
                if prev_d is None or float(dval) < prev_d:
                    sample_q_best_d[si_int] = float(dval)

        cand_arr = np.asarray(sorted(sample_q_best_d.keys()), dtype=np.int32)

        # Compute chord-perpendicular distance in 3D ECEF
        uv_vec = v_ecef - u_ecef
        uv_len = float(np.linalg.norm(uv_vec))
        c_ecef = s_ecef[cand_arr]
        if uv_len > 1.0:
            uv_dir = uv_vec / uv_len
            rel = c_ecef - u_ecef
            proj = np.clip(rel @ uv_dir, 0.0, uv_len)
            d_perp = np.linalg.norm(rel - proj[:, None] * uv_dir[None, :], axis=1)
            if d_km > 15.0:
                du = np.linalg.norm(c_ecef - u_ecef, axis=1)
                dv = np.linalg.norm(c_ecef - v_ecef, axis=1)
                ellipse_mask = (du + dv) <= (1.28 * max(1.0, d_km) * 1000.0)
                if np.any(ellipse_mask):
                    cand_arr = cand_arr[ellipse_mask]
                    d_perp = d_perp[ellipse_mask]
        else:
            d_perp = np.array([sample_q_best_d[int(si)] for si in cand_arr], dtype=np.float64)

        # Heading alignment filter
        cos_mid = math.cos(math.radians(0.5 * (lat1 + lat2)))
        seg_dx = (lon2 - lon1) * cos_mid
        seg_dy = lat2 - lat1
        seg_norm = math.hypot(seg_dx, seg_dy)
        if seg_norm > 1e-9:
            ux, uy = seg_dx / seg_norm, seg_dy / seg_norm
            dots = np.abs(s_tx[cand_arr] * ux + s_ty[cand_arr] * uy)
            is_pt = (s_tx[cand_arr] == 0.0) & (s_ty[cand_arr] == 0.0)
            aligned = (dots >= 0.50) | is_pt
            if np.sum(aligned) < 2:
                aligned = (dots >= 0.36) | is_pt
            if np.sum(aligned) >= 1:
                cand_arr = cand_arr[aligned]
                d_perp = d_perp[aligned]
                dots = dots[aligned]
            is_pt_post = (s_tx[cand_arr] == 0.0) & (s_ty[cand_arr] == 0.0)
            dots = np.where(is_pt_post, 0.7, dots)
        else:
            dots = np.ones(len(cand_arr), dtype=np.float64)

        if len(cand_arr) == 0:
            results[uk] = fallback
            continue

        # Proximity * alignment weight per sample (allow natural corridor bow on long segments)
        sigma_m = max(280.0, min(10000.0, 0.14 * d_km * 1000.0))
        sample_scores = np.exp(-0.5 * (d_perp / sigma_m) ** 2) * np.maximum(0.15, dots ** 2)

        # Aggregate per feature: best sample score + chord coverage bitmask
        feat_prox: dict[int, float] = {}
        feat_qmask: dict[int, int] = defaultdict(int)
        for si, sc in zip(cand_arr, sample_scores):
            si_int = int(si)
            fi = int(s_fidx[si_int])
            sc_f = float(sc)
            if fi not in feat_prox or sc_f > feat_prox[fi]:
                feat_prox[fi] = sc_f
            feat_qmask[fi] |= sample_q_mask[si_int]

        matched_fidxs = list(feat_prox.keys())
        matched_feats = [feat_meta[fi] for fi in matched_fidxs]
        if not matched_feats:
            results[uk] = fallback
            continue

        # Corridor selection via VzG ref coverage + endpoint anchor + proximity + service-class compatibility
        n_q = len(ts)
        by_ref: dict[str, list[int]] = defaultdict(list)
        for fi in matched_fidxs:
            r_key = str(feat_meta[fi]["ref"] or "").strip()
            if r_key:
                by_ref[r_key].append(fi)

        selected_fidxs = matched_fidxs
        if by_ref:
            ref_scores: dict[str, float] = {}
            for r_key, fis in by_ref.items():
                rmask = 0
                w_sum = 0.0
                prox_w = 0.0
                main_w = 0.0
                hs_r_w = 0.0
                ms_list = []
                for fi in fis:
                    fm = feat_meta[fi]
                    rmask |= feat_qmask[fi]
                    wl = max(10.0, fm["way_length"])
                    w_sum += wl
                    prox_w += wl * feat_prox[fi]
                    if fm["usage"] == "main":
                        main_w += wl
                    if fm["highspeed"] or (not math.isnan(fm["maxspeed"]) and fm["maxspeed"] >= 200.0):
                        hs_r_w += wl
                    if not math.isnan(fm["maxspeed"]) and fm["maxspeed"] > 0:
                        ms_list.append(fm["maxspeed"])
                cov = rmask.bit_count() / n_q
                mean_prox = prox_w / max(1.0, w_sum)
                main_frac = main_w / max(1.0, w_sum)
                hs_frac = hs_r_w / max(1.0, w_sum)
                ref_ms = max(ms_list) if ms_list else 100.0

                in_u = r_key in u_refs
                in_v = r_key in v_refs
                if in_u and in_v:
                    anchor = 2.4
                elif in_u or in_v:
                    anchor = 1.25
                else:
                    anchor = 0.60

                compat = 1.0
                if st["has_fv"] or st["undirected_n_daily_runs"] >= 45.0:
                    if main_frac >= 0.5:
                        compat *= 1.6
                    else:
                        compat *= 0.65
                if st["n_ice_runs"] > 0 and straight_kmh >= 120.0 and hs_frac >= 0.35:
                    compat *= 1.8
                if (not st["has_fv"]) and st["undirected_n_daily_runs"] < 40.0 and straight_kmh < 105.0:
                    if ref_ms >= 200.0 or hs_frac >= 0.5:
                        compat *= 0.22
                ref_scores[r_key] = ((cov + 0.15) ** 1.35) * mean_prox * anchor * compat

            best_ref_score = max(ref_scores.values())
            keep_refs = {rk for rk, rsc in ref_scores.items() if rsc >= 0.72 * best_ref_score}
            ref_pool_fidxs = [fi for rk in keep_refs for fi in by_ref[rk]]
            if ref_pool_fidxs:
                selected_fidxs = ref_pool_fidxs

        pool_fidxs = selected_fidxs
        main_fidxs = [fi for fi in pool_fidxs if feat_meta[fi]["usage"] == "main"]
        if (st["has_fv"] or st["undirected_n_daily_runs"] >= 45.0) and main_fidxs:
            pool_fidxs = main_fidxs

        hs_fidxs = [
            fi
            for fi in pool_fidxs
            if feat_meta[fi]["highspeed"]
            or (not math.isnan(feat_meta[fi]["maxspeed"]) and feat_meta[fi]["maxspeed"] >= 200.0)
        ]
        if st["n_ice_runs"] > 0 and straight_kmh >= 120.0 and len(hs_fidxs) >= 2:
            pool_fidxs = hs_fidxs

        pool = [feat_meta[fi] for fi in pool_fidxs]
        weights = np.array(
            [max(10.0, feat_meta[fi]["way_length"]) * (0.25 + feat_prox[fi]) for fi in pool_fidxs],
            dtype=np.float64,
        )

        # usage
        main_w = sum(w for f, w in zip(pool, weights) if f["usage"] == "main")
        branch_w = sum(w for f, w in zip(pool, weights) if f["usage"] == "branch")
        usage = "main" if (main_w >= branch_w or st["has_fv"]) else "branch"

        # maxspeed
        ms_vals = [f["maxspeed"] for f in pool if not math.isnan(f["maxspeed"]) and f["maxspeed"] > 0]
        ms_wts = [w for f, w in zip(pool, weights) if not math.isnan(f["maxspeed"]) and f["maxspeed"] > 0]
        if ms_vals:
            if st["has_fv"] and len(ms_vals) >= 3:
                order = np.argsort(ms_vals)
                sv = np.asarray(ms_vals)[order]
                sw = np.asarray(ms_wts)[order]
                cum = np.cumsum(sw) / sw.sum()
                idx70 = int(np.searchsorted(cum, 0.70))
                maxspeed = float(sv[min(idx70, len(sv) - 1)])
            else:
                maxspeed = weighted_median(ms_vals, ms_wts)
        else:
            maxspeed = fallback["maxspeed"]

        # highspeed NBS indicator (avoid tagging 60-140 km/h urban S-Bahn tunnels/throats as NBS)
        hs_w = sum(w for f, w in zip(pool, weights) if f["highspeed"])
        is_highspeed_nbs = bool(
            maxspeed >= 200.0
            or (hs_w / weights.sum() >= 0.40 and maxspeed >= 160.0 and st["has_fv"] and straight_kmh >= 110.0)
            or (st["n_ice_runs"] > 0 and d_km >= 35.0 and straight_kmh >= 150.0)
        )

        # electrified
        elec_yes = sum(w for f, w in zip(pool, weights) if f["electrification_state"] == "present")
        elec_no = sum(w for f, w in zip(pool, weights) if f["electrification_state"] == "no")
        if elec_yes + elec_no > 0:
            electrified = elec_yes >= elec_no
        else:
            electrified = fallback["electrified"]

        # tracks & single_track_proxy
        pl_vals = [f["passenger_lines"] for f in pool if f["passenger_lines"] > 0]
        pl_wts = [w for f, w in zip(pool, weights) if f["passenger_lines"] > 0]
        has_pref_dir = any(f["preferred_direction"] in ("forward", "backward") for f in pool)

        if pl_vals:
            tracks = int(round(weighted_median([float(x) for x in pl_vals], pl_wts)))
        elif has_pref_dir:
            tracks = 2
        else:
            tracks = fallback["tracks"]

        # Guard against impossible single-track assignments on high-frequency double-track mainlines
        if tracks == 1 and (st["undirected_n_daily_runs"] >= 110.0 or is_highspeed_nbs or has_pref_dir):
            tracks = 2
        single_track_proxy = tracks == 1

        # Representative VzG ref, line name, train protection
        ref_weights: dict[str, float] = defaultdict(float)
        name_weights: dict[str, float] = defaultdict(float)
        tp_weights: dict[str, float] = defaultdict(float)
        for f, w in zip(pool, weights):
            if f["ref"]:
                ref_weights[str(f["ref"])] += w
            if f["name"]:
                name_weights[str(f["name"])] += w
            if f["train_protection"]:
                tp_weights[str(f["train_protection"])] += w

        top_ref = max(ref_weights.items(), key=lambda kv: kv[1])[0] if ref_weights else None
        top_name = max(name_weights.items(), key=lambda kv: kv[1])[0] if name_weights else None
        top_tp = max(tp_weights.items(), key=lambda kv: kv[1])[0] if tp_weights else None

        results[uk] = {
            "tracks": int(tracks),
            "maxspeed": round(float(maxspeed), 1),
            "usage": usage,
            "electrified": bool(electrified),
            "is_highspeed_nbs": bool(is_highspeed_nbs),
            "single_track_proxy": bool(single_track_proxy),
            "osm_matched": True,
            "osm_source": osm_source,
            "osm_line_ref": top_ref,
            "osm_line_name": top_name,
            "osm_train_protection": top_tp,
        }

    return results


def build_corridor_topology(
    fv_path: Path,
    rv_path: Path,
    out_path: Path,
    skip_network: bool = False,
    overpass_url: str | None = None,
) -> pd.DataFrame:
    t0 = time.time()
    print("[1/4] Extracting GTFS rail segments from fv_free.zip + rv_free.zip...")
    segments, stations_meta = extract_gtfs_segments(fv_path, rv_path)
    print(f"      Extracted {len(segments):,} directed segments across {len(stations_meta):,} parent stations ({time.time() - t0:.2f}s).")

    print("[2/4] Computing nonstop express overtaking topology & undirected corridor summary...")
    express_bypass, overtaken_local = compute_nonstop_overtaking_flags(segments, stations_meta)
    print(f"      Express bypass segments: {len(express_bypass):,}, overtaken local segments: {len(overtaken_local):,}.")

    # Build undirected aggregate inputs for OSM matching
    undirected_keys: list[tuple[str, str]] = []
    undirected_stats: dict[tuple[str, str], dict[str, Any]] = {}

    for (u, v) in segments:
        uk = (u, v) if u < v else (v, u)
        if uk in undirected_stats:
            continue
        undirected_keys.append(uk)
        pu, pv = stations_meta[uk[0]], stations_meta[uk[1]]
        d_km = haversine_km(pu["lat"], pu["lon"], pv["lat"], pv["lon"])
        s_uv = segments.get((uk[0], uk[1]))
        s_vu = segments.get((uk[1], uk[0]))

        def sum_cat(cat: str) -> float:
            return (s_uv["cat_runs"][cat] if s_uv else 0.0) + (s_vu["cat_runs"][cat] if s_vu else 0.0)

        n_ice = sum_cat("ICE")
        n_ic = sum_cat("IC")
        n_s = sum_cat("S")
        undir_runs = (s_uv["n_daily_runs"] if s_uv else 0.0) + (s_vu["n_daily_runs"] if s_vu else 0.0)
        durs = []
        if s_uv and s_uv["durations"]:
            durs.extend(s_uv["durations"])
        if s_vu and s_vu["durations"]:
            durs.extend(s_vu["durations"])
        min_run = min(durs) if durs else max(1.0, d_km / 1.5)

        has_pass = (
            pu["n_platforms"] >= 3
            or pv["n_platforms"] >= 3
            or pu["out_deg"] >= 3
            or pv["out_deg"] >= 3
        )
        undirected_stats[uk] = {
            "haversine_km": d_km,
            "min_sched_run_min": min_run,
            "has_fv": (n_ice + n_ic) > 0,
            "n_ice_runs": n_ice,
            "n_s_runs": n_s,
            "undirected_n_daily_runs": undir_runs,
            "has_passing_loop": has_pass,
        }

    print(f"[3/4] Enriching {len(undirected_keys):,} undirected corridors with OSM/OpenRailwayMap attributes...")
    features: list[dict[str, Any]] = []
    osm_source = "none"
    if not skip_network and overpass_url:
        # Query only an explicitly configured self-hosted Overpass instance.
        ranked = sorted(
            undirected_keys,
            key=lambda uk: undirected_stats[uk]["undirected_n_daily_runs"],
            reverse=True,
        )[:60]
        mids = [
            (
                0.5 * (stations_meta[u]["lat"] + stations_meta[v]["lat"]),
                0.5 * (stations_meta[u]["lon"] + stations_meta[v]["lon"]),
            )
            for u, v in ranked
        ]
        features, osm_source = fetch_overpass_self_hosted(mids, overpass_url)
    elif not skip_network:
        print(
            "[osm] No --overpass-url supplied; skipping remote fetch to respect "
            "public ORM/Overpass usage policies (using offline GTFS physical inference)."
        )

    tree, _, sample_info, feat_meta = build_orm_spatial_index(features)
    osm_by_uk = enrich_undirected_segments_with_osm(
        undirected_keys,
        undirected_stats,
        stations_meta,
        tree,
        sample_info,
        feat_meta,
        osm_source,
    )

    print("[4/4] Assembling directed corridor_topology table and writing Parquet...")
    records: list[dict[str, Any]] = []
    cats_list = ("ICE", "IC", "RE", "RB", "S")

    for (u, v), seg in sorted(segments.items()):
        pu = stations_meta[u]
        pv = stations_meta[v]
        uk = (u, v) if u < v else (v, u)
        osm = osm_by_uk[uk]
        d_km = haversine_km(pu["lat"], pu["lon"], pv["lat"], pv["lon"])

        is_bidir = (v, u) in segments
        undir_id = f"{uk[0]}|{uk[1]}"
        sk_u = pu["station_key"]
        sk_v = pv["station_key"]
        undir_sk_pair = f"{min(sk_u, sk_v)}|{max(sk_u, sk_v)}"

        n_ice = seg["cat_runs"]["ICE"]
        n_ic = seg["cat_runs"]["IC"]
        n_re = seg["cat_runs"]["RE"]
        n_rb = seg["cat_runs"]["RB"]
        n_s = seg["cat_runs"]["S"]
        n_daily = seg["n_daily_runs"]
        undir_runs = undirected_stats[uk]["undirected_n_daily_runs"]

        # Dominant category by daily runs (tie-break by CAT_PRIORITY)
        dom_cat = max(
            cats_list,
            key=lambda c: (seg["cat_runs"][c], CAT_PRIORITY[c]),
        )

        has_fv = (n_ice + n_ic) > 0.0
        has_rv = (n_re + n_rb + n_s) > 0.0
        has_mixed = has_fv and has_rv
        has_nonstop_overtaking = (
            has_mixed
            or ((u, v) in express_bypass)
            or ((u, v) in overtaken_local)
        )

        # Overall scheduled run times
        durs = seg["durations"]
        dwts = seg["duration_weights"]
        if durs:
            t_min = float(min(durs))
            t_med = weighted_median(durs, dwts)
        else:
            t_min = max(1.0, round(d_km / 1.5, 2))
            t_med = t_min
        reserve = max(0.0, t_med - t_min)
        reserve_pct = reserve / max(0.5, t_min)
        implied_kmh = d_km / max(0.5 / 60.0, t_min / 60.0)

        # Passing loop indicators (station-level + single-track crossing loop rule)
        single_trk = osm["single_track_proxy"]
        from_pass = bool(
            pu["n_platforms"] >= 3
            or pu["out_deg"] >= 3
            or pu["in_deg"] >= 3
            or (single_trk and pu["n_platforms"] >= 2)
        )
        to_pass = bool(
            pv["n_platforms"] >= 3
            or pv["out_deg"] >= 3
            or pv["in_deg"] >= 3
            or (single_trk and pv["n_platforms"] >= 2)
        )

        rec: dict[str, Any] = {
            "from_gtfs_id": u,
            "to_gtfs_id": v,
            "undirected_id": undir_id,
            "from_station_key": sk_u,
            "to_station_key": sk_v,
            "undirected_station_pair": undir_sk_pair,
            "from_name": pu["display_name"],
            "to_name": pv["display_name"],
            "is_bidirectional": bool(is_bidir),
            "from_lat": round(float(pu["lat"]), 6),
            "from_lon": round(float(pu["lon"]), 6),
            "to_lat": round(float(pv["lat"]), 6),
            "to_lon": round(float(pv["lon"]), 6),
            "haversine_km": round(float(d_km), 3),
            "n_daily_runs": round(float(n_daily), 2),
            "n_ice_runs": round(float(n_ice), 2),
            "n_ic_runs": round(float(n_ic), 2),
            "n_re_runs": round(float(n_re), 2),
            "n_rb_runs": round(float(n_rb), 2),
            "n_s_runs": round(float(n_s), 2),
            "undirected_n_daily_runs": round(float(undir_runs), 2),
            "n_gtfs_trips": int(seg["n_gtfs_trips"]),
            "n_segment_lines": int(len(seg["lines"])),
            "dominant_cat": dom_cat,
            "has_fv_traffic": bool(has_fv),
            "has_mixed_traffic": bool(has_mixed),
            "has_nonstop_overtaking_traffic": bool(has_nonstop_overtaking),
            "t_min_gtfs": round(float(t_min), 2),
            "min_sched_run_min": round(float(t_min), 2),
            "median_sched_run_min": round(float(t_med), 2),
            "sched_reserve_min": round(float(reserve), 2),
            "sched_reserve_pct": round(float(reserve_pct), 4),
            "implied_max_straight_kmh": round(float(min(400.0, implied_kmh)), 1),
        }

        for cat in cats_list:
            cl = cat.lower()
            cdurs = seg["cat_durations"].get(cat)
            cwts = seg["cat_duration_weights"].get(cat)
            if cdurs:
                cmin = float(min(cdurs))
                cmed = weighted_median(cdurs, cwts)
                rec[f"min_sched_run_{cl}"] = round(cmin, 2)
                rec[f"median_sched_run_{cl}"] = round(cmed, 2)
                rec[f"sched_reserve_{cl}"] = round(max(0.0, cmed - t_min), 2)
            else:
                rec[f"min_sched_run_{cl}"] = None
                rec[f"median_sched_run_{cl}"] = None
                rec[f"sched_reserve_{cl}"] = None

        rec.update(
            {
                "from_in_deg": int(pu["in_deg"]),
                "from_out_deg": int(pu["out_deg"]),
                "to_in_deg": int(pv["in_deg"]),
                "to_out_deg": int(pv["out_deg"]),
                "from_n_lines": int(pu["n_lines"]),
                "to_n_lines": int(pv["n_lines"]),
                "from_n_platforms": int(pu["n_platforms"]),
                "to_n_platforms": int(pv["n_platforms"]),
                "from_has_sbahn_and_fv": bool(pu["has_sbahn_and_fv"]),
                "to_has_sbahn_and_fv": bool(pv["has_sbahn_and_fv"]),
                "from_has_passing_loop": from_pass,
                "to_has_passing_loop": to_pass,
                "has_passing_loop": bool(from_pass or to_pass),
                "tracks": osm["tracks"],
                "maxspeed": osm["maxspeed"],
                "usage": osm["usage"],
                "electrified": osm["electrified"],
                "is_highspeed_nbs": osm["is_highspeed_nbs"],
                "single_track_proxy": osm["single_track_proxy"],
                "osm_matched": osm["osm_matched"],
                "osm_source": osm["osm_source"],
                "osm_line_ref": osm["osm_line_ref"],
                "osm_line_name": osm["osm_line_name"],
                "osm_train_protection": osm["osm_train_protection"],
            }
        )
        records.append(rec)

    df = pd.DataFrame.from_records(records)
    # Enforce clean Arrow column types
    int32_cols = [
        "n_segment_lines",
        "from_in_deg",
        "from_out_deg",
        "to_in_deg",
        "to_out_deg",
        "from_n_lines",
        "to_n_lines",
        "from_n_platforms",
        "to_n_platforms",
        "tracks",
    ]
    for c in int32_cols:
        df[c] = df[c].astype("int32")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, out_path, compression="zstd")
    dt = time.time() - t0
    print(
        f"[ok] Wrote {len(df):,} rows x {len(df.columns)} cols -> {out_path} "
        f"({out_path.stat().st_size / (1024 * 1024):.2f} MiB) in {dt:.2f}s"
    )
    return df


def print_verification_summary(df: pd.DataFrame) -> None:
    print("\n=== Corridor Topology Verification ===")
    print(f"Total directed segments: {len(df):,}")
    print(f"Unique undirected segments: {df['undirected_id'].nunique():,}")
    print(f"Bidirectional segments: {int(df['is_bidirectional'].sum()):,} ({100 * df['is_bidirectional'].mean():.1f}%)")
    print(f"OSM matched segments: {int(df['osm_matched'].sum()):,} ({100 * df['osm_matched'].mean():.1f}%)")
    print(f"OSM sources: {df['osm_source'].value_counts().to_dict()}")
    print(f"Usage split: {df['usage'].value_counts().to_dict()}")
    print(f"Tracks split: {df['tracks'].value_counts().sort_index().to_dict()}")
    print(f"High-speed NBS segments: {int(df['is_highspeed_nbs'].sum()):,}")
    print(f"Single-track proxy segments: {int(df['single_track_proxy'].sum()):,}")
    print(f"Electrified segments: {int(df['electrified'].sum()):,} ({100 * df['electrified'].mean():.1f}%)")
    print(f"Nonstop overtaking traffic segments: {int(df['has_nonstop_overtaking_traffic'].sum()):,}")
    print(f"Passing-loop segments: {int(df['has_passing_loop'].sum()):,}")

    core_cols = [
        "from_gtfs_id", "to_gtfs_id", "from_station_key", "to_station_key",
        "haversine_km", "n_daily_runs", "min_sched_run_min", "median_sched_run_min",
        "sched_reserve_min", "tracks", "maxspeed", "usage", "electrified",
        "is_highspeed_nbs", "single_track_proxy", "has_passing_loop",
    ]
    null_rates = {c: int(df[c].isna().sum()) for c in core_cols}
    print(f"Core column null counts: {null_rates}")

    # Sample corridor checks
    sample_pairs = [
        ("Schifferstadt -> Limburgerhof", "schifferstadt", "limburgerhof"),
        ("Schifferstadt -> Ludwigshafen", "schifferstadt", "ludwigshafen rhein hbf"),
        ("Ludwigshafen -> Mannheim", "ludwigshafen rhein mitte", "mannheim hbf"),
        ("Mannheim -> Stuttgart (NBS)", "mannheim hbf", "stuttgart hbf"),
        ("Stuttgart -> Stuttgart-Vaihingen", "stuttgart hbf", "stuttgart vaihingen"),
        ("Stuttgart -> Böblingen (IC)", "stuttgart hbf", "boeblingen"),
        ("Gäufelden -> Bondorf", "gaeufelden", "bondorf b herrenberg"),
        ("Frankfurt -> Mannheim (Riedbahn)", "frankfurt main hbf", "mannheim hbf"),
        ("Berlin -> Spandau", "berlin hbf", "berlin spandau"),
        ("Hannover -> Bielefeld", "hannover hbf", "bielefeld hbf"),
        ("Wuppertal -> Köln", "wuppertal hbf", "koeln hbf"),
        ("Düsseldorf -> Köln", "duesseldorf hbf", "koeln hbf"),
    ]
    print("\n=== Sample Corridor Segments ===")
    for label, fk, tk in sample_pairs:
        sub = df[(df["from_station_key"] == fk) & (df["to_station_key"] == tk)]
        if sub.empty:
            sub = df[
                df["from_station_key"].str.contains(fk.split()[0], na=False)
                & df["to_station_key"].str.contains(tk.split()[0], na=False)
            ]
        if sub.empty:
            print(f"  [MISS] {label} ({fk} -> {tk})")
            continue
        r = sub.sort_values("n_daily_runs", ascending=False).iloc[0]
        print(
            f"  {label}: {r['from_name']} -> {r['to_name']} | "
            f"{r['haversine_km']:.1f}km | runs={r['n_daily_runs']:.1f}/d "
            f"(ICE={r['n_ice_runs']:.1f}, IC={r['n_ic_runs']:.1f}, RE={r['n_re_runs']:.1f}, RB={r['n_rb_runs']:.1f}, S={r['n_s_runs']:.1f}) | "
            f"t_min={r['min_sched_run_min']:.1f}m med={r['median_sched_run_min']:.1f}m res={r['sched_reserve_min']:.1f}m | "
            f"tracks={r['tracks']} vmax={r['maxspeed']} usage={r['usage']} elec={r['electrified']} "
            f"nbs={r['is_highspeed_nbs']} 1trk={r['single_track_proxy']} overtake={r['has_nonstop_overtaking_traffic']} "
            f"loop={r['has_passing_loop']} ref={r['osm_line_ref']} ({r['osm_line_name']})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fv", type=Path, default=RAW_DIR / "fv_free.zip")
    parser.add_argument("--rv", type=Path, default=RAW_DIR / "rv_free.zip")
    parser.add_argument("--out", type=Path, default=PROC_DIR / "corridor_topology.parquet")
    parser.add_argument("--skip-network", action="store_true", help="Use offline GTFS physical inference only")
    parser.add_argument(
        "--overpass-url",
        type=str,
        default=None,
        help="Optional URL of a self-hosted Overpass API interpreter endpoint",
    )
    args = parser.parse_args()

    df = build_corridor_topology(
        args.fv,
        args.rv,
        args.out,
        skip_network=args.skip_network,
        overpass_url=args.overpass_url,
    )
    print_verification_summary(df)


if __name__ == "__main__":
    main()
