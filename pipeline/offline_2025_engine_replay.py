"""Offline 2025 held-out day replay compiler & scorer for Resilient Transit Router.

Inspects `~/Downloads/2025.tar` (clean exit-0 no-op with `status="incomplete_archive"`
if truncated unless `--allow-partial` or `--parquet-path` is given), compiles a held-out
day's parquet into standard GTFS zips (`fv_free.zip`, `rv_free.zip`) + causal 2-min
GTFS-RT `.pb` frames (using a pure-Python protobuf wire encoder) + optional `.rtrp`
snapshots, queries an isolated `OFFLINE_REPLAY_MODE=1` engine on `127.0.0.1:18089`,
and scores predictions against 100% uncensored `is_final == True` ground truth.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import pyarrow.parquet as pq

BERLIN_TZ = ZoneInfo("Europe/Berlin")
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BINARY = REPO_ROOT / "engine" / "target-replay" / "release" / "resilient-transit-router"
DEFAULT_COPULA_CONFIG = (
    REPO_ROOT / "data" / "processed" / "models_v4" / "iter9_ens" / "student_t_copula_params.json"
)
DEFAULT_TAR_PATH = Path.home() / "Downloads" / "2025.tar"

REQUIRED_PARQUET_COLS: tuple[str, ...] = (
    "trip_id",
    "stop_id",
    "stop_sequence",
    "time_schedule",
    "time_real",
    "update_timestamp",
    "is_cancelled",
    "is_final",
    "is_arrival",
    "is_regional",
    "category",
    "number",
    "line",
    "lat",
    "lon",
    "delay",
)

TIEF_EVA_ALIASES: dict[str, str] = {
    "8098105": "Frankfurt (Main) Hbf (tief)",
    "8098261": "München Hbf (tief)",
    "8098096": "Stuttgart Hbf (tief)",
    "8098549": "Hamburg Hbf (S-Bahn)",
    "8098160": "Berlin Hbf (tief)",
    "8098205": "Köln Hbf (tief)",
    "8098082": "Düsseldorf Hbf (tief)",
    "8098249": "Leipzig Hbf (tief)",
}


# ---------------------------------------------------------------------------
# Proxy-disabled HTTP helpers for 127.0.0.1
# ---------------------------------------------------------------------------

_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    data: bytes | None = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with _LOCAL_OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body) if body else {"error": body}
        except json.JSONDecodeError:
            parsed = {"error": body}
        return exc.code, parsed


# ---------------------------------------------------------------------------
# Pure-Python GTFS-RT v2 Protobuf Wire Encoder (zero google.protobuf dep)
# ---------------------------------------------------------------------------


def _pb_varint(v: int) -> bytes:
    v &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_field_bytes(field_num: int, data: bytes) -> bytes:
    return _pb_varint((field_num << 3) | 2) + _pb_varint(len(data)) + data


def _pb_field_varint(field_num: int, v: int) -> bytes:
    return _pb_varint((field_num << 3) | 0) + _pb_varint(v)


def encode_gtfs_rt_pb(
    feed_timestamp: int,
    trip_updates: list[dict[str, Any]],
    *,
    version: str = "2.0",
    incrementality: int = 0,
) -> bytes:
    """Encode a GTFS-Realtime v2 FeedMessage into protobuf wire bytes."""
    header = (
        _pb_field_bytes(1, version.encode("utf-8"))
        + _pb_field_varint(2, int(incrementality))
        + _pb_field_varint(3, int(feed_timestamp))
    )
    chunks = [_pb_field_bytes(1, header)]
    for idx, upd in enumerate(trip_updates):
        td = _pb_field_bytes(1, str(upd["trip_id"]).encode("utf-8"))
        if upd.get("start_time"):
            td += _pb_field_bytes(2, str(upd["start_time"]).encode("utf-8"))
        if upd.get("start_date"):
            td += _pb_field_bytes(3, str(upd["start_date"]).encode("utf-8"))
        if upd.get("canceled"):
            td += _pb_field_varint(4, 3)  # TripDescriptor.ScheduleRelationship.CANCELED
        elif upd.get("schedule_relationship") is not None:
            td += _pb_field_varint(4, int(upd["schedule_relationship"]))
        if upd.get("route_id"):
            td += _pb_field_bytes(5, str(upd["route_id"]).encode("utf-8"))

        tu = _pb_field_bytes(1, td)
        for stop in upd.get("stops", ()):
            stu = b""
            if stop.get("stop_sequence") is not None:
                stu += _pb_field_varint(1, int(stop["stop_sequence"]))
            arr = stop.get("arrival")
            if isinstance(arr, dict) and (arr.get("delay") is not None or arr.get("time") is not None):
                ev = b""
                if arr.get("delay") is not None:
                    ev += _pb_field_varint(1, int(arr["delay"]))
                if arr.get("time") is not None:
                    ev += _pb_field_varint(2, int(arr["time"]))
                stu += _pb_field_bytes(2, ev)
            dep = stop.get("departure")
            if isinstance(dep, dict) and (dep.get("delay") is not None or dep.get("time") is not None):
                ev = b""
                if dep.get("delay") is not None:
                    ev += _pb_field_varint(1, int(dep["delay"]))
                if dep.get("time") is not None:
                    ev += _pb_field_varint(2, int(dep["time"]))
                stu += _pb_field_bytes(3, ev)
            if stop.get("stop_id") is not None:
                stu += _pb_field_bytes(4, str(stop["stop_id"]).encode("utf-8"))
            if stop.get("skipped"):
                stu += _pb_field_varint(5, 1)  # StopTimeUpdate.ScheduleRelationship.SKIPPED
            elif stop.get("schedule_relationship") is not None:
                stu += _pb_field_varint(5, int(stop["schedule_relationship"]))
            tu += _pb_field_bytes(2, stu)

        if upd.get("timestamp") is not None:
            tu += _pb_field_varint(4, int(upd["timestamp"]))
        if upd.get("delay") is not None:
            tu += _pb_field_varint(5, int(upd["delay"]))

        ent_id = str(upd.get("entity_id") or f"e{idx}")
        ent = _pb_field_bytes(1, ent_id.encode("utf-8")) + _pb_field_bytes(3, tu)
        chunks.append(_pb_field_bytes(2, ent))
    return b"".join(chunks)


# ---------------------------------------------------------------------------
# Tar Archive Completeness Check
# ---------------------------------------------------------------------------


def inspect_tar_archive(tar_path: Path) -> dict[str, Any]:
    """Inspect a tar archive for truncation/incompleteness without extracting all payloads."""
    p = Path(tar_path).expanduser()
    if not p.exists():
        return {
            "status": "incomplete_archive",
            "reason": "missing_archive",
            "tar_path": str(p),
            "file_size": 0,
            "member_count": 0,
            "complete_members": [],
        }

    file_size = p.stat().st_size
    if file_size == 0:
        return {
            "status": "incomplete_archive",
            "reason": "empty_archive",
            "tar_path": str(p),
            "file_size": 0,
            "member_count": 0,
            "complete_members": [],
        }

    complete_members: list[str] = []
    member_count = 0
    try:
        with tarfile.open(p, "r:*") as tf:
            last_end = 0
            for member in tf:
                member_count += 1
                padded = ((member.size + 511) // 512) * 512
                end_pos = member.offset_data + padded
                if end_pos > file_size:
                    return {
                        "status": "incomplete_archive",
                        "reason": f"truncated_member:{member.name}",
                        "tar_path": str(p),
                        "file_size": file_size,
                        "member_count": member_count - 1,
                        "complete_members": complete_members,
                    }
                last_end = max(last_end, end_pos)
                if member.isfile():
                    complete_members.append(member.name)
            # Check for missing 1024-byte EOF trailer on uncompressed tar archives
            if p.suffix == ".tar" and last_end + 1024 > file_size:
                return {
                    "status": "incomplete_archive",
                    "reason": "missing_eof_trailer",
                    "tar_path": str(p),
                    "file_size": file_size,
                    "member_count": member_count,
                    "complete_members": complete_members,
                }
    except (tarfile.TarError, EOFError, OSError) as exc:
        return {
            "status": "incomplete_archive",
            "reason": f"{type(exc).__name__}: {exc}",
            "tar_path": str(p),
            "file_size": file_size,
            "member_count": member_count,
            "complete_members": complete_members,
        }

    if member_count == 0:
        return {
            "status": "incomplete_archive",
            "reason": "no_members",
            "tar_path": str(p),
            "file_size": file_size,
            "member_count": 0,
            "complete_members": [],
        }

    return {
        "status": "complete",
        "reason": "ok",
        "tar_path": str(p),
        "file_size": file_size,
        "member_count": member_count,
        "complete_members": complete_members,
    }


def extract_parquet_from_tar(
    tar_path: Path,
    dest_dir: Path,
    target_date: str | None = None,
) -> tuple[Path, str]:
    """Extract a complete day parquet member from `tar_path` into `dest_dir`."""
    p = Path(tar_path).expanduser()
    file_size = p.stat().st_size
    chosen_name: str | None = None
    chosen_date: str | None = None

    with tarfile.open(p, "r:*") as tf:
        try:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".parquet"):
                    continue
                padded = ((member.size + 511) // 512) * 512
                if member.offset_data + padded > file_size:
                    break
                m = re.search(r"(\d{4}-\d{2}-\d{2})", Path(member.name).name)
                m_date = m.group(1) if m else None
                if target_date is not None:
                    if m_date == target_date:
                        chosen_name = member.name
                        chosen_date = m_date
                        break
                elif chosen_name is None:
                    chosen_name = member.name
                    chosen_date = m_date
                    break
        except (tarfile.TarError, EOFError):
            pass

        if chosen_name is None:
            raise FileNotFoundError(
                f"No complete parquet member found in {p}"
                + (f" for date={target_date}" if target_date else "")
            )

    # Re-open cleanly to extract the verified complete member
    out_path = dest_dir / Path(chosen_name).name
    with tarfile.open(p, "r:*") as tf:
        for member in tf:
            if member.name == chosen_name:
                src = tf.extractfile(member)
                if src is None:
                    raise RuntimeError(f"Could not read member {chosen_name}")
                with open(out_path, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                break

    if chosen_date is None:
        chosen_date = infer_date_from_parquet(out_path)
    return out_path, chosen_date


# ---------------------------------------------------------------------------
# Station Name Index & GTFS + Protobuf Compilation
# ---------------------------------------------------------------------------


def load_station_name_index(stations_csv: Path | None = None) -> dict[str, str]:
    """Load EVA -> station name mapping from `data/raw/stations.csv` (db_id first, then uic)."""
    names = dict(TIEF_EVA_ALIASES)
    csv_path = stations_csv or (REPO_ROOT / "data" / "raw" / "stations.csv")
    if not csv_path.exists():
        return names
    uic_fallback: dict[str, str] = {}
    with open(csv_path, "r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter=";")
        for row in reader:
            name = (row.get("name") or "").strip()
            if not name:
                continue
            db_id = (row.get("db_id") or "").strip().lstrip("0")
            uic = (row.get("uic") or "").strip().lstrip("0")
            if db_id and db_id not in names:
                names[db_id] = name
            if uic and uic not in uic_fallback:
                uic_fallback[uic] = name
    for k, v in uic_fallback.items():
        names.setdefault(k, v)
    return names


def infer_date_from_parquet(parquet_path: Path) -> str:
    """Infer Berlin service_date (YYYY-MM-DD) from filename or parquet `time_schedule`."""
    m = re.search(r"(\d{4}-\d{2}-\d{2})", parquet_path.name)
    if m:
        return m.group(1)
    tbl = pq.read_table(parquet_path, columns=["time_schedule"])
    if len(tbl) == 0:
        raise ValueError(f"Empty parquet: {parquet_path}")
    ts = tbl["time_schedule"][0].as_py()
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(BERLIN_TZ).strftime("%Y-%m-%d")


def _format_gtfs_hms(epoch_sec: int, day_start_epoch: int) -> str | None:
    rel = int(epoch_sec - day_start_epoch)
    if rel < 0:
        return None
    h = rel // 3600
    m = (rel % 3600) // 60
    s = rel % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _format_route_short(cat: str, number: str, line: str) -> str:
    c = (cat or "").strip()
    n = (number or "").strip()
    ln = (line or "").strip()
    if c.upper() in ("ICE", "IC", "EC", "ECE", "NJ", "EN", "FLX", "TGV", "RJ", "RJX"):
        return f"{c} {n}".strip() if n else c
    if ln:
        if ln.upper().startswith(c.upper()):
            return ln
        return f"{c} {ln}".strip() if c else ln
    return f"{c} {n}".strip() if (c or n) else "TRAIN"


def _write_gtfs_zip(
    zip_path: Path,
    stops_rows: list[tuple[str, str, float, float]],
    routes_rows: list[tuple[str, str, str, int]],
    trips_rows: list[tuple[str, str, str]],
    stop_times_rows: list[tuple[str, str, str, str, int]],
    cal_start_yyyymmdd: str,
    cal_end_yyyymmdd: str,
) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "agency.txt",
            "agency_id,agency_name,agency_url,agency_timezone\n"
            "DB,Deutsche Bahn Replay,https://bahn.de,Europe/Berlin\n",
        )
        zf.writestr(
            "calendar.txt",
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            f"S1,1,1,1,1,1,1,1,{cal_start_yyyymmdd},{cal_end_yyyymmdd}\n",
        )

        stops_io = io.StringIO()
        w = csv.writer(stops_io, lineterminator="\n")
        w.writerow(["stop_id", "stop_name", "stop_lat", "stop_lon", "location_type", "parent_station"])
        for sid, sname, lat, lon in stops_rows:
            w.writerow([sid, sname, f"{lat:.6f}", f"{lon:.6f}", "1", ""])
        zf.writestr("stops.txt", stops_io.getvalue())

        routes_io = io.StringIO()
        w = csv.writer(routes_io, lineterminator="\n")
        w.writerow(["route_id", "agency_id", "route_short_name", "route_long_name", "route_type"])
        for rid, rshort, rlong, rtype in routes_rows:
            w.writerow([rid, "DB", rshort, rlong, str(rtype)])
        zf.writestr("routes.txt", routes_io.getvalue())

        trips_io = io.StringIO()
        w = csv.writer(trips_io, lineterminator="\n")
        w.writerow(["route_id", "service_id", "trip_id"])
        for rid, sid, tid in trips_rows:
            w.writerow([rid, sid, tid])
        zf.writestr("trips.txt", trips_io.getvalue())

        st_io = io.StringIO()
        w = csv.writer(st_io, lineterminator="\n")
        w.writerow(["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"])
        for tid, arr_hms, dep_hms, sid, seq in stop_times_rows:
            w.writerow([tid, arr_hms, dep_hms, sid, str(seq)])
        zf.writestr("stop_times.txt", st_io.getvalue())

    zip_path.write_bytes(buf.getvalue())


@dataclass
class CompiledDay:
    service_date: str
    fv_zip: Path
    rv_zip: Path
    parquet_path: Path
    day_start_ts: int
    day_end_ts: int
    n_fv_trips: int
    n_rv_trips: int
    n_stops: int
    sample_od_candidates: list[dict[str, Any]]
    ground_truth_by_seq: dict[tuple[str, int, bool], dict[str, Any]]
    ground_truth_by_stop: dict[tuple[str, str, bool], dict[str, Any]]


def compile_parquet_to_gtfs_and_gt(
    parquet_path: Path,
    out_dir: Path,
    service_date: str | None = None,
    stations_csv: Path | None = None,
) -> CompiledDay:
    """Compile a 2025 parquet file into `fv_free.zip`, `rv_free.zip`, and `is_final == True` GT."""
    out_dir.mkdir(parents=True, exist_ok=True)
    svc_date = service_date or infer_date_from_parquet(parquet_path)
    d = date.fromisoformat(svc_date)
    day_start_dt = datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=BERLIN_TZ)
    day_start_ts = int(day_start_dt.timestamp())
    cal_start = (d - timedelta(days=1)).strftime("%Y%m%d")
    cal_end = (d + timedelta(days=1)).strftime("%Y%m%d")

    station_names = load_station_name_index(stations_csv)
    pq_sql = str(parquet_path).replace("'", "''")

    con = duckdb.connect(":memory:")
    try:
        # 1. Extract static stop_times skeleton per (trip_id, stop_sequence)
        sched_rows = con.execute(
            f"""
            SELECT
                CAST(trip_id AS VARCHAR) AS tid,
                CAST(stop_sequence AS INTEGER) AS seq,
                CAST(stop_id AS VARCHAR) AS sid,
                BOOL_OR(COALESCE(is_regional, FALSE)) AS is_reg,
                COALESCE(MAX(category), '') AS cat,
                COALESCE(MAX(number), '') AS num,
                COALESCE(MAX(line), '') AS line_str,
                AVG(lat) AS lat,
                AVG(lon) AS lon,
                MIN(CASE WHEN is_arrival THEN epoch(CAST(time_schedule AS TIMESTAMPTZ)) END) AS arr_sched_s,
                MIN(CASE WHEN NOT is_arrival THEN epoch(CAST(time_schedule AS TIMESTAMPTZ)) END) AS dep_sched_s
            FROM read_parquet('{pq_sql}')
            GROUP BY 1, 2, 3
            ORDER BY 1, 2
            """
        ).fetchall()

        # 2. Extract 100% uncensored is_final == True ground truth
        gt_rows = con.execute(
            f"""
            SELECT
                CAST(trip_id AS VARCHAR) AS tid,
                CAST(stop_sequence AS INTEGER) AS seq,
                CAST(stop_id AS VARCHAR) AS sid,
                COALESCE(is_arrival, FALSE) AS is_arr,
                ARG_MAX(COALESCE(is_cancelled, FALSE), update_timestamp) AS canceled,
                ARG_MAX(
                    COALESCE(
                        CAST(delay AS DOUBLE),
                        epoch(CAST(time_real AS TIMESTAMPTZ)) - epoch(CAST(time_schedule AS TIMESTAMPTZ))
                    ),
                    update_timestamp
                ) AS delay_sec,
                ARG_MAX(epoch(CAST(time_schedule AS TIMESTAMPTZ)), update_timestamp) AS sched_s,
                ARG_MAX(epoch(CAST(time_real AS TIMESTAMPTZ)), update_timestamp) AS real_s
            FROM read_parquet('{pq_sql}')
            WHERE is_final = TRUE
            GROUP BY 1, 2, 3, 4
            """
        ).fetchall()
    finally:
        con.close()

    # Group stops by trip
    trips_stops: dict[str, list[tuple[int, str, bool, str, str, str, float, float, int, int]]] = {}
    for tid, seq, sid, is_reg, cat, num, line_str, lat, lon, arr_s, dep_s in sched_rows:
        if arr_s is None and dep_s is None:
            continue
        a_s = int(round(arr_s if arr_s is not None else dep_s))
        d_s = int(round(dep_s if dep_s is not None else arr_s))
        if d_s < a_s:
            d_s = a_s
        if a_s < day_start_ts or d_s < day_start_ts:
            continue
        lat_f = float(lat) if lat is not None and math.isfinite(float(lat)) else 50.0
        lon_f = float(lon) if lon is not None and math.isfinite(float(lon)) else 8.6
        trips_stops.setdefault(tid, []).append(
            (int(seq), sid, bool(is_reg), cat, num, line_str, lat_f, lon_f, a_s, d_s)
        )

    fv_stops: dict[str, tuple[str, str, float, float]] = {}
    rv_stops: dict[str, tuple[str, str, float, float]] = {}
    fv_routes: dict[str, tuple[str, str, str, int]] = {}
    rv_routes: dict[str, tuple[str, str, str, int]] = {}
    fv_trips: list[tuple[str, str, str]] = []
    rv_trips: list[tuple[str, str, str]] = []
    fv_stop_times: list[tuple[str, str, str, str, int]] = []
    rv_stop_times: list[tuple[str, str, str, str, int]] = []

    od_candidates: list[dict[str, Any]] = []
    min_ts = None
    max_ts = None

    for tid, rows in sorted(trips_stops.items()):
        rows.sort(key=lambda r: r[0])
        if len(rows) < 2:
            continue
        # Deduplicate stop_sequence if multiple stop_ids appeared
        seen_seq: set[int] = set()
        dedup_rows = []
        for r in rows:
            if r[0] not in seen_seq:
                seen_seq.add(r[0])
                dedup_rows.append(r)
        if len(dedup_rows) < 2:
            continue

        is_reg = any(r[2] for r in dedup_rows)
        _, _, _, cat, num, line_str, _, _, first_arr, first_dep = dedup_rows[0]
        rshort = _format_route_short(cat, num, line_str)
        rtype = 3 if cat.strip().lower() == "bus" else 2
        rid = f"R_{rshort}"

        stops_dict = rv_stops if is_reg else fv_stops
        routes_dict = rv_routes if is_reg else fv_routes
        trips_list = rv_trips if is_reg else fv_trips
        st_list = rv_stop_times if is_reg else fv_stop_times

        if rid not in routes_dict:
            routes_dict[rid] = (rid, rshort, rshort, rtype)
        trips_list.append((rid, "S1", tid))

        for seq, sid, _, _, _, _, lat_f, lon_f, a_s, d_s in dedup_rows:
            a_hms = _format_gtfs_hms(a_s, day_start_ts)
            d_hms = _format_gtfs_hms(d_s, day_start_ts)
            if a_hms is None or d_hms is None:
                continue
            if sid not in stops_dict:
                clean_sid = sid.lstrip("0") or sid
                sname = station_names.get(sid) or station_names.get(clean_sid) or f"Station {sid}"
                stops_dict[sid] = (sid, sname, lat_f, lon_f)
            st_list.append((tid, a_hms, d_hms, sid, seq))
            min_ts = a_s if min_ts is None else min(min_ts, a_s)
            max_ts = d_s if max_ts is None else max(max_ts, d_s)

        # Record OD candidate from origin -> destination or mid stop -> dest
        o_row = dedup_rows[0]
        d_row = dedup_rows[-1]
        if o_row[1] != d_row[1] and d_row[8] > o_row[9]:
            dep_rel_min = (o_row[9] - day_start_ts) // 60
            if 0 <= dep_rel_min < 24 * 60:
                od_candidates.append(
                    {
                        "trip_id": tid,
                        "from_id": o_row[1],
                        "to_id": d_row[1],
                        "dep_ts": o_row[9],
                        "arr_ts": d_row[8],
                        "dep_min": int(dep_rel_min),
                        "is_regional": is_reg,
                    }
                )

    fv_zip = out_dir / "fv_free.zip"
    rv_zip = out_dir / "rv_free.zip"
    _write_gtfs_zip(
        fv_zip,
        sorted(fv_stops.values()),
        sorted(fv_routes.values()),
        fv_trips,
        fv_stop_times,
        cal_start,
        cal_end,
    )
    _write_gtfs_zip(
        rv_zip,
        sorted(rv_stops.values()),
        sorted(rv_routes.values()),
        rv_trips,
        rv_stop_times,
        cal_start,
        cal_end,
    )

    gt_by_seq: dict[tuple[str, int, bool], dict[str, Any]] = {}
    gt_by_stop: dict[tuple[str, str, bool], dict[str, Any]] = {}
    for tid, seq, sid, is_arr, canceled, delay_sec, sched_s, real_s in gt_rows:
        delay_s_f = float(delay_sec) if delay_sec is not None else 0.0
        rec = {
            "trip_id": tid,
            "stop_sequence": int(seq),
            "stop_id": sid,
            "is_arrival": bool(is_arr),
            "is_cancelled": bool(canceled),
            "delay_sec": delay_s_f,
            "delay_min": delay_s_f / 60.0,
            "sched_ts": float(sched_s) if sched_s is not None else None,
            "real_ts": float(real_s) if real_s is not None else None,
        }
        gt_by_seq[(tid, int(seq), bool(is_arr))] = rec
        gt_by_stop[(tid, sid, bool(is_arr))] = rec

    return CompiledDay(
        service_date=svc_date,
        fv_zip=fv_zip,
        rv_zip=rv_zip,
        parquet_path=parquet_path,
        day_start_ts=min_ts if min_ts is not None else day_start_ts,
        day_end_ts=max_ts if max_ts is not None else day_start_ts + 86400,
        n_fv_trips=len(fv_trips),
        n_rv_trips=len(rv_trips),
        n_stops=len(set(fv_stops) | set(rv_stops)),
        sample_od_candidates=od_candidates,
        ground_truth_by_seq=gt_by_seq,
        ground_truth_by_stop=gt_by_stop,
    )


def build_causal_pb_frame_bytes(
    parquet_path: Path,
    frame_ts: int,
    service_date_yyyymmdd: str,
) -> tuple[bytes, int]:
    """Build a strictly causal GTFS-RT v2 `.pb` frame using only `update_timestamp <= frame_ts`."""
    pq_sql = str(parquet_path).replace("'", "''")
    con = duckdb.connect(":memory:")
    try:
        rows = con.execute(
            f"""
            SELECT
                CAST(trip_id AS VARCHAR) AS tid,
                CAST(stop_sequence AS INTEGER) AS seq,
                CAST(stop_id AS VARCHAR) AS sid,
                COALESCE(is_arrival, FALSE) AS is_arr,
                ARG_MAX(COALESCE(is_cancelled, FALSE), update_timestamp) AS canceled,
                ARG_MAX(
                    COALESCE(
                        CAST(delay AS INTEGER),
                        CAST(ROUND(epoch(CAST(time_real AS TIMESTAMPTZ)) - epoch(CAST(time_schedule AS TIMESTAMPTZ))) AS INTEGER)
                    ),
                    update_timestamp
                ) AS delay_sec,
                ARG_MAX(CAST(ROUND(epoch(CAST(time_real AS TIMESTAMPTZ))) AS BIGINT), update_timestamp) AS real_ts,
                MAX(CAST(ROUND(epoch(CAST(update_timestamp AS TIMESTAMPTZ))) AS BIGINT)) AS upd_ts
            FROM read_parquet('{pq_sql}')
            WHERE epoch(CAST(update_timestamp AS TIMESTAMPTZ)) <= {int(frame_ts)}
            GROUP BY 1, 2, 3, 4
            ORDER BY 1, 2, 4
            """
        ).fetchall()
    finally:
        con.close()

    by_trip: dict[str, dict[int, dict[str, Any]]] = {}
    trip_upd_ts: dict[str, int] = {}
    for tid, seq, sid, is_arr, canceled, delay_sec, real_ts, upd_ts in rows:
        stops_map = by_trip.setdefault(tid, {})
        entry = stops_map.setdefault(
            int(seq),
            {
                "stop_sequence": int(seq),
                "stop_id": sid,
                "skipped": False,
                "arr_canceled": None,
                "dep_canceled": None,
                "arrival": None,
                "departure": None,
            },
        )
        ev = {
            "delay": int(delay_sec) if delay_sec is not None else 0,
            "time": int(real_ts) if real_ts is not None else None,
        }
        if is_arr:
            entry["arr_canceled"] = bool(canceled)
            if not canceled:
                entry["arrival"] = ev
        else:
            entry["dep_canceled"] = bool(canceled)
            if not canceled:
                entry["departure"] = ev
        if upd_ts is not None:
            trip_upd_ts[tid] = max(trip_upd_ts.get(tid, 0), int(upd_ts))

    trip_updates: list[dict[str, Any]] = []
    for tid in sorted(by_trip):
        stops_list = []
        for s in sorted(by_trip[tid]):
            st = by_trip[tid][s]
            ac, dc = st.pop("arr_canceled"), st.pop("dep_canceled")
            st["skipped"] = bool((ac is True or dc is True) and ac is not False and dc is not False)
            stops_list.append(st)
        all_skipped = bool(stops_list) and all(st["skipped"] for st in stops_list)
        trip_updates.append(
            {
                "trip_id": tid,
                "start_date": service_date_yyyymmdd,
                "canceled": all_skipped,
                "timestamp": trip_upd_ts.get(tid, frame_ts),
                "stops": stops_list,
            }
        )

    pb_bytes = encode_gtfs_rt_pb(frame_ts, trip_updates)
    return pb_bytes, len(trip_updates)


def compile_2min_frames(
    parquet_path: Path,
    frames_dir: Path,
    service_date: str,
    timestamps: list[int] | None = None,
    *,
    start_ts: int | None = None,
    end_ts: int | None = None,
    step_sec: int = 120,
) -> list[dict[str, Any]]:
    """Compile causal 2-min `.pb` frames for `timestamps` or `[start_ts, end_ts]`."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    svc_yyyymmdd = service_date.replace("-", "")
    if timestamps is None:
        if start_ts is None or end_ts is None:
            raise ValueError("Either timestamps or (start_ts, end_ts) must be provided")
        step = max(1, int(step_sec))
        ts_list = list(range(int(start_ts), int(end_ts) + 1, step))
    else:
        ts_list = sorted(set(int(t) for t in timestamps))

    compiled: list[dict[str, Any]] = []
    for ts in ts_list:
        pb_path = frames_dir / f"frame_{ts}.pb"
        pb_bytes, n_entities = build_causal_pb_frame_bytes(parquet_path, ts, svc_yyyymmdd)
        pb_path.write_bytes(pb_bytes)
        compiled.append({"frame_ts": ts, "pb_path": pb_path, "n_entities": n_entities})
    return compiled


# ---------------------------------------------------------------------------
# Engine Lifecycle & Ground Truth Scoring
# ---------------------------------------------------------------------------


def _prepare_engine_workdir(compiled: CompiledDay, workdir: Path) -> None:
    raw_dir = workdir / "data" / "raw"
    proc_dir = workdir / "data" / "processed"
    web_dir = workdir / "web"
    (workdir / "rt_cache").mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    web_dir.mkdir(parents=True, exist_ok=True)
    (web_dir / "index.html").write_text("<html><body>offline-replay</body></html>", encoding="utf-8")

    shutil.copy2(compiled.fv_zip, raw_dir / "fv_free.zip")
    shutil.copy2(compiled.rv_zip, raw_dir / "rv_free.zip")
    shutil.copy2(REPO_ROOT / "data" / "processed" / "delay_model.json", proc_dir / "delay_model.json")
    for name in (
        "calendar_ferien_de.json",
        "cross_border_stations.json",
        "hub_platforms.json",
        "systemanschluss_holds.json",
        "transfer_times.json",
    ):
        src = REPO_ROOT / "data" / name
        if src.exists():
            shutil.copy2(src, workdir / "data" / name)


def _wait_for_health(base_url: str, proc: subprocess.Popen[bytes], timeout_sec: float = 60.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_err = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Replay engine exited prematurely with code {proc.returncode}")
        try:
            code, data = _http_json(f"{base_url}/api/health", timeout=2.0)
            if code == 200 and data.get("status") == "ok":
                return data
            last_err = f"HTTP {code}: {data}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.25)
    raise TimeoutError(f"Timed out waiting for engine /api/health at {base_url}: {last_err}")


def score_itineraries_against_gt(
    route_resp: dict[str, Any],
    compiled: CompiledDay,
    query_ts: int,
) -> dict[str, Any]:
    """Score `/api/route` itineraries against `is_final == True` ground truth."""
    itins = route_resp.get("itineraries") or []
    d = date.fromisoformat(compiled.service_date)
    day_start_ts = int(datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=BERLIN_TZ).timestamp())

    scored_itins: list[dict[str, Any]] = []
    leg_abs_errs: list[float] = []
    itin_abs_errs: list[float] = []
    p90_hits: list[int] = []
    cancel_pred_pos = 0
    cancel_true_pos = 0
    cancel_tp = 0

    for itin in itins:
        legs = itin.get("legs") or []
        if not legs:
            continue
        metrics = itin.get("metrics") or {}
        pred_exp_arr = metrics.get("expected_arr_min")
        pred_p90_arr = metrics.get("p90_arr_min")
        pred_canceled = bool(itin.get("is_canceled", False))

        real_canceled = False
        missed_transfer = False
        prev_real_arr_min: float | None = None
        transfers = itin.get("transfer_nodes") or []
        all_legs_matched = True
        last_real_arr_min: float | None = None

        for idx, leg in enumerate(legs):
            full_tid = str(leg.get("trip_id") or "")
            if full_tid.endswith("+1"):
                all_legs_matched = False
                continue
            raw_tid = str(leg.get("raw_trip_id") or "")
            if not raw_tid:
                raw_tid = full_tid.split(":", 1)[-1]
            from_id = str(leg.get("from_id") or "").split("::", 1)[0]
            to_id = str(leg.get("to_id") or "").split("::", 1)[0]

            gt_arr = compiled.ground_truth_by_stop.get((raw_tid, to_id, True))
            gt_dep = compiled.ground_truth_by_stop.get((raw_tid, from_id, False))
            if gt_arr is None:
                all_legs_matched = False
                continue
            if gt_arr.get("sched_ts") is not None:
                gt_arr_sched_min = (float(gt_arr["sched_ts"]) - day_start_ts) / 60.0
                if abs(float(leg["arr_min"]) - gt_arr_sched_min) > 60.0:
                    all_legs_matched = False
                    continue
            if gt_dep is not None and gt_dep.get("sched_ts") is not None:
                gt_dep_sched_min = (float(gt_dep["sched_ts"]) - day_start_ts) / 60.0
                if abs(float(leg["dep_min"]) - gt_dep_sched_min) > 60.0:
                    gt_dep = None

            if gt_arr["is_cancelled"] or (gt_dep is not None and gt_dep["is_cancelled"]):
                real_canceled = True

            if gt_arr["real_ts"] is not None:
                real_arr_min = (float(gt_arr["real_ts"]) - day_start_ts) / 60.0
            else:
                real_arr_min = float(leg["arr_min"]) + float(gt_arr["delay_min"])

            pred_leg_arr_min = float(leg["arr_min"]) + float(leg.get("expected_arr_delay_min") or 0.0)
            leg_abs_errs.append(abs(pred_leg_arr_min - real_arr_min))
            last_real_arr_min = real_arr_min

            if idx > 0 and prev_real_arr_min is not None:
                min_walk = 2.0
                if idx - 1 < len(transfers):
                    min_walk = float(transfers[idx - 1].get("min_transfer_min") or 2.0)
                if gt_dep is not None and gt_dep["real_ts"] is not None:
                    real_dep_min = (float(gt_dep["real_ts"]) - day_start_ts) / 60.0
                elif gt_dep is not None:
                    real_dep_min = float(leg["dep_min"]) + float(gt_dep["delay_min"])
                else:
                    real_dep_min = float(leg["dep_min"])
                if prev_real_arr_min + min_walk > real_dep_min:
                    missed_transfer = True
            prev_real_arr_min = real_arr_min

        if pred_canceled:
            cancel_pred_pos += 1
        if real_canceled:
            cancel_true_pos += 1
        if pred_canceled and real_canceled:
            cancel_tp += 1

        itin_err = None
        p90_ok = None
        if all_legs_matched and last_real_arr_min is not None and not real_canceled and not missed_transfer:
            if pred_exp_arr is not None:
                itin_err = abs(float(pred_exp_arr) - last_real_arr_min)
                itin_abs_errs.append(itin_err)
            if pred_p90_arr is not None:
                p90_ok = 1 if last_real_arr_min <= float(pred_p90_arr) + 1e-9 else 0
                p90_hits.append(p90_ok)

        scored_itins.append(
            {
                "id": itin.get("id"),
                "pred_canceled": pred_canceled,
                "real_canceled": real_canceled,
                "missed_transfer": missed_transfer,
                "real_arr_min": last_real_arr_min,
                "pred_expected_arr_min": pred_exp_arr,
                "pred_p90_arr_min": pred_p90_arr,
                "itin_abs_err_min": itin_err,
                "p90_hit": p90_ok,
            }
        )

    return {
        "query_ts": query_ts,
        "n_itineraries": len(itins),
        "n_scored_legs": len(leg_abs_errs),
        "n_scored_itineraries": len(itin_abs_errs),
        "leg_abs_errs": leg_abs_errs,
        "itin_abs_errs": itin_abs_errs,
        "p90_hits": p90_hits,
        "cancel_pred_pos": cancel_pred_pos,
        "cancel_true_pos": cancel_true_pos,
        "cancel_tp": cancel_tp,
        "itineraries": scored_itins,
    }


def _find_rtrp_for_ts(rtrp_dir: Path | None, frame_ts: int) -> Path | None:
    if rtrp_dir is None or not rtrp_dir.exists():
        return None
    for cand in (
        rtrp_dir / f"{frame_ts}.rtrp",
        rtrp_dir / f"snapshot_{frame_ts}.rtrp",
        rtrp_dir / f"frame_{frame_ts}.rtrp",
    ):
        if cand.exists():
            return cand
    return None


def run_2025_replay(
    *,
    tar_path: Path = DEFAULT_TAR_PATH,
    parquet_path: Path | None = None,
    target_date: str | None = None,
    n_queries: int = 25,
    port: int = 18089,
    allow_partial: bool = False,
    binary: Path = DEFAULT_BINARY,
    rtrp_dir: Path | None = None,
    copula_config: Path = DEFAULT_COPULA_CONFIG,
    work_dir: Path | None = None,
    step_sec: int = 120,
    compile_only: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run offline 2025 replay (or return clean incomplete_archive status if tar is truncated)."""
    if parquet_path is None and not allow_partial:
        info = inspect_tar_archive(tar_path)
        if info["status"] != "complete":
            return info

    tmp_ctx = tempfile.TemporaryDirectory(prefix="rtr_2025_replay_") if work_dir is None else None
    base_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)  # type: ignore[arg-type]
    base_dir.mkdir(parents=True, exist_ok=True)

    try:
        if parquet_path is not None:
            pq_file = Path(parquet_path).expanduser()
            if not pq_file.exists():
                raise FileNotFoundError(f"Parquet file not found: {pq_file}")
            svc_date = target_date or infer_date_from_parquet(pq_file)
        else:
            extract_dir = base_dir / "extracted"
            extract_dir.mkdir(parents=True, exist_ok=True)
            pq_file, svc_date = extract_parquet_from_tar(tar_path, extract_dir, target_date)

        compiled = compile_parquet_to_gtfs_and_gt(
            pq_file,
            base_dir / "gtfs",
            service_date=svc_date,
        )

        # Sample queries across scheduled trips with a realistic 30-min pre-departure lead
        rng = random.Random(seed)
        cands = list(compiled.sample_od_candidates)
        rng.shuffle(cands)
        selected = cands[: max(1, int(n_queries))]
        step = max(1, int(step_sec))
        query_plan: list[tuple[dict[str, Any], int]] = []
        for cand in selected:
            q_ts = max(compiled.day_start_ts, int(cand["dep_ts"]) - 30 * 60)
            frame_ts = (q_ts // step) * step
            query_plan.append((cand, frame_ts))

        frame_timestamps = sorted({fts for _, fts in query_plan})
        if not frame_timestamps:
            frame_timestamps = [(compiled.day_start_ts // step) * step]
        compiled_frames = compile_2min_frames(
            pq_file,
            base_dir / "frames",
            compiled.service_date,
            timestamps=frame_timestamps,
        )
        frame_by_ts = {f["frame_ts"]: f["pb_path"] for f in compiled_frames}

        if compile_only:
            return {
                "status": "compiled",
                "service_date": compiled.service_date,
                "n_fv_trips": compiled.n_fv_trips,
                "n_rv_trips": compiled.n_rv_trips,
                "n_stops": compiled.n_stops,
                "n_frames": len(compiled_frames),
                "n_ground_truth_records": len(compiled.ground_truth_by_seq),
                "fv_zip": str(compiled.fv_zip),
                "rv_zip": str(compiled.rv_zip),
                "frames_dir": str(base_dir / "frames"),
            }

        bin_path = Path(binary)
        if not bin_path.exists():
            raise FileNotFoundError(f"Replay binary not found: {bin_path}")

        engine_work = base_dir / "engine_work"
        _prepare_engine_workdir(compiled, engine_work)

        env = os.environ.copy()
        env["HOST"] = "127.0.0.1"
        env["PORT"] = str(int(port))
        env["OFFLINE_REPLAY_MODE"] = "1"
        env["OFFLINE_REPLAY_DATE"] = compiled.service_date
        env["RT_CACHE_DIR"] = str(engine_work / "rt_cache")
        if copula_config.exists():
            env["RTRP_COPULA_CONFIG_PATH"] = str(copula_config)

        base_url = f"http://127.0.0.1:{int(port)}"
        proc = subprocess.Popen(
            [str(bin_path)],
            cwd=str(engine_work),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        try:
            health = _wait_for_health(base_url, proc)
            all_leg_errs: list[float] = []
            all_itin_errs: list[float] = []
            all_p90_hits: list[int] = []
            cancel_pred = 0
            cancel_true = 0
            cancel_tp = 0
            n_ok = 0
            n_errors = 0

            for cand, frame_ts in query_plan:
                pb_path = frame_by_ts[frame_ts]
                rtrp_path = _find_rtrp_for_ts(rtrp_dir, frame_ts)
                load_payload: dict[str, Any] = {
                    "date": compiled.service_date,
                    "pb_path": str(pb_path),
                    "now_ts": int(frame_ts),
                    "clear_rtrp": rtrp_path is None,
                    "retain_passed_stops": False,
                }
                if rtrp_path is not None:
                    load_payload["rtrp_path"] = str(rtrp_path)
                st_code, _ = _http_json(f"{base_url}/api/rt/load_frame", method="POST", payload=load_payload)
                if st_code != 200:
                    n_errors += 1
                    continue

                min_dep_m = max(0, int(cand["dep_min"]) - 5)
                max_dep_m = min(29 * 60 + 59, int(cand["dep_min"]) + 60)
                qs = urllib.parse.urlencode(
                    {
                        "from": cand["from_id"],
                        "to": cand["to_id"],
                        "date": compiled.service_date,
                        "min_dep": f"{min_dep_m // 60:02d}:{min_dep_m % 60:02d}",
                        "max_dep": f"{max_dep_m // 60:02d}:{max_dep_m % 60:02d}",
                    }
                )
                r_code, route_resp = _http_json(f"{base_url}/api/route?{qs}")
                if r_code != 200:
                    n_errors += 1
                    continue
                n_ok += 1
                scored = score_itineraries_against_gt(route_resp, compiled, frame_ts)
                all_leg_errs.extend(scored["leg_abs_errs"])
                all_itin_errs.extend(scored["itin_abs_errs"])
                all_p90_hits.extend(scored["p90_hits"])
                cancel_pred += scored["cancel_pred_pos"]
                cancel_true += scored["cancel_true_pos"]
                cancel_tp += scored["cancel_tp"]

            return {
                "status": "ok",
                "service_date": compiled.service_date,
                "git_sha": health.get("git_sha"),
                "n_queries_requested": len(query_plan),
                "n_queries_succeeded": n_ok,
                "n_queries_failed": n_errors,
                "n_scored_legs": len(all_leg_errs),
                "n_scored_itineraries": len(all_itin_errs),
                "leg_arr_mae_min": (sum(all_leg_errs) / len(all_leg_errs)) if all_leg_errs else None,
                "itinerary_arr_mae_min": (sum(all_itin_errs) / len(all_itin_errs)) if all_itin_errs else None,
                "p90_coverage": (sum(all_p90_hits) / len(all_p90_hits)) if all_p90_hits else None,
                "cancel_recall": (cancel_tp / cancel_true) if cancel_true > 0 else None,
                "cancel_precision": (cancel_tp / cancel_pred) if cancel_pred > 0 else None,
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline 2025 held-out day engine replay & scoring")
    parser.add_argument("--tar-path", type=Path, default=DEFAULT_TAR_PATH)
    parser.add_argument("--parquet-path", type=Path, default=None)
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument("--n-queries", type=int, default=25)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--rtrp-dir", type=Path, default=None)
    parser.add_argument("--copula-config", type=Path, default=DEFAULT_COPULA_CONFIG)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--step-sec", type=int, default=120)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    result = run_2025_replay(
        tar_path=args.tar_path,
        parquet_path=args.parquet_path,
        target_date=args.date,
        n_queries=args.n_queries,
        port=args.port,
        allow_partial=args.allow_partial,
        binary=args.binary,
        rtrp_dir=args.rtrp_dir,
        copula_config=args.copula_config,
        work_dir=args.work_dir,
        step_sec=args.step_sec,
        compile_only=args.compile_only,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
