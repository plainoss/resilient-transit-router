"""Ground-truth and station-resolution utilities for live-audit and offline-replay.

Provides:
- `StaticGtfsCache`: Rolling 3-day (`[D-1, D, D+1]`) cache over `fv_free.zip` and
  `rv_free.zip` resolving `(trip_id/raw_trip_id, station_id, dep/arr_min, service_date)`
  to exact 0-based `pos`, `gtfs_stop_sequence`, `child_stop_id`, `sibling_child_ids`,
  `terminus_name`, `route_short`, `train_cat`, and `(lat, lon)`, stripping `::zone`.
- `decode_raw_gtfs_rt_pb` & `resolve_leg_pb_truth`: Independent pure-Python GTFS-RT
  protobuf wire decoder (zero `google.protobuf` dependency) supporting `delay` and
  `time` epoch-second fallback in `Europe/Berlin`, signed + clamped delays, and
  cancel/skip flags.
- `StationEvaIndex`: Station-to-EVA mapper from `data/raw/stations.csv` plus explicit
  `8098xxx` Tief EVAs (`8098105` Frankfurt, `8098261` München, `8098096` Stuttgart,
  `8098549` Hamburg, `8098160` Berlin, `8098205` Köln, `8098082` Düsseldorf,
  `8098249` Leipzig).
- `OpenBoardsAuditClient`: Audit-grade `open-boards/v1` client using `POST /arrivals`
  and `POST /departures` (batching up to 15 EVAs/call), 50 req/min thread-safe token
  bucket, separate arr/dep indices, private regional operator secondary keys,
  `stopPlaces` Takt disambiguation, and explicit `ob_match_status`.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

log = logging.getLogger("live_audit_gt")

BERLIN_TZ = ZoneInfo("Europe/Berlin")
DEFAULT_OPENBOARDS_BASE_URL = (
    "https://apis.deutschebahn.com/db-api-marketplace/apis/open-boards/v1"
)

TIEF_EVAS: dict[str, dict[str, Any]] = {
    "8098105": {"city": "frankfurt", "name": "Frankfurt Hbf (tief)", "main_eva": "8000105", "lat": 50.10741, "lon": 8.664136},
    "8098261": {"city": "münchen", "name": "München Hbf (tief)", "main_eva": "8000261", "lat": 48.141532, "lon": 11.556711},
    "8098096": {"city": "stuttgart", "name": "Stuttgart Hbf (tief)", "main_eva": "8000096", "lat": 48.783002, "lon": 9.179811},
    "8098549": {"city": "hamburg", "name": "Hamburg Hbf (S-Bahn)", "main_eva": "8002549", "lat": 53.552804, "lon": 10.007924},
    "8098160": {"city": "berlin", "name": "Berlin Hbf (tief)", "main_eva": "8011160", "lat": 52.525589, "lon": 13.369548},
    "8098205": {"city": "köln", "name": "Köln Hbf (tief)", "main_eva": "8000207", "lat": 50.943029, "lon": 6.958729},
    "8098082": {"city": "düsseldorf", "name": "Düsseldorf Hbf (tief)", "main_eva": "8000085", "lat": 51.21996, "lon": 6.794316},
    "8098249": {"city": "leipzig", "name": "Leipzig Hbf (tief)", "main_eva": "8010205", "lat": 51.345445, "lon": 12.380088},
}

MAIN_TO_TIEF_EVA: dict[str, str] = {
    v["main_eva"].lstrip("0"): k for k, v in TIEF_EVAS.items()
}

PRIVATE_REGIONAL_OPERATORS: frozenset[str] = frozenset(
    {
        "HLB", "BRB", "ME", "MRB", "ERX", "NWB", "WFB", "ODEG", "SWE", "ABR",
        "VLEX", "VLX", "AG", "ALX", "BLB", "CAN", "EB", "ENNO", "EVB", "FEX",
        "HEX", "NEX", "OPB", "OSB", "RBG", "RRX", "STB", "STN", "TRI", "VIA",
        "WB", "WBA", "AKN", "BOB", "CB", "DPS", "EIB", "FEG", "NEB", "NBE",
        "NOB", "NWE", "OE", "OP", "PEG", "RTB", "SBB", "SOL", "VIAS", "WEE",
        "BEG", "BOG", "DAB", "DBU", "GAB", "HSB", "HTB", "KVB", "MBB", "MEX",
        "NBE", "NWB", "PRE", "RBA", "RBO", "SAB", "SBE", "SDG", "SOE", "ST",
        "SWEG", "UBB", "VBG", "VLE", "WEG", "ZUG",
    }
)


def strip_zone_suffix(station_id: str) -> tuple[str, str | None]:
    """Strip `::zone` suffix from engine station IDs, returning `(base_id, zone)`."""
    raw = (station_id or "").strip()
    if "::" in raw:
        base, zone = raw.split("::", 1)
        return base.strip(), zone.strip() or None
    return raw, None


def norm_station_name(name: str) -> str:
    """Normalize station names for fuzzy/cross-source matching."""
    s = (name or "").strip().lower()
    s = s.replace("ß", "ss").replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
    s = re.sub(r"\((?:main|b|bei|westf|oberbay|tief|oben|s-bahn)\)", " ", s)
    s = s.replace("hauptbahnhof", "hbf")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def norm_line_token(raw: str) -> str:
    """Normalize line / route_short tokens (`'RE 98'` -> `'RE98'`)."""
    return re.sub(r"[^A-Z0-9]+", "", (raw or "").strip().upper())


def classify_route(feed: str, route_short: str) -> tuple[str, str, bool]:
    """Mirror `engine/src/gtfs.rs::classify_route`."""
    upper = (route_short or "").strip().upper()
    line_clean = "".join(ch for ch in upper if not ch.isspace())
    if upper.startswith(("ICE", "ECE", "TGV", "RJ", "ES")):
        cat = "ICE"
    elif upper.startswith(("IC", "EC", "FLX", "NJ", "EN", "BTE")):
        cat = "IC"
    elif upper.startswith(("RE", "IRE", "MEX", "FEX", "RRX")):
        cat = "RE"
    elif upper.startswith("S") and len(upper) > 1 and (upper[1].isdigit() or upper[1] == " "):
        cat = "S"
    elif upper.startswith("RB"):
        cat = "RB"
    elif feed == "fv":
        cat = "IC"
    else:
        cat = "RB"
    is_ld = cat in ("ICE", "IC") or (feed == "fv" and cat not in ("RE", "RB", "S"))
    return cat, line_clean, is_ld


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters."""
    r = 6371000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def parse_gtfs_time_min(raw: str) -> int | None:
    """Parse GTFS `HH:MM[:SS]` (supporting `HH >= 24`) to integer minutes."""
    s = (raw or "").strip()
    if not s:
        return None
    parts = s.split(":")
    if len(parts) < 2:
        return None
    try:
        h = int(parts[0])
        m = int(parts[1])
        sec = int(parts[2]) if len(parts) >= 3 and parts[2] else 0
    except ValueError:
        return None
    return h * 60 + m + (1 if sec >= 30 else 0)


def berlin_service_min_to_epoch(service_date: str, minute_of_day: int) -> int:
    """Convert `(YYYY-MM-DD, gtfs_minute)` to UTC epoch seconds per GTFS noon-12h rule."""
    d = date.fromisoformat(service_date)
    noon = datetime(d.year, d.month, d.day, 12, 0, tzinfo=BERLIN_TZ)
    midnight_ref = noon - timedelta(hours=12)
    target = midnight_ref + timedelta(minutes=int(minute_of_day))
    return int(target.timestamp())


def load_dotenv_values(env_path: Path | None = None) -> dict[str, str]:
    """Read key=value pairs from `.env` without modifying process env or logging secrets."""
    candidates: list[Path] = []
    if env_path is not None:
        candidates.append(Path(env_path))
    else:
        here = Path(__file__).resolve()
        candidates.extend(
            [
                Path.cwd() / ".env",
                here.parent.parent / ".env",
                here.parent / ".env",
            ]
        )
    out: dict[str, str] = {}
    for p in candidates:
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in out:
                out[k] = v
        break
    return out


# ---------------------------------------------------------------------------
# Rolling 3-day StaticGtfsCache
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GtfsStopMeta:
    stop_id: str
    name: str
    parent_station: str
    lat: float
    lon: float
    location_type: str


@dataclass(frozen=True)
class GtfsStopTime:
    pos: int
    gtfs_stop_sequence: int
    child_stop_id: str
    parent_sid: str
    sibling_child_ids: tuple[str, ...]
    arr_min: int
    dep_min: int
    lat: float
    lon: float
    stop_name: str


@dataclass(frozen=True)
class GtfsTripRecord:
    feed: str
    raw_trip_id: str
    service_date: str
    route_short: str
    train_cat: str
    line_clean: str
    is_long_distance: bool
    origin_name: str
    terminus_name: str
    stops: tuple[GtfsStopTime, ...]


@dataclass(frozen=True)
class ResolvedLegStatic:
    service_date: str
    trip_id: str
    raw_trip_id: str
    feed: str
    route_short: str
    train_cat: str
    origin_name: str
    terminus_name: str
    board: GtfsStopTime
    alight: GtfsStopTime
    total_stops: int
    crosses_midnight: bool


class StaticGtfsCache:
    """Rolling 3-day (`[D-1, D, D+1]`) cache over `fv_free.zip` and `rv_free.zip`."""

    def __init__(
        self,
        raw_dir: str | Path = "data/raw",
        *,
        fv_zip: str | Path | None = None,
        rv_zip: str | Path | None = None,
        anchor_date: str | date | None = None,
    ) -> None:
        raw_p = Path(raw_dir)
        self.fv_path = Path(fv_zip) if fv_zip is not None else raw_p / "fv_free.zip"
        self.rv_path = Path(rv_zip) if rv_zip is not None else raw_p / "rv_free.zip"

        self.stops: dict[str, GtfsStopMeta] = {}
        self.parent_of: dict[str, str] = {}
        self.children_by_parent: dict[str, tuple[str, ...]] = {}
        self._routes: dict[str, dict[str, tuple[str, str, str, bool]]] = {"fv": {}, "rv": {}}

        self._anchor_date: date | None = None
        self._days: dict[str, dict[str, list[GtfsTripRecord]]] = {}
        self._lock = threading.RLock()

        self._load_static_stops_and_routes()
        if anchor_date is not None:
            self.ensure_window(anchor_date)

    def _feed_paths(self) -> list[tuple[str, Path]]:
        paths: list[tuple[str, Path]] = []
        if self.fv_path.exists():
            paths.append(("fv", self.fv_path))
        if self.rv_path.exists():
            paths.append(("rv", self.rv_path))
        return paths

    def _load_static_stops_and_routes(self) -> None:
        children_sets: dict[str, set[str]] = {}
        for feed_tag, zp in self._feed_paths():
            with zipfile.ZipFile(zp) as zf:
                with zf.open("stops.txt") as f:
                    rdr = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"))
                    hdr = next(rdr, [])
                    col = {name: i for i, name in enumerate(hdr)}
                    i_id = col["stop_id"]
                    i_name = col["stop_name"]
                    i_parent = col.get("parent_station")
                    i_lat = col.get("stop_lat")
                    i_lon = col.get("stop_lon")
                    i_lt = col.get("location_type")
                    for row in rdr:
                        if not row:
                            continue
                        sid = row[i_id].strip()
                        if not sid:
                            continue
                        sname = row[i_name].strip() if i_name < len(row) else ""
                        parent = (
                            row[i_parent].strip()
                            if i_parent is not None and i_parent < len(row)
                            else ""
                        )
                        try:
                            lat = float(row[i_lat]) if i_lat is not None and row[i_lat] else 0.0
                        except ValueError:
                            lat = 0.0
                        try:
                            lon = float(row[i_lon]) if i_lon is not None and row[i_lon] else 0.0
                        except ValueError:
                            lon = 0.0
                        lt = row[i_lt].strip() if i_lt is not None and i_lt < len(row) else ""
                        eff_parent = sid if (lt == "1" or not parent) else parent
                        if sid not in self.stops:
                            self.stops[sid] = GtfsStopMeta(
                                stop_id=sid,
                                name=sname,
                                parent_station=parent,
                                lat=lat,
                                lon=lon,
                                location_type=lt,
                            )
                            self.parent_of[sid] = eff_parent
                        children_sets.setdefault(eff_parent, set()).add(sid)
                        children_sets[eff_parent].add(eff_parent)

                with zf.open("routes.txt") as f:
                    rdr = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"))
                    hdr = next(rdr, [])
                    col = {name: i for i, name in enumerate(hdr)}
                    i_rid = col["route_id"]
                    i_short = col.get("route_short_name")
                    i_long = col.get("route_long_name")
                    for row in rdr:
                        if not row:
                            continue
                        rid = row[i_rid].strip()
                        rshort = (
                            row[i_short].strip()
                            if i_short is not None and i_short < len(row)
                            else ""
                        )
                        if not rshort and i_long is not None and i_long < len(row):
                            rshort = row[i_long].strip()
                        cat, line_clean, is_ld = classify_route(feed_tag, rshort)
                        self._routes[feed_tag][rid] = (rshort, cat, line_clean, is_ld)

        self.children_by_parent = {
            p: tuple(sorted(kids)) for p, kids in children_sets.items()
        }

    def get_parent_sid(self, stop_id: str) -> str:
        """Strip `::zone` and resolve to parent station GTFS ID if known."""
        base, _ = strip_zone_suffix(stop_id)
        return self.parent_of.get(base, base)

    def get_sibling_child_ids(self, stop_id: str) -> tuple[str, ...]:
        """Return all child/parent stop IDs sharing the same GTFS parent station."""
        base, _ = strip_zone_suffix(stop_id)
        parent = self.parent_of.get(base, base)
        sibs = self.children_by_parent.get(parent)
        if sibs:
            return sibs
        return (base,)

    def _active_services_map(
        self, zf: zipfile.ZipFile, target_dates: list[date]
    ) -> dict[str, set[str]]:
        date_ints = {d.isoformat(): d.year * 10000 + d.month * 100 + d.day for d in target_dates}
        wd_idx = {d.isoformat(): d.weekday() for d in target_dates}
        active: dict[str, set[str]] = {d.isoformat(): set() for d in target_dates}
        day_cols = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

        if "calendar.txt" in zf.namelist():
            with zf.open("calendar.txt") as f:
                rdr = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"))
                hdr = next(rdr, [])
                col = {name: i for i, name in enumerate(hdr)}
                i_sid = col.get("service_id", 0)
                i_days = [col.get(dn) for dn in day_cols]
                i_start = col.get("start_date")
                i_end = col.get("end_date")
                for row in rdr:
                    if not row:
                        continue
                    sid = row[i_sid].strip()
                    if not sid:
                        continue
                    try:
                        s_int = int(row[i_start]) if i_start is not None and row[i_start] else 0
                    except ValueError:
                        s_int = 0
                    try:
                        e_int = int(row[i_end]) if i_end is not None and row[i_end] else 99999999
                    except ValueError:
                        e_int = 99999999
                    for d_iso, d_int in date_ints.items():
                        if not (s_int <= d_int <= e_int):
                            continue
                        wcol = i_days[wd_idx[d_iso]]
                        if wcol is not None and wcol < len(row) and row[wcol].strip() == "1":
                            active[d_iso].add(sid)

        if "calendar_dates.txt" in zf.namelist():
            with zf.open("calendar_dates.txt") as f:
                rdr = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"))
                hdr = next(rdr, [])
                col = {name: i for i, name in enumerate(hdr)}
                i_sid = col.get("service_id", 0)
                i_exc = col.get("exception_type", 1)
                i_date = col.get("date", 2)
                int_to_iso = {v: k for k, v in date_ints.items()}
                for row in rdr:
                    if not row:
                        continue
                    try:
                        d_int = int(row[i_date].strip())
                    except (ValueError, IndexError):
                        continue
                    d_iso = int_to_iso.get(d_int)
                    if d_iso is None:
                        continue
                    sid = row[i_sid].strip()
                    exc = row[i_exc].strip()
                    if exc == "1":
                        active[d_iso].add(sid)
                    elif exc == "2":
                        active[d_iso].discard(sid)
        return active

    def _load_dates(self, dates_to_load: list[date]) -> None:
        if not dates_to_load:
            return
        iso_list = [d.isoformat() for d in dates_to_load]
        per_day: dict[str, dict[str, list[GtfsTripRecord]]] = {d: {} for d in iso_list}

        for feed_tag, zp in self._feed_paths():
            routes_map = self._routes[feed_tag]
            with zipfile.ZipFile(zp) as zf:
                active_by_day = self._active_services_map(zf, dates_to_load)
                needed_sids: set[str] = set()
                for sset in active_by_day.values():
                    needed_sids.update(sset)
                if not needed_sids:
                    continue

                trip_meta: dict[str, tuple[str, tuple[str, str, str, bool]]] = {}
                with zf.open("trips.txt") as f:
                    rdr = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"))
                    hdr = next(rdr, [])
                    col = {name: i for i, name in enumerate(hdr)}
                    i_rid = col["route_id"]
                    i_sid = col["service_id"]
                    i_tid = col["trip_id"]
                    for row in rdr:
                        if not row:
                            continue
                        sid = row[i_sid].strip()
                        if sid not in needed_sids:
                            continue
                        tid = row[i_tid].strip()
                        rid = row[i_rid].strip()
                        rinfo = routes_map.get(rid)
                        if rinfo is not None:
                            trip_meta[tid] = (sid, rinfo)

                if not trip_meta:
                    continue

                raw_stops: dict[str, list[tuple[int, str, int, int]]] = {}
                with zf.open("stop_times.txt") as f:
                    rdr = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"))
                    hdr = next(rdr, [])
                    col = {name: i for i, name in enumerate(hdr)}
                    i_tid = col["trip_id"]
                    i_arr = col["arrival_time"]
                    i_dep = col["departure_time"]
                    i_sid = col["stop_id"]
                    i_seq = col["stop_sequence"]
                    for row in rdr:
                        if not row:
                            continue
                        tid = row[i_tid].strip()
                        if tid not in trip_meta:
                            continue
                        stop_id = row[i_sid].strip()
                        am = parse_gtfs_time_min(row[i_arr])
                        dm = parse_gtfs_time_min(row[i_dep])
                        if am is None and dm is None:
                            continue
                        arr_m = am if am is not None else dm  # type: ignore[assignment]
                        dep_m = max(arr_m, dm) if dm is not None else arr_m  # type: ignore[arg-type]
                        try:
                            seq = int(row[i_seq].strip())
                        except ValueError:
                            seq = 0
                        raw_stops.setdefault(tid, []).append((seq, stop_id, arr_m, dep_m))

                for tid, (sid, (rshort, cat, line_clean, is_ld)) in trip_meta.items():
                    rows = raw_stops.get(tid)
                    if not rows or len(rows) < 2:
                        continue
                    rows.sort(key=lambda r: r[0])

                    # Mirror engine/src/gtfs.rs self-loop deduplication so `pos` matches 1:1.
                    dedup_rows: list[GtfsStopTime] = []
                    for seq, child_id, arr_m, dep_m in rows:
                        parent = self.parent_of.get(child_id, child_id)
                        meta = self.stops.get(child_id) or self.stops.get(parent)
                        lat = meta.lat if meta is not None else 0.0
                        lon = meta.lon if meta is not None else 0.0
                        sname = meta.name if meta is not None else ""
                        if dedup_rows and dedup_rows[-1].parent_sid == parent:
                            prev = dedup_rows[-1]
                            if dep_m > prev.dep_min:
                                dedup_rows[-1] = GtfsStopTime(
                                    pos=prev.pos,
                                    gtfs_stop_sequence=prev.gtfs_stop_sequence,
                                    child_stop_id=prev.child_stop_id,
                                    parent_sid=prev.parent_sid,
                                    sibling_child_ids=prev.sibling_child_ids,
                                    arr_min=prev.arr_min,
                                    dep_min=dep_m,
                                    lat=prev.lat,
                                    lon=prev.lon,
                                    stop_name=prev.stop_name,
                                )
                            continue
                        sibs = self.children_by_parent.get(parent, (child_id,))
                        dedup_rows.append(
                            GtfsStopTime(
                                pos=len(dedup_rows),
                                gtfs_stop_sequence=seq,
                                child_stop_id=child_id,
                                parent_sid=parent,
                                sibling_child_ids=sibs,
                                arr_min=arr_m,
                                dep_min=dep_m,
                                lat=lat,
                                lon=lon,
                                stop_name=sname,
                            )
                        )
                    if len(dedup_rows) < 2:
                        continue
                    origin_name = dedup_rows[0].stop_name
                    terminus_name = dedup_rows[-1].stop_name
                    stops_tuple = tuple(dedup_rows)

                    for d_iso in iso_list:
                        if sid in active_by_day[d_iso]:
                            rec = GtfsTripRecord(
                                feed=feed_tag,
                                raw_trip_id=tid,
                                service_date=d_iso,
                                route_short=rshort,
                                train_cat=cat,
                                line_clean=line_clean,
                                is_long_distance=is_ld,
                                origin_name=origin_name,
                                terminus_name=terminus_name,
                                stops=stops_tuple,
                            )
                            per_day[d_iso].setdefault(tid, []).append(rec)

        with self._lock:
            for d_iso, mp in per_day.items():
                self._days[d_iso] = mp

    def ensure_window(self, center_date: str | date) -> tuple[str, str, str]:
        """Ensure `[D-1, D, D+1]` are cached, evicting days outside the 3-day window."""
        d = date.fromisoformat(center_date) if isinstance(center_date, str) else center_date
        window_dates = [d - timedelta(days=1), d, d + timedelta(days=1)]
        window_isos = [x.isoformat() for x in window_dates]

        with self._lock:
            missing = [x for x in window_dates if x.isoformat() not in self._days]
        if missing:
            self._load_dates(missing)
        with self._lock:
            keep = set(window_isos)
            for k in list(self._days.keys()):
                if k not in keep:
                    del self._days[k]
            self._anchor_date = d
        return (window_isos[0], window_isos[1], window_isos[2])

    @staticmethod
    def parse_trip_id(trip_id: str) -> tuple[str | None, str, bool]:
        """Split `fv:19cdv+1` into `(feed_prefix, raw_trip_id, is_next_day_overflow)`."""
        s = (trip_id or "").strip()
        feed: str | None = None
        if ":" in s:
            prefix, rest = s.split(":", 1)
            if prefix in ("fv", "rv"):
                feed = prefix
                s = rest
        is_overflow = s.endswith("+1")
        if is_overflow:
            s = s[:-2]
        return feed, s, is_overflow

    def _candidate_trips(
        self,
        trip_id_or_raw: str,
        service_date: str,
    ) -> list[tuple[GtfsTripRecord, int]]:
        """Return `[(GtfsTripRecord, minute_shift)]` across `[D, D-1, D+1]`."""
        feed_hint, raw_tid, is_overflow = self.parse_trip_id(trip_id_or_raw)
        d_prev, d_curr, d_next = self.ensure_window(service_date)
        candidates: list[tuple[GtfsTripRecord, int]] = []
        search_order = (
            [(d_prev, -1440), (d_curr, 0), (d_next, 1440)]
            if is_overflow
            else [(d_curr, 0), (d_prev, -1440), (d_next, 1440)]
        )
        with self._lock:
            for d_iso, shift in search_order:
                recs = self._days.get(d_iso, {}).get(raw_tid, [])
                for rec in recs:
                    if feed_hint and rec.feed != feed_hint:
                        continue
                    candidates.append((rec, shift))
        return candidates

    def _match_stop_in_trip(
        self,
        rec: GtfsTripRecord,
        station_id: str,
        sched_min: int | None,
        shift: int,
        *,
        is_arrival: bool,
        min_pos: int = 0,
    ) -> GtfsStopTime | None:
        base_id, _ = strip_zone_suffix(station_id)
        target_parent = self.parent_of.get(base_id, base_id)
        target_sibs = set(self.children_by_parent.get(target_parent, (base_id,)))
        target_sibs.add(base_id)
        target_sibs.add(target_parent)

        best: tuple[int, GtfsStopTime] | None = None
        for st in rec.stops:
            if st.pos < min_pos:
                continue
            if not (
                st.parent_sid == target_parent
                or st.child_stop_id in target_sibs
                or base_id in st.sibling_child_ids
            ):
                continue
            if sched_min is None:
                return st
            st_min = (st.arr_min if is_arrival else st.dep_min) + shift
            diff = abs(st_min - sched_min)
            if diff <= 2 and (best is None or diff < best[0]):
                best = (diff, st)
        return best[1] if best is not None else None

    def resolve_stop(
        self,
        raw_trip_id: str,
        parent_sid: str,
        sched_min: int | None,
        service_date: str,
        *,
        is_arrival: bool = False,
    ) -> tuple[GtfsTripRecord, GtfsStopTime] | None:
        """Resolve a single `(raw_trip_id, parent_sid, sched_min, service_date)` to exact stop."""
        for rec, shift in self._candidate_trips(raw_trip_id, service_date):
            st = self._match_stop_in_trip(
                rec, parent_sid, sched_min, shift, is_arrival=is_arrival
            )
            if st is not None:
                return rec, st
        return None

    def resolve_leg(
        self,
        trip_id_or_raw: str,
        from_id: str,
        to_id: str,
        dep_min: int | None,
        arr_min: int | None,
        service_date: str,
    ) -> ResolvedLegStatic | None:
        """Resolve an engine leg to exact boarding/alighting static GTFS metadata."""
        for rec, shift in self._candidate_trips(trip_id_or_raw, service_date):
            board = self._match_stop_in_trip(
                rec, from_id, dep_min, shift, is_arrival=False, min_pos=0
            )
            if board is None:
                continue
            alight = self._match_stop_in_trip(
                rec, to_id, arr_min, shift, is_arrival=True, min_pos=board.pos + 1
            )
            if alight is None:
                continue
            eff_dep = dep_min if dep_min is not None else (board.dep_min + shift)
            eff_arr = arr_min if arr_min is not None else (alight.arr_min + shift)
            crosses_midnight = eff_arr >= 1440 or (eff_dep < 1440 <= eff_arr)
            return ResolvedLegStatic(
                service_date=rec.service_date,
                trip_id=f"{rec.feed}:{rec.raw_trip_id}",
                raw_trip_id=rec.raw_trip_id,
                feed=rec.feed,
                route_short=rec.route_short,
                train_cat=rec.train_cat,
                origin_name=rec.origin_name,
                terminus_name=rec.terminus_name,
                board=board,
                alight=alight,
                total_stops=len(rec.stops),
                crosses_midnight=crosses_midnight,
            )
        return None


# ---------------------------------------------------------------------------
# Pure-Python GTFS-RT Protobuf Wire Decoder (zero google.protobuf dependency)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PbStopTimeEvent:
    delay_sec: int | None = None
    time_ts: int | None = None
    uncertainty: int | None = None


@dataclass(frozen=True)
class PbStopTimeUpdate:
    stop_sequence: int | None = None
    stop_id: str = ""
    arrival: PbStopTimeEvent | None = None
    departure: PbStopTimeEvent | None = None
    schedule_relationship: int | None = None


@dataclass(frozen=True)
class PbTripUpdate:
    entity_id: str
    trip_id: str
    start_time: str = ""
    start_date: str = ""
    schedule_relationship: int | None = None
    route_id: str = ""
    timestamp: int | None = None
    delay_sec: int | None = None
    stop_time_updates: tuple[PbStopTimeUpdate, ...] = ()


@dataclass
class PbFeed:
    version: str = ""
    incrementality: int | None = None
    timestamp: int | None = None
    total_entities: int = 0
    canceled_trips: int = 0
    skipped_stops: int = 0
    trip_updates_by_raw_id: dict[str, list[PbTripUpdate]] = field(default_factory=dict)


@dataclass(frozen=True)
class PbLegTruth:
    signed_dep_delay_min: float | None
    signed_arr_delay_min: float | None
    clamped_dep_delay_min: float | None
    clamped_arr_delay_min: float | None
    trip_canceled: bool
    all_stops_skipped: bool
    board_stop_skipped: bool
    alight_stop_skipped: bool
    matched_trip_update: bool
    source_detail: str = ""


def _read_varint(buf: bytes, pos: int, end: int) -> tuple[int, int]:
    res = 0
    shift = 0
    while pos < end:
        b = buf[pos]
        pos += 1
        if b < 0x80 and shift == 0:
            return b, pos
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7
        if shift > 70:
            raise ValueError("Malformed protobuf varint (>10 bytes)")
    raise ValueError("Truncated protobuf varint")


def _to_signed_int32(val: int) -> int:
    if val >= (1 << 63):
        val -= 1 << 64
    if val > 0x7FFFFFFF:
        val -= 1 << 32
    return int(val)


def _to_signed_int64(val: int) -> int:
    if val >= (1 << 63):
        val -= 1 << 64
    return int(val)


def _skip_field(buf: bytes, pos: int, end: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos, end)
        return pos
    if wire_type == 1:
        if pos + 8 > end:
            raise ValueError("Truncated fixed64 field")
        return pos + 8
    if wire_type == 2:
        ln, pos = _read_varint(buf, pos, end)
        if pos + ln > end:
            raise ValueError("Truncated length-delimited field")
        return pos + ln
    if wire_type == 5:
        if pos + 4 > end:
            raise ValueError("Truncated fixed32 field")
        return pos + 4
    if wire_type == 3:
        # Deprecated start-group: scan until matching end-group (wire_type == 4)
        while pos < end:
            tag, pos = _read_varint(buf, pos, end)
            wt = tag & 7
            if wt == 4:
                return pos
            pos = _skip_field(buf, pos, end, wt)
        raise ValueError("Unterminated protobuf group")
    raise ValueError(f"Unsupported protobuf wire_type={wire_type}")


def _decode_stop_time_event(buf: bytes, pos: int, end: int) -> PbStopTimeEvent:
    delay_sec: int | None = None
    time_ts: int | None = None
    uncertainty: int | None = None
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            delay_sec = _to_signed_int32(v)
        elif fn == 2 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            time_ts = _to_signed_int64(v)
        elif fn == 3 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            uncertainty = _to_signed_int32(v)
        else:
            pos = _skip_field(buf, pos, end, wt)
    return PbStopTimeEvent(delay_sec=delay_sec, time_ts=time_ts, uncertainty=uncertainty)


def _decode_stop_time_update(buf: bytes, pos: int, end: int) -> PbStopTimeUpdate:
    stop_seq: int | None = None
    arrival: PbStopTimeEvent | None = None
    departure: PbStopTimeEvent | None = None
    stop_id = ""
    sched_rel: int | None = None
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            stop_seq = int(v)
        elif fn == 2 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            arrival = _decode_stop_time_event(buf, pos, pos + ln)
            pos += ln
        elif fn == 3 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            departure = _decode_stop_time_event(buf, pos, pos + ln)
            pos += ln
        elif fn == 4 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            stop_id = buf[pos : pos + ln].decode("utf-8", errors="replace")
            pos += ln
        elif fn == 5 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            sched_rel = _to_signed_int32(v)
        else:
            pos = _skip_field(buf, pos, end, wt)
    return PbStopTimeUpdate(
        stop_sequence=stop_seq,
        stop_id=stop_id,
        arrival=arrival,
        departure=departure,
        schedule_relationship=sched_rel,
    )


def _decode_trip_descriptor(
    buf: bytes, pos: int, end: int
) -> tuple[str, str, str, int | None, str]:
    trip_id = ""
    start_time = ""
    start_date = ""
    sched_rel: int | None = None
    route_id = ""
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            trip_id = buf[pos : pos + ln].decode("utf-8", errors="replace")
            pos += ln
        elif fn == 2 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            start_time = buf[pos : pos + ln].decode("utf-8", errors="replace")
            pos += ln
        elif fn == 3 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            start_date = buf[pos : pos + ln].decode("utf-8", errors="replace")
            pos += ln
        elif fn == 4 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            sched_rel = _to_signed_int32(v)
        elif fn == 5 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            route_id = buf[pos : pos + ln].decode("utf-8", errors="replace")
            pos += ln
        else:
            pos = _skip_field(buf, pos, end, wt)
    return trip_id, start_time, start_date, sched_rel, route_id


def _decode_trip_update(
    entity_id: str, buf: bytes, pos: int, end: int
) -> PbTripUpdate:
    trip_id = ""
    start_time = ""
    start_date = ""
    sched_rel: int | None = None
    route_id = ""
    stus: list[PbStopTimeUpdate] = []
    tu_ts: int | None = None
    delay_sec: int | None = None
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            trip_id, start_time, start_date, sched_rel, route_id = _decode_trip_descriptor(
                buf, pos, pos + ln
            )
            pos += ln
        elif fn == 2 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            stus.append(_decode_stop_time_update(buf, pos, pos + ln))
            pos += ln
        elif fn == 4 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            tu_ts = int(v)
        elif fn == 5 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            delay_sec = _to_signed_int32(v)
        else:
            pos = _skip_field(buf, pos, end, wt)
    return PbTripUpdate(
        entity_id=entity_id,
        trip_id=trip_id,
        start_time=start_time,
        start_date=start_date,
        schedule_relationship=sched_rel,
        route_id=route_id,
        timestamp=tu_ts,
        delay_sec=delay_sec,
        stop_time_updates=tuple(stus),
    )


def _decode_feed_header(buf: bytes, pos: int, end: int) -> tuple[str, int | None, int | None]:
    version = ""
    incrementality: int | None = None
    ts: int | None = None
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            version = buf[pos : pos + ln].decode("utf-8", errors="replace")
            pos += ln
        elif fn == 2 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            incrementality = _to_signed_int32(v)
        elif fn == 3 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            ts = int(v)
        else:
            pos = _skip_field(buf, pos, end, wt)
    return version, incrementality, ts


def _decode_feed_entity(
    buf: bytes, pos: int, end: int
) -> tuple[bool, PbTripUpdate | None]:
    ent_id = ""
    is_deleted = False
    tu: PbTripUpdate | None = None
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            ent_id = buf[pos : pos + ln].decode("utf-8", errors="replace")
            pos += ln
        elif fn == 2 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            is_deleted = bool(v)
        elif fn == 3 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            if not is_deleted:
                tu = _decode_trip_update(ent_id, buf, pos, pos + ln)
            pos += ln
        else:
            pos = _skip_field(buf, pos, end, wt)
    return is_deleted, tu


def decode_raw_gtfs_rt_pb(data: bytes) -> PbFeed:
    """Decode a raw GTFS-RT `FeedMessage` in pure Python without `google.protobuf`."""
    buf = bytes(data)
    pos = 0
    end = len(buf)
    feed = PbFeed()
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            feed.version, feed.incrementality, feed.timestamp = _decode_feed_header(
                buf, pos, pos + ln
            )
            pos += ln
        elif fn == 2 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            feed.total_entities += 1
            is_deleted, tu = _decode_feed_entity(buf, pos, pos + ln)
            pos += ln
            if is_deleted or tu is None or not tu.trip_id:
                continue
            if tu.schedule_relationship == 3:
                feed.canceled_trips += 1
            for stu in tu.stop_time_updates:
                if stu.schedule_relationship == 1:
                    feed.skipped_stops += 1
            feed.trip_updates_by_raw_id.setdefault(tu.trip_id, []).append(tu)
        else:
            pos = _skip_field(buf, pos, end, wt)
    return feed


def _match_stu(
    stus: Sequence[PbStopTimeUpdate],
    gtfs_seq: int | None,
    stop_ids: Sequence[str],
) -> PbStopTimeUpdate | None:
    if gtfs_seq is not None:
        for stu in stus:
            if stu.stop_sequence == gtfs_seq:
                return stu
    cand_set = {s for s in stop_ids if s}
    if cand_set:
        for stu in stus:
            if stu.stop_id and stu.stop_id in cand_set:
                return stu
    return None


def _event_delay_min(
    ev: PbStopTimeEvent | None,
    trip_delay_sec: int | None,
    service_date: str,
    sched_min: int | None,
) -> tuple[float | None, str]:
    if ev is not None:
        if ev.delay_sec is not None:
            return round(ev.delay_sec / 60.0, 3), "stu_delay"
        if ev.time_ts is not None and sched_min is not None:
            sched_epoch = berlin_service_min_to_epoch(service_date, sched_min)
            return round((ev.time_ts - sched_epoch) / 60.0, 3), "stu_time"
    if trip_delay_sec is not None:
        return round(trip_delay_sec / 60.0, 3), "trip_delay"
    return None, "none"


def resolve_leg_pb_truth(
    feed: PbFeed,
    *,
    raw_trip_id: str,
    service_date: str,
    sched_dep_min: int | None,
    sched_arr_min: int | None,
    board_gtfs_seq: int | None = None,
    alight_gtfs_seq: int | None = None,
    board_stop_ids: Sequence[str] = (),
    alight_stop_ids: Sequence[str] = (),
    trip_service_date: str | None = None,
    total_static_stops: int | None = None,
) -> PbLegTruth:
    """Resolve signed/clamped delays and cancel/skip flags for a leg from a decoded `PbFeed`."""
    candidates = feed.trip_updates_by_raw_id.get(raw_trip_id, [])
    if not candidates:
        return PbLegTruth(
            signed_dep_delay_min=None,
            signed_arr_delay_min=None,
            clamped_dep_delay_min=None,
            clamped_arr_delay_min=None,
            trip_canceled=False,
            all_stops_skipped=False,
            board_stop_skipped=False,
            alight_stop_skipped=False,
            matched_trip_update=False,
            source_detail="missing",
        )

    eff_date = trip_service_date or service_date
    yyyymmdd = eff_date.replace("-", "")
    matched: PbTripUpdate | None = None
    for tu in candidates:
        if not tu.start_date or tu.start_date == yyyymmdd:
            matched = tu
            break
    if matched is None:
        # Check if trip started on D-1 (overnight overflow)
        prev_yyyymmdd = (date.fromisoformat(service_date) - timedelta(days=1)).strftime("%Y%m%d")
        for tu in candidates:
            if tu.start_date == prev_yyyymmdd:
                matched = tu
                eff_date = (date.fromisoformat(service_date) - timedelta(days=1)).isoformat()
                if sched_dep_min is not None and sched_dep_min < 1440:
                    sched_dep_min += 1440
                if sched_arr_min is not None and sched_arr_min < 1440:
                    sched_arr_min += 1440
                break
    if matched is None:
        return PbLegTruth(
            signed_dep_delay_min=None,
            signed_arr_delay_min=None,
            clamped_dep_delay_min=None,
            clamped_arr_delay_min=None,
            trip_canceled=False,
            all_stops_skipped=False,
            board_stop_skipped=False,
            alight_stop_skipped=False,
            matched_trip_update=False,
            source_detail="date_mismatch",
        )

    trip_canceled = matched.schedule_relationship == 3
    all_skipped = (
        bool(matched.stop_time_updates)
        and all(stu.schedule_relationship == 1 for stu in matched.stop_time_updates)
        and (total_static_stops is None or len(matched.stop_time_updates) >= int(total_static_stops))
    )
    board_stu = _match_stu(matched.stop_time_updates, board_gtfs_seq, board_stop_ids)
    alight_stu = _match_stu(matched.stop_time_updates, alight_gtfs_seq, alight_stop_ids)

    board_skipped = board_stu is not None and board_stu.schedule_relationship == 1
    alight_skipped = alight_stu is not None and alight_stu.schedule_relationship == 1

    dep_ev = None if board_skipped else (board_stu.departure if board_stu is not None else None)
    arr_ev = None if alight_skipped else (alight_stu.arrival if alight_stu is not None else None)

    s_dep, dep_src = _event_delay_min(dep_ev, matched.delay_sec, eff_date, sched_dep_min)
    s_arr, arr_src = _event_delay_min(arr_ev, matched.delay_sec, eff_date, sched_arr_min)

    return PbLegTruth(
        signed_dep_delay_min=s_dep,
        signed_arr_delay_min=s_arr,
        clamped_dep_delay_min=None if s_dep is None else max(0.0, s_dep),
        clamped_arr_delay_min=None if s_arr is None else max(0.0, s_arr),
        trip_canceled=trip_canceled,
        all_stops_skipped=all_skipped,
        board_stop_skipped=board_skipped,
        alight_stop_skipped=alight_skipped,
        matched_trip_update=True,
        source_detail=f"dep={dep_src},arr={arr_src}",
    )


# ---------------------------------------------------------------------------
# StationEvaIndex (data/raw/stations.csv + explicit 8098xxx Tief EVAs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvaStationRecord:
    eva7: str
    eva_clean: str
    name: str
    norm_name: str
    lat: float
    lon: float
    is_tief: bool = False


class StationEvaIndex:
    """Resolve GTFS station IDs / names / coordinates to 7-digit DB EVAs."""

    def __init__(
        self,
        stations_csv_path: str | Path = "data/raw/stations.csv",
        gtfs_cache: StaticGtfsCache | None = None,
    ) -> None:
        self.csv_path = Path(stations_csv_path)
        self.gtfs_cache = gtfs_cache
        self.by_eva_clean: dict[str, EvaStationRecord] = {}
        self.by_norm_name: dict[str, list[EvaStationRecord]] = {}
        self._gtfs_to_evas: dict[str, tuple[str, ...]] = {}
        self._load_stations_csv()

    def _register(self, rec: EvaStationRecord) -> None:
        if rec.eva_clean not in self.by_eva_clean or rec.is_tief:
            self.by_eva_clean[rec.eva_clean] = rec
        self.by_norm_name.setdefault(rec.norm_name, []).append(rec)

    def _load_stations_csv(self) -> None:
        if self.csv_path.is_file():
            with self.csv_path.open("r", encoding="utf-8") as f:
                rdr = csv.DictReader(f, delimiter=";")
                for row in rdr:
                    if (row.get("country") or "").strip().upper() != "DE":
                        continue
                    raw_eva = (row.get("db_id") or row.get("uic") or "").strip()
                    eva_clean = raw_eva.lstrip("0")
                    if not eva_clean or not eva_clean.isdigit():
                        continue
                    eva7 = eva_clean.zfill(7)
                    name = (row.get("name") or "").strip()
                    try:
                        lat = float(row.get("latitude") or 0.0)
                        lon = float(row.get("longitude") or 0.0)
                    except ValueError:
                        lat, lon = 0.0, 0.0
                    self._register(
                        EvaStationRecord(
                            eva7=eva7,
                            eva_clean=eva_clean,
                            name=name,
                            norm_name=norm_station_name(name),
                            lat=lat,
                            lon=lon,
                            is_tief=eva7.startswith("8098"),
                        )
                    )

        # Explicitly register all 8 critical 8098xxx Tief EVAs (overrides/supplements CSV).
        for eva7, info in TIEF_EVAS.items():
            eva_clean = eva7.lstrip("0")
            self._register(
                EvaStationRecord(
                    eva7=eva7,
                    eva_clean=eva_clean,
                    name=str(info["name"]),
                    norm_name=norm_station_name(str(info["name"])),
                    lat=float(info["lat"]),
                    lon=float(info["lon"]),
                    is_tief=True,
                )
            )

    def name_for_eva(self, eva: str) -> str | None:
        """Return station name for an EVA number if known."""
        clean = str(eva or "").strip().lstrip("0")
        rec = self.by_eva_clean.get(clean)
        return rec.name if rec is not None else None

    def resolve_evas(
        self,
        station_id: str,
        name: str = "",
        lat: float | None = None,
        lon: float | None = None,
    ) -> list[str]:
        """Resolve a GTFS station/zone ID or `(name, lat, lon)` to ordered 7-digit EVAs."""
        base_id, zone = strip_zone_suffix(station_id)
        zone_low = (zone or "").lower()
        name_low = (name or "").lower()
        wants_tief = (
            "tief" in zone_low
            or "s-bahn" in zone_low
            or "27-36" in zone_low
            or "(tief)" in name_low
            or "(s-bahn)" in name_low
            or "gl.27-36" in name_low
            or "gl. 27-36" in name_low
        )

        if not name and lat is None and self.gtfs_cache is not None:
            meta = self.gtfs_cache.stops.get(base_id)
            if meta is not None:
                name = meta.name
                lat = meta.lat
                lon = meta.lon

        # Direct EVA passed as station_id
        if base_id.isdigit() and len(base_id) >= 6:
            clean = base_id.lstrip("0")
            if clean in self.by_eva_clean:
                out = [self.by_eva_clean[clean].eva7]
                tief = MAIN_TO_TIEF_EVA.get(clean)
                if tief:
                    out.insert(0, tief) if wants_tief else out.append(tief)
                return out

        cache_key = f"{base_id}::{zone_low}" if zone_low else base_id
        if cache_key in self._gtfs_to_evas and not name and lat is None:
            return list(self._gtfs_to_evas[cache_key])

        candidates: list[tuple[float, EvaStationRecord]] = []
        n_norm = norm_station_name(name)
        if n_norm:
            for rec in self.by_norm_name.get(n_norm, []):
                has_rec_coords = (rec.lat != 0.0 or rec.lon != 0.0)
                if lat is not None and lon is not None and has_rec_coords:
                    dist = haversine_m(lat, lon, rec.lat, rec.lon)
                elif lat is not None and lon is not None and not has_rec_coords:
                    dist = 50000.0
                else:
                    dist = 0.0
                candidates.append((dist, rec))
            # Check explicit Tief city match
            for tief_eva, info in TIEF_EVAS.items():
                if info["city"] in n_norm and "hbf" in n_norm:
                    rec = self.by_eva_clean[tief_eva.lstrip("0")]
                    dist = (
                        haversine_m(lat, lon, rec.lat, rec.lon)
                        if lat is not None and lon is not None
                        else 0.0
                    )
                    if dist <= 1500.0 or lat is None:
                        candidates.append((dist + (0.0 if wants_tief else 50.0), rec))

        # Spatial fallback within 650m if name matching found nothing
        if not candidates and lat is not None and lon is not None and (lat != 0.0 or lon != 0.0):
            for rec in self.by_eva_clean.values():
                if not rec.lat and not rec.lon:
                    continue
                if abs(rec.lat - lat) > 0.01 or abs(rec.lon - lon) > 0.015:
                    continue
                d = haversine_m(lat, lon, rec.lat, rec.lon)
                if d <= 650.0:
                    candidates.append((d, rec))

        # Sort preferring exact zone match, valid coordinates over (0,0) ghosts, then closest distance
        def _rank(item: tuple[float, EvaStationRecord]) -> tuple[int, int, float, int, str]:
            dist, rec = item
            zone_pref = 0 if (wants_tief == rec.is_tief) else 1
            missing_coords = 0 if (rec.lat != 0.0 or rec.lon != 0.0) else 1
            return (zone_pref, missing_coords, dist, 1 if rec.is_tief else 0, rec.eva7)

        candidates.sort(key=_rank)
        seen: set[str] = set()
        evas: list[str] = []
        for _, rec in candidates:
            if rec.eva7 not in seen:
                seen.add(rec.eva7)
                evas.append(rec.eva7)
            tief = MAIN_TO_TIEF_EVA.get(rec.eva_clean)
            if tief and tief not in seen:
                seen.add(tief)
                if wants_tief:
                    evas.insert(0, tief)
                else:
                    evas.append(tief)

        if evas and cache_key not in self._gtfs_to_evas:
            self._gtfs_to_evas[cache_key] = tuple(evas)
        return evas

    def resolve_eva(
        self,
        station_id: str,
        name: str = "",
        lat: float | None = None,
        lon: float | None = None,
    ) -> str | None:
        """Resolve a GTFS station/zone ID to a primary 7-digit EVA number."""
        evas = self.resolve_evas(station_id, name=name, lat=lat, lon=lon)
        return evas[0] if evas else None


# ---------------------------------------------------------------------------
# Audit-grade OpenBoardsAuditClient (open-boards/v1)
# ---------------------------------------------------------------------------


class TokenBucketRateLimiter:
    """Thread-safe token-bucket rate limiter (`<= 50 req/min`, `burst <= 6`)."""

    def __init__(self, rate_per_min: float = 50.0, capacity: float = 6.0) -> None:
        self.rate_per_sec = max(0.01, float(rate_per_min) / 60.0)
        self.capacity = max(1.0, min(6.0, float(capacity)))
        self._tokens = self.capacity
        self._last_mono = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0, *, blocking: bool = True) -> bool:
        """Acquire `tokens`; blocks until available if `blocking=True`."""
        need = float(tokens)
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = max(0.0, now - self._last_mono)
                self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_sec)
                self._last_mono = now
                if self._tokens >= need:
                    self._tokens -= need
                    return True
                if not blocking:
                    return False
                wait_sec = (need - self._tokens) / self.rate_per_sec
            time.sleep(min(wait_sec, 0.5))


@dataclass(frozen=True)
class OpenBoardsUpdate:
    eva_clean: str
    board: str  # "arrivals" | "departures"
    service_date: str
    cat: str
    line: str
    sched_min: int
    delay_min: float | None
    is_canceled: bool
    platform_planned: str
    platform_actual: str
    terminus_name: str
    origin_name: str
    causes: tuple[str, ...]
    updated_ts: int
    time_type: str = ""
    train_num: str = ""
    ris_codes: tuple[int, ...] = ()


@dataclass(frozen=True)
class OpenBoardsLookupResult:
    update: OpenBoardsUpdate | None
    status: str  # unique | disambiguated | ambiguous | no_eva | not_polled | unmatched


def _parse_ob_dt_berlin(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
        v = float(raw)
        if v > 1e12:
            v /= 1000.0
        if v > 1e8:
            return datetime.fromtimestamp(v, tz=BERLIN_TZ)
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
            return dt.replace(tzinfo=BERLIN_TZ) if dt.tzinfo is None else dt.astimezone(BERLIN_TZ)
        except ValueError:
            return None
    return None


def _norm_ob_cat(raw_cat: str) -> str:
    c = (raw_cat or "").strip().upper()
    if c in ("ICE", "ECE", "TGV", "EST", "RJ", "RJX"):
        return "ICE"
    if c in ("IC", "EC", "EN", "NJ", "FLX", "D", "ICN"):
        return "IC"
    if c in ("RE", "IRE", "MEX", "FEX", "RRX"):
        return "RE"
    if c in ("S", "DBS"):
        return "S"
    return c


def _secondary_regional_cat(raw_cat: str, line_str: str) -> str | None:
    c = (raw_cat or "").strip().upper()
    l_up = norm_line_token(line_str)
    if c in PRIVATE_REGIONAL_OPERATORS or (c and c not in ("ICE", "IC", "RE", "RB", "S")):
        if l_up.startswith("RE"):
            return "RE"
        if l_up.startswith("S") and len(l_up) > 1 and l_up[1].isdigit():
            return "S"
        return "RB"
    return None


def _extract_localized_name(obj: Any) -> str:
    if not isinstance(obj, dict):
        return ""
    locs = obj.get("localizedNames")
    if isinstance(locs, list):
        for loc in locs:
            if isinstance(loc, dict) and loc.get("language") == "deu" and loc.get("name"):
                return str(loc["name"]).strip()
        for loc in locs:
            if isinstance(loc, dict) and loc.get("name"):
                return str(loc["name"]).strip()
    return str(obj.get("name") or "").strip()


class OpenBoardsAuditClient:
    """Audit-grade `open-boards/v1` client with batched POSTs, rate limiting, and Takt disambiguation."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        env_path: Path | None = None,
        rate_per_min: float = 50.0,
        burst: float = 6.0,
        timeout_sec: float = 8.0,
        station_index: StationEvaIndex | None = None,
    ) -> None:
        self.base_url = (
            base_url or os.environ.get("DB_OPENBOARDS_BASE_URL") or DEFAULT_OPENBOARDS_BASE_URL
        ).rstrip("/")
        self._env_file_vals = load_dotenv_values(env_path)
        self.rate_limiter = TokenBucketRateLimiter(rate_per_min=rate_per_min, capacity=burst)
        self.timeout_sec = max(0.5, float(timeout_sec))
        self.station_index = station_index

        # Separate indices for arrivals and departures:
        # (eva_clean, board, service_date, cat, sched_min) -> list[OpenBoardsUpdate]
        self.index: dict[tuple[str, str, str, str, int], list[OpenBoardsUpdate]] = {}
        self._polled_evas: dict[tuple[str, str], int] = {}  # (eva_clean, board) -> last_poll_ts
        self._stop_place_names: dict[str, str] = {}  # eva_clean -> localized name
        self._lock = threading.RLock()

    def get_credentials(self) -> tuple[str, str] | None:
        """Resolve `(client_id, api_key)` from env or `.env` without logging secrets."""
        def _get(k: str) -> str:
            return (os.environ.get(k) or self._env_file_vals.get(k) or "").strip()

        ob_key = _get("DB_OPENBOARDS_API_KEY")
        ob_cid = _get("DB_OPENBOARDS_CLIENT_ID")
        cid = ob_cid or _get("DB_CLIENT_ID")
        api_key = ob_key or _get("DB_API_KEY")
        if cid and api_key:
            return cid, api_key
        if ob_key:
            return cid, ob_key
        return None

    def is_configured(self) -> bool:
        """Return True iff OpenBoards credentials are available."""
        return self.get_credentials() is not None

    def _urlopen(self, req: urllib.request.Request) -> Any:
        parsed = urllib.parse.urlparse(req.full_url)
        if parsed.hostname in ("127.0.0.1", "localhost", "::1"):
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            return opener.open(req, timeout=self.timeout_sec)
        return urllib.request.urlopen(req, timeout=self.timeout_sec)

    def _resolve_eva_name(self, eva: str, stop_places_map: dict[str, str]) -> str:
        clean = str(eva or "").strip().lstrip("0")
        if not clean:
            return ""
        if clean in stop_places_map:
            return stop_places_map[clean]
        with self._lock:
            if clean in self._stop_place_names:
                return self._stop_place_names[clean]
        if self.station_index is not None:
            name = self.station_index.name_for_eva(clean)
            if name:
                return name
        return ""

    def ingest_payload(
        self,
        board: str,
        payload: Any,
        *,
        polled_evas: Sequence[str] = (),
        now_ts: int | None = None,
    ) -> int:
        """Parse an OpenBoards `/arrivals` or `/departures` response into `self.index`."""
        board_norm = board.strip().lower()
        if board_norm not in ("arrivals", "departures"):
            raise ValueError(f"Unsupported OpenBoards board type: {board!r}")
        ts_now = int(now_ts if now_ts is not None else time.time())
        if not isinstance(payload, dict):
            return 0

        local_sp: dict[str, str] = {}
        for sp in payload.get("stopPlaces") or []:
            if not isinstance(sp, dict):
                continue
            ev = str(sp.get("evaNumber") or "").strip().lstrip("0")
            nm = _extract_localized_name(sp)
            if ev and nm:
                local_sp[ev] = nm

        meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
        considered = meta.get("consideredStopPlaces") or []

        # Build message ID -> normalized cause & numeric RIS code lookups if present
        msg_causes: dict[int, str] = {}
        msg_ris_codes: dict[int, list[int]] = {}
        messages = payload.get("messages")
        if isinstance(messages, dict):
            for d in messages.get("disruptions") or []:
                if isinstance(d, dict) and d.get("messageID") is not None and not isinstance(d.get("messageID"), bool):
                    try:
                        mid = int(d["messageID"])
                    except (TypeError, ValueError):
                        continue
                    c = str(d.get("cause") or "").strip().upper()
                    if c:
                        msg_causes[mid] = c
            for bucket_key in ("risCauseCodes", "risQualityDeviations"):
                for entry in messages.get(bucket_key) or []:
                    if not isinstance(entry, dict):
                        continue
                    mid_raw = entry.get("messageID")
                    if mid_raw is None or isinstance(mid_raw, bool):
                        continue
                    try:
                        mid = int(mid_raw)
                    except (TypeError, ValueError):
                        continue
                    c = str(entry.get("cause") or "").strip().upper()
                    if c and mid not in msg_causes:
                        msg_causes[mid] = c
                    code_raw = entry.get("code")
                    if code_raw is not None and not isinstance(code_raw, bool):
                        try:
                            code_val = int(str(code_raw).strip())
                        except (TypeError, ValueError):
                            code_val = 0
                        if code_val > 0:
                            lst = msg_ris_codes.setdefault(mid, [])
                            if code_val not in lst:
                                lst.append(code_val)

        entries = payload.get(board_norm)
        if not isinstance(entries, list):
            entries = []

        parsed: list[OpenBoardsUpdate] = []
        for item in entries:
            if not isinstance(item, dict):
                continue
            eva_clean = str(item.get("evaNumber") or "").strip().lstrip("0")
            if not eva_clean and len(polled_evas) == 1:
                eva_clean = str(polled_evas[0]).strip().lstrip("0")
            if not eva_clean:
                continue

            dt_sched = _parse_ob_dt_berlin(
                item.get("timeSchedule") or item.get("scheduledTime")
            )
            if dt_sched is None:
                continue
            service_date = dt_sched.date().isoformat()
            sched_min = dt_sched.hour * 60 + dt_sched.minute

            dt_act = _parse_ob_dt_berlin(item.get("time") or item.get("actualTime"))
            delay_min: float | None = None
            if dt_act is not None:
                delay_min = round((dt_act - dt_sched).total_seconds() / 60.0, 3)

            tr = item.get("transport") if isinstance(item.get("transport"), dict) else {}
            jinfo = item.get("journeyInfo") if isinstance(item.get("journeyInfo"), dict) else {}
            tr_start = (
                jinfo.get("transportAtStart")
                if isinstance(jinfo.get("transportAtStart"), dict)
                else {}
            )

            raw_cat = str(
                tr.get("category") or tr_start.get("category") or item.get("category") or ""
            ).strip()
            line_obj = tr.get("line") if isinstance(tr.get("line"), dict) else {}
            line_name = str(
                line_obj.get("name")
                or tr.get("journeyDescription")
                or tr_start.get("journeyDescription")
                or raw_cat
            ).strip()
            cat = _norm_ob_cat(raw_cat)
            if not cat and line_name:
                m = re.match(r"^([A-Za-z]+)", line_name)
                if m:
                    cat = _norm_ob_cat(m.group(1))
                    raw_cat = m.group(1)

            plat_plan_obj = item.get("platformSchedule")
            plat_act_obj = item.get("platform")
            plat_plan = (
                str(plat_plan_obj.get("name") or "").strip()
                if isinstance(plat_plan_obj, dict)
                else str(plat_plan_obj or "").strip()
            )
            plat_act = (
                str(plat_act_obj.get("name") or "").strip()
                if isinstance(plat_act_obj, dict)
                else str(plat_act_obj or "").strip()
            ) or plat_plan

            is_canceled = bool(item.get("cancelled") or item.get("canceled"))
            if not is_canceled:
                orig_obj = jinfo.get("origin") if isinstance(jinfo.get("origin"), dict) else {}
                dest_obj = (
                    jinfo.get("destination") if isinstance(jinfo.get("destination"), dict) else {}
                )
                if board_norm == "departures" and orig_obj.get("cancelled") and str(
                    orig_obj.get("evaNumber") or ""
                ).lstrip("0") == eva_clean:
                    is_canceled = True
                if board_norm == "arrivals" and dest_obj.get("cancelled") and str(
                    dest_obj.get("evaNumber") or ""
                ).lstrip("0") == eva_clean:
                    is_canceled = True

            # Resolve terminus & origin via stopPlaces
            dest_eva = ""
            dir_obj = tr.get("direction") if isinstance(tr.get("direction"), dict) else {}
            dir_sps = dir_obj.get("stopPlaces") if isinstance(dir_obj.get("stopPlaces"), list) else []
            if dir_sps and isinstance(dir_sps[0], dict):
                dest_eva = str(dir_sps[0].get("evaNumber") or "").strip()
            if not dest_eva:
                dest_obj = (
                    jinfo.get("destination") if isinstance(jinfo.get("destination"), dict) else {}
                )
                dest_eva = str(dest_obj.get("evaNumber") or "").strip()
            terminus_name = self._resolve_eva_name(dest_eva, local_sp)

            orig_obj = jinfo.get("origin") if isinstance(jinfo.get("origin"), dict) else {}
            orig_eva = str(orig_obj.get("evaNumber") or "").strip()
            origin_name = self._resolve_eva_name(orig_eva, local_sp)

            causes: list[str] = []
            ris_codes: list[int] = []
            for mid in item.get("messages") or []:
                if isinstance(mid, int) and not isinstance(mid, bool):
                    if mid in msg_causes:
                        c = msg_causes[mid]
                        if c not in causes:
                            causes.append(c)
                    for rc in msg_ris_codes.get(mid, ()):
                        if rc > 0 and rc not in ris_codes:
                            ris_codes.append(rc)
                elif isinstance(mid, dict):
                    c = str(mid.get("cause") or "").strip().upper()
                    if c and c not in causes:
                        causes.append(c)
                    code_raw = mid.get("code")
                    if code_raw is not None and not isinstance(code_raw, bool):
                        try:
                            rc = int(str(code_raw).strip())
                        except (TypeError, ValueError):
                            rc = 0
                        if rc > 0 and rc not in ris_codes:
                            ris_codes.append(rc)

            train_num = str(
                tr.get("number")
                or tr_start.get("number")
                or tr.get("journeyNumber")
                or item.get("trainNumber")
                or ""
            ).strip()
            if not train_num and line_name:
                m_tn = re.search(r"\b(\d{1,6})\b", line_name)
                if m_tn:
                    train_num = m_tn.group(1)

            time_type = str(item.get("timeType") or "").strip().upper()
            upd = OpenBoardsUpdate(
                eva_clean=eva_clean,
                board=board_norm,
                service_date=service_date,
                cat=cat,
                line=line_name,
                sched_min=sched_min,
                delay_min=delay_min,
                is_canceled=is_canceled,
                platform_planned=plat_plan,
                platform_actual=plat_act,
                terminus_name=terminus_name,
                origin_name=origin_name,
                causes=tuple(causes),
                updated_ts=ts_now,
                time_type=time_type,
                train_num=train_num,
                ris_codes=tuple(ris_codes),
            )
            parsed.append(upd)

        cutoff = ts_now - 21600
        with self._lock:
            self._stop_place_names.update(local_sp)
            for ev in list(polled_evas) + list(considered):
                ec = str(ev or "").strip().lstrip("0")
                if ec:
                    self._polled_evas[(ec, board_norm)] = ts_now

            # Replace matching slots touched by this batch to avoid stale duplicates
            touched_slots: dict[tuple[str, str, str, str, int], list[OpenBoardsUpdate]] = {}
            for upd in parsed:
                self._polled_evas[(upd.eva_clean, board_norm)] = ts_now
                keys = [(upd.eva_clean, board_norm, upd.service_date, upd.cat, upd.sched_min)]
                sec = _secondary_regional_cat(upd.cat, upd.line)
                if sec and sec != upd.cat:
                    keys.append((upd.eva_clean, board_norm, upd.service_date, sec, upd.sched_min))
                for k in keys:
                    touched_slots.setdefault(k, []).append(upd)

            for k, lst in touched_slots.items():
                self.index[k] = lst

            for k in list(self.index.keys()):
                fresh = [u for u in self.index[k] if u.updated_ts >= cutoff]
                if fresh:
                    self.index[k] = fresh
                else:
                    del self.index[k]
        return len(parsed)

    def poll_boards(
        self,
        evas: Sequence[str],
        *,
        boards: Sequence[str] = ("arrivals", "departures"),
        time_start: datetime | None = None,
        time_end: datetime | None = None,
        now_ts: int | None = None,
    ) -> dict[str, int]:
        """Batch-poll up to 15 EVAs/call via `POST /arrivals` and `POST /departures`."""
        creds = self.get_credentials()
        if creds is None or not evas:
            return {"requests": 0, "ingested": 0}
        cid, api_key = creds

        clean_evas: list[str] = []
        seen: set[str] = set()
        for ev in evas:
            ec = str(ev or "").strip().lstrip("0")
            if ec and ec not in seen:
                seen.add(ec)
                clean_evas.append(ec.zfill(7))
        if not clean_evas:
            return {"requests": 0, "ingested": 0}

        now_b = (
            datetime.fromtimestamp(now_ts, tz=BERLIN_TZ)
            if now_ts is not None
            else datetime.now(BERLIN_TZ)
        )
        t_start = (time_start or (now_b - timedelta(minutes=20))).isoformat(timespec="seconds")
        t_end = (time_end or (now_b + timedelta(minutes=45))).isoformat(timespec="seconds")
        ts_val = int(now_ts if now_ts is not None else time.time())

        headers = {
            "DB-Api-Key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "resilient-transit-audit/1.0",
        }
        if cid:
            headers["DB-Client-Id"] = cid

        req_count = 0
        ingested = 0
        for i in range(0, len(clean_evas), 15):
            batch = clean_evas[i : i + 15]
            body = json.dumps(
                {
                    "stopPlaceOrStation": {
                        "evaNumbers": batch,
                        "boardConfigurations": ["NONE"],
                    },
                    "timeWindow": {"timeStart": t_start, "timeEnd": t_end},
                    "maxEntriesPerTransportType": 50,
                    "sortBy": "TIME",
                }
            ).encode("utf-8")
            for board in boards:
                board_norm = board.strip().lower()
                self.rate_limiter.acquire(1.0, blocking=True)
                req_count += 1
                url = f"{self.base_url}/{board_norm}"
                req = urllib.request.Request(url, data=body, method="POST", headers=headers)
                try:
                    with self._urlopen(req) as resp:
                        if 200 <= resp.status < 300:
                            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
                            ingested += self.ingest_payload(
                                board_norm,
                                payload,
                                polled_evas=batch,
                                now_ts=ts_val,
                            )
                except urllib.error.HTTPError as exc:
                    err_body = ""
                    try:
                        raw_err = exc.read().decode("utf-8", errors="replace")[:300]
                        err_body = " ".join(
                            "".join(ch if ch.isprintable() else " " for ch in raw_err).split()
                        )
                    except Exception:
                        pass
                    log.warning(
                        "OpenBoards POST /%s HTTP %s for %d EVAs: %s",
                        board_norm,
                        exc.code,
                        len(batch),
                        err_body,
                    )
                except Exception as exc:
                    reason = getattr(exc, "reason", exc)
                    log.warning(
                        "OpenBoards POST /%s error for %d EVAs: %s (%s)",
                        board_norm,
                        len(batch),
                        type(exc).__name__,
                        str(reason)[:160],
                    )
        return {"requests": req_count, "ingested": ingested}

    def _disambiguate(
        self,
        candidates: list[OpenBoardsUpdate],
        *,
        route_short: str = "",
        terminus_name: str = "",
    ) -> OpenBoardsLookupResult:
        if not candidates:
            return OpenBoardsLookupResult(update=None, status="unmatched")
        if len(candidates) == 1:
            return OpenBoardsLookupResult(update=candidates[0], status="unique")

        narrowed = list(candidates)
        rt_tok = norm_line_token(route_short)
        if rt_tok:
            line_hits = [u for u in narrowed if norm_line_token(u.line) == rt_tok]
            if not line_hits:
                # Match numeric/line suffix when category differs (e.g. "HLB RB41" vs "RB 41")
                m = re.search(r"([A-Z]*\d+)$", rt_tok)
                if m:
                    suf = m.group(1)
                    line_hits = [
                        u for u in narrowed if norm_line_token(u.line).endswith(suf)
                    ]
            if len(line_hits) == 1:
                return OpenBoardsLookupResult(update=line_hits[0], status="disambiguated")
            if line_hits:
                narrowed = line_hits

        term_norm = norm_station_name(terminus_name)
        if term_norm and len(narrowed) > 1:
            term_tokens = [t for t in term_norm.split() if len(t) >= 3 and t != "hbf"]
            term_hits = []
            for u in narrowed:
                u_term = norm_station_name(u.terminus_name)
                if not u_term:
                    continue
                if u_term == term_norm or u_term in term_norm or term_norm in u_term:
                    term_hits.append(u)
                elif term_tokens and any(tok in u_term for tok in term_tokens):
                    term_hits.append(u)
            if len(term_hits) == 1:
                return OpenBoardsLookupResult(update=term_hits[0], status="disambiguated")
            if term_hits:
                narrowed = term_hits

        if len(narrowed) == 1:
            return OpenBoardsLookupResult(update=narrowed[0], status="disambiguated")
        return OpenBoardsLookupResult(update=None, status="ambiguous")

    def lookup(
        self,
        *,
        evas: Sequence[str],
        board: str,
        service_date: str,
        cat: str,
        sched_min: int,
        route_short: str = "",
        terminus_name: str = "",
    ) -> OpenBoardsLookupResult:
        """Look up an arrival/departure update using `(eva_clean, board, service_date, cat, sched_min)`.

        Note: NEVER parses opaque base36 `raw_trip_id` as `train_num`.
        """
        board_norm = board.strip().lower()
        clean_evas = [str(e or "").strip().lstrip("0") for e in evas if str(e or "").strip()]
        if not clean_evas:
            return OpenBoardsLookupResult(update=None, status="no_eva")

        eff_date = service_date
        eff_min = int(sched_min)
        if eff_min >= 1440:
            eff_date = (date.fromisoformat(service_date) + timedelta(days=eff_min // 1440)).isoformat()
            eff_min = eff_min % 1440

        cat_u = _norm_ob_cat(cat)
        sec_cat = _secondary_regional_cat(cat_u, route_short)
        cat_order = [cat_u]
        if sec_cat and sec_cat not in cat_order:
            cat_order.append(sec_cat)
        elif cat_u in ("RE", "RB") and "RB" not in cat_order:
            cat_order.append("RB")

        with self._lock:
            any_polled = any((ec, board_norm) in self._polled_evas for ec in clean_evas)
            if not any_polled:
                return OpenBoardsLookupResult(update=None, status="not_polled")

            for c_key in cat_order:
                cands: list[OpenBoardsUpdate] = []
                for ec in clean_evas:
                    hits = self.index.get((ec, board_norm, eff_date, c_key, eff_min), [])
                    for h in hits:
                        if h not in cands:
                            cands.append(h)
                if cands:
                    return self._disambiguate(
                        cands,
                        route_short=route_short,
                        terminus_name=terminus_name,
                    )

        return OpenBoardsLookupResult(update=None, status="unmatched")

    def export_compact_snapshot(
        self,
        *,
        now_ts: int,
        max_age_sec: int = 900,
    ) -> bytes | None:
        """Export a compact JSON snapshot of recently polled OpenBoards cause/platform/backfill entries.

        Preserves all entries updated within `max_age_sec` of `now_ts` (including delay,
        cancellation, platform change, REAL/PREVIEW status, and RIS disruption causes) so
        offline vault replays can reconstruct exact OpenBoards cause & backfill signals.
        """
        cutoff = int(now_ts) - max(60, int(max_age_sec))
        records: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str, str, str, int]] = set()
        with self._lock:
            polled_evas = sorted({eva for (eva, _b), ts in self._polled_evas.items() if ts >= cutoff})
            for entries in self.index.values():
                for u in entries:
                    if u.updated_ts < cutoff:
                        continue
                    dedup_key = (u.eva_clean, u.board, u.service_date, u.cat, u.line, u.sched_min)
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)
                    rec: dict[str, Any] = {
                        "eva": u.eva_clean,
                        "b": "a" if u.board == "arrivals" else "d",
                        "dt": u.service_date,
                        "cat": u.cat,
                        "ln": u.line,
                        "sm": int(u.sched_min),
                        "ts": int(u.updated_ts),
                    }
                    if u.delay_min is not None:
                        rec["dm"] = round(float(u.delay_min), 2)
                    if u.is_canceled:
                        rec["can"] = 1
                    if u.time_type:
                        rec["tt"] = u.time_type
                    if u.platform_planned:
                        rec["pp"] = u.platform_planned
                    if u.platform_actual and u.platform_actual != u.platform_planned:
                        rec["pa"] = u.platform_actual
                    if u.causes:
                        rec["cs"] = list(u.causes)
                    if u.train_num:
                        rec["tn"] = u.train_num
                    if u.ris_codes:
                        rec["rc"] = list(u.ris_codes)
                    records.append(rec)
        if not records:
            return None
        payload = {
            "v": 2,
            "captured_ts": int(now_ts),
            "polled_evas": polled_evas,
            "n_records": len(records),
            "records": records,
        }
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
