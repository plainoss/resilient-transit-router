"""Fetch historical German DWD hourly weather via Bright Sky API (with DWD CDC fallback) for the rail hub grid."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import io
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
import unicodedata
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
DEFAULT_OUTPUT = PROC_DIR / "dwd_weather.parquet"

BRIGHTSKY_URL = "https://api.brightsky.dev/weather"
DWD_CDC_BASE = "https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly"
DEFAULT_START_DATE = "2026-07-01"
DEFAULT_END_DATE = "2026-12-16"
CHUNK_DAYS = 28

VALID_CONDITIONS = frozenset(
    {"dry", "fog", "rain", "sleet", "snow", "hail", "thunderstorm"}
)
HIGH_WIND_THRESHOLD_KMH = 60.0

_CDC_CACHE_LOCK = threading.Lock()
_CDC_STATION_LIST_CACHE: dict[str, list[dict[str, Any]]] = {}
_CDC_ZIP_CACHE: dict[tuple[str, str], dict[pd.Timestamp, dict[str, float | None]]] = {}


@dataclass(frozen=True)
class WeatherHub:
    node_id: str
    name: str
    lat: float
    lon: float
    region: str


# 35 representative hubs across Germany's primary rail corridors (including all 30 named hubs
# plus 5 strategic regional hubs: Fulda, Magdeburg, Kiel, Stralsund, Passau).
WEATHER_HUBS: tuple[WeatherHub, ...] = (
    WeatherHub("berlin", "Berlin", 52.5251, 13.3694, "Berlin/Brandenburg"),
    WeatherHub("hamburg", "Hamburg", 53.5528, 10.0067, "North"),
    WeatherHub("muenchen", "München", 48.1402, 11.5583, "Bavaria South"),
    WeatherHub("frankfurt", "Frankfurt (Main)", 50.1072, 8.6638, "Rhine-Main"),
    WeatherHub("stuttgart", "Stuttgart", 48.7840, 9.1816, "Baden-Württemberg"),
    WeatherHub("koeln", "Köln", 50.9432, 6.9589, "Rhineland"),
    WeatherHub("mannheim", "Mannheim", 49.4796, 8.4694, "Rhine-Neckar"),
    WeatherHub("karlsruhe", "Karlsruhe", 48.9936, 8.4017, "Upper Rhine North"),
    WeatherHub("ulm", "Ulm", 48.3994, 9.9830, "Danube/Alb"),
    WeatherHub("augsburg", "Augsburg", 48.3654, 10.8856, "Swabia"),
    WeatherHub("nuernberg", "Nürnberg", 49.4456, 11.0829, "Franconia"),
    WeatherHub("wuerzburg", "Würzburg", 49.8018, 9.9357, "Main-Franconia"),
    WeatherHub("hannover", "Hannover", 52.3767, 9.7410, "Lower Saxony"),
    WeatherHub("goettingen", "Göttingen", 51.5367, 9.9261, "South Lower Saxony"),
    WeatherHub("kassel", "Kassel", 51.3183, 9.4465, "North Hesse"),
    WeatherHub("dortmund", "Dortmund", 51.5179, 7.4593, "Ruhr East"),
    WeatherHub("duisburg", "Duisburg", 51.4297, 6.7759, "Ruhr West"),
    WeatherHub("essen", "Essen", 51.4514, 7.0148, "Ruhr Central"),
    WeatherHub("bremen", "Bremen", 53.0831, 8.8136, "Northwest"),
    WeatherHub("leipzig", "Leipzig", 51.3455, 12.3821, "Central Germany"),
    WeatherHub("dresden", "Dresden", 51.0406, 13.7320, "Saxony East"),
    WeatherHub("erfurt", "Erfurt", 50.9726, 11.0385, "Thuringia"),
    WeatherHub("freiburg", "Freiburg (Breisgau)", 47.9977, 7.8414, "Upper Rhine South"),
    WeatherHub("offenburg", "Offenburg", 48.4765, 7.9467, "Ortenau/Black Forest"),
    WeatherHub("koblenz", "Koblenz", 50.3510, 7.5889, "Middle Rhine"),
    WeatherHub("saarbruecken", "Saarbrücken", 49.2411, 6.9910, "Saarland"),
    WeatherHub("regensburg", "Regensburg", 49.0117, 12.0996, "East Bavaria"),
    WeatherHub("muenster", "Münster (Westf)", 51.9566, 7.6357, "Münsterland"),
    WeatherHub("osnabrueck", "Osnabrück", 52.2728, 8.0618, "Weser-Ems"),
    WeatherHub("rostock", "Rostock", 54.0782, 12.1312, "Baltic Coast"),
    WeatherHub("fulda", "Fulda", 50.5547, 9.6838, "East Hesse Corridor"),
    WeatherHub("magdeburg", "Magdeburg", 52.1306, 11.6272, "Saxony-Anhalt"),
    WeatherHub("kiel", "Kiel", 54.3149, 10.1319, "Schleswig-Holstein"),
    WeatherHub("stralsund", "Stralsund", 54.3077, 13.0794, "Northeast Coast"),
    WeatherHub("passau", "Passau", 48.5736, 13.4508, "Lower Bavaria"),
)

HUB_BY_ID: dict[str, WeatherHub] = {h.node_id: h for h in WEATHER_HUBS}


def norm_station(name: str) -> str:
    """Normalize German station names identically to train_delay_model.norm_station."""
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


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers."""
    r_km = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_km * math.asin(math.sqrt(min(1.0, a)))


def nearest_weather_node(lat: float, lon: float) -> tuple[str, float]:
    """Return (node_id, distance_km) of the nearest WeatherHub to (lat, lon)."""
    best_id = ""
    best_dist = float("inf")
    for hub in WEATHER_HUBS:
        d = haversine_km(lat, lon, hub.lat, hub.lon)
        if d < best_dist:
            best_dist = d
            best_id = hub.node_id
    return best_id, round(best_dist, 3)


def _load_clean_station_coords(
    stations_csv_path: Path,
    gtfs_zips: tuple[Path, ...] | None = None,
) -> tuple[dict[str, tuple[float, float, str]], dict[str, tuple[float, float, str]], dict[str, tuple[float, float]]]:
    """Load clean German station coordinates from stations.csv (db_id only, no uic collision) and GTFS."""
    csv_80_by_norm: dict[str, tuple[float, float, str]] = {}
    csv_any_by_norm: dict[str, tuple[float, float, str]] = {}

    if stations_csv_path.exists():
        with stations_csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                if (row.get("country") or "").strip() != "DE":
                    continue
                lat_s, lon_s = row.get("latitude"), row.get("longitude")
                if not lat_s or not lon_s:
                    continue
                try:
                    lat_f, lon_f = float(lat_s), float(lon_s)
                except ValueError:
                    continue
                raw_name = (row.get("name") or "").strip()
                skey = norm_station(raw_name)
                if not skey:
                    continue
                db_id = (row.get("db_id") or "").strip().lstrip("0")
                if db_id.startswith("80"):
                    csv_80_by_norm.setdefault(skey, (lat_f, lon_f, raw_name))
                csv_any_by_norm.setdefault(skey, (lat_f, lon_f, raw_name))

    gtfs_by_norm: dict[str, tuple[float, float]] = {}
    if gtfs_zips is None:
        gtfs_zips = (RAW_DIR / "fv_free.zip", RAW_DIR / "rv_free.zip")
    for zp in gtfs_zips:
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as z:
            if "stops.txt" not in z.namelist():
                continue
            rows = list(csv.DictReader(io.StringIO(z.read("stops.txt").decode("utf-8"))))
            # Pass 1: parent stations first; Pass 2: remaining stops
            for parent_only in (True, False):
                for row in rows:
                    if parent_only and not (row.get("location_type") == "1" or not row.get("parent_station")):
                        continue
                    lat_s, lon_s = row.get("stop_lat"), row.get("stop_lon")
                    if not lat_s or not lon_s:
                        continue
                    try:
                        lat_f, lon_f = float(lat_s), float(lon_s)
                    except ValueError:
                        continue
                    skey = norm_station(row.get("stop_name") or "")
                    if skey:
                        gtfs_by_norm.setdefault(skey, (lat_f, lon_f))

    return csv_80_by_norm, csv_any_by_norm, gtfs_by_norm


def build_station_node_mapping(
    delay_model_path: Path | None = None,
    stations_csv_path: Path | None = None,
    gtfs_zips: tuple[Path, ...] | None = None,
) -> dict[str, dict[str, Any]]:
    """Map canonical German rail station keys to their nearest weather hub node_id.

    Always uses normalized station names (`norm_station`) as keys in both primary
    (`delay_model.json` + clean `stations.csv`/GTFS coordinate reconciliation) and
    `stations.csv`-only fallback modes.
    """
    if delay_model_path is None:
        delay_model_path = PROC_DIR / "delay_model.json"
    if stations_csv_path is None:
        stations_csv_path = RAW_DIR / "stations.csv"

    csv_80_by_norm, csv_any_by_norm, gtfs_by_norm = _load_clean_station_coords(
        stations_csv_path, gtfs_zips=gtfs_zips
    )
    mapping: dict[str, dict[str, Any]] = {}

    if delay_model_path.exists():
        with delay_model_path.open("r", encoding="utf-8") as f:
            dm = json.load(f)
        station_meta = dm.get("station_meta", {})
        for skey, meta in station_meta.items():
            lat_f: float | None = None
            lon_f: float | None = None
            # Prefer clean DE db_id=80* / DE stations.csv / GTFS coords over delay_model.json
            # because delay_model.json has upstream uic/db_id collisions and 19 null-coord entries.
            if skey in csv_80_by_norm:
                lat_f, lon_f, _ = csv_80_by_norm[skey]
            elif skey in csv_any_by_norm:
                lat_f, lon_f, _ = csv_any_by_norm[skey]
            elif skey in gtfs_by_norm:
                lat_f, lon_f = gtfs_by_norm[skey]
            elif meta.get("lat") is not None and meta.get("lon") is not None:
                lat_f, lon_f = float(meta["lat"]), float(meta["lon"])
            elif skey.endswith(" s bahn"):
                base = skey[: -len(" s bahn")].strip()
                if base in csv_80_by_norm:
                    lat_f, lon_f, _ = csv_80_by_norm[base]
                elif base in gtfs_by_norm:
                    lat_f, lon_f = gtfs_by_norm[base]

            if lat_f is None or lon_f is None:
                continue
            node_id, dist_km = nearest_weather_node(lat_f, lon_f)
            mapping[skey] = {
                "canonical_name": meta.get("canonical_name", skey),
                "lat": round(lat_f, 6),
                "lon": round(lon_f, 6),
                "node_id": node_id,
                "distance_km": dist_km,
            }
    else:
        for src in (csv_80_by_norm, csv_any_by_norm):
            for skey, (lat_f, lon_f, raw_name) in src.items():
                if skey in mapping:
                    continue
                node_id, dist_km = nearest_weather_node(lat_f, lon_f)
                mapping[skey] = {
                    "canonical_name": raw_name,
                    "lat": round(lat_f, 6),
                    "lon": round(lon_f, 6),
                    "node_id": node_id,
                    "distance_km": dist_km,
                }
        for skey, (lat_f, lon_f) in gtfs_by_norm.items():
            if skey in mapping:
                continue
            node_id, dist_km = nearest_weather_node(lat_f, lon_f)
            mapping[skey] = {
                "canonical_name": skey,
                "lat": round(lat_f, 6),
                "lon": round(lon_f, 6),
                "node_id": node_id,
                "distance_km": dist_km,
            }

    return mapping


def load_station_node_mapping(parquet_path: Path = DEFAULT_OUTPUT) -> dict[str, dict[str, Any]]:
    """Load the embedded station_to_node mapping from dwd_weather.parquet metadata."""
    pf = pq.ParquetFile(parquet_path)
    meta = pf.schema_arrow.metadata or {}
    if b"station_to_node" not in meta:
        raise KeyError(f"station_to_node metadata missing in {parquet_path}")
    return json.loads(meta[b"station_to_node"].decode("utf-8"))


def iter_date_chunks(start_d: date, end_d: date, chunk_days: int = CHUNK_DAYS) -> list[tuple[date, date]]:
    """Split an inclusive date range [start_d, end_d] into non-overlapping inclusive chunks."""
    chunks: list[tuple[date, date]] = []
    cur = start_d
    while cur <= end_d:
        nxt = min(end_d, cur + timedelta(days=chunk_days - 1))
        chunks.append((cur, nxt))
        cur = nxt + timedelta(days=1)
    return chunks


def _request_brightsky_chunk(
    session: requests.Session,
    hub: WeatherHub,
    chunk_start: date,
    chunk_end: date,
    max_retries: int = 4,
) -> tuple[dict[str, Any], int]:
    """Fetch one Bright Sky chunk with polite retries and exponential backoff."""
    params = {
        "lat": f"{hub.lat:.4f}",
        "lon": f"{hub.lon:.4f}",
        "date": f"{chunk_start.isoformat()}T00:00:00Z",
        "last_date": f"{chunk_end.isoformat()}T23:00:00Z",
        "tz": "UTC",
        "units": "dwd",
    }
    backoff = 1.0
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = session.get(BRIGHTSKY_URL, params=params, timeout=(10, 30))
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = requests.HTTPError(
                    f"HTTP {resp.status_code} from Bright Sky", response=resp
                )
                if attempt + 1 < max_retries:
                    retry_after = resp.headers.get("Retry-After")
                    sleep_s = float(retry_after) if retry_after and retry_after.isdigit() else backoff
                    time.sleep(min(sleep_s, 15.0))
                    backoff *= 2.0
                continue
            resp.raise_for_status()
            payload = resp.json()
            return payload, len(resp.content)
        except (requests.RequestException, ValueError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(backoff)
                backoff *= 2.0
    raise RuntimeError(
        f"Bright Sky failed for hub={hub.node_id} [{chunk_start}..{chunk_end}]: {last_err}"
    )


def _map_wmo_ww_to_condition(ww: float | int | None) -> str | None:
    """Map WMO present-weather code (DWD WW) to canonical Bright Sky condition."""
    if ww is None:
        return None
    code = int(round(ww))
    if code in (17, 29, 91, 92, 93, 94, 95, 97, 98):
        return "thunderstorm"
    if code in (89, 90, 96, 99):
        return "hail"
    if code in (26, 27, 85, 86, 87, 88) or 70 <= code <= 79:
        return "snow"
    if code in (23, 68, 69, 83, 84):
        return "sleet"
    if code in (20, 21, 22, 24, 25, 80, 81, 82) or 50 <= code <= 67:
        return "rain"
    if code in (10, 11, 12, 28) or 40 <= code <= 49:
        return "fog"
    if 0 <= code <= 19 or code == 100:
        return "dry"
    return None


def _get_cdc_station_list(
    session: requests.Session, param_dir: str, code: str
) -> tuple[list[dict[str, Any]], int]:
    """Fetch and parse DWD CDC station list for one hourly parameter."""
    with _CDC_CACHE_LOCK:
        cached = _CDC_STATION_LIST_CACHE.get(code)
    if cached is not None:
        return cached, 0

    url = f"{DWD_CDC_BASE}/{param_dir}/recent/{code}_Stundenwerte_Beschreibung_Stationen.txt"
    resp = session.get(url, timeout=(10, 30))
    resp.raise_for_status()
    nbytes = len(resp.content)
    stations: list[dict[str, Any]] = []
    for line in resp.content.decode("latin-1").splitlines()[2:]:
        parts = line.split()
        if len(parts) < 6:
            continue
        try:
            sid = parts[0].zfill(5)
            von = date(int(parts[1][:4]), int(parts[1][4:6]), int(parts[1][6:8]))
            bis = date(int(parts[2][:4]), int(parts[2][4:6]), int(parts[2][6:8]))
            lat = float(parts[4])
            lon = float(parts[5])
        except ValueError:
            continue
        stations.append({"sid": sid, "von": von, "bis": bis, "lat": lat, "lon": lon})

    with _CDC_CACHE_LOCK:
        _CDC_STATION_LIST_CACHE[code] = stations
    return stations, nbytes


def _fetch_cdc_param_zip(
    session: requests.Session,
    param_dir: str,
    code: str,
    sid: str,
    start_ts_utc: pd.Timestamp,
    end_ts_utc: pd.Timestamp,
) -> tuple[dict[pd.Timestamp, dict[str, float | None]], int]:
    """Download and parse one DWD CDC recent hourly archive zip for station sid."""
    cache_key = (code, sid)
    with _CDC_CACHE_LOCK:
        cached = _CDC_ZIP_CACHE.get(cache_key)
    if cached is not None:
        return cached, 0

    url = f"{DWD_CDC_BASE}/{param_dir}/recent/stundenwerte_{code}_{sid}_akt.zip"
    resp = session.get(url, timeout=(10, 30))
    resp.raise_for_status()
    nbytes = len(resp.content)

    out: dict[pd.Timestamp, dict[str, float | None]] = {}
    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        prod_files = [n for n in z.namelist() if n.startswith("produkt_")]
        if not prod_files:
            return out, nbytes
        text = z.read(prod_files[0]).decode("latin-1")
        reader = csv.DictReader(io.StringIO(text), delimiter=";", skipinitialspace=True)
        for row in reader:
            cleaned = {k.strip(): (v.strip() if v is not None else "") for k, v in row.items() if k}
            md = cleaned.get("MESS_DATUM", "")
            if len(md) < 10:
                continue
            try:
                ts = pd.Timestamp(
                    f"{md[:4]}-{md[4:6]}-{md[6:8]}T{md[8:10]}:00:00Z"
                )
            except ValueError:
                continue
            if ts < start_ts_utc or ts > end_ts_utc:
                continue

            def _num(col: str) -> float | None:
                raw = cleaned.get(col, "")
                if not raw or raw in ("-999", "-999.0"):
                    return None
                val = float(raw)
                return None if val <= -900.0 else val

            if code == "TU":
                out[ts] = {"temp_c": _num("TT_TU")}
            elif code == "FF":
                ws = _num("F")
                out[ts] = {"wind_speed_kmh": ws * 3.6 if ws is not None else None}
            elif code == "FX":
                wg = _num("FX_911")
                out[ts] = {"wind_gust_kmh": wg * 3.6 if wg is not None else None}
            elif code == "RR":
                out[ts] = {"precip_mm": _num("R1")}
            elif code == "WW":
                out[ts] = {"ww": _num("WW")}

    with _CDC_CACHE_LOCK:
        _CDC_ZIP_CACHE[cache_key] = out
    return out, nbytes


def fetch_hub_weather_cdc(
    hub: WeatherHub,
    start_ts_utc: pd.Timestamp,
    end_ts_utc: pd.Timestamp,
    session: requests.Session | None = None,
) -> tuple[dict[pd.Timestamp, dict[str, Any]], int]:
    """Direct DWD CDC Open Data fallback for one hub across recent hourly parameter zips."""
    own_session = session is None
    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": "resilient-transit-router/1.0 (dwd-cdc-fallback)"})

    bytes_downloaded = 0
    param_specs = [
        ("air_temperature", "TU"),
        ("wind", "FF"),
        ("extreme_wind", "FX"),
        ("precipitation", "RR"),
        ("weather_phenomena", "WW"),
    ]
    start_d = start_ts_utc.date()
    merged: dict[pd.Timestamp, dict[str, Any]] = {}
    primary_sid = ""

    try:
        for param_dir, code in param_specs:
            stations, nb = _get_cdc_station_list(session, param_dir, code)
            bytes_downloaded += nb
            candidates = [
                (haversine_km(hub.lat, hub.lon, s["lat"], s["lon"]), s)
                for s in stations
                if s["bis"] >= start_d
            ]
            candidates.sort(key=lambda x: x[0])
            series: dict[pd.Timestamp, dict[str, float | None]] = {}
            chosen_sid = ""
            for _, cand in candidates[:4]:
                try:
                    series, nbz = _fetch_cdc_param_zip(
                        session, param_dir, code, cand["sid"], start_ts_utc, end_ts_utc
                    )
                    bytes_downloaded += nbz
                    if series:
                        chosen_sid = cand["sid"]
                        break
                except requests.RequestException:
                    continue
            if code == "TU" and chosen_sid:
                primary_sid = chosen_sid

            for ts, vals in series.items():
                rec = merged.setdefault(
                    ts,
                    {
                        "timestamp_utc": ts,
                        "wind_gust_kmh": None,
                        "wind_speed_kmh": None,
                        "temp_c": None,
                        "precip_mm": None,
                        "raw_condition": None,
                        "source_type": "cdc_historical",
                        "dwd_station_id": primary_sid or chosen_sid,
                    },
                )
                if code == "WW":
                    rec["raw_condition"] = _map_wmo_ww_to_condition(vals.get("ww"))
                else:
                    for k, v in vals.items():
                        if v is not None:
                            rec[k] = v
                if primary_sid and not rec["dwd_station_id"]:
                    rec["dwd_station_id"] = primary_sid
    finally:
        if own_session:
            session.close()

    return merged, bytes_downloaded


def _normalize_condition(raw_cond: Any, temp_c: float | None, precip_mm: float | None) -> str:
    """Normalize Bright Sky / DWD condition into canonical categories.

    Overrides contradictory 'dry' (or missing/unknown) when measurable precipitation
    occurred (precip_mm > 0), classifying phase from temp_c.
    """
    c = raw_cond.strip().lower() if isinstance(raw_cond, str) else ""
    if c in VALID_CONDITIONS and c != "dry":
        return c
    if precip_mm is not None and precip_mm > 0.0:
        if temp_c is not None and temp_c <= 0.0:
            return "snow"
        if temp_c is not None and temp_c <= 2.0:
            return "sleet"
        return "rain"
    return "dry"


def _compute_snow_proxy(condition: str, temp_c: float, precip_mm: float) -> float:
    """Continuous snow intensity proxy (mm/h equivalent) from condition, temp_c, precip_mm.

    - 'snow': max(precip_mm, 0.1) so trace snowfall events are represented (> 0).
    - 'sleet': 0.5 * max(precip_mm, 0.1) for mixed precipitation.
    - Other conditions with precip_mm > 0 and temp_c <= 2.0: linear ramp from 0 at +2C to 1 at <=0C.
    """
    if condition == "snow":
        return float(max(precip_mm, 0.1))
    if condition == "sleet":
        return float(0.5 * max(precip_mm, 0.1))
    if precip_mm > 0.0 and temp_c <= 2.0:
        weight = max(0.0, min(1.0, (2.0 - temp_c) / 2.0))
        return float(precip_mm * weight)
    return 0.0


def fetch_hub_weather(
    hub: WeatherHub,
    chunks: list[tuple[date, date]],
    start_ts_utc: pd.Timestamp,
    end_ts_utc: pd.Timestamp,
    force_cdc: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch, deduplicate, align to full UTC hourly grid, and compute features for one hub."""
    session = requests.Session()
    session.headers.update({"User-Agent": "resilient-transit-router/1.0 (dwd-weather-fetcher)"})

    raw_rows_by_ts: dict[pd.Timestamp, dict[str, Any]] = {}
    source_types_by_id: dict[int, tuple[str, str]] = {}
    bytes_downloaded = 0
    expected_grid = pd.date_range(start_ts_utc, end_ts_utc, freq="1h", tz="UTC")
    brightsky_failed = force_cdc

    try:
        if not force_cdc:
            try:
                for chunk_start, chunk_end in chunks:
                    payload, nbytes = _request_brightsky_chunk(session, hub, chunk_start, chunk_end)
                    bytes_downloaded += nbytes
                    for src in payload.get("sources", []):
                        sid = src.get("id")
                        if sid is not None:
                            source_types_by_id[int(sid)] = (
                                str(src.get("observation_type") or "unknown"),
                                str(src.get("dwd_station_id") or ""),
                            )
                    for rec in payload.get("weather", []):
                        ts = pd.Timestamp(rec["timestamp"]).tz_convert("UTC")
                        if ts < start_ts_utc or ts > end_ts_utc:
                            continue
                        sid = rec.get("source_id")
                        obs_type, dwd_sid = source_types_by_id.get(
                            int(sid) if sid is not None else -1, ("unknown", "")
                        )
                        existing = raw_rows_by_ts.get(ts)
                        if existing is not None:
                            prio = {"historical": 3, "current": 2, "forecast": 1, "unknown": 0}
                            if prio.get(obs_type, 0) <= prio.get(existing["source_type"], 0):
                                continue
                        raw_rows_by_ts[ts] = {
                            "timestamp_utc": ts,
                            "wind_gust_kmh": rec.get("wind_gust_speed"),
                            "wind_speed_kmh": rec.get("wind_speed"),
                            "temp_c": rec.get("temperature"),
                            "precip_mm": rec.get("precipitation"),
                            "raw_condition": rec.get("condition"),
                            "source_type": obs_type,
                            "dwd_station_id": dwd_sid,
                        }
            except RuntimeError:
                brightsky_failed = True

        # Trigger DWD CDC fallback if Bright Sky failed or left significant gaps
        if brightsky_failed or len(raw_rows_by_ts) < int(0.95 * len(expected_grid)):
            cdc_rows, cdc_bytes = fetch_hub_weather_cdc(hub, start_ts_utc, end_ts_utc, session=session)
            bytes_downloaded += cdc_bytes
            for ts, cdc_rec in cdc_rows.items():
                if ts not in raw_rows_by_ts:
                    raw_rows_by_ts[ts] = cdc_rec
                else:
                    existing = raw_rows_by_ts[ts]
                    for field in ("wind_gust_kmh", "wind_speed_kmh", "temp_c", "precip_mm", "raw_condition"):
                        if existing.get(field) is None and cdc_rec.get(field) is not None:
                            existing[field] = cdc_rec[field]
    finally:
        session.close()

    records = [raw_rows_by_ts.get(ts, {"timestamp_utc": ts}) for ts in expected_grid]
    df = pd.DataFrame(records)
    for col in (
        "wind_gust_kmh",
        "wind_speed_kmh",
        "temp_c",
        "precip_mm",
        "raw_condition",
        "source_type",
        "dwd_station_id",
    ):
        if col not in df.columns:
            df[col] = None

    raw_nulls = {
        col: int(df[col].isna().sum())
        for col in ("wind_gust_kmh", "wind_speed_kmh", "temp_c", "precip_mm", "raw_condition")
    }
    missing_hours = int(sum(1 for ts in expected_grid if ts not in raw_rows_by_ts))

    for col in ("wind_gust_kmh", "wind_speed_kmh", "temp_c", "precip_mm"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill any small telemetry gaps deterministically so zero NaNs remain
    if df["temp_c"].isna().any():
        df["temp_c"] = (
            df["temp_c"].interpolate(method="linear", limit_direction="both").fillna(0.0)
        )
    if df["wind_speed_kmh"].isna().any():
        df["wind_speed_kmh"] = (
            df["wind_speed_kmh"].interpolate(method="linear", limit_direction="both").fillna(0.0)
        )
    if df["wind_gust_kmh"].isna().any():
        interp_gust = df["wind_gust_kmh"].interpolate(method="linear", limit_direction="both")
        df["wind_gust_kmh"] = (
            df["wind_gust_kmh"]
            .fillna(interp_gust)
            .fillna(df["wind_speed_kmh"] * 1.4)
            .fillna(0.0)
        )
    if df["precip_mm"].isna().any():
        df["precip_mm"] = df["precip_mm"].fillna(0.0)

    df["wind_gust_kmh"] = df["wind_gust_kmh"].clip(lower=0.0)
    df["wind_speed_kmh"] = df["wind_speed_kmh"].clip(lower=0.0)
    df["precip_mm"] = df["precip_mm"].clip(lower=0.0)
    # Ensure gust is at least sustained wind speed
    df["wind_gust_kmh"] = df[["wind_gust_kmh", "wind_speed_kmh"]].max(axis=1)

    df["condition"] = [
        _normalize_condition(rc, t, p)
        for rc, t, p in zip(df["raw_condition"], df["temp_c"], df["precip_mm"])
    ]
    df["snow_proxy"] = [
        _compute_snow_proxy(c, float(t), float(p))
        for c, t, p in zip(df["condition"], df["temp_c"], df["precip_mm"])
    ]
    df["is_freezing_precip"] = (
        df["condition"].isin(["snow", "sleet", "hail"])
        | ((df["precip_mm"] > 0.0) & (df["temp_c"] <= 0.5))
    )
    df["is_high_wind"] = (
        (df["wind_gust_kmh"] >= HIGH_WIND_THRESHOLD_KMH)
        | (df["wind_speed_kmh"] >= HIGH_WIND_THRESHOLD_KMH)
    )

    df["source_type"] = df["source_type"].fillna("imputed").astype(str)
    df["dwd_station_id"] = df["dwd_station_id"].fillna("").astype(str)

    ts_berlin = df["timestamp_utc"].dt.tz_convert("Europe/Berlin")
    df["timestamp_berlin"] = ts_berlin
    df["date_berlin"] = ts_berlin.dt.strftime("%Y-%m-%d")
    df["hour_berlin"] = ts_berlin.dt.hour.astype("int8")

    df["node_id"] = hub.node_id
    df["hub_name"] = hub.name
    df["hub_lat"] = float(hub.lat)
    df["hub_lon"] = float(hub.lon)

    cols = [
        "node_id",
        "hub_name",
        "hub_lat",
        "hub_lon",
        "timestamp_utc",
        "timestamp_berlin",
        "date_berlin",
        "hour_berlin",
        "wind_gust_kmh",
        "wind_speed_kmh",
        "temp_c",
        "precip_mm",
        "condition",
        "snow_proxy",
        "is_freezing_precip",
        "is_high_wind",
        "source_type",
        "dwd_station_id",
    ]
    df = df[cols].copy()
    for fcol in ("wind_gust_kmh", "wind_speed_kmh", "temp_c", "precip_mm", "snow_proxy"):
        df[fcol] = df[fcol].astype("float32")
    for bcol in ("is_freezing_precip", "is_high_wind"):
        df[bcol] = df[bcol].astype("bool")

    stats = {
        "node_id": hub.node_id,
        "rows": len(df),
        "missing_hours": missing_hours,
        "raw_nulls": raw_nulls,
        "bytes_downloaded": bytes_downloaded,
    }
    return df, stats


def write_weather_parquet(
    df: pd.DataFrame,
    output_path: Path,
    station_mapping: dict[str, dict[str, Any]],
) -> None:
    """Write dwd_weather.parquet atomically with hub + station-to-node metadata embedded."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)

    hubs_payload = [
        {
            "node_id": h.node_id,
            "name": h.name,
            "lat": h.lat,
            "lon": h.lon,
            "region": h.region,
        }
        for h in WEATHER_HUBS
    ]
    existing_meta = dict(table.schema.metadata or {})
    existing_meta[b"weather_hubs"] = json.dumps(hubs_payload, ensure_ascii=False).encode("utf-8")
    existing_meta[b"station_to_node"] = json.dumps(station_mapping, ensure_ascii=False).encode(
        "utf-8"
    )
    existing_meta[b"generated_utc"] = datetime.now(timezone.utc).isoformat().encode("utf-8")
    table = table.replace_schema_metadata(existing_meta)

    tmp_path = output_path.with_suffix(".parquet.part")
    pq.write_table(table, tmp_path, compression="zstd")
    tmp_path.replace(output_path)


def verify_parquet(parquet_path: Path, start_date_s: str, end_date_s: str) -> dict[str, Any]:
    """Validate schema, exact date coverage, row completeness, zero NaNs/Infs, and severe weather days."""
    pf = pq.ParquetFile(parquet_path)
    schema = pf.schema_arrow
    df = pd.read_parquet(parquet_path)

    start_d = date.fromisoformat(start_date_s)
    end_d = date.fromisoformat(end_date_s)
    expected_start_ts = pd.Timestamp(f"{start_d.isoformat()}T00:00:00Z")
    expected_end_ts = pd.Timestamp(f"{end_d.isoformat()}T23:00:00Z")
    expected_hours = ((end_d - start_d).days + 1) * 24
    expected_rows = len(WEATHER_HUBS) * expected_hours

    null_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    total_nulls = sum(null_counts.values())

    float_cols = ("hub_lat", "hub_lon", "wind_gust_kmh", "wind_speed_kmh", "temp_c", "precip_mm", "snow_proxy")
    non_finite_counts = {col: int((~np.isfinite(df[col])).sum()) for col in float_cols}

    nodes_present = sorted(df["node_id"].unique().tolist())
    expected_nodes = sorted(h.node_id for h in WEATHER_HUBS)

    hours_per_node = df.groupby("node_id")["timestamp_utc"].nunique()
    min_ts = df["timestamp_utc"].min()
    max_ts = df["timestamp_utc"].max()
    dup_count = int(df.duplicated(subset=["node_id", "timestamp_utc"]).sum())

    meta = schema.metadata or {}
    hubs_meta = json.loads(meta[b"weather_hubs"].decode("utf-8")) if b"weather_hubs" in meta else []
    station_map = json.loads(meta[b"station_to_node"].decode("utf-8")) if b"station_to_node" in meta else {}

    assert len(df) == expected_rows, f"Expected {expected_rows} rows, got {len(df)}"
    assert total_nulls == 0, f"Found unexpected nulls: {null_counts}"
    assert sum(non_finite_counts.values()) == 0, f"Found non-finite floats: {non_finite_counts}"
    assert nodes_present == expected_nodes, "Node set mismatch"
    assert min_ts == expected_start_ts, f"Expected min timestamp {expected_start_ts}, got {min_ts}"
    assert max_ts == expected_end_ts, f"Expected max timestamp {expected_end_ts}, got {max_ts}"
    assert int(hours_per_node.min()) == expected_hours and int(hours_per_node.max()) == expected_hours, (
        "Incomplete hours for a hub"
    )
    assert dup_count == 0, f"Found {dup_count} duplicate (node_id, timestamp_utc) rows"
    assert set(df["condition"].unique()).issubset(VALID_CONDITIONS), (
        f"Invalid conditions: {set(df['condition'].unique()) - VALID_CONDITIONS}"
    )
    assert int(((df["condition"] == "dry") & (df["precip_mm"] > 0.0)).sum()) == 0, (
        "Found contradictory condition=='dry' with precip_mm > 0"
    )
    assert bool((df["wind_gust_kmh"] >= df["wind_speed_kmh"]).all()), "wind_gust_kmh < wind_speed_kmh"
    assert bool((df["wind_speed_kmh"] >= 0.0).all()), "Negative wind_speed_kmh"
    assert bool((df["precip_mm"] >= 0.0).all()), "Negative precip_mm"
    assert bool((df["snow_proxy"] >= 0.0).all()), "Negative snow_proxy"
    expected_high_wind = (df["wind_gust_kmh"] >= HIGH_WIND_THRESHOLD_KMH) | (
        df["wind_speed_kmh"] >= HIGH_WIND_THRESHOLD_KMH
    )
    assert bool((df["is_high_wind"] == expected_high_wind).all()), "is_high_wind mismatch"
    assert len(hubs_meta) == len(WEATHER_HUBS), f"Expected {len(WEATHER_HUBS)} hubs in metadata"
    assert len(station_map) > 0, "Empty station_to_node metadata"
    bad_station_nodes = {v.get("node_id") for v in station_map.values()} - set(HUB_BY_ID)
    assert not bad_station_nodes, f"Unknown node_ids in station_to_node: {bad_station_nodes}"

    # Severe weather diagnostics for Nov/Dec 2026 (using Berlin dates bounded to end_date_s)
    nov_dec = df[(df["date_berlin"] >= "2026-11-01") & (df["date_berlin"] <= end_date_s)].copy()
    daily_sev = (
        nov_dec.groupby("date_berlin")
        .agg(
            max_gust_kmh=("wind_gust_kmh", "max"),
            high_wind_hub_hours=("is_high_wind", "sum"),
            high_wind_hubs=("node_id", lambda s: len(set(s[nov_dec.loc[s.index, "is_high_wind"]]))),
            min_temp_c=("temp_c", "min"),
            freezing_precip_hours=("is_freezing_precip", "sum"),
            max_snow_proxy=("snow_proxy", "max"),
            max_precip_mm=("precip_mm", "max"),
            snow_sleet_hours=(
                "condition",
                lambda s: int(s.isin(["snow", "sleet", "hail", "thunderstorm"]).sum()),
            ),
        )
        .reset_index()
    )
    daily_sev["severity_score"] = (
        daily_sev["high_wind_hub_hours"] * 2.0
        + daily_sev["freezing_precip_hours"] * 1.5
        + (daily_sev["max_gust_kmh"] >= 70.0).astype(int) * 10.0
        + (daily_sev["max_precip_mm"] >= 10.0).astype(int) * 5.0
    )
    top_severe_days = (
        daily_sev[
            (daily_sev["high_wind_hub_hours"] > 0)
            | (daily_sev["freezing_precip_hours"] > 0)
            | (daily_sev["max_precip_mm"] >= 8.0)
        ]
        .sort_values(["severity_score", "max_gust_kmh", "freezing_precip_hours"], ascending=False)
        .head(12)
    )

    return {
        "file_size_bytes": parquet_path.stat().st_size,
        "row_count": len(df),
        "expected_rows": expected_rows,
        "hub_count": len(nodes_present),
        "expected_hours_per_hub": expected_hours,
        "min_timestamp_utc": str(min_ts),
        "max_timestamp_utc": str(max_ts),
        "min_timestamp_berlin": str(df["timestamp_berlin"].min()),
        "max_timestamp_berlin": str(df["timestamp_berlin"].max()),
        "null_counts": null_counts,
        "duplicate_rows": dup_count,
        "condition_counts": {str(k): int(v) for k, v in df["condition"].value_counts().items()},
        "source_type_counts": {str(k): int(v) for k, v in df["source_type"].value_counts().items()},
        "schema_fields": [(field.name, str(field.type)) for field in schema],
        "station_mapping_count": len(station_map),
        "top_severe_days_nov_dec": top_severe_days.to_dict(orient="records"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", default=DEFAULT_START_DATE, help="Start date (YYYY-MM-DD, UTC)")
    parser.add_argument("--end-date", default=DEFAULT_END_DATE, help="End date (YYYY-MM-DD, UTC)")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent hub fetch workers")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output parquet path")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing parquet")
    args = parser.parse_args()

    t0 = time.time()
    if not args.verify_only:
        start_d = date.fromisoformat(args.start_date)
        end_d = date.fromisoformat(args.end_date)
        start_ts_utc = pd.Timestamp(f"{start_d.isoformat()}T00:00:00Z")
        end_ts_utc = pd.Timestamp(f"{end_d.isoformat()}T23:00:00Z")
        chunks = iter_date_chunks(start_d, end_d, CHUNK_DAYS)

        print(
            f"Fetching DWD weather via Bright Sky for {len(WEATHER_HUBS)} hubs "
            f"({start_d}..{end_d}, {len(chunks)} chunks/hub, workers={args.workers})..."
        )
        hub_dfs: list[pd.DataFrame] = []
        total_bytes = 0
        total_missing_hours = 0
        agg_raw_nulls: dict[str, int] = {}

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(fetch_hub_weather, hub, chunks, start_ts_utc, end_ts_utc): hub
                for hub in WEATHER_HUBS
            }
            for fut in as_completed(futures):
                hub = futures[fut]
                df_hub, stats = fut.result()
                hub_dfs.append(df_hub)
                total_bytes += stats["bytes_downloaded"]
                total_missing_hours += stats["missing_hours"]
                for k, v in stats["raw_nulls"].items():
                    agg_raw_nulls[k] = agg_raw_nulls.get(k, 0) + v
                print(
                    f"  [ok] {hub.node_id:13s} rows={stats['rows']} "
                    f"missing={stats['missing_hours']} raw_nulls={stats['raw_nulls']}"
                )

        df_all = pd.concat(hub_dfs, ignore_index=True)
        df_all = df_all.sort_values(["node_id", "timestamp_utc"]).reset_index(drop=True)

        station_mapping = build_station_node_mapping()
        write_weather_parquet(df_all, args.output, station_mapping)
        dl_mb = total_bytes / (1024 * 1024)
        print(
            f"\nFetched {len(df_all):,} rows in {time.time() - t0:.2f}s "
            f"(downloaded {dl_mb:.2f} MiB, missing_hours={total_missing_hours}, raw_nulls={agg_raw_nulls})"
        )
        print(f"Mapped {len(station_mapping):,} stations -> {len(WEATHER_HUBS)} weather nodes")

    report = verify_parquet(args.output, args.start_date, args.end_date)
    print("\n=== Verification Summary ===")
    print(f"Output: {args.output} ({report['file_size_bytes'] / (1024 * 1024):.2f} MiB)")
    print(
        f"Rows: {report['row_count']:,} (expected {report['expected_rows']:,}), "
        f"Hubs: {report['hub_count']}, Hours/hub: {report['expected_hours_per_hub']}"
    )
    print(f"UTC range:    {report['min_timestamp_utc']} .. {report['max_timestamp_utc']}")
    print(f"Berlin range: {report['min_timestamp_berlin']} .. {report['max_timestamp_berlin']}")
    print(f"Duplicate rows: {report['duplicate_rows']}, Nulls: {report['null_counts']}")
    print(f"Conditions: {report['condition_counts']}")
    print(f"Sources:    {report['source_type_counts']}")
    print(f"Station-to-node mappings embedded: {report['station_mapping_count']:,}")
    print("\nSchema:")
    for name, dtype in report["schema_fields"]:
        print(f"  - {name}: {dtype}")
    print("\nTop Severe-Weather Days (Nov/Dec 2026, Europe/Berlin date):")
    for row in report["top_severe_days_nov_dec"]:
        print(
            f"  {row['date_berlin']}: max_gust={row['max_gust_kmh']:.1f} km/h, "
            f"high_wind_hubs={row['high_wind_hubs']} ({row['high_wind_hub_hours']} hub-hrs), "
            f"min_temp={row['min_temp_c']:.1f} C, freezing_precip_hrs={row['freezing_precip_hours']}, "
            f"max_snow_proxy={row['max_snow_proxy']:.2f}, max_precip={row['max_precip_mm']:.1f} mm"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
