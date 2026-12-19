"""Fetch and prepare multi-month German rail training & test data from Hugging Face.

Downloads monthly processed, change, and plan Parquet files from
`piebro/deutsche-bahn-data`, and streams/extracts November 2026 raw XML/JSON
snapshots (`timetables/v1/fchg` IRIS cause codes, `station-data/v2/stations`,
and `fasta/v2/facilities` summary) while deleting each raw day Parquet
immediately after extraction to stay well within disk budget.
"""

from __future__ import annotations

import argparse
import calendar
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
HF_RAW_DIR = RAW_DIR / "hf"
PROC_DIR = ROOT / "data" / "processed"

HF_DATASET = "piebro/deutsche-bahn-data"
HF_RESOLVE_BASE = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main"
HF_TREE_API_BASE = f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/main"

MIN_FREE_BYTES = 15 * 1024**3  # Keep >= 15 GiB free on /

MONTHLY_FILES: tuple[str, ...] = (
    "monthly_processed_data/data-2026-07.parquet",
    "monthly_processed_data/data-2026-08.parquet",
    "monthly_processed_data/data-2026-09.parquet",
    "monthly_processed_data/data-2026-10.parquet",
    "monthly_processed_data_change/data-2026-07.parquet",
    "monthly_processed_data_change/data-2026-08.parquet",
    "monthly_processed_data_change/data-2026-09.parquet",
    "monthly_processed_data_change/data-2026-10.parquet",
    "monthly_processed_data_change/data-2026-11.parquet",
    "monthly_processed_data_plan/data-2026-07.parquet",
    "monthly_processed_data_plan/data-2026-08.parquet",
    "monthly_processed_data_plan/data-2026-09.parquet",
    "monthly_processed_data_plan/data-2026-10.parquet",
    "monthly_processed_data_plan/data-2026-11.parquet",
)

IRIS_OUT = PROC_DIR / "iris_causes_2026_11.parquet"
STATIONS_OUT = PROC_DIR / "db_stations_2026_11.parquet"
FASTA_OUT = PROC_DIR / "fasta_summary_2026_11.parquet"

KEEP_M_TYPES = frozenset({"d", "q", "h"})

IRIS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("eva", pa.string()),
        pa.field("snapshot_ts", pa.timestamp("us")),
        pa.field("m_id", pa.string()),
        pa.field("m_t", pa.string()),
        pa.field("m_c", pa.string()),
        pa.field("m_cat", pa.string()),
        pa.field("m_ts", pa.string()),
    ]
)


STATIONS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("snapshot_ts", pa.timestamp("us")),
        pa.field("station_number", pa.int64()),
        pa.field("name", pa.string()),
        pa.field("ifopt", pa.string()),
        pa.field("eva", pa.string()),
        pa.field("all_evas", pa.string()),
        pa.field("lat", pa.float64()),
        pa.field("lon", pa.float64()),
        pa.field("ril100", pa.string()),
        pa.field("category", pa.int64()),
        pa.field("price_category", pa.int64()),
        pa.field("federal_state", pa.string()),
        pa.field("federal_state_code", pa.string()),
        pa.field("country_code", pa.string()),
        pa.field("municipality_code", pa.string()),
        pa.field("city", pa.string()),
        pa.field("zipcode", pa.string()),
        pa.field("street", pa.string()),
        pa.field("regionalbereich", pa.string()),
        pa.field("aufgabentraeger", pa.string()),
        pa.field("has_stepless_access", pa.string()),
        pa.field("has_wifi", pa.bool_()),
        pa.field("has_db_lounge", pa.bool_()),
        pa.field("has_local_public_transport", pa.bool_()),
        pa.field("has_parking", pa.bool_()),
        pa.field("has_bicycle_parking", pa.bool_()),
        pa.field("has_taxi_rank", pa.bool_()),
    ]
)

FASTA_ARROW_SCHEMA = pa.schema(
    [
        pa.field("snapshot_ts", pa.timestamp("us")),
        pa.field("station_number", pa.int64()),
        pa.field("total_facilities", pa.int64()),
        pa.field("elevator_total", pa.int64()),
        pa.field("elevator_active", pa.int64()),
        pa.field("elevator_inactive", pa.int64()),
        pa.field("elevator_unknown", pa.int64()),
        pa.field("escalator_total", pa.int64()),
        pa.field("escalator_active", pa.int64()),
        pa.field("escalator_inactive", pa.int64()),
        pa.field("escalator_unknown", pa.int64()),
    ]
)


@dataclass(frozen=True)
class RemoteFile:
    rel_path: str
    size: int | None


def check_disk_budget(
    min_free_bytes: int = MIN_FREE_BYTES, additional_bytes: int = 0
) -> int:
    free = shutil.disk_usage("/").free
    projected_free = free - max(0, additional_bytes)
    if projected_free < min_free_bytes:
        raise RuntimeError(
            f"Disk free space ({free / (1024**3):.2f} GiB, projected after download "
            f"{projected_free / (1024**3):.2f} GiB) is below required minimum "
            f"({min_free_bytes / (1024**3):.2f} GiB). Aborting."
        )
    return free


def make_session() -> requests.Session:
    sess = requests.Session()
    sess.headers.update({"User-Agent": "resilient-transit-router/fetch_hf_data"})
    return sess


def fetch_hf_tree(
    sess: requests.Session, subpath: str, recursive: bool = False, max_retries: int = 5
) -> list[RemoteFile]:
    url = f"{HF_TREE_API_BASE}/{subpath}"
    if recursive:
        url += "?recursive=true"
    for attempt in range(1, max_retries + 1):
        try:
            resp = sess.get(url, timeout=60)
            resp.raise_for_status()
            items = resp.json()
            return [
                RemoteFile(rel_path=item["path"], size=item.get("size"))
                for item in items
                if item.get("type") == "file"
            ]
        except Exception as exc:
            if attempt == max_retries:
                raise
            wait = min(30.0, 2.0**attempt + random.uniform(0, 1))
            print(
                f"[retry] tree {subpath} attempt {attempt}/{max_retries} failed ({exc}); "
                f"sleeping {wait:.1f}s",
                flush=True,
            )
            time.sleep(wait)
    return []


def download_file_with_resume(
    sess: requests.Session,
    rel_path: str,
    dest: Path,
    expected_size: int | None = None,
    force: bool = False,
    max_retries: int = 6,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        actual = dest.stat().st_size
        if expected_size is not None and actual == expected_size:
            print(
                f"[skip] {rel_path} ({actual / (1024 * 1024):.2f} MiB, size verified)",
                flush=True,
            )
            return dest
        if expected_size is None and actual > 0:
            print(
                f"[skip] {rel_path} ({actual / (1024 * 1024):.2f} MiB, exists)",
                flush=True,
            )
            return dest
        print(
            f"[redownload] {rel_path} size mismatch (local={actual}, expected={expected_size})",
            flush=True,
        )

    part = dest.with_suffix(dest.suffix + ".part")
    if force and part.exists():
        part.unlink()

    existing_init = part.stat().st_size if part.exists() else 0
    needed = max(0, (expected_size or 0) - existing_init)
    check_disk_budget(additional_bytes=needed)
    url = f"{HF_RESOLVE_BASE}/{rel_path}"

    t0 = time.time()
    for attempt in range(1, max_retries + 1):
        existing = part.stat().st_size if part.exists() else 0
        if expected_size is not None and existing == expected_size:
            part.replace(dest)
            return dest
        if expected_size is not None and existing > expected_size:
            part.unlink()
            existing = 0

        headers: dict[str, str] = {}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        try:
            with sess.get(url, headers=headers, stream=True, timeout=(20, 120)) as resp:
                if resp.status_code == 416:
                    if expected_size is not None and existing == expected_size:
                        part.replace(dest)
                        return dest
                    # Range unsatisfiable (e.g. remote file changed or part oversized): reset part & retry
                    if part.exists():
                        part.unlink()
                    raise IOError(f"HTTP 416 Range Not Satisfiable for {rel_path} at offset {existing}; reset .part")
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
                resp.raise_for_status()

                is_resume = resp.status_code == 206 and existing > 0
                if is_resume:
                    cr = resp.headers.get("Content-Range", "")
                    if cr.startswith("bytes "):
                        range_spec = cr[6:].split("/", 1)[0]
                        if "-" in range_spec:
                            start_str = range_spec.split("-", 1)[0].strip()
                            if start_str.isdigit() and int(start_str) != existing:
                                part.unlink()
                                raise IOError(
                                    f"Content-Range start {start_str} != local offset {existing} for {rel_path}"
                                )
                mode = "ab" if is_resume else "wb"
                downloaded = existing if is_resume else 0
                content_len = int(resp.headers.get("Content-Length", "0") or 0)
                total = (
                    expected_size
                    if expected_size is not None
                    else (downloaded + content_len if is_resume else content_len)
                )

                if attempt == 1 or not is_resume:
                    size_label = (
                        f"{total / (1024 * 1024):.1f} MiB" if total else "unknown size"
                    )
                    prefix = "resume" if is_resume else "fetch"
                    print(
                        f"[{prefix}] {rel_path} ({size_label}, from {downloaded / (1024 * 1024):.1f} MiB)",
                        flush=True,
                    )

                report_step = 50 * 1024 * 1024
                next_report = ((downloaded // report_step) + 1) * report_step

                with part.open(mode) as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        downloaded += len(chunk)
                        if total and downloaded >= next_report:
                            pct = 100.0 * downloaded / total
                            print(
                                f"  ... {rel_path}: {downloaded / (1024 * 1024):.1f} / "
                                f"{total / (1024 * 1024):.1f} MiB ({pct:.0f}%)",
                                flush=True,
                            )
                            next_report += report_step

            final_size = part.stat().st_size
            if expected_size is not None and final_size != expected_size:
                raise IOError(
                    f"Truncated download for {rel_path}: got {final_size}, expected {expected_size}"
                )
            if final_size == 0:
                raise IOError(f"Empty download for {rel_path}")

            part.replace(dest)
            dt = max(0.01, time.time() - t0)
            mb = final_size / (1024 * 1024)
            print(f"[ok]    {rel_path} ({mb:.2f} MiB in {dt:.1f}s, {mb / dt:.1f} MiB/s)", flush=True)
            return dest

        except Exception as exc:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Failed to download {rel_path} after {max_retries} attempts: {exc}"
                ) from exc
            wait = min(45.0, 2.0**attempt + random.uniform(0, 1.5))
            print(
                f"[retry] {rel_path} attempt {attempt}/{max_retries} failed ({exc}); "
                f"retrying in {wait:.1f}s",
                flush=True,
            )
            time.sleep(wait)

    return dest


def _parse_fchg_chunk(
    records: list[tuple[Any, str, str]],
) -> tuple[dict[str, list[Any]], int]:
    """Parse a batch of (snapshot_ts, url, xml_str) tuples in a worker process."""
    col_id: list[str | None] = []
    col_eva: list[str] = []
    col_ts: list[Any] = []
    col_m_id: list[str | None] = []
    col_m_t: list[str] = []
    col_m_c: list[str | None] = []
    col_m_cat: list[str | None] = []
    col_m_ts: list[str | None] = []
    parse_errors = 0

    for ts, url, xml_str in records:
        if "<m" not in xml_str:
            continue
        try:
            root = ET.fromstring(xml_str)
        except ET.ParseError:
            parse_errors += 1
            continue

        eva_raw = root.attrib.get("eva")
        if not eva_raw:
            eva_raw = url.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]
        eva = eva_raw.strip().zfill(8)

        for s_elem in root.findall("s"):
            sid = s_elem.attrib.get("id")
            if not sid:
                continue
            # Deduplicate identical <m> tuples across <ar> and <dp> within the same <s> snapshot.
            seen_in_stop: set[tuple[str | None, str, str | None, str | None, str | None]] = set()

            for child in s_elem:
                tag = child.tag
                if tag == "m":
                    mt = child.attrib.get("t")
                    if mt not in KEEP_M_TYPES:
                        continue
                    key = (
                        child.attrib.get("id"),
                        mt,
                        child.attrib.get("c"),
                        child.attrib.get("cat"),
                        child.attrib.get("ts"),
                    )
                    if key not in seen_in_stop:
                        seen_in_stop.add(key)
                        col_id.append(sid)
                        col_eva.append(eva)
                        col_ts.append(ts)
                        col_m_id.append(key[0])
                        col_m_t.append(key[1])
                        col_m_c.append(key[2])
                        col_m_cat.append(key[3])
                        col_m_ts.append(key[4])
                elif tag in ("ar", "dp"):
                    for m_elem in child:
                        if m_elem.tag != "m":
                            continue
                        mt = m_elem.attrib.get("t")
                        if mt not in KEEP_M_TYPES:
                            continue
                        key = (
                            m_elem.attrib.get("id"),
                            mt,
                            m_elem.attrib.get("c"),
                            m_elem.attrib.get("cat"),
                            m_elem.attrib.get("ts"),
                        )
                        if key not in seen_in_stop:
                            seen_in_stop.add(key)
                            col_id.append(sid)
                            col_eva.append(eva)
                            col_ts.append(ts)
                            col_m_id.append(key[0])
                            col_m_t.append(key[1])
                            col_m_c.append(key[2])
                            col_m_cat.append(key[3])
                            col_m_ts.append(key[4])

    return (
        {
            "id": col_id,
            "eva": col_eva,
            "snapshot_ts": col_ts,
            "m_id": col_m_id,
            "m_t": col_m_t,
            "m_c": col_m_c,
            "m_cat": col_m_cat,
            "m_ts": col_m_ts,
        },
        parse_errors,
    )


def _extract_stations_from_df(df_stations: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ts, resp_str in zip(df_stations["timestamp"], df_stations["response_data"]):
        if not resp_str:
            continue
        try:
            payload = json.loads(resp_str)
        except json.JSONDecodeError:
            continue
        for st in payload.get("result") or []:
            num = st.get("number")
            if num is None:
                continue
            evas = st.get("evaNumbers") or []
            main_eva_obj = next((e for e in evas if e.get("isMain")), evas[0] if evas else None)
            main_eva = (
                str(main_eva_obj["number"]).zfill(8)
                if main_eva_obj and main_eva_obj.get("number") is not None
                else None
            )
            all_evas = ",".join(
                sorted(
                    {
                        str(e["number"]).zfill(8)
                        for e in evas
                        if e.get("number") is not None
                    }
                )
            )
            coords = (
                (main_eva_obj.get("geographicCoordinates") or {}).get("coordinates")
                if main_eva_obj
                else None
            )
            lon = float(coords[0]) if coords and len(coords) >= 2 else None
            lat = float(coords[1]) if coords and len(coords) >= 2 else None

            rils = st.get("ril100Identifiers") or []
            main_ril = next((r for r in rils if r.get("isMain")), rils[0] if rils else None)
            ril100 = main_ril.get("rilIdentifier") if main_ril else None

            addr = st.get("mailingAddress") or {}
            rb = st.get("regionalbereich") or {}
            at = st.get("aufgabentraeger") or {}

            rows.append(
                {
                    "snapshot_ts": ts,
                    "station_number": int(num),
                    "name": st.get("name"),
                    "ifopt": st.get("ifopt"),
                    "eva": main_eva,
                    "all_evas": all_evas or None,
                    "lat": lat,
                    "lon": lon,
                    "ril100": ril100,
                    "category": st.get("category"),
                    "price_category": st.get("priceCategory"),
                    "federal_state": st.get("federalState"),
                    "federal_state_code": st.get("federalStateCode"),
                    "country_code": st.get("countryCode"),
                    "municipality_code": st.get("municipalityCode"),
                    "city": addr.get("city"),
                    "zipcode": addr.get("zipcode"),
                    "street": addr.get("street"),
                    "regionalbereich": rb.get("shortName") or rb.get("name"),
                    "aufgabentraeger": at.get("shortName") or at.get("name"),
                    "has_stepless_access": (
                        str(st.get("hasSteplessAccess"))
                        if st.get("hasSteplessAccess") is not None
                        else None
                    ),
                    "has_wifi": st.get("hasWiFi"),
                    "has_db_lounge": st.get("hasDBLounge"),
                    "has_local_public_transport": st.get("hasLocalPublicTransport"),
                    "has_parking": st.get("hasParking"),
                    "has_bicycle_parking": st.get("hasBicycleParking"),
                    "has_taxi_rank": st.get("hasTaxiRank"),
                }
            )
    return rows


def _extract_fasta_from_df(df_fasta: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ts, xml_str in zip(df_fasta["timestamp"], df_fasta["response_data"]):
        if not xml_str or "<item>" not in xml_str:
            continue
        try:
            root = ET.fromstring(xml_str)
        except ET.ParseError:
            continue

        # Aggregate counts per stationnumber at this snapshot timestamp.
        counts: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0, 0])
        for item in root.findall("item"):
            sn_text = item.findtext("stationnumber")
            if not sn_text:
                continue
            try:
                sn = int(sn_text)
            except ValueError:
                continue
            ftype = (item.findtext("type") or "").upper()
            state = (item.findtext("state") or "UNKNOWN").upper()
            c = counts[sn]
            if ftype == "ELEVATOR":
                c[0] += 1
                if state == "ACTIVE":
                    c[1] += 1
                elif state == "INACTIVE":
                    c[2] += 1
                else:
                    c[3] += 1
            elif ftype == "ESCALATOR":
                c[4] += 1
                if state == "ACTIVE":
                    c[5] += 1
                elif state == "INACTIVE":
                    c[6] += 1
                else:
                    c[7] += 1

        for sn, c in counts.items():
            rows.append(
                {
                    "snapshot_ts": ts,
                    "station_number": sn,
                    "total_facilities": c[0] + c[4],
                    "elevator_total": c[0],
                    "elevator_active": c[1],
                    "elevator_inactive": c[2],
                    "elevator_unknown": c[3],
                    "escalator_total": c[4],
                    "escalator_active": c[5],
                    "escalator_inactive": c[6],
                    "escalator_unknown": c[7],
                }
            )
    return rows


def _normalize_timestamp_series(ts_series: pd.Series) -> pd.Series:
    if ts_series.dt.tz is not None:
        return ts_series.dt.tz_convert("UTC").dt.tz_localize(None)
    return ts_series


def extract_single_raw_parquet(
    parquet_path: Path,
    pool: ProcessPoolExecutor | None,
    workers: int,
    extract_stations_fasta: bool = True,
) -> tuple[pa.Table, list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    df = pd.read_parquet(
        parquet_path,
        columns=["timestamp", "url", "api_name", "response_data"],
    )
    if len(df) > 0:
        df["timestamp"] = _normalize_timestamp_series(df["timestamp"])
    stats = {
        "total_rows": len(df),
        "fchg_rows": 0,
        "parse_errors": 0,
        "iris_rows": 0,
        "station_rows": 0,
        "fasta_rows": 0,
    }

    # 1. timetables/v1/fchg
    fchg_mask = (df["api_name"] == "timetables/v1/fchg") & df["response_data"].notna()
    fchg_df = df.loc[fchg_mask, ["timestamp", "url", "response_data"]]
    stats["fchg_rows"] = len(fchg_df)

    # Pre-filter quickly in vectorized pandas before shipping strings to workers
    has_m = fchg_df["response_data"].str.contains("<m", regex=False, na=False)
    fchg_m = fchg_df.loc[has_m]

    merged_cols: dict[str, list[Any]] = {name: [] for name in IRIS_ARROW_SCHEMA.names}
    if len(fchg_m) > 0:
        records = list(
            zip(
                fchg_m["timestamp"].dt.to_pydatetime().tolist(),
                fchg_m["url"].astype(str).tolist(),
                fchg_m["response_data"].tolist(),
            )
        )
        if pool is not None and len(records) >= 500 and workers > 1:
            n_chunks = min(workers * 2, max(1, len(records) // 250))
            chunk_size = (len(records) + n_chunks - 1) // n_chunks
            chunks = [
                records[i : i + chunk_size] for i in range(0, len(records), chunk_size)
            ]
            for part_cols, errs in pool.map(_parse_fchg_chunk, chunks):
                stats["parse_errors"] += errs
                for k in merged_cols:
                    merged_cols[k].extend(part_cols[k])
        else:
            part_cols, errs = _parse_fchg_chunk(records)
            stats["parse_errors"] += errs
            merged_cols = part_cols

    iris_table = pa.table(merged_cols, schema=IRIS_ARROW_SCHEMA)
    stats["iris_rows"] = iris_table.num_rows

    # 2. station-data/v2/stations
    if extract_stations_fasta:
        st_mask = (df["api_name"] == "station-data/v2/stations") & df["response_data"].notna()
        station_rows = _extract_stations_from_df(df.loc[st_mask, ["timestamp", "response_data"]])
        stats["station_rows"] = len(station_rows)

        # 3. fasta/v2/facilities
        fa_mask = (df["api_name"] == "fasta/v2/facilities") & df["response_data"].notna()
        fasta_rows = _extract_fasta_from_df(df.loc[fa_mask, ["timestamp", "response_data"]])
        stats["fasta_rows"] = len(fasta_rows)
    else:
        station_rows = []
        fasta_rows = []

    return iris_table, station_rows, fasta_rows, stats


def process_raw_month(
    sess: requests.Session,
    year: int = 2026,
    month: int = 11,
    days: list[int] | None = None,
    workers: int = 4,
    keep_tmp: bool = False,
    force_extract: bool = False,
    iris_only: bool = False,
) -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    max_day = calendar.monthrange(year, month)[1]
    if days is None:
        days = list(range(1, max_day + 1))

    tmp_raw_dir = HF_RAW_DIR / f"_tmp_raw_{year}_{month:02d}"
    tmp_day_dir = HF_RAW_DIR / f"_tmp_days_{year}_{month:02d}"
    tmp_raw_dir.mkdir(parents=True, exist_ok=True)
    tmp_day_dir.mkdir(parents=True, exist_ok=True)

    remote_prefix = f"raw_data/year={year}/month={month:02d}"
    print(f"[tree] Querying HF {remote_prefix} file listing...", flush=True)
    all_remote = fetch_hf_tree(sess, remote_prefix, recursive=True)
    by_day: dict[int, list[RemoteFile]] = defaultdict(list)
    for rf in all_remote:
        if not rf.rel_path.endswith(".parquet"):
            continue
        for seg in rf.rel_path.split("/"):
            if seg.startswith("day="):
                d = int(seg.split("=", 1)[1])
                by_day[d].append(rf)
                break

    for d in by_day:
        by_day[d].sort(key=lambda r: r.rel_path)

    total_files = sum(len(by_day[d]) for d in days)
    total_bytes = sum(r.size or 0 for d in days for r in by_day[d])
    print(
        f"[plan] Processing {year}-{month:02d} {len(days)} day(s) ({total_files} parquet files, "
        f"{total_bytes / (1024**3):.2f} GiB raw XML) with {workers} worker processes "
        f"(iris_only={iris_only})",
        flush=True,
    )

    t_start = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for d in days:
            day_files = by_day.get(d, [])
            if not day_files:
                print(f"[warn] No files found for day={d}", flush=True)
                continue

            day_iris_path = tmp_day_dir / f"iris_day_{d:02d}.parquet"
            day_stations_path = tmp_day_dir / f"stations_day_{d:02d}.parquet"
            day_fasta_path = tmp_day_dir / f"fasta_day_{d:02d}.parquet"
            day_done_marker = tmp_day_dir / f"day_{d:02d}.done"

            if day_done_marker.exists() and day_iris_path.exists() and not force_extract:
                print(
                    f"[skip-day] day={d:02d} already extracted "
                    f"({day_iris_path.stat().st_size / (1024 * 1024):.2f} MiB)",
                    flush=True,
                )
                continue

            day_t0 = time.time()
            day_iris_tables: list[pa.Table] = []
            day_stations: list[dict[str, Any]] = []
            day_fasta: list[dict[str, Any]] = []
            day_fchg = 0
            day_errs = 0

            for rf in day_files:
                local_raw = tmp_raw_dir / Path(rf.rel_path).name
                download_file_with_resume(
                    sess, rf.rel_path, local_raw, expected_size=rf.size
                )
                t_ex = time.time()
                iris_tbl, st_rows, fa_rows, st = extract_single_raw_parquet(
                    local_raw,
                    pool=pool,
                    workers=workers,
                    extract_stations_fasta=not iris_only,
                )
                ex_dt = time.time() - t_ex
                day_fchg += st["fchg_rows"]
                day_errs += st["parse_errors"]
                if iris_tbl.num_rows > 0:
                    day_iris_tables.append(iris_tbl)
                if st_rows:
                    day_stations.extend(st_rows)
                if fa_rows:
                    day_fasta.extend(fa_rows)

                print(
                    f"  [extract] day={d:02d} {local_raw.name}: "
                    f"fchg={st['fchg_rows']:,} -> iris={st['iris_rows']:,}, "
                    f"stations={st['station_rows']:,}, fasta={st['fasta_rows']:,}, "
                    f"errs={st['parse_errors']} ({ex_dt:.1f}s)",
                    flush=True,
                )
                if not keep_tmp and local_raw.exists():
                    local_raw.unlink()

            # Write compact per-day parquets sorted by (eva, id, snapshot_ts) for strong compression
            if day_iris_tables:
                combined_day = pa.concat_tables(day_iris_tables)
                combined_day = combined_day.sort_by(
                    [("eva", "ascending"), ("id", "ascending"), ("snapshot_ts", "ascending")]
                )
            else:
                combined_day = pa.table(
                    {k: [] for k in IRIS_ARROW_SCHEMA.names}, schema=IRIS_ARROW_SCHEMA
                )

            pq.write_table(
                combined_day,
                day_iris_path,
                compression="zstd",
                compression_level=6,
                use_dictionary=["eva", "m_t", "m_c", "m_cat"],
            )

            if not iris_only:
                if day_stations:
                    st_df = pd.DataFrame(day_stations)
                    st_table = pa.Table.from_pandas(
                        st_df, schema=STATIONS_ARROW_SCHEMA, preserve_index=False
                    )
                    pq.write_table(st_table, day_stations_path, compression="zstd")
                elif day_stations_path.exists():
                    day_stations_path.unlink()

                if day_fasta:
                    fa_df = pd.DataFrame(day_fasta)
                    fa_table = pa.Table.from_pandas(
                        fa_df, schema=FASTA_ARROW_SCHEMA, preserve_index=False
                    )
                    pq.write_table(fa_table, day_fasta_path, compression="zstd")
                elif day_fasta_path.exists():
                    day_fasta_path.unlink()

            day_done_marker.write_text("ok\n", encoding="utf-8")
            day_dt = time.time() - day_t0
            free_gb = shutil.disk_usage("/").free / (1024**3)
            print(
                f"[day-ok] day={d:02d} fchg={day_fchg:,} -> iris_rows={combined_day.num_rows:,} "
                f"({day_iris_path.stat().st_size / (1024 * 1024):.2f} MiB) "
                f"errs={day_errs} in {day_dt:.1f}s | free={free_gb:.1f} GiB",
                flush=True,
            )

    # Merge all extracted days into final processed parquets using DuckDB / PyArrow
    is_full_month = days == list(range(1, max_day + 1))
    ym_tag = f"{year}_{month:02d}"
    days_tag = "_".join(map(str, days))
    iris_dest = (
        PROC_DIR / f"iris_causes_{ym_tag}.parquet"
        if is_full_month
        else PROC_DIR / f"iris_causes_{ym_tag}_test_days_{days_tag}.parquet"
    )
    stations_dest = (
        PROC_DIR / f"db_stations_{ym_tag}.parquet"
        if is_full_month
        else PROC_DIR / f"db_stations_{ym_tag}_test_days_{days_tag}.parquet"
    )
    fasta_dest = (
        PROC_DIR / f"fasta_summary_{ym_tag}.parquet"
        if is_full_month
        else PROC_DIR / f"fasta_summary_{ym_tag}_test_days_{days_tag}.parquet"
    )

    day_iris_files = sorted(
        tmp_day_dir / f"iris_day_{d:02d}.parquet"
        for d in days
        if (tmp_day_dir / f"iris_day_{d:02d}.parquet").exists()
    )
    if day_iris_files:
        print(f"[merge] Merging {len(day_iris_files)} day IRIS files -> {iris_dest}", flush=True)
        tmp_iris_out = iris_dest.with_suffix(".parquet.tmp")
        # DuckDB out-of-core deduplication + sort + zstd write keeps peak memory low
        file_list_sql = ", ".join(f"'{p.as_posix()}'" for p in day_iris_files)
        con = duckdb.connect()
        try:
            con.execute("PRAGMA threads=4;")
            con.execute(
                f"""
                COPY (
                    SELECT DISTINCT id, eva, snapshot_ts, m_id, m_t, m_c, m_cat, m_ts
                    FROM read_parquet([{file_list_sql}])
                    ORDER BY eva, id, snapshot_ts, m_t, m_c
                ) TO '{tmp_iris_out.as_posix()}'
                (FORMAT PARQUET, COMPRESSION 'ZSTD', COMPRESSION_LEVEL 9, ROW_GROUP_SIZE 250000);
                """
            )
        except Exception:
            if tmp_iris_out.exists():
                tmp_iris_out.unlink()
            raise
        finally:
            con.close()
        try:
            pq.read_metadata(tmp_iris_out)
        except Exception:
            if tmp_iris_out.exists():
                tmp_iris_out.unlink()
            raise
        tmp_iris_out.replace(iris_dest)
        print(
            f"[ok]    {iris_dest.name}: {iris_dest.stat().st_size / (1024 * 1024):.2f} MiB",
            flush=True,
        )

    if not iris_only:
        day_st_files = sorted(
            tmp_day_dir / f"stations_day_{d:02d}.parquet"
            for d in days
            if (tmp_day_dir / f"stations_day_{d:02d}.parquet").exists()
        )
        if day_st_files:
            st_dfs = [pd.read_parquet(p) for p in day_st_files]
            st_all = pd.concat(st_dfs, ignore_index=True)
            st_all = (
                st_all.sort_values("snapshot_ts")
                .drop_duplicates(subset=["station_number"], keep="last")
                .sort_values("station_number")
                .reset_index(drop=True)
            )
            st_table = pa.Table.from_pandas(
                st_all, schema=STATIONS_ARROW_SCHEMA, preserve_index=False
            )
            pq.write_table(st_table, stations_dest, compression="zstd")
            print(
                f"[ok]    {stations_dest.name}: {len(st_all):,} stations "
                f"({stations_dest.stat().st_size / (1024 * 1024):.2f} MiB)",
                flush=True,
            )

        day_fa_files = sorted(
            tmp_day_dir / f"fasta_day_{d:02d}.parquet"
            for d in days
            if (tmp_day_dir / f"fasta_day_{d:02d}.parquet").exists()
        )
        if day_fa_files:
            fa_dfs = [pd.read_parquet(p) for p in day_fa_files]
            fa_all = (
                pd.concat(fa_dfs, ignore_index=True)
                .drop_duplicates(subset=["snapshot_ts", "station_number"])
                .sort_values(["snapshot_ts", "station_number"])
                .reset_index(drop=True)
            )
            fa_table = pa.Table.from_pandas(
                fa_all, schema=FASTA_ARROW_SCHEMA, preserve_index=False
            )
            pq.write_table(fa_table, fasta_dest, compression="zstd")
            print(
                f"[ok]    {fasta_dest.name}: {len(fa_all):,} station-snapshot rows "
                f"({fasta_dest.stat().st_size / (1024 * 1024):.2f} MiB)",
                flush=True,
            )

    if not keep_tmp and is_full_month:
        shutil.rmtree(tmp_raw_dir, ignore_errors=True)
        shutil.rmtree(tmp_day_dir, ignore_errors=True)

    print(
        f"[done]  Raw {year}-{month:02d} extraction finished in {time.time() - t_start:.1f}s",
        flush=True,
    )


def process_raw_november(
    sess: requests.Session,
    days: list[int],
    workers: int,
    keep_tmp: bool = False,
    force_extract: bool = False,
) -> None:
    process_raw_month(
        sess,
        year=2026,
        month=11,
        days=days,
        workers=workers,
        keep_tmp=keep_tmp,
        force_extract=force_extract,
        iris_only=False,
    )


def download_monthly_files(sess: requests.Session, force: bool = False) -> None:
    print("[tree] Fetching expected sizes for monthly Hugging Face files...", flush=True)
    expected_sizes: dict[str, int | None] = {}
    for folder in (
        "monthly_processed_data",
        "monthly_processed_data_change",
        "monthly_processed_data_plan",
    ):
        for rf in fetch_hf_tree(sess, folder, recursive=False):
            expected_sizes[rf.rel_path] = rf.size

    for rel_path in MONTHLY_FILES:
        dest = HF_RAW_DIR / rel_path
        download_file_with_resume(
            sess,
            rel_path,
            dest,
            expected_size=expected_sizes.get(rel_path),
            force=force,
        )


def _sql_quote(p: Path) -> str:
    return p.as_posix().replace("'", "''")


def verify_all_outputs(
    days: list[int] | None = None,
    raw_year: int = 2026,
    raw_month: int = 11,
    iris_only: bool = False,
    sess: requests.Session | None = None,
) -> bool:
    print("\n================ VERIFICATION REPORT ================", flush=True)
    con = duckdb.connect()
    ok = True

    expected_sizes: dict[str, int | None] = {}
    if sess is not None:
        try:
            for folder in (
                "monthly_processed_data",
                "monthly_processed_data_change",
                "monthly_processed_data_plan",
            ):
                for rf in fetch_hf_tree(sess, folder, recursive=False):
                    expected_sizes[rf.rel_path] = rf.size
        except Exception as exc:
            print(f"[warn] Could not query HF metadata sizes ({exc}); skipping remote size check", flush=True)

    monthly_paths = [HF_RAW_DIR / rel for rel in MONTHLY_FILES] + [
        RAW_DIR / "data-2026-11.parquet"
    ]
    print("\n--- Monthly & Snapshot Parquets ---")
    total_hf_bytes = 0
    for p in monthly_paths:
        if not p.exists():
            print(f"MISSING: {p}")
            ok = False
            continue
        sz = p.stat().st_size
        if HF_RAW_DIR in p.parents:
            total_hf_bytes += sz
            rel_key = p.relative_to(HF_RAW_DIR).as_posix()
            exp_sz = expected_sizes.get(rel_key)
            if exp_sz is not None and sz != exp_sz:
                print(f"SIZE MISMATCH: {rel_key} local={sz} != remote={exp_sz}")
                ok = False
        try:
            meta = pq.read_metadata(p)
            pf = pq.ParquetFile(p)
        except Exception as exc:
            print(f"CORRUPT PARQUET: {p} ({exc})")
            ok = False
            continue
        if meta.num_rows <= 0:
            print(f"EMPTY: {p}")
            ok = False
        cols = [f.name for f in pf.schema_arrow]
        qpath = _sql_quote(p)
        time_col = "time" if "time" in cols else None
        snap_col = "snapshot_timestamp" if "snapshot_timestamp" in cols else None
        extra = ""
        if time_col and snap_col:
            row = con.execute(
                f"SELECT MIN({time_col}), MAX({time_col}), COUNT(DISTINCT {snap_col}), "
                f"MIN({snap_col}), MAX({snap_col}) FROM read_parquet('{qpath}')"
            ).fetchone()
            extra = (
                f" | time=[{row[0]} .. {row[1]}] | "
                f"distinct_snapshots={row[2]:,} [{row[3]} .. {row[4]}]"
            )
        elif time_col:
            row = con.execute(
                f"SELECT MIN({time_col}), MAX({time_col}) FROM read_parquet('{qpath}')"
            ).fetchone()
            extra = f" | time=[{row[0]} .. {row[1]}]"
        elif snap_col:
            row = con.execute(
                f"SELECT COUNT(DISTINCT {snap_col}), MIN({snap_col}), MAX({snap_col}) "
                f"FROM read_parquet('{qpath}')"
            ).fetchone()
            extra = f" | distinct_snapshots={row[0]:,} [{row[1]} .. {row[2]}]"

        print(
            f"{p.relative_to(ROOT)} | {sz / (1024 * 1024):.2f} MiB | "
            f"rows={pf.metadata.num_rows:,} | cols={cols}{extra}"
        )

    print("\n--- Extracted Processed Parquets ---")
    max_day = calendar.monthrange(raw_year, raw_month)[1]
    ym_tag = f"{raw_year}_{raw_month:02d}"
    is_full = days is None or days == list(range(1, max_day + 1))
    if is_full:
        proc_targets = [PROC_DIR / f"iris_causes_{ym_tag}.parquet"]
        if not iris_only and (raw_year, raw_month) == (2026, 11):
            proc_targets.extend([STATIONS_OUT, FASTA_OUT])
        elif not iris_only:
            for cand in (
                PROC_DIR / f"db_stations_{ym_tag}.parquet",
                PROC_DIR / f"fasta_summary_{ym_tag}.parquet",
            ):
                if cand.exists():
                    proc_targets.append(cand)
        # Also verify sibling full-month IRIS file if present (e.g., 2026_11 alongside 2026_10)
        for other_ym in ("2026_10", "2026_11"):
            other_iris = PROC_DIR / f"iris_causes_{other_ym}.parquet"
            if other_ym != ym_tag and other_iris.exists():
                proc_targets.append(other_iris)
    else:
        days_tag = "_".join(map(str, days))
        proc_targets = [PROC_DIR / f"iris_causes_{ym_tag}_test_days_{days_tag}.parquet"]
        if not iris_only:
            proc_targets.extend(
                [
                    PROC_DIR / f"db_stations_{ym_tag}_test_days_{days_tag}.parquet",
                    PROC_DIR / f"fasta_summary_{ym_tag}_test_days_{days_tag}.parquet",
                ]
            )

    total_proc_bytes = 0
    iris_schemas: dict[str, pa.Schema] = {}
    for p in proc_targets:
        if not p.exists():
            print(f"MISSING: {p}")
            ok = False
            continue
        sz = p.stat().st_size
        total_proc_bytes += sz
        try:
            pq.read_metadata(p)
            pf = pq.ParquetFile(p)
        except Exception as exc:
            print(f"CORRUPT PARQUET: {p} ({exc})")
            ok = False
            continue
        if pf.metadata.num_rows <= 0:
            print(f"EMPTY: {p}")
            ok = False
        cols = [(f.name, str(f.type)) for f in pf.schema_arrow]
        print(f"{p.relative_to(ROOT)} | {sz / (1024 * 1024):.2f} MiB | rows={pf.metadata.num_rows:,}")
        print(f"  schema: {cols}")
        qpath = _sql_quote(p)
        if "iris_causes" in p.name:
            iris_schemas[p.name] = pf.schema_arrow
            if not pf.schema_arrow.equals(IRIS_ARROW_SCHEMA):
                print(f"  [error] Schema mismatch vs IRIS_ARROW_SCHEMA: {pf.schema_arrow}")
                ok = False
            stats = con.execute(
                f"""
                SELECT
                    MIN(snapshot_ts), MAX(snapshot_ts),
                    COUNT(DISTINCT CAST(snapshot_ts AS DATE)),
                    COUNT(DISTINCT eva),
                    COUNT(DISTINCT id),
                    COUNT(*) FILTER (WHERE eva IS NULL OR LENGTH(eva) != 8),
                    COUNT(*) FILTER (WHERE id IS NULL),
                    COUNT(*) FILTER (
                        WHERE m_ts IS NOT NULL
                          AND (
                              LENGTH(m_ts) != 10
                              OR timezone('UTC', timezone('Europe/Berlin', TRY_STRPTIME('20' || m_ts, '%Y%m%d%H%M'))) IS NULL
                          )
                    )
                FROM read_parquet('{qpath}')
                """
            ).fetchone()
            m_t_counts = con.execute(
                f"SELECT m_t, COUNT(*) FROM read_parquet('{qpath}') GROUP BY 1 ORDER BY 2 DESC"
            ).fetchall()
            top_cats = con.execute(
                f"SELECT m_cat, COUNT(*) FROM read_parquet('{qpath}') "
                f"WHERE m_cat IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 10"
            ).fetchall()
            top_codes = con.execute(
                f"SELECT m_t, m_c, COUNT(*) FROM read_parquet('{qpath}') "
                f"WHERE m_c IS NOT NULL GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 10"
            ).fetchall()
            print(
                f"  snapshot_ts=[{stats[0]} .. {stats[1]}], days={stats[2]}, "
                f"distinct_eva={stats[3]:,}, distinct_id={stats[4]:,}, "
                f"bad_eva={stats[5]}, null_id={stats[6]}, bad_m_ts={stats[7]}"
            )
            print(f"  m_t counts: {m_t_counts}")
            print(f"  top m_cat: {top_cats}")
            print(f"  top (m_t, m_c): {top_codes}")
            if stats[5] > 0 or stats[6] > 0 or stats[7] > 0:
                ok = False
            m_ym = re.search(r"iris_causes_(\d{4})_(\d{2})", p.name)
            if m_ym:
                target_expected_days = calendar.monthrange(int(m_ym.group(1)), int(m_ym.group(2)))[1]
            else:
                target_expected_days = max_day
            if is_full and stats[2] < target_expected_days:
                print(f"  [error] Expected >= {target_expected_days} days in full-month IRIS output, got {stats[2]}")
                ok = False
            if is_full and sz >= 250 * 1024 * 1024:
                print(f"  [error] IRIS output exceeds 250 MiB budget: {sz}")
                ok = False
            if "2026_10" in p.name:
                proc_cmp = HF_RAW_DIR / "monthly_processed_data" / "data-2026-10.parquet"
            else:
                proc_cmp = RAW_DIR / "data-2026-11.parquet"
            if proc_cmp.exists():
                jrow = con.execute(
                    f"""
                    SELECT
                        COUNT(DISTINCT (i.id, i.eva)),
                        COUNT(DISTINCT (d.id, d.eva)) FILTER (WHERE d.id IS NOT NULL)
                    FROM read_parquet('{qpath}') i
                    LEFT JOIN read_parquet('{_sql_quote(proc_cmp)}') d
                      ON i.id = d.id AND i.eva = d.eva
                    """
                ).fetchone()
                pct = 100.0 * jrow[1] / max(1, jrow[0])
                print(f"  join overlap with {proc_cmp.name}: {jrow[1]:,} / {jrow[0]:,} ({pct:.2f}%)")
        elif "fasta_summary" in p.name:
            stats = con.execute(
                f"SELECT MIN(snapshot_ts), MAX(snapshot_ts), COUNT(DISTINCT snapshot_ts), "
                f"COUNT(DISTINCT station_number), SUM(elevator_inactive), SUM(elevator_total) "
                f"FROM read_parquet('{qpath}')"
            ).fetchone()
            print(
                f"  snapshot_ts=[{stats[0]} .. {stats[1]}], distinct_snapshots={stats[2]}, "
                f"stations={stats[3]:,}, sum_elev_inactive={stats[4]:,}/{stats[5]:,}"
            )
        elif "db_stations" in p.name:
            stats = con.execute(
                f"SELECT COUNT(DISTINCT station_number), COUNT(DISTINCT eva), "
                f"COUNT(lat), COUNT(lon) FROM read_parquet('{qpath}')"
            ).fetchone()
            print(
                f"  stations={stats[0]:,}, distinct_eva={stats[1]:,}, "
                f"with_lat={stats[2]:,}, with_lon={stats[3]:,}"
            )

    if len(iris_schemas) >= 2:
        names = sorted(iris_schemas)
        base_name = names[0]
        for other in names[1:]:
            if not iris_schemas[base_name].equals(iris_schemas[other]):
                print(f"[error] Schema mismatch between {base_name} and {other}")
                ok = False
        if ok:
            print(f"\n[ok] Schema parity verified across: {', '.join(names)}", flush=True)

    con.close()
    du = shutil.disk_usage("/")
    if du.free < MIN_FREE_BYTES:
        print(f"[error] Root free space below {MIN_FREE_BYTES / (1024**3):.0f} GiB: {du.free / (1024**3):.2f} GiB")
        ok = False
    print(
        f"\nDisk summary: HF raw={total_hf_bytes / (1024**3):.2f} GiB, "
        f"new processed={total_proc_bytes / (1024**2):.1f} MiB, "
        f"root free={du.free / (1024**3):.2f} GiB / {du.total / (1024**3):.1f} GiB | "
        f"status={'PASS' if ok else 'FAIL'}",
        flush=True,
    )
    return ok


def parse_month_arg(month_str: str) -> tuple[int, int]:
    parts = month_str.strip().split("-")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"Invalid --raw-month '{month_str}'; expected YYYY-MM")
    year, month = int(parts[0]), int(parts[1])
    if month < 1 or month > 12:
        raise ValueError(f"Invalid month {month} in --raw-month '{month_str}'")
    return year, month


def parse_days_arg(days_str: str, max_day: int = 30) -> list[int]:
    s = days_str.strip()
    if s.lower() == "all":
        return list(range(1, max_day + 1))
    days: list[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"Invalid inverted day range '{part}' in --days")
            days.extend(range(lo, hi + 1))
        else:
            days.append(int(part))
    result = sorted(set(days))
    if not result:
        raise ValueError(f"Empty --days specification: '{days_str}'")
    bad = [d for d in result if d < 1 or d > max_day]
    if bad:
        raise ValueError(f"Invalid day(s) {bad}; expected 1..{max_day}")
    return result


def run_self_tests() -> None:
    """Exercise HTTP Range resume, 416 reset, retries, disk guard, XML/JSON extraction, and day parsing."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import tempfile
    import threading

    global HF_RESOLVE_BASE

    # 1. parse_days_arg & parse_month_arg validation
    assert parse_month_arg("2026-10") == (2026, 10)
    assert parse_days_arg("24") == [24]
    assert parse_days_arg("1-3,2,5-6") == [1, 2, 3, 5, 6]
    assert parse_days_arg("1-31", max_day=31)[-1] == 31
    assert parse_days_arg("all", max_day=31) == list(range(1, 32))
    for bad in ("", "   ", "24-20", "0", "31"):
        try:
            parse_days_arg(bad)
            raise AssertionError(f"Expected ValueError for parse_days_arg({bad!r})")
        except ValueError:
            pass
    for bad_m in ("2026", "2026-13", "2026-00", "abcd-10"):
        try:
            parse_month_arg(bad_m)
            raise AssertionError(f"Expected ValueError for parse_month_arg({bad_m!r})")
        except ValueError:
            pass

    # 2. Disk budget check
    free_now = shutil.disk_usage("/").free
    check_disk_budget(min_free_bytes=MIN_FREE_BYTES, additional_bytes=0)
    try:
        check_disk_budget(min_free_bytes=free_now + 1024)
        raise AssertionError("Expected RuntimeError when disk budget exceeded")
    except RuntimeError:
        pass
    try:
        check_disk_budget(min_free_bytes=MIN_FREE_BYTES, additional_bytes=free_now)
        raise AssertionError("Expected RuntimeError when projected free < MIN_FREE_BYTES")
    except RuntimeError:
        pass

    # 3. XML parsing, deduplication, query-param URL fallback, malformed XML error count
    xml_ok = (
        '<timetable eva="8000105">'
        '<s id="-111">'
        '<m id="m1" t="d" c="43" ts="2611241000"/>'
        '<ar><m id="m1" t="d" c="43" ts="2611241000"/><m id="m2" t="f" c="2000" ts="2611241001"/></ar>'
        '<dp><m id="m1" t="d" c="43" ts="2611241000"/><m id="m3" t="q" c="82" ts="2611241002"/></dp>'
        '<m id="m4" t="h" cat="BAUARBEITEN" ts="2611240900"/>'
        "</s>"
        "</timetable>"
    )
    xml_no_eva = '<timetable><s id="222"><m id="m5" t="d" c="31" ts="2611241100"/></s></timetable>'
    xml_bad = "<timetable><m broken"
    ts0 = pd.Timestamp("2026-11-24 10:00:00").to_pydatetime()
    cols, errs = _parse_fchg_chunk(
        [
            (ts0, "https://api/fchg/8000105", xml_ok),
            (ts0, "https://api/fchg/8002549/?foo=1", xml_no_eva),
            (ts0, "https://api/fchg/8000001", xml_bad),
        ]
    )
    assert errs == 1, f"Expected 1 parse error, got {errs}"
    assert len(cols["id"]) == 4, f"Expected 4 deduplicated rows (d,q,h + no_eva d), got {len(cols['id'])}"
    assert set(cols["eva"]) == {"08000105", "08002549"}
    assert set(cols["m_t"]) == {"d", "q", "h"}

    # 4. Full extract_single_raw_parquet with tz-aware UTC+1 timestamps + stations + fasta
    with tempfile.TemporaryDirectory() as tmpdir:
        tdir = Path(tmpdir)
        raw_p = tdir / "raw_sample.parquet"
        st_json = json.dumps(
            {
                "result": [
                    {
                        "number": 1071,
                        "name": "Berlin Hbf",
                        "ifopt": "de:11000:900003201",
                        "evaNumbers": [
                            {"number": 8011160, "isMain": True, "geographicCoordinates": {"coordinates": [13.369, 52.525]}}
                        ],
                        "ril100Identifiers": [{"rilIdentifier": "BLS", "isMain": True}],
                        "category": 1,
                        "priceCategory": 1,
                        "federalState": "Berlin",
                        "countryCode": "DE",
                        "mailingAddress": {"city": "Berlin", "zipcode": "10557"},
                        "hasWiFi": True,
                    }
                ]
            }
        )
        fa_xml = (
            "<List>"
            "<item><type>ELEVATOR</type><state>ACTIVE</state><stationnumber>1071</stationnumber></item>"
            "<item><type>ELEVATOR</type><state>INACTIVE</state><stationnumber>1071</stationnumber></item>"
            "<item><type>ESCALATOR</type><state>UNKNOWN</state><stationnumber>1071</stationnumber></item>"
            "</List>"
        )
        df_raw = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(
                    ["2026-11-24 11:00:00+01:00", "2026-11-24 11:00:00+01:00", "2026-11-24 11:00:00+01:00"]
                ),
                "url": ["https://api/fchg/8011160", "https://api/stations", "https://api/fasta"],
                "api_name": ["timetables/v1/fchg", "station-data/v2/stations", "fasta/v2/facilities"],
                "response_data": [xml_ok, st_json, fa_xml],
            }
        )
        df_raw.to_parquet(raw_p, index=False)
        iris_tbl, st_rows, fa_rows, st_stats = extract_single_raw_parquet(raw_p, pool=None, workers=1)
        assert iris_tbl.schema.equals(IRIS_ARROW_SCHEMA)
        assert iris_tbl.num_rows == 3
        assert iris_tbl.column("snapshot_ts")[0].as_py() == pd.Timestamp("2026-11-24 10:00:00").to_pydatetime()
        assert st_stats["station_rows"] == 1 and st_rows[0]["eva"] == "08011160"
        assert st_rows[0]["snapshot_ts"].tzinfo is None
        assert st_stats["fasta_rows"] == 1 and fa_rows[0]["elevator_inactive"] == 1
        assert fa_rows[0]["snapshot_ts"].tzinfo is None

        st_tbl = pa.Table.from_pandas(pd.DataFrame(st_rows), schema=STATIONS_ARROW_SCHEMA, preserve_index=False)
        fa_tbl = pa.Table.from_pandas(pd.DataFrame(fa_rows), schema=FASTA_ARROW_SCHEMA, preserve_index=False)
        assert st_tbl.schema.equals(STATIONS_ARROW_SCHEMA)
        assert fa_tbl.schema.equals(FASTA_ARROW_SCHEMA)

        iris_only_tbl, st_empty, fa_empty, io_stats = extract_single_raw_parquet(
            raw_p, pool=None, workers=1, extract_stations_fasta=False
        )
        assert iris_only_tbl.schema.equals(IRIS_ARROW_SCHEMA)
        assert iris_only_tbl.num_rows == 3
        assert st_empty == [] and fa_empty == [] and io_stats["station_rows"] == 0 and io_stats["fasta_rows"] == 0

        # 4b. DuckDB m_ts Berlin->UTC validation & LEFT JOIN NULL-struct exclusion check
        con_t = duckdb.connect()
        try:
            bad_cnt = con_t.execute(
                """
                SELECT COUNT(*) FILTER (
                    WHERE m_ts IS NOT NULL
                      AND (
                          LENGTH(m_ts) != 10
                          OR timezone('UTC', timezone('Europe/Berlin', TRY_STRPTIME('20' || m_ts, '%Y%m%d%H%M'))) IS NULL
                      )
                )
                FROM (VALUES ('2610250230'), ('2602301200'), (NULL)) t(m_ts)
                """
            ).fetchone()[0]
            assert bad_cnt == 1, f"Expected 1 invalid m_ts ('2602301200'), got {bad_cnt}"
            j_test = con_t.execute(
                """
                SELECT
                    COUNT(DISTINCT (i.id, i.eva)),
                    COUNT(DISTINCT (d.id, d.eva)) FILTER (WHERE d.id IS NOT NULL)
                FROM (VALUES ('r1', '08000105'), ('r2', '08000106')) i(id, eva)
                LEFT JOIN (VALUES ('r1', '08000105'), ('r9', '08000999')) d(id, eva)
                  ON i.id = d.id AND i.eva = d.eva
                """
            ).fetchone()
            assert j_test == (2, 1), f"Expected (2, 1) join overlap, got {j_test}"
        finally:
            con_t.close()

        # 5. Real local HTTP server tests: 503 retry, HTTP Range 206 resume, 416 recovery
        payload = (b"0123456789ABCDEF" * 4096)  # 64 KiB
        state = {"calls": 0}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                state["calls"] += 1
                if self.path == "/retry_then_ok.bin" and state["calls"] == 1:
                    self.send_response(503)
                    self.end_headers()
                    return
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    start = int(rng.split("=", 1)[1].split("-", 1)[0])
                    if start >= len(payload):
                        self.send_response(416)
                        self.end_headers()
                        return
                    chunk = payload[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        thr = threading.Thread(target=srv.serve_forever, daemon=True)
        thr.start()
        orig_base = HF_RESOLVE_BASE
        try:
            HF_RESOLVE_BASE = f"http://127.0.0.1:{port}"
            sess = make_session()
            sess.trust_env = False

            # 5a. Retry on 503
            state["calls"] = 0
            d1 = tdir / "retry.bin"
            download_file_with_resume(sess, "retry_then_ok.bin", d1, expected_size=len(payload), max_retries=3)
            assert d1.read_bytes() == payload and state["calls"] == 2

            # 5b. Skip if exists + matching size
            calls_before = state["calls"]
            download_file_with_resume(sess, "retry_then_ok.bin", d1, expected_size=len(payload))
            assert state["calls"] == calls_before

            # 5c. Range 206 resume from existing .part
            d2 = tdir / "resumed.bin"
            d2_part = d2.with_suffix(".bin.part")
            d2_part.write_bytes(payload[:12345])
            download_file_with_resume(sess, "ok.bin", d2, expected_size=len(payload))
            assert d2.read_bytes() == payload and not d2_part.exists()

            # 5d. 416 recovery when oversized .part exists and expected_size=None
            d3 = tdir / "recover416.bin"
            d3_part = d3.with_suffix(".bin.part")
            d3_part.write_bytes(b"X" * (len(payload) + 100))
            download_file_with_resume(sess, "ok.bin", d3, expected_size=None, max_retries=3)
            assert d3.read_bytes() == payload and not d3_part.exists()
        finally:
            HF_RESOLVE_BASE = orig_base
            srv.shutdown()
            srv.server_close()

    print("[self-test] ALL SELF-TESTS PASSED", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-monthly",
        action="store_true",
        help="Skip downloading monthly_processed_data / _change / _plan files",
    )
    parser.add_argument(
        "--skip-raw",
        action="store_true",
        help="Skip downloading and extracting raw monthly XML/JSON parquets",
    )
    parser.add_argument(
        "--raw-month",
        default="2026-11",
        help="Month YYYY-MM to extract raw XML/JSON parquets for (default: 2026-11)",
    )
    parser.add_argument(
        "--iris-only",
        action="store_true",
        help="Extract only IRIS <m> causes (skip db_stations and fasta_summary outputs)",
    )
    parser.add_argument(
        "--days",
        default="all",
        help="Comma-separated days/ranges or 'all' for the chosen --raw-month (default: all)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Multiprocessing workers for XML extraction (default: min(8, cpus))",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download / re-extract even if files exist",
    )
    parser.add_argument(
        "--keep-tmp",
        action="store_true",
        help="Keep temporary raw parquet files (default: delete immediately after extraction)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only run verification diagnostics on existing files",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit & local HTTP server integration tests and exit",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_tests()
        return 0

    raw_year, raw_month = parse_month_arg(args.raw_month)
    max_day = calendar.monthrange(raw_year, raw_month)[1]
    days = parse_days_arg(args.days, max_day=max_day)
    check_disk_budget()
    sess = make_session()

    if not args.verify_only:
        if not args.skip_monthly:
            download_monthly_files(sess, force=args.force)
        if not args.skip_raw:
            process_raw_month(
                sess,
                year=raw_year,
                month=raw_month,
                days=days,
                workers=max(1, args.workers),
                keep_tmp=args.keep_tmp,
                force_extract=args.force,
                iris_only=args.iris_only,
            )

    ok = verify_all_outputs(
        days=days if not args.skip_raw else None,
        raw_year=raw_year,
        raw_month=raw_month,
        iris_only=args.iris_only,
        sess=sess,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
