"""Phase 0B Step 1: Mobilithek Bahn-Vorhersage 2025 Causal Snapshot Builder (v5).

Ingests Mobilithek ``Bahn-Vorhersage: Geparste deutschlandweite Verspätungsdaten``
(``2025.tar`` of daily ``.parquet`` files OR an unpacked directory of daily ``.parquet``
files) with the official 28-column Bahn-Vorhersage schema and emits strictly causal
Benchmark A splits under ``data/processed/snapshots_v5/``:
  - ``snapshots_train_v5.parquet``    (2025-01-01 .. 2025-12-03, balanced <= 18M rows)
  - ``snapshots_val.parquet``         (2025-12-04 .. 2025-12-16)
  - ``snapshots_test.parquet``        (2025-12-17 .. 2025-12-31)
  - ``knockon_slice_test.parquet``    (unsampled disrupted-FV / on-time-RV test slice)
  - ``transfers_test.parquet``        (feasible transfer pairs, 2..45m buffer)
  - ``sample_routes_test.parquet``    (1-leg & multi-leg itineraries in test window)
  - ``poc_eb_causal_v5.json``         (EB priors & recovery slopes fit strictly on train)

Zero-Leakage Guarantees:
  - Ground-truth targets (``y_delay_min``, ``y_canceled``) come ONLY from ``is_final == True``
    (breaking ties by latest ``update_timestamp``).
  - Live forecast & v5 causal columns (``d_ris``, ``d_ris_vel_per_h``,
    ``d_ris_update_count``, ``platform_changed``, ``platform_changed_upstream``,
    ``has_msg_code``, ``n_msg_codes``, ``msg_*``) come STRICTLY from rows with
    ``update_timestamp <= t_now_utc``.
  - Upstream observed delays, hub pulse, and FV knock-on signals come STRICTLY from
    upstream/past stops where final ``time_real <= t_now_utc - INTERVAL '90 seconds'``
    AND ``final_update_timestamp <= t_now_utc``.
  - Month completeness gate asserts all 12 months (2025-01..2025-12) exist with
    non-zero rows unless ``--smoke-test`` or ``--allow-partial`` is specified.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import tarfile
import time
import unicodedata
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = PROC_DIR / "snapshots_v5"
BENCH_DIR = PROC_DIR / "benchmarks"

MOBILITHEK_STATIONS = RAW_DIR / "mobilithek" / "stations.parquet"
DB_STATIONS_2026_11 = PROC_DIR / "db_stations_2026_11.parquet"
STATIONS_CSV = RAW_DIR / "stations.csv"

DEFAULT_TRAIN_START = "2025-01-01"
DEFAULT_TRAIN_END = "2025-12-03"
DEFAULT_VAL_START = "2025-12-04"
DEFAULT_VAL_END = "2025-12-16"
DEFAULT_TEST_START = "2025-12-17"
DEFAULT_TEST_END = "2025-12-31"
DEFAULT_MAX_TRAIN_ROWS = 18_000_000
MIN_FREE_BYTES = 25 * 1024**3  # >= 25 GiB free required for full production builds

BV_OFFICIAL_COLUMNS: tuple[str, ...] = (
    "trip_id",
    "time_schedule",
    "time_real",
    "update_timestamp",
    "delay",
    "dwell_time_schedule",
    "dwell_time_real",
    "is_final",
    "is_arrival",
    "is_cancelled",
    "is_regional",
    "category",
    "number",
    "line",
    "operator",
    "stop_id",
    "platform_id_schedule",
    "platform_id_real",
    "lat",
    "lon",
    "distance_traveled",
    "initial_scheduled_departure",
    "initial_stop_id",
    "stop_sequence",
    "trip_headsign",
    "is_betriebshalt",
    "pickup_drop_off_type",
    "message_codes",
)

# DB IRIS / Bahn-Vorhersage message code groups
MSG_INFRA_FAULT_CODES: tuple[int, ...] = tuple(
    sorted(
        {2, 3, 5, 7, 8, 10, 11, 13, 20, 21, 25, 28, 31, 32, 33, 34, 35, 36, 44, 45, 46, 47, 48}
        | set(range(70, 80))
        | set(range(90, 100))
    )
)
MSG_ROLLING_STOCK_CODES: tuple[int, ...] = tuple(
    sorted({22, 23, 24, 29, 37, 38, 39, 40, 41, 42, 43} | set(range(55, 70)))
)
MSG_DISPATCH_CONGESTION_CODES: tuple[int, ...] = tuple(
    sorted({4, 6, 9, 12} | set(range(14, 20)) | {26, 27, 30} | set(range(49, 55)))
)
MSG_WEATHER_EXTERNAL_CODES: tuple[int, ...] = tuple(sorted(set(range(80, 90)) | {1, 75, 76}))
MSG_CANCELLATION_CODES: tuple[int, ...] = tuple(range(90, 100))

# POC Empirical Bayes constants (matching eval_harness.py & build_snapshots_v2.py)
BIN_UPPER = [0, 1, 2, 4, 6, 9, 13, 18, 25, 35, 50, 70, 95, 130, 10000]
BIN_DEFAULT_CENTERS = [0.0, 1.0, 2.0, 3.5, 5.5, 8.0, 11.5, 16.0, 22.0, 30.0, 42.0, 60.0, 82.0, 110.0, 155.0]
M_CAT = 25.0
M_CAT_TOD = 25.0
M_CAT_PROG = 25.0
M_STATION_CAT = 20.0
M_STATION_CAT_TOD = 18.0
M_LINE_STATION = 20.0
M_LINE_RECOVERY = 100.0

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

SAMPLE_ROUTE_SPECS = [
    {
        "corridor_name": "Schifferstadt -> Bondorf (via Mannheim -> Stuttgart)",
        "legs": [
            ("Schifferstadt", "Mannheim Hbf"),
            ("Mannheim Hbf", "Stuttgart Hbf"),
            ("Stuttgart Hbf", "Bondorf (b Herrenberg)"),
        ],
        "cats": [None, None, None],
        "min_transfer_min": 6.0,
    },
    {
        "corridor_name": "Frankfurt (Main) Hbf -> Stuttgart Hbf",
        "legs": [("Frankfurt (Main) Hbf", "Stuttgart Hbf")],
        "cats": [("ICE", "IC")],
        "min_transfer_min": 6.0,
    },
    {
        "corridor_name": "München Hbf -> Hamburg Hbf",
        "legs": [("München Hbf", "Hamburg Hbf")],
        "cats": [("ICE", "IC")],
        "min_transfer_min": 6.0,
    },
    {
        "corridor_name": "Berlin Hbf -> Köln Hbf",
        "legs": [("Berlin Hauptbahnhof", "Köln Hbf")],
        "cats": [("ICE", "IC")],
        "min_transfer_min": 6.0,
    },
    {
        "corridor_name": "Mannheim Hbf -> Heilbronn Hbf (regional corridor)",
        "legs": [("Mannheim Hbf", "Heilbronn Hbf")],
        "cats": [("RE", "RB", "S")],
        "min_transfer_min": 6.0,
    },
    {
        "corridor_name": "Ulm Hbf -> Augsburg Hbf (mixed overtaking corridor)",
        "legs": [("Ulm Hbf", "Augsburg Hbf")],
        "cats": [None],
        "min_transfer_min": 6.0,
    },
    {
        "corridor_name": "Offenburg -> Freiburg (Breisgau) Hbf (Rhine corridor)",
        "legs": [("Offenburg", "Freiburg (Breisgau) Hbf")],
        "cats": [None],
        "min_transfer_min": 6.0,
    },
]


def norm_station(name: str | None) -> str:
    """Normalize German station names identically to build_snapshots_v2.py."""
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


def check_disk_budget(path: Path = ROOT, min_free_bytes: int = MIN_FREE_BYTES) -> int:
    free = shutil.disk_usage(path).free
    if free < min_free_bytes:
        raise RuntimeError(
            f"Free disk {free / 1024**3:.2f} GiB is below required {min_free_bytes / 1024**3:.2f} GiB."
        )
    return free


def map_train_cat_sql(col: str = "category", is_reg_col: str | None = "is_regional") -> str:
    fallback = f"WHEN NOT COALESCE({is_reg_col}, true) THEN 'IC'" if is_reg_col else ""
    return f"""
    CASE
        WHEN UPPER(TRIM(COALESCE({col}, ''))) IN ('ICE', 'ECE', 'TGV', 'EST', 'RJ', 'RJX') THEN 'ICE'
        WHEN UPPER(TRIM(COALESCE({col}, ''))) IN ('IC', 'EC', 'EN', 'NJ', 'FLX', 'D', 'ICN') THEN 'IC'
        WHEN UPPER(TRIM(COALESCE({col}, ''))) IN ('RE', 'IRE', 'MEX', 'FEX', 'RRX') THEN 'RE'
        WHEN UPPER(TRIM(COALESCE({col}, ''))) IN ('S', 'BSB', 'STB') THEN 'S'
        {fallback}
        ELSE 'RB'
    END
    """


def tod_sql(col: str = "arr_plan_local") -> str:
    return f"""
    CASE
        WHEN EXTRACT(HOUR FROM {col}) < 6 THEN 0
        WHEN EXTRACT(HOUR FROM {col}) < 10 THEN 1
        WHEN EXTRACT(HOUR FROM {col}) < 15 THEN 2
        WHEN EXTRACT(HOUR FROM {col}) < 20 THEN 3
        ELSE 4
    END
    """


def prog_sql(col: str = "seq") -> str:
    return f"""
    CASE
        WHEN {col} IS NULL OR {col} <= 2 THEN 0
        WHEN {col} <= 8 THEN 1
        WHEN {col} <= 15 THEN 2
        ELSE 3
    END
    """


def delay_bin_sql(col: str) -> str:
    cases = [f"WHEN {col} <= {upper} THEN {idx}" for idx, upper in enumerate(BIN_UPPER[:-1])]
    return f"CASE {' '.join(cases)} ELSE {len(BIN_UPPER) - 1} END"


def _parse_year_month(name: str) -> tuple[int, int] | None:
    """Extract (year, month) from a daily or monthly parquet path/name."""
    clean = name.replace("\\", "/")
    m = re.search(r"(20\d{2})[-_/](0[1-9]|1[0-2])[-_/](0[1-9]|[12]\d|3[01])", clean)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(r"(20\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])", clean)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(r"(20\d{2})[-_/](0[1-9]|1[0-2])", clean)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


def _parse_year_month_day(name: str) -> date | None:
    """Extract exact calendar date from a daily parquet filename/path, or None if monthly."""
    clean = name.replace("\\", "/")
    m = re.search(r"(20\d{2})[-_/](0[1-9]|1[0-2])[-_/](0[1-9]|[12]\d|3[01])", clean)
    if not m:
        m = re.search(r"(20\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])", clean)
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def _is_tar_input(input_path: Path) -> bool:
    if input_path.is_dir():
        return False
    suf = "".join(input_path.suffixes).lower()
    if suf.endswith(".tar") or suf.endswith(".tar.gz") or suf.endswith(".tgz"):
        return True
    return tarfile.is_tarfile(input_path)


def validate_month_completeness(
    input_path: Path,
    *,
    allow_partial: bool = False,
    expected_year: int = 2025,
    expected_years: tuple[int, ...] | None = None,
) -> dict[tuple[int, int], list[Any]]:
    """Inspect all daily/monthly parquet entries and enforce 12/12 (or 24/24 for 2-year v6) months non-empty."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    grouped: dict[tuple[int, int], list[Any]] = {}
    is_tar = _is_tar_input(input_path)

    if is_tar:
        with tarfile.open(input_path, mode="r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                base = Path(member.name).name
                if base.startswith("._") or not base.endswith(".parquet"):
                    continue
                ym = _parse_year_month(member.name)
                if ym is None:
                    continue
                grouped.setdefault(ym, []).append(member)
    else:
        for p in sorted(input_path.rglob("*.parquet")):
            if p.name.startswith("._"):
                continue
            ym = _parse_year_month(str(p.relative_to(input_path)))
            if ym is None:
                ym = _parse_year_month(p.name)
            if ym is None:
                continue
            grouped.setdefault(ym, []).append(p)

    for ym in grouped:
        grouped[ym] = sorted(grouped[ym], key=lambda x: x.name if isinstance(x, tarfile.TarInfo) else str(x))

    if not grouped:
        raise ValueError(f"No dated .parquet entries found in {input_path}")

    if not allow_partial:
        yrs = tuple(expected_years) if expected_years is not None else (int(expected_year),)
        expected_months = [(y, m) for y in yrs for m in range(1, 13)]
        n_exp = len(expected_months)
        missing = [f"{y}-{m:02d}" for (y, m) in expected_months if (y, m) not in grouped]
        if missing:
            raise ValueError(
                f"Month completeness gate failed: missing {len(missing)}/{n_exp} months {missing} in {input_path}. "
                f"All {n_exp} months for years {yrs} must exist with non-zero rows unless --allow-partial or --smoke-test."
            )

        empty_months: list[str] = []
        if is_tar:
            with tarfile.open(input_path, mode="r:*") as tf:
                for y, m in expected_months:
                    members = grouped[(y, m)]
                    has_rows = False
                    for mem in members:
                        if mem.size <= 0:
                            continue
                        fobj = tf.extractfile(mem)
                        if fobj is None:
                            continue
                        try:
                            if getattr(fobj, "seekable", lambda: False)():
                                pf = pq.ParquetFile(fobj)
                            else:
                                pf = pq.ParquetFile(io.BytesIO(fobj.read()))
                            if pf.metadata.num_rows > 0:
                                has_rows = True
                                break
                        except Exception:
                            continue
                    if not has_rows:
                        empty_months.append(f"{y}-{m:02d}")
        else:
            for y, m in expected_months:
                total_rows = 0
                for p in grouped[(y, m)]:
                    try:
                        total_rows += pq.ParquetFile(p).metadata.num_rows
                    except Exception:
                        continue
                if total_rows <= 0:
                    empty_months.append(f"{y}-{m:02d}")

        if empty_months:
            raise ValueError(
                f"Month completeness gate failed: 0 rows in month(s) {empty_months} in {input_path}."
            )

    return dict(sorted(grouped.items()))


def _detect_bv_ts_tz(parquet_paths: list[Path]) -> dict[str, bool]:
    """Check whether Bahn-Vorhersage timestamp columns carry tz metadata in Parquet schema."""
    cols = ("time_schedule", "time_real", "update_timestamp", "initial_scheduled_departure")
    out: dict[str, bool | None] = {c: None for c in cols}
    for p in parquet_paths[:10]:
        schema = pq.ParquetFile(p).schema_arrow
        for col in cols:
            if out[col] is not None:
                continue
            idx = schema.get_field_index(col)
            if idx >= 0:
                t = schema.field(idx).type
                if pa.types.is_timestamp(t):
                    out[col] = t.tz is not None
        if all(v is not None for v in out.values()):
            break
    return {c: bool(v) for c, v in out.items()}


def _ts_utc_sql(col: str, has_tz: bool) -> str:
    if has_tz:
        return f"timezone('UTC', {col})"
    return f"CAST({col} AS TIMESTAMP)"


def _build_bv_read_sql(parquet_paths: list[Path]) -> str:
    """Build normalized DuckDB SELECT over raw 28-col Bahn-Vorhersage Parquet files."""
    sample_p = parquet_paths[0]
    tz_map = _detect_bv_ts_tz(parquet_paths)
    schema = pq.ParquetFile(sample_p).schema_arrow
    col_names = set(schema.names)

    t_sched_sql = _ts_utc_sql("time_schedule", tz_map["time_schedule"])
    t_real_sql = _ts_utc_sql("time_real", tz_map["time_real"])
    upd_ts_sql = _ts_utc_sql("update_timestamp", tz_map["update_timestamp"])
    init_dep_sql = (
        _ts_utc_sql("initial_scheduled_departure", tz_map["initial_scheduled_departure"])
        if "initial_scheduled_departure" in col_names
        else "CAST(NULL AS TIMESTAMP)"
    )

    files_lit = ", ".join(f"'{p}'" for p in parquet_paths)
    msg_col = "message_codes" if "message_codes" in col_names else "CAST(NULL AS SMALLINT[])"
    plat_sched_col = "platform_id_schedule" if "platform_id_schedule" in col_names else "CAST(NULL AS BIGINT)"
    plat_real_col = "platform_id_real" if "platform_id_real" in col_names else "CAST(NULL AS BIGINT)"
    dwell_sched_col = "dwell_time_schedule" if "dwell_time_schedule" in col_names else "CAST(NULL AS INTEGER)"
    is_bh_col = "is_betriebshalt" if "is_betriebshalt" in col_names else "false"
    is_reg_col = "is_regional" if "is_regional" in col_names else "true"

    return f"""
    SELECT
        CAST(trip_id AS BIGINT) AS trip_id,
        {t_sched_sql} AS time_schedule_utc,
        {t_real_sql} AS time_real_utc,
        {upd_ts_sql} AS update_timestamp_utc,
        CAST(delay AS DOUBLE) AS delay_sec,
        CAST({dwell_sched_col} AS INTEGER) AS dwell_time_schedule,
        COALESCE(CAST(is_final AS BOOLEAN), false) AS is_final,
        CAST(is_arrival AS BOOLEAN) AS is_arrival,
        COALESCE(CAST(is_cancelled AS BOOLEAN), false) AS is_cancelled,
        COALESCE(CAST({is_reg_col} AS BOOLEAN), true) AS is_regional,
        COALESCE(TRIM(CAST(category AS VARCHAR)), '') AS category,
        COALESCE(TRIM(CAST(number AS VARCHAR)), '') AS number,
        COALESCE(TRIM(CAST(line AS VARCHAR)), '') AS line,
        COALESCE(TRIM(CAST(operator AS VARCHAR)), '') AS operator,
        CAST(stop_id AS BIGINT) AS stop_id,
        CAST({plat_sched_col} AS BIGINT) AS plat_sched,
        CAST({plat_real_col} AS BIGINT) AS plat_real,
        CAST(lat AS DOUBLE) AS lat,
        CAST(lon AS DOUBLE) AS lon,
        {init_dep_sql} AS init_sched_dep_utc,
        CAST(stop_sequence AS INTEGER) AS seq,
        list_filter(COALESCE(CAST({msg_col} AS SMALLINT[]), []::SMALLINT[]), lambda x: x IS NOT NULL AND x != 0) AS message_codes
    FROM read_parquet([{files_lit}], union_by_name=true)
    WHERE trip_id IS NOT NULL
      AND stop_id IS NOT NULL
      AND stop_sequence IS NOT NULL
      AND time_schedule IS NOT NULL
      AND update_timestamp IS NOT NULL
      AND is_arrival IS NOT NULL
      AND UPPER(TRIM(COALESCE(CAST(category AS VARCHAR), ''))) != 'BUS'
      AND NOT COALESCE(CAST({is_bh_col} AS BOOLEAN), false)
    """


def register_station_refs_v5(con: duckdb.DuckDBPyConnection) -> None:
    """Register static station coordinate & normalized station_key lookup from local ref files."""
    eva_info: dict[str, tuple[str, float | None, float | None]] = {}

    if MOBILITHEK_STATIONS.exists():
        rows = con.execute(
            f"""
            SELECT ltrim(CAST(eva AS VARCHAR), '0') AS eva_clean,
                   FIRST(name) AS sname,
                   FIRST(lat) AS lat,
                   FIRST(lon) AS lon
            FROM '{MOBILITHEK_STATIONS}'
            WHERE eva IS NOT NULL
            GROUP BY 1
            """
        ).fetchall()
        for eva_clean, sname, lat, lon in rows:
            if eva_clean:
                eva_info[eva_clean] = (
                    str(sname or ""),
                    float(lat) if lat is not None else None,
                    float(lon) if lon is not None else None,
                )

    if DB_STATIONS_2026_11.exists():
        rows = con.execute(
            f"""
            SELECT ltrim(CAST(eva AS VARCHAR), '0') AS eva_clean,
                   FIRST(name) AS sname,
                   FIRST(lat) AS lat,
                   FIRST(lon) AS lon
            FROM '{DB_STATIONS_2026_11}'
            WHERE eva IS NOT NULL
            GROUP BY 1
            """
        ).fetchall()
        for eva_clean, sname, lat, lon in rows:
            if not eva_clean:
                continue
            prev = eva_info.get(eva_clean)
            if prev is None:
                eva_info[eva_clean] = (
                    str(sname or ""),
                    float(lat) if lat is not None else None,
                    float(lon) if lon is not None else None,
                )
            else:
                n_s = prev[0] or str(sname or "")
                n_lat = prev[1] if prev[1] is not None else (float(lat) if lat is not None else None)
                n_lon = prev[2] if prev[2] is not None else (float(lon) if lon is not None else None)
                eva_info[eva_clean] = (n_s, n_lat, n_lon)

    if STATIONS_CSV.exists():
        # Note: in trainline-eu stations.csv, `db_id` and `uic` are distinct (DB API / EVA lookups
        # must use `db_id`, not `uic`). Prefer `db_id` first here as coordinate fallback only.
        rows = con.execute(
            f"""
            SELECT name, latitude, longitude, db_id, uic
            FROM read_csv('{STATIONS_CSV}', delim=';', header=true, ignore_errors=true)
            WHERE latitude IS NOT NULL AND longitude IS NOT NULL
              AND (db_id IS NOT NULL OR uic IS NOT NULL)
            """
        ).fetchall()
        for sname, lat_v, lon_v, db_id, uic in rows:
            for raw_k in (db_id, uic):
                key = str(raw_k or "").strip().lstrip("0")
                if key and key.startswith("80") and key not in eva_info:
                    eva_info[key] = (str(sname or "").strip(), float(lat_v), float(lon_v))

    ref_rows = []
    for eva_clean, (sname, lat, lon) in eva_info.items():
        sk = norm_station(sname) if sname else f"eva_{eva_clean}"
        if not sk:
            sk = f"eva_{eva_clean}"
        ref_rows.append((eva_clean, sk, sname or sk, lat, lon))

    if ref_rows:
        cols = list(zip(*ref_rows))
        eva_tbl = pa.table(
            {
                "eva_clean": pa.array(cols[0], type=pa.string()),
                "station_key": pa.array(cols[1], type=pa.string()),
                "canonical_name": pa.array(cols[2], type=pa.string()),
                "lat": pa.array(cols[3], type=pa.float64()),
                "lon": pa.array(cols[4], type=pa.float64()),
            }
        )
        con.register("_tmp_ref_eva", eva_tbl)
        con.execute("CREATE OR REPLACE TEMP TABLE ref_eva AS SELECT * FROM _tmp_ref_eva")
        con.unregister("_tmp_ref_eva")
    else:
        con.execute(
            "CREATE OR REPLACE TEMP TABLE ref_eva (eva_clean VARCHAR, station_key VARCHAR, canonical_name VARCHAR, lat DOUBLE, lon DOUBLE)"
        )


def _date_chunks_for_range(
    w_start: date,
    w_end: date,
    *,
    train_start: date,
    train_end: date,
    val_start: date,
    val_end: date,
    test_start: date,
    test_end: date,
    step_days: int = 5,
) -> list[tuple[date, date, str]]:
    """Split a date range into chronological chunks aligned cleanly to train / val / test split boundaries."""
    split_windows = [
        ("train_v5", train_start, train_end),
        ("val", val_start, val_end),
        ("test", test_start, test_end),
    ]
    out: list[tuple[date, date, str]] = []
    for sp_name, sp_s, sp_e in split_windows:
        lo = max(w_start, sp_s)
        hi = min(w_end, sp_e)
        if lo > hi:
            continue
        cur = lo
        while cur <= hi:
            c_end = min(hi, cur + timedelta(days=step_days - 1))
            out.append((cur, c_end, sp_name))
            cur = c_end + timedelta(days=1)
    return out


def _date_chunks_for_month(
    y: int,
    m: int,
    *,
    train_start: date,
    train_end: date,
    val_start: date,
    val_end: date,
    test_start: date,
    test_end: date,
    step_days: int = 10,
) -> list[tuple[date, date, str]]:
    """Split a month into chronological chunks aligned cleanly to train / val / test split boundaries."""
    m_start = date(y, m, 1)
    m_end = date(y + 1, 1, 1) - timedelta(days=1) if m == 12 else date(y, m + 1, 1) - timedelta(days=1)
    return _date_chunks_for_range(
        m_start,
        m_end,
        train_start=train_start,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        test_start=test_start,
        test_end=test_end,
        step_days=step_days,
    )


def _build_processing_windows(
    grouped_sources: dict[tuple[int, int], list[Any]],
    *,
    window_days: int = 5,
) -> list[tuple[date, date, list[Any], list[Any]]]:
    """Partition daily parquet inputs into bounded `window_days` windows (with month fallback)."""
    months_sorted = sorted(grouped_sources.keys())
    daily_items: list[tuple[date, str, Any]] = []
    all_daily = window_days > 0
    for ym in months_sorted:
        for src in grouped_sources[ym]:
            src_name = src.name if isinstance(src, tarfile.TarInfo) else str(src)
            d = _parse_year_month_day(src_name)
            if d is None:
                all_daily = False
                break
            daily_items.append((d, src_name, src))
        if not all_daily:
            break

    if not all_daily or not daily_items:
        windows: list[tuple[date, date, list[Any], list[Any]]] = []
        for idx, ym in enumerate(months_sorted):
            y, m = ym
            w_start = date(y, m, 1)
            w_end = date(y + 1, 1, 1) - timedelta(days=1) if m == 12 else date(y, m + 1, 1) - timedelta(days=1)
            next_srcs = list(grouped_sources[months_sorted[idx + 1]][:2]) if idx + 1 < len(months_sorted) else []
            windows.append((w_start, w_end, list(grouped_sources[ym]), next_srcs))
        return windows

    daily_items.sort(key=lambda item: (item[0], item[1]))
    windows = []
    n_items = len(daily_items)
    pos = 0
    while pos < n_items:
        w_start = daily_items[pos][0]
        w_end = min(daily_items[-1][0], w_start + timedelta(days=window_days - 1))
        curr_srcs: list[Any] = []
        while pos < n_items and daily_items[pos][0] <= w_end:
            curr_srcs.append(daily_items[pos][2])
            pos += 1
        # Next up to 2 days (within 3 days of w_end) cover +8h overnight arrivals safely
        next_srcs: list[Any] = []
        if pos < n_items:
            look_hi = w_end + timedelta(days=3)
            for j in range(pos, min(n_items, pos + 4)):
                if daily_items[j][0] <= look_hi and len(next_srcs) < 2:
                    next_srcs.append(daily_items[j][2])
        windows.append((w_start, w_end, curr_srcs, next_srcs))
    return windows


def _build_running_prior_tables(
    con: duckdb.DuckDBPyConnection,
    cutoff_date: date,
    *,
    force_neutral: bool = False,
) -> None:
    """Create strictly causal historical priors (ref_hist_priors, hist_cat_prior) using only dates < cutoff_date."""
    if force_neutral:
        has_rows = 0
    else:
        has_rows = con.execute(
            f"SELECT COUNT(*) FROM _running_prior_agg WHERE service_date < DATE '{cutoff_date.isoformat()}'"
        ).fetchone()[0]

    if has_rows == 0:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE hist_cat_prior AS
            SELECT cat AS train_cat,
                   CAST(3.0 AS FLOAT) AS cat_mean_delay,
                   CAST(0.15 AS FLOAT) AS cat_gt6_rate,
                   CAST(0.02 AS FLOAT) AS cat_cancel_rate
            FROM (VALUES ('ICE'), ('IC'), ('RE'), ('RB'), ('S')) t(cat)
            """
        )
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE ref_hist_priors (
                station_key VARCHAR, train_cat VARCHAR,
                hist_sep_mean_delay FLOAT, hist_sep_gt6_rate FLOAT, hist_sep_cancel_rate FLOAT
            )
            """
        )
        return

    # Use rolling 35 days strictly < cutoff_date (or all available train days < cutoff_date)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE hist_cat_prior AS
        WITH agg AS (
            SELECT
                train_cat,
                SUM(sum_delay) AS sum_d,
                SUM(n_noncan) AS n_nc,
                SUM(n_gt6) AS n_g6,
                SUM(n_can) AS n_c,
                SUM(n_tot) AS n_t
            FROM _running_prior_agg
            WHERE service_date < DATE '{cutoff_date.isoformat()}'
              AND service_date >= DATE '{cutoff_date.isoformat()}' - INTERVAL '35 days'
            GROUP BY 1
        ),
        fb(train_cat, cat_mean_delay, cat_gt6_rate, cat_cancel_rate) AS (
            VALUES
                ('ICE', 4.5::FLOAT, 0.25::FLOAT, 0.03::FLOAT),
                ('IC',  4.0::FLOAT, 0.22::FLOAT, 0.03::FLOAT),
                ('RE',  1.8::FLOAT, 0.10::FLOAT, 0.02::FLOAT),
                ('RB',  1.5::FLOAT, 0.08::FLOAT, 0.02::FLOAT),
                ('S',   1.2::FLOAT, 0.06::FLOAT, 0.02::FLOAT)
        )
        SELECT
            fb.train_cat,
            CAST(COALESCE(CASE WHEN a.n_nc > 0 THEN a.sum_d / a.n_nc END, fb.cat_mean_delay) AS FLOAT) AS cat_mean_delay,
            CAST(COALESCE(CASE WHEN a.n_nc > 0 THEN CAST(a.n_g6 AS DOUBLE) / a.n_nc END, fb.cat_gt6_rate) AS FLOAT) AS cat_gt6_rate,
            CAST(COALESCE(CASE WHEN a.n_t > 0 THEN CAST(a.n_c AS DOUBLE) / a.n_t END, fb.cat_cancel_rate) AS FLOAT) AS cat_cancel_rate
        FROM fb
        LEFT JOIN agg a ON fb.train_cat = a.train_cat
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ref_hist_priors AS
        WITH st AS (
            SELECT
                station_key,
                train_cat,
                SUM(n_tot) AS n_tot,
                SUM(n_noncan) AS n_noncan,
                SUM(sum_delay) AS sum_delay,
                SUM(n_gt6) AS n_gt6,
                SUM(n_can) AS n_can
            FROM _running_prior_agg
            WHERE service_date < DATE '{cutoff_date.isoformat()}'
              AND service_date >= DATE '{cutoff_date.isoformat()}' - INTERVAL '35 days'
            GROUP BY 1, 2
        )
        SELECT
            st.station_key,
            st.train_cat,
            CAST((CASE WHEN st.n_noncan > 0 THEN st.sum_delay ELSE 0.0 END + 20.0 * c.cat_mean_delay) / (st.n_noncan + 20.0) AS FLOAT) AS hist_sep_mean_delay,
            CAST((st.n_gt6 + 20.0 * c.cat_gt6_rate) / (st.n_noncan + 20.0) AS FLOAT) AS hist_sep_gt6_rate,
            CAST((st.n_can + 20.0 * c.cat_cancel_rate) / (st.n_tot + 20.0) AS FLOAT) AS hist_sep_cancel_rate
        FROM st
        JOIN hist_cat_prior c ON st.train_cat = c.train_cat
        """
    )


def _finalize_eb_model_v5(
    con: duckdb.DuckDBPyConnection,
    eb_events_path: Path,
    eb_pairs_path: Path,
    out_json_path: Path,
    *,
    train_start: str,
    train_end: str,
) -> dict[str, Any]:
    """Fit hierarchical EB PMFs & recovery slopes strictly from train final stops."""
    t0 = time.time()

    def fetch_agg(group_cols: list[str]) -> dict[tuple, tuple[float, np.ndarray, float]]:
        cols_sel = ", ".join(group_cols)
        grp = ", ".join(str(i + 1) for i in range(len(group_cols)))
        bin_cols = ", ".join(f"SUM(CASE WHEN canceled = 0 AND bin = {b} THEN cnt ELSE 0 END)" for b in range(15))
        sql = f"""
            SELECT {cols_sel + ',' if cols_sel else ''}
                   SUM(cnt) AS n_tot,
                   SUM(CASE WHEN canceled = 1 THEN cnt ELSE 0 END) AS n_can,
                   {bin_cols}
            FROM '{eb_events_path}'
            {f'GROUP BY {grp}' if grp else ''}
        """
        out: dict[tuple, tuple[float, np.ndarray, float]] = {}
        for row in con.execute(sql).fetchall():
            k = tuple(row[: len(group_cols)])
            n_tot = float(row[len(group_cols)] or 0.0)
            n_can = float(row[len(group_cols) + 1] or 0.0)
            counts = np.array([float(x or 0.0) for x in row[len(group_cols) + 2 :]], dtype=np.float64)
            out[k] = (n_tot, counts, n_can)
        return out

    def shrink(
        n_tot: float, counts: np.ndarray, n_can: float, parent_pmf: np.ndarray, parent_can: float, m: float
    ) -> tuple[np.ndarray, float]:
        n_noncan = counts.sum()
        emp_can = n_can / n_tot if n_tot > 0 else parent_can
        p_can = (n_tot * emp_can + m * parent_can) / (n_tot + m) if (n_tot + m) > 0 else parent_can
        if n_noncan > 0:
            emp_pmf = counts / n_noncan
            pmf = (n_noncan * emp_pmf + m * parent_pmf) / (n_noncan + m)
        else:
            pmf = parent_pmf.copy()
        s = float(pmf.sum())
        pmf = pmf / s if s > 0 else parent_pmf.copy()
        return pmf, float(p_can)

    stats = con.execute(
        f"SELECT COALESCE(SUM(cnt), 0), MIN(min_d), MAX(max_d) FROM '{eb_events_path}'"
    ).fetchone()
    n_events = int(stats[0] or 0)
    min_d = str(stats[1] or train_start)
    max_d = str(stats[2] or train_end)
    assert max_d <= train_end, f"EB v5 date leak: max_d={max_d} > train_end={train_end}"

    bin_centers = list(BIN_DEFAULT_CENTERS)
    if n_events > 0:
        centers_rows = con.execute(
            f"""
            SELECT bin, SUM(sum_delay_clamped) / NULLIF(SUM(cnt), 0)
            FROM '{eb_events_path}'
            WHERE canceled = 0
            GROUP BY 1 ORDER BY 1
            """
        ).fetchall()
        for b, avg_d in centers_rows:
            if avg_d is not None:
                bin_centers[int(b)] = round(float(avg_d), 3)

    g_agg = fetch_agg([])
    if () in g_agg and g_agg[()][0] > 0:
        g_tot, g_cnt, g_can = g_agg[()]
        g_sum = float(g_cnt.sum())
        global_pmf = g_cnt / g_sum if g_sum > 0 else np.eye(1, 15, 0, dtype=np.float64)[0]
        global_can = g_can / g_tot
    else:
        global_pmf = np.array([0.55, 0.18, 0.10, 0.06, 0.04, 0.03, 0.02, 0.01, 0.005, 0.003, 0.001, 0.0005, 0.0003, 0.0001, 0.0001], dtype=np.float64)
        global_pmf /= global_pmf.sum()
        global_can = 0.02

    cat_probs: dict[str, tuple[np.ndarray, float]] = {}
    if n_events > 0:
        for (cat,), (n, cnt, n_can) in fetch_agg(["cat"]).items():
            cat_probs[cat] = shrink(n, cnt, n_can, global_pmf, global_can, M_CAT)
    for cat in ("ICE", "IC", "RE", "RB", "S"):
        cat_probs.setdefault(cat, (global_pmf.copy(), global_can))

    cat_tod_probs: dict[tuple, tuple[np.ndarray, float]] = {}
    cat_prog_probs: dict[tuple, tuple[np.ndarray, float]] = {}
    station_cat_probs: dict[tuple, tuple[np.ndarray, float]] = {}
    station_cat_tod_probs: dict[tuple, tuple[np.ndarray, float]] = {}
    line_station_probs: dict[tuple, tuple[np.ndarray, float]] = {}

    if n_events > 0:
        for (cat, tod, wknd), (n, cnt, n_can) in fetch_agg(["cat", "tod", "is_wknd"]).items():
            p_pmf, p_can = cat_probs[cat]
            cat_tod_probs[(cat, int(tod), int(wknd))] = shrink(n, cnt, n_can, p_pmf, p_can, M_CAT_TOD)

        for (cat, tod, prog), (n, cnt, n_can) in fetch_agg(["cat", "tod", "prog"]).items():
            p_pmf, p_can = cat_probs[cat]
            cat_prog_probs[(cat, int(tod), int(prog))] = shrink(n, cnt, n_can, p_pmf, p_can, M_CAT_PROG)

        for (sk, cat), (n, cnt, n_can) in fetch_agg(["station_key", "cat"]).items():
            if n < 5:
                continue
            p_pmf, p_can = cat_probs[cat]
            station_cat_probs[(sk, cat)] = shrink(n, cnt, n_can, p_pmf, p_can, M_STATION_CAT)

        for (sk, cat, tod), (n, cnt, n_can) in fetch_agg(["station_key", "cat", "tod"]).items():
            if n < 10 or (sk, cat) not in station_cat_probs:
                continue
            p_pmf, p_can = station_cat_probs[(sk, cat)]
            station_cat_tod_probs[(sk, cat, int(tod))] = shrink(n, cnt, n_can, p_pmf, p_can, M_STATION_CAT_TOD)

        for (sk, cat, line), (n, cnt, n_can) in fetch_agg(["station_key", "cat", "line_clean"]).items():
            if not line or n < 20 or (sk, cat) not in station_cat_probs:
                continue
            p_pmf, p_can = station_cat_probs[(sk, cat)]
            line_station_probs[(sk, cat, line)] = shrink(n, cnt, n_can, p_pmf, p_can, M_LINE_STATION)

    prog_mult: dict[str, float] = {}
    centers_arr = np.array(bin_centers, dtype=np.float64)
    for cat in cat_probs:
        c_mean = float(np.dot(cat_probs[cat][0], centers_arr))
        for p in range(4):
            p_vals = [
                float(np.dot(cat_prog_probs[(cat, t, p)][0], centers_arr))
                for t in range(5)
                if (cat, t, p) in cat_prog_probs
            ]
            prog_mult[f"{cat}|{p}"] = round((sum(p_vals) / len(p_vals)) / max(0.5, c_mean) if p_vals else 1.0, 4)

    cat_avg_rec: dict[str, float] = {c: 0.0 for c in ("ICE", "IC", "RE", "RB", "S")}
    line_avg_rec: dict[str, float] = {}
    if eb_pairs_path.exists() and pq.ParquetFile(eb_pairs_path).metadata.num_rows > 0:
        cat_rec_rows = con.execute(
            f"""
            SELECT cat, SUM(sum_rec) / NULLIF(SUM(n_late), 0)
            FROM '{eb_pairs_path}'
            GROUP BY 1
            """
        ).fetchall()
        for cat, avg_r in cat_rec_rows:
            if avg_r is not None:
                cat_avg_rec[str(cat)] = round(float(avg_r), 5)

        line_rec_rows = con.execute(
            f"""
            SELECT cat, line_clean, SUM(n_late) AS n_l, SUM(sum_rec) / NULLIF(SUM(n_late), 0) AS emp_r
            FROM '{eb_pairs_path}'
            WHERE line_clean != ''
            GROUP BY 1, 2
            HAVING SUM(n_late) >= 20
            """
        ).fetchall()
        for cat, line_clean, n_late, emp_r in line_rec_rows:
            if emp_r is None:
                continue
            c_rec = cat_avg_rec.get(str(cat), 0.0)
            shrunk = (float(n_late) * float(emp_r) + M_LINE_RECOVERY * c_rec) / (float(n_late) + M_LINE_RECOVERY)
            line_avg_rec[f"{cat}|{line_clean}"] = round(shrunk, 5)

    def encode(pmf: np.ndarray, p_can: float) -> dict[str, Any]:
        return {"pmf": [round(float(x), 6) for x in pmf], "p_cancel": round(float(p_can), 5)}

    payload = {
        "meta": {
            "source": f"causal_bv_v5_{min_d}_to_{max_d}",
            "n_events": n_events,
            "min_date": min_d,
            "max_date": max_d,
            "bin_upper": BIN_UPPER,
            "bin_centers": bin_centers,
            "n_line_recovery": len(line_avg_rec),
        },
        "global": encode(global_pmf, global_can),
        "cat": {k: encode(*v) for k, v in cat_probs.items()},
        "cat_tod": {f"{k[0]}|{k[1]}|{k[2]}": encode(*v) for k, v in cat_tod_probs.items()},
        "cat_prog": {f"{k[0]}|{k[1]}|{k[2]}": encode(*v) for k, v in cat_prog_probs.items()},
        "station_cat": {f"{k[0]}|{k[1]}": encode(*v) for k, v in station_cat_probs.items()},
        "station_cat_tod": {f"{k[0]}|{k[1]}|{k[2]}": encode(*v) for k, v in station_cat_tod_probs.items()},
        "line_station": {f"{k[0]}|{k[1]}|{k[2]}": encode(*v) for k, v in line_station_probs.items()},
        "prog_mult": prog_mult,
        "cat_avg_recovery_per_stop": cat_avg_rec,
        "line_avg_recovery_per_stop": line_avg_rec,
    }
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with out_json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
    print(
        f"[poc_eb_v5] Fitted {n_events:,} causal train stops, {len(line_station_probs):,} line_station, "
        f"{len(line_avg_rec):,} line recovery slopes -> {out_json_path.name} in {time.time() - t0:.2f}s.",
        flush=True,
    )
    return payload


def _extract_tar_members(
    tar_path: Path,
    members: list[tarfile.TarInfo],
    dest_dir: Path,
) -> list[Path]:
    """Safely extract selected tar members into dest_dir and return local Paths."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_paths: list[Path] = []
    with tarfile.open(tar_path, mode="r:*") as tf:
        for idx, mem in enumerate(members):
            target = dest_dir / f"{idx:04d}_{Path(mem.name).name}"
            src = tf.extractfile(mem)
            if src is None:
                continue
            with src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            out_paths.append(target)
    return out_paths


def _build_transfers_test_v5(
    con: duckdb.DuckDBPyConnection,
    stops_final_path: Path,
    test_updates_path: Path,
    out_path: Path,
    *,
    test_start: str,
    test_end: str,
    is_smoke: bool = False,
) -> int:
    """Build real feasible transfer pairs (sched_buffer_min 2..45m, same stop_id) in test window."""
    t0 = time.time()
    hub_keys = sorted({norm_station(h) for h in MAJOR_HUBS})
    hub_sql = ", ".join(f"'{k}'" for k in hub_keys)

    if not stops_final_path.exists() or pq.ParquetFile(stops_final_path).metadata.num_rows == 0:
        raise RuntimeError("Missing final stops table for transfers_test")

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tr_rail AS
        SELECT *
        FROM '{stops_final_path}'
        WHERE (
            arr_plan_local >= TIMESTAMP '{test_start} 00:00:00' - INTERVAL '36 hours'
            AND arr_plan_local <= TIMESTAMP '{test_end} 23:59:59' + INTERVAL '6 hours'
        ) OR (
            dep_plan_local >= TIMESTAMP '{test_start} 00:00:00' - INTERVAL '36 hours'
            AND dep_plan_local <= TIMESTAMP '{test_end} 23:59:59' + INTERVAL '6 hours'
        )
        """
    )

    # Check if MAJOR_HUBS has sufficient arrivals; fall back to any shared stop_id in smoke/synthetic runs
    n_major = con.execute(
        f"""
        SELECT COUNT(*) FROM _tr_rail
        WHERE station_key IN ({hub_sql})
          AND arr_plan_local BETWEEN TIMESTAMP '{test_start} 00:00:00' AND TIMESTAMP '{test_end} 23:59:59'
          AND arr_plan_utc IS NOT NULL
        """
    ).fetchone()[0]
    hub_filter = f"station_key IN ({hub_sql})" if (not is_smoke and n_major >= 100) else "TRUE"
    cat_filter = (
        "(a.train_cat IN ('ICE', 'IC') OR (a.train_cat IN ('RE', 'RB', 'S') AND abs(hash(a.id)) % 10 < 3))"
        if not is_smoke
        else "TRUE"
    )
    cap_per_arr = 2 if not is_smoke else 4

    has_upd = test_updates_path.exists() and pq.ParquetFile(test_updates_path).metadata.num_rows > 0
    if has_upd:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _tr_chg AS
            SELECT id, is_arrival, update_timestamp_utc AS ris_ts_utc,
                   d_ris, is_cancelled, plat_changed
            FROM '{test_updates_path}'
            WHERE update_timestamp_utc >= timezone('UTC', timezone('Europe/Berlin', TIMESTAMP '{test_start} 00:00:00')) - INTERVAL '48 hours'
              AND update_timestamp_utc <= timezone('UTC', timezone('Europe/Berlin', TIMESTAMP '{test_end} 23:59:59'))
            """
        )
    else:
        con.execute(
            "CREATE OR REPLACE TEMP TABLE _tr_chg (id VARCHAR, is_arrival BOOLEAN, ris_ts_utc TIMESTAMP, d_ris DOUBLE, is_cancelled BOOLEAN, plat_changed TINYINT)"
        )

    rel = con.sql(
        f"""
        WITH arr_hub AS (
            SELECT * FROM _tr_rail
            WHERE {hub_filter}
              AND arr_plan_local BETWEEN TIMESTAMP '{test_start} 00:00:00' AND TIMESTAMP '{test_end} 23:59:59'
              AND arr_plan_utc IS NOT NULL
        ),
        dep_hub AS (
            SELECT * FROM _tr_rail
            WHERE {hub_filter}
              AND dep_plan_local BETWEEN TIMESTAMP '{test_start} 00:00:00' AND TIMESTAMP '{test_end} 23:59:59' + INTERVAL '1 hour'
              AND dep_plan_utc IS NOT NULL
        ),
        paired_raw AS (
            SELECT
                a.id AS id_A, a.rid AS rid_A, a.seq AS seq_A,
                a.station_key AS hub_station_key, a.station_name AS hub_station_name,
                a.eva_clean AS eva_A, a.lat AS hub_lat, a.lon AS hub_lon,
                a.train_type AS train_type_A, a.train_cat AS train_cat_A, a.line_clean AS line_A, a.train_number AS train_number_A,
                a.arr_plan_local AS t_sched_arr_A_local, a.arr_plan_utc AS t_sched_arr_A_utc,
                a.arr_act_utc AS t_actual_arr_A_utc, a.arr_canceled AS y_canceled_A,
                d.id AS id_B, d.rid AS rid_B, d.seq AS seq_B, d.eva_clean AS eva_B,
                d.train_type AS train_type_B, d.train_cat AS train_cat_B, d.line_clean AS line_B, d.train_number AS train_number_B,
                d.dep_plan_local AS t_sched_dep_B_local, d.dep_plan_utc AS t_sched_dep_B_utc,
                d.dep_act_utc AS t_actual_dep_B_utc, d.dep_canceled AS y_canceled_B,
                CAST(EXTRACT(EPOCH FROM (d.dep_plan_utc - a.arr_plan_utc)) / 60.0 AS FLOAT) AS sched_buffer_min,
                ROW_NUMBER() OVER (PARTITION BY a.id ORDER BY abs(hash(a.id || '#' || d.id))) AS dep_rn
            FROM arr_hub a
            JOIN dep_hub d
              ON a.eva_clean = d.eva_clean
             AND a.rid != d.rid
             AND d.dep_plan_utc BETWEEN a.arr_plan_utc + INTERVAL '2 minutes' AND a.arr_plan_utc + INTERVAL '45 minutes'
            WHERE {cat_filter}
        ),
        paired AS (
            SELECT * FROM paired_raw WHERE dep_rn <= {cap_per_arr}
        ),
        horizons AS (
            SELECT UNNEST([15, 45, 90, 180]) AS horizon_min
        ),
        cutoffs AS (
            SELECT
                p.*,
                h.horizon_min,
                p.t_sched_arr_A_utc - (h.horizon_min * INTERVAL '1 minute') AS t_now_utc,
                p.t_sched_arr_A_local - (h.horizon_min * INTERVAL '1 minute') AS t_now_local,
                CAST(p.t_sched_arr_A_local AS DATE) AS service_date
            FROM paired p
            CROSS JOIN horizons h
            WHERE p.t_sched_arr_A_local - (h.horizon_min * INTERVAL '1 minute') >= TIMESTAMP '{test_start} 00:00:00'
        ),
        uniq_legs AS (
            SELECT DISTINCT id_A AS id, rid_A AS rid, seq_A AS seq, t_now_utc, true AS is_arr FROM cutoffs
            UNION
            SELECT DISTINCT id_B AS id, rid_B AS rid, seq_B AS seq, t_now_utc, false AS is_arr FROM cutoffs
        ),
        uniq_up_legs AS (
            SELECT DISTINCT id, rid, seq, t_now_utc FROM uniq_legs
        ),
        leg_ris AS (
            SELECT
                u.id, u.t_now_utc, u.is_arr,
                ch.ris_ts_utc, ch.d_ris, ch.is_cancelled, ch.plat_changed
            FROM uniq_legs u
            ASOF LEFT JOIN _tr_chg ch
              ON u.id = ch.id AND u.is_arr = ch.is_arrival AND u.t_now_utc >= ch.ris_ts_utc
        ),
        leg_up_raw AS (
            SELECT
                u.id, u.t_now_utc, s.seq AS u_seq,
                CASE WHEN NOT s.dep_canceled AND s.dep_plan_utc IS NOT NULL AND s.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                          AND (s.dep_final_update_ts_utc IS NULL OR s.dep_final_update_ts_utc <= u.t_now_utc)
                          THEN s.dep_act_utc
                     WHEN NOT s.arr_canceled AND s.arr_plan_utc IS NOT NULL AND s.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                          AND (s.arr_final_update_ts_utc IS NULL OR s.arr_final_update_ts_utc <= u.t_now_utc)
                          THEN s.arr_act_utc END AS obs_ts,
                CASE WHEN NOT s.dep_canceled AND s.dep_plan_utc IS NOT NULL AND s.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                          AND (s.dep_final_update_ts_utc IS NULL OR s.dep_final_update_ts_utc <= u.t_now_utc)
                          THEN EXTRACT(EPOCH FROM (s.dep_act_utc - s.dep_plan_utc)) / 60.0
                     WHEN NOT s.arr_canceled AND s.arr_plan_utc IS NOT NULL AND s.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                          AND (s.arr_final_update_ts_utc IS NULL OR s.arr_final_update_ts_utc <= u.t_now_utc)
                          THEN EXTRACT(EPOCH FROM (s.arr_act_utc - s.arr_plan_utc)) / 60.0 END AS obs_d
            FROM uniq_up_legs u
            JOIN _tr_rail s
              ON u.rid = s.rid
             AND s.seq < u.seq
             AND LEAST(COALESCE(s.arr_act_utc, s.dep_act_utc), COALESCE(s.dep_act_utc, s.arr_act_utc)) <= u.t_now_utc - INTERVAL '90 seconds'
        ),
        leg_up AS (
            SELECT
                id, t_now_utc,
                CAST(COUNT(*) AS SMALLINT) AS elapsed_stops,
                MAX(obs_ts) AS t_obs_max_utc,
                ARG_MAX(obs_d, {{'ts': obs_ts, 'seq': u_seq}}) AS d_obs_upstream,
                ARG_MIN(obs_d, {{'ts': obs_ts, 'seq': u_seq}}) AS d_obs_first,
                MIN(obs_ts) AS t_obs_first_utc
            FROM leg_up_raw
            WHERE obs_ts IS NOT NULL
            GROUP BY 1, 2
        ),
        leg_feats AS (
            SELECT
                r.id, r.t_now_utc, r.is_arr,
                r.ris_ts_utc,
                CAST(CASE WHEN r.ris_ts_utc IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_ris_snapshot,
                CAST(CASE WHEN r.ris_ts_utc IS NOT NULL THEN GREATEST(0.0, EXTRACT(EPOCH FROM (r.t_now_utc - r.ris_ts_utc)) / 60.0) ELSE NULL END AS FLOAT) AS ris_age_min,
                CAST(COALESCE(r.d_ris, 0.0) AS FLOAT) AS d_ris,
                CAST(CASE WHEN COALESCE(r.is_cancelled, false) THEN 1 ELSE 0 END AS TINYINT) AS is_canceled_ris,
                CAST(COALESCE(r.plat_changed, 0) AS TINYINT) AS is_platform_changed,
                CAST(CASE WHEN u.id IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_obs_upstream,
                u.t_obs_max_utc,
                CAST(u.d_obs_upstream AS FLOAT) AS d_obs_upstream,
                CAST(CASE WHEN u.id IS NOT NULL AND u.t_obs_max_utc > u.t_obs_first_utc
                           AND EXTRACT(EPOCH FROM (u.t_obs_max_utc - u.t_obs_first_utc)) / 60.0 >= 5.0
                          THEN (u.d_obs_upstream - u.d_obs_first) / (EXTRACT(EPOCH FROM (u.t_obs_max_utc - u.t_obs_first_utc)) / 60.0)
                          ELSE 0.0 END AS FLOAT) AS v_delay,
                CAST(COALESCE(u.elapsed_stops, 0) AS SMALLINT) AS elapsed_stops
            FROM leg_ris r
            LEFT JOIN leg_up u ON r.id = u.id AND r.t_now_utc = u.t_now_utc
        ),
        final AS (
            SELECT
                c.id_A, c.id_B,
                c.rid_A AS ride_instance_id_A,
                c.rid_B AS ride_instance_id_B,
                c.service_date,
                c.hub_station_key,
                c.hub_station_name,
                c.eva_A,
                c.eva_B,
                c.hub_lat,
                c.hub_lon,
                c.train_type_A, c.train_cat_A, c.line_A, c.train_number_A, c.seq_A,
                c.train_type_B, c.train_cat_B, c.line_B, c.train_number_B, c.seq_B,
                CAST(c.horizon_min AS INTEGER) AS horizon_min,
                CAST(c.horizon_min AS VARCHAR) || 'm' AS horizon_bucket,
                c.t_now_utc,
                c.t_now_local,
                c.t_sched_arr_A_utc,
                c.t_sched_dep_B_utc,
                c.sched_buffer_min,
                CAST(6.0 AS FLOAT) AS min_transfer_min,
                CAST({tod_sql('c.t_sched_arr_A_local')} AS TINYINT) AS tod_bucket,
                CAST(CASE WHEN EXTRACT(ISODOW FROM c.t_sched_arr_A_local) >= 6 THEN 1 ELSE 0 END AS TINYINT) AS is_weekend,
                fa.has_ris_snapshot AS has_ris_snapshot_A,
                fa.ris_ts_utc AS ris_snapshot_ts_A_utc,
                fa.ris_age_min AS ris_age_min_A,
                fa.d_ris AS d_ris_A,
                fa.is_canceled_ris AS is_canceled_ris_A,
                fa.is_platform_changed AS is_platform_changed_A,
                fa.has_obs_upstream AS has_obs_upstream_A,
                fa.t_obs_max_utc AS t_obs_max_A_utc,
                fa.d_obs_upstream AS d_obs_upstream_A,
                fa.v_delay AS v_delay_A,
                fa.elapsed_stops AS elapsed_stops_A,
                fb.has_ris_snapshot AS has_ris_snapshot_B,
                fb.ris_ts_utc AS ris_snapshot_ts_B_utc,
                fb.ris_age_min AS ris_age_min_B,
                fb.d_ris AS d_ris_B,
                fb.is_canceled_ris AS is_canceled_ris_B,
                fb.is_platform_changed AS is_platform_changed_B,
                fb.has_obs_upstream AS has_obs_upstream_B,
                fb.t_obs_max_utc AS t_obs_max_B_utc,
                fb.d_obs_upstream AS d_obs_upstream_B,
                fb.v_delay AS v_delay_B,
                fb.elapsed_stops AS elapsed_stops_B,
                CAST(CASE WHEN fa.is_canceled_ris = 0 AND fb.is_canceled_ris = 0
                           AND (c.sched_buffer_min + fb.d_ris - fa.d_ris) >= 6.0
                          THEN 1 ELSE 0 END AS TINYINT) AS ris_pred_caught,
                CAST(CASE WHEN NOT c.y_canceled_A
                          THEN EXTRACT(EPOCH FROM (c.t_actual_arr_A_utc - c.t_sched_arr_A_utc)) / 60.0 ELSE NULL END AS FLOAT) AS y_arr_delay_A,
                CAST(c.y_canceled_A AS TINYINT) AS y_canceled_A,
                CAST(CASE WHEN NOT c.y_canceled_B
                          THEN EXTRACT(EPOCH FROM (c.t_actual_dep_B_utc - c.t_sched_dep_B_utc)) / 60.0 ELSE NULL END AS FLOAT) AS y_dep_delay_B,
                CAST(c.y_canceled_B AS TINYINT) AS y_canceled_B,
                CAST(CASE WHEN NOT c.y_canceled_A AND NOT c.y_canceled_B
                          THEN EXTRACT(EPOCH FROM (c.t_actual_dep_B_utc - c.t_actual_arr_A_utc)) / 60.0 ELSE NULL END AS FLOAT) AS actual_transfer_margin_min,
                CAST(CASE WHEN NOT c.y_canceled_A AND NOT c.y_canceled_B
                           AND EXTRACT(EPOCH FROM (c.t_actual_dep_B_utc - c.t_actual_arr_A_utc)) / 60.0 >= 6.0
                          THEN 1 ELSE 0 END AS TINYINT) AS caught
            FROM cutoffs c
            JOIN leg_feats fa ON c.id_A = fa.id AND c.t_now_utc = fa.t_now_utc AND fa.is_arr = true
            JOIN leg_feats fb ON c.id_B = fb.id AND c.t_now_utc = fb.t_now_utc AND fb.is_arr = false
        )
        SELECT * FROM final
        {"LIMIT 400000" if not is_smoke else ""}
        """
    )

    reader = rel.to_arrow_reader(batch_size=100_000)
    writer = None
    total = 0
    for batch in reader:
        if writer is None:
            writer = pq.ParquetWriter(out_path, batch.schema, compression="zstd", compression_level=3)
        writer.write_batch(batch)
        total += batch.num_rows
    if writer is not None:
        writer.close()
    else:
        empty_tbl = rel.to_arrow_table()
        pq.write_table(empty_tbl, out_path, compression="zstd", compression_level=3)

    con.execute("DROP TABLE IF EXISTS _tr_rail")
    con.execute("DROP TABLE IF EXISTS _tr_chg")
    print(f"[transfers_test] Completed {total:,} rows in {time.time() - t0:.2f}s", flush=True)
    return total


def _build_sample_routes_test_v5(
    con: duckdb.DuckDBPyConnection,
    stops_final_path: Path,
    test_updates_path: Path,
    out_path: Path,
    *,
    test_start: str,
    test_end: str,
    is_smoke: bool = False,
) -> int:
    """Build concrete historical 1-leg & multi-leg itineraries in test window with exact causal t_now."""
    t0 = time.time()
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _sr_rail AS
        SELECT *
        FROM '{stops_final_path}'
        WHERE (
            arr_plan_local >= TIMESTAMP '{test_start} 00:00:00' - INTERVAL '36 hours'
            AND arr_plan_local <= TIMESTAMP '{test_end} 23:59:59' + INTERVAL '6 hours'
        ) OR (
            dep_plan_local >= TIMESTAMP '{test_start} 00:00:00' - INTERVAL '36 hours'
            AND dep_plan_local <= TIMESTAMP '{test_end} 23:59:59' + INTERVAL '6 hours'
        )
        """
    )

    has_upd = test_updates_path.exists() and pq.ParquetFile(test_updates_path).metadata.num_rows > 0
    if has_upd:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _sr_chg AS
            SELECT id, is_arrival, update_timestamp_utc AS ris_ts_utc, d_ris, is_cancelled
            FROM '{test_updates_path}'
            WHERE update_timestamp_utc >= timezone('UTC', timezone('Europe/Berlin', TIMESTAMP '{test_start} 00:00:00')) - INTERVAL '48 hours'
              AND update_timestamp_utc <= timezone('UTC', timezone('Europe/Berlin', TIMESTAMP '{test_end} 23:59:59'))
            """
        )
    else:
        con.execute(
            "CREATE OR REPLACE TEMP TABLE _sr_chg (id VARCHAR, is_arrival BOOLEAN, ris_ts_utc TIMESTAMP, d_ris DOUBLE, is_cancelled BOOLEAN)"
        )

    sr_cols = {row[1] for row in con.execute("PRAGMA table_info('_sr_rail')").fetchall()}
    has_station_name = "station_name" in sr_cols
    station_key_lookup: dict[str, set[str]] = {}
    if has_station_name:
        for s_key, s_name in con.execute(
            "SELECT DISTINCT station_key, station_name FROM _sr_rail WHERE station_key IS NOT NULL"
        ).fetchall():
            if s_name:
                station_key_lookup.setdefault(norm_station(s_name), set()).add(s_key)

    def _spec_station_keys(raw_name: str) -> list[str]:
        nk = norm_station(raw_name)
        keys = {nk} | station_key_lookup.get(nk, set())
        return sorted(k for k in keys if k)

    def _sql_in(keys: list[str]) -> str:
        return ", ".join("'" + k.replace("'", "''") + "'" for k in keys)

    test_start_dt = datetime.fromisoformat(f"{test_start} 00:00:00")
    all_itins: list[tuple[Any, ...]] = []

    for spec_idx, spec in enumerate(SAMPLE_ROUTE_SPECS):
        corridor_name = spec["corridor_name"]
        legs = spec["legs"]
        cats = spec["cats"]
        min_tr = float(spec["min_transfer_min"])

        if len(legs) == 1:
            o_keys = _spec_station_keys(legs[0][0])
            d_keys = _spec_station_keys(legs[0][1])
            if not o_keys or not d_keys:
                continue
            o_in = _sql_in(o_keys)
            d_in = _sql_in(d_keys)
            cat_filter = ""
            if cats[0]:
                cat_list = ", ".join(f"'{c}'" for c in cats[0])
                cat_filter = f"AND a.train_cat IN ({cat_list})"
            rows = con.execute(
                f"""
                WITH cand AS (
                    SELECT
                        a.id AS dep_id, b.id AS arr_id, a.rid, a.seq AS dep_seq, b.seq AS arr_seq,
                        a.station_key AS from_key, b.station_key AS to_key,
                        a.train_type, a.train_cat, a.line_clean, a.train_number,
                        a.dep_plan_local, a.dep_plan_utc, a.dep_act_utc, a.dep_canceled,
                        b.arr_plan_local, b.arr_plan_utc, b.arr_act_utc, b.arr_canceled,
                        CAST(a.dep_plan_local AS DATE) AS service_date,
                        ROW_NUMBER() OVER (PARTITION BY CAST(a.dep_plan_local AS DATE) ORDER BY abs(EXTRACT(HOUR FROM a.dep_plan_local) - 10), a.dep_plan_utc) AS rn
                    FROM _sr_rail a
                    JOIN _sr_rail b ON a.rid = b.rid AND a.seq < b.seq
                    WHERE a.station_key IN ({o_in}) AND b.station_key IN ({d_in})
                      AND a.dep_plan_local BETWEEN TIMESTAMP '{test_start} 06:00:00' AND TIMESTAMP '{test_end} 20:00:00'
                      AND b.arr_plan_local <= TIMESTAMP '{test_end} 23:59:59'
                      AND a.dep_plan_utc IS NOT NULL AND b.arr_plan_utc IS NOT NULL
                      {cat_filter}
                )
                SELECT * FROM cand WHERE rn <= 3
                ORDER BY dep_plan_utc
                LIMIT 30
                """
            ).fetchall()
            for r_idx, r in enumerate(rows):
                (
                    dep_id, arr_id, rid, dep_seq, arr_seq, from_k, to_k, ttype, tcat, line, tnum,
                    dep_loc, dep_utc, dep_act, dep_can, arr_loc, arr_utc, arr_act, arr_can, sdate, _rn
                ) = r
                for h_q in (15, 45, 90):
                    t_now_utc = dep_utc - timedelta(minutes=h_q)
                    t_now_local = dep_loc - timedelta(minutes=h_q)
                    if t_now_local < test_start_dt:
                        continue
                    itin_id = f"sr_{spec_idx}_{sdate}_{r_idx}_h{h_q}"
                    all_itins.append(
                        (
                            itin_id, corridor_name, from_k, to_k, sdate, t_now_utc, t_now_local, h_q, 1, 1,
                            dep_id, arr_id, rid, dep_seq, arr_seq, from_k, to_k, ttype, tcat, line, tnum,
                            dep_utc, arr_utc, dep_act, arr_act, int(dep_can), int(arr_can), None, None,
                        )
                    )
        else:
            (s0, s1), (_, s2), (_, s3) = legs
            k0_keys = _spec_station_keys(s0)
            k1_keys = _spec_station_keys(s1)
            k2_keys = _spec_station_keys(s2)
            k3_keys = _spec_station_keys(s3)
            if not (k0_keys and k1_keys and k2_keys and k3_keys):
                continue
            k0_in, k1_in, k2_in, k3_in = (_sql_in(ks) for ks in (k0_keys, k1_keys, k2_keys, k3_keys))
            rows = con.execute(
                f"""
                WITH l1 AS (
                    SELECT a.id AS dep_id, b.id AS arr_id, a.rid, a.seq AS dep_seq, b.seq AS arr_seq,
                           a.station_key AS from_key, b.station_key AS to_key,
                           a.train_type, a.train_cat, a.line_clean, a.train_number,
                           a.dep_plan_local, a.dep_plan_utc, a.dep_act_utc, a.dep_canceled,
                           b.arr_plan_utc, b.arr_act_utc, b.arr_canceled
                    FROM _sr_rail a JOIN _sr_rail b ON a.rid = b.rid AND a.seq < b.seq
                    WHERE a.station_key IN ({k0_in}) AND b.station_key IN ({k1_in})
                      AND a.dep_plan_local BETWEEN TIMESTAMP '{test_start} 06:00:00' AND TIMESTAMP '{test_end} 19:00:00'
                      AND a.dep_plan_utc IS NOT NULL AND b.arr_plan_utc IS NOT NULL
                ),
                l2 AS (
                    SELECT a.id AS dep_id, b.id AS arr_id, a.rid, a.seq AS dep_seq, b.seq AS arr_seq,
                           a.station_key AS from_key, b.station_key AS to_key,
                           a.train_type, a.train_cat, a.line_clean, a.train_number,
                           a.dep_plan_utc, a.dep_act_utc, a.dep_canceled,
                           b.arr_plan_utc, b.arr_act_utc, b.arr_canceled
                    FROM _sr_rail a JOIN _sr_rail b ON a.rid = b.rid AND a.seq < b.seq
                    WHERE a.station_key IN ({k1_in}) AND b.station_key IN ({k2_in})
                      AND a.dep_plan_local BETWEEN TIMESTAMP '{test_start} 06:00:00' AND TIMESTAMP '{test_end} 21:00:00'
                      AND a.dep_plan_utc IS NOT NULL AND b.arr_plan_utc IS NOT NULL
                ),
                l3 AS (
                    SELECT a.id AS dep_id, b.id AS arr_id, a.rid, a.seq AS dep_seq, b.seq AS arr_seq,
                           a.station_key AS from_key, b.station_key AS to_key,
                           a.train_type, a.train_cat, a.line_clean, a.train_number,
                           a.dep_plan_utc, a.dep_act_utc, a.dep_canceled,
                           b.arr_plan_utc, b.arr_act_utc, b.arr_canceled
                    FROM _sr_rail a JOIN _sr_rail b ON a.rid = b.rid AND a.seq < b.seq
                    WHERE a.station_key IN ({k2_in}) AND b.station_key IN ({k3_in})
                      AND a.dep_plan_local BETWEEN TIMESTAMP '{test_start} 06:00:00' AND TIMESTAMP '{test_end} 23:00:00'
                      AND a.dep_plan_utc IS NOT NULL AND b.arr_plan_utc IS NOT NULL
                      AND b.arr_plan_local <= TIMESTAMP '{test_end} 23:59:59'
                ),
                joined AS (
                    SELECT
                        l1.dep_id AS d1, l1.arr_id AS a1, l1.rid AS r1, l1.dep_seq AS ds1, l1.arr_seq AS as1,
                        l1.from_key AS mk0, l1.to_key AS mk1,
                        l1.train_type AS tt1, l1.train_cat AS tc1, l1.line_clean AS ln1, l1.train_number AS tn1,
                        l1.dep_plan_local AS dl1, l1.dep_plan_utc AS du1, l1.dep_act_utc AS dau1, l1.dep_canceled AS dc1,
                        l1.arr_plan_utc AS au1, l1.arr_act_utc AS aau1, l1.arr_canceled AS ac1,
                        l2.dep_id AS d2, l2.arr_id AS a2, l2.rid AS r2, l2.dep_seq AS ds2, l2.arr_seq AS as2,
                        l2.to_key AS mk2,
                        l2.train_type AS tt2, l2.train_cat AS tc2, l2.line_clean AS ln2, l2.train_number AS tn2,
                        l2.dep_plan_utc AS du2, l2.dep_act_utc AS dau2, l2.dep_canceled AS dc2,
                        l2.arr_plan_utc AS au2, l2.arr_act_utc AS aau2, l2.arr_canceled AS ac2,
                        l3.dep_id AS d3, l3.arr_id AS a3, l3.rid AS r3, l3.dep_seq AS ds3, l3.arr_seq AS as3,
                        l3.to_key AS mk3,
                        l3.train_type AS tt3, l3.train_cat AS tc3, l3.line_clean AS ln3, l3.train_number AS tn3,
                        l3.dep_plan_utc AS du3, l3.dep_act_utc AS dau3, l3.dep_canceled AS dc3,
                        l3.arr_plan_utc AS au3, l3.arr_act_utc AS aau3, l3.arr_canceled AS ac3,
                        CAST(l1.dep_plan_local AS DATE) AS service_date,
                        EXTRACT(EPOCH FROM (l2.dep_plan_utc - l1.arr_plan_utc)) / 60.0 AS buf12,
                        EXTRACT(EPOCH FROM (l3.dep_plan_utc - l2.arr_plan_utc)) / 60.0 AS buf23
                    FROM l1
                    JOIN l2 ON l2.from_key = l1.to_key
                     AND l2.dep_plan_utc BETWEEN l1.arr_plan_utc + INTERVAL '6 minutes' AND l1.arr_plan_utc + INTERVAL '45 minutes'
                     AND l1.rid != l2.rid
                    JOIN l3 ON l3.from_key = l2.to_key
                     AND l3.dep_plan_utc BETWEEN l2.arr_plan_utc + INTERVAL '6 minutes' AND l2.arr_plan_utc + INTERVAL '45 minutes'
                     AND l2.rid != l3.rid
                )
                SELECT d1, a1, r1, ds1, as1, mk0, mk1, tt1, tc1, ln1, tn1, dl1, du1, dau1, dc1, au1, aau1, ac1,
                       d2, a2, r2, ds2, as2, mk2, tt2, tc2, ln2, tn2, du2, dau2, dc2, au2, aau2, ac2,
                       d3, a3, r3, ds3, as3, mk3, tt3, tc3, ln3, tn3, du3, dau3, dc3, au3, aau3, ac3,
                       service_date, buf12, buf23
                FROM joined
                ORDER BY du1
                LIMIT 20
                """
            ).fetchall()
            for r_idx, r in enumerate(rows):
                (
                    d1, a1, r1, ds1, as1, k0, k1, tt1, tc1, ln1, tn1, dl1, du1, dau1, dc1, au1, aau1, ac1,
                    d2, a2, r2, ds2, as2, k2, tt2, tc2, ln2, tn2, du2, dau2, dc2, au2, aau2, ac2,
                    d3, a3, r3, ds3, as3, k3, tt3, tc3, ln3, tn3, du3, dau3, dc3, au3, aau3, ac3,
                    sdate, buf12, buf23
                ) = r
                c12 = 1 if (not ac1 and not dc2 and (dau2 - aau1).total_seconds() / 60.0 >= min_tr) else 0
                c23 = 1 if (not ac2 and not dc3 and (dau3 - aau2).total_seconds() / 60.0 >= min_tr) else 0
                for h_q in (15, 45, 90):
                    t_now_utc = du1 - timedelta(minutes=h_q)
                    t_now_local = dl1 - timedelta(minutes=h_q)
                    if t_now_local < test_start_dt:
                        continue
                    itin_id = f"sr_{spec_idx}_{sdate}_{r_idx}_h{h_q}"
                    all_itins.append((itin_id, corridor_name, k0, k3, sdate, t_now_utc, t_now_local, h_q, 3, 1,
                                      d1, a1, r1, ds1, as1, k0, k1, tt1, tc1, ln1, tn1, du1, au1, dau1, aau1, int(dc1), int(ac1), float(buf12), c12))
                    all_itins.append((itin_id, corridor_name, k0, k3, sdate, t_now_utc, t_now_local, h_q, 3, 2,
                                      d2, a2, r2, ds2, as2, k1, k2, tt2, tc2, ln2, tn2, du2, au2, dau2, aau2, int(dc2), int(ac2), float(buf23), c23))
                    all_itins.append((itin_id, corridor_name, k0, k3, sdate, t_now_utc, t_now_local, h_q, 3, 3,
                                      d3, a3, r3, ds3, as3, k2, k3, tt3, tc3, ln3, tn3, du3, au3, dau3, aau3, int(dc3), int(ac3), None, None))

    # Fallback / auto-discovery for smoke-test or whenever no multi-leg itinerary matched SAMPLE_ROUTE_SPECS.
    # Strictly bounded to top-30 busiest stations (by scheduled stop count, zero target leakage) over a
    # 1-day window [test_start, min(test_start+1d, test_end)] so eva_* station_keys never trigger an
    # unbounded multi-day all-station self-join.
    if not any(row[8] > 1 for row in all_itins):
        fb_start = f"{test_start} 00:00:00"
        fb_end_dt = min(
            test_start_dt + timedelta(days=1),
            datetime.fromisoformat(f"{test_end} 23:59:59"),
        )
        fb_end = fb_end_dt.strftime("%Y-%m-%d %H:%M:%S")
        two_leg_rows = con.execute(
            f"""
            WITH top_stations AS (
                SELECT station_key
                FROM _sr_rail
                WHERE (
                    dep_plan_local BETWEEN TIMESTAMP '{fb_start}' AND TIMESTAMP '{fb_end}'
                    AND dep_plan_utc IS NOT NULL
                ) OR (
                    arr_plan_local BETWEEN TIMESTAMP '{fb_start}' AND TIMESTAMP '{fb_end}' + INTERVAL '2 hours'
                    AND arr_plan_utc IS NOT NULL
                )
                GROUP BY 1
                ORDER BY COUNT(*) DESC, station_key ASC
                LIMIT 30
            ),
            fb_rail AS (
                SELECT s.*
                FROM _sr_rail s
                JOIN top_stations t ON s.station_key = t.station_key
                WHERE (
                    s.dep_plan_local BETWEEN TIMESTAMP '{fb_start}' AND TIMESTAMP '{fb_end}' + INTERVAL '2 hours'
                    AND s.dep_plan_utc IS NOT NULL
                ) OR (
                    s.arr_plan_local BETWEEN TIMESTAMP '{fb_start}' AND TIMESTAMP '{fb_end}' + INTERVAL '2 hours'
                    AND s.arr_plan_utc IS NOT NULL
                )
            ),
            l1 AS (
                SELECT a.id AS d1, b.id AS a1, a.rid AS r1, a.seq AS ds1, b.seq AS as1,
                       a.station_key AS k0, b.station_key AS k1,
                       a.train_type AS tt1, a.train_cat AS tc1, a.line_clean AS ln1, a.train_number AS tn1,
                       a.dep_plan_local AS dl1, a.dep_plan_utc AS du1, a.dep_act_utc AS dau1, a.dep_canceled AS dc1,
                       b.arr_plan_utc AS au1, b.arr_act_utc AS aau1, b.arr_canceled AS ac1
                FROM fb_rail a JOIN fb_rail b ON a.rid = b.rid AND a.seq < b.seq
                WHERE a.dep_plan_local BETWEEN TIMESTAMP '{fb_start}' + INTERVAL '15 minutes' AND TIMESTAMP '{fb_end}'
                  AND a.dep_plan_utc IS NOT NULL AND b.arr_plan_utc IS NOT NULL
                  AND a.station_key != b.station_key
                QUALIFY ROW_NUMBER() OVER (PARTITION BY a.rid, b.station_key ORDER BY a.seq) = 1
            ),
            l2 AS (
                SELECT a.id AS d2, b.id AS a2, a.rid AS r2, a.seq AS ds2, b.seq AS as2,
                       a.station_key AS k1, b.station_key AS k2,
                       a.train_type AS tt2, a.train_cat AS tc2, a.line_clean AS ln2, a.train_number AS tn2,
                       a.dep_plan_utc AS du2, a.dep_act_utc AS dau2, a.dep_canceled AS dc2,
                       b.arr_plan_utc AS au2, b.arr_act_utc AS aau2, b.arr_canceled AS ac2
                FROM fb_rail a JOIN fb_rail b ON a.rid = b.rid AND a.seq < b.seq
                WHERE a.dep_plan_local BETWEEN TIMESTAMP '{fb_start}' AND TIMESTAMP '{fb_end}' + INTERVAL '2 hours'
                  AND a.dep_plan_utc IS NOT NULL AND b.arr_plan_utc IS NOT NULL
                  AND a.station_key != b.station_key
                QUALIFY ROW_NUMBER() OVER (PARTITION BY a.rid, a.station_key ORDER BY b.seq DESC) = 1
            )
            SELECT l1.*, l2.d2, l2.a2, l2.r2, l2.ds2, l2.as2, l2.k2,
                   l2.tt2, l2.tc2, l2.ln2, l2.tn2, l2.du2, l2.dau2, l2.dc2, l2.au2, l2.aau2, l2.ac2,
                   CAST(l1.dl1 AS DATE) AS service_date,
                   EXTRACT(EPOCH FROM (l2.du2 - l1.au1)) / 60.0 AS buf12
            FROM l1
            JOIN l2 ON l1.k1 = l2.k1 AND l1.r1 != l2.r2
             AND l2.du2 BETWEEN l1.au1 + INTERVAL '2 minutes' AND l1.au1 + INTERVAL '45 minutes'
            ORDER BY l1.du1
            LIMIT 25
            """
        ).fetchall()
        for r_idx, r in enumerate(two_leg_rows):
            (
                d1, a1, r1, ds1, as1, k0, k1, tt1, tc1, ln1, tn1, dl1, du1, dau1, dc1, au1, aau1, ac1,
                d2, a2, r2, ds2, as2, k2, tt2, tc2, ln2, tn2, du2, dau2, dc2, au2, aau2, ac2,
                sdate, buf12
            ) = r
            c12 = 1 if (not ac1 and not dc2 and (dau2 - aau1).total_seconds() / 60.0 >= 6.0) else 0
            for h_q in (15, 45):
                t_now_utc = du1 - timedelta(minutes=h_q)
                t_now_local = dl1 - timedelta(minutes=h_q)
                if t_now_local < test_start_dt:
                    continue
                itin_id = f"sr_auto_{sdate}_{r_idx}_h{h_q}"
                corr = f"{k0} -> {k2} (via {k1})"
                all_itins.append((itin_id, corr, k0, k2, sdate, t_now_utc, t_now_local, h_q, 2, 1,
                                  d1, a1, r1, ds1, as1, k0, k1, tt1, tc1, ln1, tn1, du1, au1, dau1, aau1, int(dc1), int(ac1), float(buf12), c12))
                all_itins.append((itin_id, corr, k0, k2, sdate, t_now_utc, t_now_local, h_q, 2, 2,
                                  d2, a2, r2, ds2, as2, k1, k2, tt2, tc2, ln2, tn2, du2, au2, dau2, aau2, int(dc2), int(ac2), None, None))

        # Also add single-leg fallback if still empty (bounded to same top-30 stations & 1-day window)
        if not all_itins:
            one_leg = con.execute(
                f"""
                WITH top_stations AS (
                    SELECT station_key
                    FROM _sr_rail
                    WHERE (
                        dep_plan_local BETWEEN TIMESTAMP '{fb_start}' AND TIMESTAMP '{fb_end}'
                        AND dep_plan_utc IS NOT NULL
                    ) OR (
                        arr_plan_local BETWEEN TIMESTAMP '{fb_start}' AND TIMESTAMP '{fb_end}' + INTERVAL '2 hours'
                        AND arr_plan_utc IS NOT NULL
                    )
                    GROUP BY 1
                    ORDER BY COUNT(*) DESC, station_key ASC
                    LIMIT 30
                ),
                fb_rail AS (
                    SELECT s.*
                    FROM _sr_rail s
                    JOIN top_stations t ON s.station_key = t.station_key
                    WHERE (
                        s.dep_plan_local BETWEEN TIMESTAMP '{fb_start}' AND TIMESTAMP '{fb_end}' + INTERVAL '2 hours'
                        AND s.dep_plan_utc IS NOT NULL
                    ) OR (
                        s.arr_plan_local BETWEEN TIMESTAMP '{fb_start}' AND TIMESTAMP '{fb_end}' + INTERVAL '2 hours'
                        AND s.arr_plan_utc IS NOT NULL
                    )
                )
                SELECT a.id, b.id, a.rid, a.seq, b.seq, a.station_key, b.station_key,
                       a.train_type, a.train_cat, a.line_clean, a.train_number,
                       a.dep_plan_local, a.dep_plan_utc, a.dep_act_utc, a.dep_canceled,
                       b.arr_plan_utc, b.arr_act_utc, b.arr_canceled, CAST(a.dep_plan_local AS DATE)
                FROM fb_rail a JOIN fb_rail b ON a.rid = b.rid AND a.seq < b.seq
                WHERE a.dep_plan_local BETWEEN TIMESTAMP '{fb_start}' + INTERVAL '15 minutes' AND TIMESTAMP '{fb_end}'
                  AND a.dep_plan_utc IS NOT NULL AND b.arr_plan_utc IS NOT NULL
                  AND a.station_key != b.station_key
                ORDER BY a.dep_plan_utc LIMIT 20
                """
            ).fetchall()
            for r_idx, r in enumerate(one_leg):
                d1, a1, r1, ds1, as1, k0, k1, tt1, tc1, ln1, tn1, dl1, du1, dau1, dc1, au1, aau1, ac1, sdate = r
                for h_q in (15, 45):
                    t_now_utc = du1 - timedelta(minutes=h_q)
                    t_now_local = dl1 - timedelta(minutes=h_q)
                    if t_now_local < test_start_dt:
                        continue
                    itin_id = f"sr_1leg_{sdate}_{r_idx}_h{h_q}"
                    all_itins.append((itin_id, f"{k0} -> {k1}", k0, k1, sdate, t_now_utc, t_now_local, h_q, 1, 1,
                                      d1, a1, r1, ds1, as1, k0, k1, tt1, tc1, ln1, tn1, du1, au1, dau1, aau1, int(dc1), int(ac1), None, None))

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE _sr_legs_raw (
            itinerary_id VARCHAR, corridor_name VARCHAR, origin_station_key VARCHAR, dest_station_key VARCHAR,
            service_date DATE, query_t_now_utc TIMESTAMP, query_t_now_local TIMESTAMP, query_lead_min INTEGER,
            n_legs TINYINT, leg_idx TINYINT,
            dep_id VARCHAR, arr_id VARCHAR, ride_instance_id VARCHAR, dep_seq INTEGER, arr_seq INTEGER,
            from_station_key VARCHAR, to_station_key VARCHAR,
            train_type VARCHAR, train_cat VARCHAR, line_number VARCHAR, train_number VARCHAR,
            t_sched_dep_utc TIMESTAMP, t_sched_arr_utc TIMESTAMP,
            t_actual_dep_utc TIMESTAMP, t_actual_arr_utc TIMESTAMP,
            y_dep_canceled TINYINT, y_arr_canceled TINYINT,
            transfer_sched_buf_min FLOAT, transfer_caught TINYINT
        )
        """
    )
    if all_itins:
        con.executemany("INSERT INTO _sr_legs_raw VALUES (" + ", ".join(["?"] * 29) + ")", all_itins)

    rel = con.sql(
        """
        WITH dep_ris AS (
            SELECT l.itinerary_id, l.leg_idx,
                   ch.ris_ts_utc AS dep_ris_ts_utc,
                   COALESCE(ch.d_ris, 0.0) AS d_ris_dep,
                   CASE WHEN COALESCE(ch.is_cancelled, false) THEN 1 ELSE 0 END AS ris_dep_canceled
            FROM _sr_legs_raw l
            ASOF LEFT JOIN _sr_chg ch ON l.dep_id = ch.id AND ch.is_arrival = false AND l.query_t_now_utc >= ch.ris_ts_utc
        ),
        arr_ris AS (
            SELECT l.itinerary_id, l.leg_idx,
                   ch.ris_ts_utc AS arr_ris_ts_utc,
                   COALESCE(ch.d_ris, 0.0) AS d_ris_arr,
                   CASE WHEN COALESCE(ch.is_cancelled, false) THEN 1 ELSE 0 END AS ris_arr_canceled
            FROM _sr_legs_raw l
            ASOF LEFT JOIN _sr_chg ch ON l.arr_id = ch.id AND ch.is_arrival = true AND l.query_t_now_utc >= ch.ris_ts_utc
        ),
        up_raw AS (
            SELECT l.itinerary_id, l.leg_idx, s.seq AS u_seq,
                   CASE WHEN NOT s.dep_canceled AND s.dep_plan_utc IS NOT NULL AND s.dep_act_utc <= l.query_t_now_utc - INTERVAL '90 seconds'
                             AND (s.dep_final_update_ts_utc IS NULL OR s.dep_final_update_ts_utc <= l.query_t_now_utc)
                             THEN s.dep_act_utc
                        WHEN NOT s.arr_canceled AND s.arr_plan_utc IS NOT NULL AND s.arr_act_utc <= l.query_t_now_utc - INTERVAL '90 seconds'
                             AND (s.arr_final_update_ts_utc IS NULL OR s.arr_final_update_ts_utc <= l.query_t_now_utc)
                             THEN s.arr_act_utc END AS obs_ts,
                   CASE WHEN NOT s.dep_canceled AND s.dep_plan_utc IS NOT NULL AND s.dep_act_utc <= l.query_t_now_utc - INTERVAL '90 seconds'
                             AND (s.dep_final_update_ts_utc IS NULL OR s.dep_final_update_ts_utc <= l.query_t_now_utc)
                             THEN EXTRACT(EPOCH FROM (s.dep_act_utc - s.dep_plan_utc)) / 60.0
                        WHEN NOT s.arr_canceled AND s.arr_plan_utc IS NOT NULL AND s.arr_act_utc <= l.query_t_now_utc - INTERVAL '90 seconds'
                             AND (s.arr_final_update_ts_utc IS NULL OR s.arr_final_update_ts_utc <= l.query_t_now_utc)
                             THEN EXTRACT(EPOCH FROM (s.arr_act_utc - s.arr_plan_utc)) / 60.0 END AS obs_d
            FROM _sr_legs_raw l
            JOIN _sr_rail s
              ON l.ride_instance_id = s.rid
             AND s.seq < l.arr_seq
             AND LEAST(COALESCE(s.arr_act_utc, s.dep_act_utc), COALESCE(s.dep_act_utc, s.arr_act_utc)) <= l.query_t_now_utc - INTERVAL '90 seconds'
        ),
        up_agg AS (
            SELECT itinerary_id, leg_idx,
                   MAX(obs_ts) AS t_actual_used_max_utc,
                   ARG_MAX(obs_d, {'ts': obs_ts, 'seq': u_seq}) AS d_obs_upstream,
                   ARG_MIN(obs_d, {'ts': obs_ts, 'seq': u_seq}) AS d_obs_first,
                   MIN(obs_ts) AS t_obs_first_utc
            FROM up_raw
            WHERE obs_ts IS NOT NULL
            GROUP BY 1, 2
        ),
        leg_enriched AS (
            SELECT
                l.*,
                dr.dep_ris_ts_utc,
                ar.arr_ris_ts_utc,
                GREATEST(dr.dep_ris_ts_utc, ar.arr_ris_ts_utc) AS ris_snapshot_ts_utc,
                CAST(dr.d_ris_dep AS FLOAT) AS d_ris_dep,
                CAST(ar.d_ris_arr AS FLOAT) AS d_ris_arr,
                CAST(dr.ris_dep_canceled AS TINYINT) AS is_dep_canceled_ris,
                CAST(ar.ris_arr_canceled AS TINYINT) AS is_arr_canceled_ris,
                ua.t_actual_used_max_utc,
                CAST(ua.d_obs_upstream AS FLOAT) AS d_obs_upstream,
                CAST(CASE WHEN ua.itinerary_id IS NOT NULL AND ua.t_obs_first_utc < ua.t_actual_used_max_utc
                           AND EXTRACT(EPOCH FROM (ua.t_actual_used_max_utc - ua.t_obs_first_utc)) / 60.0 >= 5.0
                          THEN (ua.d_obs_upstream - ua.d_obs_first) / (EXTRACT(EPOCH FROM (ua.t_actual_used_max_utc - ua.t_obs_first_utc)) / 60.0)
                          ELSE 0.0 END AS FLOAT) AS v_delay,
                CAST(CASE WHEN l.y_arr_canceled = 0
                          THEN EXTRACT(EPOCH FROM (l.t_actual_arr_utc - l.t_sched_arr_utc)) / 60.0 ELSE NULL END AS FLOAT) AS y_arr_delay_min
            FROM _sr_legs_raw l
            JOIN dep_ris dr ON l.itinerary_id = dr.itinerary_id AND l.leg_idx = dr.leg_idx
            JOIN arr_ris ar ON l.itinerary_id = ar.itinerary_id AND l.leg_idx = ar.leg_idx
            LEFT JOIN up_agg ua ON l.itinerary_id = ua.itinerary_id AND l.leg_idx = ua.leg_idx
        ),
        itin_summary AS (
            SELECT
                itinerary_id,
                CAST(EXTRACT(EPOCH FROM (MAX(t_sched_arr_utc) - MIN(t_sched_dep_utc))) / 60.0 AS FLOAT) AS itinerary_sched_dur_min,
                CAST(CASE WHEN MAX(y_dep_canceled) = 0 AND MAX(y_arr_canceled) = 0
                               AND MIN(COALESCE(transfer_caught, 1)) = 1
                          THEN EXTRACT(EPOCH FROM (MAX(t_actual_arr_utc) - MIN(t_sched_dep_utc))) / 60.0 ELSE NULL END AS FLOAT) AS itinerary_actual_dur_min,
                CAST(CASE WHEN MIN(COALESCE(transfer_caught, 1)) = 0 THEN 1 ELSE 0 END AS TINYINT) AS itinerary_missed_connection,
                CAST(MAX(GREATEST(y_dep_canceled, y_arr_canceled)) AS TINYINT) AS itinerary_any_canceled
            FROM leg_enriched
            GROUP BY 1
        )
        SELECT
            le.*,
            its.itinerary_sched_dur_min,
            its.itinerary_actual_dur_min,
            its.itinerary_missed_connection,
            its.itinerary_any_canceled
        FROM leg_enriched le
        JOIN itin_summary its ON le.itinerary_id = its.itinerary_id
        ORDER BY le.itinerary_id, le.leg_idx
        """
    )

    tbl = rel.to_arrow_table()
    pq.write_table(tbl, out_path, compression="zstd", compression_level=3)
    con.execute("DROP TABLE IF EXISTS _sr_rail")
    con.execute("DROP TABLE IF EXISTS _sr_chg")
    con.execute("DROP TABLE IF EXISTS _sr_legs_raw")
    print(f"[sample_routes_test] Completed {tbl.num_rows:,} leg rows in {time.time() - t0:.2f}s", flush=True)
    return tbl.num_rows


def _balance_and_normalize_train(
    con: duckdb.DuckDBPyConnection,
    tmp_raw_path: Path,
    out_path: Path,
    *,
    max_train_rows: int,
    total_rows: int,
    fv_rows: int,
    weight_sum: float,
    min_rv_frac: float = 0.55,
) -> dict[str, Any]:
    """Enforce max_train_rows cap while preserving both FV and RV regimes, and normalize mean(train_sample_weight) == 1.0."""
    if total_rows == 0:
        pf = pq.ParquetFile(tmp_raw_path)
        pq.write_table(pf.read(), out_path, compression="zstd", compression_level=3)
        return {"rows": 0, "fv_rows": 0, "rv_rows": 0, "mean_w": 1.0}

    rv_rows = total_rows - fv_rows
    keep_rv_prob = 1.0
    keep_fv_prob = 1.0
    if total_rows > max_train_rows:
        target_rv_floor = int(round(max_train_rows * min_rv_frac)) if (fv_rows > 0 and rv_rows > 0) else 0
        max_fv_cap = max(1, max_train_rows - min(rv_rows, target_rv_floor)) if fv_rows > 0 else 0
        target_fv = min(fv_rows, max_fv_cap)
        target_rv = min(rv_rows, max_train_rows - target_fv)
        keep_fv_prob = float(target_fv) / max(1, fv_rows) if fv_rows > 0 else 1.0
        keep_rv_prob = float(target_rv) / max(1, rv_rows) if rv_rows > 0 else 1.0

    need_subsample = (keep_rv_prob < 0.999999) or (keep_fv_prob < 0.999999)

    if need_subsample:
        sub_tmp = tmp_raw_path.with_suffix(".sub_tmp.parquet")
        fv_thr = int(round(keep_fv_prob * 1_000_000))
        rv_thr = int(round(keep_rv_prob * 1_000_000))
        fv_scale = max(1e-9, keep_fv_prob)
        rv_scale = max(1e-9, keep_rv_prob)
        con.execute(
            f"""
            COPY (
                SELECT * EXCLUDE (train_sample_weight),
                       CAST(CASE WHEN train_cat IN ('ICE', 'IC')
                                 THEN train_sample_weight / {fv_scale}
                                 ELSE train_sample_weight / {rv_scale} END AS FLOAT) AS train_sample_weight
                FROM '{tmp_raw_path}'
                WHERE (train_cat IN ('ICE', 'IC') AND abs(hash(id || CAST(t_now_utc AS VARCHAR))) % 1000000 < {fv_thr})
                   OR (train_cat NOT IN ('ICE', 'IC') AND abs(hash(id || CAST(t_now_utc AS VARCHAR))) % 1000000 < {rv_thr})
            ) TO '{sub_tmp}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 3)
            """
        )
        src_for_norm = sub_tmp
        stats_row = con.execute(
            f"""
            SELECT COUNT(*),
                   SUM(CASE WHEN train_cat IN ('ICE', 'IC') THEN 1 ELSE 0 END),
                   SUM(CAST(train_sample_weight AS DOUBLE))
            FROM '{src_for_norm}'
            """
        ).fetchone()
        kept_rows = int(stats_row[0] or 0)
        kept_fv = int(stats_row[1] or 0)
        kept_weight_sum = float(stats_row[2] or 0.0)
    else:
        kept_rows = total_rows
        kept_fv = fv_rows
        kept_weight_sum = weight_sum
        src_for_norm = tmp_raw_path
        sub_tmp = None

    mean_w = kept_weight_sum / max(1, kept_rows)
    if kept_rows == 0:
        pf = pq.ParquetFile(tmp_raw_path)
        pq.write_table(pf.read().slice(0, 0), out_path, compression="zstd", compression_level=3)
    else:
        col_names = set(pq.ParquetFile(src_for_norm).schema_arrow.names)
        order_cols = [c for c in ("service_date", "t_now_utc") if c in col_names]
        order_clause = f"ORDER BY {', '.join(order_cols)}" if order_cols else ""
        con.execute(
            f"""
            COPY (
                SELECT * EXCLUDE (train_sample_weight),
                       CAST(train_sample_weight / {mean_w} AS FLOAT) AS train_sample_weight
                FROM '{src_for_norm}'
                {order_clause}
            ) TO '{out_path}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 3)
            """
        )

    if sub_tmp is not None:
        sub_tmp.unlink(missing_ok=True)
    kept_rv = kept_rows - kept_fv
    print(
        f"[_balance_and_normalize_train] raw=(total={total_rows:,}, fv={fv_rows:,}, rv={rv_rows:,}) "
        f"kept=(rows={kept_rows:,}, fv={kept_fv:,}, rv={kept_rv:,}) "
        f"keep_prob=(fv={keep_fv_prob:.4f}, rv={keep_rv_prob:.4f}) mean_w={mean_w:.6f}",
        flush=True,
    )
    return {"rows": kept_rows, "fv_rows": kept_fv, "rv_rows": kept_rv, "mean_w": 1.0}


def build_snapshots_v5(
    *,
    input_path: Path,
    output_dir: Path = OUT_DIR,
    eb_out_path: Path | None = None,
    max_train_rows: int = DEFAULT_MAX_TRAIN_ROWS,
    train_start: str = DEFAULT_TRAIN_START,
    train_end: str = DEFAULT_TRAIN_END,
    val_start: str = DEFAULT_VAL_START,
    val_end: str = DEFAULT_VAL_END,
    test_start: str = DEFAULT_TEST_START,
    test_end: str = DEFAULT_TEST_END,
    cutoff_step_min: int = 60,
    window_days: int = 5,
    allow_partial: bool = False,
    is_smoke: bool = False,
    train_only_preserve_aux: bool = False,
    memory_limit: str = "4GB",
    threads: int = 4,
    check_disk: bool = True,
) -> dict[str, Any]:
    """Run full causal Bahn-Vorhersage v5 snapshot build."""
    t_all = time.time()
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if eb_out_path is None:
        if output_dir.resolve() == OUT_DIR.resolve():
            eb_out_path = BENCH_DIR / "poc_eb_causal_v5.json"
        else:
            eb_out_path = output_dir / "poc_eb_causal_v5.json"
    else:
        eb_out_path = Path(eb_out_path)

    if check_disk:
        check_disk_budget(output_dir)

    exp_years = tuple(range(int(train_start[:4]), int(test_end[:4]) + 1))
    grouped_sources = validate_month_completeness(
        input_path,
        allow_partial=(allow_partial or is_smoke),
        expected_year=int(train_start[:4]),
        expected_years=exp_years,
    )
    is_tar = _is_tar_input(input_path)
    proc_windows = _build_processing_windows(grouped_sources, window_days=window_days)

    tmp_work = output_dir / ".bv_v5_work"
    shutil.rmtree(tmp_work, ignore_errors=True)
    tmp_work.mkdir(parents=True, exist_ok=True)
    duck_tmp = tmp_work / "duckdb_tmp"
    duck_tmp.mkdir(parents=True, exist_ok=True)

    train_tmp_raw = tmp_work / "train_raw.parquet"
    eb_events_path = tmp_work / "eb_events_agg.parquet"
    eb_pairs_path = tmp_work / "eb_pairs_agg.parquet"
    prev_tail_path = tmp_work / "prev_month_tail.parquet"

    aux_stops_path = output_dir / "_aux_stops_final.parquet"
    aux_chg_path = output_dir / "_aux_chg_sparse.parquet"
    aux_test_upd_path = output_dir / "_aux_test_updates.parquet"

    train_out = output_dir / "snapshots_train_v5.parquet"
    val_out = output_dir / "snapshots_val.parquet"
    test_out = output_dir / "snapshots_test.parquet"
    ko_out = output_dir / "knockon_slice_test.parquet"
    tr_out = output_dir / "transfers_test.parquet"
    sr_out = output_dir / "sample_routes_test.parquet"

    if train_only_preserve_aux:
        required_preserved = (
            aux_stops_path,
            aux_chg_path,
            aux_test_upd_path,
            eb_out_path,
            val_out,
            test_out,
            ko_out,
            tr_out,
            sr_out,
        )
        missing_preserved = [str(p) for p in required_preserved if not p.exists()]
        if missing_preserved:
            raise FileNotFoundError(
                f"--train-only-preserve-aux requires existing aux & eval snapshots; missing: {missing_preserved}"
            )
        train_out.unlink(missing_ok=True)
        print("[v5_train_only] Preserving existing _aux_*, poc_eb_causal JSON, and val/test snapshots.", flush=True)
    else:
        for p in (aux_stops_path, aux_chg_path, aux_test_upd_path):
            p.unlink(missing_ok=True)

    con = duckdb.connect()
    con.execute(f"PRAGMA threads={threads}")
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET temp_directory='{duck_tmp}'")
    con.execute("SET preserve_insertion_order=false")

    train_start_d = date.fromisoformat(train_start)
    train_end_d = date.fromisoformat(train_end)
    val_start_d = date.fromisoformat(val_start)
    val_end_d = date.fromisoformat(val_end)
    test_start_d = date.fromisoformat(test_start)
    test_end_d = date.fromisoformat(test_end)

    msg_infra_sql = ", ".join(str(x) for x in MSG_INFRA_FAULT_CODES)
    msg_stock_sql = ", ".join(str(x) for x in MSG_ROLLING_STOCK_CODES)
    msg_disp_sql = ", ".join(str(x) for x in MSG_DISPATCH_CONGESTION_CODES)
    msg_wx_sql = ", ".join(str(x) for x in MSG_WEATHER_EXTERNAL_CODES)
    msg_can_sql = ", ".join(str(x) for x in MSG_CANCELLATION_CODES)

    writers: dict[str, pq.ParquetWriter | None] = {
        "train_v5": None,
        "val": None,
        "test": None,
        "knockon": None,
        "aux_stops": None,
        "aux_chg": None,
        "aux_test_upd": None,
        "eb_events": None,
        "eb_pairs": None,
    }
    counts: dict[str, int] = {k: 0 for k in writers}
    train_fv_rows = 0
    train_weight_sum = 0.0
    train_cats: dict[str, int] = {}

    # Sampling permilles for train / val / test
    if is_smoke:
        split_pm = {
            "train_v5": (1000, 1000, 1000, 1.0, 1.0, 1.0),
            "val": (1000, 1000, 1000, 1.0, 1.0, 1.0),
            "test": (1000, 1000, 1000, 1.0, 1.0, 1.0),
        }
    else:
        # Train preserves 100% FV, subsamples RE 10%, RB/S 2%; weights match test mix (100% FV, 50% RE, 15% RB/S)
        split_pm = {
            "train_v5": (1000, 100, 20, 1.0, 5.0, 7.5),
            "val": (1000, 500, 150, 1.0, 1.0, 1.0),
            "test": (1000, 500, 150, 1.0, 1.0, 1.0),
        }

    def _append_arrow(key: str, tbl: pa.Table, path: Path) -> None:
        if tbl.num_rows == 0:
            return
        if writers[key] is None:
            writers[key] = pq.ParquetWriter(path, tbl.schema, compression="zstd", compression_level=3)
        writers[key].write_table(tbl)
        counts[key] += tbl.num_rows

    try:
        register_station_refs_v5(con)
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE _running_prior_agg (
                service_date DATE,
                station_key VARCHAR,
                train_cat VARCHAR,
                n_tot BIGINT,
                n_noncan BIGINT,
                sum_delay DOUBLE,
                n_gt6 BIGINT,
                n_can BIGINT
            )
            """
        )

        extracted_dirs: dict[int, Path] = {}
        try:
            for w_idx, (w_start, w_end, win_sources, next_lookahead_sources) in enumerate(proc_windows):
                chunks = _date_chunks_for_range(
                    w_start,
                    w_end,
                    train_start=train_start_d,
                    train_end=train_end_d,
                    val_start=val_start_d,
                    val_end=val_end_d,
                    test_start=test_start_d,
                    test_end=test_end_d,
                    step_days=max(1, min(10, window_days if window_days > 0 else 10)),
                )
                if train_only_preserve_aux:
                    chunks = [c for c in chunks if c[2] == "train_v5"]
                if not chunks:
                    continue

                if check_disk:
                    free_bytes = check_disk_budget(output_dir)
                else:
                    free_bytes = shutil.disk_usage(output_dir).free
                print(
                    f"[v5_win] {w_idx + 1}/{len(proc_windows)} {w_start.isoformat()}..{w_end.isoformat()} "
                    f"(files={len(win_sources)}, free={free_bytes / 1024**3:.1f}GiB)",
                    flush=True,
                )

                # Resolve current window parquet paths (and next lookahead files for +8h boundary)
                head_dir: Path | None = None
                if is_tar:
                    m_dir = tmp_work / f"ext_{w_start.strftime('%Y%m%d')}_{w_end.strftime('%Y%m%d')}"
                    extracted_dirs[w_idx] = m_dir
                    curr_files = _extract_tar_members(input_path, win_sources, m_dir)
                    next_files: list[Path] = []
                    if next_lookahead_sources:
                        head_dir = tmp_work / f"head_{w_start.strftime('%Y%m%d')}_{w_end.strftime('%Y%m%d')}"
                        next_files = _extract_tar_members(input_path, next_lookahead_sources, head_dir)
                else:
                    curr_files = list(win_sources)
                    next_files = list(next_lookahead_sources)

                if not curr_files:
                    if head_dir is not None:
                        shutil.rmtree(head_dir, ignore_errors=True)
                    continue

                # Materialize normalized raw rows for current window (+ prev tail + next head)
                bv_sql_parts = [_build_bv_read_sql(curr_files)]
                if next_files:
                    bv_sql_parts.append(_build_bv_read_sql(next_files))
                if prev_tail_path.exists():
                    bv_sql_parts.append(f"SELECT * FROM '{prev_tail_path}'")

                m_start_str = w_start.isoformat()
                m_end_str = w_end.isoformat()

                con.execute(
                    f"""
                    CREATE OR REPLACE TEMP TABLE _month_raw_all AS
                    WITH unioned AS (
                        {' UNION ALL '.join(bv_sql_parts)}
                    ),
                    with_init AS (
                        SELECT
                            *,
                            COALESCE(
                                init_sched_dep_utc,
                                MIN(time_schedule_utc) OVER (PARTITION BY trip_id)
                            ) AS trip_init_utc
                        FROM unioned
                    ),
                    keyed AS (
                        SELECT
                            trip_id,
                            trip_init_utc,
                            CAST(trip_id AS VARCHAR) || '-' || strftime(trip_init_utc, '%y%m%d%H%M') AS rid,
                            CAST(trip_id AS VARCHAR) || '-' || strftime(trip_init_utc, '%y%m%d%H%M') || '-' || CAST(seq AS VARCHAR) AS id,
                            seq,
                            is_arrival,
                            time_schedule_utc,
                            time_real_utc,
                            update_timestamp_utc,
                            delay_sec,
                            dwell_time_schedule,
                            is_final,
                            is_cancelled,
                            is_regional,
                            category AS train_type,
                            {map_train_cat_sql('category', 'is_regional')} AS train_cat,
                            UPPER(REGEXP_REPLACE(COALESCE(NULLIF(line, ''), category || number, ''), '\\s+', '', 'g')) AS line_clean,
                            number AS train_number,
                            operator AS train_owner,
                            ltrim(CAST(stop_id AS VARCHAR), '0') AS eva_clean,
                            plat_sched,
                            plat_real,
                            lat,
                            lon,
                            message_codes
                        FROM with_init
                        WHERE time_schedule_utc >= timezone('UTC', timezone('Europe/Berlin', TIMESTAMP '{m_start_str} 00:00:00')) - INTERVAL '48 hours'
                          AND time_schedule_utc <= timezone('UTC', timezone('Europe/Berlin', TIMESTAMP '{m_end_str} 23:59:59')) + INTERVAL '8 hours'
                    )
                    SELECT * FROM keyed
                    """
                )
                if head_dir is not None:
                    shutil.rmtree(head_dir, ignore_errors=True)
                    head_dir = None

                # Save tail (last 48h of this month) for next month before cleaning up
                tail_start_utc = f"timezone('UTC', timezone('Europe/Berlin', TIMESTAMP '{m_end_str} 23:59:59')) - INTERVAL '52 hours'"
                con.execute(
                    f"""
                    COPY (
                        SELECT trip_id, time_schedule_utc, time_real_utc, update_timestamp_utc,
                               delay_sec, dwell_time_schedule, is_final, is_arrival, is_cancelled,
                               is_regional, train_type AS category, train_number AS number, line_clean AS line,
                               train_owner AS operator, TRY_CAST(NULLIF(eva_clean, '') AS BIGINT) AS stop_id,
                               plat_sched, plat_real, lat, lon,
                               trip_init_utc AS init_sched_dep_utc, seq, message_codes
                        FROM _month_raw_all
                        WHERE time_schedule_utc >= {tail_start_utc}
                    ) TO '{prev_tail_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
                    """
                )

                # Build month-scoped final stops table (strictly from is_final == True, tie-breaking latest update_timestamp)
                con.execute(
                    """
                    CREATE OR REPLACE TEMP TABLE _month_final_events AS
                    WITH ranked AS (
                        SELECT
                            *,
                            ROW_NUMBER() OVER (
                                PARTITION BY rid, seq, is_arrival
                                ORDER BY update_timestamp_utc DESC
                            ) AS rn
                        FROM _month_raw_all
                        WHERE is_final = true
                    )
                    SELECT * FROM ranked WHERE rn = 1
                    """
                )

                con.execute(
                    """
                    CREATE OR REPLACE TEMP TABLE _month_stops_final AS
                    WITH arr_e AS (
                        SELECT * FROM _month_final_events WHERE is_arrival = true
                    ),
                    dep_e AS (
                        SELECT * FROM _month_final_events WHERE is_arrival = false
                    ),
                    all_keys AS (
                        SELECT rid, seq FROM arr_e
                        UNION
                        SELECT rid, seq FROM dep_e
                    )
                    SELECT
                        COALESCE(a.id, d.id) AS id,
                        k.rid,
                        k.seq,
                        COALESCE(a.eva_clean, d.eva_clean) AS eva_clean,
                        COALESCE(e.station_key, 'eva_' || COALESCE(a.eva_clean, d.eva_clean)) AS station_key,
                        COALESCE(e.canonical_name, 'eva_' || COALESCE(a.eva_clean, d.eva_clean)) AS station_name,
                        COALESCE(a.lat, d.lat, e.lat) AS lat,
                        COALESCE(a.lon, d.lon, e.lon) AS lon,
                        COALESCE(a.train_type, d.train_type) AS train_type,
                        COALESCE(a.train_cat, d.train_cat) AS train_cat,
                        COALESCE(a.line_clean, d.line_clean) AS line_clean,
                        COALESCE(a.train_number, d.train_number) AS train_number,
                        COALESCE(a.train_owner, d.train_owner) AS train_owner,
                        a.time_schedule_utc AS arr_plan_utc,
                        timezone('Europe/Berlin', timezone('UTC', a.time_schedule_utc)) AS arr_plan_local,
                        COALESCE(
                            a.time_real_utc,
                            CASE WHEN a.time_schedule_utc IS NOT NULL AND a.delay_sec IS NOT NULL
                                 THEN a.time_schedule_utc + CAST(ROUND(a.delay_sec) AS BIGINT) * INTERVAL '1 second'
                                 ELSE a.time_schedule_utc END
                        ) AS arr_act_utc,
                        CASE WHEN a.id IS NOT NULL THEN COALESCE(a.is_cancelled, false) ELSE false END AS arr_canceled,
                        a.delay_sec AS arr_delay_sec,
                        a.update_timestamp_utc AS arr_final_update_ts_utc,
                        d.time_schedule_utc AS dep_plan_utc,
                        timezone('Europe/Berlin', timezone('UTC', d.time_schedule_utc)) AS dep_plan_local,
                        COALESCE(
                            d.time_real_utc,
                            CASE WHEN d.time_schedule_utc IS NOT NULL AND d.delay_sec IS NOT NULL
                                 THEN d.time_schedule_utc + CAST(ROUND(d.delay_sec) AS BIGINT) * INTERVAL '1 second'
                                 ELSE d.time_schedule_utc END
                        ) AS dep_act_utc,
                        CASE WHEN d.id IS NOT NULL THEN COALESCE(d.is_cancelled, false) ELSE false END AS dep_canceled,
                        d.delay_sec AS dep_delay_sec,
                        d.update_timestamp_utc AS dep_final_update_ts_utc,
                        COALESCE(a.plat_sched, d.plat_sched) AS plat_sched,
                        COALESCE(a.dwell_time_schedule, d.dwell_time_schedule) AS dwell_time_schedule
                    FROM all_keys k
                    LEFT JOIN arr_e a ON k.rid = a.rid AND k.seq = a.seq
                    LEFT JOIN dep_e d ON k.rid = d.rid AND k.seq = d.seq
                    LEFT JOIN ref_eva e ON COALESCE(a.eva_clean, d.eva_clean) = e.eva_clean
                    """
                )
                con.execute("DROP TABLE IF EXISTS _month_final_events")

                # Emit month's primary final stops (scheduled in current month) to _aux_stops_final.parquet
                if not train_only_preserve_aux:
                    month_stops_tbl = con.sql(
                        f"""
                        SELECT * FROM _month_stops_final
                        WHERE COALESCE(arr_plan_local, dep_plan_local) >= TIMESTAMP '{m_start_str} 00:00:00'
                          AND COALESCE(arr_plan_local, dep_plan_local) <= TIMESTAMP '{m_end_str} 23:59:59'
                        """
                    ).to_arrow_table()
                    _append_arrow("aux_stops", month_stops_tbl, aux_stops_path)

                # Build deduplicated causal update stream for current month (precomputes d_ris_vel_per_h & d_ris_update_count)
                con.execute(
                    """
                    CREATE OR REPLACE TEMP TABLE _month_updates AS
                    WITH dedup AS (
                        SELECT
                            id, rid, seq, is_arrival, update_timestamp_utc,
                            ARG_MAX(
                                COALESCE(delay_sec / 60.0, EXTRACT(EPOCH FROM (time_real_utc - time_schedule_utc)) / 60.0, 0.0),
                                is_final
                            ) AS d_ris,
                            ARG_MAX(is_cancelled, is_final) AS is_cancelled,
                            ARG_MAX(plat_sched, is_final) AS plat_sched,
                            ARG_MAX(plat_real, is_final) AS plat_real,
                            ARG_MAX(message_codes, is_final) AS message_codes,
                            ARG_MAX(time_schedule_utc, is_final) AS time_schedule_utc
                        FROM _month_raw_all
                        GROUP BY 1, 2, 3, 4, 5
                    ),
                    with_lag AS (
                        SELECT
                            *,
                            LAG(d_ris) OVER (PARTITION BY rid, seq, is_arrival ORDER BY update_timestamp_utc ASC) AS d_ris_prev,
                            LAG(update_timestamp_utc) OVER (PARTITION BY rid, seq, is_arrival ORDER BY update_timestamp_utc ASC) AS ts_prev,
                            CAST(ROW_NUMBER() OVER (PARTITION BY rid, seq, is_arrival ORDER BY update_timestamp_utc ASC) AS SMALLINT) AS upd_count
                        FROM dedup
                    )
                    SELECT
                        id, rid, seq, is_arrival, update_timestamp_utc, time_schedule_utc,
                        d_ris,
                        is_cancelled,
                        plat_sched,
                        plat_real,
                        CAST(CASE WHEN plat_real IS NOT NULL AND plat_sched IS NOT NULL AND plat_real != plat_sched
                                  THEN 1 ELSE 0 END AS TINYINT) AS plat_changed,
                        upd_count,
                        CAST(CASE WHEN upd_count >= 2 AND d_ris IS NOT NULL AND d_ris_prev IS NOT NULL
                                  THEN GREATEST(-120.0, LEAST(120.0,
                                      (d_ris - d_ris_prev) / GREATEST(EXTRACT(EPOCH FROM (update_timestamp_utc - ts_prev)) / 3600.0, 1.0 / 60.0)
                                  ))
                                  ELSE NULL END AS FLOAT) AS d_ris_vel_per_h,
                        message_codes
                    FROM with_lag
                    """
                )
                con.execute("DROP TABLE IF EXISTS _month_raw_all")

                # Emit sparse cancellation / platform-change timeline (full history for ever-flagged ids so un-cancels/reverts work)
                if not train_only_preserve_aux:
                    sparse_chg_tbl = con.sql(
                        f"""
                        WITH flagged AS (
                            SELECT DISTINCT id, is_arrival
                            FROM _month_updates
                            WHERE is_cancelled OR plat_changed = 1
                        )
                        SELECT u.id, u.rid, u.seq, u.is_arrival, u.update_timestamp_utc AS ris_ts_utc,
                               u.is_cancelled, u.plat_sched, u.plat_real, u.plat_changed
                        FROM _month_updates u
                        JOIN flagged f ON u.id = f.id AND u.is_arrival = f.is_arrival
                        WHERE timezone('Europe/Berlin', timezone('UTC', u.time_schedule_utc)) >= TIMESTAMP '{m_start_str} 00:00:00'
                          AND timezone('Europe/Berlin', timezone('UTC', u.time_schedule_utc)) <= TIMESTAMP '{m_end_str} 23:59:59'
                        """
                    ).to_arrow_table()
                    _append_arrow("aux_chg", sparse_chg_tbl, aux_chg_path)

                    # Emit test-window updates for transfers_test & sample_routes_test (disjoint by window)
                    if w_end >= test_start_d - timedelta(days=2) and w_start <= test_end_d + timedelta(days=1):
                        test_upd_tbl = con.sql(
                            f"""
                            SELECT id, rid, seq, is_arrival, update_timestamp_utc, d_ris, is_cancelled,
                                   plat_sched, plat_real, plat_changed, upd_count, d_ris_vel_per_h, message_codes
                            FROM _month_updates
                            WHERE timezone('Europe/Berlin', timezone('UTC', time_schedule_utc)) >= TIMESTAMP '{m_start_str} 00:00:00'
                              AND timezone('Europe/Berlin', timezone('UTC', time_schedule_utc)) <= TIMESTAMP '{m_end_str} 23:59:59'
                              AND timezone('Europe/Berlin', timezone('UTC', time_schedule_utc)) >= TIMESTAMP '{test_start} 00:00:00' - INTERVAL '48 hours'
                              AND timezone('Europe/Berlin', timezone('UTC', time_schedule_utc)) <= TIMESTAMP '{test_end} 23:59:59' + INTERVAL '6 hours'
                            """
                        ).to_arrow_table()
                        _append_arrow("aux_test_upd", test_upd_tbl, aux_test_upd_path)

                # Process chunks within this month
                for d_s, d_e, sp_name in chunks:
                    d_s_str = d_s.isoformat()
                    d_e_str = d_e.isoformat()

                    # Causal prior: for train chunks use < d_s; for val/test use <= train_end (i.e. < val_start)
                    prior_cutoff = d_s if sp_name == "train_v5" else val_start_d
                    _build_running_prior_tables(con, prior_cutoff)

                    ice_pm, re_pm, rbs_pm, w_ice, w_re, w_rbs = split_pm[sp_name]

                    con.execute(
                        f"""
                        CREATE OR REPLACE TEMP TABLE _chunk_cutoffs AS
                        SELECT ts AS t_now_local,
                               timezone('UTC', timezone('Europe/Berlin', ts)) AS t_now_utc
                        FROM unnest(generate_series(
                            TIMESTAMP '{d_s_str} 00:00:00',
                            TIMESTAMP '{d_e_str} 23:59:59',
                            INTERVAL '{cutoff_step_min} minutes'
                        )) AS g(ts)
                        QUALIFY ROW_NUMBER() OVER (
                            PARTITION BY timezone('UTC', timezone('Europe/Berlin', ts))
                            ORDER BY ts
                        ) = 1
                        """
                    )

                    def _run_snapshot_query(extra_where: str, apply_sampling: bool, out_split_label: str, include_weight: bool) -> pa.Table:
                        samp_clause = (
                            f"""
                            AND (
                                (r.train_cat IN ('ICE', 'IC') AND abs(hash(r.id || CAST(c.t_now_utc AS VARCHAR))) % 1000 < {ice_pm})
                                OR (r.train_cat = 'RE' AND abs(hash(r.id || CAST(c.t_now_utc AS VARCHAR))) % 1000 < {re_pm})
                                OR (r.train_cat IN ('RB', 'S') AND abs(hash(r.id || CAST(c.t_now_utc AS VARCHAR))) % 1000 < {rbs_pm})
                            )
                            """
                            if apply_sampling
                            else ""
                        )
                        w_col_sql = (
                            f""", CAST(CASE WHEN r.train_cat IN ('ICE', 'IC') THEN {w_ice}
                                           WHEN r.train_cat = 'RE' THEN {w_re}
                                           ELSE {w_rbs} END AS FLOAT) AS train_sample_weight"""
                            if include_weight
                            else ""
                        )
                        sql = f"""
                        WITH targets AS (
                            SELECT
                                c.t_now_local,
                                c.t_now_utc,
                                r.id,
                                r.rid,
                                r.seq,
                                r.eva_clean,
                                r.station_key,
                                r.station_name,
                                r.lat,
                                r.lon,
                                r.train_type,
                                r.train_cat,
                                r.line_clean AS line_number,
                                r.train_number,
                                r.train_owner,
                                r.arr_plan_local,
                                r.dep_plan_local,
                                r.arr_plan_utc,
                                r.dep_plan_utc,
                                r.arr_act_utc,
                                r.arr_canceled,
                                r.arr_delay_sec,
                                CAST(r.arr_plan_local AS DATE) AS service_date,
                                CAST(EXTRACT(EPOCH FROM (r.arr_plan_utc - c.t_now_utc)) / 60.0 AS FLOAT) AS h_arr_min
                            FROM _chunk_cutoffs c
                            JOIN _month_stops_final r
                              ON r.arr_plan_utc BETWEEN c.t_now_utc + INTERVAL '5 minutes' AND c.t_now_utc + INTERVAL '210 minutes'
                            WHERE r.arr_plan_local >= TIMESTAMP '{d_s_str} 00:00:00'
                              AND r.arr_plan_local <= TIMESTAMP '{d_e_str} 23:59:59'
                              AND r.arr_plan_utc IS NOT NULL
                              {extra_where}
                              {samp_clause}
                        ),
                        target_rids AS (
                            SELECT DISTINCT rid, t_now_utc FROM targets
                        ),
                        with_ris AS (
                            SELECT
                                t.*,
                                u.update_timestamp_utc AS ris_ts_utc,
                                u.d_ris AS ris_d,
                                u.is_cancelled AS ris_is_canceled,
                                u.plat_changed AS ris_plat_changed,
                                u.d_ris_vel_per_h,
                                COALESCE(u.upd_count, 0::SMALLINT) AS d_ris_update_count
                            FROM targets t
                            ASOF LEFT JOIN _month_updates u
                              ON t.id = u.id
                             AND u.is_arrival = true
                             AND t.t_now_utc >= u.update_timestamp_utc
                        ),
                        -- Latest causal update <= t_now_utc for every stop-event on target trips (for upstream platform_changed & stop/trip msg codes)
                        trip_causal_latest AS (
                            SELECT
                                tr.rid,
                                tr.t_now_utc,
                                u.seq AS u_seq,
                                u.is_arrival AS u_is_arr,
                                ARG_MAX(u.plat_changed, u.update_timestamp_utc) AS latest_plat_changed,
                                ARG_MAX(u.message_codes, u.update_timestamp_utc) AS latest_msgs
                            FROM target_rids tr
                            JOIN _month_updates u
                              ON tr.rid = u.rid
                             AND u.update_timestamp_utc <= tr.t_now_utc
                            GROUP BY 1, 2, 3, 4
                        ),
                        target_plat_up AS (
                            SELECT
                                t.id,
                                t.t_now_utc,
                                CAST(COALESCE(MAX(tcl.latest_plat_changed), 0) AS TINYINT) AS platform_changed_upstream
                            FROM targets t
                            JOIN trip_causal_latest tcl
                              ON t.rid = tcl.rid
                             AND t.t_now_utc = tcl.t_now_utc
                             AND tcl.u_seq < t.seq
                            GROUP BY 1, 2
                        ),
                        target_msg_agg AS (
                            SELECT
                                t.id,
                                t.t_now_utc,
                                list_distinct(flatten(list(tcl.latest_msgs))) AS all_codes
                            FROM targets t
                            JOIN trip_causal_latest tcl
                              ON t.rid = tcl.rid
                             AND t.t_now_utc = tcl.t_now_utc
                             AND (tcl.u_seq < t.seq OR (tcl.u_seq = t.seq AND tcl.u_is_arr = true))
                            GROUP BY 1, 2
                        ),
                        up_joined AS (
                            SELECT
                                t.id,
                                t.t_now_utc,
                                u.seq AS u_seq,
                                CASE WHEN NOT u.arr_canceled AND u.arr_plan_utc IS NOT NULL
                                          AND u.arr_act_utc <= t.t_now_utc - INTERVAL '90 seconds'
                                          AND (u.arr_final_update_ts_utc IS NULL OR u.arr_final_update_ts_utc <= t.t_now_utc)
                                     THEN u.arr_act_utc END AS u_arr_ts,
                                CASE WHEN NOT u.arr_canceled AND u.arr_plan_utc IS NOT NULL
                                          AND u.arr_act_utc <= t.t_now_utc - INTERVAL '90 seconds'
                                          AND (u.arr_final_update_ts_utc IS NULL OR u.arr_final_update_ts_utc <= t.t_now_utc)
                                     THEN EXTRACT(EPOCH FROM (u.arr_act_utc - u.arr_plan_utc)) / 60.0 END AS u_arr_d,
                                CASE WHEN NOT u.dep_canceled AND u.dep_plan_utc IS NOT NULL
                                          AND u.dep_act_utc <= t.t_now_utc - INTERVAL '90 seconds'
                                          AND (u.dep_final_update_ts_utc IS NULL OR u.dep_final_update_ts_utc <= t.t_now_utc)
                                     THEN u.dep_act_utc END AS u_dep_ts,
                                CASE WHEN NOT u.dep_canceled AND u.dep_plan_utc IS NOT NULL
                                          AND u.dep_act_utc <= t.t_now_utc - INTERVAL '90 seconds'
                                          AND (u.dep_final_update_ts_utc IS NULL OR u.dep_final_update_ts_utc <= t.t_now_utc)
                                     THEN EXTRACT(EPOCH FROM (u.dep_act_utc - u.dep_plan_utc)) / 60.0 END AS u_dep_d
                            FROM targets t
                            JOIN _month_stops_final u
                              ON t.rid = u.rid
                             AND u.seq < t.seq
                             AND LEAST(COALESCE(u.arr_act_utc, u.dep_act_utc), COALESCE(u.dep_act_utc, u.arr_act_utc)) <= t.t_now_utc - INTERVAL '90 seconds'
                        ),
                        up_valid AS (
                            SELECT
                                id, t_now_utc, u_seq,
                                COALESCE(u_dep_ts, u_arr_ts) AS obs_ts,
                                COALESCE(u_dep_d, u_arr_d) AS obs_d,
                                u_arr_ts, u_arr_d, u_dep_ts, u_dep_d
                            FROM up_joined
                            WHERE u_arr_ts IS NOT NULL OR u_dep_ts IS NOT NULL
                        ),
                        up_agg AS (
                            SELECT
                                id,
                                t_now_utc,
                                CAST(COUNT(*) AS SMALLINT) AS elapsed_stops,
                                MAX(obs_ts) AS t_actual_used_max_utc,
                                ARG_MAX(obs_d, {{'ts': obs_ts, 'seq': u_seq}}) AS d_obs_upstream,
                                ARG_MIN(obs_d, {{'ts': obs_ts, 'seq': u_seq}}) AS d_obs_first,
                                MIN(obs_ts) AS t_obs_first_utc,
                                ARG_MAX(u_arr_d, {{'ts': u_arr_ts, 'seq': u_seq}}) FILTER (WHERE u_arr_ts IS NOT NULL) AS d_obs_arr_last,
                                ARG_MAX(u_dep_d, {{'ts': u_dep_ts, 'seq': u_seq}}) FILTER (WHERE u_dep_ts IS NOT NULL) AS d_obs_dep_last,
                                ARG_MAX(u_seq, {{'ts': obs_ts, 'seq': u_seq}}) AS last_obs_seq,
                                ARG_MAX(u_arr_d - u_dep_d, {{'ts': u_dep_ts, 'seq': u_seq}}) FILTER (WHERE u_arr_ts IS NOT NULL AND u_dep_ts IS NOT NULL) AS dwell_recovery_min
                            FROM up_valid
                            GROUP BY 1, 2
                        ),
                        hub_pulse AS (
                            SELECT
                                c.t_now_utc,
                                r.station_key,
                                CAST(AVG(CASE WHEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 >= 6.0 THEN 1.0 ELSE 0.0 END) AS FLOAT) AS hub_late_rate_at_tnow
                            FROM _chunk_cutoffs c
                            JOIN _month_stops_final r
                              ON r.arr_act_utc BETWEEN c.t_now_utc - INTERVAL '60 minutes' AND c.t_now_utc - INTERVAL '90 seconds'
                            WHERE NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL
                              AND (r.arr_final_update_ts_utc IS NULL OR r.arr_final_update_ts_utc <= c.t_now_utc)
                            GROUP BY 1, 2
                        ),
                        fv_obs AS (
                            SELECT
                                c.t_now_utc,
                                r.rid,
                                ARG_MAX(
                                    CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL
                                              AND r.dep_act_utc <= c.t_now_utc - INTERVAL '90 seconds'
                                              AND (r.dep_final_update_ts_utc IS NULL OR r.dep_final_update_ts_utc <= c.t_now_utc)
                                              THEN EXTRACT(EPOCH FROM (r.dep_act_utc - r.dep_plan_utc)) / 60.0
                                         WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL
                                              AND r.arr_act_utc <= c.t_now_utc - INTERVAL '90 seconds'
                                              AND (r.arr_final_update_ts_utc IS NULL OR r.arr_final_update_ts_utc <= c.t_now_utc)
                                              THEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 END,
                                    {{'ts': CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL
                                                      AND r.dep_act_utc <= c.t_now_utc - INTERVAL '90 seconds'
                                                      AND (r.dep_final_update_ts_utc IS NULL OR r.dep_final_update_ts_utc <= c.t_now_utc)
                                                      THEN r.dep_act_utc
                                                 WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL
                                                      AND r.arr_act_utc <= c.t_now_utc - INTERVAL '90 seconds'
                                                      AND (r.arr_final_update_ts_utc IS NULL OR r.arr_final_update_ts_utc <= c.t_now_utc)
                                                      THEN r.arr_act_utc END,
                                      'seq': r.seq}}
                                ) AS fv_last_delay,
                                MAX(CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL
                                              AND r.dep_act_utc <= c.t_now_utc - INTERVAL '90 seconds'
                                              AND (r.dep_final_update_ts_utc IS NULL OR r.dep_final_update_ts_utc <= c.t_now_utc)
                                              THEN r.dep_act_utc
                                         WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL
                                              AND r.arr_act_utc <= c.t_now_utc - INTERVAL '90 seconds'
                                              AND (r.arr_final_update_ts_utc IS NULL OR r.arr_final_update_ts_utc <= c.t_now_utc)
                                              THEN r.arr_act_utc END) AS fv_obs_max_utc
                            FROM _chunk_cutoffs c
                            JOIN _month_stops_final r
                              ON r.train_cat IN ('ICE', 'IC')
                             AND (
                                 (NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL
                                  AND r.dep_act_utc BETWEEN c.t_now_utc - INTERVAL '60 minutes' AND c.t_now_utc - INTERVAL '90 seconds'
                                  AND (r.dep_final_update_ts_utc IS NULL OR r.dep_final_update_ts_utc <= c.t_now_utc))
                                 OR
                                 (NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL
                                  AND r.arr_act_utc BETWEEN c.t_now_utc - INTERVAL '60 minutes' AND c.t_now_utc - INTERVAL '90 seconds'
                                  AND (r.arr_final_update_ts_utc IS NULL OR r.arr_final_update_ts_utc <= c.t_now_utc))
                             )
                            GROUP BY 1, 2
                            HAVING fv_last_delay >= 10.0
                        ),
                        fv_stops AS (
                            SELECT
                                f.t_now_utc,
                                f.rid AS fv_rid,
                                s.eva_clean,
                                COALESCE(s.arr_plan_utc, s.dep_plan_utc) AS fv_sched_utc,
                                f.fv_last_delay,
                                f.fv_obs_max_utc
                            FROM fv_obs f
                            JOIN _month_stops_final s ON s.rid = f.rid
                            WHERE COALESCE(s.arr_plan_utc, s.dep_plan_utc) BETWEEN f.t_now_utc - INTERVAL '30 minutes' AND f.t_now_utc + INTERVAL '210 minutes'
                        ),
                        target_rem_stops AS (
                            SELECT
                                t.id,
                                t.t_now_utc,
                                t.rid,
                                t.arr_plan_utc AS target_arr_utc,
                                m.eva_clean AS m_eva_clean,
                                COALESCE(m.arr_plan_utc, m.dep_plan_utc) AS m_sched_utc
                            FROM targets t
                            JOIN _month_stops_final m
                              ON t.rid = m.rid
                             AND m.seq <= t.seq
                             AND COALESCE(m.arr_plan_utc, m.dep_plan_utc) BETWEEN t.t_now_utc - INTERVAL '10 minutes' AND t.arr_plan_utc
                            WHERE t.train_cat IN ('RE', 'RB', 'S')
                        ),
                        ko_agg AS (
                            SELECT
                                tr.id,
                                tr.t_now_utc,
                                CAST(COUNT(DISTINCT fs.fv_rid) AS SMALLINT) AS n_conflict_fv_late,
                                CAST(MAX(fs.fv_last_delay) AS FLOAT) AS max_conflict_fv_delay,
                                MAX(fs.fv_obs_max_utc) AS knockon_fv_obs_max_utc
                            FROM target_rem_stops tr
                            JOIN fv_stops fs
                              ON tr.t_now_utc = fs.t_now_utc
                             AND tr.m_eva_clean = fs.eva_clean
                             AND fs.fv_rid != tr.rid
                             AND fs.fv_sched_utc BETWEEN tr.m_sched_utc - INTERVAL '25 minutes' AND tr.m_sched_utc + INTERVAL '10 minutes'
                             AND fs.fv_sched_utc BETWEEN tr.t_now_utc - INTERVAL '30 minutes' AND tr.target_arr_utc
                            GROUP BY 1, 2
                        )
                        SELECT
                            r.id,
                            r.rid AS ride_instance_id,
                            r.service_date,
                            '{out_split_label}' AS split,
                            r.t_now_utc,
                            r.t_now_local,
                            r.arr_plan_utc AS t_sched_arr_utc,
                            r.dep_plan_utc AS t_sched_dep_utc,
                            r.arr_plan_local AS t_sched_arr_local,
                            r.dep_plan_local AS t_sched_dep_local,
                            r.h_arr_min,
                            CASE
                                WHEN r.h_arr_min < 30.0 THEN '15m'
                                WHEN r.h_arr_min < 65.0 THEN '45m'
                                WHEN r.h_arr_min < 130.0 THEN '90m'
                                ELSE '180m'
                            END AS horizon_bucket,
                            CAST(CASE WHEN NOT r.arr_canceled
                                      THEN COALESCE(r.arr_delay_sec / 60.0, EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0)
                                      ELSE NULL END AS FLOAT) AS y_delay_min,
                            CAST(r.arr_canceled AS TINYINT) AS y_canceled,
                            CAST(CASE WHEN NOT r.arr_canceled
                                      THEN COALESCE(r.arr_delay_sec / 60.0, EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0)
                                           - COALESCE(r.ris_d, 0.0)
                                      ELSE NULL END AS FLOAT) AS y_ris_residual,
                            r.station_key,
                            r.station_name,
                            r.eva_clean AS eva,
                            r.lat,
                            r.lon,
                            r.train_type,
                            r.train_cat,
                            r.line_number,
                            r.train_number,
                            r.train_owner,
                            r.seq AS stop_seq,
                            CAST({tod_sql('r.arr_plan_local')} AS TINYINT) AS tod_bucket,
                            CAST(CASE WHEN EXTRACT(ISODOW FROM r.arr_plan_local) >= 6 THEN 1 ELSE 0 END AS TINYINT) AS is_weekend,
                            CAST(CASE WHEN r.ris_ts_utc IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_ris_snapshot,
                            r.ris_ts_utc AS ris_snapshot_ts_utc,
                            CAST(CASE WHEN r.ris_ts_utc IS NOT NULL
                                      THEN GREATEST(0.0, EXTRACT(EPOCH FROM (r.t_now_utc - r.ris_ts_utc)) / 60.0) ELSE NULL END AS FLOAT) AS ris_age_min,
                            CAST(COALESCE(r.ris_d, 0.0) AS FLOAT) AS d_ris,
                            CAST(CASE WHEN COALESCE(r.ris_is_canceled, false) THEN 1 ELSE 0 END AS TINYINT) AS is_canceled_ris,
                            CAST(COALESCE(r.ris_plat_changed, 0) AS TINYINT) AS is_platform_changed,
                            CAST(CASE WHEN u.id IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_obs_upstream,
                            u.t_actual_used_max_utc,
                            CAST(CASE WHEN u.t_actual_used_max_utc IS NOT NULL
                                      THEN GREATEST(0.0, EXTRACT(EPOCH FROM (r.t_now_utc - u.t_actual_used_max_utc)) / 60.0) ELSE NULL END AS FLOAT) AS obs_age_min,
                            CAST(u.d_obs_upstream AS FLOAT) AS d_obs_upstream,
                            CAST(u.d_obs_arr_last AS FLOAT) AS d_obs_arr_last,
                            CAST(u.d_obs_dep_last AS FLOAT) AS d_obs_dep_last,
                            CAST(CASE WHEN u.id IS NOT NULL
                                       AND u.t_actual_used_max_utc > u.t_obs_first_utc
                                       AND EXTRACT(EPOCH FROM (u.t_actual_used_max_utc - u.t_obs_first_utc)) / 60.0 >= 5.0
                                      THEN (u.d_obs_upstream - u.d_obs_first) / (EXTRACT(EPOCH FROM (u.t_actual_used_max_utc - u.t_obs_first_utc)) / 60.0)
                                      ELSE 0.0 END AS FLOAT) AS v_delay,
                            CAST(u.dwell_recovery_min AS FLOAT) AS dwell_recovery_min,
                            CAST(COALESCE(u.elapsed_stops, 0) AS SMALLINT) AS elapsed_stops,
                            CAST(CASE WHEN u.last_obs_seq IS NOT NULL THEN r.seq - u.last_obs_seq ELSE r.seq END AS SMALLINT) AS stops_remaining,
                            CAST(CASE WHEN r.train_cat IN ('RE', 'RB', 'S') AND COALESCE(k.n_conflict_fv_late, 0) > 0 THEN 1 ELSE 0 END AS TINYINT) AS knockon_upstream_ice_late,
                            CAST(COALESCE(k.n_conflict_fv_late, 0) AS SMALLINT) AS n_conflict_fv_late,
                            CAST(COALESCE(k.max_conflict_fv_delay, 0.0) AS FLOAT) AS max_conflict_fv_delay,
                            k.knockon_fv_obs_max_utc,
                            CAST(COALESCE(hp.hub_late_rate_at_tnow, 0.0) AS FLOAT) AS hub_late_rate_at_tnow,
                            CAST(COALESCE(sp.hist_sep_mean_delay, ccat.cat_mean_delay) AS DOUBLE) AS hist_sep_mean_delay,
                            CAST(COALESCE(sp.hist_sep_gt6_rate, ccat.cat_gt6_rate) AS DOUBLE) AS hist_sep_gt6_rate,
                            CAST(COALESCE(sp.hist_sep_cancel_rate, ccat.cat_cancel_rate) AS DOUBLE) AS hist_sep_cancel_rate,
                            -- New v5 raw causal columns
                            CAST(r.d_ris_vel_per_h AS FLOAT) AS d_ris_vel_per_h,
                            CAST(r.d_ris_update_count AS SMALLINT) AS d_ris_update_count,
                            CAST(COALESCE(r.ris_plat_changed, 0) AS TINYINT) AS platform_changed,
                            CAST(COALESCE(pu.platform_changed_upstream, 0) AS TINYINT) AS platform_changed_upstream,
                            CAST(CASE WHEN len(COALESCE(ma.all_codes, []::SMALLINT[])) > 0 THEN 1 ELSE 0 END AS TINYINT) AS has_msg_code,
                            CAST(len(COALESCE(ma.all_codes, []::SMALLINT[])) AS SMALLINT) AS n_msg_codes,
                            CAST(CASE WHEN list_has_any(COALESCE(ma.all_codes, []::SMALLINT[]), [{msg_infra_sql}]::SMALLINT[]) THEN 1 ELSE 0 END AS TINYINT) AS msg_infra_fault,
                            CAST(CASE WHEN list_has_any(COALESCE(ma.all_codes, []::SMALLINT[]), [{msg_stock_sql}]::SMALLINT[]) THEN 1 ELSE 0 END AS TINYINT) AS msg_rolling_stock,
                            CAST(CASE WHEN list_has_any(COALESCE(ma.all_codes, []::SMALLINT[]), [{msg_disp_sql}]::SMALLINT[]) THEN 1 ELSE 0 END AS TINYINT) AS msg_dispatch_congestion,
                            CAST(CASE WHEN list_has_any(COALESCE(ma.all_codes, []::SMALLINT[]), [{msg_wx_sql}]::SMALLINT[]) THEN 1 ELSE 0 END AS TINYINT) AS msg_weather_external,
                            CAST(CASE WHEN COALESCE(r.ris_is_canceled, false)
                                           OR list_has_any(COALESCE(ma.all_codes, []::SMALLINT[]), [{msg_can_sql}]::SMALLINT[])
                                      THEN 1 ELSE 0 END AS TINYINT) AS msg_cancellation_notice,
                            CAST(CASE WHEN len(COALESCE(ma.all_codes, []::SMALLINT[])) > 0
                                      THEN abs(hash(list_sort(ma.all_codes))) % 2147483647 ELSE 0 END AS INTEGER) AS msg_codes_hash
                            {w_col_sql}
                        FROM with_ris r
                        LEFT JOIN target_plat_up pu ON r.id = pu.id AND r.t_now_utc = pu.t_now_utc
                        LEFT JOIN target_msg_agg ma ON r.id = ma.id AND r.t_now_utc = ma.t_now_utc
                        LEFT JOIN up_agg u ON r.id = u.id AND r.t_now_utc = u.t_now_utc
                        LEFT JOIN ko_agg k ON r.id = k.id AND r.t_now_utc = k.t_now_utc
                        LEFT JOIN hub_pulse hp ON r.t_now_utc = hp.t_now_utc AND r.station_key = hp.station_key
                        LEFT JOIN ref_hist_priors sp ON r.station_key = sp.station_key AND r.train_cat = sp.train_cat
                        LEFT JOIN hist_cat_prior ccat ON r.train_cat = ccat.train_cat
                        """
                        return con.sql(sql).to_arrow_table()

                    tc = time.time()
                    if sp_name == "train_v5":
                        tbl = _run_snapshot_query("", True, "train_v5", True)
                        _append_arrow("train_v5", tbl, train_tmp_raw)
                        if tbl.num_rows > 0:
                            w_arr = tbl["train_sample_weight"].to_numpy(zero_copy_only=False)
                            train_weight_sum += float(np.sum(w_arr, dtype=np.float64))
                            for cat_v in tbl["train_cat"].to_pylist():
                                train_cats[cat_v] = train_cats.get(cat_v, 0) + 1
                                if cat_v in ("ICE", "IC"):
                                    train_fv_rows += 1

                        # Update causal running prior & EB sufficient statistics STRICTLY on train dates [d_s, d_e]
                        con.execute(
                            f"""
                            INSERT INTO _running_prior_agg
                            SELECT
                                CAST(arr_plan_local AS DATE) AS service_date,
                                station_key,
                                train_cat,
                                COUNT(*) AS n_tot,
                                SUM(CASE WHEN NOT arr_canceled THEN 1 ELSE 0 END) AS n_noncan,
                                SUM(CASE WHEN NOT arr_canceled THEN COALESCE(arr_delay_sec / 60.0, EXTRACT(EPOCH FROM (arr_act_utc - arr_plan_utc)) / 60.0) ELSE 0.0 END) AS sum_delay,
                                SUM(CASE WHEN NOT arr_canceled AND COALESCE(arr_delay_sec / 60.0, EXTRACT(EPOCH FROM (arr_act_utc - arr_plan_utc)) / 60.0) > 6.0 THEN 1 ELSE 0 END) AS n_gt6,
                                SUM(CASE WHEN arr_canceled THEN 1 ELSE 0 END) AS n_can
                            FROM _month_stops_final
                            WHERE arr_plan_local >= TIMESTAMP '{d_s_str} 00:00:00'
                              AND arr_plan_local <= TIMESTAMP '{d_e_str} 23:59:59'
                              AND arr_plan_utc IS NOT NULL
                            GROUP BY 1, 2, 3
                            """
                        )

                        if not train_only_preserve_aux:
                            eb_ev_tbl = con.sql(
                                f"""
                                WITH base AS (
                                    SELECT
                                        CAST(arr_plan_local AS DATE) AS sdate,
                                        station_key,
                                        train_cat AS cat,
                                        line_clean,
                                        {tod_sql('arr_plan_local')} AS tod,
                                        CASE WHEN EXTRACT(ISODOW FROM arr_plan_local) >= 6 THEN 1 ELSE 0 END AS is_wknd,
                                        {prog_sql('seq')} AS prog,
                                        CAST(arr_canceled AS INTEGER) AS canceled,
                                        COALESCE(arr_delay_sec / 60.0, EXTRACT(EPOCH FROM (arr_act_utc - arr_plan_utc)) / 60.0) AS delay_in_min
                                    FROM _month_stops_final
                                    WHERE arr_plan_local >= TIMESTAMP '{d_s_str} 00:00:00'
                                      AND arr_plan_local <= TIMESTAMP '{d_e_str} 23:59:59'
                                      AND arr_plan_utc IS NOT NULL
                                )
                                SELECT
                                    station_key, cat, line_clean, tod, is_wknd, prog, canceled,
                                    {delay_bin_sql('delay_in_min')} AS bin,
                                    COUNT(*) AS cnt,
                                    SUM(CASE WHEN canceled = 0 THEN GREATEST(0.0, LEAST(180.0, delay_in_min)) ELSE 0.0 END) AS sum_delay_clamped,
                                    MIN(sdate) AS min_d,
                                    MAX(sdate) AS max_d
                                FROM base
                                GROUP BY 1, 2, 3, 4, 5, 6, 7, 8
                                """
                            ).to_arrow_table()
                            _append_arrow("eb_events", eb_ev_tbl, eb_events_path)

                            eb_pair_tbl = con.sql(
                                f"""
                                WITH base AS (
                                    SELECT
                                        rid, seq, train_cat AS cat, line_clean,
                                        GREATEST(-15.0, LEAST(240.0, COALESCE(arr_delay_sec / 60.0, EXTRACT(EPOCH FROM (arr_act_utc - arr_plan_utc)) / 60.0))) AS d_clip
                                    FROM _month_stops_final
                                    WHERE arr_plan_local >= TIMESTAMP '{d_s_str} 00:00:00'
                                      AND arr_plan_local <= TIMESTAMP '{d_e_str} 23:59:59'
                                      AND arr_plan_utc IS NOT NULL
                                      AND NOT arr_canceled
                                ),
                                pairs AS (
                                    SELECT
                                        cat, line_clean, seq,
                                        LAG(seq) OVER (PARTITION BY rid ORDER BY seq) AS prev_seq,
                                        LAG(d_clip) OVER (PARTITION BY rid ORDER BY seq) AS prev_d,
                                        d_clip AS curr_d
                                    FROM base
                                )
                                SELECT
                                    cat, line_clean,
                                    COUNT(*) AS n_late,
                                    SUM(LEAST(30.0, GREATEST(-30.0, prev_d - curr_d))) AS sum_rec
                                FROM pairs
                                WHERE prev_d IS NOT NULL AND seq = prev_seq + 1 AND prev_d >= 3.0
                                GROUP BY 1, 2
                                """
                            ).to_arrow_table()
                            _append_arrow("eb_pairs", eb_pair_tbl, eb_pairs_path)

                    elif sp_name == "val":
                        tbl = _run_snapshot_query("", True, "val", False)
                        _append_arrow("val", tbl, val_out)
                    else:
                        tbl = _run_snapshot_query("", True, "test", False)
                        _append_arrow("test", tbl, test_out)

                        # Unsampled knockon_slice_test
                        ko_all = _run_snapshot_query("AND r.train_cat IN ('RE', 'RB', 'S')", False, "knockon_slice_test", False)
                        if ko_all.num_rows > 0:
                            con.register("_ko_tmp_tbl", ko_all)
                            ko_f = con.sql(
                                """
                                SELECT * FROM _ko_tmp_tbl
                                WHERE knockon_upstream_ice_late = 1
                                  AND is_canceled_ris = 0
                                  AND d_ris <= 2.0
                                  AND COALESCE(d_obs_upstream, 0.0) <= 2.0
                                """
                            ).to_arrow_table()
                            con.unregister("_ko_tmp_tbl")
                            _append_arrow("knockon", ko_f, ko_out)

                    print(
                        f"[{sp_name}] Chunk {d_s_str}..{d_e_str}: {tbl.num_rows:,} rows in {time.time() - tc:.2f}s",
                        flush=True,
                    )

                con.execute("DROP TABLE IF EXISTS _month_raw_all")
                con.execute("DROP TABLE IF EXISTS _month_final_events")
                con.execute("DROP TABLE IF EXISTS _month_stops_final")
                con.execute("DROP TABLE IF EXISTS _month_updates")

                # Clean up extracted dir for completed window immediately!
                if is_tar and w_idx in extracted_dirs:
                    shutil.rmtree(extracted_dirs.pop(w_idx), ignore_errors=True)
        finally:
            for d in extracted_dirs.values():
                shutil.rmtree(d, ignore_errors=True)

        # Close all active writers before reading/post-processing
        for k, w in writers.items():
            if w is not None:
                w.close()
                writers[k] = None

        # Ensure empty parquets exist if a slice had 0 rows (e.g. tiny synthetic test)
        if not train_tmp_raw.exists():
            raise RuntimeError(f"Zero training snapshot rows built over {train_start}..{train_end}")
        if not train_only_preserve_aux:
            if not val_out.exists() and counts["val"] == 0:
                pf_t = pq.ParquetFile(train_tmp_raw)
                empty_cols = [f for f in pf_t.schema_arrow if f.name != "train_sample_weight"]
                pq.write_table(pa.Table.from_pylist([], schema=pa.schema(empty_cols)), val_out, compression="zstd")
            if not test_out.exists() and counts["test"] == 0:
                pf_t = pq.ParquetFile(train_tmp_raw)
                empty_cols = [f for f in pf_t.schema_arrow if f.name != "train_sample_weight"]
                pq.write_table(pa.Table.from_pylist([], schema=pa.schema(empty_cols)), test_out, compression="zstd")
            if not ko_out.exists() and test_out.exists():
                pq.write_table(pq.ParquetFile(test_out).read().slice(0, 0), ko_out, compression="zstd")

        # Balance + normalize train_sample_weight
        train_stats = _balance_and_normalize_train(
            con,
            train_tmp_raw,
            train_out,
            max_train_rows=max_train_rows,
            total_rows=counts["train_v5"],
            fv_rows=train_fv_rows,
            weight_sum=train_weight_sum,
        )

        if train_only_preserve_aux:
            eb_payload = json.loads(eb_out_path.read_text(encoding="utf-8"))
            val_rows = int(pq.ParquetFile(val_out).metadata.num_rows)
            test_rows = int(pq.ParquetFile(test_out).metadata.num_rows)
            ko_rows = int(pq.ParquetFile(ko_out).metadata.num_rows)
            n_transfers = int(pq.ParquetFile(tr_out).metadata.num_rows)
            n_sample_routes = int(pq.ParquetFile(sr_out).metadata.num_rows)
        else:
            # Fit causal EB priors strictly on train
            eb_payload = _finalize_eb_model_v5(
                con,
                eb_events_path,
                eb_pairs_path,
                eb_out_path,
                train_start=train_start,
                train_end=train_end,
            )

            # Build transfers_test.parquet and sample_routes_test.parquet from test window
            n_transfers = _build_transfers_test_v5(
                con,
                aux_stops_path,
                aux_test_upd_path,
                tr_out,
                test_start=test_start,
                test_end=test_end,
                is_smoke=is_smoke,
            )
            n_sample_routes = _build_sample_routes_test_v5(
                con,
                aux_stops_path,
                aux_test_upd_path,
                sr_out,
                test_start=test_start,
                test_end=test_end,
                is_smoke=is_smoke,
            )
            val_rows = counts["val"]
            test_rows = counts["test"]
            ko_rows = counts["knockon"]

        # Run strict zero-leakage & schema audit
        audit = run_verification_v5(
            con,
            output_dir=output_dir,
            eb_json_path=eb_out_path,
            train_end=train_end,
            val_start=val_start,
            test_start=test_start,
        )
        summary = {
            "train_rows": train_stats["rows"],
            "train_fv_rows": train_stats["fv_rows"],
            "train_rv_rows": train_stats["rv_rows"],
            "val_rows": val_rows,
            "test_rows": test_rows,
            "knockon_rows": ko_rows,
            "transfers_rows": n_transfers,
            "sample_routes_rows": n_sample_routes,
            "eb_events": eb_payload["meta"]["n_events"],
            "eb_path": str(eb_out_path),
            "audit": audit,
            "elapsed_s": round(time.time() - t_all, 2),
        }
        print(f"\n=== SNAPSHOTS V5 COMPLETE ({summary['elapsed_s']}s) ===", flush=True)
        return summary
    finally:
        for w in writers.values():
            if w is not None:
                try:
                    w.close()
                except Exception:
                    pass
        con.close()
        shutil.rmtree(tmp_work, ignore_errors=True)


def run_verification_v5(
    con: duckdb.DuckDBPyConnection,
    *,
    output_dir: Path,
    eb_json_path: Path,
    train_end: str,
    val_start: str,
    test_start: str,
) -> dict[str, Any]:
    """Verify zero temporal leakage, zero duplicates, split isolation, and v5 causal columns."""
    train_p = output_dir / "snapshots_train_v5.parquet"
    val_p = output_dir / "snapshots_val.parquet"
    test_p = output_dir / "snapshots_test.parquet"
    ko_p = output_dir / "knockon_slice_test.parquet"
    tr_p = output_dir / "transfers_test.parquet"
    sr_p = output_dir / "sample_routes_test.parquet"

    row = con.execute(
        f"""
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT (id, t_now_utc)) AS n_uniq,
            MIN(service_date) AS min_d,
            MAX(service_date) AS max_d,
            MAX(t_now_utc) AS max_tnow,
            MAX(t_sched_arr_utc) AS max_arr,
            SUM(CASE WHEN service_date > DATE '{train_end}' THEN 1 ELSE 0 END) AS date_leak,
            SUM(CASE WHEN ris_snapshot_ts_utc > t_now_utc THEN 1 ELSE 0 END) AS ris_leak,
            SUM(CASE WHEN t_actual_used_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END) AS obs_leak,
            SUM(CASE WHEN knockon_fv_obs_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END) AS ko_leak,
            SUM(CASE WHEN h_arr_min < 5.0 OR h_arr_min > 210.0 THEN 1 ELSE 0 END) AS h_oob,
            SUM(CASE WHEN train_sample_weight IS NULL OR isnan(train_sample_weight) OR isinf(train_sample_weight) OR train_sample_weight <= 0 THEN 1 ELSE 0 END) AS bad_w,
            AVG(train_sample_weight) AS mean_w,
            SUM(CASE WHEN d_ris_vel_per_h IS NOT NULL AND (d_ris_vel_per_h < -120.0 OR d_ris_vel_per_h > 120.0) THEN 1 ELSE 0 END) AS vel_oob
        FROM '{train_p}'
        """
    ).fetchone()
    n_rows, n_uniq, min_d, max_d, max_tnow, max_arr, date_leak, ris_leak, obs_leak, ko_leak, h_oob, bad_w, mean_w, vel_oob = row
    assert n_rows > 0, "snapshots_train_v5 is empty"
    assert n_rows == n_uniq, f"Duplicate (id, t_now_utc) in train_v5: {n_rows} vs {n_uniq}"
    assert date_leak == 0 and ris_leak == 0 and obs_leak == 0 and ko_leak == 0, (
        f"Train leakage: date={date_leak}, ris={ris_leak}, obs={obs_leak}, ko={ko_leak}"
    )
    assert h_oob == 0, f"Train horizon OOB: {h_oob}"
    assert bad_w == 0, f"Invalid train_sample_weight: {bad_w}"
    assert abs(float(mean_w) - 1.0) < 1e-3, f"Unnormalized mean_w: {mean_w}"
    assert vel_oob == 0, f"d_ris_vel_per_h OOB: {vel_oob}"

    cat_row = con.execute(
        f"""
        SELECT
            SUM(CASE WHEN train_cat IN ('ICE', 'IC') THEN 1 ELSE 0 END) AS n_fv,
            SUM(CASE WHEN train_cat NOT IN ('ICE', 'IC') THEN 1 ELSE 0 END) AS n_rv
        FROM '{train_p}'
        """
    ).fetchone()
    n_fv_tr = int(cat_row[0] or 0)
    n_rv_tr = int(cat_row[1] or 0)
    if n_rows >= 1000:
        assert n_fv_tr > 0 and n_rv_tr > 0, (
            f"snapshots_train_v5 must contain both FV and RV rows when n_rows={n_rows} (got fv={n_fv_tr}, rv={n_rv_tr})"
        )

    for split_name, p, min_exp in (("val", val_p, val_start), ("test", test_p, test_start)):
        r = con.execute(
            f"""
            SELECT COUNT(*), COUNT(DISTINCT (id, t_now_utc)),
                   MIN(service_date), MAX(service_date),
                   MIN(t_now_utc), MIN(t_sched_arr_utc),
                   SUM(CASE WHEN ris_snapshot_ts_utc > t_now_utc THEN 1 ELSE 0 END),
                   SUM(CASE WHEN t_actual_used_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END),
                   SUM(CASE WHEN knockon_fv_obs_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END),
                   SUM(CASE WHEN h_arr_min < 5.0 OR h_arr_min > 210.0 THEN 1 ELSE 0 END)
            FROM '{p}'
            """
        ).fetchone()
        if r[0] > 0:
            assert r[0] == r[1], f"{split_name} duplicate keys"
            assert str(r[2]) >= min_exp, f"{split_name} min_date {r[2]} < {min_exp}"
            assert r[6] == 0 and r[7] == 0 and r[8] == 0, f"{split_name} leakage: {r[6:9]}"
            assert r[9] == 0, f"{split_name} h_arr_min OOB"
            assert max_tnow < r[4], f"train max_tnow {max_tnow} >= {split_name} min_tnow {r[4]}"

    if ko_p.exists() and pq.ParquetFile(ko_p).metadata.num_rows > 0:
        ko_r = con.execute(
            f"""
            SELECT COUNT(*), COUNT(DISTINCT (id, t_now_utc)),
                   SUM(CASE WHEN ris_snapshot_ts_utc > t_now_utc THEN 1 ELSE 0 END),
                   SUM(CASE WHEN t_actual_used_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END),
                   SUM(CASE WHEN train_cat NOT IN ('RE', 'RB', 'S') OR is_canceled_ris != 0 OR d_ris > 2.0 OR COALESCE(d_obs_upstream, 0.0) > 2.0 OR knockon_upstream_ice_late != 1 THEN 1 ELSE 0 END)
            FROM '{ko_p}'
            """
        ).fetchone()
        assert ko_r[0] == ko_r[1] and ko_r[2] == 0 and ko_r[3] == 0 and ko_r[4] == 0, f"knockon audit failed: {ko_r}"

    if tr_p.exists() and pq.ParquetFile(tr_p).metadata.num_rows > 0:
        tr_r = con.execute(
            f"""
            SELECT COUNT(*), COUNT(DISTINCT (id_A, id_B, t_now_utc)),
                   SUM(CASE WHEN ris_snapshot_ts_A_utc > t_now_utc OR ris_snapshot_ts_B_utc > t_now_utc THEN 1 ELSE 0 END),
                   SUM(CASE WHEN t_obs_max_A_utc > t_now_utc - INTERVAL '90 seconds' OR t_obs_max_B_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END),
                   SUM(CASE WHEN sched_buffer_min < 2.0 OR sched_buffer_min > 45.0 THEN 1 ELSE 0 END)
            FROM '{tr_p}'
            """
        ).fetchone()
        assert tr_r[0] == tr_r[1] and tr_r[2] == 0 and tr_r[3] == 0 and tr_r[4] == 0, f"transfers audit failed: {tr_r}"

    if sr_p.exists() and pq.ParquetFile(sr_p).metadata.num_rows > 0:
        sr_r = con.execute(
            f"""
            SELECT COUNT(*),
                   SUM(CASE WHEN ris_snapshot_ts_utc > query_t_now_utc OR dep_ris_ts_utc > query_t_now_utc OR arr_ris_ts_utc > query_t_now_utc THEN 1 ELSE 0 END),
                   SUM(CASE WHEN t_actual_used_max_utc > query_t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END)
            FROM '{sr_p}'
            """
        ).fetchone()
        assert sr_r[1] == 0 and sr_r[2] == 0, f"sample_routes audit failed: {sr_r}"

    with eb_json_path.open("r", encoding="utf-8") as f:
        eb = json.load(f)
    assert eb["meta"]["max_date"] <= train_end

    return {"train_rows": int(n_rows), "train_min_date": str(min_d), "train_max_date": str(max_d), "mean_w": round(float(mean_w), 6)}


def generate_synthetic_bv_dataset(
    raw_dir: Path,
    *,
    all_12_months: bool = True,
    missing_month: int | None = None,
    fixed_t_now_utc: datetime | None = None,
    perturb_future: bool = False,
) -> Path:
    """Generate realistic 28-col Bahn-Vorhersage daily Parquets for smoke tests & leakage canaries."""
    raw_dir = Path(raw_dir)
    shutil.rmtree(raw_dir, ignore_errors=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 12/12 month schedule: 1 day/month Jan..Nov + Dec 01..03 (train), Dec 04..06 (val), Dec 17..19 (test)
    if all_12_months:
        days: list[date] = [date(2025, m, 15) for m in range(1, 12) if m != missing_month]
        if missing_month != 12:
            days += [
                date(2025, 12, 1), date(2025, 12, 2), date(2025, 12, 3),
                date(2025, 12, 4), date(2025, 12, 5), date(2025, 12, 6),
                date(2025, 12, 17), date(2025, 12, 18), date(2025, 12, 19),
            ]
    else:
        days = [
            date(2025, 12, 1), date(2025, 12, 2), date(2025, 12, 3),
            date(2025, 12, 4), date(2025, 12, 5),
            date(2025, 12, 17), date(2025, 12, 18),
        ]

    stations = [
        (8000207, 50.9430, 6.9587),   # Koeln Hbf
        (8000240, 50.0011, 8.2587),   # Mainz Hbf
        (8000105, 50.1071, 8.6638),   # Frankfurt(Main)Hbf
        (8000244, 49.4794, 8.4689),   # Mannheim Hbf
        (8000096, 48.7840, 9.1816),   # Stuttgart Hbf
        (8000191, 48.9935, 8.4022),   # Karlsruhe Hbf
        (8000156, 49.4036, 8.6754),   # Heidelberg Hbf
    ]

    bv_arrow_schema = pa.schema(
        [
            pa.field("trip_id", pa.int64()),
            pa.field("time_schedule", pa.timestamp("us")),
            pa.field("time_real", pa.timestamp("us")),
            pa.field("update_timestamp", pa.timestamp("us")),
            pa.field("delay", pa.int32()),
            pa.field("dwell_time_schedule", pa.int32()),
            pa.field("dwell_time_real", pa.int32()),
            pa.field("is_final", pa.bool_()),
            pa.field("is_arrival", pa.bool_()),
            pa.field("is_cancelled", pa.bool_()),
            pa.field("is_regional", pa.bool_()),
            pa.field("category", pa.string()),
            pa.field("number", pa.string()),
            pa.field("line", pa.string()),
            pa.field("operator", pa.string()),
            pa.field("stop_id", pa.int64()),
            pa.field("platform_id_schedule", pa.int64()),
            pa.field("platform_id_real", pa.int64()),
            pa.field("lat", pa.float64()),
            pa.field("lon", pa.float64()),
            pa.field("distance_traveled", pa.int32()),
            pa.field("initial_scheduled_departure", pa.timestamp("us")),
            pa.field("initial_stop_id", pa.int64()),
            pa.field("stop_sequence", pa.uint16()),
            pa.field("trip_headsign", pa.int64()),
            pa.field("is_betriebshalt", pa.bool_()),
            pa.field("pickup_drop_off_type", pa.int16()),
            pa.field("message_codes", pa.list_(pa.int16())),
        ]
    )

    def _add_stop_updates(
        rows: list[dict[str, Any]],
        *,
        trip_id: int,
        seq: int,
        is_arr: bool,
        t_sched: datetime,
        delay_final_sec: int,
        is_canceled_final: bool,
        is_regional: bool,
        cat: str,
        num: str,
        line: str,
        op: str,
        stop_id: int,
        plat_sched: int,
        plat_real_causal: int,
        lat: float,
        lon: float,
        init_dep: datetime,
        init_stop: int,
        headsign: int,
        dist_m: int,
        msg_causal: list[int],
        delay_causal_sec: int,
        delay_prev_sec: int | None = None,
        cutoff_ref: datetime | None = None,
    ) -> None:
        t_real_final = t_sched + timedelta(seconds=delay_final_sec)
        # If cutoff_ref is provided and this is a future event (> cutoff_ref), optionally perturb future mutations
        mut_future = perturb_future and (cutoff_ref is not None)
        t_upd_1 = t_sched - timedelta(minutes=75)
        t_upd_2 = t_sched - timedelta(minutes=35)

        if delay_prev_sec is not None:
            # First live update before t_now
            u1_ts = t_upd_1
            is_fut_u1 = mut_future and (u1_ts > cutoff_ref)
            rows.append(
                {
                    "trip_id": trip_id,
                    "time_schedule": t_sched,
                    "time_real": t_sched + timedelta(seconds=(999 * 60 if is_fut_u1 else delay_prev_sec)),
                    "update_timestamp": u1_ts,
                    "delay": int(999 * 60 if is_fut_u1 else delay_prev_sec),
                    "dwell_time_schedule": 120,
                    "dwell_time_real": 120,
                    "is_final": False,
                    "is_arrival": is_arr,
                    "is_cancelled": bool(is_fut_u1),
                    "is_regional": is_regional,
                    "category": cat,
                    "number": num,
                    "line": line,
                    "operator": op,
                    "stop_id": stop_id,
                    "platform_id_schedule": plat_sched,
                    "platform_id_real": 99 if is_fut_u1 else plat_sched,
                    "lat": lat,
                    "lon": lon,
                    "distance_traveled": dist_m,
                    "initial_scheduled_departure": init_dep,
                    "initial_stop_id": init_stop,
                    "stop_sequence": seq,
                    "trip_headsign": headsign,
                    "is_betriebshalt": False,
                    "pickup_drop_off_type": 0,
                    "message_codes": [99, 25, 2] if is_fut_u1 else [],
                }
            )

        # Second live update (typically <= cutoff_ref if stop is within forecast horizon)
        u2_ts = t_upd_2
        is_fut_u2 = mut_future and (u2_ts > cutoff_ref)
        rows.append(
            {
                "trip_id": trip_id,
                "time_schedule": t_sched,
                "time_real": t_sched + timedelta(seconds=(999 * 60 if is_fut_u2 else delay_causal_sec)),
                "update_timestamp": u2_ts,
                "delay": int(999 * 60 if is_fut_u2 else delay_causal_sec),
                "dwell_time_schedule": 120,
                "dwell_time_real": 120,
                "is_final": False,
                "is_arrival": is_arr,
                "is_cancelled": bool(is_fut_u2),
                "is_regional": is_regional,
                "category": cat,
                "number": num,
                "line": line,
                "operator": op,
                "stop_id": stop_id,
                "platform_id_schedule": plat_sched,
                "platform_id_real": 99 if is_fut_u2 else plat_real_causal,
                "lat": lat,
                "lon": lon,
                "distance_traveled": dist_m,
                "initial_scheduled_departure": init_dep,
                "initial_stop_id": init_stop,
                "stop_sequence": seq,
                "trip_headsign": headsign,
                "is_betriebshalt": False,
                "pickup_drop_off_type": 0,
                "message_codes": [99, 25, 2] if is_fut_u2 else msg_causal,
            }
        )

        # Final observation (if t_real_final <= cutoff_ref - 2m, finalized at t_real_final + 30s <= cutoff_ref; else finalized > cutoff_ref)
        u_final_ts = t_real_final + timedelta(seconds=30)
        is_fut_final = mut_future and ((u_final_ts > cutoff_ref) or (t_real_final > cutoff_ref))
        rows.append(
            {
                "trip_id": trip_id,
                "time_schedule": t_sched,
                "time_real": (t_sched + timedelta(minutes=999)) if is_fut_final else t_real_final,
                "update_timestamp": u_final_ts,
                "delay": int(999 * 60 if is_fut_final else delay_final_sec),
                "dwell_time_schedule": 120,
                "dwell_time_real": 120,
                "is_final": True,
                "is_arrival": is_arr,
                "is_cancelled": True if is_fut_final else is_canceled_final,
                "is_regional": is_regional,
                "category": cat,
                "number": num,
                "line": line,
                "operator": op,
                "stop_id": stop_id,
                "platform_id_schedule": plat_sched,
                "platform_id_real": 99 if is_fut_final else plat_real_causal,
                "lat": lat,
                "lon": lon,
                "distance_traveled": dist_m,
                "initial_scheduled_departure": init_dep,
                "initial_stop_id": init_stop,
                "stop_sequence": seq,
                "trip_headsign": headsign,
                "is_betriebshalt": False,
                "pickup_drop_off_type": 0,
                "message_codes": [99, 25, 2] if is_fut_final else msg_causal,
            }
        )

    for day_idx, d in enumerate(days):
        rows: list[dict[str, Any]] = []
        base_utc = datetime(d.year, d.month, d.day, 10, 0, 0)
        cutoff_ref = fixed_t_now_utc if (fixed_t_now_utc is not None and d == fixed_t_now_utc.date()) else (base_utc + timedelta(hours=2))

        # 1) FV ICE 502: Koeln -> Mainz -> Frankfurt -> Mannheim -> Stuttgart (late +12m at Mannheim -> triggers knock-on!)
        tid_ice = 100000 + day_idx * 10 + 1
        ice_init = base_utc + timedelta(minutes=30)
        ice_route = [
            (1, stations[0], 0, 300, 300, False, 5, 5, []),
            (2, stations[1], 45, 720, 600, False, 5, 6, [37]),   # platform change + rolling stock msg at seq 2
            (3, stations[2], 80, 720, 480, False, 8, 8, [25]),   # infra fault msg at seq 3
            (4, stations[3], 125, 840, 360, False, 4, 4, []),    # target stop around 12:35 UTC (h_arr=35m at 12:00 UTC)
            (5, stations[4], 165, 600, 300, False, 7, 7, []),    # downstream stop
        ]
        for seq, (sid, lat, lon), offset_m, d_fin, d_cas, can_f, ps, pr, msgs in ice_route:
            arr_t = ice_init + timedelta(minutes=offset_m)
            dep_t = arr_t + timedelta(minutes=2)
            _add_stop_updates(
                rows,
                trip_id=tid_ice, seq=seq, is_arr=True, t_sched=arr_t,
                delay_final_sec=d_fin, is_canceled_final=can_f, is_regional=False,
                cat="ICE", num="502", line="ICE42", op="DB Fernverkehr AG",
                stop_id=sid, plat_sched=ps, plat_real_causal=pr, lat=lat, lon=lon,
                init_dep=ice_init, init_stop=stations[0][0], headsign=stations[4][0],
                dist_m=seq * 45000, msg_causal=msgs, delay_causal_sec=d_cas,
                delay_prev_sec=max(0, d_cas - 180), cutoff_ref=cutoff_ref,
            )
            _add_stop_updates(
                rows,
                trip_id=tid_ice, seq=seq, is_arr=False, t_sched=dep_t,
                delay_final_sec=d_fin, is_canceled_final=can_f, is_regional=False,
                cat="ICE", num="502", line="ICE42", op="DB Fernverkehr AG",
                stop_id=sid, plat_sched=ps, plat_real_causal=pr, lat=lat, lon=lon,
                init_dep=ice_init, init_stop=stations[0][0], headsign=stations[4][0],
                dist_m=seq * 45000, msg_causal=msgs, delay_causal_sec=d_cas,
                delay_prev_sec=max(0, d_cas - 180), cutoff_ref=cutoff_ref,
            )

        # 2) RV RE 4010: Heidelberg -> Mannheim (arrives 12:40 UTC, d_ris=0, conflicts with late ICE 502 at Mannheim!) -> Karlsruhe
        tid_re = 200000 + day_idx * 10 + 2
        re_init = base_utc + timedelta(minutes=130)
        re_route = [
            (1, stations[6], 0, 60, 0, False, 2, 2, []),
            (2, stations[3], 30, 540, 60, False, 3, 3, [14]),    # Mannheim Hbf at 12:40 UTC (h_arr=40m at 12:00 UTC), d_ris=1m <= 2m!
            (3, stations[5], 70, 480, 60, False, 1, 1, []),
        ]
        for seq, (sid, lat, lon), offset_m, d_fin, d_cas, can_f, ps, pr, msgs in re_route:
            arr_t = re_init + timedelta(minutes=offset_m)
            dep_t = arr_t + timedelta(minutes=2)
            for is_a, ts in ((True, arr_t), (False, dep_t)):
                _add_stop_updates(
                    rows,
                    trip_id=tid_re, seq=seq, is_arr=is_a, t_sched=ts,
                    delay_final_sec=d_fin, is_canceled_final=can_f, is_regional=True,
                    cat="RE", num="4010", line="RE1", op="DB Regio AG",
                    stop_id=sid, plat_sched=ps, plat_real_causal=pr, lat=lat, lon=lon,
                    init_dep=re_init, init_stop=stations[6][0], headsign=stations[5][0],
                    dist_m=seq * 25000, msg_causal=msgs, delay_causal_sec=d_cas,
                    delay_prev_sec=0, cutoff_ref=cutoff_ref,
                )

        # 3) Connecting RB 18200 departing Mannheim Hbf at 12:55 UTC (15m transfer buffer after RE 4010 & 20m after ICE 502) -> Karlsruhe
        tid_rb = 300000 + day_idx * 10 + 3
        rb_init = base_utc + timedelta(minutes=165)
        rb_route = [
            (1, stations[3], 0, 120, 60, False, 9, 9, []),
            (2, stations[5], 35, 180, 60, False, 4, 4, [82]),  # weather code 82
        ]
        for seq, (sid, lat, lon), offset_m, d_fin, d_cas, can_f, ps, pr, msgs in rb_route:
            arr_t = rb_init + timedelta(minutes=offset_m)
            dep_t = arr_t + timedelta(minutes=10)
            for is_a, ts in ((True, arr_t), (False, dep_t)):
                _add_stop_updates(
                    rows,
                    trip_id=tid_rb, seq=seq, is_arr=is_a, t_sched=ts,
                    delay_final_sec=d_fin, is_canceled_final=can_f, is_regional=True,
                    cat="RB", num="18200", line="RB2", op="DB Regio AG",
                    stop_id=sid, plat_sched=ps, plat_real_causal=pr, lat=lat, lon=lon,
                    init_dep=rb_init, init_stop=stations[3][0], headsign=stations[5][0],
                    dist_m=seq * 30000, msg_causal=msgs, delay_causal_sec=d_cas,
                    delay_prev_sec=0, cutoff_ref=cutoff_ref,
                )

        # 4) Canceled IC 2010: Frankfurt -> Mannheim (with cancel notice code 91)
        tid_ic = 400000 + day_idx * 10 + 4
        ic_init = base_utc + timedelta(minutes=100)
        ic_route = [
            (1, stations[2], 0, 0, 0, True, 7, 7, [91]),
            (2, stations[3], 45, 0, 0, True, 5, 5, [91]),
        ]
        for seq, (sid, lat, lon), offset_m, d_fin, d_cas, can_f, ps, pr, msgs in ic_route:
            arr_t = ic_init + timedelta(minutes=offset_m)
            dep_t = arr_t + timedelta(minutes=2)
            for is_a, ts in ((True, arr_t), (False, dep_t)):
                _add_stop_updates(
                    rows,
                    trip_id=tid_ic, seq=seq, is_arr=is_a, t_sched=ts,
                    delay_final_sec=d_fin, is_canceled_final=can_f, is_regional=False,
                    cat="IC", num="2010", line="IC26", op="DB Fernverkehr AG",
                    stop_id=sid, plat_sched=ps, plat_real_causal=pr, lat=lat, lon=lon,
                    init_dep=ic_init, init_stop=stations[2][0], headsign=stations[3][0],
                    dist_m=seq * 40000, msg_causal=msgs, delay_causal_sec=d_cas,
                    delay_prev_sec=None, cutoff_ref=cutoff_ref,
                )

        df = pd.DataFrame(rows)
        tbl = pa.Table.from_pandas(df, schema=bv_arrow_schema, preserve_index=False)
        pq.write_table(tbl, raw_dir / f"{d.isoformat()}.parquet", compression="zstd")

    return raw_dir


def run_smoke_test(args: argparse.Namespace) -> None:
    """Run synthetic end-to-end 12/12 (or 24/24 for --v6-two-year-smoke) month smoke test."""
    t0 = time.time()
    two_year = bool(getattr(args, "v6_two_year_smoke", False))
    smoke_root = Path("/tmp/v6_smoke" if two_year else "/tmp/v5_smoke")
    raw_dir = smoke_root / "raw_bv"
    snap_dir = smoke_root / ("snapshots_v6" if two_year else "snapshots_v5")
    shutil.rmtree(raw_dir, ignore_errors=True)
    shutil.rmtree(snap_dir, ignore_errors=True)

    generate_synthetic_bv_dataset(raw_dir, all_12_months=True)
    if two_year:
        # Also populate all 12 months of 2024 (including 2024-12) from the 2025 synthetic template shifted by -365d
        for m in range(1, 13):
            src_2025 = raw_dir / (f"2025-{m:02d}-15.parquet" if m < 12 else "2025-12-01.parquet")
            dst_2024 = raw_dir / (f"2024-{m:02d}-15.parquet" if m < 12 else "2024-12-01.parquet")
            if src_2025.exists():
                tbl = pq.read_table(src_2025)
                df24 = tbl.to_pandas()
                for tcol in ("time_schedule", "time_real", "update_timestamp", "initial_scheduled_departure"):
                    if tcol in df24.columns:
                        df24[tcol] = df24[tcol] - pd.Timedelta(days=365)
                df24["trip_id"] = df24["trip_id"].astype(np.int64) + 10_000_000
                pq.write_table(
                    pa.Table.from_pandas(df24, schema=tbl.schema, preserve_index=False),
                    dst_2024,
                    compression="zstd",
                )
        # Strictly verify 24/24 month completeness gate before building
        grouped_24 = validate_month_completeness(raw_dir, allow_partial=False, expected_years=(2024, 2025))
        assert len(grouped_24) == 24, f"Expected 24 months, got {len(grouped_24)}"

    summary = build_snapshots_v5(
        input_path=raw_dir,
        output_dir=snap_dir,
        eb_out_path=snap_dir / ("poc_eb_causal_v6.json" if two_year else "poc_eb_causal_v5.json"),
        max_train_rows=100_000,
        train_start=("2024-01-01" if two_year else DEFAULT_TRAIN_START),
        train_end=DEFAULT_TRAIN_END,
        val_start=DEFAULT_VAL_START,
        val_end=DEFAULT_VAL_END,
        test_start=DEFAULT_TEST_START,
        test_end=DEFAULT_TEST_END,
        allow_partial=False,
        is_smoke=True,
        memory_limit=args.memory_limit,
        threads=min(4, args.threads),
        check_disk=False,
    )
    tag = "build_snapshots_v6_2yr" if two_year else "build_snapshots_v5"
    print(f"[{tag}][smoke PASSED] {summary} in {time.time() - t0:.2f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", "--raw-dir", dest="input_path", type=Path, default=None, help="Path to 2025.tar or unpacked daily .parquet directory")
    parser.add_argument("--output-dir", "--out-dir", dest="output_dir", type=Path, default=OUT_DIR, help="Output directory (default: data/processed/snapshots_v5)")
    parser.add_argument("--eb-out-path", type=Path, default=None, help="Output path for poc_eb_causal_v5.json")
    parser.add_argument("--max-train-rows", type=int, default=DEFAULT_MAX_TRAIN_ROWS, help="Max balanced train rows (default: 18,000,000)")
    parser.add_argument("--train-start", default=DEFAULT_TRAIN_START)
    parser.add_argument("--train-end", default=DEFAULT_TRAIN_END)
    parser.add_argument("--val-start", default=DEFAULT_VAL_START)
    parser.add_argument("--val-end", default=DEFAULT_VAL_END)
    parser.add_argument("--test-start", default=DEFAULT_TEST_START)
    parser.add_argument("--test-end", default=DEFAULT_TEST_END)
    parser.add_argument("--cutoff-step-min", type=int, default=60)
    parser.add_argument("--window-days", type=int, default=5, help="Daily sub-window size in days (0 = whole month; default: 5)")
    parser.add_argument("--allow-partial", action="store_true", help="Allow fewer than 12/12 months for dev")
    parser.add_argument("--smoke-test", action="store_true", help="Generate synthetic 2025 BV Parquets and run into /tmp/v5_smoke/snapshots_v5")
    parser.add_argument("--v6-two-year-smoke", action="store_true", help="Run 24/24-month (2024+2025) synthetic v6 smoke test into /tmp/v6_smoke/snapshots_v6")
    parser.add_argument("--memory-limit", default="4GB", help="DuckDB memory limit (default: 4GB)")
    parser.add_argument("--threads", type=int, default=4, help="DuckDB thread count (default: 4)")
    parser.add_argument("--skip-disk-check", action="store_true")
    parser.add_argument(
        "--train-only-preserve-aux",
        action="store_true",
        help="Rebuild only snapshots_train_v5.parquet while preserving existing _aux_*, poc_eb_causal JSON, and val/test snapshots",
    )
    args = parser.parse_args()

    if args.smoke_test or args.v6_two_year_smoke:
        run_smoke_test(args)
        return

    if args.input_path is None:
        parser.error("--input-path is required unless --smoke-test is passed.")

    build_snapshots_v5(
        input_path=args.input_path,
        output_dir=args.output_dir,
        eb_out_path=args.eb_out_path,
        max_train_rows=args.max_train_rows,
        train_start=args.train_start,
        train_end=args.train_end,
        val_start=args.val_start,
        val_end=args.val_end,
        test_start=args.test_start,
        test_end=args.test_end,
        cutoff_step_min=args.cutoff_step_min,
        window_days=args.window_days,
        allow_partial=args.allow_partial,
        is_smoke=False,
        train_only_preserve_aux=args.train_only_preserve_aux,
        memory_limit=args.memory_limit,
        threads=args.threads,
        check_disk=not args.skip_disk_check,
    )


if __name__ == "__main__":
    main()
