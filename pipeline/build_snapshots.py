"""Phase 2 strictly causal, zero-leakage snapshot dataset builder.

Builds leakage-free training, validation, and held-out test snapshot datasets
under ``data/processed/snapshots/`` from raw DB Parquet files (``_processed``,
``_change``, ``_plan``) and static station metadata.

Strict chronological split (Europe/Berlin local service_date & arrival_planned_time):
  - Historical priors only: 2026-09-01 .. 2026-09-30 (strictly prior to Train)
  - Train:                 2026-10-01 .. 2026-11-18
  - Val / Calibration:     2026-11-19 .. 2026-11-23
  - Held-Out Test:         2026-11-24 .. 2026-11-30

Clock alignment (empirically verified against DB RIS snapshots):
  - ``snapshot_timestamp`` in ``_change`` / ``_plan`` is UTC.
  - ``arrival_planned_time``, ``arrival_change_time``, ``departure_planned_time``,
    ``departure_change_time``, and ``time`` in ``_processed`` / ``_change`` /
    ``_plan`` are ``Europe/Berlin`` local wall-clock timestamps.
  - All causal comparisons (``<= t_now`` and ``<= t_now - 90s``) are executed
    strictly on monotonic UTC timestamps.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import shutil
import time
import unicodedata
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
HF_DIR = RAW_DIR / "hf"
OUT_DIR = ROOT / "data" / "processed" / "snapshots"

PROC_09 = HF_DIR / "monthly_processed_data" / "data-2026-09.parquet"
PROC_10 = HF_DIR / "monthly_processed_data" / "data-2026-10.parquet"
PROC_11 = RAW_DIR / "data-2026-11.parquet"

CHG_10 = HF_DIR / "monthly_processed_data_change" / "data-2026-10.parquet"
CHG_11 = HF_DIR / "monthly_processed_data_change" / "data-2026-11.parquet"

PLAN_10 = HF_DIR / "monthly_processed_data_plan" / "data-2026-10.parquet"
PLAN_11 = HF_DIR / "monthly_processed_data_plan" / "data-2026-11.parquet"

MOBILITHEK_STATIONS = RAW_DIR / "mobilithek" / "stations.parquet"
STATIONS_CSV = RAW_DIR / "stations.csv"

MIN_FREE_BYTES = 10 * 1024**3  # >= 10 GiB free required
MAX_OUTPUT_BYTES = 5 * 1024**3  # Keep total outputs compact (<= 5 GiB)

# Major German hubs matching backtest_journeys.py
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

# Held-out sample routes (2026-11-24..30)
SAMPLE_ROUTE_SPECS = [
    {
        "corridor_name": "Schifferstadt -> Bondorf (via Mannheim -> Stuttgart)",
        "legs": [("Schifferstadt", "Mannheim Hbf"), ("Mannheim Hbf", "Stuttgart Hbf"), ("Stuttgart Hbf", "Bondorf (b Herrenberg)")],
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
    """Normalize German station names identically to train_delay_model.py."""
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


def map_train_cat_sql(col: str = "train_type") -> str:
    return f"""
    CASE
        WHEN {col} IN ('ICE', 'ECE', 'TGV', 'EST', 'RJ', 'RJX') THEN 'ICE'
        WHEN {col} IN ('IC', 'EC', 'EN', 'NJ', 'FLX', 'D', 'ICN') THEN 'IC'
        WHEN {col} IN ('RE', 'IRE', 'MEX', 'FEX', 'RRX') THEN 'RE'
        WHEN {col} IN ('S', 'BSB', 'STB') THEN 'S'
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


def register_reference_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Register station metadata, September historical priors, and Train-period owner lookup."""
    print("[init] Building station coordinate & canonical key index...", flush=True)
    # 1) Build eva_coords from mobilithek/stations.parquet + stations.csv fallback
    eva_coords: dict[str, tuple[float, float]] = {}
    if MOBILITHEK_STATIONS.exists():
        rows = con.execute(
            f"""
            SELECT CAST(eva AS VARCHAR) AS eva_clean,
                   FIRST(lat) AS lat,
                   FIRST(lon) AS lon
            FROM '{MOBILITHEK_STATIONS}'
            WHERE eva IS NOT NULL AND lat IS NOT NULL AND lon IS NOT NULL
            GROUP BY 1
            """
        ).fetchall()
        for eva_clean, lat, lon in rows:
            eva_coords[eva_clean.lstrip("0")] = (float(lat), float(lon))

    if STATIONS_CSV.exists():
        with STATIONS_CSV.open(encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                lat, lon = row.get("latitude"), row.get("longitude")
                if not lat or not lon:
                    continue
                for col in ("db_id", "uic"):
                    key = (row.get(col) or "").strip().lstrip("0")
                    if key and key.startswith("80") and key not in eva_coords:
                        eva_coords[key] = (float(lat), float(lon))

    # Gather all distinct (eva_clean, station_name) across Sep/Oct/Nov processed files
    pq_evas = con.execute(
        f"""
        SELECT ltrim(eva, '0') AS eva_clean,
               FIRST(COALESCE(station_name, xml_station_name)) AS sname
        FROM (
            SELECT eva, station_name, xml_station_name FROM '{PROC_09}' WHERE eva IS NOT NULL
            UNION ALL
            SELECT eva, station_name, xml_station_name FROM '{PROC_10}' WHERE eva IS NOT NULL
            UNION ALL
            SELECT eva, station_name, xml_station_name FROM '{PROC_11}' WHERE eva IS NOT NULL
        )
        GROUP BY 1
        """
    ).fetchall()

    # Fill missing coords at station_key level if another EVA of same station_key has coords
    key_coords: dict[str, tuple[float, float]] = {}
    eva_rows = []
    for eva_clean, sname in pq_evas:
        skey = norm_station(sname)
        coords = eva_coords.get(eva_clean)
        if coords and skey and skey not in key_coords:
            key_coords[skey] = coords
        eva_rows.append((eva_clean, skey, sname, coords[0] if coords else None, coords[1] if coords else None))

    final_eva_rows = []
    for eva_clean, skey, sname, lat, lon in eva_rows:
        if lat is None and skey in key_coords:
            lat, lon = key_coords[skey]
        final_eva_rows.append((eva_clean, skey, sname, lat, lon))

    con.execute(
        "CREATE OR REPLACE TEMP TABLE ref_eva (eva_clean VARCHAR, station_key VARCHAR, canonical_name VARCHAR, lat DOUBLE, lon DOUBLE)"
    )
    con.executemany("INSERT INTO ref_eva VALUES (?, ?, ?, ?, ?)", final_eva_rows)
    print(f"[init] Registered {len(final_eva_rows):,} EVAs in ref_eva.", flush=True)

    # 2) Causal September 2026 historical priors (strictly < 2026-10-01)
    print("[init] Computing causal September 2026 priors...", flush=True)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE sep_cat_prior AS
        SELECT
            {map_train_cat_sql('p.train_type')} AS train_cat,
            AVG(CASE WHEN NOT p.arrival_is_canceled
                     THEN EXTRACT(EPOCH FROM (COALESCE(p.arrival_change_time, p.arrival_planned_time) - p.arrival_planned_time)) / 60.0 END) AS cat_mean_delay,
            AVG(CASE WHEN NOT p.arrival_is_canceled
                     THEN CASE WHEN EXTRACT(EPOCH FROM (COALESCE(p.arrival_change_time, p.arrival_planned_time) - p.arrival_planned_time)) / 60.0 > 6.0
                               THEN 1.0 ELSE 0.0 END END) AS cat_gt6_rate,
            AVG(CAST(p.arrival_is_canceled AS DOUBLE)) AS cat_cancel_rate
        FROM '{PROC_09}' p
        WHERE p.train_type != 'Bus'
          AND NOT COALESCE(p.is_additional_stop, false)
          AND p.arrival_planned_time IS NOT NULL
          AND p.arrival_planned_time < TIMESTAMP '2026-10-01 00:00:00'
        GROUP BY 1
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ref_sep_priors AS
        WITH st AS (
            SELECT
                e.station_key,
                {map_train_cat_sql('p.train_type')} AS train_cat,
                COUNT(*) AS n_tot,
                SUM(CASE WHEN NOT p.arrival_is_canceled THEN 1 ELSE 0 END) AS n_noncan,
                AVG(CASE WHEN NOT p.arrival_is_canceled
                         THEN EXTRACT(EPOCH FROM (COALESCE(p.arrival_change_time, p.arrival_planned_time) - p.arrival_planned_time)) / 60.0 END) AS emp_mean_delay,
                AVG(CASE WHEN NOT p.arrival_is_canceled
                         THEN CASE WHEN EXTRACT(EPOCH FROM (COALESCE(p.arrival_change_time, p.arrival_planned_time) - p.arrival_planned_time)) / 60.0 > 6.0
                                   THEN 1.0 ELSE 0.0 END END) AS emp_gt6_rate,
                AVG(CAST(p.arrival_is_canceled AS DOUBLE)) AS emp_cancel_rate
            FROM '{PROC_09}' p
            JOIN ref_eva e ON ltrim(p.eva, '0') = e.eva_clean
            WHERE p.train_type != 'Bus'
              AND NOT COALESCE(p.is_additional_stop, false)
              AND p.arrival_planned_time IS NOT NULL
              AND p.arrival_planned_time < TIMESTAMP '2026-10-01 00:00:00'
            GROUP BY 1, 2
        )
        SELECT
            st.station_key,
            st.train_cat,
            CAST((COALESCE(st.n_noncan, 0) * COALESCE(st.emp_mean_delay, c.cat_mean_delay) + 20.0 * c.cat_mean_delay) / (COALESCE(st.n_noncan, 0) + 20.0) AS FLOAT) AS hist_sep_mean_delay,
            CAST((COALESCE(st.n_noncan, 0) * COALESCE(st.emp_gt6_rate, c.cat_gt6_rate) + 20.0 * c.cat_gt6_rate) / (COALESCE(st.n_noncan, 0) + 20.0) AS FLOAT) AS hist_sep_gt6_rate,
            CAST((st.n_tot * st.emp_cancel_rate + 20.0 * c.cat_cancel_rate) / (st.n_tot + 20.0) AS FLOAT) AS hist_sep_cancel_rate
        FROM st
        JOIN sep_cat_prior c ON st.train_cat = c.train_cat
        """
    )

    # 3) Train-period static train_owner lookup (strictly <= 2026-11-18 snapshot_timestamp)
    print("[init] Building static Train-period train_owner fallback lookup...", flush=True)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ref_owner_line AS
        SELECT train_type,
               UPPER(REGEXP_REPLACE(COALESCE(arrival_line_number, departure_line_number, ''), '\\s+', '', 'g')) AS line_clean,
               MODE(train_owner) AS train_owner
        FROM (
            SELECT train_type, arrival_line_number, departure_line_number, train_owner
            FROM '{PLAN_10}'
            WHERE train_owner IS NOT NULL AND train_type != 'Bus'
              AND snapshot_timestamp < TIMESTAMP '2026-11-01 00:00:00'
            UNION ALL
            SELECT train_type, arrival_line_number, departure_line_number, train_owner
            FROM '{PLAN_11}'
            WHERE train_owner IS NOT NULL AND train_type != 'Bus'
              AND snapshot_timestamp >= TIMESTAMP '2026-11-01 00:00:00'
              AND snapshot_timestamp <= TIMESTAMP '2026-11-18 22:59:59'
        )
        WHERE COALESCE(arrival_line_number, departure_line_number, '') != ''
        GROUP BY 1, 2
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ref_owner_num AS
        SELECT train_type,
               train_number,
               MODE(train_owner) AS train_owner
        FROM (
            SELECT train_type, train_number, train_owner
            FROM '{PLAN_10}'
            WHERE train_owner IS NOT NULL AND train_type != 'Bus'
              AND snapshot_timestamp < TIMESTAMP '2026-11-01 00:00:00'
            UNION ALL
            SELECT train_type, train_number, train_owner
            FROM '{PLAN_11}'
            WHERE train_owner IS NOT NULL AND train_type != 'Bus'
              AND snapshot_timestamp >= TIMESTAMP '2026-11-01 00:00:00'
              AND snapshot_timestamp <= TIMESTAMP '2026-11-18 22:59:59'
        )
        WHERE train_number IS NOT NULL
        GROUP BY 1, 2
        """
    )


def build_split_snapshots(
    con: duckdb.DuckDBPyConnection,
    split_name: str,
    date_chunks: list[tuple[str, str]],
    out_path: Path,
    re_pct: int,
    rbs_pct: int,
    ice_pct: int = 100,
    cutoff_step_min: int = 60,
    also_build_knockon_slice_path: Path | None = None,
) -> dict:
    """Build causal snapshot table for a chronological split using chunked DuckDB queries."""
    t_split_start = time.time()
    print(f"\n[{split_name}] Building snapshots into {out_path.name} ({len(date_chunks)} chunk(s))...", flush=True)

    writer: pq.ParquetWriter | None = None
    ko_writer: pq.ParquetWriter | None = None
    total_rows = 0
    total_ko_rows = 0

    for idx, (d_start, d_end) in enumerate(date_chunks, 1):
        t_chunk = time.time()
        # Local window for targets: [d_start 00:00:00, d_end 23:59:59]
        # Lookback window for upstream stops & RIS snapshots: [d_start - 2 days, d_end + 1 day]
        # Note: all causal comparisons strictly filter <= t_now_utc or <= t_now_utc - 90s!
        need_sep = d_start <= "2026-10-02"
        need_oct = d_start < "2026-11-01"
        need_nov = d_end >= "2026-10-31"

        proc_sources = []
        if need_sep:
            proc_sources.append(
                f"SELECT * FROM '{PROC_09}' WHERE COALESCE(arrival_planned_time, departure_planned_time) >= TIMESTAMP '2026-09-29 12:00:00' "
                f"AND COALESCE(arrival_planned_time, departure_planned_time) < TIMESTAMP '2026-10-01 00:00:00'"
            )
        if need_oct:
            proc_sources.append(f"SELECT * FROM '{PROC_10}'")
        if need_nov:
            proc_sources.append(f"SELECT * FROM '{PROC_11}'")
        proc_union = " UNION ALL ".join(proc_sources)

        chg_sources = []
        if need_oct:
            chg_sources.append(
                f"SELECT id, snapshot_timestamp, arrival_change_time, departure_change_time, "
                f"arrival_change_status, arrival_planned_platform, arrival_change_platform, train_owner "
                f"FROM '{CHG_10}' WHERE snapshot_timestamp < TIMESTAMP '2026-11-01 00:00:00'"
            )
        if need_nov:
            chg_sources.append(
                f"SELECT id, snapshot_timestamp, arrival_change_time, departure_change_time, "
                f"arrival_change_status, arrival_planned_platform, arrival_change_platform, train_owner "
                f"FROM '{CHG_11}' WHERE snapshot_timestamp >= TIMESTAMP '2026-11-01 00:00:00'"
            )
        chg_union = " UNION ALL ".join(chg_sources)

        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE chunk_rail AS
            SELECT
                p.id,
                regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
                CAST(p.train_line_station_num AS INTEGER) AS seq,
                ltrim(p.eva, '0') AS eva_clean,
                e.station_key,
                COALESCE(p.station_name, e.canonical_name) AS station_name,
                CAST(e.lat AS DOUBLE) AS lat,
                CAST(e.lon AS DOUBLE) AS lon,
                p.train_type,
                {map_train_cat_sql('p.train_type')} AS train_cat,
                UPPER(REGEXP_REPLACE(COALESCE(p.line_number, ''), '\\s+', '', 'g')) AS line_number,
                COALESCE(p.train_number, '') AS train_number,
                p.arrival_planned_time AS arr_plan_local,
                p.departure_planned_time AS dep_plan_local,
                timezone('UTC', timezone('Europe/Berlin', p.arrival_planned_time)) AS arr_plan_utc,
                timezone('UTC', timezone('Europe/Berlin', COALESCE(p.arrival_change_time, p.arrival_planned_time))) AS arr_act_utc,
                timezone('UTC', timezone('Europe/Berlin', p.departure_planned_time)) AS dep_plan_utc,
                timezone('UTC', timezone('Europe/Berlin', COALESCE(p.departure_change_time, p.departure_planned_time))) AS dep_act_utc,
                COALESCE(p.arrival_is_canceled, false) AS arr_canceled,
                COALESCE(p.departure_is_canceled, false) AS dep_canceled
            FROM ({proc_union}) p
            JOIN ref_eva e ON ltrim(p.eva, '0') = e.eva_clean
            WHERE p.train_type != 'Bus'
              AND NOT COALESCE(p.is_additional_stop, false)
              AND (
                  (p.arrival_planned_time >= TIMESTAMP '{d_start} 00:00:00' - INTERVAL '36 hours'
                   AND p.arrival_planned_time <= TIMESTAMP '{d_end} 23:59:59' + INTERVAL '6 hours')
                  OR
                  (p.departure_planned_time >= TIMESTAMP '{d_start} 00:00:00' - INTERVAL '36 hours'
                   AND p.departure_planned_time <= TIMESTAMP '{d_end} 23:59:59' + INTERVAL '6 hours')
              )
            """
        )

        # Deduplicate in case a cross-month ride appeared in both (already 0 overlap, defensive)
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE chunk_chg AS
            SELECT
                id,
                snapshot_timestamp AS ris_ts_utc,
                timezone('UTC', timezone('Europe/Berlin', arrival_change_time)) AS ris_arr_chg_utc,
                timezone('UTC', timezone('Europe/Berlin', departure_change_time)) AS ris_dep_chg_utc,
                arrival_change_status,
                arrival_planned_platform,
                arrival_change_platform,
                train_owner AS ris_train_owner
            FROM ({chg_union}) c
            WHERE snapshot_timestamp >= timezone('UTC', timezone('Europe/Berlin', TIMESTAMP '{d_start} 00:00:00')) - INTERVAL '48 hours'
              AND snapshot_timestamp <= timezone('UTC', timezone('Europe/Berlin', TIMESTAMP '{d_end} 23:59:59'))
            """
        )

        # Cutoffs strictly inside [d_start 00:00:00, d_end 23:59:59] local
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE chunk_cutoffs AS
            SELECT ts AS t_now_local,
                   timezone('UTC', timezone('Europe/Berlin', ts)) AS t_now_utc
            FROM unnest(generate_series(
                TIMESTAMP '{d_start} 00:00:00',
                TIMESTAMP '{d_end} 23:59:59',
                INTERVAL '{cutoff_step_min} minutes'
            )) AS g(ts)
            """
        )

        # All valid future targets (unfiltered if we also need full knock-on slice, else sampled directly)
        sample_filter_sql = f"""
            (
                (r.train_cat IN ('ICE', 'IC') AND abs(hash(r.id || CAST(c.t_now_utc AS VARCHAR))) % 100 < {ice_pct})
                OR (r.train_cat = 'RE' AND abs(hash(r.id || CAST(c.t_now_utc AS VARCHAR))) % 100 < {re_pct})
                OR (r.train_cat IN ('RB', 'S') AND abs(hash(r.id || CAST(c.t_now_utc AS VARCHAR))) % 100 < {rbs_pct})
            )
        """

        def materialize_snapshot_query(extra_where: str, is_sampled: bool) -> duckdb.DuckDBPyRelation:
            samp = f"AND {sample_filter_sql}" if is_sampled else ""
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
                    r.line_number,
                    r.train_number,
                    r.arr_plan_local,
                    r.dep_plan_local,
                    r.arr_plan_utc,
                    r.dep_plan_utc,
                    r.arr_act_utc,
                    r.arr_canceled,
                    CAST(r.arr_plan_local AS DATE) AS service_date,
                    CAST(EXTRACT(EPOCH FROM (r.arr_plan_utc - c.t_now_utc)) / 60.0 AS FLOAT) AS h_arr_min
                FROM chunk_cutoffs c
                JOIN chunk_rail r
                  ON r.arr_plan_utc BETWEEN c.t_now_utc + INTERVAL '5 minutes' AND c.t_now_utc + INTERVAL '210 minutes'
                WHERE r.arr_plan_local >= TIMESTAMP '{d_start} 00:00:00'
                  AND r.arr_plan_local <= TIMESTAMP '{d_end} 23:59:59'
                  AND r.arr_plan_utc IS NOT NULL
                  {samp}
                  {extra_where}
            ),
            with_ris AS (
                SELECT
                    t.*,
                    ch.ris_ts_utc,
                    ch.ris_arr_chg_utc,
                    ch.ris_dep_chg_utc,
                    ch.arrival_change_status,
                    ch.arrival_planned_platform,
                    ch.arrival_change_platform,
                    ch.ris_train_owner
                FROM targets t
                ASOF LEFT JOIN chunk_chg ch
                  ON t.id = ch.id
                 AND t.t_now_utc >= ch.ris_ts_utc
            ),
            up_joined AS (
                SELECT
                    t.id,
                    t.t_now_utc,
                    u.seq AS u_seq,
                    CASE WHEN NOT u.arr_canceled AND u.arr_plan_utc IS NOT NULL AND u.arr_act_utc <= t.t_now_utc - INTERVAL '90 seconds'
                         THEN u.arr_act_utc END AS u_arr_ts,
                    CASE WHEN NOT u.arr_canceled AND u.arr_plan_utc IS NOT NULL AND u.arr_act_utc <= t.t_now_utc - INTERVAL '90 seconds'
                         THEN EXTRACT(EPOCH FROM (u.arr_act_utc - u.arr_plan_utc)) / 60.0 END AS u_arr_d,
                    CASE WHEN NOT u.dep_canceled AND u.dep_plan_utc IS NOT NULL AND u.dep_act_utc <= t.t_now_utc - INTERVAL '90 seconds'
                         THEN u.dep_act_utc END AS u_dep_ts,
                    CASE WHEN NOT u.dep_canceled AND u.dep_plan_utc IS NOT NULL AND u.dep_act_utc <= t.t_now_utc - INTERVAL '90 seconds'
                         THEN EXTRACT(EPOCH FROM (u.dep_act_utc - u.dep_plan_utc)) / 60.0 END AS u_dep_d
                FROM targets t
                JOIN chunk_rail u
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
            -- Causal hub congestion pulse at target station over [t_now - 60m, t_now - 90s]
            hub_pulse AS (
                SELECT
                    c.t_now_utc,
                    r.station_key,
                    CAST(AVG(CASE WHEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 >= 6.0 THEN 1.0 ELSE 0.0 END) AS FLOAT) AS hub_late_rate_at_tnow
                FROM chunk_cutoffs c
                JOIN chunk_rail r
                  ON r.arr_act_utc BETWEEN c.t_now_utc - INTERVAL '60 minutes' AND c.t_now_utc - INTERVAL '90 seconds'
                WHERE NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL
                GROUP BY 1, 2
            ),
            -- Causal late ICE/IC rides (>= 10m late at <= t_now - 90s)
            fv_obs AS (
                SELECT
                    c.t_now_utc,
                    r.rid,
                    ARG_MAX(
                        CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= c.t_now_utc - INTERVAL '90 seconds'
                                  THEN EXTRACT(EPOCH FROM (r.dep_act_utc - r.dep_plan_utc)) / 60.0
                             WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= c.t_now_utc - INTERVAL '90 seconds'
                                  THEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 END,
                        {{'ts': CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= c.t_now_utc - INTERVAL '90 seconds' THEN r.dep_act_utc
                                      WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= c.t_now_utc - INTERVAL '90 seconds' THEN r.arr_act_utc END,
                          'seq': r.seq}}
                    ) AS fv_last_delay,
                    MAX(CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= c.t_now_utc - INTERVAL '90 seconds' THEN r.dep_act_utc
                             WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= c.t_now_utc - INTERVAL '90 seconds' THEN r.arr_act_utc END) AS fv_obs_max_utc
                FROM chunk_cutoffs c
                JOIN chunk_rail r
                  ON r.train_cat IN ('ICE', 'IC')
                 AND (
                     (NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc BETWEEN c.t_now_utc - INTERVAL '60 minutes' AND c.t_now_utc - INTERVAL '90 seconds')
                     OR
                     (NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc BETWEEN c.t_now_utc - INTERVAL '60 minutes' AND c.t_now_utc - INTERVAL '90 seconds')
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
                JOIN chunk_rail s ON s.rid = f.rid
                WHERE COALESCE(s.arr_plan_utc, s.dep_plan_utc) BETWEEN f.t_now_utc - INTERVAL '30 minutes' AND f.t_now_utc + INTERVAL '210 minutes'
            ),
            -- Target train upcoming/current stops along its corridor up to seq_target
            target_rem_stops AS (
                SELECT
                    t.id,
                    t.t_now_utc,
                    t.rid,
                    t.arr_plan_utc AS target_arr_utc,
                    m.eva_clean AS m_eva_clean,
                    COALESCE(m.arr_plan_utc, m.dep_plan_utc) AS m_sched_utc
                FROM targets t
                JOIN chunk_rail m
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
            ),
            assembled AS (
                SELECT
                    r.id,
                    r.rid AS ride_instance_id,
                    r.service_date,
                    '{split_name}' AS split,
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
                    -- Targets
                    CAST(CASE WHEN NOT r.arr_canceled
                              THEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0
                              ELSE NULL END AS FLOAT) AS y_delay_min,
                    CAST(r.arr_canceled AS TINYINT) AS y_canceled,
                    CAST(CASE WHEN NOT r.arr_canceled
                              THEN (EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0)
                                   - COALESCE(
                                       CASE WHEN r.ris_arr_chg_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (r.ris_arr_chg_utc - r.arr_plan_utc)) / 60.0
                                            WHEN r.ris_dep_chg_utc IS NOT NULL AND r.dep_plan_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (r.ris_dep_chg_utc - r.dep_plan_utc)) / 60.0
                                            ELSE 0.0 END,
                                       0.0)
                              ELSE NULL END AS FLOAT) AS y_ris_residual,
                    -- Station & train metadata
                    r.station_key,
                    r.station_name,
                    r.eva_clean AS eva,
                    r.lat,
                    r.lon,
                    r.train_type,
                    r.train_cat,
                    r.line_number,
                    r.train_number,
                    COALESCE(r.ris_train_owner, ol.train_owner, onum.train_owner, '') AS train_owner,
                    r.seq AS stop_seq,
                    CAST({tod_sql('r.arr_plan_local')} AS TINYINT) AS tod_bucket,
                    CAST(CASE WHEN EXTRACT(ISODOW FROM r.arr_plan_local) >= 6 THEN 1 ELSE 0 END AS TINYINT) AS is_weekend,
                    -- Causal DB RIS features
                    CAST(CASE WHEN r.ris_ts_utc IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_ris_snapshot,
                    r.ris_ts_utc AS ris_snapshot_ts_utc,
                    CAST(CASE WHEN r.ris_ts_utc IS NOT NULL
                              THEN EXTRACT(EPOCH FROM (r.t_now_utc - r.ris_ts_utc)) / 60.0 ELSE NULL END AS FLOAT) AS ris_age_min,
                    CAST(COALESCE(
                        CASE WHEN r.ris_arr_chg_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (r.ris_arr_chg_utc - r.arr_plan_utc)) / 60.0
                             WHEN r.ris_dep_chg_utc IS NOT NULL AND r.dep_plan_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (r.ris_dep_chg_utc - r.dep_plan_utc)) / 60.0
                             ELSE 0.0 END,
                        0.0) AS FLOAT) AS d_ris,
                    CAST(CASE WHEN r.arrival_change_status = 'c' THEN 1 ELSE 0 END AS TINYINT) AS is_canceled_ris,
                    CAST(CASE WHEN r.arrival_change_platform IS NOT NULL
                               AND (r.arrival_planned_platform IS NULL OR r.arrival_change_platform != r.arrival_planned_platform)
                              THEN 1 ELSE 0 END AS TINYINT) AS is_platform_changed,
                    -- Causal upstream ride trajectory features
                    CAST(CASE WHEN u.id IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_obs_upstream,
                    u.t_actual_used_max_utc,
                    CAST(CASE WHEN u.t_actual_used_max_utc IS NOT NULL
                              THEN EXTRACT(EPOCH FROM (r.t_now_utc - u.t_actual_used_max_utc)) / 60.0 ELSE NULL END AS FLOAT) AS obs_age_min,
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
                    -- Causal network & knock-on features
                    CAST(CASE WHEN r.train_cat IN ('RE', 'RB', 'S') AND COALESCE(k.n_conflict_fv_late, 0) > 0 THEN 1 ELSE 0 END AS TINYINT) AS knockon_upstream_ice_late,
                    CAST(COALESCE(k.n_conflict_fv_late, 0) AS SMALLINT) AS n_conflict_fv_late,
                    CAST(COALESCE(k.max_conflict_fv_delay, 0.0) AS FLOAT) AS max_conflict_fv_delay,
                    k.knockon_fv_obs_max_utc,
                    CAST(COALESCE(hp.hub_late_rate_at_tnow, 0.0) AS FLOAT) AS hub_late_rate_at_tnow,
                    -- Causal September 2026 historical priors
                    COALESCE(sp.hist_sep_mean_delay, ccat.cat_mean_delay) AS hist_sep_mean_delay,
                    COALESCE(sp.hist_sep_gt6_rate, ccat.cat_gt6_rate) AS hist_sep_gt6_rate,
                    COALESCE(sp.hist_sep_cancel_rate, ccat.cat_cancel_rate) AS hist_sep_cancel_rate
                FROM with_ris r
                LEFT JOIN up_agg u ON r.id = u.id AND r.t_now_utc = u.t_now_utc
                LEFT JOIN ko_agg k ON r.id = k.id AND r.t_now_utc = k.t_now_utc
                LEFT JOIN hub_pulse hp ON r.t_now_utc = hp.t_now_utc AND r.station_key = hp.station_key
                LEFT JOIN ref_owner_line ol ON r.train_type = ol.train_type AND r.line_number = ol.line_clean
                LEFT JOIN ref_owner_num onum ON r.train_type = onum.train_type AND r.train_number = onum.train_number
                LEFT JOIN ref_sep_priors sp ON r.station_key = sp.station_key AND r.train_cat = sp.train_cat
                LEFT JOIN sep_cat_prior ccat ON r.train_cat = ccat.train_cat
            )
            SELECT * FROM assembled
            """
            return con.sql(sql)

        # Write main split chunk
        rel = materialize_snapshot_query("", is_sampled=True)
        reader = rel.to_arrow_reader(batch_size=100_000)
        chunk_rows = 0
        for batch in reader:
            if writer is None:
                writer = pq.ParquetWriter(out_path, batch.schema, compression="zstd", compression_level=3)
            writer.write_batch(batch)
            chunk_rows += batch.num_rows
        total_rows += chunk_rows

        # Optionally build full (unsampled) knock-on slice on Test
        if also_build_knockon_slice_path is not None:
            ko_rel = materialize_snapshot_query("AND r.train_cat IN ('RE', 'RB', 'S')", is_sampled=False)
            # Filter strictly to the knock-on slice condition:
            # regional stop-events where DB still reports <=2m (d_ris <= 2 AND COALESCE(d_obs_upstream, 0) <= 2)
            # while conflicting ICE/IC is already >=10m late at t_now - 90s!
            con.register("_ko_tmp_rel", ko_rel)
            ko_filtered = con.sql(
                """
                SELECT *
                FROM _ko_tmp_rel
                WHERE knockon_upstream_ice_late = 1
                  AND is_canceled_ris = 0
                  AND d_ris <= 2.0
                  AND COALESCE(d_obs_upstream, 0.0) <= 2.0
                """
            )
            ko_reader = ko_filtered.to_arrow_reader(batch_size=100_000)
            ko_chunk_rows = 0
            for batch in ko_reader:
                if ko_writer is None:
                    ko_writer = pq.ParquetWriter(
                        also_build_knockon_slice_path, batch.schema, compression="zstd", compression_level=3
                    )
                ko_writer.write_batch(batch)
                ko_chunk_rows += batch.num_rows
            total_ko_rows += ko_chunk_rows
            con.unregister("_ko_tmp_rel")

        print(
            f"[{split_name}] Chunk {idx}/{len(date_chunks)} ({d_start}..{d_end}): "
            f"{chunk_rows:,} rows in {time.time() - t_chunk:.2f}s",
            flush=True,
        )

    if writer is not None:
        writer.close()
    if ko_writer is not None:
        ko_writer.close()

    print(
        f"[{split_name}] Completed {total_rows:,} rows in {time.time() - t_split_start:.2f}s"
        + (f" (+ {total_ko_rows:,} knock-on slice rows)" if also_build_knockon_slice_path else ""),
        flush=True,
    )
    return {"rows": total_rows, "knockon_rows": total_ko_rows}


def build_transfers_test(con: duckdb.DuckDBPyConnection, out_path: Path) -> int:
    """Build causal held-out multi-leg hub transfers table (2026-11-24..30, 6-35m buffer)."""
    t0 = time.time()
    print(f"\n[transfers_test] Building {out_path.name}...", flush=True)
    hub_keys = sorted({norm_station(h) for h in MAJOR_HUBS})
    hub_sql = ", ".join(f"'{k}'" for k in hub_keys)

    rel = con.sql(
        f"""
        WITH rail_nov AS (
            SELECT
                p.id,
                regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
                CAST(p.train_line_station_num AS INTEGER) AS seq,
                ltrim(p.eva, '0') AS eva_clean,
                e.station_key,
                COALESCE(p.station_name, e.canonical_name) AS station_name,
                e.lat,
                e.lon,
                p.train_type,
                {map_train_cat_sql('p.train_type')} AS train_cat,
                UPPER(REGEXP_REPLACE(COALESCE(p.line_number, ''), '\\s+', '', 'g')) AS line_number,
                COALESCE(p.train_number, '') AS train_number,
                p.arrival_planned_time AS arr_plan_local,
                p.departure_planned_time AS dep_plan_local,
                timezone('UTC', timezone('Europe/Berlin', p.arrival_planned_time)) AS arr_plan_utc,
                timezone('UTC', timezone('Europe/Berlin', COALESCE(p.arrival_change_time, p.arrival_planned_time))) AS arr_act_utc,
                timezone('UTC', timezone('Europe/Berlin', p.departure_planned_time)) AS dep_plan_utc,
                timezone('UTC', timezone('Europe/Berlin', COALESCE(p.departure_change_time, p.departure_planned_time))) AS dep_act_utc,
                COALESCE(p.arrival_is_canceled, false) AS arr_canceled,
                COALESCE(p.departure_is_canceled, false) AS dep_canceled
            FROM '{PROC_11}' p
            JOIN ref_eva e ON ltrim(p.eva, '0') = e.eva_clean
            WHERE p.train_type != 'Bus'
              AND NOT COALESCE(p.is_additional_stop, false)
              AND (
                  p.arrival_planned_time >= TIMESTAMP '2026-11-23 12:00:00'
                  OR p.departure_planned_time >= TIMESTAMP '2026-11-23 12:00:00'
              )
        ),
        chg_nov AS (
            SELECT
                id,
                snapshot_timestamp AS ris_ts_utc,
                timezone('UTC', timezone('Europe/Berlin', arrival_change_time)) AS ris_arr_chg_utc,
                timezone('UTC', timezone('Europe/Berlin', departure_change_time)) AS ris_dep_chg_utc,
                arrival_change_status,
                departure_change_status,
                arrival_planned_platform,
                arrival_change_platform,
                departure_planned_platform,
                departure_change_platform
            FROM '{CHG_11}'
            WHERE snapshot_timestamp >= TIMESTAMP '2026-11-23 00:00:00'
        ),
        arr_hub AS (
            SELECT *
            FROM rail_nov
            WHERE station_key IN ({hub_sql})
              AND arr_plan_local BETWEEN TIMESTAMP '2026-11-24 00:00:00' AND TIMESTAMP '2026-11-30 23:59:59'
              AND arr_plan_utc IS NOT NULL
        ),
        dep_hub AS (
            SELECT *
            FROM rail_nov
            WHERE station_key IN ({hub_sql})
              AND dep_plan_local BETWEEN TIMESTAMP '2026-11-24 00:00:00' AND TIMESTAMP '2026-12-01 01:00:00'
              AND dep_plan_utc IS NOT NULL
        ),
        -- Sample hub transfer pairs deterministically (capped to ~2 departures per arrival to keep balanced & compact)
        paired_raw AS (
            SELECT
                a.id AS id_A, a.rid AS rid_A, a.seq AS seq_A, a.station_key AS hub_station_key, a.station_name AS hub_station_name,
                a.eva_clean AS eva_A, a.lat AS hub_lat, a.lon AS hub_lon,
                a.train_type AS train_type_A, a.train_cat AS train_cat_A, a.line_number AS line_A, a.train_number AS train_number_A,
                a.arr_plan_local AS t_sched_arr_A_local, a.arr_plan_utc AS t_sched_arr_A_utc,
                a.arr_act_utc AS t_actual_arr_A_utc, a.arr_canceled AS y_canceled_A,
                d.id AS id_B, d.rid AS rid_B, d.seq AS seq_B, d.eva_clean AS eva_B,
                d.train_type AS train_type_B, d.train_cat AS train_cat_B, d.line_number AS line_B, d.train_number AS train_number_B,
                d.dep_plan_local AS t_sched_dep_B_local, d.dep_plan_utc AS t_sched_dep_B_utc,
                d.dep_act_utc AS t_actual_dep_B_utc, d.dep_canceled AS y_canceled_B,
                CAST(EXTRACT(EPOCH FROM (d.dep_plan_utc - a.arr_plan_utc)) / 60.0 AS FLOAT) AS sched_buffer_min,
                ROW_NUMBER() OVER (PARTITION BY a.id ORDER BY abs(hash(a.id || '#' || d.id))) AS dep_rn
            FROM arr_hub a
            JOIN dep_hub d
              ON a.station_key = d.station_key
             AND a.rid != d.rid
             AND d.dep_plan_utc BETWEEN a.arr_plan_utc + INTERVAL '6 minutes' AND a.arr_plan_utc + INTERVAL '35 minutes'
            WHERE (
                a.train_cat IN ('ICE', 'IC')
                OR (a.train_cat IN ('RE', 'RB', 'S') AND abs(hash(a.id)) % 10 < 3)
            )
        ),
        paired AS (
            SELECT * FROM paired_raw WHERE dep_rn <= 2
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
            WHERE p.t_sched_arr_A_local - (h.horizon_min * INTERVAL '1 minute') >= TIMESTAMP '2026-11-24 00:00:00'
        ),
        -- Deduplicate unique (id, t_now_utc, is_arr) for ASOF RIS eval, and (id, t_now_utc) for upstream obs
        uniq_legs AS (
            SELECT DISTINCT id_A AS id, rid_A AS rid, seq_A AS seq, t_now_utc, t_sched_arr_A_utc AS sched_utc, true AS is_arr FROM cutoffs
            UNION
            SELECT DISTINCT id_B AS id, rid_B AS rid, seq_B AS seq, t_now_utc, t_sched_dep_B_utc AS sched_utc, false AS is_arr FROM cutoffs
        ),
        uniq_up_legs AS (
            SELECT DISTINCT id, rid, seq, t_now_utc FROM uniq_legs
        ),
        leg_ris AS (
            SELECT
                u.id, u.t_now_utc, u.is_arr, u.sched_utc,
                ch.ris_ts_utc,
                ch.ris_arr_chg_utc,
                ch.ris_dep_chg_utc,
                ch.arrival_change_status,
                ch.departure_change_status,
                ch.arrival_planned_platform,
                ch.arrival_change_platform,
                ch.departure_planned_platform,
                ch.departure_change_platform
            FROM uniq_legs u
            ASOF LEFT JOIN chg_nov ch
              ON u.id = ch.id
             AND u.t_now_utc >= ch.ris_ts_utc
        ),
        leg_up_raw AS (
            SELECT
                u.id, u.t_now_utc, s.seq AS u_seq,
                CASE WHEN NOT s.dep_canceled AND s.dep_plan_utc IS NOT NULL AND s.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                          THEN s.dep_act_utc
                     WHEN NOT s.arr_canceled AND s.arr_plan_utc IS NOT NULL AND s.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                          THEN s.arr_act_utc END AS obs_ts,
                CASE WHEN NOT s.dep_canceled AND s.dep_plan_utc IS NOT NULL AND s.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                          THEN EXTRACT(EPOCH FROM (s.dep_act_utc - s.dep_plan_utc)) / 60.0
                     WHEN NOT s.arr_canceled AND s.arr_plan_utc IS NOT NULL AND s.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                          THEN EXTRACT(EPOCH FROM (s.arr_act_utc - s.arr_plan_utc)) / 60.0 END AS obs_d
            FROM uniq_up_legs u
            JOIN rail_nov s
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
                CAST(CASE WHEN r.ris_ts_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (r.t_now_utc - r.ris_ts_utc)) / 60.0 ELSE NULL END AS FLOAT) AS ris_age_min,
                CAST(COALESCE(
                    CASE WHEN r.is_arr AND r.ris_arr_chg_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (r.ris_arr_chg_utc - r.sched_utc)) / 60.0
                         WHEN NOT r.is_arr AND r.ris_dep_chg_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (r.ris_dep_chg_utc - r.sched_utc)) / 60.0
                         ELSE 0.0 END,
                    0.0) AS FLOAT) AS d_ris,
                CAST(CASE WHEN (r.is_arr AND r.arrival_change_status = 'c') OR (NOT r.is_arr AND r.departure_change_status = 'c') THEN 1 ELSE 0 END AS TINYINT) AS is_canceled_ris,
                CAST(CASE WHEN (r.is_arr AND r.arrival_change_platform IS NOT NULL AND (r.arrival_planned_platform IS NULL OR r.arrival_change_platform != r.arrival_planned_platform))
                            OR (NOT r.is_arr AND r.departure_change_platform IS NOT NULL AND (r.departure_planned_platform IS NULL OR r.departure_change_platform != r.departure_planned_platform))
                          THEN 1 ELSE 0 END AS TINYINT) AS is_platform_changed,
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
                c.horizon_min,
                CAST(c.horizon_min AS VARCHAR) || 'm' AS horizon_bucket,
                c.t_now_utc,
                c.t_now_local,
                c.t_sched_arr_A_utc,
                c.t_sched_dep_B_utc,
                c.sched_buffer_min,
                CAST(6.0 AS FLOAT) AS min_transfer_min,
                CAST({tod_sql('c.t_sched_arr_A_local')} AS TINYINT) AS tod_bucket,
                CAST(CASE WHEN EXTRACT(ISODOW FROM c.t_sched_arr_A_local) >= 6 THEN 1 ELSE 0 END AS TINYINT) AS is_weekend,
                -- Leg A causal features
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
                -- Leg B causal features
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
                -- DB RIS point prediction
                CAST(CASE WHEN fa.is_canceled_ris = 0 AND fb.is_canceled_ris = 0
                           AND (c.sched_buffer_min + fb.d_ris - fa.d_ris) >= 6.0
                          THEN 1 ELSE 0 END AS TINYINT) AS ris_pred_caught,
                -- Realized outcomes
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
    print(f"[transfers_test] Completed {total:,} rows in {time.time() - t0:.2f}s", flush=True)
    return total


def build_sample_routes_test(con: duckdb.DuckDBPyConnection, out_path: Path) -> int:
    """Build concrete historical itineraries from 2026-11-24..30 with exact causal t_now snapshots."""
    t0 = time.time()
    print(f"\n[sample_routes_test] Building {out_path.name}...", flush=True)

    # Ensure rail_nov and chg_nov tables exist for 2026-11-24..30
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE sr_rail AS
        SELECT
            p.id,
            regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
            CAST(p.train_line_station_num AS INTEGER) AS seq,
            e.station_key,
            COALESCE(p.station_name, e.canonical_name) AS station_name,
            p.train_type,
            {map_train_cat_sql('p.train_type')} AS train_cat,
            UPPER(REGEXP_REPLACE(COALESCE(p.line_number, ''), '\\s+', '', 'g')) AS line_number,
            COALESCE(p.train_number, '') AS train_number,
            p.arrival_planned_time AS arr_plan_local,
            p.departure_planned_time AS dep_plan_local,
            timezone('UTC', timezone('Europe/Berlin', p.arrival_planned_time)) AS arr_plan_utc,
            timezone('UTC', timezone('Europe/Berlin', COALESCE(p.arrival_change_time, p.arrival_planned_time))) AS arr_act_utc,
            timezone('UTC', timezone('Europe/Berlin', p.departure_planned_time)) AS dep_plan_utc,
            timezone('UTC', timezone('Europe/Berlin', COALESCE(p.departure_change_time, p.departure_planned_time))) AS dep_act_utc,
            COALESCE(p.arrival_is_canceled, false) AS arr_canceled,
            COALESCE(p.departure_is_canceled, false) AS dep_canceled
        FROM '{PROC_11}' p
        JOIN ref_eva e ON ltrim(p.eva, '0') = e.eva_clean
        WHERE p.train_type != 'Bus'
          AND NOT COALESCE(p.is_additional_stop, false)
          AND (
              p.arrival_planned_time >= TIMESTAMP '2026-11-23 12:00:00'
              OR p.departure_planned_time >= TIMESTAMP '2026-11-23 12:00:00'
          )
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE sr_chg AS
        SELECT
            id,
            snapshot_timestamp AS ris_ts_utc,
            timezone('UTC', timezone('Europe/Berlin', arrival_change_time)) AS ris_arr_chg_utc,
            timezone('UTC', timezone('Europe/Berlin', departure_change_time)) AS ris_dep_chg_utc,
            arrival_change_status,
            departure_change_status
        FROM '{CHG_11}'
        WHERE snapshot_timestamp >= TIMESTAMP '2026-11-23 00:00:00'
        """
    )

    all_itins = []
    # Pick itineraries across days 2026-11-24..30 at representative departure windows (08:00..18:00 local)
    for spec_idx, spec in enumerate(SAMPLE_ROUTE_SPECS):
        corridor_name = spec["corridor_name"]
        legs = spec["legs"]
        cats = spec["cats"]
        min_tr = float(spec["min_transfer_min"])

        if len(legs) == 1:
            o_key = norm_station(legs[0][0])
            d_key = norm_station(legs[0][1])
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
                        a.train_type, a.train_cat, a.line_number, a.train_number,
                        a.dep_plan_local, a.dep_plan_utc, a.dep_act_utc, a.dep_canceled,
                        b.arr_plan_local, b.arr_plan_utc, b.arr_act_utc, b.arr_canceled,
                        CAST(a.dep_plan_local AS DATE) AS service_date,
                        ROW_NUMBER() OVER (PARTITION BY CAST(a.dep_plan_local AS DATE) ORDER BY abs(EXTRACT(HOUR FROM a.dep_plan_local) - 10), a.dep_plan_utc) AS rn
                    FROM sr_rail a
                    JOIN sr_rail b ON a.rid = b.rid AND a.seq < b.seq
                    WHERE a.station_key = '{o_key}' AND b.station_key = '{d_key}'
                      AND a.dep_plan_local BETWEEN TIMESTAMP '2026-11-24 06:00:00' AND TIMESTAMP '2026-11-30 20:00:00'
                      AND b.arr_plan_local <= TIMESTAMP '2026-11-30 23:59:59'
                      AND a.dep_plan_utc IS NOT NULL AND b.arr_plan_utc IS NOT NULL
                      {cat_filter}
                )
                SELECT * FROM cand WHERE rn <= 3
                ORDER BY dep_plan_utc
                """
            ).fetchall()
            for r_idx, r in enumerate(rows):
                (
                    dep_id, arr_id, rid, dep_seq, arr_seq, from_k, to_k, ttype, tcat, line, tnum,
                    dep_loc, dep_utc, dep_act, dep_can, arr_loc, arr_utc, arr_act, arr_can, sdate, _rn
                ) = r
                for h_q in (15, 45, 90):
                    t_now_utc = dep_utc - __import__("datetime").timedelta(minutes=h_q)
                    t_now_local = dep_loc - __import__("datetime").timedelta(minutes=h_q)
                    if t_now_local < __import__("datetime").datetime(2026, 11, 24, 0, 0, 0):
                        continue
                    itin_id = f"sr_{spec_idx}_{sdate}_{r_idx}_h{h_q}"
                    all_itins.append(
                        (
                            itin_id, corridor_name, o_key, d_key, sdate, t_now_utc, t_now_local, h_q, 1, 1,
                            dep_id, arr_id, rid, dep_seq, arr_seq, from_k, to_k, ttype, tcat, line, tnum,
                            dep_utc, arr_utc, dep_act, arr_act, int(dep_can), int(arr_can), None, None
                        )
                    )
        else:
            # 3-leg itinerary: Schifferstadt -> Mannheim Hbf -> Stuttgart Hbf -> Bondorf (b Herrenberg)
            (s0, s1), (_, s2), (_, s3) = legs
            k0, k1, k2, k3 = norm_station(s0), norm_station(s1), norm_station(s2), norm_station(s3)
            rows = con.execute(
                f"""
                WITH l1 AS (
                    SELECT a.id AS dep_id, b.id AS arr_id, a.rid, a.seq AS dep_seq, b.seq AS arr_seq,
                           a.station_key AS from_k, b.station_key AS to_k,
                           a.train_type, a.train_cat, a.line_number, a.train_number,
                           a.dep_plan_local, a.dep_plan_utc, a.dep_act_utc, a.dep_canceled,
                           b.arr_plan_local, b.arr_plan_utc, b.arr_act_utc, b.arr_canceled
                    FROM sr_rail a JOIN sr_rail b ON a.rid = b.rid AND a.seq < b.seq
                    WHERE a.station_key = '{k0}' AND b.station_key = '{k1}'
                      AND a.dep_plan_local BETWEEN TIMESTAMP '2026-11-24 06:00:00' AND TIMESTAMP '2026-11-30 19:00:00'
                      AND a.dep_plan_utc IS NOT NULL AND b.arr_plan_utc IS NOT NULL
                ),
                l2 AS (
                    SELECT a.id AS dep_id, b.id AS arr_id, a.rid, a.seq AS dep_seq, b.seq AS arr_seq,
                           a.station_key AS from_k, b.station_key AS to_k,
                           a.train_type, a.train_cat, a.line_number, a.train_number,
                           a.dep_plan_local, a.dep_plan_utc, a.dep_act_utc, a.dep_canceled,
                           b.arr_plan_local, b.arr_plan_utc, b.arr_act_utc, b.arr_canceled
                    FROM sr_rail a JOIN sr_rail b ON a.rid = b.rid AND a.seq < b.seq
                    WHERE a.station_key = '{k1}' AND b.station_key = '{k2}'
                      AND a.dep_plan_local BETWEEN TIMESTAMP '2026-11-24 06:00:00' AND TIMESTAMP '2026-11-30 21:00:00'
                      AND a.dep_plan_utc IS NOT NULL AND b.arr_plan_utc IS NOT NULL
                ),
                l3 AS (
                    SELECT a.id AS dep_id, b.id AS arr_id, a.rid, a.seq AS dep_seq, b.seq AS arr_seq,
                           a.station_key AS from_k, b.station_key AS to_k,
                           a.train_type, a.train_cat, a.line_number, a.train_number,
                           a.dep_plan_local, a.dep_plan_utc, a.dep_act_utc, a.dep_canceled,
                           b.arr_plan_local, b.arr_plan_utc, b.arr_act_utc, b.arr_canceled
                    FROM sr_rail a JOIN sr_rail b ON a.rid = b.rid AND a.seq < b.seq
                    WHERE a.station_key = '{k2}' AND b.station_key = '{k3}'
                      AND a.dep_plan_local BETWEEN TIMESTAMP '2026-11-24 06:00:00' AND TIMESTAMP '2026-11-30 23:00:00'
                      AND a.dep_plan_utc IS NOT NULL AND b.arr_plan_utc IS NOT NULL
                      AND b.arr_plan_local <= TIMESTAMP '2026-11-30 23:59:59'
                ),
                joined AS (
                    SELECT
                        l1.dep_id AS d1, l1.arr_id AS a1, l1.rid AS r1, l1.dep_seq AS ds1, l1.arr_seq AS as1,
                        l1.train_type AS tt1, l1.train_cat AS tc1, l1.line_number AS ln1, l1.train_number AS tn1,
                        l1.dep_plan_local AS dl1, l1.dep_plan_utc AS du1, l1.dep_act_utc AS dau1, l1.dep_canceled AS dc1,
                        l1.arr_plan_utc AS au1, l1.arr_act_utc AS aau1, l1.arr_canceled AS ac1,
                        l2.dep_id AS d2, l2.arr_id AS a2, l2.rid AS r2, l2.dep_seq AS ds2, l2.arr_seq AS as2,
                        l2.train_type AS tt2, l2.train_cat AS tc2, l2.line_number AS ln2, l2.train_number AS tn2,
                        l2.dep_plan_utc AS du2, l2.dep_act_utc AS dau2, l2.dep_canceled AS dc2,
                        l2.arr_plan_utc AS au2, l2.arr_act_utc AS aau2, l2.arr_canceled AS ac2,
                        l3.dep_id AS d3, l3.arr_id AS a3, l3.rid AS r3, l3.dep_seq AS ds3, l3.arr_seq AS as3,
                        l3.train_type AS tt3, l3.train_cat AS tc3, l3.line_number AS ln3, l3.train_number AS tn3,
                        l3.dep_plan_utc AS du3, l3.dep_act_utc AS dau3, l3.dep_canceled AS dc3,
                        l3.arr_plan_utc AS au3, l3.arr_act_utc AS aau3, l3.arr_canceled AS ac3,
                        CAST(l1.dep_plan_local AS DATE) AS service_date,
                        EXTRACT(EPOCH FROM (l2.dep_plan_utc - l1.arr_plan_utc)) / 60.0 AS buf12,
                        EXTRACT(EPOCH FROM (l3.dep_plan_utc - l2.arr_plan_utc)) / 60.0 AS buf23,
                        CASE
                            WHEN EXTRACT(EPOCH FROM (l2.dep_plan_utc - l1.arr_plan_utc)) / 60.0 >= 10.0
                             AND EXTRACT(EPOCH FROM (l3.dep_plan_utc - l2.arr_plan_utc)) / 60.0 >= 10.0
                            THEN 'resilient'
                            ELSE 'tight'
                        END AS tier
                    FROM l1
                    JOIN l2 ON l2.dep_plan_utc BETWEEN l1.arr_plan_utc + INTERVAL '6 minutes' AND l1.arr_plan_utc + INTERVAL '45 minutes' AND l1.rid != l2.rid
                    JOIN l3 ON l3.dep_plan_utc BETWEEN l2.arr_plan_utc + INTERVAL '6 minutes' AND l2.arr_plan_utc + INTERVAL '45 minutes' AND l2.rid != l3.rid
                ),
                dedup_phys AS (
                    SELECT *,
                           ROW_NUMBER() OVER (
                               PARTITION BY du1, au1, du2, au2, du3, au3
                               ORDER BY CASE WHEN tc3 = 'IC' THEN 0 ELSE 1 END, r1, r2, r3
                           ) AS phys_rn
                    FROM joined
                ),
                ranked AS (
                    SELECT *,
                           ROW_NUMBER() OVER (
                               PARTITION BY service_date, tier
                               ORDER BY abs(EXTRACT(HOUR FROM dl1) - 10), EXTRACT(EPOCH FROM (au3 - du1)), du1
                           ) AS rn
                    FROM dedup_phys
                    WHERE phys_rn = 1
                )
                SELECT d1, a1, r1, ds1, as1, tt1, tc1, ln1, tn1, dl1, du1, dau1, dc1, au1, aau1, ac1,
                       d2, a2, r2, ds2, as2, tt2, tc2, ln2, tn2, du2, dau2, dc2, au2, aau2, ac2,
                       d3, a3, r3, ds3, as3, tt3, tc3, ln3, tn3, du3, dau3, dc3, au3, aau3, ac3,
                       service_date, buf12, buf23, rn
                FROM ranked
                WHERE (tier = 'tight' AND rn <= 2) OR (tier = 'resilient' AND rn <= 2)
                ORDER BY du1
                """
            ).fetchall()
            for r_idx, r in enumerate(rows):
                (
                    d1, a1, r1, ds1, as1, tt1, tc1, ln1, tn1, dl1, du1, dau1, dc1, au1, aau1, ac1,
                    d2, a2, r2, ds2, as2, tt2, tc2, ln2, tn2, du2, dau2, dc2, au2, aau2, ac2,
                    d3, a3, r3, ds3, as3, tt3, tc3, ln3, tn3, du3, dau3, dc3, au3, aau3, ac3,
                    sdate, buf12, buf23, _rn
                ) = r
                c12 = 1 if (not ac1 and not dc2 and (dau2 - aau1).total_seconds() / 60.0 >= min_tr) else 0
                c23 = 1 if (not ac2 and not dc3 and (dau3 - aau2).total_seconds() / 60.0 >= min_tr) else 0
                for h_q in (15, 45, 90):
                    t_now_utc = du1 - __import__("datetime").timedelta(minutes=h_q)
                    t_now_local = dl1 - __import__("datetime").timedelta(minutes=h_q)
                    if t_now_local < __import__("datetime").datetime(2026, 11, 24, 0, 0, 0):
                        continue
                    itin_id = f"sr_{spec_idx}_{sdate}_{r_idx}_h{h_q}"
                    all_itins.append((itin_id, corridor_name, k0, k3, sdate, t_now_utc, t_now_local, h_q, 3, 1,
                                      d1, a1, r1, ds1, as1, k0, k1, tt1, tc1, ln1, tn1, du1, au1, dau1, aau1, int(dc1), int(ac1), float(buf12), c12))
                    all_itins.append((itin_id, corridor_name, k0, k3, sdate, t_now_utc, t_now_local, h_q, 3, 2,
                                      d2, a2, r2, ds2, as2, k1, k2, tt2, tc2, ln2, tn2, du2, au2, dau2, aau2, int(dc2), int(ac2), float(buf23), c23))
                    all_itins.append((itin_id, corridor_name, k0, k3, sdate, t_now_utc, t_now_local, h_q, 3, 3,
                                      d3, a3, r3, ds3, as3, k2, k3, tt3, tc3, ln3, tn3, du3, au3, dau3, aau3, int(dc3), int(ac3), None, None))

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE sr_legs_raw (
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
    con.executemany("INSERT INTO sr_legs_raw VALUES (" + ", ".join(["?"] * 29) + ")", all_itins)

    # Attach strictly causal DB RIS + upstream trajectory features at query_t_now_utc
    rel = con.sql(
        """
        WITH dep_ris AS (
            SELECT l.itinerary_id, l.leg_idx,
                   ch.ris_ts_utc AS dep_ris_ts_utc,
                   COALESCE(EXTRACT(EPOCH FROM (ch.ris_dep_chg_utc - l.t_sched_dep_utc)) / 60.0, 0.0) AS d_ris_dep,
                   CASE WHEN ch.departure_change_status = 'c' THEN 1 ELSE 0 END AS ris_dep_canceled
            FROM sr_legs_raw l
            ASOF LEFT JOIN sr_chg ch ON l.dep_id = ch.id AND l.query_t_now_utc >= ch.ris_ts_utc
        ),
        arr_ris AS (
            SELECT l.itinerary_id, l.leg_idx,
                   ch.ris_ts_utc AS arr_ris_ts_utc,
                   COALESCE(EXTRACT(EPOCH FROM (ch.ris_arr_chg_utc - l.t_sched_arr_utc)) / 60.0, 0.0) AS d_ris_arr,
                   CASE WHEN ch.arrival_change_status = 'c' THEN 1 ELSE 0 END AS ris_arr_canceled
            FROM sr_legs_raw l
            ASOF LEFT JOIN sr_chg ch ON l.arr_id = ch.id AND l.query_t_now_utc >= ch.ris_ts_utc
        ),
        up_raw AS (
            SELECT l.itinerary_id, l.leg_idx, s.seq AS u_seq,
                   CASE WHEN NOT s.dep_canceled AND s.dep_plan_utc IS NOT NULL AND s.dep_act_utc <= l.query_t_now_utc - INTERVAL '90 seconds'
                             THEN s.dep_act_utc
                        WHEN NOT s.arr_canceled AND s.arr_plan_utc IS NOT NULL AND s.arr_act_utc <= l.query_t_now_utc - INTERVAL '90 seconds'
                             THEN s.arr_act_utc END AS obs_ts,
                   CASE WHEN NOT s.dep_canceled AND s.dep_plan_utc IS NOT NULL AND s.dep_act_utc <= l.query_t_now_utc - INTERVAL '90 seconds'
                             THEN EXTRACT(EPOCH FROM (s.dep_act_utc - s.dep_plan_utc)) / 60.0
                        WHEN NOT s.arr_canceled AND s.arr_plan_utc IS NOT NULL AND s.arr_act_utc <= l.query_t_now_utc - INTERVAL '90 seconds'
                             THEN EXTRACT(EPOCH FROM (s.arr_act_utc - s.arr_plan_utc)) / 60.0 END AS obs_d
            FROM sr_legs_raw l
            JOIN sr_rail s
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
            FROM sr_legs_raw l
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
    print(f"[sample_routes_test] Completed {tbl.num_rows:,} leg rows in {time.time() - t0:.2f}s", flush=True)
    return tbl.num_rows


def run_leakage_and_quality_assertions(con: duckdb.DuckDBPyConnection) -> dict:
    """Run exhaustive zero-leakage, split-isolation, and integrity assertions on saved Parquets."""
    print("\n[verify] Running automated causal leakage & split-isolation assertions...", flush=True)
    p_train = OUT_DIR / "snapshots_train.parquet"
    p_val = OUT_DIR / "snapshots_val.parquet"
    p_test = OUT_DIR / "snapshots_test.parquet"
    p_ko = OUT_DIR / "knockon_slice_test.parquet"
    p_tr = OUT_DIR / "transfers_test.parquet"
    p_sr = OUT_DIR / "sample_routes_test.parquet"

    stats: dict[str, dict] = {}
    for name, p in [("train", p_train), ("val", p_val), ("test", p_test)]:
        row = con.execute(
            f"""
            SELECT
                COUNT(*) AS n_rows,
                COUNT(DISTINCT (id, t_now_utc)) AS n_uniq,
                MIN(service_date) AS min_date,
                MAX(service_date) AS max_date,
                MIN(t_sched_arr_local) AS min_arr_local,
                MAX(t_sched_arr_local) AS max_arr_local,
                MIN(t_now_local) AS min_tnow_local,
                MAX(t_now_local) AS max_tnow_local,
                MIN(t_sched_arr_utc) AS min_arr_utc,
                MAX(t_sched_arr_utc) AS max_arr_utc,
                MIN(t_now_utc) AS min_tnow_utc,
                MAX(t_now_utc) AS max_tnow_utc,
                SUM(CASE WHEN ris_snapshot_ts_utc > t_now_utc THEN 1 ELSE 0 END) AS ris_leak,
                SUM(CASE WHEN t_actual_used_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END) AS obs_leak,
                SUM(CASE WHEN knockon_fv_obs_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END) AS ko_leak,
                SUM(CASE WHEN h_arr_min < 5.0 OR h_arr_min > 210.0 THEN 1 ELSE 0 END) AS h_oob,
                SUM(CASE WHEN station_key IS NULL OR station_key = '' THEN 1 ELSE 0 END) AS null_skey,
                AVG(CASE WHEN lat IS NOT NULL AND lon IS NOT NULL THEN 1.0 ELSE 0.0 END) AS geo_cov
            FROM '{p}'
            """
        ).fetchone()
        (
            n_rows, n_uniq, min_d, max_d, min_al, max_al, min_tl, max_tl,
            min_au, max_au, min_tu, max_tu, ris_leak, obs_leak, ko_leak, h_oob, null_skey, geo_cov
        ) = row
        assert n_rows > 0, f"{name} is empty!"
        assert n_rows == n_uniq, f"{name} duplicate (id, t_now_utc): {n_rows} vs {n_uniq}"
        assert ris_leak == 0, f"{name} RIS leakage: {ris_leak}"
        assert obs_leak == 0, f"{name} upstream obs leakage: {obs_leak}"
        assert ko_leak == 0, f"{name} knock-on obs leakage: {ko_leak}"
        assert h_oob == 0, f"{name} horizon out of bounds: {h_oob}"
        assert null_skey == 0, f"{name} null station_key: {null_skey}"
        assert geo_cov > 0.99, f"{name} low geo coverage: {geo_cov}"

        horizons = dict(
            con.execute(f"SELECT horizon_bucket, COUNT(*) FROM '{p}' GROUP BY 1 ORDER BY 1").fetchall()
        )
        cats = dict(
            con.execute(f"SELECT train_cat, COUNT(*) FROM '{p}' GROUP BY 1 ORDER BY 1").fetchall()
        )
        stats[name] = {
            "n_rows": int(n_rows),
            "min_date": str(min_d),
            "max_date": str(max_d),
            "min_arr_local": str(min_al),
            "max_arr_local": str(max_al),
            "min_tnow_local": str(min_tl),
            "max_tnow_local": str(max_tl),
            "min_arr_utc": min_au,
            "max_arr_utc": max_au,
            "min_tnow_utc": min_tu,
            "max_tnow_utc": max_tu,
            "ris_leak": int(ris_leak),
            "obs_leak": int(obs_leak),
            "ko_leak": int(ko_leak),
            "geo_cov": float(geo_cov),
            "horizons": {k: int(v) for k, v in horizons.items()},
            "cats": {k: int(v) for k, v in cats.items()},
        }

    # Strict chronological split assertions
    assert stats["train"]["min_date"] == "2026-10-01" and stats["train"]["max_date"] == "2026-11-18"
    assert stats["val"]["min_date"] == "2026-11-19" and stats["val"]["max_date"] == "2026-11-23"
    assert stats["test"]["min_date"] == "2026-11-24" and stats["test"]["max_date"] == "2026-11-30"
    assert stats["train"]["max_arr_utc"] < stats["val"]["min_arr_utc"]
    assert stats["val"]["max_arr_utc"] < stats["test"]["min_arr_utc"]
    assert stats["train"]["max_tnow_utc"] < stats["val"]["min_tnow_utc"]
    assert stats["val"]["max_tnow_utc"] < stats["test"]["min_tnow_utc"]

    # Knock-on slice assertions
    ko_row = con.execute(
        f"""
        SELECT COUNT(*),
               COUNT(DISTINCT (id, t_now_utc)),
               MIN(service_date), MAX(service_date),
               SUM(CASE WHEN ris_snapshot_ts_utc > t_now_utc THEN 1 ELSE 0 END),
               SUM(CASE WHEN t_actual_used_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END),
               SUM(CASE WHEN knockon_fv_obs_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END),
               SUM(CASE WHEN train_cat NOT IN ('RE', 'RB', 'S') OR is_canceled_ris != 0 OR d_ris > 2.0 OR COALESCE(d_obs_upstream, 0.0) > 2.0 OR knockon_upstream_ice_late != 1 THEN 1 ELSE 0 END),
               AVG(y_delay_min)
        FROM '{p_ko}'
        """
    ).fetchone()
    assert ko_row[0] > 0, "knockon_slice_test is empty!"
    assert ko_row[0] == ko_row[1], f"knockon duplicate (id, t_now_utc): {ko_row[0]} vs {ko_row[1]}"
    assert ko_row[4] == 0 and ko_row[5] == 0 and ko_row[6] == 0, f"knockon leakage: {ko_row[4:7]}"
    assert ko_row[7] == 0, f"knockon filter violation: {ko_row[7]}"
    stats["knockon_slice_test"] = {
        "n_rows": int(ko_row[0]),
        "min_date": str(ko_row[2]),
        "max_date": str(ko_row[3]),
        "mean_realized_delay_min": round(float(ko_row[8]), 2),
    }

    # Transfers test assertions
    tr_row = con.execute(
        f"""
        SELECT COUNT(*),
               COUNT(DISTINCT (id_A, id_B, t_now_utc)),
               MIN(service_date), MAX(service_date),
               SUM(CASE WHEN ris_snapshot_ts_A_utc > t_now_utc OR ris_snapshot_ts_B_utc > t_now_utc THEN 1 ELSE 0 END),
               SUM(CASE WHEN t_obs_max_A_utc > t_now_utc - INTERVAL '90 seconds' OR t_obs_max_B_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END),
               SUM(CASE WHEN sched_buffer_min < 6.0 OR sched_buffer_min > 35.0 THEN 1 ELSE 0 END),
               AVG(CAST(caught AS DOUBLE)),
               AVG(CAST(ris_pred_caught AS DOUBLE))
        FROM '{p_tr}'
        """
    ).fetchone()
    assert tr_row[0] > 0, "transfers_test is empty!"
    assert tr_row[0] == tr_row[1], f"transfers duplicate (id_A, id_B, t_now_utc): {tr_row[0]} vs {tr_row[1]}"
    assert tr_row[4] == 0 and tr_row[5] == 0, f"transfers leakage: {tr_row[4:6]}"
    assert tr_row[6] == 0, f"transfers buffer OOB: {tr_row[6]}"
    stats["transfers_test"] = {
        "n_rows": int(tr_row[0]),
        "min_date": str(tr_row[2]),
        "max_date": str(tr_row[3]),
        "actual_catch_rate": round(float(tr_row[7]), 4),
        "ris_pred_catch_rate": round(float(tr_row[8]), 4),
    }

    # Sample routes assertions
    sr_row = con.execute(
        f"""
        SELECT COUNT(*),
               COUNT(DISTINCT itinerary_id),
               COUNT(DISTINCT corridor_name),
               MIN(service_date), MAX(service_date),
               SUM(CASE WHEN ris_snapshot_ts_utc > query_t_now_utc
                          OR dep_ris_ts_utc > query_t_now_utc
                          OR arr_ris_ts_utc > query_t_now_utc THEN 1 ELSE 0 END),
               SUM(CASE WHEN t_actual_used_max_utc > query_t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END)
        FROM '{p_sr}'
        """
    ).fetchone()
    assert sr_row[0] > 0 and sr_row[2] >= 6, f"sample_routes_test insufficient: {sr_row}"
    assert sr_row[5] == 0 and sr_row[6] == 0, f"sample_routes leakage: {sr_row[5:7]}"
    stats["sample_routes_test"] = {
        "n_leg_rows": int(sr_row[0]),
        "n_itineraries": int(sr_row[1]),
        "n_corridors": int(sr_row[2]),
        "min_date": str(sr_row[3]),
        "max_date": str(sr_row[4]),
    }

    total_bytes = sum(p.stat().st_size for p in OUT_DIR.glob("*.parquet"))
    assert total_bytes <= MAX_OUTPUT_BYTES, f"Output size {total_bytes / 1024**3:.2f} GiB exceeds 5 GiB limit!"
    stats["total_output_mb"] = round(total_bytes / (1024 * 1024), 2)
    print(f"[verify] ALL ASSERTIONS PASSED (0 leakage violations, total size {stats['total_output_mb']:.2f} MiB).", flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 2 zero-leakage causal snapshot datasets.")
    parser.add_argument("--memory-limit", default="8GB", help="DuckDB memory limit (default: 8GB)")
    args = parser.parse_args()

    t_all = time.time()
    free_before = check_disk_budget()
    print(f"[start] Free disk space: {free_before / 1024**3:.2f} GiB", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tmp_dir = OUT_DIR / ".duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET temp_directory='{tmp_dir}'")
    con.execute("SET preserve_insertion_order=false")

    try:
        register_reference_tables(con)

        # 1. Train: 2026-10-01 .. 2026-11-18 (chunked for bounded RAM)
        train_chunks = [
            ("2026-10-01", "2026-10-16"),
            ("2026-10-17", "2026-11-02"),
            ("2026-11-03", "2026-11-18"),
        ]
        build_split_snapshots(
            con,
            split_name="train",
            date_chunks=train_chunks,
            out_path=OUT_DIR / "snapshots_train.parquet",
            ice_pct=100,
            re_pct=15,
            rbs_pct=4,
            cutoff_step_min=60,
        )

        # 2. Val / Calibration: 2026-11-19 .. 2026-11-23
        build_split_snapshots(
            con,
            split_name="val",
            date_chunks=[("2026-11-19", "2026-11-23")],
            out_path=OUT_DIR / "snapshots_val.parquet",
            ice_pct=100,
            re_pct=50,
            rbs_pct=15,
            cutoff_step_min=60,
        )

        # 3. Held-Out Test: 2026-11-24 .. 2026-11-30 (+ full unsampled knockon_slice_test.parquet)
        build_split_snapshots(
            con,
            split_name="test",
            date_chunks=[("2026-11-24", "2026-11-30")],
            out_path=OUT_DIR / "snapshots_test.parquet",
            ice_pct=100,
            re_pct=50,
            rbs_pct=15,
            cutoff_step_min=60,
            also_build_knockon_slice_path=OUT_DIR / "knockon_slice_test.parquet",
        )

        # 4. Held-out multi-leg hub transfers
        build_transfers_test(con, OUT_DIR / "transfers_test.parquet")

        # 5. Held-out concrete sample routes
        build_sample_routes_test(con, OUT_DIR / "sample_routes_test.parquet")

        # 6. Automated zero-leakage & split assertions
        stats = run_leakage_and_quality_assertions(con)
    finally:
        con.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)
    free_after = check_disk_budget()

    print("\n=== BUILD SUMMARY ===")
    for k, v in stats.items():
        if isinstance(v, dict):
            clean_v = {kk: (str(vv) if not isinstance(vv, (int, float, str, dict)) else vv) for kk, vv in v.items()}
            print(f"  {k}: {clean_v}")
        else:
            print(f"  {k}: {v}")
    print(f"  free_disk_after_gib: {free_after / 1024**3:.2f}")
    print(f"  total_elapsed_sec: {time.time() - t_all:.2f}")


if __name__ == "__main__":
    main()
