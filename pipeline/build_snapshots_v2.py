"""Overnight Phase A Step 2: Expanded Multi-Month Causal EB Priors & Train Snapshots v2.

Builds:
  1. ``data/processed/benchmarks/poc_eb_causal_v2.json``
     - Strictly on 2026-07-01 .. 2026-11-18 (ZERO dates >= 2026-11-19).
     - Exact Hierarchical EB PMF lookups + ``line_avg_recovery_per_stop`` and
       ``cat_avg_recovery_per_stop`` slopes (EB-shrunk delay recovery per stop).
  2. ``data/processed/snapshots_v2/snapshots_train_v2.parquet``
     - ~11M causal training snapshots over 2026-07-01 .. 2026-11-18:
       * 2026-07-01..2026-09-30 (60m cutoffs, 50% ICE/IC, 5% RE, 1.2% RB/S -> ~3.3M rows)
       * 2026-10-01..2026-11-18 (30m cutoffs, 100% ICE/IC, 12% RE, 2.5% RB/S -> ~7.6M rows)
       * Doubled+ FV (ICE/IC) coverage (~3.9M vs ~1.34M in v1).
       * Explicit ``train_sample_weight`` column (normalized mean 1.0; unbiased category
         mix + higher weight on Oct-Nov18 full-IRIS window).
  3. Symlinks in ``data/processed/snapshots_v2/`` pointing to the 5 unchanged frozen
     held-out eval Parquets in ``data/processed/snapshots/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import time
import unicodedata
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
HF_DIR = RAW_DIR / "hf"
PROC_DIR = ROOT / "data" / "processed"
SNAP_V1_DIR = PROC_DIR / "snapshots"
OUT_DIR = PROC_DIR / "snapshots_v2"
BENCH_DIR = PROC_DIR / "benchmarks"

PROC_FILES = {
    7: HF_DIR / "monthly_processed_data" / "data-2026-07.parquet",
    8: HF_DIR / "monthly_processed_data" / "data-2026-08.parquet",
    9: HF_DIR / "monthly_processed_data" / "data-2026-09.parquet",
    10: HF_DIR / "monthly_processed_data" / "data-2026-10.parquet",
    11: RAW_DIR / "data-2026-11.parquet",
}
CHG_FILES = {
    7: HF_DIR / "monthly_processed_data_change" / "data-2026-07.parquet",
    8: HF_DIR / "monthly_processed_data_change" / "data-2026-08.parquet",
    9: HF_DIR / "monthly_processed_data_change" / "data-2026-09.parquet",
    10: HF_DIR / "monthly_processed_data_change" / "data-2026-10.parquet",
    11: HF_DIR / "monthly_processed_data_change" / "data-2026-11.parquet",
}
PLAN_FILES = {
    7: HF_DIR / "monthly_processed_data_plan" / "data-2026-07.parquet",
    8: HF_DIR / "monthly_processed_data_plan" / "data-2026-08.parquet",
    9: HF_DIR / "monthly_processed_data_plan" / "data-2026-09.parquet",
    10: HF_DIR / "monthly_processed_data_plan" / "data-2026-10.parquet",
    11: HF_DIR / "monthly_processed_data_plan" / "data-2026-11.parquet",
}

MOBILITHEK_STATIONS = RAW_DIR / "mobilithek" / "stations.parquet"
DB_STATIONS_2026_11 = PROC_DIR / "db_stations_2026_11.parquet"
STATIONS_CSV = RAW_DIR / "stations.csv"

POC_EB_V2_JSON = BENCH_DIR / "poc_eb_causal_v2.json"
TRAIN_V2_PATH = OUT_DIR / "snapshots_train_v2.parquet"

FROZEN_EVAL_NAMES = (
    "snapshots_val.parquet",
    "snapshots_test.parquet",
    "knockon_slice_test.parquet",
    "transfers_test.parquet",
    "sample_routes_test.parquet",
)

MIN_FREE_BYTES = 25 * 1024**3  # >= 25 GiB free required

# POC Empirical Bayes constants (matching eval_harness.py & engine/src/delay_model.rs)
BIN_UPPER = [0, 1, 2, 4, 6, 9, 13, 18, 25, 35, 50, 70, 95, 130, 10000]
BIN_DEFAULT_CENTERS = [0.0, 1.0, 2.0, 3.5, 5.5, 8.0, 11.5, 16.0, 22.0, 30.0, 42.0, 60.0, 82.0, 110.0, 155.0]
M_CAT = 25.0
M_CAT_TOD = 25.0
M_CAT_PROG = 25.0
M_STATION_CAT = 20.0
M_STATION_CAT_TOD = 18.0
M_LINE_STATION = 20.0
M_LINE_RECOVERY = 100.0


def norm_station(name: str | None) -> str:
    """Normalize German station names identically to build_snapshots.py & eval_harness.py."""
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


def prog_sql(col: str = "train_line_station_num") -> str:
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


def register_reference_tables_v2(con: duckdb.DuckDBPyConnection) -> None:
    """Register station metadata & <= 2026-11-18 static train_owner lookup across Jul-Nov."""
    print("[init] Building station coordinate & canonical key index across Jul-Nov...", flush=True)
    eva_coords: dict[str, tuple[float, float]] = {}
    if MOBILITHEK_STATIONS.exists():
        rows = con.execute(
            f"""
            SELECT ltrim(CAST(eva AS VARCHAR), '0') AS eva_clean,
                   FIRST(lat) AS lat,
                   FIRST(lon) AS lon
            FROM '{MOBILITHEK_STATIONS}'
            WHERE eva IS NOT NULL AND lat IS NOT NULL AND lon IS NOT NULL
            GROUP BY 1
            """
        ).fetchall()
        for eva_clean, lat, lon in rows:
            eva_coords[eva_clean] = (float(lat), float(lon))

    if DB_STATIONS_2026_11.exists():
        rows = con.execute(
            f"""
            SELECT ltrim(CAST(eva AS VARCHAR), '0') AS eva_clean,
                   FIRST(lat) AS lat,
                   FIRST(lon) AS lon
            FROM '{DB_STATIONS_2026_11}'
            WHERE eva IS NOT NULL AND lat IS NOT NULL AND lon IS NOT NULL
            GROUP BY 1
            """
        ).fetchall()
        for eva_clean, lat, lon in rows:
            eva_coords.setdefault(eva_clean, (float(lat), float(lon)))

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

    proc_eva_union = " UNION ALL ".join(
        f"SELECT eva, station_name, xml_station_name FROM '{p}' WHERE eva IS NOT NULL"
        for p in PROC_FILES.values()
    )
    pq_evas = con.execute(
        f"""
        SELECT ltrim(eva, '0') AS eva_clean,
               FIRST(COALESCE(station_name, xml_station_name)) AS sname
        FROM ({proc_eva_union})
        GROUP BY 1
        """
    ).fetchall()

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

    print("[init] Building static <= 2026-11-18 train_owner fallback lookup across Jul-Nov...", flush=True)
    plan_line_union = f"""
        SELECT train_type, arrival_line_number, departure_line_number, train_owner
        FROM '{PLAN_FILES[7]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp < TIMESTAMP '2026-08-01 00:00:00'
        UNION ALL
        SELECT train_type, arrival_line_number, departure_line_number, train_owner
        FROM '{PLAN_FILES[8]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp >= TIMESTAMP '2026-08-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-09-01 00:00:00'
        UNION ALL
        SELECT train_type, arrival_line_number, departure_line_number, train_owner
        FROM '{PLAN_FILES[9]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp >= TIMESTAMP '2026-09-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-10-01 00:00:00'
        UNION ALL
        SELECT train_type, arrival_line_number, departure_line_number, train_owner
        FROM '{PLAN_FILES[10]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp >= TIMESTAMP '2026-10-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-11-01 00:00:00'
        UNION ALL
        SELECT train_type, arrival_line_number, departure_line_number, train_owner
        FROM '{PLAN_FILES[11]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp >= TIMESTAMP '2026-11-01 00:00:00' AND snapshot_timestamp <= TIMESTAMP '2026-11-18 22:59:59'
    """
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ref_owner_line AS
        SELECT train_type,
               UPPER(REGEXP_REPLACE(COALESCE(arrival_line_number, departure_line_number, ''), '\\s+', '', 'g')) AS line_clean,
               MODE(train_owner) AS train_owner
        FROM ({plan_line_union})
        WHERE COALESCE(arrival_line_number, departure_line_number, '') != ''
        GROUP BY 1, 2
        """
    )

    plan_num_union = f"""
        SELECT train_type, train_number, train_owner
        FROM '{PLAN_FILES[7]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp < TIMESTAMP '2026-08-01 00:00:00'
        UNION ALL
        SELECT train_type, train_number, train_owner
        FROM '{PLAN_FILES[8]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp >= TIMESTAMP '2026-08-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-09-01 00:00:00'
        UNION ALL
        SELECT train_type, train_number, train_owner
        FROM '{PLAN_FILES[9]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp >= TIMESTAMP '2026-09-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-10-01 00:00:00'
        UNION ALL
        SELECT train_type, train_number, train_owner
        FROM '{PLAN_FILES[10]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp >= TIMESTAMP '2026-10-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-11-01 00:00:00'
        UNION ALL
        SELECT train_type, train_number, train_owner
        FROM '{PLAN_FILES[11]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND snapshot_timestamp >= TIMESTAMP '2026-11-01 00:00:00' AND snapshot_timestamp <= TIMESTAMP '2026-11-18 22:59:59'
    """
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ref_owner_num AS
        SELECT train_type,
               train_number,
               MODE(train_owner) AS train_owner
        FROM ({plan_num_union})
        WHERE train_number IS NOT NULL
        GROUP BY 1, 2
        """
    )


def build_causal_poc_eb_v2(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Fit Causal EB PMF priors + line_avg_recovery_per_stop strictly on 2026-07-01..2026-11-18."""
    t0 = time.time()
    print("\n[poc_eb_v2] Fitting multi-month causal EB priors & recovery slopes on 2026-07-01..2026-11-18...", flush=True)

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _eb_events AS
        WITH raw_u AS (
            SELECT id, eva, train_type, line_number, train_line_station_num,
                   arrival_planned_time, arrival_change_time, arrival_is_canceled
            FROM '{PROC_FILES[7]}'
            WHERE arrival_planned_time >= TIMESTAMP '2026-07-01 00:00:00'
              AND arrival_planned_time < TIMESTAMP '2026-08-01 00:00:00'
              AND train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
            UNION ALL
            SELECT id, eva, train_type, line_number, train_line_station_num,
                   arrival_planned_time, arrival_change_time, arrival_is_canceled
            FROM '{PROC_FILES[8]}'
            WHERE arrival_planned_time >= TIMESTAMP '2026-08-01 00:00:00'
              AND arrival_planned_time < TIMESTAMP '2026-09-01 00:00:00'
              AND train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
            UNION ALL
            SELECT id, eva, train_type, line_number, train_line_station_num,
                   arrival_planned_time, arrival_change_time, arrival_is_canceled
            FROM '{PROC_FILES[9]}'
            WHERE arrival_planned_time >= TIMESTAMP '2026-09-01 00:00:00'
              AND arrival_planned_time < TIMESTAMP '2026-10-01 00:00:00'
              AND train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
            UNION ALL
            SELECT id, eva, train_type, line_number, train_line_station_num,
                   arrival_planned_time, arrival_change_time, arrival_is_canceled
            FROM '{PROC_FILES[10]}'
            WHERE arrival_planned_time >= TIMESTAMP '2026-10-01 00:00:00'
              AND arrival_planned_time < TIMESTAMP '2026-11-01 00:00:00'
              AND train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
            UNION ALL
            SELECT id, eva, train_type, line_number, train_line_station_num,
                   arrival_planned_time, arrival_change_time, arrival_is_canceled
            FROM '{PROC_FILES[11]}'
            WHERE arrival_planned_time >= TIMESTAMP '2026-11-01 00:00:00'
              AND arrival_planned_time < TIMESTAMP '2026-11-19 00:00:00'
              AND train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
        ),
        delays AS (
            SELECT
                r.id,
                regexp_extract(r.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
                CAST(r.train_line_station_num AS INTEGER) AS seq,
                CAST(r.arrival_planned_time AS DATE) AS service_date,
                e.station_key,
                {map_train_cat_sql('r.train_type')} AS cat,
                UPPER(REGEXP_REPLACE(COALESCE(r.line_number, ''), '\\s+', '', 'g')) AS line_clean,
                {tod_sql('r.arrival_planned_time')} AS tod,
                CASE WHEN EXTRACT(ISODOW FROM r.arrival_planned_time) >= 6 THEN 1 ELSE 0 END AS is_wknd,
                {prog_sql('r.train_line_station_num')} AS prog,
                CAST(COALESCE(r.arrival_is_canceled, false) AS INTEGER) AS canceled,
                EXTRACT(
                    EPOCH FROM (
                        timezone('UTC', timezone('Europe/Berlin', COALESCE(r.arrival_change_time, r.arrival_planned_time)))
                        - timezone('UTC', timezone('Europe/Berlin', r.arrival_planned_time))
                    )
                ) / 60.0 AS delay_in_min
            FROM raw_u r
            JOIN ref_eva e ON ltrim(r.eva, '0') = e.eva_clean
            WHERE e.station_key IS NOT NULL AND e.station_key != ''
        )
        SELECT
            id, rid, seq, service_date,
            station_key, cat, line_clean, tod, is_wknd, prog, canceled,
            {delay_bin_sql('delay_in_min')} AS bin,
            GREATEST(0.0, LEAST(180.0, delay_in_min)) AS delay_clamped,
            GREATEST(-15.0, LEAST(240.0, delay_in_min)) AS delay_clipped
        FROM delays
        """
    )

    stats_row = con.execute(
        "SELECT COUNT(*), MIN(service_date), MAX(service_date) FROM _eb_events"
    ).fetchone()
    n_events = int(stats_row[0])
    min_d, max_d = str(stats_row[1]), str(stats_row[2])
    assert min_d == "2026-07-01" and max_d == "2026-11-18", f"EB v2 date leak: {min_d}..{max_d}"

    def fetch_agg(group_cols: list[str]) -> dict[tuple, tuple[float, np.ndarray, float]]:
        cols_sel = ", ".join(group_cols)
        grp = ", ".join(str(i + 1) for i in range(len(group_cols)))
        bin_cols = ", ".join(f"SUM(CASE WHEN canceled = 0 AND bin = {b} THEN 1 ELSE 0 END)" for b in range(15))
        sql = f"""
            SELECT {cols_sel + ',' if cols_sel else ''}
                   COUNT(*) AS n_tot,
                   SUM(canceled) AS n_can,
                   {bin_cols}
            FROM _eb_events
            {f'GROUP BY {grp}' if grp else ''}
        """
        out = {}
        for row in con.execute(sql).fetchall():
            k = tuple(row[: len(group_cols)])
            n_tot = float(row[len(group_cols)])
            n_can = float(row[len(group_cols) + 1])
            counts = np.array(row[len(group_cols) + 2 :], dtype=np.float64)
            out[k] = (n_tot, counts, n_can)
        return out

    def shrink(
        n_tot: float, counts: np.ndarray, n_can: float, parent_pmf: np.ndarray, parent_can: float, m: float
    ) -> tuple[np.ndarray, float]:
        n_noncan = counts.sum()
        emp_can = n_can / n_tot if n_tot > 0 else parent_can
        p_can = (n_tot * emp_can + m * parent_can) / (n_tot + m)
        if n_noncan > 0:
            emp_pmf = counts / n_noncan
            pmf = (n_noncan * emp_pmf + m * parent_pmf) / (n_noncan + m)
        else:
            pmf = parent_pmf.copy()
        pmf = pmf / pmf.sum()
        return pmf, float(p_can)

    centers_rows = con.execute(
        "SELECT bin, AVG(delay_clamped) FROM _eb_events WHERE canceled = 0 GROUP BY 1 ORDER BY 1"
    ).fetchall()
    bin_centers = list(BIN_DEFAULT_CENTERS)
    for b, avg_d in centers_rows:
        if avg_d is not None:
            bin_centers[int(b)] = round(float(avg_d), 3)

    g_tot, g_cnt, g_can = fetch_agg([])[()]
    global_pmf = g_cnt / g_cnt.sum()
    global_can = g_can / g_tot

    cat_probs: dict[str, tuple[np.ndarray, float]] = {}
    for (cat,), (n, cnt, n_can) in fetch_agg(["cat"]).items():
        cat_probs[cat] = shrink(n, cnt, n_can, global_pmf, global_can, M_CAT)

    cat_tod_probs: dict[tuple, tuple[np.ndarray, float]] = {}
    for (cat, tod, wknd), (n, cnt, n_can) in fetch_agg(["cat", "tod", "is_wknd"]).items():
        p_pmf, p_can = cat_probs[cat]
        cat_tod_probs[(cat, int(tod), int(wknd))] = shrink(n, cnt, n_can, p_pmf, p_can, M_CAT_TOD)

    cat_prog_probs: dict[tuple, tuple[np.ndarray, float]] = {}
    for (cat, tod, prog), (n, cnt, n_can) in fetch_agg(["cat", "tod", "prog"]).items():
        p_pmf, p_can = cat_probs[cat]
        cat_prog_probs[(cat, int(tod), int(prog))] = shrink(n, cnt, n_can, p_pmf, p_can, M_CAT_PROG)

    station_cat_probs: dict[tuple, tuple[np.ndarray, float]] = {}
    for (sk, cat), (n, cnt, n_can) in fetch_agg(["station_key", "cat"]).items():
        if n < 5:
            continue
        p_pmf, p_can = cat_probs[cat]
        station_cat_probs[(sk, cat)] = shrink(n, cnt, n_can, p_pmf, p_can, M_STATION_CAT)

    station_cat_tod_probs: dict[tuple, tuple[np.ndarray, float]] = {}
    for (sk, cat, tod), (n, cnt, n_can) in fetch_agg(["station_key", "cat", "tod"]).items():
        if n < 10 or (sk, cat) not in station_cat_probs:
            continue
        p_pmf, p_can = station_cat_probs[(sk, cat)]
        station_cat_tod_probs[(sk, cat, int(tod))] = shrink(n, cnt, n_can, p_pmf, p_can, M_STATION_CAT_TOD)

    line_station_probs: dict[tuple, tuple[np.ndarray, float]] = {}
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

    # Train-only delay recovery per stop (when prev_d >= 3.0 on consecutive non-canceled stops)
    print("[poc_eb_v2] Computing train-only line_avg_recovery_per_stop slopes...", flush=True)
    cat_rec_rows = con.execute(
        """
        WITH pairs AS (
            SELECT
                cat,
                seq,
                LAG(seq) OVER (PARTITION BY rid ORDER BY seq) AS prev_seq,
                LAG(delay_clipped) OVER (PARTITION BY rid ORDER BY seq) AS prev_d,
                delay_clipped AS curr_d
            FROM _eb_events
            WHERE canceled = 0 AND rid IS NOT NULL AND rid != ''
        )
        SELECT cat,
               COUNT(*) AS n_late,
               AVG(LEAST(30.0, GREATEST(-30.0, prev_d - curr_d))) AS avg_rec
        FROM pairs
        WHERE prev_d IS NOT NULL AND seq = prev_seq + 1 AND prev_d >= 3.0
        GROUP BY 1
        """
    ).fetchall()
    cat_avg_rec: dict[str, float] = {
        str(cat): round(float(avg_r), 5) for cat, _n, avg_r in cat_rec_rows if avg_r is not None
    }

    line_rec_rows = con.execute(
        """
        WITH pairs AS (
            SELECT
                cat,
                line_clean,
                seq,
                LAG(seq) OVER (PARTITION BY rid ORDER BY seq) AS prev_seq,
                LAG(delay_clipped) OVER (PARTITION BY rid ORDER BY seq) AS prev_d,
                delay_clipped AS curr_d
            FROM _eb_events
            WHERE canceled = 0 AND rid IS NOT NULL AND rid != ''
        )
        SELECT cat,
               line_clean,
               COUNT(*) AS n_late,
               AVG(LEAST(30.0, GREATEST(-30.0, prev_d - curr_d))) AS emp_rec
        FROM pairs
        WHERE prev_d IS NOT NULL AND seq = prev_seq + 1 AND prev_d >= 3.0 AND line_clean != ''
        GROUP BY 1, 2
        HAVING COUNT(*) >= 20
        """
    ).fetchall()
    line_avg_rec: dict[str, float] = {}
    for cat, line_clean, n_late, emp_rec in line_rec_rows:
        c_rec = cat_avg_rec.get(str(cat), 0.0)
        shrunk = (float(n_late) * float(emp_rec) + M_LINE_RECOVERY * c_rec) / (float(n_late) + M_LINE_RECOVERY)
        line_avg_rec[f"{cat}|{line_clean}"] = round(shrunk, 5)

    con.execute("DROP TABLE _eb_events")

    def encode(pmf: np.ndarray, p_can: float) -> dict[str, Any]:
        return {"pmf": [round(float(x), 6) for x in pmf], "p_cancel": round(float(p_can), 5)}

    payload = {
        "meta": {
            "source": "causal_2026-07-01_to_2026-11-18",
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
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    with POC_EB_V2_JSON.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
    size_mb = POC_EB_V2_JSON.stat().st_size / (1024 * 1024)
    print(
        f"[poc_eb_v2] Fitted {n_events:,} causal stops, {len(line_station_probs):,} line_station, "
        f"{len(line_avg_rec):,} line recovery slopes -> {POC_EB_V2_JSON.name} ({size_mb:.2f} MiB) in {time.time() - t0:.2f}s.",
        flush=True,
    )
    return payload


def _build_chunk_historical_prior(
    con: duckdb.DuckDBPyConnection,
    d_start: str,
) -> None:
    """Create strictly causal pre-chunk historical prior tables (ref_hist_priors, hist_cat_prior) using only dates < d_start."""
    if d_start <= "2026-07-15":
        # No data exists prior to 2026-07-01; use neutral constant priors (zero leakage)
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

    if d_start < "2026-08-01":
        prior_src = f"SELECT * FROM '{PROC_FILES[7]}' WHERE arrival_planned_time >= TIMESTAMP '2026-07-01 00:00:00' AND arrival_planned_time < TIMESTAMP '{d_start} 00:00:00'"
    elif d_start < "2026-09-01":
        prior_src = f"SELECT * FROM '{PROC_FILES[7]}' WHERE arrival_planned_time >= TIMESTAMP '2026-07-01 00:00:00' AND arrival_planned_time < TIMESTAMP '2026-08-01 00:00:00'"
    elif d_start < "2026-10-01":
        prior_src = f"SELECT * FROM '{PROC_FILES[8]}' WHERE arrival_planned_time >= TIMESTAMP '2026-08-01 00:00:00' AND arrival_planned_time < TIMESTAMP '2026-09-01 00:00:00'"
    else:
        # Oct 1 .. Nov 18 uses exact September prior (< 2026-10-01) identically to build_snapshots.py
        prior_src = f"SELECT * FROM '{PROC_FILES[9]}' WHERE arrival_planned_time >= TIMESTAMP '2026-09-01 00:00:00' AND arrival_planned_time < TIMESTAMP '2026-10-01 00:00:00'"

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE hist_cat_prior AS
        SELECT
            {map_train_cat_sql('p.train_type')} AS train_cat,
            AVG(CASE WHEN NOT p.arrival_is_canceled
                     THEN EXTRACT(EPOCH FROM (COALESCE(p.arrival_change_time, p.arrival_planned_time) - p.arrival_planned_time)) / 60.0 END) AS cat_mean_delay,
            AVG(CASE WHEN NOT p.arrival_is_canceled
                     THEN CASE WHEN EXTRACT(EPOCH FROM (COALESCE(p.arrival_change_time, p.arrival_planned_time) - p.arrival_planned_time)) / 60.0 > 6.0
                               THEN 1.0 ELSE 0.0 END END) AS cat_gt6_rate,
            AVG(CAST(p.arrival_is_canceled AS DOUBLE)) AS cat_cancel_rate
        FROM ({prior_src}) p
        WHERE p.train_type != 'Bus'
          AND NOT COALESCE(p.is_additional_stop, false)
          AND p.arrival_planned_time IS NOT NULL
        GROUP BY 1
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ref_hist_priors AS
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
            FROM ({prior_src}) p
            JOIN ref_eva e ON ltrim(p.eva, '0') = e.eva_clean
            WHERE p.train_type != 'Bus'
              AND NOT COALESCE(p.is_additional_stop, false)
              AND p.arrival_planned_time IS NOT NULL
            GROUP BY 1, 2
        )
        SELECT
            st.station_key,
            st.train_cat,
            CAST((COALESCE(st.n_noncan, 0) * COALESCE(st.emp_mean_delay, c.cat_mean_delay) + 20.0 * c.cat_mean_delay) / (COALESCE(st.n_noncan, 0) + 20.0) AS FLOAT) AS hist_sep_mean_delay,
            CAST((COALESCE(st.n_noncan, 0) * COALESCE(st.emp_gt6_rate, c.cat_gt6_rate) + 20.0 * c.cat_gt6_rate) / (COALESCE(st.n_noncan, 0) + 20.0) AS FLOAT) AS hist_sep_gt6_rate,
            CAST((st.n_tot * st.emp_cancel_rate + 20.0 * c.cat_cancel_rate) / (st.n_tot + 20.0) AS FLOAT) AS hist_sep_cancel_rate
        FROM st
        JOIN hist_cat_prior c ON st.train_cat = c.train_cat
        """
    )


def _month_sources_for_window(d_start: str, d_end: str) -> tuple[str, str]:
    """Select exact monthly _processed and _change sources overlapping [d_start - 48h, d_end + 6h] <= 2026-11-18."""
    m_start = int(d_start[5:7])
    m_end = int(d_end[5:7])
    # Include m_start - 1 when d_start is on day 01..02 so 36-48h lookback reaches end of prior month
    months = set(range(m_start, m_end + 1))
    if int(d_start[8:10]) <= 2 and m_start > 7:
        months.add(m_start - 1)
    months_sorted = sorted(months)

    proc_parts = []
    chg_parts = []
    bounds_utc = {
        7: ("TIMESTAMP '2026-06-29 00:00:00'", "TIMESTAMP '2026-08-01 00:00:00'"),
        8: ("TIMESTAMP '2026-08-01 00:00:00'", "TIMESTAMP '2026-09-01 00:00:00'"),
        9: ("TIMESTAMP '2026-09-01 00:00:00'", "TIMESTAMP '2026-10-01 00:00:00'"),
        10: ("TIMESTAMP '2026-10-01 00:00:00'", "TIMESTAMP '2026-11-01 00:00:00'"),
        11: ("TIMESTAMP '2026-11-01 00:00:00'", "TIMESTAMP '2026-11-18 22:59:59'"),
    }
    for m in months_sorted:
        proc_parts.append(f"SELECT * FROM '{PROC_FILES[m]}'")
        lo, hi = bounds_utc[m]
        incl = "<=" if m == 11 else "<"
        chg_parts.append(
            f"SELECT id, snapshot_timestamp, arrival_change_time, departure_change_time, "
            f"arrival_change_status, arrival_planned_platform, arrival_change_platform, train_owner "
            f"FROM '{CHG_FILES[m]}' WHERE snapshot_timestamp >= {lo} AND snapshot_timestamp {incl} {hi}"
        )
    return " UNION ALL ".join(proc_parts), " UNION ALL ".join(chg_parts)


def build_train_snapshots_v2(con: duckdb.DuckDBPyConnection, out_path: Path) -> dict[str, Any]:
    """Build multi-month causal train_v2 snapshots over 2026-07-01..2026-11-18."""
    t_all = time.time()
    print(f"\n[train_v2] Building multi-month causal training snapshots -> {out_path.name}...", flush=True)

    # Chunk plan:
    # - Jul-Sep (no raw IRIS <m>): 60m cutoffs, 50% ICE/IC, 5% RE, 1.2% RB/S (~3.35M rows)
    # - Oct-Nov18 (full raw IRIS <m>): 30m cutoffs, 100% ICE/IC, 12% RE, 2.5% RB/S (~7.65M rows)
    # Normalization divisor (~3.40) keeps mean(train_sample_weight) near 1.0,
    # balancing category mix within each regime to match Test (100% FV, 50% RE, 15% RB/S)
    # while weighting Oct-Nov18 (with IRIS) at 1.0x vs Jul-Sep at 0.6x per equivalent test-mix unit.
    chunk_specs = [
        # (d_start, d_end, step_min, ice_pm, re_pm, rbs_pm, w_ice, w_re, w_rbs)
        ("2026-07-01", "2026-07-15", 60, 500, 50, 12, 0.1765, 0.8824, 1.1029),
        ("2026-07-16", "2026-07-31", 60, 500, 50, 12, 0.1765, 0.8824, 1.1029),
        ("2026-08-01", "2026-08-16", 60, 500, 50, 12, 0.1765, 0.8824, 1.1029),
        ("2026-08-17", "2026-08-31", 60, 500, 50, 12, 0.1765, 0.8824, 1.1029),
        ("2026-09-01", "2026-09-15", 60, 500, 50, 12, 0.1765, 0.8824, 1.1029),
        ("2026-09-16", "2026-09-30", 60, 500, 50, 12, 0.1765, 0.8824, 1.1029),
        ("2026-10-01", "2026-10-12", 30, 1000, 120, 25, 0.2941, 1.2255, 1.7647),
        ("2026-10-13", "2026-10-24", 30, 1000, 120, 25, 0.2941, 1.2255, 1.7647),
        ("2026-10-25", "2026-11-05", 30, 1000, 120, 25, 0.2941, 1.2255, 1.7647),
        ("2026-11-06", "2026-11-18", 30, 1000, 120, 25, 0.2941, 1.2255, 1.7647),
    ]

    tmp_raw_path = out_path.with_suffix(".raw_tmp.parquet")
    if tmp_raw_path.exists():
        tmp_raw_path.unlink()

    writer: pq.ParquetWriter | None = None
    total_rows = 0
    weight_sum = 0.0
    cat_counts: dict[str, int] = {}

    for idx, (d_start, d_end, step_min, ice_pm, re_pm, rbs_pm, w_ice, w_re, w_rbs) in enumerate(chunk_specs, 1):
        tc = time.time()
        _build_chunk_historical_prior(con, d_start)
        proc_union, chg_union = _month_sources_for_window(d_start, d_end)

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

        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE chunk_cutoffs AS
            SELECT ts AS t_now_local,
                   timezone('UTC', timezone('Europe/Berlin', ts)) AS t_now_utc
            FROM unnest(generate_series(
                TIMESTAMP '{d_start} 00:00:00',
                TIMESTAMP '{d_end} 23:59:59',
                INTERVAL '{step_min} minutes'
            )) AS g(ts)
            """
        )

        sample_filter_sql = f"""
            (
                (r.train_cat IN ('ICE', 'IC') AND abs(hash(r.id || CAST(c.t_now_utc AS VARCHAR))) % 1000 < {ice_pm})
                OR (r.train_cat = 'RE' AND abs(hash(r.id || CAST(c.t_now_utc AS VARCHAR))) % 1000 < {re_pm})
                OR (r.train_cat IN ('RB', 'S') AND abs(hash(r.id || CAST(c.t_now_utc AS VARCHAR))) % 1000 < {rbs_pm})
            )
        """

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
              AND {sample_filter_sql}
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
        )
        SELECT
            r.id,
            r.rid AS ride_instance_id,
            r.service_date,
            'train_v2' AS split,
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
            CAST(CASE WHEN r.train_cat IN ('RE', 'RB', 'S') AND COALESCE(k.n_conflict_fv_late, 0) > 0 THEN 1 ELSE 0 END AS TINYINT) AS knockon_upstream_ice_late,
            CAST(COALESCE(k.n_conflict_fv_late, 0) AS SMALLINT) AS n_conflict_fv_late,
            CAST(COALESCE(k.max_conflict_fv_delay, 0.0) AS FLOAT) AS max_conflict_fv_delay,
            k.knockon_fv_obs_max_utc,
            CAST(COALESCE(hp.hub_late_rate_at_tnow, 0.0) AS FLOAT) AS hub_late_rate_at_tnow,
            CAST(COALESCE(sp.hist_sep_mean_delay, ccat.cat_mean_delay) AS DOUBLE) AS hist_sep_mean_delay,
            CAST(COALESCE(sp.hist_sep_gt6_rate, ccat.cat_gt6_rate) AS DOUBLE) AS hist_sep_gt6_rate,
            CAST(COALESCE(sp.hist_sep_cancel_rate, ccat.cat_cancel_rate) AS DOUBLE) AS hist_sep_cancel_rate,
            CAST(CASE WHEN r.train_cat IN ('ICE', 'IC') THEN {w_ice}
                      WHEN r.train_cat = 'RE' THEN {w_re}
                      ELSE {w_rbs} END AS FLOAT) AS train_sample_weight
        FROM with_ris r
        LEFT JOIN up_agg u ON r.id = u.id AND r.t_now_utc = u.t_now_utc
        LEFT JOIN ko_agg k ON r.id = k.id AND r.t_now_utc = k.t_now_utc
        LEFT JOIN hub_pulse hp ON r.t_now_utc = hp.t_now_utc AND r.station_key = hp.station_key
        LEFT JOIN ref_owner_line ol ON r.train_type = ol.train_type AND r.line_number = ol.line_clean
        LEFT JOIN ref_owner_num onum ON r.train_type = onum.train_type AND r.train_number = onum.train_number
        LEFT JOIN ref_hist_priors sp ON r.station_key = sp.station_key AND r.train_cat = sp.train_cat
        LEFT JOIN hist_cat_prior ccat ON r.train_cat = ccat.train_cat
        """

        rel = con.sql(sql)
        reader = rel.to_arrow_reader(batch_size=100_000)
        chunk_rows = 0
        for batch in reader:
            if writer is None:
                writer = pq.ParquetWriter(tmp_raw_path, batch.schema, compression="zstd", compression_level=3)
            writer.write_batch(batch)
            chunk_rows += batch.num_rows
            w_arr = batch["train_sample_weight"].to_numpy(zero_copy_only=False)
            weight_sum += float(np.sum(w_arr, dtype=np.float64))
            c_arr = batch["train_cat"].to_pylist()
            for cat in c_arr:
                cat_counts[cat] = cat_counts.get(cat, 0) + 1
        total_rows += chunk_rows

        con.execute("DROP TABLE chunk_rail")
        con.execute("DROP TABLE chunk_chg")
        con.execute("DROP TABLE chunk_cutoffs")
        print(
            f"[train_v2] Chunk {idx}/{len(chunk_specs)} ({d_start}..{d_end}, step={step_min}m): "
            f"{chunk_rows:,} rows (cum={total_rows:,}) in {time.time() - tc:.2f}s",
            flush=True,
        )

    if writer is not None:
        writer.close()

    # Exact post-normalization so mean(train_sample_weight) == 1.000000
    mean_w = weight_sum / max(1, total_rows)
    print(f"[train_v2] Normalizing train_sample_weight by mean_w={mean_w:.6f} -> {out_path.name}...", flush=True)
    norm_writer: pq.ParquetWriter | None = None
    pf = pq.ParquetFile(tmp_raw_path)
    for batch in pf.iter_batches(batch_size=250_000):
        tbl = pa.Table.from_batches([batch])
        w_col = (tbl["train_sample_weight"].to_numpy(zero_copy_only=False) / np.float32(mean_w)).astype(np.float32)
        w_idx = tbl.schema.get_field_index("train_sample_weight")
        tbl = tbl.set_column(w_idx, "train_sample_weight", pa.array(w_col, type=pa.float32()))
        if norm_writer is None:
            norm_writer = pq.ParquetWriter(out_path, tbl.schema, compression="zstd", compression_level=3)
        norm_writer.write_table(tbl)
    if norm_writer is not None:
        norm_writer.close()
    tmp_raw_path.unlink(missing_ok=True)

    fv_rows = cat_counts.get("ICE", 0) + cat_counts.get("IC", 0)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"[train_v2] Completed {total_rows:,} rows (FV ICE+IC={fv_rows:,}, {size_mb:.1f} MiB) "
        f"in {time.time() - t_all:.2f}s. Cats={cat_counts}",
        flush=True,
    )
    return {"rows": total_rows, "fv_rows": fv_rows, "cats": cat_counts, "size_mb": round(size_mb, 2)}


def ensure_frozen_eval_symlinks() -> None:
    """Create relative symlinks in snapshots_v2/ to the 5 untouched frozen eval Parquets in snapshots/."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fname in FROZEN_EVAL_NAMES:
        src = SNAP_V1_DIR / fname
        assert src.exists(), f"Missing frozen eval snapshot: {src}"
        dst = OUT_DIR / fname
        if dst.is_symlink():
            dst.unlink()
        elif dst.exists():
            raise RuntimeError(f"Refusing to overwrite non-symlink file {dst}")
        rel_target = Path("..") / "snapshots" / fname
        dst.symlink_to(rel_target)
    print(f"[symlink] Linked 5 frozen eval Parquets under {OUT_DIR} -> ../snapshots/", flush=True)


def run_verification_v2(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Verify zero temporal leakage, zero duplicates, zero test overlap, and 1:1 frozen eval alignment."""
    print("\n[verify] Running snapshots_v2 zero-leakage & eval-alignment audit...", flush=True)
    row = con.execute(
        f"""
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT (id, t_now_utc)) AS n_uniq,
            MIN(service_date) AS min_d,
            MAX(service_date) AS max_d,
            MIN(t_sched_arr_utc) AS min_arr,
            MAX(t_sched_arr_utc) AS max_arr,
            MIN(t_now_utc) AS min_tnow,
            MAX(t_now_utc) AS max_tnow,
            SUM(CASE WHEN service_date >= DATE '2026-11-19' THEN 1 ELSE 0 END) AS post_nov18_leak,
            SUM(CASE WHEN ris_snapshot_ts_utc > t_now_utc THEN 1 ELSE 0 END) AS ris_leak,
            SUM(CASE WHEN t_actual_used_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END) AS obs_leak,
            SUM(CASE WHEN knockon_fv_obs_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END) AS ko_leak,
            SUM(CASE WHEN h_arr_min < 5.0 OR h_arr_min > 210.0 THEN 1 ELSE 0 END) AS h_oob,
            SUM(CASE WHEN train_sample_weight IS NULL OR isnan(train_sample_weight) OR isinf(train_sample_weight) OR train_sample_weight <= 0 THEN 1 ELSE 0 END) AS bad_w,
            AVG(train_sample_weight) AS mean_w,
            SUM(CASE WHEN train_cat IN ('ICE', 'IC') THEN 1 ELSE 0 END) AS fv_rows
        FROM '{TRAIN_V2_PATH}'
        """
    ).fetchone()
    (
        n_rows, n_uniq, min_d, max_d, min_arr, max_arr, min_tnow, max_tnow,
        post_nov18, ris_leak, obs_leak, ko_leak, h_oob, bad_w, mean_w, fv_rows
    ) = row

    assert n_rows > 0, "snapshots_train_v2 is empty"
    assert n_rows == n_uniq, f"Duplicate (id, t_now_utc) in train_v2: {n_rows} vs {n_uniq}"
    assert str(min_d) == "2026-07-01" and str(max_d) == "2026-11-18", f"Date range error: {min_d}..{max_d}"
    assert post_nov18 == 0 and ris_leak == 0 and obs_leak == 0 and ko_leak == 0, (
        f"Temporal leakage detected: post_nov18={post_nov18}, ris={ris_leak}, obs={obs_leak}, ko={ko_leak}"
    )
    assert h_oob == 0, f"Horizon out of bounds: {h_oob}"
    assert bad_w == 0, f"Invalid train_sample_weight: {bad_w}"
    assert abs(float(mean_w) - 1.0) < 1e-3, f"Expected normalized mean weight ~1.0, got {mean_w}"

    # Check split isolation vs frozen Val & Test & zero identical test IDs
    val_bounds = con.execute(
        f"SELECT COUNT(*), MIN(t_now_utc), MIN(t_sched_arr_utc) FROM '{OUT_DIR / 'snapshots_val.parquet'}'"
    ).fetchone()
    test_bounds = con.execute(
        f"SELECT COUNT(*), MIN(t_now_utc), MIN(t_sched_arr_utc) FROM '{OUT_DIR / 'snapshots_test.parquet'}'"
    ).fetchone()
    assert val_bounds[0] == 1_446_136
    assert test_bounds[0] == 2_048_458
    assert max_tnow < val_bounds[1], f"train_v2 t_now overlaps val: {max_tnow} >= {val_bounds[1]}"
    assert max_arr < val_bounds[2], f"train_v2 arr overlaps val: {max_arr} >= {val_bounds[2]}"

    overlap_val = con.execute(
        f"""
        SELECT COUNT(*)
        FROM (SELECT DISTINCT id FROM '{TRAIN_V2_PATH}') tr
        JOIN (SELECT DISTINCT id FROM '{OUT_DIR / 'snapshots_val.parquet'}') va ON tr.id = va.id
        """
    ).fetchone()[0]
    assert overlap_val == 0, f"ID overlap between train_v2 and val: {overlap_val}"

    overlap_test = con.execute(
        f"""
        SELECT COUNT(*)
        FROM (SELECT DISTINCT id FROM '{TRAIN_V2_PATH}') tr
        JOIN (SELECT DISTINCT id FROM '{OUT_DIR / 'snapshots_test.parquet'}') te ON tr.id = te.id
        """
    ).fetchone()[0]
    assert overlap_test == 0, f"ID overlap between train_v2 and test: {overlap_test}"

    # Check all 5 frozen eval counts
    eval_counts = {
        "val": val_bounds[0],
        "test": test_bounds[0],
        "knockon_slice_test": pq.ParquetFile(OUT_DIR / "knockon_slice_test.parquet").metadata.num_rows,
        "transfers_test": pq.ParquetFile(OUT_DIR / "transfers_test.parquet").metadata.num_rows,
        "sample_routes_test": pq.ParquetFile(OUT_DIR / "sample_routes_test.parquet").metadata.num_rows,
    }
    assert eval_counts == {
        "val": 1_446_136,
        "test": 2_048_458,
        "knockon_slice_test": 1_267_903,
        "transfers_test": 305_341,
        "sample_routes_test": 600,
    }, f"Frozen eval row count mismatch: {eval_counts}"

    # Verify poc_eb_causal_v2.json
    with POC_EB_V2_JSON.open("r", encoding="utf-8") as f:
        eb = json.load(f)
    assert eb["meta"]["max_date"] <= "2026-11-18"
    assert len(eb["line_avg_recovery_per_stop"]) > 100

    summary = {
        "train_v2_rows": int(n_rows),
        "train_v2_fv_rows": int(fv_rows),
        "train_v2_min_date": str(min_d),
        "train_v2_max_date": str(max_d),
        "mean_sample_weight": round(float(mean_w), 6),
        "overlap_test_ids": int(overlap_test),
        "eval_counts": eval_counts,
        "poc_eb_v2_events": eb["meta"]["n_events"],
        "poc_eb_v2_line_recovery": eb["meta"]["n_line_recovery"],
    }
    print(f"[verify] ALL SNAPSHOTS V2 ASSERTIONS PASSED: {summary}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-limit", default="10GB", help="DuckDB memory limit (default: 10GB)")
    parser.add_argument("--threads", type=int, default=8, help="DuckDB thread count (default: 8)")
    parser.add_argument("--eb-only", action="store_true", help="Build poc_eb_causal_v2.json only")
    parser.add_argument("--skip-train", action="store_true", help="Skip snapshots_train_v2 rebuild if already present")
    parser.add_argument("--self-test", action="store_true", help="Run verification assertions on existing v2 artifacts")
    args = parser.parse_args()

    t_all = time.time()
    free_before = check_disk_budget()
    print(f"[start] Free disk: {free_before / 1024**3:.2f} GiB | threads={args.threads} | mem={args.memory_limit}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUT_DIR / ".duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute(f"PRAGMA threads={args.threads}")
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET temp_directory='{tmp_dir}'")
    con.execute("SET preserve_insertion_order=false")

    try:
        if args.self_test:
            ensure_frozen_eval_symlinks()
            run_verification_v2(con)
            return

        register_reference_tables_v2(con)
        build_causal_poc_eb_v2(con)
        if args.eb_only:
            return

        if not args.skip_train or not TRAIN_V2_PATH.exists():
            build_train_snapshots_v2(con, TRAIN_V2_PATH)
        ensure_frozen_eval_symlinks()
        run_verification_v2(con)
    finally:
        con.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    free_after = check_disk_budget()
    print(
        f"\n=== SNAPSHOTS V2 BUILD COMPLETE ({time.time() - t_all:.2f}s | {free_after / 1024**3:.2f} GiB free) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
