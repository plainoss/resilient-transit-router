"""Phase 2 Leakage-Free Evaluation & External Benchmark Harness.

Provides strictly causal dataset assertions, standardized probabilistic &
point-forecast metrics, and apples-to-apples baseline benchmarking on
``data/processed/snapshots/``:
  1. Deterministic Timetable (d = 0, p_cancel = 0)
  2. DB RIS Live Point Forecast (d = d_ris, p_cancel = is_canceled_ris)
  3. Causal POC Hierarchical Empirical Bayes Static Prior (fit <= 2026-11-18)
  4. Causal POC Hierarchical Empirical Bayes Live (exact engine/realtime.rs logic)
  5. Faithful Bahn-Vorhersage Baseline (XGBClassifier 34-class residual [-3..+30],
     17 causal single-stop features, inverse category sampling weights, Val early stopping)

Also exposes modular predictor / evaluation APIs (``evaluate_predictions``,
``evaluate_model``, ``load_eval_datasets``) so Phase 3 iterations plug directly
into the identical metric & leaderboard schema.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
try:
    import xgboost as xgb
except ImportError:
    xgb = None  # type: ignore[assignment]
from scipy.special import ndtr, ndtri

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
HF_DIR = RAW_DIR / "hf"
PROC_DIR = ROOT / "data" / "processed"
SNAP_DIR = PROC_DIR / "snapshots"
BENCH_DIR = PROC_DIR / "benchmarks"

PROC_09 = HF_DIR / "monthly_processed_data" / "data-2026-09.parquet"
PROC_10 = HF_DIR / "monthly_processed_data" / "data-2026-10.parquet"
PROC_11 = RAW_DIR / "data-2026-11.parquet"
CHG_10 = HF_DIR / "monthly_processed_data_change" / "data-2026-10.parquet"
CHG_11 = HF_DIR / "monthly_processed_data_change" / "data-2026-11.parquet"
PLAN_10 = HF_DIR / "monthly_processed_data_plan" / "data-2026-10.parquet"
PLAN_11 = HF_DIR / "monthly_processed_data_plan" / "data-2026-11.parquet"
MOBILITHEK_STATIONS = RAW_DIR / "mobilithek" / "stations.parquet"
DB_STATIONS_2026_11 = PROC_DIR / "db_stations_2026_11.parquet"
STATIONS_CSV = RAW_DIR / "stations.csv"
DISK_DELAY_MODEL_JSON = PROC_DIR / "delay_model.json"

SNAPSHOTS_TRAIN = SNAP_DIR / "snapshots_train.parquet"
SNAPSHOTS_VAL = SNAP_DIR / "snapshots_val.parquet"
SNAPSHOTS_TEST = SNAP_DIR / "snapshots_test.parquet"
KNOCKON_TEST = SNAP_DIR / "knockon_slice_test.parquet"
TRANSFERS_TEST = SNAP_DIR / "transfers_test.parquet"
SAMPLE_ROUTES_TEST = SNAP_DIR / "sample_routes_test.parquet"

CACHE_POC_EB = BENCH_DIR / "poc_eb_causal.json"
CACHE_BV_MODEL = BENCH_DIR / "bv_xgb_34class.ubj"
CACHE_BV_META = BENCH_DIR / "bv_xgb_34class_meta.json"
CACHE_RIDE_GEOM = BENCH_DIR / "causal_ride_geom.parquet"
CACHE_OWNER_LINE = BENCH_DIR / "causal_owner_line.parquet"
CACHE_OWNER_NUM = BENCH_DIR / "causal_owner_num.parquet"
DEFAULT_OUTPUT_JSON = BENCH_DIR / "phase2_baselines.json"

# Inverse category sampling weights: train (ICE/IC 100%, RE 15%, RB/S 4%) -> test/val (100%, 50%, 15%)
CAT_SAMPLE_WEIGHTS: dict[str, float] = {
    "ICE": 1.0,
    "IC": 1.0,
    "RE": 50.0 / 15.0,
    "RB": 15.0 / 4.0,
    "S": 15.0 / 4.0,
}

# POC Empirical Bayes constants (matching pipeline/train_delay_model.py & engine/src/delay_model.rs)
BIN_UPPER = [0, 1, 2, 4, 6, 9, 13, 18, 25, 35, 50, 70, 95, 130, 10000]
BIN_DEFAULT_CENTERS = [0.0, 1.0, 2.0, 3.5, 5.5, 8.0, 11.5, 16.0, 22.0, 30.0, 42.0, 60.0, 82.0, 110.0, 155.0]
M_CAT = 25.0
M_CAT_TOD = 25.0
M_CAT_PROG = 25.0
M_STATION_CAT = 20.0
M_STATION_CAT_TOD = 18.0
M_LINE_STATION = 20.0

# Bahn-Vorhersage 34-class residual offsets [-3 .. +30]
BV_RESIDUAL_MIN = -3
BV_RESIDUAL_MAX = 30
BV_NUM_CLASSES = 34
BV_OFFSETS = np.arange(BV_RESIDUAL_MIN, BV_RESIDUAL_MAX + 1, dtype=np.float64)
BV_DIFF_MAT = np.abs(BV_OFFSETS[:, None] - BV_OFFSETS[None, :])

BV_FEATURE_COLS = [
    "number",
    "lat",
    "lon",
    "stop_sequence",
    "distance_traveled",
    "dwell_time_schedule",
    "dwell_time_prognosed",
    "bearing",
    "delay_prognosed",
    "minute_of_day",
    "minutes_to_prognosed_time",
    "weekday",
    "is_regional",
    "is_arrival",
    "operator",
    "category",
    "line",
]
BV_CAT_COLS = ["operator", "category", "line"]

HORIZON_BUCKETS = ["15m", "45m", "90m", "180m"]
GLITCH_CLIP_MIN = -15.0
GLITCH_CLIP_MAX = 240.0


@dataclass
class PredictionBundle:
    """Standardized distributional or point-forecast output for evaluation.

    Supports four forecast representations:
    - Point forecasts: set ``point_delay`` (shape ``(N,)``) and ``p_cancel`` (shape ``(N,)``).
    - Discrete PMF forecasts with fixed bin centers: set ``pmf`` (shape ``(N, K)``),
      ``centers`` (shape ``(K,)``), and ``p_cancel`` (shape ``(N,)``).
    - Discrete PMF forecasts with shifted per-row bin centers (e.g. Bahn-Vorhersage
      ``d_ris + [-3..+30]``): set ``pmf`` (shape ``(N, K)``), ``offsets`` (shape ``(K,)``),
      ``center_shift`` (shape ``(N,)``), and ``p_cancel`` (shape ``(N,)``).
    - Continuous Gaussian forecasts: set ``gaussian_mu`` (shape ``(N,)``),
      ``gaussian_sigma`` (shape ``(N,)``), and ``p_cancel`` (shape ``(N,)``).
    - Empirical EDF / sample forecasts: set ``samples`` (shape ``(N, M)``) and
      ``p_cancel`` (shape ``(N,)``).
    """

    p_cancel: np.ndarray
    pmf: np.ndarray | None = None
    centers: np.ndarray | None = None
    offsets: np.ndarray | None = None
    center_shift: np.ndarray | None = None
    point_delay: np.ndarray | None = None
    gaussian_mu: np.ndarray | None = None
    gaussian_sigma: np.ndarray | None = None
    samples: np.ndarray | None = None
    gt_bin_cutoff_6: int | None = None
    gt_bin_cutoff_15: int | None = None


class SnapshotPredictor(Protocol):
    """Protocol for Phase 2 baselines and Phase 3 model iterations."""

    name: str

    def predict_single_leg(self, df: pd.DataFrame, is_arrival: bool = True) -> PredictionBundle: ...

    def predict_transfers(
        self, df: pd.DataFrame
    ) -> tuple[PredictionBundle, PredictionBundle]: ...

    def predict_sample_routes(
        self, df: pd.DataFrame
    ) -> tuple[PredictionBundle, PredictionBundle | None]: ...


# ---------------------------------------------------------------------------
# Station Normalization & SQL Helpers
# ---------------------------------------------------------------------------


def norm_station(name: str | None) -> str:
    """Normalize German station names identically to train_delay_model.py & engine/delay_model.rs."""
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


def tod_sql(col: str = "arrival_planned_time") -> str:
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


# ---------------------------------------------------------------------------
# 1. Strict Causal & Split-Isolation Verification
# ---------------------------------------------------------------------------


def assert_causal_integrity(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Verify chronological split isolation and zero temporal leakage on all 6 snapshot Parquets."""
    t0 = time.time()
    summary: dict[str, Any] = {}
    split_bounds: dict[str, tuple[Any, Any]] = {}

    for name, path, exp_min, exp_max in [
        ("train", SNAPSHOTS_TRAIN, "2026-10-01", "2026-11-18"),
        ("val", SNAPSHOTS_VAL, "2026-11-19", "2026-11-23"),
        ("test", SNAPSHOTS_TEST, "2026-11-24", "2026-11-30"),
    ]:
        row = con.execute(
            f"""
            SELECT
                COUNT(*) AS n_rows,
                MIN(service_date) AS min_d,
                MAX(service_date) AS max_d,
                MIN(t_now_utc) AS min_tnow,
                MAX(t_now_utc) AS max_tnow,
                MIN(t_sched_arr_utc) AS min_arr,
                MAX(t_sched_arr_utc) AS max_arr,
                SUM(CASE WHEN ris_snapshot_ts_utc > t_now_utc THEN 1 ELSE 0 END) AS ris_leak,
                SUM(CASE WHEN t_actual_used_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END) AS obs_leak,
                SUM(CASE WHEN knockon_fv_obs_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END) AS ko_leak,
                SUM(CASE WHEN h_arr_min < 5.0 OR h_arr_min > 210.0 THEN 1 ELSE 0 END) AS h_oob
            FROM '{path}'
            """
        ).fetchone()
        n_rows, min_d, max_d, min_tnow, max_tnow, min_arr, max_arr, ris_leak, obs_leak, ko_leak, h_oob = row
        assert n_rows > 0, f"{name} is empty"
        assert str(min_d) == exp_min and str(max_d) == exp_max, f"{name} date range mismatch: {min_d}..{max_d}"
        assert ris_leak == 0, f"{name} RIS leakage detected: {ris_leak}"
        assert obs_leak == 0, f"{name} upstream obs leakage detected: {obs_leak}"
        assert ko_leak == 0, f"{name} knock-on FV leakage detected: {ko_leak}"
        assert h_oob == 0, f"{name} horizon out of bounds: {h_oob}"
        split_bounds[name] = (min_tnow, max_tnow, min_arr, max_arr)
        summary[name] = {"n_rows": int(n_rows), "min_date": str(min_d), "max_date": str(max_d)}

    assert split_bounds["train"][1] < split_bounds["val"][0], "Train t_now overlaps Val"
    assert split_bounds["val"][1] < split_bounds["test"][0], "Val t_now overlaps Test"
    assert split_bounds["train"][3] < split_bounds["val"][2], "Train sched_arr overlaps Val"
    assert split_bounds["val"][3] < split_bounds["test"][2], "Val sched_arr overlaps Test"

    ko_row = con.execute(
        f"""
        SELECT COUNT(*), MIN(service_date), MAX(service_date),
               SUM(CASE WHEN ris_snapshot_ts_utc > t_now_utc THEN 1 ELSE 0 END),
               SUM(CASE WHEN t_actual_used_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END),
               SUM(CASE WHEN knockon_fv_obs_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END)
        FROM '{KNOCKON_TEST}'
        """
    ).fetchone()
    assert ko_row[0] > 0 and ko_row[3] == 0 and ko_row[4] == 0 and ko_row[5] == 0, f"knockon_slice_test leak: {ko_row}"
    summary["knockon_slice_test"] = {"n_rows": int(ko_row[0]), "min_date": str(ko_row[1]), "max_date": str(ko_row[2])}

    tr_row = con.execute(
        f"""
        SELECT COUNT(*), MIN(service_date), MAX(service_date),
               SUM(CASE WHEN ris_snapshot_ts_A_utc > t_now_utc OR ris_snapshot_ts_B_utc > t_now_utc THEN 1 ELSE 0 END),
               SUM(CASE WHEN t_obs_max_A_utc > t_now_utc - INTERVAL '90 seconds' OR t_obs_max_B_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END)
        FROM '{TRANSFERS_TEST}'
        """
    ).fetchone()
    assert tr_row[0] > 0 and tr_row[3] == 0 and tr_row[4] == 0, f"transfers_test leak: {tr_row}"
    summary["transfers_test"] = {"n_rows": int(tr_row[0]), "min_date": str(tr_row[1]), "max_date": str(tr_row[2])}

    sr_row = con.execute(
        f"""
        SELECT COUNT(*), COUNT(DISTINCT itinerary_id),
               SUM(CASE WHEN ris_snapshot_ts_utc > query_t_now_utc OR dep_ris_ts_utc > query_t_now_utc OR arr_ris_ts_utc > query_t_now_utc THEN 1 ELSE 0 END),
               SUM(CASE WHEN t_actual_used_max_utc > query_t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END)
        FROM '{SAMPLE_ROUTES_TEST}'
        """
    ).fetchone()
    assert sr_row[0] > 0 and sr_row[2] == 0 and sr_row[3] == 0, f"sample_routes_test leak: {sr_row}"
    summary["sample_routes_test"] = {"n_leg_rows": int(sr_row[0]), "n_itineraries": int(sr_row[1])}
    summary["elapsed_s"] = round(time.time() - t0, 2)
    return summary


# ---------------------------------------------------------------------------
# 2. Causal Context Builder (Planned Geometry + Train Owners <= Nov 18)
# ---------------------------------------------------------------------------


def build_or_load_causal_context(con: duckdb.DuckDBPyConnection, force_rebuild: bool = False) -> None:
    """Build or load cached static planned ride geometry and <= Nov 18 owner fallbacks."""
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    if (
        not force_rebuild
        and CACHE_RIDE_GEOM.exists()
        and CACHE_OWNER_LINE.exists()
        and CACHE_OWNER_NUM.exists()
    ):
        return

    t0 = time.time()
    print("[context] Building causal planned ride geometry & <= Nov 18 owner lookup tables...", flush=True)

    eva_coords: dict[str, tuple[float, float]] = {}
    if MOBILITHEK_STATIONS.exists():
        for eva_clean, lat, lon in con.execute(
            f"""
            SELECT ltrim(CAST(eva AS VARCHAR), '0') AS eva_clean, FIRST(lat), FIRST(lon)
            FROM '{MOBILITHEK_STATIONS}'
            WHERE eva IS NOT NULL AND lat IS NOT NULL AND lon IS NOT NULL
            GROUP BY 1
            """
        ).fetchall():
            eva_coords[eva_clean] = (float(lat), float(lon))

    if DB_STATIONS_2026_11.exists():
        for eva_clean, lat, lon in con.execute(
            f"""
            SELECT ltrim(CAST(eva AS VARCHAR), '0') AS eva_clean, FIRST(lat), FIRST(lon)
            FROM '{DB_STATIONS_2026_11}'
            WHERE eva IS NOT NULL AND lat IS NOT NULL AND lon IS NOT NULL
            GROUP BY 1
            """
        ).fetchall():
            eva_coords.setdefault(eva_clean, (float(lat), float(lon)))

    if STATIONS_CSV.exists():
        # Note: in trainline-eu stations.csv, `db_id` and `uic` are distinct (DB API / EVA lookups
        # must use `db_id`, not `uic`). Prefer `db_id` first here as coordinate fallback only.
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

    con.execute("CREATE OR REPLACE TEMP TABLE _eva_ll (eva_clean VARCHAR, lat DOUBLE, lon DOUBLE)")
    con.executemany("INSERT INTO _eva_ll VALUES (?, ?, ?)", [(k, v[0], v[1]) for k, v in eva_coords.items()])

    geom_rel = con.sql(
        f"""
        WITH stops AS (
            SELECT
                regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
                CAST(p.train_line_station_num AS INTEGER) AS seq,
                ANY_VALUE(e.lat) AS lat,
                ANY_VALUE(e.lon) AS lon,
                ANY_VALUE(EXTRACT(EPOCH FROM (p.departure_planned_time - p.arrival_planned_time)) / 60.0) AS dwell_sched_min
            FROM (
                SELECT id, eva, train_line_station_num, arrival_planned_time, departure_planned_time
                FROM '{PROC_09}'
                WHERE train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
                  AND COALESCE(arrival_planned_time, departure_planned_time) >= TIMESTAMP '2026-09-29 00:00:00'
                UNION ALL
                SELECT id, eva, train_line_station_num, arrival_planned_time, departure_planned_time
                FROM '{PROC_10}'
                WHERE train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
                UNION ALL
                SELECT id, eva, train_line_station_num, arrival_planned_time, departure_planned_time
                FROM '{PROC_11}'
                WHERE train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
            ) p
            LEFT JOIN _eva_ll e ON ltrim(p.eva, '0') = e.eva_clean
            WHERE p.id IS NOT NULL AND p.train_line_station_num IS NOT NULL
            GROUP BY 1, 2
        ),
        with_prev AS (
            SELECT
                rid, seq, lat, lon, dwell_sched_min,
                LAG(lat) OVER (PARTITION BY rid ORDER BY seq) AS prev_lat,
                LAG(lon) OVER (PARTITION BY rid ORDER BY seq) AS prev_lon,
                LEAD(lat) OVER (PARTITION BY rid ORDER BY seq) AS next_lat,
                LEAD(lon) OVER (PARTITION BY rid ORDER BY seq) AS next_lon
            FROM stops
        ),
        step_dist AS (
            SELECT
                rid, seq,
                CAST(lat AS DOUBLE) AS lat,
                CAST(lon AS DOUBLE) AS lon,
                CAST(COALESCE(dwell_sched_min, 0.0) AS FLOAT) AS dwell_sched_min,
                CASE WHEN prev_lat IS NOT NULL AND lat IS NOT NULL THEN
                    2.0 * 6371.0 * ASIN(SQRT(LEAST(1.0,
                        POWER(SIN(RADIANS(lat - prev_lat) / 2.0), 2)
                        + COS(RADIANS(prev_lat)) * COS(RADIANS(lat)) * POWER(SIN(RADIANS(lon - prev_lon) / 2.0), 2)
                    )))
                ELSE 0.0 END AS step_km,
                CASE
                    WHEN prev_lat IS NOT NULL AND lat IS NOT NULL AND (lat != prev_lat OR lon != prev_lon) THEN
                        (DEGREES(ATAN2(
                            SIN(RADIANS(lon - prev_lon)) * COS(RADIANS(lat)),
                            COS(RADIANS(prev_lat)) * SIN(RADIANS(lat)) - SIN(RADIANS(prev_lat)) * COS(RADIANS(lat)) * COS(RADIANS(lon - prev_lon))
                        )) + 360.0) % 360.0
                    WHEN next_lat IS NOT NULL AND lat IS NOT NULL AND (next_lat != lat OR next_lon != lon) THEN
                        (DEGREES(ATAN2(
                            SIN(RADIANS(next_lon - lon)) * COS(RADIANS(next_lat)),
                            COS(RADIANS(lat)) * SIN(RADIANS(next_lat)) - SIN(RADIANS(lat)) * COS(RADIANS(next_lat)) * COS(RADIANS(next_lon - lon))
                        )) + 360.0) % 360.0
                    ELSE 0.0
                END AS bearing_deg
            FROM with_prev
        )
        SELECT
            rid,
            seq,
            lat,
            lon,
            CAST(SUM(step_km) OVER (PARTITION BY rid ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS FLOAT) AS distance_traveled_km,
            CAST(bearing_deg AS FLOAT) AS bearing_deg,
            dwell_sched_min
        FROM step_dist
        """
    )
    pq.write_table(geom_rel.to_arrow_table(), CACHE_RIDE_GEOM, compression="zstd", compression_level=3)

    owner_line_rel = con.sql(
        f"""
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
    pq.write_table(owner_line_rel.to_arrow_table(), CACHE_OWNER_LINE, compression="zstd", compression_level=3)

    owner_num_rel = con.sql(
        f"""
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
    pq.write_table(owner_num_rel.to_arrow_table(), CACHE_OWNER_NUM, compression="zstd", compression_level=3)
    print(f"[context] Built causal context tables in {time.time() - t0:.2f}s.", flush=True)


# ---------------------------------------------------------------------------
# 3. Causal POC Hierarchical Empirical Bayes Model (<= 2026-11-18)
# ---------------------------------------------------------------------------


def build_causal_poc_eb(con: duckdb.DuckDBPyConnection, force_retrain: bool = False) -> dict[str, Any]:
    """Fit exact Hierarchical Empirical Bayes PMF model from train_delay_model.py strictly on <= 2026-11-18."""
    if not force_retrain and CACHE_POC_EB.exists():
        with CACHE_POC_EB.open("r", encoding="utf-8") as f:
            return json.load(f)

    t0 = time.time()
    print("[poc_eb] Fitting causal POC Hierarchical EB model on 2026-10-01 .. 2026-11-18...", flush=True)

    eva_to_key: dict[str, str] = {}
    for eva_clean, sname in con.execute(
        f"""
        SELECT ltrim(eva, '0') AS eva_clean, ANY_VALUE(COALESCE(station_name, xml_station_name)) AS sname
        FROM (
            SELECT eva, station_name, xml_station_name FROM '{PROC_10}' WHERE eva IS NOT NULL
            UNION ALL
            SELECT eva, station_name, xml_station_name FROM '{PROC_11}'
            WHERE eva IS NOT NULL AND arrival_planned_time < TIMESTAMP '2026-11-19 00:00:00'
        )
        GROUP BY 1
        """
    ).fetchall():
        sk = norm_station(sname)
        if sk:
            eva_to_key[eva_clean] = sk

    con.execute("CREATE OR REPLACE TEMP TABLE _poc_eva_map (eva_clean VARCHAR, station_key VARCHAR)")
    con.executemany("INSERT INTO _poc_eva_map VALUES (?, ?)", list(eva_to_key.items()))

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _poc_events AS
        WITH raw_u AS (
            SELECT
                p.eva, p.train_type, p.line_number, p.arrival_planned_time,
                p.arrival_change_time, p.arrival_is_canceled, p.train_line_station_num
            FROM '{PROC_10}' p
            WHERE p.arrival_planned_time IS NOT NULL
              AND p.arrival_planned_time >= TIMESTAMP '2026-10-01 00:00:00'
              AND p.arrival_planned_time < TIMESTAMP '2026-11-01 00:00:00'
              AND p.train_type != 'Bus'
              AND NOT COALESCE(p.is_additional_stop, false)
            UNION ALL
            SELECT
                p.eva, p.train_type, p.line_number, p.arrival_planned_time,
                p.arrival_change_time, p.arrival_is_canceled, p.train_line_station_num
            FROM '{PROC_11}' p
            WHERE p.arrival_planned_time IS NOT NULL
              AND p.arrival_planned_time >= TIMESTAMP '2026-11-01 00:00:00'
              AND p.arrival_planned_time < TIMESTAMP '2026-11-19 00:00:00'
              AND p.train_type != 'Bus'
              AND NOT COALESCE(p.is_additional_stop, false)
        ),
        delays AS (
            SELECT
                m.station_key,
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
            JOIN _poc_eva_map m ON ltrim(r.eva, '0') = m.eva_clean
        )
        SELECT
            station_key, cat, line_clean, tod, is_wknd, prog, canceled,
            {delay_bin_sql('delay_in_min')} AS bin,
            GREATEST(0.0, LEAST(180.0, delay_in_min)) AS delay_clamped
        FROM delays
        """
    )

    n_events = int(con.execute("SELECT COUNT(*) FROM _poc_events").fetchone()[0])

    def fetch_agg(group_cols: list[str]) -> dict[tuple, tuple[float, np.ndarray, float]]:
        cols_sel = ", ".join(group_cols)
        grp = ", ".join(str(i + 1) for i in range(len(group_cols)))
        bin_cols = ", ".join(f"SUM(CASE WHEN canceled = 0 AND bin = {b} THEN 1 ELSE 0 END)" for b in range(15))
        sql = f"""
            SELECT {cols_sel + ',' if cols_sel else ''}
                   COUNT(*) AS n_tot,
                   SUM(canceled) AS n_can,
                   {bin_cols}
            FROM _poc_events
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
        "SELECT bin, AVG(delay_clamped) FROM _poc_events WHERE canceled = 0 GROUP BY 1 ORDER BY 1"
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

    def encode(pmf: np.ndarray, p_can: float) -> dict[str, Any]:
        return {"pmf": [round(float(x), 6) for x in pmf], "p_cancel": round(float(p_can), 5)}

    payload = {
        "meta": {
            "source": "causal_2026-10-01_to_2026-11-18",
            "n_events": n_events,
            "bin_upper": BIN_UPPER,
            "bin_centers": bin_centers,
        },
        "global": encode(global_pmf, global_can),
        "cat": {k: encode(*v) for k, v in cat_probs.items()},
        "cat_tod": {f"{k[0]}|{k[1]}|{k[2]}": encode(*v) for k, v in cat_tod_probs.items()},
        "cat_prog": {f"{k[0]}|{k[1]}|{k[2]}": encode(*v) for k, v in cat_prog_probs.items()},
        "station_cat": {f"{k[0]}|{k[1]}": encode(*v) for k, v in station_cat_probs.items()},
        "station_cat_tod": {f"{k[0]}|{k[1]}|{k[2]}": encode(*v) for k, v in station_cat_tod_probs.items()},
        "line_station": {f"{k[0]}|{k[1]}|{k[2]}": encode(*v) for k, v in line_station_probs.items()},
        "prog_mult": prog_mult,
    }
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    with CACHE_POC_EB.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
    print(f"[poc_eb] Fitted {n_events:,} causal stops -> {CACHE_POC_EB.name} in {time.time() - t0:.2f}s.", flush=True)
    return payload


def _shift_pmf_scale(pmf: np.ndarray, mult: float) -> np.ndarray:
    """Identical to engine/src/delay_model.rs::shift_pmf_scale."""
    if mult <= 1.0:
        alpha = max(0.65, mult)
        out = pmf * alpha
        out[0] += max(0.0, 1.0 - float(out.sum()))
        return out
    shift = min(0.35, (mult - 1.0) * 0.5)
    out = pmf * (1.0 - shift)
    out[1:] += pmf[:-1] * shift
    out[-1] += pmf[-1] * shift
    s = float(out.sum())
    return out / s if s > 0 else out


def _poc_predict_static_batch(
    model: dict[str, Any],
    station_keys: np.ndarray,
    cats: np.ndarray,
    tods: np.ndarray,
    wknds: np.ndarray,
    seqs: np.ndarray,
    lines: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast memoized batch lookup matching engine/src/delay_model.rs::DelayModel::predict."""
    line_station = model["line_station"]
    station_cat_tod = model["station_cat_tod"]
    station_cat = model["station_cat"]
    cat_prog = model["cat_prog"]
    cat_tod = model["cat_tod"]
    cat_tbl = model["cat"]
    glob = model["global"]
    prog_mult = model["prog_mult"]

    g_pmf = np.asarray(glob["pmf"], dtype=np.float64)
    g_can = float(glob["p_cancel"])

    def lookup(sk: str, cat: str, tod: int, wknd: int, prog: int, line_clean: str) -> tuple[np.ndarray, float]:
        use_mult = True
        entry = None
        if sk:
            if line_clean:
                entry = line_station.get(f"{sk}|{cat}|{line_clean}")
            if entry is None:
                entry = station_cat_tod.get(f"{sk}|{cat}|{tod}")
            if entry is None:
                entry = station_cat.get(f"{sk}|{cat}")
        if entry is None:
            entry = cat_prog.get(f"{cat}|{tod}|{prog}")
            if entry is not None:
                use_mult = False
        if entry is None:
            entry = cat_tod.get(f"{cat}|{tod}|{wknd}")
        if entry is None:
            entry = cat_tbl.get(cat)
        if entry is None:
            pmf, p_can = g_pmf, g_can
        else:
            pmf = np.asarray(entry["pmf"], dtype=np.float64)
            p_can = float(entry["p_cancel"])

        if use_mult:
            mult = float(prog_mult.get(f"{cat}|{prog}", 1.0))
            if wknd == 1:
                mult *= 0.90
            if abs(mult - 1.0) > 0.05:
                pmf = _shift_pmf_scale(pmf, mult)
        pmf = pmf / pmf.sum()
        return pmf, p_can

    n = len(station_keys)
    pmfs = np.empty((n, 15), dtype=np.float64)
    pcans = np.empty(n, dtype=np.float64)
    cache: dict[tuple, tuple[np.ndarray, float]] = {}

    for i in range(n):
        sq = int(seqs[i]) if seqs[i] is not None else 0
        prog = 0 if sq <= 2 else (1 if sq <= 8 else (2 if sq <= 15 else 3))
        sk = str(station_keys[i]) if station_keys[i] is not None else ""
        cat = str(cats[i])
        tod = int(tods[i])
        wknd = int(wknds[i])
        ln = str(lines[i]) if lines[i] is not None else ""
        key = (sk, cat, tod, wknd, prog, ln)
        res = cache.get(key)
        if res is None:
            res = lookup(sk, cat, tod, wknd, prog, ln)
            cache[key] = res
        pmfs[i] = res[0]
        pcans[i] = res[1]
    return pmfs, pcans


def _discretize_gaussian_cdf_batch(mus: np.ndarray, sigmas: np.ndarray, bin_upper: list[int]) -> np.ndarray:
    """Exact vectorized equivalent of engine/src/delay_model.rs::discretize_gaussian_cdf."""
    sig = np.maximum(sigmas, 1.0)[:, None]
    mu = mus[:, None]
    edges = np.array([u + 0.5 for u in bin_upper[:-1]], dtype=np.float64)[None, :]  # (1, 14)
    cdfs = ndtr((edges - mu) / sig)
    n = len(mus)
    pmf = np.empty((n, 15), dtype=np.float64)
    pmf[:, 0] = np.maximum(cdfs[:, 0], 0.0)
    pmf[:, 1:14] = np.maximum(cdfs[:, 1:14] - cdfs[:, 0:13], 0.0)
    pmf[:, 14] = np.maximum(1.0 - cdfs[:, 13], 0.0)
    totals = pmf.sum(axis=1, keepdims=True)
    bad = (totals[:, 0] <= 0.0)
    pmf[~bad] /= totals[~bad]
    if np.any(bad):
        pmf[bad] = 0.0
        pmf[bad, 0] = 1.0
    return pmf


def _apply_poc_live_conditioning(
    base_pmfs: np.ndarray,
    base_pcans: np.ndarray,
    bin_upper: list[int],
    horizon_min: np.ndarray,
    has_ris: np.ndarray,
    d_ris: np.ndarray,
    is_canceled_ris: np.ndarray,
    has_obs_up: np.ndarray,
    d_obs_up: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized equivalent of engine/src/realtime.rs::effective_dist."""
    pmfs = base_pmfs.copy()
    pcans = base_pcans.copy()

    # Canceled in RIS -> p_cancel = 1.0
    can_mask = is_canceled_ris == 1
    pcans[can_mask] = 1.0

    active = ~can_mask
    # Stop-specific RIS if has_ris == 1 and d_ris != 0, else fallback to upstream obs, else explicit RIS 0
    stop_spec_nz = active & (has_ris == 1) & (d_ris != 0.0)
    up_only = active & (~stop_spec_nz) & (has_obs_up == 1) & np.isfinite(d_obs_up)
    stop_spec_z = active & (~stop_spec_nz) & (~up_only) & (has_ris == 1)

    has_live = stop_spec_nz | up_only | stop_spec_z
    is_stop_spec = stop_spec_nz | stop_spec_z

    raw_obs = np.zeros(len(pmfs), dtype=np.float64)
    raw_obs[stop_spec_nz] = d_ris[stop_spec_nz]
    raw_obs[up_only] = d_obs_up[up_only]
    obs_delay = np.maximum(0.0, np.rint(raw_obs))

    h = np.clip(horizon_min.astype(np.float64), 0.0, 240.0)

    # Case A: obs_delay == 0 and h < 90 -> blend on-time Gaussian around 0 with base prior
    ot_mask = has_live & (obs_delay == 0.0) & (h < 90.0)
    if np.any(ot_mask):
        base_sig = np.where(is_stop_spec[ot_mask], 1.4, 2.2)
        sig_ot = np.clip(base_sig + 0.45 * np.sqrt(h[ot_mask]), 1.4, 8.0)
        ot_pmfs = _discretize_gaussian_cdf_batch(np.zeros(ot_mask.sum()), sig_ot, bin_upper)
        max_w = np.where(is_stop_spec[ot_mask], 0.90, 0.65)
        w_live = np.clip((1.0 - h[ot_mask] / 90.0) * max_w, 0.0, max_w)[:, None]
        blended = w_live * ot_pmfs + (1.0 - w_live) * base_pmfs[ot_mask]
        blended /= blended.sum(axis=1, keepdims=True)
        pmfs[ot_mask] = blended

    # Case B: obs_delay > 0 -> Gaussian centered at obs_delay with horizon-aware sigma
    pos_mask = has_live & (obs_delay > 0.0)
    if np.any(pos_mask):
        obs_pos = np.minimum(obs_delay[pos_mask], 180.0)
        base_sig = np.where(is_stop_spec[pos_mask], 1.5, 2.5)
        sig_pos = np.clip(base_sig + 0.50 * np.sqrt(h[pos_mask]) + 0.06 * np.minimum(obs_pos, 60.0), 1.5, 14.0)
        pmfs[pos_mask] = _discretize_gaussian_cdf_batch(obs_pos, sig_pos, bin_upper)
        pcans[pos_mask] = np.maximum(base_pcans[pos_mask], 0.01)

    return pmfs, pcans


# ---------------------------------------------------------------------------
# 4. Bahn-Vorhersage 17-Feature Extraction & XGBClassifier(34-class)
# ---------------------------------------------------------------------------


def _build_bv_df_from_sql(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
) -> pd.DataFrame:
    """Execute feature query and format the exact 17 Bahn-Vorhersage columns."""
    df = con.execute(query_sql).df()
    # Numeric train number (-1 if non-numeric)
    num_s = pd.to_numeric(df["train_number"], errors="coerce").fillna(-1.0)
    df["number"] = num_s.astype(np.float32)
    for col in [
        "lat",
        "lon",
        "stop_sequence",
        "distance_traveled",
        "dwell_time_schedule",
        "dwell_time_prognosed",
        "bearing",
        "delay_prognosed",
        "minute_of_day",
        "minutes_to_prognosed_time",
        "weekday",
        "is_regional",
        "is_arrival",
    ]:
        df[col] = df[col].astype(np.float32)
    df["operator"] = df["operator"].fillna("").astype(str)
    df["category"] = df["category"].fillna("").astype(str)
    df["line"] = df["line"].fillna("").astype(str)
    return df


def load_snapshot_split_df(
    con: duckdb.DuckDBPyConnection,
    parquet_path: Path,
    chg_paths: list[Path],
) -> pd.DataFrame:
    """Load a snapshot split with all evaluation metadata + 17 causal Bahn-Vorhersage features."""
    chg_parts = []
    for p in chg_paths:
        if not p.exists():
            continue
        if p == CHG_10:
            where_ts = "WHERE snapshot_timestamp < TIMESTAMP '2026-11-01 00:00:00'"
        elif p == CHG_11:
            where_ts = "WHERE snapshot_timestamp >= TIMESTAMP '2026-11-01 00:00:00'"
        else:
            where_ts = ""
        chg_parts.append(
            f"""
            SELECT id, snapshot_timestamp AS ris_ts_utc,
                   timezone('UTC', timezone('Europe/Berlin', arrival_change_time)) AS ris_arr_chg_utc,
                   timezone('UTC', timezone('Europe/Berlin', departure_change_time)) AS ris_dep_chg_utc
            FROM '{p}'
            {where_ts}
            """
        )
    if chg_parts:
        chg_union = " UNION ALL ".join(chg_parts)
    else:
        chg_union = (
            "SELECT CAST(NULL AS VARCHAR) AS id, CAST(NULL AS TIMESTAMP) AS ris_ts_utc, "
            "CAST(NULL AS TIMESTAMP) AS ris_arr_chg_utc, CAST(NULL AS TIMESTAMP) AS ris_dep_chg_utc WHERE FALSE"
        )
    ride_geom_src = (
        f"'{CACHE_RIDE_GEOM}'"
        if CACHE_RIDE_GEOM.exists()
        else "(SELECT CAST(NULL AS VARCHAR) AS rid, CAST(NULL AS INTEGER) AS seq, CAST(NULL AS DOUBLE) AS lat, "
        "CAST(NULL AS DOUBLE) AS lon, CAST(NULL AS FLOAT) AS distance_traveled_km, "
        "CAST(NULL AS FLOAT) AS bearing_deg, CAST(NULL AS FLOAT) AS dwell_sched_min WHERE FALSE)"
    )
    sql = f"""
    WITH base AS (
        SELECT
            s.*,
            COALESCE(s.lat, g.lat) AS lat_f,
            COALESCE(s.lon, g.lon) AS lon_f,
            COALESCE(g.distance_traveled_km, 0.0) AS distance_traveled,
            COALESCE(g.bearing_deg, 0.0) AS bearing,
            COALESCE(
                CAST(EXTRACT(EPOCH FROM (s.t_sched_dep_utc - s.t_sched_arr_utc)) / 60.0 AS FLOAT),
                g.dwell_sched_min,
                0.0
            ) AS dwell_time_schedule
        FROM '{parquet_path}' s
        LEFT JOIN {ride_geom_src} g
          ON s.ride_instance_id = g.rid AND s.stop_seq = g.seq
    ),
    ris_ids AS (
        SELECT DISTINCT id, t_now_utc, t_sched_arr_utc, t_sched_dep_utc, dwell_time_schedule
        FROM base
        WHERE has_ris_snapshot = 1
    ),
    chg_src AS ({chg_union}),
    ris_dwell AS (
        SELECT
            r.id, r.t_now_utc,
            CAST(
                CASE
                    WHEN c.ris_arr_chg_utc IS NOT NULL AND c.ris_dep_chg_utc IS NOT NULL
                        THEN EXTRACT(EPOCH FROM (c.ris_dep_chg_utc - c.ris_arr_chg_utc)) / 60.0
                    WHEN c.ris_dep_chg_utc IS NOT NULL AND r.t_sched_arr_utc IS NOT NULL
                        THEN EXTRACT(EPOCH FROM (c.ris_dep_chg_utc - r.t_sched_arr_utc)) / 60.0
                    WHEN c.ris_arr_chg_utc IS NOT NULL AND r.t_sched_dep_utc IS NOT NULL
                        THEN EXTRACT(EPOCH FROM (r.t_sched_dep_utc - c.ris_arr_chg_utc)) / 60.0
                    ELSE r.dwell_time_schedule
                END AS FLOAT
            ) AS dwell_time_prognosed
        FROM ris_ids r
        ASOF LEFT JOIN chg_src c
          ON r.id = c.id AND r.t_now_utc >= c.ris_ts_utc
    )
    SELECT
        b.id,
        b.ride_instance_id,
        b.service_date,
        b.horizon_bucket,
        b.h_arr_min,
        b.y_delay_min,
        b.y_canceled,
        b.y_ris_residual,
        b.station_key,
        b.train_cat,
        b.line_number,
        b.train_number,
        b.train_owner,
        b.stop_seq,
        b.tod_bucket,
        b.is_weekend,
        b.has_ris_snapshot,
        b.d_ris,
        b.is_canceled_ris,
        b.has_obs_upstream,
        b.d_obs_upstream,
        b.n_conflict_fv_late,
        b.max_conflict_fv_delay,
        -- 17 BV features
        b.lat_f AS lat,
        b.lon_f AS lon,
        b.stop_seq AS stop_sequence,
        b.distance_traveled,
        b.dwell_time_schedule,
        COALESCE(rd.dwell_time_prognosed, b.dwell_time_schedule) AS dwell_time_prognosed,
        b.bearing,
        b.d_ris AS delay_prognosed,
        CAST(EXTRACT(HOUR FROM b.t_sched_arr_local) * 60 + EXTRACT(MINUTE FROM b.t_sched_arr_local) AS FLOAT) AS minute_of_day,
        CAST(b.h_arr_min + b.d_ris AS FLOAT) AS minutes_to_prognosed_time,
        CAST(EXTRACT(ISODOW FROM b.t_sched_arr_local) - 1 AS FLOAT) AS weekday,
        CAST(CASE WHEN b.train_cat IN ('RE', 'RB', 'S') THEN 1.0 ELSE 0.0 END AS FLOAT) AS is_regional,
        CAST(1.0 AS FLOAT) AS is_arrival,
        b.train_owner AS operator,
        b.train_cat AS category,
        b.line_number AS line
    FROM base b
    LEFT JOIN ris_dwell rd ON b.id = rd.id AND b.t_now_utc = rd.t_now_utc
    """
    return _build_bv_df_from_sql(con, sql)


def load_transfers_df(
    con: duckdb.DuckDBPyConnection,
    parquet_path: Path = TRANSFERS_TEST,
) -> pd.DataFrame:
    """Load transfers_test with causal Leg A (arrival) and Leg B (departure) metadata + 17 BV features."""
    chg_src = (
        f"""
        SELECT id, snapshot_timestamp AS ris_ts_utc,
               timezone('UTC', timezone('Europe/Berlin', arrival_change_time)) AS ris_arr_chg_utc,
               timezone('UTC', timezone('Europe/Berlin', departure_change_time)) AS ris_dep_chg_utc,
               train_owner AS ris_train_owner
        FROM '{CHG_11}'
        WHERE snapshot_timestamp >= TIMESTAMP '2026-11-23 00:00:00'
        """
        if CHG_11.exists()
        else "SELECT CAST(NULL AS VARCHAR) AS id, CAST(NULL AS TIMESTAMP) AS ris_ts_utc, "
        "CAST(NULL AS TIMESTAMP) AS ris_arr_chg_utc, CAST(NULL AS TIMESTAMP) AS ris_dep_chg_utc, "
        "CAST(NULL AS VARCHAR) AS ris_train_owner WHERE FALSE"
    )
    proc_src = (
        f"""
        SELECT id,
               timezone('UTC', timezone('Europe/Berlin', arrival_planned_time)) AS arr_plan_utc,
               timezone('UTC', timezone('Europe/Berlin', departure_planned_time)) AS dep_plan_utc
        FROM '{PROC_11}'
        WHERE arrival_planned_time >= TIMESTAMP '2026-11-23 12:00:00'
           OR departure_planned_time >= TIMESTAMP '2026-11-23 12:00:00'
        """
        if PROC_11.exists()
        else "SELECT CAST(NULL AS VARCHAR) AS id, CAST(NULL AS TIMESTAMP) AS arr_plan_utc, "
        "CAST(NULL AS TIMESTAMP) AS dep_plan_utc WHERE FALSE"
    )
    ride_geom_src = (
        f"'{CACHE_RIDE_GEOM}'"
        if CACHE_RIDE_GEOM.exists()
        else "(SELECT CAST(NULL AS VARCHAR) AS rid, CAST(NULL AS INTEGER) AS seq, CAST(NULL AS DOUBLE) AS lat, "
        "CAST(NULL AS DOUBLE) AS lon, CAST(NULL AS FLOAT) AS distance_traveled_km, "
        "CAST(NULL AS FLOAT) AS bearing_deg, CAST(NULL AS FLOAT) AS dwell_sched_min WHERE FALSE)"
    )
    owner_line_src = (
        f"'{CACHE_OWNER_LINE}'"
        if CACHE_OWNER_LINE.exists()
        else "(SELECT CAST(NULL AS VARCHAR) AS train_type, CAST(NULL AS VARCHAR) AS line_clean, "
        "CAST(NULL AS VARCHAR) AS train_owner WHERE FALSE)"
    )
    owner_num_src = (
        f"'{CACHE_OWNER_NUM}'"
        if CACHE_OWNER_NUM.exists()
        else "(SELECT CAST(NULL AS VARCHAR) AS train_type, CAST(NULL AS VARCHAR) AS train_number, "
        "CAST(NULL AS VARCHAR) AS train_owner WHERE FALSE)"
    )
    sql = f"""
    WITH tr AS (
        SELECT
            t.*,
            timezone('Europe/Berlin', t.t_sched_arr_A_utc) AS t_sched_arr_A_local,
            timezone('Europe/Berlin', t.t_sched_dep_B_utc) AS t_sched_dep_B_local,
            CAST(EXTRACT(EPOCH FROM (t.t_sched_dep_B_utc - t.t_now_utc)) / 60.0 AS FLOAT) AS h_dep_B_min
        FROM '{parquet_path}' t
    ),
    uniq_legs AS (
        SELECT DISTINCT id_A AS id, ride_instance_id_A AS rid, seq_A AS seq, train_type_A AS train_type,
               line_A AS line_number, train_number_A AS train_number, t_now_utc,
               t_sched_arr_A_utc AS sched_utc, true AS is_arr
        FROM tr
        UNION
        SELECT DISTINCT id_B AS id, ride_instance_id_B AS rid, seq_B AS seq, train_type_B AS train_type,
               line_B AS line_number, train_number_B AS train_number, t_now_utc,
               t_sched_dep_B_utc AS sched_utc, false AS is_arr
        FROM tr
    ),
    chg_nov AS (
        {chg_src}
    ),
    leg_sched AS (
        {proc_src}
    ),
    leg_enriched AS (
        SELECT
            u.id, u.t_now_utc, u.is_arr,
            COALESCE(ch.ris_train_owner, ol.train_owner, onum.train_owner, '') AS train_owner,
            g.lat, g.lon,
            COALESCE(g.distance_traveled_km, 0.0) AS distance_traveled,
            COALESCE(g.bearing_deg, 0.0) AS bearing,
            COALESCE(
                CAST(EXTRACT(EPOCH FROM (ls.dep_plan_utc - ls.arr_plan_utc)) / 60.0 AS FLOAT),
                g.dwell_sched_min,
                0.0
            ) AS dwell_time_schedule,
            CAST(
                CASE
                    WHEN ch.ris_arr_chg_utc IS NOT NULL AND ch.ris_dep_chg_utc IS NOT NULL
                        THEN EXTRACT(EPOCH FROM (ch.ris_dep_chg_utc - ch.ris_arr_chg_utc)) / 60.0
                    WHEN ch.ris_dep_chg_utc IS NOT NULL AND ls.arr_plan_utc IS NOT NULL
                        THEN EXTRACT(EPOCH FROM (ch.ris_dep_chg_utc - ls.arr_plan_utc)) / 60.0
                    WHEN ch.ris_arr_chg_utc IS NOT NULL AND ls.dep_plan_utc IS NOT NULL
                        THEN EXTRACT(EPOCH FROM (ls.dep_plan_utc - ch.ris_arr_chg_utc)) / 60.0
                    ELSE COALESCE(
                        CAST(EXTRACT(EPOCH FROM (ls.dep_plan_utc - ls.arr_plan_utc)) / 60.0 AS FLOAT),
                        g.dwell_sched_min,
                        0.0
                    )
                END AS FLOAT
            ) AS dwell_time_prognosed
        FROM uniq_legs u
        ASOF LEFT JOIN chg_nov ch ON u.id = ch.id AND u.t_now_utc >= ch.ris_ts_utc
        LEFT JOIN {ride_geom_src} g ON u.rid = g.rid AND u.seq = g.seq
        LEFT JOIN leg_sched ls ON u.id = ls.id
        LEFT JOIN {owner_line_src} ol ON u.train_type = ol.train_type AND u.line_number = ol.line_clean
        LEFT JOIN {owner_num_src} onum ON u.train_type = onum.train_type AND u.train_number = onum.train_number
    )
    SELECT
        t.*,
        CAST({tod_sql('t.t_sched_dep_B_local')} AS TINYINT) AS tod_bucket_B,
        CAST(CASE WHEN EXTRACT(ISODOW FROM t.t_sched_dep_B_local) >= 6 THEN 1 ELSE 0 END AS TINYINT) AS is_weekend_B,
        -- Leg A BV features
        COALESCE(la.lat, t.hub_lat) AS A_lat,
        COALESCE(la.lon, t.hub_lon) AS A_lon,
        la.distance_traveled AS A_distance_traveled,
        la.dwell_time_schedule AS A_dwell_time_schedule,
        la.dwell_time_prognosed AS A_dwell_time_prognosed,
        la.bearing AS A_bearing,
        CAST(EXTRACT(HOUR FROM t.t_sched_arr_A_local) * 60 + EXTRACT(MINUTE FROM t.t_sched_arr_A_local) AS FLOAT) AS A_minute_of_day,
        CAST(t.horizon_min + t.d_ris_A AS FLOAT) AS A_minutes_to_prognosed_time,
        CAST(EXTRACT(ISODOW FROM t.t_sched_arr_A_local) - 1 AS FLOAT) AS A_weekday,
        la.train_owner AS A_operator,
        -- Leg B BV features
        COALESCE(lb.lat, t.hub_lat) AS B_lat,
        COALESCE(lb.lon, t.hub_lon) AS B_lon,
        lb.distance_traveled AS B_distance_traveled,
        lb.dwell_time_schedule AS B_dwell_time_schedule,
        lb.dwell_time_prognosed AS B_dwell_time_prognosed,
        lb.bearing AS B_bearing,
        CAST(EXTRACT(HOUR FROM t.t_sched_dep_B_local) * 60 + EXTRACT(MINUTE FROM t.t_sched_dep_B_local) AS FLOAT) AS B_minute_of_day,
        CAST(t.h_dep_B_min + t.d_ris_B AS FLOAT) AS B_minutes_to_prognosed_time,
        CAST(EXTRACT(ISODOW FROM t.t_sched_dep_B_local) - 1 AS FLOAT) AS B_weekday,
        lb.train_owner AS B_operator
    FROM tr t
    JOIN leg_enriched la ON t.id_A = la.id AND t.t_now_utc = la.t_now_utc AND la.is_arr = true
    JOIN leg_enriched lb ON t.id_B = lb.id AND t.t_now_utc = lb.t_now_utc AND lb.is_arr = false
    """
    return con.execute(sql).df()


def extract_transfers_leg_bv_df(tr_df: pd.DataFrame, side: str) -> pd.DataFrame:
    """Slice 17 Bahn-Vorhersage feature DataFrame from ``load_transfers_df`` for side 'A' or 'B'."""
    is_a = side == "A"
    df = pd.DataFrame(
        {
            "number": pd.to_numeric(tr_df[f"train_number_{side}"], errors="coerce").fillna(-1.0).astype(np.float32),
            "lat": tr_df[f"{side}_lat"].astype(np.float32),
            "lon": tr_df[f"{side}_lon"].astype(np.float32),
            "stop_sequence": tr_df[f"seq_{side}"].astype(np.float32),
            "distance_traveled": tr_df[f"{side}_distance_traveled"].astype(np.float32),
            "dwell_time_schedule": tr_df[f"{side}_dwell_time_schedule"].astype(np.float32),
            "dwell_time_prognosed": tr_df[f"{side}_dwell_time_prognosed"].astype(np.float32),
            "bearing": tr_df[f"{side}_bearing"].astype(np.float32),
            "delay_prognosed": tr_df[f"d_ris_{side}"].astype(np.float32),
            "minute_of_day": tr_df[f"{side}_minute_of_day"].astype(np.float32),
            "minutes_to_prognosed_time": tr_df[f"{side}_minutes_to_prognosed_time"].astype(np.float32),
            "weekday": tr_df[f"{side}_weekday"].astype(np.float32),
            "is_regional": tr_df[f"train_cat_{side}"].isin(["RE", "RB", "S"]).astype(np.float32),
            "is_arrival": np.full(len(tr_df), 1.0 if is_a else 0.0, dtype=np.float32),
            "operator": tr_df[f"{side}_operator"].fillna("").astype(str),
            "category": tr_df[f"train_cat_{side}"].fillna("").astype(str),
            "line": tr_df[f"line_{side}"].fillna("").astype(str),
        }
    )
    return df


def load_sample_routes_df(
    con: duckdb.DuckDBPyConnection,
    parquet_path: Path = SAMPLE_ROUTES_TEST,
) -> pd.DataFrame:
    """Load sample_routes_test with causal arrival & departure features for all legs."""
    chg_src = (
        f"""
        SELECT id, snapshot_timestamp AS ris_ts_utc,
               timezone('UTC', timezone('Europe/Berlin', arrival_change_time)) AS ris_arr_chg_utc,
               timezone('UTC', timezone('Europe/Berlin', departure_change_time)) AS ris_dep_chg_utc,
               train_owner AS ris_train_owner
        FROM '{CHG_11}'
        WHERE snapshot_timestamp >= TIMESTAMP '2026-11-23 00:00:00'
        """
        if CHG_11.exists()
        else "SELECT CAST(NULL AS VARCHAR) AS id, CAST(NULL AS TIMESTAMP) AS ris_ts_utc, "
        "CAST(NULL AS TIMESTAMP) AS ris_arr_chg_utc, CAST(NULL AS TIMESTAMP) AS ris_dep_chg_utc, "
        "CAST(NULL AS VARCHAR) AS ris_train_owner WHERE FALSE"
    )
    proc_src = (
        f"""
        SELECT
            id,
            regexp_extract(id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
            CAST(train_line_station_num AS INTEGER) AS seq,
            timezone('UTC', timezone('Europe/Berlin', arrival_planned_time)) AS arr_plan_utc,
            timezone('UTC', timezone('Europe/Berlin', COALESCE(arrival_change_time, arrival_planned_time))) AS arr_act_utc,
            timezone('UTC', timezone('Europe/Berlin', departure_planned_time)) AS dep_plan_utc,
            timezone('UTC', timezone('Europe/Berlin', COALESCE(departure_change_time, departure_planned_time))) AS dep_act_utc,
            COALESCE(arrival_is_canceled, false) AS arr_canceled,
            COALESCE(departure_is_canceled, false) AS dep_canceled
        FROM '{PROC_11}'
        WHERE train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
          AND (arrival_planned_time >= TIMESTAMP '2026-11-23 12:00:00' OR departure_planned_time >= TIMESTAMP '2026-11-23 12:00:00')
        """
        if PROC_11.exists()
        else "SELECT CAST(NULL AS VARCHAR) AS id, CAST(NULL AS VARCHAR) AS rid, CAST(NULL AS INTEGER) AS seq, "
        "CAST(NULL AS TIMESTAMP) AS arr_plan_utc, CAST(NULL AS TIMESTAMP) AS arr_act_utc, "
        "CAST(NULL AS TIMESTAMP) AS dep_plan_utc, CAST(NULL AS TIMESTAMP) AS dep_act_utc, "
        "CAST(FALSE AS BOOLEAN) AS arr_canceled, CAST(FALSE AS BOOLEAN) AS dep_canceled WHERE FALSE"
    )
    ride_geom_src = (
        f"'{CACHE_RIDE_GEOM}'"
        if CACHE_RIDE_GEOM.exists()
        else "(SELECT CAST(NULL AS VARCHAR) AS rid, CAST(NULL AS INTEGER) AS seq, CAST(NULL AS DOUBLE) AS lat, "
        "CAST(NULL AS DOUBLE) AS lon, CAST(NULL AS FLOAT) AS distance_traveled_km, "
        "CAST(NULL AS FLOAT) AS bearing_deg, CAST(NULL AS FLOAT) AS dwell_sched_min WHERE FALSE)"
    )
    owner_line_src = (
        f"'{CACHE_OWNER_LINE}'"
        if CACHE_OWNER_LINE.exists()
        else "(SELECT CAST(NULL AS VARCHAR) AS train_type, CAST(NULL AS VARCHAR) AS line_clean, "
        "CAST(NULL AS VARCHAR) AS train_owner WHERE FALSE)"
    )
    owner_num_src = (
        f"'{CACHE_OWNER_NUM}'"
        if CACHE_OWNER_NUM.exists()
        else "(SELECT CAST(NULL AS VARCHAR) AS train_type, CAST(NULL AS VARCHAR) AS train_number, "
        "CAST(NULL AS VARCHAR) AS train_owner WHERE FALSE)"
    )
    sql = f"""
    WITH sr AS (
        SELECT
            s.*,
            timezone('Europe/Berlin', s.t_sched_arr_utc) AS t_sched_arr_local,
            timezone('Europe/Berlin', s.t_sched_dep_utc) AS t_sched_dep_local,
            CAST(EXTRACT(EPOCH FROM (s.t_sched_arr_utc - s.query_t_now_utc)) / 60.0 AS FLOAT) AS h_arr_min,
            CAST(EXTRACT(EPOCH FROM (s.t_sched_dep_utc - s.query_t_now_utc)) / 60.0 AS FLOAT) AS h_dep_min
        FROM '{parquet_path}' s
    ),
    chg_nov AS (
        {chg_src}
    ),
    rail_nov AS (
        {proc_src}
    ),
    -- Strictly causal upstream obs for departure of each leg (seq < dep_seq, actual <= query_t_now - 90s)
    dep_up_raw AS (
        SELECT
            l.itinerary_id, l.leg_idx, r.seq AS u_seq,
            CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= l.query_t_now_utc - INTERVAL '90 seconds'
                      THEN r.dep_act_utc
                 WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= l.query_t_now_utc - INTERVAL '90 seconds'
                      THEN r.arr_act_utc END AS obs_ts,
            CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= l.query_t_now_utc - INTERVAL '90 seconds'
                      THEN EXTRACT(EPOCH FROM (r.dep_act_utc - r.dep_plan_utc)) / 60.0
                 WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= l.query_t_now_utc - INTERVAL '90 seconds'
                      THEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 END AS obs_d
        FROM sr l
        JOIN rail_nov r
          ON l.ride_instance_id = r.rid AND r.seq < l.dep_seq
         AND LEAST(COALESCE(r.arr_act_utc, r.dep_act_utc), COALESCE(r.dep_act_utc, r.arr_act_utc)) <= l.query_t_now_utc - INTERVAL '90 seconds'
    ),
    dep_up AS (
        SELECT itinerary_id, leg_idx,
               CAST(ARG_MAX(obs_d, {{'ts': obs_ts, 'seq': u_seq}}) AS FLOAT) AS d_obs_upstream_dep
        FROM dep_up_raw
        WHERE obs_ts IS NOT NULL
        GROUP BY 1, 2
    ),
    arr_ris AS (
        SELECT l.itinerary_id, l.leg_idx,
               ch.ris_train_owner,
               CASE WHEN ch.ris_arr_chg_utc IS NOT NULL AND ch.ris_dep_chg_utc IS NOT NULL
                        THEN EXTRACT(EPOCH FROM (ch.ris_dep_chg_utc - ch.ris_arr_chg_utc)) / 60.0
                    WHEN ch.ris_dep_chg_utc IS NOT NULL AND ls.arr_plan_utc IS NOT NULL
                        THEN EXTRACT(EPOCH FROM (ch.ris_dep_chg_utc - ls.arr_plan_utc)) / 60.0
                    WHEN ch.ris_arr_chg_utc IS NOT NULL AND ls.dep_plan_utc IS NOT NULL
                        THEN EXTRACT(EPOCH FROM (ls.dep_plan_utc - ch.ris_arr_chg_utc)) / 60.0
                    ELSE NULL END AS arr_dwell_prog,
               CAST(EXTRACT(EPOCH FROM (ls.dep_plan_utc - ls.arr_plan_utc)) / 60.0 AS FLOAT) AS arr_dwell_sched_raw
        FROM sr l
        ASOF LEFT JOIN chg_nov ch ON l.arr_id = ch.id AND l.query_t_now_utc >= ch.ris_ts_utc
        LEFT JOIN rail_nov ls ON l.arr_id = ls.id
    ),
    dep_ris AS (
        SELECT l.itinerary_id, l.leg_idx,
               ch.ris_train_owner,
               CASE WHEN ch.ris_arr_chg_utc IS NOT NULL AND ch.ris_dep_chg_utc IS NOT NULL
                        THEN EXTRACT(EPOCH FROM (ch.ris_dep_chg_utc - ch.ris_arr_chg_utc)) / 60.0
                    WHEN ch.ris_dep_chg_utc IS NOT NULL AND ls.arr_plan_utc IS NOT NULL
                        THEN EXTRACT(EPOCH FROM (ch.ris_dep_chg_utc - ls.arr_plan_utc)) / 60.0
                    WHEN ch.ris_arr_chg_utc IS NOT NULL AND ls.dep_plan_utc IS NOT NULL
                        THEN EXTRACT(EPOCH FROM (ls.dep_plan_utc - ch.ris_arr_chg_utc)) / 60.0
                    ELSE NULL END AS dep_dwell_prog,
               CAST(EXTRACT(EPOCH FROM (ls.dep_plan_utc - ls.arr_plan_utc)) / 60.0 AS FLOAT) AS dep_dwell_sched_raw
        FROM sr l
        ASOF LEFT JOIN chg_nov ch ON l.dep_id = ch.id AND l.query_t_now_utc >= ch.ris_ts_utc
        LEFT JOIN rail_nov ls ON l.dep_id = ls.id
    )
    SELECT
        s.*,
        CAST({tod_sql('s.t_sched_arr_local')} AS TINYINT) AS tod_bucket_arr,
        CAST(CASE WHEN EXTRACT(ISODOW FROM s.t_sched_arr_local) >= 6 THEN 1 ELSE 0 END AS TINYINT) AS is_weekend_arr,
        CAST({tod_sql('s.t_sched_dep_local')} AS TINYINT) AS tod_bucket_dep,
        CAST(CASE WHEN EXTRACT(ISODOW FROM s.t_sched_dep_local) >= 6 THEN 1 ELSE 0 END AS TINYINT) AS is_weekend_dep,
        CAST(CASE WHEN s.arr_ris_ts_utc IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_ris_arr,
        CAST(CASE WHEN s.dep_ris_ts_utc IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_ris_dep,
        CAST(CASE WHEN s.d_obs_upstream IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_obs_upstream_arr,
        CAST(CASE WHEN du.d_obs_upstream_dep IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_obs_upstream_dep,
        du.d_obs_upstream_dep,
        COALESCE(ar.ris_train_owner, dr.ris_train_owner, ol.train_owner, onum.train_owner, '') AS train_owner,
        ga.lat AS arr_lat, ga.lon AS arr_lon,
        COALESCE(ga.distance_traveled_km, 0.0) AS arr_distance_traveled,
        COALESCE(ga.bearing_deg, 0.0) AS arr_bearing,
        COALESCE(ar.arr_dwell_sched_raw, ga.dwell_sched_min, 0.0) AS arr_dwell_sched,
        CAST(COALESCE(ar.arr_dwell_prog, ar.arr_dwell_sched_raw, ga.dwell_sched_min, 0.0) AS FLOAT) AS arr_dwell_prog,
        CAST(EXTRACT(HOUR FROM s.t_sched_arr_local) * 60 + EXTRACT(MINUTE FROM s.t_sched_arr_local) AS FLOAT) AS arr_minute_of_day,
        CAST(s.h_arr_min + s.d_ris_arr AS FLOAT) AS arr_minutes_to_prognosed_time,
        CAST(EXTRACT(ISODOW FROM s.t_sched_arr_local) - 1 AS FLOAT) AS arr_weekday,
        gd.lat AS dep_lat, gd.lon AS dep_lon,
        COALESCE(gd.distance_traveled_km, 0.0) AS dep_distance_traveled,
        COALESCE(gd.bearing_deg, 0.0) AS dep_bearing,
        COALESCE(dr.dep_dwell_sched_raw, gd.dwell_sched_min, 0.0) AS dep_dwell_sched,
        CAST(COALESCE(dr.dep_dwell_prog, dr.dep_dwell_sched_raw, gd.dwell_sched_min, 0.0) AS FLOAT) AS dep_dwell_prog,
        CAST(EXTRACT(HOUR FROM s.t_sched_dep_local) * 60 + EXTRACT(MINUTE FROM s.t_sched_dep_local) AS FLOAT) AS dep_minute_of_day,
        CAST(s.h_dep_min + s.d_ris_dep AS FLOAT) AS dep_minutes_to_prognosed_time,
        CAST(EXTRACT(ISODOW FROM s.t_sched_dep_local) - 1 AS FLOAT) AS dep_weekday
    FROM sr s
    LEFT JOIN dep_up du ON s.itinerary_id = du.itinerary_id AND s.leg_idx = du.leg_idx
    LEFT JOIN arr_ris ar ON s.itinerary_id = ar.itinerary_id AND s.leg_idx = ar.leg_idx
    LEFT JOIN dep_ris dr ON s.itinerary_id = dr.itinerary_id AND s.leg_idx = dr.leg_idx
    LEFT JOIN {ride_geom_src} ga ON s.ride_instance_id = ga.rid AND s.arr_seq = ga.seq
    LEFT JOIN {ride_geom_src} gd ON s.ride_instance_id = gd.rid AND s.dep_seq = gd.seq
    LEFT JOIN {owner_line_src} ol ON s.train_type = ol.train_type AND s.line_number = ol.line_clean
    LEFT JOIN {owner_num_src} onum ON s.train_type = onum.train_type AND s.train_number = onum.train_number
    ORDER BY s.itinerary_id, s.leg_idx
    """
    return con.execute(sql).df()


def extract_sample_routes_bv_df(sr_df: pd.DataFrame, is_arrival: bool) -> pd.DataFrame:
    """Slice 17 Bahn-Vorhersage feature DataFrame from ``load_sample_routes_df``."""
    prefix = "arr" if is_arrival else "dep"
    seq_col = "arr_seq" if is_arrival else "dep_seq"
    ris_col = "d_ris_arr" if is_arrival else "d_ris_dep"
    return pd.DataFrame(
        {
            "number": pd.to_numeric(sr_df["train_number"], errors="coerce").fillna(-1.0).astype(np.float32),
            "lat": sr_df[f"{prefix}_lat"].astype(np.float32),
            "lon": sr_df[f"{prefix}_lon"].astype(np.float32),
            "stop_sequence": sr_df[seq_col].astype(np.float32),
            "distance_traveled": sr_df[f"{prefix}_distance_traveled"].astype(np.float32),
            "dwell_time_schedule": sr_df[f"{prefix}_dwell_sched"].astype(np.float32),
            "dwell_time_prognosed": sr_df[f"{prefix}_dwell_prog"].astype(np.float32),
            "bearing": sr_df[f"{prefix}_bearing"].astype(np.float32),
            "delay_prognosed": sr_df[ris_col].astype(np.float32),
            "minute_of_day": sr_df[f"{prefix}_minute_of_day"].astype(np.float32),
            "minutes_to_prognosed_time": sr_df[f"{prefix}_minutes_to_prognosed_time"].astype(np.float32),
            "weekday": sr_df[f"{prefix}_weekday"].astype(np.float32),
            "is_regional": sr_df["train_cat"].isin(["RE", "RB", "S"]).astype(np.float32),
            "is_arrival": np.full(len(sr_df), 1.0 if is_arrival else 0.0, dtype=np.float32),
            "operator": sr_df["train_owner"].fillna("").astype(str),
            "category": sr_df["train_cat"].fillna("").astype(str),
            "line": sr_df["line_number"].fillna("").astype(str),
        }
    )


def _encode_bv_categoricals(
    df: pd.DataFrame, cat_vocabs: dict[str, list[str]]
) -> pd.DataFrame:
    """Apply Train-fitted category vocabularies (unseen values become NaN)."""
    out = df[BV_FEATURE_COLS].copy()
    for col in BV_CAT_COLS:
        vocab_set = set(cat_vocabs[col])
        vals = out[col].where(out[col].isin(vocab_set), other=np.nan)
        out[col] = pd.Categorical(vals, categories=cat_vocabs[col])
    return out


def train_or_load_bv_xgb(
    con: duckdb.DuckDBPyConnection,
    force_retrain: bool = False,
) -> tuple[xgb.XGBClassifier, dict[str, list[str]], dict[str, Any]]:
    """Train or load faithful Bahn-Vorhersage 34-class XGBClassifier on snapshots_train + snapshots_val."""
    if xgb is None:
        raise ImportError("xgboost is required for train_or_load_bv_xgb")
    if not force_retrain and CACHE_BV_MODEL.exists() and CACHE_BV_META.exists():
        clf = xgb.XGBClassifier()
        clf.load_model(str(CACHE_BV_MODEL))
        with CACHE_BV_META.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        print(
            f"[bv_xgb34] Loaded cached model ({CACHE_BV_MODEL.name}, best_iteration={meta.get('best_iteration')})",
            flush=True,
        )
        return clf, meta["cat_vocabs"], meta

    t0 = time.time()
    print("[bv_xgb34] Loading snapshots_train & snapshots_val for Bahn-Vorhersage 34-class training...", flush=True)
    df_tr = load_snapshot_split_df(con, SNAPSHOTS_TRAIN, [CHG_10, CHG_11])
    df_tr = df_tr[df_tr["y_canceled"] == 0].reset_index(drop=True)

    df_va = load_snapshot_split_df(con, SNAPSHOTS_VAL, [CHG_11])
    df_va = df_va[df_va["y_canceled"] == 0].reset_index(drop=True)

    # Fit categorical vocabularies strictly on snapshots_train
    cat_vocabs = {col: sorted(df_tr[col].unique().tolist()) for col in BV_CAT_COLS}
    X_tr = _encode_bv_categoricals(df_tr, cat_vocabs)
    X_va = _encode_bv_categoricals(df_va, cat_vocabs)

    y_tr_res = df_tr["y_delay_min"].to_numpy(dtype=np.float64) - df_tr["d_ris"].to_numpy(dtype=np.float64)
    y_tr = np.clip(np.rint(y_tr_res), BV_RESIDUAL_MIN, BV_RESIDUAL_MAX).astype(np.int32) - BV_RESIDUAL_MIN
    w_tr = df_tr["train_cat"].map(CAT_SAMPLE_WEIGHTS).fillna(1.0).to_numpy(dtype=np.float32)

    y_va_res = df_va["y_delay_min"].to_numpy(dtype=np.float64) - df_va["d_ris"].to_numpy(dtype=np.float64)
    y_va = np.clip(np.rint(y_va_res), BV_RESIDUAL_MIN, BV_RESIDUAL_MAX).astype(np.int32) - BV_RESIDUAL_MIN

    print(
        f"[bv_xgb34] Training XGBClassifier(multi:softprob, num_class=34) on {len(X_tr):,} train rows, "
        f"{len(X_va):,} val rows (inverse category reweighting)...",
        flush=True,
    )
    clf = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=BV_NUM_CLASSES,
        tree_method="hist",
        enable_categorical=True,
        eval_metric="mlogloss",
        n_estimators=150,
        max_depth=6,
        learning_rate=0.12,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        early_stopping_rounds=15,
        n_jobs=10,
        random_state=42,
    )
    clf.fit(
        X_tr,
        y_tr,
        sample_weight=w_tr,
        eval_set=[(X_va, y_va)],
        verbose=10,
    )
    train_s = round(time.time() - t0, 2)
    meta = {
        "n_train_noncanceled": int(len(X_tr)),
        "n_val_noncanceled": int(len(X_va)),
        "best_iteration": int(clf.best_iteration),
        "best_score": float(clf.best_score),
        "train_seconds": train_s,
        "features": BV_FEATURE_COLS,
        "sample_weights": CAT_SAMPLE_WEIGHTS,
        "cat_vocabs": cat_vocabs,
    }
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    clf.save_model(str(CACHE_BV_MODEL))
    with CACHE_BV_META.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(
        f"[bv_xgb34] Trained in {train_s}s (best_iteration={meta['best_iteration']}, "
        f"val_mlogloss={meta['best_score']:.4f}).",
        flush=True,
    )
    return clf, cat_vocabs, meta


# ---------------------------------------------------------------------------
# 5. Standardized Metric Computation & Prediction Evaluators
# ---------------------------------------------------------------------------


def roc_auc_score_fast(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Fast exact tie-averaged ROC-AUC in pure NumPy."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = float(y_true.sum())
    n_neg = float(len(y_true) - n_pos)
    if n_pos <= 0.0 or n_neg <= 0.0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    _, inv, counts = np.unique(s_sorted, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        sum_ranks = np.bincount(inv, weights=ranks)
        ranks = (sum_ranks / counts)[inv]
    pos_rank_sum = float(ranks[y_sorted == 1.0].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def ece_10bin(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """10-bin Expected Calibration Error on [0, 1]."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.minimum((y_prob * 10.0).astype(np.int32), 9)
    n = len(y_true)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(10):
        mask = bins == b
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def binary_logloss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-6) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def _bundle_kind(bundle: PredictionBundle) -> str:
    if bundle.pmf is not None:
        return "pmf"
    if bundle.gaussian_mu is not None and bundle.gaussian_sigma is not None:
        return "gaussian"
    if bundle.samples is not None:
        return "samples"
    if bundle.point_delay is not None:
        return "point"
    raise ValueError("PredictionBundle must set one of: point_delay, pmf, gaussian_mu+gaussian_sigma, or samples")


def _slice_bundle(bundle: PredictionBundle, idx: np.ndarray) -> PredictionBundle:
    return PredictionBundle(
        p_cancel=np.asarray(bundle.p_cancel)[idx],
        pmf=bundle.pmf[idx] if bundle.pmf is not None else None,
        centers=bundle.centers,
        offsets=bundle.offsets,
        center_shift=np.asarray(bundle.center_shift)[idx] if bundle.center_shift is not None else None,
        point_delay=np.asarray(bundle.point_delay)[idx] if bundle.point_delay is not None else None,
        gaussian_mu=np.asarray(bundle.gaussian_mu)[idx] if bundle.gaussian_mu is not None else None,
        gaussian_sigma=np.asarray(bundle.gaussian_sigma)[idx] if bundle.gaussian_sigma is not None else None,
        samples=bundle.samples[idx] if bundle.samples is not None else None,
        gt_bin_cutoff_6=bundle.gt_bin_cutoff_6,
        gt_bin_cutoff_15=bundle.gt_bin_cutoff_15,
    )


def compute_bundle_summaries(
    bundle: PredictionBundle,
    chunk_size: int = 200_000,
) -> dict[str, np.ndarray]:
    """Compute per-row (mean_delay, crps_term2_spread, p_gt6, p_gt15, q05, q10, q90, q95) cleanly."""
    n = len(bundle.p_cancel)
    kind = _bundle_kind(bundle)
    mean_d = np.empty(n, dtype=np.float64)
    spread = np.zeros(n, dtype=np.float64)
    p_gt6 = np.empty(n, dtype=np.float64)
    p_gt15 = np.empty(n, dtype=np.float64)
    q05 = np.empty(n, dtype=np.float64)
    q10 = np.empty(n, dtype=np.float64)
    q90 = np.empty(n, dtype=np.float64)
    q95 = np.empty(n, dtype=np.float64)

    if kind == "point":
        pt = np.asarray(bundle.point_delay, dtype=np.float64)
        mean_d[:] = pt
        p_gt6[:] = (pt > 6.0).astype(np.float64)
        p_gt15[:] = (pt > 15.0).astype(np.float64)
        q05[:] = pt
        q10[:] = pt
        q90[:] = pt
        q95[:] = pt
        return {
            "mean": mean_d,
            "spread": spread,
            "p_gt6": p_gt6,
            "p_gt15": p_gt15,
            "q05": q05,
            "q10": q10,
            "q90": q90,
            "q95": q95,
        }

    if kind == "gaussian":
        mu = np.asarray(bundle.gaussian_mu, dtype=np.float64)
        sig = np.maximum(np.asarray(bundle.gaussian_sigma, dtype=np.float64), 1e-6)
        mean_d[:] = mu
        spread[:] = sig / math.sqrt(math.pi)
        p_gt6[:] = 1.0 - ndtr((6.0 - mu) / sig)
        p_gt15[:] = 1.0 - ndtr((15.0 - mu) / sig)
        q05[:] = mu + sig * float(ndtri(0.05))
        q10[:] = mu + sig * float(ndtri(0.10))
        q90[:] = mu + sig * float(ndtri(0.90))
        q95[:] = mu + sig * float(ndtri(0.95))
        return {
            "mean": mean_d,
            "spread": spread,
            "p_gt6": p_gt6,
            "p_gt15": p_gt15,
            "q05": q05,
            "q10": q10,
            "q90": q90,
            "q95": q95,
        }

    if kind == "samples":
        samp = bundle.samples
        assert samp is not None
        m = samp.shape[1]
        coef = (2.0 * np.arange(m, dtype=np.float64) - m + 1.0) / (m * m)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            s_blk = np.sort(np.asarray(samp[start:end], dtype=np.float64), axis=1)
            mean_d[start:end] = np.mean(s_blk, axis=1)
            spread[start:end] = s_blk @ coef
            p_gt6[start:end] = np.mean(s_blk > 6.0, axis=1)
            p_gt15[start:end] = np.mean(s_blk > 15.0, axis=1)
            q05[start:end] = np.quantile(s_blk, 0.05, axis=1)
            q10[start:end] = np.quantile(s_blk, 0.10, axis=1)
            q90[start:end] = np.quantile(s_blk, 0.90, axis=1)
            q95[start:end] = np.quantile(s_blk, 0.95, axis=1)
        return {
            "mean": mean_d,
            "spread": spread,
            "p_gt6": p_gt6,
            "p_gt15": p_gt15,
            "q05": q05,
            "q10": q10,
            "q90": q90,
            "q95": q95,
        }

    pmf = bundle.pmf
    if bundle.centers is not None:
        base_c = np.asarray(bundle.centers, dtype=np.float64)
        diff_mat = np.abs(base_c[:, None] - base_c[None, :])
        shift = np.zeros(n, dtype=np.float64)
    elif bundle.offsets is not None and bundle.center_shift is not None:
        base_c = np.asarray(bundle.offsets, dtype=np.float64)
        diff_mat = np.abs(base_c[:, None] - base_c[None, :])
        shift = np.asarray(bundle.center_shift, dtype=np.float64)
    else:
        raise ValueError("PredictionBundle with pmf must supply centers or offsets+center_shift")

    k = len(base_c)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        p_blk = np.asarray(pmf[start:end], dtype=np.float64)
        sh_blk = shift[start:end]

        mean_d[start:end] = p_blk @ base_c + sh_blk
        spread[start:end] = 0.5 * np.sum((p_blk @ diff_mat) * p_blk, axis=1)

        c_mat = base_c[None, :] + sh_blk[:, None]  # (blk, K)
        if bundle.gt_bin_cutoff_6 is not None:
            p_gt6[start:end] = p_blk[:, bundle.gt_bin_cutoff_6 :].sum(axis=1)
        else:
            p_gt6[start:end] = np.sum(p_blk * (c_mat > 6.0), axis=1)

        if bundle.gt_bin_cutoff_15 is not None:
            p_gt15[start:end] = p_blk[:, bundle.gt_bin_cutoff_15 :].sum(axis=1)
        else:
            p_gt15[start:end] = np.sum(p_blk * (c_mat > 15.0), axis=1)

        cdf = np.cumsum(p_blk, axis=1)
        cdf[:, -1] = 1.0  # avoid float rounding < 1.0
        for q_val, out_arr in [(0.05, q05), (0.10, q10), (0.90, q90), (0.95, q95)]:
            idx = np.argmax(cdf >= q_val, axis=1)
            idx = np.minimum(idx, k - 1)
            out_arr[start:end] = base_c[idx] + sh_blk

    return {
        "mean": mean_d,
        "spread": spread,
        "p_gt6": p_gt6,
        "p_gt15": p_gt15,
        "q05": q05,
        "q10": q10,
        "q90": q90,
        "q95": q95,
    }


def compute_crps_vector(
    bundle: PredictionBundle,
    y: np.ndarray,
    spread: np.ndarray,
    chunk_size: int = 200_000,
) -> np.ndarray:
    """Exact discrete PMF, deterministic point, continuous Gaussian, or empirical EDF CRPS per row."""
    y = np.asarray(y, dtype=np.float64)
    kind = _bundle_kind(bundle)
    if kind == "point":
        return np.abs(np.asarray(bundle.point_delay, dtype=np.float64) - y)

    if kind == "gaussian":
        mu = np.asarray(bundle.gaussian_mu, dtype=np.float64)
        sig = np.maximum(np.asarray(bundle.gaussian_sigma, dtype=np.float64), 1e-6)
        z = (y - mu) / sig
        phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        return sig * (z * (2.0 * ndtr(z) - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))

    if kind == "samples":
        samp = bundle.samples
        assert samp is not None
        n = len(y)
        crps = np.empty(n, dtype=np.float64)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            s_blk = np.asarray(samp[start:end], dtype=np.float64)
            term1 = np.mean(np.abs(s_blk - y[start:end, None]), axis=1)
            crps[start:end] = term1 - spread[start:end]
        return crps

    pmf = bundle.pmf
    if bundle.centers is not None:
        base_c = np.asarray(bundle.centers, dtype=np.float64)
        shift = np.zeros(len(y), dtype=np.float64)
    else:
        base_c = np.asarray(bundle.offsets, dtype=np.float64)
        shift = np.asarray(bundle.center_shift, dtype=np.float64)

    n = len(y)
    crps = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        p_blk = np.asarray(pmf[start:end], dtype=np.float64)
        y_rel = (y[start:end] - shift[start:end])[:, None]
        term1 = np.sum(p_blk * np.abs(base_c[None, :] - y_rel), axis=1)
        crps[start:end] = term1 - spread[start:end]
    return crps


def _slice_delay_metrics(
    mask_all: np.ndarray,
    y_delay_raw: np.ndarray,
    y_canceled: np.ndarray,
    p_cancel: np.ndarray,
    summ: dict[str, np.ndarray],
    crps_raw_all: np.ndarray,
    crps_clip_all: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute standardized delay + cancellation metrics for an arbitrary boolean slice."""
    n_tot = int(mask_all.sum())
    if n_tot == 0:
        return {"n_total": 0, "n_noncanceled": 0}
    brier_can = float(np.mean((p_cancel[mask_all] - y_canceled[mask_all]) ** 2))

    nc = mask_all & (y_canceled == 0)
    n_nc = int(nc.sum())
    if n_nc == 0:
        return {"n_total": n_tot, "n_noncanceled": 0, "brier_cancel": round(brier_can, 5)}

    y_nc = y_delay_raw[nc]
    mean_nc = summ["mean"][nc]
    ind6 = (y_nc > 6.0).astype(np.float64)
    ind15 = (y_nc > 15.0).astype(np.float64)

    out = {
        "n_total": n_tot,
        "n_noncanceled": n_nc,
        "crps_min": round(float(np.mean(crps_raw_all[nc])), 4),
        "mae_min": round(float(np.mean(np.abs(mean_nc - y_nc))), 4),
        "bias_min": round(float(np.mean(mean_nc - y_nc)), 4),
        "brier_gt6": round(float(np.mean((summ["p_gt6"][nc] - ind6) ** 2)), 5),
        "brier_gt15": round(float(np.mean((summ["p_gt15"][nc] - ind15) ** 2)), 5),
        "brier_cancel": round(brier_can, 5),
        "cov_le_q90": round(float(np.mean(y_nc <= summ["q90"][nc])), 4),
        "cov_q10_q90": round(float(np.mean((y_nc >= summ["q10"][nc]) & (y_nc <= summ["q90"][nc]))), 4),
        "cov_q05_q95": round(float(np.mean((y_nc >= summ["q05"][nc]) & (y_nc <= summ["q95"][nc]))), 4),
    }
    if crps_clip_all is not None:
        y_clip = np.clip(y_nc, GLITCH_CLIP_MIN, GLITCH_CLIP_MAX)
        out["crps_clipped_min"] = round(float(np.mean(crps_clip_all[nc])), 4)
        out["mae_clipped_min"] = round(float(np.mean(np.abs(mean_nc - y_clip))), 4)
    return out


def evaluate_single_leg_predictions(
    df: pd.DataFrame,
    bundle: PredictionBundle,
    include_service_groups: bool = True,
) -> dict[str, Any]:
    """Evaluate single-leg predictions overall, by horizon, and by long-distance vs regional."""
    y_can = df["y_canceled"].to_numpy(dtype=np.float64)
    y_raw = df["y_delay_min"].fillna(0.0).to_numpy(dtype=np.float64)
    y_clip = np.clip(y_raw, GLITCH_CLIP_MIN, GLITCH_CLIP_MAX)
    p_can = np.asarray(bundle.p_cancel, dtype=np.float64)

    summ = compute_bundle_summaries(bundle)
    crps_raw = np.zeros(len(df), dtype=np.float64)
    crps_clip = np.zeros(len(df), dtype=np.float64)
    nc_mask = y_can == 0

    # Evaluate CRPS only on non-canceled rows
    if _bundle_kind(bundle) == "point":
        pt = np.asarray(bundle.point_delay, dtype=np.float64)
        crps_raw[nc_mask] = np.abs(pt[nc_mask] - y_raw[nc_mask])
        crps_clip[nc_mask] = np.abs(pt[nc_mask] - y_clip[nc_mask])
    else:
        sub_bundle = _slice_bundle(bundle, nc_mask)
        crps_raw[nc_mask] = compute_crps_vector(sub_bundle, y_raw[nc_mask], summ["spread"][nc_mask])
        crps_clip[nc_mask] = compute_crps_vector(sub_bundle, y_clip[nc_mask], summ["spread"][nc_mask])

    all_mask = np.ones(len(df), dtype=bool)
    res: dict[str, Any] = {
        "overall": _slice_delay_metrics(all_mask, y_raw, y_can, p_can, summ, crps_raw, crps_clip),
        "by_horizon": {},
    }
    hb = df["horizon_bucket"].to_numpy()
    for h in HORIZON_BUCKETS:
        res["by_horizon"][h] = _slice_delay_metrics(hb == h, y_raw, y_can, p_can, summ, crps_raw, crps_clip)

    if include_service_groups:
        cats = df["train_cat"].to_numpy()
        is_ld = np.isin(cats, ["ICE", "IC"])
        res["by_service_group"] = {
            "long_distance": _slice_delay_metrics(is_ld, y_raw, y_can, p_can, summ, crps_raw, crps_clip),
            "regional": _slice_delay_metrics(~is_ld, y_raw, y_can, p_can, summ, crps_raw, crps_clip),
        }
        res["by_horizon_x_group"] = {}
        for h in HORIZON_BUCKETS:
            res["by_horizon_x_group"][f"{h}|long_distance"] = _slice_delay_metrics(
                (hb == h) & is_ld, y_raw, y_can, p_can, summ, crps_raw, crps_clip
            )
            res["by_horizon_x_group"][f"{h}|regional"] = _slice_delay_metrics(
                (hb == h) & (~is_ld), y_raw, y_can, p_can, summ, crps_raw, crps_clip
            )
    return res


def evaluate_knockon_predictions(df: pd.DataFrame, bundle: PredictionBundle) -> dict[str, Any]:
    """Evaluate predictions on knockon_slice_test overall, by horizon, and by conflict severity."""
    res = evaluate_single_leg_predictions(df, bundle, include_service_groups=False)
    y_can = df["y_canceled"].to_numpy(dtype=np.float64)
    y_raw = df["y_delay_min"].fillna(0.0).to_numpy(dtype=np.float64)
    y_clip = np.clip(y_raw, GLITCH_CLIP_MIN, GLITCH_CLIP_MAX)
    p_can = np.asarray(bundle.p_cancel, dtype=np.float64)
    summ = compute_bundle_summaries(bundle)

    nc_mask = y_can == 0
    crps_raw = np.zeros(len(df), dtype=np.float64)
    crps_clip = np.zeros(len(df), dtype=np.float64)
    if _bundle_kind(bundle) == "point":
        pt = np.asarray(bundle.point_delay, dtype=np.float64)
        crps_raw[nc_mask] = np.abs(pt[nc_mask] - y_raw[nc_mask])
        crps_clip[nc_mask] = np.abs(pt[nc_mask] - y_clip[nc_mask])
    else:
        sub_bundle = _slice_bundle(bundle, nc_mask)
        crps_raw[nc_mask] = compute_crps_vector(sub_bundle, y_raw[nc_mask], summ["spread"][nc_mask])
        crps_clip[nc_mask] = compute_crps_vector(sub_bundle, y_clip[nc_mask], summ["spread"][nc_mask])

    n_conf = df["n_conflict_fv_late"].to_numpy()
    max_fv = df["max_conflict_fv_delay"].to_numpy()
    res["by_conflict_slice"] = {
        "n_conflict_ge1_fv_ge10m": _slice_delay_metrics(
            (n_conf >= 1) & (max_fv >= 10.0), y_raw, y_can, p_can, summ, crps_raw, crps_clip
        ),
        "n_conflict_ge2": _slice_delay_metrics(n_conf >= 2, y_raw, y_can, p_can, summ, crps_raw, crps_clip),
        "max_fv_delay_ge20m": _slice_delay_metrics(max_fv >= 20.0, y_raw, y_can, p_can, summ, crps_raw, crps_clip),
    }
    return res


def compute_transfer_catch_probs(
    bundle_a: PredictionBundle,
    bundle_b: PredictionBundle,
    sched_buffer_min: np.ndarray,
    min_transfer_min: np.ndarray,
    chunk_size: int = 50_000,
) -> np.ndarray:
    """Exact independent convolution P(catch) = (1-p_can_A)(1-p_can_B) P(buf + D_B - D_A >= min_tr)."""
    n = len(sched_buffer_min)
    p_survive = (1.0 - np.asarray(bundle_a.p_cancel, dtype=np.float64)) * (
        1.0 - np.asarray(bundle_b.p_cancel, dtype=np.float64)
    )
    buf = np.asarray(sched_buffer_min, dtype=np.float64)
    min_tr = np.asarray(min_transfer_min, dtype=np.float64)
    ka = _bundle_kind(bundle_a)
    kb = _bundle_kind(bundle_b)

    # Point-vs-Point
    if ka == "point" and kb == "point":
        da = np.asarray(bundle_a.point_delay, dtype=np.float64)
        db = np.asarray(bundle_b.point_delay, dtype=np.float64)
        ok = (buf + db - da >= min_tr).astype(np.float64)
        return np.clip(p_survive * ok, 0.0, 1.0)

    # Gaussian-vs-Gaussian (closed-form Normal convolution)
    if ka == "gaussian" and kb == "gaussian":
        mu_a = np.asarray(bundle_a.gaussian_mu, dtype=np.float64)
        mu_b = np.asarray(bundle_b.gaussian_mu, dtype=np.float64)
        sig_a = np.maximum(np.asarray(bundle_a.gaussian_sigma, dtype=np.float64), 1e-6)
        sig_b = np.maximum(np.asarray(bundle_b.gaussian_sigma, dtype=np.float64), 1e-6)
        p_delay_ok = ndtr((buf + mu_b - mu_a - min_tr) / np.sqrt(sig_a * sig_a + sig_b * sig_b))
        return np.clip(p_survive * p_delay_ok, 0.0, 1.0)

    # Helper to represent point as 1-bin PMF when mixed with PMF/Gaussian/Samples
    def _as_pmf_parts(b: PredictionBundle, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if kind == "point":
            return (
                np.ones((n, 1), dtype=np.float64),
                np.array([0.0], dtype=np.float64),
                np.asarray(b.point_delay, dtype=np.float64),
            )
        assert b.pmf is not None
        if b.centers is not None:
            return b.pmf, np.asarray(b.centers, dtype=np.float64), np.zeros(n, dtype=np.float64)
        return b.pmf, np.asarray(b.offsets, dtype=np.float64), np.asarray(b.center_shift, dtype=np.float64)

    # PMF/Point vs PMF/Point
    if ka in ("pmf", "point") and kb in ("pmf", "point"):
        pmf_a, ca_base, sh_a = _as_pmf_parts(bundle_a, ka)
        pmf_b, cb_base, sh_b = _as_pmf_parts(bundle_b, kb)
        diff_grid = cb_base[None, :] - ca_base[:, None]  # (Ka, Kb)
        p_delay_ok = np.empty(n, dtype=np.float64)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            pa = np.asarray(pmf_a[start:end], dtype=np.float64)
            pb = np.asarray(pmf_b[start:end], dtype=np.float64)
            thresh = (min_tr[start:end] - buf[start:end] - sh_b[start:end] + sh_a[start:end])[:, None, None]
            ok_mat = (diff_grid[None, :, :] >= thresh).astype(np.float64)
            p_delay_ok[start:end] = np.einsum("ni,nij,nj->n", pa, ok_mat, pb, optimize=True)
        return np.clip(p_survive * p_delay_ok, 0.0, 1.0)

    # Gaussian vs PMF/Point/Samples (exact conditional Normal CDF expectation)
    if ka == "gaussian" or kb == "gaussian":
        p_delay_ok = np.empty(n, dtype=np.float64)
        if kb == "gaussian":
            mu_b = np.asarray(bundle_b.gaussian_mu, dtype=np.float64)
            sig_b = np.maximum(np.asarray(bundle_b.gaussian_sigma, dtype=np.float64), 1e-6)
            if ka in ("pmf", "point"):
                pmf_a, ca_base, sh_a = _as_pmf_parts(bundle_a, ka)
                for start in range(0, n, chunk_size):
                    end = min(n, start + chunk_size)
                    pa = np.asarray(pmf_a[start:end], dtype=np.float64)
                    da = ca_base[None, :] + sh_a[start:end, None]
                    req_b = da + (min_tr[start:end] - buf[start:end])[:, None]
                    probs = 1.0 - ndtr((req_b - mu_b[start:end, None]) / sig_b[start:end, None])
                    p_delay_ok[start:end] = np.sum(pa * probs, axis=1)
            else:
                sa = bundle_a.samples
                assert sa is not None
                for start in range(0, n, chunk_size):
                    end = min(n, start + chunk_size)
                    da = np.asarray(sa[start:end], dtype=np.float64)
                    req_b = da + (min_tr[start:end] - buf[start:end])[:, None]
                    p_delay_ok[start:end] = np.mean(1.0 - ndtr((req_b - mu_b[start:end, None]) / sig_b[start:end, None]), axis=1)
        else:
            mu_a = np.asarray(bundle_a.gaussian_mu, dtype=np.float64)
            sig_a = np.maximum(np.asarray(bundle_a.gaussian_sigma, dtype=np.float64), 1e-6)
            if kb in ("pmf", "point"):
                pmf_b, cb_base, sh_b = _as_pmf_parts(bundle_b, kb)
                for start in range(0, n, chunk_size):
                    end = min(n, start + chunk_size)
                    pb = np.asarray(pmf_b[start:end], dtype=np.float64)
                    db = cb_base[None, :] + sh_b[start:end, None]
                    max_a = db + (buf[start:end] - min_tr[start:end])[:, None]
                    probs = ndtr((max_a - mu_a[start:end, None]) / sig_a[start:end, None])
                    p_delay_ok[start:end] = np.sum(pb * probs, axis=1)
            else:
                sb = bundle_b.samples
                assert sb is not None
                for start in range(0, n, chunk_size):
                    end = min(n, start + chunk_size)
                    db = np.asarray(sb[start:end], dtype=np.float64)
                    max_a = db + (buf[start:end] - min_tr[start:end])[:, None]
                    p_delay_ok[start:end] = np.mean(ndtr((max_a - mu_a[start:end, None]) / sig_a[start:end, None]), axis=1)
        return np.clip(p_survive * p_delay_ok, 0.0, 1.0)

    # Samples (EDF) vs Samples / PMF / Point
    samp_chunk = min(chunk_size, 10_000)
    p_delay_ok = np.empty(n, dtype=np.float64)
    if ka == "samples" and kb == "samples":
        sa = bundle_a.samples
        sb = bundle_b.samples
        assert sa is not None and sb is not None
        for start in range(0, n, samp_chunk):
            end = min(n, start + samp_chunk)
            a_blk = np.asarray(sa[start:end], dtype=np.float64)
            b_blk = np.asarray(sb[start:end], dtype=np.float64)
            thr = (min_tr[start:end] - buf[start:end])[:, None, None]
            p_delay_ok[start:end] = np.mean(b_blk[:, None, :] - a_blk[:, :, None] >= thr, axis=(1, 2))
    elif ka == "samples":
        sa = bundle_a.samples
        assert sa is not None
        pmf_b, cb_base, sh_b = _as_pmf_parts(bundle_b, kb)
        for start in range(0, n, samp_chunk):
            end = min(n, start + samp_chunk)
            a_blk = np.asarray(sa[start:end], dtype=np.float64)
            pb = np.asarray(pmf_b[start:end], dtype=np.float64)
            db = cb_base[None, :] + sh_b[start:end, None]
            thr = (min_tr[start:end] - buf[start:end])[:, None, None]
            ok = (db[:, None, :] - a_blk[:, :, None] >= thr).astype(np.float64)
            p_delay_ok[start:end] = np.mean(np.einsum("nmk,nk->nm", ok, pb, optimize=True), axis=1)
    else:
        sb = bundle_b.samples
        assert sb is not None
        pmf_a, ca_base, sh_a = _as_pmf_parts(bundle_a, ka)
        for start in range(0, n, samp_chunk):
            end = min(n, start + samp_chunk)
            b_blk = np.asarray(sb[start:end], dtype=np.float64)
            pa = np.asarray(pmf_a[start:end], dtype=np.float64)
            da = ca_base[None, :] + sh_a[start:end, None]
            thr = (min_tr[start:end] - buf[start:end])[:, None, None]
            ok = (b_blk[:, None, :] - da[:, :, None] >= thr).astype(np.float64)
            p_delay_ok[start:end] = np.mean(np.einsum("nmk,nk->nm", ok, pa, optimize=True), axis=1)

    return np.clip(p_survive * p_delay_ok, 0.0, 1.0)


def _transfer_slice_metrics(y_true: np.ndarray, y_prob: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        return {"n_pairs": 0}
    yt = y_true[mask]
    yp = y_prob[mask]
    return {
        "n_pairs": n,
        "actual_catch_rate": round(float(yt.mean()), 4),
        "pred_catch_rate": round(float(yp.mean()), 4),
        "brier": round(float(np.mean((yp - yt) ** 2)), 5),
        "roc_auc": round(roc_auc_score_fast(yt, yp), 4),
        "ece_10bin": round(ece_10bin(yt, yp), 5),
        "logloss": round(binary_logloss(yt, yp), 5),
    }


def evaluate_transfer_predictions(
    tr_df: pd.DataFrame,
    bundle_a: PredictionBundle,
    bundle_b: PredictionBundle,
) -> dict[str, Any]:
    """Evaluate hub transfer catch predictions on transfers_test."""
    p_catch = compute_transfer_catch_probs(
        bundle_a,
        bundle_b,
        tr_df["sched_buffer_min"].to_numpy(dtype=np.float64),
        tr_df["min_transfer_min"].to_numpy(dtype=np.float64),
    )
    y_true = tr_df["caught"].to_numpy(dtype=np.float64)
    hb = tr_df["horizon_bucket"].to_numpy()
    sched_buf = tr_df["sched_buffer_min"].to_numpy(dtype=np.float64)
    min_tr = tr_df["min_transfer_min"].to_numpy(dtype=np.float64)

    all_mask = np.ones(len(tr_df), dtype=bool)
    res: dict[str, Any] = {
        "overall": _transfer_slice_metrics(y_true, p_catch, all_mask),
        "short_buffer_le16m": _transfer_slice_metrics(y_true, p_catch, sched_buf <= (min_tr + 10.0)),
        "by_horizon": {h: _transfer_slice_metrics(y_true, p_catch, hb == h) for h in HORIZON_BUCKETS},
    }
    return res


def evaluate_sample_routes_predictions(
    sr_df: pd.DataFrame,
    arr_bundle: PredictionBundle,
    dep_bundle: PredictionBundle | None,
) -> dict[str, Any]:
    """Evaluate E2E duration and missed-connection accuracy across the 432 sample itineraries."""
    arr_summ = compute_bundle_summaries(arr_bundle)
    n_rows = len(sr_df)

    # Compute leg-to-leg transfer catch probs where leg_idx < n_legs
    p_leg_catch = np.ones(n_rows, dtype=np.float64)
    has_tr = sr_df["transfer_sched_buf_min"].notna().to_numpy()
    # Map leg i (arr) -> leg i+1 (dep) within same itinerary_id (sr_df is ordered by itinerary_id, leg_idx)
    idx_a = np.where(has_tr)[0]
    idx_b = idx_a + 1
    assert np.all(sr_df["itinerary_id"].to_numpy()[idx_a] == sr_df["itinerary_id"].to_numpy()[idx_b])

    if len(idx_a) > 0:
        b_a = _slice_bundle(arr_bundle, idx_a)
        b_b = _slice_bundle(dep_bundle if dep_bundle is not None else arr_bundle, idx_b)
        p_leg_catch[idx_a] = compute_transfer_catch_probs(
            b_a,
            b_b,
            sr_df["transfer_sched_buf_min"].to_numpy(dtype=np.float64)[idx_a],
            np.full(len(idx_a), 6.0, dtype=np.float64),
        )

    # Aggregate to itinerary level
    itin_rows = []
    itin_ids = sr_df["itinerary_id"].to_numpy()
    corridors = sr_df["corridor_name"].to_numpy()
    n_legs_arr = sr_df["n_legs"].to_numpy()
    sched_dur = sr_df["itinerary_sched_dur_min"].to_numpy(dtype=np.float64)
    act_dur = sr_df["itinerary_actual_dur_min"].to_numpy(dtype=np.float64)
    missed_conn = sr_df["itinerary_missed_connection"].to_numpy(dtype=np.float64)
    any_can = sr_df["itinerary_any_canceled"].to_numpy(dtype=np.float64)

    # Group boundaries (sr_df sorted by itinerary_id, leg_idx)
    _, start_idx = np.unique(itin_ids, return_index=True)
    # Preserve order
    start_idx = np.sort(start_idx)
    end_idx = np.append(start_idx[1:], n_rows)

    arr_kind = _bundle_kind(arr_bundle)
    for s, e in zip(start_idx, end_idx):
        last = e - 1
        p_all_caught = float(np.prod(p_leg_catch[s:e]))
        p_miss = 1.0 - p_all_caught
        sd = float(sched_dur[last])
        pred_dur = sd + float(arr_summ["mean"][last])
        pred_q10 = sd + float(arr_summ["q10"][last])
        pred_q90 = sd + float(arr_summ["q90"][last])
        pred_q05 = sd + float(arr_summ["q05"][last])
        pred_q95 = sd + float(arr_summ["q95"][last])
        ad = float(act_dur[last]) if not np.isnan(act_dur[last]) else np.nan
        # Single-row last-leg CRPS = E2E duration CRPS for completed itineraries
        if not np.isnan(ad):
            last_delay_act = ad - sd
            if arr_kind == "point":
                crps_d = abs(float(arr_bundle.point_delay[last]) - last_delay_act)
            else:
                sb = _slice_bundle(arr_bundle, np.array([last]))
                crps_d = float(
                    compute_crps_vector(sb, np.array([last_delay_act]), np.array([arr_summ["spread"][last]]))[0]
                )
        else:
            crps_d = np.nan

        itin_rows.append(
            {
                "itinerary_id": str(itin_ids[last]),
                "corridor_name": str(corridors[last]),
                "n_legs": int(n_legs_arr[last]),
                "sched_dur_min": sd,
                "actual_dur_min": ad,
                "pred_dur_min": pred_dur,
                "pred_q10_dur_min": pred_q10,
                "pred_q90_dur_min": pred_q90,
                "pred_q05_dur_min": pred_q05,
                "pred_q95_dur_min": pred_q95,
                "crps_dur_min": crps_d,
                "missed_conn_actual": float(missed_conn[last]),
                "missed_conn_pred": p_miss,
                "any_canceled": float(any_can[last]),
            }
        )

    idf = pd.DataFrame(itin_rows)
    comp = idf[idf["actual_dur_min"].notna()]
    ml = idf[idf["n_legs"] > 1]

    def _comp_dur_stats(sub_comp: pd.DataFrame) -> dict[str, Any]:
        if len(sub_comp) == 0:
            return {"n_completed": 0}
        return {
            "n_completed": int(len(sub_comp)),
            "e2e_dur_mae_min": round(float(np.mean(np.abs(sub_comp["pred_dur_min"] - sub_comp["actual_dur_min"]))), 4),
            "e2e_dur_bias_min": round(float(np.mean(sub_comp["pred_dur_min"] - sub_comp["actual_dur_min"])), 4),
            "e2e_dur_crps_min": round(float(np.mean(sub_comp["crps_dur_min"])), 4),
            "e2e_dur_cov_le_q90": round(float(np.mean(sub_comp["actual_dur_min"] <= sub_comp["pred_q90_dur_min"])), 4),
        }

    metrics = {
        "n_itineraries": int(len(idf)),
        "n_completed_with_duration": int(len(comp)),
        "e2e_dur_mae_min": round(float(np.mean(np.abs(comp["pred_dur_min"] - comp["actual_dur_min"]))), 4),
        "e2e_dur_bias_min": round(float(np.mean(comp["pred_dur_min"] - comp["actual_dur_min"])), 4),
        "e2e_dur_crps_min": round(float(np.mean(comp["crps_dur_min"])), 4),
        "e2e_dur_cov_le_q90": round(float(np.mean(comp["actual_dur_min"] <= comp["pred_q90_dur_min"])), 4),
        "e2e_dur_cov_q10_q90": round(
            float(np.mean((comp["actual_dur_min"] >= comp["pred_q10_dur_min"]) & (comp["actual_dur_min"] <= comp["pred_q90_dur_min"]))),
            4,
        ),
        "e2e_dur_cov_q05_q95": round(
            float(np.mean((comp["actual_dur_min"] >= comp["pred_q05_dur_min"]) & (comp["actual_dur_min"] <= comp["pred_q95_dur_min"]))),
            4,
        ),
        "e2e_dur_by_n_legs": {
            f"{nl}_leg": _comp_dur_stats(comp[comp["n_legs"] == nl])
            for nl in sorted(idf["n_legs"].unique())
        },
        "missed_conn_brier_all432": round(float(np.mean((idf["missed_conn_pred"] - idf["missed_conn_actual"]) ** 2)), 5),
        "missed_conn_auc_all432": round(
            roc_auc_score_fast(idf["missed_conn_actual"].to_numpy(), idf["missed_conn_pred"].to_numpy()), 4
        ),
        "n_multileg": int(len(ml)),
        "missed_conn_actual_rate_multileg": round(float(ml["missed_conn_actual"].mean()), 4),
        "missed_conn_pred_rate_multileg": round(float(ml["missed_conn_pred"].mean()), 4),
        "missed_conn_brier_multileg": round(float(np.mean((ml["missed_conn_pred"] - ml["missed_conn_actual"]) ** 2)), 5),
        "missed_conn_auc_multileg": round(
            roc_auc_score_fast(ml["missed_conn_actual"].to_numpy(), ml["missed_conn_pred"].to_numpy()), 4
        ),
    }
    return {"metrics": metrics, "per_itinerary": idf, "p_leg_catch": p_leg_catch, "arr_summ": arr_summ}


# ---------------------------------------------------------------------------
# 6. Predictor Implementations (Phase 2 Baselines)
# ---------------------------------------------------------------------------


class DeterministicPredictor:
    name = "deterministic_timetable"

    def predict_single_leg(self, df: pd.DataFrame, is_arrival: bool = True) -> PredictionBundle:
        n = len(df)
        return PredictionBundle(point_delay=np.zeros(n, dtype=np.float64), p_cancel=np.zeros(n, dtype=np.float64))

    def predict_transfers(self, df: pd.DataFrame) -> tuple[PredictionBundle, PredictionBundle]:
        n = len(df)
        ba = PredictionBundle(point_delay=np.zeros(n, dtype=np.float64), p_cancel=np.zeros(n, dtype=np.float64))
        bb = PredictionBundle(point_delay=np.zeros(n, dtype=np.float64), p_cancel=np.zeros(n, dtype=np.float64))
        return ba, bb

    def predict_sample_routes(self, df: pd.DataFrame) -> tuple[PredictionBundle, PredictionBundle]:
        n = len(df)
        ba = PredictionBundle(point_delay=np.zeros(n, dtype=np.float64), p_cancel=np.zeros(n, dtype=np.float64))
        bb = PredictionBundle(point_delay=np.zeros(n, dtype=np.float64), p_cancel=np.zeros(n, dtype=np.float64))
        return ba, bb


class DbRisLivePredictor:
    name = "db_ris_live"

    def predict_single_leg(self, df: pd.DataFrame, is_arrival: bool = True) -> PredictionBundle:
        return PredictionBundle(
            point_delay=df["d_ris"].to_numpy(dtype=np.float64),
            p_cancel=df["is_canceled_ris"].to_numpy(dtype=np.float64),
        )

    def predict_transfers(self, df: pd.DataFrame) -> tuple[PredictionBundle, PredictionBundle]:
        ba = PredictionBundle(
            point_delay=df["d_ris_A"].to_numpy(dtype=np.float64),
            p_cancel=df["is_canceled_ris_A"].to_numpy(dtype=np.float64),
        )
        bb = PredictionBundle(
            point_delay=df["d_ris_B"].to_numpy(dtype=np.float64),
            p_cancel=df["is_canceled_ris_B"].to_numpy(dtype=np.float64),
        )
        return ba, bb

    def predict_sample_routes(self, df: pd.DataFrame) -> tuple[PredictionBundle, PredictionBundle]:
        ba = PredictionBundle(
            point_delay=df["d_ris_arr"].to_numpy(dtype=np.float64),
            p_cancel=df["is_arr_canceled_ris"].to_numpy(dtype=np.float64),
        )
        bb = PredictionBundle(
            point_delay=df["d_ris_dep"].to_numpy(dtype=np.float64),
            p_cancel=df["is_dep_canceled_ris"].to_numpy(dtype=np.float64),
        )
        return ba, bb


class PocEbPredictor:
    """Hierarchical Empirical Bayes PMF (static prior or exact engine/realtime.rs live conditioning)."""

    def __init__(self, model: dict[str, Any], live: bool, name_override: str | None = None):
        self.model = model
        self.live = live
        self.centers = np.asarray(model["meta"]["bin_centers"], dtype=np.float64)
        self.bin_upper = list(model["meta"]["bin_upper"])
        self.name = name_override or ("poc_eb_live" if live else "poc_eb_static")

    def _bundle_from_arrays(
        self,
        station_keys: np.ndarray,
        cats: np.ndarray,
        tods: np.ndarray,
        wknds: np.ndarray,
        seqs: np.ndarray,
        lines: np.ndarray,
        h_min: np.ndarray,
        has_ris: np.ndarray,
        d_ris: np.ndarray,
        is_can_ris: np.ndarray,
        has_obs_up: np.ndarray,
        d_obs_up: np.ndarray,
    ) -> PredictionBundle:
        pmfs, pcans = _poc_predict_static_batch(self.model, station_keys, cats, tods, wknds, seqs, lines)
        if self.live:
            pmfs, pcans = _apply_poc_live_conditioning(
                pmfs, pcans, self.bin_upper, h_min, has_ris, d_ris, is_can_ris, has_obs_up, d_obs_up
            )
        return PredictionBundle(
            p_cancel=pcans,
            pmf=pmfs,
            centers=self.centers,
            gt_bin_cutoff_6=5,
            gt_bin_cutoff_15=7,
        )

    def predict_single_leg(self, df: pd.DataFrame, is_arrival: bool = True) -> PredictionBundle:
        return self._bundle_from_arrays(
            df["station_key"].to_numpy(),
            df["train_cat"].to_numpy(),
            df["tod_bucket"].to_numpy(),
            df["is_weekend"].to_numpy(),
            df["stop_seq"].to_numpy(),
            df["line_number"].to_numpy(),
            df["h_arr_min"].to_numpy(dtype=np.float64),
            df["has_ris_snapshot"].to_numpy(),
            df["d_ris"].to_numpy(dtype=np.float64),
            df["is_canceled_ris"].to_numpy(),
            df["has_obs_upstream"].to_numpy(),
            df["d_obs_upstream"].fillna(0.0).to_numpy(dtype=np.float64),
        )

    def predict_transfers(self, df: pd.DataFrame) -> tuple[PredictionBundle, PredictionBundle]:
        h_a = df["horizon_min"].to_numpy(dtype=np.float64)
        h_b = h_a + df["sched_buffer_min"].to_numpy(dtype=np.float64)
        ba = self._bundle_from_arrays(
            df["hub_station_key"].to_numpy(),
            df["train_cat_A"].to_numpy(),
            df["tod_bucket"].to_numpy(),
            df["is_weekend"].to_numpy(),
            df["seq_A"].to_numpy(),
            df["line_A"].to_numpy(),
            h_a,
            df["has_ris_snapshot_A"].to_numpy(),
            df["d_ris_A"].to_numpy(dtype=np.float64),
            df["is_canceled_ris_A"].to_numpy(),
            df["has_obs_upstream_A"].to_numpy(),
            df["d_obs_upstream_A"].fillna(0.0).to_numpy(dtype=np.float64),
        )
        bb = self._bundle_from_arrays(
            df["hub_station_key"].to_numpy(),
            df["train_cat_B"].to_numpy(),
            df["tod_bucket_B"].to_numpy(),
            df["is_weekend_B"].to_numpy(),
            df["seq_B"].to_numpy(),
            df["line_B"].to_numpy(),
            h_b,
            df["has_ris_snapshot_B"].to_numpy(),
            df["d_ris_B"].to_numpy(dtype=np.float64),
            df["is_canceled_ris_B"].to_numpy(),
            df["has_obs_upstream_B"].to_numpy(),
            df["d_obs_upstream_B"].fillna(0.0).to_numpy(dtype=np.float64),
        )
        return ba, bb

    def predict_sample_routes(self, df: pd.DataFrame) -> tuple[PredictionBundle, PredictionBundle]:
        ba = self._bundle_from_arrays(
            df["to_station_key"].to_numpy(),
            df["train_cat"].to_numpy(),
            df["tod_bucket_arr"].to_numpy(),
            df["is_weekend_arr"].to_numpy(),
            df["arr_seq"].to_numpy(),
            df["line_number"].to_numpy(),
            df["h_arr_min"].to_numpy(dtype=np.float64),
            df["has_ris_arr"].to_numpy(),
            df["d_ris_arr"].to_numpy(dtype=np.float64),
            df["is_arr_canceled_ris"].to_numpy(),
            df["has_obs_upstream_arr"].to_numpy(),
            df["d_obs_upstream"].fillna(0.0).to_numpy(dtype=np.float64),
        )
        bb = self._bundle_from_arrays(
            df["from_station_key"].to_numpy(),
            df["train_cat"].to_numpy(),
            df["tod_bucket_dep"].to_numpy(),
            df["is_weekend_dep"].to_numpy(),
            df["dep_seq"].to_numpy(),
            df["line_number"].to_numpy(),
            df["h_dep_min"].to_numpy(dtype=np.float64),
            df["has_ris_dep"].to_numpy(),
            df["d_ris_dep"].to_numpy(dtype=np.float64),
            df["is_dep_canceled_ris"].to_numpy(),
            df["has_obs_upstream_dep"].to_numpy(),
            df["d_obs_upstream_dep"].fillna(0.0).to_numpy(dtype=np.float64),
        )
        return ba, bb


class BahnVorhersageXgbPredictor:
    """Faithful Bahn-Vorhersage 34-class residual XGBoost baseline."""

    def __init__(
        self,
        clf: xgb.XGBClassifier,
        cat_vocabs: dict[str, list[str]],
        use_ris_cancel: bool = True,
        name_override: str | None = None,
        shared_proba_cache: dict[tuple[int, str], np.ndarray] | None = None,
    ):
        self.clf = clf
        self.cat_vocabs = cat_vocabs
        self.use_ris_cancel = use_ris_cancel
        self._proba_cache: dict[tuple[int, str], np.ndarray] = (
            shared_proba_cache if shared_proba_cache is not None else {}
        )
        self.name = name_override or (
            "bahn_vorhersage_xgb34" if use_ris_cancel else "bahn_vorhersage_xgb34_nocancel"
        )

    def _predict_pmf(
        self, feat_df: pd.DataFrame, cache_key: tuple[int, str] | None = None, chunk_size: int = 250_000
    ) -> np.ndarray:
        if cache_key is not None and cache_key in self._proba_cache:
            return self._proba_cache[cache_key]
        X = _encode_bv_categoricals(feat_df, self.cat_vocabs)
        n = len(X)
        probs = np.empty((n, BV_NUM_CLASSES), dtype=np.float32)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            probs[start:end] = self.clf.predict_proba(X.iloc[start:end])
        if cache_key is not None:
            self._proba_cache[cache_key] = probs
        return probs

    def predict_single_leg(self, df: pd.DataFrame, is_arrival: bool = True) -> PredictionBundle:
        pmf = self._predict_pmf(df, cache_key=(id(df), f"single_{int(is_arrival)}"))
        p_can = (
            df["is_canceled_ris"].to_numpy(dtype=np.float64)
            if self.use_ris_cancel
            else np.zeros(len(df), dtype=np.float64)
        )
        return PredictionBundle(
            p_cancel=p_can,
            pmf=pmf,
            offsets=BV_OFFSETS,
            center_shift=df["d_ris"].to_numpy(dtype=np.float64),
        )

    def predict_transfers(self, df: pd.DataFrame) -> tuple[PredictionBundle, PredictionBundle]:
        key_a = (id(df), "tr_A")
        key_b = (id(df), "tr_B")
        pmf_a = (
            self._proba_cache[key_a]
            if key_a in self._proba_cache
            else self._predict_pmf(extract_transfers_leg_bv_df(df, "A"), cache_key=key_a)
        )
        pmf_b = (
            self._proba_cache[key_b]
            if key_b in self._proba_cache
            else self._predict_pmf(extract_transfers_leg_bv_df(df, "B"), cache_key=key_b)
        )
        p_can_a = (
            df["is_canceled_ris_A"].to_numpy(dtype=np.float64)
            if self.use_ris_cancel
            else np.zeros(len(df), dtype=np.float64)
        )
        p_can_b = (
            df["is_canceled_ris_B"].to_numpy(dtype=np.float64)
            if self.use_ris_cancel
            else np.zeros(len(df), dtype=np.float64)
        )
        ba = PredictionBundle(
            p_cancel=p_can_a,
            pmf=pmf_a,
            offsets=BV_OFFSETS,
            center_shift=df["d_ris_A"].to_numpy(dtype=np.float64),
        )
        bb = PredictionBundle(
            p_cancel=p_can_b,
            pmf=pmf_b,
            offsets=BV_OFFSETS,
            center_shift=df["d_ris_B"].to_numpy(dtype=np.float64),
        )
        return ba, bb

    def predict_sample_routes(self, df: pd.DataFrame) -> tuple[PredictionBundle, PredictionBundle]:
        key_a = (id(df), "sr_arr")
        key_b = (id(df), "sr_dep")
        pmf_a = (
            self._proba_cache[key_a]
            if key_a in self._proba_cache
            else self._predict_pmf(extract_sample_routes_bv_df(df, is_arrival=True), cache_key=key_a)
        )
        pmf_b = (
            self._proba_cache[key_b]
            if key_b in self._proba_cache
            else self._predict_pmf(extract_sample_routes_bv_df(df, is_arrival=False), cache_key=key_b)
        )
        p_can_a = (
            df["is_arr_canceled_ris"].to_numpy(dtype=np.float64)
            if self.use_ris_cancel
            else np.zeros(len(df), dtype=np.float64)
        )
        p_can_b = (
            df["is_dep_canceled_ris"].to_numpy(dtype=np.float64)
            if self.use_ris_cancel
            else np.zeros(len(df), dtype=np.float64)
        )
        ba = PredictionBundle(
            p_cancel=p_can_a,
            pmf=pmf_a,
            offsets=BV_OFFSETS,
            center_shift=df["d_ris_arr"].to_numpy(dtype=np.float64),
        )
        bb = PredictionBundle(
            p_cancel=p_can_b,
            pmf=pmf_b,
            offsets=BV_OFFSETS,
            center_shift=df["d_ris_dep"].to_numpy(dtype=np.float64),
        )
        return ba, bb


# ---------------------------------------------------------------------------
# 7. Modular End-to-End Model Evaluation & Case-Study Generator
# ---------------------------------------------------------------------------


@dataclass
class EvalDatasets:
    snapshots_test: pd.DataFrame
    knockon_test: pd.DataFrame
    transfers_test: pd.DataFrame
    sample_routes_test: pd.DataFrame


def load_eval_datasets(con: duckdb.DuckDBPyConnection, snap_dir: Path | None = None) -> EvalDatasets:
    """Load all 4 held-out test datasets with causal features attached."""
    t0 = time.time()
    print("[eval] Loading held-out test splits (test, knockon, transfers, sample_routes)...", flush=True)
    sdir = Path(snap_dir) if snap_dir is not None else None
    test_df = load_snapshot_split_df(con, (sdir / "snapshots_test.parquet") if sdir else SNAPSHOTS_TEST, [CHG_11])
    ko_df = load_snapshot_split_df(con, (sdir / "knockon_slice_test.parquet") if sdir else KNOCKON_TEST, [CHG_11])
    tr_df = load_transfers_df(con, parquet_path=(sdir / "transfers_test.parquet") if sdir else TRANSFERS_TEST)
    sr_df = load_sample_routes_df(con, parquet_path=(sdir / "sample_routes_test.parquet") if sdir else SAMPLE_ROUTES_TEST)
    print(
        f"[eval] Loaded test={len(test_df):,}, knockon={len(ko_df):,}, transfers={len(tr_df):,}, "
        f"sample_routes={len(sr_df):,} in {time.time() - t0:.2f}s.",
        flush=True,
    )
    return EvalDatasets(
        snapshots_test=test_df,
        knockon_test=ko_df,
        transfers_test=tr_df,
        sample_routes_test=sr_df,
    )


def evaluate_model(
    predictor: SnapshotPredictor,
    datasets: EvalDatasets,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full Phase 2/3 evaluation suite for any SnapshotPredictor."""
    t0 = time.time()
    print(f"[score] Evaluating '{predictor.name}'...", flush=True)

    b_test = predictor.predict_single_leg(datasets.snapshots_test, is_arrival=True)
    m_test = evaluate_single_leg_predictions(datasets.snapshots_test, b_test, include_service_groups=True)

    b_ko = predictor.predict_single_leg(datasets.knockon_test, is_arrival=True)
    m_ko = evaluate_knockon_predictions(datasets.knockon_test, b_ko)

    ba_tr, bb_tr = predictor.predict_transfers(datasets.transfers_test)
    m_tr = evaluate_transfer_predictions(datasets.transfers_test, ba_tr, bb_tr)

    ba_sr, bb_sr = predictor.predict_sample_routes(datasets.sample_routes_test)
    sr_out = evaluate_sample_routes_predictions(datasets.sample_routes_test, ba_sr, bb_sr)

    elapsed = round(time.time() - t0, 2)
    print(
        f"[score] '{predictor.name}' done in {elapsed}s | "
        f"Test CRPS={m_test['overall']['crps_min']:.3f} MAE={m_test['overall']['mae_min']:.3f} | "
        f"KO CRPS={m_ko['overall']['crps_min']:.3f} | "
        f"Transfer Brier={m_tr['overall']['brier']:.4f} AUC={m_tr['overall']['roc_auc']:.4f} ECE={m_tr['overall']['ece_10bin']:.4f}",
        flush=True,
    )
    result = {
        "eval_seconds": elapsed,
        "snapshots_test": m_test,
        "knockon_slice_test": m_ko,
        "transfers_test": m_tr,
        "sample_routes_test": sr_out["metrics"],
    }
    return result, sr_out


def evaluate_predictions(
    predictor_or_datasets: SnapshotPredictor | EvalDatasets,
    datasets: EvalDatasets | None = None,
    *,
    test_bundle: PredictionBundle | None = None,
    knockon_bundle: PredictionBundle | None = None,
    transfer_bundles: tuple[PredictionBundle, PredictionBundle] | None = None,
    sample_route_bundles: tuple[PredictionBundle, PredictionBundle | None] | None = None,
    name: str = "custom_model",
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Modular Phase 3 evaluation API accepting either a SnapshotPredictor or precomputed PredictionBundles."""
    if datasets is not None and hasattr(predictor_or_datasets, "predict_single_leg"):
        return evaluate_model(predictor_or_datasets, datasets)  # type: ignore[arg-type]

    ds = predictor_or_datasets
    if not isinstance(ds, EvalDatasets):
        raise TypeError("Expected EvalDatasets or (SnapshotPredictor, EvalDatasets)")

    t0 = time.time()
    m_test = (
        evaluate_single_leg_predictions(ds.snapshots_test, test_bundle, include_service_groups=True)
        if test_bundle is not None
        else None
    )
    m_ko = (
        evaluate_knockon_predictions(ds.knockon_test, knockon_bundle)
        if knockon_bundle is not None
        else None
    )
    m_tr = (
        evaluate_transfer_predictions(ds.transfers_test, transfer_bundles[0], transfer_bundles[1])
        if transfer_bundles is not None
        else None
    )
    sr_out = (
        evaluate_sample_routes_predictions(
            ds.sample_routes_test, sample_route_bundles[0], sample_route_bundles[1]
        )
        if sample_route_bundles is not None
        else None
    )
    elapsed = round(time.time() - t0, 2)
    result = {
        "name": name,
        "eval_seconds": elapsed,
        "snapshots_test": m_test,
        "knockon_slice_test": m_ko,
        "transfers_test": m_tr,
        "sample_routes_test": sr_out["metrics"] if sr_out is not None else None,
    }
    return result, sr_out


def build_sample_route_case_studies(
    sr_df: pd.DataFrame,
    sr_outputs: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build concrete side-by-side case studies across key corridors comparing models vs Ground Truth."""
    models_to_show = [
        k
        for k in [
            "deterministic_timetable",
            "db_ris_live",
            "poc_eb_static",
            "poc_eb_live",
            "bahn_vorhersage_xgb34",
        ]
        if k in sr_outputs
    ]

    # Pick representative concrete itineraries:
    # 1. Schifferstadt -> Bondorf missed connection where RIS missed it (d_ris=0) & ideally a caught one too
    # 2. Frankfurt -> Stuttgart delayed run
    # 3. München -> Hamburg delayed run
    # 4. Berlin -> Köln delayed run
    selected_ids: list[str] = []
    # Multi-leg missed connection at h15 or h45 where leg 2 had d_obs_upstream > 0 but d_ris_arr == 0
    sb_legs = sr_df[sr_df["corridor_name"].str.startswith("Schifferstadt")].copy()
    missed_ids = sb_legs[
        (sb_legs["itinerary_missed_connection"] == 1)
        & (sb_legs["query_lead_min"] == 15)
        & (sb_legs["leg_idx"] == 2)
        & (sb_legs["d_obs_upstream"].fillna(0.0) >= 5.0)
        & (sb_legs["d_ris_arr"] == 0.0)
    ]["itinerary_id"].unique()
    if len(missed_ids) > 0:
        selected_ids.append(str(missed_ids[0]))

    caught_ids = sb_legs[
        (sb_legs["itinerary_missed_connection"] == 0)
        & (sb_legs["query_lead_min"] == 45)
    ]["itinerary_id"].unique()
    if len(caught_ids) > 0:
        selected_ids.append(str(caught_ids[0]))

    for prefix in [
        "Frankfurt (Main) Hbf -> Stuttgart Hbf",
        "München Hbf -> Hamburg Hbf",
        "Berlin Hbf -> Köln Hbf",
        "Mannheim Hbf -> Heilbronn Hbf",
        "Ulm Hbf -> Augsburg Hbf",
        "Offenburg -> Freiburg",
    ]:
        sub = sr_df[
            sr_df["corridor_name"].str.startswith(prefix)
            & (sr_df["itinerary_any_canceled"] == 0)
            & (sr_df["y_arr_delay_min"].fillna(0.0) >= 5.0)
        ]
        if len(sub) == 0:
            sub = sr_df[sr_df["corridor_name"].str.startswith(prefix) & (sr_df["itinerary_any_canceled"] == 0)]
        if len(sub) > 0:
            # Prefer h45 or h15
            h_pref = sub[sub["query_lead_min"].isin([15, 45])]
            chosen = h_pref.iloc[0]["itinerary_id"] if len(h_pref) > 0 else sub.iloc[0]["itinerary_id"]
            selected_ids.append(str(chosen))

    cases: list[dict[str, Any]] = []
    for itin_id in selected_ids:
        mask = sr_df["itinerary_id"] == itin_id
        leg_indices = np.where(mask)[0]
        first_row = sr_df.iloc[leg_indices[0]]
        last_row = sr_df.iloc[leg_indices[-1]]

        legs_detail = []
        for idx in leg_indices:
            r = sr_df.iloc[idx]
            act_arr_d = None if pd.isna(r["y_arr_delay_min"]) else round(float(r["y_arr_delay_min"]), 1)
            leg_models = {}
            for m in models_to_show:
                arr_s = sr_outputs[m]["arr_summ"]
                leg_models[m] = {
                    "pred_arr_delay_min": round(float(arr_s["mean"][idx]), 2),
                    "q90_arr_delay_min": round(float(arr_s["q90"][idx]), 2),
                    "p_transfer_catch": (
                        round(float(sr_outputs[m]["p_leg_catch"][idx]), 4)
                        if pd.notna(r["transfer_sched_buf_min"])
                        else None
                    ),
                }
            legs_detail.append(
                {
                    "leg_idx": int(r["leg_idx"]),
                    "from": str(r["from_station_key"]),
                    "to": str(r["to_station_key"]),
                    "train": f"{r['train_type']} {r['line_number'] or r['train_number']}".strip(),
                    "t_sched_dep_utc": str(r["t_sched_dep_utc"]),
                    "t_sched_arr_utc": str(r["t_sched_arr_utc"]),
                    "d_ris_arr": round(float(r["d_ris_arr"]), 1),
                    "d_obs_upstream": None if pd.isna(r["d_obs_upstream"]) else round(float(r["d_obs_upstream"]), 1),
                    "actual_arr_delay_min": act_arr_d,
                    "y_arr_canceled": int(r["y_arr_canceled"]),
                    "transfer_sched_buf_min": None if pd.isna(r["transfer_sched_buf_min"]) else round(float(r["transfer_sched_buf_min"]), 1),
                    "transfer_caught_actual": None if pd.isna(r["transfer_caught"]) else int(r["transfer_caught"]),
                    "models": leg_models,
                }
            )

        itin_models = {}
        for m in models_to_show:
            idf = sr_outputs[m]["per_itinerary"]
            row_m = idf[idf["itinerary_id"] == itin_id].iloc[0]
            itin_models[m] = {
                "pred_dur_min": round(float(row_m["pred_dur_min"]), 2),
                "pred_q90_dur_min": round(float(row_m["pred_q90_dur_min"]), 2),
                "p_missed_connection": round(float(row_m["missed_conn_pred"]), 4),
            }

        cases.append(
            {
                "itinerary_id": itin_id,
                "corridor_name": str(first_row["corridor_name"]),
                "service_date": str(first_row["service_date"]),
                "query_t_now_utc": str(first_row["query_t_now_utc"]),
                "query_lead_min": int(first_row["query_lead_min"]),
                "n_legs": int(first_row["n_legs"]),
                "sched_dur_min": round(float(last_row["itinerary_sched_dur_min"]), 1),
                "actual_dur_min": None if pd.isna(last_row["itinerary_actual_dur_min"]) else round(float(last_row["itinerary_actual_dur_min"]), 1),
                "missed_connection_actual": int(last_row["itinerary_missed_connection"]),
                "any_canceled_actual": int(last_row["itinerary_any_canceled"]),
                "itinerary_models": itin_models,
                "legs": legs_detail,
            }
        )
    return cases


def format_leaderboard_markdown(results: dict[str, Any]) -> str:
    """Format a compact, readable summary table for stdout logging."""
    models = results["models"]
    lines = [
        "\n=== PHASE 2 APPLES-TO-APPLES BENCHMARK LEADERBOARD ===",
        f"{'Model':<32} | {'CRPS':>6} | {'MAE':>6} | {'Br>6':>7} | {'Br>15':>7} | {'BrCan':>7} | {'Cov<=Q90':>8} | {'Cov80%':>6} | {'KO CRPS':>7} | {'TrBrier':>7} | {'TrAUC':>6} | {'TrECE':>6}",
        "-" * 126,
    ]
    for name, m in models.items():
        ov = m["snapshots_test"]["overall"]
        ko = m["knockon_slice_test"]["overall"]
        tr = m["transfers_test"]["overall"]
        lines.append(
            f"{name:<32} | {ov['crps_min']:>6.3f} | {ov['mae_min']:>6.3f} | {ov['brier_gt6']:>7.5f} | "
            f"{ov['brier_gt15']:>7.5f} | {ov['brier_cancel']:>7.5f} | {ov['cov_le_q90']:>8.4f} | "
            f"{ov['cov_q10_q90']:>6.4f} | {ko['crps_min']:>7.3f} | {tr['brier']:>7.5f} | {tr['roc_auc']:>6.4f} | {tr['ece_10bin']:>6.4f}"
        )
    return "\n".join(lines)


def format_case_studies_markdown(results: dict[str, Any]) -> str:
    """Format concrete side-by-side sample-route case studies for stdout logging."""
    cases = results.get("sample_route_case_studies", [])
    if not cases:
        return ""
    lines = ["\n=== SAMPLE ROUTE CASE STUDIES (Side-by-Side vs Ground Truth) ==="]
    for c in cases:
        act_dur = "MISSED/CAN" if c["actual_dur_min"] is None else f"{c['actual_dur_min']:.1f}m"
        miss_lbl = "MISSED" if c["missed_connection_actual"] == 1 else "CAUGHT"
        lines.append(
            f"\n[{c['itinerary_id']}] {c['corridor_name']} | date={c['service_date']} lead={c['query_lead_min']}m | "
            f"sched={c['sched_dur_min']:.1f}m actual={act_dur} ({miss_lbl})"
        )
        im = c["itinerary_models"]
        model_order = [
            ("deterministic_timetable", "Det"),
            ("db_ris_live", "RIS"),
            ("poc_eb_static", "POC-Static"),
            ("poc_eb_live", "POC-Live"),
            ("bahn_vorhersage_xgb34", "BV-XGB34"),
        ]
        parts = []
        for mk, lbl in model_order:
            if mk in im:
                m = im[mk]
                parts.append(
                    f"{lbl}={m['pred_dur_min']:.1f}m(q90={m['pred_q90_dur_min']:.1f}m,miss={100*m['p_missed_connection']:.1f}%)"
                )
        lines.append("  E2E: " + " | ".join(parts))
        for leg in c["legs"]:
            act_a = "CAN" if leg["y_arr_canceled"] else f"{leg['actual_arr_delay_min']:+.1f}m"
            up = "None" if leg["d_obs_upstream"] is None else f"{leg['d_obs_upstream']:+.1f}m"
            tr = ""
            if leg["transfer_sched_buf_min"] is not None:
                tc = "CAUGHT" if leg["transfer_caught_actual"] == 1 else "MISSED"
                tr = f" | tr_buf={leg['transfer_sched_buf_min']:.1f}m actual={tc}"
            lines.append(
                f"  Leg {leg['leg_idx']} ({leg['train']} {leg['from']} -> {leg['to']}): "
                f"d_ris={leg['d_ris_arr']:+.1f}m d_up={up} actual={act_a}{tr}"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 8. Built-in Self-Test & Main Entrypoint
# ---------------------------------------------------------------------------


def run_self_tests() -> None:
    """Verify CRPS (point/PMF/Gaussian/EDF), quantiles, transfer convolution, ECE, AUC, and evaluate_predictions."""
    # 1. Deterministic CRPS == MAE
    y = np.array([0.0, 5.0, 12.0])
    b_det = PredictionBundle(point_delay=np.array([2.0, 5.0, 0.0]), p_cancel=np.zeros(3))
    s_det = compute_bundle_summaries(b_det)
    crps_det = compute_crps_vector(b_det, y, s_det["spread"])
    assert np.allclose(crps_det, np.array([2.0, 0.0, 12.0])), crps_det

    # 2. Point-mass discrete PMF CRPS == deterministic CRPS
    centers = np.array([-1.0, 0.0, 2.0, 5.0])
    pmf = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [0, 1, 0, 0]], dtype=np.float64)
    b_pmf = PredictionBundle(pmf=pmf, centers=centers, p_cancel=np.zeros(3))
    s_pmf = compute_bundle_summaries(b_pmf)
    crps_pmf = compute_crps_vector(b_pmf, y, s_pmf["spread"])
    assert np.allclose(crps_pmf, crps_det), (crps_pmf, crps_det)

    # 3. Shifted centers (Bahn-Vorhersage style) CRPS invariance
    pmf2 = np.array([[0.5, 0.5, 0.0], [0.25, 0.5, 0.25]])
    b_shift = PredictionBundle(
        pmf=pmf2, offsets=np.array([-1.0, 0.0, 1.0]), center_shift=np.array([10.0, 4.0]), p_cancel=np.zeros(2)
    )
    b_fixed = PredictionBundle(pmf=pmf2[:1], centers=np.array([9.0, 10.0, 11.0]), p_cancel=np.zeros(1))
    s_shift = compute_bundle_summaries(b_shift)
    s_fixed = compute_bundle_summaries(b_fixed)
    c_shift = compute_crps_vector(b_shift, np.array([10.0, 4.0]), s_shift["spread"])
    c_fixed = compute_crps_vector(b_fixed, np.array([10.0]), s_fixed["spread"])
    assert np.isclose(c_shift[0], c_fixed[0]), (c_shift[0], c_fixed[0])

    # 4. Continuous Gaussian CRPS vs fine-grid discrete PMF & Gaussian-vs-Gaussian transfer convolution
    mu_g = np.array([3.0, 10.0])
    sig_g = np.array([2.5, 4.0])
    y_g = np.array([4.0, 10.0])
    b_g = PredictionBundle(gaussian_mu=mu_g, gaussian_sigma=sig_g, p_cancel=np.zeros(2))
    s_g = compute_bundle_summaries(b_g)
    c_g = compute_crps_vector(b_g, y_g, s_g["spread"])
    grid = np.linspace(-30.0, 50.0, 4001)
    dx = grid[1] - grid[0]
    pmf_fine = np.exp(-0.5 * ((grid[None, :] - mu_g[:, None]) / sig_g[:, None]) ** 2)
    pmf_fine /= pmf_fine.sum(axis=1, keepdims=True)
    b_fine = PredictionBundle(pmf=pmf_fine, centers=grid, p_cancel=np.zeros(2))
    s_fine = compute_bundle_summaries(b_fine)
    c_fine = compute_crps_vector(b_fine, y_g, s_fine["spread"])
    assert np.allclose(c_g, c_fine, atol=5e-4), (c_g, c_fine, dx)
    pc_gg = compute_transfer_catch_probs(
        PredictionBundle(gaussian_mu=np.array([4.0]), gaussian_sigma=np.array([3.0]), p_cancel=np.array([0.0])),
        PredictionBundle(gaussian_mu=np.array([2.0]), gaussian_sigma=np.array([4.0]), p_cancel=np.array([0.0])),
        np.array([8.0]),
        np.array([6.0]),
    )
    # buf + mu_b - mu_a - min_tr = 8 + 2 - 4 - 6 = 0 => Phi(0 / 5) = 0.5
    assert np.isclose(pc_gg[0], 0.5), pc_gg

    # 5. Empirical EDF (samples) CRPS exactness vs brute force O(M^2) & transfer convolution
    samp = np.array([[1.0, 4.0, 2.0, 10.0], [0.0, 0.0, 5.0, 5.0]])
    b_samp = PredictionBundle(samples=samp, p_cancel=np.zeros(2))
    s_samp = compute_bundle_summaries(b_samp)
    c_samp = compute_crps_vector(b_samp, np.array([3.0, 2.0]), s_samp["spread"])
    for r_i, y_val in enumerate([3.0, 2.0]):
        arr = samp[r_i]
        brute = np.mean(np.abs(arr - y_val)) - 0.5 * np.mean(np.abs(arr[:, None] - arr[None, :]))
        assert np.isclose(c_samp[r_i], brute), (c_samp[r_i], brute)
    pc_ss = compute_transfer_catch_probs(
        PredictionBundle(samples=np.array([[0.0, 10.0]]), p_cancel=np.array([0.1])),
        PredictionBundle(samples=np.array([[0.0, 5.0]]), p_cancel=np.array([0.2])),
        np.array([10.0]),
        np.array([6.0]),
    )
    # 2 of 4 pairs satisfy db - da >= -4; survive = 0.9*0.8 = 0.72 -> 0.5 * 0.72 = 0.36
    assert np.isclose(pc_ss[0], 0.36), pc_ss

    # 6. Independent PMF transfer convolution exactness
    ba = PredictionBundle(pmf=np.array([[0.7, 0.3]]), centers=np.array([0.0, 10.0]), p_cancel=np.array([0.1]))
    bb = PredictionBundle(pmf=np.array([[0.6, 0.4]]), centers=np.array([0.0, 5.0]), p_cancel=np.array([0.2]))
    pc = compute_transfer_catch_probs(ba, bb, np.array([10.0]), np.array([6.0]))
    assert np.isclose(pc[0], 0.504), pc

    # 7. Modular evaluate_predictions API on synthetic EvalDatasets
    syn_df = pd.DataFrame({
        "y_canceled": [0, 0, 1],
        "y_delay_min": [2.0, 10.0, np.nan],
        "horizon_bucket": ["15m", "45m", "90m"],
        "train_cat": ["ICE", "RE", "S"],
        "n_conflict_fv_late": [1, 2, 0],
        "max_conflict_fv_delay": [12.0, 25.0, 0.0],
    })
    syn_tr = pd.DataFrame({
        "caught": [1, 0],
        "horizon_bucket": ["15m", "45m"],
        "sched_buffer_min": [12.0, 7.0],
        "min_transfer_min": [6.0, 6.0],
    })
    syn_sr = pd.DataFrame({
        "itinerary_id": ["it0", "it0", "it1"],
        "corridor_name": ["A -> B", "A -> B", "C -> D"],
        "n_legs": [2, 2, 1],
        "transfer_sched_buf_min": [10.0, np.nan, np.nan],
        "itinerary_sched_dur_min": [60.0, 60.0, 30.0],
        "itinerary_actual_dur_min": [65.0, 65.0, 32.0],
        "itinerary_missed_connection": [0, 0, 0],
        "itinerary_any_canceled": [0, 0, 0],
    })
    syn_ds = EvalDatasets(snapshots_test=syn_df, knockon_test=syn_df, transfers_test=syn_tr, sample_routes_test=syn_sr)
    syn_res, _ = evaluate_predictions(
        syn_ds,
        test_bundle=PredictionBundle(gaussian_mu=np.array([2.0, 8.0, 0.0]), gaussian_sigma=np.array([2.0, 3.0, 2.0]), p_cancel=np.array([0.01, 0.02, 0.5])),
        knockon_bundle=PredictionBundle(point_delay=np.array([2.0, 8.0, 0.0]), p_cancel=np.zeros(3)),
        transfer_bundles=(
            PredictionBundle(gaussian_mu=np.array([2.0, 5.0]), gaussian_sigma=np.array([2.0, 2.0]), p_cancel=np.zeros(2)),
            PredictionBundle(gaussian_mu=np.array([1.0, 1.0]), gaussian_sigma=np.array([2.0, 2.0]), p_cancel=np.zeros(2)),
        ),
        sample_route_bundles=(
            PredictionBundle(point_delay=np.array([2.0, 5.0, 2.0]), p_cancel=np.zeros(3)),
            PredictionBundle(point_delay=np.array([0.0, 1.0, 0.0]), p_cancel=np.zeros(3)),
        ),
        name="synthetic_phase3",
    )
    assert syn_res["snapshots_test"]["overall"]["n_total"] == 3
    assert syn_res["sample_routes_test"]["n_itineraries"] == 2

    # 8. ECE & AUC edge cases
    assert np.isclose(ece_10bin(np.array([1, 0]), np.array([1.0, 0.0])), 0.0)
    assert np.isclose(roc_auc_score_fast(np.array([0, 0, 1, 1]), np.array([0.1, 0.1, 0.9, 0.9])), 1.0)
    assert np.isclose(roc_auc_score_fast(np.array([0, 1]), np.array([0.5, 0.5])), 0.5)
    print("[self-test] All unit assertions passed!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-retrain", action="store_true", help="Rebuild causal context & retrain POC EB + XGB34.")
    parser.add_argument("--skip-xgb", action="store_true", help="Skip Bahn-Vorhersage XGBoost baseline (fast mode).")
    parser.add_argument("--audit-disk-poc", action="store_true", help="Also score on-disk delay_model.json for leakage audit.")
    parser.add_argument("--self-test", action="store_true", help="Run metric/convolution unit tests and exit.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSON)
    args = parser.parse_args()

    if args.self_test:
        run_self_tests()
        return

    run_self_tests()
    t_start = time.time()
    con = duckdb.connect()

    print("[1/5] Verifying strict causal integrity across all 6 snapshot datasets...", flush=True)
    causal_audit = assert_causal_integrity(con)
    print(f"      Causal assertions passed in {causal_audit['elapsed_s']}s.", flush=True)

    print("[2/5] Preparing causal static ride geometry & <= Nov 18 models...", flush=True)
    build_or_load_causal_context(con, force_rebuild=args.force_retrain)
    poc_eb_causal = build_causal_poc_eb(con, force_retrain=args.force_retrain)

    predictors: list[SnapshotPredictor] = [
        DeterministicPredictor(),
        DbRisLivePredictor(),
        PocEbPredictor(poc_eb_causal, live=False, name_override="poc_eb_static"),
        PocEbPredictor(poc_eb_causal, live=True, name_override="poc_eb_live"),
    ]

    xgb_meta: dict[str, Any] | None = None
    if not args.skip_xgb:
        clf, cat_vocabs, xgb_meta = train_or_load_bv_xgb(con, force_retrain=args.force_retrain)
        bv_proba_cache: dict[tuple[int, str], np.ndarray] = {}
        predictors.append(
            BahnVorhersageXgbPredictor(clf, cat_vocabs, use_ris_cancel=True, shared_proba_cache=bv_proba_cache)
        )
        predictors.append(
            BahnVorhersageXgbPredictor(clf, cat_vocabs, use_ris_cancel=False, shared_proba_cache=bv_proba_cache)
        )

    if args.audit_disk_poc and DISK_DELAY_MODEL_JSON.exists():
        with DISK_DELAY_MODEL_JSON.open("r", encoding="utf-8") as f:
            disk_poc = json.load(f)
        predictors.append(PocEbPredictor(disk_poc, live=True, name_override="audit_disk_poc_eb_live_NONCAUSAL"))

    print("[3/5] Loading held-out test datasets...", flush=True)
    datasets = load_eval_datasets(con)

    print("[4/5] Running apples-to-apples benchmark across all models...", flush=True)
    models_out: dict[str, Any] = {}
    sr_outputs: dict[str, dict[str, Any]] = {}
    for pred in predictors:
        m_res, sr_out = evaluate_model(pred, datasets)
        models_out[pred.name] = m_res
        sr_outputs[pred.name] = sr_out

    print("[5/5] Building concrete sample-route case studies & saving JSON...", flush=True)
    case_studies = build_sample_route_case_studies(datasets.sample_routes_test, sr_outputs)

    payload = {
        "meta": {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_runtime_seconds": round(time.time() - t_start, 2),
            "causal_audit": causal_audit,
            "glitch_clip_range_min": [GLITCH_CLIP_MIN, GLITCH_CLIP_MAX],
            "p90_definitions": {
                "cov_le_q90": "One-sided upper coverage P(y <= q90), ideal = 0.90",
                "cov_q10_q90": "Central 80% interval P(q10 <= y <= q90), ideal = 0.80",
                "cov_q05_q95": "Central 90% interval P(q05 <= y <= q95), ideal = 0.90",
            },
            "poc_eb_causal_info": poc_eb_causal["meta"],
            "disk_delay_model_note": (
                "data/processed/delay_model.json on disk was fit on full Nov 1-30 2026 "
                "(12,996,299 events incl. Nov 24-30 test week). To enforce strict zero-leakage, "
                "poc_eb_static and poc_eb_live are refit with identical train_delay_model.py "
                "shrinkage strictly on 2026-10-01 .. 2026-11-18."
            ),
            "bv_xgb34_info": {k: v for k, v in xgb_meta.items() if k != "cat_vocabs"} if xgb_meta else None,
        },
        "models": models_out,
        "sample_route_case_studies": case_studies,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(format_leaderboard_markdown(payload), flush=True)
    print(format_case_studies_markdown(payload), flush=True)
    print(f"\n[done] Saved Phase 2 benchmark results -> {args.output} ({round(time.time() - t_start, 2)}s)", flush=True)


if __name__ == "__main__":
    main()
