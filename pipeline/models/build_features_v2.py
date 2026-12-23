"""Overnight Phase A Step 2: Causal Feature Store v2 Builder.

Builds compact float32/int16/int8 causal feature tables under ``data/processed/features_v2/``
with exact 1:1 row alignment to ``snapshots_train_v2.parquet`` and the 5 unchanged frozen
held-out evaluation Parquets:
  - snapshots_train_v2.parquet       -> features_train_v2.parquet
  - snapshots_val.parquet            -> features_val.parquet
  - snapshots_test.parquet           -> features_test.parquet
  - knockon_slice_test.parquet       -> features_knockon_slice_test.parquet
  - transfers_test.parquet           -> features_transfers_test.parquet   (_A and _B leg features)
  - sample_routes_test.parquet       -> features_sample_routes_test.parquet (_arr and _dep leg features)
  - feature_manifest_v2.json         -> tier1_cols, tier2_cols, all_cols, nullable_cols, vocabularies, audit

Zero-Leakage Guarantees:
  - Train-only categorical vocabularies & EB priors/recovery slopes (2026-07-01..2026-11-18).
  - IRIS <m> causes from iris_causes_2026_10.parquet + iris_causes_2026_11.parquet with
    case-insensitive normalized m_cat, strictly filtered to snapshot_ts <= t_now_utc AND m_ts_utc <= t_now_utc.
  - Trajectory, hub/line/corridor shock, and FV conflict margins strictly filtered to <= t_now_utc - 90s.
  - Umlauf turnarounds inferred strictly from planned schedules & <= 2026-11-18 owner priors;
    live incoming-leg state strictly filtered to <= t_now_utc - 90s (obs) / <= t_now_utc (RIS).
  - DWD weather strictly joined on weather_ts_utc = date_trunc('hour', t_now_utc) <= t_now_utc.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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

ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT / "data" / "raw"
HF_DIR = RAW_DIR / "hf"
PROC_DIR = ROOT / "data" / "processed"
SNAP_V1_DIR = PROC_DIR / "snapshots"
SNAP_V2_DIR = PROC_DIR / "snapshots_v2"
BENCH_DIR = PROC_DIR / "benchmarks"
FEAT_V2_DIR = PROC_DIR / "features_v2"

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

IRIS_CAUSES_10 = PROC_DIR / "iris_causes_2026_10.parquet"
IRIS_CAUSES_11 = PROC_DIR / "iris_causes_2026_11.parquet"
CORRIDOR_TOPO = PROC_DIR / "corridor_topology.parquet"
DWD_WEATHER = PROC_DIR / "dwd_weather.parquet"

POC_EB_V2_JSON = BENCH_DIR / "poc_eb_causal_v2.json"

SNAPSHOT_PATHS = {
    "train": SNAP_V2_DIR / "snapshots_train_v2.parquet",
    "val": SNAP_V1_DIR / "snapshots_val.parquet",
    "test": SNAP_V1_DIR / "snapshots_test.parquet",
    "knockon_slice_test": SNAP_V1_DIR / "knockon_slice_test.parquet",
    "transfers_test": SNAP_V1_DIR / "transfers_test.parquet",
    "sample_routes_test": SNAP_V1_DIR / "sample_routes_test.parquet",
}

OUTPUT_PATHS = {
    "train": FEAT_V2_DIR / "features_train_v2.parquet",
    "val": FEAT_V2_DIR / "features_val.parquet",
    "test": FEAT_V2_DIR / "features_test.parquet",
    "knockon_slice_test": FEAT_V2_DIR / "features_knockon_slice_test.parquet",
    "transfers_test": FEAT_V2_DIR / "features_transfers_test.parquet",
    "sample_routes_test": FEAT_V2_DIR / "features_sample_routes_test.parquet",
}

EXPECTED_EVAL_COUNTS = {
    "val": 1_446_136,
    "test": 2_048_458,
    "knockon_slice_test": 1_267_903,
    "transfers_test": 305_341,
    "sample_routes_test": 600,
}

MIN_FREE_BYTES = 25 * 1024**3  # >= 25 GiB required

CAT_VOCAB = ["__UNK__", "ICE", "IC", "RE", "RB", "S"]

IRIS_CONST_CODES = ("'31'",)
IRIS_POLICE_MED_CODES = ("'2'", "'3'", "'7'", "'8'", "'9'", "'25'", "'67'", "'99'")
IRIS_TECH_VEHICLE_CODES = (
    "'5'", "'17'", "'36'", "'37'", "'44'", "'49'", "'51'", "'61'", "'62'", "'63'",
    "'73'", "'74'", "'77'", "'82'", "'83'", "'84'", "'85'", "'91'", "'93'", "'95'", "'96'", "'97'",
)
IRIS_TURNAROUND_CODES = ("'48'",)
IRIS_WAIT_CONN_CODES = ("'21'", "'24'")
IRIS_WEATHER_CODES = ("'11'", "'12'", "'13'", "'68'", "'69'")
IRIS_INFRA_CODES = (
    "'1'", "'10'", "'14'", "'15'", "'18'", "'22'", "'26'", "'28'", "'30'", "'32'", "'33'",
    "'34'", "'35'", "'38'", "'40'", "'41'", "'42'", "'43'", "'45'", "'47'", "'50'", "'54'",
    "'55'", "'57'", "'58'", "'64'", "'78'", "'80'", "'88'", "'90'", "'92'",
)
IRIS_CANCEL_SIGNAL_CODES = ("'35'", "'37'", "'49'", "'50'", "'78'")
IRIS_DECAY_TAU_MIN = 90.0

TIER1_COLS: list[str] = [
    # --- v1 Tier 1 (77 cols) ---
    "d_ris",
    "d_obs_upstream",
    "d_obs_arr_last",
    "d_obs_dep_last",
    "v_delay",
    "dwell_recovery_min",
    "h_arr_min",
    "log1p_h_arr_min",
    "sqrt_h_arr_min",
    "ris_age_min",
    "obs_age_min",
    "has_ris_snapshot",
    "has_obs_upstream",
    "is_platform_changed",
    "is_canceled_ris",
    "hub_late_rate_at_tnow",
    "elapsed_stops",
    "stops_remaining",
    "stop_seq",
    "frac_done",
    "tod_sin",
    "tod_cos",
    "is_weekend",
    "lat",
    "lon",
    "hist_sep_mean_delay",
    "hist_sep_gt6_rate",
    "hist_sep_cancel_rate",
    "dist_km",
    "bearing",
    "dwell_sched_min",
    "is_regional",
    "cat_idx",
    "owner_idx",
    "tod_bucket",
    "eb_mean_delay",
    "eb_std_delay",
    "eb_p_gt6",
    "eb_p_gt15",
    "eb_p_cancel",
    "eb_p_b0",
    "eb_p_b1_2",
    "eb_p_b3_6",
    "eb_p_b6_13",
    "eb_p_b13_35",
    "eb_p_b35p",
    "ris_minus_eb",
    "has_iris_feed",
    "iris_n_causes_ride",
    "iris_has_d_code",
    "iris_has_q_code",
    "iris_has_h_code",
    "iris_has_cancel_code",
    "iris_latest_age_min",
    "iris_hub_active_causes_60m",
    "iris_hub_active_causes_120m",
    "iris_ride_infra",
    "iris_ride_construction",
    "iris_ride_police_med",
    "iris_ride_tech_vehicle",
    "iris_ride_turnaround",
    "iris_ride_wait_conn",
    "iris_ride_weather",
    "iris_ride_infra_decay",
    "iris_ride_construction_decay",
    "iris_ride_police_med_decay",
    "iris_ride_tech_vehicle_decay",
    "iris_ride_turnaround_decay",
    "iris_ride_wait_conn_decay",
    "iris_ride_weather_decay",
    "iris_hub_infra_cnt",
    "iris_hub_construction_cnt",
    "iris_hub_police_med_cnt",
    "iris_hub_tech_vehicle_cnt",
    "iris_hub_turnaround_cnt",
    "iris_hub_wait_conn_cnt",
    "iris_hub_weather_cnt",
    # --- v2 Tier 1 additions (24 cols) ---
    "d_obs_origin",
    "d_obs_max_so_far",
    "d_obs_min_so_far",
    "d_obs_delta_3stops",
    "n_stops_gained_delay",
    "frac_stops_late",
    "rem_recovery_capacity",
    "h_arr_log1p",
    "h_arr_clamped_210",
    "h_over_210",
    "iris_ride_stoerung",
    "iris_ride_streik",
    "iris_ride_info",
    "iris_ride_stoerung_decay",
    "iris_hub_stoerung_cnt",
    "iris_hub_info_cnt",
    "hub_late_15m",
    "hub_late_60m",
    "hub_late_180m",
    "hub_shock_trend",
    "hub_p90_delay_60m",
    "hub_cancel_rate_60m",
    "line_cancel_rate_60m",
    "corridor_late_60m",
]

TIER2_COLS: list[str] = [
    # --- v1 Tier 2 (36 cols) ---
    "umlauf_matched",
    "umlauf_score",
    "umlauf_dwell_min",
    "umlauf_d_obs",
    "umlauf_d_ris",
    "umlauf_is_canceled_ris",
    "umlauf_inherited_lb",
    "umlauf_short_turn_risk",
    "seg_tracks",
    "seg_single_track",
    "seg_has_passing_loop",
    "seg_has_nonstop_overtaking",
    "seg_is_nbs",
    "seg_has_mixed_traffic",
    "seg_sched_reserve_min",
    "seg_sched_reserve_pct",
    "seg_haversine_km",
    "seg_maxspeed",
    "hub_in_deg",
    "hub_out_deg",
    "hub_n_platforms",
    "hub_has_sbahn_and_fv",
    "rem_reserve_est",
    "n_conflict_fv_late",
    "max_conflict_fv_delay",
    "knockon_upstream_ice_late",
    "overtake_vulnerability",
    "has_weather",
    "wx_temp_c",
    "wx_wind_gust_kmh",
    "wx_wind_speed_kmh",
    "wx_precip_mm",
    "wx_snow_flag",
    "wx_storm_nbs_risk",
    "wx_switch_freeze_risk",
    "wx_heat_rail_risk",
    # --- v2 Tier 2 additions (3 cols) ---
    "fv_conflict_eta_margin",
    "umlauf_v_delay",
    "umlauf_pred_overrun_min",
]

ALL_COLS: list[str] = TIER1_COLS + TIER2_COLS

INT8_COLS = frozenset({
    "has_ris_snapshot",
    "has_obs_upstream",
    "is_platform_changed",
    "is_canceled_ris",
    "is_weekend",
    "is_regional",
    "cat_idx",
    "tod_bucket",
    "has_iris_feed",
    "iris_has_d_code",
    "iris_has_q_code",
    "iris_has_h_code",
    "iris_has_cancel_code",
    "iris_ride_infra",
    "iris_ride_construction",
    "iris_ride_police_med",
    "iris_ride_tech_vehicle",
    "iris_ride_turnaround",
    "iris_ride_wait_conn",
    "iris_ride_weather",
    "iris_ride_stoerung",
    "iris_ride_streik",
    "iris_ride_info",
    "umlauf_matched",
    "umlauf_is_canceled_ris",
    "seg_single_track",
    "seg_has_passing_loop",
    "seg_has_nonstop_overtaking",
    "seg_is_nbs",
    "seg_has_mixed_traffic",
    "hub_has_sbahn_and_fv",
    "knockon_upstream_ice_late",
    "has_weather",
    "wx_snow_flag",
})

INT16_COLS = frozenset({
    "elapsed_stops",
    "stops_remaining",
    "stop_seq",
    "owner_idx",
    "iris_n_causes_ride",
    "iris_hub_active_causes_60m",
    "iris_hub_active_causes_120m",
    "iris_hub_infra_cnt",
    "iris_hub_construction_cnt",
    "iris_hub_police_med_cnt",
    "iris_hub_tech_vehicle_cnt",
    "iris_hub_turnaround_cnt",
    "iris_hub_wait_conn_cnt",
    "iris_hub_weather_cnt",
    "iris_hub_stoerung_cnt",
    "iris_hub_info_cnt",
    "n_stops_gained_delay",
    "hub_in_deg",
    "hub_out_deg",
    "hub_n_platforms",
    "n_conflict_fv_late",
})

NULLABLE_COLS = frozenset({
    "d_obs_upstream",
    "d_obs_arr_last",
    "d_obs_dep_last",
    "dwell_recovery_min",
    "ris_age_min",
    "obs_age_min",
    "iris_latest_age_min",
    "d_obs_origin",
    "d_obs_max_so_far",
    "d_obs_min_so_far",
    "d_obs_delta_3stops",
    "frac_stops_late",
    "hub_late_15m",
    "hub_late_60m",
    "hub_late_180m",
    "hub_shock_trend",
    "hub_p90_delay_60m",
    "hub_cancel_rate_60m",
    "line_cancel_rate_60m",
    "corridor_late_60m",
    "umlauf_d_obs",
    "umlauf_v_delay",
    "umlauf_pred_overrun_min",
    "fv_conflict_eta_margin",
    "wx_temp_c",
    "wx_wind_gust_kmh",
    "wx_wind_speed_kmh",
    "wx_precip_mm",
})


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


def tod_sql(col: str) -> str:
    return f"""
    CASE
        WHEN EXTRACT(HOUR FROM {col}) < 6 THEN 0
        WHEN EXTRACT(HOUR FROM {col}) < 10 THEN 1
        WHEN EXTRACT(HOUR FROM {col}) < 15 THEN 2
        WHEN EXTRACT(HOUR FROM {col}) < 20 THEN 3
        ELSE 4
    END
    """


def check_disk_budget(min_free_bytes: int = MIN_FREE_BYTES) -> float:
    free = shutil.disk_usage(ROOT).free
    if free < min_free_bytes:
        raise RuntimeError(f"Free disk {free / 1024**3:.2f} GiB < {min_free_bytes / 1024**3:.2f} GiB")
    return free / 1024**3


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * 6371.0 * math.asin(math.sqrt(min(1.0, a)))


# ---------------------------------------------------------------------------
# Stage 0: Reference Tables, Static Geometry, Umlauf Chains, IRIS & Weather
# ---------------------------------------------------------------------------


def build_reference_tables_v2(
    con: duckdb.DuckDBPyConnection,
    tmp_dir: Path,
    eb_model: dict[str, Any],
) -> dict[str, Any]:
    """Register stations, weather, topology, <=Nov18 owners, planned ride geometry/umlauf, and normalized IRIS."""
    t0 = time.time()
    print("[init] Building v2 station, weather, topology, geometry, Umlauf & IRIS tables...", flush=True)

    # 1. Weather hubs
    wx_hubs = con.execute(f"SELECT DISTINCT node_id, hub_lat, hub_lon FROM '{DWD_WEATHER}'").fetchall()
    assert len(wx_hubs) >= 30, f"Expected >=30 weather hubs, found {len(wx_hubs)}"

    def nearest_wx(lat: float | None, lon: float | None) -> str:
        if lat is None or lon is None or math.isnan(lat) or math.isnan(lon):
            return "frankfurt"
        best_id = "frankfurt"
        best_d = float("inf")
        for nid, hlat, hlon in wx_hubs:
            d = haversine_km(lat, lon, float(hlat), float(hlon))
            if d < best_d:
                best_d = d
                best_id = str(nid)
        return best_id

    # 2. EVA coordinates & station_key mapping across Jul-Nov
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
    eva_raw_rows = []
    for eva_clean, sname in pq_evas:
        skey = norm_station(sname)
        coords = eva_coords.get(eva_clean)
        if coords and skey and skey not in key_coords:
            key_coords[skey] = coords
        eva_raw_rows.append((eva_clean, skey, coords[0] if coords else None, coords[1] if coords else None))

    final_eva_rows = []
    sk_wx_rows: dict[str, tuple[float, float, str]] = {}
    for eva_clean, skey, lat, lon in eva_raw_rows:
        if lat is None and skey in key_coords:
            lat, lon = key_coords[skey]
        if lat is None and skey:
            for suffix in (" s bahn", " s", " u"):
                if skey.endswith(suffix):
                    base_sk = skey[: -len(suffix)].strip()
                    if base_sk in key_coords:
                        lat, lon = key_coords[base_sk]
                        break
        wx_id = nearest_wx(lat, lon)
        final_eva_rows.append((eva_clean, skey, lat, lon, wx_id))
        if skey and skey not in sk_wx_rows and lat is not None:
            sk_wx_rows[skey] = (lat, lon, wx_id)

    con.execute(
        "CREATE OR REPLACE TEMP TABLE ref_eva (eva_clean VARCHAR, station_key VARCHAR, lat DOUBLE, lon DOUBLE, wx_node_id VARCHAR)"
    )
    con.executemany("INSERT INTO ref_eva VALUES (?, ?, ?, ?, ?)", final_eva_rows)

    con.execute(
        "CREATE OR REPLACE TEMP TABLE ref_sk_geo (station_key VARCHAR, lat DOUBLE, lon DOUBLE, wx_node_id VARCHAR)"
    )
    con.executemany(
        "INSERT INTO ref_sk_geo VALUES (?, ?, ?, ?)",
        [(k, v[0], v[1], v[2]) for k, v in sk_wx_rows.items()],
    )

    # 3. DWD weather lookup
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ref_weather AS
        SELECT
            node_id AS wx_node_id,
            timezone('UTC', timestamp_utc) AS weather_ts_utc,
            CAST(ANY_VALUE(temp_c) AS FLOAT) AS wx_temp_c,
            CAST(ANY_VALUE(wind_gust_kmh) AS FLOAT) AS wx_wind_gust_kmh,
            CAST(ANY_VALUE(wind_speed_kmh) AS FLOAT) AS wx_wind_speed_kmh,
            CAST(ANY_VALUE(precip_mm) AS FLOAT) AS wx_precip_mm,
            CAST(MAX(CASE WHEN condition IN ('snow', 'sleet', 'hail')
                        OR COALESCE(snow_proxy, 0.0) > 0.0
                        OR COALESCE(is_freezing_precip, false)
                      THEN 1 ELSE 0 END) AS TINYINT) AS wx_snow_flag
        FROM '{DWD_WEATHER}'
        GROUP BY 1, 2
        """
    )

    # 4. Corridor topology
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ref_corridor_seg AS
        SELECT
            from_station_key,
            to_station_key,
            CAST(ARG_MAX(tracks, n_daily_runs) AS FLOAT) AS seg_tracks,
            CAST(ARG_MAX(CAST(single_track_proxy AS TINYINT), n_daily_runs) AS TINYINT) AS seg_single_track,
            CAST(ARG_MAX(CAST(has_passing_loop AS TINYINT), n_daily_runs) AS TINYINT) AS seg_has_passing_loop,
            CAST(ARG_MAX(CAST(has_nonstop_overtaking_traffic AS TINYINT), n_daily_runs) AS TINYINT) AS seg_has_nonstop_overtaking,
            CAST(ARG_MAX(CAST(is_highspeed_nbs AS TINYINT), n_daily_runs) AS TINYINT) AS seg_is_nbs,
            CAST(ARG_MAX(CAST(has_mixed_traffic AS TINYINT), n_daily_runs) AS TINYINT) AS seg_has_mixed_traffic,
            CAST(ARG_MAX(sched_reserve_min, n_daily_runs) AS FLOAT) AS seg_sched_reserve_min,
            CAST(ARG_MAX(sched_reserve_pct, n_daily_runs) AS FLOAT) AS seg_sched_reserve_pct,
            CAST(ARG_MAX(haversine_km, n_daily_runs) AS FLOAT) AS seg_haversine_km,
            CAST(ARG_MAX(maxspeed, n_daily_runs) AS FLOAT) AS seg_maxspeed
        FROM '{CORRIDOR_TOPO}'
        WHERE from_station_key IS NOT NULL AND to_station_key IS NOT NULL
        GROUP BY 1, 2
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ref_corridor_hub AS
        SELECT
            to_station_key AS station_key,
            CAST(MAX(to_in_deg) AS SMALLINT) AS hub_in_deg,
            CAST(MAX(to_out_deg) AS SMALLINT) AS hub_out_deg,
            CAST(MAX(to_n_platforms) AS SMALLINT) AS hub_n_platforms,
            CAST(MAX(CAST(to_has_sbahn_and_fv AS TINYINT)) AS TINYINT) AS hub_has_sbahn_and_fv,
            CAST(AVG(tracks) AS FLOAT) AS fb_tracks,
            CAST(CASE WHEN AVG(CAST(single_track_proxy AS DOUBLE)) >= 0.5 THEN 1 ELSE 0 END AS TINYINT) AS fb_single_track,
            CAST(MAX(CAST(has_passing_loop AS TINYINT)) AS TINYINT) AS fb_has_passing_loop,
            CAST(MAX(CAST(has_nonstop_overtaking_traffic AS TINYINT)) AS TINYINT) AS fb_has_nonstop_overtaking,
            CAST(MAX(CAST(is_highspeed_nbs AS TINYINT)) AS TINYINT) AS fb_is_nbs,
            CAST(MAX(CAST(has_mixed_traffic AS TINYINT)) AS TINYINT) AS fb_has_mixed_traffic,
            CAST(AVG(sched_reserve_min) AS FLOAT) AS fb_sched_reserve_min,
            CAST(AVG(sched_reserve_pct) AS FLOAT) AS fb_sched_reserve_pct,
            CAST(AVG(haversine_km) AS FLOAT) AS fb_haversine_km,
            CAST(AVG(maxspeed) AS FLOAT) AS fb_maxspeed
        FROM '{CORRIDOR_TOPO}'
        WHERE to_station_key IS NOT NULL
        GROUP BY 1
        """
    )

    # 5. September 2026 historical priors (for transfers_test & sample_routes_test)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE sep_cat_prior AS
        SELECT
            {map_train_cat_sql('p.train_type')} AS train_cat,
            CAST(AVG(CASE WHEN NOT p.arrival_is_canceled
                     THEN EXTRACT(EPOCH FROM (COALESCE(p.arrival_change_time, p.arrival_planned_time) - p.arrival_planned_time)) / 60.0 END) AS FLOAT) AS cat_mean_delay,
            CAST(AVG(CASE WHEN NOT p.arrival_is_canceled
                     THEN CASE WHEN EXTRACT(EPOCH FROM (COALESCE(p.arrival_change_time, p.arrival_planned_time) - p.arrival_planned_time)) / 60.0 > 6.0
                               THEN 1.0 ELSE 0.0 END END) AS FLOAT) AS cat_gt6_rate,
            CAST(AVG(CAST(p.arrival_is_canceled AS DOUBLE)) AS FLOAT) AS cat_cancel_rate
        FROM '{PROC_FILES[9]}' p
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
            FROM '{PROC_FILES[9]}' p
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

    # 6. Train-fitted owner vocabulary (strictly from snapshots_train_v2.parquet <= 2026-11-18)
    owners = [
        r[0]
        for r in con.execute(
            f"""
            SELECT DISTINCT train_owner
            FROM '{SNAPSHOT_PATHS['train']}'
            WHERE train_owner IS NOT NULL AND train_owner != ''
            ORDER BY 1
            """
        ).fetchall()
    ]
    owner_vocab = ["__UNK__"] + owners
    con.execute("CREATE OR REPLACE TEMP TABLE ref_owner_vocab (train_owner VARCHAR, owner_idx SMALLINT)")
    con.executemany(
        "INSERT INTO ref_owner_vocab VALUES (?, ?)",
        [(name, idx) for idx, name in enumerate(owner_vocab)],
    )

    # 7. Train-only line recovery slopes from poc_eb_causal_v2.json
    cat_rec = eb_model.get("cat_avg_recovery_per_stop", {})
    line_rec = eb_model.get("line_avg_recovery_per_stop", {})
    con.execute("CREATE OR REPLACE TEMP TABLE ref_cat_recovery (train_cat VARCHAR, cat_rec FLOAT)")
    con.executemany(
        "INSERT INTO ref_cat_recovery VALUES (?, ?)",
        [(k, float(v)) for k, v in cat_rec.items()],
    )
    con.execute("CREATE OR REPLACE TEMP TABLE ref_line_recovery (train_cat VARCHAR, line_clean VARCHAR, line_rec FLOAT)")
    line_rec_rows = []
    for k, v in line_rec.items():
        cat_s, line_s = k.split("|", 1)
        line_rec_rows.append((cat_s, line_s, float(v)))
    if line_rec_rows:
        con.executemany("INSERT INTO ref_line_recovery VALUES (?, ?, ?)", line_rec_rows)

    # 8. Causal <= 2026-11-18 owner fallbacks across Jul-Nov (saved in tmp_dir)
    owner_line_path = tmp_dir / "_owner_line_v2.parquet"
    owner_num_path = tmp_dir / "_owner_num_v2.parquet"
    con.execute(
        f"""
        COPY (
            SELECT train_type,
                   UPPER(REGEXP_REPLACE(COALESCE(arrival_line_number, departure_line_number, ''), '\\s+', '', 'g')) AS line_clean,
                   MODE(train_owner) AS train_owner
            FROM (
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
            )
            WHERE COALESCE(arrival_line_number, departure_line_number, '') != ''
            GROUP BY 1, 2
        ) TO '{owner_line_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT train_type, train_number, MODE(train_owner) AS train_owner
            FROM (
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
            )
            WHERE train_number IS NOT NULL
            GROUP BY 1, 2
        ) TO '{owner_num_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    # 9. Precompute planned ride geometry, adjacency, and Umlauf turnarounds across Jul-Nov
    # Use 4 hash(rid) buckets so each bucket (~18M stops) fits cleanly in RAM with zero DuckDB disk spill.
    print("[init] Extracting planned ride schedules, geometry & Umlauf turnarounds across Jul-Nov...", flush=True)
    planned_raw_path = tmp_dir / "_planned_raw_v2.parquet"
    proc_plan_union = " UNION ALL ".join(
        f"""
        SELECT id, eva, train_type, line_number, train_number, train_line_station_num,
               arrival_planned_time, departure_planned_time
        FROM '{p}'
        WHERE train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
          AND id IS NOT NULL AND train_line_station_num IS NOT NULL
        """
        for p in PROC_FILES.values()
    )
    con.execute(
        f"""
        COPY (
            SELECT
                regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
                CAST(p.train_line_station_num AS INTEGER) AS seq,
                CAST(abs(hash(regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1))) % 4 AS TINYINT) AS rid_bkt,
                p.id,
                e.station_key,
                e.lat,
                e.lon,
                {map_train_cat_sql('p.train_type')} AS train_cat,
                p.train_type,
                UPPER(REGEXP_REPLACE(COALESCE(p.line_number, ''), '\\s+', '', 'g')) AS line_clean,
                COALESCE(p.train_number, '') AS train_number,
                timezone('UTC', timezone('Europe/Berlin', p.arrival_planned_time)) AS arr_plan_utc,
                timezone('UTC', timezone('Europe/Berlin', p.departure_planned_time)) AS dep_plan_utc,
                CAST(EXTRACT(EPOCH FROM (p.departure_planned_time - p.arrival_planned_time)) / 60.0 AS FLOAT) AS dwell_sched_min
            FROM ({proc_plan_union}) p
            JOIN ref_eva e ON ltrim(p.eva, '0') = e.eva_clean
        ) TO '{planned_raw_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    ride_geom_glob = str(tmp_dir / "_ride_geom_b*.parquet")
    ride_adj_glob = str(tmp_dir / "_ride_adj_b*.parquet")
    ride_ends_glob = str(tmp_dir / "_ride_ends_b*.parquet")

    for bkt in range(4):
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _bkt_stops AS
            SELECT
                rid,
                seq,
                ANY_VALUE(id) AS id,
                ANY_VALUE(station_key) AS station_key,
                ANY_VALUE(lat) AS lat,
                ANY_VALUE(lon) AS lon,
                ANY_VALUE(train_cat) AS train_cat,
                ANY_VALUE(train_type) AS train_type,
                ANY_VALUE(line_clean) AS line_clean,
                ANY_VALUE(train_number) AS train_number,
                ANY_VALUE(arr_plan_utc) AS arr_plan_utc,
                ANY_VALUE(dep_plan_utc) AS dep_plan_utc,
                ANY_VALUE(dwell_sched_min) AS dwell_sched_min
            FROM '{planned_raw_path}'
            WHERE rid_bkt = {bkt}
            GROUP BY 1, 2
            """
        )

        geom_b_path = tmp_dir / f"_ride_geom_b{bkt}.parquet"
        con.execute(
            f"""
            COPY (
                WITH with_prev AS (
                    SELECT
                        rid, seq, lat, lon, dwell_sched_min,
                        LAG(lat) OVER (PARTITION BY rid ORDER BY seq) AS prev_lat,
                        LAG(lon) OVER (PARTITION BY rid ORDER BY seq) AS prev_lon,
                        LEAD(lat) OVER (PARTITION BY rid ORDER BY seq) AS next_lat,
                        LEAD(lon) OVER (PARTITION BY rid ORDER BY seq) AS next_lon
                    FROM _bkt_stops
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
                    rid, seq, lat, lon,
                    CAST(SUM(step_km) OVER (PARTITION BY rid ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS FLOAT) AS distance_traveled_km,
                    CAST(bearing_deg AS FLOAT) AS bearing_deg,
                    dwell_sched_min
                FROM step_dist
            ) TO '{geom_b_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        adj_b_path = tmp_dir / f"_ride_adj_b{bkt}.parquet"
        con.execute(
            f"""
            COPY (
                SELECT
                    rid,
                    seq,
                    COALESCE(station_key, '') AS station_key,
                    LAG(station_key) OVER (PARTITION BY rid ORDER BY seq) AS prev_station_key,
                    LEAD(station_key) OVER (PARTITION BY rid ORDER BY seq) AS next_station_key
                FROM _bkt_stops
            ) TO '{adj_b_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        ends_b_path = tmp_dir / f"_ride_ends_b{bkt}.parquet"
        con.execute(
            f"""
            COPY (
                SELECT
                    ps.rid,
                    ARG_MIN(ps.station_key, ps.seq) AS first_sk,
                    ARG_MIN(ps.dep_plan_utc, ps.seq) AS first_dep_utc,
                    ARG_MAX(ps.id, ps.seq) AS last_id,
                    ARG_MAX(ps.seq, ps.seq) AS last_seq,
                    ARG_MAX(ps.station_key, ps.seq) AS last_sk,
                    ARG_MAX(ps.arr_plan_utc, ps.seq) AS last_arr_utc,
                    ANY_VALUE(ps.train_cat) AS train_cat,
                    ANY_VALUE(ps.train_type) AS train_type,
                    ANY_VALUE(ps.line_clean) AS line_clean,
                    TRY_CAST(ANY_VALUE(ps.train_number) AS BIGINT) AS tn,
                    COALESCE(ANY_VALUE(ol.train_owner), ANY_VALUE(onum.train_owner), '') AS train_owner
                FROM _bkt_stops ps
                LEFT JOIN '{owner_line_path}' ol
                  ON ps.train_type = ol.train_type AND ps.line_clean = ol.line_clean
                LEFT JOIN '{owner_num_path}' onum
                  ON ps.train_type = onum.train_type AND ps.train_number = onum.train_number
                GROUP BY 1
            ) TO '{ends_b_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        con.execute("DROP TABLE _bkt_stops")
        print(f"[init]   ride bucket {bkt + 1}/4 processed", flush=True)

    planned_raw_path.unlink(missing_ok=True)

    # 1-hour bucketed hash join across 150 days (b.first_dep_utc in [a.last_arr_utc+3m, +65m] -> b_hr - a_hr in {0, 1, 2})
    cand_df = con.execute(
        f"""
        WITH a_bucketed AS (
            SELECT *,
                   CAST(FLOOR(EPOCH(last_arr_utc) / 3600.0) AS BIGINT) + off AS hr_bucket
            FROM read_parquet('{ride_ends_glob}')
            CROSS JOIN (VALUES (0), (1), (2)) AS o(off)
            WHERE last_arr_utc IS NOT NULL
        ),
        b_bucketed AS (
            SELECT *,
                   CAST(FLOOR(EPOCH(first_dep_utc) / 3600.0) AS BIGINT) AS hr_bucket
            FROM read_parquet('{ride_ends_glob}')
            WHERE first_dep_utc IS NOT NULL
        )
        SELECT
            b.rid AS b_rid,
            a.rid AS a_rid,
            a.last_id AS a_last_id,
            a.last_seq AS a_last_seq,
            a.last_arr_utc AS a_arr_plan_utc,
            CAST(EXTRACT(EPOCH FROM (b.first_dep_utc - a.last_arr_utc)) / 60.0 AS FLOAT) AS dwell_min,
            CAST(
                1.0
                + CASE WHEN a.tn IS NOT NULL AND b.tn IS NOT NULL AND abs(a.tn - b.tn) = 1 THEN 4.0 ELSE 0.0 END
                + CASE WHEN a.line_clean != '' AND a.line_clean = b.line_clean THEN 2.0 ELSE 0.0 END
                + CASE WHEN a.tn IS NOT NULL AND b.tn IS NOT NULL AND (a.tn % 2) != (b.tn % 2) THEN 1.0 ELSE 0.0 END
                + CASE WHEN a.train_owner != '' AND a.train_owner = b.train_owner THEN 1.0 ELSE 0.0 END
                - abs(EXTRACT(EPOCH FROM (b.first_dep_utc - a.last_arr_utc)) / 60.0 - 20.0) / 100.0
            AS FLOAT) AS score
        FROM b_bucketed b
        JOIN a_bucketed a
          ON a.last_sk = b.first_sk
         AND a.train_cat = b.train_cat
         AND a.hr_bucket = b.hr_bucket
         AND a.rid != b.rid
         AND (a.train_owner = '' OR b.train_owner = '' OR a.train_owner = b.train_owner)
         AND b.first_dep_utc BETWEEN a.last_arr_utc + INTERVAL '3 minutes' AND a.last_arr_utc + INTERVAL '65 minutes'
         AND (
             (a.tn IS NOT NULL AND b.tn IS NOT NULL AND abs(a.tn - b.tn) = 1)
             OR (a.line_clean != '' AND a.line_clean = b.line_clean)
             OR (a.train_owner != '' AND a.train_owner = b.train_owner
                 AND b.first_dep_utc BETWEEN a.last_arr_utc + INTERVAL '5 minutes' AND a.last_arr_utc + INTERVAL '45 minutes')
         )
        ORDER BY score DESC, abs(dwell_min - 20.0) ASC, a_rid, b_rid
        """
    ).df()
    for p in tmp_dir.glob("_ride_ends_b*.parquet"):
        p.unlink(missing_ok=True)

    used_a: set[str] = set()
    used_b: set[str] = set()
    keep_idx: list[int] = []
    b_rids = cand_df["b_rid"].to_numpy()
    a_rids = cand_df["a_rid"].to_numpy()
    for i in range(len(cand_df)):
        br = b_rids[i]
        ar = a_rids[i]
        if br not in used_b and ar not in used_a:
            used_b.add(br)
            used_a.add(ar)
            keep_idx.append(i)

    umlauf_df = cand_df.iloc[keep_idx].reset_index(drop=True)
    umlauf_path = tmp_dir / "_umlauf_chains_v2.parquet"
    pq.write_table(pa.Table.from_pandas(umlauf_df, preserve_index=False), umlauf_path, compression="zstd")
    print(f"[init] Matched {len(umlauf_df):,} 1-to-1 planned Umlauf chains across Jul-Nov.", flush=True)

    # 10. Pre-classify IRIS <m> causes across 2026-10 + 2026-11 with case-insensitive m_cat normalization
    print("[init] Normalizing IRIS <m> causes (2026-10 + 2026-11, mixed-case m_cat fix)...", flush=True)
    iris_path = tmp_dir / "_iris_clean_v2.parquet"
    con.execute(
        f"""
        COPY (
            WITH raw_iris AS (
                SELECT id, eva, snapshot_ts, m_id, m_t, m_c, m_cat, m_ts
                FROM '{IRIS_CAUSES_10}'
                UNION ALL
                SELECT id, eva, snapshot_ts, m_id, m_t, m_c, m_cat, m_ts
                FROM '{IRIS_CAUSES_11}'
            ),
            normed AS (
                SELECT
                    id,
                    ltrim(eva, '0') AS eva_clean,
                    snapshot_ts,
                    m_id,
                    m_t,
                    m_c,
                    CASE
                        WHEN m_cat IS NULL THEN NULL
                        WHEN lower(m_cat) LIKE '%bauarbeit%' THEN 'BAUARBEITEN'
                        WHEN lower(m_cat) LIKE '%großstörung%' OR lower(m_cat) LIKE '%grossstoerung%'
                             OR lower(m_cat) LIKE '%störung%' OR lower(m_cat) LIKE '%stoerung%' THEN 'STOERUNG'
                        WHEN lower(m_cat) LIKE '%streik%' THEN 'STREIK'
                        WHEN lower(m_cat) LIKE '%information%' THEN 'INFO'
                        WHEN lower(m_cat) LIKE '%witterung%' OR lower(m_cat) LIKE '%unwetter%'
                             OR lower(m_cat) LIKE '%wetter%' THEN 'WETTER'
                        ELSE upper(trim(m_cat))
                    END AS m_cat_norm,
                    timezone('UTC', timezone('Europe/Berlin', try_strptime('20' || m_ts, '%Y%m%d%H%M'))) AS m_ts_utc
                FROM raw_iris
            )
            SELECT
                id,
                eva_clean,
                snapshot_ts,
                m_id,
                m_ts_utc,
                CAST(CASE WHEN m_t = 'd' THEN 1 ELSE 0 END AS TINYINT) AS is_d,
                CAST(CASE WHEN m_t = 'q' THEN 1 ELSE 0 END AS TINYINT) AS is_q,
                CAST(CASE WHEN m_t = 'h' THEN 1 ELSE 0 END AS TINYINT) AS is_h,
                CAST(CASE WHEN m_c IN ({', '.join(IRIS_CANCEL_SIGNAL_CODES)}) THEN 1 ELSE 0 END AS TINYINT) AS is_cancel_sig,
                CAST(CASE WHEN m_cat_norm = 'TECHNISCHES_PROBLEM_STRECKE' OR m_c IN ({', '.join(IRIS_INFRA_CODES)}) THEN 1 ELSE 0 END AS TINYINT) AS is_infra,
                CAST(CASE WHEN m_cat_norm = 'BAUARBEITEN' OR m_c IN ({', '.join(IRIS_CONST_CODES)}) THEN 1 ELSE 0 END AS TINYINT) AS is_const,
                CAST(CASE WHEN m_cat_norm IN ('POLIZEIEINSATZ', 'MEDIZINISCHER_NOTFALL', 'DEMONSTRATION', 'UNFALL') OR m_c IN ({', '.join(IRIS_POLICE_MED_CODES)}) THEN 1 ELSE 0 END AS TINYINT) AS is_police,
                CAST(CASE WHEN m_cat_norm IN ('TECHNISCHES_PROBLEM_FAHRZEUG', 'TECHNISCHES_PROBLEM_ANDERE') OR m_c IN ({', '.join(IRIS_TECH_VEHICLE_CODES)}) THEN 1 ELSE 0 END AS TINYINT) AS is_tech,
                CAST(CASE WHEN m_c IN ({', '.join(IRIS_TURNAROUND_CODES)}) THEN 1 ELSE 0 END AS TINYINT) AS is_turn,
                CAST(CASE WHEN m_c IN ({', '.join(IRIS_WAIT_CONN_CODES)}) THEN 1 ELSE 0 END AS TINYINT) AS is_wait,
                CAST(CASE WHEN m_cat_norm = 'WETTER' OR m_c IN ({', '.join(IRIS_WEATHER_CODES)}) THEN 1 ELSE 0 END AS TINYINT) AS is_wx,
                CAST(CASE WHEN m_cat_norm = 'STOERUNG' THEN 1 ELSE 0 END AS TINYINT) AS is_stoerung,
                CAST(CASE WHEN m_cat_norm = 'STREIK' THEN 1 ELSE 0 END AS TINYINT) AS is_streik,
                CAST(CASE WHEN m_cat_norm = 'INFO' THEN 1 ELSE 0 END AS TINYINT) AS is_info
            FROM normed
            WHERE m_ts_utc IS NOT NULL
        ) TO '{iris_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    print(f"[init] Reference tables & precomputations finished in {time.time() - t0:.2f}s.", flush=True)
    return {
        "owner_vocab": owner_vocab,
        "owner_line_path": owner_line_path,
        "owner_num_path": owner_num_path,
        "ride_geom_path": ride_geom_glob,
        "ride_adj_path": ride_adj_glob,
        "umlauf_path": umlauf_path,
        "iris_path": iris_path,
        "tmp_dir": tmp_dir,
    }


# ---------------------------------------------------------------------------
# Causal EB Prior Lookup (poc_eb_causal_v2.json)
# ---------------------------------------------------------------------------


def compute_eb_prior_table(
    con: duckdb.DuckDBPyConnection,
    eb_model: dict[str, Any],
    keys_sql: str,
) -> pa.Table:
    """Compute POC EB prior summary features for distinct keys in batch."""
    df_keys = con.execute(keys_sql).df()
    line_station = eb_model["line_station"]
    station_cat_tod = eb_model["station_cat_tod"]
    station_cat = eb_model["station_cat"]
    cat_prog = eb_model["cat_prog"]
    cat_tod = eb_model["cat_tod"]
    cat_tbl = eb_model["cat"]
    glob = eb_model["global"]
    prog_mult = eb_model["prog_mult"]
    centers = np.asarray(eb_model["meta"]["bin_centers"], dtype=np.float64)
    centers_sq = centers**2

    g_pmf = np.asarray(glob["pmf"], dtype=np.float64)
    g_can = float(glob["p_cancel"])

    def shift_pmf(pmf: np.ndarray, mult: float) -> np.ndarray:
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

    n = len(df_keys)
    eb_mean = np.empty(n, dtype=np.float32)
    eb_std = np.empty(n, dtype=np.float32)
    eb_p6 = np.empty(n, dtype=np.float32)
    eb_p15 = np.empty(n, dtype=np.float32)
    eb_pcan = np.empty(n, dtype=np.float32)
    eb_b0 = np.empty(n, dtype=np.float32)
    eb_b1_2 = np.empty(n, dtype=np.float32)
    eb_b3_6 = np.empty(n, dtype=np.float32)
    eb_b6_13 = np.empty(n, dtype=np.float32)
    eb_b13_35 = np.empty(n, dtype=np.float32)
    eb_b35p = np.empty(n, dtype=np.float32)

    sks = df_keys["station_key"].to_numpy()
    cats = df_keys["train_cat"].to_numpy()
    tods = df_keys["tod_bucket"].to_numpy()
    wknds = df_keys["is_weekend"].to_numpy()
    seqs = df_keys["stop_seq"].to_numpy()
    lines = df_keys["line_number"].to_numpy()

    cache: dict[tuple, tuple[float, float, float, float, float, float, float, float, float, float, float]] = {}
    for i in range(n):
        sk = str(sks[i]) if sks[i] is not None else ""
        cat = str(cats[i])
        tod = int(tods[i])
        wknd = int(wknds[i])
        sq = int(seqs[i]) if seqs[i] is not None else 0
        prog = 0 if sq <= 2 else (1 if sq <= 8 else (2 if sq <= 15 else 3))
        ln = str(lines[i]) if lines[i] is not None else ""
        ck = (sk, cat, tod, wknd, prog, ln)
        val = cache.get(ck)
        if val is None:
            use_mult = True
            entry = None
            if sk:
                if ln:
                    entry = line_station.get(f"{sk}|{cat}|{ln}")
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
                pmf, p_can = g_pmf.copy(), g_can
            else:
                pmf = np.asarray(entry["pmf"], dtype=np.float64)
                p_can = float(entry["p_cancel"])
            if use_mult:
                mult = float(prog_mult.get(f"{cat}|{prog}", 1.0))
                if wknd == 1:
                    mult *= 0.90
                if abs(mult - 1.0) > 0.05:
                    pmf = shift_pmf(pmf, mult)
            pmf = pmf / pmf.sum()
            mu = float(np.dot(pmf, centers))
            var = max(0.0, float(np.dot(pmf, centers_sq)) - mu * mu)
            val = (
                mu,
                math.sqrt(var),
                float(pmf[5:].sum()),
                float(pmf[7:].sum()),
                p_can,
                float(pmf[0]),
                float(pmf[1:3].sum()),
                float(pmf[3:5].sum()),
                float(pmf[5:7].sum()),
                float(pmf[7:10].sum()),
                float(pmf[10:].sum()),
            )
            cache[ck] = val
        (
            eb_mean[i], eb_std[i], eb_p6[i], eb_p15[i], eb_pcan[i],
            eb_b0[i], eb_b1_2[i], eb_b3_6[i], eb_b6_13[i], eb_b13_35[i], eb_b35p[i],
        ) = val

    out_df = df_keys.copy()
    out_df["eb_mean_delay"] = eb_mean
    out_df["eb_std_delay"] = eb_std
    out_df["eb_p_gt6"] = eb_p6
    out_df["eb_p_gt15"] = eb_p15
    out_df["eb_p_cancel"] = eb_pcan
    out_df["eb_p_b0"] = eb_b0
    out_df["eb_p_b1_2"] = eb_b1_2
    out_df["eb_p_b3_6"] = eb_b3_6
    out_df["eb_p_b6_13"] = eb_b6_13
    out_df["eb_p_b13_35"] = eb_b13_35
    out_df["eb_p_b35p"] = eb_b35p
    return pa.Table.from_pandas(out_df, preserve_index=False)


# ---------------------------------------------------------------------------
# Unified Vectorized v2 Feature Builder for Any Leg-Event Relation
# ---------------------------------------------------------------------------


def _select_month_sources(min_tnow_str: str, max_tnow_str: str) -> tuple[str, str]:
    """Select exact monthly _processed and _change sources overlapping [min_tnow - 48h, max_tnow + 6h]."""
    # Parse YYYY-MM-DD from ISO timestamp string
    m_lo = int(min_tnow_str[5:7])
    m_hi = int(max_tnow_str[5:7])
    day_lo = int(min_tnow_str[8:10])
    day_hi = int(max_tnow_str[8:10])
    months = set(range(max(7, m_lo), min(11, m_hi) + 1))
    if day_lo <= 3 and 7 < m_lo <= 11:
        months.add(m_lo - 1)
    if day_hi >= 28 and 7 <= m_hi < 11:
        months.add(m_hi + 1)
    if m_hi >= 11:
        months.add(11)

    chg_bounds = {
        7: ("TIMESTAMP '2026-06-29 00:00:00'", "TIMESTAMP '2026-08-01 00:00:00'"),
        8: ("TIMESTAMP '2026-08-01 00:00:00'", "TIMESTAMP '2026-09-01 00:00:00'"),
        9: ("TIMESTAMP '2026-09-01 00:00:00'", "TIMESTAMP '2026-10-01 00:00:00'"),
        10: ("TIMESTAMP '2026-10-01 00:00:00'", "TIMESTAMP '2026-11-01 00:00:00'"),
        11: ("TIMESTAMP '2026-11-01 00:00:00'", "TIMESTAMP '2026-12-02 00:00:00'"),
    }

    proc_parts = []
    chg_parts = []
    for m in sorted(months):
        proc_parts.append(
            f"""
            SELECT id, eva, train_type, line_number, train_line_station_num,
                   arrival_planned_time, arrival_change_time, arrival_is_canceled,
                   departure_planned_time, departure_change_time, departure_is_canceled
            FROM '{PROC_FILES[m]}'
            WHERE train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
            """
        )
        lo, hi = chg_bounds[m]
        chg_parts.append(
            f"""
            SELECT id, snapshot_timestamp AS ris_ts_utc,
                   timezone('UTC', timezone('Europe/Berlin', arrival_change_time)) AS ris_arr_chg_utc,
                   arrival_change_status
            FROM '{CHG_FILES[m]}'
            WHERE snapshot_timestamp >= {lo} AND snapshot_timestamp < {hi}
            """
        )
    return " UNION ALL ".join(proc_parts), " UNION ALL ".join(chg_parts)


def build_leg_features_sql_v2(
    con: duckdb.DuckDBPyConnection,
    leg_table_name: str,
    refs: dict[str, Any],
    eb_model: dict[str, Any],
    min_tnow_str: str,
    max_tnow_str: str,
) -> tuple[duckdb.DuckDBPyRelation, dict[str, int]]:
    """Attach v2 Tier 1 + Tier 2 causal features onto temp table ``leg_table_name``."""
    min_tnow_sql = f"TIMESTAMP '{min_tnow_str}'"
    max_tnow_sql = f"TIMESTAMP '{max_tnow_str}'"

    # 1. EB prior table for distinct keys in batch
    eb_tbl = compute_eb_prior_table(
        con,
        eb_model,
        f"""
        SELECT DISTINCT station_key, train_cat, tod_bucket, is_weekend, stop_seq, line_number
        FROM {leg_table_name}
        """,
    )
    con.register("_batch_eb_tbl", eb_tbl)

    # 2. Check whether batch has any Oct/Nov rows (service_date >= 2026-10-01) for IRIS
    has_iris_rows = (
        con.execute(
            f"SELECT COUNT(*) FROM {leg_table_name} WHERE service_date >= DATE '2026-10-01'"
        ).fetchall()[0][0]
        > 0
    )

    iris_path = refs["iris_path"]
    umlauf_path = refs["umlauf_path"]
    ride_adj_path = refs["ride_adj_path"]
    ride_geom_path = refs["ride_geom_path"]

    # 3. Materialize single chunk-scoped _batch_proc_sub for Umlauf, Trajectory, Shock, and FV Margin
    proc_union, chg_union = _select_month_sources(min_tnow_str, max_tnow_str)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_proc_sub AS
        SELECT
            p.id,
            regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
            CAST(p.train_line_station_num AS INTEGER) AS seq,
            ltrim(p.eva, '0') AS eva_clean,
            COALESCE(e.station_key, '') AS station_key,
            radj.prev_station_key,
            {map_train_cat_sql('p.train_type')} AS train_cat,
            UPPER(REGEXP_REPLACE(COALESCE(p.line_number, ''), '\\s+', '', 'g')) AS line_clean,
            timezone('UTC', timezone('Europe/Berlin', p.arrival_planned_time)) AS arr_plan_utc,
            timezone('UTC', timezone('Europe/Berlin', COALESCE(p.arrival_change_time, p.arrival_planned_time))) AS arr_act_utc,
            timezone('UTC', timezone('Europe/Berlin', p.departure_planned_time)) AS dep_plan_utc,
            timezone('UTC', timezone('Europe/Berlin', COALESCE(p.departure_change_time, p.departure_planned_time))) AS dep_act_utc,
            COALESCE(p.arrival_is_canceled, false) AS arr_canceled,
            COALESCE(p.departure_is_canceled, false) AS dep_canceled
        FROM ({proc_union}) p
        LEFT JOIN ref_eva e ON ltrim(p.eva, '0') = e.eva_clean
        LEFT JOIN read_parquet('{ride_adj_path}') radj
          ON regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) = radj.rid
         AND CAST(p.train_line_station_num AS INTEGER) = radj.seq
        WHERE (
            (p.arrival_planned_time >= {min_tnow_sql} - INTERVAL '48 hours'
             AND p.arrival_planned_time <= {max_tnow_sql} + INTERVAL '6 hours')
            OR
            (p.departure_planned_time >= {min_tnow_sql} - INTERVAL '48 hours'
             AND p.departure_planned_time <= {max_tnow_sql} + INTERVAL '6 hours')
        )
        """
    )

    # 4. Umlauf live state + inbound velocity + predicted overrun (strictly <= t_now - 90s / <= t_now)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_umlauf_live AS
        WITH uniq_bt AS (
            SELECT DISTINCT b.ride_instance_id AS b_rid, b.t_now_utc,
                   u.a_rid, u.a_last_id, u.a_arr_plan_utc, u.dwell_min, u.score
            FROM {leg_table_name} b
            JOIN '{umlauf_path}' u ON b.ride_instance_id = u.b_rid
        ),
        uniq_a_obs AS (
            SELECT DISTINCT a_rid, t_now_utc FROM uniq_bt
        ),
        uniq_a_ris AS (
            SELECT DISTINCT a_last_id, a_arr_plan_utc, t_now_utc FROM uniq_bt
        ),
        a_obs_raw AS (
            SELECT
                u.a_rid,
                u.t_now_utc,
                p.seq,
                CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                          THEN p.dep_act_utc
                     WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                          THEN p.arr_act_utc END AS obs_ts,
                CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                          THEN EXTRACT(EPOCH FROM (p.dep_act_utc - p.dep_plan_utc)) / 60.0
                     WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                          THEN EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0 END AS obs_d
            FROM uniq_a_obs u
            JOIN _batch_proc_sub p
              ON u.a_rid = p.rid
             AND LEAST(COALESCE(p.arr_act_utc, p.dep_act_utc), COALESCE(p.dep_act_utc, p.arr_act_utc)) <= u.t_now_utc - INTERVAL '90 seconds'
        ),
        a_obs_agg AS (
            SELECT
                a_rid,
                t_now_utc,
                MAX(obs_ts) AS umlauf_obs_max_utc,
                MIN(obs_ts) AS umlauf_obs_first_utc,
                CAST(ARG_MAX(obs_d, {{'ts': obs_ts, 'seq': seq}}) AS FLOAT) AS umlauf_d_obs,
                CAST(ARG_MIN(obs_d, {{'ts': obs_ts, 'seq': seq}}) AS FLOAT) AS umlauf_d_first
            FROM a_obs_raw
            WHERE obs_ts IS NOT NULL
            GROUP BY 1, 2
        ),
        chg_sub AS (
            SELECT id, ris_ts_utc, ris_arr_chg_utc, arrival_change_status
            FROM ({chg_union}) c
            WHERE ris_ts_utc >= {min_tnow_sql} - INTERVAL '36 hours'
              AND ris_ts_utc <= {max_tnow_sql}
              AND id IN (SELECT DISTINCT a_last_id FROM uniq_a_ris)
        ),
        a_ris_agg AS (
            SELECT
                r.a_last_id,
                r.t_now_utc,
                c.ris_ts_utc AS umlauf_ris_ts_utc,
                CAST(COALESCE(EXTRACT(EPOCH FROM (c.ris_arr_chg_utc - r.a_arr_plan_utc)) / 60.0, 0.0) AS FLOAT) AS umlauf_d_ris,
                CAST(CASE WHEN c.arrival_change_status = 'c' THEN 1 ELSE 0 END AS TINYINT) AS umlauf_is_canceled_ris
            FROM uniq_a_ris r
            ASOF LEFT JOIN chg_sub c
              ON r.a_last_id = c.id AND r.t_now_utc >= c.ris_ts_utc
        )
        SELECT
            ub.b_rid,
            ub.t_now_utc,
            CAST(1 AS TINYINT) AS umlauf_matched,
            ub.score AS umlauf_score,
            ub.dwell_min AS umlauf_dwell_min,
            ao.umlauf_d_obs,
            ao.umlauf_obs_max_utc,
            CAST(
                CASE WHEN ao.umlauf_d_obs IS NOT NULL AND ao.umlauf_obs_max_utc > ao.umlauf_obs_first_utc
                          AND EXTRACT(EPOCH FROM (ao.umlauf_obs_max_utc - ao.umlauf_obs_first_utc)) / 60.0 >= 5.0
                     THEN LEAST(2.0, GREATEST(-2.0,
                          (ao.umlauf_d_obs - ao.umlauf_d_first)
                          / (EXTRACT(EPOCH FROM (ao.umlauf_obs_max_utc - ao.umlauf_obs_first_utc)) / 60.0)))
                     WHEN ao.umlauf_d_obs IS NOT NULL THEN 0.0
                     ELSE NULL END
            AS FLOAT) AS umlauf_v_delay,
            CAST(
                COALESCE(ao.umlauf_d_obs, COALESCE(ar.umlauf_d_ris, 0.0::FLOAT))
                + COALESCE(
                    CASE WHEN ao.umlauf_d_obs IS NOT NULL AND ao.umlauf_obs_max_utc > ao.umlauf_obs_first_utc
                              AND EXTRACT(EPOCH FROM (ao.umlauf_obs_max_utc - ao.umlauf_obs_first_utc)) / 60.0 >= 5.0
                         THEN LEAST(2.0, GREATEST(-2.0,
                              (ao.umlauf_d_obs - ao.umlauf_d_first)
                              / (EXTRACT(EPOCH FROM (ao.umlauf_obs_max_utc - ao.umlauf_obs_first_utc)) / 60.0)))
                         ELSE 0.0 END,
                    0.0
                ) * LEAST(60.0, GREATEST(0.0, EXTRACT(EPOCH FROM (ub.a_arr_plan_utc - COALESCE(ao.umlauf_obs_max_utc, ub.t_now_utc))) / 60.0)) * 0.5
                + 4.0 - ub.dwell_min
            AS FLOAT) AS umlauf_pred_overrun_min,
            COALESCE(ar.umlauf_d_ris, 0.0::FLOAT) AS umlauf_d_ris,
            ar.umlauf_ris_ts_utc,
            COALESCE(ar.umlauf_is_canceled_ris, 0::TINYINT) AS umlauf_is_canceled_ris
        FROM uniq_bt ub
        LEFT JOIN a_obs_agg ao ON ub.a_rid = ao.a_rid AND ub.t_now_utc = ao.t_now_utc
        LEFT JOIN a_ris_agg ar ON ub.a_last_id = ar.a_last_id AND ub.t_now_utc = ar.t_now_utc
        """
    )

    # 5. Trajectory features from passed stops (<= t_now - 90s)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_traj AS
        WITH uniq_traj AS (
            SELECT DISTINCT ride_instance_id, stop_seq, t_now_utc
            FROM {leg_table_name}
        ),
        up_raw AS (
            SELECT
                u.ride_instance_id,
                u.stop_seq,
                u.t_now_utc,
                p.seq AS u_seq,
                CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                          THEN p.dep_act_utc
                     WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                          THEN p.arr_act_utc END AS obs_ts,
                CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                          THEN EXTRACT(EPOCH FROM (p.dep_act_utc - p.dep_plan_utc)) / 60.0
                     WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                          THEN EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0 END AS obs_d
            FROM uniq_traj u
            JOIN _batch_proc_sub p
              ON u.ride_instance_id = p.rid
             AND p.seq < u.stop_seq
             AND LEAST(COALESCE(p.arr_act_utc, p.dep_act_utc), COALESCE(p.dep_act_utc, p.arr_act_utc)) <= u.t_now_utc - INTERVAL '90 seconds'
        ),
        up_ordered AS (
            SELECT
                ride_instance_id, stop_seq, t_now_utc, u_seq, obs_ts, obs_d,
                LAG(obs_d) OVER (PARTITION BY ride_instance_id, stop_seq, t_now_utc ORDER BY u_seq, obs_ts) AS prev_obs_d,
                ROW_NUMBER() OVER (PARTITION BY ride_instance_id, stop_seq, t_now_utc ORDER BY u_seq DESC, obs_ts DESC) AS rn_desc,
                COUNT(*) OVER (PARTITION BY ride_instance_id, stop_seq, t_now_utc) AS n_obs
            FROM up_raw
            WHERE obs_ts IS NOT NULL
        )
        SELECT
            ride_instance_id,
            stop_seq,
            t_now_utc,
            MAX(obs_ts) AS traj_obs_max_utc,
            CAST(ARG_MIN(obs_d, {{'seq': u_seq, 'ts': obs_ts}}) AS FLOAT) AS d_obs_origin,
            CAST(MAX(obs_d) AS FLOAT) AS d_obs_max_so_far,
            CAST(MIN(obs_d) AS FLOAT) AS d_obs_min_so_far,
            CAST(
                CASE WHEN MAX(n_obs) >= 2 THEN
                    MAX(CASE WHEN rn_desc = 1 THEN obs_d END)
                    - MAX(CASE WHEN rn_desc = LEAST(4, n_obs) THEN obs_d END)
                ELSE NULL END
            AS FLOAT) AS d_obs_delta_3stops,
            CAST(COALESCE(SUM(CASE WHEN prev_obs_d IS NOT NULL AND obs_d > prev_obs_d THEN 1 ELSE 0 END), 0) AS SMALLINT) AS n_stops_gained_delay,
            CAST(AVG(CASE WHEN obs_d >= 6.0 THEN 1.0 ELSE 0.0 END) AS FLOAT) AS frac_stops_late
        FROM up_ordered
        GROUP BY 1, 2, 3
        """
    )

    # 6. Multi-horizon hub shock & cancellations (<= t_now - 90s)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_hub_shock AS
        WITH uniq_st_t AS (
            SELECT DISTINCT station_key, t_now_utc
            FROM {leg_table_name}
            WHERE station_key != ''
        ),
        arr_win AS (
            SELECT
                u.station_key,
                u.t_now_utc,
                p.arr_act_utc,
                p.arr_canceled,
                GREATEST(-15.0, LEAST(240.0, EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0)) AS arr_d
            FROM uniq_st_t u
            JOIN _batch_proc_sub p
              ON u.station_key = p.station_key
             AND p.arr_plan_utc IS NOT NULL
             AND (
                 (NOT p.arr_canceled AND p.arr_act_utc BETWEEN u.t_now_utc - INTERVAL '180 minutes' AND u.t_now_utc - INTERVAL '90 seconds')
                 OR
                 (p.arr_canceled AND p.arr_plan_utc BETWEEN u.t_now_utc - INTERVAL '60 minutes' AND u.t_now_utc - INTERVAL '90 seconds')
             )
        )
        SELECT
            station_key,
            t_now_utc,
            MAX(CASE WHEN NOT arr_canceled THEN arr_act_utc END) AS hub_obs_max_utc,
            CAST(AVG(CASE WHEN NOT arr_canceled AND arr_act_utc >= t_now_utc - INTERVAL '15 minutes'
                          THEN CASE WHEN arr_d >= 6.0 THEN 1.0 ELSE 0.0 END END) AS FLOAT) AS hub_late_15m,
            CAST(AVG(CASE WHEN NOT arr_canceled AND arr_act_utc >= t_now_utc - INTERVAL '60 minutes'
                          THEN CASE WHEN arr_d >= 6.0 THEN 1.0 ELSE 0.0 END END) AS FLOAT) AS hub_late_60m,
            CAST(AVG(CASE WHEN NOT arr_canceled
                          THEN CASE WHEN arr_d >= 6.0 THEN 1.0 ELSE 0.0 END END) AS FLOAT) AS hub_late_180m,
            CAST(QUANTILE_CONT(arr_d, 0.90) FILTER (WHERE NOT arr_canceled AND arr_act_utc >= t_now_utc - INTERVAL '60 minutes') AS FLOAT) AS hub_p90_delay_60m,
            CAST(AVG(CASE WHEN (NOT arr_canceled AND arr_act_utc >= t_now_utc - INTERVAL '60 minutes') OR arr_canceled
                          THEN CASE WHEN arr_canceled THEN 1.0 ELSE 0.0 END END) AS FLOAT) AS hub_cancel_rate_60m
        FROM arr_win
        GROUP BY 1, 2
        """
    )

    # 7. Line cancellations & line late rate (60m, <= t_now - 90s)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_line_shock AS
        WITH uniq_ln_t AS (
            SELECT DISTINCT train_cat, line_number, t_now_utc
            FROM {leg_table_name}
            WHERE line_number != ''
        ),
        ln_win AS (
            SELECT
                u.train_cat,
                u.line_number,
                u.t_now_utc,
                p.arr_act_utc,
                p.arr_canceled,
                EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0 AS arr_d
            FROM uniq_ln_t u
            JOIN _batch_proc_sub p
              ON u.train_cat = p.train_cat
             AND u.line_number = p.line_clean
             AND p.arr_plan_utc IS NOT NULL
             AND (
                 (NOT p.arr_canceled AND p.arr_act_utc BETWEEN u.t_now_utc - INTERVAL '60 minutes' AND u.t_now_utc - INTERVAL '90 seconds')
                 OR
                 (p.arr_canceled AND p.arr_plan_utc BETWEEN u.t_now_utc - INTERVAL '60 minutes' AND u.t_now_utc - INTERVAL '90 seconds')
             )
        )
        SELECT
            train_cat,
            line_number,
            t_now_utc,
            MAX(CASE WHEN NOT arr_canceled THEN arr_act_utc END) AS line_obs_max_utc,
            CAST(AVG(CASE WHEN arr_canceled THEN 1.0 ELSE 0.0 END) AS FLOAT) AS line_cancel_rate_60m,
            CAST(AVG(CASE WHEN NOT arr_canceled THEN CASE WHEN arr_d >= 6.0 THEN 1.0 ELSE 0.0 END END) AS FLOAT) AS line_late_60m
        FROM ln_win
        GROUP BY 1, 2, 3
        """
    )

    # 8. Corridor segment late rate (60m, <= t_now - 90s)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_corridor_shock AS
        WITH uniq_seg_t AS (
            SELECT DISTINCT
                radj.prev_station_key AS from_sk,
                s.station_key AS to_sk,
                s.t_now_utc
            FROM {leg_table_name} s
            JOIN read_parquet('{ride_adj_path}') radj ON s.ride_instance_id = radj.rid AND s.stop_seq = radj.seq
            WHERE radj.prev_station_key IS NOT NULL AND radj.prev_station_key != '' AND s.station_key != ''
        )
        SELECT
            u.from_sk,
            u.to_sk,
            u.t_now_utc,
            MAX(p.arr_act_utc) AS seg_obs_max_utc,
            CAST(AVG(CASE WHEN EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0 >= 6.0 THEN 1.0 ELSE 0.0 END) AS FLOAT) AS seg_late_60m
        FROM uniq_seg_t u
        JOIN _batch_proc_sub p
          ON u.from_sk = p.prev_station_key
         AND u.to_sk = p.station_key
         AND NOT p.arr_canceled
         AND p.arr_plan_utc IS NOT NULL
         AND p.arr_act_utc BETWEEN u.t_now_utc - INTERVAL '60 minutes' AND u.t_now_utc - INTERVAL '90 seconds'
        GROUP BY 1, 2, 3
        """
    )

    # 9. FV conflict ETA margin (<= t_now - 90s)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_fv_margin AS
        WITH reg_keys AS (
            SELECT DISTINCT id, ride_instance_id, stop_seq, t_now_utc, t_sched_utc
            FROM {leg_table_name}
            WHERE train_cat IN ('RE', 'RB', 'S') AND COALESCE(n_conflict_fv_late, 0) > 0
        ),
        uniq_t AS (
            SELECT DISTINCT t_now_utc FROM reg_keys
        ),
        fv_obs AS (
            SELECT
                ut.t_now_utc,
                r.rid,
                ARG_MAX(
                    CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= ut.t_now_utc - INTERVAL '90 seconds'
                              THEN EXTRACT(EPOCH FROM (r.dep_act_utc - r.dep_plan_utc)) / 60.0
                         WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= ut.t_now_utc - INTERVAL '90 seconds'
                              THEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 END,
                    {{'ts': CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= ut.t_now_utc - INTERVAL '90 seconds' THEN r.dep_act_utc
                                  WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= ut.t_now_utc - INTERVAL '90 seconds' THEN r.arr_act_utc END,
                      'seq': r.seq}}
                ) AS fv_last_delay,
                MAX(CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= ut.t_now_utc - INTERVAL '90 seconds' THEN r.dep_act_utc
                         WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= ut.t_now_utc - INTERVAL '90 seconds' THEN r.arr_act_utc END) AS fv_obs_max_utc
            FROM uniq_t ut
            JOIN _batch_proc_sub r
              ON r.train_cat IN ('ICE', 'IC')
             AND (
                 (NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc BETWEEN ut.t_now_utc - INTERVAL '60 minutes' AND ut.t_now_utc - INTERVAL '90 seconds')
                 OR
                 (NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc BETWEEN ut.t_now_utc - INTERVAL '60 minutes' AND ut.t_now_utc - INTERVAL '90 seconds')
             )
            GROUP BY 1, 2
            HAVING fv_last_delay >= 10.0
        ),
        fv_stops AS (
            SELECT
                f.t_now_utc, f.rid AS fv_rid, s.eva_clean,
                COALESCE(s.arr_plan_utc, s.dep_plan_utc) AS fv_sched_utc,
                f.fv_last_delay, f.fv_obs_max_utc
            FROM fv_obs f
            JOIN _batch_proc_sub s ON s.rid = f.rid
            WHERE COALESCE(s.arr_plan_utc, s.dep_plan_utc) BETWEEN f.t_now_utc - INTERVAL '30 minutes' AND f.t_now_utc + INTERVAL '240 minutes'
        ),
        target_rem_stops AS (
            SELECT
                rk.id, rk.t_now_utc, rk.ride_instance_id AS rid, rk.t_sched_utc,
                m.eva_clean AS m_eva_clean, COALESCE(m.arr_plan_utc, m.dep_plan_utc) AS m_sched_utc
            FROM reg_keys rk
            JOIN _batch_proc_sub m
              ON rk.ride_instance_id = m.rid
             AND m.seq <= rk.stop_seq
             AND COALESCE(m.arr_plan_utc, m.dep_plan_utc) BETWEEN rk.t_now_utc - INTERVAL '10 minutes' AND rk.t_sched_utc
        ),
        margins AS (
            SELECT
                tr.id,
                tr.t_now_utc,
                fs.fv_obs_max_utc,
                (EXTRACT(EPOCH FROM (fs.fv_sched_utc - tr.m_sched_utc)) / 60.0) + fs.fv_last_delay AS eta_margin
            FROM target_rem_stops tr
            JOIN fv_stops fs
              ON tr.t_now_utc = fs.t_now_utc
             AND tr.m_eva_clean = fs.eva_clean
             AND fs.fv_rid != tr.rid
             AND fs.fv_sched_utc BETWEEN tr.m_sched_utc - INTERVAL '25 minutes' AND tr.m_sched_utc + INTERVAL '10 minutes'
             AND fs.fv_sched_utc BETWEEN tr.t_now_utc - INTERVAL '30 minutes' AND tr.t_sched_utc
        )
        SELECT
            id,
            t_now_utc,
            MAX(fv_obs_max_utc) AS ko_obs_max_utc,
            CAST(ARG_MIN(eta_margin, ABS(eta_margin)) AS FLOAT) AS fv_conflict_eta_margin
        FROM margins
        GROUP BY 1, 2
        """
    )

    # 10. IRIS ride & hub features for Oct/Nov rows (snapshot_ts <= t_now_utc AND m_ts_utc <= t_now_utc)
    if has_iris_rows:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _batch_iris_ride AS
            WITH iris_id AS (
                SELECT DISTINCT id, t_now_utc
                FROM {leg_table_name}
                WHERE service_date >= DATE '2026-10-01'
            ),
            ride_src AS (
                SELECT *
                FROM '{iris_path}'
                WHERE snapshot_ts <= {max_tnow_sql}
                  AND m_ts_utc <= {max_tnow_sql}
                  AND id IN (SELECT DISTINCT id FROM iris_id)
            ),
            per_msg AS (
                SELECT
                    u.id,
                    u.t_now_utc,
                    i.m_id,
                    MAX(i.snapshot_ts) AS msg_snap_max,
                    MAX(i.m_ts_utc) AS msg_mts_max,
                    ARG_MAX(i.m_ts_utc, i.snapshot_ts) AS m_ts_utc,
                    ARG_MAX(i.is_d, i.snapshot_ts) AS is_d,
                    ARG_MAX(i.is_q, i.snapshot_ts) AS is_q,
                    ARG_MAX(i.is_h, i.snapshot_ts) AS is_h,
                    ARG_MAX(i.is_cancel_sig, i.snapshot_ts) AS is_cancel_sig,
                    ARG_MAX(i.is_infra, i.snapshot_ts) AS is_infra,
                    ARG_MAX(i.is_const, i.snapshot_ts) AS is_const,
                    ARG_MAX(i.is_police, i.snapshot_ts) AS is_police,
                    ARG_MAX(i.is_tech, i.snapshot_ts) AS is_tech,
                    ARG_MAX(i.is_turn, i.snapshot_ts) AS is_turn,
                    ARG_MAX(i.is_wait, i.snapshot_ts) AS is_wait,
                    ARG_MAX(i.is_wx, i.snapshot_ts) AS is_wx,
                    ARG_MAX(i.is_stoerung, i.snapshot_ts) AS is_stoerung,
                    ARG_MAX(i.is_streik, i.snapshot_ts) AS is_streik,
                    ARG_MAX(i.is_info, i.snapshot_ts) AS is_info
                FROM iris_id u
                JOIN ride_src i
                  ON u.id = i.id
                 AND i.snapshot_ts <= u.t_now_utc
                 AND i.m_ts_utc <= u.t_now_utc
                GROUP BY 1, 2, 3
            )
            SELECT
                id,
                t_now_utc,
                MAX(msg_snap_max) AS iris_ride_ts_max,
                MAX(msg_mts_max) AS iris_ride_mts_max,
                CAST(COUNT(*) AS SMALLINT) AS iris_n_causes_ride,
                CAST(MAX(is_d) AS TINYINT) AS iris_has_d_code,
                CAST(MAX(is_q) AS TINYINT) AS iris_has_q_code,
                CAST(MAX(is_h) AS TINYINT) AS iris_has_h_code,
                CAST(MAX(is_cancel_sig) AS TINYINT) AS iris_has_cancel_code,
                CAST(GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - MAX(m_ts_utc))) / 60.0) AS FLOAT) AS iris_latest_age_min,
                CAST(MAX(is_infra) AS TINYINT) AS iris_ride_infra,
                CAST(MAX(is_const) AS TINYINT) AS iris_ride_construction,
                CAST(MAX(is_police) AS TINYINT) AS iris_ride_police_med,
                CAST(MAX(is_tech) AS TINYINT) AS iris_ride_tech_vehicle,
                CAST(MAX(is_turn) AS TINYINT) AS iris_ride_turnaround,
                CAST(MAX(is_wait) AS TINYINT) AS iris_ride_wait_conn,
                CAST(MAX(is_wx) AS TINYINT) AS iris_ride_weather,
                CAST(MAX(is_stoerung) AS TINYINT) AS iris_ride_stoerung,
                CAST(MAX(is_streik) AS TINYINT) AS iris_ride_streik,
                CAST(MAX(is_info) AS TINYINT) AS iris_ride_info,
                CAST(COALESCE(MAX(CASE WHEN is_infra = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_infra_decay,
                CAST(COALESCE(MAX(CASE WHEN is_const = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_construction_decay,
                CAST(COALESCE(MAX(CASE WHEN is_police = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_police_med_decay,
                CAST(COALESCE(MAX(CASE WHEN is_tech = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_tech_vehicle_decay,
                CAST(COALESCE(MAX(CASE WHEN is_turn = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_turnaround_decay,
                CAST(COALESCE(MAX(CASE WHEN is_wait = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_wait_conn_decay,
                CAST(COALESCE(MAX(CASE WHEN is_wx = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_weather_decay,
                CAST(COALESCE(MAX(CASE WHEN is_stoerung = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_stoerung_decay
            FROM per_msg
            GROUP BY 1, 2
            """
        )
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _batch_iris_hub AS
            WITH iris_eva AS (
                SELECT DISTINCT eva_clean, t_now_utc
                FROM {leg_table_name}
                WHERE service_date >= DATE '2026-10-01'
            ),
            hub_src AS (
                SELECT *
                FROM '{iris_path}'
                WHERE snapshot_ts >= GREATEST(TIMESTAMP '2026-10-01 00:00:00', {min_tnow_sql} - INTERVAL '3 hours')
                  AND snapshot_ts <= {max_tnow_sql}
                  AND m_ts_utc <= {max_tnow_sql}
            ),
            hub_msg AS (
                SELECT
                    u.eva_clean,
                    u.t_now_utc,
                    i.m_id,
                    MAX(i.snapshot_ts) AS msg_snap_max,
                    MAX(i.m_ts_utc) AS msg_mts_max,
                    MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '60 minutes' THEN 1 ELSE 0 END) AS in_60m,
                    MAX(i.is_infra) AS is_infra,
                    MAX(i.is_const) AS is_const,
                    MAX(i.is_police) AS is_police,
                    MAX(i.is_tech) AS is_tech,
                    MAX(i.is_turn) AS is_turn,
                    MAX(i.is_wait) AS is_wait,
                    MAX(i.is_wx) AS is_wx,
                    MAX(i.is_stoerung) AS is_stoerung,
                    MAX(i.is_info) AS is_info
                FROM iris_eva u
                JOIN hub_src i
                  ON u.eva_clean = i.eva_clean
                 AND i.snapshot_ts BETWEEN u.t_now_utc - INTERVAL '120 minutes' AND u.t_now_utc
                 AND i.m_ts_utc <= u.t_now_utc
                GROUP BY 1, 2, 3
            )
            SELECT
                eva_clean,
                t_now_utc,
                MAX(msg_snap_max) AS iris_hub_ts_max,
                MAX(msg_mts_max) AS iris_hub_mts_max,
                CAST(SUM(in_60m) AS SMALLINT) AS iris_hub_active_causes_60m,
                CAST(COUNT(*) AS SMALLINT) AS iris_hub_active_causes_120m,
                CAST(SUM(is_infra) AS SMALLINT) AS iris_hub_infra_cnt,
                CAST(SUM(is_const) AS SMALLINT) AS iris_hub_construction_cnt,
                CAST(SUM(is_police) AS SMALLINT) AS iris_hub_police_med_cnt,
                CAST(SUM(is_tech) AS SMALLINT) AS iris_hub_tech_vehicle_cnt,
                CAST(SUM(is_turn) AS SMALLINT) AS iris_hub_turnaround_cnt,
                CAST(SUM(is_wait) AS SMALLINT) AS iris_hub_wait_conn_cnt,
                CAST(SUM(is_wx) AS SMALLINT) AS iris_hub_weather_cnt,
                CAST(SUM(is_stoerung) AS SMALLINT) AS iris_hub_stoerung_cnt,
                CAST(SUM(is_info) AS SMALLINT) AS iris_hub_info_cnt
            FROM hub_msg
            GROUP BY 1, 2
            """
        )
    else:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE _batch_iris_ride (
                id VARCHAR, t_now_utc TIMESTAMP, iris_ride_ts_max TIMESTAMP, iris_ride_mts_max TIMESTAMP,
                iris_n_causes_ride SMALLINT, iris_has_d_code TINYINT, iris_has_q_code TINYINT,
                iris_has_h_code TINYINT, iris_has_cancel_code TINYINT, iris_latest_age_min FLOAT,
                iris_ride_infra TINYINT, iris_ride_construction TINYINT, iris_ride_police_med TINYINT,
                iris_ride_tech_vehicle TINYINT, iris_ride_turnaround TINYINT, iris_ride_wait_conn TINYINT,
                iris_ride_weather TINYINT, iris_ride_stoerung TINYINT, iris_ride_streik TINYINT, iris_ride_info TINYINT,
                iris_ride_infra_decay FLOAT, iris_ride_construction_decay FLOAT,
                iris_ride_police_med_decay FLOAT, iris_ride_tech_vehicle_decay FLOAT,
                iris_ride_turnaround_decay FLOAT, iris_ride_wait_conn_decay FLOAT,
                iris_ride_weather_decay FLOAT, iris_ride_stoerung_decay FLOAT
            )
            """
        )
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE _batch_iris_hub (
                eva_clean VARCHAR, t_now_utc TIMESTAMP, iris_hub_ts_max TIMESTAMP, iris_hub_mts_max TIMESTAMP,
                iris_hub_active_causes_60m SMALLINT, iris_hub_active_causes_120m SMALLINT,
                iris_hub_infra_cnt SMALLINT, iris_hub_construction_cnt SMALLINT,
                iris_hub_police_med_cnt SMALLINT, iris_hub_tech_vehicle_cnt SMALLINT,
                iris_hub_turnaround_cnt SMALLINT, iris_hub_wait_conn_cnt SMALLINT,
                iris_hub_weather_cnt SMALLINT, iris_hub_stoerung_cnt SMALLINT, iris_hub_info_cnt SMALLINT
            )
            """
        )

    # 11. Assemble final feature relation + audit timestamps
    assembled_sql = f"""
    WITH joined AS (
        SELECT
            s.*,
            COALESCE(s.lat, e.lat, g.lat, skg.lat, 51.16::DOUBLE) AS lat_f,
            COALESCE(s.lon, e.lon, g.lon, skg.lon, 10.45::DOUBLE) AS lon_f,
            COALESCE(e.wx_node_id, skg.wx_node_id, 'frankfurt') AS wx_node_id,
            COALESCE(g.distance_traveled_km, 0.0::FLOAT) AS dist_km_f,
            COALESCE(g.bearing_deg, 0.0::FLOAT) AS bearing_f,
            COALESCE(
                CASE WHEN s.t_sched_arr_utc IS NOT NULL AND s.t_sched_dep_utc IS NOT NULL
                     THEN CAST(EXTRACT(EPOCH FROM (s.t_sched_dep_utc - s.t_sched_arr_utc)) / 60.0 AS FLOAT)
                     ELSE NULL END,
                g.dwell_sched_min,
                0.0::FLOAT
            ) AS dwell_sched_min_f,
            COALESCE(ov.owner_idx, 0::SMALLINT) AS owner_idx_f,
            COALESCE(lrec.line_rec, crec.cat_rec, 0.0::FLOAT) AS line_avg_rec_per_stop,
            eb.eb_mean_delay,
            eb.eb_std_delay,
            eb.eb_p_gt6,
            eb.eb_p_gt15,
            eb.eb_p_cancel,
            eb.eb_p_b0,
            eb.eb_p_b1_2,
            eb.eb_p_b3_6,
            eb.eb_p_b6_13,
            eb.eb_p_b13_35,
            eb.eb_p_b35p,
            -- IRIS
            ir.iris_ride_ts_max,
            ir.iris_ride_mts_max,
            ih.iris_hub_ts_max,
            ih.iris_hub_mts_max,
            CASE WHEN s.service_date >= DATE '2026-10-01' THEN 1::TINYINT ELSE 0::TINYINT END AS has_iris_feed_f,
            COALESCE(ir.iris_n_causes_ride, 0::SMALLINT) AS iris_n_causes_ride_f,
            COALESCE(ir.iris_has_d_code, 0::TINYINT) AS iris_has_d_code_f,
            COALESCE(ir.iris_has_q_code, 0::TINYINT) AS iris_has_q_code_f,
            COALESCE(ir.iris_has_h_code, 0::TINYINT) AS iris_has_h_code_f,
            COALESCE(ir.iris_has_cancel_code, 0::TINYINT) AS iris_has_cancel_code_f,
            ir.iris_latest_age_min AS iris_latest_age_min_f,
            COALESCE(ih.iris_hub_active_causes_60m, 0::SMALLINT) AS iris_hub_active_causes_60m_f,
            COALESCE(ih.iris_hub_active_causes_120m, 0::SMALLINT) AS iris_hub_active_causes_120m_f,
            COALESCE(ir.iris_ride_infra, 0::TINYINT) AS iris_ride_infra_f,
            COALESCE(ir.iris_ride_construction, 0::TINYINT) AS iris_ride_construction_f,
            COALESCE(ir.iris_ride_police_med, 0::TINYINT) AS iris_ride_police_med_f,
            COALESCE(ir.iris_ride_tech_vehicle, 0::TINYINT) AS iris_ride_tech_vehicle_f,
            COALESCE(ir.iris_ride_turnaround, 0::TINYINT) AS iris_ride_turnaround_f,
            COALESCE(ir.iris_ride_wait_conn, 0::TINYINT) AS iris_ride_wait_conn_f,
            COALESCE(ir.iris_ride_weather, 0::TINYINT) AS iris_ride_weather_f,
            COALESCE(ir.iris_ride_stoerung, 0::TINYINT) AS iris_ride_stoerung_f,
            COALESCE(ir.iris_ride_streik, 0::TINYINT) AS iris_ride_streik_f,
            COALESCE(ir.iris_ride_info, 0::TINYINT) AS iris_ride_info_f,
            COALESCE(ir.iris_ride_infra_decay, 0.0::FLOAT) AS iris_ride_infra_decay_f,
            COALESCE(ir.iris_ride_construction_decay, 0.0::FLOAT) AS iris_ride_construction_decay_f,
            COALESCE(ir.iris_ride_police_med_decay, 0.0::FLOAT) AS iris_ride_police_med_decay_f,
            COALESCE(ir.iris_ride_tech_vehicle_decay, 0.0::FLOAT) AS iris_ride_tech_vehicle_decay_f,
            COALESCE(ir.iris_ride_turnaround_decay, 0.0::FLOAT) AS iris_ride_turnaround_decay_f,
            COALESCE(ir.iris_ride_wait_conn_decay, 0.0::FLOAT) AS iris_ride_wait_conn_decay_f,
            COALESCE(ir.iris_ride_weather_decay, 0.0::FLOAT) AS iris_ride_weather_decay_f,
            COALESCE(ir.iris_ride_stoerung_decay, 0.0::FLOAT) AS iris_ride_stoerung_decay_f,
            COALESCE(ih.iris_hub_infra_cnt, 0::SMALLINT) AS iris_hub_infra_cnt_f,
            COALESCE(ih.iris_hub_construction_cnt, 0::SMALLINT) AS iris_hub_construction_cnt_f,
            COALESCE(ih.iris_hub_police_med_cnt, 0::SMALLINT) AS iris_hub_police_med_cnt_f,
            COALESCE(ih.iris_hub_tech_vehicle_cnt, 0::SMALLINT) AS iris_hub_tech_vehicle_cnt_f,
            COALESCE(ih.iris_hub_turnaround_cnt, 0::SMALLINT) AS iris_hub_turnaround_cnt_f,
            COALESCE(ih.iris_hub_wait_conn_cnt, 0::SMALLINT) AS iris_hub_wait_conn_cnt_f,
            COALESCE(ih.iris_hub_weather_cnt, 0::SMALLINT) AS iris_hub_weather_cnt_f,
            COALESCE(ih.iris_hub_stoerung_cnt, 0::SMALLINT) AS iris_hub_stoerung_cnt_f,
            COALESCE(ih.iris_hub_info_cnt, 0::SMALLINT) AS iris_hub_info_cnt_f,
            -- Trajectory
            trj.traj_obs_max_utc,
            trj.d_obs_origin AS d_obs_origin_f,
            trj.d_obs_max_so_far AS d_obs_max_so_far_f,
            trj.d_obs_min_so_far AS d_obs_min_so_far_f,
            trj.d_obs_delta_3stops AS d_obs_delta_3stops_f,
            COALESCE(trj.n_stops_gained_delay, 0::SMALLINT) AS n_stops_gained_delay_f,
            trj.frac_stops_late AS frac_stops_late_f,
            -- Network shock
            hs.hub_obs_max_utc,
            hs.hub_late_15m AS hub_late_15m_f,
            hs.hub_late_60m AS hub_late_60m_f,
            hs.hub_late_180m AS hub_late_180m_f,
            CAST(hs.hub_late_15m - hs.hub_late_60m AS FLOAT) AS hub_shock_trend_f,
            hs.hub_p90_delay_60m AS hub_p90_delay_60m_f,
            hs.hub_cancel_rate_60m AS hub_cancel_rate_60m_f,
            ls.line_obs_max_utc,
            ls.line_cancel_rate_60m AS line_cancel_rate_60m_f,
            cs.seg_obs_max_utc,
            COALESCE(cs.seg_late_60m, ls.line_late_60m) AS corridor_late_60m_f,
            -- FV conflict ETA margin
            fvm.ko_obs_max_utc,
            fvm.fv_conflict_eta_margin AS fv_conflict_eta_margin_f,
            -- Umlauf
            COALESCE(um.umlauf_matched, 0::TINYINT) AS umlauf_matched_f,
            COALESCE(um.umlauf_score, 0.0::FLOAT) AS umlauf_score_f,
            COALESCE(um.umlauf_dwell_min, 0.0::FLOAT) AS umlauf_dwell_min_f,
            um.umlauf_d_obs AS umlauf_d_obs_f,
            um.umlauf_v_delay AS umlauf_v_delay_f,
            um.umlauf_pred_overrun_min AS umlauf_pred_overrun_min_f,
            COALESCE(um.umlauf_d_ris, 0.0::FLOAT) AS umlauf_d_ris_f,
            COALESCE(um.umlauf_is_canceled_ris, 0::TINYINT) AS umlauf_is_canceled_ris_f,
            um.umlauf_obs_max_utc,
            um.umlauf_ris_ts_utc,
            -- Topology
            COALESCE(seg_in.seg_tracks, seg_out.seg_tracks, hub.fb_tracks, 2.0::FLOAT) AS seg_tracks_f,
            COALESCE(seg_in.seg_single_track, seg_out.seg_single_track, hub.fb_single_track, 0::TINYINT) AS seg_single_track_f,
            COALESCE(seg_in.seg_has_passing_loop, seg_out.seg_has_passing_loop, hub.fb_has_passing_loop, 0::TINYINT) AS seg_has_passing_loop_f,
            COALESCE(seg_in.seg_has_nonstop_overtaking, seg_out.seg_has_nonstop_overtaking, hub.fb_has_nonstop_overtaking, 0::TINYINT) AS seg_has_nonstop_overtaking_f,
            COALESCE(seg_in.seg_is_nbs, seg_out.seg_is_nbs, hub.fb_is_nbs, 0::TINYINT) AS seg_is_nbs_f,
            COALESCE(seg_in.seg_has_mixed_traffic, seg_out.seg_has_mixed_traffic, hub.fb_has_mixed_traffic, 0::TINYINT) AS seg_has_mixed_traffic_f,
            COALESCE(seg_in.seg_sched_reserve_min, seg_out.seg_sched_reserve_min, hub.fb_sched_reserve_min, 0.0::FLOAT) AS seg_sched_reserve_min_f,
            COALESCE(seg_in.seg_sched_reserve_pct, seg_out.seg_sched_reserve_pct, hub.fb_sched_reserve_pct, 0.0::FLOAT) AS seg_sched_reserve_pct_f,
            COALESCE(seg_in.seg_haversine_km, seg_out.seg_haversine_km, hub.fb_haversine_km, 0.0::FLOAT) AS seg_haversine_km_f,
            COALESCE(seg_in.seg_maxspeed, seg_out.seg_maxspeed, hub.fb_maxspeed, 120.0::FLOAT) AS seg_maxspeed_f,
            COALESCE(hub.hub_in_deg, 2::SMALLINT) AS hub_in_deg_f,
            COALESCE(hub.hub_out_deg, 2::SMALLINT) AS hub_out_deg_f,
            COALESCE(hub.hub_n_platforms, 2::SMALLINT) AS hub_n_platforms_f,
            COALESCE(hub.hub_has_sbahn_and_fv, 0::TINYINT) AS hub_has_sbahn_and_fv_f
        FROM {leg_table_name} s
        LEFT JOIN ref_eva e ON s.eva_clean = e.eva_clean
        LEFT JOIN ref_sk_geo skg ON s.station_key = skg.station_key
        LEFT JOIN read_parquet('{ride_geom_path}') g ON s.ride_instance_id = g.rid AND s.stop_seq = g.seq
        LEFT JOIN ref_owner_vocab ov ON s.train_owner = ov.train_owner
        LEFT JOIN ref_cat_recovery crec ON s.train_cat = crec.train_cat
        LEFT JOIN ref_line_recovery lrec ON s.train_cat = lrec.train_cat AND s.line_number = lrec.line_clean
        LEFT JOIN _batch_eb_tbl eb
          ON s.station_key = eb.station_key AND s.train_cat = eb.train_cat
         AND s.tod_bucket = eb.tod_bucket AND s.is_weekend = eb.is_weekend
         AND s.stop_seq = eb.stop_seq AND s.line_number = eb.line_number
        LEFT JOIN _batch_iris_ride ir ON s.id = ir.id AND s.t_now_utc = ir.t_now_utc
        LEFT JOIN _batch_iris_hub ih ON s.eva_clean = ih.eva_clean AND s.t_now_utc = ih.t_now_utc
        LEFT JOIN _batch_traj trj ON s.ride_instance_id = trj.ride_instance_id AND s.stop_seq = trj.stop_seq AND s.t_now_utc = trj.t_now_utc
        LEFT JOIN _batch_hub_shock hs ON s.station_key = hs.station_key AND s.t_now_utc = hs.t_now_utc
        LEFT JOIN _batch_line_shock ls ON s.train_cat = ls.train_cat AND s.line_number = ls.line_number AND s.t_now_utc = ls.t_now_utc
        LEFT JOIN _batch_umlauf_live um ON s.ride_instance_id = um.b_rid AND s.t_now_utc = um.t_now_utc
        LEFT JOIN read_parquet('{ride_adj_path}') radj ON s.ride_instance_id = radj.rid AND s.stop_seq = radj.seq
        LEFT JOIN _batch_corridor_shock cs ON radj.prev_station_key = cs.from_sk AND s.station_key = cs.to_sk AND s.t_now_utc = cs.t_now_utc
        LEFT JOIN _batch_fv_margin fvm ON s.id = fvm.id AND s.t_now_utc = fvm.t_now_utc
        LEFT JOIN ref_corridor_seg seg_in ON radj.prev_station_key = seg_in.from_station_key AND s.station_key = seg_in.to_station_key
        LEFT JOIN ref_corridor_seg seg_out ON radj.prev_station_key IS NULL AND s.station_key = seg_out.from_station_key AND radj.next_station_key = seg_out.to_station_key
        LEFT JOIN ref_corridor_hub hub ON s.station_key = hub.station_key
    ),
    with_wx AS (
        SELECT
            j.*,
            wx.weather_ts_utc,
            CAST(CASE WHEN wx.weather_ts_utc IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_weather_f,
            wx.wx_temp_c,
            wx.wx_wind_gust_kmh,
            wx.wx_wind_speed_kmh,
            wx.wx_precip_mm,
            COALESCE(wx.wx_snow_flag, 0::TINYINT) AS wx_snow_flag_f
        FROM joined j
        LEFT JOIN ref_weather wx
          ON j.wx_node_id = wx.wx_node_id
         AND date_trunc('hour', j.t_now_utc) = wx.weather_ts_utc
    ),
    final AS (
        SELECT
            row_id,
            id,
            t_now_utc,
            -- Audit timestamps
            GREATEST(iris_ride_ts_max, iris_hub_ts_max) AS _audit_iris_ts_max,
            GREATEST(iris_ride_mts_max, iris_hub_mts_max) AS _audit_iris_mts_max,
            weather_ts_utc AS _audit_weather_ts_utc,
            umlauf_obs_max_utc AS _audit_umlauf_obs_max_utc,
            umlauf_ris_ts_utc AS _audit_umlauf_ris_ts_utc,
            GREATEST(traj_obs_max_utc, hub_obs_max_utc, line_obs_max_utc, seg_obs_max_utc, ko_obs_max_utc) AS _audit_proc_obs_max_utc,
            -- v1 Tier 1
            CAST(d_ris AS FLOAT) AS d_ris,
            CAST(d_obs_upstream AS FLOAT) AS d_obs_upstream,
            CAST(d_obs_arr_last AS FLOAT) AS d_obs_arr_last,
            CAST(d_obs_dep_last AS FLOAT) AS d_obs_dep_last,
            CAST(COALESCE(v_delay, 0.0) AS FLOAT) AS v_delay,
            CAST(dwell_recovery_min AS FLOAT) AS dwell_recovery_min,
            CAST(h_arr_min AS FLOAT) AS h_arr_min,
            CAST(LN(1.0 + GREATEST(0.0, h_arr_min)) AS FLOAT) AS log1p_h_arr_min,
            CAST(SQRT(GREATEST(0.0, h_arr_min)) AS FLOAT) AS sqrt_h_arr_min,
            CAST(ris_age_min AS FLOAT) AS ris_age_min,
            CAST(obs_age_min AS FLOAT) AS obs_age_min,
            CAST(has_ris_snapshot AS TINYINT) AS has_ris_snapshot,
            CAST(has_obs_upstream AS TINYINT) AS has_obs_upstream,
            CAST(is_platform_changed AS TINYINT) AS is_platform_changed,
            CAST(is_canceled_ris AS TINYINT) AS is_canceled_ris,
            CAST(COALESCE(hub_late_rate_at_tnow, 0.0) AS FLOAT) AS hub_late_rate_at_tnow,
            CAST(elapsed_stops AS SMALLINT) AS elapsed_stops,
            CAST(stops_remaining AS SMALLINT) AS stops_remaining,
            CAST(LEAST(32767, GREATEST(0, stop_seq)) AS SMALLINT) AS stop_seq,
            CAST(CAST(elapsed_stops AS DOUBLE) / GREATEST(1.0, CAST(elapsed_stops + stops_remaining AS DOUBLE)) AS FLOAT) AS frac_done,
            CAST(SIN(2.0 * PI() * (EXTRACT(HOUR FROM t_sched_local) * 60.0 + EXTRACT(MINUTE FROM t_sched_local)) / 1440.0) AS FLOAT) AS tod_sin,
            CAST(COS(2.0 * PI() * (EXTRACT(HOUR FROM t_sched_local) * 60.0 + EXTRACT(MINUTE FROM t_sched_local)) / 1440.0) AS FLOAT) AS tod_cos,
            CAST(is_weekend AS TINYINT) AS is_weekend,
            CAST(lat_f AS FLOAT) AS lat,
            CAST(lon_f AS FLOAT) AS lon,
            CAST(hist_sep_mean_delay AS FLOAT) AS hist_sep_mean_delay,
            CAST(hist_sep_gt6_rate AS FLOAT) AS hist_sep_gt6_rate,
            CAST(hist_sep_cancel_rate AS FLOAT) AS hist_sep_cancel_rate,
            dist_km_f AS dist_km,
            bearing_f AS bearing,
            dwell_sched_min_f AS dwell_sched_min,
            CAST(CASE WHEN train_cat IN ('RE', 'RB', 'S') THEN 1 ELSE 0 END AS TINYINT) AS is_regional,
            CAST(CASE train_cat
                WHEN 'ICE' THEN 1 WHEN 'IC' THEN 2 WHEN 'RE' THEN 3 WHEN 'RB' THEN 4 WHEN 'S' THEN 5 ELSE 0
            END AS TINYINT) AS cat_idx,
            owner_idx_f AS owner_idx,
            CAST(tod_bucket AS TINYINT) AS tod_bucket,
            CAST(eb_mean_delay AS FLOAT) AS eb_mean_delay,
            CAST(eb_std_delay AS FLOAT) AS eb_std_delay,
            CAST(eb_p_gt6 AS FLOAT) AS eb_p_gt6,
            CAST(eb_p_gt15 AS FLOAT) AS eb_p_gt15,
            CAST(eb_p_cancel AS FLOAT) AS eb_p_cancel,
            CAST(eb_p_b0 AS FLOAT) AS eb_p_b0,
            CAST(eb_p_b1_2 AS FLOAT) AS eb_p_b1_2,
            CAST(eb_p_b3_6 AS FLOAT) AS eb_p_b3_6,
            CAST(eb_p_b6_13 AS FLOAT) AS eb_p_b6_13,
            CAST(eb_p_b13_35 AS FLOAT) AS eb_p_b13_35,
            CAST(eb_p_b35p AS FLOAT) AS eb_p_b35p,
            CAST(d_ris - eb_mean_delay AS FLOAT) AS ris_minus_eb,
            has_iris_feed_f AS has_iris_feed,
            iris_n_causes_ride_f AS iris_n_causes_ride,
            iris_has_d_code_f AS iris_has_d_code,
            iris_has_q_code_f AS iris_has_q_code,
            iris_has_h_code_f AS iris_has_h_code,
            iris_has_cancel_code_f AS iris_has_cancel_code,
            iris_latest_age_min_f AS iris_latest_age_min,
            iris_hub_active_causes_60m_f AS iris_hub_active_causes_60m,
            iris_hub_active_causes_120m_f AS iris_hub_active_causes_120m,
            iris_ride_infra_f AS iris_ride_infra,
            iris_ride_construction_f AS iris_ride_construction,
            iris_ride_police_med_f AS iris_ride_police_med,
            iris_ride_tech_vehicle_f AS iris_ride_tech_vehicle,
            iris_ride_turnaround_f AS iris_ride_turnaround,
            iris_ride_wait_conn_f AS iris_ride_wait_conn,
            iris_ride_weather_f AS iris_ride_weather,
            iris_ride_infra_decay_f AS iris_ride_infra_decay,
            iris_ride_construction_decay_f AS iris_ride_construction_decay,
            iris_ride_police_med_decay_f AS iris_ride_police_med_decay,
            iris_ride_tech_vehicle_decay_f AS iris_ride_tech_vehicle_decay,
            iris_ride_turnaround_decay_f AS iris_ride_turnaround_decay,
            iris_ride_wait_conn_decay_f AS iris_ride_wait_conn_decay,
            iris_ride_weather_decay_f AS iris_ride_weather_decay,
            iris_hub_infra_cnt_f AS iris_hub_infra_cnt,
            iris_hub_construction_cnt_f AS iris_hub_construction_cnt,
            iris_hub_police_med_cnt_f AS iris_hub_police_med_cnt,
            iris_hub_tech_vehicle_cnt_f AS iris_hub_tech_vehicle_cnt,
            iris_hub_turnaround_cnt_f AS iris_hub_turnaround_cnt,
            iris_hub_wait_conn_cnt_f AS iris_hub_wait_conn_cnt,
            iris_hub_weather_cnt_f AS iris_hub_weather_cnt,
            -- v2 Tier 1 additions
            d_obs_origin_f AS d_obs_origin,
            d_obs_max_so_far_f AS d_obs_max_so_far,
            d_obs_min_so_far_f AS d_obs_min_so_far,
            d_obs_delta_3stops_f AS d_obs_delta_3stops,
            n_stops_gained_delay_f AS n_stops_gained_delay,
            frac_stops_late_f AS frac_stops_late,
            CAST(stops_remaining * line_avg_rec_per_stop AS FLOAT) AS rem_recovery_capacity,
            CAST(LN(1.0 + LEAST(720.0, GREATEST(0.0, h_arr_min))) AS FLOAT) AS h_arr_log1p,
            CAST(LEAST(210.0, GREATEST(0.0, h_arr_min)) AS FLOAT) AS h_arr_clamped_210,
            CAST(GREATEST(0.0, h_arr_min - 210.0) AS FLOAT) AS h_over_210,
            iris_ride_stoerung_f AS iris_ride_stoerung,
            iris_ride_streik_f AS iris_ride_streik,
            iris_ride_info_f AS iris_ride_info,
            iris_ride_stoerung_decay_f AS iris_ride_stoerung_decay,
            iris_hub_stoerung_cnt_f AS iris_hub_stoerung_cnt,
            iris_hub_info_cnt_f AS iris_hub_info_cnt,
            hub_late_15m_f AS hub_late_15m,
            hub_late_60m_f AS hub_late_60m,
            hub_late_180m_f AS hub_late_180m,
            hub_shock_trend_f AS hub_shock_trend,
            hub_p90_delay_60m_f AS hub_p90_delay_60m,
            hub_cancel_rate_60m_f AS hub_cancel_rate_60m,
            line_cancel_rate_60m_f AS line_cancel_rate_60m,
            corridor_late_60m_f AS corridor_late_60m,
            -- v1 Tier 2
            umlauf_matched_f AS umlauf_matched,
            umlauf_score_f AS umlauf_score,
            umlauf_dwell_min_f AS umlauf_dwell_min,
            umlauf_d_obs_f AS umlauf_d_obs,
            umlauf_d_ris_f AS umlauf_d_ris,
            umlauf_is_canceled_ris_f AS umlauf_is_canceled_ris,
            CAST(CASE WHEN umlauf_matched_f = 1 THEN
                GREATEST(0.0, COALESCE(umlauf_d_obs_f, umlauf_d_ris_f, 0.0) - GREATEST(5.0, 0.4 * umlauf_dwell_min_f))
                ELSE 0.0 END AS FLOAT) AS umlauf_inherited_lb,
            CAST(CASE WHEN umlauf_matched_f = 1 THEN
                1.0 / (1.0 + EXP(-(COALESCE(umlauf_d_obs_f, umlauf_d_ris_f, 0.0) - umlauf_dwell_min_f + 4.0) / 3.0))
                ELSE 0.0 END AS FLOAT) AS umlauf_short_turn_risk,
            seg_tracks_f AS seg_tracks,
            seg_single_track_f AS seg_single_track,
            seg_has_passing_loop_f AS seg_has_passing_loop,
            seg_has_nonstop_overtaking_f AS seg_has_nonstop_overtaking,
            seg_is_nbs_f AS seg_is_nbs,
            seg_has_mixed_traffic_f AS seg_has_mixed_traffic,
            seg_sched_reserve_min_f AS seg_sched_reserve_min,
            seg_sched_reserve_pct_f AS seg_sched_reserve_pct,
            seg_haversine_km_f AS seg_haversine_km,
            seg_maxspeed_f AS seg_maxspeed,
            hub_in_deg_f AS hub_in_deg,
            hub_out_deg_f AS hub_out_deg,
            hub_n_platforms_f AS hub_n_platforms,
            hub_has_sbahn_and_fv_f AS hub_has_sbahn_and_fv,
            CAST(stops_remaining * seg_sched_reserve_min_f AS FLOAT) AS rem_reserve_est,
            CAST(COALESCE(n_conflict_fv_late, 0) AS SMALLINT) AS n_conflict_fv_late,
            CAST(COALESCE(max_conflict_fv_delay, 0.0) AS FLOAT) AS max_conflict_fv_delay,
            CAST(COALESCE(knockon_upstream_ice_late, 0) AS TINYINT) AS knockon_upstream_ice_late,
            CAST(
                (CASE WHEN train_cat IN ('RE', 'RB', 'S') THEN 1.0 ELSE 0.0 END)
                * seg_has_nonstop_overtaking_f
                * COALESCE(n_conflict_fv_late, 0)
                * (1.0 + seg_single_track_f)
            AS FLOAT) AS overtake_vulnerability,
            has_weather_f AS has_weather,
            wx_temp_c,
            wx_wind_gust_kmh,
            wx_wind_speed_kmh,
            wx_precip_mm,
            wx_snow_flag_f AS wx_snow_flag,
            CAST(COALESCE(GREATEST(0.0, wx_wind_gust_kmh - 55.0) * seg_is_nbs_f, 0.0) AS FLOAT) AS wx_storm_nbs_risk,
            CAST(CASE WHEN wx_temp_c IS NOT NULL AND wx_temp_c <= 2.0
                      THEN (2.0 - wx_temp_c) * (1.0 + 2.0 * wx_snow_flag_f + LEAST(COALESCE(wx_precip_mm, 0.0), 5.0))
                      ELSE 0.0 END AS FLOAT) AS wx_switch_freeze_risk,
            CAST(CASE WHEN wx_temp_c IS NOT NULL THEN GREATEST(0.0, wx_temp_c - 28.0) ELSE 0.0 END AS FLOAT) AS wx_heat_rail_risk,
            -- v2 Tier 2 additions
            fv_conflict_eta_margin_f AS fv_conflict_eta_margin,
            umlauf_v_delay_f AS umlauf_v_delay,
            umlauf_pred_overrun_min_f AS umlauf_pred_overrun_min
        FROM with_wx
    )
    SELECT * FROM final
    ORDER BY row_id
    """
    con.execute(f"CREATE OR REPLACE TEMP TABLE _batch_feat_full AS {assembled_sql}")

    audit = con.execute(
        """
        SELECT
            COUNT(*) AS n_rows,
            SUM(CASE WHEN _audit_iris_ts_max > t_now_utc THEN 1 ELSE 0 END) AS iris_ts_leak,
            SUM(CASE WHEN _audit_iris_mts_max > t_now_utc THEN 1 ELSE 0 END) AS iris_mts_leak,
            SUM(CASE WHEN _audit_weather_ts_utc > t_now_utc THEN 1 ELSE 0 END) AS wx_leak,
            SUM(CASE WHEN _audit_umlauf_obs_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END) AS umlauf_obs_leak,
            SUM(CASE WHEN _audit_umlauf_ris_ts_utc > t_now_utc THEN 1 ELSE 0 END) AS umlauf_ris_leak,
            SUM(CASE WHEN _audit_proc_obs_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END) AS proc_obs_leak
        FROM _batch_feat_full
        """
    ).fetchall()[0]
    audit_dict = {
        "n_rows": int(audit[0]),
        "iris_ts_leak": int(audit[1]),
        "iris_mts_leak": int(audit[2]),
        "wx_leak": int(audit[3]),
        "umlauf_obs_leak": int(audit[4]),
        "umlauf_ris_leak": int(audit[5]),
        "proc_obs_leak": int(audit[6]),
    }
    for lk_k, lk_v in audit_dict.items():
        if lk_k != "n_rows" and lk_v != 0:
            raise AssertionError(f"Causal leakage detected ({lk_k}={lk_v}): {audit_dict}")

    con.unregister("_batch_eb_tbl")
    for tname in (
        "_batch_proc_sub",
        "_batch_umlauf_live",
        "_batch_traj",
        "_batch_hub_shock",
        "_batch_line_shock",
        "_batch_corridor_shock",
        "_batch_fv_margin",
        "_batch_iris_ride",
        "_batch_iris_hub",
    ):
        con.execute(f"DROP TABLE {tname}")

    feat_cols_sql = ", ".join(ALL_COLS)
    rel = con.sql(f"SELECT row_id, id, t_now_utc, {feat_cols_sql} FROM _batch_feat_full ORDER BY row_id")
    return rel, audit_dict


# ---------------------------------------------------------------------------
# Build Single-Leg Snapshot Feature Tables
# ---------------------------------------------------------------------------


def build_snapshot_feature_table(
    con: duckdb.DuckDBPyConnection,
    split_name: str,
    snap_path: Path,
    out_path: Path,
    refs: dict[str, Any],
    eb_model: dict[str, Any],
    chunk_size: int = 1_000_000,
) -> dict[str, Any]:
    t0 = time.time()
    n_total = pq.ParquetFile(snap_path).metadata.num_rows
    n_chunks = (n_total + chunk_size - 1) // chunk_size
    print(f"\n[{split_name}] Building {out_path.name} ({n_total:,} rows in {n_chunks} chunk(s))...", flush=True)

    target_schema = pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("t_now_utc", pa.timestamp("us")),
        ]
        + [
            pa.field(
                c,
                pa.int8() if c in INT8_COLS else (pa.int16() if c in INT16_COLS else pa.float32()),
                nullable=True,
            )
            for c in ALL_COLS
        ]
    )

    writer: pq.ParquetWriter | None = None
    audit_sum = {
        "n_rows": 0,
        "iris_ts_leak": 0,
        "iris_mts_leak": 0,
        "wx_leak": 0,
        "umlauf_obs_leak": 0,
        "umlauf_ris_leak": 0,
        "proc_obs_leak": 0,
    }
    feat_cols_sql = ", ".join(ALL_COLS)

    for c_idx in range(n_chunks):
        tc = time.time()
        r0 = c_idx * chunk_size
        r1 = min(n_total, (c_idx + 1) * chunk_size) - 1

        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _snap_chunk AS
            SELECT
                file_row_number AS row_id,
                id,
                ride_instance_id,
                service_date,
                t_now_utc,
                t_sched_arr_utc AS t_sched_utc,
                t_sched_arr_local AS t_sched_local,
                t_sched_arr_utc,
                t_sched_dep_utc,
                h_arr_min,
                COALESCE(station_key, '') AS station_key,
                ltrim(eva, '0') AS eva_clean,
                lat,
                lon,
                train_cat,
                COALESCE(line_number, '') AS line_number,
                COALESCE(train_owner, '') AS train_owner,
                stop_seq,
                tod_bucket,
                is_weekend,
                has_ris_snapshot,
                ris_age_min,
                d_ris,
                is_canceled_ris,
                is_platform_changed,
                has_obs_upstream,
                obs_age_min,
                d_obs_upstream,
                d_obs_arr_last,
                d_obs_dep_last,
                v_delay,
                dwell_recovery_min,
                elapsed_stops,
                stops_remaining,
                knockon_upstream_ice_late,
                n_conflict_fv_late,
                max_conflict_fv_delay,
                hub_late_rate_at_tnow,
                CAST(hist_sep_mean_delay AS FLOAT) AS hist_sep_mean_delay,
                CAST(hist_sep_gt6_rate AS FLOAT) AS hist_sep_gt6_rate,
                CAST(hist_sep_cancel_rate AS FLOAT) AS hist_sep_cancel_rate
            FROM read_parquet('{snap_path}', file_row_number=true)
            WHERE file_row_number BETWEEN {r0} AND {r1}
            """
        )

        bounds = con.execute("SELECT MIN(t_now_utc), MAX(t_now_utc) FROM _snap_chunk").fetchall()[0]
        min_tnow, max_tnow = str(bounds[0]), str(bounds[1])

        _rel, audit_c = build_leg_features_sql_v2(
            con,
            "_snap_chunk",
            refs,
            eb_model,
            min_tnow_str=min_tnow,
            max_tnow_str=max_tnow,
        )
        for k in audit_sum:
            audit_sum[k] += audit_c[k]

        chunk_pq = refs["tmp_dir"] / f"_chunk_{split_name}_{c_idx}.parquet"
        con.execute(
            f"COPY (SELECT id, t_now_utc, {feat_cols_sql} FROM _batch_feat_full ORDER BY row_id) "
            f"TO '{chunk_pq}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 3)"
        )
        pf_c = pq.ParquetFile(chunk_pq)
        for batch in pf_c.iter_batches(batch_size=100_000):
            tbl = pa.Table.from_batches([batch]).cast(target_schema)
            if writer is None:
                writer = pq.ParquetWriter(out_path, target_schema, compression="zstd", compression_level=3)
            writer.write_table(tbl)
        chunk_pq.unlink(missing_ok=True)

        con.execute("DROP TABLE _snap_chunk")
        con.execute("DROP TABLE _batch_feat_full")
        print(
            f"[{split_name}] Chunk {c_idx + 1}/{n_chunks} (rows {r0:,}..{r1:,}): "
            f"{audit_c['n_rows']:,} rows in {time.time() - tc:.2f}s",
            flush=True,
        )

    if writer is not None:
        writer.close()

    assert audit_sum["n_rows"] == n_total, f"{split_name} count mismatch: {audit_sum['n_rows']} vs {n_total}"
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[{split_name}] Wrote {audit_sum['n_rows']:,} rows ({size_mb:.1f} MiB) in {time.time() - t0:.2f}s.", flush=True)
    return {"rows": audit_sum["n_rows"], "size_mb": round(size_mb, 2), "audit": audit_sum}


# ---------------------------------------------------------------------------
# Build Transfers & Sample Routes Feature Tables (Exact _A/_B and _arr/_dep)
# ---------------------------------------------------------------------------


def _enrich_missing_leg_kinematics(
    con: duckdb.DuckDBPyConnection,
    raw_legs_table: str,
    out_legs_table: str,
    refs: dict[str, Any],
) -> None:
    """Compute causal missing kinematics for Nov 24..30 legs (transfers / sample_routes)."""
    bounds = con.execute(f"SELECT MIN(t_now_utc), MAX(t_now_utc) FROM {raw_legs_table}").fetchall()[0]
    max_tnow = str(bounds[1])
    owner_line_path = refs["owner_line_path"]
    owner_num_path = refs["owner_num_path"]

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _nov_rail_ctx AS
        SELECT
            p.id,
            regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
            CAST(p.train_line_station_num AS INTEGER) AS seq,
            ltrim(p.eva, '0') AS eva_clean,
            e.station_key,
            {map_train_cat_sql('p.train_type')} AS train_cat,
            timezone('UTC', timezone('Europe/Berlin', p.arrival_planned_time)) AS arr_plan_utc,
            timezone('UTC', timezone('Europe/Berlin', COALESCE(p.arrival_change_time, p.arrival_planned_time))) AS arr_act_utc,
            timezone('UTC', timezone('Europe/Berlin', p.departure_planned_time)) AS dep_plan_utc,
            timezone('UTC', timezone('Europe/Berlin', COALESCE(p.departure_change_time, p.departure_planned_time))) AS dep_act_utc,
            COALESCE(p.arrival_is_canceled, false) AS arr_canceled,
            COALESCE(p.departure_is_canceled, false) AS dep_canceled
        FROM '{PROC_FILES[11]}' p
        JOIN ref_eva e ON ltrim(p.eva, '0') = e.eva_clean
        WHERE p.train_type != 'Bus' AND NOT COALESCE(p.is_additional_stop, false)
          AND (
              p.arrival_planned_time >= TIMESTAMP '2026-11-22 12:00:00'
              OR p.departure_planned_time >= TIMESTAMP '2026-11-22 12:00:00'
          )
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _nov_chg_ctx AS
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
            departure_change_platform,
            train_owner AS ris_train_owner
        FROM '{CHG_FILES[11]}'
        WHERE snapshot_timestamp >= TIMESTAMP '2026-11-22 00:00:00'
          AND snapshot_timestamp <= TIMESTAMP '{max_tnow}'
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {out_legs_table} AS
        WITH uniq_keys AS (
            SELECT DISTINCT
                id, ride_instance_id, service_date, t_now_utc, t_sched_utc, t_sched_local,
                COALESCE(station_key, '') AS station_key, train_type, train_cat, line_number, train_number, stop_seq, is_arr
            FROM {raw_legs_table}
        ),
        sched_info AS (
            SELECT id, ANY_VALUE(eva_clean) AS eva_clean,
                   ANY_VALUE(arr_plan_utc) AS t_sched_arr_utc,
                   ANY_VALUE(dep_plan_utc) AS t_sched_dep_utc
            FROM _nov_rail_ctx
            WHERE id IN (SELECT DISTINCT id FROM uniq_keys)
            GROUP BY 1
        ),
        ris_join AS (
            SELECT
                u.id, u.t_now_utc, u.is_arr, u.t_sched_utc,
                ch.ris_ts_utc,
                ch.ris_arr_chg_utc, ch.ris_dep_chg_utc,
                ch.arrival_change_status, ch.departure_change_status,
                ch.arrival_planned_platform, ch.arrival_change_platform,
                ch.departure_planned_platform, ch.departure_change_platform,
                ch.ris_train_owner
            FROM uniq_keys u
            ASOF LEFT JOIN _nov_chg_ctx ch
              ON u.id = ch.id AND u.t_now_utc >= ch.ris_ts_utc
        ),
        up_raw AS (
            SELECT
                u.id, u.t_now_utc, u.is_arr, r.seq AS u_seq,
                CASE WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                     THEN r.arr_act_utc END AS u_arr_ts,
                CASE WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                     THEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 END AS u_arr_d,
                CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                     THEN r.dep_act_utc END AS u_dep_ts,
                CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds'
                     THEN EXTRACT(EPOCH FROM (r.dep_act_utc - r.dep_plan_utc)) / 60.0 END AS u_dep_d
            FROM uniq_keys u
            JOIN _nov_rail_ctx r
              ON u.ride_instance_id = r.rid
             AND r.seq < u.stop_seq
             AND LEAST(COALESCE(r.arr_act_utc, r.dep_act_utc), COALESCE(r.dep_act_utc, r.arr_act_utc)) <= u.t_now_utc - INTERVAL '90 seconds'
        ),
        up_valid AS (
            SELECT id, t_now_utc, is_arr, u_seq,
                   COALESCE(u_dep_ts, u_arr_ts) AS obs_ts,
                   COALESCE(u_dep_d, u_arr_d) AS obs_d,
                   u_arr_ts, u_arr_d, u_dep_ts, u_dep_d
            FROM up_raw
            WHERE u_arr_ts IS NOT NULL OR u_dep_ts IS NOT NULL
        ),
        up_agg AS (
            SELECT
                id, t_now_utc, is_arr,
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
            GROUP BY 1, 2, 3
        ),
        uniq_st_t AS (
            SELECT DISTINCT station_key, t_now_utc FROM uniq_keys
        ),
        hub_pulse AS (
            SELECT
                st.station_key, st.t_now_utc,
                CAST(AVG(CASE WHEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 >= 6.0 THEN 1.0 ELSE 0.0 END) AS FLOAT) AS hub_late_rate_at_tnow
            FROM uniq_st_t st
            JOIN _nov_rail_ctx r
              ON st.station_key = r.station_key
             AND r.arr_act_utc BETWEEN st.t_now_utc - INTERVAL '60 minutes' AND st.t_now_utc - INTERVAL '90 seconds'
            WHERE NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL
            GROUP BY 1, 2
        ),
        uniq_t AS (
            SELECT DISTINCT t_now_utc FROM uniq_keys WHERE train_cat IN ('RE', 'RB', 'S')
        ),
        fv_obs AS (
            SELECT
                ut.t_now_utc,
                r.rid,
                ARG_MAX(
                    CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= ut.t_now_utc - INTERVAL '90 seconds'
                              THEN EXTRACT(EPOCH FROM (r.dep_act_utc - r.dep_plan_utc)) / 60.0
                         WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= ut.t_now_utc - INTERVAL '90 seconds'
                              THEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 END,
                    {{'ts': CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= ut.t_now_utc - INTERVAL '90 seconds' THEN r.dep_act_utc
                                  WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= ut.t_now_utc - INTERVAL '90 seconds' THEN r.arr_act_utc END,
                      'seq': r.seq}}
                ) AS fv_last_delay
            FROM uniq_t ut
            JOIN _nov_rail_ctx r
              ON r.train_cat IN ('ICE', 'IC')
             AND (
                 (NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc BETWEEN ut.t_now_utc - INTERVAL '60 minutes' AND ut.t_now_utc - INTERVAL '90 seconds')
                 OR
                 (NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc BETWEEN ut.t_now_utc - INTERVAL '60 minutes' AND ut.t_now_utc - INTERVAL '90 seconds')
             )
            GROUP BY 1, 2
            HAVING fv_last_delay >= 10.0
        ),
        fv_stops AS (
            SELECT f.t_now_utc, f.rid AS fv_rid, s.eva_clean,
                   COALESCE(s.arr_plan_utc, s.dep_plan_utc) AS fv_sched_utc,
                   f.fv_last_delay
            FROM fv_obs f
            JOIN _nov_rail_ctx s ON s.rid = f.rid
            WHERE COALESCE(s.arr_plan_utc, s.dep_plan_utc) BETWEEN f.t_now_utc - INTERVAL '30 minutes' AND f.t_now_utc + INTERVAL '240 minutes'
        ),
        target_rem_stops AS (
            SELECT u.id, u.t_now_utc, u.is_arr, u.ride_instance_id AS rid, u.t_sched_utc,
                   m.eva_clean AS m_eva_clean, COALESCE(m.arr_plan_utc, m.dep_plan_utc) AS m_sched_utc
            FROM uniq_keys u
            JOIN _nov_rail_ctx m
              ON u.ride_instance_id = m.rid
             AND m.seq <= u.stop_seq
             AND COALESCE(m.arr_plan_utc, m.dep_plan_utc) BETWEEN u.t_now_utc - INTERVAL '10 minutes' AND u.t_sched_utc
            WHERE u.train_cat IN ('RE', 'RB', 'S')
        ),
        ko_agg AS (
            SELECT
                tr.id, tr.t_now_utc, tr.is_arr,
                CAST(COUNT(DISTINCT fs.fv_rid) AS SMALLINT) AS n_conflict_fv_late,
                CAST(MAX(fs.fv_last_delay) AS FLOAT) AS max_conflict_fv_delay
            FROM target_rem_stops tr
            JOIN fv_stops fs
              ON tr.t_now_utc = fs.t_now_utc
             AND tr.m_eva_clean = fs.eva_clean
             AND fs.fv_rid != tr.rid
             AND fs.fv_sched_utc BETWEEN tr.m_sched_utc - INTERVAL '25 minutes' AND tr.m_sched_utc + INTERVAL '10 minutes'
             AND fs.fv_sched_utc BETWEEN tr.t_now_utc - INTERVAL '30 minutes' AND tr.t_sched_utc
            GROUP BY 1, 2, 3
        )
        SELECT
            r.row_id,
            r.id,
            r.ride_instance_id,
            r.service_date,
            r.t_now_utc,
            r.t_sched_utc,
            r.t_sched_local,
            si.t_sched_arr_utc,
            si.t_sched_dep_utc,
            CAST(EXTRACT(EPOCH FROM (r.t_sched_utc - r.t_now_utc)) / 60.0 AS FLOAT) AS h_arr_min,
            r.station_key,
            COALESCE(r.eva_clean, si.eva_clean) AS eva_clean,
            r.lat,
            r.lon,
            r.train_cat,
            r.line_number,
            COALESCE(rj.ris_train_owner, ol.train_owner, onum.train_owner, '') AS train_owner,
            r.stop_seq,
            CAST({tod_sql('r.t_sched_local')} AS TINYINT) AS tod_bucket,
            CAST(CASE WHEN EXTRACT(ISODOW FROM r.t_sched_local) >= 6 THEN 1 ELSE 0 END AS TINYINT) AS is_weekend,
            CAST(CASE WHEN rj.ris_ts_utc IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_ris_snapshot,
            CAST(CASE WHEN rj.ris_ts_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (r.t_now_utc - rj.ris_ts_utc)) / 60.0 ELSE NULL END AS FLOAT) AS ris_age_min,
            CAST(COALESCE(
                CASE WHEN r.is_arr AND rj.ris_arr_chg_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (rj.ris_arr_chg_utc - r.t_sched_utc)) / 60.0
                     WHEN NOT r.is_arr AND rj.ris_dep_chg_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (rj.ris_dep_chg_utc - r.t_sched_utc)) / 60.0
                     ELSE 0.0 END,
                0.0) AS FLOAT) AS d_ris,
            CAST(CASE WHEN (r.is_arr AND rj.arrival_change_status = 'c') OR (NOT r.is_arr AND rj.departure_change_status = 'c') THEN 1 ELSE 0 END AS TINYINT) AS is_canceled_ris,
            CAST(CASE WHEN (r.is_arr AND rj.arrival_change_platform IS NOT NULL AND (rj.arrival_planned_platform IS NULL OR rj.arrival_change_platform != rj.arrival_planned_platform))
                        OR (NOT r.is_arr AND rj.departure_change_platform IS NOT NULL AND (rj.departure_planned_platform IS NULL OR rj.departure_change_platform != rj.departure_planned_platform))
                      THEN 1 ELSE 0 END AS TINYINT) AS is_platform_changed,
            CAST(CASE WHEN ua.id IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_obs_upstream,
            CAST(CASE WHEN ua.t_actual_used_max_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (r.t_now_utc - ua.t_actual_used_max_utc)) / 60.0 ELSE NULL END AS FLOAT) AS obs_age_min,
            CAST(ua.d_obs_upstream AS FLOAT) AS d_obs_upstream,
            CAST(ua.d_obs_arr_last AS FLOAT) AS d_obs_arr_last,
            CAST(ua.d_obs_dep_last AS FLOAT) AS d_obs_dep_last,
            CAST(CASE WHEN ua.id IS NOT NULL AND ua.t_actual_used_max_utc > ua.t_obs_first_utc
                       AND EXTRACT(EPOCH FROM (ua.t_actual_used_max_utc - ua.t_obs_first_utc)) / 60.0 >= 5.0
                      THEN (ua.d_obs_upstream - ua.d_obs_first) / (EXTRACT(EPOCH FROM (ua.t_actual_used_max_utc - ua.t_obs_first_utc)) / 60.0)
                      ELSE 0.0 END AS FLOAT) AS v_delay,
            CAST(ua.dwell_recovery_min AS FLOAT) AS dwell_recovery_min,
            CAST(COALESCE(ua.elapsed_stops, 0) AS SMALLINT) AS elapsed_stops,
            CAST(CASE WHEN ua.last_obs_seq IS NOT NULL THEN r.stop_seq - ua.last_obs_seq ELSE r.stop_seq END AS SMALLINT) AS stops_remaining,
            CAST(CASE WHEN r.train_cat IN ('RE', 'RB', 'S') AND COALESCE(ko.n_conflict_fv_late, 0) > 0 THEN 1 ELSE 0 END AS TINYINT) AS knockon_upstream_ice_late,
            CAST(COALESCE(ko.n_conflict_fv_late, 0) AS SMALLINT) AS n_conflict_fv_late,
            CAST(COALESCE(ko.max_conflict_fv_delay, 0.0) AS FLOAT) AS max_conflict_fv_delay,
            CAST(COALESCE(hp.hub_late_rate_at_tnow, 0.0) AS FLOAT) AS hub_late_rate_at_tnow,
            COALESCE(sp.hist_sep_mean_delay, ccat.cat_mean_delay) AS hist_sep_mean_delay,
            COALESCE(sp.hist_sep_gt6_rate, ccat.cat_gt6_rate) AS hist_sep_gt6_rate,
            COALESCE(sp.hist_sep_cancel_rate, ccat.cat_cancel_rate) AS hist_sep_cancel_rate
        FROM {raw_legs_table} r
        LEFT JOIN sched_info si ON r.id = si.id
        LEFT JOIN ris_join rj ON r.id = rj.id AND r.t_now_utc = rj.t_now_utc AND r.is_arr = rj.is_arr
        LEFT JOIN up_agg ua ON r.id = ua.id AND r.t_now_utc = ua.t_now_utc AND r.is_arr = ua.is_arr
        LEFT JOIN hub_pulse hp ON r.station_key = hp.station_key AND r.t_now_utc = hp.t_now_utc
        LEFT JOIN ko_agg ko ON r.id = ko.id AND r.t_now_utc = ko.t_now_utc AND r.is_arr = ko.is_arr
        LEFT JOIN '{owner_line_path}' ol ON r.train_type = ol.train_type AND r.line_number = ol.line_clean
        LEFT JOIN '{owner_num_path}' onum ON r.train_type = onum.train_type AND r.train_number = onum.train_number
        LEFT JOIN ref_sep_priors sp ON r.station_key = sp.station_key AND r.train_cat = sp.train_cat
        LEFT JOIN sep_cat_prior ccat ON r.train_cat = ccat.train_cat
        ORDER BY r.row_id
        """
    )
    con.execute("DROP TABLE _nov_rail_ctx")
    con.execute("DROP TABLE _nov_chg_ctx")


def build_transfers_feature_table(
    con: duckdb.DuckDBPyConnection,
    refs: dict[str, Any],
    eb_model: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.time()
    tr_path = SNAPSHOT_PATHS["transfers_test"]
    out_path = OUTPUT_PATHS["transfers_test"]
    n_total = pq.ParquetFile(tr_path).metadata.num_rows
    print(f"\n[transfers_test] Building {out_path.name} ({n_total:,} pairs)...", flush=True)

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tr_uniq_raw AS
        WITH all_legs AS (
            SELECT
                id_A AS id, ride_instance_id_A AS ride_instance_id, service_date, t_now_utc,
                t_sched_arr_A_utc AS t_sched_utc, hub_station_key AS station_key,
                ltrim(eva_A, '0') AS eva_clean, hub_lat AS lat, hub_lon AS lon,
                train_type_A AS train_type, train_cat_A AS train_cat, line_A AS line_number,
                train_number_A AS train_number, seq_A AS stop_seq, true AS is_arr
            FROM '{tr_path}'
            UNION ALL
            SELECT
                id_B AS id, ride_instance_id_B AS ride_instance_id, service_date, t_now_utc,
                t_sched_dep_B_utc AS t_sched_utc, hub_station_key AS station_key,
                ltrim(eva_B, '0') AS eva_clean, hub_lat AS lat, hub_lon AS lon,
                train_type_B AS train_type, train_cat_B AS train_cat, line_B AS line_number,
                train_number_B AS train_number, seq_B AS stop_seq, false AS is_arr
            FROM '{tr_path}'
        )
        SELECT
            ROW_NUMBER() OVER () - 1 AS row_id,
            id,
            ANY_VALUE(ride_instance_id) AS ride_instance_id,
            ANY_VALUE(service_date) AS service_date,
            t_now_utc,
            ANY_VALUE(t_sched_utc) AS t_sched_utc,
            timezone('Europe/Berlin', ANY_VALUE(t_sched_utc)) AS t_sched_local,
            ANY_VALUE(station_key) AS station_key,
            ANY_VALUE(eva_clean) AS eva_clean,
            ANY_VALUE(lat) AS lat,
            ANY_VALUE(lon) AS lon,
            ANY_VALUE(train_type) AS train_type,
            ANY_VALUE(train_cat) AS train_cat,
            UPPER(REGEXP_REPLACE(COALESCE(ANY_VALUE(line_number), ''), '\\s+', '', 'g')) AS line_number,
            COALESCE(ANY_VALUE(train_number), '') AS train_number,
            ANY_VALUE(stop_seq) AS stop_seq,
            is_arr
        FROM all_legs
        GROUP BY id, t_now_utc, is_arr
        """
    )

    _enrich_missing_leg_kinematics(con, "_tr_uniq_raw", "_tr_uniq_enriched", refs)
    bounds = con.execute("SELECT MIN(t_now_utc), MAX(t_now_utc) FROM _tr_uniq_enriched").fetchall()[0]
    rel, audit = build_leg_features_sql_v2(
        con,
        "_tr_uniq_enriched",
        refs,
        eb_model,
        min_tnow_str=str(bounds[0]),
        max_tnow_str=str(bounds[1]),
    )
    con.register("_tr_leg_feats_rel", rel)

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE _tr_leg_keyed AS
        SELECT u.is_arr, f.*
        FROM _tr_leg_feats_rel f
        JOIN _tr_uniq_raw u ON f.row_id = u.row_id
        """
    )
    a_cols = ", ".join(f"fa.{c} AS {c}_A" for c in ALL_COLS)
    b_cols = ", ".join(f"fb.{c} AS {c}_B" for c in ALL_COLS)
    con.execute(
        f"""
        COPY (
            SELECT
                t.id_A,
                t.id_B,
                t.t_now_utc,
                {a_cols},
                {b_cols}
            FROM read_parquet('{tr_path}', file_row_number=true) t
            JOIN _tr_leg_keyed fa ON t.id_A = fa.id AND t.t_now_utc = fa.t_now_utc AND fa.is_arr = true
            JOIN _tr_leg_keyed fb ON t.id_B = fb.id AND t.t_now_utc = fb.t_now_utc AND fb.is_arr = false
            ORDER BY t.file_row_number
        ) TO '{out_path}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 3)
        """
    )
    written = pq.ParquetFile(out_path).metadata.num_rows

    assert written == n_total, f"transfers_test count mismatch: {written} vs {n_total}"
    con.unregister("_tr_leg_feats_rel")
    for tbl_name in ("_tr_uniq_raw", "_tr_uniq_enriched", "_batch_feat_full", "_tr_leg_keyed"):
        con.execute(f"DROP TABLE {tbl_name}")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[transfers_test] Wrote {written:,} pairs ({size_mb:.1f} MiB) in {time.time() - t0:.2f}s.", flush=True)
    return {"rows": written, "size_mb": round(size_mb, 2), "audit": audit}


def build_sample_routes_feature_table(
    con: duckdb.DuckDBPyConnection,
    refs: dict[str, Any],
    eb_model: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.time()
    sr_path = SNAPSHOT_PATHS["sample_routes_test"]
    out_path = OUTPUT_PATHS["sample_routes_test"]
    n_total = pq.ParquetFile(sr_path).metadata.num_rows
    print(f"\n[sample_routes_test] Building {out_path.name} ({n_total:,} legs)...", flush=True)

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _sr_raw_legs AS
        SELECT
            (file_row_number * 2) AS row_id,
            itinerary_id, leg_idx,
            arr_id AS id, ride_instance_id, service_date,
            query_t_now_utc AS t_now_utc,
            t_sched_arr_utc AS t_sched_utc,
            timezone('Europe/Berlin', t_sched_arr_utc) AS t_sched_local,
            to_station_key AS station_key,
            CAST(NULL AS VARCHAR) AS eva_clean,
            CAST(NULL AS DOUBLE) AS lat,
            CAST(NULL AS DOUBLE) AS lon,
            train_type, train_cat,
            UPPER(REGEXP_REPLACE(COALESCE(line_number, ''), '\\s+', '', 'g')) AS line_number,
            COALESCE(train_number, '') AS train_number,
            arr_seq AS stop_seq,
            true AS is_arr
        FROM read_parquet('{sr_path}', file_row_number=true)
        UNION ALL
        SELECT
            (file_row_number * 2 + 1) AS row_id,
            itinerary_id, leg_idx,
            dep_id AS id, ride_instance_id, service_date,
            query_t_now_utc AS t_now_utc,
            t_sched_dep_utc AS t_sched_utc,
            timezone('Europe/Berlin', t_sched_dep_utc) AS t_sched_local,
            from_station_key AS station_key,
            CAST(NULL AS VARCHAR) AS eva_clean,
            CAST(NULL AS DOUBLE) AS lat,
            CAST(NULL AS DOUBLE) AS lon,
            train_type, train_cat,
            UPPER(REGEXP_REPLACE(COALESCE(line_number, ''), '\\s+', '', 'g')) AS line_number,
            COALESCE(train_number, '') AS train_number,
            dep_seq AS stop_seq,
            false AS is_arr
        FROM read_parquet('{sr_path}', file_row_number=true)
        """
    )

    _enrich_missing_leg_kinematics(con, "_sr_raw_legs", "_sr_enriched", refs)
    bounds = con.execute("SELECT MIN(t_now_utc), MAX(t_now_utc) FROM _sr_enriched").fetchall()[0]
    rel, audit = build_leg_features_sql_v2(
        con,
        "_sr_enriched",
        refs,
        eb_model,
        min_tnow_str=str(bounds[0]),
        max_tnow_str=str(bounds[1]),
    )
    con.register("_sr_leg_feats_rel", rel)

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE _sr_keyed AS
        SELECT u.itinerary_id, u.leg_idx, u.is_arr, f.*
        FROM _sr_leg_feats_rel f
        JOIN _sr_raw_legs u ON f.row_id = u.row_id
        """
    )
    arr_cols = ", ".join(f"fa.{c} AS {c}_arr" for c in ALL_COLS)
    dep_cols = ", ".join(f"fd.{c} AS {c}_dep" for c in ALL_COLS)
    con.execute(
        f"""
        COPY (
            SELECT
                s.itinerary_id,
                s.leg_idx,
                {arr_cols},
                {dep_cols}
            FROM read_parquet('{sr_path}', file_row_number=true) s
            JOIN _sr_keyed fa ON s.itinerary_id = fa.itinerary_id AND s.leg_idx = fa.leg_idx AND fa.is_arr = true
            JOIN _sr_keyed fd ON s.itinerary_id = fd.itinerary_id AND s.leg_idx = fd.leg_idx AND fd.is_arr = false
            ORDER BY s.file_row_number
        ) TO '{out_path}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 3)
        """
    )
    sr_rows = pq.ParquetFile(out_path).metadata.num_rows
    assert sr_rows == n_total, f"sample_routes_test count mismatch: {sr_rows} vs {n_total}"

    con.unregister("_sr_leg_feats_rel")
    for tbl_name in ("_sr_raw_legs", "_sr_enriched", "_batch_feat_full", "_sr_keyed"):
        con.execute(f"DROP TABLE {tbl_name}")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[sample_routes_test] Wrote {sr_rows:,} legs ({size_mb:.2f} MiB) in {time.time() - t0:.2f}s.", flush=True)
    return {"rows": sr_rows, "size_mb": round(size_mb, 2), "audit": audit}


# ---------------------------------------------------------------------------
# Verification & Leakage Audit (--self-test)
# ---------------------------------------------------------------------------


def verify_outputs_v2(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    print("\n[verify] Running exhaustive v2 row-alignment, NaN/Inf, IRIS coverage, & leakage audit...", flush=True)
    report: dict[str, Any] = {}
    float_cols = [c for c in ALL_COLS if c not in INT8_COLS and c not in INT16_COLS]
    non_nullable_float_cols = [c for c in float_cols if c not in NULLABLE_COLS]

    for name in ("train", "val", "test", "knockon_slice_test"):
        sp = SNAPSHOT_PATHS[name]
        fp = OUTPUT_PATHS[name]
        f_n = pq.ParquetFile(fp).metadata.num_rows
        s_n = pq.ParquetFile(sp).metadata.num_rows
        assert f_n == s_n, f"{name} row count mismatch: feat={f_n} vs snap={s_n}"
        if name in EXPECTED_EVAL_COUNTS:
            assert f_n == EXPECTED_EVAL_COUNTS[name], f"{name} eval count mismatch: {f_n} vs {EXPECTED_EVAL_COUNTS[name]}"

        chk = con.execute(
            f"""
            SELECT
                COUNT(*) AS n,
                COUNT(DISTINCT (f.id, f.t_now_utc)) AS n_uniq,
                SUM(CASE WHEN f.id != s.id OR f.t_now_utc != s.t_now_utc THEN 1 ELSE 0 END) AS order_mismatch
            FROM read_parquet('{fp}', file_row_number=true) f
            JOIN read_parquet('{sp}', file_row_number=true) s
              ON f.file_row_number = s.file_row_number
            """
        ).fetchall()[0]
        assert chk[0] == chk[1] == f_n, f"{name} duplicate keys: {chk}"
        assert chk[2] == 0, f"{name} row alignment mismatch: {chk[2]}"

        schema = pq.ParquetFile(fp).schema_arrow
        assert schema.names == ["id", "t_now_utc"] + ALL_COLS, f"{name} column mismatch"
        for field in schema:
            if field.name in ("id", "t_now_utc"):
                continue
            if field.name in INT8_COLS:
                assert pa.types.is_int8(field.type), f"{name}.{field.name} expected int8, got {field.type}"
            elif field.name in INT16_COLS:
                assert pa.types.is_int16(field.type), f"{name}.{field.name} expected int16, got {field.type}"
            else:
                assert pa.types.is_float32(field.type), f"{name}.{field.name} expected float32, got {field.type}"

        inf_expr = " + ".join(f"SUM(CASE WHEN isinf({c}) OR isnan({c}) THEN 1 ELSE 0 END)" for c in float_cols)
        bad_inf = con.execute(f"SELECT {inf_expr} FROM read_parquet('{fp}')").fetchall()[0][0]
        assert bad_inf == 0, f"{name} has {bad_inf} IEEE NaN/Inf values"

        if non_nullable_float_cols:
            nn_expr = " + ".join(f"SUM(CASE WHEN {c} IS NULL THEN 1 ELSE 0 END)" for c in non_nullable_float_cols)
            bad_null = con.execute(f"SELECT {nn_expr} FROM read_parquet('{fp}')").fetchall()[0][0]
            assert bad_null == 0, f"{name} has {bad_null} unexpected NULLs in non-nullable float cols"

        extra_audit = {}
        if name == "train":
            tr_chk = con.execute(
                f"""
                SELECT
                    MIN(s.service_date) AS min_d,
                    MAX(s.service_date) AS max_d,
                    SUM(CASE WHEN s.service_date >= DATE '2026-11-19' THEN 1 ELSE 0 END) AS post_nov18,
                    SUM(CASE WHEN s.service_date < DATE '2026-10-01' AND (f.has_iris_feed != 0 OR f.iris_n_causes_ride != 0) THEN 1 ELSE 0 END) AS pre_oct_iris,
                    SUM(CASE WHEN s.service_date BETWEEN DATE '2026-10-01' AND DATE '2026-10-31' AND f.iris_n_causes_ride > 0 THEN 1 ELSE 0 END) AS oct_iris_hits,
                    SUM(CASE WHEN s.service_date BETWEEN DATE '2026-10-01' AND DATE '2026-10-31' AND f.iris_ride_stoerung > 0 THEN 1 ELSE 0 END) AS oct_stoerung_hits,
                    SUM(CASE WHEN s.service_date BETWEEN DATE '2026-10-01' AND DATE '2026-10-31' AND f.iris_ride_info > 0 THEN 1 ELSE 0 END) AS oct_info_hits,
                    SUM(CASE WHEN s.service_date >= DATE '2026-11-01' AND f.iris_n_causes_ride > 0 THEN 1 ELSE 0 END) AS nov_iris_hits,
                    SUM(CASE WHEN f.has_obs_upstream = 0 AND f.d_obs_origin IS NOT NULL THEN 1 ELSE 0 END) AS bad_nan_traj,
                    SUM(CASE WHEN f.umlauf_matched = 0 AND (f.umlauf_d_obs IS NOT NULL OR f.umlauf_pred_overrun_min IS NOT NULL) THEN 1 ELSE 0 END) AS bad_nan_umlauf,
                    SUM(CASE WHEN f.iris_n_causes_ride = 0 AND f.iris_latest_age_min IS NOT NULL THEN 1 ELSE 0 END) AS bad_nan_iris
                FROM read_parquet('{fp}', file_row_number=true) f
                JOIN read_parquet('{sp}', file_row_number=true) s USING (file_row_number)
                """
            ).fetchall()[0]
            (
                min_d, max_d, post_nov18, pre_oct_iris, oct_iris_hits,
                oct_stoerung_hits, oct_info_hits, nov_iris_hits,
                bad_nan_traj, bad_nan_umlauf, bad_nan_iris,
            ) = tr_chk
            assert str(min_d) == "2026-07-01" and str(max_d) == "2026-11-18", f"train_v2 date error: {min_d}..{max_d}"
            assert post_nov18 == 0, f"train_v2 post-Nov18 leak: {post_nov18}"
            assert pre_oct_iris == 0, f"pre-Oct IRIS leak: {pre_oct_iris}"
            assert oct_iris_hits > 0 and oct_stoerung_hits > 0 and oct_info_hits > 0 and nov_iris_hits > 0, (
                f"IRIS 2026-10/11 coverage failed: oct={oct_iris_hits}, stoerung={oct_stoerung_hits}, info={oct_info_hits}, nov={nov_iris_hits}"
            )
            assert bad_nan_traj == 0 and bad_nan_umlauf == 0 and bad_nan_iris == 0, (
                f"NaN preservation failed: traj={bad_nan_traj}, umlauf={bad_nan_umlauf}, iris={bad_nan_iris}"
            )
            extra_audit = {
                "min_date": str(min_d),
                "max_date": str(max_d),
                "oct_iris_hits": int(oct_iris_hits),
                "oct_stoerung_hits": int(oct_stoerung_hits),
                "oct_info_hits": int(oct_info_hits),
                "nov_iris_hits": int(nov_iris_hits),
            }

        report[name] = {"rows": int(f_n), "aligned": True, "duplicates": 0, "inf": 0, **extra_audit}

    # Transfers test alignment
    sp_tr = SNAPSHOT_PATHS["transfers_test"]
    fp_tr = OUTPUT_PATHS["transfers_test"]
    exp_tr = EXPECTED_EVAL_COUNTS["transfers_test"]
    chk_tr = con.execute(
        f"""
        SELECT COUNT(*) AS n,
               COUNT(DISTINCT (f.id_A, f.id_B, f.t_now_utc)) AS n_uniq,
               SUM(CASE WHEN f.id_A != s.id_A OR f.id_B != s.id_B OR f.t_now_utc != s.t_now_utc THEN 1 ELSE 0 END) AS order_mismatch
        FROM read_parquet('{fp_tr}', file_row_number=true) f
        JOIN read_parquet('{sp_tr}', file_row_number=true) s
          ON f.file_row_number = s.file_row_number
        """
    ).fetchall()[0]
    assert chk_tr[0] == chk_tr[1] == exp_tr and chk_tr[2] == 0, f"transfers_test verification failed: {chk_tr}"
    expected_tr_cols = ["id_A", "id_B", "t_now_utc"] + [f"{c}_A" for c in ALL_COLS] + [f"{c}_B" for c in ALL_COLS]
    tr_schema = pq.ParquetFile(fp_tr).schema_arrow
    assert tr_schema.names == expected_tr_cols
    for field in tr_schema:
        if field.name in ("id_A", "id_B", "t_now_utc"):
            continue
        base = field.name[:-2]
        if base in INT8_COLS:
            assert pa.types.is_int8(field.type), f"transfers_test.{field.name} expected int8, got {field.type}"
        elif base in INT16_COLS:
            assert pa.types.is_int16(field.type), f"transfers_test.{field.name} expected int16, got {field.type}"
        else:
            assert pa.types.is_float32(field.type), f"transfers_test.{field.name} expected float32, got {field.type}"
    tr_inf = con.execute(
        "SELECT "
        + " + ".join(f"SUM(CASE WHEN isinf({c}{s}) OR isnan({c}{s}) THEN 1 ELSE 0 END)" for s in ("_A", "_B") for c in float_cols)
        + f" FROM read_parquet('{fp_tr}')"
    ).fetchall()[0][0]
    assert tr_inf == 0, f"transfers_test has {tr_inf} NaN/Inf values"
    if non_nullable_float_cols:
        tr_nn = con.execute(
            "SELECT "
            + " + ".join(f"SUM(CASE WHEN {c}{s} IS NULL THEN 1 ELSE 0 END)" for s in ("_A", "_B") for c in non_nullable_float_cols)
            + f" FROM read_parquet('{fp_tr}')"
        ).fetchall()[0][0]
        assert tr_nn == 0, f"transfers_test has {tr_nn} unexpected NULLs in non-nullable float cols"
    report["transfers_test"] = {"rows": int(chk_tr[0]), "aligned": True, "duplicates": 0, "inf": 0}

    # Sample routes test alignment
    sp_sr = SNAPSHOT_PATHS["sample_routes_test"]
    fp_sr = OUTPUT_PATHS["sample_routes_test"]
    exp_sr = EXPECTED_EVAL_COUNTS["sample_routes_test"]
    chk_sr = con.execute(
        f"""
        SELECT COUNT(*) AS n,
               COUNT(DISTINCT (f.itinerary_id, f.leg_idx)) AS n_uniq,
               SUM(CASE WHEN f.itinerary_id != s.itinerary_id OR f.leg_idx != s.leg_idx THEN 1 ELSE 0 END) AS order_mismatch
        FROM read_parquet('{fp_sr}', file_row_number=true) f
        JOIN read_parquet('{sp_sr}', file_row_number=true) s
          ON f.file_row_number = s.file_row_number
        """
    ).fetchall()[0]
    assert chk_sr[0] == chk_sr[1] == exp_sr and chk_sr[2] == 0, f"sample_routes_test verification failed: {chk_sr}"
    expected_sr_cols = ["itinerary_id", "leg_idx"] + [f"{c}_arr" for c in ALL_COLS] + [f"{c}_dep" for c in ALL_COLS]
    sr_schema = pq.ParquetFile(fp_sr).schema_arrow
    assert sr_schema.names == expected_sr_cols
    for field in sr_schema:
        if field.name in ("itinerary_id", "leg_idx"):
            continue
        base = field.name[:-4]
        if base in INT8_COLS:
            assert pa.types.is_int8(field.type), f"sample_routes_test.{field.name} expected int8, got {field.type}"
        elif base in INT16_COLS:
            assert pa.types.is_int16(field.type), f"sample_routes_test.{field.name} expected int16, got {field.type}"
        else:
            assert pa.types.is_float32(field.type), f"sample_routes_test.{field.name} expected float32, got {field.type}"
    sr_inf = con.execute(
        "SELECT "
        + " + ".join(f"SUM(CASE WHEN isinf({c}{s}) OR isnan({c}{s}) THEN 1 ELSE 0 END)" for s in ("_arr", "_dep") for c in float_cols)
        + f" FROM read_parquet('{fp_sr}')"
    ).fetchall()[0][0]
    assert sr_inf == 0, f"sample_routes_test has {sr_inf} NaN/Inf values"
    if non_nullable_float_cols:
        sr_nn = con.execute(
            "SELECT "
            + " + ".join(f"SUM(CASE WHEN {c}{s} IS NULL THEN 1 ELSE 0 END)" for s in ("_arr", "_dep") for c in non_nullable_float_cols)
            + f" FROM read_parquet('{fp_sr}')"
        ).fetchall()[0][0]
        assert sr_nn == 0, f"sample_routes_test has {sr_nn} unexpected NULLs in non-nullable float cols"
    report["sample_routes_test"] = {"rows": int(chk_sr[0]), "aligned": True, "duplicates": 0, "inf": 0}

    # Verify NaN preservation in Arrow/NumPy directly on sample slices
    for col in ("d_obs_origin", "d_obs_delta_3stops", "umlauf_d_obs", "iris_latest_age_min", "hub_late_15m"):
        arr = pq.read_table(OUTPUT_PATHS["test"], columns=[col])[col].to_numpy(zero_copy_only=False)
        assert np.any(np.isnan(arr)), f"Expected preserved np.nan in test.{col}, found 0 NaNs"
        assert not np.any(np.isinf(arr)), f"Found Inf in test.{col}"

    total_bytes = sum(p.stat().st_size for p in OUTPUT_PATHS.values())
    free_gib = check_disk_budget()
    print(
        f"[verify] ALL V2 ALIGNMENT, NAN PRESERVATION, IRIS COVERAGE & LEAKAGE ASSERTIONS PASSED "
        f"(total feature store v2: {total_bytes / 1024**3:.2f} GiB, free disk: {free_gib:.2f} GiB).",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-limit", default="10GB", help="DuckDB memory limit (default: 10GB)")
    parser.add_argument("--threads", type=int, default=8, help="DuckDB thread count (default: 8)")
    parser.add_argument("--chunk-size", type=int, default=1_000_000, help="Snapshot chunk rows (default: 1M)")
    parser.add_argument("--self-test", action="store_true", help="Run verification assertions only on built v2 files")
    args = parser.parse_args()

    t_all = time.time()
    free_before = check_disk_budget()
    print(
        f"[start] Free disk: {free_before:.2f} GiB | threads={args.threads} | mem={args.memory_limit} | "
        f"Tier1={len(TIER1_COLS)} cols, Tier2={len(TIER2_COLS)} cols, Total={len(ALL_COLS)} cols",
        flush=True,
    )

    FEAT_V2_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = FEAT_V2_DIR / ".duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute(f"PRAGMA threads={args.threads}")
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET temp_directory='{tmp_dir}'")
    con.execute("SET preserve_insertion_order=false")

    try:
        if args.self_test:
            verify_report = verify_outputs_v2(con)
            print(json.dumps(verify_report, indent=2))
            return

        with POC_EB_V2_JSON.open("r", encoding="utf-8") as f:
            eb_model = json.load(f)

        refs = build_reference_tables_v2(con, tmp_dir, eb_model)

        stats: dict[str, Any] = {}
        for split_name in ("train", "val", "test", "knockon_slice_test"):
            stats[split_name] = build_snapshot_feature_table(
                con,
                split_name,
                SNAPSHOT_PATHS[split_name],
                OUTPUT_PATHS[split_name],
                refs,
                eb_model,
                chunk_size=args.chunk_size,
            )

        stats["transfers_test"] = build_transfers_feature_table(con, refs, eb_model)
        stats["sample_routes_test"] = build_sample_routes_feature_table(con, refs, eb_model)

        verify_report = verify_outputs_v2(con)
    finally:
        con.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    free_after = check_disk_budget()
    total_mb = round(sum(p.stat().st_size for p in OUTPUT_PATHS.values()) / (1024 * 1024), 2)
    elapsed_s = round(time.time() - t_all, 2)

    manifest = {
        "schema_version": "2.0",
        "tier1_cols": TIER1_COLS,
        "tier2_cols": TIER2_COLS,
        "all_cols": ALL_COLS,
        "nullable_cols": sorted(NULLABLE_COLS),
        "dtypes": {
            c: ("int8" if c in INT8_COLS else ("int16" if c in INT16_COLS else "float32"))
            for c in ALL_COLS
        },
        "key_cols": {
            "leg_tables": ["id", "t_now_utc"],
            "transfers_test": ["id_A", "id_B", "t_now_utc"],
            "sample_routes_test": ["itinerary_id", "leg_idx"],
        },
        "multi_leg_suffixes": {
            "transfers_test": ["_A", "_B"],
            "sample_routes_test": ["_arr", "_dep"],
        },
        "categorical_vocabs": {
            "cat_vocab": CAT_VOCAB,
            "owner_vocab": refs["owner_vocab"],
        },
        "tables": stats,
        "verification": verify_report,
        "total_size_mb": total_mb,
        "free_disk_after_gib": round(free_after, 2),
        "elapsed_seconds": elapsed_s,
    }
    manifest_path = FEAT_V2_DIR / "feature_manifest_v2.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(
        f"\n=== FEATURE STORE V2 COMPLETE ({elapsed_s}s | {total_mb:.1f} MiB | {free_after:.2f} GiB free) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
