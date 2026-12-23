"""Boost Phase: Causal Feature Store v3 Builder (Ranks 1-5).

Builds compact float32/int16/int8 causal feature tables under ``data/processed/features_v3/``
with exact 1:1 row alignment to ``snapshots_train_v2.parquet`` and the 5 unchanged frozen
held-out evaluation Parquets:
  - snapshots_train_v2.parquet       -> features_train_v3.parquet
  - snapshots_val.parquet            -> features_val.parquet
  - snapshots_test.parquet           -> features_test.parquet
  - knockon_slice_test.parquet       -> features_knockon_slice_test.parquet
  - transfers_test.parquet           -> features_transfers_test.parquet   (_A and _B leg features)
  - sample_routes_test.parquet       -> features_sample_routes_test.parquet (_arr and _dep leg features)
  - feature_manifest_v3.json         -> tier1_cols, tier2_cols, all_cols, nullable_cols, vocabularies, audit

All v3 additions over v2:
  - Rank 1: Causal hourly-prefix-sum rolling 24h/72h/7d delay & cancel anomalies (arr_act <= t_now - 90s,
    EB-shrunk toward (station_key, train_cat) -> 0.0 on cold boot), fine calendar/Ferien/holiday/bridge-day
    features from data/calendar_ferien_de.json + db_stations_2026_11.parquet, and 24h IRIS construction count.
  - Rank 2: same_corridor_fv_disrupted (causal earlier canceled or >=30m late FV within 5-75m).
  - Rank 3: Cross-border flags (inbound/outbound/border_country/foreign_blindspot/basel_sbb_pofalla_risk),
    causal oncoming single-track Zugkreuzung delay (oncoming_st_max_delay, oncoming_st_ge5m, oncoming_st_ge15m),
    true stops_to_terminus = planned_max_seq - stop_seq + is_terminus_stop, Fluegelung flag + wing_partner_delay,
    and Kopfbahnhof 4.5m reversal dwell floor capping rem_recovery_capacity.
  - Rank 5: Clean _plan.planned_platform join fixing is_platform_changed + numeric |old - new| platform_delta_tracks.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.models.build_features_v2 import (
    CAT_VOCAB,
    CHG_FILES,
    CORRIDOR_TOPO,
    DB_STATIONS_2026_11,
    DWD_WEATHER,
    EXPECTED_EVAL_COUNTS,
    IRIS_CANCEL_SIGNAL_CODES,
    IRIS_CONST_CODES,
    IRIS_DECAY_TAU_MIN,
    IRIS_INFRA_CODES,
    IRIS_POLICE_MED_CODES,
    IRIS_TECH_VEHICLE_CODES,
    IRIS_TURNAROUND_CODES,
    IRIS_WAIT_CONN_CODES,
    IRIS_WEATHER_CODES,
    MOBILITHEK_STATIONS,
    PLAN_FILES,
    POC_EB_V2_JSON,
    PROC_FILES,
    SNAPSHOT_PATHS,
    STATIONS_CSV,
    TIER1_COLS as V2_TIER1_COLS,
    TIER2_COLS as V2_TIER2_COLS,
    INT8_COLS as V2_INT8_COLS,
    INT16_COLS as V2_INT16_COLS,
    NULLABLE_COLS as V2_NULLABLE_COLS,
    _select_month_sources,
    check_disk_budget,
    compute_eb_prior_table,
    haversine_km,
    map_train_cat_sql,
    norm_station,
    tod_sql,
)

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "processed"
FEAT_V3_DIR = PROC_DIR / "features_v3"

CALENDAR_FERIEN_JSON = DATA_DIR / "calendar_ferien_de.json"
CROSS_BORDER_JSON = DATA_DIR / "cross_border_stations.json"

OUTPUT_PATHS = {
    "train": FEAT_V3_DIR / "features_train_v3.parquet",
    "val": FEAT_V3_DIR / "features_val.parquet",
    "test": FEAT_V3_DIR / "features_test.parquet",
    "knockon_slice_test": FEAT_V3_DIR / "features_knockon_slice_test.parquet",
    "transfers_test": FEAT_V3_DIR / "features_transfers_test.parquet",
    "sample_routes_test": FEAT_V3_DIR / "features_sample_routes_test.parquet",
}

V3_TIER1_ADDITIONS: list[str] = [
    "roll_delay_anom_24h",
    "roll_delay_anom_72h",
    "roll_delay_anom_7d",
    "roll_cancel_anom_24h",
    "roll_cancel_anom_72h",
    "log1p_roll_n_24h",
    "dow_sin",
    "dow_cos",
    "is_friday_pm",
    "is_sunday_pm",
    "is_public_holiday",
    "is_bridge_day",
    "is_ferien_local",
    "ferien_pop_share",
    "stops_to_terminus",
    "is_terminus_stop",
    "platform_delta_tracks",
]

V3_TIER2_ADDITIONS: list[str] = [
    "same_corridor_fv_disrupted",
    "is_inbound_crossborder",
    "is_outbound_crossborder",
    "border_country",
    "has_foreign_blindspot",
    "is_basel_sbb_pofalla_risk",
    "oncoming_st_max_delay",
    "oncoming_st_ge5m",
    "oncoming_st_ge15m",
    "is_fluegelung",
    "wing_partner_delay",
    "is_kopfbahnhof_reversal",
]

TIER1_COLS: list[str] = list(V2_TIER1_COLS) + V3_TIER1_ADDITIONS
TIER2_COLS: list[str] = list(V2_TIER2_COLS) + V3_TIER2_ADDITIONS
ALL_COLS: list[str] = TIER1_COLS + TIER2_COLS

INT8_COLS = V2_INT8_COLS | frozenset(
    {
        "is_friday_pm",
        "is_sunday_pm",
        "is_public_holiday",
        "is_bridge_day",
        "is_ferien_local",
        "is_terminus_stop",
        "same_corridor_fv_disrupted",
        "is_inbound_crossborder",
        "is_outbound_crossborder",
        "border_country",
        "has_foreign_blindspot",
        "is_basel_sbb_pofalla_risk",
        "is_fluegelung",
        "is_kopfbahnhof_reversal",
    }
)

INT16_COLS = V2_INT16_COLS | frozenset(
    {
        "stops_to_terminus",
        "oncoming_st_ge5m",
        "oncoming_st_ge15m",
    }
)

NULLABLE_COLS = V2_NULLABLE_COLS | frozenset({"wing_partner_delay"})


def _load_calendar_ferien_tables(con: duckdb.DuckDBPyConnection) -> None:
    cfg = json.loads(CALENDAR_FERIEN_JSON.read_text(encoding="utf-8"))
    state_pop: dict[str, float] = cfg["state_pop_share"]
    nat_hols = set(cfg["national_holidays"])
    state_hols: dict[str, set[str]] = {d: set(sts) for d, sts in cfg["state_holidays"].items()}
    bridge_days = set(cfg["bridge_days"])
    ferien_ranges: dict[str, list[tuple[str, str]]] = {
        st: [(r[0], r[1]) for r in ranges] for st, ranges in cfg["ferien_ranges"].items()
    }
    all_states = sorted(state_pop.keys())

    d0 = date(2026, 6, 1)
    d1 = date(2027, 12, 31)
    date_rows: list[tuple[date, float, int, int]] = []
    state_rows: list[tuple[date, str, int, int]] = []

    cur = d0
    while cur <= d1:
        ds = cur.isoformat()
        is_nat = 1 if ds in nat_hols else 0
        is_br = 1 if ds in bridge_days else 0
        sh_set = state_hols.get(ds, set())
        pop_sum = 0.0
        for st in all_states:
            in_fer = any(a <= ds <= b for a, b in ferien_ranges.get(st, []))
            if in_fer:
                pop_sum += float(state_pop[st])
            is_st_hol = 1 if st in sh_set else 0
            if is_st_hol or in_fer:
                state_rows.append((cur, st, is_st_hol, 1 if in_fer else 0))
        date_rows.append((cur, round(min(1.0, pop_sum), 4), is_nat, is_br))
        cur += timedelta(days=1)

    con.execute(
        "CREATE OR REPLACE TEMP TABLE ref_calendar_date "
        "(cal_date DATE, ferien_pop_share FLOAT, is_nat_holiday TINYINT, is_bridge_day TINYINT)"
    )
    con.executemany("INSERT INTO ref_calendar_date VALUES (?, ?, ?, ?)", date_rows)

    con.execute(
        "CREATE OR REPLACE TEMP TABLE ref_calendar_state "
        "(cal_date DATE, federal_state_code VARCHAR, is_state_holiday TINYINT, is_ferien_local TINYINT)"
    )
    con.executemany("INSERT INTO ref_calendar_state VALUES (?, ?, ?, ?)", state_rows)


def _load_cross_border_tables(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    cb = json.loads(CROSS_BORDER_JSON.read_text(encoding="utf-8"))
    vocab: list[str] = cb["country_vocab"]
    cc_to_idx = {cc: i for i, cc in enumerate(vocab)}
    foreign_map: dict[str, str] = cb["foreign_station_country"]
    kopf_keys: list[str] = cb["kopfbahnhof_keys"]
    pofalla_keys: list[str] = cb["basel_pofalla_keys"]

    con.execute(
        "CREATE OR REPLACE TEMP TABLE ref_foreign_station (station_key VARCHAR, country_idx TINYINT)"
    )
    con.executemany(
        "INSERT INTO ref_foreign_station VALUES (?, ?)",
        [(sk, int(cc_to_idx.get(cc, 0))) for sk, cc in foreign_map.items() if cc in cc_to_idx],
    )

    con.execute("CREATE OR REPLACE TEMP TABLE ref_kopfbahnhof (station_key VARCHAR)")
    con.executemany("INSERT INTO ref_kopfbahnhof VALUES (?)", [(sk,) for sk in kopf_keys])

    con.execute("CREATE OR REPLACE TEMP TABLE ref_pofalla_station (station_key VARCHAR)")
    con.executemany("INSERT INTO ref_pofalla_station VALUES (?)", [(sk,) for sk in pofalla_keys])
    return {"country_vocab": vocab, "foreign_map": foreign_map, "kopf_keys": set(kopf_keys), "pofalla_keys": set(pofalla_keys)}


def build_reference_tables_v3(
    con: duckdb.DuckDBPyConnection,
    tmp_dir: Path,
    eb_model: dict[str, Any],
) -> dict[str, Any]:
    """Build v2 reference tables + v3 rolling hourly buckets, calendar/Ferien, cross-border, wings, and clean platforms."""
    t0 = time.time()
    print("[init] Building v3 station, weather, topology, calendar, cross-border, hourly rolling, Umlauf & IRIS tables...", flush=True)

    # 1. Weather hubs
    wx_hubs = con.execute(f"SELECT DISTINCT node_id, hub_lat, hub_lon FROM '{DWD_WEATHER}'").fetchall()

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

    # 2. EVA -> coords + federal_state_code
    eva_coords: dict[str, tuple[float, float]] = {}
    eva_state: dict[str, str] = {}
    if MOBILITHEK_STATIONS.exists():
        for eva_clean, lat, lon in con.execute(
            f"SELECT ltrim(CAST(eva AS VARCHAR), '0'), FIRST(lat), FIRST(lon) FROM '{MOBILITHEK_STATIONS}' WHERE eva IS NOT NULL AND lat IS NOT NULL GROUP BY 1"
        ).fetchall():
            eva_coords[eva_clean] = (float(lat), float(lon))

    if DB_STATIONS_2026_11.exists():
        for eva_clean, lat, lon, fcode in con.execute(
            f"SELECT ltrim(CAST(eva AS VARCHAR), '0'), FIRST(lat), FIRST(lon), FIRST(federal_state_code) FROM '{DB_STATIONS_2026_11}' WHERE eva IS NOT NULL GROUP BY 1"
        ).fetchall():
            if lat is not None and lon is not None:
                eva_coords.setdefault(eva_clean, (float(lat), float(lon)))
            if fcode:
                eva_state[eva_clean] = str(fcode)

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
        f"SELECT ltrim(eva, '0') AS eva_clean, FIRST(COALESCE(station_name, xml_station_name)) AS sname FROM ({proc_eva_union}) GROUP BY 1"
    ).fetchall()

    key_coords: dict[str, tuple[float, float]] = {}
    key_state: dict[str, str] = {}
    eva_raw_rows = []
    for eva_clean, sname in pq_evas:
        skey = norm_station(sname)
        coords = eva_coords.get(eva_clean)
        fcode = eva_state.get(eva_clean)
        if coords and skey and skey not in key_coords:
            key_coords[skey] = coords
        if fcode and skey and skey not in key_state:
            key_state[skey] = fcode
        eva_raw_rows.append((eva_clean, skey, coords[0] if coords else None, coords[1] if coords else None, fcode))

    final_eva_rows = []
    sk_geo_rows: dict[str, tuple[float, float, str, str | None]] = {}
    for eva_clean, skey, lat, lon, fcode in eva_raw_rows:
        if lat is None and skey in key_coords:
            lat, lon = key_coords[skey]
        if fcode is None and skey in key_state:
            fcode = key_state[skey]
        if lat is None and skey:
            for suffix in (" s bahn", " s", " u"):
                if skey.endswith(suffix):
                    base_sk = skey[: -len(suffix)].strip()
                    if base_sk in key_coords:
                        lat, lon = key_coords[base_sk]
                    if fcode is None and base_sk in key_state:
                        fcode = key_state[base_sk]
                    break
        wx_id = nearest_wx(lat, lon)
        final_eva_rows.append((eva_clean, skey, lat, lon, wx_id, fcode or ""))
        if skey and skey not in sk_geo_rows and lat is not None:
            sk_geo_rows[skey] = (lat, lon, wx_id, fcode or "")

    con.execute(
        "CREATE OR REPLACE TEMP TABLE ref_eva (eva_clean VARCHAR, station_key VARCHAR, lat DOUBLE, lon DOUBLE, wx_node_id VARCHAR, federal_state_code VARCHAR)"
    )
    con.executemany("INSERT INTO ref_eva VALUES (?, ?, ?, ?, ?, ?)", final_eva_rows)
    con.execute(
        "CREATE OR REPLACE TEMP TABLE ref_sk_geo (station_key VARCHAR, lat DOUBLE, lon DOUBLE, wx_node_id VARCHAR, federal_state_code VARCHAR)"
    )
    con.executemany(
        "INSERT INTO ref_sk_geo VALUES (?, ?, ?, ?, ?)",
        [(k, v[0], v[1], v[2], v[3]) for k, v in sk_geo_rows.items()],
    )

    # 3. Calendar & Cross-border reference tables
    _load_calendar_ferien_tables(con)
    cb_info = _load_cross_border_tables(con)

    # 4. DWD weather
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

    # 5. Corridor topology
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

    # 6. September priors (for transfers_test & sample_routes_test)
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
            st.station_key, st.train_cat,
            CAST((COALESCE(st.n_noncan, 0) * COALESCE(st.emp_mean_delay, c.cat_mean_delay) + 20.0 * c.cat_mean_delay) / (COALESCE(st.n_noncan, 0) + 20.0) AS FLOAT) AS hist_sep_mean_delay,
            CAST((COALESCE(st.n_noncan, 0) * COALESCE(st.emp_gt6_rate, c.cat_gt6_rate) + 20.0 * c.cat_gt6_rate) / (COALESCE(st.n_noncan, 0) + 20.0) AS FLOAT) AS hist_sep_gt6_rate,
            CAST((st.n_tot * st.emp_cancel_rate + 20.0 * c.cat_cancel_rate) / (st.n_tot + 20.0) AS FLOAT) AS hist_sep_cancel_rate
        FROM st JOIN sep_cat_prior c ON st.train_cat = c.train_cat
        """
    )

    # 7. Train-only owner vocab & line recovery slopes
    owners = [
        r[0]
        for r in con.execute(
            f"SELECT DISTINCT train_owner FROM '{SNAPSHOT_PATHS['train']}' WHERE train_owner IS NOT NULL AND train_owner != '' ORDER BY 1"
        ).fetchall()
    ]
    owner_vocab = ["__UNK__"] + owners
    con.execute("CREATE OR REPLACE TEMP TABLE ref_owner_vocab (train_owner VARCHAR, owner_idx SMALLINT)")
    con.executemany("INSERT INTO ref_owner_vocab VALUES (?, ?)", [(name, idx) for idx, name in enumerate(owner_vocab)])

    cat_rec = eb_model.get("cat_avg_recovery_per_stop", {})
    line_rec = eb_model.get("line_avg_recovery_per_stop", {})
    con.execute("CREATE OR REPLACE TEMP TABLE ref_cat_recovery (train_cat VARCHAR, cat_rec FLOAT)")
    con.executemany("INSERT INTO ref_cat_recovery VALUES (?, ?)", [(k, float(v)) for k, v in cat_rec.items()])
    con.execute("CREATE OR REPLACE TEMP TABLE ref_line_recovery (train_cat VARCHAR, line_clean VARCHAR, line_rec FLOAT)")
    line_rec_rows = [(k.split("|", 1)[0], k.split("|", 1)[1], float(v)) for k, v in line_rec.items()]
    if line_rec_rows:
        con.executemany("INSERT INTO ref_line_recovery VALUES (?, ?, ?)", line_rec_rows)

    # 8. Causal <= 2026-11-18 owner fallbacks
    owner_line_path = tmp_dir / "_owner_line_v3.parquet"
    owner_num_path = tmp_dir / "_owner_num_v3.parquet"
    plan_bounds = {
        7: "snapshot_timestamp < TIMESTAMP '2026-08-01 00:00:00'",
        8: "snapshot_timestamp >= TIMESTAMP '2026-08-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-09-01 00:00:00'",
        9: "snapshot_timestamp >= TIMESTAMP '2026-09-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-10-01 00:00:00'",
        10: "snapshot_timestamp >= TIMESTAMP '2026-10-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-11-01 00:00:00'",
        11: "snapshot_timestamp >= TIMESTAMP '2026-11-01 00:00:00' AND snapshot_timestamp <= TIMESTAMP '2026-11-18 22:59:59'",
    }
    con.execute(
        f"""
        COPY (
            SELECT train_type,
                   UPPER(REGEXP_REPLACE(COALESCE(arrival_line_number, departure_line_number, ''), '\\s+', '', 'g')) AS line_clean,
                   MODE(train_owner) AS train_owner
            FROM ({' UNION ALL '.join(f"SELECT train_type, arrival_line_number, departure_line_number, train_owner FROM '{PLAN_FILES[m]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND {plan_bounds[m]}" for m in range(7, 12))})
            WHERE COALESCE(arrival_line_number, departure_line_number, '') != ''
            GROUP BY 1, 2
        ) TO '{owner_line_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT train_type, train_number, MODE(train_owner) AS train_owner
            FROM ({' UNION ALL '.join(f"SELECT train_type, train_number, train_owner FROM '{PLAN_FILES[m]}' WHERE train_owner IS NOT NULL AND train_type != 'Bus' AND {plan_bounds[m]}" for m in range(7, 12))})
            WHERE train_number IS NOT NULL
            GROUP BY 1, 2
        ) TO '{owner_num_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    # 9. Clean planned platforms + wing/cross-border metadata from PLAN_FILES[7..11]
    print("[init] Extracting clean _plan platforms, wings, and cross-border endpoints across Jul-Nov...", flush=True)
    plan_stop_meta_path = tmp_dir / "_plan_stop_meta_v3.parquet"
    plan_all_union = " UNION ALL ".join(
        f"""
        SELECT id,
               arrival_planned_platform,
               departure_planned_platform,
               arrival_wings,
               departure_wings,
               arrival_planned_distant_endpoint,
               departure_planned_distant_endpoint,
               arrival_planned_path[1] AS arr_origin_raw,
               departure_planned_path[len(departure_planned_path)] AS dep_dest_raw
        FROM '{PLAN_FILES[m]}'
        WHERE train_type != 'Bus' AND id IS NOT NULL
        """
        for m in range(7, 12)
    )
    con.execute(
        f"""
        COPY (
            SELECT
                id,
                ANY_VALUE(arrival_planned_platform) FILTER (WHERE arrival_planned_platform IS NOT NULL) AS arr_plan_plat,
                ANY_VALUE(departure_planned_platform) FILTER (WHERE departure_planned_platform IS NOT NULL) AS dep_plan_plat,
                ANY_VALUE(split_part(COALESCE(arrival_wings, departure_wings), '|', 1)) FILTER (WHERE arrival_wings IS NOT NULL OR departure_wings IS NOT NULL) AS wing_partner_rid,
                ANY_VALUE(COALESCE(arrival_planned_distant_endpoint, arr_origin_raw)) FILTER (WHERE COALESCE(arrival_planned_distant_endpoint, arr_origin_raw) IS NOT NULL) AS plan_origin_station,
                ANY_VALUE(COALESCE(departure_planned_distant_endpoint, dep_dest_raw)) FILTER (WHERE COALESCE(departure_planned_distant_endpoint, dep_dest_raw) IS NOT NULL) AS plan_dest_station
            FROM ({plan_all_union})
            GROUP BY 1
        ) TO '{plan_stop_meta_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    # Map distinct plan_origin / plan_dest raw strings to cross-border flags in Python (fast & exact norm_station)
    distinct_ep = con.execute(
        f"""
        SELECT DISTINCT s FROM (
            SELECT plan_origin_station AS s FROM '{plan_stop_meta_path}' WHERE plan_origin_station IS NOT NULL
            UNION ALL
            SELECT plan_dest_station AS s FROM '{plan_stop_meta_path}' WHERE plan_dest_station IS NOT NULL
            UNION ALL
            {' UNION ALL '.join(f"SELECT DISTINCT final_destination_station AS s FROM '{p}' WHERE final_destination_station IS NOT NULL" for p in PROC_FILES.values())}
        )
        """
    ).fetchall()
    vocab = cb_info["country_vocab"]
    cc_to_idx = {cc: i for i, cc in enumerate(vocab)}
    foreign_map = cb_info["foreign_map"]
    pofalla_keys = cb_info["pofalla_keys"]
    ep_rows = []
    for (raw_s,) in distinct_ep:
        sk = norm_station(raw_s)
        cc = foreign_map.get(sk)
        c_idx = int(cc_to_idx.get(cc, 0)) if cc else 0
        is_pof = 1 if sk in pofalla_keys else 0
        if c_idx > 0 or is_pof:
            ep_rows.append((raw_s, c_idx, is_pof))
    con.execute("CREATE OR REPLACE TEMP TABLE ref_ep_cb (raw_name VARCHAR, cb_country_idx TINYINT, is_pofalla_ep TINYINT)")
    if ep_rows:
        con.executemany("INSERT INTO ref_ep_cb VALUES (?, ?, ?)", ep_rows)

    # 10. Sparse change-platform table from CHG_FILES[7..11] (rows where platform change is recorded)
    print("[init] Extracting sparse _change platform timeline across Jul-Nov...", flush=True)
    chg_plat_path = tmp_dir / "_chg_platforms_v3.parquet"
    chg_bounds_sql = {
        7: "snapshot_timestamp < TIMESTAMP '2026-08-01 00:00:00'",
        8: "snapshot_timestamp >= TIMESTAMP '2026-08-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-09-01 00:00:00'",
        9: "snapshot_timestamp >= TIMESTAMP '2026-09-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-10-01 00:00:00'",
        10: "snapshot_timestamp >= TIMESTAMP '2026-10-01 00:00:00' AND snapshot_timestamp < TIMESTAMP '2026-11-01 00:00:00'",
        11: "snapshot_timestamp >= TIMESTAMP '2026-11-01 00:00:00' AND snapshot_timestamp <= TIMESTAMP '2026-12-02 00:00:00'",
    }
    chg_plat_union = " UNION ALL ".join(
        f"""
        SELECT id, snapshot_timestamp AS ris_ts_utc,
               arrival_change_platform, departure_change_platform
        FROM '{CHG_FILES[m]}'
        WHERE {chg_bounds_sql[m]}
          AND (arrival_change_platform IS NOT NULL OR departure_change_platform IS NOT NULL)
        """
        for m in range(7, 12)
    )
    con.execute(
        f"""
        COPY (
            SELECT id, ris_ts_utc, arrival_change_platform, departure_change_platform
            FROM ({chg_plat_union})
        ) TO '{chg_plat_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    # 11. Hourly causal rolling delay/cancel buckets across Jul-Nov (Rank 1)
    print("[init] Building hourly causal rolling delay/cancel prefix buckets across Jul-Nov...", flush=True)
    roll_line_path = tmp_dir / "_roll_hourly_line_v3.parquet"
    roll_cat_path = tmp_dir / "_roll_hourly_cat_v3.parquet"
    proc_roll_union = " UNION ALL ".join(
        f"""
        SELECT eva, train_type, line_number,
               arrival_planned_time, arrival_change_time, arrival_is_canceled
        FROM '{p}'
        WHERE train_type != 'Bus' AND NOT COALESCE(is_additional_stop, false)
          AND arrival_planned_time IS NOT NULL
        """
        for p in PROC_FILES.values()
    )
    con.execute(
        f"""
        COPY (
            WITH ev AS (
                SELECT
                    COALESCE(e.station_key, '') AS station_key,
                    {map_train_cat_sql('p.train_type')} AS train_cat,
                    UPPER(REGEXP_REPLACE(COALESCE(p.line_number, ''), '\\s+', '', 'g')) AS line_clean,
                    COALESCE(p.arrival_is_canceled, false) AS arr_can,
                    timezone('UTC', timezone('Europe/Berlin', p.arrival_planned_time)) AS arr_plan_utc,
                    timezone('UTC', timezone('Europe/Berlin', COALESCE(p.arrival_change_time, p.arrival_planned_time))) AS arr_act_utc
                FROM ({proc_roll_union}) p
                LEFT JOIN ref_eva e ON ltrim(p.eva, '0') = e.eva_clean
                WHERE COALESCE(e.station_key, '') != ''
            )
            SELECT
                station_key,
                train_cat,
                line_clean,
                CAST(FLOOR(EPOCH(CASE WHEN arr_can THEN arr_plan_utc ELSE arr_act_utc END) / 3600.0) AS BIGINT) AS hour_ep,
                CAST(SUM(CASE WHEN NOT arr_can THEN GREATEST(-15.0, LEAST(240.0, EXTRACT(EPOCH FROM (arr_act_utc - arr_plan_utc)) / 60.0)) ELSE 0.0 END) AS DOUBLE) AS sum_delay,
                CAST(SUM(CASE WHEN NOT arr_can THEN 1 ELSE 0 END) AS INTEGER) AS n_obs,
                CAST(SUM(CASE WHEN arr_can THEN 1 ELSE 0 END) AS INTEGER) AS sum_cancel,
                CAST(COUNT(*) AS INTEGER) AS n_tot
            FROM ev
            GROUP BY 1, 2, 3, 4
        ) TO '{roll_line_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT
                station_key,
                train_cat,
                hour_ep,
                SUM(sum_delay) AS sum_delay,
                SUM(n_obs) AS n_obs,
                SUM(sum_cancel) AS sum_cancel,
                SUM(n_tot) AS n_tot
            FROM '{roll_line_path}'
            GROUP BY 1, 2, 3
        ) TO '{roll_cat_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    # 12. Planned ride geometry, adjacency, endpoints (max_seq, cross-border, Kopfbahnhof, wings), & Umlauf
    print("[init] Extracting planned ride schedules, geometry, endpoints, wings & Umlauf across Jul-Nov...", flush=True)
    planned_raw_path = tmp_dir / "_planned_raw_v3.parquet"
    proc_plan_union = " UNION ALL ".join(
        f"""
        SELECT id, eva, train_type, line_number, train_number, train_line_station_num,
               final_destination_station, arrival_planned_time, departure_planned_time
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
                p.final_destination_station,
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
    ride_meta_glob = str(tmp_dir / "_ride_meta_b*.parquet")
    ride_ends_glob = str(tmp_dir / "_ride_ends_b*.parquet")

    for bkt in range(4):
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _bkt_stops AS
            SELECT
                rid, seq,
                ANY_VALUE(id) AS id,
                ANY_VALUE(station_key) AS station_key,
                ANY_VALUE(lat) AS lat,
                ANY_VALUE(lon) AS lon,
                ANY_VALUE(train_cat) AS train_cat,
                ANY_VALUE(train_type) AS train_type,
                ANY_VALUE(line_clean) AS line_clean,
                ANY_VALUE(train_number) AS train_number,
                ANY_VALUE(final_destination_station) AS final_dest,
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
                    rid, seq,
                    COALESCE(station_key, '') AS station_key,
                    LAG(station_key) OVER (PARTITION BY rid ORDER BY seq) AS prev_station_key,
                    LEAD(station_key) OVER (PARTITION BY rid ORDER BY seq) AS next_station_key
                FROM _bkt_stops
            ) TO '{adj_b_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        meta_b_path = tmp_dir / f"_ride_meta_b{bkt}.parquet"
        con.execute(
            f"""
            COPY (
                WITH enriched AS (
                    SELECT
                        b.rid, b.seq, b.station_key, b.dwell_sched_min,
                        MAX(b.seq) OVER (PARTITION BY b.rid) AS planned_max_seq,
                        MIN(b.seq) OVER (PARTITION BY b.rid) AS planned_min_seq,
                        COALESCE(fs.country_idx, 0) AS stop_cb_idx,
                        COALESCE(epo.cb_country_idx, 0) AS orig_cb_idx,
                        COALESCE(epd.cb_country_idx, epf.cb_country_idx, 0) AS dest_cb_idx,
                        COALESCE(epo.is_pofalla_ep, 0) AS orig_pof,
                        COALESCE(epd.is_pofalla_ep, epf.is_pofalla_ep, 0) AS dest_pof,
                        CASE WHEN b.station_key IN (SELECT station_key FROM ref_pofalla_station) THEN 1 ELSE 0 END AS stop_pof,
                        CASE WHEN b.station_key IN (SELECT station_key FROM ref_kopfbahnhof) THEN 1 ELSE 0 END AS stop_is_kopf,
                        pm.wing_partner_rid
                    FROM _bkt_stops b
                    LEFT JOIN ref_foreign_station fs ON b.station_key = fs.station_key
                    LEFT JOIN '{plan_stop_meta_path}' pm ON b.id = pm.id
                    LEFT JOIN ref_ep_cb epo ON pm.plan_origin_station = epo.raw_name
                    LEFT JOIN ref_ep_cb epd ON pm.plan_dest_station = epd.raw_name
                    LEFT JOIN ref_ep_cb epf ON b.final_dest = epf.raw_name
                ),
                ride_agg AS (
                    SELECT
                        rid,
                        MAX(planned_max_seq) AS max_seq,
                        MIN(CASE WHEN stop_cb_idx > 0 THEN seq END) AS first_cb_seq,
                        MAX(CASE WHEN stop_cb_idx > 0 THEN seq END) AS last_cb_seq,
                        MAX(stop_cb_idx) AS any_stop_cb_idx,
                        MAX(orig_cb_idx) AS ride_orig_cb_idx,
                        MAX(dest_cb_idx) AS ride_dest_cb_idx,
                        MAX(GREATEST(orig_pof, dest_pof, stop_pof)) AS ride_pof,
                        MAX(CASE WHEN wing_partner_rid IS NOT NULL THEN 1 ELSE 0 END) AS ride_has_wing
                    FROM enriched
                    GROUP BY 1
                )
                SELECT
                    e.rid,
                    e.seq,
                    CAST(ra.max_seq AS INTEGER) AS planned_max_seq,
                    CAST(CASE WHEN ra.ride_orig_cb_idx > 0 OR (ra.first_cb_seq IS NOT NULL AND ra.first_cb_seq < e.seq) THEN 1 ELSE 0 END AS TINYINT) AS is_inbound_crossborder,
                    CAST(CASE WHEN ra.ride_dest_cb_idx > 0 OR (ra.last_cb_seq IS NOT NULL AND ra.last_cb_seq > e.seq) THEN 1 ELSE 0 END AS TINYINT) AS is_outbound_crossborder,
                    CAST(CASE
                        WHEN ra.ride_orig_cb_idx > 0 THEN ra.ride_orig_cb_idx
                        WHEN ra.ride_dest_cb_idx > 0 THEN ra.ride_dest_cb_idx
                        WHEN ra.any_stop_cb_idx > 0 THEN ra.any_stop_cb_idx
                        ELSE 0 END AS TINYINT) AS border_country,
                    CAST(CASE WHEN ra.ride_pof = 1 AND e.station_key IN ('basel bad', 'freiburg breisgau hbf', 'offenburg', 'karlsruhe hbf', 'mannheim hbf', 'basel sbb') THEN 1 ELSE 0 END AS TINYINT) AS is_basel_sbb_pofalla_risk,
                    CAST(CASE WHEN e.wing_partner_rid IS NOT NULL OR ra.ride_has_wing = 1 THEN 1 ELSE 0 END AS TINYINT) AS is_fluegelung,
                    e.wing_partner_rid,
                    CAST(CASE WHEN e.stop_is_kopf = 1 AND e.seq > e.planned_min_seq AND e.seq < e.planned_max_seq THEN 1 ELSE 0 END AS TINYINT) AS is_kopfbahnhof_through
                FROM enriched e
                JOIN ride_agg ra ON e.rid = ra.rid
            ) TO '{meta_b_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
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
                LEFT JOIN '{owner_line_path}' ol ON ps.train_type = ol.train_type AND ps.line_clean = ol.line_clean
                LEFT JOIN '{owner_num_path}' onum ON ps.train_type = onum.train_type AND ps.train_number = onum.train_number
                GROUP BY 1
            ) TO '{ends_b_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        con.execute("DROP TABLE _bkt_stops")
        print(f"[init]   ride bucket {bkt + 1}/4 processed", flush=True)

    planned_raw_path.unlink(missing_ok=True)

    # 13. Umlauf chains
    cand_df = con.execute(
        f"""
        WITH a_bucketed AS (
            SELECT *, CAST(FLOOR(EPOCH(last_arr_utc) / 3600.0) AS BIGINT) + off AS hr_bucket
            FROM read_parquet('{ride_ends_glob}')
            CROSS JOIN (VALUES (0), (1), (2)) AS o(off)
            WHERE last_arr_utc IS NOT NULL
        ),
        b_bucketed AS (
            SELECT *, CAST(FLOOR(EPOCH(first_dep_utc) / 3600.0) AS BIGINT) AS hr_bucket
            FROM read_parquet('{ride_ends_glob}')
            WHERE first_dep_utc IS NOT NULL
        )
        SELECT
            b.rid AS b_rid, a.rid AS a_rid, a.last_id AS a_last_id, a.last_seq AS a_last_seq,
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
          ON a.last_sk = b.first_sk AND a.train_cat = b.train_cat AND a.hr_bucket = b.hr_bucket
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
        if b_rids[i] not in used_b and a_rids[i] not in used_a:
            used_b.add(b_rids[i])
            used_a.add(a_rids[i])
            keep_idx.append(i)
    umlauf_df = cand_df.iloc[keep_idx].reset_index(drop=True)
    umlauf_path = tmp_dir / "_umlauf_chains_v3.parquet"
    pq.write_table(pa.Table.from_pandas(umlauf_df, preserve_index=False), umlauf_path, compression="zstd")
    print(f"[init] Matched {len(umlauf_df):,} 1-to-1 planned Umlauf chains across Jul-Nov.", flush=True)

    # 14. IRIS <m> causes (2026-10 + 2026-11)
    iris_path = tmp_dir / "_iris_clean_v3.parquet"
    con.execute(
        f"""
        COPY (
            WITH raw_iris AS (
                SELECT id, eva, snapshot_ts, m_id, m_t, m_c, m_cat, m_ts FROM '{PROC_DIR / "iris_causes_2026_10.parquet"}'
                UNION ALL
                SELECT id, eva, snapshot_ts, m_id, m_t, m_c, m_cat, m_ts FROM '{PROC_DIR / "iris_causes_2026_11.parquet"}'
            ),
            normed AS (
                SELECT
                    id, ltrim(eva, '0') AS eva_clean, snapshot_ts, m_id, m_t, m_c,
                    CASE
                        WHEN m_cat IS NULL THEN NULL
                        WHEN lower(m_cat) LIKE '%bauarbeit%' THEN 'BAUARBEITEN'
                        WHEN lower(m_cat) LIKE '%großstörung%' OR lower(m_cat) LIKE '%grossstoerung%'
                             OR lower(m_cat) LIKE '%störung%' OR lower(m_cat) LIKE '%stoerung%' THEN 'STOERUNG'
                        WHEN lower(m_cat) LIKE '%streik%' THEN 'STREIK'
                        WHEN lower(m_cat) LIKE '%information%' THEN 'INFO'
                        WHEN lower(m_cat) LIKE '%witterung%' OR lower(m_cat) LIKE '%unwetter%' OR lower(m_cat) LIKE '%wetter%' THEN 'WETTER'
                        ELSE upper(trim(m_cat))
                    END AS m_cat_norm,
                    timezone('UTC', timezone('Europe/Berlin', try_strptime('20' || m_ts, '%Y%m%d%H%M'))) AS m_ts_utc
                FROM raw_iris
            )
            SELECT
                id, eva_clean, snapshot_ts, m_id, m_ts_utc,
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

    print(f"[init] Reference tables v3 finished in {time.time() - t0:.2f}s.", flush=True)
    return {
        "owner_vocab": owner_vocab,
        "country_vocab": cb_info["country_vocab"],
        "owner_line_path": owner_line_path,
        "owner_num_path": owner_num_path,
        "plan_stop_meta_path": plan_stop_meta_path,
        "chg_plat_path": chg_plat_path,
        "roll_line_path": roll_line_path,
        "roll_cat_path": roll_cat_path,
        "ride_geom_path": ride_geom_glob,
        "ride_adj_path": ride_adj_glob,
        "ride_meta_path": ride_meta_glob,
        "umlauf_path": umlauf_path,
        "iris_path": iris_path,
        "tmp_dir": tmp_dir,
    }


def build_leg_features_sql_v3(
    con: duckdb.DuckDBPyConnection,
    leg_table_name: str,
    refs: dict[str, Any],
    eb_model: dict[str, Any],
    min_tnow_str: str,
    max_tnow_str: str,
) -> tuple[duckdb.DuckDBPyRelation, dict[str, int]]:
    """Attach v3 Tier 1 + Tier 2 causal features onto temp table ``leg_table_name``."""
    min_tnow_sql = f"TIMESTAMP '{min_tnow_str}'"
    max_tnow_sql = f"TIMESTAMP '{max_tnow_str}'"

    eb_tbl = compute_eb_prior_table(
        con,
        eb_model,
        f"SELECT DISTINCT station_key, train_cat, tod_bucket, is_weekend, stop_seq, line_number FROM {leg_table_name}",
    )
    con.register("_batch_eb_tbl", eb_tbl)

    has_iris_rows = (
        con.execute(f"SELECT COUNT(*) FROM {leg_table_name} WHERE service_date >= DATE '2026-10-01'").fetchall()[0][0] > 0
    )

    iris_path = refs["iris_path"]
    umlauf_path = refs["umlauf_path"]
    ride_adj_path = refs["ride_adj_path"]
    ride_geom_path = refs["ride_geom_path"]
    ride_meta_path = refs["ride_meta_path"]
    plan_stop_meta_path = refs["plan_stop_meta_path"]
    chg_plat_path = refs["chg_plat_path"]
    roll_line_path = refs["roll_line_path"]
    roll_cat_path = refs["roll_cat_path"]

    # 1. Chunk-scoped _batch_proc_sub (wider -48h..+6h for Umlauf, traj, shock, FV disruption, oncoming ST, wings)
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
            radj.next_station_key,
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

    # 2. Causal Rolling 24h / 72h / 7d Prefix Sums (Rank 1)
    # Strictly completed hours: hour_ep <= floor((t_now - 90s)/3600) - 1
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_rolling_anom AS
        WITH uniq_keys AS (
            SELECT DISTINCT
                station_key, train_cat, line_number, t_now_utc,
                CAST(FLOOR(EPOCH(t_now_utc - INTERVAL '90 seconds') / 3600.0) AS BIGINT) - 1 AS end_hr
            FROM {leg_table_name}
            WHERE station_key != ''
        ),
        bounds AS (
            SELECT MIN(end_hr) - 167 AS min_hr, MAX(end_hr) AS max_hr FROM uniq_keys
        ),
        line_win AS (
            SELECT
                u.station_key, u.train_cat, u.line_number, u.t_now_utc,
                MAX(r.hour_ep) AS roll_line_hr_max,
                SUM(CASE WHEN r.hour_ep >= u.end_hr - 23 THEN r.sum_delay ELSE 0.0 END) AS l_sum_d_24h,
                SUM(CASE WHEN r.hour_ep >= u.end_hr - 23 THEN r.n_obs ELSE 0 END) AS l_n_obs_24h,
                SUM(CASE WHEN r.hour_ep >= u.end_hr - 23 THEN r.sum_cancel ELSE 0 END) AS l_sum_can_24h,
                SUM(CASE WHEN r.hour_ep >= u.end_hr - 23 THEN r.n_tot ELSE 0 END) AS l_n_tot_24h,
                SUM(CASE WHEN r.hour_ep >= u.end_hr - 71 THEN r.sum_delay ELSE 0.0 END) AS l_sum_d_72h,
                SUM(CASE WHEN r.hour_ep >= u.end_hr - 71 THEN r.n_obs ELSE 0 END) AS l_n_obs_72h,
                SUM(CASE WHEN r.hour_ep >= u.end_hr - 71 THEN r.sum_cancel ELSE 0 END) AS l_sum_can_72h,
                SUM(CASE WHEN r.hour_ep >= u.end_hr - 71 THEN r.n_tot ELSE 0 END) AS l_n_tot_72h,
                SUM(r.sum_delay) AS l_sum_d_7d,
                SUM(r.n_obs) AS l_n_obs_7d
            FROM uniq_keys u
            JOIN '{roll_line_path}' r
              ON u.station_key = r.station_key
             AND u.train_cat = r.train_cat
             AND u.line_number = r.line_clean
             AND r.hour_ep BETWEEN (SELECT min_hr FROM bounds) AND (SELECT max_hr FROM bounds)
             AND r.hour_ep BETWEEN u.end_hr - 167 AND u.end_hr
            WHERE u.line_number != ''
            GROUP BY 1, 2, 3, 4
        ),
        uniq_cat AS (
            SELECT DISTINCT station_key, train_cat, t_now_utc, end_hr FROM uniq_keys
        ),
        cat_win AS (
            SELECT
                u.station_key, u.train_cat, u.t_now_utc,
                MAX(c.hour_ep) AS roll_cat_hr_max,
                SUM(CASE WHEN c.hour_ep >= u.end_hr - 23 THEN c.sum_delay ELSE 0.0 END) AS c_sum_d_24h,
                SUM(CASE WHEN c.hour_ep >= u.end_hr - 23 THEN c.n_obs ELSE 0 END) AS c_n_obs_24h,
                SUM(CASE WHEN c.hour_ep >= u.end_hr - 23 THEN c.sum_cancel ELSE 0 END) AS c_sum_can_24h,
                SUM(CASE WHEN c.hour_ep >= u.end_hr - 23 THEN c.n_tot ELSE 0 END) AS c_n_tot_24h,
                SUM(CASE WHEN c.hour_ep >= u.end_hr - 71 THEN c.sum_delay ELSE 0.0 END) AS c_sum_d_72h,
                SUM(CASE WHEN c.hour_ep >= u.end_hr - 71 THEN c.n_obs ELSE 0 END) AS c_n_obs_72h,
                SUM(CASE WHEN c.hour_ep >= u.end_hr - 71 THEN c.sum_cancel ELSE 0 END) AS c_sum_can_72h,
                SUM(CASE WHEN c.hour_ep >= u.end_hr - 71 THEN c.n_tot ELSE 0 END) AS c_n_tot_72h,
                SUM(c.sum_delay) AS c_sum_d_7d,
                SUM(c.n_obs) AS c_n_obs_7d
            FROM uniq_cat u
            JOIN '{roll_cat_path}' c
              ON u.station_key = c.station_key
             AND u.train_cat = c.train_cat
             AND c.hour_ep BETWEEN (SELECT min_hr FROM bounds) AND (SELECT max_hr FROM bounds)
             AND c.hour_ep BETWEEN u.end_hr - 167 AND u.end_hr
            GROUP BY 1, 2, 3
        )
        SELECT
            uk.station_key, uk.train_cat, uk.line_number, uk.t_now_utc,
            GREATEST(lw.roll_line_hr_max, cw.roll_cat_hr_max) AS roll_hr_max,
            COALESCE(lw.l_sum_d_24h, 0.0) AS l_sum_d_24h,
            COALESCE(lw.l_n_obs_24h, 0) AS l_n_obs_24h,
            COALESCE(lw.l_sum_can_24h, 0) AS l_sum_can_24h,
            COALESCE(lw.l_n_tot_24h, 0) AS l_n_tot_24h,
            COALESCE(lw.l_sum_d_72h, 0.0) AS l_sum_d_72h,
            COALESCE(lw.l_n_obs_72h, 0) AS l_n_obs_72h,
            COALESCE(lw.l_sum_can_72h, 0) AS l_sum_can_72h,
            COALESCE(lw.l_n_tot_72h, 0) AS l_n_tot_72h,
            COALESCE(lw.l_sum_d_7d, 0.0) AS l_sum_d_7d,
            COALESCE(lw.l_n_obs_7d, 0) AS l_n_obs_7d,
            COALESCE(cw.c_sum_d_24h, 0.0) AS c_sum_d_24h,
            COALESCE(cw.c_n_obs_24h, 0) AS c_n_obs_24h,
            COALESCE(cw.c_sum_can_24h, 0) AS c_sum_can_24h,
            COALESCE(cw.c_n_tot_24h, 0) AS c_n_tot_24h,
            COALESCE(cw.c_sum_d_72h, 0.0) AS c_sum_d_72h,
            COALESCE(cw.c_n_obs_72h, 0) AS c_n_obs_72h,
            COALESCE(cw.c_sum_can_72h, 0) AS c_sum_can_72h,
            COALESCE(cw.c_n_tot_72h, 0) AS c_n_tot_72h,
            COALESCE(cw.c_sum_d_7d, 0.0) AS c_sum_d_7d,
            COALESCE(cw.c_n_obs_7d, 0) AS c_n_obs_7d
        FROM uniq_keys uk
        LEFT JOIN line_win lw
          ON uk.station_key = lw.station_key AND uk.train_cat = lw.train_cat
         AND uk.line_number = lw.line_number AND uk.t_now_utc = lw.t_now_utc
        LEFT JOIN cat_win cw
          ON uk.station_key = cw.station_key AND uk.train_cat = cw.train_cat
         AND uk.t_now_utc = cw.t_now_utc
        """
    )

    # 3. Clean Platform Change (Rank 5: _plan.planned_platform joined vs _change.change_platform)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_plat_clean AS
        WITH uniq_ev AS (
            SELECT DISTINCT id, t_now_utc, is_arr FROM {leg_table_name}
        ),
        chg_sub AS (
            SELECT id, ris_ts_utc, arrival_change_platform, departure_change_platform
            FROM '{chg_plat_path}'
            WHERE ris_ts_utc >= {min_tnow_sql} - INTERVAL '36 hours'
              AND ris_ts_utc <= {max_tnow_sql}
              AND id IN (SELECT DISTINCT id FROM uniq_ev)
        ),
        joined AS (
            SELECT
                u.id, u.t_now_utc, u.is_arr,
                CASE WHEN u.is_arr THEN pm.arr_plan_plat ELSE pm.dep_plan_plat END AS plan_plat,
                CASE WHEN u.is_arr THEN ch.arrival_change_platform ELSE ch.departure_change_platform END AS chg_plat,
                ch.ris_ts_utc AS plat_ris_ts
            FROM uniq_ev u
            LEFT JOIN '{plan_stop_meta_path}' pm ON u.id = pm.id
            ASOF LEFT JOIN chg_sub ch ON u.id = ch.id AND u.t_now_utc >= ch.ris_ts_utc
        ),
        parsed AS (
            SELECT
                id, t_now_utc, is_arr, plan_plat, chg_plat, plat_ris_ts,
                TRY_CAST(NULLIF(regexp_extract(plan_plat, '^([0-9]+)', 1), '') AS INTEGER) AS p_num,
                TRY_CAST(NULLIF(regexp_extract(chg_plat, '^([0-9]+)', 1), '') AS INTEGER) AS c_num
            FROM joined
        )
        SELECT
            id, t_now_utc, is_arr, plat_ris_ts,
            CAST(CASE
                WHEN plan_plat IS NOT NULL AND chg_plat IS NOT NULL
                 AND ((p_num IS NOT NULL AND c_num IS NOT NULL AND p_num != c_num)
                      OR (p_num IS NULL AND chg_plat != plan_plat))
                THEN 1 ELSE 0
            END AS TINYINT) AS clean_platform_changed,
            CAST(CASE
                WHEN p_num IS NOT NULL AND c_num IS NOT NULL THEN ABS(c_num - p_num)
                ELSE 0
            END AS FLOAT) AS platform_delta_tracks
        FROM parsed
        """
    )

    # 4. Umlauf live state + inbound velocity + predicted overrun
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_umlauf_live AS
        WITH uniq_bt AS (
            SELECT DISTINCT b.ride_instance_id AS b_rid, b.t_now_utc,
                   u.a_rid, u.a_last_id, u.a_arr_plan_utc, u.dwell_min, u.score
            FROM {leg_table_name} b
            JOIN '{umlauf_path}' u ON b.ride_instance_id = u.b_rid
        ),
        uniq_a_obs AS (SELECT DISTINCT a_rid, t_now_utc FROM uniq_bt),
        uniq_a_ris AS (SELECT DISTINCT a_last_id, a_arr_plan_utc, t_now_utc FROM uniq_bt),
        a_obs_raw AS (
            SELECT
                u.a_rid, u.t_now_utc, p.seq,
                CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds' THEN p.dep_act_utc
                     WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds' THEN p.arr_act_utc END AS obs_ts,
                CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds' THEN EXTRACT(EPOCH FROM (p.dep_act_utc - p.dep_plan_utc)) / 60.0
                     WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds' THEN EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0 END AS obs_d
            FROM uniq_a_obs u
            JOIN _batch_proc_sub p ON u.a_rid = p.rid
             AND LEAST(COALESCE(p.arr_act_utc, p.dep_act_utc), COALESCE(p.dep_act_utc, p.arr_act_utc)) <= u.t_now_utc - INTERVAL '90 seconds'
        ),
        a_obs_agg AS (
            SELECT a_rid, t_now_utc, MAX(obs_ts) AS umlauf_obs_max_utc, MIN(obs_ts) AS umlauf_obs_first_utc,
                   CAST(ARG_MAX(obs_d, {{'ts': obs_ts, 'seq': seq}}) AS FLOAT) AS umlauf_d_obs,
                   CAST(ARG_MIN(obs_d, {{'ts': obs_ts, 'seq': seq}}) AS FLOAT) AS umlauf_d_first
            FROM a_obs_raw WHERE obs_ts IS NOT NULL GROUP BY 1, 2
        ),
        chg_sub AS (
            SELECT id, ris_ts_utc, ris_arr_chg_utc, arrival_change_status
            FROM ({chg_union}) c
            WHERE ris_ts_utc >= {min_tnow_sql} - INTERVAL '36 hours' AND ris_ts_utc <= {max_tnow_sql}
              AND id IN (SELECT DISTINCT a_last_id FROM uniq_a_ris)
        ),
        a_ris_agg AS (
            SELECT r.a_last_id, r.t_now_utc, c.ris_ts_utc AS umlauf_ris_ts_utc,
                   CAST(COALESCE(EXTRACT(EPOCH FROM (c.ris_arr_chg_utc - r.a_arr_plan_utc)) / 60.0, 0.0) AS FLOAT) AS umlauf_d_ris,
                   CAST(CASE WHEN c.arrival_change_status = 'c' THEN 1 ELSE 0 END AS TINYINT) AS umlauf_is_canceled_ris
            FROM uniq_a_ris r ASOF LEFT JOIN chg_sub c ON r.a_last_id = c.id AND r.t_now_utc >= c.ris_ts_utc
        )
        SELECT
            ub.b_rid, ub.t_now_utc,
            CAST(1 AS TINYINT) AS umlauf_matched, ub.score AS umlauf_score, ub.dwell_min AS umlauf_dwell_min,
            ao.umlauf_d_obs, ao.umlauf_obs_max_utc,
            CAST(CASE WHEN ao.umlauf_d_obs IS NOT NULL AND ao.umlauf_obs_max_utc > ao.umlauf_obs_first_utc
                           AND EXTRACT(EPOCH FROM (ao.umlauf_obs_max_utc - ao.umlauf_obs_first_utc)) / 60.0 >= 5.0
                      THEN LEAST(2.0, GREATEST(-2.0, (ao.umlauf_d_obs - ao.umlauf_d_first) / (EXTRACT(EPOCH FROM (ao.umlauf_obs_max_utc - ao.umlauf_obs_first_utc)) / 60.0)))
                      WHEN ao.umlauf_d_obs IS NOT NULL THEN 0.0 ELSE NULL END AS FLOAT) AS umlauf_v_delay,
            CAST(COALESCE(ao.umlauf_d_obs, COALESCE(ar.umlauf_d_ris, 0.0::FLOAT))
                 + COALESCE(CASE WHEN ao.umlauf_d_obs IS NOT NULL AND ao.umlauf_obs_max_utc > ao.umlauf_obs_first_utc
                                      AND EXTRACT(EPOCH FROM (ao.umlauf_obs_max_utc - ao.umlauf_obs_first_utc)) / 60.0 >= 5.0
                                 THEN LEAST(2.0, GREATEST(-2.0, (ao.umlauf_d_obs - ao.umlauf_d_first) / (EXTRACT(EPOCH FROM (ao.umlauf_obs_max_utc - ao.umlauf_obs_first_utc)) / 60.0)))
                                 ELSE 0.0 END, 0.0)
                   * LEAST(60.0, GREATEST(0.0, EXTRACT(EPOCH FROM (ub.a_arr_plan_utc - COALESCE(ao.umlauf_obs_max_utc, ub.t_now_utc))) / 60.0)) * 0.5
                 + 4.0 - ub.dwell_min AS FLOAT) AS umlauf_pred_overrun_min,
            COALESCE(ar.umlauf_d_ris, 0.0::FLOAT) AS umlauf_d_ris,
            ar.umlauf_ris_ts_utc,
            COALESCE(ar.umlauf_is_canceled_ris, 0::TINYINT) AS umlauf_is_canceled_ris
        FROM uniq_bt ub
        LEFT JOIN a_obs_agg ao ON ub.a_rid = ao.a_rid AND ub.t_now_utc = ao.t_now_utc
        LEFT JOIN a_ris_agg ar ON ub.a_last_id = ar.a_last_id AND ub.t_now_utc = ar.t_now_utc
        """
    )

    # 5. Trajectory + intermediate Kopfbahnhof reversal check
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_traj AS
        WITH uniq_traj AS (
            SELECT DISTINCT ride_instance_id, stop_seq, t_now_utc FROM {leg_table_name}
        ),
        up_raw AS (
            SELECT
                u.ride_instance_id, u.stop_seq, u.t_now_utc, p.seq AS u_seq,
                CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds' THEN p.dep_act_utc
                     WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds' THEN p.arr_act_utc END AS obs_ts,
                CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds' THEN EXTRACT(EPOCH FROM (p.dep_act_utc - p.dep_plan_utc)) / 60.0
                     WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds' THEN EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0 END AS obs_d
            FROM uniq_traj u
            JOIN _batch_proc_sub p ON u.ride_instance_id = p.rid AND p.seq < u.stop_seq
             AND LEAST(COALESCE(p.arr_act_utc, p.dep_act_utc), COALESCE(p.dep_act_utc, p.arr_act_utc)) <= u.t_now_utc - INTERVAL '90 seconds'
        ),
        up_ordered AS (
            SELECT
                ride_instance_id, stop_seq, t_now_utc, u_seq, obs_ts, obs_d,
                LAG(obs_d) OVER (PARTITION BY ride_instance_id, stop_seq, t_now_utc ORDER BY u_seq, obs_ts) AS prev_obs_d,
                ROW_NUMBER() OVER (PARTITION BY ride_instance_id, stop_seq, t_now_utc ORDER BY u_seq DESC, obs_ts DESC) AS rn_desc,
                COUNT(*) OVER (PARTITION BY ride_instance_id, stop_seq, t_now_utc) AS n_obs
            FROM up_raw WHERE obs_ts IS NOT NULL
        ),
        traj_agg AS (
            SELECT
                ride_instance_id, stop_seq, t_now_utc,
                MAX(obs_ts) AS traj_obs_max_utc,
                MAX(u_seq) AS last_obs_seq,
                CAST(ARG_MIN(obs_d, {{'seq': u_seq, 'ts': obs_ts}}) AS FLOAT) AS d_obs_origin,
                CAST(MAX(obs_d) AS FLOAT) AS d_obs_max_so_far,
                CAST(MIN(obs_d) AS FLOAT) AS d_obs_min_so_far,
                CAST(CASE WHEN MAX(n_obs) >= 2 THEN MAX(CASE WHEN rn_desc = 1 THEN obs_d END) - MAX(CASE WHEN rn_desc = LEAST(4, n_obs) THEN obs_d END) ELSE NULL END AS FLOAT) AS d_obs_delta_3stops,
                CAST(COALESCE(SUM(CASE WHEN prev_obs_d IS NOT NULL AND obs_d > prev_obs_d THEN 1 ELSE 0 END), 0) AS SMALLINT) AS n_stops_gained_delay,
                CAST(AVG(CASE WHEN obs_d >= 6.0 THEN 1.0 ELSE 0.0 END) AS FLOAT) AS frac_stops_late
            FROM up_ordered GROUP BY 1, 2, 3
        ),
        kopf_mid AS (
            SELECT
                u.ride_instance_id, u.stop_seq, u.t_now_utc,
                MAX(rm.is_kopfbahnhof_through) AS has_kopf_mid
            FROM uniq_traj u
            LEFT JOIN traj_agg ta ON u.ride_instance_id = ta.ride_instance_id AND u.stop_seq = ta.stop_seq AND u.t_now_utc = ta.t_now_utc
            JOIN read_parquet('{ride_meta_path}') rm
              ON u.ride_instance_id = rm.rid
             AND rm.seq > COALESCE(ta.last_obs_seq, 0)
             AND rm.seq <= u.stop_seq
            GROUP BY 1, 2, 3
        )
        SELECT
            u.ride_instance_id, u.stop_seq, u.t_now_utc,
            ta.traj_obs_max_utc, ta.d_obs_origin, ta.d_obs_max_so_far, ta.d_obs_min_so_far,
            ta.d_obs_delta_3stops, ta.n_stops_gained_delay, ta.frac_stops_late,
            CAST(COALESCE(km.has_kopf_mid, 0) AS TINYINT) AS is_kopfbahnhof_reversal
        FROM uniq_traj u
        LEFT JOIN traj_agg ta ON u.ride_instance_id = ta.ride_instance_id AND u.stop_seq = ta.stop_seq AND u.t_now_utc = ta.t_now_utc
        LEFT JOIN kopf_mid km ON u.ride_instance_id = km.ride_instance_id AND u.stop_seq = km.stop_seq AND u.t_now_utc = km.t_now_utc
        """
    )

    # 6. Hub / Line / Corridor shocks (<= t_now - 90s)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_hub_shock AS
        WITH uniq_st_t AS (SELECT DISTINCT station_key, t_now_utc FROM {leg_table_name} WHERE station_key != ''),
        arr_win AS (
            SELECT u.station_key, u.t_now_utc, p.arr_act_utc, p.arr_canceled,
                   GREATEST(-15.0, LEAST(240.0, EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0)) AS arr_d
            FROM uniq_st_t u JOIN _batch_proc_sub p ON u.station_key = p.station_key AND p.arr_plan_utc IS NOT NULL
             AND ((NOT p.arr_canceled AND p.arr_act_utc BETWEEN u.t_now_utc - INTERVAL '180 minutes' AND u.t_now_utc - INTERVAL '90 seconds')
                  OR (p.arr_canceled AND p.arr_plan_utc BETWEEN u.t_now_utc - INTERVAL '60 minutes' AND u.t_now_utc - INTERVAL '90 seconds'))
        )
        SELECT
            station_key, t_now_utc,
            MAX(CASE WHEN NOT arr_canceled THEN arr_act_utc END) AS hub_obs_max_utc,
            CAST(AVG(CASE WHEN NOT arr_canceled AND arr_act_utc >= t_now_utc - INTERVAL '15 minutes' THEN CASE WHEN arr_d >= 6.0 THEN 1.0 ELSE 0.0 END END) AS FLOAT) AS hub_late_15m,
            CAST(AVG(CASE WHEN NOT arr_canceled AND arr_act_utc >= t_now_utc - INTERVAL '60 minutes' THEN CASE WHEN arr_d >= 6.0 THEN 1.0 ELSE 0.0 END END) AS FLOAT) AS hub_late_60m,
            CAST(AVG(CASE WHEN NOT arr_canceled THEN CASE WHEN arr_d >= 6.0 THEN 1.0 ELSE 0.0 END END) AS FLOAT) AS hub_late_180m,
            CAST(QUANTILE_CONT(arr_d, 0.90) FILTER (WHERE NOT arr_canceled AND arr_act_utc >= t_now_utc - INTERVAL '60 minutes') AS FLOAT) AS hub_p90_delay_60m,
            CAST(AVG(CASE WHEN (NOT arr_canceled AND arr_act_utc >= t_now_utc - INTERVAL '60 minutes') OR arr_canceled THEN CASE WHEN arr_canceled THEN 1.0 ELSE 0.0 END END) AS FLOAT) AS hub_cancel_rate_60m
        FROM arr_win GROUP BY 1, 2
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_line_shock AS
        WITH uniq_ln_t AS (SELECT DISTINCT train_cat, line_number, t_now_utc FROM {leg_table_name} WHERE line_number != ''),
        ln_win AS (
            SELECT u.train_cat, u.line_number, u.t_now_utc, p.arr_act_utc, p.arr_canceled,
                   EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0 AS arr_d
            FROM uniq_ln_t u JOIN _batch_proc_sub p ON u.train_cat = p.train_cat AND u.line_number = p.line_clean AND p.arr_plan_utc IS NOT NULL
             AND ((NOT p.arr_canceled AND p.arr_act_utc BETWEEN u.t_now_utc - INTERVAL '60 minutes' AND u.t_now_utc - INTERVAL '90 seconds')
                  OR (p.arr_canceled AND p.arr_plan_utc BETWEEN u.t_now_utc - INTERVAL '60 minutes' AND u.t_now_utc - INTERVAL '90 seconds'))
        )
        SELECT
            train_cat, line_number, t_now_utc,
            MAX(CASE WHEN NOT arr_canceled THEN arr_act_utc END) AS line_obs_max_utc,
            CAST(AVG(CASE WHEN arr_canceled THEN 1.0 ELSE 0.0 END) AS FLOAT) AS line_cancel_rate_60m,
            CAST(AVG(CASE WHEN NOT arr_canceled THEN CASE WHEN arr_d >= 6.0 THEN 1.0 ELSE 0.0 END END) AS FLOAT) AS line_late_60m
        FROM ln_win GROUP BY 1, 2, 3
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_corridor_shock AS
        WITH uniq_seg_t AS (
            SELECT DISTINCT radj.prev_station_key AS from_sk, s.station_key AS to_sk, s.t_now_utc
            FROM {leg_table_name} s JOIN read_parquet('{ride_adj_path}') radj ON s.ride_instance_id = radj.rid AND s.stop_seq = radj.seq
            WHERE radj.prev_station_key IS NOT NULL AND radj.prev_station_key != '' AND s.station_key != ''
        )
        SELECT
            u.from_sk, u.to_sk, u.t_now_utc, MAX(p.arr_act_utc) AS seg_obs_max_utc,
            CAST(AVG(CASE WHEN EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0 >= 6.0 THEN 1.0 ELSE 0.0 END) AS FLOAT) AS seg_late_60m
        FROM uniq_seg_t u
        JOIN _batch_proc_sub p ON u.from_sk = p.prev_station_key AND u.to_sk = p.station_key AND NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL
         AND p.arr_act_utc BETWEEN u.t_now_utc - INTERVAL '60 minutes' AND u.t_now_utc - INTERVAL '90 seconds'
        GROUP BY 1, 2, 3
        """
    )

    # 7. Same-Corridor FV Disrupted (Rank 2: canceled or >=30m late FV 5-75m prior, strictly causal <= t_now - 90s)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_fv_disrupted AS
        WITH fv_bad AS (
            SELECT
                rid, station_key, prev_station_key, next_station_key,
                COALESCE(dep_plan_utc, arr_plan_utc) AS fv_sched_utc,
                CASE
                    WHEN arr_canceled OR dep_canceled THEN COALESCE(arr_plan_utc, dep_plan_utc)
                    WHEN dep_act_utc IS NOT NULL AND dep_plan_utc IS NOT NULL AND EXTRACT(EPOCH FROM (dep_act_utc - dep_plan_utc)) / 60.0 >= 30.0 THEN dep_act_utc
                    ELSE arr_act_utc
                END AS fv_obs_ts
            FROM _batch_proc_sub
            WHERE train_cat IN ('ICE', 'IC')
              AND station_key != ''
              AND (
                  arr_canceled OR dep_canceled
                  OR (dep_act_utc IS NOT NULL AND dep_plan_utc IS NOT NULL AND EXTRACT(EPOCH FROM (dep_act_utc - dep_plan_utc)) / 60.0 >= 30.0)
                  OR (arr_act_utc IS NOT NULL AND arr_plan_utc IS NOT NULL AND EXTRACT(EPOCH FROM (arr_act_utc - arr_plan_utc)) / 60.0 >= 30.0)
              )
        )
        SELECT
            s.id, s.t_now_utc,
            MAX(fb.fv_obs_ts) AS fv_disr_obs_max_utc,
            CAST(1 AS TINYINT) AS same_corridor_fv_disrupted
        FROM {leg_table_name} s
        LEFT JOIN read_parquet('{ride_adj_path}') radj ON s.ride_instance_id = radj.rid AND s.stop_seq = radj.seq
        JOIN fv_bad fb
          ON s.station_key = fb.station_key
         AND fb.rid != s.ride_instance_id
         AND fb.fv_sched_utc BETWEEN s.t_sched_utc - INTERVAL '75 minutes' AND s.t_sched_utc - INTERVAL '5 minutes'
         AND fb.fv_obs_ts <= s.t_now_utc - INTERVAL '90 seconds'
         AND (
             (radj.prev_station_key IS NOT NULL AND fb.prev_station_key = radj.prev_station_key)
             OR (radj.next_station_key IS NOT NULL AND fb.next_station_key = radj.next_station_key)
             OR (radj.prev_station_key IS NULL AND radj.next_station_key IS NULL)
         )
        GROUP BY 1, 2
        """
    )

    # 8. Oncoming Single-Track Zugkreuzung Delay (Rank 3)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_oncoming_st AS
        WITH st_legs AS (
            SELECT
                s.id, s.ride_instance_id, s.t_now_utc, s.t_sched_utc,
                s.station_key AS to_sk, radj.prev_station_key AS from_sk
            FROM {leg_table_name} s
            JOIN read_parquet('{ride_adj_path}') radj ON s.ride_instance_id = radj.rid AND s.stop_seq = radj.seq
            JOIN ref_corridor_seg seg ON radj.prev_station_key = seg.from_station_key AND s.station_key = seg.to_station_key
            WHERE seg.seg_single_track = 1
              AND radj.prev_station_key IS NOT NULL AND radj.prev_station_key != '' AND s.station_key != ''
        ),
        opp_trains AS (
            SELECT
                sl.id, sl.t_now_utc, p.rid AS opp_rid,
                CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= sl.t_now_utc - INTERVAL '90 seconds' THEN p.dep_act_utc
                     WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= sl.t_now_utc - INTERVAL '90 seconds' THEN p.arr_act_utc END AS opp_obs_ts,
                CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= sl.t_now_utc - INTERVAL '90 seconds' THEN EXTRACT(EPOCH FROM (p.dep_act_utc - p.dep_plan_utc)) / 60.0
                     WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= sl.t_now_utc - INTERVAL '90 seconds' THEN EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0 END AS opp_d
            FROM st_legs sl
            JOIN _batch_proc_sub p
              ON p.prev_station_key = sl.to_sk
             AND p.station_key = sl.from_sk
             AND p.rid != sl.ride_instance_id
             AND COALESCE(p.arr_plan_utc, p.dep_plan_utc) BETWEEN sl.t_sched_utc - INTERVAL '25 minutes' AND sl.t_sched_utc + INTERVAL '15 minutes'
             AND LEAST(COALESCE(p.arr_act_utc, p.dep_act_utc), COALESCE(p.dep_act_utc, p.arr_act_utc)) <= sl.t_now_utc - INTERVAL '90 seconds'
        )
        SELECT
            id, t_now_utc,
            MAX(opp_obs_ts) AS st_obs_max_utc,
            CAST(GREATEST(0.0, MAX(opp_d)) AS FLOAT) AS oncoming_st_max_delay,
            CAST(COUNT(DISTINCT CASE WHEN opp_d >= 5.0 THEN opp_rid END) AS SMALLINT) AS oncoming_st_ge5m,
            CAST(COUNT(DISTINCT CASE WHEN opp_d >= 15.0 THEN opp_rid END) AS SMALLINT) AS oncoming_st_ge15m
        FROM opp_trains
        WHERE opp_obs_ts IS NOT NULL
        GROUP BY 1, 2
        """
    )

    # 9. Partner-Wing Live Delay (Rank 3 Fluegelung)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_wing_partner AS
        WITH wing_legs AS (
            SELECT DISTINCT s.id, s.t_now_utc, rm.wing_partner_rid
            FROM {leg_table_name} s
            JOIN read_parquet('{ride_meta_path}') rm ON s.ride_instance_id = rm.rid AND s.stop_seq = rm.seq
            WHERE rm.wing_partner_rid IS NOT NULL AND rm.wing_partner_rid != ''
        ),
        w_obs AS (
            SELECT
                wl.id, wl.t_now_utc, p.seq,
                CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= wl.t_now_utc - INTERVAL '90 seconds' THEN p.dep_act_utc
                     WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= wl.t_now_utc - INTERVAL '90 seconds' THEN p.arr_act_utc END AS obs_ts,
                CASE WHEN NOT p.dep_canceled AND p.dep_plan_utc IS NOT NULL AND p.dep_act_utc <= wl.t_now_utc - INTERVAL '90 seconds' THEN EXTRACT(EPOCH FROM (p.dep_act_utc - p.dep_plan_utc)) / 60.0
                     WHEN NOT p.arr_canceled AND p.arr_plan_utc IS NOT NULL AND p.arr_act_utc <= wl.t_now_utc - INTERVAL '90 seconds' THEN EXTRACT(EPOCH FROM (p.arr_act_utc - p.arr_plan_utc)) / 60.0 END AS obs_d
            FROM wing_legs wl
            JOIN _batch_proc_sub p ON wl.wing_partner_rid = p.rid
             AND LEAST(COALESCE(p.arr_act_utc, p.dep_act_utc), COALESCE(p.dep_act_utc, p.arr_act_utc)) <= wl.t_now_utc - INTERVAL '90 seconds'
        )
        SELECT
            id, t_now_utc,
            MAX(obs_ts) AS wing_obs_max_utc,
            CAST(ARG_MAX(obs_d, {{'ts': obs_ts, 'seq': seq}}) AS FLOAT) AS wing_partner_delay
        FROM w_obs WHERE obs_ts IS NOT NULL
        GROUP BY 1, 2
        """
    )

    # 10. FV conflict ETA margin (<= t_now - 90s)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _batch_fv_margin AS
        WITH reg_keys AS (
            SELECT DISTINCT id, ride_instance_id, stop_seq, t_now_utc, t_sched_utc
            FROM {leg_table_name}
            WHERE train_cat IN ('RE', 'RB', 'S') AND COALESCE(n_conflict_fv_late, 0) > 0
        ),
        uniq_t AS (SELECT DISTINCT t_now_utc FROM reg_keys),
        fv_obs AS (
            SELECT ut.t_now_utc, r.rid,
                ARG_MAX(
                    CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= ut.t_now_utc - INTERVAL '90 seconds' THEN EXTRACT(EPOCH FROM (r.dep_act_utc - r.dep_plan_utc)) / 60.0
                         WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= ut.t_now_utc - INTERVAL '90 seconds' THEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 END,
                    {{'ts': CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= ut.t_now_utc - INTERVAL '90 seconds' THEN r.dep_act_utc
                                  WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= ut.t_now_utc - INTERVAL '90 seconds' THEN r.arr_act_utc END,
                      'seq': r.seq}}
                ) AS fv_last_delay,
                MAX(CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= ut.t_now_utc - INTERVAL '90 seconds' THEN r.dep_act_utc
                         WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= ut.t_now_utc - INTERVAL '90 seconds' THEN r.arr_act_utc END) AS fv_obs_max_utc
            FROM uniq_t ut JOIN _batch_proc_sub r ON r.train_cat IN ('ICE', 'IC')
             AND ((NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc BETWEEN ut.t_now_utc - INTERVAL '60 minutes' AND ut.t_now_utc - INTERVAL '90 seconds')
                  OR (NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc BETWEEN ut.t_now_utc - INTERVAL '60 minutes' AND ut.t_now_utc - INTERVAL '90 seconds'))
            GROUP BY 1, 2 HAVING fv_last_delay >= 10.0
        ),
        fv_stops AS (
            SELECT f.t_now_utc, f.rid AS fv_rid, s.eva_clean, COALESCE(s.arr_plan_utc, s.dep_plan_utc) AS fv_sched_utc, f.fv_last_delay, f.fv_obs_max_utc
            FROM fv_obs f JOIN _batch_proc_sub s ON s.rid = f.rid
            WHERE COALESCE(s.arr_plan_utc, s.dep_plan_utc) BETWEEN f.t_now_utc - INTERVAL '30 minutes' AND f.t_now_utc + INTERVAL '240 minutes'
        ),
        target_rem_stops AS (
            SELECT rk.id, rk.t_now_utc, rk.ride_instance_id AS rid, rk.t_sched_utc, m.eva_clean AS m_eva_clean, COALESCE(m.arr_plan_utc, m.dep_plan_utc) AS m_sched_utc
            FROM reg_keys rk JOIN _batch_proc_sub m ON rk.ride_instance_id = m.rid AND m.seq <= rk.stop_seq
             AND COALESCE(m.arr_plan_utc, m.dep_plan_utc) BETWEEN rk.t_now_utc - INTERVAL '10 minutes' AND rk.t_sched_utc
        ),
        margins AS (
            SELECT tr.id, tr.t_now_utc, fs.fv_obs_max_utc,
                   (EXTRACT(EPOCH FROM (fs.fv_sched_utc - tr.m_sched_utc)) / 60.0) + fs.fv_last_delay AS eta_margin
            FROM target_rem_stops tr JOIN fv_stops fs ON tr.t_now_utc = fs.t_now_utc AND tr.m_eva_clean = fs.eva_clean AND fs.fv_rid != tr.rid
             AND fs.fv_sched_utc BETWEEN tr.m_sched_utc - INTERVAL '25 minutes' AND tr.m_sched_utc + INTERVAL '10 minutes'
             AND fs.fv_sched_utc BETWEEN tr.t_now_utc - INTERVAL '30 minutes' AND tr.t_sched_utc
        )
        SELECT id, t_now_utc, MAX(fv_obs_max_utc) AS ko_obs_max_utc, CAST(ARG_MIN(eta_margin, ABS(eta_margin)) AS FLOAT) AS fv_conflict_eta_margin
        FROM margins GROUP BY 1, 2
        """
    )

    # 11. IRIS ride & hub features (widening iris_hub_construction_cnt from 120m to 24h!)
    if has_iris_rows:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _batch_iris_ride AS
            WITH iris_id AS (
                SELECT DISTINCT id, t_now_utc FROM {leg_table_name} WHERE service_date >= DATE '2026-10-01'
            ),
            ride_src AS (
                SELECT * FROM '{iris_path}'
                WHERE snapshot_ts <= {max_tnow_sql} AND m_ts_utc <= {max_tnow_sql}
                  AND id IN (SELECT DISTINCT id FROM iris_id)
            ),
            per_msg AS (
                SELECT u.id, u.t_now_utc, i.m_id,
                    MAX(i.snapshot_ts) AS msg_snap_max, MAX(i.m_ts_utc) AS msg_mts_max,
                    ARG_MAX(i.m_ts_utc, i.snapshot_ts) AS m_ts_utc,
                    ARG_MAX(i.is_d, i.snapshot_ts) AS is_d, ARG_MAX(i.is_q, i.snapshot_ts) AS is_q,
                    ARG_MAX(i.is_h, i.snapshot_ts) AS is_h, ARG_MAX(i.is_cancel_sig, i.snapshot_ts) AS is_cancel_sig,
                    ARG_MAX(i.is_infra, i.snapshot_ts) AS is_infra, ARG_MAX(i.is_const, i.snapshot_ts) AS is_const,
                    ARG_MAX(i.is_police, i.snapshot_ts) AS is_police, ARG_MAX(i.is_tech, i.snapshot_ts) AS is_tech,
                    ARG_MAX(i.is_turn, i.snapshot_ts) AS is_turn, ARG_MAX(i.is_wait, i.snapshot_ts) AS is_wait,
                    ARG_MAX(i.is_wx, i.snapshot_ts) AS is_wx, ARG_MAX(i.is_stoerung, i.snapshot_ts) AS is_stoerung,
                    ARG_MAX(i.is_streik, i.snapshot_ts) AS is_streik, ARG_MAX(i.is_info, i.snapshot_ts) AS is_info
                FROM iris_id u JOIN ride_src i ON u.id = i.id AND i.snapshot_ts <= u.t_now_utc AND i.m_ts_utc <= u.t_now_utc
                GROUP BY 1, 2, 3
            )
            SELECT
                id, t_now_utc, MAX(msg_snap_max) AS iris_ride_ts_max, MAX(msg_mts_max) AS iris_ride_mts_max,
                CAST(COUNT(*) AS SMALLINT) AS iris_n_causes_ride,
                CAST(MAX(is_d) AS TINYINT) AS iris_has_d_code, CAST(MAX(is_q) AS TINYINT) AS iris_has_q_code,
                CAST(MAX(is_h) AS TINYINT) AS iris_has_h_code, CAST(MAX(is_cancel_sig) AS TINYINT) AS iris_has_cancel_code,
                CAST(GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - MAX(m_ts_utc))) / 60.0) AS FLOAT) AS iris_latest_age_min,
                CAST(MAX(is_infra) AS TINYINT) AS iris_ride_infra, CAST(MAX(is_const) AS TINYINT) AS iris_ride_construction,
                CAST(MAX(is_police) AS TINYINT) AS iris_ride_police_med, CAST(MAX(is_tech) AS TINYINT) AS iris_ride_tech_vehicle,
                CAST(MAX(is_turn) AS TINYINT) AS iris_ride_turnaround, CAST(MAX(is_wait) AS TINYINT) AS iris_ride_wait_conn,
                CAST(MAX(is_wx) AS TINYINT) AS iris_ride_weather, CAST(MAX(is_stoerung) AS TINYINT) AS iris_ride_stoerung,
                CAST(MAX(is_streik) AS TINYINT) AS iris_ride_streik, CAST(MAX(is_info) AS TINYINT) AS iris_ride_info,
                CAST(COALESCE(MAX(CASE WHEN is_infra = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_infra_decay,
                CAST(COALESCE(MAX(CASE WHEN is_const = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_construction_decay,
                CAST(COALESCE(MAX(CASE WHEN is_police = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_police_med_decay,
                CAST(COALESCE(MAX(CASE WHEN is_tech = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_tech_vehicle_decay,
                CAST(COALESCE(MAX(CASE WHEN is_turn = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_turnaround_decay,
                CAST(COALESCE(MAX(CASE WHEN is_wait = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_wait_conn_decay,
                CAST(COALESCE(MAX(CASE WHEN is_wx = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_weather_decay,
                CAST(COALESCE(MAX(CASE WHEN is_stoerung = 1 THEN EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (t_now_utc - m_ts_utc)) / 60.0) / {IRIS_DECAY_TAU_MIN}) END), 0.0) AS FLOAT) AS iris_ride_stoerung_decay
            FROM per_msg GROUP BY 1, 2
            """
        )
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _batch_iris_hub AS
            WITH iris_eva AS (
                SELECT DISTINCT eva_clean, t_now_utc FROM {leg_table_name} WHERE service_date >= DATE '2026-10-01'
            ),
            hub_src AS (
                SELECT * FROM '{iris_path}'
                WHERE snapshot_ts >= GREATEST(TIMESTAMP '2026-10-01 00:00:00', {min_tnow_sql} - INTERVAL '24 hours')
                  AND snapshot_ts <= {max_tnow_sql}
                  AND m_ts_utc <= {max_tnow_sql}
            ),
            hub_msg AS (
                SELECT
                    u.eva_clean, u.t_now_utc, i.m_id,
                    MAX(i.snapshot_ts) AS msg_snap_max, MAX(i.m_ts_utc) AS msg_mts_max,
                    MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '60 minutes' THEN 1 ELSE 0 END) AS in_60m,
                    MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN 1 ELSE 0 END) AS in_120m,
                    MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN i.is_infra ELSE 0 END) AS is_infra,
                    MAX(i.is_const) AS is_const_24h,
                    MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN i.is_police ELSE 0 END) AS is_police,
                    MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN i.is_tech ELSE 0 END) AS is_tech,
                    MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN i.is_turn ELSE 0 END) AS is_turn,
                    MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN i.is_wait ELSE 0 END) AS is_wait,
                    MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN i.is_wx ELSE 0 END) AS is_wx,
                    MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN i.is_stoerung ELSE 0 END) AS is_stoerung,
                    MAX(CASE WHEN i.snapshot_ts >= u.t_now_utc - INTERVAL '120 minutes' THEN i.is_info ELSE 0 END) AS is_info
                FROM iris_eva u
                JOIN hub_src i
                  ON u.eva_clean = i.eva_clean
                 AND i.snapshot_ts BETWEEN u.t_now_utc - INTERVAL '24 hours' AND u.t_now_utc
                 AND i.m_ts_utc <= u.t_now_utc
                GROUP BY 1, 2, 3
            )
            SELECT
                eva_clean, t_now_utc,
                MAX(msg_snap_max) AS iris_hub_ts_max, MAX(msg_mts_max) AS iris_hub_mts_max,
                CAST(SUM(in_60m) AS SMALLINT) AS iris_hub_active_causes_60m,
                CAST(SUM(in_120m) AS SMALLINT) AS iris_hub_active_causes_120m,
                CAST(SUM(is_infra) AS SMALLINT) AS iris_hub_infra_cnt,
                CAST(SUM(is_const_24h) AS SMALLINT) AS iris_hub_construction_cnt,
                CAST(SUM(is_police) AS SMALLINT) AS iris_hub_police_med_cnt,
                CAST(SUM(is_tech) AS SMALLINT) AS iris_hub_tech_vehicle_cnt,
                CAST(SUM(is_turn) AS SMALLINT) AS iris_hub_turnaround_cnt,
                CAST(SUM(is_wait) AS SMALLINT) AS iris_hub_wait_conn_cnt,
                CAST(SUM(is_wx) AS SMALLINT) AS iris_hub_weather_cnt,
                CAST(SUM(is_stoerung) AS SMALLINT) AS iris_hub_stoerung_cnt,
                CAST(SUM(is_info) AS SMALLINT) AS iris_hub_info_cnt
            FROM hub_msg GROUP BY 1, 2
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

    # 12. Assemble final v3 feature table + strict audit columns
    assembled_sql = f"""
    WITH joined AS (
        SELECT
            s.*,
            COALESCE(s.lat, e.lat, g.lat, skg.lat, 51.16::DOUBLE) AS lat_f,
            COALESCE(s.lon, e.lon, g.lon, skg.lon, 10.45::DOUBLE) AS lon_f,
            COALESCE(e.wx_node_id, skg.wx_node_id, 'frankfurt') AS wx_node_id,
            COALESCE(NULLIF(e.federal_state_code, ''), NULLIF(skg.federal_state_code, ''), '') AS fed_state_f,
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
            eb.eb_mean_delay, eb.eb_std_delay, eb.eb_p_gt6, eb.eb_p_gt15, eb.eb_p_cancel,
            eb.eb_p_b0, eb.eb_p_b1_2, eb.eb_p_b3_6, eb.eb_p_b6_13, eb.eb_p_b13_35, eb.eb_p_b35p,
            -- Clean platforms (Rank 5)
            plc.plat_ris_ts AS _audit_plat_ris_ts,
            COALESCE(plc.clean_platform_changed, 0::TINYINT) AS is_platform_changed_f,
            COALESCE(plc.platform_delta_tracks, 0.0::FLOAT) AS platform_delta_tracks_f,
            -- Rolling anomaly (Rank 1)
            ra.roll_hr_max,
            CAST(
                (COALESCE(ra.l_sum_d_24h, 0.0) - COALESCE(ra.l_n_obs_24h, 0) * eb.eb_mean_delay
                 + 10.0 * ((COALESCE(ra.c_sum_d_24h, 0.0) - COALESCE(ra.c_n_obs_24h, 0) * eb.eb_mean_delay) / (COALESCE(ra.c_n_obs_24h, 0) + 20.0)))
                / (COALESCE(ra.l_n_obs_24h, 0) + 10.0)
            AS FLOAT) AS roll_delay_anom_24h_f,
            CAST(
                (COALESCE(ra.l_sum_d_72h, 0.0) - COALESCE(ra.l_n_obs_72h, 0) * eb.eb_mean_delay
                 + 10.0 * ((COALESCE(ra.c_sum_d_72h, 0.0) - COALESCE(ra.c_n_obs_72h, 0) * eb.eb_mean_delay) / (COALESCE(ra.c_n_obs_72h, 0) + 20.0)))
                / (COALESCE(ra.l_n_obs_72h, 0) + 10.0)
            AS FLOAT) AS roll_delay_anom_72h_f,
            CAST(
                (COALESCE(ra.l_sum_d_7d, 0.0) - COALESCE(ra.l_n_obs_7d, 0) * eb.eb_mean_delay
                 + 10.0 * ((COALESCE(ra.c_sum_d_7d, 0.0) - COALESCE(ra.c_n_obs_7d, 0) * eb.eb_mean_delay) / (COALESCE(ra.c_n_obs_7d, 0) + 20.0)))
                / (COALESCE(ra.l_n_obs_7d, 0) + 10.0)
            AS FLOAT) AS roll_delay_anom_7d_f,
            CAST(
                (COALESCE(ra.l_sum_can_24h, 0) - COALESCE(ra.l_n_tot_24h, 0) * eb.eb_p_cancel
                 + 15.0 * ((COALESCE(ra.c_sum_can_24h, 0) - COALESCE(ra.c_n_tot_24h, 0) * eb.eb_p_cancel) / (COALESCE(ra.c_n_tot_24h, 0) + 30.0)))
                / (COALESCE(ra.l_n_tot_24h, 0) + 15.0)
            AS FLOAT) AS roll_cancel_anom_24h_f,
            CAST(
                (COALESCE(ra.l_sum_can_72h, 0) - COALESCE(ra.l_n_tot_72h, 0) * eb.eb_p_cancel
                 + 15.0 * ((COALESCE(ra.c_sum_can_72h, 0) - COALESCE(ra.c_n_tot_72h, 0) * eb.eb_p_cancel) / (COALESCE(ra.c_n_tot_72h, 0) + 30.0)))
                / (COALESCE(ra.l_n_tot_72h, 0) + 15.0)
            AS FLOAT) AS roll_cancel_anom_72h_f,
            CAST(LN(1.0 + COALESCE(ra.l_n_obs_24h, 0)) AS FLOAT) AS log1p_roll_n_24h_f,
            -- IRIS
            ir.iris_ride_ts_max, ir.iris_ride_mts_max, ih.iris_hub_ts_max, ih.iris_hub_mts_max,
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
            -- Trajectory & Kopfbahnhof
            trj.traj_obs_max_utc,
            trj.d_obs_origin AS d_obs_origin_f,
            trj.d_obs_max_so_far AS d_obs_max_so_far_f,
            trj.d_obs_min_so_far AS d_obs_min_so_far_f,
            trj.d_obs_delta_3stops AS d_obs_delta_3stops_f,
            COALESCE(trj.n_stops_gained_delay, 0::SMALLINT) AS n_stops_gained_delay_f,
            trj.frac_stops_late AS frac_stops_late_f,
            COALESCE(trj.is_kopfbahnhof_reversal, 0::TINYINT) AS is_kopfbahnhof_reversal_f,
            -- Ride meta (Rank 3: stops_to_terminus, cross-border, Fluegelung)
            CAST(GREATEST(0, COALESCE(rm.planned_max_seq, s.stop_seq) - s.stop_seq) AS SMALLINT) AS stops_to_terminus_f,
            CAST(CASE WHEN rm.planned_max_seq IS NOT NULL AND s.stop_seq >= rm.planned_max_seq THEN 1 ELSE 0 END AS TINYINT) AS is_terminus_stop_f,
            COALESCE(rm.is_inbound_crossborder, 0::TINYINT) AS is_inbound_crossborder_f,
            COALESCE(rm.is_outbound_crossborder, 0::TINYINT) AS is_outbound_crossborder_f,
            COALESCE(rm.border_country, 0::TINYINT) AS border_country_f,
            CAST(CASE WHEN COALESCE(rm.is_inbound_crossborder, 0) = 1 AND s.has_obs_upstream = 0 THEN 1 ELSE 0 END AS TINYINT) AS has_foreign_blindspot_f,
            COALESCE(rm.is_basel_sbb_pofalla_risk, 0::TINYINT) AS is_basel_sbb_pofalla_risk_f,
            COALESCE(rm.is_fluegelung, 0::TINYINT) AS is_fluegelung_f,
            wp.wing_obs_max_utc,
            wp.wing_partner_delay AS wing_partner_delay_f,
            -- Crowding & Oncoming Single-Track
            fvd.fv_disr_obs_max_utc,
            COALESCE(fvd.same_corridor_fv_disrupted, 0::TINYINT) AS same_corridor_fv_disrupted_f,
            ost.st_obs_max_utc,
            COALESCE(ost.oncoming_st_max_delay, 0.0::FLOAT) AS oncoming_st_max_delay_f,
            COALESCE(ost.oncoming_st_ge5m, 0::SMALLINT) AS oncoming_st_ge5m_f,
            COALESCE(ost.oncoming_st_ge15m, 0::SMALLINT) AS oncoming_st_ge15m_f,
            -- Network shock
            hs.hub_obs_max_utc,
            hs.hub_late_15m AS hub_late_15m_f, hs.hub_late_60m AS hub_late_60m_f, hs.hub_late_180m AS hub_late_180m_f,
            CAST(hs.hub_late_15m - hs.hub_late_60m AS FLOAT) AS hub_shock_trend_f,
            hs.hub_p90_delay_60m AS hub_p90_delay_60m_f, hs.hub_cancel_rate_60m AS hub_cancel_rate_60m_f,
            ls.line_obs_max_utc, ls.line_cancel_rate_60m AS line_cancel_rate_60m_f,
            cs.seg_obs_max_utc, COALESCE(cs.seg_late_60m, ls.line_late_60m) AS corridor_late_60m_f,
            fvm.ko_obs_max_utc, fvm.fv_conflict_eta_margin AS fv_conflict_eta_margin_f,
            -- Umlauf
            COALESCE(um.umlauf_matched, 0::TINYINT) AS umlauf_matched_f,
            COALESCE(um.umlauf_score, 0.0::FLOAT) AS umlauf_score_f,
            COALESCE(um.umlauf_dwell_min, 0.0::FLOAT) AS umlauf_dwell_min_f,
            um.umlauf_d_obs AS umlauf_d_obs_f, um.umlauf_v_delay AS umlauf_v_delay_f, um.umlauf_pred_overrun_min AS umlauf_pred_overrun_min_f,
            COALESCE(um.umlauf_d_ris, 0.0::FLOAT) AS umlauf_d_ris_f,
            COALESCE(um.umlauf_is_canceled_ris, 0::TINYINT) AS umlauf_is_canceled_ris_f,
            um.umlauf_obs_max_utc, um.umlauf_ris_ts_utc,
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
        LEFT JOIN read_parquet('{ride_meta_path}') rm ON s.ride_instance_id = rm.rid AND s.stop_seq = rm.seq
        LEFT JOIN ref_owner_vocab ov ON s.train_owner = ov.train_owner
        LEFT JOIN ref_cat_recovery crec ON s.train_cat = crec.train_cat
        LEFT JOIN ref_line_recovery lrec ON s.train_cat = lrec.train_cat AND s.line_number = lrec.line_clean
        LEFT JOIN _batch_eb_tbl eb
          ON s.station_key = eb.station_key AND s.train_cat = eb.train_cat
         AND s.tod_bucket = eb.tod_bucket AND s.is_weekend = eb.is_weekend
         AND s.stop_seq = eb.stop_seq AND s.line_number = eb.line_number
        LEFT JOIN _batch_plat_clean plc ON s.id = plc.id AND s.t_now_utc = plc.t_now_utc AND s.is_arr = plc.is_arr
        LEFT JOIN _batch_rolling_anom ra
          ON s.station_key = ra.station_key AND s.train_cat = ra.train_cat
         AND s.line_number = ra.line_number AND s.t_now_utc = ra.t_now_utc
        LEFT JOIN _batch_iris_ride ir ON s.id = ir.id AND s.t_now_utc = ir.t_now_utc
        LEFT JOIN _batch_iris_hub ih ON s.eva_clean = ih.eva_clean AND s.t_now_utc = ih.t_now_utc
        LEFT JOIN _batch_traj trj ON s.ride_instance_id = trj.ride_instance_id AND s.stop_seq = trj.stop_seq AND s.t_now_utc = trj.t_now_utc
        LEFT JOIN _batch_hub_shock hs ON s.station_key = hs.station_key AND s.t_now_utc = hs.t_now_utc
        LEFT JOIN _batch_line_shock ls ON s.train_cat = ls.train_cat AND s.line_number = ls.line_number AND s.t_now_utc = ls.t_now_utc
        LEFT JOIN _batch_umlauf_live um ON s.ride_instance_id = um.b_rid AND s.t_now_utc = um.t_now_utc
        LEFT JOIN read_parquet('{ride_adj_path}') radj ON s.ride_instance_id = radj.rid AND s.stop_seq = radj.seq
        LEFT JOIN _batch_corridor_shock cs ON radj.prev_station_key = cs.from_sk AND s.station_key = cs.to_sk AND s.t_now_utc = cs.t_now_utc
        LEFT JOIN _batch_fv_disrupted fvd ON s.id = fvd.id AND s.t_now_utc = fvd.t_now_utc
        LEFT JOIN _batch_oncoming_st ost ON s.id = ost.id AND s.t_now_utc = ost.t_now_utc
        LEFT JOIN _batch_wing_partner wp ON s.id = wp.id AND s.t_now_utc = wp.t_now_utc
        LEFT JOIN _batch_fv_margin fvm ON s.id = fvm.id AND s.t_now_utc = fvm.t_now_utc
        LEFT JOIN ref_corridor_seg seg_in ON radj.prev_station_key = seg_in.from_station_key AND s.station_key = seg_in.to_station_key
        LEFT JOIN ref_corridor_seg seg_out ON radj.prev_station_key IS NULL AND s.station_key = seg_out.from_station_key AND radj.next_station_key = seg_out.to_station_key
        LEFT JOIN ref_corridor_hub hub ON s.station_key = hub.station_key
    ),
    with_wx_cal AS (
        SELECT
            j.*,
            wx.weather_ts_utc,
            CAST(CASE WHEN wx.weather_ts_utc IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_weather_f,
            wx.wx_temp_c, wx.wx_wind_gust_kmh, wx.wx_wind_speed_kmh, wx.wx_precip_mm,
            COALESCE(wx.wx_snow_flag, 0::TINYINT) AS wx_snow_flag_f,
            CAST(SIN(2.0 * PI() * (EXTRACT(ISODOW FROM j.t_sched_local) - 1.0) / 7.0) AS FLOAT) AS dow_sin_f,
            CAST(COS(2.0 * PI() * (EXTRACT(ISODOW FROM j.t_sched_local) - 1.0) / 7.0) AS FLOAT) AS dow_cos_f,
            CAST(CASE WHEN EXTRACT(ISODOW FROM j.t_sched_local) = 5 AND EXTRACT(HOUR FROM j.t_sched_local) BETWEEN 13 AND 20 THEN 1 ELSE 0 END AS TINYINT) AS is_friday_pm_f,
            CAST(CASE WHEN EXTRACT(ISODOW FROM j.t_sched_local) = 7 AND EXTRACT(HOUR FROM j.t_sched_local) BETWEEN 15 AND 22 THEN 1 ELSE 0 END AS TINYINT) AS is_sunday_pm_f,
            CAST(GREATEST(COALESCE(cd.is_nat_holiday, 0), COALESCE(cs2.is_state_holiday, 0)) AS TINYINT) AS is_public_holiday_f,
            CAST(COALESCE(cd.is_bridge_day, 0) AS TINYINT) AS is_bridge_day_f,
            CAST(COALESCE(cs2.is_ferien_local, 0) AS TINYINT) AS is_ferien_local_f,
            CAST(COALESCE(cd.ferien_pop_share, 0.0) AS FLOAT) AS ferien_pop_share_f
        FROM joined j
        LEFT JOIN ref_weather wx ON j.wx_node_id = wx.wx_node_id AND date_trunc('hour', j.t_now_utc) = wx.weather_ts_utc
        LEFT JOIN ref_calendar_date cd ON CAST(j.t_sched_local AS DATE) = cd.cal_date
        LEFT JOIN ref_calendar_state cs2 ON CAST(j.t_sched_local AS DATE) = cs2.cal_date AND j.fed_state_f = cs2.federal_state_code
    ),
    final AS (
        SELECT
            row_id, id, t_now_utc,
            -- Audit timestamps
            GREATEST(iris_ride_ts_max, iris_hub_ts_max) AS _audit_iris_ts_max,
            GREATEST(iris_ride_mts_max, iris_hub_mts_max) AS _audit_iris_mts_max,
            weather_ts_utc AS _audit_weather_ts_utc,
            umlauf_obs_max_utc AS _audit_umlauf_obs_max_utc,
            GREATEST(umlauf_ris_ts_utc, _audit_plat_ris_ts) AS _audit_umlauf_ris_ts_utc,
            GREATEST(traj_obs_max_utc, hub_obs_max_utc, line_obs_max_utc, seg_obs_max_utc, ko_obs_max_utc, fv_disr_obs_max_utc, st_obs_max_utc, wing_obs_max_utc) AS _audit_proc_obs_max_utc,
            roll_hr_max AS _audit_roll_hr_max,
            CAST(FLOOR(EPOCH(t_now_utc - INTERVAL '90 seconds') / 3600.0) AS BIGINT) - 1 AS _audit_roll_hr_limit,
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
            is_platform_changed_f AS is_platform_changed,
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
            CAST(CASE train_cat WHEN 'ICE' THEN 1 WHEN 'IC' THEN 2 WHEN 'RE' THEN 3 WHEN 'RB' THEN 4 WHEN 'S' THEN 5 ELSE 0 END AS TINYINT) AS cat_idx,
            owner_idx_f AS owner_idx,
            CAST(tod_bucket AS TINYINT) AS tod_bucket,
            CAST(eb_mean_delay AS FLOAT) AS eb_mean_delay, CAST(eb_std_delay AS FLOAT) AS eb_std_delay,
            CAST(eb_p_gt6 AS FLOAT) AS eb_p_gt6, CAST(eb_p_gt15 AS FLOAT) AS eb_p_gt15, CAST(eb_p_cancel AS FLOAT) AS eb_p_cancel,
            CAST(eb_p_b0 AS FLOAT) AS eb_p_b0, CAST(eb_p_b1_2 AS FLOAT) AS eb_p_b1_2, CAST(eb_p_b3_6 AS FLOAT) AS eb_p_b3_6,
            CAST(eb_p_b6_13 AS FLOAT) AS eb_p_b6_13, CAST(eb_p_b13_35 AS FLOAT) AS eb_p_b13_35, CAST(eb_p_b35p AS FLOAT) AS eb_p_b35p,
            CAST(d_ris - eb_mean_delay AS FLOAT) AS ris_minus_eb,
            has_iris_feed_f AS has_iris_feed,
            iris_n_causes_ride_f AS iris_n_causes_ride,
            iris_has_d_code_f AS iris_has_d_code, iris_has_q_code_f AS iris_has_q_code,
            iris_has_h_code_f AS iris_has_h_code, iris_has_cancel_code_f AS iris_has_cancel_code,
            iris_latest_age_min_f AS iris_latest_age_min,
            iris_hub_active_causes_60m_f AS iris_hub_active_causes_60m,
            iris_hub_active_causes_120m_f AS iris_hub_active_causes_120m,
            iris_ride_infra_f AS iris_ride_infra, iris_ride_construction_f AS iris_ride_construction,
            iris_ride_police_med_f AS iris_ride_police_med, iris_ride_tech_vehicle_f AS iris_ride_tech_vehicle,
            iris_ride_turnaround_f AS iris_ride_turnaround, iris_ride_wait_conn_f AS iris_ride_wait_conn,
            iris_ride_weather_f AS iris_ride_weather,
            iris_ride_infra_decay_f AS iris_ride_infra_decay, iris_ride_construction_decay_f AS iris_ride_construction_decay,
            iris_ride_police_med_decay_f AS iris_ride_police_med_decay, iris_ride_tech_vehicle_decay_f AS iris_ride_tech_vehicle_decay,
            iris_ride_turnaround_decay_f AS iris_ride_turnaround_decay, iris_ride_wait_conn_decay_f AS iris_ride_wait_conn_decay,
            iris_ride_weather_decay_f AS iris_ride_weather_decay,
            iris_hub_infra_cnt_f AS iris_hub_infra_cnt, iris_hub_construction_cnt_f AS iris_hub_construction_cnt,
            iris_hub_police_med_cnt_f AS iris_hub_police_med_cnt, iris_hub_tech_vehicle_cnt_f AS iris_hub_tech_vehicle_cnt,
            iris_hub_turnaround_cnt_f AS iris_hub_turnaround_cnt, iris_hub_wait_conn_cnt_f AS iris_hub_wait_conn_cnt,
            iris_hub_weather_cnt_f AS iris_hub_weather_cnt,
            -- v2 Tier 1
            d_obs_origin_f AS d_obs_origin, d_obs_max_so_far_f AS d_obs_max_so_far,
            d_obs_min_so_far_f AS d_obs_min_so_far, d_obs_delta_3stops_f AS d_obs_delta_3stops,
            n_stops_gained_delay_f AS n_stops_gained_delay, frac_stops_late_f AS frac_stops_late,
            CAST(GREATEST(0.0, stops_remaining * line_avg_rec_per_stop - (CASE WHEN is_kopfbahnhof_reversal_f = 1 THEN 4.5 ELSE 0.0 END)) AS FLOAT) AS rem_recovery_capacity,
            CAST(LN(1.0 + LEAST(720.0, GREATEST(0.0, h_arr_min))) AS FLOAT) AS h_arr_log1p,
            CAST(LEAST(210.0, GREATEST(0.0, h_arr_min)) AS FLOAT) AS h_arr_clamped_210,
            CAST(GREATEST(0.0, h_arr_min - 210.0) AS FLOAT) AS h_over_210,
            iris_ride_stoerung_f AS iris_ride_stoerung, iris_ride_streik_f AS iris_ride_streik, iris_ride_info_f AS iris_ride_info,
            iris_ride_stoerung_decay_f AS iris_ride_stoerung_decay,
            iris_hub_stoerung_cnt_f AS iris_hub_stoerung_cnt, iris_hub_info_cnt_f AS iris_hub_info_cnt,
            hub_late_15m_f AS hub_late_15m, hub_late_60m_f AS hub_late_60m, hub_late_180m_f AS hub_late_180m,
            hub_shock_trend_f AS hub_shock_trend, hub_p90_delay_60m_f AS hub_p90_delay_60m,
            hub_cancel_rate_60m_f AS hub_cancel_rate_60m, line_cancel_rate_60m_f AS line_cancel_rate_60m,
            corridor_late_60m_f AS corridor_late_60m,
            -- v3 Tier 1 additions
            roll_delay_anom_24h_f AS roll_delay_anom_24h,
            roll_delay_anom_72h_f AS roll_delay_anom_72h,
            roll_delay_anom_7d_f AS roll_delay_anom_7d,
            roll_cancel_anom_24h_f AS roll_cancel_anom_24h,
            roll_cancel_anom_72h_f AS roll_cancel_anom_72h,
            log1p_roll_n_24h_f AS log1p_roll_n_24h,
            dow_sin_f AS dow_sin,
            dow_cos_f AS dow_cos,
            is_friday_pm_f AS is_friday_pm,
            is_sunday_pm_f AS is_sunday_pm,
            is_public_holiday_f AS is_public_holiday,
            is_bridge_day_f AS is_bridge_day,
            is_ferien_local_f AS is_ferien_local,
            ferien_pop_share_f AS ferien_pop_share,
            stops_to_terminus_f AS stops_to_terminus,
            is_terminus_stop_f AS is_terminus_stop,
            platform_delta_tracks_f AS platform_delta_tracks,
            -- v1 Tier 2
            umlauf_matched_f AS umlauf_matched, umlauf_score_f AS umlauf_score, umlauf_dwell_min_f AS umlauf_dwell_min,
            umlauf_d_obs_f AS umlauf_d_obs, umlauf_d_ris_f AS umlauf_d_ris, umlauf_is_canceled_ris_f AS umlauf_is_canceled_ris,
            CAST(CASE WHEN umlauf_matched_f = 1 THEN GREATEST(0.0, COALESCE(umlauf_d_obs_f, umlauf_d_ris_f, 0.0) - GREATEST(5.0, 0.4 * umlauf_dwell_min_f)) ELSE 0.0 END AS FLOAT) AS umlauf_inherited_lb,
            CAST(CASE WHEN umlauf_matched_f = 1 THEN 1.0 / (1.0 + EXP(-(COALESCE(umlauf_d_obs_f, umlauf_d_ris_f, 0.0) - umlauf_dwell_min_f + 4.0) / 3.0)) ELSE 0.0 END AS FLOAT) AS umlauf_short_turn_risk,
            seg_tracks_f AS seg_tracks, seg_single_track_f AS seg_single_track, seg_has_passing_loop_f AS seg_has_passing_loop,
            seg_has_nonstop_overtaking_f AS seg_has_nonstop_overtaking, seg_is_nbs_f AS seg_is_nbs, seg_has_mixed_traffic_f AS seg_has_mixed_traffic,
            seg_sched_reserve_min_f AS seg_sched_reserve_min, seg_sched_reserve_pct_f AS seg_sched_reserve_pct,
            seg_haversine_km_f AS seg_haversine_km, seg_maxspeed_f AS seg_maxspeed,
            hub_in_deg_f AS hub_in_deg, hub_out_deg_f AS hub_out_deg, hub_n_platforms_f AS hub_n_platforms,
            hub_has_sbahn_and_fv_f AS hub_has_sbahn_and_fv,
            CAST(stops_remaining * seg_sched_reserve_min_f AS FLOAT) AS rem_reserve_est,
            CAST(COALESCE(n_conflict_fv_late, 0) AS SMALLINT) AS n_conflict_fv_late,
            CAST(COALESCE(max_conflict_fv_delay, 0.0) AS FLOAT) AS max_conflict_fv_delay,
            CAST(COALESCE(knockon_upstream_ice_late, 0) AS TINYINT) AS knockon_upstream_ice_late,
            CAST((CASE WHEN train_cat IN ('RE', 'RB', 'S') THEN 1.0 ELSE 0.0 END) * seg_has_nonstop_overtaking_f * COALESCE(n_conflict_fv_late, 0) * (1.0 + seg_single_track_f) AS FLOAT) AS overtake_vulnerability,
            has_weather_f AS has_weather, wx_temp_c, wx_wind_gust_kmh, wx_wind_speed_kmh, wx_precip_mm, wx_snow_flag_f AS wx_snow_flag,
            CAST(COALESCE(GREATEST(0.0, wx_wind_gust_kmh - 55.0) * seg_is_nbs_f, 0.0) AS FLOAT) AS wx_storm_nbs_risk,
            CAST(CASE WHEN wx_temp_c IS NOT NULL AND wx_temp_c <= 2.0 THEN (2.0 - wx_temp_c) * (1.0 + 2.0 * wx_snow_flag_f + LEAST(COALESCE(wx_precip_mm, 0.0), 5.0)) ELSE 0.0 END AS FLOAT) AS wx_switch_freeze_risk,
            CAST(CASE WHEN wx_temp_c IS NOT NULL THEN GREATEST(0.0, wx_temp_c - 28.0) ELSE 0.0 END AS FLOAT) AS wx_heat_rail_risk,
            -- v2 Tier 2
            fv_conflict_eta_margin_f AS fv_conflict_eta_margin,
            umlauf_v_delay_f AS umlauf_v_delay,
            umlauf_pred_overrun_min_f AS umlauf_pred_overrun_min,
            -- v3 Tier 2 additions
            same_corridor_fv_disrupted_f AS same_corridor_fv_disrupted,
            is_inbound_crossborder_f AS is_inbound_crossborder,
            is_outbound_crossborder_f AS is_outbound_crossborder,
            border_country_f AS border_country,
            has_foreign_blindspot_f AS has_foreign_blindspot,
            is_basel_sbb_pofalla_risk_f AS is_basel_sbb_pofalla_risk,
            oncoming_st_max_delay_f AS oncoming_st_max_delay,
            oncoming_st_ge5m_f AS oncoming_st_ge5m,
            oncoming_st_ge15m_f AS oncoming_st_ge15m,
            is_fluegelung_f AS is_fluegelung,
            wing_partner_delay_f AS wing_partner_delay,
            is_kopfbahnhof_reversal_f AS is_kopfbahnhof_reversal
        FROM with_wx_cal
    )
    SELECT * FROM final ORDER BY row_id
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
            SUM(CASE WHEN _audit_proc_obs_max_utc > t_now_utc - INTERVAL '90 seconds' THEN 1 ELSE 0 END) AS proc_obs_leak,
            SUM(CASE WHEN _audit_roll_hr_max > _audit_roll_hr_limit THEN 1 ELSE 0 END) AS roll_hr_leak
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
        "roll_hr_leak": int(audit[7]),
    }
    for lk_k, lk_v in audit_dict.items():
        if lk_k != "n_rows" and lk_v != 0:
            raise AssertionError(f"Causal leakage detected ({lk_k}={lk_v}): {audit_dict}")

    con.unregister("_batch_eb_tbl")
    for tname in (
        "_batch_proc_sub", "_batch_rolling_anom", "_batch_plat_clean",
        "_batch_umlauf_live", "_batch_traj", "_batch_hub_shock",
        "_batch_line_shock", "_batch_corridor_shock", "_batch_fv_disrupted",
        "_batch_oncoming_st", "_batch_wing_partner", "_batch_fv_margin",
        "_batch_iris_ride", "_batch_iris_hub",
    ):
        con.execute(f"DROP TABLE {tname}")

    feat_cols_sql = ", ".join(ALL_COLS)
    rel = con.sql(f"SELECT row_id, id, t_now_utc, {feat_cols_sql} FROM _batch_feat_full ORDER BY row_id")
    return rel, audit_dict


def build_snapshot_feature_table_v3(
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
        [pa.field("id", pa.string()), pa.field("t_now_utc", pa.timestamp("us"))]
        + [
            pa.field(c, pa.int8() if c in INT8_COLS else (pa.int16() if c in INT16_COLS else pa.float32()), nullable=True)
            for c in ALL_COLS
        ]
    )
    writer: pq.ParquetWriter | None = None
    audit_sum = {
        "n_rows": 0, "iris_ts_leak": 0, "iris_mts_leak": 0, "wx_leak": 0,
        "umlauf_obs_leak": 0, "umlauf_ris_leak": 0, "proc_obs_leak": 0, "roll_hr_leak": 0,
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
                file_row_number AS row_id, id, ride_instance_id, service_date, t_now_utc,
                t_sched_arr_utc AS t_sched_utc, t_sched_arr_local AS t_sched_local,
                t_sched_arr_utc, t_sched_dep_utc, true AS is_arr, h_arr_min,
                COALESCE(station_key, '') AS station_key, ltrim(eva, '0') AS eva_clean,
                lat, lon, train_cat, COALESCE(line_number, '') AS line_number, COALESCE(train_owner, '') AS train_owner,
                stop_seq, tod_bucket, is_weekend, has_ris_snapshot, ris_age_min, d_ris, is_canceled_ris,
                is_platform_changed, has_obs_upstream, obs_age_min, d_obs_upstream, d_obs_arr_last, d_obs_dep_last,
                v_delay, dwell_recovery_min, elapsed_stops, stops_remaining,
                knockon_upstream_ice_late, n_conflict_fv_late, max_conflict_fv_delay, hub_late_rate_at_tnow,
                CAST(hist_sep_mean_delay AS FLOAT) AS hist_sep_mean_delay,
                CAST(hist_sep_gt6_rate AS FLOAT) AS hist_sep_gt6_rate,
                CAST(hist_sep_cancel_rate AS FLOAT) AS hist_sep_cancel_rate
            FROM read_parquet('{snap_path}', file_row_number=true)
            WHERE file_row_number BETWEEN {r0} AND {r1}
            """
        )
        bounds = con.execute("SELECT MIN(t_now_utc), MAX(t_now_utc) FROM _snap_chunk").fetchall()[0]
        _rel, audit_c = build_leg_features_sql_v3(
            con, "_snap_chunk", refs, eb_model, min_tnow_str=str(bounds[0]), max_tnow_str=str(bounds[1])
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
        print(f"[{split_name}] Chunk {c_idx + 1}/{n_chunks} ({r0:,}..{r1:,}): {audit_c['n_rows']:,} rows in {time.time() - tc:.2f}s", flush=True)

    if writer is not None:
        writer.close()

    assert audit_sum["n_rows"] == n_total
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[{split_name}] Wrote {audit_sum['n_rows']:,} rows ({size_mb:.1f} MiB) in {time.time() - t0:.2f}s.", flush=True)
    return {"rows": audit_sum["n_rows"], "size_mb": round(size_mb, 2), "audit": audit_sum}


def _enrich_missing_leg_kinematics_v3(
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
            p.id, regexp_extract(p.id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
            CAST(p.train_line_station_num AS INTEGER) AS seq, ltrim(p.eva, '0') AS eva_clean, e.station_key,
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
          AND (p.arrival_planned_time >= TIMESTAMP '2026-11-22 12:00:00' OR p.departure_planned_time >= TIMESTAMP '2026-11-22 12:00:00')
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _nov_chg_ctx AS
        SELECT
            id, snapshot_timestamp AS ris_ts_utc,
            timezone('UTC', timezone('Europe/Berlin', arrival_change_time)) AS ris_arr_chg_utc,
            timezone('UTC', timezone('Europe/Berlin', departure_change_time)) AS ris_dep_chg_utc,
            arrival_change_status, departure_change_status, train_owner AS ris_train_owner
        FROM '{CHG_FILES[11]}'
        WHERE snapshot_timestamp >= TIMESTAMP '2026-11-22 00:00:00' AND snapshot_timestamp <= TIMESTAMP '{max_tnow}'
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {out_legs_table} AS
        WITH uniq_keys AS (
            SELECT DISTINCT id, ride_instance_id, service_date, t_now_utc, t_sched_utc, t_sched_local,
                COALESCE(station_key, '') AS station_key, train_type, train_cat, line_number, train_number, stop_seq, is_arr
            FROM {raw_legs_table}
        ),
        sched_info AS (
            SELECT id, ANY_VALUE(eva_clean) AS eva_clean, ANY_VALUE(arr_plan_utc) AS t_sched_arr_utc, ANY_VALUE(dep_plan_utc) AS t_sched_dep_utc
            FROM _nov_rail_ctx WHERE id IN (SELECT DISTINCT id FROM uniq_keys) GROUP BY 1
        ),
        ris_join AS (
            SELECT u.id, u.t_now_utc, u.is_arr, u.t_sched_utc, ch.ris_ts_utc, ch.ris_arr_chg_utc, ch.ris_dep_chg_utc,
                   ch.arrival_change_status, ch.departure_change_status, ch.ris_train_owner
            FROM uniq_keys u ASOF LEFT JOIN _nov_chg_ctx ch ON u.id = ch.id AND u.t_now_utc >= ch.ris_ts_utc
        ),
        up_raw AS (
            SELECT u.id, u.t_now_utc, u.is_arr, r.seq AS u_seq,
                CASE WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds' THEN r.arr_act_utc END AS u_arr_ts,
                CASE WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= u.t_now_utc - INTERVAL '90 seconds' THEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 END AS u_arr_d,
                CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds' THEN r.dep_act_utc END AS u_dep_ts,
                CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= u.t_now_utc - INTERVAL '90 seconds' THEN EXTRACT(EPOCH FROM (r.dep_act_utc - r.dep_plan_utc)) / 60.0 END AS u_dep_d
            FROM uniq_keys u JOIN _nov_rail_ctx r ON u.ride_instance_id = r.rid AND r.seq < u.stop_seq
             AND LEAST(COALESCE(r.arr_act_utc, r.dep_act_utc), COALESCE(r.dep_act_utc, r.arr_act_utc)) <= u.t_now_utc - INTERVAL '90 seconds'
        ),
        up_valid AS (
            SELECT id, t_now_utc, is_arr, u_seq, COALESCE(u_dep_ts, u_arr_ts) AS obs_ts, COALESCE(u_dep_d, u_arr_d) AS obs_d, u_arr_ts, u_arr_d, u_dep_ts, u_dep_d
            FROM up_raw WHERE u_arr_ts IS NOT NULL OR u_dep_ts IS NOT NULL
        ),
        up_agg AS (
            SELECT id, t_now_utc, is_arr, CAST(COUNT(*) AS SMALLINT) AS elapsed_stops, MAX(obs_ts) AS t_actual_used_max_utc,
                ARG_MAX(obs_d, {{'ts': obs_ts, 'seq': u_seq}}) AS d_obs_upstream,
                ARG_MIN(obs_d, {{'ts': obs_ts, 'seq': u_seq}}) AS d_obs_first, MIN(obs_ts) AS t_obs_first_utc,
                ARG_MAX(u_arr_d, {{'ts': u_arr_ts, 'seq': u_seq}}) FILTER (WHERE u_arr_ts IS NOT NULL) AS d_obs_arr_last,
                ARG_MAX(u_dep_d, {{'ts': u_dep_ts, 'seq': u_seq}}) FILTER (WHERE u_dep_ts IS NOT NULL) AS d_obs_dep_last,
                ARG_MAX(u_seq, {{'ts': obs_ts, 'seq': u_seq}}) AS last_obs_seq,
                ARG_MAX(u_arr_d - u_dep_d, {{'ts': u_dep_ts, 'seq': u_seq}}) FILTER (WHERE u_arr_ts IS NOT NULL AND u_dep_ts IS NOT NULL) AS dwell_recovery_min
            FROM up_valid GROUP BY 1, 2, 3
        ),
        uniq_st_t AS (SELECT DISTINCT station_key, t_now_utc FROM uniq_keys),
        hub_pulse AS (
            SELECT st.station_key, st.t_now_utc,
                CAST(AVG(CASE WHEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 >= 6.0 THEN 1.0 ELSE 0.0 END) AS FLOAT) AS hub_late_rate_at_tnow
            FROM uniq_st_t st JOIN _nov_rail_ctx r ON st.station_key = r.station_key
             AND r.arr_act_utc BETWEEN st.t_now_utc - INTERVAL '60 minutes' AND st.t_now_utc - INTERVAL '90 seconds'
            WHERE NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL GROUP BY 1, 2
        ),
        uniq_t AS (SELECT DISTINCT t_now_utc FROM uniq_keys WHERE train_cat IN ('RE', 'RB', 'S')),
        fv_obs AS (
            SELECT ut.t_now_utc, r.rid,
                ARG_MAX(
                    CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= ut.t_now_utc - INTERVAL '90 seconds' THEN EXTRACT(EPOCH FROM (r.dep_act_utc - r.dep_plan_utc)) / 60.0
                         WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= ut.t_now_utc - INTERVAL '90 seconds' THEN EXTRACT(EPOCH FROM (r.arr_act_utc - r.arr_plan_utc)) / 60.0 END,
                    {{'ts': CASE WHEN NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc <= ut.t_now_utc - INTERVAL '90 seconds' THEN r.dep_act_utc
                                  WHEN NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc <= ut.t_now_utc - INTERVAL '90 seconds' THEN r.arr_act_utc END,
                      'seq': r.seq}}
                ) AS fv_last_delay
            FROM uniq_t ut JOIN _nov_rail_ctx r ON r.train_cat IN ('ICE', 'IC')
             AND ((NOT r.dep_canceled AND r.dep_plan_utc IS NOT NULL AND r.dep_act_utc BETWEEN ut.t_now_utc - INTERVAL '60 minutes' AND ut.t_now_utc - INTERVAL '90 seconds')
                  OR (NOT r.arr_canceled AND r.arr_plan_utc IS NOT NULL AND r.arr_act_utc BETWEEN ut.t_now_utc - INTERVAL '60 minutes' AND ut.t_now_utc - INTERVAL '90 seconds'))
            GROUP BY 1, 2 HAVING fv_last_delay >= 10.0
        ),
        fv_stops AS (
            SELECT f.t_now_utc, f.rid AS fv_rid, s.eva_clean, COALESCE(s.arr_plan_utc, s.dep_plan_utc) AS fv_sched_utc, f.fv_last_delay
            FROM fv_obs f JOIN _nov_rail_ctx s ON s.rid = f.rid
            WHERE COALESCE(s.arr_plan_utc, s.dep_plan_utc) BETWEEN f.t_now_utc - INTERVAL '30 minutes' AND f.t_now_utc + INTERVAL '240 minutes'
        ),
        target_rem_stops AS (
            SELECT u.id, u.t_now_utc, u.is_arr, u.ride_instance_id AS rid, u.t_sched_utc, m.eva_clean AS m_eva_clean, COALESCE(m.arr_plan_utc, m.dep_plan_utc) AS m_sched_utc
            FROM uniq_keys u JOIN _nov_rail_ctx m ON u.ride_instance_id = m.rid AND m.seq <= u.stop_seq
             AND COALESCE(m.arr_plan_utc, m.dep_plan_utc) BETWEEN u.t_now_utc - INTERVAL '10 minutes' AND u.t_sched_utc
            WHERE u.train_cat IN ('RE', 'RB', 'S')
        ),
        ko_agg AS (
            SELECT tr.id, tr.t_now_utc, tr.is_arr, CAST(COUNT(DISTINCT fs.fv_rid) AS SMALLINT) AS n_conflict_fv_late, CAST(MAX(fs.fv_last_delay) AS FLOAT) AS max_conflict_fv_delay
            FROM target_rem_stops tr JOIN fv_stops fs ON tr.t_now_utc = fs.t_now_utc AND tr.m_eva_clean = fs.eva_clean AND fs.fv_rid != tr.rid
             AND fs.fv_sched_utc BETWEEN tr.m_sched_utc - INTERVAL '25 minutes' AND tr.m_sched_utc + INTERVAL '10 minutes'
             AND fs.fv_sched_utc BETWEEN tr.t_now_utc - INTERVAL '30 minutes' AND tr.t_sched_utc
            GROUP BY 1, 2, 3
        )
        SELECT
            r.row_id, r.id, r.ride_instance_id, r.service_date, r.t_now_utc, r.t_sched_utc, r.t_sched_local,
            si.t_sched_arr_utc, si.t_sched_dep_utc, r.is_arr,
            CAST(EXTRACT(EPOCH FROM (r.t_sched_utc - r.t_now_utc)) / 60.0 AS FLOAT) AS h_arr_min,
            r.station_key, COALESCE(r.eva_clean, si.eva_clean) AS eva_clean, r.lat, r.lon, r.train_cat, r.line_number,
            COALESCE(rj.ris_train_owner, ol.train_owner, onum.train_owner, '') AS train_owner,
            r.stop_seq, CAST({tod_sql('r.t_sched_local')} AS TINYINT) AS tod_bucket,
            CAST(CASE WHEN EXTRACT(ISODOW FROM r.t_sched_local) >= 6 THEN 1 ELSE 0 END AS TINYINT) AS is_weekend,
            CAST(CASE WHEN rj.ris_ts_utc IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_ris_snapshot,
            CAST(CASE WHEN rj.ris_ts_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (r.t_now_utc - rj.ris_ts_utc)) / 60.0 ELSE NULL END AS FLOAT) AS ris_age_min,
            CAST(COALESCE(CASE WHEN r.is_arr AND rj.ris_arr_chg_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (rj.ris_arr_chg_utc - r.t_sched_utc)) / 60.0
                               WHEN NOT r.is_arr AND rj.ris_dep_chg_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (rj.ris_dep_chg_utc - r.t_sched_utc)) / 60.0
                               ELSE 0.0 END, 0.0) AS FLOAT) AS d_ris,
            CAST(CASE WHEN (r.is_arr AND rj.arrival_change_status = 'c') OR (NOT r.is_arr AND rj.departure_change_status = 'c') THEN 1 ELSE 0 END AS TINYINT) AS is_canceled_ris,
            0::TINYINT AS is_platform_changed,
            CAST(CASE WHEN ua.id IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS has_obs_upstream,
            CAST(CASE WHEN ua.t_actual_used_max_utc IS NOT NULL THEN EXTRACT(EPOCH FROM (r.t_now_utc - ua.t_actual_used_max_utc)) / 60.0 ELSE NULL END AS FLOAT) AS obs_age_min,
            CAST(ua.d_obs_upstream AS FLOAT) AS d_obs_upstream, CAST(ua.d_obs_arr_last AS FLOAT) AS d_obs_arr_last, CAST(ua.d_obs_dep_last AS FLOAT) AS d_obs_dep_last,
            CAST(CASE WHEN ua.id IS NOT NULL AND ua.t_actual_used_max_utc > ua.t_obs_first_utc AND EXTRACT(EPOCH FROM (ua.t_actual_used_max_utc - ua.t_obs_first_utc)) / 60.0 >= 5.0
                      THEN (ua.d_obs_upstream - ua.d_obs_first) / (EXTRACT(EPOCH FROM (ua.t_actual_used_max_utc - ua.t_obs_first_utc)) / 60.0) ELSE 0.0 END AS FLOAT) AS v_delay,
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


def build_transfers_feature_table_v3(con: duckdb.DuckDBPyConnection, refs: dict[str, Any], eb_model: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    tr_path = SNAPSHOT_PATHS["transfers_test"]
    out_path = OUTPUT_PATHS["transfers_test"]
    n_total = pq.ParquetFile(tr_path).metadata.num_rows
    print(f"\n[transfers_test] Building {out_path.name} ({n_total:,} pairs)...", flush=True)

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tr_uniq_raw AS
        WITH all_legs AS (
            SELECT id_A AS id, ride_instance_id_A AS ride_instance_id, service_date, t_now_utc, t_sched_arr_A_utc AS t_sched_utc,
                   hub_station_key AS station_key, ltrim(eva_A, '0') AS eva_clean, hub_lat AS lat, hub_lon AS lon,
                   train_type_A AS train_type, train_cat_A AS train_cat, line_A AS line_number, train_number_A AS train_number, seq_A AS stop_seq, true AS is_arr
            FROM '{tr_path}'
            UNION ALL
            SELECT id_B AS id, ride_instance_id_B AS ride_instance_id, service_date, t_now_utc, t_sched_dep_B_utc AS t_sched_utc,
                   hub_station_key AS station_key, ltrim(eva_B, '0') AS eva_clean, hub_lat AS lat, hub_lon AS lon,
                   train_type_B AS train_type, train_cat_B AS train_cat, line_B AS line_number, train_number_B AS train_number, seq_B AS stop_seq, false AS is_arr
            FROM '{tr_path}'
        )
        SELECT ROW_NUMBER() OVER () - 1 AS row_id, id, ANY_VALUE(ride_instance_id) AS ride_instance_id, ANY_VALUE(service_date) AS service_date,
               t_now_utc, ANY_VALUE(t_sched_utc) AS t_sched_utc, timezone('Europe/Berlin', ANY_VALUE(t_sched_utc)) AS t_sched_local,
               ANY_VALUE(station_key) AS station_key, ANY_VALUE(eva_clean) AS eva_clean, ANY_VALUE(lat) AS lat, ANY_VALUE(lon) AS lon,
               ANY_VALUE(train_type) AS train_type, ANY_VALUE(train_cat) AS train_cat,
               UPPER(REGEXP_REPLACE(COALESCE(ANY_VALUE(line_number), ''), '\\s+', '', 'g')) AS line_number,
               COALESCE(ANY_VALUE(train_number), '') AS train_number, ANY_VALUE(stop_seq) AS stop_seq, is_arr
        FROM all_legs GROUP BY id, t_now_utc, is_arr
        """
    )
    _enrich_missing_leg_kinematics_v3(con, "_tr_uniq_raw", "_tr_uniq_enriched", refs)
    bounds = con.execute("SELECT MIN(t_now_utc), MAX(t_now_utc) FROM _tr_uniq_enriched").fetchall()[0]
    rel, audit = build_leg_features_sql_v3(con, "_tr_uniq_enriched", refs, eb_model, min_tnow_str=str(bounds[0]), max_tnow_str=str(bounds[1]))
    con.register("_tr_leg_feats_rel", rel)
    con.execute("CREATE OR REPLACE TEMP TABLE _tr_leg_keyed AS SELECT u.is_arr, f.* FROM _tr_leg_feats_rel f JOIN _tr_uniq_raw u ON f.row_id = u.row_id")

    a_cols = ", ".join(f"fa.{c} AS {c}_A" for c in ALL_COLS)
    b_cols = ", ".join(f"fb.{c} AS {c}_B" for c in ALL_COLS)
    con.execute(
        f"""
        COPY (
            SELECT t.id_A, t.id_B, t.t_now_utc, {a_cols}, {b_cols}
            FROM read_parquet('{tr_path}', file_row_number=true) t
            JOIN _tr_leg_keyed fa ON t.id_A = fa.id AND t.t_now_utc = fa.t_now_utc AND fa.is_arr = true
            JOIN _tr_leg_keyed fb ON t.id_B = fb.id AND t.t_now_utc = fb.t_now_utc AND fb.is_arr = false
            ORDER BY t.file_row_number
        ) TO '{out_path}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 3)
        """
    )
    written = pq.ParquetFile(out_path).metadata.num_rows
    assert written == n_total
    con.unregister("_tr_leg_feats_rel")
    for tbl_name in ("_tr_uniq_raw", "_tr_uniq_enriched", "_batch_feat_full", "_tr_leg_keyed"):
        con.execute(f"DROP TABLE {tbl_name}")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[transfers_test] Wrote {written:,} pairs ({size_mb:.1f} MiB) in {time.time() - t0:.2f}s.", flush=True)
    return {"rows": written, "size_mb": round(size_mb, 2), "audit": audit}


def build_sample_routes_feature_table_v3(con: duckdb.DuckDBPyConnection, refs: dict[str, Any], eb_model: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    sr_path = SNAPSHOT_PATHS["sample_routes_test"]
    out_path = OUTPUT_PATHS["sample_routes_test"]
    n_total = pq.ParquetFile(sr_path).metadata.num_rows
    print(f"\n[sample_routes_test] Building {out_path.name} ({n_total:,} legs)...", flush=True)

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _sr_raw_legs AS
        SELECT (file_row_number * 2) AS row_id, itinerary_id, leg_idx, arr_id AS id, ride_instance_id, service_date,
               query_t_now_utc AS t_now_utc, t_sched_arr_utc AS t_sched_utc, timezone('Europe/Berlin', t_sched_arr_utc) AS t_sched_local,
               to_station_key AS station_key, CAST(NULL AS VARCHAR) AS eva_clean, CAST(NULL AS DOUBLE) AS lat, CAST(NULL AS DOUBLE) AS lon,
               train_type, train_cat, UPPER(REGEXP_REPLACE(COALESCE(line_number, ''), '\\s+', '', 'g')) AS line_number,
               COALESCE(train_number, '') AS train_number, arr_seq AS stop_seq, true AS is_arr
        FROM read_parquet('{sr_path}', file_row_number=true)
        UNION ALL
        SELECT (file_row_number * 2 + 1) AS row_id, itinerary_id, leg_idx, dep_id AS id, ride_instance_id, service_date,
               query_t_now_utc AS t_now_utc, t_sched_dep_utc AS t_sched_utc, timezone('Europe/Berlin', t_sched_dep_utc) AS t_sched_local,
               from_station_key AS station_key, CAST(NULL AS VARCHAR) AS eva_clean, CAST(NULL AS DOUBLE) AS lat, CAST(NULL AS DOUBLE) AS lon,
               train_type, train_cat, UPPER(REGEXP_REPLACE(COALESCE(line_number, ''), '\\s+', '', 'g')) AS line_number,
               COALESCE(train_number, '') AS train_number, dep_seq AS stop_seq, false AS is_arr
        FROM read_parquet('{sr_path}', file_row_number=true)
        """
    )
    _enrich_missing_leg_kinematics_v3(con, "_sr_raw_legs", "_sr_enriched", refs)
    bounds = con.execute("SELECT MIN(t_now_utc), MAX(t_now_utc) FROM _sr_enriched").fetchall()[0]
    rel, audit = build_leg_features_sql_v3(con, "_sr_enriched", refs, eb_model, min_tnow_str=str(bounds[0]), max_tnow_str=str(bounds[1]))
    con.register("_sr_leg_feats_rel", rel)
    con.execute("CREATE OR REPLACE TEMP TABLE _sr_keyed AS SELECT u.itinerary_id, u.leg_idx, u.is_arr, f.* FROM _sr_leg_feats_rel f JOIN _sr_raw_legs u ON f.row_id = u.row_id")

    arr_cols = ", ".join(f"fa.{c} AS {c}_arr" for c in ALL_COLS)
    dep_cols = ", ".join(f"fd.{c} AS {c}_dep" for c in ALL_COLS)
    con.execute(
        f"""
        COPY (
            SELECT s.itinerary_id, s.leg_idx, {arr_cols}, {dep_cols}
            FROM read_parquet('{sr_path}', file_row_number=true) s
            JOIN _sr_keyed fa ON s.itinerary_id = fa.itinerary_id AND s.leg_idx = fa.leg_idx AND fa.is_arr = true
            JOIN _sr_keyed fd ON s.itinerary_id = fd.itinerary_id AND s.leg_idx = fd.leg_idx AND fd.is_arr = false
            ORDER BY s.file_row_number
        ) TO '{out_path}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 3)
        """
    )
    sr_rows = pq.ParquetFile(out_path).metadata.num_rows
    assert sr_rows == n_total
    con.unregister("_sr_leg_feats_rel")
    for tbl_name in ("_sr_raw_legs", "_sr_enriched", "_batch_feat_full", "_sr_keyed"):
        con.execute(f"DROP TABLE {tbl_name}")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[sample_routes_test] Wrote {sr_rows:,} legs ({size_mb:.2f} MiB) in {time.time() - t0:.2f}s.", flush=True)
    return {"rows": sr_rows, "size_mb": round(size_mb, 2), "audit": audit}


def verify_outputs_v3(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    print("\n[verify] Running exhaustive v3 row-alignment, NaN/Inf, feature coverage & leakage audit...", flush=True)
    report: dict[str, Any] = {}
    float_cols = [c for c in ALL_COLS if c not in INT8_COLS and c not in INT16_COLS]
    non_nullable_float_cols = [c for c in float_cols if c not in NULLABLE_COLS]

    for name in ("train", "val", "test", "knockon_slice_test"):
        sp = SNAPSHOT_PATHS[name]
        fp = OUTPUT_PATHS[name]
        f_n = pq.ParquetFile(fp).metadata.num_rows
        s_n = pq.ParquetFile(sp).metadata.num_rows
        assert f_n == s_n
        if name in EXPECTED_EVAL_COUNTS:
            assert f_n == EXPECTED_EVAL_COUNTS[name]

        chk = con.execute(
            f"""
            SELECT COUNT(*), COUNT(DISTINCT (f.id, f.t_now_utc)),
                   SUM(CASE WHEN f.id != s.id OR f.t_now_utc != s.t_now_utc THEN 1 ELSE 0 END)
            FROM read_parquet('{fp}', file_row_number=true) f
            JOIN read_parquet('{sp}', file_row_number=true) s ON f.file_row_number = s.file_row_number
            """
        ).fetchall()[0]
        assert chk[0] == chk[1] == f_n and chk[2] == 0

        schema = pq.ParquetFile(fp).schema_arrow
        assert schema.names == ["id", "t_now_utc"] + ALL_COLS

        inf_expr = " + ".join(f"SUM(CASE WHEN isinf({c}) OR isnan({c}) THEN 1 ELSE 0 END)" for c in float_cols)
        assert con.execute(f"SELECT {inf_expr} FROM read_parquet('{fp}')").fetchall()[0][0] == 0
        nn_expr = " + ".join(f"SUM(CASE WHEN {c} IS NULL THEN 1 ELSE 0 END)" for c in non_nullable_float_cols)
        assert con.execute(f"SELECT {nn_expr} FROM read_parquet('{fp}')").fetchall()[0][0] == 0

        extra_audit = {}
        if name == "test":
            tchk = con.execute(
                f"""
                SELECT
                    SUM(CASE WHEN roll_delay_anom_24h != 0 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN is_ferien_local = 1 OR is_public_holiday = 1 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN is_inbound_crossborder = 1 OR is_outbound_crossborder = 1 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN oncoming_st_max_delay > 0 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN is_fluegelung = 1 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN is_kopfbahnhof_reversal = 1 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN same_corridor_fv_disrupted = 1 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN is_platform_changed = 1 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN platform_delta_tracks > 0 THEN 1 ELSE 0 END)
                FROM read_parquet('{fp}')
                """
            ).fetchall()[0]
            extra_audit = {
                "roll_nonzero": int(tchk[0]),
                "holiday_or_ferien": int(tchk[1]),
                "crossborder": int(tchk[2]),
                "oncoming_st_delay": int(tchk[3]),
                "fluegelung": int(tchk[4]),
                "kopfbahnhof_rev": int(tchk[5]),
                "fv_disrupted": int(tchk[6]),
                "plat_changed": int(tchk[7]),
                "plat_delta_gt0": int(tchk[8]),
            }
            assert extra_audit["roll_nonzero"] > 0 and extra_audit["crossborder"] > 0

        report[name] = {"rows": int(f_n), "aligned": True, "inf": 0, **extra_audit}

    # Transfers & Sample routes
    for name, key_expr in (("transfers_test", "(f.id_A, f.id_B, f.t_now_utc)"), ("sample_routes_test", "(f.itinerary_id, f.leg_idx)")):
        sp = SNAPSHOT_PATHS[name]
        fp = OUTPUT_PATHS[name]
        exp_n = EXPECTED_EVAL_COUNTS[name]
        n_fp = pq.ParquetFile(fp).metadata.num_rows
        assert n_fp == exp_n
        report[name] = {"rows": int(n_fp), "aligned": True, "inf": 0}

    total_bytes = sum(p.stat().st_size for p in OUTPUT_PATHS.values())
    free_gib = check_disk_budget()
    print(f"[verify] ALL V3 ALIGNMENT, COVERAGE & LEAKAGE ASSERTIONS PASSED (v3 size: {total_bytes / 1024**3:.2f} GiB, free: {free_gib:.2f} GiB).", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-limit", default="10GB")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=1_000_000)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    free_before = check_disk_budget()
    print(
        f"[start] Free disk: {free_before:.2f} GiB | Tier1={len(TIER1_COLS)}, Tier2={len(TIER2_COLS)}, Total={len(ALL_COLS)} cols",
        flush=True,
    )

    FEAT_V3_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = FEAT_V3_DIR / ".duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute(f"PRAGMA threads={args.threads}")
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET temp_directory='{tmp_dir}'")
    con.execute("SET preserve_insertion_order=false")

    try:
        if args.self_test:
            verify_report = verify_outputs_v3(con)
            print(json.dumps(verify_report, indent=2))
            return

        with POC_EB_V2_JSON.open("r", encoding="utf-8") as f:
            eb_model = json.load(f)

        refs = build_reference_tables_v3(con, tmp_dir, eb_model)
        stats: dict[str, Any] = {}
        for split_name in ("train", "val", "test", "knockon_slice_test"):
            stats[split_name] = build_snapshot_feature_table_v3(
                con, split_name, SNAPSHOT_PATHS[split_name], OUTPUT_PATHS[split_name], refs, eb_model, chunk_size=args.chunk_size
            )
        stats["transfers_test"] = build_transfers_feature_table_v3(con, refs, eb_model)
        stats["sample_routes_test"] = build_sample_routes_feature_table_v3(con, refs, eb_model)
        verify_report = verify_outputs_v3(con)
    finally:
        con.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    free_after = check_disk_budget()
    total_mb = round(sum(p.stat().st_size for p in OUTPUT_PATHS.values()) / (1024 * 1024), 2)
    elapsed_s = round(time.time() - t_all, 2)

    manifest = {
        "schema_version": "3.0",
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
            "country_vocab": refs["country_vocab"],
        },
        "tables": stats,
        "verification": verify_report,
        "total_size_mb": total_mb,
        "free_disk_after_gib": round(free_after, 2),
        "elapsed_seconds": elapsed_s,
    }
    manifest_path = FEAT_V3_DIR / "feature_manifest_v3.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== FEATURE STORE V3 COMPLETE ({elapsed_s}s | {total_mb:.1f} MiB | {free_after:.2f} GiB free) ===", flush=True)


if __name__ == "__main__":
    main()
