"""Tests for bounded `_build_sample_routes_test_v5` station-name / EVA fallback."""

from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.build_snapshots_v5 import _build_sample_routes_test_v5

EXPECTED_COLS = [
    "itinerary_id",
    "corridor_name",
    "origin_station_key",
    "dest_station_key",
    "service_date",
    "query_t_now_utc",
    "query_t_now_local",
    "query_lead_min",
    "n_legs",
    "leg_idx",
    "dep_id",
    "arr_id",
    "ride_instance_id",
    "dep_seq",
    "arr_seq",
    "from_station_key",
    "to_station_key",
    "train_type",
    "train_cat",
    "line_number",
    "train_number",
    "t_sched_dep_utc",
    "t_sched_arr_utc",
    "t_actual_dep_utc",
    "t_actual_arr_utc",
    "y_dep_canceled",
    "y_arr_canceled",
    "transfer_sched_buf_min",
    "transfer_caught",
    "dep_ris_ts_utc",
    "arr_ris_ts_utc",
    "ris_snapshot_ts_utc",
    "d_ris_dep",
    "d_ris_arr",
    "is_dep_canceled_ris",
    "is_arr_canceled_ris",
    "t_actual_used_max_utc",
    "d_obs_upstream",
    "v_delay",
    "y_arr_delay_min",
    "itinerary_sched_dur_min",
    "itinerary_actual_dur_min",
    "itinerary_missed_connection",
    "itinerary_any_canceled",
]

STOPS_FIELDS = [
    ("id", pa.string()),
    ("rid", pa.string()),
    ("seq", pa.int32()),
    ("station_key", pa.string()),
    ("station_name", pa.string()),
    ("train_type", pa.string()),
    ("train_cat", pa.string()),
    ("line_clean", pa.string()),
    ("train_number", pa.string()),
    ("arr_plan_utc", pa.timestamp("us")),
    ("arr_plan_local", pa.timestamp("us")),
    ("arr_act_utc", pa.timestamp("us")),
    ("arr_canceled", pa.bool_()),
    ("arr_final_update_ts_utc", pa.timestamp("us")),
    ("dep_plan_utc", pa.timestamp("us")),
    ("dep_plan_local", pa.timestamp("us")),
    ("dep_act_utc", pa.timestamp("us")),
    ("dep_canceled", pa.bool_()),
    ("dep_final_update_ts_utc", pa.timestamp("us")),
]

UPD_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("is_arrival", pa.bool_()),
        ("update_timestamp_utc", pa.timestamp("us")),
        ("d_ris", pa.float64()),
        ("is_cancelled", pa.bool_()),
    ]
)


def _stop_row(
    stop_id: str,
    rid: str,
    seq: int,
    station_key: str,
    station_name: str,
    dep_local: dt.datetime | None,
    arr_local: dt.datetime | None,
    *,
    train_cat: str = "RE",
    delay_min: int = 0,
    canceled: bool = False,
) -> dict:
    # Winter CET offset is UTC+1 for 2025-12
    arr_utc = arr_local - dt.timedelta(hours=1) if arr_local is not None else None
    dep_utc = dep_local - dt.timedelta(hours=1) if dep_local is not None else None
    return {
        "id": stop_id,
        "rid": rid,
        "seq": seq,
        "station_key": station_key,
        "station_name": station_name,
        "train_type": train_cat,
        "train_cat": train_cat,
        "line_clean": "RE1",
        "train_number": "1001",
        "arr_plan_utc": arr_utc,
        "arr_plan_local": arr_local,
        "arr_act_utc": arr_utc + dt.timedelta(minutes=delay_min) if arr_utc is not None else None,
        "arr_canceled": canceled,
        "arr_final_update_ts_utc": arr_utc + dt.timedelta(minutes=delay_min + 1) if arr_utc is not None else None,
        "dep_plan_utc": dep_utc,
        "dep_plan_local": dep_local,
        "dep_act_utc": dep_utc + dt.timedelta(minutes=delay_min) if dep_utc is not None else None,
        "dep_canceled": canceled,
        "dep_final_update_ts_utc": dep_utc + dt.timedelta(minutes=delay_min + 1) if dep_utc is not None else None,
    }


def test_bounded_eva_fallback_fast_and_valid_schema(tmp_path: Path) -> None:
    """Synthetic eva_* keys over a 14-day window trigger bounded top-30, 1-day fallback."""
    rows: list[dict] = []
    base = dt.datetime(2025, 12, 17, 8, 0, 0)

    # 30 busy hubs (eva_8000000..eva_8000029) with dense transfers on day 0
    for h in range(30):
        eva = f"eva_{8000000 + h}"
        nxt = f"eva_{8000000 + ((h + 1) % 30)}"
        prev = f"eva_{8000000 + ((h - 1) % 30)}"
        for k in range(4):
            t0 = base + dt.timedelta(minutes=30 * k)
            # Inbound leg: prev -> eva
            r_in = f"in_{h}_{k}"
            rows.append(_stop_row(f"{r_in}_0", r_in, 0, prev, prev, t0, None, delay_min=2))
            rows.append(_stop_row(f"{r_in}_1", r_in, 1, eva, eva, t0 + dt.timedelta(minutes=22), t0 + dt.timedelta(minutes=20), delay_min=3))
            # Outbound leg: eva -> nxt departing 12 min after arrival (valid 2..45m transfer)
            r_out = f"out_{h}_{k}"
            rows.append(_stop_row(f"{r_out}_0", r_out, 0, eva, eva, t0 + dt.timedelta(minutes=32), t0 + dt.timedelta(minutes=30), delay_min=1))
            rows.append(_stop_row(f"{r_out}_1", r_out, 1, nxt, nxt, None, t0 + dt.timedelta(minutes=55), delay_min=1))

    # 15 minor stations only active later in the 14-day window (plus 1 early ride each on day 0)
    minor_keys = {f"eva_{9000000 + m}" for m in range(15)}
    for m in range(15):
        mk = f"eva_{9000000 + m}"
        mk2 = f"eva_{9000000 + ((m + 1) % 15)}"
        for d in range(1, 14):
            t_d = base + dt.timedelta(days=d)
            r1 = f"minor_{m}_{d}"
            rows.append(_stop_row(f"{r1}_0", r1, 0, mk, mk, t_d, None))
            rows.append(_stop_row(f"{r1}_1", r1, 1, mk2, mk2, None, t_d + dt.timedelta(minutes=20)))

    # Early minor-only transfer at 00:30 on day 0 (would win ORDER BY l1.du1 if top-30 wasn't enforced)
    t_early = dt.datetime(2025, 12, 17, 0, 30, 0)
    rows.append(_stop_row("me_in_0", "me_in", 0, "eva_9000000", "eva_9000000", t_early, None))
    rows.append(_stop_row("me_in_1", "me_in", 1, "eva_9000001", "eva_9000001", None, t_early + dt.timedelta(minutes=15)))
    rows.append(_stop_row("me_out_0", "me_out", 0, "eva_9000001", "eva_9000001", t_early + dt.timedelta(minutes=25), None))
    rows.append(_stop_row("me_out_1", "me_out", 1, "eva_9000002", "eva_9000002", None, t_early + dt.timedelta(minutes=45)))

    # Add a long multi-stop trip visiting many busy hubs to confirm no quadratic blow-up
    for j in range(20):
        t_j = base + dt.timedelta(minutes=5 * j)
        eva = f"eva_{8000000 + j}"
        rows.append(_stop_row(f"long_{j}", "long_trip", j, eva, eva, t_j + dt.timedelta(minutes=1), t_j))

    stops_p = tmp_path / "stops_final.parquet"
    upd_p = tmp_path / "updates.parquet"
    out_p = tmp_path / "sample_routes_test.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=pa.schema(STOPS_FIELDS)), stops_p)

    # Include one causal update and one future (post-dep) update to verify zero leakage
    upd_rows = [
        {
            "id": "in_0_0_0",
            "is_arrival": False,
            "update_timestamp_utc": dt.datetime(2025, 12, 17, 6, 0, 0),
            "d_ris": 1.5,
            "is_cancelled": False,
        },
        {
            "id": "in_0_0_0",
            "is_arrival": False,
            "update_timestamp_utc": dt.datetime(2025, 12, 17, 9, 0, 0),
            "d_ris": 99.0,
            "is_cancelled": True,
        },
    ]
    pq.write_table(pa.Table.from_pylist(upd_rows, schema=UPD_SCHEMA), upd_p)

    con = duckdb.connect()
    try:
        t0 = time.perf_counter()
        n_rows = _build_sample_routes_test_v5(
            con,
            stops_p,
            upd_p,
            out_p,
            test_start="2025-12-17",
            test_end="2025-12-31",
        )
        elapsed = time.perf_counter() - t0
    finally:
        con.close()

    assert elapsed < 5.0, f"Fallback took too long: {elapsed:.2f}s"
    assert n_rows > 0

    tbl = pq.read_table(out_p)
    assert tbl.column_names == EXPECTED_COLS
    df = tbl.to_pandas()
    assert (df["n_legs"] == 2).all()
    assert df["from_station_key"].str.startswith("eva_").all()
    assert df["to_station_key"].str.startswith("eva_").all()
    # Top-30 filter must exclude the minor stations active at 00:30
    assert not set(df["from_station_key"]).intersection(minor_keys)
    assert not set(df["to_station_key"]).intersection(minor_keys)
    # Bounded 1-day fallback window: service_date within [2025-12-17, 2025-12-18]
    s_dates = set(df["service_date"].astype(str))
    assert s_dates.issubset({"2025-12-17", "2025-12-18"})
    # Zero leakage assertions
    assert (df["query_t_now_utc"] < df["t_sched_dep_utc"]).all()
    ris_ts = df["ris_snapshot_ts_utc"].dropna()
    if len(ris_ts) > 0:
        assert (df.loc[ris_ts.index, "ris_snapshot_ts_utc"] <= df.loc[ris_ts.index, "query_t_now_utc"]).all()
    obs_ts = df["t_actual_used_max_utc"].dropna()
    if len(obs_ts) > 0:
        assert (
            df.loc[obs_ts.index, "t_actual_used_max_utc"]
            <= df.loc[obs_ts.index, "query_t_now_utc"] - dt.timedelta(seconds=90)
        ).all()
    assert (df["d_ris_dep"] < 50.0).all()


def test_station_name_matches_eva_spec_and_1leg_fallback_without_station_name(tmp_path: Path) -> None:
    """station_name resolves SAMPLE_ROUTE_SPECS for eva_* keys; absent station_name falls back cleanly."""
    dep_local = dt.datetime(2025, 12, 17, 10, 0, 0)
    arr_local = dt.datetime(2025, 12, 17, 11, 20, 0)
    spec_rows = [
        _stop_row("sp_0", "ice_1", 0, "eva_8000105", "Frankfurt (Main) Hbf", dep_local, None, train_cat="ICE", delay_min=2),
        _stop_row("sp_1", "ice_1", 1, "eva_8000096", "Stuttgart Hbf", None, arr_local, train_cat="ICE", delay_min=4),
    ]
    stops_p = tmp_path / "stops_spec.parquet"
    upd_p = tmp_path / "updates_empty.parquet"
    out_p = tmp_path / "sr_spec.parquet"
    pq.write_table(pa.Table.from_pylist(spec_rows, schema=pa.schema(STOPS_FIELDS)), stops_p)
    pq.write_table(pa.Table.from_pylist([], schema=UPD_SCHEMA), upd_p)

    con = duckdb.connect()
    try:
        n_spec = _build_sample_routes_test_v5(
            con, stops_p, upd_p, out_p, test_start="2025-12-17", test_end="2025-12-18"
        )
    finally:
        con.close()
    assert n_spec > 0
    df_spec = pq.read_table(out_p).to_pandas()
    assert df_spec.columns.tolist() == EXPECTED_COLS
    assert (df_spec["corridor_name"] == "Frankfurt (Main) Hbf -> Stuttgart Hbf").all()
    assert (df_spec["from_station_key"] == "eva_8000105").all()
    assert (df_spec["to_station_key"] == "eva_8000096").all()

    # Without station_name column and only 1 train -> bounded 1-leg fallback works cleanly
    no_name_schema = pa.schema([(n, t) for n, t in STOPS_FIELDS if n != "station_name"])
    no_name_rows = [{k: v for k, v in r.items() if k != "station_name"} for r in spec_rows]
    stops_nn = tmp_path / "stops_noname.parquet"
    out_nn = tmp_path / "sr_noname.parquet"
    pq.write_table(pa.Table.from_pylist(no_name_rows, schema=no_name_schema), stops_nn)

    con = duckdb.connect()
    try:
        n_nn = _build_sample_routes_test_v5(
            con, stops_nn, upd_p, out_nn, test_start="2025-12-17", test_end="2025-12-31"
        )
    finally:
        con.close()
    assert n_nn == 2  # h_q in (15, 45)
    df_nn = pq.read_table(out_nn).to_pandas()
    assert df_nn.columns.tolist() == EXPECTED_COLS
    assert (df_nn["n_legs"] == 1).all()
    assert df_nn["itinerary_id"].str.startswith("sr_1leg_").all()
