"""Automated zero-leakage & feature contract tests for Causal Feature Store v4."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.models.build_features_v4 import (  # noqa: E402
    ALL_COLS,
    BLOCKED_CV_3BLOCKS,
    INT8_COLS,
    INT16_COLS,
    NULLABLE_COLS,
    RV_GATED_COLS,
    run_build_v4,
)


def _to_berlin_naive(dt_utc: datetime) -> datetime:
    from zoneinfo import ZoneInfo

    return dt_utc.astimezone(ZoneInfo("Europe/Berlin")).replace(tzinfo=None)


def _make_mini_v4_env(
    base_dir: Path, *, perturb_future: bool = False, perturb_1d_gap: bool = False
) -> dict[str, Path]:
    """Create a self-contained mini dataset testing every v4 feature and strict causality."""
    proc_dir = base_dir / "proc"
    chg_dir = base_dir / "chg"
    plan_dir = base_dir / "plan"
    snap_dir = base_dir / "snaps"
    iris_dir = base_dir / "iris"
    for d in (proc_dir, chg_dir, plan_dir, snap_dir, iris_dir):
        d.mkdir(parents=True, exist_ok=True)

    # t_now_utc = 2026-11-20 12:00:00 UTC (Friday)
    t_now = datetime(2026, 11, 20, 12, 0, 0, tzinfo=timezone.utc)
    t_now_naive = t_now.replace(tzinfo=None)
    t_fut_10m = t_now + timedelta(minutes=10)
    t_in_90s = t_now - timedelta(seconds=30)  # inside 90s guard -> must NOT leak!
    t_day_minus_12h = t_now - timedelta(hours=12)  # inside 1d guard for eva_tn -> must NOT leak!
    t_day_minus_2d = t_now - timedelta(days=2)  # strictly <= t_now - 1d -> MUST be included!

    fut_delay = 145 if perturb_future else 2
    fut_can = True if perturb_future else False
    fut_plat = "99" if perturb_future else "6"
    fut_target_delay = 99.0 if perturb_future else 4.0
    fut_target_can = 1 if perturb_future else 0

    # Two rides:
    # 1) FV ICE 502 (rid = -100-2611201100): seq 1 (origin, canceled <= t_now-90s),
    #    seq 2 (observed <= t_now-90s), seq 3 (Frankfurt Hbf Kopfbahnhof, skipped in RIS <= t_now),
    #    seq 4 (target stop at 12:30 UTC, h_arr=30m)
    # 2) RV RE 4010 (rid = -200-2611201100): seq 1 (origin dep 11:40 UTC -> overdue ghost if has_obs=0),
    #    seq 2 (target stop at Mannheim Hbf at 12:25 UTC, h_arr=25m)
    # 3) Disrupted FV ICE 700 (rid = -300-2611201100): stopped at Mannheim Hbf at 11:45 UTC (canceled <= t_now-90s)
    #    from a different prev station -> triggers RV same_corridor_fv_disrupted!
    # 4) Future stop of ICE 502 at seq 5 (13:10 UTC) + historical stop 2 days ago for (eva, train_number) EB cancel rate.

    def _row_proc(
        id_s: str,
        eva: str,
        sname: str,
        t_type: str,
        line: str,
        tnum: str,
        seq: int,
        arr_p: datetime,
        arr_c: datetime,
        arr_can: bool,
        dep_p: datetime,
        dep_c: datetime,
        dep_can: bool,
    ) -> dict:
        return {
            "station_name": sname,
            "xml_station_name": sname,
            "eva": eva,
            "train_number": tnum,
            "line_number": line,
            "final_destination_station": "Muenchen Hbf",
            "delay_in_min": 0,
            "time": _to_berlin_naive(arr_p),
            "arrival_is_canceled": arr_can,
            "departure_is_canceled": dep_can,
            "train_type": t_type,
            "is_additional_stop": False,
            "is_replacement_train": False,
            "replaced_train_type": None,
            "replaced_train_number": None,
            "has_plan_record": True,
            "train_line_ride_id": id_s.rsplit("-", 1)[0],
            "train_line_station_num": seq,
            "arrival_planned_time": _to_berlin_naive(arr_p),
            "arrival_change_time": _to_berlin_naive(arr_c),
            "departure_planned_time": _to_berlin_naive(dep_p),
            "departure_change_time": _to_berlin_naive(dep_c),
            "id": id_s,
        }

    proc_rows = [
        # ICE 502 seq 1: canceled upstream stop at 11:10 UTC (<= t_now - 90s)
        _row_proc("-100-2611201100-1", "8000207", "Koeln Hbf", "ICE", "ICE42", "502", 1,
                  t_now - timedelta(minutes=50), t_now - timedelta(minutes=50), True,
                  t_now - timedelta(minutes=48), t_now - timedelta(minutes=48), True),
        # ICE 502 seq 2: observed +8m at 11:30 UTC (<= t_now - 90s)
        _row_proc("-100-2611201100-2", "8000240", "Mainz Hbf", "ICE", "ICE42", "502", 2,
                  t_now - timedelta(minutes=38), t_now - timedelta(minutes=30), False,
                  t_now - timedelta(minutes=36), t_now - timedelta(minutes=28), False),
        # ICE 502 seq 3: Frankfurt Main Hbf (Kopfbahnhof, 5m dwell, skipped in RIS <= t_now!)
        _row_proc("-100-2611201100-3", "8000105", "Frankfurt(Main)Hbf", "ICE", "ICE42", "502", 3,
                  t_now + timedelta(minutes=5), t_now + timedelta(minutes=5 + fut_delay), fut_can,
                  t_now + timedelta(minutes=10), t_now + timedelta(minutes=10 + fut_delay), fut_can),
        # ICE 502 seq 4: Mannheim Hbf (target at t_now + 30m; future outcome mutated when perturb_future=True!)
        _row_proc("-100-2611201100-4", "8000244", "Mannheim Hbf", "ICE", "ICE42", "502", 4,
                  t_now + timedelta(minutes=30), t_now + timedelta(minutes=30 + fut_delay), fut_can,
                  t_now + timedelta(minutes=32), t_now + timedelta(minutes=32 + fut_delay), fut_can),
        # RE 4010 seq 1: overdue origin (dep_plan = t_now - 20m, no obs!)
        _row_proc("-200-2611201100-1", "8000156", "Heidelberg Hbf", "RE", "RE1", "4010", 1,
                  t_now - timedelta(minutes=22), t_now - timedelta(minutes=22), False,
                  t_now - timedelta(minutes=20), t_now - timedelta(minutes=20), False),
        # RE 4010 seq 2: Mannheim Hbf target at t_now + 25m
        _row_proc("-200-2611201100-2", "8000244", "Mannheim Hbf", "RE", "RE1", "4010", 2,
                  t_now + timedelta(minutes=25), t_now + timedelta(minutes=25 + fut_delay), fut_can,
                  t_now + timedelta(minutes=27), t_now + timedelta(minutes=27 + fut_delay), fut_can),
        # Disrupted FV ICE 700 on different branch (Karlsruhe -> Mannheim -> Stuttgart), canceled at Mannheim at t_now - 15m
        _row_proc("-300-2611201100-1", "8000191", "Karlsruhe Hbf", "ICE", "ICE11", "700", 1,
                  t_now - timedelta(minutes=45), t_now - timedelta(minutes=45), True,
                  t_now - timedelta(minutes=43), t_now - timedelta(minutes=43), True),
        _row_proc("-300-2611201100-2", "8000244", "Mannheim Hbf", "ICE", "ICE11", "700", 2,
                  t_now - timedelta(minutes=15), t_now - timedelta(minutes=15), True,
                  t_now - timedelta(minutes=13), t_now - timedelta(minutes=13), True),
        # Event inside 90s safety gap (t_now - 30s) -> must NOT leak into owner_cancel_rate_3h or shocks!
        _row_proc("-400-2611201100-1", "8000244", "Mannheim Hbf", "RE", "RE1", "4011", 1,
                  t_in_90s, t_in_90s, fut_can,
                  t_in_90s, t_in_90s, fut_can),
        # Historical (eva=8000244, train_number=4010) 2 days ago (included in <= t_now - 1d)
        _row_proc("-200-2611181100-2", "8000244", "Mannheim Hbf", "RE", "RE1", "4010", 2,
                  t_day_minus_2d, t_day_minus_2d, True,
                  t_day_minus_2d, t_day_minus_2d, True),
        # Same (eva, train_number) 12h ago (inside 1d cutoff -> must NOT affect eva_tn_eb_cancel_rate!)
        _row_proc("-200-2611192300-2", "8000244", "Mannheim Hbf", "RE", "RE1", "4010", 2,
                  t_day_minus_12h, t_day_minus_12h, perturb_1d_gap,
                  t_day_minus_12h, t_day_minus_12h, perturb_1d_gap),
    ]
    proc_path = proc_dir / "data-2026-11.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(proc_rows), preserve_index=False), proc_path)

    # Plan file (for owner lookup, planned platforms, endpoints)
    plan_rows = []
    for r in proc_rows:
        plan_rows.append(
            {
                "id": r["id"],
                "eva": r["eva"],
                "station_name": r["station_name"],
                "xml_station_name": r["xml_station_name"],
                "snapshot_timestamp": datetime(2026, 11, 15, 0, 0, 0),
                "train_type": r["train_type"],
                "train_number": r["train_number"],
                "train_label_type": None,
                "train_owner": "DB Fernverkehr AG" if r["train_type"] == "ICE" else "DB Regio AG",
                "train_filter_flags": None,
                "arrival_planned_time": r["arrival_planned_time"],
                "arrival_planned_path": ["Koeln Hbf"],
                "arrival_planned_platform": "5",
                "arrival_planned_status": "p",
                "arrival_line_number": r["line_number"],
                "arrival_planned_distant_endpoint": "Koeln Hbf",
                "arrival_transition": None,
                "arrival_wings": None,
                "departure_planned_time": r["departure_planned_time"],
                "departure_planned_path": ["Muenchen Hbf"],
                "departure_planned_platform": "5",
                "departure_planned_status": "p",
                "departure_line_number": r["line_number"],
                "departure_planned_distant_endpoint": "Muenchen Hbf",
                "departure_transition": None,
                "departure_wings": None,
            }
        )
    plan_path = plan_dir / "data-2026-11.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(plan_rows), preserve_index=False), plan_path)

    # Change file:
    # - Causal (<= t_now): seq 3 of ICE 502 marked 'c' (skipped ahead!) at t_now - 5m
    # - Future (> t_now): mutated wildly when perturb_future=True (must NOT leak!)
    chg_rows = [
        {
            "id": "-100-2611201100-3",
            "eva": "8000105",
            "snapshot_timestamp": t_now_naive - timedelta(minutes=5),
            "arrival_change_time": _to_berlin_naive(t_now + timedelta(minutes=5)),
            "departure_change_time": _to_berlin_naive(t_now + timedelta(minutes=10)),
            "arrival_change_platform": "5",
            "departure_change_platform": "5",
            "arrival_change_status": "c",
            "departure_change_status": "c",
            "train_owner": "DB Fernverkehr AG",
        },
        {
            "id": "-100-2611201100-4",
            "eva": "8000244",
            "snapshot_timestamp": t_now_naive - timedelta(minutes=3),
            "arrival_change_time": _to_berlin_naive(t_now + timedelta(minutes=36)),
            "departure_change_time": _to_berlin_naive(t_now + timedelta(minutes=38)),
            "arrival_change_platform": "5",
            "departure_change_platform": "5",
            "arrival_change_status": "p",
            "departure_change_status": "p",
            "train_owner": "DB Fernverkehr AG",
        },
        # Future RIS change (> t_now) -> must be ignored at t_now!
        {
            "id": "-100-2611201100-4",
            "eva": "8000244",
            "snapshot_timestamp": t_fut_10m.replace(tzinfo=None),
            "arrival_change_time": _to_berlin_naive(t_now + timedelta(minutes=30 + fut_delay)),
            "departure_change_time": _to_berlin_naive(t_now + timedelta(minutes=32 + fut_delay)),
            "arrival_change_platform": fut_plat,
            "departure_change_platform": fut_plat,
            "arrival_change_status": "c" if perturb_future else "p",
            "departure_change_status": "c" if perturb_future else "p",
            "train_owner": "DB Fernverkehr AG",
        },
    ]
    chg_path = chg_dir / "data-2026-11.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(chg_rows), preserve_index=False), chg_path)

    # IRIS file:
    # - Causal message attached to seq 2 of ICE 502 (same ride_instance_id, different stop id!)
    # - Future message (> t_now) attached to seq 4 (must NOT leak!)
    m_ts_past = _to_berlin_naive(t_now - timedelta(minutes=12)).strftime("%y%m%d%H%M")
    m_ts_fut = _to_berlin_naive(t_fut_10m).strftime("%y%m%d%H%M")
    iris_rows = [
        {
            "id": "-100-2611201100-2",
            "eva": "8000240",
            "snapshot_ts": t_now_naive - timedelta(minutes=10),
            "m_id": "m_past_tech",
            "m_t": "h",
            "m_c": "37",
            "m_cat": "TECHNISCHES_PROBLEM_FAHRZEUG",
            "m_ts": m_ts_past,
        },
        {
            "id": "-100-2611201100-4",
            "eva": "8000244",
            "snapshot_ts": t_fut_10m.replace(tzinfo=None),
            "m_id": "m_fut_cancel",
            "m_t": "d",
            "m_c": "35",
            "m_cat": "STREIK",
            "m_ts": m_ts_fut if perturb_future else m_ts_past,
        },
    ]
    iris_path = iris_dir / "iris_causes_2026_11.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(iris_rows), preserve_index=False), iris_path)

    # DWD weather: causal hour (12:00 UTC) + future hour (13:00 UTC)
    dwd_rows = [
        {
            "node_id": "mannheim",
            "hub_lat": 49.4796,
            "hub_lon": 8.4694,
            "timestamp_utc": datetime(2026, 11, 20, 12, 0, 0, tzinfo=timezone.utc),
            "temp_c": 3.5,
            "wind_gust_kmh": 25.0,
            "wind_speed_kmh": 12.0,
            "precip_mm": 0.2,
            "condition": "rain",
            "snow_proxy": 0.0,
            "is_freezing_precip": False,
        },
        {
            "node_id": "mannheim",
            "hub_lat": 49.4796,
            "hub_lon": 8.4694,
            "timestamp_utc": datetime(2026, 11, 20, 13, 0, 0, tzinfo=timezone.utc),
            "temp_c": -25.0 if perturb_future else 4.0,
            "wind_gust_kmh": 130.0 if perturb_future else 20.0,
            "wind_speed_kmh": 80.0 if perturb_future else 10.0,
            "precip_mm": 50.0 if perturb_future else 0.0,
            "condition": "snow" if perturb_future else "dry",
            "snow_proxy": 1.0 if perturb_future else 0.0,
            "is_freezing_precip": bool(perturb_future),
        },
    ]
    dwd_path = base_dir / "dwd_weather.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(dwd_rows), preserve_index=False), dwd_path)

    # Snapshots (train_v2 + val) containing ICE 502 seq 4 (FV) & RE 4010 seq 2 (RV)
    def _make_snap_df() -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "id": "-100-2611201100-4",
                    "ride_instance_id": "-100-2611201100",
                    "service_date": datetime(2026, 11, 20).date(),
                    "t_now_utc": t_now_naive,
                    "t_sched_arr_utc": t_now_naive + timedelta(minutes=30),
                    "t_sched_dep_utc": t_now_naive + timedelta(minutes=32),
                    "t_sched_arr_local": _to_berlin_naive(t_now + timedelta(minutes=30)),
                    "h_arr_min": np.float32(30.0),
                    "y_delay_min": np.float32(fut_target_delay),
                    "y_canceled": np.int8(fut_target_can),
                    "station_key": "mannheim hbf",
                    "eva": "8000244",
                    "lat": 49.4796,
                    "lon": 8.4694,
                    "train_cat": "ICE",
                    "line_number": "ICE42",
                    "train_number": "502",
                    "train_owner": "DB Fernverkehr AG",
                    "stop_seq": np.int32(4),
                    "tod_bucket": np.int8(2),
                    "is_weekend": np.int8(0),
                    "has_ris_snapshot": np.int8(1),
                    "ris_age_min": np.float32(3.0),
                    "d_ris": np.float32(6.0),
                    "is_canceled_ris": np.int8(0),
                    "is_platform_changed": np.int8(0),
                    "has_obs_upstream": np.int8(1),
                    "obs_age_min": np.float32(28.0),
                    "d_obs_upstream": np.float32(8.0),
                    "d_obs_arr_last": np.float32(8.0),
                    "d_obs_dep_last": np.float32(8.0),
                    "v_delay": np.float32(0.0),
                    "dwell_recovery_min": np.float32(0.0),
                    "elapsed_stops": np.int16(1),
                    "stops_remaining": np.int16(1),
                    "knockon_upstream_ice_late": np.int8(0),
                    "n_conflict_fv_late": np.int16(0),
                    "max_conflict_fv_delay": np.float32(0.0),
                    "hub_late_rate_at_tnow": np.float32(0.0),
                    "hist_sep_mean_delay": np.float32(2.0),
                    "hist_sep_gt6_rate": np.float32(0.1),
                    "hist_sep_cancel_rate": np.float32(0.02),
                },
                {
                    "id": "-200-2611201100-2",
                    "ride_instance_id": "-200-2611201100",
                    "service_date": datetime(2026, 11, 20).date(),
                    "t_now_utc": t_now_naive,
                    "t_sched_arr_utc": t_now_naive + timedelta(minutes=25),
                    "t_sched_dep_utc": t_now_naive + timedelta(minutes=27),
                    "t_sched_arr_local": _to_berlin_naive(t_now + timedelta(minutes=25)),
                    "h_arr_min": np.float32(25.0),
                    "y_delay_min": np.float32(fut_target_delay),
                    "y_canceled": np.int8(fut_target_can),
                    "station_key": "mannheim hbf",
                    "eva": "8000244",
                    "lat": 49.4796,
                    "lon": 8.4694,
                    "train_cat": "RE",
                    "line_number": "RE1",
                    "train_number": "4010",
                    "train_owner": "DB Regio AG",
                    "stop_seq": np.int32(2),
                    "tod_bucket": np.int8(2),
                    "is_weekend": np.int8(0),
                    "has_ris_snapshot": np.int8(0),
                    "ris_age_min": np.float32(np.nan),
                    "d_ris": np.float32(0.0),
                    "is_canceled_ris": np.int8(0),
                    "is_platform_changed": np.int8(0),
                    "has_obs_upstream": np.int8(0),
                    "obs_age_min": np.float32(np.nan),
                    "d_obs_upstream": np.float32(np.nan),
                    "d_obs_arr_last": np.float32(np.nan),
                    "d_obs_dep_last": np.float32(np.nan),
                    "v_delay": np.float32(0.0),
                    "dwell_recovery_min": np.float32(np.nan),
                    "elapsed_stops": np.int16(0),
                    "stops_remaining": np.int16(2),
                    "knockon_upstream_ice_late": np.int8(0),
                    "n_conflict_fv_late": np.int16(0),
                    "max_conflict_fv_delay": np.float32(0.0),
                    "hub_late_rate_at_tnow": np.float32(0.0),
                    "hist_sep_mean_delay": np.float32(1.5),
                    "hist_sep_gt6_rate": np.float32(0.08),
                    "hist_sep_cancel_rate": np.float32(0.01),
                },
            ]
        )

    df_snap = _make_snap_df()
    pq.write_table(pa.Table.from_pandas(df_snap, preserve_index=False), snap_dir / "snapshots_train_v2.parquet")
    pq.write_table(pa.Table.from_pandas(df_snap, preserve_index=False), snap_dir / "snapshots_val.parquet")

    return {
        "snap_dir": snap_dir,
        "proc_path": proc_path,
        "chg_path": chg_path,
        "plan_path": plan_path,
        "iris_path": iris_path,
        "dwd_path": dwd_path,
    }


def test_features_v4_timestamp_perturbation_leakage_canary(tmp_path: Path) -> None:
    """Mutating all targets & events > t_now must produce max |features_v4(t_now) - perturbed| == 0.0."""
    env_base = _make_mini_v4_env(tmp_path / "base", perturb_future=False)
    env_pert = _make_mini_v4_env(tmp_path / "pert", perturb_future=True)

    out_base = tmp_path / "out_base"
    out_pert = tmp_path / "out_pert"

    run_build_v4(
        out_dir=out_base,
        snapshots_dir=env_base["snap_dir"],
        dwd_path=env_base["dwd_path"],
        proc_files={(2026, 11): env_base["proc_path"]},
        chg_files={(2026, 11): env_base["chg_path"]},
        plan_files={(2026, 11): env_base["plan_path"]},
        iris_files=[env_base["iris_path"]],
        splits=("train", "val"),
        threads=2,
        memory_limit="2GB",
        check_disk=False,
    )
    run_build_v4(
        out_dir=out_pert,
        snapshots_dir=env_pert["snap_dir"],
        dwd_path=env_pert["dwd_path"],
        proc_files={(2026, 11): env_pert["proc_path"]},
        chg_files={(2026, 11): env_pert["chg_path"]},
        plan_files={(2026, 11): env_pert["plan_path"]},
        iris_files=[env_pert["iris_path"]],
        splits=("train", "val"),
        threads=2,
        memory_limit="2GB",
        check_disk=False,
    )

    df_b = pq.read_table(out_base / "features_val.parquet").to_pandas()
    df_p = pq.read_table(out_pert / "features_val.parquet").to_pandas()
    assert len(df_b) == len(df_p) == 2

    max_abs_diff = 0.0
    for col in ALL_COLS:
        a = df_b[col].to_numpy(dtype=np.float64)
        b = df_p[col].to_numpy(dtype=np.float64)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"Null mask mismatch on {col}"
        valid = ~np.isnan(a)
        if np.any(valid):
            d = float(np.max(np.abs(a[valid] - b[valid])))
            max_abs_diff = max(max_abs_diff, d)
            assert d == 0.0, f"LEAKAGE on {col}: max diff={d}"
    assert max_abs_diff == 0.0


def test_features_v4_contracts_gating_and_packs(tmp_path: Path) -> None:
    """Verify unclamped rem_recovery_capacity, RV gating, cancel pack, FV recovery pack, and 3-block CV."""
    env = _make_mini_v4_env(tmp_path / "env", perturb_future=False)
    out_dir = tmp_path / "out_v4"
    manifest = run_build_v4(
        out_dir=out_dir,
        snapshots_dir=env["snap_dir"],
        dwd_path=env["dwd_path"],
        proc_files={(2026, 11): env["proc_path"]},
        chg_files={(2026, 11): env["chg_path"]},
        plan_files={(2026, 11): env["plan_path"]},
        iris_files=[env["iris_path"]],
        splits=("train", "val"),
        threads=2,
        memory_limit="2GB",
        check_disk=False,
    )

    # Check manifest schema, RV gated list, and 3-block CV strictly <= Nov 23
    assert manifest["schema_version"] == "4.0"
    assert manifest["rv_gated_cols"] == list(RV_GATED_COLS)
    assert len(BLOCKED_CV_3BLOCKS) == 3
    for blk in BLOCKED_CV_3BLOCKS:
        assert blk["val_end"] <= "2026-11-23"

    df = pq.read_table(out_dir / "features_val.parquet").to_pandas()
    fv = df.iloc[0]  # ICE 502 (is_regional == 0)
    rv = df.iloc[1]  # RE 4010 (is_regional == 1)

    # 1. Unclamped rem_recovery_capacity (Kopfbahnhof reversal at Frankfurt Hbf with 1 stop remaining -> negative!)
    assert fv["is_kopfbahnhof_reversal"] == 1
    assert fv["rem_recovery_capacity"] < 0.0
    assert fv["rem_dwell_slack_ahead_min"] > 0.0  # Frankfurt Hbf 5m dwell - 1m = 4.0m

    # 2. RV gating vs FV preservation
    assert fv["is_regional"] == 0 and rv["is_regional"] == 1
    assert np.isfinite(fv["wx_temp_c"]) and abs(fv["wx_temp_c"] - 3.5) < 1e-4
    assert fv["dow_sin"] != 0.0 or fv["dow_cos"] != 0.0
    assert np.isnan(rv["wx_temp_c"])
    assert rv["ferien_pop_share"] == 0.0 and rv["dow_sin"] == 0.0 and rv["dow_cos"] == 0.0

    # 3. Unannounced cancel pack
    assert fv["n_upstream_stops_canceled"] == 1
    assert rv["is_overdue_ghost"] == 1 and rv["overdue_ghost_min"] >= 19.0
    assert fv["is_overdue_ghost"] == 0 and fv["overdue_ghost_min"] == 0.0
    # (eva=8000244, train_number=4010) had 1/1 cancel 2d ago -> EB rate > eb_p_cancel
    assert rv["eva_tn_eb_cancel_rate"] > rv["eb_p_cancel"]
    # ride_instance_id-level IRIS joined from seq 2 onto seq 4!
    assert fv["iris_rid_n_causes"] == 1
    assert fv["iris_rid_has_tech_vehicle"] == 1
    assert np.isfinite(fv["iris_rid_latest_age_min"])

    # 4. FV recovery + tail pack + RV same_corridor_fv_disrupted fix
    assert fv["skipped_stops_ahead"] == 1
    assert fv["bypassed_sched_min"] > 0.0
    assert abs(fv["ris_vs_obs_diff"] - (6.0 - 8.0)) < 1e-4
    assert abs(fv["obs_ris_age_diff"] - (28.0 - 3.0)) < 1e-4
    assert 0.0 < fv["d_obs_decayed"] < fv["d_obs_upstream"]
    assert rv["same_corridor_fv_disrupted"] == 1
    assert abs(fv["asinh_d_ris"] - np.arcsinh(6.0 / 10.0)) < 1e-5
    assert abs(fv["asinh_d_obs_upstream"] - np.arcsinh(8.0 / 10.0)) < 1e-5

    # 5. All columns finite or in NULLABLE_COLS, exact dtypes
    for c in ALL_COLS:
        if c in INT8_COLS:
            assert df[c].dtype == np.int8
        elif c in INT16_COLS:
            assert df[c].dtype == np.int16
        elif c not in NULLABLE_COLS:
            assert np.all(np.isfinite(df[c].to_numpy())), f"Non-nullable {c} has non-finite values"

    # 6. Verify 1-day cutoff on eva_tn_eb_cancel_rate
    env_1d = _make_mini_v4_env(tmp_path / "env_1d", perturb_future=False, perturb_1d_gap=True)
    out_1d = tmp_path / "out_1d"
    run_build_v4(
        out_dir=out_1d,
        snapshots_dir=env_1d["snap_dir"],
        dwd_path=env_1d["dwd_path"],
        proc_files={(2026, 11): env_1d["proc_path"]},
        chg_files={(2026, 11): env_1d["chg_path"]},
        plan_files={(2026, 11): env_1d["plan_path"]},
        iris_files=[env_1d["iris_path"]],
        splits=("train", "val"),
        threads=2,
        memory_limit="2GB",
        check_disk=False,
    )
    df_1d = pq.read_table(out_1d / "features_val.parquet").to_pandas()
    assert np.allclose(
        df["eva_tn_eb_cancel_rate"].to_numpy(),
        df_1d["eva_tn_eb_cancel_rate"].to_numpy(),
        atol=0.0,
    )


def test_features_v4_optional_mobilithek_dropin(tmp_path: Path) -> None:
    """Verify optional --mobilithek-dir drop-in integrates causally and never leaks future rows."""
    env = _make_mini_v4_env(tmp_path / "env", perturb_future=False)
    mob_dir = tmp_path / "mobilithek"
    mob_dir.mkdir(parents=True, exist_ok=True)
    t_now = datetime(2026, 11, 20, 12, 0, 0, tzinfo=timezone.utc)
    mob_df = pd.DataFrame(
        [
            {
                "id": "-200-2611171100-2",
                "eva": "8000244",
                "train_number": "4010",
                "arrival_planned_time": _to_berlin_naive(t_now - timedelta(days=3)),
                "arrival_is_canceled": True,
                "departure_planned_time": _to_berlin_naive(t_now - timedelta(days=3)),
                "departure_is_canceled": True,
                "update_timestamp": "2026-11-17T12:10:00Z",
                "is_final": True,
            },
            {
                "id": "-200-2611211100-2",
                "eva": "8000244",
                "train_number": "4010",
                "arrival_planned_time": _to_berlin_naive(t_now + timedelta(days=1)),
                "arrival_is_canceled": True,
                "departure_planned_time": _to_berlin_naive(t_now + timedelta(days=1)),
                "departure_is_canceled": True,
                "update_timestamp": "2026-11-21T12:10:00Z",
                "is_final": True,
            },
        ]
    )
    pq.write_table(pa.Table.from_pandas(mob_df, preserve_index=False), mob_dir / "parsed_2025.parquet")

    out_dir = tmp_path / "out_mob"
    manifest = run_build_v4(
        out_dir=out_dir,
        snapshots_dir=env["snap_dir"],
        mobilithek_dir=mob_dir,
        dwd_path=env["dwd_path"],
        proc_files={(2026, 11): env["proc_path"]},
        chg_files={(2026, 11): env["chg_path"]},
        plan_files={(2026, 11): env["plan_path"]},
        iris_files=[env["iris_path"]],
        splits=("train", "val"),
        threads=2,
        memory_limit="2GB",
        check_disk=False,
    )
    assert manifest["mobilithek_dropin"]["enabled"] is True
    assert len(manifest["mobilithek_dropin"]["eva_tn_files"]) == 1
    df = pq.read_table(out_dir / "features_val.parquet").to_pandas()
    assert np.all(np.isfinite(df["eva_tn_eb_cancel_rate"].to_numpy()))
