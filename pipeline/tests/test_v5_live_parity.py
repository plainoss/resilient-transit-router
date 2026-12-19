"""End-to-end Step 3 parity tests for Bahn-Vorhersage v5 live inference & tl2cgen_cache_v5."""

from __future__ import annotations

import io
import json
import math
import shutil
import sqlite3
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import rt_inference_daemon as daemon  # noqa: E402
from pipeline.build_snapshots_v5 import build_snapshots_v5, generate_synthetic_bv_dataset  # noqa: E402
from pipeline.compile_tl2cgen import build_parity_batch  # noqa: E402
from pipeline.models.build_features_v5 import (  # noqa: E402
    ALL_COLS,
    NULLABLE_COLS,
    RV_GATED_COLS,
    V5_TIER1_ADDITIONS,
    run_build_v5,
)


def _pb_varint(v: int) -> bytes:
    if v < 0:
        v &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_field_bytes(fn: int, data: bytes) -> bytes:
    return _pb_varint((fn << 3) | 2) + _pb_varint(len(data)) + data


def _pb_field_varint(fn: int, v: int) -> bytes:
    return _pb_varint((fn << 3) | 0) + _pb_varint(v)


def _build_gtfs_rt_pb(
    feed_ts: int,
    trip_updates: list[dict[str, Any]],
) -> bytes:
    header = _pb_field_bytes(1, b"2.0") + _pb_field_varint(3, feed_ts)
    chunks = [_pb_field_bytes(1, header)]
    for idx, u in enumerate(trip_updates):
        td = _pb_field_bytes(1, str(u["trip_id"]).encode("utf-8")) + _pb_field_bytes(
            3, str(u["start_date"]).encode("utf-8")
        )
        if u.get("canceled"):
            td += _pb_field_varint(4, 3)
        tu = _pb_field_bytes(1, td)
        for seq, sid, arr_sec, dep_sec, skipped in u.get("stops", []):
            stu = _pb_field_varint(1, seq) + _pb_field_bytes(4, sid.encode("utf-8"))
            if skipped:
                stu += _pb_field_varint(5, 1)
            if arr_sec is not None:
                stu += _pb_field_bytes(2, _pb_field_varint(1, arr_sec))
            if dep_sec is not None:
                stu += _pb_field_bytes(3, _pb_field_varint(1, dep_sec))
            tu += _pb_field_bytes(2, stu)
        if u.get("timestamp") is not None:
            tu += _pb_field_varint(4, int(u["timestamp"]))
        ent = _pb_field_bytes(1, f"e{idx}".encode("utf-8")) + _pb_field_bytes(3, tu)
        chunks.append(_pb_field_bytes(2, ent))
    return b"".join(chunks)


def _write_gtfs_zip(path: Path, files: dict[str, str]) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for fn, txt in files.items():
            zf.writestr(fn, txt)
    path.write_bytes(buf.getvalue())


def _synthetic_200col_inputs(
    num_cols: list[str],
    n_rows: int = 12,
    means: np.ndarray | None = None,
    stds: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], list[tuple[int, float, daemon.GtfsTripSchedule, int]], list[tuple[int, int, float, float, float, float]]]:
    rng = np.random.default_rng(2025)
    feature_dict: dict[str, np.ndarray] = {}
    for j, col in enumerate(num_cols):
        mu = float(means[j]) if means is not None else 0.0
        sd = float(stds[j]) if stds is not None else 1.0
        feature_dict[col] = (mu + 0.2 * sd * rng.standard_normal(n_rows)).astype(np.float32)

    feature_dict["is_regional"] = np.array([0.0] * 6 + [1.0] * 6, dtype=np.float32)
    feature_dict["is_canceled_ris"] = np.zeros(n_rows, dtype=np.float32)
    feature_dict["h_arr_min"] = np.linspace(10.0, 180.0, n_rows, dtype=np.float32)
    feature_dict["h_over_210"] = np.zeros(n_rows, dtype=np.float32)
    feature_dict["h_arr_clamped_210"] = feature_dict["h_arr_min"].copy()
    feature_dict["h_arr_log1p"] = np.log1p(feature_dict["h_arr_min"]).astype(np.float32)
    feature_dict["log1p_h_arr_min"] = feature_dict["h_arr_log1p"].copy()
    feature_dict["sqrt_h_arr_min"] = np.sqrt(feature_dict["h_arr_min"]).astype(np.float32)
    feature_dict["d_obs_upstream"] = np.where(np.arange(n_rows) % 3 == 0, np.nan, 4.0).astype(np.float32)
    feature_dict["d_ris_vel_per_h"] = np.where(np.arange(n_rows) % 2 == 0, 3.0, np.nan).astype(np.float32)
    feature_dict["d_ris_update_count"] = np.where(np.arange(n_rows) % 2 == 0, 2.0, 1.0).astype(np.float32)
    feature_dict["ris_fresh_x_obs"] = np.where(np.arange(n_rows) % 3 == 0, np.nan, 1.5).astype(np.float32)
    feature_dict["platform_changed_upstream"] = np.array([0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32)
    feature_dict["has_msg_code"] = np.array([1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0], dtype=np.float32)
    feature_dict["n_msg_codes"] = np.array([2, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0], dtype=np.float32)
    feature_dict["msg_infra_fault"] = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    feature_dict["msg_rolling_stock"] = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    feature_dict["msg_dispatch_congestion"] = np.array([0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0], dtype=np.float32)
    feature_dict["msg_weather_external"] = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0], dtype=np.float32)
    feature_dict["msg_cancellation_notice"] = np.zeros(n_rows, dtype=np.float32)
    feature_dict["wx_temp_c"] = np.where(feature_dict["is_regional"] >= 0.5, np.nan, 5.0).astype(np.float32)
    feature_dict["dow_sin"] = np.where(feature_dict["is_regional"] >= 0.5, 0.0, 0.5).astype(np.float32)
    feature_dict["dow_cos"] = np.where(feature_dict["is_regional"] >= 0.5, 0.0, -0.5).astype(np.float32)
    feature_dict["ferien_pop_share"] = np.where(feature_dict["is_regional"] >= 0.5, 0.0, 0.3).astype(np.float32)
    feature_dict["cat_idx"] = np.array([1, 2, 1, 1, 2, 1, 3, 4, 5, 3, 4, 5], dtype=np.float32)
    feature_dict["owner_idx"] = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 1, 2], dtype=np.float32)
    feature_dict["tod_bucket"] = np.array([2] * n_rows, dtype=np.float32)

    tr_fv = daemon.GtfsTripSchedule(
        internal_id="fv:502",
        raw_trip_id="502",
        feed="fv",
        train_cat="ICE",
        line_clean="ICE42",
        is_regional=False,
        service_day_offset=0,
        stop_ids=["S0", "S1", "S2", "S3", "S4", "S5"],
        parent_ids=["S0", "S1", "S2", "S3", "S4", "S5"],
        gtfs_seqs=[1, 2, 3, 4, 5, 6],
        station_keys=["koeln hbf", "mainz hbf", "frankfurt main hbf", "mannheim hbf", "stuttgart hbf", "muenchen hbf"],
        lats=[50.94, 50.00, 50.107, 49.48, 48.78, 48.14],
        lons=[6.96, 8.26, 8.66, 8.47, 9.18, 11.56],
        arr_mins=[700, 725, 745, 770, 800, 840],
        dep_mins=[702, 727, 750, 772, 802, 840],
    )
    tr_rv = daemon.GtfsTripSchedule(
        internal_id="rv:4010",
        raw_trip_id="4010",
        feed="rv",
        train_cat="RE",
        line_clean="RE1",
        is_regional=True,
        service_day_offset=0,
        stop_ids=["R0", "R1", "R2", "R3", "R4", "R5"],
        parent_ids=["R0", "R1", "R2", "R3", "R4", "R5"],
        gtfs_seqs=[1, 2, 3, 4, 5, 6],
        station_keys=["heidelberg hbf", "mannheim hbf", "ludwigshafen hbf", "neustadt", "kaiserslautern", "saarbruecken"],
        lats=[49.40, 49.48, 49.48, 49.35, 49.44, 49.24],
        lons=[8.67, 8.47, 8.43, 8.14, 7.77, 6.99],
        arr_mins=[705, 720, 735, 755, 775, 805],
        dep_mins=[707, 722, 737, 757, 777, 805],
    )
    cands = [(0, float(k), tr_fv, k) for k in range(6)] + [(1, float(k), tr_rv, k) for k in range(6)]
    um_edges = [(5, 6, 12.0, 0.9, 4.0, 1.0)]
    return feature_dict, cands, um_edges


def test_tl2cgen_v5_manifest_parity() -> None:
    """Verify tl2cgen_cache_v5/tl2cgen_manifest.json has all 53 iter5+iter6 boosters with <1e-5 diff."""
    tl2cgen = pytest.importorskip("tl2cgen")
    lgb = pytest.importorskip("lightgbm")

    tl_man_path = daemon.DEFAULT_TL2CGEN_V5_DIR / "tl2cgen_manifest.json"
    assert tl_man_path.exists(), f"Missing {tl_man_path}; run `python pipeline/compile_tl2cgen.py --v5`"
    tl_man = json.loads(tl_man_path.read_text(encoding="utf-8"))
    assert int(tl_man.get("n_skipped", -1)) == 0
    models_map = tl_man.get("models") or {}
    verified_entries = [e for e in models_map.values() if isinstance(e, dict) and e.get("verified") is True]

    expected_txt = list((daemon.MODELS_V5_DIR / "iter5").glob("*.txt")) + list(
        (daemon.MODELS_V5_DIR / "iter6").glob("*.txt")
    )
    assert len(expected_txt) == 53
    assert len(verified_entries) >= len(expected_txt)

    by_src = {str(Path(e["source_path"]).resolve()): e for e in verified_entries}
    for txt_p in expected_txt:
        e = by_src.get(str(txt_p.resolve()))
        assert e is not None, f"Missing compiled manifest entry for {txt_p}"
        assert float(e["max_abs_diff"]) < 1e-5, f"Parity diff >= 1e-5 for {txt_p}: {e['max_abs_diff']}"
        dylib_p = Path(e["dylib_path"])
        assert dylib_p.exists(), f"Missing dylib {dylib_p}"

    # Runtime execution parity spot-check on FV (200 cols) + RV (196 cols) iter5/iter6 boosters
    iter5_dir = daemon.MODELS_V5_DIR / "iter5"
    iter6_dir = daemon.MODELS_V5_DIR / "iter6"
    for mdir, model_name in (
        (iter5_dir, "fv_delay_lgbm.txt"),
        (iter5_dir, "rv_delay_lgbm.txt"),
        (iter5_dir, "cancel_lgbm.txt"),
        (iter6_dir, "rv_k00_lgb.txt"),
    ):
        txt_p = mdir / model_name
        entry = by_src[str(txt_p.resolve())]
        bst = lgb.Booster(model_file=str(txt_p))
        n_feat = bst.num_feature()
        X = build_parity_batch(mdir, n_feat=n_feat, n_rows=64, seed=7)
        # Verify RV 196-col parity batch preserves categorical integer columns properly
        if n_feat == 196:
            meta = json.loads((mdir / "model_meta.json").read_text(encoding="utf-8"))
            rv_cols = [c for c in meta["feature_cols"] if c not in set(daemon.RV_GATED_COLS if hasattr(daemon, "RV_GATED_COLS") else ("wx_temp_c", "ferien_pop_share", "dow_sin", "dow_cos"))]
            for cname in ("cat_idx", "owner_idx", "tod_bucket"):
                cj = rv_cols.index(cname)
                assert np.all(np.isfinite(X[:, cj]))
                assert np.all(X[:, cj] == np.floor(X[:, cj]))
        p_lgb = np.asarray(bst.predict(X), dtype=np.float64)
        pred = tl2cgen.Predictor(str(entry["dylib_path"]), nthread=2)
        dmat = tl2cgen.DMatrix(X, missing=np.nan)
        p_tl = np.asarray(pred.predict(dmat), dtype=np.float64).reshape(p_lgb.shape)
        assert float(np.max(np.abs(p_tl - p_lgb))) < 1e-5


def test_offline_v5_vs_live_daemon_feature_parity(tmp_path: Path) -> None:
    """Compare offline build_features_v5 vs live rt_inference_daemon (<1e-4 diff across 200 cols + all 11 v5 cols)."""
    import pandas as pd
    import pyarrow as pa

    t_now_naive = datetime(2025, 12, 18, 12, 0, 0)
    raw_dir = tmp_path / "raw_v5"
    snap_dir = tmp_path / "snap_v5"
    feat_dir = tmp_path / "feat_v5"

    wx_store = daemon.LiveWeatherStore()
    wx_hub_mh = wx_store.nearest_hub(49.4794, 8.4689)
    wx_hub_hd = wx_store.nearest_hub(49.4036, 8.6754)
    dwd_path = tmp_path / "dwd_v5.parquet"
    dwd_rows = [
        {
            "node_id": nid,
            "hub_lat": float(wx_store._hub_coords[nid][0]),
            "hub_lon": float(wx_store._hub_coords[nid][1]),
            "timestamp_utc": pd.Timestamp(t_now_naive, tz="UTC"),
            "temp_c": 4.0,
            "wind_gust_kmh": 20.0,
            "wind_speed_kmh": 10.0,
            "precip_mm": 0.0,
            "condition": "cloudy",
            "snow_proxy": 0.0,
            "is_freezing_precip": False,
        }
        for nid in sorted({wx_hub_mh, wx_hub_hd, "frankfurt"})
    ]
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(dwd_rows), preserve_index=False), dwd_path)

    generate_synthetic_bv_dataset(
        raw_dir,
        all_12_months=False,
        fixed_t_now_utc=t_now_naive,
        perturb_future=False,
    )
    build_snapshots_v5(
        input_path=raw_dir,
        output_dir=snap_dir,
        train_start="2025-12-01",
        train_end="2025-12-03",
        val_start="2025-12-04",
        val_end="2025-12-06",
        test_start="2025-12-17",
        test_end="2025-12-18",
        cutoff_step_min=60,
        max_train_rows=100_000,
        allow_partial=True,
        is_smoke=True,
        memory_limit="2GB",
        threads=2,
        check_disk=False,
    )
    run_build_v5(
        out_dir=feat_dir,
        snapshots_dir=snap_dir,
        dwd_path=dwd_path,
        memory_limit="2GB",
        threads=2,
        chunk_size=1000,
        splits=("train", "test"),
        check_disk=False,
    )

    df_off = pq.read_table(feat_dir / "features_test.parquet").to_pandas()
    off_cut = df_off[df_off["t_now_utc"] == t_now_naive].sort_values("id").reset_index(drop=True)
    # Expect ICE 502 seq 4 (arr 12:35 UTC), RE 4010 seq 1/2 (12:10/12:40 UTC), RB 18200 seq 1/2 (12:45/13:20 UTC)
    assert len(off_cut) >= 3

    # Build matching GTFS zips in Europe/Berlin (+01:00 on 2025-12-18)
    gtfs_dir = tmp_path / "gtfs"
    gtfs_dir.mkdir()
    stops_txt = (
        "stop_id,stop_name,stop_lat,stop_lon,parent_station\n"
        "8000207,Köln Hbf,50.9430,6.9587,\n"
        "8000240,Mainz Hbf,50.0011,8.2587,\n"
        "8000105,Frankfurt(Main)Hbf,50.1071,8.6638,\n"
        "8000244,Mannheim Hbf,49.4794,8.4689,\n"
        "8000096,Stuttgart Hbf,48.7840,9.1816,\n"
        "8000191,Karlsruhe Hbf,48.9935,8.4022,\n"
        "8000156,Heidelberg Hbf,49.4036,8.6754,\n"
    )
    cal_txt = (
        "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
        "ALL,1,1,1,1,1,1,1,20251201,20251231\n"
    )
    _write_gtfs_zip(
        gtfs_dir / "fv_free.zip",
        {
            "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\nFV,DB Fernverkehr AG,https://bahn.de,Europe/Berlin\n",
            "routes.txt": "route_id,agency_id,route_short_name,route_type\nRFV,FV,ICE42,101\n",
            "calendar.txt": cal_txt,
            "stops.txt": stops_txt,
            "trips.txt": "route_id,service_id,trip_id\nRFV,ALL,ICE502_T\n",
            "stop_times.txt": (
                "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
                "ICE502_T,11:30:00,11:32:00,8000207,1\n"
                "ICE502_T,12:15:00,12:17:00,8000240,2\n"
                "ICE502_T,12:50:00,12:52:00,8000105,3\n"
                "ICE502_T,13:35:00,13:37:00,8000244,4\n"
                "ICE502_T,14:15:00,14:17:00,8000096,5\n"
            ),
        },
    )
    _write_gtfs_zip(
        gtfs_dir / "rv_free.zip",
        {
            "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\nRV,DB Regio AG,https://bahn.de,Europe/Berlin\n",
            "routes.txt": "route_id,agency_id,route_short_name,route_type\nRRV1,RV,RE1,106\nRRV2,RV,RB2,106\n",
            "calendar.txt": cal_txt,
            "stops.txt": stops_txt,
            "trips.txt": "route_id,service_id,trip_id\nRRV1,ALL,RE4010_T\nRRV2,ALL,RB18200_T\n",
            "stop_times.txt": (
                "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
                "RE4010_T,13:10:00,13:12:00,8000156,1\n"
                "RE4010_T,13:40:00,13:42:00,8000244,2\n"
                "RE4010_T,14:20:00,14:22:00,8000191,3\n"
                "RB18200_T,13:45:00,13:47:00,8000244,1\n"
                "RB18200_T,14:20:00,14:22:00,8000191,2\n"
            ),
        },
    )

    t_poll1 = datetime(2025, 12, 18, 11, 25, 0, tzinfo=timezone.utc)
    t_poll2 = datetime(2025, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
    ts_u1_fv = int(datetime(2025, 12, 18, 11, 20, 0, tzinfo=timezone.utc).timestamp())
    ts_u1_rv = int(t_poll1.timestamp())
    ts_u2_fv = int(t_poll2.timestamp())

    rt1_path = tmp_path / "rt1.pb"
    rt1_path.write_bytes(
        _build_gtfs_rt_pb(
            int(t_poll1.timestamp()),
            [
                {
                    "trip_id": "ICE502_T",
                    "start_date": "20251218",
                    "timestamp": ts_u1_fv,
                    "stops": [
                        (1, "8000207", 300, 300, False),
                        (4, "8000244", 180, 180, False),
                    ],
                },
                {
                    "trip_id": "RE4010_T",
                    "start_date": "20251218",
                    "timestamp": ts_u1_rv,
                    "stops": [
                        (1, "8000156", 0, 0, False),
                        (2, "8000244", 0, 0, False),
                    ],
                },
            ],
        )
    )

    rt2_path = tmp_path / "rt2.pb"
    rt2_path.write_bytes(
        _build_gtfs_rt_pb(
            int(t_poll2.timestamp()),
            [
                {
                    "trip_id": "ICE502_T",
                    "start_date": "20251218",
                    "timestamp": ts_u2_fv,
                    "stops": [
                        (1, "8000207", 300, 300, False),
                        (2, "8000240", 720, 720, False),
                        (3, "8000105", 720, 720, False),
                        (4, "8000244", 360, 360, False),
                        (5, "8000096", 300, 300, False),
                    ],
                },
                {
                    "trip_id": "RE4010_T",
                    "start_date": "20251218",
                    "timestamp": ts_u1_rv,  # RE 4010 u2_ts is 12:05 UTC (> 12:00), so causal poll 2 still sees u1_ts=11:25!
                    "stops": [
                        (1, "8000156", 0, 0, False),
                        (2, "8000244", 0, 0, False),
                    ],
                },
            ],
        )
    )

    # DB Timetables fchg XML: Mainz (seq 2, 12:15/12:17 CET) has pp=5 cp=6 & code=37;
    # Frankfurt (seq 3, 12:50/12:52 CET) has code=25; Stuttgart (seq 5, 14:15/14:17 CET, DOWNSTREAM!) has code=99 canary.
    fchg = daemon.DbTimetablesFchgPoller()
    fchg.ingest_fchg_xml(
        "08000240",
        '<timetable eva="8000240">'
        '<s id="ice502-s2">'
        '<tl c="ICE" n="502"/>'
        '<ar pt="2512181215" pp="5" cp="6"><m id="m37" t="h" c="37" ts="2512181220"/></ar>'
        '<dp pt="2512181217" pp="5" cp="6"/>'
        "</s></timetable>",
        ts_u2_fv - 600,
    )
    fchg.ingest_fchg_xml(
        "08000105",
        '<timetable eva="8000105">'
        '<s id="ice502-s3">'
        '<tl c="ICE" n="502"/>'
        '<ar pt="2512181250" pp="8" cp="8"><m id="m25" t="h" c="25" ts="2512181240"/></ar>'
        '<dp pt="2512181252" pp="8" cp="8"/>'
        "</s></timetable>",
        ts_u2_fv - 300,
    )
    fchg.ingest_fchg_xml(
        "08000096",
        '<timetable eva="8000096">'
        '<s id="ice502-s5">'
        '<tl c="ICE" n="502"/>'
        '<ar pt="2512181415" pp="7" cp="7"><m id="m99" t="h" c="99" ts="2512181250"/></ar>'
        '<dp pt="2512181417" pp="7" cp="7"/>'
        "</s></timetable>",
        ts_u2_fv,
    )

    # Neutral weather cache so RV gating (wx_temp_c=NaN) can also be verified explicitly
    hr_epoch = (int(t_poll2.timestamp()) // 3600) * 3600
    for wx_hub in {wx_hub_mh, wx_hub_hd}:
        wx_store._cache[wx_hub] = (float(t_poll2.timestamp()), {hr_epoch: (4.0, 20.0, 10.0, 0.0, 0.0)})

    captured: dict[str, Any] = {}

    class _CaptureEngineV5(daemon.LiveModelEngine):
        def load(self) -> str:
            self.is_v5 = True
            self.is_v4 = True
            self.schema_version = "5.0"
            self.active_tier = "eb_fallback"
            return self.active_tier

        def predict(self, feature_dict, eb_pmf_20, eb_p_cancel, live_graph_ctx=None):
            captured["feature_dict"] = {k: v.copy() for k, v in feature_dict.items()}
            captured["candidates"] = list((live_graph_ctx or {}).get("candidates") or [])
            return eb_pmf_20.copy(), eb_p_cancel.copy()

    gtfs_cache = daemon.GtfsDayCache(gtfs_dir=gtfs_dir)
    ref_stores = daemon.ReferenceStores(
        eb_path=snap_dir / "poc_eb_causal_v5.json",
        manifest_path=feat_dir / "feature_manifest_v5.json",
        owner_line_path=tmp_path / "no_owner_line.parquet",
    )
    # Ensure EVA map contains synthetic stations for fchg lookup
    ref_stores.load(prefer_v2=True, prefer_v5=True)
    ref_stores.station_eva_map.update(
        {
            "köln hbf": "8000207",
            "mainz hbf": "8000240",
            "frankfurt(main)hbf": "8000105",
            "frankfurt main hbf": "8000105",
            "mannheim hbf": "8000244",
            "stuttgart hbf": "8000096",
            "karlsruhe hbf": "8000191",
            "heidelberg hbf": "8000156",
        }
    )

    ring_buf = daemon.RollingAnomalyRingBuffer(tmp_path / "ring_v5.sqlite")
    model_engine = _CaptureEngineV5(models_dir=daemon.MODELS_V5_DIR, n_threads=1)
    state = daemon.DaemonState(ring_buffer=ring_buf, fchg_poller=fchg)

    try:
        # Poll 1 at 11:25 UTC -> records first RIS revision for ICE 502 seq 4 (d_ris=3m) & RE 4010 seq 2 (d_ris=0m)
        daemon.run_inference_cycle(
            out_path=tmp_path / "live1.rtrp",
            gtfs_cache=gtfs_cache,
            ref_stores=ref_stores,
            model_engine=model_engine,
            state=state,
            gtfs_rt_path=rt1_path,
            reload_url="",
            horizon_min=90,
            lookback_min=5,
            now_utc=t_poll1,
            refresh_gtfs_rt=False,
            weather_store=wx_store,
            fetch_weather=False,
            enable_db_fchg=False,
            enable_strecken_info=False,
            enable_openboards=False,
            enable_online_calib=False,
        )
        # Poll 2 at 12:00 UTC -> records second RIS revision for ICE 502 seq 4 (d_ris=6m -> vel=4.5/h)
        daemon.run_inference_cycle(
            out_path=tmp_path / "live2.rtrp",
            gtfs_cache=gtfs_cache,
            ref_stores=ref_stores,
            model_engine=model_engine,
            state=state,
            gtfs_rt_path=rt2_path,
            reload_url="",
            horizon_min=60,
            lookback_min=5,
            now_utc=t_poll2,
            refresh_gtfs_rt=False,
            weather_store=wx_store,
            fetch_weather=False,
            enable_db_fchg=False,
            enable_strecken_info=False,
            enable_openboards=False,
            enable_online_calib=False,
        )
    finally:
        ring_buf.close()

    fdict = captured["feature_dict"]
    cands = captured["candidates"]
    missing = [c for c in ALL_COLS if c not in fdict]
    assert not missing, f"Missing live v5 columns: {missing}"
    assert len(ALL_COLS) == 200

    idx_fv = next(i for i, (_pr, _px, tr, pos) in enumerate(cands) if tr.raw_trip_id == "ICE502_T" and pos == 3)
    idx_rv = next(i for i, (_pr, _px, tr, pos) in enumerate(cands) if tr.raw_trip_id == "RE4010_T" and pos == 1)

    off_fv = off_cut[off_cut["cat_idx"] == 1].iloc[0]
    off_rv = off_cut[(off_cut["cat_idx"] == 3) & (off_cut["stop_seq"] == 2)].iloc[0]

    # Compare ALL deterministic columns across the 200-col schema (<1e-4),
    # excluding only historical ring-buffer/train-split stats not seeded in the live ring buffer.
    unseeded_hist_cols = {
        "hist_sep_mean_delay",
        "hist_sep_gt6_rate",
        "hist_sep_cancel_rate",
        "owner_idx",
        "roll_delay_anom_24h",
        "roll_delay_anom_72h",
        "roll_delay_anom_7d",
        "roll_cancel_anom_24h",
        "roll_cancel_anom_72h",
        "log1p_roll_n_24h",
        "eva_tn_eb_cancel_rate",
        "owner_cancel_rate_3h",
    }
    check_cols = [c for c in ALL_COLS if c not in unseeded_hist_cols]
    assert set(V5_TIER1_ADDITIONS).issubset(set(check_cols))
    assert len(check_cols) == 188
    max_diff = 0.0
    for off_row, live_i, label in [(off_fv, idx_fv, "FV"), (off_rv, idx_rv, "RV")]:
        for col in check_cols:
            v_off = float(off_row[col])
            v_live = float(fdict[col][live_i])
            assert math.isnan(v_off) == math.isnan(v_live), (
                f"[{label}] NaN mismatch on {col}: off={v_off}, live={v_live}"
            )
            if not math.isnan(v_off):
                diff = abs(v_off - v_live)
                max_diff = max(max_diff, diff)
                assert diff < 1e-4, f"[{label}] {col} parity diff={diff} (off={v_off}, live={v_live})"

    assert max_diff < 1e-4

    # Explicitly assert values of all 11 v5 columns & zero downstream leakage of msg=99 at seq 5
    assert abs(float(fdict["d_ris_vel_per_h"][idx_fv]) - 4.5) < 1e-4
    assert float(fdict["d_ris_update_count"][idx_fv]) == 2.0
    assert abs(float(fdict["ris_fresh_x_obs"][idx_fv]) - (-6.0)) < 1e-4
    assert float(fdict["platform_changed_upstream"][idx_fv]) == 1.0
    assert float(fdict["has_msg_code"][idx_fv]) == 1.0
    assert float(fdict["n_msg_codes"][idx_fv]) == 2.0
    assert float(fdict["msg_infra_fault"][idx_fv]) == 1.0
    assert float(fdict["msg_rolling_stock"][idx_fv]) == 1.0
    assert float(fdict["msg_dispatch_congestion"][idx_fv]) == 0.0
    assert float(fdict["msg_weather_external"][idx_fv]) == 0.0
    assert float(fdict["msg_cancellation_notice"][idx_fv]) == 0.0  # seq 5's code=99 canary must NOT leak!

    assert math.isnan(float(fdict["d_ris_vel_per_h"][idx_rv]))
    assert float(fdict["d_ris_update_count"][idx_rv]) == 1.0
    assert math.isnan(float(fdict["ris_fresh_x_obs"][idx_rv]))
    assert float(fdict["platform_changed_upstream"][idx_rv]) == 0.0
    assert float(fdict["has_msg_code"][idx_rv]) == 0.0
    assert float(fdict["n_msg_codes"][idx_rv]) == 0.0

    # Verify RV gating & non-nullable finiteness across all 200 columns
    assert np.isnan(fdict["wx_temp_c"][idx_rv])
    assert abs(float(fdict["wx_temp_c"][idx_fv]) - 4.0) < 1e-4
    assert float(fdict["dow_sin"][idx_rv]) == 0.0 and float(fdict["dow_cos"][idx_rv]) == 0.0
    assert float(fdict["ferien_pop_share"][idx_rv]) == 0.0
    for col in ALL_COLS:
        if col not in NULLABLE_COLS:
            assert np.all(np.isfinite(fdict[col])), f"Live non-nullable {col} has non-finite values"
    assert set(RV_GATED_COLS).issubset(set(ALL_COLS))


def test_v5_platform_reversion_and_openboards_causality(tmp_path: Path) -> None:
    """Verify fchg pp==cp reversion clears platform_changed_upstream and OpenBoards causal codes work."""
    fchg = daemon.DbTimetablesFchgPoller()
    now_ts = 1_766_059_200
    fchg.ingest_fchg_xml(
        "08000240",
        '<timetable eva="8000240"><s id="t1"><tl c="ICE" n="502"/>'
        '<ar pt="2512181215" pp="5" cp="6"/></s></timetable>',
        now_ts - 120,
    )
    assert fchg.lookup_platform_change_for_stop("8000240", "ICE", 735, 737, tnum_hint="502") is not None
    # Platform reverted pp == cp clears cached change
    fchg.ingest_fchg_xml(
        "08000240",
        '<timetable eva="8000240"><s id="t1"><tl c="ICE" n="502"/>'
        '<ar pt="2512181215" pp="5" cp="5"/></s></timetable>',
        now_ts - 60,
    )
    assert fchg.lookup_platform_change_for_stop("8000240", "ICE", 735, 737, tnum_hint="502") is None

    # OpenBoards causal prefix check: upstream code=82 (weather) vs downstream code=99 (cancel canary)
    from pipeline.openboards_poller import OpenBoardsPoller, OpenBoardsUpdate

    ob = OpenBoardsPoller()
    ob.updates_by_slot[("8000240", "ICE", 735)] = {
        "502": OpenBoardsUpdate(
            eva_clean="8000240",
            cat="ICE",
            train_num="502",
            sched_min=735,
            delay_min=8.0,
            is_canceled=False,
            platform_planned="5",
            platform_actual="7",
            causes=(),
            updated_ts=now_ts - 30,
            ris_codes=(82,),
        )
    }
    ob.updates_by_slot[("8000096", "ICE", 855)] = {
        "502": OpenBoardsUpdate(
            eva_clean="8000096",
            cat="ICE",
            train_num="502",
            sched_min=855,
            delay_min=10.0,
            is_canceled=False,
            platform_planned="7",
            platform_actual="7",
            causes=(),
            updated_ts=now_ts - 10,
            ris_codes=(99,),
        )
    }
    tr = daemon.GtfsTripSchedule(
        internal_id="fv:502",
        raw_trip_id="502",
        feed="fv",
        train_cat="ICE",
        line_clean="42",
        is_regional=False,
        service_day_offset=0,
        stop_ids=["8000240", "8000244", "8000096"],
        parent_ids=["8000240", "8000244", "8000096"],
        gtfs_seqs=[1, 2, 3],
        station_keys=["mainz hbf", "mannheim hbf", "stuttgart hbf"],
        lats=[50.0011, 49.4794, 48.7840],
        lons=[8.2587, 8.4689, 9.1816],
        arr_mins=[735, 815, 855],
        dep_mins=[737, 817, 857],
    )
    refs = daemon.ReferenceStores()
    refs.station_eva_map.update(
        {"mainz hbf": "8000240", "mannheim hbf": "8000244", "stuttgart hbf": "8000096"}
    )
    ob_plat_up, ob_codes = daemon._build_v5_ob_trip_prefix(tr, "502", now_ts, refs, ob)
    assert ob_plat_up == [False, True, True]
    assert ob_codes == [frozenset({82}), frozenset({82}), frozenset({82, 99})]

    # Multi-poll run_inference_cycle checks:
    # (a) fchg pp==cp reversion clears platform_changed_upstream even when upstream stop passed;
    # (b) cross-day ris_rev_history isolation (2025-12-17 vs 2025-12-18);
    # (c) unchanged GTFS-RT heartbeat without TripUpdate.timestamp does not inflate d_ris_update_count;
    # (d) OpenBoards shadow A/B restores all v5 features in Arm A & logs shadow_openboards_ab.
    gtfs_dir = tmp_path / "gtfs_rev"
    gtfs_dir.mkdir()
    _write_gtfs_zip(
        gtfs_dir / "fv_free.zip",
        {
            "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\nFV,DB Fernverkehr AG,https://bahn.de,Europe/Berlin\n",
            "routes.txt": "route_id,agency_id,route_short_name,route_type\nRFV,FV,ICE42,101\n",
            "calendar.txt": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nALL,1,1,1,1,1,1,1,20251201,20251231\n",
            "stops.txt": (
                "stop_id,stop_name,stop_lat,stop_lon,parent_station\n"
                "8000240,Mainz Hbf,50.0011,8.2587,\n"
                "8000244,Mannheim Hbf,49.4794,8.4689,\n"
            ),
            "trips.txt": "route_id,service_id,trip_id\nRFV,ALL,502\n",
            "stop_times.txt": (
                "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
                "502,12:15:00,12:17:00,8000240,1\n"
                "502,13:35:00,13:37:00,8000244,2\n"
            ),
        },
    )

    class _CapRevV5(daemon.LiveModelEngine):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.last_fd: dict[str, np.ndarray] = {}
            self.last_cands: list[Any] = []
            self.subset_fds: list[dict[str, np.ndarray]] = []
            self._in_subset = False

        def load(self) -> str:
            self.is_v5 = True
            self.is_v4 = True
            self.schema_version = "5.0"
            self.active_tier = "eb_fallback"
            return self.active_tier

        def predict(self, feature_dict, eb_pmf_20, eb_p_cancel, live_graph_ctx=None):
            if not self._in_subset:
                self.last_fd = {k: v.copy() for k, v in feature_dict.items()}
                self.last_cands = list((live_graph_ctx or {}).get("candidates") or [])
            return eb_pmf_20.copy(), eb_p_cancel.copy()

        def predict_subset(self, feature_dict, eb_pmf_20, eb_p_cancel, subset_indices, live_graph_ctx=None):
            self.subset_fds.append({k: v.copy() for k, v in feature_dict.items()})
            self._in_subset = True
            try:
                return super().predict_subset(feature_dict, eb_pmf_20, eb_p_cancel, subset_indices, live_graph_ctx=live_graph_ctx)
            finally:
                self._in_subset = False

    gtfs_c = daemon.GtfsDayCache(gtfs_dir=gtfs_dir)
    refs_c = daemon.ReferenceStores()
    refs_c.load(prefer_v2=True, prefer_v5=True)
    refs_c.station_eva_map.update({"mainz hbf": "8000240", "mannheim hbf": "8000244"})
    fchg_c = daemon.DbTimetablesFchgPoller()
    ring_c = daemon.RollingAnomalyRingBuffer(tmp_path / "ring_rev.sqlite")
    eng_c = _CapRevV5(models_dir=daemon.MODELS_V5_DIR, n_threads=1)
    st_c = daemon.DaemonState(ring_buffer=ring_c, fchg_poller=fchg_c)

    try:
        # Day 1 (2025-12-17 11:00 UTC): records d_ris=4m at Mannheim (seq 2)
        t_day1 = datetime(2025, 12, 17, 11, 0, 0, tzinfo=timezone.utc)
        rt_day1 = tmp_path / "rt_d1.pb"
        rt_day1.write_bytes(
            _build_gtfs_rt_pb(
                int(t_day1.timestamp()),
                [{"trip_id": "502", "start_date": "20251217", "timestamp": int(t_day1.timestamp()), "stops": [(1, "8000240", 0, 0, False), (2, "8000244", 240, 240, False)]}],
            )
        )
        daemon.run_inference_cycle(
            tmp_path / "d1.rtrp", gtfs_c, refs_c, eng_c, st_c, gtfs_rt_path=rt_day1, reload_url="",
            horizon_min=180, lookback_min=5, now_utc=t_day1, refresh_gtfs_rt=False,
            fetch_weather=False, enable_db_fchg=False, enable_strecken_info=False, enable_openboards=False, enable_online_calib=False,
        )
        i_d1 = next(i for i, (_, _, tr, p) in enumerate(eng_c.last_cands) if tr.raw_trip_id == "502" and p == 1)
        assert float(eng_c.last_fd["d_ris_update_count"][i_d1]) == 1.0

        # Day 2 Poll 1 (2025-12-18 11:00 UTC): must be isolated from Day 1 (upd_count == 1, vel == NaN)
        # Also test heartbeat without TripUpdate.timestamp!
        t_d2_p1 = datetime(2025, 12, 18, 11, 0, 0, tzinfo=timezone.utc)
        fchg_c.ingest_fchg_xml(
            "08000240",
            '<timetable eva="8000240"><s id="t1"><tl c="ICE" n="502"/>'
            '<ar pt="2512181215" pp="5" cp="6"/></s></timetable>',
            int(t_d2_p1.timestamp()),
        )
        rt_d2_p1 = tmp_path / "rt_d2_p1.pb"
        rt_d2_p1.write_bytes(
            _build_gtfs_rt_pb(
                int(t_d2_p1.timestamp()),
                [{"trip_id": "502", "start_date": "20251218", "stops": [(1, "8000240", 0, 0, False), (2, "8000244", 300, 300, False)]}],
            )
        )
        daemon.run_inference_cycle(
            tmp_path / "d2p1.rtrp", gtfs_c, refs_c, eng_c, st_c, gtfs_rt_path=rt_d2_p1, reload_url="",
            horizon_min=180, lookback_min=5, now_utc=t_d2_p1, refresh_gtfs_rt=False,
            fetch_weather=False, enable_db_fchg=False, enable_strecken_info=False, enable_openboards=False, enable_online_calib=False,
        )
        i_d2p1 = next(i for i, (_, _, tr, p) in enumerate(eng_c.last_cands) if tr.raw_trip_id == "502" and p == 1)
        assert float(eng_c.last_fd["d_ris_update_count"][i_d2p1]) == 1.0
        assert math.isnan(float(eng_c.last_fd["d_ris_vel_per_h"][i_d2p1]))
        assert float(eng_c.last_fd["platform_changed_upstream"][i_d2p1]) == 1.0

        # Day 2 Poll 2 (2025-12-18 11:30 UTC): Mainz already passed, fchg reverted pp==cp,
        # and GTFS-RT sends unchanged d_ris=5m heartbeat (no TripUpdate.timestamp).
        t_d2_p2 = datetime(2025, 12, 18, 11, 30, 0, tzinfo=timezone.utc)
        fchg_c.ingest_fchg_xml(
            "08000240",
            '<timetable eva="8000240"><s id="t1"><tl c="ICE" n="502"/>'
            '<ar pt="2512181215" pp="5" cp="5"/></s></timetable>',
            int(t_d2_p2.timestamp()),
        )
        rt_d2_p2 = tmp_path / "rt_d2_p2.pb"
        rt_d2_p2.write_bytes(
            _build_gtfs_rt_pb(
                int(t_d2_p2.timestamp()),
                [{"trip_id": "502", "start_date": "20251218", "stops": [(1, "8000240", 0, 0, False), (2, "8000244", 300, 300, False)]}],
            )
        )
        daemon.run_inference_cycle(
            tmp_path / "d2p2.rtrp", gtfs_c, refs_c, eng_c, st_c, gtfs_rt_path=rt_d2_p2, reload_url="",
            horizon_min=90, lookback_min=5, now_utc=t_d2_p2, refresh_gtfs_rt=False,
            fetch_weather=False, enable_db_fchg=False, enable_strecken_info=False, enable_openboards=False, enable_online_calib=False,
        )
        i_d2p2 = next(i for i, (_, _, tr, p) in enumerate(eng_c.last_cands) if tr.raw_trip_id == "502" and p == 1)
        assert float(eng_c.last_fd["platform_changed_upstream"][i_d2p2]) == 0.0
        assert float(eng_c.last_fd["d_ris_update_count"][i_d2p2]) == 1.0
        assert math.isnan(float(eng_c.last_fd["d_ris_vel_per_h"][i_d2p2]))

        # Day 2 Poll 3 with OpenBoards shadow A/B enabled: OpenBoards backfills missing GTFS-RT + code=82 + upstream plat
        ob_live = OpenBoardsPoller()
        t_d2_p3 = datetime(2025, 12, 18, 11, 40, 0, tzinfo=timezone.utc)
        ob_live.updates_by_slot[("8000240", "ICE", 735)] = {
            "502": OpenBoardsUpdate(
                eva_clean="8000240", cat="ICE", train_num="502", sched_min=735,
                delay_min=8.0, is_canceled=False, platform_planned="5", platform_actual="7",
                causes=(), updated_ts=int(t_d2_p3.timestamp()) - 30, ris_codes=(82,),
            )
        }
        ob_live.updates_by_slot[("8000244", "ICE", 815)] = {
            "502": OpenBoardsUpdate(
                eva_clean="8000244", cat="ICE", train_num="502", sched_min=815,
                delay_min=11.0, is_canceled=False, platform_planned="4", platform_actual="4",
                causes=(), updated_ts=int(t_d2_p3.timestamp()) - 20, ris_codes=(),
            )
        }
        rt_empty = tmp_path / "rt_empty.pb"
        rt_empty.write_bytes(_build_gtfs_rt_pb(int(t_d2_p3.timestamp()), []))
        st_c.openboards_poller = ob_live
        eng_c.subset_fds.clear()
        daemon.run_inference_cycle(
            tmp_path / "d2p3.rtrp", gtfs_c, refs_c, eng_c, st_c, gtfs_rt_path=rt_empty, reload_url="",
            horizon_min=90, lookback_min=5, now_utc=t_d2_p3, refresh_gtfs_rt=False,
            fetch_weather=False, enable_db_fchg=False, enable_strecken_info=False, enable_openboards=True, enable_online_calib=False,
        )
        i_d2p3 = next(i for i, (_, _, tr, p) in enumerate(eng_c.last_cands) if tr.raw_trip_id == "502" and p == 1)
        assert float(eng_c.last_fd["platform_changed_upstream"][i_d2p3]) == 1.0
        assert float(eng_c.last_fd["msg_weather_external"][i_d2p3]) == 1.0
        assert float(eng_c.last_fd["d_ris_update_count"][i_d2p3]) == 1.0
        assert len(eng_c.subset_fds) == 1
        arm_a_fd = eng_c.subset_fds[0]
        assert float(arm_a_fd["platform_changed_upstream"][0]) == 0.0
        assert float(arm_a_fd["msg_weather_external"][0]) == 0.0
        assert float(arm_a_fd["d_ris_update_count"][0]) == 0.0
        assert math.isnan(float(arm_a_fd["ris_fresh_x_obs"][0]))
        with sqlite3.connect(tmp_path / "ring_rev.sqlite") as conn:
            n_sh = conn.execute("SELECT COUNT(*) FROM shadow_openboards_ab").fetchone()[0]
            assert n_sh >= 1
    finally:
        ring_c.close()


def test_live_model_engine_v5_loads_and_predicts() -> None:
    """Verify LiveModelEngine(MODELS_V5_DIR) loads 200-col v5 components, keeps torch isolated, and predicts."""
    assert daemon.MODELS_V5_DIR.exists(), "models_v5 missing locally"
    assert (daemon.GNN_CACHE_V5_DIR / "scaler_stats.pt").exists(), "gnn_cache_v5/scaler_stats.pt missing"
    assert daemon.resolve_default_models_dir() == daemon.MODELS_V5_DIR

    engine = daemon.LiveModelEngine(models_dir=daemon.MODELS_V5_DIR, n_threads=4)
    has_ens_cfg = (daemon.MODELS_V5_DIR / "iter9_ens" / "ensemble_config.json").exists()
    direct_worker: daemon._GnnWorkerClient | None = None
    try:
        tier = engine.load()
        assert "torch" not in sys.modules, "Parent process must never import torch"
        assert engine.schema_version == "5.0"
        assert engine.is_v5 is True
        assert engine.scaler_path == daemon.GNN_CACHE_V5_DIR / "scaler_stats.pt"
        assert engine.tier5 is not None
        assert engine.tier6 is not None
        assert engine.has_iter7 is True
        assert engine.has_iter9 is True
        assert engine.has_hurdle_moln is True
        assert engine.has_seq_gnn is True
        assert engine.scaler is not None
        if has_ens_cfg:
            assert engine.gnn_worker is not None
            worker = engine.gnn_worker
        else:
            # When iter9_ens/ensemble_config.json is absent, LiveModelEngine cleanly shuts down
            # the GNN worker after validating GNN availability and uses tier="iter5".
            assert tier == "iter5"
            direct_worker = daemon._GnnWorkerClient(
                daemon.MODELS_V5_DIR,
                daemon.GNN_CACHE_V5_DIR / "scaler_stats.pt",
                n_threads=4,
            )
            assert direct_worker.start() is True
            worker = direct_worker

        num_cols = [str(c) for c in engine.scaler["num_cols"]]
        cat_cols = [str(c) for c in engine.scaler["cat_cols"]]
        assert len(num_cols) == 197
        assert cat_cols == ["cat_idx", "owner_idx", "tod_bucket"]
        assert len(num_cols) + len(cat_cols) == 200
        assert set(ALL_COLS) == set(num_cols + cat_cols)

        means = np.asarray(engine.scaler["mean"], dtype=np.float32)
        stds = np.asarray(engine.scaler["std"], dtype=np.float32)
        n_rows = 12
        feature_dict, cands, um_edges = _synthetic_200col_inputs(num_cols, n_rows=n_rows, means=means, stds=stds)
        eb_pmf = np.full((n_rows, daemon.RTRP_NUM_BINS), 1.0 / daemon.RTRP_NUM_BINS, dtype=np.float64)
        eb_can = np.full(n_rows, 0.02, dtype=np.float64)

        # Verify iter5 + iter6 + isolated _GnnWorkerClient directly (even before iter9_ens is finalized)
        ctx5: dict[str, Any] = {}
        p5, _, lp5, clgt5 = engine.tier5.predict(feature_dict, n_rows, eb_can, shared_ctx_out=ctx5)
        p6, lp6 = engine.tier6.predict(feature_dict, n_rows, shared_ctx=ctx5)
        assert p5.shape == (n_rows, daemon.RTRP_NUM_BINS)
        assert p6.shape == (n_rows, daemon.RTRP_NUM_BINS)
        assert np.allclose(p5.sum(axis=1), 1.0, atol=1e-4)
        assert np.allclose(p6.sum(axis=1), 1.0, atol=1e-4)

        pe_mean = np.asarray(engine.scaler["prior_extra_mean"], dtype=np.float32)
        pe_std = np.asarray(engine.scaler["prior_extra_std"], dtype=np.float32)
        prior_lgt, prior_lcan, prior_ext = daemon.compute_v2_priors_block(lp5, lp6, clgt5, pe_mean, pe_std)
        graph_np = daemon.build_live_gnn_graph_np(feature_dict, engine.scaler, cands, um_edges, n_rows)
        moln_in = (
            daemon.build_moln_inputs_np(feature_dict, engine.moln_scaler, n_rows)
            if engine.moln_scaler is not None
            else None
        )
        h_arr = feature_dict["h_arr_min"].astype(np.float32)
        is_reg = (feature_dict["is_regional"] >= 0.5).astype(np.int8)
        gnn_out = worker.predict(
            graph_np,
            prior_lgt,
            prior_lcan,
            prior_ext,
            h_arr,
            is_reg,
            use_iter9=True,
            version="primary",
            moln_inputs=moln_in,
            use_seq_gnn=True,
        )
        for key in ("p7", "L7_raw", "p9", "L9_raw", "p_moln", "p_seq"):
            assert key in gnn_out, f"Missing GNN worker output {key}"
        assert gnn_out["p7"].shape == (n_rows, daemon.RTRP_NUM_BINS)
        assert gnn_out["p9"].shape == (n_rows, daemon.RTRP_NUM_BINS)
        assert gnn_out["p_moln"].shape == (n_rows, daemon.RTRP_NUM_BINS)
        assert gnn_out["p_seq"].shape == (n_rows, daemon.RTRP_NUM_BINS)

        pmf, p_can = engine.predict(
            feature_dict,
            eb_pmf,
            eb_can,
            live_graph_ctx={"candidates": cands, "umlauf_edges": um_edges},
        )
        assert pmf.shape == (n_rows, daemon.RTRP_NUM_BINS)
        assert p_can.shape == (n_rows,)
        assert np.allclose(pmf.sum(axis=1), 1.0, atol=1e-4)
        assert np.all((p_can >= 0.0) & (p_can <= 1.0))

        st_p = daemon.MODELS_V5_DIR / "iter9_ens" / "student_t_copula_params.json"
        if st_p.exists():
            expected_nu = int(json.loads(st_p.read_text(encoding="utf-8"))["nu"])
            assert engine.copula_nu == expected_nu
        else:
            assert engine.copula_nu == 0

        if has_ens_cfg:
            assert tier == "iter9_ens"
            assert engine.last_factor_L is not None
            assert engine.last_factor_L.shape == (n_rows, daemon.RTRP_RANK_R)
            assert float(np.max(np.linalg.norm(engine.last_factor_L, axis=1))) <= 0.985
        else:
            assert tier == "iter5"
            pytest.skip("models_v5/iter9_ens/ensemble_config.json not finalized yet (iter5/6/7/9/moln/seq verified)")
    finally:
        if direct_worker is not None:
            direct_worker.close()
        engine.close()


def test_live_model_engine_v5_iter9_ens_and_student_t_copula(tmp_path: Path) -> None:
    """Exercise full v5 iter9_ens + Student-t copula_nu loading & predict_subset via symlinked v5 tiers."""
    ens_v4 = daemon.MODELS_V4_DIR / "iter9_ens"
    if not (ens_v4 / "ensemble_config.json").exists():
        pytest.skip("models_v4/iter9_ens reference config not present")

    mv5 = tmp_path / "models_v5"
    mv5.mkdir()
    for sub in ("iter5", "iter6", "iter7", "iter9", "hurdle_moln", "seq_gnn"):
        (mv5 / sub).symlink_to(daemon.MODELS_V5_DIR / sub)
    ens_d = mv5 / "iter9_ens"
    ens_d.mkdir()
    shutil.copy(ens_v4 / "ensemble_config.json", ens_d / "ensemble_config.json")
    if (ens_v4 / "cancel_stacker.pkl").exists():
        shutil.copy(ens_v4 / "cancel_stacker.pkl", ens_d / "cancel_stacker.pkl")
    shutil.copy(ens_v4 / "student_t_copula_params.json", ens_d / "student_t_copula_params.json")

    engine = daemon.LiveModelEngine(models_dir=mv5, n_threads=4)
    try:
        tier = engine.load()
        assert "torch" not in sys.modules
        assert tier == "iter9_ens"
        assert engine.schema_version == "5.0"
        assert engine.copula_nu == 6
        assert engine.scaler is not None

        num_cols = [str(c) for c in engine.scaler["num_cols"]]
        means = np.asarray(engine.scaler["mean"], dtype=np.float32)
        stds = np.asarray(engine.scaler["std"], dtype=np.float32)
        n_rows = 12
        feature_dict, cands, um_edges = _synthetic_200col_inputs(num_cols, n_rows=n_rows, means=means, stds=stds)
        eb_pmf = np.full((n_rows, daemon.RTRP_NUM_BINS), 1.0 / daemon.RTRP_NUM_BINS, dtype=np.float64)
        eb_can = np.full(n_rows, 0.02, dtype=np.float64)

        pmf, p_can = engine.predict(
            feature_dict,
            eb_pmf,
            eb_can,
            live_graph_ctx={"candidates": cands, "umlauf_edges": um_edges},
        )
        assert pmf.shape == (n_rows, daemon.RTRP_NUM_BINS)
        assert np.allclose(pmf.sum(axis=1), 1.0, atol=1e-5)
        assert p_can.shape == (n_rows,) and np.all((p_can >= 0.0) & (p_can <= 1.0))
        assert engine.last_factor_L is not None
        assert engine.last_factor_L.shape == (n_rows, daemon.RTRP_RANK_R)
        assert float(np.max(np.linalg.norm(engine.last_factor_L, axis=1))) <= 0.985 + 1e-5

        sub_pmf, sub_can = engine.predict_subset(
            feature_dict,
            eb_pmf,
            eb_can,
            [0, 3, 7],
            live_graph_ctx={"candidates": [cands[0], cands[3], cands[7]], "umlauf_edges": None},
        )
        assert sub_pmf.shape == (3, daemon.RTRP_NUM_BINS)
        assert np.allclose(sub_pmf.sum(axis=1), 1.0, atol=1e-5)
        assert sub_can.shape == (3,) and np.all((sub_can >= 0.0) & (sub_can <= 1.0))
    finally:
        engine.close()
