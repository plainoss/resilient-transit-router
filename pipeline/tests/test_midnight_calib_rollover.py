"""Unit tests for pre-midnight `pending_calib_preds` settlement across 00:00 CET rollover."""

from __future__ import annotations

import io
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import rt_inference_daemon as daemon  # noqa: E402

BERLIN_TZ = ZoneInfo("Europe/Berlin")


def _pb_varint(v: int) -> bytes:
    v &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_field_bytes(fn: int, data: bytes) -> bytes:
    return _pb_varint((fn << 3) | 2) + _pb_varint(len(data)) + data


def _pb_field_varint(fn: int, v: int) -> bytes:
    return _pb_varint((fn << 3) | 0) + _pb_varint(v)


def _build_gtfs_rt_pb(
    feed_ts: int,
    trip_updates: list[tuple[str, str, list[tuple[int, str, int | None, int | None]]]],
) -> bytes:
    header = _pb_field_bytes(1, b"2.0") + _pb_field_varint(3, feed_ts)
    chunks = [_pb_field_bytes(1, header)]
    for idx, (tid, start_date, stops) in enumerate(trip_updates):
        td = _pb_field_bytes(1, tid.encode("utf-8")) + _pb_field_bytes(3, start_date.encode("utf-8"))
        tu = _pb_field_bytes(1, td)
        for seq, sid, arr_sec, dep_sec in stops:
            stu = _pb_field_varint(1, seq) + _pb_field_bytes(4, sid.encode("utf-8"))
            if arr_sec is not None:
                stu += _pb_field_bytes(2, _pb_field_varint(1, arr_sec))
            if dep_sec is not None:
                stu += _pb_field_bytes(3, _pb_field_varint(1, dep_sec))
            tu += _pb_field_bytes(2, stu)
        ent = _pb_field_bytes(1, f"e{idx}".encode("utf-8")) + _pb_field_bytes(3, tu)
        chunks.append(_pb_field_bytes(2, ent))
    return b"".join(chunks)


def _write_overnight_gtfs_zip(zip_path: Path) -> None:
    files = {
        "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\nDB,DB Fernverkehr AG,https://bahn.de,Europe/Berlin\n",
        "routes.txt": "route_id,agency_id,route_short_name,route_type\nR1,DB,ICE 101,101\n",
        "calendar.txt": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nALL,1,1,1,1,1,1,1,20261201,20261231\n",
        "stops.txt": (
            "stop_id,stop_name,stop_lat,stop_lon,parent_station\n"
            "SA,Alpha Hbf,50.107,8.663,\n"
            "SB,Beta Hbf,50.600,8.700,\n"
            "SC,Gamma Hbf,51.200,8.900,\n"
        ),
        "trips.txt": (
            "route_id,service_id,trip_id\n"
            "R1,ALL,T_OVERNIGHT\n"
            "R1,ALL,T_EARLY_D\n"
        ),
        "stop_times.txt": (
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "T_OVERNIGHT,23:10:00,23:12:00,SA,1\n"
            "T_OVERNIGHT,23:45:00,23:47:00,SB,2\n"
            "T_OVERNIGHT,24:10:00,24:12:00,SC,3\n"
            "T_EARLY_D,00:15:00,00:17:00,SA,1\n"
            "T_EARLY_D,00:35:00,00:37:00,SB,2\n"
        ),
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, txt in files.items():
            zf.writestr(name, txt)
    zip_path.write_bytes(buf.getvalue())


def test_pending_calib_preds_settle_across_midnight_rollover(tmp_path: Path) -> None:
    """Pre-midnight predictions for overnight D-1 and +1 early-D trips settle cleanly past 00:05 CET."""
    gtfs_dir = tmp_path / "gtfs"
    gtfs_dir.mkdir()
    _write_overnight_gtfs_zip(gtfs_dir / "fv_free.zip")

    rt_path = tmp_path / "rt.pb"
    out_path = tmp_path / "snap.rtrp"
    ring_path = tmp_path / "ring.sqlite"

    gtfs_cache = daemon.GtfsDayCache(gtfs_dir=gtfs_dir)
    ref_stores = daemon.ReferenceStores(
        eb_path=tmp_path / "no_eb.json",
        topo_path=tmp_path / "no_topo.parquet",
        manifest_path=tmp_path / "no_manifest.json",
        owner_line_path=tmp_path / "no_owner.parquet",
    )
    model_engine = daemon.LiveModelEngine(models_dir=tmp_path / "no_models", n_threads=1)
    ring_buf = daemon.RollingAnomalyRingBuffer(ring_path)
    state = daemon.DaemonState(ring_buffer=ring_buf)

    try:
        # 1. Tick at 2026-12-16 23:18 CET: records pending predictions for:
        #    - T_OVERNIGHT stop pos=1 (23:45 -> h=27m) & pos=2 (00:10 -> h=52m) under 2026-12-16|fv:T_OVERNIGHT|*
        #    - T_EARLY_D+1 stop pos=0 (00:15 -> h=57m) & pos=1 (00:35 -> h=77m) under 2026-12-16|fv:T_EARLY_D+1|*
        dt_2318 = datetime(2026, 12, 16, 23, 18, 0, tzinfo=BERLIN_TZ).astimezone(timezone.utc)
        rt_path.write_bytes(_build_gtfs_rt_pb(int(dt_2318.timestamp()), []))
        daemon.run_inference_cycle(
            out_path=out_path,
            gtfs_cache=gtfs_cache,
            ref_stores=ref_stores,
            model_engine=model_engine,
            state=state,
            gtfs_rt_path=rt_path,
            reload_url="",
            now_utc=dt_2318,
            refresh_gtfs_rt=False,
            fetch_weather=False,
            enable_db_fchg=False,
            enable_strecken_info=False,
            enable_openboards=False,
            enable_online_calib=True,
        )

        key_d1_b = "2026-12-16|fv:T_OVERNIGHT|1"
        key_d1_c = "2026-12-16|fv:T_OVERNIGHT|2"
        key_plus1_b = "2026-12-16|fv:T_EARLY_D+1|1"
        assert key_d1_b in ring_buf.pending_calib
        assert key_d1_c in ring_buf.pending_calib
        assert key_plus1_b in ring_buf.pending_calib

        # Plant a same-day D (2026-12-17) pending prediction with the SAME raw_trip_id (`T_OVERNIGHT`)
        # to prove D-1 GTFS-RT settlement does NOT collide with or pollute day-D keys.
        same_day_d_key = "2026-12-17|fv:T_OVERNIGHT|1"
        ring_buf.record_pending_calib_preds(
            [(same_day_d_key, int(dt_2318.timestamp()), int(dt_2318.timestamp()) + 86400, "FV", 60.0, 1.0, 5.0, [1.0] + [0.0] * 19)],
            now_ts=int(dt_2318.timestamp()),
        )

        # 2. Tick at 2026-12-17 00:05 CET:
        #    T_OVERNIGHT (start_date=20261216) arrived at SB (23:45 CET + 0m = 23:45 CET, 20m ago >= 15m settle lag),
        #    so `2026-12-16|fv:T_OVERNIGHT|1` must settle on this 00:05 CET rollover tick!
        dt_0005 = datetime(2026, 12, 17, 0, 5, 0, tzinfo=BERLIN_TZ).astimezone(timezone.utc)
        rt_path.write_bytes(
            _build_gtfs_rt_pb(
                int(dt_0005.timestamp()),
                [
                    ("T_OVERNIGHT", "20261216", [(1, "SA", 0, 0), (2, "SB", 0, 0), (3, "SC", 120, 120)]),
                    ("T_EARLY_D", "20261217", [(1, "SA", 0, 0), (2, "SB", 180, 180)]),
                ],
            )
        )
        res_0005 = daemon.run_inference_cycle(
            out_path=out_path,
            gtfs_cache=gtfs_cache,
            ref_stores=ref_stores,
            model_engine=model_engine,
            state=state,
            gtfs_rt_path=rt_path,
            reload_url="",
            now_utc=dt_0005,
            refresh_gtfs_rt=False,
            fetch_weather=False,
            enable_db_fchg=False,
            enable_strecken_info=False,
            enable_openboards=False,
            enable_online_calib=True,
        )
        assert res_0005["n_events"] > 0
        # No -1 trip IDs must ever leak into the RTRP snapshot
        snap_0005 = daemon.read_rtrp_snapshot(out_path)
        assert all(not tid.endswith("-1") for tid in snap_0005.trips)

        assert key_d1_b not in ring_buf.pending_calib, "D-1 pre-midnight arrival must settle past 00:05 CET"
        assert same_day_d_key in ring_buf.pending_calib, "Day-D key with same trip_id must NOT be settled by D-1 RT"
        assert key_d1_c in ring_buf.pending_calib, "00:12 CET arrival not yet 15m settled at 00:05 CET"

        # 3. Tick at 2026-12-17 00:58 CET:
        #    T_OVERNIGHT pos=2 arrived at 00:12 (+2m, 46m ago) and T_EARLY_D pos=1 arrived at 00:38 (+3m, 20m ago)
        dt_0058 = datetime(2026, 12, 17, 0, 58, 0, tzinfo=BERLIN_TZ).astimezone(timezone.utc)
        rt_path.write_bytes(
            _build_gtfs_rt_pb(
                int(dt_0058.timestamp()),
                [
                    ("T_OVERNIGHT", "20261216", [(1, "SA", 0, 0), (2, "SB", 0, 0), (3, "SC", 120, 120)]),
                    ("T_EARLY_D", "20261217", [(1, "SA", 0, 0), (2, "SB", 180, 180)]),
                ],
            )
        )
        daemon.run_inference_cycle(
            out_path=out_path,
            gtfs_cache=gtfs_cache,
            ref_stores=ref_stores,
            model_engine=model_engine,
            state=state,
            gtfs_rt_path=rt_path,
            reload_url="",
            now_utc=dt_0058,
            refresh_gtfs_rt=False,
            fetch_weather=False,
            enable_db_fchg=False,
            enable_strecken_info=False,
            enable_openboards=False,
            enable_online_calib=True,
        )

        assert key_d1_c not in ring_buf.pending_calib, "D-1 past-midnight stop SC must settle cleanly on day D"
        assert key_plus1_b not in ring_buf.pending_calib, "D-1 +1 early-morning prediction must settle on day D"
        assert same_day_d_key in ring_buf.pending_calib, "Day-D same-trip key still untouched by D-1 update"

        # Verify pred_calib_hourly persisted in SQLite across D-1 (23:00) and D (00:00) epochs
        cur = ring_buf._conn.cursor()  # type: ignore[union-attr]
        rows = cur.execute("SELECT hour_epoch, regime, n_settled, sum_err FROM pred_calib_hourly ORDER BY hour_epoch").fetchall()
        total_settled = sum(int(r[2]) for r in rows)
        assert total_settled >= 3, f"Expected >= 3 settled calib obs across midnight, got {rows}"

        hr_23 = int(datetime(2026, 12, 16, 23, 0, 0, tzinfo=BERLIN_TZ).astimezone(timezone.utc).timestamp() // 3600)
        hr_00 = int(datetime(2026, 12, 17, 0, 0, 0, tzinfo=BERLIN_TZ).astimezone(timezone.utc).timestamp() // 3600)
        epochs_seen = {int(r[0]) for r in rows}
        assert hr_23 in epochs_seen and hr_00 in epochs_seen, f"Expected both {hr_23} and {hr_00} in {epochs_seen}"
    finally:
        ring_buf.close()
        model_engine.close()


def test_prev_day_gtfs_rt_does_not_leak_into_same_day_trip(tmp_path: Path) -> None:
    """At 00:05 CET, a D-1 GTFS-RT update (start_date=D-1) must NEVER taint a day-D trip with the same raw_trip_id."""
    gtfs_dir = tmp_path / "gtfs"
    gtfs_dir.mkdir()
    _write_overnight_gtfs_zip(gtfs_dir / "fv_free.zip")

    rt_path = tmp_path / "rt.pb"
    out_path = tmp_path / "snap.rtrp"
    gtfs_cache = daemon.GtfsDayCache(gtfs_dir=gtfs_dir)
    ref_stores = daemon.ReferenceStores(
        eb_path=tmp_path / "no_eb.json",
        topo_path=tmp_path / "no_topo.parquet",
        manifest_path=tmp_path / "no_manifest.json",
        owner_line_path=tmp_path / "no_owner.parquet",
    )
    model_engine = daemon.LiveModelEngine(models_dir=tmp_path / "no_models", n_threads=1)
    state = daemon.DaemonState(ring_buffer=None)
    try:
        dt_0005 = datetime(2026, 12, 17, 0, 5, 0, tzinfo=BERLIN_TZ).astimezone(timezone.utc)
        # Only yesterday's (20261216) T_EARLY_D is in GTFS-RT with +25m delay; today's (20261217) is absent.
        rt_path.write_bytes(
            _build_gtfs_rt_pb(
                int(dt_0005.timestamp()),
                [
                    ("T_EARLY_D", "20261216", [(1, "SA", 1500, 1500), (2, "SB", 1500, 1500)]),
                ],
            )
        )
        daemon.run_inference_cycle(
            out_path=out_path,
            gtfs_cache=gtfs_cache,
            ref_stores=ref_stores,
            model_engine=model_engine,
            state=state,
            gtfs_rt_path=rt_path,
            reload_url="",
            now_utc=dt_0005,
            refresh_gtfs_rt=False,
            fetch_weather=False,
            enable_db_fchg=False,
            enable_strecken_info=False,
            enable_openboards=False,
            enable_online_calib=False,
        )
        snap = daemon.read_rtrp_snapshot(out_path)
        assert "fv:T_EARLY_D" in snap.trips
        for ev in snap.trips["fv:T_EARLY_D"]:
            assert (ev.flags & daemon.FLAG_HAS_D_OBS) == 0, f"D-1 RT leaked onto day-D trip: {ev}"
            assert ev.d_obs_min == daemon.RTRP_D_OBS_MISSING
    finally:
        model_engine.close()
