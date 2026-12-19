"""Fast unit + integration tests for the live-audit and offline-replay pipeline."""

from __future__ import annotations

import io
import json
import sqlite3
import sys
import tarfile
import zipfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from typing import Any
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import live_audit_collector as collector  # noqa: E402
import live_audit_gt as gt  # noqa: E402
import live_audit_report as report  # noqa: E402
import live_audit_schema as schema  # noqa: E402
import offline_2025_engine_replay as replay_2025  # noqa: E402
import offline_frame_replay as frame_replay  # noqa: E402

BERLIN_TZ = ZoneInfo("Europe/Berlin")


def _write_test_gtfs_zip(
    zip_path: Path,
    *,
    stops_csv: str,
    routes_csv: str,
    calendar_csv: str,
    trips_csv: str,
    stop_times_csv: str,
) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "agency.txt",
            "agency_id,agency_name,agency_url,agency_timezone\n"
            "DB,Deutsche Bahn,https://bahn.de,Europe/Berlin\n",
        )
        zf.writestr("stops.txt", stops_csv)
        zf.writestr("routes.txt", routes_csv)
        zf.writestr("calendar.txt", calendar_csv)
        zf.writestr("trips.txt", trips_csv)
        zf.writestr("stop_times.txt", stop_times_csv)
    zip_path.write_bytes(buf.getvalue())


# ---------------------------------------------------------------------------
# 1. live_audit_schema: WAL, content dedup, anomaly 6h cooldown & 3/24h cap
# ---------------------------------------------------------------------------


def test_schema_wal_content_dedup_and_anomaly_cooldown(tmp_path: Path) -> None:
    db_path = tmp_path / "audit.sqlite"
    conn = schema.open_audit_db(db_path)
    try:
        jm = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert str(jm).lower() == "wal"
        assert int(fk) == 1

        run_id = schema.start_collector_run(
            conn,
            base_url="http://127.0.0.1:8080",
            engine_git_sha="abc1234",
            engine_build_id="build-1",
            started_ts=1700000000,
        )

        # Content dedup: same (feed_timestamp, pb_sha256, rtrp_snapshot_ts, rtrp_sha256)
        fid1, ins1 = schema.upsert_frame(
            conn,
            run_id=run_id,
            captured_ts=1700000010,
            service_date="2026-12-17",
            feed_timestamp=1700000005,
            pb_sha256="pbhash1",
            rtrp_snapshot_ts=None,
            rtrp_sha256=None,
            vault_bytes=1024,
        )
        fid2, ins2 = schema.upsert_frame(
            conn,
            run_id=run_id,
            captured_ts=1700000025,
            service_date="2026-12-17",
            feed_timestamp=1700000005,
            pb_sha256="pbhash1",
            rtrp_snapshot_ts=None,
            rtrp_sha256="",
            vault_bytes=1024,
            is_pinned=True,
            pin_reason="detector_hit",
        )
        assert ins1 is True
        assert ins2 is False
        assert fid2 == fid1
        fr = schema.get_frame(conn, fid1)
        assert fr is not None
        assert int(fr["is_pinned"]) == 1

        # Unique open anomaly fingerprint, 6h cooldown, max 3 exemplars / 24h
        fids = [fid1]
        for idx in range(2, 6):
            f_extra, _ = schema.upsert_frame(
                conn,
                run_id=run_id,
                captured_ts=1700000000 + idx * 100,
                service_date="2026-12-17",
                feed_timestamp=1700000000 + idx * 100,
                pb_sha256=f"pbhash{idx}",
                vault_bytes=512,
            )
            fids.append(f_extra)

        t0 = 1700000000
        r1 = schema.upsert_anomaly(
            conn,
            detector="gtfs_rt_engine_parity",
            root_cause_bucket="pb_vs_engine",
            train_cat="ICE",
            has_rtrp=False,
            frame_id=fids[0],
            observed_ts=t0,
            summary="first",
        )
        assert r1.is_new is True
        assert r1.cooldown_active is False
        assert r1.should_pin_exemplar is True
        assert r1.exemplar_count_24h == 1

        # Within 6h cooldown: same open anomaly updated, cooldown_active=True
        r2 = schema.upsert_anomaly(
            conn,
            detector="gtfs_rt_engine_parity",
            root_cause_bucket="pb_vs_engine",
            train_cat="ICE",
            has_rtrp=False,
            frame_id=fids[1],
            observed_ts=t0 + 1800,
            summary="second",
        )
        assert r2.anomaly_id == r1.anomaly_id
        assert r2.is_new is False
        assert r2.cooldown_active is True
        assert r2.should_pin_exemplar is True
        assert r2.occurrence_count == 2
        assert r2.exemplar_count_24h == 2

        # 3rd exemplar within 24h allowed, 4th blocked by 3/24h cap
        r3 = schema.upsert_anomaly(
            conn,
            detector="gtfs_rt_engine_parity",
            root_cause_bucket="pb_vs_engine",
            train_cat="ICE",
            has_rtrp=False,
            frame_id=fids[2],
            observed_ts=t0 + 3600,
        )
        assert r3.should_pin_exemplar is True
        assert r3.exemplar_count_24h == 3

        r4 = schema.upsert_anomaly(
            conn,
            detector="gtfs_rt_engine_parity",
            root_cause_bucket="pb_vs_engine",
            train_cat="ICE",
            has_rtrp=False,
            frame_id=fids[3],
            observed_ts=t0 + 7200,
        )
        assert r4.should_pin_exemplar is False
        assert r4.exemplar_count_24h == 3

        # Past 6h cooldown (t0 + 6h + 1s): cooldown expires, still 1 open incident
        r5 = schema.upsert_anomaly(
            conn,
            detector="gtfs_rt_engine_parity",
            root_cause_bucket="pb_vs_engine",
            train_cat="ICE",
            has_rtrp=False,
            frame_id=fids[3],
            observed_ts=t0 + 6 * 3600 + 10,
        )
        assert r5.anomaly_id == r1.anomaly_id
        assert r5.cooldown_active is False
        assert r5.should_pin_exemplar is False

        # Past 24h window: exemplar budget resets
        r6 = schema.upsert_anomaly(
            conn,
            detector="gtfs_rt_engine_parity",
            root_cause_bucket="pb_vs_engine",
            train_cat="ICE",
            has_rtrp=False,
            frame_id=fids[4],
            observed_ts=t0 + 24 * 3600 + 10,
        )
        assert r6.should_pin_exemplar is True
        assert r6.exemplar_count_24h == 1

        # Partial unique index prevents a second open incident with same fingerprint
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO anomalies (
                    fingerprint, detector, status, first_seen_ts, last_seen_ts
                ) VALUES (?, 'gtfs_rt_engine_parity', 'open', ?, ?)
                """,
                (r1.fingerprint, t0, t0),
            )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 2. StaticGtfsCache: 3-day window, ::zone stripping, sibling child IDs
# ---------------------------------------------------------------------------


def test_static_gtfs_cache_3day_zone_stripping_and_siblings(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _write_test_gtfs_zip(
        raw_dir / "fv_free.zip",
        stops_csv=(
            "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\n"
            "P_FFM,Frankfurt (Main) Hbf,50.107,8.663,1,\n"
            "C_FFM_7,Frankfurt (Main) Hbf Gl.7,50.107,8.663,0,P_FFM\n"
            "C_FFM_9,Frankfurt (Main) Hbf Gl.9,50.107,8.663,0,P_FFM\n"
            "P_BLN,Berlin Hbf,52.525,13.369,1,\n"
            "C_BLN_1,Berlin Hbf Gl.1,52.525,13.369,0,P_BLN\n"
        ),
        routes_csv="route_id,route_short_name,route_long_name\nR_ICE,ICE 504,\n",
        calendar_csv=(
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "S_ALL,1,1,1,1,1,1,1,20261215,20261220\n"
        ),
        trips_csv="route_id,service_id,trip_id\nR_ICE,S_ALL,T_101\n",
        stop_times_csv=(
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "T_101,08:00:00,08:05:00,C_FFM_7,1\n"
            "T_101,12:10:00,12:10:00,C_BLN_1,2\n"
        ),
    )
    _write_test_gtfs_zip(
        raw_dir / "rv_free.zip",
        stops_csv="stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\n",
        routes_csv="route_id,route_short_name,route_long_name\n",
        calendar_csv="service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n",
        trips_csv="route_id,service_id,trip_id\n",
        stop_times_csv="trip_id,arrival_time,departure_time,stop_id,stop_sequence\n",
    )

    cache = gt.StaticGtfsCache(raw_dir, anchor_date="2026-12-17")
    assert set(cache._days.keys()) == {"2026-12-16", "2026-12-17", "2026-12-18"}

    base, zone = gt.strip_zone_suffix("P_FFM::tief")
    assert base == "P_FFM"
    assert zone == "tief"
    assert cache.get_parent_sid("C_FFM_9::main") == "P_FFM"

    # Resolve leg using ::zone-suffixed IDs and sibling child ID
    leg = cache.resolve_leg(
        "fv:T_101",
        "C_FFM_9::main",
        "P_BLN::tief",
        dep_min=8 * 60 + 5,
        arr_min=12 * 60 + 10,
        service_date="2026-12-17",
    )
    assert leg is not None
    assert leg.board.pos == 0
    assert leg.board.gtfs_stop_sequence == 1
    assert leg.board.child_stop_id == "C_FFM_7"
    assert leg.board.parent_sid == "P_FFM"
    assert set(leg.board.sibling_child_ids) == {"P_FFM", "C_FFM_7", "C_FFM_9"}
    assert leg.alight.pos == 1
    assert leg.alight.gtfs_stop_sequence == 2
    assert leg.terminus_name == "Berlin Hbf Gl.1" or "Berlin Hbf" in leg.terminus_name
    assert leg.train_cat == "ICE"

    # Rolling window shifts and evicts old days when moving to 2026-12-19
    win = cache.ensure_window("2026-12-19")
    assert win == ("2026-12-18", "2026-12-19", "2026-12-20")
    assert set(cache._days.keys()) == {"2026-12-18", "2026-12-19", "2026-12-20"}


# ---------------------------------------------------------------------------
# 3. Pure-Python GTFS-RT PB encoder & decoder
# ---------------------------------------------------------------------------


def test_pure_python_pb_decoder_delay_time_signed_clamped_and_flags() -> None:
    svc_date = "2026-12-17"
    # Trip 1: explicit negative dep delay (-120s = -2m) + time fallback arr (+480s = +8m)
    sched_arr_epoch = int(datetime(2026, 12, 17, 10, 0, tzinfo=BERLIN_TZ).timestamp())
    pb_bytes = replay_2025.encode_gtfs_rt_pb(
        feed_timestamp=sched_arr_epoch - 600,
        trip_updates=[
            {
                "trip_id": "T1",
                "start_date": "20261217",
                "stops": [
                    {
                        "stop_sequence": 1,
                        "stop_id": "S_A",
                        "departure": {"delay": -120},
                    },
                    {
                        "stop_sequence": 2,
                        "stop_id": "S_B",
                        "arrival": {"time": sched_arr_epoch + 480},
                    },
                ],
            },
            {
                "trip_id": "T_CANCELED",
                "start_date": "20261217",
                "canceled": True,
                "stops": [
                    {"stop_sequence": 1, "stop_id": "S_A", "skipped": True},
                    {"stop_sequence": 2, "stop_id": "S_B", "skipped": True},
                ],
            },
            {
                "trip_id": "T_SKIP",
                "start_date": "20261217",
                "stops": [
                    {"stop_sequence": 1, "stop_id": "S_A", "departure": {"delay": 60}},
                    {"stop_sequence": 2, "stop_id": "S_B", "skipped": True},
                ],
            },
        ],
    )
    feed = gt.decode_raw_gtfs_rt_pb(pb_bytes)
    assert feed.total_entities == 3
    assert feed.canceled_trips == 1
    assert feed.skipped_stops == 3

    t1 = gt.resolve_leg_pb_truth(
        feed,
        raw_trip_id="T1",
        service_date=svc_date,
        sched_dep_min=9 * 60,
        sched_arr_min=10 * 60,
        board_gtfs_seq=1,
        alight_gtfs_seq=2,
    )
    assert t1.matched_trip_update is True
    assert t1.signed_dep_delay_min == pytest.approx(-2.0)
    assert t1.clamped_dep_delay_min == pytest.approx(0.0)
    assert t1.signed_arr_delay_min == pytest.approx(8.0)
    assert t1.clamped_arr_delay_min == pytest.approx(8.0)
    assert t1.trip_canceled is False

    tc = gt.resolve_leg_pb_truth(
        feed,
        raw_trip_id="T_CANCELED",
        service_date=svc_date,
        sched_dep_min=9 * 60,
        sched_arr_min=10 * 60,
        board_gtfs_seq=1,
        alight_gtfs_seq=2,
    )
    assert tc.trip_canceled is True
    assert tc.all_stops_skipped is True
    assert tc.board_stop_skipped is True
    assert tc.alight_stop_skipped is True

    ts = gt.resolve_leg_pb_truth(
        feed,
        raw_trip_id="T_SKIP",
        service_date=svc_date,
        sched_dep_min=9 * 60,
        sched_arr_min=10 * 60,
        board_gtfs_seq=1,
        alight_gtfs_seq=2,
    )
    assert ts.trip_canceled is False
    assert ts.all_stops_skipped is False
    assert ts.board_stop_skipped is False
    assert ts.alight_stop_skipped is True


# ---------------------------------------------------------------------------
# 4. OpenBoardsAuditClient: POST /arrivals & /departures, 8098xxx, Takt, RB, token bucket
# ---------------------------------------------------------------------------


def test_openboards_client_tief_takt_private_rb_ambiguous_and_rate_limiter(tmp_path: Path) -> None:
    # 1. Token bucket enforces <= 50 req/min with burst <= 6
    limiter = gt.TokenBucketRateLimiter(rate_per_min=50.0, capacity=6.0)
    assert [limiter.acquire(1.0, blocking=False) for _ in range(6)] == [True] * 6
    assert limiter.acquire(1.0, blocking=False) is False

    # 2. StationEvaIndex resolves all 8 8098xxx Tief EVAs when zone/name indicates Tief
    eva_idx = gt.StationEvaIndex(stations_csv_path=tmp_path / "missing.csv")
    evas_ffm_tief = eva_idx.resolve_evas("FFM::tief", name="Frankfurt (Main) Hbf (tief)")
    assert evas_ffm_tief[0] == "8098105"
    evas_bln_tief = eva_idx.resolve_evas("BLN::tief", name="Berlin Hbf (tief)")
    assert evas_bln_tief[0] == "8098160"

    # 3. Mock OpenBoards HTTP server verifying POST /arrivals & /departures
    captured_requests: list[tuple[str, dict[str, Any]]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_requests.append((self.path, body))
            if self.path.endswith("/departures"):
                resp = {
                    "stopPlaces": [
                        {"evaNumber": "08000105", "localizedNames": [{"language": "deu", "name": "Frankfurt (Main) Hbf"}]},
                        {"evaNumber": "08000207", "localizedNames": [{"language": "deu", "name": "Köln Hbf"}]},
                        {"evaNumber": "08000152", "localizedNames": [{"language": "deu", "name": "Hannover Hbf"}]},
                    ],
                    "departures": [
                        # Takt collision at 10:00 (two RB trains from FFM: RB 41 -> Köln vs HLB RB12 -> Hannover)
                        {
                            "evaNumber": "08000105",
                            "timeSchedule": "2026-12-17T10:00:00+01:00",
                            "time": "2026-12-17T10:07:00+01:00",
                            "transport": {
                                "category": "HLB",
                                "line": {"name": "HLB 12"},
                                "direction": {"stopPlaces": [{"evaNumber": "08000152"}]},
                            },
                            "journeyInfo": {"destination": {"evaNumber": "08000152"}},
                        },
                        {
                            "evaNumber": "08000105",
                            "timeSchedule": "2026-12-17T10:00:00+01:00",
                            "time": "2026-12-17T10:02:00+01:00",
                            "transport": {
                                "category": "RB",
                                "line": {"name": "RB 41"},
                                "direction": {"stopPlaces": [{"evaNumber": "08000207"}]},
                            },
                            "journeyInfo": {"destination": {"evaNumber": "08000207"}},
                        },
                        # True ambiguous pair (identical cat + line + terminus)
                        {
                            "evaNumber": "08000105",
                            "timeSchedule": "2026-12-17T11:00:00+01:00",
                            "time": "2026-12-17T11:04:00+01:00",
                            "transport": {"category": "ICE", "line": {"name": "ICE 100"}},
                            "journeyInfo": {"destination": {"evaNumber": "08000207"}},
                        },
                        {
                            "evaNumber": "08000105",
                            "timeSchedule": "2026-12-17T11:00:00+01:00",
                            "time": "2026-12-17T11:09:00+01:00",
                            "transport": {"category": "ICE", "line": {"name": "ICE 100"}},
                            "journeyInfo": {"destination": {"evaNumber": "08000207"}},
                        },
                    ],
                }
            else:
                resp = {
                    "stopPlaces": [{"evaNumber": "08000207", "localizedNames": [{"language": "deu", "name": "Köln Hbf"}]}],
                    "arrivals": [
                        {
                            "evaNumber": "08000207",
                            "timeSchedule": "2026-12-17T11:30:00+01:00",
                            "time": "2026-12-17T11:35:00+01:00",
                            "transport": {"category": "ICE", "line": {"name": "ICE 504"}},
                        }
                    ],
                }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    th = Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        env_file = tmp_path / ".env"
        env_file.write_text("DB_OPENBOARDS_CLIENT_ID=cid\nDB_OPENBOARDS_API_KEY=secret\n", encoding="utf-8")
        client = gt.OpenBoardsAuditClient(
            base_url=f"http://127.0.0.1:{srv.server_port}",
            env_path=env_file,
            station_index=eva_idx,
        )
        res = client.poll_boards(["8000105", "8000207"], now_ts=1765962000)
        assert res["requests"] == 2
        assert {p for p, _ in captured_requests} == {"/arrivals", "/departures"}
        for _, body in captured_requests:
            assert body["stopPlaceOrStation"]["evaNumbers"] == ["8000105", "8000207"]
            assert body["stopPlaceOrStation"]["boardConfigurations"] == ["NONE"]

        # Private regional operator HLB maps to RB secondary key and disambiguates via stopPlaces terminus
        r_hlb = client.lookup(
            evas=["8000105"],
            board="departures",
            service_date="2026-12-17",
            cat="RB",
            sched_min=10 * 60,
            route_short="RB 12",
            terminus_name="Hannover Hbf",
        )
        assert r_hlb.status == "disambiguated"
        assert r_hlb.update is not None
        assert r_hlb.update.delay_min == pytest.approx(7.0)

        # Looking up with private cat="HLB" also matches via RB secondary key
        r_priv = client.lookup(
            evas=["8000105"],
            board="departures",
            service_date="2026-12-17",
            cat="HLB",
            sched_min=10 * 60,
            route_short="HLB 12",
            terminus_name="Hannover Hbf",
        )
        assert r_priv.status == "unique"
        assert r_priv.update is not None
        assert r_priv.update.delay_min == pytest.approx(7.0)

        # Ambiguous Takt returns status="ambiguous" and update=None
        r_amb = client.lookup(
            evas=["8000105"],
            board="departures",
            service_date="2026-12-17",
            cat="ICE",
            sched_min=11 * 60,
            route_short="ICE 100",
            terminus_name="Köln Hbf",
        )
        assert r_amb.status == "ambiguous"
        assert r_amb.update is None

        # Unique arrival
        r_arr = client.lookup(
            evas=["8000207"],
            board="arrivals",
            service_date="2026-12-17",
            cat="ICE",
            sched_min=11 * 60 + 30,
        )
        assert r_arr.status == "unique"
        assert r_arr.update is not None
        assert r_arr.update.delay_min == pytest.approx(5.0)
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 5. offline_2025_engine_replay: truncated tar no-op + synthetic parquet->GTFS+.pb
# ---------------------------------------------------------------------------


def test_offline_2025_truncated_tar_noop_and_synthetic_compilation(tmp_path: Path) -> None:
    # 1. Truncated tar produces clean exit-0 status="incomplete_archive"
    tar_path = tmp_path / "truncated_2025.tar"
    inner_bytes = b"PAR1" + b"\x00" * 4096
    with tarfile.open(tar_path, "w") as tf:
        info = tarfile.TarInfo("2025-01-06.parquet")
        info.size = len(inner_bytes)
        tf.addfile(info, io.BytesIO(inner_bytes))
    raw_tar = tar_path.read_bytes()
    tar_path.write_bytes(raw_tar[: len(raw_tar) // 2])

    inspected = replay_2025.inspect_tar_archive(tar_path)
    assert inspected["status"] == "incomplete_archive"
    rc = replay_2025.main(["--tar-path", str(tar_path)])
    assert rc == 0

    # 2. Synthetic 16-column parquet -> GTFS zips + causal 2-min .pb frame
    t_sched_0 = datetime(2025, 1, 6, 8, 0, tzinfo=BERLIN_TZ).astimezone(timezone.utc)
    t_sched_1 = datetime(2025, 1, 6, 9, 0, tzinfo=BERLIN_TZ).astimezone(timezone.utc)
    t_upd_early = datetime(2025, 1, 6, 7, 30, tzinfo=BERLIN_TZ).astimezone(timezone.utc)
    t_upd_late = datetime(2025, 1, 6, 9, 10, tzinfo=BERLIN_TZ).astimezone(timezone.utc)

    table = pa.table(
        {
            "trip_id": pa.array([1001, 1001, 1001, 2002, 2002], type=pa.int64()),
            "stop_id": pa.array([8000105, 8000207, 8000207, 8000207, 8000105], type=pa.int64()),
            "stop_sequence": pa.array([1, 2, 2, 1, 2], type=pa.uint16()),
            "time_schedule": pa.array(
                [t_sched_0, t_sched_1, t_sched_1, t_sched_0, t_sched_1],
                type=pa.timestamp("us", tz="UTC"),
            ),
            "time_real": pa.array(
                [
                    t_sched_0,
                    datetime(2025, 1, 6, 9, 5, tzinfo=BERLIN_TZ).astimezone(timezone.utc),
                    datetime(2025, 1, 6, 9, 12, tzinfo=BERLIN_TZ).astimezone(timezone.utc),
                    t_sched_0,
                    t_sched_1,
                ],
                type=pa.timestamp("us", tz="UTC"),
            ),
            "update_timestamp": pa.array(
                [t_upd_early, t_upd_early, t_upd_late, t_upd_early, t_upd_late],
                type=pa.timestamp("us", tz="UTC"),
            ),
            "is_cancelled": pa.array([False, False, False, False, True], type=pa.bool_()),
            "is_final": pa.array([True, False, True, True, True], type=pa.bool_()),
            "is_arrival": pa.array([False, True, True, False, True], type=pa.bool_()),
            "is_regional": pa.array([False, False, False, True, True], type=pa.bool_()),
            "category": pa.array(["ICE", "ICE", "ICE", "RE", "RE"], type=pa.string()),
            "number": pa.array(["504", "504", "504", "4010", "4010"], type=pa.string()),
            "line": pa.array(["", "", "", "40", "40"], type=pa.string()),
            "lat": pa.array([50.107, 50.943, 50.943, 50.943, 50.107], type=pa.float64()),
            "lon": pa.array([8.663, 6.958, 6.958, 6.958, 8.663], type=pa.float64()),
            "delay": pa.array([0, 300, 720, 0, 0], type=pa.int32()),
        }
    )
    pq_path = tmp_path / "2025-01-06.parquet"
    pq.write_table(table, pq_path)

    compiled = replay_2025.compile_parquet_to_gtfs_and_gt(
        pq_path, tmp_path / "gtfs_out", service_date="2025-01-06"
    )
    assert compiled.n_fv_trips == 1
    assert compiled.n_rv_trips == 1
    assert compiled.fv_zip.exists()
    assert compiled.rv_zip.exists()
    assert compiled.ground_truth_by_seq[("1001", 2, True)]["delay_min"] == pytest.approx(12.0)
    assert compiled.ground_truth_by_seq[("2002", 2, True)]["is_cancelled"] is True

    # Causal .pb frame at 07:45 must include +5m (300s) for trip 1001 stop 2, NOT future +12m!
    frame_ts = int(datetime(2025, 1, 6, 7, 45, tzinfo=BERLIN_TZ).timestamp())
    frames = replay_2025.compile_2min_frames(
        pq_path, tmp_path / "frames", "2025-01-06", timestamps=[frame_ts]
    )
    assert len(frames) == 1
    decoded = gt.decode_raw_gtfs_rt_pb(frames[0]["pb_path"].read_bytes())
    assert decoded.timestamp == frame_ts
    truth_1001 = gt.resolve_leg_pb_truth(
        decoded,
        raw_trip_id="1001",
        service_date="2025-01-06",
        sched_dep_min=8 * 60,
        sched_arr_min=9 * 60,
        board_gtfs_seq=1,
        alight_gtfs_seq=2,
    )
    assert truth_1001.signed_arr_delay_min == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# 6. offline_frame_replay: diffing + zlib roundtrip
# ---------------------------------------------------------------------------


def test_offline_frame_replay_diffing_and_zlib_roundtrip(tmp_path: Path) -> None:
    payload = b"\x08\x01\x12\x04test" * 100
    compressed = frame_replay.compress_zlib_bytes(payload)
    zpath = tmp_path / "frame_1.pb.zlib"
    zpath.write_bytes(compressed)
    out = frame_replay.materialize_vault_file(zpath, tmp_path / "out.pb")
    assert out.read_bytes() == payload

    before = {
        "query_ms": 12.3,
        "best_tradeoff_id": "it_0",
        "itineraries": [{"id": "it_0", "score": 100.0, "metrics": {"p90_arr_min": 600.0000001}}],
    }
    after_equal = {
        "query_ms": 87.9,
        "best_tradeoff_id": "it_0",
        "itineraries": [{"id": "it_0", "score": 100.0, "metrics": {"p90_arr_min": 600.0000002}}],
    }
    assert frame_replay.compute_structured_diff(before, after_equal, tol=1e-6) == []

    after_diff = {
        "query_ms": 5.0,
        "best_tradeoff_id": "it_1",
        "itineraries": [{"id": "it_0", "score": 105.0, "metrics": {"p90_arr_min": 600.0}}],
    }
    diffs = frame_replay.compute_structured_diff(before, after_diff, tol=1e-6)
    paths = {d["path"] for d in diffs}
    assert "$.best_tradeoff_id" in paths
    assert "$.itineraries[0].score" in paths
    assert "$.query_ms" not in paths


# ---------------------------------------------------------------------------
# 7. All 15 Layer-1 detectors
# ---------------------------------------------------------------------------


def test_all_layer1_detectors() -> None:
    # 1. gtfs_rt_engine_parity
    d1 = collector.detect_gtfs_rt_engine_parity(
        frame_meta={},
        leg_row={
            "train_cat": "ICE",
            "has_rtrp": False,
            "query_id": "q1",
            "trip_id": "fv:T1",
            "raw_pb_trip_canceled": False,
            "eng_live_canceled": False,
            "raw_pb_clamped_arr_delay_min": 14.0,
            "eng_live_arr_delay_min": 2.0,
        },
    )
    assert [a.detector for a in d1] == ["gtfs_rt_engine_parity"]

    # 2. cancel_skip_blindness (including fallback_legs & origin_cancel_fallbacks)
    pb_feed = gt.decode_raw_gtfs_rt_pb(
        replay_2025.encode_gtfs_rt_pb(
            1765960000,
            [{"trip_id": "FB_CAN", "start_date": "20261217", "canceled": True, "stops": []}],
        )
    )
    d2 = collector.detect_cancel_skip_blindness(
        leg_row={
            "train_cat": "RE",
            "has_rtrp": False,
            "query_id": "q1",
            "trip_id": "rv:T2",
            "eng_live_canceled": False,
            "raw_pb_board_stop_skipped": True,
        },
        itinerary={
            "transfer_nodes": [
                {"fallbacks": [{"next_trip_id": "fv:FB_CAN", "fallback_legs": [{"trip_id": "fv:FB_CAN"}]}]}
            ],
            "origin_cancel_fallbacks": [{"next_trip_id": "fv:FB_CAN", "fallback_legs": [{"trip_id": "fv:FB_CAN"}]}],
        },
        pb_feed=pb_feed,
        service_date="2026-12-17",
        query_id="q1",
    )
    assert len(d2) == 3
    assert all(a.detector == "cancel_skip_blindness" for a in d2)

    # 3. gtfs_rt_vs_openboards_gap (fires on unique <= 120s, suppressed on >120s or ambiguous)
    d3_hit = collector.detect_gtfs_rt_vs_openboards_gap(
        {
            "train_cat": "ICE",
            "has_rtrp": False,
            "query_id": "q1",
            "trip_id": "fv:T1",
            "ob_updated_ts": 1765960050,
            "ob_dep_match_status": "unique",
            "ob_dep_canceled": True,
            "ob_arr_match_status": "ambiguous",
            "ob_arr_canceled": True,
            "raw_pb_trip_canceled": False,
        },
        pb_timestamp=1765960000,
    )
    assert [a.root_cause_bucket for a in d3_hit] == ["ob_dep_cancel_pb_missing"]
    assert (
        collector.detect_gtfs_rt_vs_openboards_gap(
            {
                "ob_updated_ts": 1765960500,
                "ob_dep_match_status": "unique",
                "ob_dep_canceled": True,
                "raw_pb_trip_canceled": False,
            },
            pb_timestamp=1765960000,
        )
        == []
    )

    # 4. route_vs_trip_consistency (suppressed on frame_split=1)
    d4 = collector.detect_route_vs_trip_consistency(
        {
            "train_cat": "IC",
            "has_rtrp": True,
            "query_id": "q1",
            "trip_id": "fv:T4",
            "eng_live_canceled": False,
            "trip_api_canceled": True,
            "eng_live_arr_delay_min": 5.0,
            "trip_api_arr_delay_min": 5.0,
        },
        frame_split=0,
    )
    assert [a.detector for a in d4] == ["route_vs_trip_consistency"]
    assert (
        collector.detect_route_vs_trip_consistency(
            {"eng_live_canceled": False, "trip_api_canceled": True},
            frame_split=1,
        )
        == []
    )

    # 5. rtrp_live_divergence
    rtrp_ev = collector.RtrpEventInfo(
        stop_seq=2,
        d_obs_min=0,
        p_cancel=0.0,
        is_canceled=False,
        is_telemetry_missing=False,
        expected_delay_min=1.0,
    )
    d5 = collector.detect_rtrp_live_divergence(
        {
            "train_cat": "ICE",
            "has_rtrp": True,
            "query_id": "q1",
            "trip_id": "fv:T5",
            "raw_pb_clamped_arr_delay_min": 12.0,
            "raw_pb_trip_canceled": False,
            "est_arr_delay_min": 1.0,
        },
        rtrp_ev=rtrp_ev,
    )
    assert [a.detector for a in d5] == ["rtrp_live_divergence"]

    # 6. rtrp_cap_saturation (75k legacy cap and 150k bumped cap + leg coverage; [75001..149999] must NOT fire)
    d6 = collector.detect_rtrp_cap_saturation({"rtrp_n_events": 75000, "rtrp_leg_coverage_pct": 55.0})
    assert [a.root_cause_bucket for a in d6] == ["cap_75k_low_coverage"]
    assert collector.detect_rtrp_cap_saturation({"rtrp_n_events": 85000, "rtrp_leg_coverage_pct": 90.0}) == []
    d6_150 = collector.detect_rtrp_cap_saturation({"rtrp_n_events": 150000, "rtrp_leg_coverage_pct": 85.0})
    assert [a.root_cause_bucket for a in d6_150] == ["cap_150k_saturated"]

    # Downward PB recovery must still catch stale high RTRP (est=24 vs pb=5, d_obs=25),
    # while properly shifted downward estimate (est=6) is suppressed.
    d5_down_stale = collector.detect_rtrp_live_divergence(
        {
            "train_cat": "ICE",
            "has_rtrp": True,
            "query_id": "q1",
            "trip_id": "fv:T5D",
            "raw_pb_clamped_arr_delay_min": 5.0,
            "raw_pb_trip_canceled": False,
            "est_arr_delay_min": 24.0,
        },
        rtrp_ev=collector.RtrpEventInfo(
            stop_seq=3,
            d_obs_min=25,
            p_cancel=0.01,
            is_canceled=False,
            is_telemetry_missing=False,
            expected_delay_min=24.0,
        ),
    )
    assert [a.root_cause_bucket for a in d5_down_stale] == ["rtrp_stale_override"]
    assert (
        collector.detect_rtrp_live_divergence(
            {
                "train_cat": "ICE",
                "has_rtrp": True,
                "query_id": "q1",
                "trip_id": "fv:T5D",
                "raw_pb_clamped_arr_delay_min": 5.0,
                "raw_pb_trip_canceled": False,
                "est_arr_delay_min": 6.0,
            },
            rtrp_ev=collector.RtrpEventInfo(
                stop_seq=3,
                d_obs_min=25,
                p_cancel=0.01,
                is_canceled=False,
                is_telemetry_missing=False,
                expected_delay_min=24.0,
            ),
        )
        == []
    )

    # 7. rtrp_staleness
    d7 = collector.detect_rtrp_staleness(
        {"rtrp_loaded": True, "rtrp_fresh": False, "rtrp_snapshot_ts": 1000, "live": {"feed_timestamp": 2100}},
        captured_ts=2100,
    )
    assert [a.detector for a in d7] == ["rtrp_staleness"]

    # 8 & 9. temporal_whiplash & rtrp_eviction_whiplash
    d89 = collector.detect_temporal_and_rtrp_whiplash(
        {"est_arr_delay_min": 2.0, "has_rtrp": True, "raw_pb_clamped_arr_delay_min": 2.0},
        {
            "train_cat": "ICE",
            "has_rtrp": False,
            "query_id": "q1",
            "trip_id": "fv:T8",
            "dep_min": 700,
            "est_arr_delay_min": 15.0,
            "raw_pb_clamped_arr_delay_min": 2.5,
        },
        now_min=650,
    )
    assert {a.detector for a in d89} == {"rtrp_eviction_whiplash", "temporal_whiplash"}

    # 10. post_passage_drift
    d10 = collector.detect_post_passage_drift(
        {"est_arr_delay_min": 5.0},
        {
            "train_cat": "ICE",
            "has_rtrp": False,
            "query_id": "q1",
            "trip_id": "fv:T10",
            "arr_min": 600,
            "est_arr_delay_min": 12.0,
            "raw_pb_clamped_arr_delay_min": 4.0,
        },
        now_min=615,
    )
    assert [a.detector for a in d10] == ["post_passage_drift"]

    # 11. broken_transfer_blindness
    d11 = collector.detect_broken_transfer_blindness(
        {"is_canceled": False, "transfer_nodes": [{"min_transfer_min": 5, "catch_prob": 0.9}], "metrics": {"prob_no_missed_transfer": 0.9}},
        [
            {"trip_id": "fv:L1", "train_cat": "ICE", "arr_min": 600, "raw_pb_clamped_arr_delay_min": 12.0},
            {"trip_id": "rv:L2", "train_cat": "RE", "dep_min": 610, "raw_pb_clamped_dep_delay_min": 0.0},
        ],
        query_id="q1",
    )
    assert [a.detector for a in d11] == ["broken_transfer_blindness"]

    # 12. metric_coherence (canceled contract + non-canceled quantile/PMF check)
    d12_can = collector.detect_metric_coherence(
        {
            "id": "it_can",
            "is_canceled": True,
            "scheduled_duration_min": 120,
            "metrics": {
                "p90_duration_min": 120.0,
                "cvar90_duration_min": 120.0,
                "prob_no_missed_transfer": 0.0,
                "prob_zugbindung_lifted_20m": 1.0,
            },
            "legs": [],
        }
    )
    assert d12_can == []

    d12_bad = collector.detect_metric_coherence(
        {
            "id": "it_bad",
            "is_canceled": False,
            "metrics": {
                "p10_duration_min": 100.0,
                "p50_duration_min": 110.0,
                "p80_duration_min": 120.0,
                "p90_duration_min": 140.0,
                "p95_duration_min": 145.0,
                "cvar90_duration_min": 130.0,  # p90 > cvar90!
            },
            "legs": [{"train_cat": "ICE", "trip_id": "fv:T12"}],
        }
    )
    assert [a.detector for a in d12_bad] == ["metric_coherence"]

    # 13. itinerary_flicker (dep_min > now_min + 15 disappearance + A->B->A)
    d13 = collector.detect_itinerary_flicker(
        query_id="q1",
        prev_itins=[{"id": "it_A", "is_best_tradeoff": True, "dep_min": 700, "is_canceled": False}],
        curr_itins=[{"id": "it_B", "is_best_tradeoff": True, "dep_min": 710, "is_canceled": False}],
        history_best_ids=["it_A", "it_B", "it_A"],
        now_min=650,
    )
    assert len(d13) == 2
    assert all(a.detector == "itinerary_flicker" for a in d13)

    # 14. http_empty_latency
    d14 = collector.detect_http_empty_latency(endpoint="/api/route", query_id="q1", http_status=200, latency_ms=2500.0, n_itineraries=2)
    assert [a.detector for a in d14] == ["http_empty_latency"]

    # 15. midnight_rollover_drop
    d15 = collector.detect_midnight_rollover_drop(
        {
            "crosses_midnight": True,
            "train_cat": "ICE",
            "has_rtrp": False,
            "query_id": "q1",
            "trip_id": "fv:T_NIGHT",
            "dep_min": 1400,
            "arr_min": 1500,
        },
        trip_api_status=404,
    )
    assert [a.detector for a in d15] == ["midnight_rollover_drop"]


# ---------------------------------------------------------------------------
# 8. Vault 2GB/1GB rolling FIFO eviction & zlib roundtrip
# ---------------------------------------------------------------------------


def test_vault_rolling_fifo_preserves_pinned_and_roundtrips(tmp_path: Path) -> None:
    conn = schema.open_audit_db(tmp_path / "vault.sqlite")
    vault_dir = tmp_path / "vault"
    try:
        run_id = schema.start_collector_run(conn, base_url="http://127.0.0.1:8080")
        raw_pb = b"GTFS_RT_TEST_BYTES_" * 40
        fids: list[int] = []
        for idx in range(4):
            pb_p, _, _, vbytes = collector.write_frame_to_vault(
                vault_dir,
                captured_ts=1000 + idx * 10,
                feed_timestamp=1000 + idx * 10,
                pb_sha256=f"sha_{idx:08d}",
                pb_bytes=raw_pb + bytes([idx]),
                rtrp_bytes=None,
                overlay_bytes=None,
            )
            assert pb_p is not None
            fid, _ = schema.upsert_frame(
                conn,
                run_id=run_id,
                captured_ts=1000 + idx * 10,
                service_date="2026-12-17",
                feed_timestamp=1000 + idx * 10,
                pb_sha256=f"sha_{idx:08d}",
                pb_vault_path=pb_p,
                vault_bytes=vbytes,
                is_pinned=(idx == 0),
                pin_reason=("anomaly_exemplar" if idx == 0 else None),
            )
            fids.append(fid)

        usage_before = schema.get_vault_usage(conn)
        one_frame_bytes = usage_before["pinned_bytes"]
        assert one_frame_bytes > 0
        # Set rolling cap to 1.5x one frame -> must evict 2 oldest unpinned frames (fids[1], fids[2])
        res = collector.enforce_vault_caps(
            conn,
            rolling_cap_bytes=int(one_frame_bytes * 1.5),
            pinned_cap_bytes=10 * one_frame_bytes,
        )
        assert res["evicted_frames"] == 2
        f0 = schema.get_frame(conn, fids[0])
        f1 = schema.get_frame(conn, fids[1])
        f3 = schema.get_frame(conn, fids[3])
        assert f0 is not None and Path(f0["pb_vault_path"]).exists()
        assert f1 is not None and f1["pb_vault_path"] is None
        assert f3 is not None and Path(f3["pb_vault_path"]).exists()
        assert frame_replay.materialize_vault_file(Path(f3["pb_vault_path"]), tmp_path / "dec.pb").read_bytes() == raw_pb + b"\x03"
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 9. 4-tier right-censoring-safe settler (never imputing T4 as 0m + Plan B)
# ---------------------------------------------------------------------------


def test_four_tier_settler_and_plan_b_arrival(tmp_path: Path) -> None:
    conn = schema.open_audit_db(tmp_path / "settle.sqlite")
    try:
        svc_date = "2026-12-17"
        sched_arr_min = 10 * 60  # 10:00 CET
        sched_arr_epoch = gt.berlin_service_min_to_epoch(svc_date, sched_arr_min)
        # Settle time well past 11:00 + 25m grace window
        now_ts = sched_arr_epoch + 5400

        run_id = schema.start_collector_run(conn, base_url="http://127.0.0.1:8080")
        fid_pre, _ = schema.upsert_frame(
            conn, run_id=run_id, captured_ts=sched_arr_epoch - 600, service_date=svc_date, feed_timestamp=sched_arr_epoch - 600, pb_sha256="pre"
        )
        fid_post, _ = schema.upsert_frame(
            conn, run_id=run_id, captured_ts=sched_arr_epoch + 900, service_date=svc_date, feed_timestamp=sched_arr_epoch + 900, pb_sha256="post"
        )
        fid_post_pb, _ = schema.upsert_frame(
            conn, run_id=run_id, captured_ts=sched_arr_epoch + 3700, service_date=svc_date, feed_timestamp=sched_arr_epoch + 3700, pb_sha256="post_pb"
        )

        # Query + 4 itineraries covering T1, T2, T3, T4 + Plan B missed transfer
        schema.upsert_tracked_query(
            conn,
            query_id="q_settle",
            origin_name="A",
            dest_name="C",
            sampling_stratum="fv_fv_hub",
            ht_weight=2.0,
            service_date=svc_date,
            min_dep="08:00",
            max_dep="12:00",
            created_ts=sched_arr_epoch - 1200,
        )

        def _add_itin_and_legs(
            ikey: str,
            raw_tid: str,
            obs_ts: int,
            frame_id: int,
            *,
            pb_arr: float | None,
            pb_dep: float | None = 0.0,
            canceled: bool = False,
            extra_legs: list[dict[str, Any]] | None = None,
            raw_itin: dict[str, Any] | None = None,
        ) -> int:
            schema.upsert_tracked_itinerary(
                conn,
                itinerary_key=ikey,
                query_id="q_settle",
                service_date=svc_date,
                itinerary_id=ikey,
                dep_min=9 * 60,
                scheduled_arr_min=sched_arr_min,
                transfers=1 if extra_legs else 0,
                legs_signature=ikey,
                seen_ts=obs_ts,
            )
            isnap = schema.insert_itinerary_snapshot(
                conn,
                frame_id=frame_id,
                query_id="q_settle",
                itinerary_key=ikey,
                observed_ts=obs_ts,
                http_status=200,
                dep_min=9 * 60,
                scheduled_arr_min=sched_arr_min,
                raw_itinerary=raw_itin,
            )
            lsnap = schema.insert_leg_snapshot(
                conn,
                {
                    "itin_snap_id": isnap,
                    "frame_id": frame_id,
                    "query_id": "q_settle",
                    "service_date": svc_date,
                    "leg_idx": 0,
                    "trip_id": f"fv:{raw_tid}",
                    "raw_trip_id": raw_tid,
                    "train_cat": "ICE",
                    "from_id": "SA",
                    "to_id": "SB",
                    "alight_gtfs_seq": 2,
                    "dep_min": 9 * 60,
                    "arr_min": sched_arr_min,
                    "horizon_min": 60.0,
                    "horizon_bucket": "30-90m",
                    "est_arr_delay_min": 5.0,
                    "raw_pb_clamped_dep_delay_min": pb_dep,
                    "raw_pb_clamped_arr_delay_min": pb_arr,
                    "raw_pb_trip_canceled": canceled,
                    "observed_ts": obs_ts,
                },
            )
            for idx, ex in enumerate(extra_legs or [], start=1):
                schema.insert_leg_snapshot(
                    conn,
                    {
                        "itin_snap_id": isnap,
                        "frame_id": frame_id,
                        "query_id": "q_settle",
                        "service_date": svc_date,
                        "leg_idx": idx,
                        "trip_id": f"fv:{ex['raw_tid']}",
                        "raw_trip_id": ex["raw_tid"],
                        "train_cat": "ICE",
                        "from_id": "SB",
                        "to_id": "SC",
                        "alight_gtfs_seq": 2,
                        "dep_min": ex["dep_min"],
                        "arr_min": ex["arr_min"],
                        "horizon_min": 60.0,
                        "horizon_bucket": "30-90m",
                        "est_arr_delay_min": 0.0,
                        "raw_pb_clamped_dep_delay_min": ex["pb_dep"],
                        "raw_pb_clamped_arr_delay_min": ex["pb_arr"],
                        "observed_ts": obs_ts,
                    },
                )
            return lsnap

        # T1: observed post-arrival (arr + 15m >= arr + 8m + 0m)
        l_t1 = _add_itin_and_legs("it_t1", "T_T1", sched_arr_epoch + 900, fid_post, pb_arr=8.0)
        # T2: last seen 5m before realized arrival (10:10 - 5m = 10:05)
        l_t2 = _add_itin_and_legs("it_t2", "T_T2", sched_arr_epoch + 300, fid_pre, pb_arr=10.0)
        # T3: canceled
        l_t3 = _add_itin_and_legs("it_t3", "T_T3", sched_arr_epoch - 600, fid_pre, pb_arr=None, canceled=True)
        # T4: missing telemetry (must stay NULL, NEVER imputed as 0m!)
        l_t4 = _add_itin_and_legs("it_t4", "T_T4", sched_arr_epoch - 600, fid_pre, pb_arr=None, canceled=False)
        # Missed transfer + Plan B feasible fallback (observed post-arrival for both legs)
        _add_itin_and_legs(
            "it_planb",
            "T_PB_IN",
            sched_arr_epoch + 3700,
            fid_post_pb,
            pb_arr=20.0,  # ready at 10:00 + 20m + 5m walk = 10:25 > out dep 10:08
            extra_legs=[{"raw_tid": "T_PB_OUT", "dep_min": sched_arr_min + 8, "arr_min": sched_arr_min + 60, "pb_dep": 0.0, "pb_arr": 0.0}],
            raw_itin={
                "transfer_nodes": [
                    {
                        "min_transfer_min": 5,
                        "fallbacks": [
                            {
                                "next_trip_id": "fv:T_PLAN_B",
                                "next_dep_min": sched_arr_min + 30,
                                "next_live_dep_delay_min": 0,
                                "scheduled_final_arr_min": sched_arr_min + 90,
                                "fallback_legs": [{"arr_min": sched_arr_min + 90, "live_arr_delay_min": 4}],
                            }
                        ],
                    }
                ]
            },
        )

        res = collector.settle_pending_outcomes(conn, now_ts=now_ts)
        assert res["settled_legs"] >= 5

        rows_by_id = {
            int(r["leg_snap_id"]): dict(r)
            for r in conn.execute("SELECT * FROM settled_leg_outcomes").fetchall()
        }
        assert rows_by_id[l_t1]["tier"] == "T1_SETTLED_POST_ARR"
        assert rows_by_id[l_t1]["realized_arr_delay_min"] == pytest.approx(8.0)

        assert rows_by_id[l_t2]["tier"] == "T2_LAST_SEEN_NEAR_ARR"
        assert rows_by_id[l_t2]["realized_arr_delay_min"] == pytest.approx(10.0)
        assert rows_by_id[l_t2]["t2_staleness_min"] == pytest.approx(5.0)

        assert rows_by_id[l_t3]["tier"] == "T3_CANCELED_OR_SKIPPED"
        assert int(rows_by_id[l_t3]["realized_canceled"]) == 1

        assert rows_by_id[l_t4]["tier"] == "T4_RIGHT_CENSORED_MISSING"
        assert rows_by_id[l_t4]["realized_arr_delay_min"] is None
        assert rows_by_id[l_t4]["realized_dep_delay_min"] is None

        s_pb = dict(
            conn.execute("SELECT * FROM settled_itinerary_outcomes WHERE itinerary_key = 'it_planb'").fetchone()
        )
        assert s_pb["missed_transfer_idx"] == 0
        assert int(s_pb["plan_b_feasible"]) == 1
        assert s_pb["plan_b_trip_id"] == "fv:T_PLAN_B"
        assert s_pb["plan_b_arr_min"] == pytest.approx(float(sched_arr_min + 94))
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 10. live_audit_report: T1-only vs T1+T2, deduplication, cluster bootstrap CIs
# ---------------------------------------------------------------------------


def test_live_audit_report_t1_vs_t12_dedup_and_cluster_bootstrap(tmp_path: Path) -> None:
    conn = schema.open_audit_db(tmp_path / "report.sqlite")
    try:
        run_id = schema.start_collector_run(conn, base_url="http://127.0.0.1:8080")
        fid, _ = schema.upsert_frame(
            conn, run_id=run_id, captured_ts=1700000100, service_date="2026-12-17", feed_timestamp=1700000100, pb_sha256="r1"
        )
        for qid, strat, w in (("q_fv", "fv_fv_hub", 2.0), ("q_reg", "regional_only", 1.0)):
            schema.upsert_tracked_query(
                conn,
                query_id=qid,
                origin_name="A",
                dest_name="B",
                sampling_stratum=strat,
                ht_weight=w,
                service_date="2026-12-17",
                min_dep="08:00",
                max_dep="10:00",
                created_ts=1700000000,
            )
            isnap = schema.insert_itinerary_snapshot(
                conn,
                frame_id=fid,
                query_id=qid,
                itinerary_key=None,
                observed_ts=1700000100,
                http_status=200,
            )
            # Insert duplicate observation on same (service_date, trip_id, alight_gtfs_seq, horizon_bucket)
            # plus distinct clusters & T1/T2/T4 tiers
            entries = (
                [
                    ("fv:T1", "T1_SETTLED_POST_ARR", 5.0, 5.0),
                    ("fv:T1", "T2_LAST_SEEN_NEAR_ARR", 5.0, 50.0),  # duplicate key, T1 must win
                    ("fv:T2", "T1_SETTLED_POST_ARR", 4.0, 6.0),
                    ("fv:T3_T2", "T2_LAST_SEEN_NEAR_ARR", 2.0, 14.0),
                    ("fv:T4_MISS", "T4_RIGHT_CENSORED_MISSING", 10.0, None),
                ]
                if qid == "q_fv"
                else [("rv:R1", "T1_SETTLED_POST_ARR", 1.0, 3.0)]
            )
            for idx, (tid, tier, est, real) in enumerate(entries):
                lsnap = schema.insert_leg_snapshot(
                    conn,
                    {
                        "itin_snap_id": isnap,
                        "frame_id": fid,
                        "query_id": qid,
                        "service_date": "2026-12-17",
                        "leg_idx": idx,
                        "trip_id": tid,
                        "raw_trip_id": tid.split(":", 1)[1],
                        "from_id": "SA",
                        "to_id": "SB",
                        "alight_gtfs_seq": 2,
                        "dep_min": 500,
                        "arr_min": 560,
                        "horizon_bucket": "30-90m",
                        "observed_ts": 1700000100,
                    },
                )
                schema.upsert_settled_leg_outcome(
                    conn,
                    {
                        "leg_snap_id": lsnap,
                        "frame_id": fid,
                        "query_id": qid,
                        "sampling_stratum": strat,
                        "ht_weight": w,
                        "service_date": "2026-12-17",
                        "trip_id": tid,
                        "raw_trip_id": tid.split(":", 1)[1],
                        "alight_gtfs_seq": 2,
                        "horizon_bucket": "30-90m",
                        "est_arr_delay_min": est,
                        "est_p_delay_gt5": 0.5,
                        "est_p_delay_gt15": 0.1,
                        "est_arr_pmf_json": [0.2] * 5 + [0.0] * 10,
                        "tier": tier,
                        "realized_arr_delay_min": real,
                        "t2_staleness_min": (4.0 if tier == "T2_LAST_SEEN_NEAR_ARR" else 0.0),
                        "truth_source": "gtfs_rt_pb",
                        "settled_ts": 1700005000,
                    },
                )

        summary = report.build_summary_report(conn, bootstrap_reps=100, seed=42)
        t1_overall = summary["cohorts"]["T1_only"]["overall_ht"]
        t12_overall = summary["cohorts"]["T1_plus_T2"]["overall_ht"]

        # T1 has 3 deduplicated clusters (fv:T1, fv:T2, rv:R1); T1+T2 adds fv:T3_T2 (=4); T4 excluded
        assert t1_overall["n_obs"] == 3
        assert t1_overall["n_clusters"] == 3
        assert t12_overall["n_obs"] == 4
        assert t12_overall["n_clusters"] == 4
        assert t1_overall["ci95"]["mae"] is not None
        assert len(t1_overall["ci95"]["mae"]) == 2
        assert t1_overall["ci95"]["mae"][0] <= t1_overall["mae"] <= t1_overall["ci95"]["mae"][1]

        md = report.render_summary_markdown(summary)
        assert "T1_only" in md
        assert "T1_plus_T2" in md
        assert "fv_fv_hub" in md
        assert "regional_only" in md
    finally:
        conn.close()


def test_ghost_eva_ranking_batching_and_detector_false_positive_guards(tmp_path: Path) -> None:
    """Verify coordinate-zero EVA demotion, 4-EVA OpenBoards batching, and detector FP guards."""
    stations_csv = tmp_path / "stations.csv"
    stations_csv.write_text(
        "id;name;slug;uic;uic8_sncf;latitude;longitude;parent_station_id;hub_id;country;time_zone;is_city;"
        "is_main_station;is_airport;is_suggestable;country_hint;main_station_hint;sncf_id;sncf_tvs_id;sncf_is_enabled;"
        "entur_id;entur_is_enabled;db_id;db_is_enabled\n"
        "1;Stuttgart Hbf;stuttgart-hbf;;;0.0;0.0;;;DE;Europe/Berlin;f;t;f;t;f;f;;;;;;8029035;t\n"
        "2;Stuttgart Hbf;stuttgart-hbf;;;48.784084;9.181635;;;DE;Europe/Berlin;f;t;f;t;f;f;;;;;;8000096;t\n",
        encoding="utf-8",
    )
    eva_idx = gt.StationEvaIndex(stations_csv)
    evas = eva_idx.resolve_evas("st_main", name="Stuttgart Hbf", lat=48.784, lon=9.182)
    assert evas[0] == "8000096", f"Expected real-coord EVA first, got {evas}"

    captured_batches: list[dict[str, Any]] = []
    client = gt.OpenBoardsAuditClient(station_index=eva_idx)
    client.get_credentials = lambda: ("cid", "secret")  # type: ignore[method-assign]

    class _FakeResp:
        status = 200

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"arrivals": [], "departures": [], "stopPlaces": []}'

    def _fake_urlopen(req: Any) -> _FakeResp:
        captured_batches.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    client._urlopen = _fake_urlopen  # type: ignore[method-assign]
    client.poll_boards(
        [f"8000{i:03d}" for i in range(1, 17)],
        boards=("arrivals",),
        now_ts=1797513600,
    )
    assert len(captured_batches) == 2
    assert len(captured_batches[0]["stopPlaceOrStation"]["evaNumbers"]) == 15
    assert len(captured_batches[1]["stopPlaceOrStation"]["evaNumbers"]) == 1
    assert captured_batches[0]["maxEntriesPerTransportType"] == 150
    assert captured_batches[0]["sortBy"] == "TIME"

    # Detector false-positive guards
    assert (
        collector.detect_gtfs_rt_engine_parity(
            frame_meta={"frame_split": 0},
            leg_row={
                "query_id": "q1",
                "trip_id": "fv:17a8l",
                "train_cat": "ICE",
                "raw_pb_clamped_arr_delay_min": 15.0,
                "eng_live_arr_delay_min": None,
                "eng_live_canceled": 1,
                "raw_pb_trip_canceled": 0,
                "raw_pb_board_stop_skipped": 1,
            },
        )
        == []
    )
    assert (
        collector.detect_rtrp_live_divergence(
            {
                "query_id": "q1",
                "trip_id": "fv:f4og",
                "train_cat": "ICE",
                "has_rtrp": 1,
                "raw_pb_trip_canceled": 0,
                "raw_pb_all_stops_skipped": 1,
            },
            rtrp_ev=collector.RtrpEventInfo(
                stop_seq=0,
                d_obs_min=None,
                p_cancel=1.0,
                is_canceled=True,
                is_telemetry_missing=False,
                expected_delay_min=0.0,
            ),
        )
        == []
    )
    assert (
        collector.detect_rtrp_live_divergence(
            {
                "query_id": "q1",
                "trip_id": "fv:15f7m",
                "train_cat": "ICE",
                "has_rtrp": 1,
                "raw_pb_clamped_arr_delay_min": 9.0,
                "est_arr_delay_min": 41.7,
            },
            rtrp_ev=collector.RtrpEventInfo(
                stop_seq=5,
                d_obs_min=5,
                p_cancel=0.02,
                is_canceled=False,
                is_telemetry_missing=False,
                expected_delay_min=37.7,
            ),
        )
        == []
    )
    assert (
        collector.detect_broken_transfer_blindness(
            {
                "is_canceled": False,
                "metrics": {"prob_no_missed_transfer": 0.35},
                "transfer_nodes": [{"walk_min_bound": 6.0, "catch_prob": 0.35}],
            },
            [
                {"trip_id": "rv:1jyq", "train_cat": "S", "arr_min": 914, "raw_pb_clamped_arr_delay_min": 0},
                {
                    "trip_id": "fv:12o95",
                    "train_cat": "ICE",
                    "dep_min": 891,
                    "raw_pb_clamped_dep_delay_min": 25,
                    "est_dep_delay_min": 30.8,
                    "live_dep_sigma_min": 4.5,
                },
            ],
            query_id="q1",
        )
        == []
    )
    assert (
        len(
            collector.detect_broken_transfer_blindness(
                {
                    "is_canceled": False,
                    "metrics": {"prob_no_missed_transfer": 0.80},
                    "transfer_nodes": [{"walk_min_bound": 6.0, "catch_prob": 0.80}],
                },
                [
                    {"trip_id": "rv:1", "train_cat": "RE", "arr_min": 930, "raw_pb_clamped_arr_delay_min": 10},
                    {
                        "trip_id": "fv:2",
                        "train_cat": "ICE",
                        "dep_min": 891,
                        "raw_pb_clamped_dep_delay_min": 25,
                        "est_dep_delay_min": 25.0,
                        "live_dep_sigma_min": 2.0,
                    },
                ],
                query_id="q1",
            )
        )
        == 1
    )
    # #19: board-only stop skip does not make arrival-stop RTRP event contradictory
    assert (
        collector.detect_rtrp_live_divergence(
            {
                "query_id": "q1",
                "trip_id": "fv:17a8l",
                "train_cat": "ICE",
                "has_rtrp": 1,
                "raw_pb_trip_canceled": 0,
                "raw_pb_all_stops_skipped": 0,
                "raw_pb_board_stop_skipped": 1,
                "raw_pb_alight_stop_skipped": 0,
            },
            rtrp_ev=collector.RtrpEventInfo(
                stop_seq=7,
                d_obs_min=0,
                p_cancel=0.01,
                is_canceled=False,
                is_telemetry_missing=False,
                expected_delay_min=1.0,
            ),
        )
        == []
    )
    # #22: negative early RTRP d_obs (-5) vs clamped PB (0.0) should not trigger false divergence
    assert (
        collector.detect_rtrp_live_divergence(
            {
                "query_id": "q1",
                "trip_id": "rv:34lq",
                "train_cat": "RE",
                "has_rtrp": 1,
                "raw_pb_clamped_arr_delay_min": 0.0,
                "raw_pb_signed_arr_delay_min": -5.0,
                "est_arr_delay_min": 1.6,
            },
            rtrp_ev=collector.RtrpEventInfo(
                stop_seq=3,
                d_obs_min=-5,
                p_cancel=0.01,
                is_canceled=False,
                is_telemetry_missing=False,
                expected_delay_min=1.6,
            ),
        )
        == []
    )


def test_partial_teilausfall_not_flagged_as_all_stops_skipped() -> None:
    pb_feed = gt.PbFeed(
        timestamp=1797523814,
        trip_updates_by_raw_id={
            "10fgq": [
                gt.PbTripUpdate(
                    entity_id="e1",
                    trip_id="10fgq",
                    start_date="20261217",
                    schedule_relationship=0,
                    stop_time_updates=(
                        gt.PbStopTimeUpdate(stop_sequence=19, stop_id="ca2w", schedule_relationship=1),
                        gt.PbStopTimeUpdate(stop_sequence=20, stop_id="bxlo", schedule_relationship=1),
                        gt.PbStopTimeUpdate(stop_sequence=21, stop_id="2itt", schedule_relationship=1),
                    ),
                )
            ]
        },
    )
    # 3 skipped STUs on a 25-stop trip must NOT mark all_stops_skipped=True when leg boards/alights unaffected stops.
    partial_leg = gt.resolve_leg_pb_truth(
        pb_feed,
        raw_trip_id="10fgq",
        service_date="2026-12-17",
        sched_dep_min=985,
        sched_arr_min=988,
        board_gtfs_seq=11,
        alight_gtfs_seq=12,
        board_stop_ids=("8u23",),
        alight_stop_ids=("3m8l",),
        total_static_stops=25,
    )
    assert partial_leg.all_stops_skipped is False
    assert partial_leg.board_stop_skipped is False
    assert partial_leg.alight_stop_skipped is False

    # If fallback leg boards at one of the skipped stops, board_stop_skipped triggers as expected.
    skipped_board = gt.resolve_leg_pb_truth(
        pb_feed,
        raw_trip_id="10fgq",
        service_date="2026-12-17",
        sched_dep_min=1005,
        sched_arr_min=1010,
        board_gtfs_seq=19,
        alight_gtfs_seq=22,
        board_stop_ids=("ca2w",),
        alight_stop_ids=("next",),
        total_static_stops=25,
    )
    assert skipped_board.all_stops_skipped is False
    assert skipped_board.board_stop_skipped is True

    # Verify fallback leg check in detect_cancel_skip_blindness respects total_stops via StaticGtfsCache.
    class _StubStatic:
        def resolve_leg(self, trip_id, from_id, to_id, dep_min, arr_min, service_date):
            return gt.ResolvedLegStatic(
                service_date=service_date,
                trip_id="rv:10fgq",
                raw_trip_id="10fgq",
                feed="rv",
                route_short="S2",
                train_cat="S",
                origin_name="O",
                terminus_name="T",
                board=gt.GtfsStopTime(0, 11, "8u23", "8u23", ("8u23",), 985, 985, 0.0, 0.0, "NBF"),
                alight=gt.GtfsStopTime(1, 12, "3m8l", "3m8l", ("3m8l",), 988, 988, 0.0, 0.0, "FRI"),
                total_stops=25,
                crosses_midnight=False,
            )

    itin = {
        "origin_cancel_fallbacks": [
            {
                "next_trip_id": "rv:10fgq",
                "fallback_legs": [
                    {
                        "trip_id": "rv:10fgq",
                        "from_id": "8u23",
                        "to_id": "3m8l",
                        "dep_min": 985,
                        "arr_min": 988,
                    }
                ],
            }
        ]
    }
    assert (
        collector.detect_cancel_skip_blindness(
            itinerary=itin,
            pb_feed=pb_feed,
            static_gtfs=_StubStatic(),
            service_date="2026-12-17",
            query_id="q1",
        )
        == []
    )


def test_2025_replay_teilausfall_boundary_and_wraparound_scoring(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    import pyarrow as pa
    import pyarrow.parquet as pq
    import offline_2025_engine_replay as o25

    # Stop 1: canceled (both arr/dep); Stop 2: boundary (arr canceled, dep runs); Stop 3: runs
    pq_path = tmp_path / "2025-01-06.parquet"
    t0 = datetime(2025, 1, 6, 8, 0, tzinfo=timezone.utc)
    upd = datetime(2025, 1, 6, 7, 50, tzinfo=timezone.utc)
    tbl = pa.table(
        {
            "trip_id": ["T_TEIL"] * 6,
            "stop_id": ["S1", "S1", "S2", "S2", "S3", "S3"],
            "stop_sequence": [1, 1, 2, 2, 3, 3],
            "time_schedule": [t0, t0, t0, t0, t0, t0],
            "time_real": [t0, t0, t0, t0, t0, t0],
            "update_timestamp": [upd] * 6,
            "is_cancelled": [True, True, True, False, False, False],
            "is_final": [True] * 6,
            "is_arrival": [True, False, True, False, True, False],
            "is_regional": [False] * 6,
            "category": ["ICE"] * 6,
            "number": ["100"] * 6,
            "line": [""] * 6,
            "lat": [50.0] * 6,
            "lon": [8.0] * 6,
            "delay": [0] * 6,
        }
    )
    pq.write_table(tbl, pq_path)
    pb_bytes, n_upd = o25.build_causal_pb_frame_bytes(pq_path, int(upd.timestamp()), "20250106")
    assert n_upd == 1
    feed = gt.decode_raw_gtfs_rt_pb(pb_bytes)
    stus = {s.stop_sequence: s for s in feed.trip_updates_by_raw_id["T_TEIL"][0].stop_time_updates}
    assert stus[1].schedule_relationship == 1  # both canceled -> SKIPPED
    assert stus[2].schedule_relationship != 1  # Teilausfall boundary (dep runs) -> NOT SKIPPED
    assert stus[3].schedule_relationship != 1

    # Scorer: +1 / 24h wraparound leg must be ignored cleanly rather than yielding 1440m error,
    # whereas valid same-day midnight-crossing leg (arr_min=1470 matching sched_ts) is scored.
    d_start = int(datetime(2025, 1, 6, 0, 0, tzinfo=o25.BERLIN_TZ).timestamp())
    compiled = o25.CompiledDay(
        service_date="2025-01-06",
        fv_zip=tmp_path / "fv.zip",
        rv_zip=tmp_path / "rv.zip",
        parquet_path=pq_path,
        day_start_ts=d_start,
        day_end_ts=d_start + 86400,
        n_fv_trips=1,
        n_rv_trips=0,
        n_stops=3,
        sample_od_candidates=[],
        ground_truth_by_seq={},
        ground_truth_by_stop={
            ("T_WRAP", "A", False): {
                "is_cancelled": False, "delay_min": 0.0,
                "sched_ts": d_start + 310 * 60, "real_ts": d_start + 310 * 60,
            },
            ("T_WRAP", "B", True): {
                "is_cancelled": False, "delay_min": 0.0,
                "sched_ts": d_start + 319 * 60, "real_ts": d_start + 319 * 60,
            },
            ("T_MID", "A", False): {
                "is_cancelled": False, "delay_min": 2.0,
                "sched_ts": d_start + 1430 * 60, "real_ts": d_start + 1432 * 60,
            },
            ("T_MID", "B", True): {
                "is_cancelled": False, "delay_min": 3.0,
                "sched_ts": d_start + 1470 * 60, "real_ts": d_start + 1473 * 60,
            },
        },
    )
    resp = {
        "itineraries": [
            {
                "id": "wrap",
                "metrics": {"expected_arr_min": 1760.0, "p90_arr_min": 1770.0},
                "legs": [
                    {
                        "trip_id": "fv:T_WRAP+1", "raw_trip_id": "T_WRAP",
                        "from_id": "A", "to_id": "B", "dep_min": 1750, "arr_min": 1759,
                        "expected_arr_delay_min": 1.0,
                    }
                ],
            },
            {
                "id": "midnight",
                "metrics": {"expected_arr_min": 1473.0, "p90_arr_min": 1480.0},
                "legs": [
                    {
                        "trip_id": "fv:T_MID", "raw_trip_id": "T_MID",
                        "from_id": "A", "to_id": "B", "dep_min": 1430, "arr_min": 1470,
                        "expected_arr_delay_min": 3.0,
                    }
                ],
            },
        ]
    }
    scored = o25.score_itineraries_against_gt(resp, compiled, d_start + 1400 * 60)
    assert scored["n_scored_legs"] == 1
    assert scored["n_scored_itineraries"] == 1
    assert scored["leg_abs_errs"] == [0.0]
    assert scored["itin_abs_errs"] == [0.0]


def test_match_trip_api_stop_split_zone_matching() -> None:
    trip_json = {
        "stops": [
            {"station_id": "38uy::oben", "dep_min": 392, "arr_min": 390, "live_dep_delay_min": 1.0},
            {"station_id": "38uy::tief", "dep_min": 392, "arr_min": 391, "live_dep_delay_min": 3.0},
            {"station_id": "175x", "dep_min": 401, "arr_min": 400, "live_arr_delay_min": 4.0},
        ]
    }
    # 1. Exact split-zone match beats earlier sibling zone at identical sched_min
    m_exact = collector._match_trip_api_stop(trip_json, station_id="38uy::tief", sched_min=392, is_arrival=False)
    assert m_exact is not None
    assert m_exact["station_id"] == "38uy::tief"
    assert m_exact["live_dep_delay_min"] == 3.0

    # 2. Base-ID fallback matches split-zone stop
    m_base = collector._match_trip_api_stop(
        {"stops": [{"station_id": "38uy::tief", "dep_min": 392, "arr_min": 391, "live_dep_delay_min": 3.0}]},
        station_id="38uy",
        sched_min=392,
        is_arrival=False,
    )
    assert m_base is not None
    assert m_base["station_id"] == "38uy::tief"

    # 3. Fallback pass (outside +-2m window) still prefers exact zone over base-ID
    m_far = collector._match_trip_api_stop(trip_json, station_id="38uy::tief", sched_min=500, is_arrival=False)
    assert m_far is not None
    assert m_far["station_id"] == "38uy::tief"


def test_openboards_compact_vault_archive_and_stale_anomaly_auto_resolve(tmp_path: Path) -> None:
    import zlib

    client = gt.OpenBoardsAuditClient()
    now_ts = 1_797_580_000
    client.ingest_payload(
        "arrivals",
        {
            "arrivals": [
                {
                    "stopPlace": {"evaNumber": "8000105"},
                    "timeSchedule": "2026-12-18T10:00:00+01:00",
                    "time": "2026-12-18T10:14:00+01:00",
                    "timeType": "REAL",
                    "platformSchedule": "7",
                    "platform": "9",
                    "transport": {"category": "ICE", "line": "ICE 572", "journeyNumber": "572"},
                    "messages": [{"code": "34", "text": "Signalstörung"}],
                }
            ]
        },
        polled_evas=["8000105"],
        now_ts=now_ts,
    )
    snap_bytes = client.export_compact_snapshot(now_ts=now_ts, max_age_sec=900)
    assert snap_bytes is not None
    decoded = json.loads(snap_bytes.decode("utf-8"))
    assert decoded["n_records"] == 1
    assert decoded["records"][0]["eva"] == "8000105"
    assert decoded["records"][0]["dm"] == 14.0
    assert decoded["records"][0]["pa"] == "9"

    vault_dir = tmp_path / "vault"
    ob_vp, ob_sz = collector.write_openboards_to_vault(
        vault_dir,
        captured_ts=now_ts,
        feed_timestamp=now_ts,
        pb_sha256="abcdef123456",
        rtrp_snapshot_ts=now_ts,
        rtrp_sha256="123456abcdef",
        ob_bytes=snap_bytes,
    )
    assert ob_vp is not None and ob_sz > 0 and Path(ob_vp).exists()
    assert json.loads(zlib.decompress(Path(ob_vp).read_bytes()).decode("utf-8"))["n_records"] == 1

    # Verify DB migration, vault eviction of ob_vault_path, and auto_resolve_stale_anomalies
    conn = schema.open_audit_db(tmp_path / "audit.sqlite")
    try:
        fid, _ = schema.upsert_frame(
            conn,
            run_id=None,
            captured_ts=now_ts,
            service_date="2026-12-18",
            feed_timestamp=now_ts,
            pb_sha256="abcdef123456",
            rtrp_snapshot_ts=now_ts,
            rtrp_sha256="123456abcdef",
            ob_vault_path=ob_vp,
            vault_bytes=ob_sz,
        )
        # Open anomaly seen at old frame 1, quiet for >1h and >10 frames -> auto-resolved
        res = schema.upsert_anomaly(
            conn,
            detector="route_vs_trip_consistency",
            severity="warn",
            root_cause_bucket="expected_delay_disagreement",
            train_cat="ICE",
            has_rtrp=False,
            frame_id=fid,
            summary="old mismatch",
            observed_ts=now_ts - 4000,
        )
        assert res.is_new
        n_closed = schema.auto_resolve_stale_anomalies(
            conn, now_ts=now_ts, latest_frame_id=fid + 15, stale_sec=3600, min_quiet_frames=10
        )
        assert n_closed == 1
        row_a = conn.execute("SELECT status, resolved_ts FROM anomalies WHERE anomaly_id = ?", (res.anomaly_id,)).fetchone()
        assert row_a["status"] == "closed" and row_a["resolved_ts"] == now_ts

        # Evict rolling cap = 0 -> deletes ob_vault_path file too
        ev = collector.enforce_vault_caps(conn, rolling_cap_bytes=0)
        assert ev["evicted_frames"] == 1
        assert not Path(ob_vp).exists()
    finally:
        conn.close()


def test_live_audit_gt_openboards_archives_ris_codes_and_train_num() -> None:
    client = gt.OpenBoardsAuditClient()
    now_ts = 1_797_585_000
    client.ingest_payload(
        "departures",
        {
            "messages": {
                "disruptions": [{"messageID": 101, "cause": "CONSTRUCTION"}],
                "risCauseCodes": [{"messageID": 101, "code": "31"}],
                "risQualityDeviations": [{"messageID": 102, "code": "48"}],
            },
            "departures": [
                {
                    "stopPlace": {"evaNumber": "08000105"},
                    "timeSchedule": "2026-12-18T10:15:00+01:00",
                    "time": "2026-12-18T10:22:00+01:00",
                    "timeType": "REAL",
                    "platformSchedule": "7",
                    "platform": "9",
                    "transport": {"category": "ICE", "number": "692", "line": {"name": "ICE 692"}},
                    "messages": [101, 102],
                }
            ],
        },
        polled_evas=["8000105"],
        now_ts=now_ts,
    )
    snap_bytes = client.export_compact_snapshot(now_ts=now_ts, max_age_sec=900)
    assert snap_bytes is not None
    decoded = json.loads(snap_bytes.decode("utf-8"))
    assert decoded["v"] == 2
    rec = decoded["records"][0]
    assert rec["tn"] == "692"
    assert rec["rc"] == [31, 48]
    assert rec["cs"] == ["CONSTRUCTION"]


def test_openboards_poller_replay_snapshot_roundtrip_causality_and_v5_prefix(tmp_path: Path) -> None:
    from openboards_poller import OpenBoardsPoller
    import rt_inference_daemon as rid

    now_ts = 1_797_585_000
    live_poller = OpenBoardsPoller()
    # Record stop 0 (past update at now_ts - 60) and stop 1 (future update at now_ts + 120)
    n0 = live_poller.ingest_payload(
        "8000105",
        {
            "messages": {
                "disruptions": [{"messageID": 11, "cause": "CONSTRUCTION"}],
                "risCauseCodes": [{"messageID": 11, "code": "31"}],
                "risQualityDeviations": [{"messageID": 12, "code": "48"}],
            },
            "departures": [
                {
                    "stopPlace": {"evaNumber": "8000105"},
                    "timeSchedule": "2026-12-18T10:15:00+01:00",
                    "time": "2026-12-18T10:21:00+01:00",
                    "timeType": "REAL",
                    "platformSchedule": "7",
                    "platform": "9",
                    "transport": {"category": "ICE", "number": "692", "line": {"name": "ICE 692"}},
                    "messages": [11, 12],
                }
            ],
        },
        now_ts=now_ts - 60,
    )
    assert n0 == 1
    n1 = live_poller.ingest_payload(
        "8000010",
        {
            "messages": {"risCauseCodes": [{"messageID": 21, "code": "55"}]},
            "arrivals": [
                {
                    "stopPlace": {"evaNumber": "8000010"},
                    "timeSchedule": "2026-12-18T10:55:00+01:00",
                    "time": "2026-12-18T11:05:00+01:00",
                    "timeType": "PREVIEW",
                    "transport": {"category": "ICE", "number": "692", "line": {"name": "ICE 692"}},
                    "messages": [21],
                }
            ],
        },
        now_ts=now_ts + 120,
    )
    assert n1 == 1

    # Rolling FIFO cap with 2 files -> cap=1 keeps latest file
    ob_dir = tmp_path / "openboards_40hub"
    p_old = live_poller.save_replay_snapshot(ob_dir, now_ts=now_ts - 180)
    assert p_old is None  # no records yet at now_ts - 180
    p_saved = live_poller.save_replay_snapshot(ob_dir, now_ts=now_ts + 120, max_bytes=1)
    assert p_saved is not None and p_saved.exists()

    # Load with max_ts=now_ts -> strictly excludes the +120s future stop update
    replay = OpenBoardsPoller(replay_only=True)
    assert replay.poll_due_hubs(["8000105"], now_ts) is False
    n_loaded = replay.load_replay_snapshot(p_saved.read_bytes(), max_ts=now_ts, clear_existing=True)
    assert n_loaded == 1
    assert replay.lookup_for_stop("8000010", "ICE", 10 * 60 + 55, 10 * 60 + 55, tnum_hint="692") is None

    trip = rid.GtfsTripSchedule(
        internal_id="fv:test692",
        raw_trip_id="test692",
        feed="fv",
        train_cat="ICE",
        line_clean="ICE 692",
        is_regional=False,
        service_day_offset=0,
        stop_ids=["S0", "S1"],
        parent_ids=["S0", "S1"],
        gtfs_seqs=[1, 2],
        station_keys=["K0", "K1"],
        lats=[50.1, 48.7],
        lons=[8.6, 8.2],
        arr_mins=[10 * 60 + 15, 10 * 60 + 55],
        dep_mins=[10 * 60 + 15, 10 * 60 + 55],
    )
    stub_ref = type("_StubRef", (), {"station_eva_map": {"K0": "8000105", "K1": "8000010"}})()
    ob_plat_up, ob_codes_prefix = rid._build_v5_ob_trip_prefix(trip, "692", now_ts, stub_ref, replay)
    assert ob_plat_up == [False, True]
    assert ob_codes_prefix == [frozenset({31, 48}), frozenset({31, 48})]

    # Also verify cross-compatibility loading live_audit_gt v2 snapshot
    client = gt.OpenBoardsAuditClient()
    client.ingest_payload(
        "departures",
        {
            "messages": {"risCauseCodes": [{"messageID": 9, "code": "14"}]},
            "departures": [
                {
                    "stopPlace": {"evaNumber": "8000105"},
                    "timeSchedule": "2026-12-18T10:15:00+01:00",
                    "time": "2026-12-18T10:20:00+01:00",
                    "timeType": "REAL",
                    "transport": {"category": "ICE", "number": "692"},
                    "messages": [9],
                }
            ],
        },
        polled_evas=["8000105"],
        now_ts=now_ts,
    )
    v2_bytes = client.export_compact_snapshot(now_ts=now_ts, max_age_sec=900)
    assert v2_bytes is not None
    replay2 = OpenBoardsPoller(replay_only=True)
    assert replay2.load_replay_snapshot(v2_bytes, max_ts=now_ts, clear_existing=True) == 1
    hit = replay2.lookup_for_stop("8000105", "ICE", 10 * 60 + 15, 10 * 60 + 15, tnum_hint="692")
    assert hit is not None and hit.ris_codes == (14,)


def test_eval_live_vault_ab_causal_ob_snapshot_selection(tmp_path: Path) -> None:
    import eval_live_vault_ab as evab

    ob_dir = tmp_path / "openboards_40hub"
    ob_dir.mkdir(parents=True)
    f_past = ob_dir / "ob40_1797585000.json.zlib"
    f_future = ob_dir / "ob40_1797585300.json.zlib"
    f_vault = tmp_path / "vault.openboards.json.zlib"
    for p in (f_past, f_future, f_vault):
        p.write_bytes(b"x")

    idx = evab._scan_ob40_archive(ob_dir)
    p1, s1 = evab._find_causal_ob_snapshot(1797585120, str(f_vault), idx)
    assert p1 == f_past and s1 == "openboards_40hub"

    # Too stale -> falls back to ob_vault_path
    p2, s2 = evab._find_causal_ob_snapshot(1797587000, str(f_vault), idx, max_age_sec=900)
    assert p2 == f_vault and s2 == "audit_vault_ob"

    # Before any snapshot and no vault path -> none
    p3, s3 = evab._find_causal_ob_snapshot(1797584000, None, idx)
    assert p3 is None and s3 == "none"
