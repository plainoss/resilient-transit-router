"""Unit and integration tests for Phase 1A Thin Pre-nigiri R2 Archiver."""

from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.archiver.archiver import (
    DEFAULT_SILVER_ZSTD_LEVEL,
    DEFAULT_ZSTD_LEVEL,
    ArchiverConfig,
    BronzeWriter,
    SilverDeltaEncoder,
    build_rclone_upload_cmd,
    compress_zst,
    decompress_zst,
    main as archiver_main,
    run_shadow_loop,
    run_shadow_once,
    sha256_hex,
    validate_zstd_level,
)
from pipeline.archiver.backfill_verify import _verify_license_isolation, run_backfill_verify
from pipeline.archiver.pb_decoder import (
    STOP_REL_NO_DATA,
    DecodedFeed,
    StopTimeUpdateRec,
    TripUpdateRec,
    decode_feed_message,
    encode_feed_message,
)
from pipeline.archiver.schema import (
    COMMERCIAL_GATED_TAG,
    SILVER_SCHEMA,
    JourneyKey,
    SplitRole,
    StopPoint,
    build_stop_clusters,
    compute_delay_mod60_sec,
    license_prefix,
    make_operator_uid,
    match_journey_uid_v2,
    normalize_level_tag,
    validate_license_tag,
)


def test_operator_uid_namespacing() -> None:
    assert make_operator_uid("FV", "DB") == "fv:DB"
    assert make_operator_uid("gtfs_rt", "delfi_free") == "gtfs_rt:delfi_free"
    assert make_operator_uid("rv", None) == "rv:unknown"
    with pytest.raises(ValueError):
        make_operator_uid("bad:feed", "DB")
    with pytest.raises(ValueError):
        make_operator_uid("", "DB")


def test_journey_uid_v2_jitter_invariance_and_tie_breakers() -> None:
    op = make_operator_uid("fv", "DB")
    base = JourneyKey(
        operator_uid=op,
        service_class="ICE",
        line_token="ICE 512",
        origin_cluster_id="sc_surface_orig",
        dest_cluster_id="sc_surface_dest",
        service_date="2026-12-21",
        planned_origin_dep_sec=36060,  # 10:01:00 — sits right on a 2-min rounding boundary!
        planned_dest_arr_ts_ms=1797860000_000,
        stop_count=12,
        raw_trip_id="trip_a",
    )
    # ±1s, ±60s, and ±120s must all match with zero flips (no round_to_2min inside hash)
    for delta in (-120, -60, -1, 0, 1, 60, 120):
        q = JourneyKey(
            operator_uid=op,
            service_class="ICE",
            line_token="ICE512",
            origin_cluster_id="sc_surface_orig",
            dest_cluster_id="sc_surface_dest",
            service_date="2026-12-21",
            planned_origin_dep_sec=36060 + delta,
            planned_dest_arr_ts_ms=1797860000_000 + delta * 1000,
            stop_count=12,
        )
        uid, matched = match_journey_uid_v2(q, [base], tol_sec=120)
        assert uid == base.base_uid
        assert matched is base

    # Outside ±120s must NOT match
    q_far = JourneyKey(
        operator_uid=op,
        service_class="ICE",
        line_token="ICE 512",
        origin_cluster_id="sc_surface_orig",
        dest_cluster_id="sc_surface_dest",
        service_date="2026-12-21",
        planned_origin_dep_sec=36060 + 121,
    )
    assert match_journey_uid_v2(q_far, [base], tol_sec=120) == (None, None)

    # Tie-breaker: planned_dest_arr_ts_ms then stop_count
    c1 = JourneyKey(
        operator_uid=op,
        service_class="ICE",
        line_token="ICE 512",
        origin_cluster_id="sc_surface_orig",
        dest_cluster_id="sc_surface_dest",
        service_date="2026-12-21",
        planned_origin_dep_sec=36060,
        planned_dest_arr_ts_ms=1797860000_000,
        stop_count=10,
        raw_trip_id="trip_1",
        disambig="d1",
    )
    c2 = JourneyKey(
        operator_uid=op,
        service_class="ICE",
        line_token="ICE 512",
        origin_cluster_id="sc_surface_orig",
        dest_cluster_id="sc_surface_dest",
        service_date="2026-12-21",
        planned_origin_dep_sec=36060,
        planned_dest_arr_ts_ms=1797860600_000,
        stop_count=14,
        raw_trip_id="trip_2",
        disambig="d2",
    )
    q_pick_c2 = JourneyKey(
        operator_uid=op,
        service_class="ICE",
        line_token="ICE 512",
        origin_cluster_id="sc_surface_orig",
        dest_cluster_id="sc_surface_dest",
        service_date="2026-12-21",
        planned_origin_dep_sec=36060,
        planned_dest_arr_ts_ms=1797860590_000,
        stop_count=14,
    )
    uid, winner = match_journey_uid_v2(q_pick_c2, [c1, c2], tol_sec=120)
    assert winner is c2
    assert uid == c2.base_uid


def test_clique_stop_clusters_diameter_and_level_separation() -> None:
    stops = [
        # Berlin Hbf vs Berlin Hbf (tief) ~31.6m apart — MUST remain separate due to level_tag
        StopPoint("berlin:oben", "Berlin Hbf (oben)", 52.525589, 13.369548),
        StopPoint("berlin:tief", "Berlin Hbf (tief)", 52.525305, 13.369548),
        # Frankfurt 4-stop chain: ~100m between adjacent stops (~300m end-to-end)
        # Union-find would merge all 4 into 1 cluster of diameter ~300m; clique must bound <= 150m.
        StopPoint("ffm:0", "Frankfurt Hbf", 50.107100, 8.663700),
        StopPoint("ffm:1", "Frankfurt Hbf", 50.107100, 8.665100),
        StopPoint("ffm:2", "Frankfurt Hbf", 50.107100, 8.666500),
        StopPoint("ffm:3", "Frankfurt Hbf", 50.107100, 8.667900),
    ]
    assert normalize_level_tag("Berlin Hbf (tief)") == "tief"
    assert normalize_level_tag("Berlin Hbf (oben)") == "oben"
    assert normalize_level_tag("Frankfurt Hbf") == "surface"

    res = build_stop_clusters(stops, radius_m=150.0)
    assert res.max_diameter_m <= 150.0
    assert res.chained_diam_gt_r == 0
    assert res.stop_to_cluster["berlin:oben"] != res.stop_to_cluster["berlin:tief"]
    # ffm:0 and ffm:3 are ~300m apart — must NOT be in the same clique
    assert res.stop_to_cluster["ffm:0"] != res.stop_to_cluster["ffm:3"]


def test_license_prefix_isolation_and_bronze_dedup(tmp_path: Path) -> None:
    assert license_prefix("commercial_gated") == "license=commercial_gated"
    assert license_prefix("cc_by_4") == "license=cc_by_4"
    with pytest.raises(ValueError):
        validate_license_tag("proprietary_unknown")

    bw = BronzeWriter(tmp_path, zstd_level=3)
    pb_bytes = b"fake-pb-payload-1234"
    ob_bytes = json.dumps({"records": [{"eva": "8000105"}]}).encode("utf-8")

    r1 = bw.write_frame(payload=pb_bytes, license_tag="cc_by_4", fmt="pb", captured_ts=1797854400)
    assert r1.written is True
    assert r1.path is not None
    assert "license=cc_by_4" in r1.path.parts
    assert r1.path.name.endswith(".pb.zst")
    assert r1.cadence == "full_hourly"
    assert sha256_hex(decompress_zst(r1.path.read_bytes())) == sha256_hex(pb_bytes)

    # Exact duplicate sha256 is skipped
    r_dup = bw.write_frame(payload=pb_bytes, license_tag="cc_by_4", fmt="pb", captured_ts=1797854700)
    assert r_dup.written is False
    assert r_dup.reason == "duplicate_sha256"

    # OpenBoards strictly under license=commercial_gated
    r_ob = bw.write_frame(payload=ob_bytes, license_tag=COMMERCIAL_GATED_TAG, fmt="json", captured_ts=1797854700)
    assert r_ob.written is True
    assert r_ob.path is not None
    assert "license=commercial_gated" in r_ob.path.parts
    assert r_ob.cadence == "raw_5min"

    # Reject .rtrp.zlib
    with pytest.raises(ValueError):
        bw.write_frame(payload=b"nope", license_tag="cc_by_4", fmt="pb", captured_ts=1797854700, source_key="x.rtrp.zlib")


def test_silver_delta_encoder_schema_zstd3_and_file_cap(tmp_path: Path) -> None:
    enc = SilverDeltaEncoder(tmp_path, zstd_level=3)
    ts = 1797854400
    base_rows = [
        {
            "pred_sec": 125,
            "actual_sec": None,
            "delay_mod60_sec": compute_delay_mod60_sec(125),
            "obs_age_sec": 10,
            "is_no_data": False,
            "journey_uid": "jv2_0000000000000001",
            "operator_uid": "fv:DB",
            "split_role": SplitRole.SPLIT_CHILD.value,
            "lineage_parent_uid": "jv2_parent",
            "split_group_id": "grp_1",
            "level_tag": "tief",
            "stop_cluster_id": "sc_tief_01",
            "ifopt_id": "de:11000:900003201:tief",
            "license_tag": "cc_by_4",
            "source_frame_ts_ms": ts * 1000,
            "stop_sequence": 1,
            "event_kind": "dep",
        },
        {
            "pred_sec": None,
            "actual_sec": None,
            "delay_mod60_sec": None,
            "obs_age_sec": 5,
            "is_no_data": True,
            "journey_uid": "jv2_0000000000000002",
            "operator_uid": "fv:DB",
            "split_role": SplitRole.NONE.value,
            "level_tag": "surface",
            "stop_cluster_id": "sc_surface_02",
            "license_tag": "cc_by_4",
            "source_frame_ts_ms": ts * 1000,
            "stop_sequence": 2,
            "event_kind": "arr",
        },
    ]

    assert enc.ingest_rows(base_rows, bucket_ts_sec=ts) == 2
    files_1 = enc.flush_all()
    assert len(files_1) == 1

    # Identical frame emits 0 delta rows
    assert enc.ingest_rows(base_rows, bucket_ts_sec=ts + 300) == 0

    # Changed row emits 1 delta row
    changed = [dict(base_rows[0], pred_sec=185, delay_mod60_sec=compute_delay_mod60_sec(185))]
    assert enc.ingest_rows(changed, bucket_ts_sec=ts + 600) == 1
    enc.flush_all()

    # Third flush in same hour must compact and stay <= 2 Parquet files/hr
    changed2 = [dict(base_rows[0], pred_sec=240, delay_mod60_sec=compute_delay_mod60_sec(240))]
    assert enc.ingest_rows(changed2, bucket_ts_sec=ts + 900) == 1
    enc.flush_all()
    assert enc.max_files_per_hour() <= 2

    part_dir = files_1[0].parent
    pq_files = sorted(part_dir.glob("*.parquet"))
    assert len(pq_files) <= 2

    tbl = pq.read_table(pq_files[0])
    assert tbl.schema == SILVER_SCHEMA
    assert tbl.column("delay_mod60_sec").to_pylist()[0] == 5
    assert tbl.column("is_no_data").to_pylist()[1] is True
    assert pq.ParquetFile(pq_files[0]).metadata.row_group(0).column(0).compression == "ZSTD"


def test_pb_round_trip_and_no_data_flag() -> None:
    feed = DecodedFeed(
        header_timestamp=1797854926,
        trip_updates=[
            TripUpdateRec(
                entity_id="e1",
                trip_id="t1",
                route_id="ICE 512",
                start_date="20261221",
                stop_time_updates=[
                    StopTimeUpdateRec(stop_sequence=1, stop_id="8000105", dep_delay_sec=120, dep_time_sec=1797855000),
                    StopTimeUpdateRec(stop_sequence=2, stop_id="8000207", schedule_relationship=STOP_REL_NO_DATA),
                ],
            )
        ],
    )
    dec = decode_feed_message(encode_feed_message(feed))
    assert dec.header_timestamp == 1797854926
    assert len(dec.trip_updates) == 1
    tu = dec.trip_updates[0]
    assert tu.trip_id == "t1"
    assert tu.route_id == "ICE 512"
    assert tu.stop_time_updates[0].dep_delay_sec == 120
    assert tu.stop_time_updates[1].is_no_data is True


def test_rclone_cmd_uses_ssl_cert_and_excludes_rtrp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SSL_CERT_FILE", "/tmp/test-ca.pem")
    cfg = ArchiverConfig(out_dir=tmp_path, r2_remote="r2", r2_bucket="example-bucket", upload_r2=True)
    cmd = build_rclone_upload_cmd(tmp_path, cfg)
    assert "--ca-cert" in cmd
    assert "/tmp/test-ca.pem" in cmd
    assert "*.rtrp.zlib" in cmd


def test_backfill_verify_synthetic_sqlite(tmp_path: Path) -> None:
    vault = tmp_path / "data/live/audit_vault/frames"
    vault.mkdir(parents=True)
    db_path = tmp_path / "data/live/eval_audit.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    pb_raw = encode_feed_message(
        DecodedFeed(
            header_timestamp=1797854400,
            trip_updates=[
                TripUpdateRec(
                    entity_id="e1",
                    trip_id="t1",
                    route_id="RE1",
                    start_date="20261221",
                    stop_time_updates=[
                        StopTimeUpdateRec(stop_sequence=1, stop_id="8000105", dep_delay_sec=65, dep_time_sec=1797854460),
                    ],
                )
            ],
        )
    )
    ob_raw = json.dumps(
        {
            "records": [
                {"eva": "8000207", "b": "a", "dt": "2026-12-21", "cat": "IC", "ln": "IC 2040", "sm": 527, "ts": 1797854400, "dm": 12.0}
            ]
        }
    ).encode("utf-8")

    pb_file = vault / "f1.pb.zlib"
    pb_file.write_bytes(zlib.compress(pb_raw))
    ob_file = vault / "f1.openboards.json.zlib"
    ob_file.write_bytes(zlib.compress(ob_raw))

    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE frames (
            frame_id INTEGER PRIMARY KEY,
            captured_ts INTEGER,
            feed_timestamp INTEGER,
            frame_split INTEGER,
            pb_vault_path TEXT,
            ob_vault_path TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO frames VALUES (1, 1797854400, 1797854400, 0, ?, ?)",
        ("data/live/audit_vault/frames/f1.pb.zlib", "data/live/audit_vault/frames/f1.openboards.json.zlib"),
    )
    conn.commit()
    conn.close()

    report = run_backfill_verify(db_path=db_path, repo_root=tmp_path, max_frames=2)
    assert report["all_checks_passed"] is True
    assert report["checksum_parity_pct"] == 100.0
    assert report["journey_uid_v2_jitter_flip_rate"] == 0.0
    assert report["clique_check"]["passed"] is True
    assert report["isolation_check"]["passed"] is True
    assert report["max_parquet_files_per_hr"] <= 2
    assert report["projected_r2_gb_per_day"] < 1.2


def test_bronze_state_persistence_across_restart(tmp_path: Path) -> None:
    bw1 = BronzeWriter(tmp_path, zstd_level=3, persist_state=True)
    payload = b"unique-pb-bytes-restart"
    r1 = bw1.write_frame(payload=payload, license_tag="cc_by_4", fmt="pb", captured_ts=1797854400)
    assert r1.written is True
    assert (tmp_path / ".archiver_state.json").exists()

    # Simulate restart with a fresh BronzeWriter instance
    bw2 = BronzeWriter(tmp_path, zstd_level=3, persist_state=True)
    r2 = bw2.write_frame(payload=payload, license_tag="cc_by_4", fmt="pb", captured_ts=1797854700)
    assert r2.written is False
    assert r2.reason == "duplicate_sha256"


def test_silver_restart_discovers_existing_parts_and_no_data_sanitizes(tmp_path: Path) -> None:
    ts = 1797854400
    row_a = {
        "pred_sec": 999,  # must be forced to None because is_no_data=True
        "actual_sec": None,
        "delay_mod60_sec": 39,  # must be forced to None because is_no_data=True
        "obs_age_sec": 5,
        "is_no_data": True,
        "journey_uid": "jv2_0000000000000010",
        "operator_uid": "fv:DB",
        "split_role": SplitRole.NONE.value,
        "level_tag": "surface",
        "stop_cluster_id": "sc_surface_10",
        "license_tag": "cc_by_4",
        "source_frame_ts_ms": ts * 1000,
        "stop_sequence": 1,
        "event_kind": "dep",
    }
    enc1 = SilverDeltaEncoder(tmp_path, zstd_level=3)
    assert enc1.ingest_rows([row_a], bucket_ts_sec=ts) == 1
    p1 = enc1.flush_all()[0]
    assert p1.name == "rt_deltas_part-000.parquet"
    t1 = pq.read_table(p1)
    assert t1.column("pred_sec").to_pylist() == [None]
    assert t1.column("delay_mod60_sec").to_pylist() == [None]

    # Restarted encoder must NOT overwrite part-000.parquet
    enc2 = SilverDeltaEncoder(tmp_path, zstd_level=3, state_ttl_sec=60)
    row_b = dict(row_a, is_no_data=False, pred_sec=120, delay_mod60_sec=0)
    assert enc2.ingest_rows([row_b], bucket_ts_sec=ts + 300) == 1
    p2 = enc2.flush_all()[0]
    assert p2.name == "rt_deltas_part-001.parquet"
    assert p1.exists()

    # Third encoder compacts into part-001.parquet (still <= 2 files/hr)
    enc3 = SilverDeltaEncoder(tmp_path, zstd_level=3)
    row_c = dict(row_b, pred_sec=180)
    assert enc3.ingest_rows([row_c], bucket_ts_sec=ts + 600) == 1
    enc3.flush_all()
    assert len(list(p1.parent.glob("rt_deltas_part-*.parquet"))) == 2
    assert pq.read_table(p2).num_rows == 2

    # TTL eviction removes stale keys
    enc2.ingest_rows([dict(row_b, journey_uid="jv2_fresh")], bucket_ts_sec=ts + 1000)
    assert ("cc_by_4", "jv2_0000000000000010", "sc_surface_10", 1, "dep") not in enc2._prior_state


def test_pb_decoder_rejects_truncated_length_delimited() -> None:
    # Field 1 (header), wire type 2 (length-delimited), length=50, only 3 bytes follow
    truncated = bytes([0x0A, 50, 0x01, 0x02, 0x03])
    with pytest.raises(ValueError, match="truncated length-delimited field"):
        decode_feed_message(truncated)


def test_high_latitude_clique_east_west_neighbors() -> None:
    # Hamburg (~53.55°N): Δlon=0.0018° is ~119m east-west (well within 150m)
    stops = [
        StopPoint("hh:a", "Hamburg Hbf", 53.5527, 10.0060, "surface"),
        StopPoint("hh:b", "Hamburg Hbf", 53.5527, 10.0078, "surface"),
    ]
    res = build_stop_clusters(stops, radius_m=150.0)
    assert res.stop_to_cluster["hh:a"] == res.stop_to_cluster["hh:b"]
    assert res.max_diameter_m <= 150.0


def test_verify_license_isolation_catches_opaque_ob_payload(tmp_path: Path) -> None:
    open_dir = tmp_path / "bronze/license=cc_by_4/dt=2026-12-21/hr=10"
    open_dir.mkdir(parents=True)
    leaked = open_dir / "raw_5min_1797854400_deadbeef1234.json.zst"
    ob_payload = json.dumps({"polled_evas": ["8000105"], "records": [{"eva": "8000105", "dm": 5.0}]}).encode()
    leaked.write_bytes(compress_zst(ob_payload))
    res = _verify_license_isolation(tmp_path)
    assert res["passed"] is False
    assert any(v.startswith("ob_payload_in_open:") for v in res["violations"])


def test_rclone_cmd_excludes_all_rtrp_and_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SSL_CERT_FILE", "/tmp/test-ca.pem")
    cfg = ArchiverConfig(out_dir=tmp_path, r2_remote="r2", r2_bucket="example-bucket", upload_r2=True)
    cmd = build_rclone_upload_cmd(tmp_path, cfg)
    for pat in ("*.rtrp.zlib", "*.rtrp", "*.rtrp.zst", "*.tmp", ".archiver_state.json*"):
        assert pat in cmd


def test_default_zstd_level_9_and_silver_stays_3(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("RTR_ARCHIVER_ZSTD_LEVEL", raising=False)
    assert DEFAULT_ZSTD_LEVEL == 9
    assert DEFAULT_SILVER_ZSTD_LEVEL == 3

    cfg_default = ArchiverConfig.from_env(out_dir=tmp_path)
    assert cfg_default.zstd_level == 9
    assert cfg_default.silver_zstd_level == 3
    assert BronzeWriter(tmp_path).zstd_level == 9
    assert SilverDeltaEncoder(tmp_path).zstd_level == 3

    monkeypatch.setenv("RTR_ARCHIVER_ZSTD_LEVEL", "6")
    cfg_env = ArchiverConfig.from_env(out_dir=tmp_path)
    assert cfg_env.zstd_level == 6
    assert cfg_env.silver_zstd_level == 3

    cfg_cli = ArchiverConfig.from_env(out_dir=tmp_path, zstd_level=12)
    assert cfg_cli.zstd_level == 12
    assert cfg_cli.silver_zstd_level == 3


@pytest.mark.parametrize("bad_level", [0, -1, 20, 99, True, False, 3.5, 9.0, "3.5", "", "abc"])
def test_invalid_zstd_level_rejected(bad_level: object, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        validate_zstd_level(bad_level)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compress_zst(b"hello", level=bad_level)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ArchiverConfig(out_dir=tmp_path, zstd_level=bad_level)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BronzeWriter(tmp_path, zstd_level=bad_level)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SilverDeltaEncoder(tmp_path, zstd_level=bad_level)  # type: ignore[arg-type]


def test_invalid_zstd_level_env_and_cli_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RTR_ARCHIVER_ZSTD_LEVEL", "25")
    with pytest.raises(ValueError, match="out of range"):
        ArchiverConfig.from_env(out_dir=tmp_path)

    monkeypatch.delenv("RTR_ARCHIVER_ZSTD_LEVEL", raising=False)
    for bad_arg in ("0", "20", "-3", "nope"):
        with pytest.raises(SystemExit) as exc_info:
            archiver_main(["--out-dir", str(tmp_path), "--zstd-level", bad_arg, "--dry-run"])
        assert exc_info.value.code == 2


def test_openboards_license_isolation_enforced_in_config(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="commercial_gated"):
        ArchiverConfig(out_dir=tmp_path, openboards_license="cc_by_4")


def test_compress_decompress_subprocess_sets_explicit_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess as sp

    import pipeline.archiver.archiver as arch_mod

    seen_timeouts: list[float] = []

    def fake_run(cmd: list[str], **kwargs: object) -> sp.CompletedProcess[bytes]:
        assert "timeout" in kwargs
        seen_timeouts.append(float(kwargs["timeout"]))  # type: ignore[arg-type]
        return sp.CompletedProcess(cmd, 0, stdout=b"ok", stderr=b"")

    monkeypatch.setattr(arch_mod, "_zstd", None)
    monkeypatch.setattr(arch_mod.shutil, "which", lambda _name: "/usr/bin/zstd")
    monkeypatch.setattr(arch_mod.subprocess, "run", fake_run)

    assert compress_zst(b"abc", level=9, timeout_sec=12.5) == b"ok"
    assert decompress_zst(b"xyz", timeout_sec=7.5) == b"ok"
    assert seen_timeouts == [12.5, 7.5]


class _FakeHttpResponse:
    def __init__(self, payload: bytes, *, status: int = 200, headers: dict[str, str] | None = None) -> None:
        self._payload = payload
        self._status = status
        self.headers = headers or {}

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def getcode(self) -> int:
        return self._status

    def read(self) -> bytes:
        return self._payload


def _make_pb_bytes(ts_sec: int, dep_delay_sec: int) -> bytes:
    return encode_feed_message(
        DecodedFeed(
            header_timestamp=ts_sec,
            trip_updates=[
                TripUpdateRec(
                    entity_id="e1",
                    trip_id="t1",
                    route_id="ICE 512",
                    start_date="20261221",
                    stop_time_updates=[
                        StopTimeUpdateRec(
                            stop_sequence=1,
                            stop_id="8000105",
                            dep_delay_sec=dep_delay_sec,
                            dep_time_sec=ts_sec + 60,
                        ),
                    ],
                )
            ],
        )
    )


def _make_ob_bytes(ts_sec: int, dm: float) -> bytes:
    return json.dumps(
        {
            "polled_evas": ["8000207"],
            "records": [
                {
                    "eva": "8000207",
                    "b": "a",
                    "dt": "2026-12-21",
                    "cat": "IC",
                    "ln": "IC 2040",
                    "sm": 527,
                    "ts": ts_sec,
                    "dm": dm,
                }
            ],
        }
    ).encode("utf-8")


def test_shadow_loop_writes_bronze_silver_and_isolates_openboards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pipeline.archiver.archiver as arch_mod

    base_ts = 1797854400  # top of UTC hour
    pb_frames = [_make_pb_bytes(base_ts + i * 300, 60 + i * 60) for i in range(3)]
    ob_frames = [_make_ob_bytes(base_ts + i * 300, 1.0 + i * 2.0) for i in range(3)]
    pb_idx = {"i": 0}
    ob_idx = {"i": 0}
    seen_timeouts: list[float] = []

    def fake_urlopen(req: object, timeout: float | None = None) -> _FakeHttpResponse:
        assert timeout is not None and timeout > 0
        seen_timeouts.append(timeout)
        idx = pb_idx["i"]
        pb_idx["i"] += 1
        return _FakeHttpResponse(pb_frames[idx], headers={"ETag": f'"v{idx}"'})

    def fake_ob_fetcher() -> bytes:
        idx = ob_idx["i"]
        ob_idx["i"] += 1
        return ob_frames[idx]

    monkeypatch.setattr(arch_mod.urllib.request, "urlopen", fake_urlopen)
    tick_clock = {"t": base_ts}

    def fake_time() -> float:
        val = float(tick_clock["t"])
        tick_clock["t"] += 300
        return val

    monkeypatch.setattr(arch_mod.time, "time", fake_time)

    cfg = ArchiverConfig(
        out_dir=tmp_path,
        gtfs_rt_url="https://example.invalid/gtfs-rt.pb",
        gtfs_rt_license="cc_by_sa_4",
        zstd_level=9,
        silver_zstd_level=3,
        http_timeout_sec=11.0,
        upload_r2=False,
    )
    summaries = run_shadow_loop(
        cfg,
        interval_sec=1,
        max_iterations=3,
        openboards_fetcher=fake_ob_fetcher,
        sleep_fn=lambda _s: None,
    )

    assert len(summaries) == 3
    assert seen_timeouts == [11.0, 11.0, 11.0]
    for s in summaries:
        assert s["zstd_level"] == 9
        assert s["silver_zstd_level"] == 3
        assert s["written"] is True
        assert s["openboards"]["enabled"] is True
        assert s["openboards"]["written"] is True
        assert s["openboards"]["license_tag"] == COMMERCIAL_GATED_TAG
        assert s["silver_max_files_per_hour"] <= 2

    open_bronze = sorted((tmp_path / "bronze/license=cc_by_sa_4").rglob("*.pb.zst"))
    ob_bronze = sorted((tmp_path / "bronze/license=commercial_gated").rglob("*.json.zst"))
    assert len(open_bronze) == 3
    assert len(ob_bronze) == 3

    open_silver = sorted((tmp_path / "silver/license=cc_by_sa_4").rglob("rt_deltas_part-*.parquet"))
    ob_silver = sorted((tmp_path / "silver/license=commercial_gated").rglob("rt_deltas_part-*.parquet"))
    assert 1 <= len(open_silver) <= 2
    assert 1 <= len(ob_silver) <= 2

    # All 3 distinct ticks compacted cleanly into <= 2 Parquet files per license
    open_rows = sum(pq.read_table(p).num_rows for p in open_silver)
    ob_rows = sum(pq.read_table(p).num_rows for p in ob_silver)
    assert open_rows == 3
    assert ob_rows == 3

    isolation = _verify_license_isolation(tmp_path)
    assert isolation["passed"] is True, isolation["violations"]


def test_shadow_once_openboards_url_uses_timeout_and_isolates_payload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pipeline.archiver.archiver as arch_mod

    ts = 1797854400
    pb_url = "https://example.invalid/feed.pb"
    ob_url = "https://example.invalid/openboards.json"
    calls: list[tuple[str, float]] = []

    def fake_urlopen(req: object, timeout: float | None = None) -> _FakeHttpResponse:
        url = req.full_url  # type: ignore[attr-defined]
        assert timeout is not None and timeout > 0
        calls.append((url, timeout))
        if url == pb_url:
            return _FakeHttpResponse(_make_pb_bytes(ts, 120))
        if url == ob_url:
            return _FakeHttpResponse(_make_ob_bytes(ts, 4.0))
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(arch_mod.urllib.request, "urlopen", fake_urlopen)
    cfg = ArchiverConfig(
        out_dir=tmp_path,
        gtfs_rt_url=pb_url,
        gtfs_rt_license="cc_by_sa_4",
        openboards_url=ob_url,
        http_timeout_sec=9.0,
        upload_r2=False,
    )
    summary = run_shadow_once(cfg, ts_sec=ts)
    assert calls == [(pb_url, 9.0), (ob_url, 9.0)]
    assert summary["written"] is True
    assert summary["openboards"]["enabled"] is True
    assert summary["openboards"]["written"] is True
    assert "license=commercial_gated" in str(summary["openboards"]["bronze_path"])
    assert "license=cc_by_sa_4" in str(summary["bronze_path"])
    assert _verify_license_isolation(tmp_path)["passed"] is True

    # Second call with 304 skips Silver write cleanly
    monkeypatch.setattr(
        arch_mod.urllib.request,
        "urlopen",
        lambda _req, timeout=None: _FakeHttpResponse(b"", status=304),
    )
    summary_304 = run_shadow_once(cfg, ts_sec=ts + 300)
    assert summary_304["reason"] == "not_modified_304"
    assert summary_304["silver_rows_seen"] == 0
    assert summary_304["silver_files_written"] == []


@pytest.mark.parametrize("bad_timeout", [0.0, -1.0, float("nan"), float("inf"), float("-inf"), True])
def test_invalid_timeout_rejects_nan_inf_and_nonpositive(bad_timeout: float, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ArchiverConfig(out_dir=tmp_path, http_timeout_sec=bad_timeout)
    with pytest.raises(ValueError):
        compress_zst(b"abc", level=9, timeout_sec=bad_timeout)
    with pytest.raises(ValueError):
        decompress_zst(b"abc", timeout_sec=bad_timeout)


def test_compress_zst_pyarrow_fallback_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    import pipeline.archiver.archiver as arch_mod

    monkeypatch.setattr(arch_mod, "_zstd", None)
    monkeypatch.setattr(arch_mod.shutil, "which", lambda _name: None)

    payload = b"resilient-transit-router-zstd-fallback-" * 50
    comp = compress_zst(payload, level=9)
    assert len(comp) < len(payload)
    assert decompress_zst(comp) == payload


def test_fetch_does_not_mutate_validators_on_write_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pipeline.archiver.archiver as arch_mod

    url = "https://example.invalid/fail-write.pb"
    bw = BronzeWriter(tmp_path, zstd_level=9)
    monkeypatch.setattr(
        arch_mod.urllib.request,
        "urlopen",
        lambda _req, timeout=None: _FakeHttpResponse(
            b"payload-bytes",
            headers={"ETag": '"new-etag"', "Last-Modified": "Mon, 21 Dec 2026 15:00:00 GMT"},
        ),
    )

    def boom(**_kwargs: object) -> object:
        raise OSError("disk full")

    monkeypatch.setattr(bw, "write_frame", boom)
    with pytest.raises(OSError, match="disk full"):
        bw.fetch_and_write_conditional_with_payload(
            url=url,
            license_tag="cc_by_4",
            fmt="pb",
            captured_ts=1797854400,
        )
    st = bw._validators[url]
    assert st.etag is None
    assert st.last_modified is None
    assert st.last_sha256 is None


def test_shadow_once_isolates_malformed_pb_invalid_ob_and_fetch_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import urllib.error

    import pipeline.archiver.archiver as arch_mod

    ts = 1797854400
    pb_url = "https://example.invalid/feed.pb"

    # Case A: malformed PB bytes -> gtfs_rt_decode_error, OpenBoards still writes & flushes
    dir_a = tmp_path / "case_a"
    monkeypatch.setattr(
        arch_mod.urllib.request,
        "urlopen",
        lambda _req, timeout=None: _FakeHttpResponse(b"\x0A\x32\x01\x02\x03"),
    )
    cfg_a = ArchiverConfig(out_dir=dir_a, gtfs_rt_url=pb_url, upload_r2=False)
    sum_a = run_shadow_once(cfg_a, openboards_fetcher=lambda: _make_ob_bytes(ts, 2.0), ts_sec=ts)
    assert any(e.startswith("gtfs_rt_decode_error:") for e in sum_a["errors"])
    assert sum_a["openboards"]["written"] is True
    assert sum_a["openboards"]["silver_rows_emitted"] == 1
    assert len(sum_a["silver_files_written"]) == 1
    assert "license=commercial_gated" in sum_a["silver_files_written"][0]

    # Case B: invalid OB JSON -> openboards_decode_error, GTFS-RT still writes & flushes
    dir_b = tmp_path / "case_b"
    monkeypatch.setattr(
        arch_mod.urllib.request,
        "urlopen",
        lambda _req, timeout=None: _FakeHttpResponse(_make_pb_bytes(ts, 120)),
    )
    cfg_b = ArchiverConfig(out_dir=dir_b, gtfs_rt_url=pb_url, upload_r2=False)
    sum_b = run_shadow_once(cfg_b, openboards_fetcher=lambda: b"{not-valid-json", ts_sec=ts)
    assert any(e.startswith("openboards_decode_error:") for e in sum_b["errors"])
    assert sum_b["openboards"]["error"] is not None
    assert sum_b["written"] is True
    assert sum_b["silver_rows_emitted"] == 1
    assert len(sum_b["silver_files_written"]) == 1
    assert "license=cc_by_sa_4" in sum_b["silver_files_written"][0]

    # Case C: GTFS-RT fetch raises URLError -> OpenBoards still writes & flushes
    dir_c = tmp_path / "case_c"

    def raise_url_error(_req: object, timeout: float | None = None) -> object:
        raise urllib.error.URLError("connection reset")

    monkeypatch.setattr(arch_mod.urllib.request, "urlopen", raise_url_error)
    cfg_c = ArchiverConfig(out_dir=dir_c, gtfs_rt_url=pb_url, upload_r2=False)
    sum_c = run_shadow_once(cfg_c, openboards_fetcher=lambda: _make_ob_bytes(ts, 3.0), ts_sec=ts)
    assert any(e.startswith("gtfs_rt_fetch_error:") for e in sum_c["errors"])
    assert sum_c["reason"] == "error"
    assert sum_c["openboards"]["written"] is True
    assert sum_c["openboards"]["silver_rows_emitted"] == 1
    assert len(sum_c["silver_files_written"]) == 1


def test_shadow_loop_dedup_delta_suppression_and_transient_error_guard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pipeline.archiver.archiver as arch_mod

    base_ts = 1797854400
    pb0 = _make_pb_bytes(base_ts, 60)
    # Identical payload (duplicate_sha256)
    pb1 = pb0
    # Different header_timestamp (new sha256) but IDENTICAL delay/time -> Silver delta MUST be 0
    pb2 = encode_feed_message(
        DecodedFeed(
            header_timestamp=base_ts + 600,
            trip_updates=[
                TripUpdateRec(
                    entity_id="e1",
                    trip_id="t1",
                    route_id="ICE 512",
                    start_date="20261221",
                    stop_time_updates=[
                        StopTimeUpdateRec(
                            stop_sequence=1,
                            stop_id="8000105",
                            dep_delay_sec=60,
                            dep_time_sec=base_ts + 60,
                        ),
                    ],
                )
            ],
        )
    )
    ob0 = _make_ob_bytes(base_ts, 1.0)
    ob1 = ob0  # exact dup
    ob2 = _make_ob_bytes(base_ts + 600, 1.0)  # new json sha256, same delay dm=1.0 -> 0 delta rows

    pb_seq = [pb0, pb1, pb2]
    ob_seq = [ob0, ob1, ob2]
    idx = {"pb": 0, "ob": 0}
    monkeypatch.setattr(arch_mod.time, "time", lambda: float(base_ts))
    monkeypatch.setattr(
        arch_mod.urllib.request,
        "urlopen",
        lambda _req, timeout=None: _FakeHttpResponse(pb_seq[idx["pb"]]),
    )

    cfg = ArchiverConfig(
        out_dir=tmp_path,
        gtfs_rt_url="https://example.invalid/feed.pb",
        upload_r2=False,
    )
    bronze = BronzeWriter(tmp_path, zstd_level=9)
    silver = SilverDeltaEncoder(tmp_path, zstd_level=3)

    def next_ob() -> bytes:
        return ob_seq[idx["ob"]]

    s0 = run_shadow_once(cfg, bronze=bronze, silver=silver, openboards_fetcher=next_ob, ts_sec=base_ts)
    assert s0["written"] is True and s0["silver_rows_emitted"] == 2

    idx["pb"], idx["ob"] = 1, 1
    s1 = run_shadow_once(cfg, bronze=bronze, silver=silver, openboards_fetcher=next_ob, ts_sec=base_ts + 300)
    assert s1["reason"] == "duplicate_sha256"
    assert s1["openboards"]["reason"] == "duplicate_sha256"
    assert s1["silver_rows_seen"] == 0
    assert s1["silver_rows_emitted"] == 0

    idx["pb"], idx["ob"] = 2, 2
    s2 = run_shadow_once(cfg, bronze=bronze, silver=silver, openboards_fetcher=next_ob, ts_sec=base_ts + 600)
    assert s2["written"] is True
    assert s2["openboards"]["written"] is True
    assert s2["silver_rows_seen"] == 2
    assert s2["silver_rows_emitted"] == 0

    # Transient unexpected exception inside run_shadow_loop must not kill the loop
    calls = {"n": 0}
    real_once = arch_mod.run_shadow_once

    def flaky_once(*args: object, **kwargs: object) -> dict[str, object]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient boom")
        return real_once(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(arch_mod, "run_shadow_once", flaky_once)
    idx["pb"], idx["ob"] = 1, 1
    loop_res = run_shadow_loop(
        cfg,
        interval_sec=1,
        max_iterations=2,
        openboards_fetcher=next_ob,
        sleep_fn=lambda _s: None,
    )
    assert loop_res[0]["mode"] == "shadow_loop_error"
    assert "transient boom" in loop_res[0]["error"]
    assert loop_res[1]["mode"] == "shadow_once"


def test_backfill_verify_cli_rejects_invalid_zstd_level(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from pipeline.archiver.backfill_verify import main as bv_main

    monkeypatch.setattr(sys, "argv", ["backfill_verify", "--zstd-level", "25"])
    with pytest.raises(SystemExit) as exc_info:
        bv_main()
    assert exc_info.value.code == 2

