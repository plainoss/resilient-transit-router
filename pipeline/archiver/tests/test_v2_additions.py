"""Tests for Phase 1/3 archiver v2 additions: cc0, 18-col source_id, state persistence, SIRI-ET XML."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from pipeline.archiver.archiver import BronzeWriter, SilverDeltaEncoder
from pipeline.archiver.schema import (
    OPEN_LICENSE_TAGS,
    SILVER_SCHEMA,
    license_prefix,
    validate_license_tag,
)
from pipeline.archiver.siri_et_decoder import (
    extract_silver_rows_from_siri_xml,
    normalize_stop_point_ref,
    parse_siri_et_calls,
)

SAMPLE_SIRI_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<Siri xmlns="http://www.siri.org.uk/siri" version="2.0">
  <ServiceDelivery>
    <ResponseTimestamp>2026-12-24T10:00:00+00:00</ResponseTimestamp>
    <EstimatedTimetableDelivery>
      <EstimatedJourneyVersionFrame>
        <EstimatedVehicleJourney>
          <LineRef>ICE 512</LineRef>
          <FramedVehicleJourneyRef>
            <DataFrameRef>2026-12-24T09:00:00+00:00</DataFrameRef>
            <DatedVehicleJourneyRef>-123456-2026-12-24T09:00:00+00:00</DatedVehicleJourneyRef>
          </FramedVehicleJourneyRef>
          <OperatorRef>DB</OperatorRef>
          <ProductCategoryRef>ICE</ProductCategoryRef>
          <IsCompleteStopSequence>true</IsCompleteStopSequence>
          <EstimatedCalls>
            <EstimatedCall>
              <StopPointRef>de:06412:10_G</StopPointRef>
              <VisitNumber>1</VisitNumber>
              <AimedDepartureTime>2026-12-24T10:05:00+00:00</AimedDepartureTime>
              <ExpectedDepartureTime>2026-12-24T10:08:00+00:00</ExpectedDepartureTime>
              <DeparturePlatformName>9</DeparturePlatformName>
              <DepartureBoardingActivity>boarding</DepartureBoardingActivity>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>000008100009</StopPointRef>
              <Order>2</Order>
              <AimedArrivalTime>2026-12-24T11:00:00+00:00</AimedArrivalTime>
              <ExpectedArrivalTime>2026-12-24T11:05:00+00:00</ExpectedArrivalTime>
              <ArrivalPlatformName>3</ArrivalPlatformName>
              <ArrivalBoardingActivity>noAlighting</ArrivalBoardingActivity>
              <AimedDepartureTime>2026-12-24T11:02:00+00:00</AimedDepartureTime>
              <DepartureBoardingActivity>noBoarding</DepartureBoardingActivity>
              <ExtraCall>true</ExtraCall>
            </EstimatedCall>
          </EstimatedCalls>
        </EstimatedVehicleJourney>
        <EstimatedVehicleJourney>
          <LineRef>IC 2010</LineRef>
          <DatedVehicleJourneyRef>-999-2026-12-24T09:30:00+00:00</DatedVehicleJourneyRef>
          <OperatorRef>DB</OperatorRef>
          <Cancellation>true</Cancellation>
          <EstimatedCalls>
            <EstimatedCall>
              <StopPointRef>de:09162:10</StopPointRef>
              <Order>1</Order>
              <AimedDepartureTime>2026-12-24T10:15:00+00:00</AimedDepartureTime>
            </EstimatedCall>
          </EstimatedCalls>
        </EstimatedVehicleJourney>
      </EstimatedJourneyVersionFrame>
    </EstimatedTimetableDelivery>
  </ServiceDelivery>
</Siri>
"""


def test_cc0_and_18_col_silver_schema_parity() -> None:
    assert "cc0" in OPEN_LICENSE_TAGS
    assert validate_license_tag("CC0") == "cc0"
    assert license_prefix("cc0") == "license=cc0"
    assert len(SILVER_SCHEMA) == 18
    assert SILVER_SCHEMA.names[-1] == "source_id"
    assert SILVER_SCHEMA.field("source_id").nullable is True


def test_bronze_writer_xml_and_feed_partition(tmp_path: Path) -> None:
    writer = BronzeWriter(tmp_path, persist_state=False)
    res = writer.write_frame(
        payload=b"<Siri/>",
        license_tag="cc_by_4",
        fmt="xml",
        captured_ts=1_798_106_400,
        feed_id="siri_hasaname",
    )
    assert res.written
    assert res.path is not None
    p_str = res.path.as_posix()
    assert "license=cc_by_4/feed=siri_hasaname/dt=" in p_str
    assert p_str.endswith(".xml.zst")

    with pytest.raises(ValueError):
        writer.write_frame(
            payload=b"<Siri/>",
            license_tag="cc_by_4",
            fmt="xml",
            captured_ts=1_798_106_401,
            feed_id="../escape",
        )


def test_silver_prior_state_persists_across_restart(tmp_path: Path) -> None:
    row = {
        "pred_sec": 120,
        "actual_sec": None,
        "delay_mod60_sec": 0,
        "obs_age_sec": 5,
        "is_no_data": False,
        "journey_uid": "jv2_test",
        "operator_uid": "siri_hasaname:DB",
        "split_role": "none",
        "lineage_parent_uid": None,
        "split_group_id": None,
        "level_tag": "surface",
        "stop_cluster_id": "de:06412:10",
        "ifopt_id": "de:06412:10",
        "license_tag": "cc_by_4",
        "source_frame_ts_ms": 1_798_106_400_000,
        "stop_sequence": 1,
        "event_kind": "dep",
        "source_id": "siri_hasaname",
    }
    enc1 = SilverDeltaEncoder(tmp_path, persist_state=True)
    assert enc1.ingest_rows([row], bucket_ts_sec=1_798_106_400) == 1
    files = enc1.flush_all()
    assert len(files) == 1
    tbl = pq.read_table(files[0])
    assert tbl.num_columns == 18
    assert tbl.column("source_id").to_pylist() == ["siri_hasaname"]

    # Simulated process restart: unchanged row must NOT be re-emitted.
    enc2 = SilverDeltaEncoder(tmp_path, persist_state=True)
    assert enc2.ingest_rows([row], bucket_ts_sec=1_798_106_700) == 0

    # Different source_id with same key emits cleanly without colliding.
    row_other_src = {**row, "source_id": "other_cc_by"}
    assert enc2.ingest_rows([row_other_src], bucket_ts_sec=1_798_106_700) == 1


def test_siri_et_decoder_parses_verified_tags_and_guards_xxe() -> None:
    assert normalize_stop_point_ref("de:06412:10_G") == "de:06412:10"
    assert normalize_stop_point_ref("000008100009") == "8100009"
    assert normalize_stop_point_ref("at:123:45") == "at:123:45"

    sched_plats = {("-123456-2026-12-24T09:00:00+00:00", "de:06412:10", 1): "7"}
    resp_ms, calls = parse_siri_et_calls(
        SAMPLE_SIRI_XML,
        frame_ts_sec=1_798_106_410,
        scheduled_platforms=sched_plats,
    )
    assert resp_ms == 1_798_106_400_000
    assert len(calls) == 3

    c1, c2, c3 = calls
    assert c1.stop_point_norm == "de:06412:10"
    assert c1.dep_platform == "9"
    assert c1.dep_platform_swapped is True
    assert c1.is_complete_stop_seq is True

    assert c2.stop_point_norm == "8100009"
    assert c2.arr_platform == "3"
    assert c2.no_alighting is True
    assert c2.no_boarding is True
    assert c2.extra_call is True

    assert c3.cancelled_trip is True

    silver_rows = extract_silver_rows_from_siri_xml(
        SAMPLE_SIRI_XML,
        frame_ts_sec=1_798_106_410,
        scheduled_platforms=sched_plats,
    )
    # c1 has dep; c2 has arr + dep; c3 has dep => 4 rows.
    assert len(silver_rows) == 4
    assert all(r["license_tag"] == "cc_by_4" for r in silver_rows)
    assert all(r["source_id"] == "siri_hasaname" for r in silver_rows)
    assert {r["event_kind"] for r in silver_rows} == {"arr", "dep"}
    c1_row = silver_rows[0]
    assert c1_row["pred_sec"] == 180
    assert c1_row["obs_age_sec"] == 10
    assert c1_row["is_no_data"] is False
    # c2 arr/dep have noAlighting/noBoarding => is_no_data=True, pred_sec=None
    assert silver_rows[1]["is_no_data"] is True
    assert silver_rows[1]["pred_sec"] is None
    assert silver_rows[2]["is_no_data"] is True
    # c3 cancelled => is_no_data=True
    assert silver_rows[3]["is_no_data"] is True

    with pytest.raises(ValueError, match="DOCTYPE|ENTITY"):
        parse_siri_et_calls(b"<!DOCTYPE foo [<!ENTITY x 'y'>]><Siri/>", frame_ts_sec=1)

    padded_xxe = b"<!-- " + b"x" * 6000 + b" --><!DOCTYPE foo [<!ENTITY x 'y'>]><Siri/>"
    with pytest.raises(ValueError, match="DOCTYPE|ENTITY"):
        parse_siri_et_calls(padded_xxe, frame_ts_sec=1)

    with pytest.raises(ValueError, match="cc_by_4"):
        extract_silver_rows_from_siri_xml(
            SAMPLE_SIRI_XML,
            frame_ts_sec=1_798_106_410,
            license_tag="cc_by_sa_4",
        )


def test_silver_compaction_upgrades_legacy_17_col_parquet(tmp_path: Path) -> None:
    import pyarrow as pa
    from pipeline.archiver.archiver import ArchiverConfig, build_rclone_upload_cmd

    legacy_schema = pa.schema(list(SILVER_SCHEMA)[:-1])
    part_dir = tmp_path / "silver/license=cc_by_sa_4/dt=2026-12-24/hr=10"
    part_dir.mkdir(parents=True)
    legacy_row = {
        "pred_sec": 60,
        "actual_sec": None,
        "delay_mod60_sec": 0,
        "obs_age_sec": 5,
        "is_no_data": False,
        "journey_uid": "jv2_legacy",
        "operator_uid": "gtfs_de:DB",
        "split_role": "none",
        "lineage_parent_uid": None,
        "split_group_id": None,
        "level_tag": "surface",
        "stop_cluster_id": "de:06412:10",
        "ifopt_id": "de:06412:10",
        "license_tag": "cc_by_sa_4",
        "source_frame_ts_ms": 1_798_106_400_000,
        "stop_sequence": 1,
        "event_kind": "dep",
    }
    pq.write_table(pa.Table.from_pylist([legacy_row], schema=legacy_schema), part_dir / "rt_deltas_part-000.parquet")
    pq.write_table(pa.Table.from_pylist([legacy_row], schema=legacy_schema), part_dir / "rt_deltas_part-001.parquet")

    enc = SilverDeltaEncoder(tmp_path, persist_state=True)
    new_row = {**legacy_row, "journey_uid": "jv2_new", "source_id": "gtfs_de_rt"}
    assert enc.ingest_rows([new_row], bucket_ts_sec=1_798_106_400) == 1
    written = enc.flush_all()
    assert len(written) == 1
    merged = pq.read_table(written[0])
    assert merged.num_columns == 18
    assert merged.num_rows == 2
    assert merged.column("source_id").to_pylist() == [None, "gtfs_de_rt"]

    cmd = build_rclone_upload_cmd(tmp_path, ArchiverConfig(out_dir=tmp_path, r2_remote="r2", r2_bucket="bkt"))
    assert ".silver_prior_state.json*" in cmd
