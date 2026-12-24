"""Tests for Phase 3b daily Bronze -> gold_daily/v2 compactor."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from pipeline.archiver.gold_compactor import (
    GOLD_STOP_OUTCOME_SCHEMA,
    StaticSourceSpec,
    compact_bronze_day,
)
from pipeline.archiver.pb_decoder import (
    STOP_REL_NO_DATA,
    STOP_REL_SKIPPED,
    TRIP_REL_CANCELED,
    DecodedFeed,
    StopTimeUpdateRec,
    TripUpdateRec,
    encode_feed_message,
)


def _make_static_gtfs_zip(path: Path) -> Path:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "agency.txt",
            "agency_id,agency_name\nDB_FV,DB Fernverkehr AG\n",
        )
        zf.writestr(
            "routes.txt",
            "route_id,agency_id,route_short_name,route_type\nR1,DB_FV,ICE 512,101\n",
        )
        zf.writestr(
            "trips.txt",
            "route_id,trip_id,trip_short_name\nR1,T_ICE_512,ICE 512\n",
        )
        zf.writestr(
            "stops.txt",
            "stop_id,stop_name,platform_code\n8000105,Frankfurt Hbf,7\nde:06412:10,Frankfurt Hbf,7\n",
        )
    path.write_bytes(buf.getvalue())
    return path


def test_compact_siri_day_synthesizes_arr_dep_cancel_platform_and_is_final(tmp_path: Path) -> None:
    bronze = tmp_path / "bronze"
    day_dir = bronze / "license=cc_by_4" / "feed=siri_hasaname" / "dt=2026-12-24" / "hr=10"
    day_dir.mkdir(parents=True)

    f1 = b"""<?xml version="1.0" encoding="UTF-8"?>
<Siri xmlns="http://www.siri.org.uk/siri" version="2.0">
  <ServiceDelivery>
    <ResponseTimestamp>2026-12-24T10:00:00+00:00</ResponseTimestamp>
    <EstimatedTimetableDelivery>
      <EstimatedJourneyVersionFrame>
        <EstimatedVehicleJourney>
          <LineRef>ICE 512</LineRef>
          <DatedVehicleJourneyRef>J1</DatedVehicleJourneyRef>
          <OperatorRef>DB</OperatorRef>
          <ProductCategoryRef>ICE</ProductCategoryRef>
          <EstimatedCalls>
            <EstimatedCall>
              <StopPointRef>de:06412:10_G</StopPointRef>
              <VisitNumber>1</VisitNumber>
              <AimedArrivalTime>2026-12-24T10:20:00+00:00</AimedArrivalTime>
              <ExpectedArrivalTime>2026-12-24T10:23:00+00:00</ExpectedArrivalTime>
              <ArrivalPlatformName>7</ArrivalPlatformName>
              <AimedDepartureTime>2026-12-24T10:25:00+00:00</AimedDepartureTime>
              <ExpectedDepartureTime>2026-12-24T10:28:00+00:00</ExpectedDepartureTime>
              <DeparturePlatformName>7</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>000008000105</StopPointRef>
              <VisitNumber>2</VisitNumber>
              <AimedDepartureTime>2026-12-24T10:40:00+00:00</AimedDepartureTime>
              <DepartureBoardingActivity>noBoarding</DepartureBoardingActivity>
            </EstimatedCall>
          </EstimatedCalls>
        </EstimatedVehicleJourney>
      </EstimatedJourneyVersionFrame>
    </EstimatedTimetableDelivery>
  </ServiceDelivery>
</Siri>
"""
    f2 = b"""<?xml version="1.0" encoding="UTF-8"?>
<Siri xmlns="http://www.siri.org.uk/siri" version="2.0">
  <ServiceDelivery>
    <ResponseTimestamp>2026-12-24T10:10:00+00:00</ResponseTimestamp>
    <EstimatedTimetableDelivery>
      <EstimatedJourneyVersionFrame>
        <EstimatedVehicleJourney>
          <LineRef>ICE 512</LineRef>
          <DatedVehicleJourneyRef>J1</DatedVehicleJourneyRef>
          <OperatorRef>DB</OperatorRef>
          <ProductCategoryRef>ICE</ProductCategoryRef>
          <EstimatedCalls>
            <EstimatedCall>
              <StopPointRef>de:06412:10_G</StopPointRef>
              <VisitNumber>1</VisitNumber>
              <AimedArrivalTime>2026-12-24T10:20:00+00:00</AimedArrivalTime>
              <ExpectedArrivalTime>2026-12-24T10:25:00+00:00</ExpectedArrivalTime>
              <ArrivalPlatformName>9</ArrivalPlatformName>
              <AimedDepartureTime>2026-12-24T10:25:00+00:00</AimedDepartureTime>
              <ExpectedDepartureTime>2026-12-24T10:30:00+00:00</ExpectedDepartureTime>
              <DeparturePlatformName>9</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>000008000105</StopPointRef>
              <VisitNumber>2</VisitNumber>
              <AimedDepartureTime>2026-12-24T10:40:00+00:00</AimedDepartureTime>
              <DepartureBoardingActivity>noBoarding</DepartureBoardingActivity>
              <ArrivalBoardingActivity>noAlighting</ArrivalBoardingActivity>
            </EstimatedCall>
          </EstimatedCalls>
        </EstimatedVehicleJourney>
      </EstimatedJourneyVersionFrame>
    </EstimatedTimetableDelivery>
  </ServiceDelivery>
</Siri>
"""
    (day_dir / "raw_5min_1798106400_aaaaaaaaaaaa.xml").write_bytes(f1)
    (day_dir / "raw_5min_1798107000_bbbbbbbbbbbb.xml").write_bytes(f2)

    static_zip = _make_static_gtfs_zip(tmp_path / "fv_free.zip")
    # 2026-12-24T13:00:00Z -> > 2h past 10:40Z -> is_final=True
    cutoff_ts = 1798117200
    manifest = compact_bronze_day(
        bronze_root=bronze,
        out_dir=tmp_path / "out",
        license_tag="cc_by_4",
        feed_id="siri_hasaname",
        dt="2026-12-24",
        static_sources=[StaticSourceSpec(license_tag="cc_by_4", path=static_zip)],
        cutoff_ts_sec=cutoff_ts,
        final_lag_sec=7200,
    )

    assert manifest["n_frames_processed"] == 2
    assert manifest["n_frames_skipped_errors"] == 0
    assert manifest["n_arr_rows"] == 1
    assert manifest["n_dep_rows"] == 2
    assert manifest["n_platform_changed_rows"] == 2
    assert manifest["n_canceled_rows"] == 1
    assert manifest["parquet_sha256"]

    tbl = pq.read_table(manifest["parquet_path"])
    assert tbl.schema.equals(GOLD_STOP_OUTCOME_SCHEMA)
    by_key = {
        (r["stop_sequence"], r["event_kind"]): r
        for r in tbl.to_pylist()
    }
    arr1 = by_key[(1, "arr")]
    assert arr1["first_pred_sec"] == 180
    assert arr1["last_pred_sec"] == 300
    assert arr1["n_updates"] == 2
    assert arr1["n_frames_seen"] == 2
    assert arr1["platform_aimed"] == "7"
    assert arr1["platform_expected_last"] == "9"
    assert arr1["ever_platform_changed"] is True
    assert arr1["is_final"] is True
    assert arr1["service_class"] == "ICE"

    dep2 = by_key[(2, "dep")]
    assert dep2["ever_no_boarding"] is True
    assert dep2["ever_no_alighting"] is True
    assert dep2["ever_canceled"] is True
    assert dep2["final_canceled"] is True
    assert dep2["stop_id_norm"] == "8000105"

    mf_disk = json.loads((Path(manifest["parquet_path"]).parent / "manifest.json").read_text())
    assert mf_disk["parquet_sha256"] == manifest["parquet_sha256"]


def test_compact_pb_day_joins_static_gtfs_and_keeps_arr_dep_separate(tmp_path: Path) -> None:
    bronze = tmp_path / "bronze"
    day_dir = bronze / "license=cc_by_sa_4" / "feed=gtfs_de_rt" / "dt=2026-12-24" / "hr=10"
    day_dir.mkdir(parents=True)

    pb1 = encode_feed_message(
        DecodedFeed(
            header_timestamp=1798106400,
            trip_updates=[
                TripUpdateRec(
                    entity_id="e1",
                    trip_id="T_ICE_512",
                    route_id="R1",
                    start_date="20261224",
                    stop_time_updates=[
                        StopTimeUpdateRec(
                            stop_sequence=1,
                            stop_id="8000105",
                            arr_delay_sec=125,
                            arr_time_sec=1798107725,
                            dep_delay_sec=185,
                            dep_time_sec=1798107985,
                        ),
                        StopTimeUpdateRec(
                            stop_sequence=2,
                            stop_id="8000261",
                            schedule_relationship=STOP_REL_SKIPPED,
                        ),
                    ],
                ),
                TripUpdateRec(
                    entity_id="e2",
                    trip_id="T_CAN",
                    start_date="20261224",
                    schedule_relationship=TRIP_REL_CANCELED,
                    stop_time_updates=[
                        StopTimeUpdateRec(
                            stop_sequence=1,
                            stop_id="8000105",
                            schedule_relationship=STOP_REL_NO_DATA,
                        ),
                    ],
                ),
            ],
        )
    )
    (day_dir / "raw_5min_1798106400_cccccccccccc.pb").write_bytes(pb1)
    static_zip = _make_static_gtfs_zip(tmp_path / "fv_free.zip")

    manifest = compact_bronze_day(
        bronze_root=bronze,
        out_dir=tmp_path / "out",
        license_tag="cc_by_sa_4",
        feed_id="gtfs_de_rt",
        dt="2026-12-24",
        static_sources=[StaticSourceSpec(license_tag="cc_by_4", path=static_zip)],
        cutoff_ts_sec=1798106500,  # before aimed+2h -> is_final=False
    )
    tbl = pq.read_table(manifest["parquet_path"])
    rows = tbl.to_pylist()
    assert manifest["n_arr_rows"] == 1
    assert manifest["n_dep_rows"] == 3

    by_key = {(r["raw_trip_id"], r["stop_sequence"], r["event_kind"]): r for r in rows}
    arr1 = by_key[("T_ICE_512", 1, "arr")]
    dep1 = by_key[("T_ICE_512", 1, "dep")]
    assert arr1["operator_uid"] == "gtfs_de_rt:DB_FV"
    assert arr1["agency_name_raw"] == "DB Fernverkehr AG"
    assert arr1["service_class"] == "ICE"
    assert arr1["line_token"] == "ICE 512"
    assert arr1["is_sub_minute"] is True
    assert arr1["first_pred_sec"] == 125
    assert dep1["first_pred_sec"] == 185
    assert dep1["is_final"] is False
    assert dep1["ever_platform_changed"] is None  # PB has no expected platform

    assert by_key[("T_ICE_512", 2, "dep")]["final_canceled"] is True
    assert by_key[("T_CAN", 1, "dep")]["final_canceled"] is True


def test_license_isolation_guards(tmp_path: Path) -> None:
    bronze = tmp_path / "bronze"
    static_zip = _make_static_gtfs_zip(tmp_path / "stations.zip")

    with pytest.raises(ValueError, match="commercial_gated"):
        compact_bronze_day(
            bronze_root=bronze,
            out_dir=tmp_path / "out",
            license_tag="commercial_gated",
            feed_id="openboards_v1",
            dt="2026-12-24",
            dry_run=True,
        )

    with pytest.raises(ValueError, match="stricter"):
        compact_bronze_day(
            bronze_root=bronze,
            out_dir=tmp_path / "out",
            license_tag="cc_by_4",
            feed_id="siri_hasaname",
            dt="2026-12-24",
            static_sources=[StaticSourceSpec(license_tag="odbl_1", path=static_zip)],
            dry_run=True,
        )


def test_symlink_escape_sidecar_key_and_utf16_xxe_guards(tmp_path: Path) -> None:
    from pipeline.archiver.gold_compactor import discover_bronze_day_frames
    from pipeline.archiver.siri_et_decoder import parse_siri_et_calls

    bronze = tmp_path / "bronze"
    day_dir = bronze / "license=cc_by_4" / "feed=siri_hasaname" / "dt=2026-12-24" / "hr=10"
    gated_dir = bronze / "license=commercial_gated" / "feed=openboards_v1"
    day_dir.mkdir(parents=True)
    gated_dir.mkdir(parents=True)

    gated_file = gated_dir / "raw_1798106400_deadbeef0000.xml"
    gated_file.write_bytes(b"<Siri/>")
    (day_dir / "raw_120s_1798106400_deadbeef0000.xml").symlink_to(gated_file)

    real_file = day_dir / "raw_120s_1798106555_abcdef012345.xml"
    real_file.write_bytes(b"<Siri/>")
    Path(str(real_file) + ".meta.json").write_text('{"captured_ts_sec": 1798106999}')

    found = discover_bronze_day_frames(
        bronze, license_tag="cc_by_4", feed_id="siri_hasaname", dt="2026-12-24"
    )
    assert len(found) == 1
    assert found[0][1] == real_file
    assert found[0][0] == 1798106999

    utf16_xxe = '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE foo [<!ENTITY xxe "bad">]><Siri/>'.encode(
        "utf-16"
    )
    with pytest.raises(ValueError, match="UTF-16/UTF-32"):
        parse_siri_et_calls(utf16_xxe, frame_ts_sec=1798106555)


def test_siri_call_cancel_keeps_trip_scheduled_and_suppresses_delay(tmp_path: Path) -> None:
    bronze = tmp_path / "bronze"
    day_dir = bronze / "license=cc_by_4" / "feed=siri_hasaname" / "dt=2026-12-24" / "hr=10"
    day_dir.mkdir(parents=True)
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<Siri xmlns="http://www.siri.org.uk/siri" version="2.0">
  <ServiceDelivery>
    <ResponseTimestamp>2026-12-24T10:00:00+00:00</ResponseTimestamp>
    <EstimatedTimetableDelivery>
      <EstimatedJourneyVersionFrame>
        <EstimatedVehicleJourney>
          <LineRef>ICE 99</LineRef>
          <DatedVehicleJourneyRef>J99</DatedVehicleJourneyRef>
          <OperatorRef>DB</OperatorRef>
          <ProductCategoryRef>ICE</ProductCategoryRef>
          <EstimatedCalls>
            <EstimatedCall>
              <StopPointRef>8000105</StopPointRef>
              <VisitNumber>1</VisitNumber>
              <AimedDepartureTime>2026-12-24T10:10:00+00:00</AimedDepartureTime>
              <ExpectedDepartureTime>2026-12-24T10:25:00+00:00</ExpectedDepartureTime>
              <Cancellation>true</Cancellation>
            </EstimatedCall>
          </EstimatedCalls>
        </EstimatedVehicleJourney>
      </EstimatedJourneyVersionFrame>
    </EstimatedTimetableDelivery>
  </ServiceDelivery>
</Siri>
"""
    (day_dir / "raw_1798106400_123456789abc.xml").write_bytes(xml)
    manifest = compact_bronze_day(
        bronze_root=bronze,
        out_dir=tmp_path / "out",
        license_tag="cc_by_4",
        feed_id="siri_hasaname",
        dt="2026-12-24",
    )
    row = pq.read_table(manifest["parquet_path"]).to_pylist()[0]
    assert row["trip_schedule_rel"] == "scheduled"
    assert row["stop_schedule_rel_last"] == "skipped"
    assert row["final_canceled"] is True
    assert row["last_pred_sec"] is None
    assert row["first_pred_sec"] is None
