"""Tests for scripts/slice_replay_pack.py license scrubber & deterministic slicing."""

from __future__ import annotations

from pathlib import Path
import pytest

from scripts.slice_replay_pack import (
    LicenseViolationError,
    check_license_clean,
    main as slicer_main,
    slice_siri_xml,
)


def test_license_scrubber_rejects_forbidden_path_and_payload(tmp_path: Path) -> None:
    bad_path = tmp_path / "license=commercial_gated" / "feed=openboards" / "frame.json"
    with pytest.raises(LicenseViolationError):
        check_license_clean(bad_path)

    good_path = tmp_path / "license=cc_by_4" / "feed=siri_hasaname" / "frame.xml"
    with pytest.raises(LicenseViolationError):
        check_license_clean(good_path, b"GET https://apis.deutschebahn.com/db-api-marketplace")
    with pytest.raises(LicenseViolationError):
        check_license_clean(good_path, b"DB-Api-Key: secret")


def test_cli_exits_2_on_commercial_gated_input(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    bad_in = tmp_path / "openboards_leak.json"
    bad_in.write_text("{}")
    rc = slicer_main([
        "--archive-dir", str(tmp_path),
        "--out", str(out_dir),
        "--input-file", str(bad_in),
    ])
    assert rc == 2


def test_siri_slicer_caps_and_sorts_deterministically() -> None:
    xml = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<Siri><ServiceDelivery><EstimatedTimetableDelivery><EstimatedJourneyVersionFrame>'
        b'<EstimatedVehicleJourney><LineRef>RE 1</LineRef><DatedVehicleJourneyRef>j_b</DatedVehicleJourneyRef></EstimatedVehicleJourney>'
        b'<EstimatedVehicleJourney><LineRef>ICE 100</LineRef><DatedVehicleJourneyRef>j_a</DatedVehicleJourneyRef><Cancellation>true</Cancellation></EstimatedVehicleJourney>'
        b'</EstimatedJourneyVersionFrame></EstimatedTimetableDelivery></ServiceDelivery></Siri>'
    )
    sliced, count = slice_siri_xml(xml, {"8000105"}, max_journeys=1)
    assert count == 1
    assert b"ICE 100" in sliced
    assert b"RE 1" not in sliced
