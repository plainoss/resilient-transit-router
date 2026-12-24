"""SIRI-ET XML decoder aligned with actual `has-a.name` feed schema (CC BY 4.0).

Uses the verified XML tags documented in `docs/openboards_integration_status.md`:
- `<ResponseTimestamp>` for feed-level freshness (`<RecordedAtTime>` is absent).
- `<DeparturePlatformName>` and `<ArrivalPlatformName>` (`<AimedQuayName>` /
  `<ExpectedQuayName>` are absent); platform swaps compare against static GTFS.
- `<DepartureBoardingActivity>noBoarding</DepartureBoardingActivity>` and
  `<ArrivalBoardingActivity>noAlighting</ArrivalBoardingActivity>`.
- `<Cancellation>true</Cancellation>`, `<ExtraCall>true</ExtraCall>`,
  `<IsCompleteStopSequence>`.
- `<StopPointRef>` handles German IFOPT (`de:..._G`), cross-border prefixes, and
  12-digit zero-padded EVA/UIC refs (e.g. `000008100009` -> `8100009`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import re
from typing import Any, Mapping
import xml.etree.ElementTree as ET

from .schema import SplitRole, compute_delay_mod60_sec, make_operator_uid, normalize_level_tag

DEFAULT_SIRI_SOURCE_ID = "siri_hasaname"
DEFAULT_SIRI_LICENSE_TAG = "cc_by_4"
_ZERO_PADDED_EVA_RE = re.compile(r"^0{3,}(\d{6,8})$")
_FORBIDDEN_XML_DECL_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


@dataclass(frozen=True)
class SiriCallRecord:
    journey_ref: str
    line_ref: str
    operator_ref: str
    product_category: str
    stop_point_ref: str
    stop_point_norm: str
    stop_sequence: int
    response_ts_ms: int
    aimed_arr_ms: int | None
    expected_arr_ms: int | None
    aimed_dep_ms: int | None
    expected_dep_ms: int | None
    arr_platform: str | None
    dep_platform: str | None
    arr_platform_swapped: bool
    dep_platform_swapped: bool
    cancelled_trip: bool
    no_boarding: bool
    no_alighting: bool
    extra_call: bool
    is_complete_stop_seq: bool | None
    trip_canceled: bool = False
    call_canceled: bool = False


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _find_child(elem: ET.Element, target: str) -> ET.Element | None:
    for child in elem:
        if _local_tag(child.tag) == target:
            return child
    return None


def _find_text(elem: ET.Element, target: str) -> str | None:
    child = _find_child(elem, target)
    if child is None:
        return None
    txt = (child.text or "").strip()
    return txt or None


def _parse_iso_ms(raw: str | None) -> int | None:
    if not raw:
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(round(dt.timestamp() * 1000.0))


def _parse_bool(raw: str | None) -> bool | None:
    if raw is None:
        return None
    low = raw.strip().lower()
    if low in {"true", "1", "yes"}:
        return True
    if low in {"false", "0", "no"}:
        return False
    return None


def normalize_stop_point_ref(raw: str) -> str:
    """Normalize German IFOPT (`_G` suffix) and 12-digit zero-padded EVA/UIC refs."""
    s = raw.strip()
    if s.endswith("_G"):
        s = s[:-2]
    m = _ZERO_PADDED_EVA_RE.match(s)
    if m:
        return m.group(1)
    return s


def parse_siri_et_calls(
    xml_bytes: bytes,
    *,
    frame_ts_sec: int,
    scheduled_platforms: Mapping[tuple[str, str, int], str] | None = None,
) -> tuple[int, list[SiriCallRecord]]:
    """Parse SIRI-ET XML bytes into structured `SiriCallRecord` entries.

    Rejects XML payloads containing `<!DOCTYPE` or `<!ENTITY` to guard against
    entity-expansion/XXE inputs.
    """
    if xml_bytes.startswith((b"\xff\xfe", b"\xfe\xff", b"\x00\x00\xfe\xff", b"\xff\xfe\x00\x00")):
        raise ValueError("Refusing to parse non-UTF-8 (UTF-16/UTF-32) SIRI XML payload")
    if b"\x00" in xml_bytes[:4096]:
        raise ValueError("Refusing to parse SIRI XML containing NUL bytes / non-UTF-8 encoding")
    if _FORBIDDEN_XML_DECL_RE.search(xml_bytes):
        raise ValueError("Refusing to parse SIRI XML containing DOCTYPE or ENTITY declarations")

    root = ET.fromstring(xml_bytes)
    response_ts_ms: int | None = None
    for elem in root.iter():
        if _local_tag(elem.tag) == "ResponseTimestamp":
            response_ts_ms = _parse_iso_ms(elem.text)
            if response_ts_ms is not None:
                break
    if response_ts_ms is None:
        response_ts_ms = int(frame_ts_sec) * 1000

    records: list[SiriCallRecord] = []
    for journey in root.iter():
        if _local_tag(journey.tag) != "EstimatedVehicleJourney":
            continue
        framed = _find_child(journey, "FramedVehicleJourneyRef")
        journey_ref = (
            (_find_text(framed, "DatedVehicleJourneyRef") if framed is not None else None)
            or _find_text(journey, "DatedVehicleJourneyRef")
            or _find_text(journey, "VehicleJourneyRef")
            or ""
        )
        if not journey_ref:
            continue
        line_ref = _find_text(journey, "LineRef") or _find_text(journey, "PublishedLineName") or ""
        operator_ref = _find_text(journey, "OperatorRef") or "unknown"
        product_cat = _find_text(journey, "ProductCategoryRef") or ""
        cancelled_trip = _parse_bool(_find_text(journey, "Cancellation")) is True
        is_complete = _parse_bool(_find_text(journey, "IsCompleteStopSequence"))

        calls_parent = next(
            (c for c in journey if _local_tag(c.tag) == "EstimatedCalls"),
            None,
        )
        if calls_parent is None:
            continue

        seq = 0
        for call in calls_parent:
            if _local_tag(call.tag) != "EstimatedCall":
                continue
            seq += 1
            order_raw = _find_text(call, "VisitNumber") or _find_text(call, "Order")
            stop_seq = int(order_raw) if (order_raw and order_raw.isdigit()) else seq
            stop_ref = _find_text(call, "StopPointRef") or ""
            if not stop_ref:
                continue
            stop_norm = normalize_stop_point_ref(stop_ref)
            arr_plat = _find_text(call, "ArrivalPlatformName")
            dep_plat = _find_text(call, "DeparturePlatformName")
            sched_plat = (
                scheduled_platforms.get((journey_ref, stop_norm, stop_seq))
                if scheduled_platforms
                else None
            )
            arr_swapped = bool(sched_plat and arr_plat and arr_plat != sched_plat)
            dep_swapped = bool(sched_plat and dep_plat and dep_plat != sched_plat)

            dep_board = (_find_text(call, "DepartureBoardingActivity") or "").lower()
            arr_board = (_find_text(call, "ArrivalBoardingActivity") or "").lower()
            no_boarding = dep_board == "noboarding"
            no_alighting = arr_board == "noalighting"
            extra_call = _parse_bool(_find_text(call, "ExtraCall")) is True
            call_canceled = _parse_bool(_find_text(call, "Cancellation")) is True
            cancelled_call = cancelled_trip or call_canceled

            records.append(
                SiriCallRecord(
                    journey_ref=journey_ref,
                    line_ref=line_ref,
                    operator_ref=operator_ref,
                    product_category=product_cat,
                    stop_point_ref=stop_ref,
                    stop_point_norm=stop_norm,
                    stop_sequence=stop_seq,
                    response_ts_ms=response_ts_ms,
                    aimed_arr_ms=_parse_iso_ms(_find_text(call, "AimedArrivalTime")),
                    expected_arr_ms=_parse_iso_ms(_find_text(call, "ExpectedArrivalTime")),
                    aimed_dep_ms=_parse_iso_ms(_find_text(call, "AimedDepartureTime")),
                    expected_dep_ms=_parse_iso_ms(_find_text(call, "ExpectedDepartureTime")),
                    arr_platform=arr_plat,
                    dep_platform=dep_plat,
                    arr_platform_swapped=arr_swapped,
                    dep_platform_swapped=dep_swapped,
                    cancelled_trip=cancelled_call,
                    no_boarding=no_boarding,
                    no_alighting=no_alighting,
                    extra_call=extra_call,
                    is_complete_stop_seq=is_complete,
                    trip_canceled=cancelled_trip,
                    call_canceled=call_canceled,
                )
            )
    return response_ts_ms, records


def extract_silver_rows_from_siri_xml(
    xml_bytes: bytes,
    *,
    frame_ts_sec: int,
    source_id: str = DEFAULT_SIRI_SOURCE_ID,
    license_tag: str = DEFAULT_SIRI_LICENSE_TAG,
    scheduled_platforms: Mapping[tuple[str, str, int], str] | None = None,
) -> list[dict[str, Any]]:
    """Decode SIRI-ET XML into separate `arr`/`dep` Silver rows matching 18-col `SILVER_SCHEMA`."""
    if license_tag != DEFAULT_SIRI_LICENSE_TAG:
        raise ValueError(f"SIRI-ET feed must carry license_tag={DEFAULT_SIRI_LICENSE_TAG!r}, got {license_tag!r}")
    response_ts_ms, calls = parse_siri_et_calls(
        xml_bytes,
        frame_ts_sec=frame_ts_sec,
        scheduled_platforms=scheduled_platforms,
    )
    rows: list[dict[str, Any]] = []
    obs_age_sec = max(0, int(frame_ts_sec) - int(response_ts_ms // 1000))
    for rec in calls:
        op_uid = make_operator_uid(source_id, rec.operator_ref)
        ifopt = rec.stop_point_norm if ":" in rec.stop_point_norm else None
        level = normalize_level_tag(None)
        has_any_time = any(
            t is not None
            for t in (rec.aimed_arr_ms, rec.expected_arr_ms, rec.aimed_dep_ms, rec.expected_dep_ms)
        )
        for event_kind, aimed_ms, exp_ms, is_skip in (
            ("arr", rec.aimed_arr_ms, rec.expected_arr_ms, rec.cancelled_trip or rec.no_alighting),
            ("dep", rec.aimed_dep_ms, rec.expected_dep_ms, rec.cancelled_trip or rec.no_boarding),
        ):
            if aimed_ms is None and exp_ms is None:
                if has_any_time or event_kind != "dep" or not is_skip:
                    continue
            delay_sec = (
                int(round((exp_ms - aimed_ms) / 1000.0))
                if (aimed_ms is not None and exp_ms is not None and not is_skip)
                else None
            )
            rows.append(
                {
                    "pred_sec": delay_sec,
                    "actual_sec": None,
                    "delay_mod60_sec": compute_delay_mod60_sec(delay_sec),
                    "obs_age_sec": obs_age_sec,
                    "is_no_data": bool(is_skip or delay_sec is None),
                    "journey_uid": rec.journey_ref,
                    "operator_uid": op_uid,
                    "split_role": SplitRole.NONE.value,
                    "lineage_parent_uid": None,
                    "split_group_id": None,
                    "level_tag": level,
                    "stop_cluster_id": rec.stop_point_norm,
                    "ifopt_id": ifopt,
                    "license_tag": license_tag,
                    "source_frame_ts_ms": response_ts_ms,
                    "stop_sequence": rec.stop_sequence,
                    "event_kind": event_kind,
                    "source_id": source_id,
                }
            )
    return rows
