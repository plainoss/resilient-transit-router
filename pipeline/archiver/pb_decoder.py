"""Zero-dependency pure-Python GTFS-RT `FeedMessage` wire-format decoder/encoder.

Supports the exact subset required by the Phase 1A Silver delta encoder:
  - `FeedHeader.timestamp` (field 3)
  - `FeedEntity.id` (field 1) and `FeedEntity.trip_update` (field 3)
  - `TripDescriptor.{trip_id (1), route_id (5), start_date (3), schedule_relationship (4)}`
  - `StopTimeUpdate.{stop_sequence (1), stop_id (4), arrival (2), departure (3), schedule_relationship (5)}`
  - `StopTimeEvent.{delay (1), time (2)}`

GTFS-RT `StopTimeUpdate.ScheduleRelationship`:
  - 0 = SCHEDULED
  - 1 = SKIPPED
  - 2 = NO_DATA   (legacy/spec enum value; some feeds emit 2 for NO_DATA and 1 for SKIPPED)
"""

from __future__ import annotations

from dataclasses import dataclass, field

# GTFS-RT enums
TRIP_REL_SCHEDULED = 0
TRIP_REL_ADDED = 1
TRIP_REL_UNSCHEDULED = 2
TRIP_REL_CANCELED = 3

STOP_REL_SCHEDULED = 0
STOP_REL_SKIPPED = 1
STOP_REL_NO_DATA = 2


@dataclass
class StopTimeUpdateRec:
    stop_sequence: int = 0
    stop_id: str = ""
    arr_delay_sec: int | None = None
    arr_time_sec: int | None = None
    dep_delay_sec: int | None = None
    dep_time_sec: int | None = None
    schedule_relationship: int = STOP_REL_SCHEDULED

    @property
    def is_no_data(self) -> bool:
        return self.schedule_relationship == STOP_REL_NO_DATA


@dataclass
class TripUpdateRec:
    entity_id: str = ""
    trip_id: str = ""
    route_id: str = ""
    start_date: str = ""
    schedule_relationship: int = TRIP_REL_SCHEDULED
    stop_time_updates: list[StopTimeUpdateRec] = field(default_factory=list)


@dataclass
class DecodedFeed:
    header_timestamp: int = 0
    trip_updates: list[TripUpdateRec] = field(default_factory=list)
    total_entities: int = 0


def _read_varint(buf: bytes | memoryview, pos: int, end: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < end:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift >= 70:
            raise ValueError("varint too long")
    raise ValueError("truncated varint")


def _to_int64(val: int) -> int:
    if val >= (1 << 63):
        return val - (1 << 64)
    return val


def _skip_field(buf: bytes | memoryview, pos: int, end: int, wire: int) -> int:
    if wire == 0:  # varint
        _, pos = _read_varint(buf, pos, end)
        return pos
    if wire == 1:  # 64-bit
        if pos + 8 > end:
            raise ValueError("truncated 64-bit field")
        return pos + 8
    if wire == 2:  # length-delimited
        ln, pos = _read_varint(buf, pos, end)
        if pos + ln > end:
            raise ValueError("truncated length-delimited field")
        return pos + ln
    if wire == 5:  # 32-bit
        if pos + 4 > end:
            raise ValueError("truncated 32-bit field")
        return pos + 4
    raise ValueError(f"unsupported protobuf wire type: {wire}")


def _decode_stop_time_event(buf: memoryview, start: int, end: int) -> tuple[int | None, int | None]:
    delay = None
    ts = None
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn, wire = tag >> 3, tag & 0x7
        if fn == 1 and wire == 0:
            v, pos = _read_varint(buf, pos, end)
            delay = _to_int64(v)
        elif fn == 2 and wire == 0:
            v, pos = _read_varint(buf, pos, end)
            ts = _to_int64(v)
        else:
            pos = _skip_field(buf, pos, end, wire)
    return delay, ts


def _decode_stop_time_update(buf: memoryview, start: int, end: int) -> StopTimeUpdateRec:
    rec = StopTimeUpdateRec()
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn, wire = tag >> 3, tag & 0x7
        if fn == 1 and wire == 0:
            v, pos = _read_varint(buf, pos, end)
            rec.stop_sequence = int(v)
        elif fn == 2 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            rec.arr_delay_sec, rec.arr_time_sec = _decode_stop_time_event(buf, pos, pos + ln)
            pos += ln
        elif fn == 3 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            rec.dep_delay_sec, rec.dep_time_sec = _decode_stop_time_event(buf, pos, pos + ln)
            pos += ln
        elif fn == 4 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            rec.stop_id = bytes(buf[pos : pos + ln]).decode("utf-8", errors="replace")
            pos += ln
        elif fn == 5 and wire == 0:
            v, pos = _read_varint(buf, pos, end)
            rec.schedule_relationship = int(v)
        else:
            pos = _skip_field(buf, pos, end, wire)
    return rec


def _decode_trip_descriptor(buf: memoryview, start: int, end: int) -> tuple[str, str, str, int]:
    trip_id = ""
    route_id = ""
    start_date = ""
    sched_rel = TRIP_REL_SCHEDULED
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn, wire = tag >> 3, tag & 0x7
        if fn == 1 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            trip_id = bytes(buf[pos : pos + ln]).decode("utf-8", errors="replace")
            pos += ln
        elif fn == 3 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            start_date = bytes(buf[pos : pos + ln]).decode("utf-8", errors="replace")
            pos += ln
        elif fn == 4 and wire == 0:
            v, pos = _read_varint(buf, pos, end)
            sched_rel = int(v)
        elif fn == 5 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            route_id = bytes(buf[pos : pos + ln]).decode("utf-8", errors="replace")
            pos += ln
        else:
            pos = _skip_field(buf, pos, end, wire)
    return trip_id, route_id, start_date, sched_rel


def _decode_trip_update(
    buf: memoryview, start: int, end: int, entity_id: str, max_stus: int | None
) -> TripUpdateRec:
    tu = TripUpdateRec(entity_id=entity_id)
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn, wire = tag >> 3, tag & 0x7
        if fn == 1 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            tu.trip_id, tu.route_id, tu.start_date, tu.schedule_relationship = _decode_trip_descriptor(
                buf, pos, pos + ln
            )
            pos += ln
        elif fn == 2 and wire == 2:
            ln, pos = _read_varint(buf, pos, end)
            if max_stus is None or len(tu.stop_time_updates) < max_stus:
                tu.stop_time_updates.append(_decode_stop_time_update(buf, pos, pos + ln))
            pos += ln
        else:
            pos = _skip_field(buf, pos, end, wire)
    return tu


def decode_feed_message(
    raw_pb: bytes,
    *,
    max_trips: int | None = None,
    max_stus_per_trip: int | None = None,
) -> DecodedFeed:
    """Decode a raw GTFS-RT `FeedMessage` protobuf payload."""
    mv = memoryview(raw_pb)
    end = len(mv)
    pos = 0
    feed = DecodedFeed()

    while pos < end:
        tag, pos = _read_varint(mv, pos, end)
        fn, wire = tag >> 3, tag & 0x7
        if fn == 1 and wire == 2:  # header
            ln, pos = _read_varint(mv, pos, end)
            h_pos = pos
            h_end = pos + ln
            while h_pos < h_end:
                htag, h_pos = _read_varint(mv, h_pos, h_end)
                hfn, hwire = htag >> 3, htag & 0x7
                if hfn == 3 and hwire == 0:
                    v, h_pos = _read_varint(mv, h_pos, h_end)
                    feed.header_timestamp = int(v)
                else:
                    h_pos = _skip_field(mv, h_pos, h_end, hwire)
            pos = h_end
        elif fn == 2 and wire == 2:  # entity
            ln, pos = _read_varint(mv, pos, end)
            feed.total_entities += 1
            if max_trips is None or len(feed.trip_updates) < max_trips:
                e_pos = pos
                e_end = pos + ln
                entity_id = ""
                tu_range: tuple[int, int] | None = None
                while e_pos < e_end:
                    etag, e_pos = _read_varint(mv, e_pos, e_end)
                    efn, ewire = etag >> 3, etag & 0x7
                    if efn == 1 and ewire == 2:
                        eln, e_pos = _read_varint(mv, e_pos, e_end)
                        entity_id = bytes(mv[e_pos : e_pos + eln]).decode("utf-8", errors="replace")
                        e_pos += eln
                    elif efn == 3 and ewire == 2:
                        eln, e_pos = _read_varint(mv, e_pos, e_end)
                        tu_range = (e_pos, e_pos + eln)
                        e_pos += eln
                    else:
                        e_pos = _skip_field(mv, e_pos, e_end, ewire)
                if tu_range is not None:
                    feed.trip_updates.append(
                        _decode_trip_update(mv, tu_range[0], tu_range[1], entity_id, max_stus_per_trip)
                    )
            pos += ln
        else:
            pos = _skip_field(mv, pos, end, wire)

    return feed


def _enc_varint(val: int) -> bytes:
    if val < 0:
        val += 1 << 64
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _enc_ld(field_no: int, payload: bytes) -> bytes:
    return _enc_varint((field_no << 3) | 2) + _enc_varint(len(payload)) + payload


def _enc_vi(field_no: int, val: int) -> bytes:
    return _enc_varint((field_no << 3) | 0) + _enc_varint(val)


def encode_feed_message(feed: DecodedFeed) -> bytes:
    """Encode a `DecodedFeed` into valid GTFS-RT `FeedMessage` protobuf bytes (for tests)."""
    chunks = [_enc_ld(1, _enc_ld(1, b"2.0") + _enc_vi(3, feed.header_timestamp))]
    for tu in feed.trip_updates:
        td = bytearray()
        if tu.trip_id:
            td.extend(_enc_ld(1, tu.trip_id.encode("utf-8")))
        if tu.start_date:
            td.extend(_enc_ld(3, tu.start_date.encode("utf-8")))
        if tu.schedule_relationship:
            td.extend(_enc_vi(4, tu.schedule_relationship))
        if tu.route_id:
            td.extend(_enc_ld(5, tu.route_id.encode("utf-8")))
        tu_buf = bytearray(_enc_ld(1, bytes(td)))
        for stu in tu.stop_time_updates:
            sb = bytearray()
            sb.extend(_enc_vi(1, stu.stop_sequence))
            if stu.arr_delay_sec is not None or stu.arr_time_sec is not None:
                eb = bytearray()
                if stu.arr_delay_sec is not None:
                    eb.extend(_enc_vi(1, stu.arr_delay_sec))
                if stu.arr_time_sec is not None:
                    eb.extend(_enc_vi(2, stu.arr_time_sec))
                sb.extend(_enc_ld(2, bytes(eb)))
            if stu.dep_delay_sec is not None or stu.dep_time_sec is not None:
                eb = bytearray()
                if stu.dep_delay_sec is not None:
                    eb.extend(_enc_vi(1, stu.dep_delay_sec))
                if stu.dep_time_sec is not None:
                    eb.extend(_enc_vi(2, stu.dep_time_sec))
                sb.extend(_enc_ld(3, bytes(eb)))
            if stu.stop_id:
                sb.extend(_enc_ld(4, stu.stop_id.encode("utf-8")))
            if stu.schedule_relationship:
                sb.extend(_enc_vi(5, stu.schedule_relationship))
            tu_buf.extend(_enc_ld(2, bytes(sb)))
        ent = _enc_ld(1, tu.entity_id.encode("utf-8")) + _enc_ld(3, bytes(tu_buf))
        chunks.append(_enc_ld(2, ent))
    return b"".join(chunks)
