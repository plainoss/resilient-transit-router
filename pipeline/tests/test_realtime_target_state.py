"""Unit tests for Tier 1 freshness/circuit-breaker/timing, OpenBoards fast path, and DELFI connector."""

from __future__ import annotations

import gzip
import io
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import delfi_rt_connector as delfi  # noqa: E402
from pipeline import openboards_overlay_poller as ob_overlay  # noqa: E402
from pipeline.openboards_poller import (  # noqa: E402
    OPENBOARDS_LIVE_MAX_AGE_SECS,
    OpenBoardsPoller,
    OpenBoardsUpdate,
    _norm_eva,
    _norm_train_num,
    _parse_retry_after_secs,
)
from pipeline.rt_inference_daemon import (  # noqa: E402
    DbTimetablesFchgPoller,
    _is_gtfs_rt_stale,
    _read_gtfs_rt_header_timestamp,
)


def _encode_varint(v: int) -> bytes:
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


def _make_minimal_pb(header_ts: int | None) -> bytes:
    # FeedHeader: field 1 = version "2.0", optional field 3 = timestamp varint
    hdr = b"\x0a\x032.0"
    if header_ts is not None:
        hdr += b"\x18" + _encode_varint(header_ts)
    # FeedMessage: field 1 = FeedHeader (length-delimited)
    return b"\x0a" + _encode_varint(len(hdr)) + hdr


def test_read_gtfs_rt_header_timestamp_and_staleness(tmp_path: Path) -> None:
    now_ts = 1_766_220_000
    pb_fresh = _make_minimal_pb(now_ts - 30)
    pb_stale = _make_minimal_pb(now_ts - 600)
    pb_no_ts = _make_minimal_pb(None)

    assert _read_gtfs_rt_header_timestamp(pb_fresh) == now_ts - 30
    assert _read_gtfs_rt_header_timestamp(pb_stale) == now_ts - 600
    assert _read_gtfs_rt_header_timestamp(pb_no_ts) is None
    assert _read_gtfs_rt_header_timestamp(b"") is None

    # Stale PB timestamp even with fresh mtime MUST report stale!
    p_stale = tmp_path / "stale.pb"
    p_stale.write_bytes(pb_stale)
    assert _is_gtfs_rt_stale(p_stale, max_age_secs=120, now_ts=now_ts) is True

    # Fresh PB timestamp even with old mtime MUST report fresh!
    p_fresh = tmp_path / "fresh.pb"
    p_fresh.write_bytes(pb_fresh)
    import os

    os.utime(p_fresh, (now_ts - 3600, now_ts - 3600))
    assert _is_gtfs_rt_stale(p_fresh, max_age_secs=120, now_ts=now_ts) is False

    # Missing header timestamp falls back to mtime
    p_nots = tmp_path / "nots.pb"
    p_nots.write_bytes(pb_no_ts)
    os.utime(p_nots, (now_ts - 10, now_ts - 10))
    assert _is_gtfs_rt_stale(p_nots, max_age_secs=120, now_ts=now_ts) is False
    os.utime(p_nots, (now_ts - 300, now_ts - 300))
    assert _is_gtfs_rt_stale(p_nots, max_age_secs=120, now_ts=now_ts) is True


def test_fchg_401_circuit_breaker_trips_once_and_stops_polling(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setenv("DB_CLIENT_ID", "cid-test")
    monkeypatch.setenv("DB_API_KEY", "key-test")
    poller = DbTimetablesFchgPoller()
    call_count = {"n": 0}

    def fake_urlopen(_req: object, timeout: float = 3.0) -> object:
        call_count["n"] += 1
        fp = io.BytesIO(b'{"error":"Cannot find valid subscription"}')
        raise urllib.error.HTTPError("https://example.invalid", 401, "Unauthorized", {}, fp)  # type: ignore[arg-type]

    caplog.set_level("WARNING")
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        ok1 = poller.poll_due_hubs(["8000105"], now_ts=int(time.time()), max_requests=1)
        first_calls = call_count["n"]
        ok2 = poller.poll_due_hubs(["8000105", "8000244"], now_ts=int(time.time()), max_requests=2)

    assert ok1 is False
    assert ok2 is False
    assert first_calls == 1
    assert call_count["n"] == 1
    assert poller.disabled_reason is not None
    assert "cannot find valid subscription" in poller.disabled_reason.lower()
    warn_msgs = [r.message for r in caplog.records if "Disabling DB Timetables fchg" in r.message]
    assert len(warn_msgs) == 1


def test_openboards_join_key_hardening_and_freshness_gate() -> None:
    assert _norm_eva("08000105") == "8000105"
    assert _norm_eva("0000") == "0"
    assert _norm_train_num("00500") == "500"
    assert _norm_train_num("000") == "0"

    now_ts = 1_766_220_000
    poller = OpenBoardsPoller(replay_only=True)
    u_fresh = OpenBoardsUpdate(
        eva_clean="8000105",
        cat="ICE",
        train_num="500",
        sched_min=600,
        delay_min=4.5,
        is_canceled=False,
        platform_planned="7",
        platform_actual="9",
        causes=(),
        updated_ts=now_ts - 40,
        time_type="REAL",
        board="arrivals",
    )
    u_stale_6h = OpenBoardsUpdate(
        eva_clean="8000105",
        cat="ICE",
        train_num="502",
        sched_min=630,
        delay_min=20.0,
        is_canceled=True,
        platform_planned="7",
        platform_actual="7",
        causes=(),
        updated_ts=now_ts - 3600,  # 1h old — inside 6h backfill map, MUST NOT leak to live overlay!
        time_type="REAL",
        board="departures",
    )
    with poller._lock:
        poller.updates_by_slot[("8000105", "ICE", 600)] = {"500": u_fresh}
        poller.updates_by_ride[("8000105", "ICE", "500", 600)] = u_fresh
        poller.updates_by_eva["8000105"] = {
            ("ICE", "500", 600): u_fresh,
            ("ICE", "502", 630): u_stale_6h,
        }

    # Leading-zero train_num normalization matches
    assert poller.lookup_for_stop("08000105", "ICE", 600, 602, tnum_hint="00500", now_ts=now_ts, max_age_sec=120) == u_fresh
    # Mismatched non-empty train_num at unique slot MUST return None (no cross-train contamination!)
    assert poller.lookup_for_stop("8000105", "ICE", 600, 602, tnum_hint="999", now_ts=now_ts, max_age_sec=120) is None
    # Empty tnum_hint still matches unique slot
    assert poller.lookup_for_stop("8000105", "ICE", 600, 602, tnum_hint="", now_ts=now_ts, max_age_sec=120) == u_fresh
    # Freshness gate rejects 1h-old record even when caller passes max_age_sec=21600 to export_live_overlay!
    payload = poller.export_live_overlay(
        now_ts=now_ts,
        max_age_sec=21600,
        eva_to_station_key={"8000105": "frankfurt main hbf"},
        source="openboards:test",
    )
    assert payload["max_age_secs"] == OPENBOARDS_LIVE_MAX_AGE_SECS
    assert len(payload["records"]) == 1
    assert payload["records"][0]["train_num"] == "500"
    assert payload["records"][0]["station_key"] == "frankfurt main hbf"
    assert payload["records"][0]["delay_min"] == 4.5
    assert payload["records"][0]["platform_actual"] == "9"


def test_openboards_rate_limiter_and_429_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _parse_retry_after_secs("12") == 12.0
    assert _parse_retry_after_secs("9999") == 300.0
    assert _parse_retry_after_secs("invalid", default_sec=7.0) == 7.0

    poller = OpenBoardsPoller(max_req_per_min=999, max_burst=50, replay_only=False)
    assert poller.max_req_per_min == 55
    assert poller.max_burst == 10

    # First 10 tokens fit within burst with zero wait; 11th waits > 0
    waits = [poller._acquire_rate_slot() for _ in range(11)]
    assert all(w == 0.0 for w in waits[:10])
    assert waits[10] > 0.0

    # Simulated 429 pushes back next token
    monkeypatch.setenv("DB_OPENBOARDS_API_KEY", "dummy-key")
    calls = {"n": 0}

    def fake_urlopen(_req: object, timeout: float = 3.0) -> object:
        calls["n"] += 1
        raise urllib.error.HTTPError(
            "https://example.invalid",
            429,
            "Too Many Requests",
            {"Retry-After": "15"},  # type: ignore[arg-type]
            io.BytesIO(b""),
        )

    with patch("time.sleep", return_value=None), patch("urllib.request.urlopen", side_effect=fake_urlopen):
        ing = poller.fetch_hubs_on_demand(["8000105", "8000244"], now_ts=1_766_220_000)

    assert ing == 0
    assert poller.total_429s == 1
    assert calls["n"] == 1  # stopped batch immediately after 429


def test_openboards_overlay_poller_dry_run_and_on_demand(tmp_path: Path) -> None:
    now_ts = int(time.time())
    fixture_data = {
        "v": 2,
        "source": "openboards_40hub",
        "captured_ts": now_ts,
        "polled_evas": ["8000105"],
        "n_records": 2,
        "records": [
            {
                "eva": "8000105",
                "cat": "ICE",
                "tn": "500",
                "sm": 600,
                "ts": now_ts - 20,
                "dm": 3.2,
                "pp": "7",
                "pa": "8",
                "tt": "REAL",
            },
            {
                "eva": "8000105",
                "cat": "ICE",
                "tn": "502",
                "sm": 630,
                "ts": now_ts - 500,  # stale -> excluded from live overlay
                "dm": 18.0,
                "tt": "REAL",
            },
        ],
    }
    fix_path = tmp_path / "fixture.json"
    fix_path.write_text(json.dumps(fixture_data), encoding="utf-8")

    rc = ob_overlay.main(["--fixture", str(fix_path), "--dry-run", "--once"])
    assert rc == 0

    poller = OpenBoardsPoller(replay_only=True)
    poller.load_replay_snapshot(fix_path.read_bytes())
    with patch.object(poller, "fetch_hubs_on_demand", return_value=1):
        res = ob_overlay.enrich_route_hubs(["8000105", "8000244"], poller=poller, dry_run=True)
    assert res["ok"] is True
    assert res["posted"] is False
    assert res["records"] == 1  # only the 20s-old record, never the 500s-old record


def test_delfi_connector_gzip_conditional_304_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOBILITHEK_DELFI_RT_URL", "https://delfi.invalid/gtfs-rt.pb")
    monkeypatch.setenv("MOBILITHEK_API_KEY", "test-secret")
    monkeypatch.setenv("MOBILITHEK_HEADER_NAME", "X-Subscription-Key")
    monkeypatch.setenv("GTFS_RT_FALLBACK_URL", "https://fallback.invalid/realtime-free.pb")

    pb_raw = _make_minimal_pb(1_766_220_000) + b"x" * 32
    pb_gz = gzip.compress(pb_raw)
    seen_headers: dict[str, str] = {}

    class FakeResp:
        def __init__(self, status: int, body: bytes, headers: dict[str, str]) -> None:
            self._status = status
            self._body = body
            self.headers = headers

        def getcode(self) -> int:
            return self._status

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> FakeResp:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

    def fake_urlopen_gz(req: urllib.request.Request, timeout: float = 10.0, context: object = None) -> FakeResp:
        seen_headers.update({k.lower(): v for k, v in req.header_items()})
        return FakeResp(
            200,
            pb_gz,
            {"Content-Encoding": "gzip", "ETag": '"abc"', "Last-Modified": "Sun, 20 Dec 2026 09:00:00 GMT"},
        )

    with patch("urllib.request.urlopen", side_effect=fake_urlopen_gz):
        fr = delfi.fetch_gtfs_rt_conditional(allow_fallback=True)
    assert fr.source == f"mobilithek:delfi:{delfi.MOBILITHEK_DELFI_OFFER_ID}"
    assert fr.was_gzip is True
    assert fr.data == pb_raw
    assert fr.etag == '"abc"'
    assert seen_headers.get("accept-encoding") == "gzip"
    assert seen_headers.get("x-subscription-key") == "test-secret"

    # 304 Not Modified returns data=None
    def fake_urlopen_304(req: urllib.request.Request, timeout: float = 10.0, context: object = None) -> FakeResp:
        seen_headers.update({k.lower(): v for k, v in req.header_items()})
        raise urllib.error.HTTPError(req.full_url, 304, "Not Modified", {}, io.BytesIO(b""))  # type: ignore[arg-type]

    with patch("urllib.request.urlopen", side_effect=fake_urlopen_304):
        fr304 = delfi.fetch_gtfs_rt_conditional(
            etag='"abc"',
            last_modified="Sun, 20 Dec 2026 09:00:00 GMT",
            validator_source=fr.source,
            allow_fallback=True,
        )
    assert fr304.status == 304
    assert fr304.data is None
    assert seen_headers.get("if-none-match") == '"abc"'
    assert seen_headers.get("if-modified-since") == "Sun, 20 Dec 2026 09:00:00 GMT"

    # Primary failure -> automatic fallback to realtime.gtfs.de
    def fake_urlopen_fb(req: urllib.request.Request, timeout: float = 10.0, context: object = None) -> FakeResp:
        if "delfi.invalid" in req.full_url:
            raise urllib.error.URLError("boom")
        return FakeResp(200, pb_raw, {})

    with patch("urllib.request.urlopen", side_effect=fake_urlopen_fb):
        fr_fb = delfi.fetch_gtfs_rt_conditional(allow_fallback=True)
    assert fr_fb.source == "fallback:realtime.gtfs.de"
    assert fr_fb.data == pb_raw
    _ = SimpleNamespace()
