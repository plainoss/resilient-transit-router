"""Standalone lightweight DB OpenBoards live overlay poller & on-demand hub enricher.

Decoupled from the heavy ML RTRP inference daemon so sub-minute `REAL` delays, live platform
changes (`pp -> pa`), stop-scoped earlier cancellations, and missing trips reach the Rust
routing engine's `POST /api/rt/openboards_overlay` endpoint within seconds.

Safety & rate-limit guarantees:
  - Token-bucket rate limiter capped at `burst <= 10` and `max_req_per_min <= 55`.
  - Explicit HTTP `429` / `Retry-After` backoff handled by `OpenBoardsPoller`.
  - Strict freshness cap `max_age_sec <= 120` (never leaks the 6h backfill map).
  - Never prints or logs `DB_OPENBOARDS_API_KEY`, `DB_API_KEY`, or `ADMIN_TOKEN`.
  - Opt-in (`--dry-run` prints summary without POSTing to the engine).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.openboards_poller import (  # noqa: E402
    OPENBOARDS_LIVE_MAX_AGE_SECS,
    OPENBOARDS_MAX_BURST,
    OPENBOARDS_MAX_REQ_PER_MIN,
    OpenBoardsPoller,
    _norm_eva,
)

log = logging.getLogger("openboards_overlay_poller")

DEFAULT_ENGINE_OVERLAY_URL = "http://127.0.0.1:8081/api/rt/openboards_overlay"


def build_eva_to_station_key_map() -> tuple[dict[str, str], list[str]]:
    """Load `(eva_to_station_key, top_hub_evas)` from `ReferenceStores` when available."""
    try:
        from pipeline.rt_inference_daemon import ReferenceStores

        ref = ReferenceStores()
        ref.load(prefer_v2=True, prefer_v5=True, prefer_v6=False)
        eva_to_sk: dict[str, str] = {}
        for sk, ev in ref.station_eva_map.items():
            ev_n = _norm_eva(ev)
            if ev_n and sk and ev_n not in eva_to_sk:
                eva_to_sk[ev_n] = sk
        return eva_to_sk, list(ref.top_hub_evas)
    except Exception as exc:
        log.debug("ReferenceStores unavailable for EVA->station_key map: %s", exc)
        return {}, []


def post_overlay_payload(
    engine_url: str,
    payload: dict[str, Any],
    *,
    timeout_sec: float = 5.0,
    auth_token: str | None = None,
) -> tuple[bool, int, dict[str, Any] | str]:
    """POST compact OpenBoards overlay JSON to the Rust engine admin endpoint."""
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "resilient-transit-router/openboards-overlay-poller",
    }
    tok = (auth_token if auth_token is not None else os.environ.get("ADMIN_TOKEN") or "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    host = (urlparse(engine_url).hostname or "").lower()
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if host in ("127.0.0.1", "localhost", "::1")
        else urllib.request.build_opener()
    )
    req = urllib.request.Request(engine_url, data=body, headers=headers, method="POST")
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            status = int(resp.getcode() or 200)
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed: dict[str, Any] | str = json.loads(raw)
            except ValueError:
                parsed = raw
            return (200 <= status < 300), status, parsed
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        return False, int(exc.code), err_body
    except Exception as exc:
        return False, 0, str(exc)


def enrich_route_hubs(
    hub_evas: Sequence[str],
    *,
    poller: OpenBoardsPoller | None = None,
    engine_url: str = DEFAULT_ENGINE_OVERLAY_URL,
    eva_to_station_key: dict[str, str] | None = None,
    max_age_sec: int = OPENBOARDS_LIVE_MAX_AGE_SECS,
    include_estimated: bool = True,
    dry_run: bool = False,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """On-demand OpenBoards enrichment helper for 2–6 active route/trip hubs (~0.23s POST)."""
    t0 = time.monotonic()
    clean_evas = list(dict.fromkeys(_norm_eva(ev) for ev in hub_evas if _norm_eva(ev)))
    if not clean_evas:
        return {"ok": True, "hubs": 0, "ingested": 0, "records": 0, "posted": False, "elapsed_sec": 0.0}

    p = poller or OpenBoardsPoller(
        max_hubs=max(6, len(clean_evas)),
        max_req_per_min=min(50, OPENBOARDS_MAX_REQ_PER_MIN),
        max_burst=min(6, OPENBOARDS_MAX_BURST),
        timeout_sec=3.0,
    )
    now_ts = int(time.time())
    ingested = p.fetch_hubs_on_demand(clean_evas, now_ts=now_ts)
    eff_max_age = max(1, min(OPENBOARDS_LIVE_MAX_AGE_SECS, int(max_age_sec)))
    payload = p.export_live_overlay(
        now_ts=now_ts,
        max_age_sec=eff_max_age,
        eva_to_station_key=eva_to_station_key,
        source="openboards:on_demand",
        include_estimated=include_estimated,
    )
    result: dict[str, Any] = {
        "ok": True,
        "hubs": len(clean_evas),
        "ingested": ingested,
        "records": len(payload["records"]),
        "max_age_secs": payload["max_age_secs"],
        "posted": False,
        "elapsed_sec": round(time.monotonic() - t0, 3),
    }
    if dry_run or not payload["records"]:
        result["dry_run"] = dry_run
        return result

    ok, status, resp = post_overlay_payload(engine_url, payload, timeout_sec=timeout_sec)
    result.update({"ok": ok, "posted": True, "status": status, "engine_response": resp})
    result["elapsed_sec"] = round(time.monotonic() - t0, 3)
    return result


def run_once(
    poller: OpenBoardsPoller,
    hub_evas: Sequence[str],
    *,
    engine_url: str,
    eva_to_station_key: dict[str, str] | None,
    max_age_sec: int,
    include_estimated: bool,
    dry_run: bool,
    timeout_sec: float,
    now_ts: int | None = None,
    skip_poll: bool = False,
) -> dict[str, Any]:
    """Run one poll + freshness-filtered export + optional POST cycle."""
    t0 = time.monotonic()
    ts_now = int(now_ts if now_ts is not None else time.time())
    polled = False
    if not skip_poll:
        polled = poller.poll_due_hubs(hub_evas, ts_now, max_requests=min(len(hub_evas), poller.max_hubs))
    eff_max_age = max(1, min(OPENBOARDS_LIVE_MAX_AGE_SECS, int(max_age_sec)))
    payload = poller.export_live_overlay(
        now_ts=ts_now,
        max_age_sec=eff_max_age,
        eva_to_station_key=eva_to_station_key,
        source="openboards:fast_poll",
        include_estimated=include_estimated,
    )
    summary: dict[str, Any] = {
        "polled": polled,
        "hubs": len(hub_evas),
        "records": len(payload["records"]),
        "max_age_secs": payload["max_age_secs"],
        "total_requests": poller.total_requests,
        "total_429s": poller.total_429s,
        "posted": False,
        "dry_run": dry_run,
        "elapsed_sec": round(time.monotonic() - t0, 3),
    }
    if dry_run or not payload["records"]:
        return summary

    ok, status, resp = post_overlay_payload(engine_url, payload, timeout_sec=timeout_sec)
    summary.update({"ok": ok, "posted": True, "status": status, "engine_response": resp})
    summary["elapsed_sec"] = round(time.monotonic() - t0, 3)
    return summary


def _parse_hubs(args: argparse.Namespace, default_hubs: list[str]) -> list[str]:
    hubs: list[str] = []
    if args.hubs:
        hubs.extend(p.strip() for p in args.hubs.split(",") if p.strip())
    if args.hubs_file and args.hubs_file.exists():
        for line in args.hubs_file.read_text(encoding="utf-8").splitlines():
            tok = line.split("#", 1)[0].strip()
            if tok:
                hubs.append(tok)
    if not hubs:
        hubs = default_hubs
    return list(dict.fromkeys(_norm_eva(h) for h in hubs if _norm_eva(h)))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hubs", type=str, default="", help="Comma-separated EVA hub numbers")
    parser.add_argument("--hubs-file", type=Path, default=None, help="File with one EVA hub number per line")
    parser.add_argument("--fixture", type=Path, default=None, help="Load JSON(.zlib) replay snapshot instead of HTTP polling")
    parser.add_argument("--engine-url", type=str, default=DEFAULT_ENGINE_OVERLAY_URL, help="Rust engine admin overlay URL")
    parser.add_argument("--interval-sec", type=float, default=30.0, help="Poll interval seconds (min 15s)")
    parser.add_argument("--max-age-sec", type=int, default=OPENBOARDS_LIVE_MAX_AGE_SECS, help="Freshness cap in seconds (hard-capped <= 120)")
    parser.add_argument("--max-req-per-min", type=int, default=50, help="Rate limit req/min (hard-capped <= 55)")
    parser.add_argument("--burst", type=int, default=OPENBOARDS_MAX_BURST, help="Token-bucket burst (hard-capped <= 10)")
    parser.add_argument("--real-only", action="store_true", help="Only export REAL delays, cancels, and platform changes")
    parser.add_argument("--dry-run", action="store_true", help="Fetch/export without POSTing to engine")
    parser.add_argument("--once", action="store_true", help="Run a single cycle and exit")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    eva_to_sk, default_hubs = build_eva_to_station_key_map()
    hub_evas = _parse_hubs(args, default_hubs)
    max_rpm = max(1, min(OPENBOARDS_MAX_REQ_PER_MIN, int(args.max_req_per_min)))
    burst = max(1, min(OPENBOARDS_MAX_BURST, int(args.burst)))
    max_age = max(1, min(OPENBOARDS_LIVE_MAX_AGE_SECS, int(args.max_age_sec)))

    poller = OpenBoardsPoller(
        max_hubs=max(1, len(hub_evas) or 80),
        max_req_per_min=max_rpm,
        max_burst=burst,
        replay_only=args.fixture is not None,
    )
    skip_poll = False
    now_override: int | None = None
    if args.fixture is not None:
        raw = args.fixture.read_bytes()
        loaded = poller.load_replay_snapshot(raw)
        log.info("Loaded %d OpenBoards records from fixture %s", loaded, args.fixture)
        skip_poll = True
        try:
            import zlib as _zlib

            try:
                dec = _zlib.decompress(raw)
            except _zlib.error:
                dec = raw
            parsed_fix = json.loads(dec.decode("utf-8"))
            if isinstance(parsed_fix, dict) and parsed_fix.get("captured_ts"):
                now_override = int(parsed_fix["captured_ts"])
        except Exception:
            pass

    if args.once or args.fixture is not None:
        res = run_once(
            poller,
            hub_evas,
            engine_url=args.engine_url,
            eva_to_station_key=eva_to_sk,
            max_age_sec=max_age,
            include_estimated=not args.real_only,
            dry_run=args.dry_run,
            timeout_sec=5.0,
            now_ts=now_override,
            skip_poll=skip_poll,
        )
        print(json.dumps(res, indent=2), flush=True)
        return 0 if res.get("ok", True) else 1

    if not hub_evas:
        log.error("No EVA hubs configured (pass --hubs or --hubs-file)")
        return 2
    if OpenBoardsPoller.get_credentials() is None:
        log.warning("DB_OPENBOARDS_API_KEY / DB_CLIENT_ID+DB_API_KEY unset; poller will idle cleanly.")

    stop_event = threading.Event()

    def _sig_handler(signum: int, _frame: Any) -> None:
        log.info("Received signal %d; stopping OpenBoards overlay poller", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    interval_s = max(15.0, float(args.interval_sec))
    log.info(
        "Starting OpenBoards overlay poller (%d hubs, interval=%.1fs, max_rpm=%d, burst=%d, max_age=%ds, dry_run=%s)",
        len(hub_evas),
        interval_s,
        max_rpm,
        burst,
        max_age,
        args.dry_run,
    )
    while not stop_event.is_set():
        t_start = time.monotonic()
        try:
            res = run_once(
                poller,
                hub_evas,
                engine_url=args.engine_url,
                eva_to_station_key=eva_to_sk,
                max_age_sec=max_age,
                include_estimated=not args.real_only,
                dry_run=args.dry_run,
                timeout_sec=5.0,
            )
            log.info(
                "Overlay cycle: records=%d posted=%s status=%s req=%d 429=%d elapsed=%.2fs",
                res["records"],
                res["posted"],
                res.get("status", "-"),
                res["total_requests"],
                res["total_429s"],
                res["elapsed_sec"],
            )
        except Exception:
            log.exception("OpenBoards overlay cycle failed")
        sleep_s = max(1.0, interval_s - (time.monotonic() - t_start))
        stop_event.wait(timeout=sleep_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
