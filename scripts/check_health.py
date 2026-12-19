#!/usr/bin/env python3
"""Health and staleness probe for resilient-transit-router `/api/health`.

Exits 0 when healthy, non-zero with concise diagnostics on any violation.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime
import json
import sys
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

BERLIN_TZ = ZoneInfo("Europe/Berlin")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080/api/health", help="Engine /api/health URL")
    parser.add_argument("--timeout", type=float, default=5.0, help="HTTP timeout seconds")
    parser.add_argument("--max-rtrp-age", type=int, default=600, help="Fail if RTRP age exceeds this (seconds)")
    parser.add_argument("--require-rtrp", action="store_true", help="Fail if RTRP is missing or stale")
    parser.add_argument("--min-gtfs-days", type=int, default=7, help="Fail if gtfs_max_date is fewer than N days away")
    parser.add_argument("--min-matched-trips", type=int, default=100, help="Fail if live.matched_trips is below this")
    args = parser.parse_args()

    host = (urllib.parse.urlparse(args.url).hostname or "").lower()
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if host in ("127.0.0.1", "localhost", "::1")
        else urllib.request.build_opener()
    )
    try:
        with opener.open(args.url, timeout=args.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"FAIL: could not reach {args.url}: {exc}", file=sys.stderr)
        return 1

    issues: list[str] = []
    if payload.get("status") != "ok":
        issues.append(f"status={payload.get('status')!r}")

    today = datetime.now(tz=BERLIN_TZ).date()
    max_d_raw = payload.get("gtfs_max_date")
    if isinstance(max_d_raw, str):
        try:
            days_left = (date.fromisoformat(max_d_raw) - today).days
            if days_left < args.min_gtfs_days:
                issues.append(f"gtfs_max_date={max_d_raw} only {days_left}d ahead (< {args.min_gtfs_days}d)")
        except ValueError:
            issues.append(f"invalid gtfs_max_date={max_d_raw!r}")
    else:
        issues.append("missing gtfs_max_date")

    live = payload.get("live") or {}
    matched = int(live.get("matched_trips") or 0)
    if matched < args.min_matched_trips:
        issues.append(f"live.matched_trips={matched} (< {args.min_matched_trips})")

    rtrp_loaded = bool(payload.get("rtrp_loaded"))
    rtrp_fresh = bool(payload.get("rtrp_fresh"))
    rtrp_age = payload.get("rtrp_age_secs")
    if args.require_rtrp:
        if not rtrp_loaded or not rtrp_fresh:
            issues.append(f"rtrp_loaded={rtrp_loaded} rtrp_fresh={rtrp_fresh} rtrp_age_secs={rtrp_age}")
        elif isinstance(rtrp_age, int) and rtrp_age > args.max_rtrp_age:
            issues.append(f"rtrp_age_secs={rtrp_age} (> {args.max_rtrp_age})")
    elif rtrp_loaded and isinstance(rtrp_age, int) and rtrp_age > args.max_rtrp_age:
        issues.append(f"rtrp_age_secs={rtrp_age} (> {args.max_rtrp_age})")

    summary = (
        f"gen={payload.get('feeds_generation')} gtfs_max={max_d_raw} "
        f"trips={payload.get('trips')} matched_rt={matched} "
        f"rtrp_fresh={rtrp_fresh} rtrp_age={rtrp_age}s"
    )
    if issues:
        print(f"FAIL: {'; '.join(issues)} | {summary}", file=sys.stderr)
        return 1
    print(f"OK: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
