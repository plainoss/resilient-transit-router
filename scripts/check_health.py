#!/usr/bin/env python3
"""Health and staleness probe for resilient-transit-router v2 `/readyz` and `/api/health`.

Exits 0 when healthy, non-zero with concise diagnostics on any violation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.error
import urllib.parse
import urllib.request


def _fetch_json(url: str, timeout: float) -> tuple[int, dict[str, object]]:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if host in ("127.0.0.1", "localhost", "::1")
        else urllib.request.build_opener()
    )
    try:
        with opener.open(url, timeout=timeout) as resp:
            status = getattr(resp, "status", resp.getcode())
            payload = json.loads(resp.read().decode("utf-8"))
            if not isinstance(payload, dict):
                raise RuntimeError(f"expected JSON object, got {type(payload).__name__}")
            return int(status), payload
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw)
            if isinstance(payload, dict):
                return int(exc.code), payload
        except json.JSONDecodeError:
            pass
        raise RuntimeError(f"HTTP {exc.code}: {raw[:300]}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8080/readyz",
        help="Engine /readyz or /api/health URL (default: http://127.0.0.1:8080/readyz)",
    )
    parser.add_argument("--timeout", type=float, default=5.0, help="HTTP timeout seconds")
    parser.add_argument(
        "--max-forecast-age",
        type=int,
        default=900,
        help="Fail if forecast.age_sec exceeds this (seconds, default: 900)",
    )
    parser.add_argument(
        "--min-matched-trips",
        type=int,
        default=100,
        help="Fail if rt.matched_trips is below this (default: 100)",
    )
    args = parser.parse_args()

    try:
        http_status, payload = _fetch_json(args.url, args.timeout)
    except Exception as exc:
        print(f"FAIL: could not reach {args.url}: {exc}", file=sys.stderr)
        return 1

    issues: list[str] = []
    if http_status != 200:
        issues.append(f"http_status={http_status}")

    ready = payload.get("ready")
    degraded = payload.get("degraded")
    degraded_reason = payload.get("degraded_reason")
    inference_failed = payload.get("inference_failed")
    if ready is not True:
        issues.append(f"ready={ready!r}")
    if degraded is True:
        issues.append(f"degraded=True (reason={degraded_reason!r})")
    if degraded_reason not in (None, "none"):
        if degraded is not True:
            issues.append(f"degraded_reason={degraded_reason!r}")
    if inference_failed is True:
        issues.append("inference_failed=True")

    forecast = payload.get("forecast")
    forecast_dict = forecast if isinstance(forecast, dict) else {}
    availability = forecast_dict.get("availability")
    avail_status = availability.get("status") if isinstance(availability, dict) else None
    forecast_age = forecast_dict.get("age_sec")
    if avail_status != "available":
        issues.append(f"forecast.availability.status={avail_status!r}")
    if isinstance(forecast_age, (int, float)) and not isinstance(forecast_age, bool) and math.isfinite(forecast_age):
        if forecast_age > args.max_forecast_age:
            issues.append(f"forecast.age_sec={forecast_age} (> {args.max_forecast_age})")
    else:
        issues.append(f"forecast.age_sec={forecast_age!r}")

    rt = payload.get("rt")
    rt_dict = rt if isinstance(rt, dict) else {}
    matched_raw = rt_dict.get("matched_trips")
    matched = (
        int(matched_raw)
        if isinstance(matched_raw, (int, float)) and not isinstance(matched_raw, bool) and math.isfinite(matched_raw)
        else 0
    )
    if matched < args.min_matched_trips:
        issues.append(f"rt.matched_trips={matched} (< {args.min_matched_trips})")

    parts = [
        f"http={http_status}",
        f"ready={ready}",
        f"degraded={degraded}",
        f"reason={degraded_reason}",
        f"inference_failed={inference_failed}",
        f"forecast_status={avail_status}",
        f"forecast_age={forecast_age}s",
        f"rt_matched={matched}",
    ]
    if "active_delayed_trips" in payload:
        parts.append(f"active_delayed={payload.get('active_delayed_trips')}")
    summary = " ".join(parts)

    if issues:
        print(f"FAIL: {'; '.join(issues)} | {summary}", file=sys.stderr)
        return 1
    print(f"OK: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
