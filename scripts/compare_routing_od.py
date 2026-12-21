#!/usr/bin/env python3
"""Shadow OD matrix comparison harness: :8080 (baseline) vs :8082 (shadow).

Compares candidate coverage, latency, transfer counts, and earliest arrival
across a representative German rail OD matrix without modifying either server.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_OD_PAIRS: list[tuple[str, str]] = [
    ("Frankfurt (Main) Hbf", "München Hbf"),
    ("Berlin Hbf", "Köln Hbf"),
    ("Hamburg Hbf", "Stuttgart Hbf"),
    ("Frankfurt (Main) Hbf", "Berlin Hbf"),
    ("München Hbf", "Zürich HB"),
    ("Hannover Hbf", "Nürnberg Hbf"),
    ("Düsseldorf Hbf", "Mannheim Hbf"),
    ("Leipzig Hbf", "Frankfurt (Main) Hbf"),
]


def fetch_json(url: str, timeout: float = 15.0) -> tuple[dict[str, Any] | None, float, str | None]:
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data, (time.perf_counter() - t0) * 1000.0, None
    except urllib.error.HTTPError as exc:
        return None, (time.perf_counter() - t0) * 1000.0, f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001
        return None, (time.perf_counter() - t0) * 1000.0, str(exc)


def summarize_response(payload: dict[str, Any]) -> dict[str, Any]:
    itins = payload.get("itineraries") or payload.get("candidates") or []
    arrivals = [i.get("arr_min") for i in itins if isinstance(i.get("arr_min"), (int, float))]
    transfers = [i.get("transfers") for i in itins if isinstance(i.get("transfers"), (int, float))]
    return {
        "count": len(itins),
        "earliest_arr_min": min(arrivals) if arrivals else None,
        "min_transfers": min(transfers) if transfers else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare :8080 vs :8082 routing OD matrix.")
    parser.add_argument("--baseline", default="http://127.0.0.1:8080", help="Baseline engine URL")
    parser.add_argument("--shadow", default="http://127.0.0.1:8082", help="Shadow engine URL")
    parser.add_argument("--date", default="2026-12-21", help="Service date YYYY-MM-DD")
    parser.add_argument("--min-dep", default="08:00", help="Earliest departure HH:MM")
    parser.add_argument("--out", default="", help="Optional JSON output report path")
    parser.add_argument("--timeout", type=float, default=15.0, help="Per-request timeout seconds")
    args = parser.parse_args()

    results: list[dict[str, Any]] = []
    for origin, dest in DEFAULT_OD_PAIRS:
        qs = urllib.parse.urlencode(
            {"from": origin, "to": dest, "date": args.date, "min_dep": args.min_dep}
        )
        base_data, base_ms, base_err = fetch_json(f"{args.baseline}/api/route?{qs}", args.timeout)
        shad_data, shad_ms, shad_err = fetch_json(f"{args.shadow}/api/route?{qs}", args.timeout)

        row: dict[str, Any] = {
            "from": origin,
            "to": dest,
            "baseline_ms": round(base_ms, 2),
            "shadow_ms": round(shad_ms, 2),
            "baseline_err": base_err,
            "shadow_err": shad_err,
            "baseline": summarize_response(base_data) if base_data else None,
            "shadow": summarize_response(shad_data) if shad_data else None,
        }
        if row["baseline"] and row["shadow"]:
            row["count_delta"] = row["shadow"]["count"] - row["baseline"]["count"]
            ba, sa = row["baseline"]["earliest_arr_min"], row["shadow"]["earliest_arr_min"]
            row["earliest_arr_delta_min"] = (sa - ba) if (ba is not None and sa is not None) else None
        results.append(row)

        base_summary = base_err if base_err else f"{base_ms:.1f}ms n={row['baseline']['count']}"
        shad_summary = shad_err if shad_err else f"{shad_ms:.1f}ms n={row['shadow']['count']}"
        print(f"{origin} -> {dest}: base={base_summary} | shadow={shad_summary}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"date": args.date, "pairs": results}, fh, indent=2)
        print(f"Wrote report to {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
