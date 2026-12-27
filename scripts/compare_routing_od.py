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


def _is_canceled(it: dict[str, Any]) -> bool:
    if it.get("is_canceled") is True:
        return True
    legs = it.get("legs") or []
    return any(isinstance(lg, dict) and lg.get("live_canceled") is True for lg in legs)


def _dep_arr_pair(it: dict[str, Any]) -> tuple[int, int] | None:
    dep = it.get("scheduled_dep_min", it.get("dep_min"))
    arr = it.get("scheduled_arr_min", it.get("arr_min"))
    if isinstance(dep, (int, float)) and isinstance(arr, (int, float)):
        return (round(dep), round(arr))
    return None


def summarize_response(payload: dict[str, Any]) -> dict[str, Any]:
    itins = payload.get("itineraries") or payload.get("candidates") or []
    viable_arrs: list[float] = []
    canceled_pairs: list[list[int]] = []
    canceled_seen: set[tuple[int, int]] = set()
    transfers = [i.get("transfers") for i in itins if isinstance(i.get("transfers"), (int, float))]
    for it in itins:
        if not isinstance(it, dict):
            continue
        if _is_canceled(it):
            pair = _dep_arr_pair(it)
            if pair is not None and pair not in canceled_seen:
                canceled_seen.add(pair)
                canceled_pairs.append([pair[0], pair[1]])
        else:
            arr = it.get("arr_min")
            if isinstance(arr, (int, float)):
                viable_arrs.append(float(arr))
    all_arrs = [i.get("arr_min") for i in itins if isinstance(i.get("arr_min"), (int, float))]
    canceled_pairs.sort()
    return {
        "count": len(itins),
        "earliest_arr_min": min(all_arrs) if all_arrs else None,
        "viable_earliest_arr_min": min(viable_arrs) if viable_arrs else None,
        "canceled_pairs": canceled_pairs,
        "min_transfers": min(transfers) if transfers else None,
    }


def evaluate_pair_violations(
    row: dict[str, Any],
    max_arr_regress_min: float = 0.0,
    min_candidate_recall: float = 0.75,
    min_cancel_recall: float = 1.0,
) -> list[str]:
    violations: list[str] = []
    if row.get("baseline_err"):
        violations.append(f"baseline_error={row['baseline_err']}")
    if row.get("shadow_err"):
        violations.append(f"shadow_error={row['shadow_err']}")
    base = row.get("baseline")
    shad = row.get("shadow")
    if not base or not shad:
        return violations

    base_canc = {tuple(p) for p in base.get("canceled_pairs", [])}
    shad_canc = {tuple(p) for p in shad.get("canceled_pairs", [])}
    missing_canc = sorted(base_canc - shad_canc)
    row["canceled_pairs_missing"] = [[d, a] for d, a in missing_canc]
    if base_canc:
        cancel_recall = len(base_canc & shad_canc) / len(base_canc)
        row["cancel_recall"] = round(cancel_recall, 4)
        if cancel_recall < min_cancel_recall - 1e-9 or missing_canc:
            violations.append(
                f"cancel_recall={cancel_recall:.2%}<{min_cancel_recall:.0%} "
                f"missing_canceled_pairs={missing_canc}"
            )
    else:
        row["cancel_recall"] = None

    base_count = int(base.get("count") or 0)
    shad_count = int(shad.get("count") or 0)
    if base_count > 0:
        cand_recall = shad_count / base_count
        row["candidate_recall"] = round(cand_recall, 4)
        if base_count >= 4 and cand_recall < min_candidate_recall - 1e-9:
            violations.append(
                f"candidate_recall_regressed={cand_recall:.2%}<{min_candidate_recall:.0%} "
                f"(base={base_count}, shadow={shad_count})"
            )
    else:
        row["candidate_recall"] = None

    ba = base.get("viable_earliest_arr_min")
    sa = shad.get("viable_earliest_arr_min")
    if ba is None and sa is None:
        ba = base.get("earliest_arr_min")
        sa = shad.get("earliest_arr_min")
    if ba is not None and sa is None:
        violations.append("shadow_lost_all_viable_arrivals")
    elif ba is not None and sa is not None:
        delta = sa - ba
        row["viable_earliest_arr_delta_min"] = delta
        if delta > max_arr_regress_min:
            violations.append(
                f"fastest_arr_regressed=+{delta:.1f}m (base={ba}, shadow={sa})"
            )
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare :8080 vs :8082 routing OD matrix.")
    parser.add_argument("--baseline", default="http://127.0.0.1:8080", help="Baseline engine URL")
    parser.add_argument("--shadow", default="http://127.0.0.1:8082", help="Shadow engine URL")
    parser.add_argument("--date", default="2026-12-21", help="Service date YYYY-MM-DD")
    parser.add_argument("--min-dep", default="08:00", help="Earliest departure HH:MM")
    parser.add_argument("--out", default="", help="Optional JSON output report path")
    parser.add_argument("--timeout", type=float, default=15.0, help="Per-request timeout seconds")
    parser.add_argument(
        "--max-arr-regress-min",
        type=float,
        default=0.0,
        help="Maximum allowed regression in earliest viable arrival minutes (default: 0)",
    )
    parser.add_argument(
        "--min-candidate-recall",
        type=float,
        default=0.75,
        help="Minimum allowed shadow/baseline candidate count ratio when baseline >= 4 (default: 0.75)",
    )
    parser.add_argument(
        "--min-cancel-recall",
        type=float,
        default=1.0,
        help="Minimum allowed shadow recall of baseline canceled pairs (default: 1.0)",
    )
    args = parser.parse_args()

    results: list[dict[str, Any]] = []
    total_violations = 0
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
        violations = evaluate_pair_violations(
            row,
            max_arr_regress_min=args.max_arr_regress_min,
            min_candidate_recall=args.min_candidate_recall,
            min_cancel_recall=args.min_cancel_recall,
        )
        row["violations"] = violations
        total_violations += len(violations)
        results.append(row)

        base_summary = base_err if base_err else f"{base_ms:.1f}ms n={row['baseline']['count']}"
        shad_summary = shad_err if shad_err else f"{shad_ms:.1f}ms n={row['shadow']['count']}"
        status = f"FAIL ({'; '.join(violations)})" if violations else "OK"
        print(f"{origin} -> {dest}: base={base_summary} | shadow={shad_summary} | {status}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(
                {"date": args.date, "violations": total_violations, "pairs": results},
                fh,
                indent=2,
            )
        print(f"Wrote report to {args.out}")

    if total_violations > 0:
        print(f"FAIL: {total_violations} violation(s) detected across {len(results)} OD pairs.")
        return 1
    print(f"PASS: 0 violations across {len(results)} OD pairs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
