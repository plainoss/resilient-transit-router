#!/usr/bin/env python3
"""Shadow verification script: diffs a new `rtr` instance on a NON-live port
against recorded `:8080` reference JSON responses.

Refuses live/protected ports (:8080, :8082, :8090) so running it can never
perturb production services.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

PROTECTED_PORTS = {8080, 8082, 8090}


def _check_non_live_url(base_url: str) -> None:
    parsed = urllib.parse.urlparse(base_url)
    port = parsed.port
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    if port in PROTECTED_PORTS:
        raise SystemExit(
            f"REFUSED: target port {port} is a protected live/shadow port ({sorted(PROTECTED_PORTS)}). "
            "Run the candidate `rtr` binary on a dedicated non-live port (e.g. :18080)."
        )


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"REFUSED redirect ({code}) to {newurl}",
            headers,
            fp,
        )


def _fetch_json(url: str, timeout_sec: float) -> Any:
    opener = urllib.request.build_opener(_NoRedirectHandler)
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with opener.open(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _compare_response(recorded: dict[str, Any], candidate: dict[str, Any], tol: float) -> list[str]:
    diffs: list[str] = []
    rec_itins = recorded.get("itineraries", [])
    cand_itins = candidate.get("itineraries", [])

    def _norm(val: Any) -> tuple[int, float, str]:
        if val is None:
            return (0, 0.0, "")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return (1, float(val), "")
        return (2, 0.0, str(val))

    def key_fn(it: dict[str, Any]) -> tuple[Any, ...]:
        legs = [
            (_norm(lg.get("trip_id")), _norm(lg.get("mode")), _norm(lg.get("dep_min")))
            for lg in it.get("legs", [])
            if lg.get("mode") not in {"WALK", "FOOTPATH"}
        ]
        return tuple(legs)

    rec_map = {key_fn(it): it for it in rec_itins}
    cand_map = {key_fn(it): it for it in cand_itins}

    missing = sorted(set(rec_map) - set(cand_map))
    if missing:
        diffs.append(f"missing {len(missing)} recorded transit itineraries")

    for k in sorted(set(rec_map) & set(cand_map)):
        r, c = rec_map[k], cand_map[k]
        for field in ("p_cancel", "p_gt15", "dep_min", "arr_min"):
            rv, cv = r.get(field), c.get(field)
            if isinstance(rv, (int, float)) and isinstance(cv, (int, float)):
                if abs(float(rv) - float(cv)) > tol:
                    diffs.append(f"{k} {field}: recorded={rv} candidate={cv} delta={abs(float(rv)-float(cv)):.6g}")
    return diffs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Shadow-verify a non-live rtr instance against recorded fixtures")
    ap.add_argument("--candidate-url", required=True, help="Base URL of candidate rtr (must NOT be :8080/:8082/:8090)")
    ap.add_argument("--fixtures-dir", type=Path, required=True, help="Dir of recorded {query_path, response} JSON files")
    ap.add_argument("--tol", type=float, default=1e-4, help="Numeric diff tolerance")
    ap.add_argument("--timeout", type=float, default=10.0)
    args = ap.parse_args(argv)

    _check_non_live_url(args.candidate_url)
    fixtures = sorted(args.fixtures_dir.glob("*.json"))
    if not fixtures:
        print(f"No JSON fixtures found in {args.fixtures_dir}", file=sys.stderr)
        return 2

    failures = 0
    for fx in fixtures:
        doc = json.loads(fx.read_text(encoding="utf-8"))
        qpath = doc["query_path"]
        url = args.candidate_url.rstrip("/") + "/" + qpath.lstrip("/")
        cand = _fetch_json(url, args.timeout)
        diffs = _compare_response(doc["response"], cand, args.tol)
        if diffs:
            failures += 1
            print(f"[FAIL] {fx.name}: " + "; ".join(diffs))
        else:
            print(f"[PASS] {fx.name}")

    print(f"Shadow verify: {len(fixtures) - failures}/{len(fixtures)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
