"""End-to-end verification and benchmark script for Resilient Transit Router."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "engine" / "target" / "release" / "resilient-transit-router"
PORT = int(os.environ.get("RTR_TEST_PORT", "18088"))
BASE = f"http://127.0.0.1:{PORT}"

# Bypass any local HTTP_PROXY env vars when hitting 127.0.0.1
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get_json(path: str):
    with OPENER.open(f"{BASE}{path}", timeout=20) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    assert BIN.exists(), f"Missing release binary {BIN}"
    env = os.environ.copy()
    env["PORT"] = str(PORT)
    proc = subprocess.Popen(
        [str(BIN)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        for _ in range(60):
            try:
                health = get_json("/api/health")
                break
            except Exception:
                time.sleep(0.25)
        else:
            out = proc.stdout.read().decode("utf-8", errors="replace") if proc.stdout else ""
            raise RuntimeError(f"Server did not start in time:\n{out}")

        print(f"[health] stations={health['stations']} trips={health['trips']} connections={health['connections']} matched_rt={health['live']['matched_trips']}")
        assert health["stations"] > 5000
        assert health["trips"] > 20000

        # Check static UI served
        with OPENER.open(f"{BASE}/", timeout=10) as r:
            html = r.read().decode("utf-8")
            assert "<title>Resilient Rail Germany" in html

        # Check station autocomplete including Stuttgart Hbf canonicalization
        st_hits = get_json("/api/stations?q=Stuttgart&limit=5")
        assert any("Stuttgart Hbf" in s["name"] for s in st_hits), st_hits

        # Check bottlenecks endpoint
        bns = get_json("/api/bottlenecks?limit=10&min_events=2000")
        assert len(bns) == 10
        print(f"[bottlenecks] top={bns[0]['name']} (+{bns[0]['avg_added_delay']:.2f}m)")

        # Benchmark 5 real German routes
        routes = [
            ("München Hbf", "Hamburg Hbf"),
            ("Berlin Hbf", "Köln Hbf"),
            ("Freiburg (Breisgau) Hbf", "Berlin Hbf"),
            ("Frankfurt (Main) Hbf", "Stuttgart Hbf"),
            ("Hamburg Hbf", "München Hbf"),
        ]
        for orig, dest in routes:
            qs = urllib.parse.urlencode({"from": orig, "to": dest, "mode": "flex", "theta": "0.025", "miss_penalty": "10"})
            res = get_json(f"/api/route?{qs}")
            n = len(res["itineraries"])
            ms = res["query_ms"]
            assert res["best_tradeoff_id"] is not None
            assert res["best_cvar90_id"] is not None
            best = next((i for i in res["itineraries"] if i["id"] == res["best_tradeoff_id"]), res["itineraries"][0])
            for it in res["itineraries"]:
                m = it["metrics"]
                assert m["cvar90_duration_min"] + 0.1 >= m["p90_duration_min"]
                assert 0.0 <= m["prob_within_fastest_20m"] <= 1.0
                assert m["delta_vs_fastest_min"] >= 0.0
            assert any(it["metrics"]["is_pareto_optimal"] for it in res["itineraries"])
            print(
                f"[route] {res['origin_name']} -> {res['dest_name']}: {n} itins in {ms:.1f}ms | "
                f"best_tradeoff={best['legs'][0]['route_short']} sched={best['scheduled_duration_min']}m "
                f"exp={best['metrics']['expected_duration_min']}m (+{best['metrics']['delta_vs_fastest_min']:.0f}m) "
                f"cvar90={best['metrics']['cvar90_duration_min']}m fast20={100*best['metrics']['prob_within_fastest_20m']:.1f}%"
            )
            assert n > 0
            assert ms < 500.0

        # Check Entropic Risk (theta) + Miss Penalty (c_miss) Stage-2 sensitivity on Berlin -> Köln
        qs_fast = urllib.parse.urlencode({"from": "Berlin Hbf", "to": "Köln Hbf", "mode": "flex", "theta": "0", "miss_penalty": "0"})
        qs_safe = urllib.parse.urlencode({"from": "Berlin Hbf", "to": "Köln Hbf", "mode": "flex", "theta": "0.075", "miss_penalty": "25"})
        r_fast = get_json(f"/api/route?{qs_fast}")
        r_safe = get_json(f"/api/route?{qs_safe}")
        assert abs(r_fast["theta"] - 0.0) < 1e-6 and abs(r_safe["theta"] - 0.075) < 1e-6
        b_fast = next(i for i in r_fast["itineraries"] if i["id"] == r_fast["best_tradeoff_id"])
        b_safe = next(i for i in r_safe["itineraries"] if i["id"] == r_safe["best_tradeoff_id"])
        assert b_safe["metrics"]["cvar90_duration_min"] <= b_fast["metrics"]["cvar90_duration_min"] + 5.0
        print(
            f"[risk-sliders] Berlin -> Köln: speed-first={b_fast['id']} (exp={b_fast['metrics']['expected_duration_min']}m, cvar90={b_fast['metrics']['cvar90_duration_min']}m) "
            f"-> play-safe={b_safe['id']} (exp={b_safe['metrics']['expected_duration_min']}m, cvar90={b_safe['metrics']['cvar90_duration_min']}m)"
        )

        # Check extreme Entropic Risk + Miss Penalty does NOT collapse stop_profiles
        qs_ext = urllib.parse.urlencode({"from": "Berlin Hbf", "to": "Köln Hbf", "mode": "flex", "theta": "0.12", "miss_penalty": "60", "min_dep": "05:00", "max_dep": "23:15"})
        r_ext = get_json(f"/api/route?{qs_ext}")
        b_ext = next(i for i in r_ext["itineraries"] if i["id"] == r_ext["best_tradeoff_id"])
        assert not b_ext["metrics"]["is_fsd_dominated"], f"Extreme risk winner is FSD-dominated: {b_ext['id']}"
        assert b_ext["metrics"]["expected_duration_min"] < 400.0, f"Extreme risk collapsed to slow route: {b_ext['id']}"
        print(
            f"[extreme-risk] Berlin -> Köln (theta=0.12, miss=60): best={b_ext['id']} "
            f"exp={b_ext['metrics']['expected_duration_min']}m cvar90={b_ext['metrics']['cvar90_duration_min']}m ent={b_ext['metrics']['entropic_score_min']}m"
        )

        # Check invalid HH:MM rejected with 400
        try:
            OPENER.open(f"{BASE}/api/route?from=Berlin+Hbf&to=K%C3%B6ln+Hbf&deadline=99:99", timeout=10)
            raise AssertionError("Expected 400 for deadline=99:99")
        except urllib.error.HTTPError as e:
            assert e.code == 400, f"Expected 400, got {e.code}"

        # Check Exact Transit SOTA deadline mode on Freiburg -> Berlin
        qs_dl = urllib.parse.urlencode({"from": "Freiburg (Breisgau) Hbf", "to": "Berlin Hbf", "mode": "flex", "deadline": "16:30"})
        r_dl = get_json(f"/api/route?{qs_dl}")
        assert r_dl["deadline_min"] == 16 * 60 + 30
        b_dl = next(i for i in r_dl["itineraries"] if i["id"] == r_dl["best_tradeoff_id"])
        assert b_dl["metrics"]["prob_arrive_by_deadline"] is not None
        assert b_dl["metrics"]["prob_arrive_by_deadline"] >= 0.90
        zero_dl = [i for i in r_dl["itineraries"] if (i["metrics"]["prob_arrive_by_deadline"] or 0.0) < 0.05]
        pos_dl = [i for i in r_dl["itineraries"] if (i["metrics"]["prob_arrive_by_deadline"] or 0.0) >= 0.05]
        assert all(not i["metrics"]["is_pareto_optimal"] for i in zero_dl), "0%-hit routes must not be Pareto-optimal in Deadline Mode"
        if zero_dl and pos_dl:
            assert max(i["score"] for i in pos_dl) < min(i["score"] for i in zero_dl), "Feasible routes must outrank 0%-hit routes"
        print(
            f"[sota-deadline] Freiburg -> Berlin <=16:30: best={b_dl['id']} "
            f"p_hit={100*b_dl['metrics']['prob_arrive_by_deadline']:.1f}% exp={b_dl['metrics']['expected_duration_min']}m"
        )

        # Check regional mode
        qs_reg = urllib.parse.urlencode({"from": "Frankfurt (Main) Hbf", "to": "Stuttgart Hbf", "mode": "regional"})
        reg = get_json(f"/api/route?{qs_reg}")
        assert len(reg["itineraries"]) > 0
        assert all(not leg["is_long_distance"] for it in reg["itineraries"] for leg in it["legs"])
        print(f"[regional] Frankfurt -> Stuttgart: {len(reg['itineraries'])} regional-only itins in {reg['query_ms']:.1f}ms")

        # Check stateless live disruption simulation (?sim=) & replanning delta
        qs_mh = urllib.parse.urlencode({"from": "München Hbf", "to": "Hamburg Hbf", "mode": "flex"})
        before = get_json(f"/api/route?{qs_mh}")
        target = next(i for i in before["itineraries"] if i["id"] == before["best_mean_id"])
        trip_id = target["legs"][0]["trip_id"]
        exp_before = target["metrics"]["expected_arr_min"]

        qs_sim = urllib.parse.urlencode({
            "from": "München Hbf",
            "to": "Hamburg Hbf",
            "mode": "flex",
            "sim": f"{trip_id}:30",
        })
        after = get_json(f"/api/route?{qs_sim}")
        assert trip_id in after["live"]["simulated_trip_ids"], f"{trip_id} missing from simulated_trip_ids"
        same_trip = [i for i in after["itineraries"] if i["legs"][0]["trip_id"] == trip_id]
        if same_trip:
            assert same_trip[0]["metrics"]["expected_arr_min"] > exp_before + 10.0
        print(f"[live-replan] +30m on {trip_id} via ?sim=: best_mean shifted {before['best_mean_id']} -> {after['best_mean_id']}")

        print("[ok] All end-to-end checks passed!")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())
