"""Unit and integration tests for Phase 0C Python components.

Covers:
  - RollingAnomalyRingBuffer `pred_calib_hourly` ledger, strict gating (`h_lead >= 20m`,
    `arr_act <= t_now - 120s`), Bayesian shrinkage (`N_0 = 200`), regime-shift detector,
    and `apply_online_calib_to_pmf` (`apply_pit_warp_to_pmf`).
  - `eval_online_calib.py` chronological offline replay (`run_synthetic_smoke`).
  - `strecken_info_poller.py` `ril100`/corridor join, TTL caching, and fail-safe no-op
    on network errors, timeouts, and schema drift.
  - `openboards_poller.py` env-gating (`DB_OPENBOARDS_API_KEY` / `DB_CLIENT_ID`+`DB_API_KEY`),
    `(eva, cat, sched_min)` join, and mocked HTTP integration.
  - `compile_tl2cgen.py` + `_Tl2cgenLgbBooster` ARM64 `.dylib` compilation, `< 1e-5` parity,
    and LightGBM C++ fallback.
  - RTRP `header_flags` / `copula_nu` Python codec round-trip.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import threading

import lightgbm as lgb
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.compile_tl2cgen import compile_and_verify_booster  # noqa: E402
from pipeline.eval_online_calib import run_synthetic_smoke  # noqa: E402
from pipeline.eval_openboards_shadow import evaluate_shadow_db, main as eval_shadow_main  # noqa: E402
from pipeline.openboards_poller import OpenBoardsPoller, OpenBoardsUpdate, _norm_cause  # noqa: E402
from pipeline.rt_inference_daemon import (  # noqa: E402
    CALIB_N_PIT_BINS,
    FLAG_ARRIVAL,
    RTRP_NUM_BINS,
    RTRP_RANK_R,
    DaemonState,
    DbTimetablesFchgPoller,
    GtfsRtFeed,
    GtfsRtTripUpdate,
    GtfsTripSchedule,
    LiveModelEngine,
    ReferenceStores,
    RollingAnomalyRingBuffer,
    RtrpEventRecord,
    _Tl2cgenLgbBooster,
    apply_online_calib_to_pmf,
    compute_pmf20_pit_and_cov90,
    decode_rtrp_snapshot,
    encode_rtrp_snapshot,
    quantize_loadings_q8,
    quantize_pmf_q16,
    run_inference_cycle,
)
from pipeline.strecken_info_poller import StreckenInfoPoller  # noqa: E402


def test_pred_calib_hourly_gating_shrinkage_regime_detector_and_persistence(tmp_path: Path) -> None:
    db_p = tmp_path / "calib_ring.sqlite"
    rb = RollingAnomalyRingBuffer(db_p)
    cur_hr = 500_000
    t_now_ts = cur_hr * 3600

    # 1. Strict gating: h_lead < 20m and unsettled (arr_act > t_now - 120) must be rejected
    bad_rows = [
        ("bad_h19", cur_hr - 1, t_now_ts - 500, t_now_ts, "FV", 19.9, 10.0, 2.0, 0.7, 0.7, 0.0),
        ("bad_unsettled", cur_hr - 1, t_now_ts - 119, t_now_ts, "FV", 30.0, 10.0, 2.0, 0.7, 0.7, 0.0),
        ("bad_reg", cur_hr - 1, t_now_ts - 500, t_now_ts, "XX", 30.0, 10.0, 2.0, 0.7, 0.7, 0.0),
    ]
    assert rb.ingest_calib_outcomes(bad_rows, cur_hour_epoch=cur_hr) == 0

    # 2. Bayesian shrinkage N_0 = 200: 20 observations with +10m error -> shrink ~ 20/220 = 0.0909
    small_rows = [
        (f"sm_{i}", cur_hr - 1, t_now_ts - 600, t_now_ts, "FV", 45.0, 12.0, 2.0, 0.85, 0.85, 0.0)
        for i in range(20)
    ]
    # Duplicate key must not double-count
    small_rows.append(small_rows[0])
    assert rb.ingest_calib_outcomes(small_rows, cur_hour_epoch=cur_hr) == 20

    cp = rb.compute_online_calib_params(cur_hr)
    fv_small = cp["FV"]
    assert abs(fv_small["shrink"] - (20.0 / 220.0)) < 0.005
    assert 0.7 < fv_small["ewma_shift_min"] < 1.15
    assert fv_small["regime_shift"] is False  # < 40 fast samples

    # 3. Regime-shift detector triggers when fast window has >= 40 samples with sharp positive shift vs slow baseline
    slow_rows = [
        (f"sl_{h}_{i}", cur_hr - h, t_now_ts - h * 3600 - 300, t_now_ts, "FV", 45.0, 2.0, 2.0, 0.5, 0.5, 1.0)
        for h in range(15, 30)
        for i in range(25)
    ]
    fast_rows = [
        (f"fs_{i}", cur_hr - 1, t_now_ts - 600, t_now_ts, "FV", 45.0, 11.0, 2.0, 0.92, 0.92, 0.0)
        for i in range(120)
    ]
    rb.ingest_calib_outcomes(slow_rows + fast_rows, cur_hour_epoch=cur_hr)
    cp2 = rb.compute_online_calib_params(cur_hr)
    assert cp2["FV"]["regime_shift"] is True
    assert cp2["FV"]["z_shift"] > 2.5
    assert cp2["FV"]["ewma_shift_min"] > 2.5

    # 4. Persistence across SQLite reopen
    rb.close()
    rb2 = RollingAnomalyRingBuffer(db_p)
    cp_re = rb2.compute_online_calib_params(cur_hr)
    assert abs(cp_re["FV"]["ewma_shift_min"] - cp2["FV"]["ewma_shift_min"]) < 1e-6
    assert cp_re["FV"]["regime_shift"] is True

    # 5. apply_online_calib_to_pmf strictly preserves h < 20m rows and adjusts h >= 20m FV rows
    pmf_in = np.zeros((2, RTRP_NUM_BINS), dtype=np.float64)
    pmf_in[:, 0] = 0.5
    pmf_in[:, 2] = 0.5
    h_in = np.array([15.0, 45.0], dtype=np.float32)
    reg_in = np.array([0.0, 0.0], dtype=np.float32)
    pmf_out = apply_online_calib_to_pmf(pmf_in, h_in, reg_in, cp_re)
    np.testing.assert_allclose(pmf_out[0], pmf_in[0], atol=1e-12)
    assert np.sum(pmf_out[1]) == pytest.approx(1.0, abs=1e-6)
    assert pmf_out[1] @ np.arange(RTRP_NUM_BINS) > pmf_in[1] @ np.arange(RTRP_NUM_BINS)

    # 6. PIT & Cov90 helper check
    p_lo, p_hi, c90 = compute_pmf20_pit_and_cov90(pmf_in, np.array([0.0, 50.0]))
    assert p_lo[0] == 0.0 and abs(p_hi[0] - 0.5) < 1e-9
    assert c90[0] == 1.0 and c90[1] == 0.0
    assert len(cp_re["FV"]["knots_y"]) == CALIB_N_PIT_BINS + 1

    # 7. record_pending_calib_preds -> settle_calib_observations roundtrip tracks raw PIT without shift erasure
    pend = [
        ("pend_ok_1", t_now_ts - 3600, t_now_ts - 1800, "RV", 35.0, 1.0, 2.0, pmf_in[1].tolist()),
        ("pend_low_h", t_now_ts - 3600, t_now_ts - 1800, "RV", 15.0, 1.0, 2.0, pmf_in[1].tolist()),
    ]
    assert rb2.record_pending_calib_preds(pend, now_ts=t_now_ts) == 1
    assert rb2.settle_calib_observations([("pend_ok_1", 10.0, t_now_ts - 1800)], now_ts=t_now_ts, cur_hour_epoch=cur_hr) == 1
    cp_after_settle = rb2.compute_online_calib_params(cur_hr)
    assert cp_after_settle["RV"]["n_eff"] > 0.0
    rb2.close()


def test_eval_online_calib_synthetic_replay() -> None:
    res = run_synthetic_smoke()
    assert res["regime_shift_triggers"] >= 1
    assert res["nov27_fv_h20"]["crps_delta"] < 0.0, f"Expected Nov 27 FV CRPS improvement: {res['nov27_fv_h20']}"
    assert abs(res["nov27_fv_h20"]["bias_after"]) < abs(res["nov27_fv_h20"]["bias_before"])
    assert 0.85 <= res["eval_overall"]["cov90_after"] <= 0.95


def test_strecken_info_poller_join_cache_and_failsafe(monkeypatch: pytest.MonkeyPatch) -> None:
    for pv in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(pv, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")

    # 1. Default opt-in guard: disabled unless STRECKEN_INFO_ENABLED is explicitly enabled
    monkeypatch.delenv("STRECKEN_INFO_ENABLED", raising=False)
    assert StreckenInfoPoller().poll_if_due(enabled=True) is False
    monkeypatch.setenv("STRECKEN_INFO_ENABLED", "1")

    # 2. Fail-safe on unreachable URL / timeout
    p_err = StreckenInfoPoller(url="http://127.0.0.1:1/unreachable", timeout_sec=0.2)
    assert p_err.poll_if_due(enabled=True) is False
    assert p_err.summarize_station("frankfurt main hbf").n_events == 0

    # 3. --no-strecken-info / enabled=False short-circuits
    assert p_err.poll_if_due(enabled=False) is False

    # 4. Mock HTTP server serving Baustelle + Störung with ril100 codes + schema drift test
    state_http = {"mode": "valid", "calls": 0}

    class _MockStreckenHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            state_http["calls"] += 1
            if state_http["mode"] == "valid":
                body = json.dumps(
                    {
                        "baustellen": [
                            {
                                "type": "Baustelle",
                                "fromRil100": "FF",
                                "toRil100": "FMZ",
                                "startDate": "2026-12-01T00:00:00Z",
                                "endDate": "2026-12-31T23:59:59Z",
                            }
                        ],
                        "stoerungen": [
                            {
                                "category": "Störung / Totalsperrung",
                                "ril100": ["AH", "HH"],
                            }
                        ],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif state_http["mode"] == "drift":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'"unexpected string schema drift"')
            else:
                self.send_response(503)
                self.end_headers()

        def log_message(self, *_args) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _MockStreckenHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        poller = StreckenInfoPoller(url=f"http://127.0.0.1:{port}/api/map", cache_ttl_sec=60.0)
        ts_now = 1_797_400_000  # 2026-12-16
        ok = poller.poll_if_due(now_ts=ts_now, enabled=True)
        assert ok is True
        assert state_http["calls"] == 1
        # Cached within TTL -> zero extra HTTP calls
        assert poller.poll_if_due(now_ts=ts_now, enabled=True) is True
        assert state_http["calls"] == 1

        # Verify ril100 -> station_key -> corridor_topology join
        ffm_sk = poller.ril100_to_station_key.get("FF")
        assert ffm_sk is not None and "frankfurt" in ffm_sk
        s_ffm = poller.summarize_station(ffm_sk)
        assert s_ffm.has_baustelle == 1

        hh_sk = poller.ril100_to_station_key.get("HH")
        if hh_sk:
            s_hh = poller.summarize_station(hh_sk)
            assert s_hh.has_stoerung == 1 and s_hh.is_closure == 1

        # Schema drift, nested data payload & HTTP 503 must not crash
        poller._last_fetch_mono = 0.0
        state_http["mode"] = "drift"
        assert poller.poll_if_due(now_ts=ts_now, enabled=True) is True
        poller._last_fetch_mono = 0.0
        state_http["mode"] = "err503"
        assert poller.poll_if_due(now_ts=ts_now, enabled=True) is False
        assert (
            poller.ingest_payload(
                {"data": {"stoerungen": [{"category": "Bauarbeit", "fromRil100": "FF", "toRil100": "FF"}]}},
                now_ts=ts_now,
            )
            == 1
        )
        assert not poller.corridor_events  # self-loop FF->FF is not added as a corridor pair
    finally:
        srv.shutdown()
        srv.server_close()

    # Env disable check
    monkeypatch.setenv("STRECKEN_INFO_ENABLED", "0")
    assert StreckenInfoPoller().poll_if_due(enabled=True) is False


def test_openboards_poller_env_gating_and_join(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "DB_OPENBOARDS_API_KEY",
        "DB_OPENBOARDS_CLIENT_ID",
        "DB_CLIENT_ID",
        "DB_API_KEY",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "http_proxy",
        "https_proxy",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")

    poller = OpenBoardsPoller()
    assert poller.get_credentials() is None

    def _forbid_urlopen(*_a, **_kw):
        raise AssertionError("HTTP urlopen must NEVER be called when OpenBoards credentials are unset")

    now_ts = 1_797_400_000
    with monkeypatch.context() as mp:
        mp.setattr("urllib.request.urlopen", _forbid_urlopen)
        assert poller.poll_due_hubs(["8000105"], now_ts) is False

    # Now enable via DB_OPENBOARDS_API_KEY and serve mocked OpenBoards 1.0.3 POST JSON
    calls = {"n": 0, "paths": []}

    class _MockOpenBoardsHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            calls["n"] += 1
            calls["paths"].append(self.path)
            n_bytes = int(self.headers.get("Content-Length") or 0)
            req_json = json.loads(self.rfile.read(n_bytes).decode("utf-8")) if n_bytes > 0 else {}
            sp = req_json.get("stopPlaceOrStation") or {}
            assert sp.get("boardConfigurations") == ["NONE"]
            assert isinstance(sp.get("evaNumbers"), list) and len(sp["evaNumbers"]) >= 1
            if self.path.endswith("/arrivals"):
                body = json.dumps(
                    {
                        "messages": {
                            "risCauseCodes": [
                                {"messageID": 7, "code": "34", "descriptions": [{"language": "deu", "text": "Reparatur an einem Signal"}]}
                            ],
                            "disruptions": [
                                {"messageID": 8, "cause": "Bauarbeiten", "descriptions": [{"language": "deu", "text": "Bauarbeiten"}]}
                            ],
                        },
                        "arrivals": [
                            {
                                "evaNumber": "8000105",
                                "timeSchedule": "2026-12-16T10:30:00+01:00",
                                "time": "2026-12-16T10:42:00+01:00",
                                "timeType": "REAL",
                                "platformSchedule": {"name": "6"},
                                "platform": {"name": "9"},
                                "transport": {"category": "ECE", "journeyNumber": "151"},
                                "messages": [7, 8],
                            }
                        ],
                    }
                ).encode("utf-8")
            else:
                body = json.dumps({"departures": [], "messages": {}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _MockOpenBoardsHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    monkeypatch.setenv("DB_OPENBOARDS_API_KEY", "ob_secret_123")
    try:
        ob = OpenBoardsPoller(base_url=f"http://127.0.0.1:{port}")
        assert ob.poll_due_hubs(["08000105", "8000244"], now_ts) is True
        assert calls["n"] == 2
        assert any(p.endswith("/arrivals") for p in calls["paths"])
        upd = ob.lookup_for_stop("8000105", "ICE", 630, 632, tnum_hint="151")
        assert upd is not None
        assert upd.cat == "ICE"
        assert upd.delay_min == pytest.approx(12.0, abs=0.1)
        assert upd.platform_planned == "6" and upd.platform_actual == "9"
        assert "BAUARBEITEN" in upd.causes
        assert "TECHNISCHES_PROBLEM_STRECKE" in upd.causes
    finally:
        srv.shutdown()
        srv.server_close()


def test_compile_tl2cgen_roundtrip_parity_and_wrapper(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(400, 12)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0.0).astype(np.int32)
    dtrain = lgb.Dataset(X, label=y)
    bst = lgb.train(
        {"objective": "binary", "num_leaves": 15, "learning_rate": 0.1, "verbose": -1},
        dtrain,
        num_boost_round=12,
    )
    txt_p = tmp_path / "toy_lgb.txt"
    bst.save_model(str(txt_p))
    (tmp_path / "model_meta.json").write_text(
        json.dumps({"feature_cols": [f"f{i}" for i in range(12)], "cat_cols": []}),
        encoding="utf-8",
    )

    dylib_p = tmp_path / "toy_lgb.dylib"
    res = compile_and_verify_booster(
        txt_path=txt_p,
        model_dir=tmp_path,
        dylib_out=dylib_p,
        n_threads=2,
        opt_level="-O1",
        n_parity_rows=256,
        parallel_comp=2,
    )
    assert res["verified"] is True
    assert res["max_abs_diff"] < 1e-5
    assert dylib_p.exists()

    import tl2cgen

    pred = tl2cgen.Predictor(str(dylib_p), nthread=2)
    wrap = _Tl2cgenLgbBooster(pred, lgb_fallback=None, out_cols=1, txt_path=txt_p)
    assert wrap.lgb_fallback is None
    ref = bst.predict(X, raw_score=True)
    got = wrap.predict(X, raw_score=True)
    assert np.max(np.abs(ref - got)) < 1e-5
    assert wrap.lgb_fallback is None  # stays lazy when tl2cgen succeeds

    # Fallback check when raw_score=False triggers lazy LightGBM load
    got_prob = wrap.predict(X, raw_score=False)
    ref_prob = bst.predict(X, raw_score=False)
    assert np.max(np.abs(ref_prob - got_prob)) < 1e-6
    assert wrap.lgb_fallback is not None


def test_rtrp_python_header_flags_copula_nu_roundtrip() -> None:
    pmf = np.zeros(RTRP_NUM_BINS, dtype=np.float64)
    pmf[0] = 1.0
    ev = RtrpEventRecord(
        stop_seq=0,
        flags=FLAG_ARRIVAL,
        p_cancel=0.02,
        pmf_q16=quantize_pmf_q16(pmf),
        factor_loadings_q8=quantize_loadings_q8(np.zeros(RTRP_RANK_R)),
    )
    raw = encode_rtrp_snapshot(1000, 2000, {"fv:T1": [ev]}, header_flags=6)
    snap = decode_rtrp_snapshot(raw)
    assert snap.header_flags == 6
    assert snap.copula_nu == 6


def test_openboards_ris_codes_hub_ride_and_realized_delay() -> None:
    assert _norm_cause("Verspätung eines vorausfahrenden Zuges") == "VORHERIGE_FAHRT"
    assert _norm_cause("Verspätete Bereitstellung des Zuges") == "TECHNISCHES_PROBLEM_FAHRZEUG"
    assert _norm_cause("INFORMATION: Kein Bordbistro") == "INFO"

    ob = OpenBoardsPoller()
    now_ts = 1_797_400_000
    payload = {
        "messages": {
            "risCauseCodes": [
                {"messageID": 10, "code": "0", "descriptions": [{"text": "Information: Zugteil fehlt"}]},
                {"messageID": 11, "code": "34", "descriptions": [{"text": "Reparatur an einem Signal"}]},
                {"messageID": 12, "code": "48", "descriptions": [{"text": "Verspätung eines vorausfahrenden Zuges"}]},
            ],
            "risQualityDeviations": [
                {"messageID": 13, "code": "37", "descriptions": [{"text": "Verspätete Bereitstellung des Zuges"}]},
                {"messageID": 14, "code": "21", "descriptions": [{"text": "Warten auf Anschlussreisende"}]},
            ],
        },
        "departures": [
            {
                "evaNumber": "8000105",
                "timeSchedule": "2026-12-16T10:30:00+01:00",
                "time": "2026-12-16T10:44:00+01:00",
                "timeType": "REAL",
                "transport": {"category": "ICE", "journeyNumber": "502"},
                "messages": [10, 11, 13],
            },
            {
                "evaNumber": "8000244",
                "timeSchedule": "2026-12-16T11:00:00+01:00",
                "time": "2026-12-16T11:05:00+01:00",
                "timeType": "PREVIEW",
                "transport": {"category": "ICE", "journeyNumber": "502"},
                "messages": [12, 14],
            },
            {
                "evaNumber": "8000105",
                "timeSchedule": "2026-12-16T11:15:00+01:00",
                "timeType": "SCHEDULE",
                "cancelled": True,
                "transport": {"category": "RE", "journeyNumber": "4010"},
                "messages": [],
            },
        ],
    }
    assert ob.ingest_payload("8000105", payload, now_ts=now_ts - 1800) == 3

    # Old construction item 4h ago (inside 24h BAUARBEITEN window, outside 120m window)
    ob.ingest_payload(
        "8000105",
        {
            "arrivals": [
                {
                    "evaNumber": "8000105",
                    "timeSchedule": "2026-12-16T06:00:00+01:00",
                    "timeType": "SCHEDULE",
                    "transport": {"category": "IC", "journeyNumber": "2010"},
                    "causes": ["Bauarbeiten"],
                }
            ]
        },
        now_ts=now_ts - 4 * 3600,
    )
    # Future item must be excluded causally at now_ts
    ob.ingest_payload(
        "8000105",
        {
            "arrivals": [
                {
                    "evaNumber": "8000105",
                    "timeSchedule": "2026-12-16T12:00:00+01:00",
                    "timeType": "REAL",
                    "delayMinutes": 30,
                    "transport": {"category": "ICE", "journeyNumber": "999"},
                    "causes": ["Wetter"],
                }
            ]
        },
        now_ts=now_ts + 600,
    )

    upd_502 = ob.lookup_for_stop("8000105", "ICE", 630, 630, tnum_hint="502")
    assert upd_502 is not None
    assert upd_502.time_type == "REAL"
    assert upd_502.ris_codes == (34, 37)  # zero code 0 excluded

    # summarize_hub at 8000105 (ICE502 has INFO, INFRA, TECH_VEH within 60m; IC2010 has BAUARBEITEN at 4h)
    c60, c120, h_inf, h_con, h_pol, h_tec, h_tur, h_wai, h_wx, h_sto, h_info = ob.summarize_hub("8000105", now_ts)
    assert c60 == 3.0 and c120 == 3.0
    assert h_inf == 1.0 and h_tec == 1.0 and h_info == 1.0 and h_con == 1.0
    assert h_pol == 0.0 and h_tur == 0.0 and h_wai == 0.0 and h_wx == 0.0 and h_sto == 0.0

    # summarize_hub also handles raw un-normalized strings in OpenBoardsUpdate
    with ob._lock:
        ob.updates_by_eva["8000999"] = {
            ("ICE", "77", 600): OpenBoardsUpdate(
                eva_clean="8000999",
                cat="ICE",
                train_num="77",
                sched_min=600,
                delay_min=5.0,
                is_canceled=False,
                platform_planned="1",
                platform_actual="1",
                causes=("VERSPÄTUNG EINES VORAUSFAHRENDEN ZUGES", "VERSPÄTETE BEREITSTELLUNG DES ZUGES", "INFORMATION:"),
                updated_ts=now_ts - 60,
            )
        }
    hub_raw = ob.summarize_hub("8000999", now_ts)
    assert hub_raw[0] == 3.0 and hub_raw[5] == 1.0 and hub_raw[6] == 1.0 and hub_raw[10] == 1.0

    # summarize_ride across both EVAs for (ICE, 502) -> 5 causes, cancel code 37, tech_vehicle, infra, age=30.0m
    r_sum = ob.summarize_ride("ECE", "502", now_ts)
    assert r_sum is not None
    n_c, has_can, has_tv, has_inf, age_m = r_sum
    assert n_c == 5.0 and has_can == 1.0 and has_tv == 1.0 and has_inf == 1.0
    assert age_m == pytest.approx(30.0, abs=1e-6)
    assert ob.summarize_ride("ICE", "999", now_ts) is None  # future item excluded causally

    # lookup_realized_delay: REAL & canceled only, never PREVIEW
    assert ob.lookup_realized_delay("8000105", "ICE", 630, tnum_hint="502") == (pytest.approx(14.0), 0)
    assert ob.lookup_realized_delay("8000244", "ICE", 660, tnum_hint="502") is None  # PREVIEW
    assert ob.lookup_realized_delay("8000105", "RE", 675, tnum_hint="4010") == (0.0, 1)  # canceled

    # 6h TTL pruning removes old updates from updates_by_eva & updates_by_cat_num
    ob.ingest_payload(
        "8000777",
        {
            "arrivals": [
                {
                    "evaNumber": "8000777",
                    "timeSchedule": "2026-12-16T18:00:00+01:00",
                    "timeType": "REAL",
                    "delayMinutes": 1,
                    "transport": {"category": "ICE", "journeyNumber": "888"},
                }
            ]
        },
        now_ts=now_ts + 25_000,
    )
    assert "8000105" not in ob.updates_by_eva
    assert ("ICE", "502") not in ob.updates_by_cat_num


def test_openboards_backfill_iris_shadow_ab_and_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pipeline.rt_inference_daemon as rtd
    from datetime import date, datetime, timezone

    # 2026-12-16 09:00 UTC = 10:00 Berlin (now_min = 600)
    dt_utc = datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)
    snap_ts = int(dt_utc.timestamp())

    # Trip 1 (FV): missing from GTFS-RT completely, in-progress (dep 540 <= 600), target stop 1 at 640 (h=40m >= 20m)
    # Station keys match Frankfurt Main Hbf (8000105) & Mannheim Hbf (8000244)
    tr_fv = GtfsTripSchedule(
        internal_id="fv:ICE502",
        raw_trip_id="502",
        feed="fv",
        train_cat="ICE",
        line_clean="ICE502",
        is_regional=False,
        service_day_offset=0,
        stop_ids=["S_FFM", "S_MA"],
        parent_ids=["S_FFM", "S_MA"],
        gtfs_seqs=[1, 2],
        station_keys=["frankfurt main hbf", "mannheim hbf"],
        lats=[50.107, 49.479],
        lons=[8.663, 8.469],
        arr_mins=[540, 640],
        dep_mins=[542, 640],
    )
    # Trip 2 (RV): present in GTFS-RT with +2m delay, enriched at Frankfurt Hbf via OpenBoards hub/platform/cause
    tr_rv = GtfsTripSchedule(
        internal_id="rv:RE4010",
        raw_trip_id="4010",
        feed="rv",
        train_cat="RE",
        line_clean="RE40",
        is_regional=True,
        service_day_offset=0,
        stop_ids=["S_FFM"],
        parent_ids=["S_FFM"],
        gtfs_seqs=[1],
        station_keys=["frankfurt main hbf"],
        lats=[50.107],
        lons=[8.663],
        arr_mins=[635],
        dep_mins=[635],
    )
    # Trip 3 (FV, past): used later to verify GTFS-RT vs OpenBoards settlement
    tr_past = GtfsTripSchedule(
        internal_id="fv:ICE700",
        raw_trip_id="700",
        feed="fv",
        train_cat="ICE",
        line_clean="ICE700",
        is_regional=False,
        service_day_offset=0,
        stop_ids=["S_MA"],
        parent_ids=["S_MA"],
        gtfs_seqs=[1],
        station_keys=["mannheim hbf"],
        lats=[49.479],
        lons=[8.469],
        arr_mins=[580],
        dep_mins=[580],
    )

    class _StubCache:
        def ensure_loaded(self, service_date: date, need_next_day: bool = False):
            return [tr_fv, tr_rv, tr_past]

    refs = ReferenceStores()
    refs.station_eva_map = {"frankfurt main hbf": "8000105", "mannheim hbf": "8000244"}

    ob = OpenBoardsPoller()
    # Mannheim (8000244) at 10:40 (640m) -> missing GTFS-RT backfill (+18m delay + tech_vehicle + turnaround)
    # Frankfurt (8000105) at 10:35 (635m) -> platform change 6 -> 9 + waiting cause for RE4010
    ob.ingest_payload(
        "8000244",
        {
            "messages": {
                "risCauseCodes": [
                    {"messageID": 1, "code": "37", "descriptions": [{"text": "Verspätete Bereitstellung des Zuges"}]},
                    {"messageID": 2, "code": "48", "descriptions": [{"text": "Verspätung eines vorausfahrenden Zuges"}]},
                ]
            },
            "arrivals": [
                {
                    "evaNumber": "8000244",
                    "timeSchedule": "2026-12-16T10:40:00+01:00",
                    "time": "2026-12-16T10:58:00+01:00",
                    "timeType": "PREVIEW",
                    "transport": {"category": "ICE", "journeyNumber": "502"},
                    "messages": [1, 2],
                },
                {
                    "evaNumber": "8000105",
                    "timeSchedule": "2026-12-16T10:35:00+01:00",
                    "timeType": "PREVIEW",
                    "platformSchedule": {"name": "6"},
                    "platform": {"name": "9"},
                    "transport": {"category": "RE", "journeyNumber": "4010"},
                    "causes": ["Warten auf Anschlussreisende"],
                },
            ],
        },
        now_ts=snap_ts - 60,
    )

    pb_p = tmp_path / "rt.pb"
    pb_p.write_bytes(b"dummy")
    monkeypatch.setattr(
        rtd,
        "decode_gtfs_rt_pb",
        lambda *_a, **_kw: GtfsRtFeed(
            timestamp=snap_ts - 30,
            total_entities=1,
            updates_by_raw_trip={
                "4010": GtfsRtTripUpdate(raw_trip_id="4010", stop_arr_delays={"S_FFM": 2}, stop_dep_delays={"S_FFM": 2}),
            },
        ),
    )

    captured_arm_b: dict[str, np.ndarray] = {}

    class _ToyModelEngine(LiveModelEngine):
        def predict(self, feature_dict, eb_pmf_20, eb_p_cancel, live_graph_ctx=None):
            if not captured_arm_b:
                captured_arm_b.update({k: v.copy() for k, v in feature_dict.items()})
            n = len(eb_p_cancel)
            pmf = np.zeros((n, RTRP_NUM_BINS), dtype=np.float64)
            # Shift mass rightward linearly with d_ris + iris_hub_tech_vehicle_cnt so Arm B != Arm A
            d = np.nan_to_num(feature_dict["d_ris"], nan=0.0)
            p_can = np.clip(0.02 + 0.03 * feature_dict["iris_rid_has_cancel_code"], 0.0, 1.0).astype(np.float64)
            for row_i in range(n):
                delay_v = float(d[row_i]) + (2.0 if float(feature_dict["is_platform_changed"][row_i]) >= 0.5 else 0.0)
                b_idx = 9 if delay_v >= 15.5 else min(8, max(0, int(round(delay_v))))
                pmf[row_i, b_idx] = 1.0
            return pmf, p_can

    ring_db = tmp_path / "ring_ob.sqlite"
    rb = RollingAnomalyRingBuffer(ring_db)
    state = DaemonState(ring_buffer=rb, fchg_poller=DbTimetablesFchgPoller(), openboards_poller=ob)
    eng = _ToyModelEngine(models_dir=tmp_path / "no_models", n_threads=1)
    try:
        summary = run_inference_cycle(
            out_path=tmp_path / "ob_out.rtrp",
            gtfs_cache=_StubCache(),  # type: ignore[arg-type]
            ref_stores=refs,
            model_engine=eng,
            state=state,
            gtfs_rt_path=pb_p,
            now_utc=dt_utc,
            refresh_gtfs_rt=False,
            fetch_weather=False,
            enable_db_fchg=False,
            enable_strecken_info=False,
            enable_openboards=True,
        )
        # Gap 3 telemetry
        assert summary["ob_backfill_cnt"] >= 1
        assert summary["ob_cause_cnt"] >= 2
        assert summary["ob_plat_cnt"] >= 1

        # Verify Gap 1 & Gap 2 features in Arm B (row 0 = ICE502 at Mannheim, row 1 = RE4010 at Frankfurt)
        assert float(captured_arm_b["has_ris_snapshot"][0]) == 1.0
        assert float(captured_arm_b["d_ris"][0]) == pytest.approx(18.0, abs=1e-4)
        assert float(captured_arm_b["asinh_d_ris"][0]) == pytest.approx(float(np.arcsinh(18.0 / 10.0)), abs=1e-4)
        assert float(captured_arm_b["ris_minus_eb"][0]) == pytest.approx(18.0 - float(captured_arm_b["eb_mean_delay"][0]), abs=1e-4)
        assert float(captured_arm_b["iris_ride_tech_vehicle"][0]) == 1.0
        assert float(captured_arm_b["iris_ride_turnaround"][0]) == 1.0
        assert float(captured_arm_b["iris_hub_tech_vehicle_cnt"][0]) >= 1.0
        assert float(captured_arm_b["iris_hub_turnaround_cnt"][0]) >= 1.0
        assert float(captured_arm_b["iris_rid_n_causes"][0]) == 2.0
        assert float(captured_arm_b["iris_rid_has_tech_vehicle"][0]) == 1.0
        assert float(captured_arm_b["iris_rid_has_infra"][0]) == 0.0
        assert float(captured_arm_b["iris_rid_has_cancel_code"][0]) == 1.0
        assert float(captured_arm_b["iris_ride_wait_conn"][1]) == 1.0
        assert float(captured_arm_b["iris_hub_wait_conn_cnt"][1]) >= 1.0
        assert float(captured_arm_b["is_platform_changed"][1]) == 1.0
        assert float(captured_arm_b["platform_delta_tracks"][1]) == 3.0

        # Shadow A/B rows recorded for h_lead >= 20m (both ICE502 backfill & RE4010 cause_or_plat)
        assert rb._conn is not None
        rows_ab = rb._conn.execute(
            "SELECT event_id, slice_tag, arm_a_pmf_json, arm_b_pmf_json, settled_ts FROM shadow_openboards_ab ORDER BY event_id"
        ).fetchall()
        assert len(rows_ab) == 2
        by_ev = {r[0]: r for r in rows_ab}
        assert by_ev["2026-12-16|fv:ICE502|1"][1] == "missing_gtfsrt_backfill"
        assert by_ev["2026-12-16|rv:RE4010|0"][1] == "cause_or_plat"
        assert all(r[4] is None for r in rows_ab)

        # Before sched_ts + 120s, PREVIEW does NOT settle anything
        assert rb.settle_shadow_openboards({}, now_ts=snap_ts + 2500, openboards_poller=ob) == 0

        # Now realize ICE502 in OpenBoards (timeType=REAL, +18m) & RE4010 in GTFS-RT (+4m) at snap_ts + 3000s
        settle_ts = snap_ts + 3000
        ob.ingest_payload(
            "8000244",
            {
                "arrivals": [
                    {
                        "evaNumber": "8000244",
                        "timeSchedule": "2026-12-16T10:40:00+01:00",
                        "time": "2026-12-16T10:58:00+01:00",
                        "timeType": "REAL",
                        "transport": {"category": "ICE", "journeyNumber": "502"},
                    }
                ]
            },
            now_ts=settle_ts,
        )
        n_set = rb.settle_shadow_openboards(
            {"2026-12-16|rv:RE4010|0": (4.0, 0)},
            now_ts=settle_ts,
            openboards_poller=ob,
        )
        assert n_set == 2

        # Add extra settled synthetic rows across FV/RV & slices so bootstrap CIs + Cancel AUC are exercised
        pmf_good = [0.0] * RTRP_NUM_BINS
        pmf_good[9] = 1.0  # bin 9 center = 18.0m
        pmf_bad = [1.0] + [0.0] * (RTRP_NUM_BINS - 1)  # 0m
        extra_recs = []
        for idx_s in range(12):
            ev_s = f"2026-12-16|synth_{idx_s}|0"
            is_fv_s = 1 if idx_s % 2 == 0 else 0
            sl_s = "missing_gtfsrt_backfill" if idx_s < 6 else "cause_or_plat"
            extra_recs.append(
                (snap_ts + 1 + idx_s, ev_s, "8000244", "ICE" if is_fv_s else "RE", is_fv_s, snap_ts - 600, 35.0, sl_s, pmf_bad, 0.1, pmf_good, 0.8 if idx_s % 4 == 0 else 0.02)
            )
        assert rb.record_shadow_openboards(extra_recs, now_ts=settle_ts) == 12
        gtfs_extra = {
            f"2026-12-16|synth_{idx_s}|0": (0.0, 1) if idx_s % 4 == 0 else (18.0, 0)
            for idx_s in range(12)
        }
        assert rb.settle_shadow_openboards(gtfs_extra, now_ts=settle_ts) == 12

        # Verify 7-day retention pruning
        stale_rec = [(snap_ts - 8 * 86400, "old_ev", "8000105", "ICE", 1, snap_ts - 8 * 86400, 30.0, "cause_or_plat", pmf_bad, 0.1, pmf_good, 0.1)]
        assert rb.record_shadow_openboards(stale_rec, now_ts=settle_ts) == 0
    finally:
        rb.close()
        eng.close()

    # Step 3: eval_openboards_shadow.py report + CLI --json-out
    rep = evaluate_shadow_db(ring_db, n_boot=1000, seed=42)
    assert rep["counts"]["settled"] == 14
    assert rep["counts"]["pending"] == 0
    ov = rep["slices"]["overall"]
    assert ov["crps_delta"] < 0.0
    assert ov["mae_delta"] < 0.0
    assert ov["cancel_brier_delta"] < 0.0
    assert ov["cancel_auc_delta"] is not None and ov["cancel_auc_delta"] > 0.0
    assert len(ov["crps_delta_ci95"]) == 2 and ov["crps_delta_ci95"][1] < 0.0
    assert rep["slices"]["missing_gtfsrt_backfill"]["n_total"] >= 7
    assert rep["slices"]["cause_or_plat"]["n_total"] >= 7
    assert rep["slices"]["FV"]["n_total"] >= 7
    assert rep["slices"]["RV"]["n_total"] >= 7

    json_out = tmp_path / "shadow_report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval_openboards_shadow.py", "--ring-db", str(ring_db), "--json-out", str(json_out)],
    )
    eval_shadow_main()
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed["counts"]["settled"] == 14

    # Edge cases: empty / nonexistent DB, and OpenBoards cancel backfill in run_inference_cycle
    empty_rep = evaluate_shadow_db(tmp_path / "nonexistent.sqlite", n_boot=100, seed=1)
    assert empty_rep["exists"] is False and empty_rep["counts"]["settled"] == 0

    ob_can = OpenBoardsPoller()
    ob_can.ingest_payload(
        "8000105",
        {
            "arrivals": [
                {
                    "evaNumber": "8000105",
                    "timeSchedule": "2026-12-16T10:35:00+01:00",
                    "timeType": "SCHEDULE",
                    "cancelled": True,
                    "transport": {"category": "ICE", "journeyNumber": "901"},
                }
            ]
        },
        now_ts=snap_ts - 60,
    )
    tr_can = GtfsTripSchedule(
        internal_id="fv:ICE901",
        raw_trip_id="901",
        feed="fv",
        train_cat="ICE",
        line_clean="ICE901",
        is_regional=False,
        service_day_offset=0,
        stop_ids=["S_FFM"],
        parent_ids=["S_FFM"],
        gtfs_seqs=[1],
        station_keys=["frankfurt main hbf"],
        lats=[50.107],
        lons=[8.663],
        arr_mins=[635],
        dep_mins=[635],
    )

    class _CancelCache:
        def ensure_loaded(self, service_date: date, need_next_day: bool = False):
            return [tr_can]

    monkeypatch.setattr(
        rtd,
        "decode_gtfs_rt_pb",
        lambda *_a, **_kw: GtfsRtFeed(timestamp=snap_ts - 30, total_entities=0, updates_by_raw_trip={}),
    )
    rb_can = RollingAnomalyRingBuffer(tmp_path / "ring_can.sqlite")
    eng_eb = LiveModelEngine(models_dir=tmp_path / "no_models", n_threads=1)
    try:
        sum_can = run_inference_cycle(
            out_path=tmp_path / "can_out.rtrp",
            gtfs_cache=_CancelCache(),  # type: ignore[arg-type]
            ref_stores=refs,
            model_engine=eng_eb,
            state=DaemonState(ring_buffer=rb_can, openboards_poller=ob_can),
            gtfs_rt_path=pb_p,
            now_utc=dt_utc,
            refresh_gtfs_rt=False,
            fetch_weather=False,
            enable_db_fchg=False,
            enable_strecken_info=False,
            enable_openboards=True,
        )
        assert sum_can["ob_backfill_cnt"] == 1
        assert sum_can["mean_p_cancel"] == pytest.approx(1.0, abs=1e-4)
        ab_can = rb_can._conn.execute(
            "SELECT slice_tag, arm_a_p_cancel, arm_b_p_cancel FROM shadow_openboards_ab"
        ).fetchall()
        assert len(ab_can) == 1
        assert ab_can[0][0] == "missing_gtfsrt_backfill"
        assert ab_can[0][1] < 0.5 and ab_can[0][2] == pytest.approx(1.0, abs=1e-4)
    finally:
        rb_can.close()
        eng_eb.close()


def test_openboards_iris_code_alignment_and_overnight_shadow_settle(tmp_path: Path) -> None:
    ob = OpenBoardsPoller()
    now_ts = 1_797_400_000
    # Non-numeric messageID must not crash, generic description + code=34 must still resolve INFRA,
    # and code=48 (turnaround) / code=31 (construction) / code=21 (wait) must NOT set has_infra=1.0.
    n_ing = ob.ingest_payload(
        "8000105",
        {
            "messages": {
                "risCauseCodes": [
                    {"messageID": "bad_id", "code": "34"},
                    {"messageID": 21, "code": "48", "descriptions": [{"text": "Sonstige Ursache"}]},
                    {"messageID": 22, "code": "31"},
                    {"messageID": 23, "code": "21"},
                    {"messageID": 24, "code": "34", "descriptions": [{"text": "Verspätung im Betriebsablauf"}]},
                ]
            },
            "arrivals": [
                {
                    "evaNumber": "8000105",
                    "timeSchedule": "2026-12-16T10:30:00+01:00",
                    "time": "2026-12-16T10:39:00+01:00",
                    "timeType": "REAL",
                    "transport": {"category": "ICE", "journeyNumber": "601"},
                    "messages": [21, 22, 23],
                },
                {
                    "evaNumber": "8000105",
                    "timeSchedule": "2026-12-16T10:30:00+01:00",
                    "time": "2026-12-16T10:45:00+01:00",
                    "timeType": "REAL",
                    "transport": {"category": "ICE", "journeyNumber": "602"},
                    "messages": [24],
                },
            ],
        },
        now_ts=now_ts - 60,
    )
    assert n_ing == 2
    r601 = ob.summarize_ride("ICE", "601", now_ts)
    assert r601 is not None
    assert r601[0] == 3.0 and r601[1] == 0.0 and r601[2] == 0.0 and r601[3] == 0.0
    r602 = ob.summarize_ride("ICE", "602", now_ts)
    assert r602 is not None and r602[3] == 1.0

    # Overnight +1 trip settles the right train in a multi-train (eva, cat, sched_min=630) slot
    rb = RollingAnomalyRingBuffer(tmp_path / "ring_overnight.sqlite")
    try:
        pmf = [1.0] + [0.0] * (RTRP_NUM_BINS - 1)
        from datetime import datetime
        from zoneinfo import ZoneInfo

        dt_local = datetime(2026, 12, 16, 10, 30, tzinfo=ZoneInfo("Europe/Berlin"))
        sched_ts = int(dt_local.timestamp())
        assert (
            rb.record_shadow_openboards(
                [
                    (
                        sched_ts - 1800,
                        "2026-12-16|fv:602+1|1",
                        "8000105",
                        "ICE",
                        1,
                        sched_ts,
                        30.0,
                        "missing_gtfsrt_backfill",
                        pmf,
                        0.02,
                        pmf,
                        0.02,
                    )
                ],
                now_ts=sched_ts + 300,
            )
            == 1
        )
        assert rb.settle_shadow_openboards({}, now_ts=sched_ts + 300, openboards_poller=ob) == 1
        row = rb._conn.execute(
            "SELECT y_delay_min, y_canceled FROM shadow_openboards_ab WHERE event_id = '2026-12-16|fv:602+1|1'"
        ).fetchone()
        assert row is not None and row[0] == pytest.approx(15.0) and row[1] == 0
    finally:
        rb.close()


def test_shadow_openboards_revises_provisional_settlement_and_locks_after_grace(tmp_path: Path) -> None:
    """Premature GTFS-RT provisional settlement at T+2m must revise within 30m grace and lock afterward."""
    import subprocess
    import sys
    from datetime import datetime
    from zoneinfo import ZoneInfo

    # 1. Verify eval_openboards_shadow.py --help no longer crashes with %C argparse error
    proc = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "eval_openboards_shadow.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "95% CIs" in proc.stdout

    # 2. Revision-safe settlement in RollingAnomalyRingBuffer
    dt_local = datetime(2026, 12, 16, 12, 0, tzinfo=ZoneInfo("Europe/Berlin"))
    sched_ts = int(dt_local.timestamp())
    rb = RollingAnomalyRingBuffer(tmp_path / "ring_revise.sqlite")
    try:
        pmf = [1.0] + [0.0] * (RTRP_NUM_BINS - 1)
        assert (
            rb.record_shadow_openboards(
                [
                    (
                        sched_ts - 1800,
                        "2026-12-16|fv:ICE701|4",
                        "8000105",
                        "ICE",
                        1,
                        sched_ts,
                        30.0,
                        "cause_or_plat",
                        pmf,
                        0.02,
                        pmf,
                        0.02,
                    )
                ],
                now_ts=sched_ts - 1800,
            )
            == 1
        )
        # Provisional GTFS-RT says +1m at sched + 4m (arr_act = sched+1m <= now-2m)
        assert rb.settle_shadow_openboards({"2026-12-16|fv:ICE701|4": (1.0, 0)}, now_ts=sched_ts + 240) == 1
        # Future GTFS-RT forecast (+20m at sched + 10m) must NOT overwrite yet (actual arrival still in future)
        assert rb.settle_shadow_openboards({"2026-12-16|fv:ICE701|4": (20.0, 0)}, now_ts=sched_ts + 600) == 0
        # At sched + 25m (still inside 30m grace), train actually arrived +15m -> revises provisional +1m to +15m
        assert rb.settle_shadow_openboards({"2026-12-16|fv:ICE701|4": (15.0, 0)}, now_ts=sched_ts + 1500) == 1
        row = rb._conn.execute(
            "SELECT y_delay_min, y_canceled FROM shadow_openboards_ab WHERE event_id = '2026-12-16|fv:ICE701|4'"
        ).fetchone()
        assert row is not None and row[0] == pytest.approx(15.0) and row[1] == 0

        # Authoritative OpenBoards REAL (+17m) supersedes GTFS-RT inside grace window
        ob = OpenBoardsPoller()
        ob.ingest_payload(
            "8000105",
            {
                "arrivals": [
                    {
                        "evaNumber": "8000105",
                        "timeSchedule": "2026-12-16T12:00:00+01:00",
                        "time": "2026-12-16T12:17:00+01:00",
                        "timeType": "REAL",
                        "transport": {"category": "ICE", "journeyNumber": "701"},
                    }
                ]
            },
            now_ts=sched_ts + 1600,
        )
        assert rb.settle_shadow_openboards({"2026-12-16|fv:ICE701|4": (15.0, 0)}, now_ts=sched_ts + 1600, openboards_poller=ob) == 1
        row2 = rb._conn.execute(
            "SELECT y_delay_min, y_canceled FROM shadow_openboards_ab WHERE event_id = '2026-12-16|fv:ICE701|4'"
        ).fetchone()
        assert row2 is not None and row2[0] == pytest.approx(17.0) and row2[1] == 0

        # Identical repeat is a no-op
        assert rb.settle_shadow_openboards({}, now_ts=sched_ts + 1700, openboards_poller=ob) == 0

        # After sched_ts + 17*60 + 1800s grace window expires, row is finally locked
        assert rb.settle_shadow_openboards({"2026-12-16|fv:ICE701|4": (99.0, 1)}, now_ts=sched_ts + 17 * 60 + 1900) == 0
    finally:
        rb.close()


def test_online_calib_24h_cancel_odds_ratio_and_spread_scaling(tmp_path: Path) -> None:
    """pred_calib_hourly causally tracks 24h rolling cancel odds ratio (incl. obs_upstream) and delay spread scale."""
    import math
    from pipeline.rt_inference_daemon import (
        RTRP_BIN_CENTERS_NP,
        apply_online_calib_to_cancel,
        apply_online_calib_to_pmf,
    )

    rb = RollingAnomalyRingBuffer(tmp_path / "ring_calib_ext.sqlite")
    try:
        base_hr = 499_200  # arbitrary hour epoch
        base_ts = base_hr * 3600
        # Sharp PMF centered at 2.0m (std ~ 1.0m, var ~ 1.0)
        pmf_sharp = np.zeros(RTRP_NUM_BINS, dtype=np.float64)
        pmf_sharp[1] = 0.25
        pmf_sharp[2] = 0.50
        pmf_sharp[3] = 0.25
        m_sh = float(pmf_sharp @ RTRP_BIN_CENTERS_NP)
        v_sh = float(pmf_sharp @ (RTRP_BIN_CENTERS_NP**2) - m_sh * m_sh)

        # Record 400 RV obs_upstream predictions with raw p_cancel=0.001 where 8 (2.0%) actually cancel,
        # and non-canceled arrivals have actual delay variance ~ 16m^2 (std ~ 4m >> pred std ~ 1m).
        pend = []
        settled = []
        rng = np.random.default_rng(7)
        for i in range(400):
            ek = f"2026-12-17|rv:T{i}|3"
            arr_ts = base_ts - 3600 + (i % 1800)  # strictly completed hour (base_hr - 1)
            pend.append((ek, arr_ts - 2400, arr_ts, "RV", 35.0, m_sh, 3.0, pmf_sharp.tolist(), v_sh, 0.001, 1))
            if i < 8:
                settled.append((ek, 0.0, arr_ts, 1))
            else:
                y_d = max(0.0, 2.0 + float(rng.normal(0.0, 4.0)))
                settled.append((ek, y_d, arr_ts, 0))
        # Also inject a future-hour record at base_hr (must NOT leak into compute_online_calib_params(base_hr))
        pend.append(("2026-12-17|rv:FUT|1", base_ts - 1800, base_ts + 100, "RV", 35.0, m_sh, 3.0, pmf_sharp.tolist(), v_sh, 0.001, 0))
        settled.append(("2026-12-17|rv:FUT|1", 0.0, base_ts + 100, 1))

        assert rb.record_pending_calib_preds(pend, now_ts=base_ts) == 401
        assert rb.settle_calib_observations(settled, now_ts=base_ts + 600, cur_hour_epoch=base_hr) == 401

        params = rb.compute_online_calib_params(base_hr)
        rv = params["RV"]
        # 1. Delay spread scale > 1.2 (detected under-dispersed PMF)
        assert rv["spread_scale"] > 1.20, f"Expected spread_scale > 1.20, got {rv}"
        assert rv["spread_temp"] > 1.10, f"Expected spread_temp > 1.10, got {rv}"
        # 2. Causal cancel odds-ratio on obs_upstream shifts 0.001 upward toward ~0.01+
        assert rv["cancel_logit_shift_obs"] > 1.0, f"Expected positive obs cancel shift, got {rv}"
        assert rv["cancel_odds_ratio_obs"] > 2.7
        # 3. Future-hour unobserved event at base_hr did NOT leak into unobserved stats
        assert rv["cancel_logit_shift_unobs"] == 0.0

        # Apply to batch: PMF widens and obs_upstream p_cancel rises while is_canceled_ris stays 1.0
        pmf_in = np.repeat(pmf_sharp[None, :], 3, axis=0)
        h_in = np.array([35.0, 35.0, 10.0], dtype=np.float32)  # 3rd row < 20m gate -> untouched
        reg_in = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        obs_in = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        ris_can = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        pcan_in = np.array([0.001, 1.0, 0.001], dtype=np.float64)

        pmf_out = apply_online_calib_to_pmf(pmf_in, h_in, reg_in, params)
        pcan_out = apply_online_calib_to_cancel(pcan_in, h_in, reg_in, obs_in, ris_can, params)

        std_before = math.sqrt(v_sh)
        m_after = float(pmf_out[0] @ RTRP_BIN_CENTERS_NP)
        std_after = math.sqrt(max(0.0, float(pmf_out[0] @ (RTRP_BIN_CENTERS_NP**2) - m_after * m_after)))
        assert std_after > std_before + 0.1
        assert np.allclose(pmf_out[2], pmf_in[2])
        assert pcan_out[0] > 0.005  # lifted toward live obs_upstream rate
        assert pcan_out[1] == pytest.approx(1.0)  # RIS-canceled untouched
        assert pcan_out[2] == pytest.approx(0.001)  # h < 20m untouched
    finally:
        rb.close()


def test_rtrp_v2_continuous_hurdle_moln_roundtrip_and_audit_compat(tmp_path: Path) -> None:
    """RTRP v2 continuous shifted Hurdle-MoLN encodes, decodes, aligns PMF, and parses in live_audit_collector."""
    from pipeline.live_audit_collector import parse_rtrp_bytes
    from pipeline.rt_inference_daemon import (
        FLAG_ARRIVAL,
        FLAG_DEPARTURE,
        HEADER_FLAG_MOLN_SHIFT_M1,
        RTRP_RANK_R,
        RTRP_VERSION_V2,
        RtrpMolnRecord,
        RtrpV2EventRecord,
        build_moln4_batch_for_rtrp_v2,
        decode_rtrp_snapshot,
        read_rtrp_snapshot,
        write_rtrp_v2_snapshot,
    )

    # 1. Test both native 3-comp MoLN alignment and 4-comp PMF fallback
    pmf = np.zeros((2, RTRP_NUM_BINS), dtype=np.float64)
    pmf[0, 0] = 0.35
    pmf[0, 2] = 0.35
    pmf[0, 5] = 0.20
    pmf[0, 9] = 0.10
    pmf[1, 0] = 0.10
    pmf[1, 4] = 0.40
    pmf[1, 8] = 0.35
    pmf[1, 11] = 0.15

    native = np.array(
        [
            [0.30, 0.50, 0.35, 0.15, 0.8, 1.8, 2.8, 0.45, 0.55, 0.65],
            [0.10, 0.40, 0.40, 0.20, 1.5, 2.3, 3.1, 0.45, 0.50, 0.60],
        ],
        dtype=np.float32,
    )
    p0_n, w_n, mu_n, sig_n = build_moln4_batch_for_rtrp_v2(pmf, native_moln_10=native, shift_min=-1.0)
    assert p0_n.shape == (2,) and w_n.shape == (2, 4) and mu_n.shape == (2, 4) and sig_n.shape == (2, 4)

    p0_fb, w_fb, mu_fb, sig_fb = build_moln4_batch_for_rtrp_v2(pmf, native_moln_10=None, shift_min=-1.0)
    assert np.all(np.isfinite(mu_fb)) and np.all(sig_fb > 0.0) and np.allclose(w_fb.sum(axis=1), 1.0, atol=1e-5)

    # Exact hurdle & mean parity check for BOTH native 3-comp and fallback 4-comp shifted MoLN
    from pipeline.rt_inference_daemon import RTRP_BIN_CENTERS_NP, _moln_to_pmf20_single

    for label, p0_a, w_a, mu_a, sig_a in (
        ("native", p0_n, w_n, mu_n, sig_n),
        ("fallback", p0_fb, w_fb, mu_fb, sig_fb),
    ):
        for idx in range(2):
            rec_m = RtrpMolnRecord(
                p_ontime=float(p0_a[idx]),
                weights=tuple(float(x) for x in w_a[idx]),
                mu=tuple(float(x) for x in mu_a[idx]),
                sigma=tuple(float(x) for x in sig_a[idx]),
            )
            pmf_rec = np.asarray(_moln_to_pmf20_single(rec_m, shift_min=-1.0), dtype=np.float64)
            assert abs(pmf_rec[0] - pmf[idx, 0]) < 0.01, f"{label}[{idx}] p0 mismatch: {pmf_rec[0]} vs {pmf[idx, 0]}"
            m_in = float(pmf[idx] @ RTRP_BIN_CENTERS_NP)
            m_out = float(pmf_rec @ RTRP_BIN_CENTERS_NP)
            assert abs(m_out - m_in) < 0.45, f"{label}[{idx}] mean mismatch: {m_out} vs {m_in}"

    v2_evs = [
        RtrpV2EventRecord(
            stop_seq=idx,
            flags=FLAG_ARRIVAL | FLAG_DEPARTURE,
            p_cancel=0.02,
            moln=RtrpMolnRecord(
                p_ontime=float(p0_n[idx]),
                weights=tuple(float(x) for x in w_n[idx]),
                mu=tuple(float(x) for x in mu_n[idx]),
                sigma=tuple(float(x) for x in sig_n[idx]),
            ),
            factor_loadings_q8=(10,) * RTRP_RANK_R,
        )
        for idx in range(2)
    ]
    out_p = tmp_path / "snap_v2.rtrp"
    info = write_rtrp_v2_snapshot(out_p, 1_797_580_000, 1_797_594_400, {"fv:ICE77": v2_evs}, header_flags=8, moln_shift_m1=True)
    assert info["version"] == RTRP_VERSION_V2 and info["n_events"] == 2

    snap = read_rtrp_snapshot(out_p)
    assert snap.version == RTRP_VERSION_V2
    assert snap.copula_nu == 8
    assert snap.moln_shift_min == -1.0
    assert (snap.header_flags & HEADER_FLAG_MOLN_SHIFT_M1) != 0
    assert snap.moln_trips is not None and len(snap.moln_trips["fv:ICE77"]) == 2
    assert sum(snap.trips["fv:ICE77"][0].pmf_q16) == 65535

    # Verify live_audit_collector parses RTRP v2 cleanly with shifted expected delay
    parsed = parse_rtrp_bytes(out_p.read_bytes())
    assert parsed is not None and parsed.version == 2 and parsed.copula_nu == 8
    assert "fv:ICE77" in parsed.events_by_trip and len(parsed.events_by_trip["fv:ICE77"]) == 2

    # Verify decode_rtrp_snapshot roundtrip from raw bytes
    snap2 = decode_rtrp_snapshot(out_p.read_bytes())
    assert snap2.crc32 == snap.crc32


def test_transfer_residual_head_features_and_artifact() -> None:
    """Pairwise transfer-catch residual head builds operator hold-time features and predicts cleanly."""
    import pickle
    from pipeline.models.train_transfer_residual_head import (
        TRANSFER_RESIDUAL_FEATURE_NAMES,
        build_transfer_residual_features,
        predict_transfer_residual,
    )

    n = 4
    pmf = np.zeros((n, RTRP_NUM_BINS), dtype=np.float64)
    pmf[:, 0] = 0.4
    pmf[:, 3] = 0.4
    pmf[:, 7] = 0.2
    L = np.full((n, 16), 0.1, dtype=np.float32)
    X = build_transfer_residual_features(
        p_copula=np.array([0.85, 0.55, 0.30, 0.92]),
        pmf_a=pmf,
        pcan_a=np.full(n, 0.01),
        L_a=L,
        pmf_b=pmf,
        pcan_b=np.full(n, 0.01),
        L_b=L,
        sched_buf_min=np.array([12.0, 6.0, 4.0, 20.0]),
        min_tr_min=np.array([6.0, 5.0, 5.0, 6.0]),
        is_fv_a=np.array([1, 1, 0, 0]),
        is_fv_b=np.array([1, 0, 1, 0]),
        cat_a=np.array(["ICE", "ICE", "RE", "RB"]),
        cat_b=np.array(["ICE", "RE", "ICE", "S"]),
        tod_hour=np.array([22.0, 14.0, 8.0, 12.0]),
        is_weekend=np.array([0, 0, 0, 1]),
    )
    assert X.shape == (n, len(TRANSFER_RESIDUAL_FEATURE_NAMES))
    assert np.all(np.isfinite(X))
    mh_idx = TRANSFER_RESIDUAL_FEATURE_NAMES.index("max_hold_rule_min")
    # Late evening FV->FV holds 15m, daytime FV->RE holds 5m, RV->ICE holds 0m, RB->S holds 0m
    assert X[0, mh_idx] == pytest.approx(15.0)
    assert X[1, mh_idx] == pytest.approx(5.0)
    assert X[2, mh_idx] == pytest.approx(0.0)
    assert X[3, mh_idx] == pytest.approx(0.0)

    art_p = ROOT / "data" / "processed" / "models_v5" / "iter9_ens" / "transfer_residual_head.pkl"
    if art_p.exists():
        with art_p.open("rb") as f:
            art = pickle.load(f)
        p_out = predict_transfer_residual(art, X, np.array([0.85, 0.55, 0.30, 0.92]))
        assert p_out.shape == (n,) and np.all((p_out > 0.0) & (p_out < 1.0))


def test_v6_delfi_connector_and_modality_dropout_and_transfer_brier_loss() -> None:
    """Verify Tier-3 v6 DELFI-Realtime connector readiness, modality dropout, and transfer-Brier loss."""
    import subprocess
    import sys

    from pipeline.delfi_rt_connector import (
        MOBILITHEK_DELFI_OFFER_ID,
        check_integration_readiness,
        resolve_delfi_config,
    )

    cfg = resolve_delfi_config()
    assert cfg.offer_id == MOBILITHEK_DELFI_OFFER_ID == "858688352316981248"
    rep = check_integration_readiness(probe_live=False)
    assert rep["delfi_offer_id"] == "858688352316981248"
    assert rep["strecken_info_poller_ready"] is True

    # Run Torch v6 modality dropout + HetSTGATLoss(transfer_brier_weight=0.20) in an isolated child process
    # (never import torch in same process as LightGBM on macOS ARM64)
    code = """
import torch
from pipeline.models.het_st_gat import (
    HetSTGATLoss,
    apply_v6_modality_dropout,
    resolve_modality_dropout_indices,
)
num_cols = ["d_ris", "has_msg_code", "d_ris_vel_per_h", "h_arr_min"]
null_cols = ["d_ris_vel_per_h", "has_msg_code"]
ni, mi = resolve_modality_dropout_indices(num_cols, null_cols)
assert ni == [1, 2] and mi == [0, 1]
torch.manual_seed(0)
xn = torch.ones((200, 4))
xm = torch.zeros((200, 2))
xn_d, xm_d = apply_v6_modality_dropout(xn, xm, ni, mi, p=0.5, training=True)
dropped = (xn_d[:, 1] == 0.0)
assert 60 < int(dropped.sum()) < 140
assert torch.all(xn_d[:, 0] == 1.0) and torch.all(xn_d[:, 3] == 1.0)
assert torch.all(xm_d[dropped, :] == 1.0)
xn_ev, xm_ev = apply_v6_modality_dropout(xn, xm, ni, mi, p=0.5, training=False)
assert torch.equal(xn_ev, xn) and torch.equal(xm_ev, xm)

crit = HetSTGATLoss(variogram_weight=0.12, transfer_brier_weight=0.20)
L = torch.randn((16, 16), requires_grad=True)
L_norm = 0.5 * L / L.norm(dim=-1, keepdim=True).clamp_min(1e-6)
out = {
    "logits": torch.randn((16, 20), requires_grad=True),
    "logit_cancel": torch.randn((16,), requires_grad=True),
    "L": L_norm,
}
pair_index = torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7]], dtype=torch.long)
res = crit(
    out,
    y_delay=torch.linspace(0.0, 15.0, 16),
    y_bin=torch.zeros(16, dtype=torch.long),
    y_canceled=torch.zeros(16),
    pair_index=pair_index,
    training=True,
)
assert float(res["loss_tr_brier"]) > 0.0 and torch.isfinite(res["loss"])
res["loss"].backward()
assert L.grad is not None and torch.isfinite(L.grad).all() and float(L.grad.abs().sum()) > 0.0

from pipeline.models.train_iter7_gnn_v2 import CompositeGNNv2Loss
crit2 = CompositeGNNv2Loss(variogram_weight=0.05, transfer_brier_weight=0.15)
L2 = torch.randn((16, 16), requires_grad=True)
out2 = {
    "logits": torch.randn((16, 20), requires_grad=True),
    "logit_cancel": torch.randn((16,), requires_grad=True),
    "delta_logits": torch.randn((16, 20), requires_grad=True),
    "delta_logit_cancel": torch.randn((16,), requires_grad=True),
    "L": 0.5 * L2 / L2.norm(dim=-1, keepdim=True).clamp_min(1e-6),
}
res2 = crit2(
    out2,
    y_delay=torch.linspace(0.0, 15.0, 16),
    y_bin=torch.zeros(16, dtype=torch.long),
    y_canceled=torch.zeros(16),
    pair_index=pair_index,
    training=True,
)
assert float(res2["loss_tr_brier"]) > 0.0 and float(res2["loss_vario"]) >= 0.0 and torch.isfinite(res2["loss"])
res2["loss"].backward()
assert L2.grad is not None and torch.isfinite(L2.grad).all() and float(L2.grad.abs().sum()) > 0.0
# Verify CompositeGNNv2Loss._invert_pmf_cdf spans wide bins [e_lo, e_hi] (exact midpoint at u=0.5)
p_wide = torch.zeros((1, 20), dtype=torch.float32)
p_wide[0, 15] = 1.0
c_hi = torch.cumsum(p_wide, dim=-1)
c_lo = torch.cat([torch.zeros_like(c_hi[:, :1]), c_hi[:, :-1]], dim=-1)
y_mid = crit2._invert_pmf_cdf(p_wide, c_lo, c_hi, torch.tensor([[0.5]], dtype=torch.float32))
exp_mid = 0.5 * float(crit2.bin_edges[15] + crit2.bin_edges[16])
assert abs(float(y_mid[0, 0]) - exp_mid) < 1e-3, f"Expected midpoint {exp_mid} for bin 15, got {float(y_mid[0, 0])}"
print("OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout

    # Verify nebius_run_v6.sh dry-run emits valid CLI commands (zero cloud VMs booted)
    for mode in ("cpu-prep", "gpu"):
        dr = subprocess.run(
            ["bash", str(ROOT / "pipeline" / "cloud" / "nebius_run_v6.sh"), mode, "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert dr.returncode == 0, f"nebius_run_v6.sh {mode} --dry-run failed: {dr.stderr}"
        assert "[dry-run]" in dr.stdout
        assert "--workers" not in dr.stdout
        if mode == "gpu":
            assert "--n-jobs" in dr.stdout
            assert "train_iter9_scaled_gnn" in dr.stdout
            assert "--modality-dropout-p" in dr.stdout


def test_online_calib_legacy_migration_no_poisoning(tmp_path: Path) -> None:
    """Legacy pre-migration pending_calib_preds (p_cancel_raw=0.0, pred_var=0.0) must NEVER poison cancel/spread calib."""
    import json
    import sqlite3
    import time

    from pipeline.rt_inference_daemon import (
        RTRP_BIN_CENTERS_NP,
        RollingAnomalyRingBuffer,
        apply_online_calib_to_cancel,
    )

    db_p = tmp_path / "legacy_ring.sqlite"
    now_ts = int(time.time())
    cur_hr = now_ts // 3600
    prev_hr = cur_hr - 1

    # Create a legacy pre-migration SQLite DB mimicking production before v5 online cancel/spread migration
    con = sqlite3.connect(str(db_p))
    con.execute(
        """
        CREATE TABLE pred_calib_hourly (
            hour_epoch INTEGER NOT NULL,
            regime TEXT NOT NULL,
            n_settled INTEGER NOT NULL,
            sum_err REAL NOT NULL,
            sum_sq_err REAL NOT NULL,
            sum_pit REAL NOT NULL,
            cov90_hits REAL NOT NULL,
            pit_hist_json TEXT NOT NULL,
            PRIMARY KEY (hour_epoch, regime)
        )
        """
    )
    con.execute(
        """
        CREATE TABLE pending_calib_preds (
            event_key TEXT PRIMARY KEY,
            created_ts INTEGER NOT NULL,
            sched_arr_ts INTEGER NOT NULL,
            regime TEXT NOT NULL,
            h_lead_min REAL NOT NULL,
            pred_mean REAL NOT NULL,
            q90_pred REAL NOT NULL,
            pmf20_json TEXT NOT NULL
        )
        """
    )
    pmf_leg = np.zeros(RTRP_NUM_BINS, dtype=np.float64)
    pmf_leg[0] = 0.4
    pmf_leg[4] = 0.4
    pmf_leg[8] = 0.2
    m_leg = float(pmf_leg @ RTRP_BIN_CENTERS_NP)
    # Seed 100 legacy pending rows (half will settle as canceled!)
    for i in range(100):
        con.execute(
            "INSERT INTO pending_calib_preds VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                f"2026-12-18|rv:leg{i}|1",
                now_ts - 7200,
                prev_hr * 3600 + 600,
                "RV",
                60.0,
                m_leg,
                10.0,
                json.dumps(pmf_leg.tolist()),
            ),
        )
    # Also simulate a pre-existing legacy pred_calib_hourly row with 500 settled events (sum_pred_var=0 after migration)
    con.execute(
        "INSERT INTO pred_calib_hourly VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (prev_hr - 1, "RV", 500, 0.0, 20000.0, 250.0, 450.0, json.dumps([500.0 / 64.0] * 64)),
    )
    con.commit()
    con.close()

    rb = RollingAnomalyRingBuffer(db_p)
    # Settle all 100 legacy rows (50 canceled, 50 delayed) into prev_hr
    settled = []
    for i in range(100):
        if i < 50:
            settled.append((f"2026-12-18|rv:leg{i}|1", 0.0, prev_hr * 3600 + 600, 1))
        else:
            settled.append((f"2026-12-18|rv:leg{i}|1", m_leg + 1.0, prev_hr * 3600 + 600, 0))
    n_set = rb.settle_calib_observations(settled, now_ts=now_ts, cur_hour_epoch=cur_hr)
    assert n_set == 100

    # Legacy rows MUST NOT increment n_can_tot or poison cancel_logit_shift!
    cell_prev = rb.calib_buckets[prev_hr]["RV"]
    assert cell_prev["n_can_tot"] == 0
    assert cell_prev["sum_can_actual"] == 0.0
    assert cell_prev["sum_can_pred"] == 0.0
    # Legacy rows MUST still recover accurate pred_var from pmf20_json!
    assert cell_prev["sum_pred_var"] > 100.0

    params = rb.compute_online_calib_params(cur_hr)
    assert params["RV"]["cancel_logit_shift"] == 0.0
    assert params["RV"]["cancel_odds_ratio"] == 1.0
    assert params["RV"]["n_eff_cancel_24h"] == 0.0
    # Apply online cancel calib must leave predictions completely unchanged
    p_in = np.array([0.02, 0.05], dtype=np.float64)
    p_out = apply_online_calib_to_cancel(
        p_in,
        np.array([45.0, 60.0]),
        np.array([1.0, 1.0]),
        np.array([1.0, 0.0]),
        np.array([0.0, 0.0]),
        params,
    )
    assert np.allclose(p_out, p_in)
    rb.close()


def test_v6_tabular_modality_dropout_edge_cases() -> None:
    """GBDT tabular modality dropout masks nullable cols to NaN, non-nullable to 0, preserves non-target cols."""
    from pipeline.models.common import (
        apply_v6_tabular_modality_dropout,
        resolve_tabular_modality_dropout_indices,
    )

    cols = ["h_arr_min", "d_ris_vel_per_h", "has_msg_code", "n_msg_codes", "iris_cause_age_min", "is_regional"]
    nullable = frozenset({"d_ris_vel_per_h", "iris_cause_age_min"})
    null_idx, zero_idx = resolve_tabular_modality_dropout_indices(cols, nullable)
    assert null_idx == [1, 4]
    assert zero_idx == [2, 3]

    X_base = np.ones((200, len(cols)), dtype=np.float32) * 7.0
    # p=0.0 is an exact no-op
    X0 = apply_v6_tabular_modality_dropout(X_base, cols, nullable, p=0.0, seed=1, in_place=False)
    assert X0 is X_base
    assert np.all(X0 == 7.0)

    # Empty array is a clean no-op
    X_empty = np.empty((0, len(cols)), dtype=np.float32)
    assert apply_v6_tabular_modality_dropout(X_empty, cols, nullable, p=0.5, seed=1).shape == (0, len(cols))

    # Out-of-range p raises ValueError
    with pytest.raises(ValueError):
        apply_v6_tabular_modality_dropout(X_base, cols, nullable, p=-0.1)
    with pytest.raises(ValueError):
        apply_v6_tabular_modality_dropout(X_base, cols, nullable, p=1.1)

    # p=1.0 masks every row without mutating X_base when in_place=False
    X1 = apply_v6_tabular_modality_dropout(X_base, cols, nullable, p=1.0, seed=42, in_place=False)
    assert np.all(X_base == 7.0)
    assert np.all(np.isnan(X1[:, null_idx]))
    assert np.all(X1[:, zero_idx] == 0.0)
    assert np.all(X1[:, [0, 5]] == 7.0)

    # p=0.5 masks roughly half the rows consistently per row; in_place=True mutates in place
    X_half = X_base.copy()
    out_half = apply_v6_tabular_modality_dropout(X_half, cols, nullable, p=0.5, seed=99, in_place=True)
    assert out_half is X_half
    dropped = np.isnan(X_half[:, 1])
    assert 60 <= int(dropped.sum()) <= 140
    assert np.array_equal(dropped, np.isnan(X_half[:, 4]))
    assert np.array_equal(dropped, X_half[:, 2] == 0.0)
    assert np.array_equal(dropped, X_half[:, 3] == 0.0)
    assert np.all(X_half[~dropped] == 7.0)
    assert np.all(X_half[:, [0, 5]] == 7.0)


def test_nebius_run_v6_decoupled_dag_dry_run() -> None:
    """Verify nebius_run_v6.sh decouples CPU LightGBM to Stage 1, overlaps Wave 1C, and supports R2 sync."""
    import os
    import subprocess

    script = ROOT / "pipeline" / "cloud" / "nebius_run_v6.sh"
    res_syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert res_syntax.returncode == 0, res_syntax.stderr

    res_cpu = subprocess.run(["bash", str(script), "cpu-prep", "--dry-run"], capture_output=True, text=True, check=False)
    assert res_cpu.returncode == 0, res_cpu.stderr
    cpu_lines = [ln for ln in res_cpu.stdout.splitlines() if ln.startswith("[dry-run]")]
    assert len(cpu_lines) == 4, cpu_lines
    assert "pipeline.build_snapshots_v5" in cpu_lines[0]
    assert "pipeline.models.build_features_v5" in cpu_lines[1]
    assert "pipeline.models.train_iter5_specialists" in cpu_lines[2]
    assert "--model-families lgb" in cpu_lines[2] and "--modality-dropout-p 0.5" in cpu_lines[2]
    assert "pipeline.models.train_iter6_ordinal_crps" in cpu_lines[3]
    assert "--model-families lgb" in cpu_lines[3] and "--modality-dropout-p 0.5" in cpu_lines[3]
    assert "build_gnn_graphs_v2" not in res_cpu.stdout
    assert "--model-families gpu" not in res_cpu.stdout

    res_gpu = subprocess.run(["bash", str(script), "gpu", "--dry-run"], capture_output=True, text=True, check=False)
    assert res_gpu.returncode == 0, res_gpu.stderr
    gpu_lines = [ln for ln in res_gpu.stdout.splitlines() if ln.startswith("[dry-run]")]
    assert len(gpu_lines) == 12, gpu_lines
    assert "--model-families lgb" not in res_gpu.stdout
    # Order checks: iter5 gpu -> iter5 merge + iter6 gpu -> iter6 merge + hurdle_moln -> build_gnn_graphs_v2 -> 3 GNNs -> ensemble/calib/transfer
    i5_gpu_i = next(i for i, ln in enumerate(gpu_lines) if "train_iter5_specialists" in ln and "--model-families gpu" in ln)
    i5_mrg_i = next(i for i, ln in enumerate(gpu_lines) if "train_iter5_specialists" in ln and "--model-families merge" in ln)
    i6_gpu_i = next(i for i, ln in enumerate(gpu_lines) if "train_iter6_ordinal_crps" in ln and "--model-families gpu" in ln)
    i6_mrg_i = next(i for i, ln in enumerate(gpu_lines) if "train_iter6_ordinal_crps" in ln and "--model-families merge" in ln)
    moln_i = next(i for i, ln in enumerate(gpu_lines) if "train_hurdle_moln" in ln)
    gnn_c_i = next(i for i, ln in enumerate(gpu_lines) if "build_gnn_graphs_v2" in ln)
    i9_i = next(i for i, ln in enumerate(gpu_lines) if "train_iter9_scaled_gnn" in ln)
    ens_i = next(i for i, ln in enumerate(gpu_lines) if "train_iter9_final_ensemble" in ln)
    assert i5_gpu_i < i5_mrg_i < i6_mrg_i < moln_i < gnn_c_i < i9_i < ens_i
    assert i6_gpu_i < i6_mrg_i
    assert "--modality-dropout-p 0.5" in gpu_lines[i5_gpu_i]
    assert "--modality-dropout-p 0.5" in gpu_lines[i5_mrg_i] and "--device cpu" in gpu_lines[i5_mrg_i]
    assert "--modality-dropout-p 0.5" in gpu_lines[i6_gpu_i]
    assert "--modality-dropout-p 0.5" in gpu_lines[i6_mrg_i] and "--device cpu" in gpu_lines[i6_mrg_i]
    assert "--max-cache-gib 12.0" in gpu_lines[gnn_c_i]

    # Verify R2_UPLOAD_URI emits secret-excluding rclone copy commands in dry-run
    env_r2 = {**os.environ, "R2_UPLOAD_URI": "r2:test-bucket/v6_stage1"}
    res_r2 = subprocess.run(
        ["bash", str(script), "cpu-prep", "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
        env=env_r2,
    )
    assert res_r2.returncode == 0, res_r2.stderr
    r2_lines = [ln for ln in res_r2.stdout.splitlines() if ln.startswith("[dry-run] rclone")]
    assert len(r2_lines) == 4, r2_lines
    assert all("--exclude .env" in ln and "r2:test-bucket/v6_stage1/" in ln for ln in r2_lines)


def test_v6_2024_national_holidays_and_gnn_cache_cap() -> None:
    """Verify build_features_v5 includes 2024+2025 German national holidays and GNN cache cap supports 28M rows."""
    from datetime import date
    import subprocess
    import sys

    import duckdb

    from pipeline.models.build_features_v5 import (
        GERMAN_2024_NAT_HOLIDAYS,
        GERMAN_2025_NAT_HOLIDAYS,
        _load_calendar_ferien_tables_v5,
    )

    # Check build_gnn_graphs_v2.MAX_CACHE_BYTES in a child process so parent pytest stays torch-free
    res_cap = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pipeline.models.build_gnn_graphs_v2 import MAX_CACHE_BYTES; assert MAX_CACHE_BYTES >= int(12.0 * 1024**3)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_cap.returncode == 0, res_cap.stderr

    con = duckdb.connect()
    try:
        _load_calendar_ferien_tables_v5(con, date(2024, 1, 1), date(2025, 12, 31))
        rows = con.execute("SELECT CAST(cal_date AS VARCHAR) FROM ref_calendar_date WHERE is_nat_holiday = 1").fetchall()
        hol_dates = {r[0] for r in rows}
        for d in GERMAN_2024_NAT_HOLIDAYS:
            assert d in hol_dates, f"Missing 2024 German holiday {d}"
        for d in GERMAN_2025_NAT_HOLIDAYS:
            assert d in hol_dates, f"Missing 2025 German holiday {d}"
    finally:
        con.close()


def test_v6_gbdt_decoupled_parts_roundtrip_and_md_mismatch_guard(tmp_path: Path) -> None:
    """3-process lgb->gpu->merge round-trip preserves modality_dropout_p=0.5 and rejects mismatched parts."""
    import json
    import subprocess
    import sys

    from pipeline.build_snapshots_v5 import build_snapshots_v5, generate_synthetic_bv_dataset
    from pipeline.models.build_features_v5 import run_build_v5

    raw_dir = tmp_path / "raw_bv"
    snap_dir = tmp_path / "snapshots_v6"
    feat_dir = tmp_path / "features_v6"
    models_dir = tmp_path / "models_v6"
    bench_dir = tmp_path / "benchmarks_v6"
    bench_dir.mkdir(parents=True, exist_ok=True)

    generate_synthetic_bv_dataset(raw_dir, all_12_months=True)
    build_snapshots_v5(
        input_path=raw_dir,
        output_dir=snap_dir,
        eb_out_path=snap_dir / "poc_eb_causal_v6.json",
        max_train_rows=100_000,
        is_smoke=True,
        memory_limit="4GB",
        threads=4,
        check_disk=False,
    )
    run_build_v5(
        out_dir=feat_dir,
        snapshots_dir=snap_dir,
        eb_path=snap_dir / "poc_eb_causal_v6.json",
        memory_limit="4GB",
        threads=4,
        chunk_size=1000,
        check_disk=False,
    )

    py = sys.executable
    man = str(feat_dir / "feature_manifest_v5.json")
    base_i5 = [
        py, "-m", "pipeline.models.train_iter5_specialists",
        "--snap-dir", str(snap_dir), "--feat-dir", str(feat_dir), "--manifest-path", man,
        "--models-dir", str(models_dir), "--results-path", str(bench_dir / "iter5_results.json"),
        "--n-jobs", "2", "--device", "cpu", "--blocked-cv", "--oof-folds", "2",
        "--lgb-max-bin", "127", "--skip-ablation",
        "--fv-lgb-rounds", "4", "--rv-lgb-rounds", "4", "--cancel-lgb-rounds", "4",
        "--fv-xgb-rounds", "4", "--fv-cb-rounds", "4", "--rv-xgb-rounds", "4",
        "--cancel-xgb-rounds", "4", "--cancel-cb-rounds", "4",
    ]
    base_i6 = [
        py, "-m", "pipeline.models.train_iter6_ordinal_crps",
        "--snap-dir", str(snap_dir), "--feat-dir", str(feat_dir), "--manifest-path", man,
        "--models-dir", str(models_dir), "--results-path", str(bench_dir / "iter6_results.json"),
        "--n-jobs", "2", "--device", "cpu", "--blocked-cv", "--oof-folds", "2",
        "--lgb-max-bin", "127",
        "--fv-lgb-rounds", "4", "--rv-lgb-rounds", "4", "--fv-alt-rounds", "4", "--rv-alt-rounds", "4",
    ]

    for cmd in (
        base_i5 + ["--model-families", "lgb", "--modality-dropout-p", "0.5"],
        base_i5 + ["--model-families", "gpu", "--modality-dropout-p", "0.5"],
        base_i6 + ["--model-families", "lgb", "--modality-dropout-p", "0.5"],
        base_i6 + ["--model-families", "gpu", "--modality-dropout-p", "0.5"],
    ):
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert r.returncode == 0, f"cmd failed: {cmd}\n{r.stderr[-1000:]}"

    # 1. Verify mismatch guard fires when gpu_meta.json disagrees with lgb_meta.json
    i5_gpu_meta_p = models_dir / "iter5" / "_parts" / "gpu" / "gpu_meta.json"
    orig_gpu_meta = i5_gpu_meta_p.read_text(encoding="utf-8")
    tampered = json.loads(orig_gpu_meta)
    assert tampered["modality_dropout_p"] == pytest.approx(0.5)
    tampered["modality_dropout_p"] = 0.0
    i5_gpu_meta_p.write_text(json.dumps(tampered), encoding="utf-8")
    r_bad = subprocess.run(base_i5 + ["--model-families", "merge"], capture_output=True, text=True, check=False)
    assert r_bad.returncode != 0 and "Mismatched modality_dropout_p" in (r_bad.stderr + r_bad.stdout)
    i5_gpu_meta_p.write_text(orig_gpu_meta, encoding="utf-8")

    # 2. Merge without passing --modality-dropout-p on CLI must STILL persist 0.5 from trained parts
    for cmd in (
        base_i5 + ["--model-families", "merge"],
        base_i6 + ["--model-families", "merge"],
    ):
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert r.returncode == 0, f"merge failed: {cmd}\n{r.stderr[-1000:]}"

    m5 = json.loads((models_dir / "iter5" / "model_meta.json").read_text(encoding="utf-8"))
    r5 = json.loads((bench_dir / "iter5_results.json").read_text(encoding="utf-8"))
    m6 = json.loads((models_dir / "iter6" / "model_meta.json").read_text(encoding="utf-8"))
    r6 = json.loads((bench_dir / "iter6_results.json").read_text(encoding="utf-8"))
    assert m5["modality_dropout_p"] == pytest.approx(0.5)
    assert r5["meta"]["modality_dropout_p"] == pytest.approx(0.5)
    assert m6["modality_dropout_p"] == pytest.approx(0.5)
    assert r6["meta"]["modality_dropout_p"] == pytest.approx(0.5)
