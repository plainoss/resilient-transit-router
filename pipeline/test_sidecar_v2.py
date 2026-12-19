"""Unit and parity tests for Live Inference Sidecar v2 (Phase F Step 1)."""

from __future__ import annotations

from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import pickle
import subprocess
import sys
import threading
import time

import numpy as np

import rt_inference_daemon as rtd

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "data" / "processed" / "models"
GNN_CACHE_V2_DIR = ROOT / "data" / "processed" / "gnn_cache_v2"
FEAT_V2_MANIFEST = ROOT / "data" / "processed" / "features_v2" / "feature_manifest_v2.json"
EB_V2_PATH = ROOT / "data" / "processed" / "benchmarks" / "poc_eb_causal_v2.json"


def test_iter9_ens_139_feature_alignment_and_zero_nan_mismatch():
    assert FEAT_V2_MANIFEST.exists(), f"Missing {FEAT_V2_MANIFEST}"
    assert EB_V2_PATH.exists(), f"Missing {EB_V2_PATH}"

    iter5_meta = json.loads((MODELS_DIR / "iter5" / "model_meta.json").read_text(encoding="utf-8"))
    iter6_meta = json.loads((MODELS_DIR / "iter6" / "model_meta.json").read_text(encoding="utf-8"))
    fcols_5 = list(iter5_meta["feature_cols"])
    fcols_6 = list(iter6_meta["feature_cols"])
    assert len(fcols_5) == 139
    assert iter5_meta["drop_wx_temp_c"] is True
    assert "wx_temp_c" not in fcols_5
    assert fcols_5 == fcols_6

    # Inspect scaler_stats.pt in an isolated subprocess so torch never shares a process with GBDTs
    scaler_npz = Path("/tmp/test_sidecar_v2_scaler.npz")
    try:
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import torch, numpy as np, rt_inference_daemon as rtd; "
                    f"s = torch.load({str(GNN_CACHE_V2_DIR / 'scaler_stats.pt')!r}, map_location='cpu', weights_only=False); "
                    f"np.savez({str(scaler_npz)!r}, **rtd._extract_scaler_meta_np(s))"
                ),
            ],
            cwd=str(Path(__file__).resolve().parent),
            check=True,
        )
        with np.load(scaler_npz, allow_pickle=False) as z:
            scaler = {k: z[k].copy() for k in z.files}
    finally:
        scaler_npz.unlink(missing_ok=True)

    num_cols = [str(c) for c in scaler["num_cols"]]
    cat_cols = [str(c) for c in scaler["cat_cols"]]
    nullable_set = {str(c) for c in scaler["nullable_cols"]}
    assert len(num_cols) + len(cat_cols) == 139
    assert set(num_cols) | set(cat_cols) == set(fcols_5)

    # Synthesize 4 live causal events via _build_trip_rt_state & run_inference_cycle feature logic
    refs = rtd.ReferenceStores()
    refs.load()
    assert refs.eb_path.name == "poc_eb_causal_v2.json"
    assert len(refs.cat_avg_recovery) > 0

    trip = rtd.GtfsTripSchedule(
        internal_id="fv:ICE500",
        raw_trip_id="ICE500",
        feed="fv",
        train_cat="ICE",
        line_clean="ICE500",
        is_regional=False,
        service_day_offset=0,
        stop_ids=["S0", "S1", "S2"],
        parent_ids=["S0", "S1", "S2"],
        gtfs_seqs=[1, 2, 3],
        station_keys=["berlin hbf", "hannover hbf", "frankfurt main hbf"],
        lats=[52.525, 52.377, 50.107],
        lons=[13.369, 9.741, 8.664],
        arr_mins=[600, 700, 820],
        dep_mins=[600, 702, 820],
        agency_name="DB Fernverkehr AG",
    )
    upd = rtd.GtfsRtTripUpdate(
        raw_trip_id="ICE500",
        stop_arr_delays={"S0": 2, "S1": 9, "S2": 12},
        stop_dep_delays={"S0": 3, "S1": 8, "S2": 12},
    )
    st = rtd._build_trip_rt_state(upd, trip, now_min=715.0)
    assert st.d_obs_origin[2] == 3.0
    assert st.d_obs_max_so_far[2] == 8.0
    assert st.d_obs_min_so_far[2] == 3.0
    assert st.d_obs_delta_3stops[2] == 5.0
    assert st.n_stops_gained_delay[2] == 1
    assert st.frac_stops_late[2] == 0.5

    # Run cycle with empty/nonexistent GTFS-RT on a custom trip via direct feature dict verification
    # by constructing a full 139-feature dict with minimal synthetic arrays and verifying zero non-nullable NaNs
    n_rows = 4
    zeros = np.zeros(n_rows, dtype=np.float32)
    nans = np.full(n_rows, np.nan, dtype=np.float32)
    fdict: dict[str, np.ndarray] = {}
    for col in fcols_5:
        if col in nullable_set:
            fdict[col] = nans.copy()
        elif col == "h_arr_min":
            fdict[col] = np.array([15.0, 50.0, 120.0, 250.0], dtype=np.float32)
        elif col == "is_regional":
            fdict[col] = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
        else:
            fdict[col] = zeros.copy()
    fdict["is_canceled_ris"] = zeros.copy()

    X5 = rtd._assemble_v2_matrix(fcols_5, fdict, n_rows)
    assert X5.shape == (n_rows, 139)
    for j, col in enumerate(fcols_5):
        if col not in nullable_set:
            assert np.all(np.isfinite(X5[:, j])), f"Non-nullable column {col} has NaN/Inf"

    g = rtd.build_live_gnn_graph_np(fdict, scaler, candidates=None, umlauf_edges=None, n_rows=n_rows)
    assert g["x_num"].shape == (n_rows, len(num_cols))
    assert g["x_mask"].shape == (n_rows, len(nullable_set))
    assert g["x_cat"].shape == (n_rows, len(cat_cols))
    assert float(g["h_arr_min"].max()) <= 210.0
    assert np.all(np.isfinite(g["x_num"]))
    assert np.all(np.isfinite(g["x_mask"]))


def test_rtrp_v1_encode_decode_and_factor_L_norm_bound(tmp_path: Path):
    alpha_by_h = {"le30m": 1.0, "30_75m": 0.85, "75_135m": 1.0, "gt135m": 1.0}
    raw_L = np.full((6, rtd.RTRP_RANK_R), 0.6, dtype=np.float64)  # ||row||_2 = 2.4 > 0.985
    h_arr = np.array([10.0, 45.0, 95.0, 160.0, 20.0, 60.0], dtype=np.float32)

    scaled_L = rtd._scale_factor_L_by_horizon(raw_L, h_arr, alpha_by_h, max_norm=0.98)
    norms = np.linalg.norm(scaled_L, axis=1)
    assert np.all(norms <= 0.98 + 1e-6), f"Scaled factor_L exceeded 0.98: {norms}"

    q8 = rtd.quantize_loadings_q8_batch(scaled_L, max_norm=0.98)
    q_norms = np.linalg.norm(q8.astype(np.float64) / 127.0, axis=1)
    assert np.all(q_norms <= 0.985), f"Quantized factor_L exceeded 0.985: {q_norms}"

    pmf = np.full(rtd.RTRP_NUM_BINS, 0.05, dtype=np.float64)
    q16 = rtd.quantize_pmf_q16(pmf)
    evs = [
        rtd.RtrpEventRecord(
            stop_seq=i,
            flags=rtd.FLAG_ARRIVAL | rtd.FLAG_DEPARTURE,
            p_cancel=0.03,
            pmf_q16=q16,
            factor_loadings_q8=tuple(int(v) for v in q8[i].tolist()),
        )
        for i in range(6)
    ]
    out_p = tmp_path / "test_norm.rtrp"
    now_ts = int(time.time())
    rtd.write_rtrp_snapshot(out_p, now_ts, now_ts + 7200, {"fv:T1": evs})
    snap = rtd.read_rtrp_snapshot(out_p)
    assert snap.n_trips == 1 and snap.n_events == 6
    for ev in snap.trips["fv:T1"]:
        l2 = math.sqrt(sum((q / 127.0) ** 2 for q in ev.factor_loadings_q8))
        assert l2 <= 0.985
        assert sum(ev.pmf_q16) == 65535


def test_brightsky_weather_fetch_cache_and_fallback():
    dt_utc = datetime(2026, 12, 16, 10, 30, tzinfo=timezone.utc)
    hour_ep = int(dt_utc.timestamp() // 3600) * 3600

    # 1. Offline / timeout failure falls back cleanly with empty cache (has_weather=0 -> NaNs)
    w_offline = rtd.LiveWeatherStore(
        timeout_sec=0.3,
        brightsky_url="http://127.0.0.1:1/unreachable",
    )
    stats_err = w_offline.refresh_hubs(["berlin", "frankfurt"], dt_utc, enabled=True)
    assert stats_err["fetched"] == 0 and stats_err["failed"] >= 1
    assert w_offline.lookup("berlin", hour_ep) is None

    # 2. Disabled / --no-weather short-circuits with 0 HTTP calls
    stats_off = w_offline.refresh_hubs(["berlin"], dt_utc, enabled=False)
    assert stats_off["enabled"] is False and stats_off["fetched"] == 0

    # 3. Mock BrightSky server verifies parsing + 15-min per-hub caching
    calls = {"n": 0}

    class _MockBrightSky(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            calls["n"] += 1
            body = json.dumps(
                {
                    "weather": [
                        {
                            "timestamp": "2026-12-16T10:00:00+00:00",
                            "temperature": 1.2,
                            "wind_gust_speed": 68.0,
                            "wind_speed": 34.0,
                            "precipitation": 2.4,
                            "condition": "snow",
                        }
                    ]
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _MockBrightSky)
    t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
    t_srv.start()
    try:
        w_ok = rtd.LiveWeatherStore(
            ttl_secs=900,
            timeout_sec=2.0,
            brightsky_url=f"http://127.0.0.1:{srv.server_port}/weather",
        )
        s1 = w_ok.refresh_hubs(["berlin"], dt_utc, enabled=True)
        assert s1["fetched"] == 1 and calls["n"] == 1
        rec = w_ok.lookup("berlin", hour_ep)
        assert rec is not None
        t_c, gust, wspd, prec, snow = rec
        assert abs(t_c - 1.2) < 1e-6 and abs(gust - 68.0) < 1e-6 and snow == 1.0

        # Second call within 15 min must hit cache without calling HTTP server
        s2 = w_ok.refresh_hubs(["berlin"], dt_utc, enabled=True)
        assert s2["cached"] == 1 and calls["n"] == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_iter9_ens_ensemble_config_and_cancel_stacker_parity():
    cfg_p = MODELS_DIR / "iter9_ens" / "ensemble_config.json"
    cs_p = MODELS_DIR / "iter9_ens" / "cancel_stacker.pkl"
    assert cfg_p.exists() and cs_p.exists()

    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    with cs_p.open("rb") as f:
        cs_obj = pickle.load(f)

    # Verify S1 bucket boundaries: <=30m, (30,90], (90,150], >150m
    h_probe = np.array([5.0, 30.0, 30.1, 90.0, 90.1, 150.0, 150.1], dtype=np.float32)
    hb = rtd._iter8_horizon_4_bucket(h_probe)
    assert hb.tolist() == [0, 0, 1, 1, 2, 2, 3]

    # Verify exact stratified linear_pmf + regime temperature blending parity across ALL 8 S1 buckets
    rng = np.random.default_rng(123)
    comps = list(cfg["active_components"])
    h_arr = np.array([15.0, 60.0, 120.0, 180.0, 15.0, 60.0, 120.0, 180.0], dtype=np.float32)
    is_reg = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int8)
    n = len(h_arr)
    comp_pmfs = {c: rng.dirichlet(np.ones(20), size=n) for c in comps}

    blended = rtd._apply_iter8_stratified_blend(comp_pmfs, comps, cfg, h_arr, is_reg)
    assert blended.shape == (n, 20)
    assert np.allclose(blended.sum(axis=1), 1.0, atol=1e-6)

    expected_labels = [
        "FV|<=30m",
        "FV|30_90m",
        "FV|90_150m",
        "FV|>150m",
        "RV|<=30m",
        "RV|30_90m",
        "RV|90_150m",
        "RV|>150m",
    ]
    for idx_row, lbl in enumerate(expected_labels):
        w_bkt = cfg["weights_by_bucket"][lbl]
        ref = sum(float(w_bkt[c]) * comp_pmfs[c][idx_row] for c in comps)
        ref = ref / ref.sum()
        t_reg = float(cfg["temperature_by_regime"]["RV" if is_reg[idx_row] else "FV"])
        ref_t = rtd._softmax_temperature(np.log(np.clip(ref[None, :], 1e-7, 1.0)), t_reg)[0]
        assert np.allclose(blended[idx_row], ref_t, atol=1e-6), f"S1 bucket {lbl} mismatch"

    # Verify v2 HetSTGATv2 regime_horizon_gated bucket boundaries (<=30, <=75, <=135, >135)
    hb_v2 = rtd._copula_horizon_bucket_indices(np.array([25.0, 30.0, 65.0, 75.0, 130.0, 135.0, 140.0], dtype=np.float32))
    assert hb_v2.tolist() == [0, 0, 1, 1, 2, 2, 3]

    # Verify cancel_stacker.pkl parity with logits_no_iter2_plus_regime (3 logits + 3 regime features)
    comp_clgt = {
        "iter2": np.zeros(n, dtype=np.float64),
        "iter5": np.linspace(-3.0, 0.5, n, dtype=np.float64),
        "iter7": np.linspace(-2.5, 0.2, n, dtype=np.float64),
        "iter9": np.linspace(-2.8, 0.4, n, dtype=np.float64),
    }
    has_obs = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    fdict = {
        "h_arr_min": h_arr,
        "is_regional": is_reg.astype(np.float32),
        "has_obs_upstream": has_obs,
    }
    p_can = rtd._apply_iter8_cancel_stacker(comp_clgt, cs_obj, fdict, np.zeros(n))
    X_ref = np.column_stack(
        [
            comp_clgt["iter5"],
            comp_clgt["iter7"],
            comp_clgt["iter9"],
            is_reg.astype(np.float64),
            has_obs.astype(np.float64),
            np.log1p(np.clip(h_arr, 0.0, 210.0)) / math.log1p(210.0),
        ]
    )
    p_ref = np.clip(cs_obj["stacker"].predict_proba(X_ref)[:, 1], 1e-6, 1.0 - 1e-6)
    assert np.allclose(p_can, p_ref, atol=1e-9)


def test_model_auto_discovery_order(tmp_path: Path):
    # Real models directory must auto-discover iter9_ens first via isolated --gnn-worker (torch never in parent)
    eng_real = rtd.LiveModelEngine(models_dir=MODELS_DIR, n_threads=4)
    try:
        assert eng_real.load() == "iter9_ens"
        assert eng_real.gnn_worker is not None
        assert "torch" not in sys.modules, "Parent GBDT process must not import torch"
    finally:
        eng_real.close()

    # Empty models dir falls back cleanly to eb_fallback
    eng_empty = rtd.LiveModelEngine(models_dir=tmp_path, n_threads=1)
    try:
        assert eng_empty.load() == "eb_fallback"
    finally:
        eng_empty.close()


def test_whole_trip_selection_max_events_and_h_arr_min_clamping(tmp_path: Path):
    # Verify whole-trip selection (no mid-route chopping) and +360m FV tail extension
    t_fv = rtd.GtfsTripSchedule(
        internal_id="fv:LONG",
        raw_trip_id="LONG",
        feed="fv",
        train_cat="ICE",
        line_clean="ICE10",
        is_regional=False,
        service_day_offset=0,
        stop_ids=["S0", "S1", "S2", "S3"],
        parent_ids=["S0", "S1", "S2", "S3"],
        gtfs_seqs=[1, 2, 3, 4],
        station_keys=["hamburg hbf", "hannover hbf", "frankfurt main hbf", "muenchen hbf"],
        lats=[53.55, 52.38, 50.11, 48.14],
        lons=[10.0, 9.74, 8.66, 11.56],
        # Departs 590 <= now(600) within lookback_min=15; last stop 920 is at +320m (> +240m default horizon, <= +360m!)
        arr_mins=[590, 660, 800, 920],
        dep_mins=[590, 662, 805, 920],
    )
    t_rv1 = rtd.GtfsTripSchedule(
        internal_id="rv:R1",
        raw_trip_id="R1",
        feed="rv",
        train_cat="RE",
        line_clean="RE1",
        is_regional=True,
        service_day_offset=0,
        stop_ids=["A", "B", "C", "D"],
        parent_ids=["A", "B", "C", "D"],
        gtfs_seqs=[1, 2, 3, 4],
        station_keys=["a", "b", "c", "d"],
        lats=[50.0] * 4,
        lons=[8.0] * 4,
        arr_mins=[610, 620, 630, 640],
        dep_mins=[610, 620, 630, 640],
    )
    t_rv2 = rtd.GtfsTripSchedule(
        internal_id="rv:R2",
        raw_trip_id="R2",
        feed="rv",
        train_cat="RE",
        line_clean="RE2",
        is_regional=True,
        service_day_offset=0,
        stop_ids=["E", "F", "G"],
        parent_ids=["E", "F", "G"],
        gtfs_seqs=[1, 2, 3],
        station_keys=["e", "f", "g"],
        lats=[50.0] * 3,
        lons=[8.0] * 3,
        arr_mins=[650, 660, 670],
        dep_mins=[650, 660, 670],
    )

    class _StubCache:
        def ensure_loaded(self, service_date, need_next_day=False):
            return [t_fv, t_rv1, t_rv2]

    out_p = tmp_path / "whole.rtrp"
    eng = rtd.LiveModelEngine(models_dir=tmp_path / "empty", n_threads=1)
    try:
        # 10:00 Berlin == 08:00 UTC in winter (2026-12-16) -> now_min = 600
        dt_utc = datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)
        summary = rtd.run_inference_cycle(
            out_path=out_p,
            gtfs_cache=_StubCache(),  # type: ignore[arg-type]
            ref_stores=rtd.ReferenceStores(),
            model_engine=eng,
            state=rtd.DaemonState(),
            gtfs_rt_path=tmp_path / "missing.pb",
            max_events=8,  # fits t_fv(4) + t_rv1(4) = 8; must NOT chop t_rv2 partially!
            now_utc=dt_utc,
            refresh_gtfs_rt=False,
            fetch_weather=False,
            enable_db_fchg=False,
        )
        snap = rtd.read_rtrp_snapshot(out_p)
        assert summary["n_events"] == 8
        assert len(snap.trips["fv:LONG"]) == 4  # includes +320m terminus stop!
        assert len(snap.trips["rv:R1"]) == 4
        assert "rv:R2" not in snap.trips
    finally:
        eng.close()

    # Verify build_live_gnn_graph_np clamps h_arr_min to [5.0, 210.0]
    scaler_npz = {
        "num_cols": np.array(["h_arr_min", "sqrt_h_arr_min", "log1p_h_arr_min"]),
        "nullable_cols": np.array([]),
        "cat_cols": np.array(["cat_idx", "owner_idx", "tod_bucket"]),
        "mean": np.array([60.0, 7.0, 3.8], dtype=np.float32),
        "std": np.array([50.0, 3.0, 0.9], dtype=np.float32),
        "impute_vals": np.array([60.0, 7.0, 3.8], dtype=np.float32),
        "prior_extra_mean": np.zeros(9, dtype=np.float32),
        "prior_extra_std": np.ones(9, dtype=np.float32),
        "n_cat_vocab": np.array([6]),
        "n_owner_vocab": np.array([10]),
    }
    g = rtd.build_live_gnn_graph_np(
        {
            "h_arr_min": np.array([0.0, 2.0, 250.0], dtype=np.float32),
            "sqrt_h_arr_min": np.array([0.0, 1.41, 15.8], dtype=np.float32),
            "log1p_h_arr_min": np.array([0.0, 1.1, 5.5], dtype=np.float32),
        },
        scaler_npz,
        candidates=None,
        umlauf_edges=None,
        n_rows=3,
    )
    assert float(g["h_arr_min"].min()) >= 5.0
    assert float(g["h_arr_min"].max()) <= 210.0
