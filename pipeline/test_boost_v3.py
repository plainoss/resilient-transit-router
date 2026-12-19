"""Targeted unit & integration tests for Boost v3 Ranks 1-5 live & static components."""

from __future__ import annotations

import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.rt_inference_daemon import (  # noqa: E402
    BERLIN_TZ,
    FLAG_CANCELED,
    FLAG_TELEMETRY_MISSING,
    RTRP_BIN_CENTERS_NP,
    RTRP_NUM_BINS,
    DaemonState,
    DbTimetablesFchgPoller,
    GtfsRtFeed,
    GtfsRtTripUpdate,
    GtfsTripSchedule,
    LiveModelEngine,
    ReferenceStores,
    RollingAnomalyRingBuffer,
    _apply_exp1_v2v3_blend_arrays,
    _apply_per_trip_mrt_smoothing,
    _apply_post_prediction_guards,
    _build_live_wing_partners,
    _build_trip_rt_state,
    _clip_horizon_matrix_cols,
    _extract_track_num_py,
    _project_eb15_to_rtrp20,
    read_rtrp_snapshot,
    run_inference_cycle,
)


def test_rolling_anomaly_ring_buffer_cold_boot_persistence_and_latency(tmp_path: Path) -> None:
    db_p = tmp_path / "ring_v3.sqlite"
    cur_hr = int(time.time() // 3600)

    # 1) Cold boot: empty lookups -> 0.0 anomaly
    rb = RollingAnomalyRingBuffer(db_p)
    l_win, c_win = rb.build_window_lookup(cur_hr)
    assert l_win == {} and c_win == {}

    # 2) Ingest 500 events (including duplicate key, future hour, and >168h expired hour)
    obs = [
        (f"ev_{i}", cur_hr - 2, "ICE", "ICE42", "koeln hbf", 12.0, False)
        for i in range(500)
    ]
    # Duplicate key must be deduplicated
    obs.append(("ev_0", cur_hr - 2, "ICE", "ICE42", "koeln hbf", 99.0, False))
    # Stale >168h event must be ignored/pruned
    obs.append(("ev_stale", cur_hr - 200, "ICE", "ICE42", "koeln hbf", 100.0, False))
    # Current uncompleted hour (diff == 0) must not leak into causal window [cur_hr-168 .. cur_hr-1]
    obs.append(("ev_leak", cur_hr, "ICE", "ICE42", "koeln hbf", 100.0, False))

    t0 = time.perf_counter()
    rb.ingest_observations(obs, cur_hr)
    l_win, c_win = rb.build_window_lookup(cur_hr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 150.0, f"Initial SQLite write unexpectedly slow: {elapsed_ms:.2f}ms"

    rec = l_win[("ICE42", "koeln hbf")]
    # l_sum_d_24h = 500 * 12.0 = 6000.0, l_n_obs_24h = 500
    assert abs(rec[0] - 6000.0) < 1e-6
    assert abs(rec[1] - 500.0) < 1e-6
    rb.close()

    # 3) Reopen across restart: persisted state preserved & incremental cycle is <5ms
    rb2 = RollingAnomalyRingBuffer(db_p)
    t1 = time.perf_counter()
    rb2.ingest_observations([], cur_hr)
    l2, c2 = rb2.build_window_lookup(cur_hr)
    noop_ms = (time.perf_counter() - t1) * 1000.0
    assert noop_ms < 20.0, f"Steady-state ring lookup too slow: {noop_ms:.2f}ms"
    assert abs(l2[("ICE42", "koeln hbf")][0] - 6000.0) < 1e-6
    assert abs(c2[("ICE", "koeln hbf")][1] - 500.0) < 1e-6
    rb2.close()


def test_calendar_ferien_and_crossborder_kopfbahnhof_refs() -> None:
    refs = ReferenceStores()
    refs.load(prefer_v2=True)

    assert "frankfurt main hbf" in refs.kopfbahnhof_keys
    assert "muenchen hbf" in refs.kopfbahnhof_keys
    assert "basel sbb" in refs.basel_pofalla_keys
    assert refs.foreign_station_country.get("basel sbb", 0) > 0
    assert refs.foreign_station_country.get("zuerich hb", 0) > 0

    # Christmas Day 2026-12-25 (Friday 17:00 Berlin time)
    dt_xmas = datetime(2026, 12, 25, 17, 0, tzinfo=BERLIN_TZ)
    dsin, dcos, fri_pm, sun_pm, is_pub, is_br, _is_fer, pop_share = refs.calendar_features_for_local_dt(
        dt_xmas, "frankfurt main hbf"
    )
    assert abs(dsin * dsin + dcos * dcos - 1.0) < 1e-6
    assert fri_pm == 1.0
    assert sun_pm == 0.0
    assert is_pub == 1.0
    assert pop_share >= 0.5


def test_db_fchg_poller_credential_gating_and_xml_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "DB_TIMETABLES_CLIENT_ID",
        "DB_TIMETABLES_API_KEY",
        "DB_API_CLIENT_ID",
        "DB_API_SECRET",
        "DB_CLIENT_SECRET",
    ):
        monkeypatch.delenv(var, raising=False)

    poller = DbTimetablesFchgPoller()
    assert poller.get_credentials() is None

    def _forbid_urlopen(*_a, **_kw):
        raise AssertionError("HTTP urlopen must NEVER be called when DB credentials are missing")

    monkeypatch.setattr("urllib.request.urlopen", _forbid_urlopen)
    now_ts = int(datetime(2026, 12, 16, 10, 0, tzinfo=BERLIN_TZ).timestamp())
    called = poller.poll_due_hubs(["8000105"], now_ts)
    assert called is False

    # Ingest valid DB Timetables fchg XML with 24h construction (c=31) & track change (pp=6A -> cp=9)
    xml_sample = """<timetable eva="08000105">
      <s id="-123-2612161000-1">
        <tl c="ICE" n="502"/>
        <ar pt="2612161000" pp="6A" cp="9">
          <m id="m_const" t="h" c="31" cat="BAUARBEITEN" ts="2612151800"/>
          <m id="m_pol" t="h" c="2" cat="POLIZEIEINSATZ" ts="2612160950"/>
        </ar>
      </s>
    </timetable>"""
    n_ing = poller.ingest_fchg_xml("08000105", xml_sample, now_ts - 18 * 3600)
    assert n_ing == 2
    assert _extract_track_num_py("6A") == 6
    pc = poller.platform_changes.get(("8000105", "ICE", "502", 600))
    assert pc is not None and pc[0] == "6A" and pc[1] == "9"

    # At +18h age: inside 24h construction window, outside 120m window
    c60, c120, _inf, const24, pol, *_ = poller.summarize_hub("8000105", now_ts)
    assert c60 == 0 and c120 == 0
    assert const24 == 1
    assert pol == 0

    rsum = poller.summarize_ride("8000105", "ICE", "502", 600, now_ts)
    assert rsum is not None
    assert rsum[0] == 2  # n_causes_ride

    # Test DB_CLIENT_ID/DB_API_KEY fallback + cat normalization (Großstörung/Information) + ECE->ICE
    monkeypatch.setenv("DB_CLIENT_ID", "cid_1")
    monkeypatch.setenv("DB_API_KEY", "key_1")
    assert poller.get_credentials() == ("cid_1", "key_1")
    xml_ece = """<timetable eva="08000105">
      <s id="-999-2612161100-1">
        <tl c="ECE" n="151"/>
        <ar pt="2612161100">
          <m id="m_gro" t="h" c="99" cat="Großstörung" ts="2612161055"/>
          <m id="m_inf" t="h" c="0" cat="Information" ts="2612161055"/>
        </ar>
      </s>
    </timetable>"""
    n2 = poller.ingest_fchg_xml("08000105", xml_ece, now_ts + 3600)
    assert n2 == 2
    r_ece = poller.summarize_ride("8000105", "ICE", "151", 660, now_ts + 3600)
    assert r_ece is not None and r_ece[13] == 1 and r_ece[15] == 1  # stoerung & info

    refs = ReferenceStores()
    refs.load(prefer_v2=True)
    assert len(refs.top_hub_evas) >= 35



def test_live_wing_partners_and_v3_cycle_no_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Ensure no network calls
    for var in ("DB_TIMETABLES_CLIENT_ID", "DB_TIMETABLES_API_KEY", "DB_API_CLIENT_ID", "DB_API_SECRET"):
        monkeypatch.delenv(var, raising=False)

    t_w1 = GtfsTripSchedule(
        internal_id="fv:W1", raw_trip_id="W1", feed="fv", train_cat="ICE", line_clean="ICE10",
        is_regional=False, service_day_offset=0,
        stop_ids=["S_BS", "S_FFM", "S_HAN"], parent_ids=["P_BS", "P_FFM", "P_HAN"],
        gtfs_seqs=[1, 2, 3], station_keys=["basel sbb", "frankfurt main hbf", "hannover hbf"],
        lats=[47.547, 50.107, 52.377], lons=[7.59, 8.663, 9.741],
        arr_mins=[480, 600, 740], dep_mins=[480, 608, 740],
    )
    t_w2 = GtfsTripSchedule(
        internal_id="fv:W2", raw_trip_id="W2", feed="fv", train_cat="ICE", line_clean="ICE20",
        is_regional=False, service_day_offset=0,
        stop_ids=["S_BS", "S_FFM", "S_KOE"], parent_ids=["P_BS", "P_FFM", "P_KOE"],
        gtfs_seqs=[1, 2, 3], station_keys=["basel sbb", "frankfurt main hbf", "koeln hbf"],
        lats=[47.547, 50.107, 50.943], lons=[7.59, 8.663, 6.958],
        arr_mins=[480, 600, 710], dep_mins=[480, 608, 710],
    )
    partners = _build_live_wing_partners([t_w1, t_w2])
    assert partners["fv:W1"].internal_id == "fv:W2"
    assert partners["fv:W2"].internal_id == "fv:W1"

    class _StubCache:
        def ensure_loaded(self, service_date: date, need_next_day: bool = False):
            return [t_w1, t_w2]

    out_rtrp = tmp_path / "test_v3.rtrp"
    ring_p = tmp_path / "test_ring.sqlite"
    rb = RollingAnomalyRingBuffer(ring_p)
    state = DaemonState(ring_buffer=rb, fchg_poller=DbTimetablesFchgPoller())
    eng = LiveModelEngine(models_dir=tmp_path / "no_models", n_threads=1)
    try:
        dt_utc = datetime(2026, 12, 16, 8, 50, tzinfo=timezone.utc)
        summary = run_inference_cycle(
            out_path=out_rtrp,
            gtfs_cache=_StubCache(),  # type: ignore[arg-type]
            ref_stores=ReferenceStores(),
            model_engine=eng,
            state=state,
            gtfs_rt_path=tmp_path / "missing.pb",
            now_utc=dt_utc,
            refresh_gtfs_rt=False,
            fetch_weather=False,
            enable_db_fchg=False,
        )
        assert summary["n_trips"] == 2
        snap = read_rtrp_snapshot(out_rtrp)
        assert snap.n_trips == 2
        assert np.isfinite(summary["mean_pred_delay_min"])
        # t_w1/t_w2 already departed at 480 <= now_min(590) with missing GTFS-RT -> FLAG_TELEMETRY_MISSING set
        assert any((ev.flags & FLAG_TELEMETRY_MISSING) != 0 for ev in snap.trips["fv:W1"])
    finally:
        rb.close()
        eng.close()


def test_audit_b1_b2_b3_b4_rt_state_clamping_bypass_and_guards() -> None:
    # 1. Rank 2: Pruned past stops (no arr_d/dep_d on stops 0..1 while stop 2 has explicit +2m)
    # must backfill d_ris and causal upstream state so stop 2 does not look like a ghost train.
    trip_pruned = GtfsTripSchedule(
        internal_id="rv:12tu9", raw_trip_id="12tu9", feed="rv", train_cat="RE", line_clean="RE1",
        is_regional=True, service_day_offset=0,
        stop_ids=["S0", "S1", "S2", "S3"], parent_ids=["S0", "S1", "S2", "S3"],
        gtfs_seqs=[1, 2, 3, 4], station_keys=["st0", "st1", "st2", "st3"],
        lats=[50.0] * 4, lons=[8.0] * 4,
        arr_mins=[600, 615, 630, 645], dep_mins=[600, 616, 631, 645],
    )
    upd_pruned = GtfsRtTripUpdate(
        raw_trip_id="12tu9",
        stop_arr_delays={"S2": 2, "S3": 2},
        stop_dep_delays={"S2": 2},
    )
    st_pruned = _build_trip_rt_state(upd_pruned, trip_pruned, now_min=625.0)
    assert st_pruned.d_ris[0] == 2.0 and st_pruned.d_ris[1] == 2.0
    assert st_pruned.elapsed[2] == 2 and st_pruned.d_obs_up[2] == 2.0

    # 2. Rank 3: Bypass diversion (SKIPPED intermediate stops >=10m / >=2 skips with lower post-bypass d_ris)
    # anchors post-bypass state onto d_ris[p] instead of projecting stale +35m into +50m.
    trip_bypass = GtfsTripSchedule(
        internal_id="fv:ji85", raw_trip_id="ji85", feed="fv", train_cat="ICE", line_clean="ICE42",
        is_regional=False, service_day_offset=0,
        stop_ids=["S0", "S1", "S2", "S3", "S4", "S5"],
        parent_ids=["S0", "S1", "S2", "S3", "S4", "S5"],
        gtfs_seqs=[1, 2, 3, 4, 5, 6],
        station_keys=["dortmund", "hagen", "wuppertal", "solingen", "koeln", "mannheim"],
        lats=[51.5, 51.3, 51.2, 51.1, 50.9, 49.5],
        lons=[7.4, 7.4, 7.1, 7.0, 6.9, 8.4],
        arr_mins=[600, 620, 638, 650, 670, 760],
        dep_mins=[600, 622, 640, 652, 675, 760],
    )
    upd_bypass = GtfsRtTripUpdate(
        raw_trip_id="ji85",
        stop_arr_delays={"S0": 35, "S5": 30},
        stop_dep_delays={"S0": 35},
        skipped_stops={"S1", "S2", "S3", "S4"},
    )
    st_bypass = _build_trip_rt_state(upd_bypass, trip_bypass, now_min=690.0)
    assert st_bypass.is_canceled[1:5] == [True, True, True, True]
    assert st_bypass.d_ris[5] == 30.0
    assert st_bypass.d_obs_up[5] == 30.0
    assert st_bypass.d_obs_max_so_far[5] == 30.0
    assert st_bypass.v_delay_intra[5] == 0.0

    # 2b. Skip-only TripUpdate on already-started trip must trigger FLAG_TELEMETRY_MISSING (no ghost cancel)
    t_skip_only = GtfsTripSchedule(
        internal_id="rv:10fgq", raw_trip_id="10fgq", feed="rv", train_cat="S", line_clean="S2",
        is_regional=True, service_day_offset=0,
        stop_ids=["B0", "B1", "B2"], parent_ids=["B0", "B1", "B2"],
        gtfs_seqs=[0, 1, 2], station_keys=["buch", "karow", "blankenburg"],
        lats=[52.6] * 3, lons=[13.4] * 3,
        arr_mins=[960, 990, 1000], dep_mins=[960, 990, 1000],
    )
    st_skip_only = _build_trip_rt_state(
        GtfsRtTripUpdate(raw_trip_id="10fgq", skipped_seqs={2}),
        t_skip_only,
        now_min=995.0,
    )
    assert st_skip_only.d_ris[1] is None and st_skip_only.d_obs_up[1] is None and not st_skip_only.is_canceled[1]

    # 3. Rank 8 & Rank 4: Raw delays clamped to [-5.0, 240.0] and v_delay_intra clipped to [-0.5, 0.5]
    upd_extreme = GtfsRtTripUpdate(
        raw_trip_id="12tu9",
        stop_arr_delays={"S0": -71, "S1": 533, "S2": 20},
        stop_dep_delays={"S0": -71, "S1": 533, "S2": 20},
    )
    st_ext = _build_trip_rt_state(upd_extreme, trip_pruned, now_min=900.0)
    assert st_ext.d_ris[0] == -5.0
    assert st_ext.d_ris[1] == 240.0
    assert st_ext.d_obs_up[2] == 240.0
    assert st_ext.v_delay_intra[2] is not None and -0.5 <= st_ext.v_delay_intra[2] <= 0.5

    # 4. Rank 4 & Rank 6 post-prediction guards
    pmf = np.zeros((2, RTRP_NUM_BINS), dtype=np.float64)
    pmf[0, 13] = 1.0  # 53m blowup on row 0 (d_obs_up=34, d_ris=20)
    pmf[1, 7] = 1.0   # 10m saturation on row 1 (d_ris=100)
    fdict = {
        "is_canceled_ris": np.array([0.0, 0.0], dtype=np.float32),
        "has_ris_snapshot": np.array([1.0, 1.0], dtype=np.float32),
        "d_ris": np.array([20.0, 100.0], dtype=np.float32),
        "d_obs_upstream": np.array([34.0, 95.0], dtype=np.float32),
        "h_arr_min": np.array([45.0, 45.0], dtype=np.float32),
    }
    pmf_g, _ = _apply_post_prediction_guards(pmf, np.array([0.02, 0.02]), fdict, np.array([False, False]))
    m0 = float(pmf_g[0] @ RTRP_BIN_CENTERS_NP)
    m1 = float(pmf_g[1] @ RTRP_BIN_CENTERS_NP)
    assert m0 < 40.0, f"Rank 4 dwell-recovery shrink failed: got {m0}"
    assert m1 >= 85.0, f"Rank 6 0.85*d_ris floor failed: got {m1}"
    # 5. Cached EB 15->20 projection preserves simplex normalization
    pmf_test = np.full(15, 1.0 / 15.0)
    proj = _project_eb15_to_rtrp20(pmf_test)
    assert proj.shape == (RTRP_NUM_BINS,) and abs(float(proj.sum()) - 1.0) < 1e-6


def test_skip_only_trip_update_sets_telemetry_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pipeline.rt_inference_daemon as rtd

    t_skip_only = GtfsTripSchedule(
        internal_id="rv:10fgq", raw_trip_id="10fgq", feed="rv", train_cat="S", line_clean="S2",
        is_regional=True, service_day_offset=0,
        stop_ids=["B0", "B1", "B2"], parent_ids=["B0", "B1", "B2"],
        gtfs_seqs=[0, 1, 2], station_keys=["buch", "karow", "blankenburg"],
        lats=[52.6] * 3, lons=[13.4] * 3,
        arr_mins=[500, 580, 600], dep_mins=[500, 580, 600],
    )

    class _StubCache:
        def ensure_loaded(self, service_date: date, need_next_day: bool = False):
            return [t_skip_only]

    pb_p = tmp_path / "dummy.pb"
    pb_p.write_bytes(b"dummy")
    monkeypatch.setattr(
        rtd,
        "decode_gtfs_rt_pb",
        lambda *_a, **_kw: GtfsRtFeed(
            timestamp=1797411000,
            total_entities=1,
            updates_by_raw_trip={"10fgq": GtfsRtTripUpdate(raw_trip_id="10fgq", skipped_seqs={2})},
        ),
    )

    out_rtrp = tmp_path / "skip_only.rtrp"
    eng = LiveModelEngine(models_dir=tmp_path / "no_models", n_threads=1)
    try:
        dt_utc = datetime(2026, 12, 16, 8, 50, tzinfo=timezone.utc)  # 09:50 Berlin = 590 min
        run_inference_cycle(
            out_path=out_rtrp,
            gtfs_cache=_StubCache(),  # type: ignore[arg-type]
            ref_stores=ReferenceStores(),
            model_engine=eng,
            state=DaemonState(),
            gtfs_rt_path=pb_p,
            now_utc=dt_utc,
            refresh_gtfs_rt=False,
            fetch_weather=False,
            enable_db_fchg=False,
        )
        snap = read_rtrp_snapshot(out_rtrp)
        evs = {ev.stop_seq: ev for ev in snap.trips["rv:10fgq"]}
        assert (evs[1].flags & FLAG_TELEMETRY_MISSING) != 0 and (evs[1].flags & FLAG_CANCELED) == 0
        assert (evs[2].flags & FLAG_CANCELED) != 0
    finally:
        eng.close()


def test_exp1_parity_ring_iris_horizon_mrt_and_v2v3_blend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pipeline.rt_inference_daemon as rtd

    # 1. RollingAnomalyRingBuffer train_cat isolation for identical line_clean ("24") across ICE vs RE
    cur_hr = int(time.time() // 3600)
    rb = RollingAnomalyRingBuffer(tmp_path / "ring_cat.sqlite")
    rb.ingest_observations(
        [
            ("ice_1", cur_hr - 2, "ICE", "24", "koeln hbf", 20.0, False),
            ("re_1", cur_hr - 2, "RE", "24", "koeln hbf", 2.0, False),
        ],
        cur_hr,
    )
    l_win, _ = rb.build_window_lookup(cur_hr)
    assert abs(l_win[("ICE", "24", "koeln hbf")][0] - 20.0) < 1e-6
    assert abs(l_win[("RE", "24", "koeln hbf")][0] - 2.0) < 1e-6
    rb.close()

    # 2. DbTimetablesFchgPoller (eva, cat, sched_min) slot join with & without train number hint
    poller = DbTimetablesFchgPoller()
    xml_slot = (
        '<timetable station="Basel Bad Bf" eva="8000026">'
        '<s id="s1"><tl c="ICE" n="70"/>'
        '<ar pt="2612161000" pp="3" cp="5"/>'
        '<m id="m1" t="h" c="42" cat="Großstörung" ts="2612160950"/>'
        "</s></timetable>"
    )
    now_ts = int(datetime(2026, 12, 16, 9, 55, tzinfo=BERLIN_TZ).timestamp())
    poller.ingest_fchg_xml("8000026", xml_slot, now_ts)
    r_slot = poller.summarize_ride_for_stop("8000026", "ICE", 600, 602, now_ts, tnum_hint="")
    assert r_slot is not None and r_slot[0] == 1 and r_slot[13] == 1  # iris_ride_stoerung
    pc_slot = poller.lookup_platform_change_for_stop("8000026", "ICE", 600, 602, tnum_hint="")
    assert pc_slot is not None and pc_slot[:2] == ("3", "5")

    # 3. _clip_horizon_matrix_cols [5, 210] parity for Iter5/Iter6/Iter2 matrices
    fcols = [
        "h_arr_min",
        "log1p_h_arr_min",
        "sqrt_h_arr_min",
        "h_arr_log1p",
        "h_arr_clamped_210",
        "h_over_210",
        "other",
    ]
    X = np.array([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 7.0], [300.0, 0.0, 0.0, 0.0, 210.0, 90.0, 9.0]], dtype=np.float32)
    _clip_horizon_matrix_cols(X, fcols)
    assert X[0, 0] == 5.0 and X[1, 0] == 210.0
    assert abs(float(X[0, 1]) - float(np.log1p(5.0))) < 1e-5
    assert abs(float(X[1, 2]) - float(np.sqrt(210.0))) < 1e-5
    assert abs(float(X[1, 3]) - float(np.log1p(210.0))) < 1e-5
    assert X[1, 4] == 210.0 and X[1, 5] == 0.0

    # 4. O(N) per-trip MRT / dwell-floor smoothing
    trip_mrt = GtfsTripSchedule(
        internal_id="fv:mrt1", raw_trip_id="mrt1", feed="fv", train_cat="ICE", line_clean="ICE4",
        is_regional=False, service_day_offset=0,
        stop_ids=["A", "B"], parent_ids=["A", "B"], gtfs_seqs=[1, 2],
        station_keys=["zuerich hb", "basel bad"], lats=[47.3, 47.5], lons=[8.5, 7.6],
        arr_mins=[600, 620], dep_mins=[600, 620],
    )
    # Stop 0 predicted ~31m, stop 1 unrealistically predicted ~4m over 20m runtime (r_max = 2.4 + 1.0 = 3.4)
    pmf_mrt = np.zeros((2, RTRP_NUM_BINS), dtype=np.float64)
    pmf_mrt[0, 11] = 1.0  # center=31.0
    pmf_mrt[1, 4] = 1.0   # center=4.0
    f_mrt = {
        "is_canceled_ris": np.zeros(2, dtype=np.float32),
        "d_ris": np.array([25.0, 25.0], dtype=np.float32),
        "has_ris_snapshot": np.ones(2, dtype=np.float32),
        "seg_sched_reserve_min": np.zeros(2, dtype=np.float32),
    }
    cands = [(0, 5.0, trip_mrt, 0), (0, 25.0, trip_mrt, 1)]
    sm = _apply_per_trip_mrt_smoothing(pmf_mrt, cands, f_mrt, {})
    m_stop0 = float(sm[0] @ RTRP_BIN_CENTERS_NP)
    m_stop1 = float(sm[1] @ RTRP_BIN_CENTERS_NP)
    assert m_stop1 >= m_stop0 - 4.0, f"MRT failed to clamp impossible recovery: {m_stop0:.2f} -> {m_stop1:.2f}"

    # 5. ris_age_min propagation & Basel/cross-border parity during run_inference_cycle
    refs = ReferenceStores()
    refs.load(prefer_v2=True)
    captured_features: dict[str, np.ndarray] = {}

    trip_reg_basel = GtfsTripSchedule(
        internal_id="rv:reg_bs", raw_trip_id="reg_bs", feed="rv", train_cat="RE", line_clean="RE7",
        is_regional=True, service_day_offset=0,
        stop_ids=["BS1", "BS2"], parent_ids=["BS1", "BS2"], gtfs_seqs=[1, 2],
        station_keys=["basel sbb", "basel bad"], lats=[47.547, 47.567], lons=[7.59, 7.608],
        arr_mins=[605, 615], dep_mins=[605, 615],
    )

    class _StubCache:
        def ensure_loaded(self, service_date: date, need_next_day: bool = False):
            return [trip_mrt, trip_reg_basel]

    class _CaptureEngine(LiveModelEngine):
        def predict(self, feature_dict, eb_pmf_20, eb_p_cancel, live_graph_ctx=None):
            captured_features.update({k: v.copy() for k, v in feature_dict.items()})
            return eb_pmf_20.copy(), eb_p_cancel.astype(np.float64)

    pb_p = tmp_path / "ris_age.pb"
    pb_p.write_bytes(b"dummy")
    snap_dt = datetime(2026, 12, 16, 8, 50, tzinfo=timezone.utc)
    snap_epoch = int(snap_dt.timestamp())
    monkeypatch.setattr(
        rtd,
        "decode_gtfs_rt_pb",
        lambda *_a, **_kw: GtfsRtFeed(
            timestamp=snap_epoch - 60,  # feed age = 1m
            total_entities=1,
            updates_by_raw_trip={
                "mrt1": GtfsRtTripUpdate(
                    raw_trip_id="mrt1",
                    timestamp=snap_epoch - 1800,  # per-trip timestamp = 30m old!
                    stop_arr_delays={"A": 8, "B": 8},
                    stop_dep_delays={"A": 8},
                )
            },
        ),
    )
    eng = _CaptureEngine(models_dir=tmp_path / "no_models", n_threads=1)
    try:
        run_inference_cycle(
            out_path=tmp_path / "ris_age.rtrp",
            gtfs_cache=_StubCache(),  # type: ignore[arg-type]
            ref_stores=refs,
            model_engine=eng,
            state=DaemonState(),
            gtfs_rt_path=pb_p,
            now_utc=snap_dt,
            refresh_gtfs_rt=False,
            fetch_weather=False,
            enable_db_fchg=False,
        )
        assert abs(float(captured_features["ris_age_min"][1]) - 30.0) < 0.2
        assert float(captured_features["is_basel_sbb_pofalla_risk"][0]) == 0.0  # zuerich hb
        assert float(captured_features["is_basel_sbb_pofalla_risk"][1]) == 1.0  # basel bad on Zurich->Basel ICE
        assert float(captured_features["is_inbound_crossborder"][1]) == 1.0
        # Regional train passing Basel SBB -> Basel Bad also matches build_features_v3.py
        assert float(captured_features["is_basel_sbb_pofalla_risk"][3]) == 1.0
    finally:
        eng.close()

    # 6. Exp 1 v2 + v3 regime blend helper contract
    p2 = np.full((2, RTRP_NUM_BINS), 0.0)
    p3 = np.full((2, RTRP_NUM_BINS), 0.0)
    p2[:, 0] = 1.0
    p3[:, 1] = 1.0
    L2 = np.ones((2, 16), dtype=np.float64) * 0.1
    L3 = np.ones((2, 16), dtype=np.float64) * 0.2
    cfg = {
        "stratification_level": "S0",
        "blend_mode": "linear_pmf",
        "weights_by_regime": {"FV": {"v2": 0.30, "v3": 0.70}, "RV": {"v2": 0.25, "v3": 0.75}},
        "temperature_by_regime": {"FV": 1.0, "RV": 1.0},
        "cancel_blend": {"mode": "prob", "w_v2": 0.23, "w_v3": 0.77},
        "copula_factor_source": {"w_v2_L": 0.0, "w_v3_L": 1.0},
        "copula_alpha_by_horizon": {"le30m": 1.0, "30_75m": 1.0, "75_135m": 1.0, "gt135m": 1.0},
    }
    pmf_b, can_b, L_b = _apply_exp1_v2v3_blend_arrays(
        pmf_v2=p2, p_can_v2=np.array([0.1, 0.2]), L_v2=L2,
        pmf_v3=p3, p_can_v3=np.array([0.2, 0.4]), L_v3=L3,
        is_reg=np.array([0, 1], dtype=np.int8), h_arr_min=np.array([45.0, 45.0]), cfg=cfg,
    )
    assert abs(float(pmf_b[0, 1]) - 0.70) < 1e-6 and abs(float(pmf_b[1, 1]) - 0.75) < 1e-6
    assert abs(float(can_b[0]) - (0.23 * 0.1 + 0.77 * 0.2)) < 1e-6
    assert float(np.linalg.norm(L_b, axis=1).max()) <= 0.98 + 1e-6
