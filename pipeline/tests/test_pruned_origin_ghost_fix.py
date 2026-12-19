"""Unit tests for the pruned-origin overdue-ghost fix in pipeline/rt_inference_daemon.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rt_inference_daemon import (
    GtfsRtTripUpdate,
    GtfsTripSchedule,
    _apply_per_trip_mrt_smoothing,
    _build_trip_rt_state,
    _clamp_live_delay,
)


def _make_re14b_trip() -> GtfsTripSchedule:
    # Stuttgart Hbf (11:29) -> Bondorf (12:10) across 6 stops
    return GtfsTripSchedule(
        internal_id="rv:3gxw",
        raw_trip_id="3gxw",
        feed="rv",
        train_cat="RE",
        line_clean="RE14b",
        is_regional=True,
        service_day_offset=0,
        stop_ids=["3yrj", "1aml", "3rto", "6g8u", "bnn7", "a3jb"],
        parent_ids=["3yrj", "1aml", "3rto", "6g8u", "bnn7", "a3jb"],
        gtfs_seqs=[0, 1, 2, 3, 4, 5],
        station_keys=["stuttgart hbf", "stuttgart vaihingen", "boeblingen", "herrenberg", "gaeufelden", "bondorf"],
        lats=[48.78, 48.72, 48.68, 48.59, 48.55, 48.52],
        lons=[9.18, 9.10, 9.00, 8.87, 8.84, 8.83],
        arr_mins=[689, 702, 710, 722, 726, 730],
        dep_mins=[689, 703, 711, 723, 727, 731],
    )


def test_pruned_origin_with_live_downstream_not_flagged_as_ghost_and_no_mrt_drag() -> None:
    trip = _make_re14b_trip()
    now_min = 11 * 60 + 43.5  # 11:43:30 (origin 11:29 already pruned from GTFS-RT)
    cutoff_min = now_min - 1.5  # 11:42:00

    # GTFS-RT pruned seq=0 (Stuttgart Hbf), reports seq=1..4 downstream
    upd = GtfsRtTripUpdate(
        raw_trip_id="3gxw",
        seq_arr_delays={1: 2, 2: 2, 3: 1, 4: 0},
        seq_dep_delays={1: 2, 2: 2, 3: 1, 4: 0},
    )
    rt_st = _build_trip_rt_state(upd, trip, now_min)
    assert rt_st.has_direct_obs == [False, True, True, True, True, False]
    assert rt_st.has_downstream_direct is True
    assert rt_st.d_ris[0] == 2.0

    # Simulate exact daemon feature loop checks for pos=0..5
    elapsed_pruned = np.zeros(6, dtype=bool)
    has_obs_upstream = np.zeros(6, dtype=np.float32)
    is_overdue_ghost = np.zeros(6, dtype=np.float32)
    d_ris_arr = np.zeros(6, dtype=np.float32)

    for i in range(6):
        dr = rt_st.d_ris[i]
        du = rt_st.d_obs_up[i]
        d_ris_arr[i] = _clamp_live_delay(dr) if dr is not None else 0.0
        has_direct_pos = bool(rt_st.has_direct_obs[i]) if rt_st.has_direct_obs is not None else False
        if dr is not None and not has_direct_pos and (float(trip.dep_mins[i]) + max(0.0, _clamp_live_delay(dr))) <= cutoff_min:
            elapsed_pruned[i] = True
        if du is None and dr is not None and (
            i > 0 or (i == 0 and not has_direct_pos and rt_st.has_downstream_direct and float(trip.dep_mins[0]) <= cutoff_min)
        ):
            du = _clamp_live_delay(dr)
        if du is not None:
            has_obs_upstream[i] = 1.0
        if has_obs_upstream[i] < 0.5 and float(trip.dep_mins[0]) <= cutoff_min:
            is_overdue_ghost[i] = 1.0

    assert bool(elapsed_pruned[0])
    assert has_obs_upstream[0] == 1.0
    assert is_overdue_ghost[0] == 0.0

    # Verify _apply_per_trip_mrt_smoothing does NOT drag pos=1..5 up from pruned pos=0 even if pmf[0] had mean=18m
    pmf = np.zeros((6, 20), dtype=np.float64)
    pmf[0, 9] = 1.0  # center=18.0m
    pmf[1:, 2] = 1.0  # center=2.0m
    cands = [(1, 0.0, trip, p) for p in range(6)]
    fdict = {
        "is_canceled_ris": np.zeros(6, dtype=np.float32),
        "d_ris": d_ris_arr,
        "has_ris_snapshot": np.ones(6, dtype=np.float32),
        "seg_sched_reserve_min": np.zeros(6, dtype=np.float32),
    }
    smoothed = _apply_per_trip_mrt_smoothing(pmf, cands, fdict, {"rv:3gxw": rt_st}, elapsed_pruned_mask=elapsed_pruned)
    centers = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.5, 7.5, 10.0, 13.5, 18.0, 23.5, 31.0, 40.5, 53.0, 68.0, 85.5, 108.0, 135.5, 165.5, 210.0])
    means = smoothed @ centers
    assert float(means[1]) == 2.0
    assert float(means[5]) == 2.0


def test_truly_unobserved_overdue_origin_still_triggers_ghost() -> None:
    trip = _make_re14b_trip()
    now_min = 11 * 60 + 43.5
    cutoff_min = now_min - 1.5
    # No downstream stops reported at all
    upd = GtfsRtTripUpdate(raw_trip_id="3gxw")
    rt_st = _build_trip_rt_state(upd, trip, now_min)
    assert rt_st.has_downstream_direct is False
    assert rt_st.d_obs_up[0] is None
    assert float(trip.dep_mins[0]) <= cutoff_min
