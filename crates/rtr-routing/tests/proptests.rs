//! Property-based invariant tests for `rtr-routing`:
//! - `prop_walk_pace_and_hub_override_monotonicity`
//! - `prop_delayed_earlier_catch_baseline`

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use proptest::prelude::*;
use rtr_core::{
    ClusterEpoch, ClusterId, EpochSec, FactorVec, JourneyUidV2, LegKind, OperatorUid, QueryRequest,
    RealtimeState, RiskProfile, RtEpoch, SchedEpoch, StopId, StudentNu, TicketMode, TransitRunKey,
    WalkPace,
};
use rtr_routing::{
    CandidateItinerary, CandidateTransitLeg, DELAY_BIN_BOUNDS_MIN, ForecastAvailability,
    ForecastSnapshotMeta, InMemoryForecastSource, NUM_DELAY_BINS, RoutingConfig, StopEventForecast,
    scale_intermediate_transfer_sec, score_candidates,
};

fn normalized_pmf15_strategy() -> impl Strategy<Value = [f32; NUM_DELAY_BINS]> {
    prop::collection::vec(0.0f32..10.0f32, NUM_DELAY_BINS).prop_map(|mut raw| {
        let sum: f32 = raw.iter().copied().sum();
        let mut out = [0.0f32; NUM_DELAY_BINS];
        if sum <= 1e-6 {
            out[0] = 1.0;
        } else {
            for (dst, v) in out.iter_mut().zip(raw.drain(..)) {
                *dst = v / sum;
            }
        }
        out
    })
}

fn build_forecast_from_pmf(pmf15: [f32; NUM_DELAY_BINS]) -> StopEventForecast {
    let mut mean = 0.0f64;
    let mut p_gt5 = 0.0f64;
    let mut p_gt15 = 0.0f64;
    for (idx, (&p, &(lo, hi))) in pmf15.iter().zip(DELAY_BIN_BOUNDS_MIN.iter()).enumerate() {
        let pf = f64::from(p).max(0.0);
        mean += pf * if idx == 0 { 0.0 } else { 0.5 * (lo + hi) };
        if lo >= 5.0 {
            p_gt5 += pf;
        }
        if lo >= 15.0 {
            p_gt15 += pf;
        }
    }
    StopEventForecast::from_factor_vec_with_stats(
        0.0,
        p_gt5.clamp(0.0, 1.0),
        p_gt15.clamp(0.0, p_gt5.clamp(0.0, 1.0)),
        mean,
        mean,
        mean + 2.0,
        mean + 5.0,
        mean + 8.0,
        mean + 10.0,
        pmf15,
        None,
        FactorVec::default(),
    )
}

fn mk_juid(tag: &str, dep: i64) -> (OperatorUid, JourneyUidV2) {
    let op = OperatorUid::parse("de-db:db").unwrap();
    let j = JourneyUidV2::compute_raw(
        &op,
        "ICE",
        tag,
        "e1:s0",
        "e1:s2",
        "2026-12-27",
        &format!("{tag}_{dep}"),
    )
    .unwrap();
    (op, j)
}

fn base_req(pace: WalkPace) -> QueryRequest {
    QueryRequest {
        origin: ClusterId::new(ClusterEpoch(1), StopId::new("orig").unwrap()),
        destination: ClusterId::new(ClusterEpoch(1), StopId::new("dest").unwrap()),
        min_dep: SchedEpoch::from_utc(1_766_822_400),
        max_dep: SchedEpoch::from_utc(1_766_836_800),
        mode: TicketMode::Flex,
        walk_pace: pace,
        max_transfers: 3,
        risk: RiskProfile::Balanced,
        theta: 0.05,
        include_alternatives: false,
        limit: Some(10),
        miss_penalty_min: Some(45.0),
        deadline_min: None,
        sim: Vec::new(),
    }
}

fn two_leg_candidate(
    gap_min: i64,
    walk_sec: u32,
    is_user_override: bool,
    op: &OperatorUid,
    j1: &JourneyUidV2,
    j2: &JourneyUidV2,
) -> CandidateItinerary {
    let t0 = 1_766_822_400i64;
    let arr1 = t0 + 3600;
    let dep2 = arr1 + gap_min * 60;
    let arr2 = dep2 + 3600;
    let s0 = StopId::new("S0").unwrap();
    let s1 = StopId::new("S1").unwrap();
    let s2 = StopId::new("S2").unwrap();
    let rk1 = TransitRunKey::try_new(
        LegKind::Transit,
        op.clone(),
        j1.clone(),
        s0.clone(),
        s1.clone(),
        SchedEpoch::from_utc(t0),
    )
    .unwrap();
    let rk2 = TransitRunKey::try_new(
        LegKind::Transit,
        op.clone(),
        j2.clone(),
        s1.clone(),
        s2.clone(),
        SchedEpoch::from_utc(dep2),
    )
    .unwrap();
    CandidateItinerary {
        dep_sched: SchedEpoch::from_utc(t0),
        arr_sched: SchedEpoch::from_utc(arr2),
        dep_rt: None,
        arr_rt: None,
        origin_access_sec: 0,
        dest_access_sec: 0,
        transfers: 1,
        transit_keys: vec![rk1.clone(), rk2.clone()],
        legs: vec![
            CandidateTransitLeg {
                trip_idx: 0,
                line_name: "ICE 100".into(),
                service_class: "ICE".into(),
                is_long_distance: true,
                board_stop_idx: 0,
                alight_stop_idx: 1,
                board_stop: s0,
                alight_stop: s1.clone(),
                board_stop_name: "Stop 0".into(),
                alight_stop_name: "Stop 1".into(),
                board_seq: 1,
                alight_seq: 2,
                board_pos: Some(0),
                alight_pos: Some(1),
                sched_dep: SchedEpoch::from_utc(t0),
                sched_arr: SchedEpoch::from_utc(arr1),
                rt_dep: None,
                rt_arr: None,
                dep_delay_sec: None,
                arr_delay_sec: None,
                rt_state: RealtimeState::Scheduled,
                track_changed: false,
                is_stay_seated_from_prev: false,
                transfer_walk_before_sec: 0,
                base_transfer_walk_before_sec: 0,
                is_user_override: false,
                default_transfer_walk_before_sec: 0,
                transfer_is_same_platform: false,
                transfer_is_same_island: false,
                transfer_distance_m: None,
                run_key: rk1,
            },
            CandidateTransitLeg {
                trip_idx: 1,
                line_name: "ICE 200".into(),
                service_class: "ICE".into(),
                is_long_distance: true,
                board_stop_idx: 1,
                alight_stop_idx: 2,
                board_stop: s1,
                alight_stop: s2,
                board_stop_name: "Stop 1".into(),
                alight_stop_name: "Stop 2".into(),
                board_seq: 1,
                alight_seq: 2,
                board_pos: Some(0),
                alight_pos: Some(1),
                sched_dep: SchedEpoch::from_utc(dep2),
                sched_arr: SchedEpoch::from_utc(arr2),
                rt_dep: None,
                rt_arr: None,
                dep_delay_sec: None,
                arr_delay_sec: None,
                rt_state: RealtimeState::Scheduled,
                track_changed: false,
                is_stay_seated_from_prev: false,
                transfer_walk_before_sec: walk_sec,
                base_transfer_walk_before_sec: walk_sec,
                is_user_override,
                default_transfer_walk_before_sec: walk_sec,
                transfer_is_same_platform: false,
                transfer_is_same_island: false,
                transfer_distance_m: None,
                run_key: rk2,
            },
        ],
        from_static_pass: false,
        risk_upper_bound: 0,
        k_sweep_scale_bps: 10_000,
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(128), ..ProptestConfig::default() })]

    /// Invariant #5/#6/#8: Walk pace (`Fast <= Normal <= Relaxed3 <= Relaxed5`) and
    /// custom hub walk overrides (`walk_a <= walk_b`) are strictly monotone in
    /// min transfer time, catch probability, and expected arrival.
    #[test]
    fn prop_walk_pace_and_hub_override_monotonicity(
        gap_min in 3i64..=30i64,
        walk_a_min in 1u32..=15u32,
        walk_extra_min in 0u32..=15u32,
        pmf15 in normalized_pmf15_strategy(),
    ) {
        let walk_b_min = walk_a_min + walk_extra_min;
        let base_sec = walk_a_min * 60;

        // 1) Walk pace ordering: Fast <= Normal <= Relaxed3 <= Relaxed5
        let paces = [WalkPace::Fast, WalkPace::Normal, WalkPace::Relaxed3, WalkPace::Relaxed5];
        let scaled: Vec<u32> = paces
            .iter()
            .map(|&p| scale_intermediate_transfer_sec(base_sec, p, 1.0))
            .collect();
        for w in scaled.windows(2) {
            prop_assert!(w[0] <= w[1], "walk pace not monotone: {:?}", scaled);
        }

        // 2) Custom hub walk monotonicity (`walk_a <= walk_b`) via real `score_candidates`
        let (op, j1) = mk_juid("100", 1_766_822_400);
        let (_, j2) = mk_juid("200", 1_766_822_400 + 3600 + gap_min * 60);
        let fc = build_forecast_from_pmf(pmf15);
        let mut source = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            bundle_sha256: Some("aa".repeat(32)),
            generated_at: None,
            copula_nu: StudentNu::new(8.0).unwrap(),
        });
        source.insert(j1.clone(), 2, fc.clone());
        source.insert(j2.clone(), 2, fc);

        let cfg = RoutingConfig {
            mc_trials: 256,
            miss_penalty_min: Some(45.0),
            ..RoutingConfig::default()
        };
        let req = base_req(WalkPace::Normal);
        let cand_a = two_leg_candidate(gap_min, walk_a_min * 60, true, &op, &j1, &j2);
        let cand_b = two_leg_candidate(gap_min, walk_b_min * 60, true, &op, &j1, &j2);
        let res_a = score_candidates(vec![cand_a], &source, &req, EpochSec::new(1_766_822_000), &cfg);
        let res_b = score_candidates(vec![cand_b], &source, &req, EpochSec::new(1_766_822_000), &cfg);

        let ma = &res_a.itineraries[0].metrics;
        let mb = &res_b.itineraries[0].metrics;
        let ca = ma.transfer_catch_probs[0];
        let cb = mb.transfer_catch_probs[0];
        prop_assert!(
            ca + 1e-6 >= cb,
            "catch_prob increased when walk grew ({walk_a_min}m -> {walk_b_min}m): {ca} < {cb}"
        );
        prop_assert!(
            ma.expected_duration_min.unwrap() <= mb.expected_duration_min.unwrap() + 1e-6,
            "expected duration shrank when walk grew ({walk_a_min}m -> {walk_b_min}m)"
        );
    }

    /// Invariant #4/#5: Delayed-earlier catch (`dep_eff > dep_sched`, `sched_arr` of
    /// leg 1 after `sched_dep` of leg 2) yields `p50_arr >= arr_eff - 1e-6` without
    /// charging a phantom `dep_eff - dep_sched` double-delay when `delay == 0`.
    #[test]
    fn prop_delayed_earlier_catch_baseline(
        dep_delay_min in 10i64..=45i64,
        ride_min in 20i64..=90i64,
    ) {
        let t0 = 1_766_822_400i64;
        let arr1 = t0 + 3600;
        let dep2_sched = arr1 - 5 * 60;
        let dep2_rt = dep2_sched + dep_delay_min * 60;
        let arr2_sched = dep2_sched + ride_min * 60;
        let arr2_rt = dep2_rt + ride_min * 60;

        let (op, j1) = mk_juid("dec1", t0);
        let (_, j2) = mk_juid("dec2", dep2_sched);
        let mut zero_pmf = [0.0f32; NUM_DELAY_BINS];
        zero_pmf[0] = 1.0;
        let fc = build_forecast_from_pmf(zero_pmf);
        let mut source = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            bundle_sha256: Some("bb".repeat(32)),
            generated_at: None,
            copula_nu: StudentNu::new(8.0).unwrap(),
        });
        source.insert(j1.clone(), 2, fc.clone());
        source.insert(j2.clone(), 2, fc);

        let s0 = StopId::new("S0").unwrap();
        let s1 = StopId::new("S1").unwrap();
        let s2 = StopId::new("S2").unwrap();
        let rk1 = TransitRunKey::try_new(
            LegKind::Transit,
            op.clone(),
            j1,
            s0.clone(),
            s1.clone(),
            SchedEpoch::from_utc(t0),
        )
        .unwrap();
        let rk2 = TransitRunKey::try_new(
            LegKind::Transit,
            op,
            j2,
            s1.clone(),
            s2.clone(),
            SchedEpoch::from_utc(dep2_sched),
        )
        .unwrap();

        let cand = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(t0),
            arr_sched: SchedEpoch::from_utc(arr2_sched),
            dep_rt: Some(RtEpoch::from_utc(t0)),
            arr_rt: Some(RtEpoch::from_utc(arr2_rt)),
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: vec![rk1.clone(), rk2.clone()],
            legs: vec![
                CandidateTransitLeg {
                    trip_idx: 0,
                    line_name: "RE 1".into(),
                    service_class: "RE".into(),
                    is_long_distance: false,
                    board_stop_idx: 0,
                    alight_stop_idx: 1,
                    board_stop: s0,
                    alight_stop: s1.clone(),
                    board_stop_name: "Stop 0".into(),
                    alight_stop_name: "Stop 1".into(),
                    board_seq: 1,
                    alight_seq: 2,
                    board_pos: Some(0),
                    alight_pos: Some(1),
                    sched_dep: SchedEpoch::from_utc(t0),
                    sched_arr: SchedEpoch::from_utc(arr1),
                    rt_dep: Some(RtEpoch::from_utc(t0)),
                    rt_arr: Some(RtEpoch::from_utc(arr1)),
                    dep_delay_sec: Some(0),
                    arr_delay_sec: Some(0),
                    rt_state: RealtimeState::Scheduled,
                    track_changed: false,
                    is_stay_seated_from_prev: false,
                    transfer_walk_before_sec: 0,
                    base_transfer_walk_before_sec: 0,
                    is_user_override: false,
                    default_transfer_walk_before_sec: 0,
                    transfer_is_same_platform: false,
                    transfer_is_same_island: false,
                    transfer_distance_m: None,
                    run_key: rk1,
                },
                CandidateTransitLeg {
                    trip_idx: 1,
                    line_name: "ICE 50".into(),
                    service_class: "ICE".into(),
                    is_long_distance: true,
                    board_stop_idx: 1,
                    alight_stop_idx: 2,
                    board_stop: s1,
                    alight_stop: s2,
                    board_stop_name: "Stop 1".into(),
                    alight_stop_name: "Stop 2".into(),
                    board_seq: 1,
                    alight_seq: 2,
                    board_pos: Some(0),
                    alight_pos: Some(1),
                    sched_dep: SchedEpoch::from_utc(dep2_sched),
                    sched_arr: SchedEpoch::from_utc(arr2_sched),
                    rt_dep: Some(RtEpoch::from_utc(dep2_rt)),
                    rt_arr: Some(RtEpoch::from_utc(arr2_rt)),
                    dep_delay_sec: Some((dep_delay_min * 60) as i32),
                    arr_delay_sec: Some((dep_delay_min * 60) as i32),
                    rt_state: RealtimeState::Delayed((dep_delay_min * 60) as i32),
                    track_changed: false,
                    is_stay_seated_from_prev: false,
                    transfer_walk_before_sec: 180,
                    base_transfer_walk_before_sec: 180,
                    is_user_override: false,
                    default_transfer_walk_before_sec: 180,
                    transfer_is_same_platform: false,
                    transfer_is_same_island: false,
                    transfer_distance_m: None,
                    run_key: rk2,
                },
            ],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };

        let cfg = RoutingConfig {
            mc_trials: 128,
            miss_penalty_min: Some(45.0),
            ..RoutingConfig::default()
        };
        let req = base_req(WalkPace::Normal);
        let res = score_candidates(vec![cand], &source, &req, EpochSec::new(t0 - 300), &cfg);
        let it = &res.itineraries[0];
        let p50_dur = it.metrics.p50_duration_min.unwrap();
        let dep_eff_min = t0 as f64 / 60.0;
        let arr_eff_min = arr2_rt as f64 / 60.0;
        let p50_arr_min = dep_eff_min + p50_dur;

        prop_assert!(
            p50_arr_min + 1e-6 >= arr_eff_min,
            "p50_arr {p50_arr_min} < arr_eff {arr_eff_min}"
        );
        let credited_dep = rtr_routing::credited_live_dep_delay_min(dep_delay_min as i32);
        if (-5.0 + credited_dep) >= 5.0 {
            prop_assert!(
                (p50_arr_min - arr_eff_min).abs() < 1e-3,
                "phantom double-delay charged: p50_arr={p50_arr_min}, arr_eff={arr_eff_min}"
            );
        }
    }
}
