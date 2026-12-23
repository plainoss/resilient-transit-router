//! Itinerary-level forecast coverage + on-time semantics:
//! * metrics are withheld when a not-yet-alighted leg has no forecast (no degenerate
//!   P10 = P50 = P90 distributions from silently assuming zero delay);
//! * legs that already ran keep their observed delay and do not block scoring;
//! * `prob_on_time_*` never exceeds `prob_no_missed_transfer` (a missed transfer is not
//!   "on time" even when a flat miss penalty happens to land under the threshold).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use rtr_core::{
    AgencyId, ClusterEpoch, ClusterId, EpochSec, FactorVec, FeedId, JourneyUidKey, JourneyUidV2,
    LevelTag, OperatorUid, QueryRequest, RealtimeState, RiskProfile, SchedEpoch, StopId, StudentNu,
    TicketMode, WalkPace,
};
use rtr_routing::{
    ForecastAvailability, ForecastSnapshotMeta, InMemoryForecastSource, NUM_DELAY_BINS,
    RoutingConfig, StopEventForecast, SyntheticTimetable, ViewStopRt, ViewStopTime, route_query,
};

// 2026-12-22 00:00:00 UTC
const BASE_DAY_UTC: i64 = 1_766_361_600;

fn hhmm(h: i64, m: i64) -> SchedEpoch {
    SchedEpoch::from_utc(BASE_DAY_UTC + h * 3600 + m * 60)
}

fn now_at(h: i64, m: i64) -> EpochSec {
    EpochSec::new(BASE_DAY_UTC + h * 3600 + m * 60)
}

fn cluster(anchor: &str) -> ClusterId {
    ClusterId::new(ClusterEpoch(1), StopId::new(anchor).unwrap())
}

fn juid(op: &OperatorUid, line: &str, o: &ClusterId, d: &ClusterId) -> JourneyUidV2 {
    JourneyUidV2::compute(&JourneyUidKey {
        operator_uid: op.clone(),
        service_class: "RE".to_string(),
        line_token: line.to_string(),
        origin_cluster: o.clone(),
        dest_cluster: d.clone(),
        service_date: "2026-12-22".to_string(),
        disambig: line.to_string(),
    })
    .unwrap()
}

fn fc(p_gt15: f64, exp_min: f64) -> StopEventForecast {
    let mut pmf = [0.0f32; NUM_DELAY_BINS];
    pmf[0] = (1.0 - p_gt15) as f32;
    pmf[8] = p_gt15 as f32;
    StopEventForecast::from_factor_vec_with_stats(
        0.001,
        p_gt15,
        p_gt15,
        exp_min,
        exp_min,
        exp_min + 2.0,
        exp_min + 5.0,
        exp_min + 8.0,
        exp_min + 11.0,
        pmf,
        None,
        FactorVec::zero(),
    )
}

fn meta(at: EpochSec) -> ForecastSnapshotMeta {
    ForecastSnapshotMeta {
        availability: ForecastAvailability::Available,
        generated_at: Some(at),
        bundle_sha256: Some("test".to_string()),
        copula_nu: StudentNu::new(4.5).unwrap(),
    }
}

struct Scenario {
    tt: SyntheticTimetable,
    t1: JourneyUidV2,
    t2: JourneyUidV2,
    origin: ClusterId,
    dest: ClusterId,
}

/// `A --T1 10:00→10:30--> HUB(p1) ~5 min walk~ HUB(p2) --T2 dep→11:30--> C`.
fn scenario(t2_dep: SchedEpoch, t1_rt: ViewStopRt) -> Scenario {
    let (a, hub, c) = (cluster("aaaa"), cluster("hubb"), cluster("cccc"));
    let mut tt = SyntheticTimetable::new();
    let sa = tt.add_stop(
        StopId::new("aaaa_1").unwrap(),
        "A",
        a.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let h1 = tt.add_stop(
        StopId::new("hubb_1").unwrap(),
        "Hub 1",
        hub.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let h2 = tt.add_stop(
        StopId::new("hubb_2").unwrap(),
        "Hub 2",
        hub.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let sc = tt.add_stop(
        StopId::new("cccc_1").unwrap(),
        "C",
        c.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    tt.add_footpath(h1, h2, 300, false, true);
    tt.add_footpath(h2, h1, 300, false, true);
    tt.close_footpaths();

    let op = OperatorUid::from_parts(
        &FeedId::new("rv_free").unwrap(),
        &AgencyId::new("DB").unwrap(),
    )
    .unwrap();
    let t1 = juid(&op, "RE 1", &a, &hub);
    let t2 = juid(&op, "RE 2", &hub, &c);
    let st = |stop, seq, arr: SchedEpoch, dep: SchedEpoch, pickup, drop_off| ViewStopTime {
        stop,
        seq,
        sched_arr: arr,
        sched_dep: dep,
        pickup,
        drop_off,
    };
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("RE 1", "RE", false, op.clone(), t1.clone(), false),
        vec![
            st(sa, 1, hhmm(10, 0), hhmm(10, 0), true, false),
            st(h1, 2, hhmm(10, 30), hhmm(10, 30), false, true),
        ],
        vec![ViewStopRt::NO_DATA, t1_rt],
        RealtimeState::Scheduled,
    );
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("RE 2", "RE", false, op, t2.clone(), false),
        vec![
            st(h2, 1, t2_dep, t2_dep, true, false),
            st(sc, 2, hhmm(11, 30), hhmm(11, 30), false, true),
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );
    Scenario {
        tt,
        t1,
        t2,
        origin: a,
        dest: c,
    }
}

fn run(s: &Scenario, fcs: &InMemoryForecastSource, now: EpochSec) -> rtr_routing::RouteResponse {
    let req = QueryRequest {
        origin: s.origin.clone(),
        destination: s.dest.clone(),
        min_dep: hhmm(9, 55),
        max_dep: hhmm(10, 5),
        mode: TicketMode::Regional,
        walk_pace: WalkPace::Normal,
        max_transfers: 2,
        risk: RiskProfile::Balanced,
        theta: RiskProfile::Balanced.default_theta(),
        include_alternatives: true,
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
    };
    route_query(&s.tt, fcs, &req, now, &RoutingConfig::default()).unwrap()
}

#[test]
fn partially_covered_itinerary_has_no_metrics_but_fully_covered_does() {
    let s = scenario(hhmm(10, 45), ViewStopRt::NO_DATA);

    // Only the first leg is forecast: the second leg would silently assume zero delay.
    let mut partial = InMemoryForecastSource::new(meta(now_at(9, 0)));
    partial.insert(s.t1.clone(), 2, fc(0.2, 3.0));
    let resp = run(&s, &partial, now_at(9, 0));
    assert!(!resp.itineraries.is_empty());
    for it in &resp.itineraries {
        assert!(it.legs.iter().any(|l| l.has_forecast), "leg 0 has one");
        assert!(it.legs.iter().any(|l| !l.has_forecast), "leg 1 has none");
        assert!(
            !it.metrics.has_forecast,
            "partial coverage must not yield MC metrics"
        );
        assert!(it.metrics.p90_duration_min.is_none());
        assert!(it.metrics.prob_no_missed_transfer.is_none());
    }

    let mut full = InMemoryForecastSource::new(meta(now_at(9, 0)));
    full.insert(s.t1.clone(), 2, fc(0.2, 3.0));
    full.insert(s.t2.clone(), 2, fc(0.2, 3.0));
    let resp = run(&s, &full, now_at(9, 0));
    assert!(
        resp.itineraries
            .iter()
            .all(|it| it.metrics.has_forecast && it.metrics.p90_duration_min.is_some())
    );
}

#[test]
fn leg_that_already_alighted_does_not_block_scoring() {
    // T1 already arrived at 10:30 (observed +1 min); only the still-running T2 is forecast.
    let s = scenario(
        hhmm(10, 45),
        ViewStopRt {
            state: RealtimeState::Delayed(60),
            arr_delay_sec: Some(60),
            dep_delay_sec: Some(60),
            track_changed: false,
        },
    );
    let mut only_t2 = InMemoryForecastSource::new(meta(now_at(10, 10)));
    only_t2.insert(s.t2.clone(), 2, fc(0.1, 2.0));

    let before_arrival = run(&s, &only_t2, now_at(10, 10));
    assert!(
        before_arrival
            .itineraries
            .iter()
            .all(|it| !it.metrics.has_forecast),
        "T1 has not alighted yet at 10:10 and has no forecast"
    );

    // A forecast snapshot generated at 10:40 (the previous one would be stale by then).
    let mut only_t2_late = InMemoryForecastSource::new(meta(now_at(10, 40)));
    only_t2_late.insert(s.t2.clone(), 2, fc(0.1, 2.0));
    let after_arrival = run(&s, &only_t2_late, now_at(10, 40));
    assert!(!after_arrival.itineraries.is_empty());
    assert!(
        after_arrival
            .itineraries
            .iter()
            .all(|it| it.metrics.has_forecast),
        "T1 alighted at 10:31 < now: observed delay is used, T2 forecast scores the rest"
    );
}

#[test]
fn static_pass_itinerary_keeps_live_delay_and_scores_it() {
    // T1 is announced 20 min late at the hub (arrives 10:50) but T2 leaves at 10:38: the
    // real-time pass can no longer use this connection, only the schedule-only pass finds it.
    // The itinerary must still carry the live delay (so the UI warns), and the Monte Carlo
    // must see that delay (catch probability ~0), instead of silently showing a clean plan.
    let s = scenario(
        hhmm(10, 38),
        ViewStopRt {
            state: RealtimeState::Delayed(1200),
            arr_delay_sec: Some(1200),
            dep_delay_sec: Some(1200),
            track_changed: false,
        },
    );
    let mut full = InMemoryForecastSource::new(meta(now_at(9, 0)));
    full.insert(s.t1.clone(), 2, fc(0.05, 3.0));
    full.insert(s.t2.clone(), 2, fc(0.05, 1.0));
    let resp = run(&s, &full, now_at(9, 0));
    let it = resp
        .itineraries
        .iter()
        .find(|it| it.legs.len() == 2)
        .expect("schedule-feasible itinerary must stay visible");
    assert!(it.from_static_pass, "only the static pass can find it");
    let leg0 = &it.legs[0];
    assert_eq!(leg0.arr_delay_sec, Some(1200), "live arrival delay kept");
    assert!(leg0.rt_arr.is_some(), "live arrival time kept");
    assert!(matches!(leg0.rt_state, RealtimeState::Delayed(_)));
    assert!(it.arr_rt.is_none() || it.arr_rt.unwrap().get() >= it.arr_sched.get());
    let catch = it.metrics.transfer_catch_probs.first().copied().unwrap();
    assert!(
        catch < 0.05,
        "a 20-minute live delay must show up in the catch probability, got {catch}"
    );
}

#[test]
fn on_time_probability_never_exceeds_on_plan_probability() {
    // Buffer 5 min == walk 5 min: a large share of trials miss the transfer. The flat miss
    // penalty (>= 15 min) used to make exactly those trials count as "on time (<= 15m)".
    let s = scenario(hhmm(10, 35), ViewStopRt::NO_DATA);
    let mut full = InMemoryForecastSource::new(meta(now_at(9, 0)));
    full.insert(s.t1.clone(), 2, fc(0.05, 0.0));
    full.insert(s.t2.clone(), 2, fc(0.05, 0.0));
    let resp = run(&s, &full, now_at(9, 0));
    assert!(!resp.itineraries.is_empty());
    for it in &resp.itineraries {
        let m = &it.metrics;
        assert!(m.has_forecast);
        let plan = m.prob_no_missed_transfer.unwrap();
        assert!(
            plan < 0.95,
            "scenario must actually be miss-prone (on-plan={plan})"
        );
        let on15 = m.prob_on_time_15m.unwrap();
        let on10 = m.prob_on_time_10m.unwrap();
        assert!(
            on15 <= plan + 1e-9 && on10 <= plan + 1e-9 && on10 <= on15 + 1e-9,
            "on-time(10m)={on10} on-time(15m)={on15} must not exceed on-plan={plan}"
        );
    }
}
