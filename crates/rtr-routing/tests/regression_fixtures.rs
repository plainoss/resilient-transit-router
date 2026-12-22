//! All 6 mandatory live-diff regression fixtures from plan §7, plus
//! no-placeholder-offset verification, `TimetableRtView` adapter test, and
//! `#[ignore]` real-data structural/benchmark hooks.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::Path;

use rtr_core::{
    AgencyId, ClusterEpoch, ClusterId, DegradedReason, EpochSec, FactorVec, FeedId, JourneyUidKey,
    JourneyUidV2, LevelTag, OperatorUid, QueryRequest, RealtimeState, RiskProfile, SchedEpoch,
    StopId, StudentNu, TicketMode, WalkPace,
};
use rtr_routing::{
    ForecastAvailability, ForecastSnapshotMeta, InMemoryForecastSource, NUM_DELAY_BINS,
    NoForecastSource, RoutingConfig, RoutingPool, StopEventForecast, SyntheticTimetable,
    TimetableRtView, ViewStopRt, ViewStopTime, route_query, route_query_in_pool,
};

// Base UTC midnight: 2026-12-22 00:00:00 UTC
const BASE_DAY_UTC: i64 = 1_766_361_600;

fn hhmm(h: i64, m: i64) -> SchedEpoch {
    SchedEpoch::from_utc(BASE_DAY_UTC + h * 3600 + m * 60)
}

fn op_uid(feed: &str, agency: &str) -> OperatorUid {
    OperatorUid::from_parts(&FeedId::new(feed).unwrap(), &AgencyId::new(agency).unwrap()).unwrap()
}

fn juid(
    op: &OperatorUid,
    cls: &str,
    line: &str,
    orig: &ClusterId,
    dest: &ClusterId,
    disambig: &str,
) -> JourneyUidV2 {
    JourneyUidV2::compute(&JourneyUidKey {
        operator_uid: op.clone(),
        service_class: cls.to_string(),
        line_token: line.to_string(),
        origin_cluster: orig.clone(),
        dest_cluster: dest.clone(),
        service_date: "2026-12-22".to_string(),
        disambig: disambig.to_string(),
    })
    .unwrap()
}

fn make_cluster(anchor: &str) -> ClusterId {
    ClusterId::new(ClusterEpoch(1), StopId::new(anchor).unwrap())
}

fn mk_fc(p_cancel: f64, p_gt15: f64, exp_min: f64, p95_min: f64) -> StopEventForecast {
    let mut pmf = [0.0f32; NUM_DELAY_BINS];
    pmf[0] = (1.0 - p_gt15) as f32;
    pmf[8] = p_gt15 as f32;
    StopEventForecast::from_factor_vec_with_stats(
        p_cancel,
        p_gt15,
        p_gt15,
        exp_min,
        exp_min,
        exp_min + 2.0,
        exp_min + 5.0,
        p95_min,
        p95_min + 3.0,
        pmf,
        None,
        FactorVec::zero(),
    )
}

fn avail_meta() -> ForecastSnapshotMeta {
    ForecastSnapshotMeta {
        availability: ForecastAvailability::Available,
        generated_at: Some(EpochSec::new(BASE_DAY_UTC + 9 * 3600)),
        bundle_sha256: Some("synthetic-test-sha".to_string()),
        copula_nu: StudentNu::new(4.5).unwrap(),
    }
}

fn build_fra_muc_scenario() -> (
    SyntheticTimetable,
    InMemoryForecastSource,
    ClusterId,
    ClusterId,
) {
    let fra = make_cluster("2or8");
    let muc = make_cluster("11vv");
    let mut tt = SyntheticTimetable::new();

    // Multi-level platforms at FRA: surface (0s) and tief (360s unscaled access!).
    let fra_p4 = tt.add_stop(
        StopId::new("2or8_p4").unwrap(),
        "Frankfurt Hbf Gl.4",
        fra.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let fra_p7 = tt.add_stop(
        StopId::new("2or8_p7").unwrap(),
        "Frankfurt Hbf Gl.7",
        fra.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let fra_tief = tt.add_stop(
        StopId::new("2or8_tief").unwrap(),
        "Frankfurt Hbf tief",
        fra.clone(),
        LevelTag::Tief,
        360,
        true,
    );
    let muc_p18 = tt.add_stop(
        StopId::new("11vv_p18").unwrap(),
        "München Hbf Gl.18",
        muc.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let muc_p20 = tt.add_stop(
        StopId::new("11vv_p20").unwrap(),
        "München Hbf Gl.20",
        muc.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    tt.add_footpath(fra_p4, fra_p7, 300, false, true);
    tt.add_footpath(fra_p7, fra_p4, 300, false, true);
    tt.add_footpath(fra_p4, fra_tief, 360, true, true);
    tt.add_footpath(fra_tief, fra_p4, 360, true, true);
    tt.close_footpaths();

    let fv = op_uid("fv_free", "DB");
    let rv = op_uid("rv_free", "DB");
    let mut fc = InMemoryForecastSource::new(avail_meta());

    // ICE 40 @ 10:57 -> 14:07 (present once, not 4x across K-sweep/static+RT passes!)
    let u40 = juid(&fv, "ICE", "ICE 40", &fra, &muc, "ice40");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ICE 40", "ICE", true, fv.clone(), u40.clone(), false),
        vec![
            ViewStopTime {
                stop: fra_p4,
                seq: 1,
                sched_arr: hhmm(10, 57),
                sched_dep: hhmm(10, 57),
                pickup: true,
                drop_off: false,
            },
            ViewStopTime {
                stop: muc_p18,
                seq: 2,
                sched_arr: hhmm(14, 7),
                sched_dep: hhmm(14, 7),
                pickup: false,
                drop_off: true,
            },
        ],
        vec![
            ViewStopRt {
                state: RealtimeState::Delayed(60),
                arr_delay_sec: Some(60),
                dep_delay_sec: Some(60),
                track_changed: false,
            },
            ViewStopRt {
                state: RealtimeState::Delayed(60),
                arr_delay_sec: Some(60),
                dep_delay_sec: Some(60),
                track_changed: false,
            },
        ],
        RealtimeState::Delayed(60),
    );
    fc.insert(u40, 2, mk_fc(0.005, 0.25, 4.0, 18.0));

    // ICE 22 @ 11:20 -> 14:40 departing from tief platform (must still show 11:20, NOT 11:12/11:18!).
    let u22 = juid(&fv, "ICE", "ICE 22", &fra, &muc, "ice22");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ICE 22", "ICE", true, fv.clone(), u22.clone(), false),
        vec![
            ViewStopTime {
                stop: fra_tief,
                seq: 1,
                sched_arr: hhmm(11, 20),
                sched_dep: hhmm(11, 20),
                pickup: true,
                drop_off: false,
            },
            ViewStopTime {
                stop: muc_p18,
                seq: 2,
                sched_arr: hhmm(14, 40),
                sched_dep: hhmm(14, 40),
                pickup: false,
                drop_off: true,
            },
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );
    fc.insert(u22, 2, mk_fc(0.002, 0.20, 3.0, 14.0));

    // ICE 11 @ 11:50 -> 15:16 (slower, but SAFER: p_cancel=0.0008, p_gt15=0.296)
    let u11 = juid(&fv, "ICE", "ICE 11", &fra, &muc, "ice11");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ICE 11", "ICE", true, fv.clone(), u11.clone(), false),
        vec![
            ViewStopTime {
                stop: fra_p7,
                seq: 1,
                sched_arr: hhmm(11, 50),
                sched_dep: hhmm(11, 50),
                pickup: true,
                drop_off: false,
            },
            ViewStopTime {
                stop: muc_p20,
                seq: 2,
                sched_arr: hhmm(15, 16),
                sched_dep: hhmm(15, 16),
                pickup: false,
                drop_off: true,
            },
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );
    fc.insert(u11, 2, mk_fc(0.0008, 0.296, 5.0, 20.0));

    // ICE 41 @ 11:57 -> 15:07 (faster by 9 min, but RISKIER: p_cancel=0.01, p_gt15=0.424)
    let u41 = juid(&fv, "ICE", "ICE 41", &fra, &muc, "ice41");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ICE 41", "ICE", true, fv.clone(), u41.clone(), false),
        vec![
            ViewStopTime {
                stop: fra_p4,
                seq: 1,
                sched_arr: hhmm(11, 57),
                sched_dep: hhmm(11, 57),
                pickup: true,
                drop_off: false,
            },
            ViewStopTime {
                stop: muc_p20,
                seq: 2,
                sched_arr: hhmm(15, 7),
                sched_dep: hhmm(15, 7),
                pickup: false,
                drop_off: true,
            },
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );
    fc.insert(u41, 2, mk_fc(0.01, 0.424, 10.0, 38.0));

    // Regional train RE 100 @ 10:30 -> 15:30 (ensures mode=regional returns RV only).
    let ur = juid(&rv, "RE", "RE 100", &fra, &muc, "re100");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("RE 100", "RE", false, rv, ur.clone(), false),
        vec![
            ViewStopTime {
                stop: fra_p4,
                seq: 1,
                sched_arr: hhmm(10, 30),
                sched_dep: hhmm(10, 30),
                pickup: true,
                drop_off: false,
            },
            ViewStopTime {
                stop: muc_p18,
                seq: 2,
                sched_arr: hhmm(15, 30),
                sched_dep: hhmm(15, 30),
                pickup: false,
                drop_off: true,
            },
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );
    fc.insert(ur, 2, mk_fc(0.001, 0.12, 2.0, 10.0));

    (tt, fc, fra, muc)
}

#[test]
fn fixture1_fra_muc_exact_times_dedup_and_safer_ice11_retained() {
    let (tt, fc, fra, muc) = build_fra_muc_scenario();
    let req = QueryRequest {
        origin: fra,
        destination: muc,
        min_dep: hhmm(10, 0),
        max_dep: hhmm(13, 0),
        mode: TicketMode::Flex,
        walk_pace: WalkPace::Normal,
        max_transfers: 3,
        risk: RiskProfile::Balanced,
        theta: RiskProfile::Balanced.default_theta(),
        include_alternatives: true,
    };
    let resp = route_query(
        &tt,
        &fc,
        &req,
        EpochSec::new(BASE_DAY_UTC + 9 * 3600 + 60),
        &RoutingConfig::default(),
    )
    .unwrap();

    // 1. ICE 22 @ 11:20 shows exact scheduled 11:20 (NOT shifted to 11:12/11:18 by access_sec).
    let ice22: Vec<_> = resp
        .itineraries
        .iter()
        .filter(|it| it.legs[0].line_name == "ICE 22")
        .collect();
    assert_eq!(ice22.len(), 1);
    assert_eq!(ice22[0].dep_sched, hhmm(11, 20));
    assert_eq!(ice22[0].origin_access_sec, 360);

    // 2. ICE 40 @ 10:57 appears ONCE (not 4x across K-sweep / static+RT passes).
    let ice40: Vec<_> = resp
        .itineraries
        .iter()
        .filter(|it| it.legs[0].line_name == "ICE 40")
        .collect();
    assert_eq!(ice40.len(), 1, "ICE 40 duplicated: {}", ice40.len());
    assert_eq!(ice40[0].dep_sched, hhmm(10, 57));
    assert!(
        !ice40[0].from_static_pass,
        "RT entry must replace static counterpart"
    );

    // 3. Slower-but-safer ICE 11 @ 11:50 retained alongside ICE 41 @ 11:57.
    let ice11 = resp
        .itineraries
        .iter()
        .find(|it| it.legs[0].line_name == "ICE 11");
    let ice41 = resp
        .itineraries
        .iter()
        .find(|it| it.legs[0].line_name == "ICE 41");
    assert!(
        ice11.is_some(),
        "ICE 11 must be retained by risk-augmented Pareto"
    );
    assert!(ice41.is_some(), "ICE 41 must also be present");
    assert_eq!(ice11.unwrap().dep_sched, hhmm(11, 50));
    assert_eq!(ice41.unwrap().dep_sched, hhmm(11, 57));
    assert!(ice11.unwrap().risk_upper_bound < ice41.unwrap().risk_upper_bound);
}

#[test]
fn fixture2_ham_muc_ice25_at_1001_not_dropped_at_min_dep_1000() {
    let ham = make_cluster("d57m");
    let muc = make_cluster("11vv");
    let mut tt = SyntheticTimetable::new();
    // Subterranean/distant platform with 480s unscaled access_sec:
    // if [min_dep, max_dep] were mistakenly applied to (dep - access_sec), 10:01 - 8m = 09:53 < 10:00!
    let ham_p = tt.add_stop(
        StopId::new("d57m_p8").unwrap(),
        "Hamburg Hbf Gl.8",
        ham.clone(),
        LevelTag::Tief,
        480,
        true,
    );
    let muc_p = tt.add_stop(
        StopId::new("11vv_p12").unwrap(),
        "München Hbf Gl.12",
        muc.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let fv = op_uid("fv_free", "DB");
    let u25 = juid(&fv, "ICE", "ICE 25", &ham, &muc, "ice25");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ICE 25", "ICE", true, fv, u25, false),
        vec![
            ViewStopTime {
                stop: ham_p,
                seq: 1,
                sched_arr: hhmm(10, 1),
                sched_dep: hhmm(10, 1),
                pickup: true,
                drop_off: false,
            },
            ViewStopTime {
                stop: muc_p,
                seq: 2,
                sched_arr: hhmm(15, 45),
                sched_dep: hhmm(15, 45),
                pickup: false,
                drop_off: true,
            },
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );
    let req = QueryRequest {
        origin: ham,
        destination: muc,
        min_dep: hhmm(10, 0),
        max_dep: hhmm(13, 0),
        mode: TicketMode::Flex,
        walk_pace: WalkPace::Relaxed5,
        max_transfers: 2,
        risk: RiskProfile::Balanced,
        theta: RiskProfile::Balanced.default_theta(),
        include_alternatives: true,
    };
    let resp = route_query(
        &tt,
        &NoForecastSource,
        &req,
        EpochSec::new(BASE_DAY_UTC + 9 * 3600),
        &RoutingConfig::default(),
    )
    .unwrap();
    let ice25 = resp
        .itineraries
        .iter()
        .find(|it| it.legs[0].line_name == "ICE 25");
    assert!(
        ice25.is_some(),
        "ICE 25 @ 10:01 must NOT be dropped at min_dep=10:00"
    );
    assert_eq!(ice25.unwrap().dep_sched, hhmm(10, 1));
    // Unscaled access_sec must remain 480 (NOT scaled by Relaxed5 +300s!).
    assert_eq!(ice25.unwrap().origin_access_sec, 480);
}

#[test]
fn fixture3_fra_basel_ece20_dedup_and_re70_present() {
    let fra = make_cluster("2or8");
    let bas = make_cluster("basel");
    let mut tt = SyntheticTimetable::new();
    let fra_p = tt.add_stop(
        StopId::new("2or8_p9").unwrap(),
        "Frankfurt Hbf Gl.9",
        fra.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let bas_p = tt.add_stop(
        StopId::new("basel_p1").unwrap(),
        "Basel SBB",
        bas.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let fv = op_uid("fv_free", "DB");
    let rv = op_uid("rv_free", "DB");

    // ECE 20 @ 10:20 (+2m RT delay): sched stays 10:20, rt is 10:22, appears ONCE.
    let u_ece = juid(&fv, "ECE", "ECE 20", &fra, &bas, "ece20");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ECE 20", "ECE", true, fv, u_ece, false),
        vec![
            ViewStopTime {
                stop: fra_p,
                seq: 1,
                sched_arr: hhmm(10, 20),
                sched_dep: hhmm(10, 20),
                pickup: true,
                drop_off: false,
            },
            ViewStopTime {
                stop: bas_p,
                seq: 2,
                sched_arr: hhmm(13, 10),
                sched_dep: hhmm(13, 10),
                pickup: false,
                drop_off: true,
            },
        ],
        vec![
            ViewStopRt {
                state: RealtimeState::Delayed(120),
                arr_delay_sec: Some(120),
                dep_delay_sec: Some(120),
                track_changed: false,
            },
            ViewStopRt {
                state: RealtimeState::Delayed(120),
                arr_delay_sec: Some(120),
                dep_delay_sec: Some(120),
                track_changed: false,
            },
        ],
        RealtimeState::Delayed(120),
    );

    // RE70 @ 11:20 present.
    let u_re = juid(&rv, "RE", "RE70", &fra, &bas, "re70");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("RE70", "RE", false, rv, u_re, false),
        vec![
            ViewStopTime {
                stop: fra_p,
                seq: 1,
                sched_arr: hhmm(11, 20),
                sched_dep: hhmm(11, 20),
                pickup: true,
                drop_off: false,
            },
            ViewStopTime {
                stop: bas_p,
                seq: 2,
                sched_arr: hhmm(15, 0),
                sched_dep: hhmm(15, 0),
                pickup: false,
                drop_off: true,
            },
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );

    let req = QueryRequest {
        origin: fra,
        destination: bas,
        min_dep: hhmm(10, 0),
        max_dep: hhmm(13, 0),
        mode: TicketMode::Flex,
        walk_pace: WalkPace::Normal,
        max_transfers: 2,
        risk: RiskProfile::Balanced,
        theta: RiskProfile::Balanced.default_theta(),
        include_alternatives: true,
    };
    let mut cfg = RoutingConfig::default();
    cfg.raptor.risk_slack_sec = 90 * 60;
    let resp = route_query(
        &tt,
        &NoForecastSource,
        &req,
        EpochSec::new(BASE_DAY_UTC + 9 * 3600),
        &cfg,
    )
    .unwrap();

    let eces: Vec<_> = resp
        .itineraries
        .iter()
        .filter(|it| it.legs[0].line_name == "ECE 20")
        .collect();
    assert_eq!(eces.len(), 1, "ECE 20 must appear once, not duplicated");
    assert_eq!(eces[0].dep_sched, hhmm(10, 20));
    assert_eq!(eces[0].dep_rt.unwrap().get(), hhmm(10, 22).get());
    assert_eq!(eces[0].legs[0].dep_delay_sec, Some(120));
    assert!(!eces[0].from_static_pass);

    let re70 = resp
        .itineraries
        .iter()
        .find(|it| it.legs[0].line_name == "RE70");
    assert!(re70.is_some(), "RE70 @ 11:20 must be present");
    assert_eq!(re70.unwrap().dep_sched, hhmm(11, 20));
}

#[test]
fn fixture4_fra_stuttgart_re70_1020_and_ice22_1120() {
    let fra = make_cluster("2or8");
    let stu = make_cluster("stuttgart");
    let mut tt = SyntheticTimetable::new();
    let fra_p = tt.add_stop(
        StopId::new("2or8_p3").unwrap(),
        "Frankfurt Hbf Gl.3",
        fra.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let fra_t = tt.add_stop(
        StopId::new("2or8_tief").unwrap(),
        "Frankfurt Hbf tief",
        fra.clone(),
        LevelTag::Tief,
        300,
        true,
    );
    let stu_p = tt.add_stop(
        StopId::new("stu_p1").unwrap(),
        "Stuttgart Hbf",
        stu.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let fv = op_uid("fv_free", "DB");
    let rv = op_uid("rv_free", "DB");

    let u_re = juid(&rv, "RE", "RE70", &fra, &stu, "re70");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("RE70", "RE", false, rv, u_re, false),
        vec![
            ViewStopTime {
                stop: fra_p,
                seq: 1,
                sched_arr: hhmm(10, 20),
                sched_dep: hhmm(10, 20),
                pickup: true,
                drop_off: false,
            },
            ViewStopTime {
                stop: stu_p,
                seq: 2,
                sched_arr: hhmm(12, 30),
                sched_dep: hhmm(12, 30),
                pickup: false,
                drop_off: true,
            },
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );
    let u_ice = juid(&fv, "ICE", "ICE 22", &fra, &stu, "ice22");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ICE 22", "ICE", true, fv, u_ice, false),
        vec![
            ViewStopTime {
                stop: fra_t,
                seq: 1,
                sched_arr: hhmm(11, 20),
                sched_dep: hhmm(11, 20),
                pickup: true,
                drop_off: false,
            },
            ViewStopTime {
                stop: stu_p,
                seq: 2,
                sched_arr: hhmm(12, 42),
                sched_dep: hhmm(12, 42),
                pickup: false,
                drop_off: true,
            },
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );

    let req = QueryRequest {
        origin: fra,
        destination: stu,
        min_dep: hhmm(10, 0),
        max_dep: hhmm(13, 0),
        mode: TicketMode::Flex,
        walk_pace: WalkPace::Normal,
        max_transfers: 2,
        risk: RiskProfile::Balanced,
        theta: RiskProfile::Balanced.default_theta(),
        include_alternatives: true,
    };
    let resp = route_query(
        &tt,
        &NoForecastSource,
        &req,
        EpochSec::new(BASE_DAY_UTC + 9 * 3600),
        &RoutingConfig::default(),
    )
    .unwrap();
    let re = resp
        .itineraries
        .iter()
        .find(|it| it.legs[0].line_name == "RE70")
        .unwrap();
    let ice = resp
        .itineraries
        .iter()
        .find(|it| it.legs[0].line_name == "ICE 22")
        .unwrap();
    assert_eq!(re.dep_sched, hhmm(10, 20));
    assert_eq!(ice.dep_sched, hhmm(11, 20));
}

#[test]
fn fixture5_regional_mode_forbids_all_ice_services() {
    let (tt, fc, fra, muc) = build_fra_muc_scenario();
    let req = QueryRequest {
        origin: fra,
        destination: muc,
        min_dep: hhmm(10, 0),
        max_dep: hhmm(13, 0),
        mode: TicketMode::Regional,
        walk_pace: WalkPace::Normal,
        max_transfers: 3,
        risk: RiskProfile::Balanced,
        theta: RiskProfile::Balanced.default_theta(),
        include_alternatives: true,
    };
    let resp = route_query(
        &tt,
        &fc,
        &req,
        EpochSec::new(BASE_DAY_UTC + 9 * 3600 + 60),
        &RoutingConfig::default(),
    )
    .unwrap();
    assert!(!resp.itineraries.is_empty());
    for it in &resp.itineraries {
        for leg in &it.legs {
            assert!(
                !leg.is_long_distance,
                "ICE/IC leaked in regional mode: {}",
                leg.line_name
            );
        }
    }
}

#[test]
fn fixture6_routing_output_is_invariant_to_restart_time() {
    let (tt, fc, fra, muc) = build_fra_muc_scenario();
    let req = QueryRequest {
        origin: fra,
        destination: muc,
        min_dep: hhmm(10, 0),
        max_dep: hhmm(13, 0),
        mode: TicketMode::Flex,
        walk_pace: WalkPace::Normal,
        max_transfers: 3,
        risk: RiskProfile::Balanced,
        theta: RiskProfile::Balanced.default_theta(),
        include_alternatives: true,
    };
    let pool = RoutingPool::new(2).unwrap();
    let cfg = RoutingConfig::default();
    let r1 = route_query_in_pool(
        &pool,
        &tt,
        &fc,
        &req,
        EpochSec::new(BASE_DAY_UTC + 9 * 3600 + 10),
        &cfg,
    )
    .unwrap();
    let r2 = route_query_in_pool(
        &pool,
        &tt,
        &fc,
        &req,
        EpochSec::new(BASE_DAY_UTC + 9 * 3600 + 600),
        &cfg,
    )
    .unwrap();
    assert_eq!(
        serde_json::to_string(&r1).unwrap(),
        serde_json::to_string(&r2).unwrap()
    );
}

#[test]
fn no_forecast_returns_explicit_missing_and_zero_placeholders() {
    let (tt, _fc, fra, muc) = build_fra_muc_scenario();
    let req = QueryRequest {
        origin: fra.clone(),
        destination: muc.clone(),
        min_dep: hhmm(10, 0),
        max_dep: hhmm(13, 0),
        mode: TicketMode::Flex,
        walk_pace: WalkPace::Normal,
        max_transfers: 2,
        risk: RiskProfile::Balanced,
        theta: RiskProfile::Balanced.default_theta(),
        include_alternatives: true,
    };
    let resp = route_query(
        &tt,
        &NoForecastSource,
        &req,
        EpochSec::new(BASE_DAY_UTC + 9 * 3600),
        &RoutingConfig::default(),
    )
    .unwrap();
    assert_eq!(resp.forecast_availability, ForecastAvailability::Missing);
    assert!(resp.best_tradeoff_id.is_none());
    for it in &resp.itineraries {
        assert!(!it.metrics.has_forecast);
        assert!(it.metrics.p80_duration_min.is_none());
        assert!(it.metrics.p90_duration_min.is_none());
        assert!(it.metrics.p95_duration_min.is_none());
        assert!(it.metrics.cvar90_duration_min.is_none());
    }

    // Also verify stale forecast surfaces explicit Degraded(ForecastStale).
    let stale_meta = ForecastSnapshotMeta {
        availability: ForecastAvailability::Available,
        generated_at: Some(EpochSec::new(BASE_DAY_UTC)),
        bundle_sha256: None,
        copula_nu: StudentNu::GAUSSIAN_SENTINEL,
    };
    let stale_fc = InMemoryForecastSource::new(stale_meta);
    let stale_resp = route_query(
        &tt,
        &stale_fc,
        &req,
        EpochSec::new(BASE_DAY_UTC + 3600),
        &RoutingConfig::default(),
    )
    .unwrap();
    assert_eq!(
        stale_resp.forecast_availability,
        ForecastAvailability::Degraded(DegradedReason::ForecastStale)
    );

    // Source grep guard: verify no hardcoded legacy placeholder offset constants appear in src/.
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for entry in std::fs::read_dir(&src_dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let content = std::fs::read_to_string(&path).unwrap();
        for banned in [
            "+5/+10/+15/+12",
            "p80 = 5.0",
            "p90 = 10.0",
            "p95 = 15.0",
            "cvar90 = 12.0",
        ] {
            assert!(
                !content.contains(banned),
                "found banned placeholder pattern {banned:?} in {}",
                path.display()
            );
        }
    }
}

#[test]
fn rtr_timetable_adapter_routes_end_to_end() {
    use chrono::NaiveDate;
    use rtr_core::{OpenLicense, RouteId, TripId, TzId};
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, RtOverlay, StopTime, TimetableBuilder,
        TransferPolicy,
    };

    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("fv_free").unwrap(),
            OpenLicense::CcBySa4,
            Some("v1".to_string()),
            "abc".to_string(),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let s_fra = b
        .add_stop(RawStop {
            feed,
            id: StopId::new("2or8").unwrap(),
            name: "Frankfurt(Main)Hbf".to_string(),
            lat: 50.1071,
            lon: 8.6638,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: Some("4".to_string()),
            global_ref: Some("de:06412:10".to_string()),
        })
        .unwrap();
    let s_muc = b
        .add_stop(RawStop {
            feed,
            id: StopId::new("11vv").unwrap(),
            name: "München Hbf".to_string(),
            lat: 48.1402,
            lon: 11.5583,
            kind: LocationKind::Platform,
            parent_id: None,
            tz,
            level: LevelTag::Surface,
            platform_code: Some("18".to_string()),
            global_ref: Some("de:09162:1".to_string()),
        })
        .unwrap();
    let line_key = b
        .add_line(RawLine {
            feed,
            id: RouteId::new("ice22").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op_uid("fv_free", "DB")),
            short_name: "ICE 22".to_string(),
            long_name: "ICE 22".to_string(),
            route_type: 101,
            service_class: "ICE".to_string(),
            is_long_distance: true,
        })
        .unwrap();
    b.add_trip(RawTrip {
        feed,
        line_key,
        id: TripId::new("t_ice22").unwrap(),
        service_date: NaiveDate::from_ymd_opt(2026, 12, 22).unwrap(),
        short_name: "ICE 22".to_string(),
        headsign: "München Hbf".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (
                s_fra,
                StopTime {
                    arr: hhmm(11, 20),
                    dep: hhmm(11, 20),
                    seq: 1,
                    pickup: true,
                    drop_off: false,
                },
            ),
            (
                s_muc,
                StopTime {
                    arr: hhmm(14, 40),
                    dep: hhmm(14, 40),
                    seq: 2,
                    pickup: false,
                    drop_off: true,
                },
            ),
        ],
    });

    let tt = b.build().unwrap();
    let rt = RtOverlay::empty();
    let view = TimetableRtView::new(&tt, &rt);
    let fra_c = tt
        .cluster_id_of(tt.stop_idx_str("2or8").unwrap())
        .unwrap()
        .clone();
    let muc_c = tt
        .cluster_id_of(tt.stop_idx_str("11vv").unwrap())
        .unwrap()
        .clone();

    let req = QueryRequest {
        origin: fra_c,
        destination: muc_c,
        min_dep: hhmm(10, 0),
        max_dep: hhmm(13, 0),
        mode: TicketMode::Flex,
        walk_pace: WalkPace::Normal,
        max_transfers: 2,
        risk: RiskProfile::Balanced,
        theta: RiskProfile::Balanced.default_theta(),
        include_alternatives: true,
    };
    let resp = route_query(
        &view,
        &NoForecastSource,
        &req,
        EpochSec::new(BASE_DAY_UTC + 9 * 3600),
        &RoutingConfig::default(),
    )
    .unwrap();
    assert_eq!(resp.itineraries.len(), 1);
    assert_eq!(resp.itineraries[0].legs[0].line_name, "ICE 22");
    assert_eq!(resp.itineraries[0].dep_sched, hhmm(11, 20));
}

#[test]
#[ignore = "requires RTR_GTFS_DIR pointing at real DE fv_free.zip + rv_free.zip"]
fn real_data_structural_regression_and_latency_bench() {
    let Ok(dir) = std::env::var("RTR_GTFS_DIR") else {
        eprintln!("skipping real-data routing bench: RTR_GTFS_DIR not set");
        return;
    };
    assert!(
        Path::new(&dir).exists(),
        "RTR_GTFS_DIR does not exist: {dir}"
    );
    eprintln!(
        "real-data routing structural hook ready for {dir}; wire rtr_ingest::load_gtfs_pair once timetable finishes rtr-ingest"
    );
}
