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
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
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
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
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
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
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
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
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
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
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
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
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
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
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
            agency_name: None,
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
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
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
    use rtr_ingest::{
        HealthCounters, IngestOptions, decode_gtfs_rt_into_overlay, ingest_gtfs_pair_from_dir,
        service_day_anchor_utc,
    };
    use rtr_routing::{
        CorridorConfig, compute_backward_corridor_bound, discover_candidates, score_candidates,
    };
    use rtr_timetable::RtOverlay;
    use rtr_timetable::station_search::resolve_query_stops;
    use std::time::Instant;

    let Ok(dir) = std::env::var("RTR_GTFS_DIR") else {
        eprintln!("skipping real-data routing bench: RTR_GTFS_DIR not set");
        return;
    };
    let dir_path = Path::new(&dir);
    assert!(dir_path.exists(), "RTR_GTFS_DIR does not exist: {dir}");
    let date = std::env::var("RTR_SERVICE_DATE")
        .ok()
        .and_then(|s| chrono::NaiveDate::parse_from_str(&s, "%Y-%m-%d").ok())
        .unwrap_or_else(|| chrono::NaiveDate::from_ymd_opt(2026, 12, 22).unwrap());

    let t0 = Instant::now();
    let opts = IngestOptions::for_date(date);
    let (tt, _report) = ingest_gtfs_pair_from_dir(dir_path, &opts).unwrap();
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;

    let rt = if let Ok(rt_path) = std::env::var("RTR_RT_FILE") {
        let bytes = std::fs::read(&rt_path).unwrap();
        let mut health = HealthCounters::default();
        let day_anchor = service_day_anchor_utc(date, chrono_tz::Europe::Berlin).unwrap();
        let now = EpochSec::new(day_anchor + 10 * 3600);
        let t_rt = Instant::now();
        let ov = decode_gtfs_rt_into_overlay(
            &bytes,
            FeedId::new("delfi_rt").unwrap(),
            now,
            &tt,
            &mut health,
            1,
        )
        .unwrap();
        eprintln!(
            "RT decode: {:.1} ms | matched_trips={} added_trips={} cancelled={} feed_meta={:?}",
            t_rt.elapsed().as_secs_f64() * 1e3,
            ov.trips.len(),
            ov.added_trips.len(),
            ov.count_cancelled(),
            ov.feed_meta
        );
        ov
    } else {
        RtOverlay::empty()
    };

    let mut total_fp = 0usize;
    let mut max_fp = 0usize;
    for s in 0..tt.n_stops() {
        let n = tt
            .footpaths_from(rtr_timetable::idx::StopIdx(s as u32))
            .len();
        total_fp += n;
        max_fp = max_fp.max(n);
    }
    eprintln!(
        "TT load: {load_ms:.1} ms | stops={} clusters={} lines={} routes={} trips={} couplings={} blocks={} fp_total={total_fp} fp_max={max_fp}",
        tt.n_stops(),
        tt.clusters().len(),
        tt.lines().len(),
        tt.n_routes(),
        tt.n_trips(),
        tt.couplings().len(),
        tt.blocks().len(),
    );

    let day_anchor = service_day_anchor_utc(date, chrono_tz::Europe::Berlin).unwrap();
    let min_dep = SchedEpoch::from_utc(day_anchor + 10 * 3600);
    let max_dep = SchedEpoch::from_utc(day_anchor + 13 * 3600);
    let now = EpochSec::new(day_anchor + 10 * 3600);

    let cluster_of = |q: &str| -> ClusterId {
        if let Some(sidx) = tt.stop_idx_str(q) {
            return tt.cluster_id_of(sidx).unwrap().clone();
        }
        if let Some(r) = resolve_query_stops(&tt, q) {
            return tt.cluster(r.cluster).unwrap().id.clone();
        }
        let ql = q.to_ascii_lowercase();
        let found = tt
            .clusters()
            .iter()
            .find(|c| c.name.to_ascii_lowercase().contains(&ql))
            .unwrap_or_else(|| panic!("station not found: {q}"));
        found.id.clone()
    };

    let fra = cluster_of("2or8");
    let muc = cluster_of("11vv");
    let ham = cluster_of("d57m");
    let bas = cluster_of("basel sbb");
    let stu = {
        let mut matches: Vec<_> = tt
            .stops()
            .iter()
            .filter(|s| s.name.to_ascii_lowercase().contains("stuttgart"))
            .map(|s| {
                (
                    s.name.clone(),
                    s.id.to_string(),
                    tt.cluster(s.cluster).unwrap().id.clone(),
                    tt.cluster(s.cluster).unwrap().name.clone(),
                )
            })
            .collect();
        matches.sort();
        matches.dedup_by(|a, b| a.2 == b.2);
        eprintln!(
            "Stuttgart stop matches (top 10): {:?}",
            matches.iter().take(10).collect::<Vec<_>>()
        );
        matches
            .into_iter()
            .find(|(n, _, _, _)| {
                let nl = n.to_ascii_lowercase();
                nl.contains("hbf") || nl.contains("hauptbahnhof")
            })
            .map(|(_, _, id, _)| id)
            .unwrap_or_else(|| muc.clone())
    };
    eprintln!(
        "Resolved clusters: FRA={fra} ({}) MUC={muc} ({}) HAM={ham} ({}) Basel={bas} ({}) Stuttgart={stu} ({})",
        tt.cluster(tt.cluster_idx(&fra).unwrap()).unwrap().name,
        tt.cluster(tt.cluster_idx(&muc).unwrap()).unwrap().name,
        tt.cluster(tt.cluster_idx(&ham).unwrap()).unwrap().name,
        tt.cluster(tt.cluster_idx(&bas).unwrap()).unwrap().name,
        tt.cluster(tt.cluster_idx(&stu).unwrap()).unwrap().name,
    );

    let t_view = Instant::now();
    let view = TimetableRtView::new(&tt, &rt);
    let view_ms = t_view.elapsed().as_secs_f64() * 1e3;

    let t_corr = Instant::now();
    let corr =
        compute_backward_corridor_bound(&view, &muc, TicketMode::Flex, CorridorConfig::default());
    let corr_ms = t_corr.elapsed().as_secs_f64() * 1e3;
    let reachable = (0..tt.n_stops() as u32)
        .filter(|&s| corr.is_stop_reachable(s))
        .count();
    eprintln!(
        "TimetableRtView::new: {view_ms:.2} ms | corridor(FRA->MUC flex): {corr_ms:.1} ms | reachable_stops={reachable}/{}",
        tt.n_stops()
    );

    if std::env::var("RTR_SKIP_SLOW_BASE").is_ok() {
        if std::env::var("RTR_BASE_PROBE").is_ok() {
            let mut probe_cfg = RoutingConfig::default();
            probe_cfg.raptor.k_sweep_scales = vec![1.0];
            for max_tr in [0u8, 1u8] {
                let req = QueryRequest {
                    origin: fra.clone(),
                    destination: muc.clone(),
                    min_dep,
                    max_dep,
                    mode: TicketMode::Flex,
                    walk_pace: WalkPace::Normal,
                    max_transfers: max_tr,
                    risk: RiskProfile::Balanced,
                    theta: RiskProfile::Balanced.default_theta(),
                    include_alternatives: true,
                    miss_penalty_min: None,
                    deadline_min: None,
                    limit: None,
                    sim: Vec::new(),
                };
                let tp = Instant::now();
                let cands =
                    discover_candidates(&view, &NoForecastSource, &req, &probe_cfg.raptor).unwrap();
                eprintln!(
                    "BASELINE probe FRA->MUC flex max_tr={max_tr} (1 k-scale, RT+static): {:.1} ms | cands={}",
                    tp.elapsed().as_secs_f64() * 1e3,
                    cands.len()
                );
            }
        }
        return;
    }

    let essen = cluster_of("essen hbf");
    let nuern = cluster_of("nürnberg hbf");
    let duss = cluster_of("düsseldorf hbf");
    let koeln = cluster_of("köln hbf");
    let ods: [(&str, ClusterId, ClusterId, TicketMode, u8); 9] = [
        (
            "FRA->MUC flex",
            fra.clone(),
            muc.clone(),
            TicketMode::Flex,
            2,
        ),
        (
            "Essen->Nürnberg flex",
            essen.clone(),
            nuern.clone(),
            TicketMode::Flex,
            2,
        ),
        (
            "Düsseldorf->Köln flex",
            duss.clone(),
            koeln.clone(),
            TicketMode::Flex,
            2,
        ),
        ("HAM->MUC flex", ham, muc.clone(), TicketMode::Flex, 2),
        ("FRA->Basel flex", fra.clone(), bas, TicketMode::Flex, 2),
        ("FRA->Stuttgart flex", fra.clone(), stu, TicketMode::Flex, 2),
        (
            "FRA->MUC regional",
            fra.clone(),
            muc.clone(),
            TicketMode::Regional,
            2,
        ),
        ("Essen->Nürnberg flex t3", essen, nuern, TicketMode::Flex, 3),
        ("Düsseldorf->Köln flex t3", duss, koeln, TicketMode::Flex, 3),
    ];

    let cfg = RoutingConfig::default();
    for (label, orig, dest, mode, max_transfers) in ods {
        let req = QueryRequest {
            origin: orig,
            destination: dest,
            min_dep,
            max_dep,
            mode,
            walk_pace: WalkPace::Normal,
            max_transfers,
            risk: RiskProfile::Balanced,
            theta: RiskProfile::Balanced.default_theta(),
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        let mut samples = Vec::new();
        let mut last_resp = None;
        let runs = std::env::var("RTR_BENCH_RUNS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(5);
        for run in 0..runs {
            let tv = Instant::now();
            let v = TimetableRtView::new(&tt, &rt);
            let vm = tv.elapsed().as_secs_f64() * 1e3;
            let tc = Instant::now();
            let cands = discover_candidates(&v, &NoForecastSource, &req, &cfg.raptor).unwrap();
            let cm = tc.elapsed().as_secs_f64() * 1e3;
            let ts = Instant::now();
            let resp = score_candidates(cands, &NoForecastSource, &req, now, &cfg);
            let sm = ts.elapsed().as_secs_f64() * 1e3;
            let total_ms = vm + cm + sm;
            if run == 0 {
                eprintln!(
                    "[{label}] run0: total={total_ms:.1} ms (view={vm:.2} discover={cm:.1} score={sm:.2}) itineraries={}",
                    resp.itineraries.len()
                );
            }
            samples.push(total_ms);
            last_resp = Some(resp);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = samples[samples.len() / 2];
        let resp = last_resp.unwrap();
        eprintln!(
            "[{label}] median={med:.1} ms (min={:.1} max={:.1} n={runs}) count={}",
            samples[0],
            samples[samples.len() - 1],
            resp.itineraries.len()
        );
        assert!(
            !resp.itineraries.is_empty(),
            "[{label}] expected non-empty itineraries"
        );
        if matches!(
            label,
            "FRA->MUC flex"
                | "Essen->Nürnberg flex"
                | "Düsseldorf->Köln flex"
                | "Essen->Nürnberg flex t3"
                | "Düsseldorf->Köln flex t3"
        ) {
            assert!(
                med < 1_000.0,
                "{label} median {med:.1} ms exceeded 1000 ms budget"
            );
        }
        if mode == TicketMode::Regional {
            for it in &resp.itineraries {
                for leg in &it.legs {
                    assert!(
                        !leg.is_long_distance,
                        "ICE/IC leaked in regional mode: {} ({})",
                        leg.line_name, leg.service_class
                    );
                }
            }
        }
        let fmt_local = |sec: i64| -> String {
            chrono::DateTime::from_timestamp(sec, 0)
                .map(|dt| {
                    dt.with_timezone(&chrono_tz::Europe::Berlin)
                        .format("%H:%M")
                        .to_string()
                })
                .unwrap_or_default()
        };
        let fmt_it = |it: &rtr_routing::ResilientItinerary| {
            let legs_desc: Vec<String> = it
                .legs
                .iter()
                .map(|l| {
                    let rt_s = l
                        .dep_delay_sec
                        .map(|d| format!("({:+}m)", d / 60))
                        .unwrap_or_default();
                    format!(
                        "{}{} {}->{} {}",
                        l.line_name,
                        rt_s,
                        fmt_local(l.sched_dep.get()),
                        fmt_local(l.sched_arr.get()),
                        l.service_class
                    )
                })
                .collect();
            format!(
                "dep={} arr={} tr={} static={} dur={:.0}m acc=({}/{}) | {}",
                fmt_local(it.dep_sched.get()),
                fmt_local(it.arr_sched.get()),
                it.transfers,
                it.from_static_pass,
                it.scheduled_duration_min,
                it.origin_access_sec,
                it.dest_access_sec,
                legs_desc.join(" -> ")
            )
        };
        let directs: Vec<_> = resp
            .itineraries
            .iter()
            .filter(|it| it.transfers == 0)
            .collect();
        eprintln!("  directs ({}):", directs.len());
        for it in directs {
            eprintln!("    {}", fmt_it(it));
        }
        let fastest = resp
            .itineraries
            .iter()
            .filter(|it| it.transfers > 0)
            .take(3);
        for it in fastest {
            eprintln!("  {}", fmt_it(it));
        }
        // Assert zero cluster U-turns across all real-DE ODs.
        let uturns = count_cluster_uturns(&tt, &resp.itineraries);
        eprintln!("  uturns_cluster={uturns}");
        assert_eq!(uturns, 0, "[{label}] found {uturns} cluster U-turn loops");
    }
    let rss = current_rss_mb();
    eprintln!("RSS after real_data bench (incl. t3): {rss:.1} MB");
    assert!(
        rss < 1_024.0,
        "RSS {rss:.1} MB exceeded 1024 MB steady-state target"
    );
}

fn current_rss_mb() -> f64 {
    let pid = std::process::id().to_string();
    let Ok(out) = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
    else {
        return 0.0;
    };
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<f64>()
        .unwrap_or(0.0)
        / 1024.0
}

fn count_cluster_uturns(
    tt: &rtr_timetable::Timetable,
    itins: &[rtr_routing::ResilientItinerary],
) -> usize {
    use std::collections::HashSet;
    let cluster_key = |sid: &str| -> String {
        tt.stop_idx_str(sid)
            .and_then(|idx| tt.cluster_id_of(idx))
            .map(|c| c.canonical_key())
            .unwrap_or_else(|| sid.to_string())
    };
    let mut bad = 0usize;
    for it in itins {
        if it.legs.len() < 2 {
            continue;
        }
        let mut seq: Vec<String> = Vec::new();
        for leg in &it.legs {
            let fc = cluster_key(&leg.from_stop);
            let tc = cluster_key(&leg.to_stop);
            if seq.last() != Some(&fc) {
                seq.push(fc);
            }
            if seq.last() != Some(&tc) {
                seq.push(tc);
            }
        }
        let mut seen: HashSet<&str> = HashSet::new();
        for c in &seq {
            if !seen.insert(c.as_str()) {
                bad += 1;
                break;
            }
        }
    }
    bad
}

#[test]
fn fixture8_no_hub_uturn_loop_preserves_inter_level_and_stay_seated() {
    // Reproduces the live-shadow QA loop on FRA -> MUC:
    //   S9 (Frankfurt Hbf tief -> Frankfurt-Niederrad)
    //   -> RE3 (Frankfurt-Niederrad -> Frankfurt(Main)Hbf)
    //   -> ICE 41 (Frankfurt(Main)Hbf -> München Hbf)
    // Must reject the origin-cluster U-turn (and intermediate cluster cycles),
    // while keeping direct ICE 41, intermediate inter-level transfers, and
    // stay-seated block_id continuations.
    let fra = make_cluster("2or8");
    let nied = make_cluster("nied");
    let wue = make_cluster("wue");
    let muc = make_cluster("11vv");
    let mut tt = SyntheticTimetable::new();
    let st = |stop: u32,
              seq: u32,
              sched_arr: SchedEpoch,
              sched_dep: SchedEpoch,
              pickup: bool,
              drop_off: bool| ViewStopTime {
        stop,
        seq,
        sched_arr,
        sched_dep,
        pickup,
        drop_off,
    };

    let fra_tief = tt.add_stop(
        StopId::new("2or8_tief").unwrap(),
        "Frankfurt Hbf (tief)",
        fra.clone(),
        LevelTag::Tief,
        180,
        true,
    );
    let fra_surf = tt.add_stop(
        StopId::new("2or8_surf").unwrap(),
        "Frankfurt(Main)Hbf",
        fra.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let nied_p1 = tt.add_stop(
        StopId::new("nied_p1").unwrap(),
        "Frankfurt-Niederrad",
        nied.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let wue_tief = tt.add_stop(
        StopId::new("wue_tief").unwrap(),
        "Würzburg Hbf (tief)",
        wue.clone(),
        LevelTag::Tief,
        120,
        true,
    );
    let wue_surf = tt.add_stop(
        StopId::new("wue_surf").unwrap(),
        "Würzburg Hbf",
        wue.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let muc_p1 = tt.add_stop(
        StopId::new("11vv_p1").unwrap(),
        "München Hbf",
        muc.clone(),
        LevelTag::Surface,
        0,
        true,
    );

    // Inter-level edges inside FRA and WUE clusters.
    tt.add_footpath(fra_tief, fra_surf, 180, true, true);
    tt.add_footpath(fra_surf, fra_tief, 180, true, true);
    tt.add_footpath(wue_tief, wue_surf, 120, true, true);
    tt.add_footpath(wue_surf, wue_tief, 120, true, true);
    tt.close_footpaths();

    let fv = op_uid("fv_free", "DB");
    let rv = op_uid("rv_free", "DB");

    // U-turn prefix: S9 (FRA tief 11:20 -> Niederrad 11:26) -> RE3 (Niederrad 11:32 -> FRA surf 11:40).
    let u_s9 = juid(&rv, "S", "S9", &fra, &nied, "s9_uturn");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("S9", "S", false, rv.clone(), u_s9, false),
        vec![
            st(fra_tief, 1, hhmm(11, 20), hhmm(11, 20), true, false),
            st(nied_p1, 2, hhmm(11, 26), hhmm(11, 26), false, true),
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );
    let u_re3 = juid(&rv, "RE", "RE3", &nied, &fra, "re3_uturn");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("RE3", "RE", false, rv.clone(), u_re3, false),
        vec![
            st(nied_p1, 1, hhmm(11, 32), hhmm(11, 32), true, false),
            st(fra_surf, 2, hhmm(11, 40), hhmm(11, 40), false, true),
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );

    // Direct ICE 41 (FRA surf 11:57 -> MUC 15:07).
    let u_ice41 = juid(&fv, "ICE", "ICE 41", &fra, &muc, "ice41");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ICE 41", "ICE", true, fv.clone(), u_ice41, false),
        vec![
            st(fra_surf, 1, hhmm(11, 57), hhmm(11, 57), true, false),
            st(muc_p1, 2, hhmm(15, 7), hhmm(15, 7), false, true),
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );

    // Valid intermediate inter-level transfer at WUE:
    //   RE55 (FRA surf 10:30 -> WUE tief 12:00) -[inter-level]-> RE80 (WUE surf 12:10 -> MUC 14:40).
    let u_re55 = juid(&rv, "RE", "RE55", &fra, &wue, "re55_wue");
    let (_, t_re55) = tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("RE55", "RE", false, rv.clone(), u_re55, false),
        vec![
            st(fra_surf, 1, hhmm(10, 30), hhmm(10, 30), true, false),
            st(wue_tief, 2, hhmm(12, 0), hhmm(12, 0), false, true),
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );
    let u_re80 = juid(&rv, "RE", "RE80", &wue, &muc, "re80_wue");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("RE80", "RE", false, rv.clone(), u_re80, false),
        vec![
            st(wue_surf, 1, hhmm(12, 10), hhmm(12, 10), true, false),
            st(muc_p1, 2, hhmm(14, 40), hhmm(14, 40), false, true),
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );

    // Valid stay-seated block_id continuation at WUE (0 transfers):
    //   RE55 (FRA surf -> WUE tief) stay-seated -> RB80 (WUE tief 12:05 -> MUC 15:10).
    let u_rb80 = juid(&rv, "RB", "RB80", &wue, &muc, "rb80_stay");
    let (_, t_rb80) = tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("RB80", "RB", false, rv, u_rb80, false),
        vec![
            st(wue_tief, 1, hhmm(12, 5), hhmm(12, 5), true, false),
            st(muc_p1, 2, hhmm(15, 10), hhmm(15, 10), false, true),
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );
    tt.set_stay_seated(t_re55, t_rb80);

    let req = QueryRequest {
        origin: fra,
        destination: muc,
        min_dep: hhmm(10, 0),
        max_dep: hhmm(12, 30),
        mode: TicketMode::Flex,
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
    let resp = route_query(
        &tt,
        &NoForecastSource,
        &req,
        EpochSec::new(BASE_DAY_UTC + 9 * 3600),
        &RoutingConfig::default(),
    )
    .unwrap();

    // Direct ICE 41 must be returned.
    assert!(
        resp.itineraries
            .iter()
            .any(|it| it.legs.len() == 1 && it.legs[0].line_name == "ICE 41"),
        "expected direct ICE 41"
    );
    // U-turn loop S9 -> RE3 -> ICE 41 must NOT appear.
    assert!(
        !resp.itineraries.iter().any(|it| {
            it.legs.len() == 3
                && it.legs[0].line_name == "S9"
                && it.legs[1].line_name == "RE3"
                && it.legs[2].line_name == "ICE 41"
        }),
        "hub U-turn loop S9 -> RE3 -> ICE 41 must be pruned!"
    );
    // Zero itineraries may re-enter FRA or visit any cluster twice.
    let mut stop_cluster_map = std::collections::HashMap::new();
    for (sid, cl) in [
        ("2or8_tief", "FRA"),
        ("2or8_surf", "FRA"),
        ("nied_p1", "NIED"),
        ("wue_tief", "WUE"),
        ("wue_surf", "WUE"),
        ("11vv_p1", "MUC"),
    ] {
        stop_cluster_map.insert(sid, cl);
    }
    for it in &resp.itineraries {
        let mut seq: Vec<&str> = Vec::new();
        for leg in &it.legs {
            let fc = stop_cluster_map[leg.from_stop.as_str()];
            let tc = stop_cluster_map[leg.to_stop.as_str()];
            if seq.last() != Some(&fc) {
                seq.push(fc);
            }
            if seq.last() != Some(&tc) {
                seq.push(tc);
            }
        }
        let mut seen = std::collections::HashSet::new();
        for c in seq {
            assert!(
                seen.insert(c),
                "itinerary {:?} revisited cluster {c}",
                it.legs
                    .iter()
                    .map(|l| l.line_name.as_str())
                    .collect::<Vec<_>>()
            );
        }
    }
    // Intermediate inter-level transfer RE55 -> RE80 at WUE must survive.
    assert!(
        resp.itineraries.iter().any(|it| {
            it.legs.len() == 2 && it.legs[0].line_name == "RE55" && it.legs[1].line_name == "RE80"
        }),
        "inter-level transfer at intermediate hub WUE must be preserved"
    );
    // Stay-seated block_id continuation RE55 -> RB80 (0 transfers) must survive.
    assert!(
        resp.itineraries.iter().any(|it| {
            it.transfers == 0
                && it.legs.len() == 2
                && it.legs[0].line_name == "RE55"
                && it.legs[1].line_name == "RB80"
                && it.legs[1].is_stay_seated_from_prev
        }),
        "stay-seated block_id continuation at WUE must be preserved"
    );
}

#[test]
fn fixture9_stuttgart_tief_origin_steps_up_inter_level_to_ice11_without_uturn() {
    use chrono::NaiveDate;
    use rtr_core::{OpenLicense, RouteId, TripId, TzId};
    use rtr_routing::TimetableView;
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, RtOverlay, StopTime, TimetableBuilder,
        TransferPolicy,
    };

    // Exact Stuttgart Hbf (1rk4) and Stuttgart Hbf (tief) (1uod) coordinates (262.6 m apart):
    // TimetableBuilder keeps them in distinct clusters (<= 150 m clique) and infers
    // bidirectional InterLevel edges with walk_sec = max(180, ceil(262.6 / 1.2) + 60) = 279 s.
    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let fv = b
        .add_feed(
            FeedId::new("fv_free").unwrap(),
            OpenLicense::CcBySa4,
            Some("v1".to_string()),
            "fv".to_string(),
        )
        .unwrap();
    let rv = b
        .add_feed(
            FeedId::new("rv_free").unwrap(),
            OpenLicense::CcBySa4,
            Some("v1".to_string()),
            "rv".to_string(),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();

    let s_oben = b
        .add_stop(RawStop {
            feed: fv,
            id: StopId::new("1rk4").unwrap(),
            name: "Stuttgart Hbf".to_string(),
            lat: 48.78473,
            lon: 9.183172,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: Some("10".to_string()),
            global_ref: None,
        })
        .unwrap();
    let s_tief = b
        .add_stop(RawStop {
            feed: rv,
            id: StopId::new("1uod").unwrap(),
            name: "Stuttgart Hbf (tief)".to_string(),
            lat: 48.783386,
            lon: 9.180225,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface, // empty level_id; builder infers LevelTag::Tief
            platform_code: Some("101".to_string()),
            global_ref: None,
        })
        .unwrap();
    let s_bc = b
        .add_stop(RawStop {
            feed: rv,
            id: StopId::new("bc01").unwrap(),
            name: "Stuttgart-Bad Cannstatt".to_string(),
            lat: 48.8013,
            lon: 9.2175,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: Some("2".to_string()),
            global_ref: None,
        })
        .unwrap();
    let s_aug = b
        .add_stop(RawStop {
            feed: fv,
            id: StopId::new("aug1").unwrap(),
            name: "Augsburg Hbf".to_string(),
            lat: 48.3654,
            lon: 10.8856,
            kind: LocationKind::Platform,
            parent_id: None,
            tz,
            level: LevelTag::Surface,
            platform_code: Some("4".to_string()),
            global_ref: None,
        })
        .unwrap();

    let l_s1 = b
        .add_line(RawLine {
            feed: rv,
            id: RouteId::new("s1").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op_uid("rv_free", "DB")),
            agency_name: None,
            short_name: "S1".to_string(),
            long_name: "S1".to_string(),
            route_type: 109,
            service_class: "S".to_string(),
            is_long_distance: false,
        })
        .unwrap();
    let l_mex = b
        .add_line(RawLine {
            feed: rv,
            id: RouteId::new("mex12").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op_uid("rv_free", "DB")),
            agency_name: None,
            short_name: "MEX 12".to_string(),
            long_name: "MEX 12".to_string(),
            route_type: 106,
            service_class: "MEX".to_string(),
            is_long_distance: false,
        })
        .unwrap();
    let l_ice11 = b
        .add_line(RawLine {
            feed: fv,
            id: RouteId::new("ice11").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op_uid("fv_free", "DB")),
            agency_name: None,
            short_name: "ICE 11".to_string(),
            long_name: "ICE 11".to_string(),
            route_type: 101,
            service_class: "ICE".to_string(),
            is_long_distance: true,
        })
        .unwrap();

    let st_ev = |h: i64, m: i64, seq: u32, pickup: bool, drop_off: bool| StopTime {
        arr: hhmm(h, m),
        dep: hhmm(h, m),
        seq,
        pickup,
        drop_off,
    };

    // S-Bahn U-turn detour: S1 (1uod 10:15 -> Bad Cannstatt 10:21) -> MEX 12 (10:26 -> 1rk4 10:33)
    b.add_trip(RawTrip {
        feed: rv,
        line_key: l_s1,
        id: TripId::new("t_s1").unwrap(),
        service_date: date,
        short_name: "S1".to_string(),
        headsign: "Kirchheim".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_tief, st_ev(10, 15, 1, true, false)),
            (s_bc, st_ev(10, 21, 2, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed: rv,
        line_key: l_mex,
        id: TripId::new("t_mex12").unwrap(),
        service_date: date,
        short_name: "MEX 12".to_string(),
        headsign: "Stuttgart Hbf".to_string(),
        direction_id: Some(1),
        block_id: None,
        stop_times: vec![
            (s_bc, st_ev(10, 26, 1, true, false)),
            (s_oben, st_ev(10, 33, 2, false, true)),
        ],
    });
    // Direct ICE 11 departing Stuttgart Hbf (1rk4) @ 10:50 -> Augsburg Hbf @ 12:25
    b.add_trip(RawTrip {
        feed: fv,
        line_key: l_ice11,
        id: TripId::new("t_ice11").unwrap(),
        service_date: date,
        short_name: "ICE 11".to_string(),
        headsign: "München Hbf".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_oben, st_ev(10, 50, 1, true, false)),
            (s_aug, st_ev(12, 25, 2, false, true)),
        ],
    });

    let tt = b.build().unwrap();
    let rt = RtOverlay::empty();
    let view = TimetableRtView::new(&tt, &rt);

    let tief_idx = tt.stop_idx_str("1uod").unwrap();
    let oben_idx = tt.stop_idx_str("1rk4").unwrap();
    let aug_idx = tt.stop_idx_str("aug1").unwrap();
    let tief_c = tt.cluster_id_of(tief_idx).unwrap().clone();
    let oben_c = tt.cluster_id_of(oben_idx).unwrap().clone();
    let aug_c = tt.cluster_id_of(aug_idx).unwrap().clone();
    assert_ne!(tief_c, oben_c, "horizontal <= 150 m clusters stay distinct");

    // cluster_access_stops(e1:1uod) keeps 1uod at 0 s and includes direct InterLevel 1rk4 at 279 s.
    let access = view.cluster_access_stops(&tief_c);
    let a_tief = access.iter().find(|a| a.stop == tief_idx.0).unwrap();
    let a_oben = access.iter().find(|a| a.stop == oben_idx.0).unwrap();
    assert_eq!(a_tief.access_sec, 0);
    assert_eq!(a_tief.level, LevelTag::Tief);
    assert_eq!(a_oben.access_sec, 279);
    assert_eq!(a_oben.level, LevelTag::Surface);
    assert!(a_oben.step_free);

    // Reverse direction (terminating at e1:1uod) also expands 1rk4 at unscaled 279 s.
    let req_up = QueryRequest {
        origin: tief_c.clone(),
        destination: aug_c.clone(),
        min_dep: hhmm(10, 0),
        max_dep: hhmm(11, 30),
        mode: TicketMode::Flex,
        walk_pace: WalkPace::Relaxed5, // must NEVER scale origin_access_sec = 279!
        max_transfers: 3,
        risk: RiskProfile::Balanced,
        theta: RiskProfile::Balanced.default_theta(),
        include_alternatives: true,
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
    };
    let resp = route_query(
        &view,
        &NoForecastSource,
        &req_up,
        EpochSec::new(BASE_DAY_UTC + 9 * 3600),
        &RoutingConfig::default(),
    )
    .unwrap();

    // Direct ICE 11 from 1rk4 with unscaled access_sec = 279 and exact dep_min/arr_min.
    let ice11 = resp
        .itineraries
        .iter()
        .find(|it| it.legs.len() == 1 && it.legs[0].line_name == "ICE 11")
        .expect("origin at 1uod must step upstairs via InterLevel edge to board ICE 11 at 1rk4");
    assert_eq!(ice11.transfers, 0);
    assert_eq!(ice11.origin_access_sec, 279);
    assert_eq!(ice11.dest_access_sec, 0);
    assert_eq!(ice11.dep_min, hhmm(10, 50).get().div_euclid(60));
    assert_eq!(ice11.arr_min, hhmm(12, 25).get().div_euclid(60));
    assert_eq!(ice11.legs[0].from_stop, "1rk4");
    assert_eq!(ice11.legs[0].to_stop, "aug1");

    // Zero S-Bahn U-turn detour (S1 -> MEX 12 -> ICE 11).
    let has_uturn = resp.itineraries.iter().any(|it| {
        it.legs.iter().any(|l| l.line_name == "S1")
            && it.legs.iter().any(|l| l.line_name == "MEX 12")
    });
    assert!(
        !has_uturn,
        "unexpected S-Bahn U-turn itineraries returned: {:?}",
        resp.itineraries
            .iter()
            .map(|it| it.legs.iter().map(|l| &l.line_name).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    );

    // Reverse check: a query terminating at e1:1uod can arrive at 1rk4 with unscaled dest_access_sec = 279.
    let mut b_rev = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let fv_r = b_rev
        .add_feed(
            FeedId::new("fv_free").unwrap(),
            OpenLicense::CcBySa4,
            Some("v1".to_string()),
            "fv".to_string(),
        )
        .unwrap();
    let rv_r = b_rev
        .add_feed(
            FeedId::new("rv_free").unwrap(),
            OpenLicense::CcBySa4,
            Some("v1".to_string()),
            "rv".to_string(),
        )
        .unwrap();
    let tz_r = TzId::new("Europe/Berlin").unwrap();
    let r_oben = b_rev
        .add_stop(RawStop {
            feed: fv_r,
            id: StopId::new("1rk4").unwrap(),
            name: "Stuttgart Hbf".to_string(),
            lat: 48.78473,
            lon: 9.183172,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz_r.clone(),
            level: LevelTag::Surface,
            platform_code: Some("10".to_string()),
            global_ref: None,
        })
        .unwrap();
    let _r_tief = b_rev
        .add_stop(RawStop {
            feed: rv_r,
            id: StopId::new("1uod").unwrap(),
            name: "Stuttgart Hbf (tief)".to_string(),
            lat: 48.783386,
            lon: 9.180225,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz_r.clone(),
            level: LevelTag::Surface,
            platform_code: Some("101".to_string()),
            global_ref: None,
        })
        .unwrap();
    let r_aug = b_rev
        .add_stop(RawStop {
            feed: fv_r,
            id: StopId::new("aug1").unwrap(),
            name: "Augsburg Hbf".to_string(),
            lat: 48.3654,
            lon: 10.8856,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz_r,
            level: LevelTag::Surface,
            platform_code: Some("4".to_string()),
            global_ref: None,
        })
        .unwrap();
    let rl_ice = b_rev
        .add_line(RawLine {
            feed: fv_r,
            id: RouteId::new("ice12").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op_uid("fv_free", "DB")),
            agency_name: None,
            short_name: "ICE 12".to_string(),
            long_name: "ICE 12".to_string(),
            route_type: 101,
            service_class: "ICE".to_string(),
            is_long_distance: true,
        })
        .unwrap();
    b_rev.add_trip(RawTrip {
        feed: fv_r,
        line_key: rl_ice,
        id: TripId::new("t_ice12").unwrap(),
        service_date: date,
        short_name: "ICE 12".to_string(),
        headsign: "Stuttgart Hbf".to_string(),
        direction_id: Some(1),
        block_id: None,
        stop_times: vec![
            (r_aug, st_ev(13, 0, 1, true, false)),
            (r_oben, st_ev(14, 35, 2, false, true)),
        ],
    });
    let tt_rev = b_rev.build().unwrap();
    let rt_rev = RtOverlay::empty();
    let view_rev = TimetableRtView::new(&tt_rev, &rt_rev);
    let rev_tief_c = tt_rev
        .cluster_id_of(tt_rev.stop_idx_str("1uod").unwrap())
        .unwrap()
        .clone();
    let rev_aug_c = tt_rev
        .cluster_id_of(tt_rev.stop_idx_str("aug1").unwrap())
        .unwrap()
        .clone();
    let req_dn = QueryRequest {
        origin: rev_aug_c,
        destination: rev_tief_c,
        min_dep: hhmm(12, 30),
        max_dep: hhmm(14, 0),
        mode: TicketMode::Flex,
        walk_pace: WalkPace::Relaxed5,
        max_transfers: 2,
        risk: RiskProfile::Balanced,
        theta: RiskProfile::Balanced.default_theta(),
        include_alternatives: true,
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
    };
    let resp_dn = route_query(
        &view_rev,
        &NoForecastSource,
        &req_dn,
        EpochSec::new(BASE_DAY_UTC + 11 * 3600),
        &RoutingConfig::default(),
    )
    .unwrap();
    let ice12 = resp_dn
        .itineraries
        .iter()
        .find(|it| it.legs.len() == 1 && it.legs[0].line_name == "ICE 12")
        .expect("query terminating at 1uod must accept arrival at 1rk4 via InterLevel edge");
    assert_eq!(ice12.origin_access_sec, 0);
    assert_eq!(ice12.dest_access_sec, 279);
    assert_eq!(ice12.dep_min, hhmm(13, 0).get().div_euclid(60));
    assert_eq!(ice12.arr_min, hhmm(14, 35).get().div_euclid(60));
}
