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

    let ods: [(&str, ClusterId, ClusterId, TicketMode); 5] = [
        ("FRA->MUC flex", fra.clone(), muc.clone(), TicketMode::Flex),
        ("HAM->MUC flex", ham, muc.clone(), TicketMode::Flex),
        ("FRA->Basel flex", fra.clone(), bas, TicketMode::Flex),
        ("FRA->Stuttgart flex", fra.clone(), stu, TicketMode::Flex),
        ("FRA->MUC regional", fra, muc, TicketMode::Regional),
    ];

    let cfg = RoutingConfig::default();
    for (label, orig, dest, mode) in ods {
        let req = QueryRequest {
            origin: orig,
            destination: dest,
            min_dep,
            max_dep,
            mode,
            walk_pace: WalkPace::Normal,
            max_transfers: 2,
            risk: RiskProfile::Balanced,
            theta: RiskProfile::Balanced.default_theta(),
            include_alternatives: true,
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
        if label == "FRA->MUC flex" {
            assert!(
                med < 1_000.0,
                "FRA->MUC flex median {med:.1} ms exceeded 1000 ms budget"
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
    }
}
