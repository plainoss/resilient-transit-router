//! Regression tests capturing real-data bugs discovered during Gate 2 QA
//! probing against DELFI `delfi_static.zip`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use chrono::NaiveDate;
use rtr_core::{
    AgencyId, ClusterEpoch, FeedId, LevelTag, OpenLicense, OperatorUid, QueryRequest,
    RealtimeState, RiskProfile, RouteId, SchedEpoch, StopId, TicketMode, TripId, TzId, WalkPace,
};
use rtr_ingest::{FeedInput, IngestOptions, ingest_gtfs_feeds};
use rtr_routing::{
    BoardingBucket, ExitPortal, Ne5Board, NoForecastSource, NoopFormationProvider,
    PlatformLayoutIndex, PlatformLayoutsConfig, PortalKind, RaptorConfig, ServiceDate,
    StationLayout, TimetableRtView, TrackLayout, ViewCouplingKind, compute_leg_boarding_advice,
    detect_implicit_wing_couplings, discover_candidates,
};
use rtr_timetable::{
    LocationKind, RawLine, RawStop, RawTrip, RtOverlay, StopIdx, StopTime, TimetableBuilder,
    TransferPolicy, TripRt,
};

const BASE_T: i64 = 1_797_922_800; // 2026-12-22 08:00:00 CET

fn at(h: i64, m: i64) -> i64 {
    BASE_T + (h - 8) * 3600 + m * 60
}

fn st_ev(t: i64, seq: u32, pickup: bool, drop_off: bool) -> StopTime {
    StopTime {
        arr: SchedEpoch::from_utc(t),
        dep: SchedEpoch::from_utc(t),
        seq,
        pickup,
        drop_off,
    }
}

fn load_repo_platform_layouts() -> PlatformLayoutIndex {
    let raw = include_str!("../../../data/platform_layouts.json");
    let cfg = PlatformLayoutsConfig::from_json_str(raw).unwrap();
    let hp_raw = include_str!("../../../data/hub_platforms.json");
    let cb_raw = include_str!("../../../data/cross_border_stations.json");
    PlatformLayoutIndex::compile(cfg)
        .with_p_swap(PlatformLayoutIndex::parse_hub_platforms_p_swap(hp_raw).unwrap())
        .with_kopfbahnhof_keys(PlatformLayoutIndex::parse_kopfbahnhof_keys(cb_raw).unwrap())
}

/// Reproduces the `delfi_static.zip` `Bondorf -> Schifferstadt` bug (`it_ff80b7f54622` /
/// `it_db424cc5845a`) where `collapse_self_shortcuts` spliced out an intermediate hop
/// (`leg 0 -> [spliced hop] -> leg 2`) and updated `yl.board_stop_idx` / `yl.transfer_walk_before_sec`
/// WITHOUT recomputing `yl.transfer_is_same_platform`, leaving a stale `true` that caused
/// `compute_leg_boarding_advice` on `leg 0` to spuriously abstain across different tracks
/// (`Gl.2 -> Gl.1`).
#[test]
fn collapse_self_shortcuts_recomputes_same_platform_and_island_flags() {
    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("delfi").unwrap(),
            OpenLicense::CcBy4,
            None,
            "aa".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let mut mk = |id: &str, name: &str, lat: f64, lon: f64, pc: &str| {
        b.add_stop(RawStop {
            feed,
            id: StopId::new(id).unwrap(),
            name: name.to_string(),
            lat,
            lon,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: Some(pc.to_string()),
            global_ref: Some(id.to_string()),
        })
        .unwrap()
    };

    let s_orig = mk("de:08111:6115:5:10", "Hauptbahnhof", 48.7834, 9.1802, "10");
    // Mannheim Gl. 2 and Gl. 1 (same cluster, different platforms & different islands!)
    let s_man_2 = mk("de:08222:2417:4:2", "Mannheim Hbf", 49.4793, 8.4689, "2");
    let s_man_1 = mk("de:08222:2417:1:1", "Mannheim Hbf", 49.4794, 8.4690, "1");
    // Downstream station past Mannheim on Gl. 1, plus Hop on Gl. 1
    let s_extra = mk(
        "de:07314:2081:1:1",
        "Ludwigshafen Mitte",
        49.4780,
        8.4450,
        "1",
    );
    let s_hop_1 = mk(
        "de:07314:2080:1:1",
        "Ludwigshafen Hbf",
        49.4790,
        8.4350,
        "1",
    );
    let s_dest = mk("de:07338:3430:4:3", "Schifferstadt", 49.3897, 8.3746, "3");

    let op = OperatorUid::from_parts(
        &FeedId::new("delfi").unwrap(),
        &AgencyId::new("DB").unwrap(),
    )
    .unwrap();
    let mut add_line = |id: &str, short: &str, sc: &str, rt: u16, ld: bool| {
        b.add_line(RawLine {
            feed,
            id: RouteId::new(id).unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op.clone()),
            agency_name: None,
            short_name: short.to_string(),
            long_name: short.to_string(),
            route_type: rt,
            service_class: sc.to_string(),
            is_long_distance: ld,
        })
        .unwrap()
    };
    let l_ice = add_line("ice", "ICE 1272", "ICE", 101, true);
    let l_mid = add_line("mid", "RB 2", "RB", 106, false);
    let l_s3 = add_line("s3", "S3", "S", 109, false);
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();

    // Direct ICE 1272 (Mannheim Gl.2 09:05) -> S3 (Mannheim Gl.1 09:32) has a 27m transfer wait,
    // which exceeds `max_transfer_wait_sec = 900` (15m), so RAPTOR discovers the 3-leg route
    // ICE 1272 (09:30 at Ludwigshafen Mitte) -> RB 2 (09:35..09:42) -> S3 (09:48 at
    // Ludwigshafen Hbf Gl.1, same platform `Gl.1 -> Gl.1` => `transfer_is_same_platform = true`).
    // `collapse_self_shortcuts` then splices out RB 2 back to Mannheim Gl.2 -> Gl.1 while leaving
    // `transfer_is_same_platform = true`!
    b.add_trip(RawTrip {
        feed,
        line_key: l_ice,
        id: TripId::new("t_ice").unwrap(),
        service_date: date,
        short_name: "ICE 1272".to_string(),
        headsign: "Kiel Hbf".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_orig, st_ev(at(8, 30), 1, true, false)),
            (s_man_2, st_ev(at(9, 5), 2, true, true)),
            (s_extra, st_ev(at(9, 30), 3, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: l_mid,
        id: TripId::new("t_mid").unwrap(),
        service_date: date,
        short_name: "RB 2".to_string(),
        headsign: "Ludwigshafen".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_extra, st_ev(at(9, 35), 1, true, false)),
            (s_hop_1, st_ev(at(9, 42), 2, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: l_s3,
        id: TripId::new("t_s3").unwrap(),
        service_date: date,
        short_name: "S3".to_string(),
        headsign: "Schifferstadt".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_man_1, st_ev(at(9, 32), 1, true, false)),
            (s_hop_1, st_ev(at(9, 48), 2, true, true)),
            (s_dest, st_ev(at(10, 0), 3, false, true)),
        ],
    });

    let tt = b.build().unwrap();
    let pl_idx = load_repo_platform_layouts();
    let ov = RtOverlay::empty();
    let view = TimetableRtView::new(&tt, &ov).with_platform_layouts(Some(&pl_idx));

    let req = QueryRequest {
        origin: tt.cluster_id_of(StopIdx(s_orig)).unwrap().clone(),
        destination: tt.cluster_id_of(StopIdx(s_dest)).unwrap().clone(),
        min_dep: SchedEpoch::from_utc(at(8, 20)),
        max_dep: SchedEpoch::from_utc(at(8, 40)),
        mode: TicketMode::Flex,
        walk_pace: WalkPace::Normal,
        max_transfers: 2,
        risk: RiskProfile::Balanced,
        theta: RiskProfile::Balanced.default_theta(),
        include_alternatives: false,
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
    };
    let cfg = RaptorConfig {
        max_transfer_wait_sec: Some(900),
        ..RaptorConfig::default()
    };
    let cands = discover_candidates(&view, &NoForecastSource, &req, &cfg).unwrap();
    let two_leg = cands
        .iter()
        .find(|c| {
            c.legs.len() == 2 && c.legs[0].line_name == "ICE 1272" && c.legs[1].line_name == "S3"
        })
        .unwrap_or_else(|| panic!("expected 2-leg ICE 1272 -> S3 itinerary; got cands={cands:#?}"));

    assert!(
        !two_leg.legs[1].transfer_is_same_platform,
        "Mannheim Gl.2 -> Gl.1 transfer must NOT carry stale transfer_is_same_platform=true"
    );
    let advice = compute_leg_boarding_advice(
        &view,
        &pl_idx,
        &NoopFormationProvider,
        &two_leg.legs[0],
        Some(&two_leg.legs[1]),
        WalkPace::Normal,
    );
    assert_eq!(
        advice.boarding_suggestion.as_ref().map(|s| s.bucket),
        Some(BoardingBucket::Middle),
        "ICE 1272 arriving Mannheim Gl.2 connecting to S3 on Gl.1 must suggest Middle"
    );
}

/// Reproduces the `delfi_static.zip` `RE14a` (`017663`/`017699`) + `RE14b` (`017661`/`017697`)
/// *Flügelzug* split bug: at the split station (`Eutingen im Gäu`), both portions share
/// `sched_arr` (`16:18`) while their departures are staggered by 3 minutes (`16:22` vs `16:25`).
/// Requiring both `sched_arr` and `sched_dep` within ±60s at the split boundary caused
/// `detect_implicit_wing_couplings` to return `[]`, so `Stuttgart -> Freudenstadt` (`RE14b`)
/// emitted `Board front` without `portion_warning`.
#[test]
fn implicit_wing_coupling_detects_real_split_with_staggered_departures() {
    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("delfi").unwrap(),
            OpenLicense::CcBy4,
            None,
            "bb".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let mut mk = |id: &str, name: &str, lat: f64, lon: f64, pc: &str| {
        b.add_stop(RawStop {
            feed,
            id: StopId::new(id).unwrap(),
            name: name.to_string(),
            lat,
            lon,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: Some(pc.to_string()),
            global_ref: Some(id.to_string()),
        })
        .unwrap()
    };

    let s_str = mk("de:08111:6115:1:2", "Hauptbahnhof", 48.7834, 9.1802, "2");
    let s_bon = mk("de:08115:4510:1:3", "Bondorf", 48.5186, 8.8364, "3");
    let s_eut = mk("de:08237:7965:3:2", "Eutingen im Gäu", 48.4777, 8.7540, "3");
    let s_horb = mk(
        "de:08237:5001:3:2",
        "Horb Bahnhof/ZOB",
        48.4430,
        8.6910,
        "2",
    );
    let s_fds = mk(
        "de:08237:1050:3:2",
        "Freudenstadt Hbf",
        48.4631,
        8.4201,
        "2",
    );

    let op = OperatorUid::from_parts(
        &FeedId::new("delfi").unwrap(),
        &AgencyId::new("DB").unwrap(),
    )
    .unwrap();
    let mut add_line = |id: &str, short: &str| {
        b.add_line(RawLine {
            feed,
            id: RouteId::new(id).unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op.clone()),
            agency_name: None,
            short_name: short.to_string(),
            long_name: short.to_string(),
            route_type: 106,
            service_class: "RE".to_string(),
            is_long_distance: false,
        })
        .unwrap()
    };
    let l_14a = add_line("re14a", "RE14a");
    let l_14b = add_line("re14b", "RE14b");
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();

    let st_arr_dep = |arr_t: i64, dep_t: i64, seq: u32| StopTime {
        arr: SchedEpoch::from_utc(arr_t),
        dep: SchedEpoch::from_utc(dep_t),
        seq,
        pickup: true,
        drop_off: true,
    };

    // Coupled Stuttgart -> Bondorf -> Eutingen, arriving Eutingen at 16:18, departing staggered:
    // RE14b (Freudenstadt) departs Eutingen at 16:22; RE14a (Horb) departs Eutingen at 16:25.
    b.add_trip(RawTrip {
        feed,
        line_key: l_14b,
        id: TripId::new("3529324286").unwrap(),
        service_date: date,
        short_name: "017661".to_string(),
        headsign: "Freudenstadt Hauptbahnhof".to_string(),
        direction_id: Some(1),
        block_id: None,
        stop_times: vec![
            (s_str, st_ev(at(15, 29), 0, true, false)),
            (s_bon, st_ev(at(16, 10), 5, true, true)),
            (s_eut, st_arr_dep(at(16, 18), at(16, 22), 7)),
            (s_fds, st_ev(at(16, 57), 13, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: l_14a,
        id: TripId::new("3529324480").unwrap(),
        service_date: date,
        short_name: "017663".to_string(),
        headsign: "Horb Bahnhof/ZOB".to_string(),
        direction_id: Some(1),
        block_id: None,
        stop_times: vec![
            (s_str, st_ev(at(15, 29), 0, true, false)),
            (s_bon, st_ev(at(16, 10), 5, true, true)),
            (s_eut, st_arr_dep(at(16, 18), at(16, 25), 7)),
            (s_horb, st_ev(at(16, 33), 8, false, true)),
        ],
    });

    let tt = b.build().unwrap();
    let pl_idx = load_repo_platform_layouts();
    let ov = RtOverlay::empty();
    let view = TimetableRtView::new(&tt, &ov).with_platform_layouts(Some(&pl_idx));
    let tidx = tt
        .trip_idx(&TripId::new("3529324286").unwrap(), date)
        .unwrap();

    let couplings = detect_implicit_wing_couplings(&view, tidx.0);
    assert!(
        couplings
            .iter()
            .any(|c| c.kind == ViewCouplingKind::Split && c.at_stop == s_eut),
        "expected implicit Split at Eutingen despite 3m staggered departure, got {couplings:?}"
    );

    let req = QueryRequest {
        origin: tt.cluster_id_of(StopIdx(s_str)).unwrap().clone(),
        destination: tt.cluster_id_of(StopIdx(s_fds)).unwrap().clone(),
        min_dep: SchedEpoch::from_utc(at(15, 20)),
        max_dep: SchedEpoch::from_utc(at(15, 40)),
        mode: TicketMode::Flex,
        walk_pace: WalkPace::Normal,
        max_transfers: 0,
        risk: RiskProfile::Balanced,
        theta: RiskProfile::Balanced.default_theta(),
        include_alternatives: false,
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
    };
    let cands =
        discover_candidates(&view, &NoForecastSource, &req, &RaptorConfig::default()).unwrap();
    assert_eq!(cands.len(), 1);
    let advice = compute_leg_boarding_advice(
        &view,
        &pl_idx,
        &NoopFormationProvider,
        &cands[0].legs[0],
        None,
        WalkPace::Normal,
    );
    assert!(
        advice.boarding_suggestion.is_none(),
        "must abstain on unknown-order Flügelzug split, got {:?}",
        advice.boarding_suggestion
    );
    assert!(
        advice
            .portion_warning
            .as_deref()
            .is_some_and(|w| w.contains("Eutingen")),
        "expected portion_warning naming Eutingen, got {:?}",
        advice.portion_warning
    );
}

/// Reproduces the `delfi_static.zip` `Hamburg Dammtor -> Berlin Südkreuz` bug (`ICE 507`):
/// when `platform_code` is missing (`TrackLookup::StationWithoutTrack`) on a station with
/// mixed track lengths (`210 m` tracks `1..2` + `400 m` tracks `3..8`) and a symmetric
/// central underpass at `L/2`, mutating `synth.length_m` to the median (`400 m`) while
/// keeping track `"1"`'s `s_m = 105.0` portal and `210 m` `ne5_boards` skewed the geometry
/// and recommended `BoardingBucket::Front` (185 m savings) at a central-underpass station.
#[test]
fn station_without_track_does_not_suggest_front_at_symmetric_central_underpass() {
    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("delfi").unwrap(),
            OpenLicense::CcBy4,
            None,
            "cc".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let s_hbf = b
        .add_stop(RawStop {
            feed,
            id: StopId::new("de:11000:900003200").unwrap(),
            name: "S+U Berlin Hauptbahnhof".to_string(),
            lat: 52.5250,
            lon: 13.3694,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Tief,
            platform_code: None,
            global_ref: None,
        })
        .unwrap();
    let s_sdk = b
        .add_stop(RawStop {
            feed,
            id: StopId::new("de:11000:900058101_G").unwrap(),
            name: "S Südkreuz Bhf (Berlin)".to_string(),
            lat: 52.4751,
            lon: 13.3653,
            kind: LocationKind::Platform,
            parent_id: None,
            tz,
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        })
        .unwrap();

    let op = OperatorUid::from_parts(
        &FeedId::new("delfi").unwrap(),
        &AgencyId::new("DB").unwrap(),
    )
    .unwrap();
    let l_ice = b
        .add_line(RawLine {
            feed,
            id: RouteId::new("ice507").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op),
            agency_name: None,
            short_name: "ICE 507".to_string(),
            long_name: "ICE 507".to_string(),
            route_type: 101,
            service_class: "ICE".to_string(),
            is_long_distance: true,
        })
        .unwrap();
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    b.add_trip(RawTrip {
        feed,
        line_key: l_ice,
        id: TripId::new("t_507").unwrap(),
        service_date: date,
        short_name: "507".to_string(),
        headsign: "München Hbf".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_hbf, st_ev(at(9, 0), 1, true, false)),
            (s_sdk, st_ev(at(9, 6), 2, false, true)),
        ],
    });
    let tt = b.build().unwrap();
    let pl_idx = load_repo_platform_layouts();
    let ov = RtOverlay::empty();
    let view = TimetableRtView::new(&tt, &ov).with_platform_layouts(Some(&pl_idx));

    let req = QueryRequest {
        origin: tt.cluster_id_of(StopIdx(s_hbf)).unwrap().clone(),
        destination: tt.cluster_id_of(StopIdx(s_sdk)).unwrap().clone(),
        min_dep: SchedEpoch::from_utc(at(8, 50)),
        max_dep: SchedEpoch::from_utc(at(9, 10)),
        mode: TicketMode::Flex,
        walk_pace: WalkPace::Normal,
        max_transfers: 0,
        risk: RiskProfile::Balanced,
        theta: RiskProfile::Balanced.default_theta(),
        include_alternatives: false,
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
    };
    let cands =
        discover_candidates(&view, &NoForecastSource, &req, &RaptorConfig::default()).unwrap();
    assert_eq!(cands.len(), 1);
    let advice = compute_leg_boarding_advice(
        &view,
        &pl_idx,
        &NoopFormationProvider,
        &cands[0].legs[0],
        None,
        WalkPace::Normal,
    );
    if let Some(sug) = advice.boarding_suggestion {
        assert_eq!(
            sug.bucket,
            BoardingBucket::Middle,
            "symmetric central-underpass through-station must suggest Middle (or abstain), never Front/Back: {sug:?}"
        );
    }
}

/// Reproduces the `delfi_static.zip` Berlin Hbf Stadtbahn (`Gl. 11..16`, `level_id = "6"`,
/// `level_index = 2`) level mismatch: `gtfs.rs` mapped `level_index > 0` to `LevelTag::Surface`
/// while `platform_layouts.json` (and `scripts/build_platform_layouts.py`) encodes `level_index > 1`
/// as `level: "oben"`, causing `is_stub_end_at` to return `None` and `compute_leg_boarding_advice`
/// to abstain at Berlin Hbf `Gl. 15`.
#[test]
fn delfi_levels_txt_positive_level_index_gt_1_maps_to_oben_for_berlin_hbf() {
    let feed_dir = std::env::temp_dir().join(format!(
        "rtr_boarding_regression_levels_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&feed_dir);
    std::fs::create_dir_all(&feed_dir).unwrap();

    let files: &[(&str, &str)] = &[
        (
            "agency.txt",
            "agency_id,agency_name,agency_url,agency_timezone\nDB,DB Fernverkehr,https://bahn.de,Europe/Berlin\n",
        ),
        ("levels.txt", "level_id,level_index\n4,-2\n6,2\n"),
        (
            "stops.txt",
            "stop_id,stop_name,stop_lat,stop_lon,location_type,level_id,platform_code\n\
             de:11000:900012000:1:1,Berlin Ostbahnhof,52.5108,13.4347,0,6,1\n\
             de:11000:900003201:3:54,S+U Berlin Hauptbahnhof,52.5251,13.3694,0,6,15\n",
        ),
        (
            "routes.txt",
            "route_id,agency_id,route_short_name,route_long_name,route_type\n\
             r1,DB,ICE 100,ICE 100,101\n",
        ),
        (
            "calendar.txt",
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n\
             svc1,1,1,1,1,1,1,1,20261201,20261231\n",
        ),
        (
            "trips.txt",
            "route_id,service_id,trip_id,trip_short_name,trip_headsign,direction_id\n\
             r1,svc1,t_ice100,100,Berlin Hbf,0\n",
        ),
        (
            "stop_times.txt",
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type\n\
             t_ice100,10:00:00,10:00:00,de:11000:900012000:1:1,1,0,0\n\
             t_ice100,10:08:00,10:08:00,de:11000:900003201:3:54,2,0,0\n",
        ),
    ];
    for &(name, body) in files {
        std::fs::write(feed_dir.join(name), body.as_bytes()).unwrap();
    }

    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    let mut opts = IngestOptions::for_date(date);
    opts.rail_only = true;
    opts.allow_single_feed_override = true;
    let feed = FeedInput::from_dir(FeedId::new("delfi").unwrap(), OpenLicense::CcBy4, &feed_dir);
    let ingest_res = ingest_gtfs_feeds(&[feed], &opts);
    let _ = std::fs::remove_dir_all(&feed_dir);
    let (tt, _) = ingest_res.unwrap();
    let s_ber = tt.stop_idx_str("de:11000:900003201:3:54").unwrap();
    let stop = tt.stop(s_ber).unwrap();
    assert_eq!(
        stop.level,
        LevelTag::Oben,
        "DELFI level_index=2 at Berlin Hbf Stadtbahn Gl.15 must resolve to LevelTag::Oben"
    );

    let pl_idx = load_repo_platform_layouts();
    let ov = RtOverlay::empty();
    let view = TimetableRtView::new(&tt, &ov).with_platform_layouts(Some(&pl_idx));
    assert_eq!(
        pl_idx.is_stub_end_at(
            &view,
            None,
            None,
            s_ber.0,
            Some(ServiceDate::from_ymd(2026, 12, 22).unwrap())
        ),
        Some(false),
        "Berlin Hbf Gl.15 must resolve as non-stub-end in PlatformLayoutIndex"
    );
}

/// Verifies `compute_leg_boarding_advice` resolves `next_leg`'s onward track at
/// `next_leg.board_stop_idx` (its boarding position), NOT hardcoded `pos = 0`
/// (which reads `next_leg`'s origin stop's live track override instead).
#[test]
fn next_leg_track_uses_boarding_position_not_origin_pos_zero() {
    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("delfi").unwrap(),
            OpenLicense::CcBy4,
            None,
            "dd".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let mut mk = |id: &str, name: &str, lat: f64, lon: f64, pc: Option<&str>| {
        b.add_stop(RawStop {
            feed,
            id: StopId::new(id).unwrap(),
            name: name.to_string(),
            lat,
            lon,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: pc.map(str::to_string),
            global_ref: Some(id.to_string()),
        })
        .unwrap()
    };

    let s_a = mk("de:08000:1:0:1", "Alpha", 49.0, 8.0, Some("1"));
    let s_hub_arr = mk("de:08000:2:0:2", "Hub", 49.1, 8.1, Some("2"));
    // Onward boarding stop lacks static platform_code; live IFOPT at pos=1 supplies track "1".
    let s_hub_dep = mk("de:08000:2", "Hub", 49.1001, 8.1001, None);
    let s_next_orig = mk("de:08000:3:0:6", "OriginNext", 49.2, 8.2, Some("6"));
    let s_dest = mk("de:08000:4:0:1", "Zulu", 49.3, 8.3, Some("1"));

    let op = OperatorUid::from_parts(
        &FeedId::new("delfi").unwrap(),
        &AgencyId::new("DB").unwrap(),
    )
    .unwrap();
    let l_re = b
        .add_line(RawLine {
            feed,
            id: RouteId::new("re1").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op),
            agency_name: None,
            short_name: "RE 1".to_string(),
            long_name: "RE 1".to_string(),
            route_type: 106,
            service_class: "RE".to_string(),
            is_long_distance: false,
        })
        .unwrap();
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    b.add_trip(RawTrip {
        feed,
        line_key: l_re,
        id: TripId::new("t_arr").unwrap(),
        service_date: date,
        short_name: "1001".to_string(),
        headsign: "Hub".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_a, st_ev(at(8, 0), 1, true, false)),
            (s_hub_arr, st_ev(at(8, 20), 2, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: l_re,
        id: TripId::new("t_next").unwrap(),
        service_date: date,
        short_name: "1002".to_string(),
        headsign: "Zulu".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_next_orig, st_ev(at(8, 10), 1, true, false)),
            (s_hub_dep, st_ev(at(8, 30), 2, true, false)),
            (s_dest, st_ev(at(8, 50), 3, false, true)),
        ],
    });
    let tt = b.build().unwrap();
    let t_next = tt.trip_idx(&TripId::new("t_next").unwrap(), date).unwrap();

    // Custom layout at Hub Gl. 2 (400m): portal for Gl. 1 sits at s=0 (head -> Front),
    // portal for Gl. 6 sits at s=400 (tail -> Back).
    let pl_cfg = PlatformLayoutsConfig {
        version: Some("1.0".into()),
        description: None,
        stations: vec![StationLayout {
            eva: None,
            ifopt_prefixes: vec!["de:08000:2".into()],
            name: "Hub".into(),
            hub_key: Some("hub".into()),
            valid_from: None,
            valid_until: None,
            provenance: None,
            license_tag: None,
            tracks: vec![TrackLayout {
                track: "2".into(),
                ifopt_prefixes: vec![],
                level: "surface".into(),
                zone: "main".into(),
                island_group: None,
                length_m: 400.0,
                is_stub_end: true,
                buffer_stop_s_m: Some(0.0),
                axis_bearing_deg: Some(0.0),
                portals: vec![
                    ExitPortal {
                        s_m: 0.0,
                        kind: PortalKind::Underpass,
                        connects_zones: vec!["main".into()],
                        connects_tracks: vec!["1".into()],
                        step_free: true,
                        weight: 1.0,
                    },
                    ExitPortal {
                        s_m: 400.0,
                        kind: PortalKind::Underpass,
                        connects_zones: vec!["main".into()],
                        connects_tracks: vec!["6".into()],
                        step_free: true,
                        weight: 1.0,
                    },
                ],
                ne5_boards: vec![Ne5Board {
                    s_m: 0.0,
                    caption_m: None,
                    toward_increasing_s: false,
                }],
                sectors: vec![],
                provenance: None,
                license_tag: None,
                valid_from: None,
                valid_until: None,
            }],
        }],
    };
    let pl_idx = PlatformLayoutIndex::compile(pl_cfg);

    let mut ov = RtOverlay::empty();
    ov.set_trip(
        t_next,
        TripRt {
            trip_delay_sec: None,
            state: RealtimeState::Scheduled,
            stop_events: Vec::new(),
            update_ts: None,
            track_overrides: vec![(0, "6".into()), (1, "1".into())],
            dep_track_overrides: Vec::new(),
            arr_track_overrides: Vec::new(),
            platform_ifopt_overrides: vec![(1, "de:08000:2:0:1".into())],
            coupling_hints: Vec::new(),
            vehicle_sequence_available: None,
            train_number_override: None,
            ..TripRt::NO_DATA
        },
    );
    let view = TimetableRtView::new(&tt, &ov).with_platform_layouts(Some(&pl_idx));
    let req = QueryRequest {
        origin: tt.cluster_id_of(StopIdx(s_a)).unwrap().clone(),
        destination: tt.cluster_id_of(StopIdx(s_dest)).unwrap().clone(),
        min_dep: SchedEpoch::from_utc(at(7, 50)),
        max_dep: SchedEpoch::from_utc(at(8, 10)),
        mode: TicketMode::Flex,
        walk_pace: WalkPace::Normal,
        max_transfers: 1,
        risk: RiskProfile::Balanced,
        theta: RiskProfile::Balanced.default_theta(),
        include_alternatives: false,
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
    };
    let cands =
        discover_candidates(&view, &NoForecastSource, &req, &RaptorConfig::default()).unwrap();
    let cand = cands.iter().find(|c| c.legs.len() == 2).unwrap();
    let advice = compute_leg_boarding_advice(
        &view,
        &pl_idx,
        &NoopFormationProvider,
        &cand.legs[0],
        Some(&cand.legs[1]),
        WalkPace::Normal,
    );
    assert_eq!(
        advice.boarding_suggestion.as_ref().map(|s| s.bucket),
        Some(BoardingBucket::Front),
        "must match onward track '1' at pos=1 (portal s=0 -> Front), not origin track '6' at pos=0 (portal s=400 -> Back)"
    );
}
