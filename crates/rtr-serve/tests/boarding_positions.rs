//! End-to-end integration tests for boarding position suggestions,
//! baseline vs. guided catch probabilities, abstentions, *Flügelzug*
//! `portion_warning`, `POST /admin/reload`, and `open-boards/v1` gating.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::sync::Arc;

use chrono::NaiveDate;
use common::*;
use prost::Message;
use rtr_core::{
    AgencyId, COMMERCIAL_GATED_TAG, ClusterEpoch, EpochSec, FactorVec, FeedId, GatedPayload,
    JourneyUidV2, LevelTag, OpenLicense, OperatorUid, RealtimeState, RouteId, SchedEpoch, StopId,
    StudentNu, TripId, TzId,
};
use rtr_ingest::{FeedEntity, FeedHeader, FeedMessage, TripDescriptor, TripUpdate};
use rtr_routing::{
    ForecastAvailability, ForecastSnapshotMeta, InMemoryForecastSource, NUM_DELAY_BINS,
    PlatformLayoutIndex, PlatformLayoutsConfig, StopEventForecast, TimetableRtView, TimetableView,
};
use rtr_serve::{
    FileRtSource, PlatformLayoutsExtras, RtFrameSource, ServeConfig, parse_hub_islands_json,
    parse_platform_layouts_json, parse_transfer_times_json, refresh_once,
};
use rtr_timetable::{
    CouplingKind, FeedRtMeta, LocationKind, RawCoupling, RawLine, RawStop, RawTrip, RtOverlay,
    StopTime, Timetable, TimetableBuilder, TransferPolicy, TripRt,
    rt_overlay::{RtCouplingHint, RtCouplingKind},
};

fn load_repo_extras() -> (PlatformLayoutsConfig, PlatformLayoutsExtras) {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pl_cfg =
        parse_platform_layouts_json(&repo_root.join("data/platform_layouts.json")).unwrap();
    let hp_raw = std::fs::read_to_string(repo_root.join("data/hub_platforms.json")).unwrap();
    let cb_raw =
        std::fs::read_to_string(repo_root.join("data/cross_border_stations.json")).unwrap();
    let extras = PlatformLayoutsExtras {
        p_swap_by_hub_cat: Some(PlatformLayoutIndex::parse_hub_platforms_p_swap(&hp_raw).unwrap()),
        hub_islands: Some(parse_hub_islands_json(&hp_raw).unwrap()),
        kopfbahnhof_keys: Some(PlatformLayoutIndex::parse_kopfbahnhof_keys(&cb_raw).unwrap()),
    };
    (pl_cfg, extras)
}

fn load_repo_transfer_times() -> rtr_serve::TransferTimesConfig {
    let tt_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/transfer_times.json");
    parse_transfer_times_json(&tt_path).unwrap()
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

fn build_corridor_timetable() -> (Timetable, Vec<(&'static str, u32)>) {
    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("delfi").unwrap(),
            OpenLicense::CcBySa4,
            None,
            "ab".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let mk_stop = |b: &mut TimetableBuilder,
                   id: &str,
                   name: &str,
                   lat: f64,
                   lon: f64,
                   plat: Option<&str>,
                   gref: Option<&str>| {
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
            platform_code: plat.map(ToOwned::to_owned),
            global_ref: gref.map(ToOwned::to_owned),
        })
        .unwrap()
    };

    let s_sch = mk_stop(
        &mut b,
        "de:07338:100:1:1",
        "Schifferstadt",
        49.3897,
        8.3746,
        Some("1"),
        Some("de:07338:100:1:1"),
    );
    let s_man_p9 = mk_stop(
        &mut b,
        "de:08222:2417:0:9",
        "Mannheim Hbf",
        49.4793,
        8.4689,
        Some("9"),
        Some("de:08222:2417:0:9"),
    );
    let s_man_p4 = mk_stop(
        &mut b,
        "de:08222:2417:0:4",
        "Mannheim Hbf",
        49.4794,
        8.4690,
        Some("4"),
        Some("de:08222:2417:0:4"),
    );
    let s_man_p2 = mk_stop(
        &mut b,
        "de:08222:2417:0:2",
        "Mannheim Hbf",
        49.4795,
        8.4691,
        Some("2"),
        Some("de:08222:2417:0:2"),
    );
    let s_man_p1 = mk_stop(
        &mut b,
        "de:08222:2417:0:1",
        "Mannheim Hbf",
        49.4796,
        8.4692,
        Some("1"),
        Some("de:08222:2417:0:1"),
    );
    // Unprefixed real DELFI Stuttgart Hbf surface stops
    let s_str_p15 = mk_stop(
        &mut b,
        "de:08111:6115:0:15",
        "Hauptbahnhof",
        48.7834,
        9.1802,
        Some("15"),
        Some("de:08111:6115:0:15"),
    );
    let s_str_p9 = mk_stop(
        &mut b,
        "de:08111:6115:0:9",
        "Hauptbahnhof",
        48.7835,
        9.1803,
        Some("9"),
        Some("de:08111:6115:0:9"),
    );
    let s_str_p2 = mk_stop(
        &mut b,
        "de:08111:6115:0:2",
        "Hauptbahnhof",
        48.7836,
        9.1804,
        Some("2"),
        Some("de:08111:6115:0:2"),
    );
    let s_bon_p2 = mk_stop(
        &mut b,
        "de:08115:100:0:2",
        "Bondorf (b Herrenberg)",
        48.5186,
        8.8364,
        Some("2"),
        Some("de:08115:100:0:2"),
    );
    let s_eut = mk_stop(
        &mut b,
        "de:08237:200:0:1",
        "Eutingen im Gäu",
        48.4777,
        8.7540,
        Some("1"),
        Some("de:08237:200:0:1"),
    );
    let s_f = mk_stop(
        &mut b,
        "de:08237:300:0:1",
        "Freudenstadt Hbf",
        48.4631,
        8.4201,
        Some("1"),
        Some("de:08237:300:0:1"),
    );

    let op = OperatorUid::from_parts(
        &FeedId::new("delfi").unwrap(),
        &AgencyId::new("DB").unwrap(),
    )
    .unwrap();
    let mut add_line = |id: &str, short: &str, class: &str, rtype: u16, ld: bool| {
        b.add_line(RawLine {
            feed,
            id: RouteId::new(id).unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op.clone()),
            agency_name: None,
            short_name: short.to_string(),
            long_name: short.to_string(),
            route_type: rtype,
            service_class: class.to_string(),
            is_long_distance: ld,
        })
        .unwrap()
    };

    let l_s3 = add_line("ls3", "S3", "S", 109, false);
    let l_ice = add_line("lice", "ICE 591", "ICE", 101, true);
    let l_re14 = add_line("lre14", "RE 14", "RE", 106, false);

    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();

    // Forward: SCH (08:00, Gl.1) -> MAN (08:15, Gl.9) | MAN (08:25, Gl.4) -> STR (09:05, Gl.15)
    // | tight onward STR (09:16, Gl.2) -> BON (09:50, Gl.2) [11m gap vs 7m default / 4m floor]
    b.add_trip(RawTrip {
        feed,
        line_key: l_s3,
        id: TripId::new("t_sch_man").unwrap(),
        service_date: date,
        short_name: "38331".to_string(),
        headsign: "Mannheim Hbf".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_sch, st_ev(at(8, 0), 1, true, false)),
            (s_man_p9, st_ev(at(8, 15), 2, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: l_ice,
        id: TripId::new("t_man_str").unwrap(),
        service_date: date,
        short_name: "591".to_string(),
        headsign: "München Hbf".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_man_p4, st_ev(at(8, 25), 1, true, false)),
            (s_str_p15, st_ev(at(9, 5), 2, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: l_re14,
        id: TripId::new("t_str_bon").unwrap(),
        service_date: date,
        short_name: "17631".to_string(),
        headsign: "Bondorf".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_str_p2, st_ev(at(9, 16), 1, true, false)),
            (s_bon_p2, st_ev(at(9, 50), 2, false, true)),
        ],
    });

    // Reverse: BON (10:00, Gl.2) -> STR (10:35, Gl.2) | STR (10:50, Gl.9) -> MAN (11:30, Gl.2)
    // | MAN (11:45, Gl.1) -> SCH (12:00, Gl.1)
    b.add_trip(RawTrip {
        feed,
        line_key: l_re14,
        id: TripId::new("t_bon_str").unwrap(),
        service_date: date,
        short_name: "17632".to_string(),
        headsign: "Stuttgart Hbf".to_string(),
        direction_id: Some(1),
        block_id: None,
        stop_times: vec![
            (s_bon_p2, st_ev(at(10, 0), 1, true, false)),
            (s_str_p2, st_ev(at(10, 35), 2, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: l_ice,
        id: TripId::new("t_str_man").unwrap(),
        service_date: date,
        short_name: "592".to_string(),
        headsign: "Frankfurt(Main)Hbf".to_string(),
        direction_id: Some(1),
        block_id: None,
        stop_times: vec![
            (s_str_p9, st_ev(at(10, 50), 1, true, false)),
            (s_man_p2, st_ev(at(11, 30), 2, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: l_s3,
        id: TripId::new("t_man_sch").unwrap(),
        service_date: date,
        short_name: "38332".to_string(),
        headsign: "Schifferstadt".to_string(),
        direction_id: Some(1),
        block_id: None,
        stop_times: vec![
            (s_man_p1, st_ev(at(11, 45), 1, true, false)),
            (s_sch, st_ev(at(12, 0), 2, false, true)),
        ],
    });

    // Flügelzug split: RE14a (STR -> BON -> EUT -> FDS) splits with RE14b (STR -> BON -> EUT) at Eutingen.
    let t_split_a = TripId::new("t_re14a_split").unwrap();
    let t_split_b = TripId::new("t_re14b_split").unwrap();
    b.add_trip(RawTrip {
        feed,
        line_key: l_re14,
        id: t_split_a.clone(),
        service_date: date,
        short_name: "17699".to_string(),
        headsign: "Freudenstadt".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_str_p2, st_ev(at(13, 0), 1, true, false)),
            (s_bon_p2, st_ev(at(13, 30), 2, true, true)),
            (s_eut, st_ev(at(13, 45), 3, true, true)),
            (s_f, st_ev(at(14, 15), 4, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: l_re14,
        id: t_split_b.clone(),
        service_date: date,
        short_name: "17697".to_string(),
        headsign: "Rottweil".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_str_p2, st_ev(at(13, 0), 1, true, false)),
            (s_bon_p2, st_ev(at(13, 30), 2, true, true)),
            (s_eut, st_ev(at(13, 45), 3, false, true)),
        ],
    });
    b.add_coupling(RawCoupling {
        kind: CouplingKind::Split,
        at_stop: s_eut,
        trip_a: t_split_a,
        trip_b: t_split_b,
        service_date: date,
    });

    let tt = b.build().unwrap();
    let stops = vec![
        ("sch", s_sch),
        ("man", s_man_p9),
        ("str", s_str_p15),
        ("bon", s_bon_p2),
        ("fds", s_f),
    ];
    (tt, stops)
}

fn build_corridor_forecast(tt: &Timetable) -> InMemoryForecastSource {
    let mut src = InMemoryForecastSource::new(ForecastSnapshotMeta {
        availability: ForecastAvailability::Available,
        generated_at: Some(EpochSec::new(at(7, 50))),
        bundle_sha256: Some("boarding-test".to_string()),
        copula_nu: StudentNu::new(4.5).unwrap(),
    });
    let ov = RtOverlay::empty();
    let view = TimetableRtView::new(tt, &ov);
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    for tid in [
        "t_sch_man",
        "t_man_str",
        "t_str_bon",
        "t_bon_str",
        "t_str_man",
        "t_man_sch",
        "t_re14a_split",
        "t_re14b_split",
    ] {
        let tidx = tt.trip_idx(&TripId::new(tid).unwrap(), date).unwrap();
        let juid = view.trip_meta(tidx.0).unwrap().journey_uid;
        let sts = tt.stop_times_of_trip(tidx);
        for st in sts {
            // Give MAN->STR (t_man_str) realistic mid-range delay probability mass (5-10 min)
            // so the 11m transfer at Stuttgart falls between baseline walk (~7m) and
            // guided walk (~3m), making guided_catch_prob visibly exceed baseline catch_prob.
            let fc = if tid == "t_man_str" {
                let mut pmf = [0.0f32; NUM_DELAY_BINS];
                pmf[0] = 0.25; // 0 min
                pmf[4] = 0.20; // 3.5 - 5.0 min
                pmf[5] = 0.25; // 5.0 - 7.0 min
                pmf[6] = 0.20; // 7.0 - 10.0 min
                pmf[8] = 0.10; // 15.0 - 20.0 min
                StopEventForecast::from_factor_vec_with_stats(
                    0.0,
                    0.10,
                    0.10,
                    4.8,
                    4.8,
                    6.8,
                    12.0,
                    16.5,
                    19.0,
                    pmf,
                    None,
                    FactorVec::zero(),
                )
            } else {
                stop_forecast(0.0, 0.02, 0.5, 4.0)
            };
            src.insert(juid.clone(), st.seq, fc);
        }
    }
    src
}

fn cluster_key(tt: &Timetable, stop_idx: u32) -> String {
    let ov = RtOverlay::empty();
    let view = TimetableRtView::new(tt, &ov);
    view.cluster_of_stop(stop_idx).unwrap().canonical_key()
}

#[tokio::test]
async fn schifferstadt_mannheim_stuttgart_bondorf_e2e_and_guided_catch_prob() {
    let (tt, stops) = build_corridor_timetable();
    let (pl_cfg, extras) = load_repo_extras();
    let transfer_cfg = load_repo_transfer_times();
    let fc_src = build_corridor_forecast(&tt);

    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        config: ServeConfig {
            allow_no_forecast: true,
            ..ServeConfig::default()
        },
        ..HarnessOpts::default()
    })
    .await;
    h.state.world.install_timetable(Arc::new(tt.clone()));
    h.state.world.set_transfer_times(transfer_cfg);
    h.state
        .world
        .set_platform_layouts_with_extras(pl_cfg, extras);
    h.clock.set(at(7, 55));
    install_forecast(&h.state, fc_src);

    let sch = stops.iter().find(|s| s.0 == "sch").unwrap().1;
    let bon = stops.iter().find(|s| s.0 == "bon").unwrap().1;
    let c_sch = cluster_key(&tt, sch);
    let c_bon = cluster_key(&tt, bon);

    // 1. Forward: Schifferstadt -> Mannheim -> Stuttgart -> Bondorf
    let r_fwd = h
        .get(&format!(
            "/api/route?from={c_sch}&to={c_bon}&min_dep={}&max_dep={}&mode=flex",
            at(7, 50),
            at(8, 10)
        ))
        .await;
    assert_eq!(r_fwd.status, 200, "{}", r_fwd.body);
    let j_fwd = r_fwd.json();
    let it_fwd = &j_fwd["itineraries"][0];
    let legs_fwd = it_fwd["legs"].as_array().unwrap();
    assert_eq!(
        legs_fwd.len(),
        3,
        "expected 3 legs SCH->MAN->STR->BON: {it_fwd}"
    );

    // Leg 0: SCH -> MAN (S-Bahn Gl.9 -> Gl.4) -> middle
    let sug0 = &legs_fwd[0]["boarding_suggestion"];
    assert_eq!(
        sug0["bucket"], "middle",
        "SCH->MAN must suggest middle: {it_fwd}"
    );
    assert!(sug0["estimated_savings_m"].as_u64().unwrap() >= 50);
    assert!(sug0["estimated_savings_sec"].as_u64().unwrap() >= 45);
    assert!(sug0["confidence"].as_f64().unwrap() >= 0.55);
    assert!(!sug0["rationale"].as_str().unwrap().is_empty());

    // Leg 1: MAN -> STR (ICE Gl.15 [437 m] -> Gl.2) -> front with large Kopfbahnhof savings
    let sug1 = &legs_fwd[1]["boarding_suggestion"];
    assert_eq!(
        sug1["bucket"], "front",
        "MAN->STR must suggest front: {sug1}"
    );
    assert!(
        sug1["estimated_savings_m"].as_u64().unwrap() >= 300,
        "expected >=300m savings at Stuttgart Kopfbahnhof: {sug1}"
    );
    assert!(
        sug1["estimated_savings_sec"].as_u64().unwrap() >= 240,
        "expected >=240s savings at Stuttgart Kopfbahnhof: {sug1}"
    );

    // Transfer node 1 (Stuttgart): distinct baseline `catch_prob` vs `guided_catch_prob`
    let tn_str = &it_fwd["transfer_nodes"][1];
    assert_eq!(tn_str["boarding_suggestion"]["bucket"], "front");
    let baseline_catch = tn_str["catch_prob"].as_f64().unwrap();
    let guided_catch = tn_str["guided_catch_prob"].as_f64().unwrap();
    assert!(
        guided_catch > baseline_catch,
        "expected guided_catch_prob ({guided_catch}) > baseline catch_prob ({baseline_catch})"
    );

    // 2. With user `hub_walks` override on Stuttgart, `guided_catch_prob` MUST be suppressed (`None`).
    let str_override_key = tn_str["override_key"].as_str().unwrap().replace(' ', "%20");
    let r_ovr = h
        .get(&format!(
            "/api/route?from={c_sch}&to={c_bon}&min_dep={}&max_dep={}&mode=flex&hub_walks={str_override_key}=4",
            at(7, 50),
            at(8, 10)
        ))
        .await;
    assert_eq!(r_ovr.status, 200, "{}", r_ovr.body);
    let j_ovr = r_ovr.json();
    let tn_ovr = &j_ovr["itineraries"][0]["transfer_nodes"][1];
    assert_eq!(tn_ovr["is_user_override"], true);
    assert!(
        tn_ovr["guided_catch_prob"].is_null(),
        "guided_catch_prob must be None when is_user_override==true, got {tn_ovr}"
    );

    // 3. Reverse: Bondorf -> Stuttgart -> Mannheim -> Schifferstadt
    let r_rev = h
        .get(&format!(
            "/api/route?from={c_bon}&to={c_sch}&min_dep={}&max_dep={}&mode=flex",
            at(9, 50),
            at(10, 10)
        ))
        .await;
    assert_eq!(r_rev.status, 200, "{}", r_rev.body);
    let j_rev = r_rev.json();
    let legs_rev = j_rev["itineraries"][0]["legs"].as_array().unwrap();
    assert_eq!(legs_rev.len(), 3, "expected 3 legs BON->STR->MAN->SCH");
    assert_eq!(
        legs_rev[0]["boarding_suggestion"]["bucket"], "front",
        "BON->STR must suggest front at Stuttgart Kopfbahnhof: {}",
        legs_rev[0]
    );
    assert_eq!(
        legs_rev[1]["boarding_suggestion"]["bucket"], "middle",
        "STR->MAN must suggest middle at Mannheim: {}",
        legs_rev[1]
    );

    h.stop().await;
}

#[tokio::test]
async fn abstains_on_low_savings_canceled_and_expired_valid_until() {
    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("delfi").unwrap(),
            OpenLicense::CcBySa4,
            None,
            "bc".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let mk_stop =
        |b: &mut TimetableBuilder, id: &str, name: &str, lat: f64, lon: f64, plat: &str| {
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
                platform_code: Some(plat.to_string()),
                global_ref: Some(id.to_string()),
            })
            .unwrap()
        };
    let s_a = mk_stop(&mut b, "de:08000:1:0:1", "Alpha", 49.0, 8.0, "1");
    let s_short = mk_stop(&mut b, "de:08000:2:0:1", "ShortStop", 49.1, 8.1, "1");
    let s_exp = mk_stop(&mut b, "de:08000:3:0:1", "ExpiredStop", 49.2, 8.2, "1");
    let s_z = mk_stop(&mut b, "de:08000:4:0:1", "Zulu", 49.3, 8.3, "1");

    let op = OperatorUid::from_parts(
        &FeedId::new("delfi").unwrap(),
        &AgencyId::new("DB").unwrap(),
    )
    .unwrap();
    let line = b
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
        line_key: line,
        id: TripId::new("t_short").unwrap(),
        service_date: date,
        short_name: "1001".to_string(),
        headsign: "ShortStop".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_a, st_ev(at(9, 0), 1, true, false)),
            (s_short, st_ev(at(9, 20), 2, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: line,
        id: TripId::new("t_exp").unwrap(),
        service_date: date,
        short_name: "1002".to_string(),
        headsign: "Zulu".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_a, st_ev(at(9, 0), 1, true, false)),
            (s_exp, st_ev(at(9, 30), 2, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: line,
        id: TripId::new("t_cancel").unwrap(),
        service_date: date,
        short_name: "1003".to_string(),
        headsign: "Zulu".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_a, st_ev(at(9, 0), 1, true, false)),
            (s_z, st_ev(at(9, 40), 2, false, true)),
        ],
    });
    let tt = b.build().unwrap();

    // Custom layout:
    // - ShortStop: length 40m (<50m threshold -> abstain)
    // - ExpiredStop: length 400m stub-end, but valid_until = "2026-01" (expired on 2026-12-22 -> abstain)
    // - Zulu: length 400m stub-end valid, used to verify cancellation abstention
    let pl_json = r#"{
        "version": "1.0",
        "stations": [
            {
                "ifopt_prefixes": ["de:08000:2"],
                "name": "ShortStop",
                "tracks": [{
                    "track": "1",
                    "length_m": 40.0,
                    "is_stub_end": true,
                    "buffer_stop_s_m": 0.0,
                    "portals": [{"s_m": 0.0, "kind": "ConcourseHead", "step_free": true, "weight": 1.0}]
                }]
            },
            {
                "ifopt_prefixes": ["de:08000:3"],
                "name": "ExpiredStop",
                "valid_until": "2026-01",
                "tracks": [{
                    "track": "1",
                    "length_m": 400.0,
                    "is_stub_end": true,
                    "buffer_stop_s_m": 0.0,
                    "portals": [{"s_m": 0.0, "kind": "ConcourseHead", "step_free": true, "weight": 1.0}]
                }]
            },
            {
                "ifopt_prefixes": ["de:08000:4"],
                "name": "Zulu",
                "tracks": [{
                    "track": "1",
                    "length_m": 400.0,
                    "is_stub_end": true,
                    "buffer_stop_s_m": 0.0,
                    "portals": [{"s_m": 0.0, "kind": "ConcourseHead", "step_free": true, "weight": 1.0}]
                }]
            }
        ]
    }"#;
    let pl_cfg = PlatformLayoutsConfig::from_json_str(pl_json).unwrap();

    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        config: ServeConfig {
            allow_no_forecast: true,
            ..ServeConfig::default()
        },
        ..HarnessOpts::default()
    })
    .await;
    h.state.world.install_timetable(Arc::new(tt.clone()));
    h.state.world.set_platform_layouts(pl_cfg);

    // 1. Short platform (< 50 m savings) -> abstains
    let r_short = h
        .get(&format!(
            "/api/route?from={}&to={}&min_dep={}&max_dep={}",
            cluster_key(&tt, s_a),
            cluster_key(&tt, s_short),
            at(8, 50),
            at(9, 10)
        ))
        .await;
    assert_eq!(r_short.status, 200);
    let leg_short = &r_short.json()["itineraries"][0]["legs"][0];
    assert!(
        leg_short["boarding_suggestion"].is_null(),
        "must abstain on <50m savings: {leg_short}"
    );

    // 2. Expired valid_until -> abstains
    let r_exp = h
        .get(&format!(
            "/api/route?from={}&to={}&min_dep={}&max_dep={}",
            cluster_key(&tt, s_a),
            cluster_key(&tt, s_exp),
            at(8, 50),
            at(9, 10)
        ))
        .await;
    assert_eq!(r_exp.status, 200);
    let leg_exp = &r_exp.json()["itineraries"][0]["legs"][0];
    assert!(
        leg_exp["boarding_suggestion"].is_null(),
        "must abstain on expired valid_until: {leg_exp}"
    );

    // 3. Before cancellation, Zulu returns `front`; after cancellation via GTFS-RT, abstains!
    let r_z_ok = h
        .get(&format!(
            "/api/route?from={}&to={}&min_dep={}&max_dep={}",
            cluster_key(&tt, s_a),
            cluster_key(&tt, s_z),
            at(8, 50),
            at(9, 10)
        ))
        .await;
    assert_eq!(
        r_z_ok.json()["itineraries"][0]["legs"][0]["boarding_suggestion"]["bucket"],
        "front"
    );

    let cancel_pb = FeedMessage {
        header: FeedHeader {
            gtfs_realtime_version: "2.0".to_string(),
            incrementality: None,
            timestamp: Some(u64::try_from(at(8, 55)).unwrap()),
        },
        entity: vec![FeedEntity {
            id: "c1".to_string(),
            is_deleted: None,
            trip_update: Some(TripUpdate {
                trip: TripDescriptor {
                    trip_id: Some("t_cancel".to_string()),
                    route_id: None,
                    start_time: None,
                    start_date: Some("20261222".to_string()),
                    schedule_relationship: Some(3),
                },
                stop_time_update: Vec::new(),
                timestamp: Some(u64::try_from(at(8, 55)).unwrap()),
                delay: None,
            }),
        }],
    }
    .encode_to_vec();
    let rt_path = h.dir.path().join("cancel.pb");
    std::fs::write(&rt_path, cancel_pb).unwrap();
    let src: Arc<dyn RtFrameSource> = Arc::new(FileRtSource::new(&rt_path));
    refresh_once(&h.state, &src).await.unwrap();

    let r_z_can = h
        .get(&format!(
            "/api/route?from={}&to={}&min_dep={}&max_dep={}",
            cluster_key(&tt, s_a),
            cluster_key(&tt, s_z),
            at(8, 50),
            at(9, 10)
        ))
        .await;
    let leg_can = &r_z_can.json()["itineraries"][0]["legs"][0];
    assert_eq!(leg_can["live_canceled"], true);
    assert!(
        leg_can["boarding_suggestion"].is_null(),
        "must abstain on canceled leg: {leg_can}"
    );
    h.stop().await;
}

#[tokio::test]
async fn fluegelzug_split_emits_portion_warning_without_fabricated_bucket() {
    let (tt, stops) = build_corridor_timetable();
    let (pl_cfg, extras) = load_repo_extras();

    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        config: ServeConfig {
            allow_no_forecast: true,
            ..ServeConfig::default()
        },
        ..HarnessOpts::default()
    })
    .await;
    h.state.world.install_timetable(Arc::new(tt.clone()));
    h.state
        .world
        .set_platform_layouts_with_extras(pl_cfg, extras);

    let str_s = stops.iter().find(|s| s.0 == "str").unwrap().1;
    let fds_s = stops.iter().find(|s| s.0 == "fds").unwrap().1;
    let r = h
        .get(&format!(
            "/api/route?from={}&to={}&min_dep={}&max_dep={}",
            cluster_key(&tt, str_s),
            cluster_key(&tt, fds_s),
            at(12, 50),
            at(13, 10)
        ))
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    let j = r.json();
    let leg = &j["itineraries"][0]["legs"][0];
    assert!(
        leg["boarding_suggestion"].is_null(),
        "unknown-order Flügelzug split must NOT fabricate bucket: {leg}"
    );
    let warn = leg["portion_warning"]
        .as_str()
        .expect("expected portion_warning on split segment");
    assert!(
        warn.contains("Train splits at Eutingen im Gäu") && warn.contains("Freudenstadt"),
        "unexpected portion_warning: {warn}"
    );
    h.stop().await;
}

#[tokio::test]
async fn admin_reload_reloads_updated_platform_layouts_and_rejects_invalid_explicit() {
    let fixtures =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/synthetic");
    let dir = TempDir::new("reload-pl");
    let pl_path = dir.path().join("platform_layouts.json");
    std::fs::write(
        &pl_path,
        r#"{"version":"1.0","stations":[{"ifopt_prefixes":["de:08111:6115"],"name":"Stuttgart Hbf","tracks":[{"track":"1","length_m":300.0,"is_stub_end":true,"buffer_stop_s_m":0.0}]}]}"#,
    )
    .unwrap();

    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        config: ServeConfig {
            allow_no_forecast: true,
            platform_layouts_path: Some(pl_path.clone()),
            ..ServeConfig::default()
        },
        reload_source: Some(rtr_serve::ReloadSource {
            gtfs_dir: fixtures,
            service_dates: vec![NaiveDate::from_ymd_opt(2026, 12, 22).unwrap()],
        }),
        ..HarnessOpts::default()
    })
    .await;

    let r1 = http(h.admin, "POST", "/admin/reload", None, &[]).await;
    assert_eq!(r1.status, 200, "{}", r1.body);
    assert_eq!(
        h.state.world.platform_layouts().unwrap().stations().len(),
        1
    );

    // Update platform_layouts.json on disk and reload -> 2 stations now loaded.
    std::fs::write(
        &pl_path,
        r#"{"version":"1.1","stations":[{"ifopt_prefixes":["de:08111:6115"],"name":"Stuttgart Hbf","tracks":[{"track":"1","length_m":300.0,"is_stub_end":true,"buffer_stop_s_m":0.0}]},{"ifopt_prefixes":["de:08222:2417"],"name":"Mannheim Hbf","tracks":[{"track":"4","length_m":400.0,"is_stub_end":false}]}]}"#,
    )
    .unwrap();
    let r2 = http(h.admin, "POST", "/admin/reload", None, &[]).await;
    assert_eq!(r2.status, 200, "{}", r2.body);
    assert_eq!(
        h.state.world.platform_layouts().unwrap().stations().len(),
        2
    );

    // Corrupt explicit file -> POST /admin/reload must fail cleanly (500).
    std::fs::write(
        &pl_path,
        r#"{"stations":[{"name":"Bad","tracks":[{"track":"1","length_m":-5.0}]}]}"#,
    )
    .unwrap();
    let r3 = http(h.admin, "POST", "/admin/reload", None, &[]).await;
    assert_eq!(r3.status, 500, "{}", r3.body);
    assert_eq!(
        h.state.world.platform_layouts().unwrap().stations().len(),
        2,
        "invalid explicit platform_layouts.json must leave prior layouts intact"
    );
    h.stop().await;

    // Failed GTFS ingest must leave pre-existing transfer_times and platform_layouts untouched.
    let bad_gtfs_dir = dir.path().join("missing_gtfs");
    std::fs::create_dir_all(&bad_gtfs_dir).unwrap();
    let pl_atomic = dir.path().join("atomic_pl.json");
    let tt_atomic = dir.path().join("atomic_tt.json");
    std::fs::write(
        &pl_atomic,
        r#"{"version":"2.0","stations":[{"ifopt_prefixes":["de:08111:6115"],"name":"Stuttgart Hbf","tracks":[{"track":"1","length_m":300.0,"is_stub_end":true,"buffer_stop_s_m":0.0}]},{"ifopt_prefixes":["de:08222:2417"],"name":"Mannheim Hbf","tracks":[{"track":"4","length_m":400.0}]}]}"#,
    )
    .unwrap();
    std::fs::write(
        &tt_atomic,
        r#"{"hubs":{"mannheim hbf":{"same_zone_min":7,"same_zone_floor_min":4},"stuttgart hbf":{"same_zone_min":8,"same_zone_floor_min":5}}}"#,
    )
    .unwrap();
    let init_pl_cfg: PlatformLayoutsConfig = serde_json::from_str(
        r#"{"version":"1.0","stations":[{"ifopt_prefixes":["de:08111:6115"],"name":"Stuttgart Hbf","tracks":[{"track":"1","length_m":300.0,"is_stub_end":true,"buffer_stop_s_m":0.0}]}]}"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("atomic_tt_init.json"),
        r#"{"hubs":{"berlin hbf":{"same_zone_min":6,"same_zone_floor_min":3}}}"#,
    )
    .unwrap();
    let init_tt_cfg = parse_transfer_times_json(&dir.path().join("atomic_tt_init.json")).unwrap();
    let h_bad = Harness::start(HarnessOpts {
        load_timetable: false,
        config: ServeConfig {
            allow_no_forecast: true,
            platform_layouts_path: Some(pl_atomic),
            transfer_times_path: Some(tt_atomic),
            ..ServeConfig::default()
        },
        reload_source: Some(rtr_serve::ReloadSource {
            gtfs_dir: bad_gtfs_dir,
            service_dates: vec![NaiveDate::from_ymd_opt(2026, 12, 22).unwrap()],
        }),
        ..HarnessOpts::default()
    })
    .await;
    h_bad.state.world.set_transfer_times(init_tt_cfg);
    h_bad.state.world.set_platform_layouts(init_pl_cfg);

    let r_bad = http(h_bad.admin, "POST", "/admin/reload", None, &[]).await;
    assert_eq!(r_bad.status, 500, "{}", r_bad.body);
    assert_eq!(
        h_bad.state.world.transfer_times_hubs(),
        1,
        "failed GTFS ingest must not overwrite prior transfer_times"
    );
    assert_eq!(
        h_bad
            .state
            .world
            .platform_layouts()
            .unwrap()
            .stations()
            .len(),
        1,
        "failed GTFS ingest must not overwrite prior platform_layouts"
    );
    h_bad.stop().await;
}

#[tokio::test]
async fn openboards_gated_payload_drives_boarding_suggestion_without_leaking_to_open_overlay() {
    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("delfi").unwrap(),
            OpenLicense::CcBySa4,
            None,
            "de".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    // Static stops lack platform_code; live OpenBoards gated IFOPT will supply `de:08111:6115:0:15`.
    let s_man = b
        .add_stop(RawStop {
            feed,
            id: StopId::new("man_generic").unwrap(),
            name: "Mannheim Hbf".to_string(),
            lat: 49.4793,
            lon: 8.4689,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: Some("8000244".to_string()),
        })
        .unwrap();
    let s_str = b
        .add_stop(RawStop {
            feed,
            id: StopId::new("str_generic").unwrap(),
            name: "Hauptbahnhof".to_string(),
            lat: 48.7834,
            lon: 9.1802,
            kind: LocationKind::Platform,
            parent_id: None,
            tz,
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: Some("8000096".to_string()),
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
            id: RouteId::new("ice").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op),
            agency_name: None,
            short_name: "ICE 591".to_string(),
            long_name: "ICE 591".to_string(),
            route_type: 101,
            service_class: "ICE".to_string(),
            is_long_distance: true,
        })
        .unwrap();
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    let tid = TripId::new("t_ob_ice").unwrap();
    b.add_trip(RawTrip {
        feed,
        line_key: l_ice,
        id: tid.clone(),
        service_date: date,
        short_name: "591".to_string(),
        headsign: "München Hbf".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_man, st_ev(at(8, 25), 1, true, false)),
            (s_str, st_ev(at(9, 5), 2, false, true)),
        ],
    });
    let tt = b.build().unwrap();
    let tidx = tt.trip_idx(&tid, date).unwrap();
    let (pl_cfg, extras) = load_repo_extras();

    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        config: ServeConfig {
            allow_no_forecast: true,
            rt_openboards_enabled: true,
            ..ServeConfig::default()
        },
        ..HarnessOpts::default()
    })
    .await;
    h.state.world.install_timetable(Arc::new(tt.clone()));
    h.state
        .world
        .set_platform_layouts_with_extras(pl_cfg, extras);
    h.state.world.set_rt_openboards_enabled(true);

    // Publish commercial-gated OpenBoards overlay with IFOPT + coupling_hints + vehicle_sequence_available.
    let mut ob_ov = RtOverlay::empty();
    ob_ov.snapshot_ts = Some(EpochSec::new(at(8, 20)));
    ob_ov.set_trip(
        tidx,
        TripRt {
            state: RealtimeState::Scheduled,
            update_ts: Some(EpochSec::new(at(8, 20))),
            track_overrides: vec![(1, "15".to_string())],
            dep_track_overrides: Vec::new(),
            arr_track_overrides: Vec::new(),
            platform_ifopt_overrides: vec![(1, "de:08111:6115:0:15".to_string())],
            coupling_hints: vec![RtCouplingHint {
                kind: RtCouplingKind::TravelsWith,
                at_pos: 0,
                partner_category: "ICE".to_string(),
                partner_number: Some("593".to_string()),
                partner_line: None,
                partner_dest_eva: Some("8000096".to_string()),
                separation_eva: None,
                matched_partner_trip: None,
            }],
            vehicle_sequence_available: Some(true),
            ..TripRt::NO_DATA
        },
    );
    ob_ov.feed_meta.push(FeedRtMeta {
        feed_id: FeedId::new("openboards").unwrap(),
        feed_idx: None,
        feed_timestamp: Some(EpochSec::new(at(8, 20))),
        last_fetched_ts: EpochSec::new(at(8, 20)),
        last_entity_change_ts: EpochSec::new(at(8, 20)),
        payload_sha256: "ob-gated-sha".to_string(),
        entity_count: 1,
        matched_trips: 1,
        unmatched_entities: 0,
        added_trips: 0,
        cancelled_trips: 0,
        license_tag: Some(COMMERCIAL_GATED_TAG.to_string()),
    });
    let epoch = h.state.world.epoch();
    assert!(h.state.world.publish_gated_overlay(
        epoch,
        GatedPayload::new_commercial_gated(ob_ov),
        rtr_ingest::HealthCounters::new(900),
    ));

    // Open overlay (used by ML/WAL/Bronze) MUST remain completely clean.
    let open_ov = h.state.world.open_overlay();
    assert!(!open_ov.contains_commercial_gated());
    assert_eq!(open_ov.live_platform_ifopt_at(tidx, 1), None);
    assert!(open_ov.trip_rt(tidx).is_none());

    // Serving `/api/route` uses the live gated IFOPT (`de:08111:6115:0:15`, 437 m) and emits `front`.
    let r = h
        .get(&format!(
            "/api/route?from={}&to={}&min_dep={}&max_dep={}",
            cluster_key(&tt, s_man),
            cluster_key(&tt, s_str),
            at(8, 15),
            at(8, 35)
        ))
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    let leg = &r.json()["itineraries"][0]["legs"][0];
    assert_eq!(leg["arr_track"], "15");
    assert_eq!(leg["boarding_suggestion"]["bucket"], "front");
    assert!(
        leg["boarding_suggestion"]["estimated_savings_m"]
            .as_u64()
            .unwrap()
            >= 150,
        "got {leg}"
    );
    assert!(
        leg["boarding_suggestion"]["portion_note"]
            .as_str()
            .is_some_and(|n| n.contains("Coupled 2-unit")),
        "expected coupled 2-unit portion_note from gated TravelsWith hint: {leg}"
    );
    let _: JourneyUidV2 = rtr_core::JourneyUidV2::parse(
        r.json()["itineraries"][0]["transit_keys"][0]["journey_uid"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    h.stop().await;
}
