#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;

use chrono::{DateTime, NaiveDate, TimeZone};
use prost::Message;
use rtr_core::{
    ClusterEpoch, DegradedReason, EpochSec, FeedId, LevelTag, OpenLicense, RealtimeState, RouteId,
    SchedEpoch, StopId, TripId, TzId,
};
use rtr_ingest::{
    FeedEntity, FeedHeader, FeedInput, FeedMessage, HealthCounters, IngestError, IngestOptions,
    StopTimeEvent, StopTimeUpdate, TripDescriptor, TripUpdate, decode_gtfs_rt_into_overlay,
    ingest_gtfs_feeds, ingest_gtfs_pair_from_dir, parse_levels_csv,
};
use rtr_timetable::{
    CouplingKind, FootpathKind, LocationKind, RawCoupling, RawInterLevelEdge, RawLine, RawStop,
    RawTransfer, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
};

fn synthetic_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/synthetic")
}

#[test]
fn synthetic_pair_loads_cliques_levels_and_overnight_dst() {
    let dir = synthetic_dir();
    let levels_text = std::fs::read_to_string(dir.join("levels.csv")).unwrap();
    let (levels, bad_levels) = parse_levels_csv(&levels_text);
    assert_eq!(bad_levels, 0);
    assert_eq!(levels.len(), 4);

    let date = NaiveDate::from_ymd_opt(2026, 3, 29).unwrap(); // 23h DST spring-forward day!
    let mut opts = IngestOptions::for_date(date);
    opts.extra_inter_level = levels;

    let (tt, report) = ingest_gtfs_pair_from_dir(&dir, &opts).unwrap();
    assert_eq!(report.bad_stop_rows, 0);
    assert_eq!(report.bad_stop_time_rows, 0);
    assert!(tt.n_trips() >= 9);

    // Cross-feed clique check from fixtures/synthetic/cross_feed_cliques.csv:
    // 2or8 <-> 1ok1 merged; d57m <-> 88lx merged; 2or8 <-> stutt NOT merged.
    let s_2or8 = tt.stop_idx_str("2or8").unwrap();
    let s_1ok1 = tt.stop_idx_str("1ok1").unwrap();
    let s_d57m = tt.stop_idx_str("d57m").unwrap();
    let s_88lx = tt.stop_idx_str("88lx").unwrap();
    let s_stutt = tt.stop_idx_str("stutt").unwrap();
    assert_eq!(tt.cluster_id_of(s_2or8), tt.cluster_id_of(s_1ok1));
    assert_eq!(tt.cluster_id_of(s_d57m), tt.cluster_id_of(s_88lx));
    assert_ne!(tt.cluster_id_of(s_2or8), tt.cluster_id_of(s_stutt));

    // Anchor is lowest immutable stop_id among parent stations: 1ok1 < 2or8, 88lx < d57m.
    assert_eq!(
        tt.cluster_id_of(s_2or8).unwrap().anchor_id().as_str(),
        "1ok1"
    );
    assert_eq!(
        tt.cluster_id_of(s_d57m).unwrap().anchor_id().as_str(),
        "88lx"
    );

    // Explicit vertical oben <-> tief edges exist with exact walk seconds and step_free flag.
    let ber_oben = tt.stop_idx_str("ber_oben").unwrap();
    let ber_tief = tt.stop_idx_str("ber_tief").unwrap();
    let edges = tt.inter_level_from(ber_oben);
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].to, ber_tief);
    assert_eq!(edges[0].from_level, LevelTag::Oben);
    assert_eq!(edges[0].to_level, LevelTag::Tief);
    assert_eq!(edges[0].walk_sec, 240);
    assert!(edges[0].step_free);

    // Overnight 24:15:00 on Europe/Berlin spring-forward day (2026-03-29):
    // local noon-12h anchor = 2026-03-28T22:00:00Z + 24h15m = 2026-03-29T22:15:00Z.
    let s1 = tt.trip_idx(&TripId::new("T_S1_OB").unwrap(), date).unwrap();
    let s1_times = tt.stop_times_of_trip(s1);
    let expected_2415 = DateTime::parse_from_rfc3339("2026-03-29T22:15:00Z")
        .unwrap()
        .timestamp();
    assert_eq!(s1_times[1].arr.get(), expected_2415);

    // Footpaths carry NO RT data (type has no RT fields).
    let fps = tt.footpaths_from(tt.stop_idx_str("2or8_p7").unwrap());
    assert!(
        fps.iter()
            .any(|f| f.to == tt.stop_idx_str("1ok1_tief").unwrap() && f.walk_sec == 180)
    );
}

#[test]
fn refuses_fv_only_unless_explicitly_overridden() {
    let dir = synthetic_dir();
    let fv = FeedInput::from_dir(
        FeedId::new("fv_free").unwrap(),
        OpenLicense::CcBy4,
        dir.join("fv_free"),
    );
    let date = NaiveDate::from_ymd_opt(2026, 6, 15).unwrap();
    let mut opts = IngestOptions::for_date(date);
    let err = ingest_gtfs_feeds(std::slice::from_ref(&fv), &opts).unwrap_err();
    assert!(matches!(err, IngestError::FvOnlyRejected));

    opts.allow_single_feed_override = true;
    let (tt, _) = ingest_gtfs_feeds(&[fv], &opts).unwrap();
    assert!(tt.n_trips() > 0);
}

#[test]
fn cluster_id_unchanged_when_renaming_or_adding_platform() {
    let build_with = |name: &str, extra_platform: bool, global_ref: Option<&str>| {
        let mut b = TimetableBuilder::new(ClusterEpoch(3), TransferPolicy::default());
        let f = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "aa".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/London").unwrap(); // non-Berlin TZ check
        let _p = b
            .add_stop(RawStop {
                feed: f,
                id: StopId::new("parent_20").unwrap(),
                name: name.to_string(),
                lat: 51.5308,
                lon: -0.1238,
                kind: LocationKind::Station,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: global_ref.map(str::to_string),
            })
            .unwrap();
        let _c1 = b
            .add_stop(RawStop {
                feed: f,
                id: StopId::new("plat_b").unwrap(),
                name: "Old Platform Name".into(),
                lat: 51.5309,
                lon: -0.1239,
                kind: LocationKind::Platform,
                parent_id: Some(StopId::new("parent_20").unwrap()),
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("1".into()),
                global_ref: None,
            })
            .unwrap();
        if extra_platform {
            let _c2 = b
                .add_stop(RawStop {
                    feed: f,
                    id: StopId::new("plat_00_new").unwrap(),
                    name: "AAA Brand New Platform".into(),
                    lat: 51.53085,
                    lon: -0.12385,
                    kind: LocationKind::Platform,
                    parent_id: Some(StopId::new("parent_20").unwrap()),
                    tz,
                    level: LevelTag::Surface,
                    platform_code: Some("0".into()),
                    global_ref: None,
                })
                .unwrap();
        }
        b.build().unwrap()
    };

    let tt1 = build_with("King's Cross", false, None);
    let tt2 = build_with("AAA Renamed King's Cross", true, None);
    let id1 = tt1
        .cluster_id_of(tt1.stop_idx_str("plat_b").unwrap())
        .unwrap();
    let id2 = tt2
        .cluster_id_of(tt2.stop_idx_str("plat_b").unwrap())
        .unwrap();
    assert_eq!(id1, id2);
    assert_eq!(id1.epoch(), ClusterEpoch(3));
    assert_eq!(id1.anchor_id().as_str(), "parent_20");
    assert_eq!(
        tt1.stop_tz(tt1.stop_idx_str("plat_b").unwrap())
            .unwrap()
            .as_str(),
        "Europe/London"
    );

    // IFOPT/UIC global_ref anchor wins over lower stop_id.
    let tt3 = build_with("King's Cross", true, Some("uk:9100:KGX"));
    let id3 = tt3
        .cluster_id_of(tt3.stop_idx_str("plat_b").unwrap())
        .unwrap();
    assert_eq!(id3.anchor_id().as_str(), "parent_20");
}

#[test]
fn block_stay_seated_coupling_and_transitive_footpath_closure() {
    let mut b = TimetableBuilder::new(
        ClusterEpoch(1),
        TransferPolicy {
            same_stop_sec: 60,
            same_cluster_sec: 300,
            clique_radius_m: 10.0,
            ..TransferPolicy::default()
        },
    );
    let f = b
        .add_feed(
            FeedId::new("de").unwrap(),
            OpenLicense::CcBy4,
            None,
            "bb".into(),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let mk_stop = |b: &mut TimetableBuilder, id: &str, lat: f64, lon: f64| {
        b.add_stop(RawStop {
            feed: f,
            id: StopId::new(id).unwrap(),
            name: id.to_string(),
            lat,
            lon,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        })
        .unwrap()
    };
    let a = mk_stop(&mut b, "A", 50.0, 8.0);
    let mid = mk_stop(&mut b, "B", 50.1, 8.0);
    let c = mk_stop(&mut b, "C", 50.2, 8.0);
    // Transitive footpath closure: A->B (120s) + B->C (120s) beats direct A->C (900s).
    b.add_transfer(RawTransfer {
        from: a,
        to: mid,
        min_transfer_sec: 120,
    });
    b.add_transfer(RawTransfer {
        from: mid,
        to: c,
        min_transfer_sec: 120,
    });
    b.add_transfer(RawTransfer {
        from: a,
        to: c,
        min_transfer_sec: 900,
    });

    let line = b
        .add_line(RawLine {
            feed: f,
            id: RouteId::new("L1").unwrap(),
            agency: None,
            operator_uid: None,
            agency_name: None,
            short_name: "ICE 10".into(),
            long_name: String::new(),
            route_type: 101,
            service_class: "ICE".into(),
            is_long_distance: true,
        })
        .unwrap();
    let d = NaiveDate::from_ymd_opt(2026, 6, 1).unwrap();
    let st = |t: i64, seq: u32| StopTime {
        arr: SchedEpoch::from_utc(t),
        dep: SchedEpoch::from_utc(t),
        seq,
        pickup: true,
        drop_off: true,
    };
    b.add_trip(RawTrip {
        feed: f,
        line_key: line,
        id: TripId::new("T1").unwrap(),
        service_date: d,
        short_name: "ICE 10".into(),
        headsign: String::new(),
        direction_id: None,
        block_id: Some("BLK1".into()),
        stop_times: vec![(a, st(1000, 1)), (mid, st(2000, 2))],
    });
    b.add_trip(RawTrip {
        feed: f,
        line_key: line,
        id: TripId::new("T2").unwrap(),
        service_date: d,
        short_name: "ICE 10".into(),
        headsign: String::new(),
        direction_id: None,
        block_id: Some("BLK1".into()),
        stop_times: vec![(mid, st(2300, 1)), (c, st(3500, 2))],
    });
    b.add_trip(RawTrip {
        feed: f,
        line_key: line,
        id: TripId::new("T2_WING").unwrap(),
        service_date: d,
        short_name: "ICE 11".into(),
        headsign: String::new(),
        direction_id: None,
        block_id: None,
        stop_times: vec![(mid, st(2360, 1)), (c, st(3600, 2))],
    });
    b.add_coupling(RawCoupling {
        kind: CouplingKind::Split,
        at_stop: mid,
        trip_a: TripId::new("T2").unwrap(),
        trip_b: TripId::new("T2_WING").unwrap(),
        service_date: d,
    });
    b.add_inter_level_edge(RawInterLevelEdge {
        from: a,
        to: mid,
        walk_sec: 150,
        step_free: false,
    });

    let tt = b.build().unwrap();
    let t1 = tt.trip_idx(&TripId::new("T1").unwrap(), d).unwrap();
    let t2 = tt.trip_idx(&TripId::new("T2").unwrap(), d).unwrap();
    assert_eq!(tt.stay_seated_next(t1), Some(t2));
    assert_eq!(tt.stay_seated_prev(t2), Some(t1));
    assert_eq!(tt.couplings_of(t2).count(), 1);

    let fp_ac = tt
        .footpaths_from(tt.stop_idx_str("A").unwrap())
        .iter()
        .find(|fp| fp.to == tt.stop_idx_str("C").unwrap())
        .unwrap();
    assert_eq!(fp_ac.walk_sec, 240);
    assert_eq!(fp_ac.kind, FootpathKind::Closure);
}

#[test]
fn gtfs_rt_preserves_sched_epoch_matches_added_and_health_restart_invariant() {
    let dir = synthetic_dir();
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    let opts = IngestOptions::for_date(date);
    let (tt, _) = ingest_gtfs_pair_from_dir(&dir, &opts).unwrap();

    let ece20 = tt.trip_idx(&TripId::new("T_ECE20").unwrap(), date).unwrap();
    let ece20_sched_dep = tt.stop_time(ece20, 0).unwrap().dep;
    let re70 = tt
        .trip_idx(&TripId::new("T_RE70_1020").unwrap(), date)
        .unwrap();
    let re70_sched_arr = tt.stop_time(re70, 1).unwrap().arr;

    // ECE 20 @ 10:20 +2m (120s delay); RE70 @ 10:20 +5m (300s delay); ADDED trip.
    let feed = FeedMessage {
        header: FeedHeader {
            gtfs_realtime_version: "2.0".to_string(),
            incrementality: Some(0),
            timestamp: Some(ece20_sched_dep.get() as u64),
        },
        entity: vec![
            FeedEntity {
                id: "e1".into(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some("T_ECE20".into()),
                        start_time: None,
                        start_date: Some("20261222".into()),
                        schedule_relationship: Some(0),
                        route_id: Some("R_ECE20".into()),
                    },
                    stop_time_update: vec![StopTimeUpdate {
                        stop_sequence: Some(1),
                        arrival: Some(StopTimeEvent {
                            delay: Some(120),
                            time: None,
                            uncertainty: None,
                        }),
                        departure: Some(StopTimeEvent {
                            delay: Some(120),
                            time: None,
                            uncertainty: Some(30),
                        }),
                        stop_id: Some("2or8_p7".into()),
                        schedule_relationship: Some(0),
                    }],
                    timestamp: None,
                    delay: None,
                }),
            },
            FeedEntity {
                id: "e2".into(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some("T_RE70_1020".into()),
                        start_time: None,
                        start_date: Some("20261222".into()),
                        schedule_relationship: Some(0),
                        route_id: Some("R_RE70".into()),
                    },
                    stop_time_update: vec![StopTimeUpdate {
                        stop_sequence: Some(2),
                        arrival: Some(StopTimeEvent {
                            delay: Some(300),
                            time: None,
                            uncertainty: None,
                        }),
                        departure: Some(StopTimeEvent {
                            delay: Some(300),
                            time: None,
                            uncertainty: None,
                        }),
                        stop_id: Some("stutt_rv".into()),
                        schedule_relationship: Some(0),
                    }],
                    timestamp: None,
                    delay: None,
                }),
            },
            FeedEntity {
                id: "e_added".into(),
                is_deleted: None,
                trip_update: Some(TripUpdate {
                    trip: TripDescriptor {
                        trip_id: Some("ADDED_99".into()),
                        start_time: Some("10:20:00".into()),
                        start_date: Some("20261222".into()),
                        schedule_relationship: Some(1), // ADDED
                        route_id: Some("ECE 20".into()),
                    },
                    stop_time_update: vec![
                        StopTimeUpdate {
                            stop_sequence: Some(1),
                            arrival: None,
                            departure: Some(StopTimeEvent {
                                delay: None,
                                time: Some(ece20_sched_dep.get()),
                                uncertainty: None,
                            }),
                            stop_id: Some("2or8_p7".into()),
                            schedule_relationship: Some(0),
                        },
                        StopTimeUpdate {
                            stop_sequence: Some(2),
                            arrival: Some(StopTimeEvent {
                                delay: None,
                                time: Some(ece20_sched_dep.get() + 10_800),
                                uncertainty: None,
                            }),
                            departure: None,
                            stop_id: Some("basel_p8".into()),
                            schedule_relationship: Some(0),
                        },
                    ],
                    timestamp: None,
                    delay: None,
                }),
            },
        ],
    };
    let pb = feed.encode_to_vec();
    let fid = FeedId::new("delfi_rt").unwrap();
    let mut hc1 = HealthCounters::new(900);

    // At t = ece20_sched_dep (10:20): both ECE 20 and RE70 have unpassed delayed stops.
    let ov1 = decode_gtfs_rt_into_overlay(
        &pb,
        fid.clone(),
        ece20_sched_dep.as_epoch(),
        &tt,
        &mut hc1,
        1,
    )
    .unwrap();
    // SchedEpoch is NEVER overwritten; RtEpoch is computed separately.
    assert_eq!(tt.stop_time(ece20, 0).unwrap().dep, ece20_sched_dep);
    assert_eq!(ov1.dep_delay_sec(ece20, 0), Some(120));
    assert_eq!(
        ov1.rt_dep(&tt, ece20, 0),
        ece20_sched_dep.apply_delay_sec(120)
    );
    assert_eq!(ov1.trip_state(ece20), RealtimeState::Delayed(120));

    // Unseen trip explicitly reports NoData.
    let ice40 = tt.trip_idx(&TripId::new("T_ICE40").unwrap(), date).unwrap();
    assert_eq!(ov1.trip_state(ice40), RealtimeState::NoData);

    // ADDED trip was stored in overlay and matched by dynamic signature to ECE 20.
    assert_eq!(ov1.added_trips.len(), 1);
    assert_eq!(ov1.added_trips[0].state, RealtimeState::Added);
    assert_eq!(ov1.added_trips[0].matched_static, Some(ece20));

    // Health-counter restart invariance (plan §7 fixture 6):
    // Process A ran since 10:20 (accumulated both delayed trips), now it is 12:00
    // (ECE 20 has passed; only RE70 is still active).
    // Process B restarts fresh at 12:00 with the exact same overlay.
    let later = EpochSec::new(re70_sched_arr.get() - 60);
    hc1.update_from_overlay(&tt, &ov1, later);
    let mut hc_restarted = HealthCounters::new(900);
    let _ =
        decode_gtfs_rt_into_overlay(&pb, fid.clone(), later, &tt, &mut hc_restarted, 1).unwrap();
    assert_eq!(hc1.active_delayed_trips(), 1);
    assert_eq!(hc_restarted.active_delayed_trips(), 1); // Invariant to restart time!
    assert_eq!(hc1.cumulative_delayed_today(), 2);

    // Refetching identical bytes later does NOT advance last_entity_change_ts.
    let way_later = EpochSec::new(later.get() + 1200);
    hc_restarted.record_feed_payload(fid.clone(), &pb, way_later, 3);
    assert_eq!(
        hc_restarted.snapshot(way_later).degraded_reason,
        DegradedReason::RtFrozen
    );
}

#[test]
fn fuzz_style_malformed_inputs_never_panic() {
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    let opts = IngestOptions::for_date(date);
    let fv_id = FeedId::new("fv_free").unwrap();
    let rv_id = FeedId::new("rv_free").unwrap();

    // 1. Truncated / garbage zip bytes.
    for junk in [&[][..], b"PK\x03\x04", b"not a zip at all", &[0xFFu8; 128]] {
        let f1 = FeedInput::from_zip_bytes(fv_id.clone(), OpenLicense::CcBy4, junk.to_vec());
        let f2 = FeedInput::from_zip_bytes(rv_id.clone(), OpenLicense::CcBy4, junk.to_vec());
        assert!(ingest_gtfs_feeds(&[f1, f2], &opts).is_err());
    }

    // 2. Malformed CSV rows: NaN coords, out-of-range coords, invalid times, short rows.
    let tmp = std::env::temp_dir().join(format!("rtr_ingest_fuzz_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let fv_dir = tmp.join("fv_free");
    let rv_dir = tmp.join("rv_free");
    std::fs::create_dir_all(&fv_dir).unwrap();
    std::fs::create_dir_all(&rv_dir).unwrap();
    for d in [&fv_dir, &rv_dir] {
        std::fs::write(
            d.join("agency.txt"),
            "agency_id,agency_timezone\nDB,Europe/Berlin\n",
        )
        .unwrap();
        std::fs::write(
            d.join("calendar.txt"),
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nD,1,1,1,1,1,1,1,20260101,20261231\nBAD,notdate\n",
        )
        .unwrap();
        std::fs::write(
            d.join("stops.txt"),
            "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\nOK1,Ok,50.0,8.0,0,\nOK2,Ok2,50.1,8.1,0,\nNAN1,Bad,NaN,8.0,0,\nINF1,Bad,inf,8.0,0,\nOOR1,Bad,99.0,8.0,0,\nSHORT\n",
        )
        .unwrap();
        std::fs::write(
            d.join("routes.txt"),
            "route_id,agency_id,route_short_name,route_type\nR1,DB,RE1,106\n,DB,BAD,106\n",
        )
        .unwrap();
        std::fs::write(
            d.join("trips.txt"),
            "route_id,service_id,trip_id\nR1,D,T1\nR1,D,T_BAD\nMISSING,D,T_SKIP\n",
        )
        .unwrap();
        std::fs::write(
            d.join("stop_times.txt"),
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\nT1,10:00:00,10:00:00,OK1,1\nT1,10:30:00,10:30:00,OK2,2\nT_BAD,99:99:99,bad,OK1,1\nT_BAD,10:00:00,10:00:00,NOPE,2\n",
        )
        .unwrap();
    }
    let (tt, report) = ingest_gtfs_pair_from_dir(&tmp, &opts).unwrap();
    assert_eq!(tt.n_stops(), 2);
    assert!(report.bad_stop_rows >= 4);
    assert!(report.bad_stop_time_rows >= 2);
    let _ = std::fs::remove_dir_all(&tmp);

    // 3. Corrupt GTFS-RT protobuf bytes never panic.
    let mut hc = HealthCounters::with_defaults();
    for bad in [&[][..], &[0xFF, 0xFF, 0xFF], &[0x0A, 0xFF, 0x01]] {
        let _ = decode_gtfs_rt_into_overlay(
            bad,
            FeedId::new("rt").unwrap(),
            EpochSec::new(1000),
            &tt,
            &mut hc,
            1,
        );
    }
}

#[test]
#[ignore = "requires RTR_GTFS_DIR pointing at real fv_free.zip + rv_free.zip"]
fn real_de_gtfs_loads_and_merges_known_pairs() {
    let Some(dir_str) = std::env::var_os("RTR_GTFS_DIR") else {
        eprintln!("skipping: RTR_GTFS_DIR not set");
        return;
    };
    let dir = PathBuf::from(dir_str);
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    let opts = IngestOptions::for_date(date);

    let t0 = std::time::Instant::now();
    let (tt, report) = ingest_gtfs_pair_from_dir(&dir, &opts).unwrap();
    let elapsed = t0.elapsed();

    let s_2or8 = tt.stop_idx_str("2or8").expect("2or8 present");
    let s_1ok1 = tt.stop_idx_str("1ok1").expect("1ok1 present");
    let s_d57m = tt.stop_idx_str("d57m").expect("d57m present");
    let s_88lx = tt.stop_idx_str("88lx").expect("88lx present");
    assert_eq!(tt.cluster_id_of(s_2or8), tt.cluster_id_of(s_1ok1));
    assert_eq!(tt.cluster_id_of(s_d57m), tt.cluster_id_of(s_88lx));

    let rss_mb = current_rss_mb();
    eprintln!(
        "real DE GTFS loaded in {:.2}s | rss={rss_mb:.1} MB | stops={} clusters={} lines={} routes={} trips={} bad_stops={} bad_st={}",
        elapsed.as_secs_f64(),
        tt.n_stops(),
        tt.clusters().len(),
        tt.lines().len(),
        tt.n_routes(),
        tt.n_trips(),
        report.bad_stop_rows,
        report.bad_stop_time_rows,
    );
    let _ = chrono::Utc.timestamp_opt(0, 0);
}

#[cfg(target_os = "macos")]
fn current_rss_mb() -> f64 {
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output();
    out.ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map_or(0.0, |kb| kb / 1024.0)
}

#[cfg(not(target_os = "macos"))]
fn current_rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_whitespace().nth(1)?.parse::<f64>().ok())
        .map_or(0.0, |pages| pages * 4096.0 / (1024.0 * 1024.0))
}
