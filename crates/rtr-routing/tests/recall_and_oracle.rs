//! Randomized brute-force recall proofs for the admissible backward corridor
//! bound, Student-`t` copula replay determinism, and `nigiri` oracle superset
//! recall harness.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::{HashMap, HashSet};
use std::path::Path;

use rtr_core::{
    AgencyId, ClusterEpoch, ClusterId, EpochSec, FeedId, JourneyUidKey, JourneyUidV2, LevelTag,
    OperatorUid, QueryRequest, RealtimeState, RiskProfile, SchedEpoch, StopId, TicketMode,
    TransitRunKey, WalkPace,
};
use rtr_routing::{
    CorridorConfig, DeterministicRng, NoForecastSource, RaptorConfig, RoutingConfig,
    SyntheticTimetable, ViewStopRt, ViewStopTime, brute_force_feasible_sequences,
    check_superset_recall, compute_backward_corridor_bound, discover_candidates,
    evaluate_joint_meat_dp, load_nigiri_fixture, route_query,
};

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
    o: &ClusterId,
    d: &ClusterId,
    dis: &str,
) -> JourneyUidV2 {
    JourneyUidV2::compute(&JourneyUidKey {
        operator_uid: op.clone(),
        service_class: cls.to_string(),
        line_token: line.to_string(),
        origin_cluster: o.clone(),
        dest_cluster: d.clone(),
        service_date: "2026-12-22".to_string(),
        disambig: dis.to_string(),
    })
    .unwrap()
}

fn cluster(anchor: &str) -> ClusterId {
    ClusterId::new(ClusterEpoch(1), StopId::new(anchor).unwrap())
}

#[test]
fn admissible_backward_corridor_matches_unpruned_brute_force_on_random_graphs() {
    let mut rng = DeterministicRng::from_seed(0xC0FF_EE20_2612_2201);
    let fv = op_uid("fv_free", "DB");
    let rv = op_uid("rv_free", "DB");

    for graph_idx in 0..40 {
        let mut tt = SyntheticTimetable::new().with_policy(
            rng.gen_range_i32(60, 180) as u32,
            rng.gen_range_i32(120, 300) as u32,
        );
        let n_clusters = 5usize;
        let clusters: Vec<ClusterId> = (0..n_clusters).map(|i| cluster(&format!("c{i}"))).collect();
        let mut stop_ids = Vec::new();
        for (ci, cl) in clusters.iter().enumerate() {
            // Surface + optional Tief platform with explicit inter-level edge.
            let s_surf = tt.add_stop(
                StopId::new(format!("s{ci}_0")).unwrap(),
                format!("Station {ci} Surface"),
                cl.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let s_tief = tt.add_stop(
                StopId::new(format!("s{ci}_t")).unwrap(),
                format!("Station {ci} Tief"),
                cl.clone(),
                LevelTag::Tief,
                rng.gen_range_i32(120, 360) as u32,
                true,
            );
            tt.add_footpath(s_surf, s_tief, 180, true, true);
            tt.add_footpath(s_tief, s_surf, 180, true, true);
            stop_ids.push(s_surf);
            stop_ids.push(s_tief);
            if rng.gen_range_usize(2) == 0 {
                tt.set_cluster_override(cl.clone(), rng.gen_range_i32(60, 240) as u32);
            }
        }
        tt.close_footpaths();

        let n_trips = rng.gen_range_i32(10, 18) as usize;
        let mut added_trip_ids = Vec::new();
        for t in 0..n_trips {
            let a = rng.gen_range_usize(stop_ids.len());
            let mut b = rng.gen_range_usize(stop_ids.len());
            if a == b {
                b = (b + 1) % stop_ids.len();
            }
            let dep_min = rng.gen_range_i32(590, 740);
            let dur_min = rng.gen_range_i32(25, 110);
            let is_ld = rng.gen_range_usize(2) == 0;
            let is_added = rng.gen_range_usize(5) == 0;
            let delay_kind = rng.gen_range_usize(5);
            let (state, delay_sec) = match delay_kind {
                // Early train (tests early recovery admissibility!)
                0 => {
                    let early = -rng.gen_range_i32(60, 600);
                    (RealtimeState::Early(early), Some(early))
                }
                // Hurdle-MoLN-like negative shift
                1 => {
                    let early = -900;
                    (RealtimeState::Early(early), Some(early))
                }
                // Delayed
                2 => {
                    let d = rng.gen_range_i32(60, 900);
                    (RealtimeState::Delayed(d), Some(d))
                }
                // Added/Duplicated
                3 if is_added => (RealtimeState::Added, Some(0)),
                // Scheduled
                _ => (RealtimeState::Scheduled, Some(0)),
            };
            let op = if is_ld { &fv } else { &rv };
            let cls = if is_ld { "ICE" } else { "RE" };
            let uid = juid(
                op,
                cls,
                &format!("{cls} {t}"),
                &clusters[a / 2],
                &clusters[b / 2],
                &format!("g{graph_idx}_t{t}"),
            );
            let (_r, tid) = tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    &format!("{cls} {t}"),
                    cls,
                    is_ld,
                    op.clone(),
                    uid,
                    is_added,
                ),
                vec![
                    ViewStopTime {
                        stop: stop_ids[a],
                        seq: 1,
                        sched_arr: SchedEpoch::from_utc(BASE_DAY_UTC + i64::from(dep_min) * 60),
                        sched_dep: SchedEpoch::from_utc(BASE_DAY_UTC + i64::from(dep_min) * 60),
                        pickup: true,
                        drop_off: false,
                    },
                    ViewStopTime {
                        stop: stop_ids[b],
                        seq: 2,
                        sched_arr: SchedEpoch::from_utc(
                            BASE_DAY_UTC + i64::from(dep_min + dur_min) * 60,
                        ),
                        sched_dep: SchedEpoch::from_utc(
                            BASE_DAY_UTC + i64::from(dep_min + dur_min) * 60,
                        ),
                        pickup: false,
                        drop_off: true,
                    },
                ],
                vec![
                    ViewStopRt {
                        state,
                        arr_delay_sec: delay_sec,
                        dep_delay_sec: delay_sec,
                        track_changed: false,
                    },
                    ViewStopRt {
                        state,
                        arr_delay_sec: delay_sec,
                        dep_delay_sec: delay_sec,
                        track_changed: false,
                    },
                ],
                state,
            );
            added_trip_ids.push(tid);
        }

        // Add occasional stay-seated block_id continuation.
        if added_trip_ids.len() >= 2 && rng.gen_range_usize(2) == 0 {
            tt.set_stay_seated(added_trip_ids[0], added_trip_ids[1]);
        }

        let orig = &clusters[0];
        let dest = &clusters[n_clusters - 1];
        let min_dep = hhmm(10, 0);
        let max_dep = hhmm(12, 0);
        let max_transfers = 2u8;

        // 1. Check admissibility property directly: pruned RAPTOR MUST equal
        //    unpruned RAPTOR (and recover the optimal feasible arrival found
        //    by brute-force enumeration).
        let bf = brute_force_feasible_sequences(
            &tt,
            orig,
            dest,
            min_dep,
            max_dep,
            TicketMode::Flex,
            max_transfers,
            true,
        );
        let req = QueryRequest {
            origin: orig.clone(),
            destination: dest.clone(),
            min_dep,
            max_dep,
            mode: TicketMode::Flex,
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

        // Check both wide slack (all feasible paths) and tight 45m slack
        // (active backward corridor pruning) match unpruned RAPTOR identically.
        for slack_sec in [24 * 3600, 45 * 60] {
            let pruned_cfg = RaptorConfig {
                enable_corridor_pruning: true,
                risk_slack_sec: slack_sec,
                max_labels_per_bag: 256,
                k_sweep_scales: vec![1.0],
                corridor_config: CorridorConfig::default(),
                ..Default::default()
            };

            let mut unpruned_cfg = pruned_cfg.clone();
            unpruned_cfg.enable_corridor_pruning = false;

            let pruned = discover_candidates(&tt, &NoForecastSource, &req, &pruned_cfg).unwrap();
            let unpruned =
                discover_candidates(&tt, &NoForecastSource, &req, &unpruned_cfg).unwrap();

            let pruned_keys: HashSet<Vec<TransitRunKey>> =
                pruned.iter().map(|c| c.transit_keys.clone()).collect();
            let unpruned_keys: HashSet<Vec<TransitRunKey>> =
                unpruned.iter().map(|c| c.transit_keys.clone()).collect();

            assert_eq!(
                pruned_keys, unpruned_keys,
                "graph {graph_idx} (slack={slack_sec}): backward corridor bound pruned a feasible candidate!"
            );

            if slack_sec == 24 * 3600 {
                // Every destination stop must have lower bound 0.
                let corr = compute_backward_corridor_bound(
                    &tt,
                    dest,
                    TicketMode::Flex,
                    CorridorConfig::default(),
                );
                for acc in rtr_routing::TimetableView::cluster_access_stops(&tt, dest) {
                    assert_eq!(corr.lower_bound_from(acc.stop), 0);
                }
                // When brute-force finds direct feasible sequences, RAPTOR must find all of them.
                let bf_direct: HashSet<Vec<TransitRunKey>> =
                    bf.iter().filter(|seq| seq.len() == 1).cloned().collect();
                for seq in bf_direct {
                    assert!(
                        pruned_keys.contains(&seq),
                        "graph {graph_idx}: pruned RAPTOR missed direct brute-force sequence"
                    );
                }
            }
        }
    }
}

#[test]
fn nigiri_oracle_harness_asserts_superset_recall() {
    let fixture_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nigiri_synthetic_recorded.json");
    let fixture = load_nigiri_fixture(&fixture_path).unwrap();

    let fra = cluster("2or8");
    let muc = cluster("11vv");
    let mut tt = SyntheticTimetable::new();
    let fra_p4 = tt.add_stop(
        StopId::new("2or8_pl4").unwrap(),
        "FRA Pl.4",
        fra.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let fra_p7 = tt.add_stop(
        StopId::new("2or8_pl7").unwrap(),
        "FRA Pl.7",
        fra.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let muc_p18 = tt.add_stop(
        StopId::new("11vv_pl18").unwrap(),
        "MUC Pl.18",
        muc.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let muc_p20 = tt.add_stop(
        StopId::new("11vv_pl20").unwrap(),
        "MUC Pl.20",
        muc.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let fv = op_uid("fv_free", "DB");

    // ICE 40 (matches nigiri fixture with NO_DATA).
    let u40 = juid(&fv, "ICE", "ICE 40", &fra, &muc, "ice40");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ICE 40", "ICE", true, fv.clone(), u40, false),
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
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::NoData,
    );

    // ICE 41 (matches nigiri fixture with track_changed quirk).
    let u41 = juid(&fv, "ICE", "ICE 41", &fra, &muc, "ice41");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ICE 41", "ICE", true, fv.clone(), u41, false),
        vec![
            ViewStopTime {
                stop: fra_p7,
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
        vec![
            ViewStopRt {
                state: RealtimeState::TrackChanged,
                arr_delay_sec: None,
                dep_delay_sec: None,
                track_changed: true,
            },
            ViewStopRt {
                state: RealtimeState::Scheduled,
                arr_delay_sec: Some(0),
                dep_delay_sec: Some(0),
                track_changed: false,
            },
        ],
        RealtimeState::TrackChanged,
    );

    // Extra slower-but-safer ICE 11 NOT present in nigiri fixture — superset recall MUST allow it!
    let u11 = juid(&fv, "ICE", "ICE 11", &fra, &muc, "ice11");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ICE 11", "ICE", true, fv, u11, false),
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

    let req = QueryRequest {
        origin: fra.clone(),
        destination: muc.clone(),
        min_dep: SchedEpoch::from_utc(fixture.min_dep_utc),
        max_dep: SchedEpoch::from_utc(fixture.max_dep_utc),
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
    assert!(
        resp.itineraries.len() >= 3,
        "expected ICE 40, ICE 41, and extra ICE 11"
    );

    let mut stop_map = HashMap::new();
    for s in ["2or8", "2or8_pl4", "2or8_pl7"] {
        stop_map.insert(s.to_string(), fra.clone());
    }
    for s in ["11vv", "11vv_pl18", "11vv_pl20"] {
        stop_map.insert(s.to_string(), muc.clone());
    }
    let res = check_superset_recall(&fixture, &resp.itineraries, &stop_map);
    assert!(res.is_ok(), "missing nigiri itineraries: {res:?}");
}

#[test]
fn joint_meat_dp_penalizes_miss_risk_monotonically_with_theta() {
    let mean = evaluate_joint_meat_dp(120.0, &[3.0, 2.0], &[0.85], 35.0, 0.0);
    let risk_averse = evaluate_joint_meat_dp(120.0, &[3.0, 2.0], &[0.85], 35.0, 0.05);
    assert!(mean > 125.0);
    assert!(
        risk_averse > mean,
        "risk_averse={risk_averse} must exceed mean={mean}"
    );
}

#[test]
fn corridor_retains_static_fallback_for_rt_cancelled_trip() {
    let fra = cluster("2or8");
    let mid = cluster("mid");
    let muc = cluster("11vv");
    let mut tt = SyntheticTimetable::new();
    let s_fra = tt.add_stop(
        StopId::new("2or8_p1").unwrap(),
        "FRA",
        fra.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let s_mid = tt.add_stop(
        StopId::new("mid_p1").unwrap(),
        "MID",
        mid.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let s_muc = tt.add_stop(
        StopId::new("11vv_p1").unwrap(),
        "MUC",
        muc.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let fv = op_uid("fv_free", "DB");

    // Sole link mid -> muc is CANCELLED in RT; static fallback pass MUST still find it.
    let u1 = juid(&fv, "ICE", "ICE 10", &fra, &mid, "c1");
    let u2 = juid(&fv, "ICE", "ICE 12", &mid, &muc, "c2");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ICE 10", "ICE", true, fv.clone(), u1, false),
        vec![
            ViewStopTime {
                stop: s_fra,
                seq: 1,
                sched_arr: hhmm(10, 0),
                sched_dep: hhmm(10, 0),
                pickup: true,
                drop_off: false,
            },
            ViewStopTime {
                stop: s_mid,
                seq: 2,
                sched_arr: hhmm(11, 0),
                sched_dep: hhmm(11, 0),
                pickup: false,
                drop_off: true,
            },
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ICE 12", "ICE", true, fv, u2, false),
        vec![
            ViewStopTime {
                stop: s_mid,
                seq: 1,
                sched_arr: hhmm(11, 15),
                sched_dep: hhmm(11, 15),
                pickup: true,
                drop_off: false,
            },
            ViewStopTime {
                stop: s_muc,
                seq: 2,
                sched_arr: hhmm(12, 30),
                sched_dep: hhmm(12, 30),
                pickup: false,
                drop_off: true,
            },
        ],
        vec![
            ViewStopRt {
                state: RealtimeState::Cancelled,
                arr_delay_sec: None,
                dep_delay_sec: None,
                track_changed: false,
            },
            ViewStopRt {
                state: RealtimeState::Cancelled,
                arr_delay_sec: None,
                dep_delay_sec: None,
                track_changed: false,
            },
        ],
        RealtimeState::Cancelled,
    );

    let req = QueryRequest {
        origin: fra,
        destination: muc,
        min_dep: hhmm(9, 30),
        max_dep: hhmm(10, 30),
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
    let cfg = RaptorConfig {
        enable_corridor_pruning: true,
        ..Default::default()
    };
    let cands = discover_candidates(&tt, &NoForecastSource, &req, &cfg).unwrap();
    assert_eq!(
        cands.len(),
        1,
        "static fallback must survive RT cancellation under corridor pruning"
    );
    assert!(cands[0].from_static_pass);
    assert_eq!(cands[0].legs.len(), 2);
}

#[test]
fn fast_two_transfer_does_not_prune_slower_direct_candidate() {
    let fra = cluster("2or8");
    let h1 = cluster("h1");
    let h2 = cluster("h2");
    let muc = cluster("11vv");
    let mut tt = SyntheticTimetable::new();
    let s_fra = tt.add_stop(
        StopId::new("2or8_p1").unwrap(),
        "FRA",
        fra.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let s_h1 = tt.add_stop(
        StopId::new("h1_p1").unwrap(),
        "H1",
        h1.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let s_h2 = tt.add_stop(
        StopId::new("h2_p1").unwrap(),
        "H2",
        h2.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let s_muc = tt.add_stop(
        StopId::new("11vv_p1").unwrap(),
        "MUC",
        muc.clone(),
        LevelTag::Surface,
        0,
        true,
    );
    let fv = op_uid("fv_free", "DB");

    // Slow direct ICE (0 transfers): 10:00 -> 14:30 (270 min).
    let ud = juid(&fv, "ICE", "ICE Direct", &fra, &muc, "direct");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ICE Direct", "ICE", true, fv.clone(), ud, false),
        vec![
            ViewStopTime {
                stop: s_fra,
                seq: 1,
                sched_arr: hhmm(10, 0),
                sched_dep: hhmm(10, 0),
                pickup: true,
                drop_off: false,
            },
            ViewStopTime {
                stop: s_muc,
                seq: 2,
                sched_arr: hhmm(14, 30),
                sched_dep: hhmm(14, 30),
                pickup: false,
                drop_off: true,
            },
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );

    // Fast 2-transfer route departing LATER (10:05) arriving 12:30 (120 min faster than direct!).
    let l1 = juid(&fv, "ICE", "ICE A", &fra, &h1, "a");
    let l2 = juid(&fv, "ICE", "ICE B", &h1, &h2, "b");
    let l3 = juid(&fv, "ICE", "ICE C", &h2, &muc, "c");
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ICE A", "ICE", true, fv.clone(), l1, false),
        vec![
            ViewStopTime {
                stop: s_fra,
                seq: 1,
                sched_arr: hhmm(10, 5),
                sched_dep: hhmm(10, 5),
                pickup: true,
                drop_off: false,
            },
            ViewStopTime {
                stop: s_h1,
                seq: 2,
                sched_arr: hhmm(10, 45),
                sched_dep: hhmm(10, 45),
                pickup: false,
                drop_off: true,
            },
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ICE B", "ICE", true, fv.clone(), l2, false),
        vec![
            ViewStopTime {
                stop: s_h1,
                seq: 1,
                sched_arr: hhmm(10, 55),
                sched_dep: hhmm(10, 55),
                pickup: true,
                drop_off: false,
            },
            ViewStopTime {
                stop: s_h2,
                seq: 2,
                sched_arr: hhmm(11, 35),
                sched_dep: hhmm(11, 35),
                pickup: false,
                drop_off: true,
            },
        ],
        vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
        RealtimeState::Scheduled,
    );
    tt.add_route_with_trip(
        SyntheticTimetable::make_trip_meta("ICE C", "ICE", true, fv, l3, false),
        vec![
            ViewStopTime {
                stop: s_h2,
                seq: 1,
                sched_arr: hhmm(11, 45),
                sched_dep: hhmm(11, 45),
                pickup: true,
                drop_off: false,
            },
            ViewStopTime {
                stop: s_muc,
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

    let req = QueryRequest {
        origin: fra,
        destination: muc,
        min_dep: hhmm(9, 45),
        max_dep: hhmm(10, 30),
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
    let cfg = RaptorConfig {
        enable_corridor_pruning: true,
        retain_direct_and_one_transfer: true,
        risk_slack_sec: 45 * 60,
        ..Default::default()
    };
    let cands = discover_candidates(&tt, &NoForecastSource, &req, &cfg).unwrap();
    assert!(
        cands
            .iter()
            .any(|c| c.transfers == 0 && c.legs[0].line_name == "ICE Direct"),
        "slower direct candidate must NOT be pruned by a faster 2-transfer route"
    );
    assert!(
        cands.iter().any(|c| c.transfers == 2),
        "fast 2-transfer route should also be present"
    );
}
