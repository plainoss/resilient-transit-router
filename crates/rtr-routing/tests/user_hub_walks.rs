//! Per-request user transfer-walk overrides (`hub_walks`) at routing level.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use chrono::NaiveDate;
use rtr_core::{
    AgencyId, ClusterEpoch, FeedId, LevelTag, OpenLicense, OperatorUid, QueryRequest, RiskProfile,
    RouteId, SchedEpoch, StopId, TicketMode, TripId, TzId, WalkPace,
};
use rtr_routing::corridor::CorridorConfig;
use rtr_routing::{
    HubTransferRule, HubTransferRules, NoForecastSource, RaptorConfig, TimetableRtView,
    TimetableView, UserHubWalks, build_static_corridor_graph, compute_backward_corridor_bound,
    compute_backward_corridor_bound_with_static, discover_candidates, override_key_for_cluster,
};
use rtr_timetable::{
    LocationKind, RawLine, RawStop, RawTrip, RtOverlay, StopTime, Timetable, TimetableBuilder,
    TransferPolicy,
};

const T0: i64 = 1_766_390_400; // 2025-12-22T08:00:00Z (arbitrary service-day anchor)

struct Fx {
    tt: Timetable,
    o_clu: rtr_core::ClusterId,
    d_clu: rtr_core::ClusterId,
}

/// `Origin -> (trip A) -> Mannheim M1 ... M2 (same cluster) -> (trip B) -> Dest`.
/// Trip A arrives at M1 at `T0 + 600`, trip B departs M2 at `T0 + 600 + gap_sec`.
/// When `same_stop` the second trip departs from M1 itself.
fn fixture(gap_sec: i64, same_stop: bool) -> Fx {
    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("delfi").unwrap(),
            OpenLicense::CcBySa4,
            Some("v1".to_string()),
            "ab".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let mut stop = |id: &str, name: &str, lat: f64, lon: f64, parent: Option<&str>| {
        b.add_stop(RawStop {
            feed,
            id: StopId::new(id).unwrap(),
            name: name.to_string(),
            lat,
            lon,
            kind: LocationKind::Platform,
            parent_id: parent.map(|p| StopId::new(p).unwrap()),
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        })
        .unwrap()
    };
    let s_o = stop("o", "Origin Town", 49.30, 8.30, None);
    let m1 = stop("m1", "Mannheim, Hauptbahnhof", 49.4793, 8.4689, None);
    let m2 = stop("m2", "Mannheim, Hauptbahnhof", 49.4794, 8.4690, Some("m1"));
    let s_d = stop("d", "Dest Town", 48.50, 8.80, None);
    let op = OperatorUid::from_parts(
        &FeedId::new("delfi").unwrap(),
        &AgencyId::new("DB").unwrap(),
    )
    .unwrap();
    let line = b
        .add_line(RawLine {
            feed,
            id: RouteId::new("l1").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op),
            agency_name: None,
            short_name: "RE1".to_string(),
            long_name: "RE1".to_string(),
            route_type: 106,
            service_class: "RE".to_string(),
            is_long_distance: false,
        })
        .unwrap();
    let date = NaiveDate::from_ymd_opt(2025, 12, 22).unwrap();
    let ev = |t: i64, seq: u32, p: bool, d: bool| StopTime {
        arr: SchedEpoch::from_utc(t),
        dep: SchedEpoch::from_utc(t),
        seq,
        pickup: p,
        drop_off: d,
    };
    let arr_m = T0 + 600;
    let dep_m = arr_m + gap_sec;
    for (id, short, a, dep, c, arr) in [
        ("ta", "1", s_o, T0, m1, arr_m),
        (
            "tb",
            "2",
            if same_stop { m1 } else { m2 },
            dep_m,
            s_d,
            dep_m + 1200,
        ),
    ] {
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new(id).unwrap(),
            service_date: date,
            short_name: short.to_string(),
            headsign: "X".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![(a, ev(dep, 1, true, false)), (c, ev(arr, 2, false, true))],
        });
    }
    let tt = b.build().unwrap();
    let o_clu = tt
        .cluster_id_of(tt.stop_idx_str("o").unwrap())
        .unwrap()
        .clone();
    let d_clu = tt
        .cluster_id_of(tt.stop_idx_str("d").unwrap())
        .unwrap()
        .clone();
    Fx { tt, o_clu, d_clu }
}

fn hub_rules(tt: &Timetable) -> rtr_routing::CompiledHubTransfers {
    let mut rules = HubTransferRules::new();
    rules.insert(
        "mannheim hbf",
        HubTransferRule {
            same_zone_sec: 420,
            same_zone_floor_sec: 240,
            zone_same_sec: Default::default(),
            zone_pairs: Vec::new(),
            ..HubTransferRule::default()
        },
    );
    rules.compile_for(tt)
}

fn req(fx: &Fx) -> QueryRequest {
    QueryRequest {
        origin: fx.o_clu.clone(),
        destination: fx.d_clu.clone(),
        min_dep: SchedEpoch::from_utc(T0 - 600),
        max_dep: SchedEpoch::from_utc(T0 + 3600),
        mode: TicketMode::Flex,
        walk_pace: WalkPace::Normal,
        max_transfers: 2,
        risk: RiskProfile::Balanced,
        theta: 0.025,
        include_alternatives: true,
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
    }
}

fn cfg() -> RaptorConfig {
    RaptorConfig {
        k_sweep_scales: vec![1.0],
        static_k_sweep_scales: vec![1.0],
        enable_corridor_pruning: false,
        ..RaptorConfig::default()
    }
}

fn walks(
    tt: &Timetable,
    hubs: &rtr_routing::CompiledHubTransfers,
    key: &str,
    min: u32,
) -> UserHubWalks {
    UserHubWalks::resolve(tt, Some(hubs), &[(key.to_string(), min * 60)])
}

#[test]
fn transfer_infeasible_at_default_7m_becomes_feasible_with_3m_user_override() {
    let fx = fixture(300, true); // 5 min live gap at Mannheim, same stop
    let hubs = hub_rules(&fx.tt);
    let rt = RtOverlay::empty();
    let request = req(&fx);

    let base = TimetableRtView::new(&fx.tt, &rt).with_hub_transfers(Some(&hubs));
    assert!(
        discover_candidates(&base, &NoForecastSource, &request, &cfg())
            .unwrap()
            .is_empty(),
        "5 min gap must be infeasible with the default 7 min hub walk"
    );

    let w3 = walks(&fx.tt, &hubs, "mannheim hbf", 3);
    assert_eq!(w3.applied().get("mannheim hbf"), Some(&180));
    let view = TimetableRtView::new(&fx.tt, &rt)
        .with_hub_transfers(Some(&hubs))
        .with_user_hub_walks(Some(&w3));
    let cands = discover_candidates(&view, &NoForecastSource, &request, &cfg()).unwrap();
    assert_eq!(
        cands.len(),
        1,
        "3 min override makes the 5 min gap feasible"
    );
    let leg = &cands[0].legs[1];
    assert!(leg.is_user_override);
    assert_eq!(leg.base_transfer_walk_before_sec, 180);
    assert_eq!(leg.transfer_walk_before_sec, 180);
    assert_eq!(leg.default_transfer_walk_before_sec, 420);
    assert!(!cands[0].legs[0].is_user_override);

    // A larger override stays infeasible; an override on an unrelated key is ignored.
    let w6 = walks(&fx.tt, &hubs, "mannheim hbf", 6);
    let view6 = TimetableRtView::new(&fx.tt, &rt)
        .with_hub_transfers(Some(&hubs))
        .with_user_hub_walks(Some(&w6));
    assert!(
        discover_candidates(&view6, &NoForecastSource, &request, &cfg())
            .unwrap()
            .is_empty()
    );
    let other = walks(&fx.tt, &hubs, "no such hub", 3);
    assert!(other.is_empty());

    // Overrides never leak: a view built without them is unchanged afterwards.
    assert!(
        discover_candidates(&base, &NoForecastSource, &request, &cfg())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn override_resolves_hub_alias_stop_id_and_cluster_id_keys_and_pace_scales_once() {
    let fx = fixture(300, true);
    let hubs = hub_rules(&fx.tt);
    let m1 = fx.tt.stop_idx_str("m1").unwrap();
    let cl = fx.tt.cluster_of(m1).unwrap();
    let canon = override_key_for_cluster(&fx.tt, Some(&hubs), cl).unwrap();
    assert_eq!(canon, "mannheim hbf");
    for key in [
        "mannheim hbf",
        "Mannheim Hbf",
        "mannheim",
        "m2", // plain stop id of a cluster member
    ] {
        let w = UserHubWalks::resolve(&fx.tt, Some(&hubs), &[(key.to_string(), 180)]);
        assert_eq!(w.applied().get("mannheim hbf"), Some(&180), "key {key}");
    }
    let cid = fx.tt.cluster(cl).unwrap().id.canonical_key();
    let w = UserHubWalks::resolve(&fx.tt, Some(&hubs), &[(cid, 180)]);
    assert_eq!(w.applied().get("mannheim hbf"), Some(&180));
    // Non-hub clusters fall back to the anchor stop id as their key.
    let d_cl = fx.tt.cluster_of(fx.tt.stop_idx_str("d").unwrap()).unwrap();
    assert_eq!(
        override_key_for_cluster(&fx.tt, Some(&hubs), d_cl).as_deref(),
        Some("d")
    );

    // WalkPace scales the user's base walk exactly once (relaxed3 = +3 min).
    let rt = RtOverlay::empty();
    let w = walks(&fx.tt, &hubs, "mannheim hbf", 3);
    let view = TimetableRtView::new(&fx.tt, &rt)
        .with_hub_transfers(Some(&hubs))
        .with_user_hub_walks(Some(&w));
    let mut request = req(&fx);
    request.walk_pace = WalkPace::Relaxed3;
    assert!(
        discover_candidates(&view, &NoForecastSource, &request, &cfg())
            .unwrap()
            .is_empty()
    );
    let fx2 = fixture(420, true);
    let hubs2 = hub_rules(&fx2.tt);
    let w2 = walks(&fx2.tt, &hubs2, "mannheim hbf", 3);
    let view2 = TimetableRtView::new(&fx2.tt, &rt)
        .with_hub_transfers(Some(&hubs2))
        .with_user_hub_walks(Some(&w2));
    let mut request2 = req(&fx2);
    request2.walk_pace = WalkPace::Relaxed3;
    let c = discover_candidates(&view2, &NoForecastSource, &request2, &cfg()).unwrap();
    assert_eq!(c.len(), 1);
    assert_eq!(c[0].legs[1].base_transfer_walk_before_sec, 180);
    assert_eq!(c[0].legs[1].transfer_walk_before_sec, 360);
}

#[test]
fn cached_static_corridor_stays_admissible_with_lower_user_override() {
    let fx = fixture(300, false); // M1 -> M2 horizontal intra-cluster footpath
    let hubs = hub_rules(&fx.tt);
    let rt = RtOverlay::empty();
    let base = TimetableRtView::new(&fx.tt, &rt).with_hub_transfers(Some(&hubs));
    let static_g = build_static_corridor_graph(&base, TicketMode::Flex);
    let cfg_c = CorridorConfig::default();

    let w = walks(&fx.tt, &hubs, "mannheim hbf", 1); // 60 s << default 420 s
    let view = TimetableRtView::new(&fx.tt, &rt)
        .with_hub_transfers(Some(&hubs))
        .with_user_hub_walks(Some(&w));
    assert!(view.min_policy_transfer_sec() <= 60);

    let m1 = fx.tt.stop_idx_str("m1").unwrap().0;
    let cached_only =
        compute_backward_corridor_bound_with_static(&base, &static_g, &fx.d_clu, cfg_c);
    let layered = compute_backward_corridor_bound_with_static(&view, &static_g, &fx.d_clu, cfg_c);
    let exact = compute_backward_corridor_bound(&view, &fx.d_clu, TicketMode::Flex, cfg_c);
    // The override-aware layered bound never exceeds the exact override-aware relaxed bound
    // (admissible), and is strictly tighter-to-reality than the stale cached bound at M1.
    for s in 0..view.n_stops() as u32 {
        assert!(
            layered.lower_bound_from(s) <= exact.lower_bound_from(s),
            "stop {s}: layered {} > exact {}",
            layered.lower_bound_from(s),
            exact.lower_bound_from(s)
        );
    }
    eprintln!(
        "m1: cached={} layered={} exact={}",
        cached_only.lower_bound_from(m1),
        layered.lower_bound_from(m1),
        exact.lower_bound_from(m1)
    );
    assert!(layered.lower_bound_from(m1) < cached_only.lower_bound_from(m1));
}

#[test]
fn override_resolves_unique_non_rule_station_names_and_rejects_ambiguous_names() {
    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("delfi").unwrap(),
            OpenLicense::CcBySa4,
            Some("v1".to_string()),
            "cd".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let mut add = |id: &str, name: &str, lat: f64, lon: f64| {
        b.add_stop(RawStop {
            feed,
            id: StopId::new(id).unwrap(),
            name: name.into(),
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
    let s_erf = add("57p", "Erfurt Hbf", 50.972, 11.038);
    let s_ulm = add("zfr", "Ulm Hauptbahnhof", 48.399, 9.983);
    let s_neu1 = add("n1", "Neustadt", 49.350, 8.140);
    let s_neu2 = add("n2", "Neustadt", 52.500, 9.450);
    let s_neu_hbf = add("nhbf", "Neustadt Hbf", 53.000, 10.000);
    let line = b
        .add_line(RawLine {
            feed,
            id: RouteId::new("RE").unwrap(),
            agency: None,
            agency_name: None,
            operator_uid: None,
            short_name: "RE1".into(),
            long_name: "RE1".into(),
            route_type: 100,
            service_class: "RE".into(),
            is_long_distance: false,
        })
        .unwrap();
    b.add_trip(RawTrip {
        feed,
        line_key: line,
        id: TripId::new("t1").unwrap(),
        service_date: NaiveDate::from_ymd_opt(2025, 12, 22).unwrap(),
        short_name: "RE1".into(),
        headsign: "Ulm".into(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (
                s_erf,
                StopTime {
                    arr: SchedEpoch::from_utc(T0),
                    dep: SchedEpoch::from_utc(T0),
                    seq: 1,
                    pickup: true,
                    drop_off: true,
                },
            ),
            (
                s_ulm,
                StopTime {
                    arr: SchedEpoch::from_utc(T0 + 3600),
                    dep: SchedEpoch::from_utc(T0 + 3600),
                    seq: 2,
                    pickup: true,
                    drop_off: true,
                },
            ),
            (
                s_neu1,
                StopTime {
                    arr: SchedEpoch::from_utc(T0 + 7200),
                    dep: SchedEpoch::from_utc(T0 + 7200),
                    seq: 3,
                    pickup: true,
                    drop_off: true,
                },
            ),
            (
                s_neu2,
                StopTime {
                    arr: SchedEpoch::from_utc(T0 + 10800),
                    dep: SchedEpoch::from_utc(T0 + 10800),
                    seq: 4,
                    pickup: true,
                    drop_off: true,
                },
            ),
            (
                s_neu_hbf,
                StopTime {
                    arr: SchedEpoch::from_utc(T0 + 14400),
                    dep: SchedEpoch::from_utc(T0 + 14400),
                    seq: 5,
                    pickup: true,
                    drop_off: true,
                },
            ),
        ],
    });
    let tt = b.build().unwrap();
    // Empty hub transfer rules: neither Erfurt nor Ulm is in transfer_times.json.
    let hubs = HubTransferRules::new().compile_for(&tt);

    for (query, expected_anchor) in [
        ("erfurt hbf", "57p"),
        ("Erfurt", "57p"),
        ("ulm hauptbahnhof", "zfr"),
        ("ulm hbf", "zfr"),
        ("Ulm", "zfr"),
    ] {
        let w = UserHubWalks::resolve(&tt, Some(&hubs), &[(query.to_string(), 180)]);
        assert_eq!(
            w.applied().get(expected_anchor),
            Some(&180),
            "query {query}"
        );
    }
    // Ambiguous duplicate name ("Neustadt") must NOT fall through to "Neustadt Hbf",
    // while explicit "neustadt hbf" resolves cleanly and "nowhere" stays empty.
    assert!(UserHubWalks::resolve(&tt, Some(&hubs), &[("neustadt".into(), 180)]).is_empty());
    assert_eq!(
        UserHubWalks::resolve(&tt, Some(&hubs), &[("neustadt hbf".into(), 180)])
            .applied()
            .get("nhbf"),
        Some(&180)
    );
    assert!(UserHubWalks::resolve(&tt, Some(&hubs), &[("nowhere".into(), 180)]).is_empty());
}
