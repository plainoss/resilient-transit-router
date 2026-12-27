//! Integration tests for mobile GPS endpoints (`/api/stations/nearby`,
//! `/api/departures`) and additive `lat`/`lon` fields on `/api/stations` and
//! `/api/trip`, bound strictly to ephemeral `127.0.0.1:0` listeners.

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
use rtr_core::{
    AgencyId, ClusterEpoch, EpochSec, FeedId, LevelTag, OpenLicense, OperatorUid, RealtimeState,
    RouteId, SchedEpoch, StopId, TripId, TzId,
};
use rtr_ingest::HealthCounters;
use rtr_serve::{FileRtSource, RtFrameSource, refresh_once};
use rtr_timetable::{
    FeedRtMeta, LocationKind, RawLine, RawStop, RawTrip, RtOverlay, StopEventRt, StopTime,
    Timetable, TimetableBuilder, TransferPolicy, TripRt, haversine_m,
};

fn mk_stop(
    b: &mut TimetableBuilder,
    feed: rtr_timetable::FeedIdx,
    tz: &TzId,
    id: &str,
    name: &str,
    coords: (f64, f64),
    platform_code: Option<&str>,
) -> u32 {
    b.add_stop(RawStop {
        feed,
        id: StopId::new(id).unwrap(),
        name: name.to_string(),
        lat: coords.0,
        lon: coords.1,
        kind: LocationKind::Platform,
        parent_id: None,
        tz: tz.clone(),
        level: LevelTag::Surface,
        platform_code: platform_code.map(str::to_string),
        global_ref: None,
    })
    .unwrap()
}

fn st(arr: i64, dep: i64, seq: u32, pickup: bool, drop_off: bool) -> StopTime {
    StopTime {
        arr: SchedEpoch::from_utc(arr),
        dep: SchedEpoch::from_utc(dep),
        seq,
        pickup,
        drop_off,
    }
}

/// Builds a timetable tailored for nearby distance, tie-breaking, and limit clamping tests.
/// Reference origin: (50.0, 8.0).
fn build_nearby_test_timetable(extra_cluster_count: usize) -> Timetable {
    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("fv_free").unwrap(),
            OpenLicense::CcBySa4,
            Some("v1".to_string()),
            "cd".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let op = OperatorUid::from_parts(
        &FeedId::new("fv_free").unwrap(),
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

    // (~50m north), (~250m north), (~15km north), (~60km north), and unserved (~144m south, >150m from s50m)
    let s_50m = mk_stop(&mut b, feed, &tz, "s50m", "Near 50m", (50.00045, 8.0), None);
    let s_250m = mk_stop(
        &mut b,
        feed,
        &tz,
        "s250m",
        "Near 250m",
        (50.00225, 8.0),
        None,
    );
    let s_15km = mk_stop(&mut b, feed, &tz, "s15km", "Mid 15km", (50.135, 8.0), None);
    let s_60km = mk_stop(&mut b, feed, &tz, "s60km", "Far 60km", (50.54, 8.0), None);
    let _s_unserved = mk_stop(
        &mut b,
        feed,
        &tz,
        "s0dep",
        "Zero Departures",
        (49.9987, 8.0),
        None,
    );

    // Symmetric exact-distance tie-break pair at (50.0, 8.005) and (50.0, 7.995) (~357m).
    // Stop "tie_b" gets 1 trip; "tie_c" gets 3 trips; "tie_a" at (49.99679...) won't match exact,
    // so we test departure_count tie-break between exact symmetric east/west stops.
    let s_tie_low = mk_stop(&mut b, feed, &tz, "tie_low", "Tie Low", (50.0, 8.005), None);
    let s_tie_high = mk_stop(
        &mut b,
        feed,
        &tz,
        "tie_high",
        "Tie High",
        (50.0, 7.995),
        None,
    );

    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    let extra_stops: Vec<u32> = (0..extra_cluster_count)
        .map(|i| {
            let lat = 50.005 + (i as f64) * 0.0025; // ~278m steps
            let lon = 8.02 + ((i % 5) as f64) * 0.004;
            mk_stop(
                &mut b,
                feed,
                &tz,
                &format!("ex_{i:03}"),
                &format!("Extra {i}"),
                (lat, lon),
                None,
            )
        })
        .collect();

    let mut trip_seq = 0u32;
    let mut add_pair = |from: u32, to: u32, dep_min: i64| {
        trip_seq += 1;
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new(format!("t_{trip_seq}")).unwrap(),
            service_date: date,
            short_name: "RE 1".to_string(),
            headsign: "Dest".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (from, st(at(10, dep_min), at(10, dep_min), 1, true, false)),
                (
                    to,
                    st(at(11, dep_min + 10), at(11, dep_min + 10), 2, false, true),
                ),
            ],
        });
    };

    // Main chain across served distance stops (1 trip each)
    add_pair(s_50m, s_250m, 0);
    add_pair(s_250m, s_15km, 10);
    add_pair(s_15km, s_60km, 20);
    add_pair(s_60km, s_15km, 30);

    // tie_low gets 1 departure; tie_high gets 3 departures
    add_pair(s_tie_low, s_50m, 40);
    add_pair(s_tie_high, s_50m, 41);
    add_pair(s_tie_high, s_50m, 42);
    add_pair(s_tie_high, s_50m, 43);

    // Optional extra clusters inside 5km for limit=50 clamping test (spaced >200m apart so they don't merge)
    let mut prev = s_50m;
    for (i, &stop) in extra_stops.iter().enumerate() {
        add_pair(stop, prev, 50 + (i as i64));
        prev = stop;
    }

    b.build().unwrap()
}

/// Builds a timetable for `/api/departures` testing:
/// - Cluster "hub": platforms "hub_p1" (platform "7") and "hub_p2" (platform "2"), plus anchor
/// - Midpoint "mid", Terminus "term"
/// - Trips:
///   - `t_early_delayed`: scheduled 09:55 (before 10:00 from_ts), delayed +10m -> eff 10:05 (included!)
///   - `t_ontime`: scheduled 10:02, no RT -> dep_rt null, dep_delay_min null
///   - `t_terminus`: arrives at hub at 10:04 (final stop, must be excluded!)
///   - `t_no_pickup`: calls at hub at 10:06 with pickup=false (must be excluded!)
///   - `t_loop`: calls at hub_p1 at 10:15 (seq 1) AND hub_p2 at 10:35 (seq 3) -> deduplicated keeping seq 1!
///   - `t_canceled`: scheduled 10:10, canceled in RtOverlay -> live_canceled: true
fn build_departures_test_timetable() -> Timetable {
    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("fv_free").unwrap(),
            OpenLicense::CcBySa4,
            Some("v1".to_string()),
            "ef".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let op = OperatorUid::from_parts(
        &FeedId::new("fv_free").unwrap(),
        &AgencyId::new("DB").unwrap(),
    )
    .unwrap();

    // Two platforms 20m apart -> merged into one cluster
    let hub_p1 = mk_stop(
        &mut b,
        feed,
        &tz,
        "hub_p1",
        "Test Hbf",
        (52.525, 13.369),
        Some("7"),
    );
    let hub_p2 = mk_stop(
        &mut b,
        feed,
        &tz,
        "hub_p2",
        "Test Hbf",
        (52.5251, 13.3691),
        Some("2"),
    );
    let mid = mk_stop(
        &mut b,
        feed,
        &tz,
        "mid_1",
        "Berlin Südkreuz",
        (52.475, 13.365),
        Some("3"),
    );
    let term = mk_stop(
        &mut b,
        feed,
        &tz,
        "term_1",
        "München Hbf",
        (48.1402, 11.5583),
        Some("14"),
    );

    let ice_line = b
        .add_line(RawLine {
            feed,
            id: RouteId::new("ice100").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op.clone()),
            agency_name: None,
            short_name: "ICE 100".to_string(),
            long_name: "ICE 100".to_string(),
            route_type: 101,
            service_class: "ICE".to_string(),
            is_long_distance: true,
        })
        .unwrap();
    let re_line = b
        .add_line(RawLine {
            feed,
            id: RouteId::new("re5").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op),
            agency_name: None,
            short_name: "RE 5".to_string(),
            long_name: "RE 5".to_string(),
            route_type: 106,
            service_class: "RE".to_string(),
            is_long_distance: false,
        })
        .unwrap();
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();

    b.add_trip(RawTrip {
        feed,
        line_key: ice_line,
        id: TripId::new("t_early_delayed").unwrap(),
        service_date: date,
        short_name: "ICE 1001".to_string(),
        headsign: "München Hbf".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (hub_p1, st(at(9, 55), at(9, 55), 1, true, false)),
            (mid, st(at(10, 5), at(10, 7), 2, true, true)),
            (term, st(at(14, 0), at(14, 0), 3, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: re_line,
        id: TripId::new("t_ontime").unwrap(),
        service_date: date,
        short_name: "RE 5".to_string(),
        headsign: "Berlin Südkreuz".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (hub_p1, st(at(10, 2), at(10, 2), 1, true, false)),
            (mid, st(at(10, 12), at(10, 12), 2, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: re_line,
        id: TripId::new("t_terminus").unwrap(),
        service_date: date,
        short_name: "RE 5".to_string(),
        headsign: "Test Hbf".to_string(),
        direction_id: Some(1),
        block_id: None,
        stop_times: vec![
            (mid, st(at(9, 50), at(9, 50), 1, true, false)),
            (hub_p1, st(at(10, 4), at(10, 4), 2, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: ice_line,
        id: TripId::new("t_no_pickup").unwrap(),
        service_date: date,
        short_name: "ICE 1002".to_string(),
        headsign: "München Hbf".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (hub_p1, st(at(10, 6), at(10, 6), 1, false, true)),
            (term, st(at(14, 20), at(14, 20), 2, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: ice_line,
        id: TripId::new("t_canceled").unwrap(),
        service_date: date,
        short_name: "ICE 1003".to_string(),
        headsign: "München Hbf".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (hub_p2, st(at(10, 10), at(10, 10), 1, true, false)),
            (term, st(at(14, 30), at(14, 30), 2, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: re_line,
        id: TripId::new("t_loop").unwrap(),
        service_date: date,
        short_name: "RE 5".to_string(),
        headsign: "München Hbf".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (hub_p1, st(at(10, 15), at(10, 15), 1, true, false)),
            (mid, st(at(10, 25), at(10, 27), 2, true, true)),
            (hub_p2, st(at(10, 35), at(10, 35), 3, true, true)),
            (term, st(at(14, 50), at(14, 50), 4, false, true)),
        ],
    });

    b.build().unwrap()
}

#[tokio::test]
async fn unloaded_timetable_returns_503_for_mobile_endpoints() {
    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        ..HarnessOpts::default()
    })
    .await;

    assert_eq!(h.get("/api/stations?q=x").await.status, 503);
    assert_eq!(
        h.get("/api/stations/nearby?lat=50.1071&lon=8.6638")
            .await
            .status,
        503
    );
    assert_eq!(h.get("/api/departures?station=2or8").await.status, 503);
    h.stop().await;
}

#[tokio::test]
async fn nearby_validation_privacy_and_bounds() {
    let h = Harness::default().await;

    let bad_requests = [
        "/api/stations/nearby",
        "/api/stations/nearby?lat=50.1",
        "/api/stations/nearby?lon=8.6",
        "/api/stations/nearby?lat=&lon=8.6",
        "/api/stations/nearby?lat=50.1&lon=",
        "/api/stations/nearby?lat=abc&lon=8.6",
        "/api/stations/nearby?lat=50.1&lon=xyz",
        "/api/stations/nearby?lat=NaN&lon=8.6",
        "/api/stations/nearby?lat=50.1&lon=inf",
        "/api/stations/nearby?lat=50.1&lon=-inf",
        "/api/stations/nearby?lat=91.23456&lon=8.6",
        "/api/stations/nearby?lat=-90.001&lon=8.6",
        "/api/stations/nearby?lat=50.1&lon=180.001",
        "/api/stations/nearby?lat=50.1&lon=-181.98765",
        "/api/stations/nearby?lat=50.1&lon=8.6&radius_m=abc",
        "/api/stations/nearby?lat=50.1&lon=8.6&radius_m=-10",
        "/api/stations/nearby?lat=50.1&lon=8.6&radius_m=NaN",
        "/api/stations/nearby?lat=50.1&lon=8.6&radius_m=inf",
        "/api/stations/nearby?lat=50.1&lon=8.6&limit=abc",
        "/api/stations/nearby?lat=50.1&lon=8.6&limit=-1",
    ];
    for path in bad_requests {
        let r = h.get(path).await;
        assert_eq!(r.status, 400, "{path}: {}", r.body);
        assert_eq!(r.json()["error"], "invalid_query", "{path}: {}", r.body);
    }

    // Privacy invariant: user coordinates must never appear in error bodies.
    let leak_lat = h.get("/api/stations/nearby?lat=91.23456&lon=8.65432").await;
    assert_eq!(leak_lat.status, 400);
    assert!(!leak_lat.body.contains("91.23456"), "{}", leak_lat.body);
    assert!(!leak_lat.body.contains("8.65432"), "{}", leak_lat.body);

    let leak_lon = h.get("/api/stations/nearby?lat=50.1&lon=-181.98765").await;
    assert_eq!(leak_lon.status, 400);
    assert!(!leak_lon.body.contains("181.98765"), "{}", leak_lon.body);

    // Blank optional params default cleanly to radius_m=5000, limit=10.
    let ok = h
        .get("/api/stations/nearby?lat=50.1071&lon=8.6638&radius_m=&limit=")
        .await;
    assert_eq!(ok.status, 200, "{}", ok.body);
    assert_eq!(
        ok.headers.get("cache-control").map(String::as_str),
        Some("private, no-cache")
    );
    let arr = ok.json();
    let list = arr.as_array().unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0]["anchor_stop_id"], "2or8");
    assert_eq!(list[0]["id"], "e1:2or8");
    assert_eq!(list[0]["name"], "Frankfurt(Main)Hbf");
    assert!(list[0]["distance_m"].as_f64().unwrap() < 1.0);
    assert!(list[0]["departure_count"].as_u64().unwrap() >= 3);

    // No audit events or WAL writes generated by nearby query.
    assert_eq!(h.state.world.calib_wal_offset(), 0);
    h.stop().await;
}

#[tokio::test]
async fn nearby_clamping_sorting_and_zero_departure_exclusion() {
    let h = Harness::default().await;
    h.state
        .world
        .install_timetable(Arc::new(build_nearby_test_timetable(55)));

    // 1. radius_m=1 clamps up to 100m: includes s50m (~50m), excludes s250m (~250m) & s0dep (0 deps).
    let r_min = h
        .get("/api/stations/nearby?lat=50.0&lon=8.0&radius_m=1")
        .await;
    assert_eq!(r_min.status, 200, "{}", r_min.body);
    let list_min = r_min.json();
    let arr_min = list_min.as_array().unwrap();
    assert_eq!(arr_min.len(), 1, "{}", r_min.body);
    assert_eq!(arr_min[0]["anchor_stop_id"], "s50m");
    let expected_d50 = haversine_m(50.0, 8.0, 50.00045, 8.0);
    assert!((arr_min[0]["distance_m"].as_f64().unwrap() - expected_d50).abs() < 1e-6);

    // 2. Sorting: s50m (~50m), s250m (~250m), then tie_high (~357m, 3 deps) before tie_low (~357m, 1 dep).
    let r_sort = h
        .get("/api/stations/nearby?lat=50.0&lon=8.0&radius_m=500&limit=10")
        .await;
    assert_eq!(r_sort.status, 200, "{}", r_sort.body);
    let arr_sort = r_sort.json();
    let items = arr_sort.as_array().unwrap();
    let anchors: Vec<&str> = items
        .iter()
        .map(|it| it["anchor_stop_id"].as_str().unwrap())
        .collect();
    assert_eq!(anchors, vec!["s50m", "s250m", "tie_high", "tie_low"]);

    // 3. radius_m=200000 clamps down to 50_000m: includes s15km (~15km), excludes s60km (~60km);
    //    limit=999 clamps down to 50.
    let r_max = h
        .get("/api/stations/nearby?lat=50.0&lon=8.0&radius_m=200000&limit=999")
        .await;
    assert_eq!(r_max.status, 200, "{}", r_max.body);
    let arr_max = r_max.json();
    let items_max = arr_max.as_array().unwrap();
    assert_eq!(items_max.len(), 50);
    assert!(
        items_max
            .iter()
            .all(|it| it["anchor_stop_id"] != "s60km" && it["anchor_stop_id"] != "s0dep")
    );

    // 4. limit=0 clamps up to 1.
    let r_lim0 = h
        .get("/api/stations/nearby?lat=50.0&lon=8.0&radius_m=50000&limit=0")
        .await;
    assert_eq!(r_lim0.status, 200);
    assert_eq!(r_lim0.json().as_array().unwrap().len(), 1);
    assert_eq!(r_lim0.json()[0]["anchor_stop_id"], "s50m");

    h.stop().await;
}

#[tokio::test]
async fn stations_and_trip_expose_optional_lat_lon_compatibly() {
    let h = Harness::default().await;

    // /api/stations includes lat/lon alongside existing canonical and SPA alias fields.
    let st = h.get("/api/stations?q=frank&limit=5").await;
    assert_eq!(st.status, 200, "{}", st.body);
    let sj = st.json();
    assert_eq!(sj[0]["anchor_stop_id"], "2or8");
    assert_eq!(sj[0]["id"], "e1:2or8");
    assert_eq!(sj[0]["gtfs_id"], "2or8");
    assert!((sj[0]["lat"].as_f64().unwrap() - 50.1071).abs() < 1e-6);
    assert!((sj[0]["lon"].as_f64().unwrap() - 8.6638).abs() < 1e-6);

    // /api/trip includes lat/lon on every TripStopInfo while keeping ETag 304 intact.
    let tr = h.get("/api/trip?trip_id=t_ice22&date=2026-12-22").await;
    assert_eq!(tr.status, 200, "{}", tr.body);
    let tj = tr.json();
    let stops = tj["stops"].as_array().unwrap();
    assert_eq!(stops.len(), 2);
    assert_eq!(stops[0]["station_id"], "2or8");
    assert!((stops[0]["lat"].as_f64().unwrap() - 50.1071).abs() < 1e-6);
    assert!((stops[0]["lon"].as_f64().unwrap() - 8.6638).abs() < 1e-6);
    assert_eq!(stops[1]["station_id"], "11vv");
    assert!((stops[1]["lat"].as_f64().unwrap() - 48.1402).abs() < 1e-6);
    assert!((stops[1]["lon"].as_f64().unwrap() - 11.5583).abs() < 1e-6);

    let etag = tr.headers.get("etag").unwrap().clone();
    let tr_304 = http(
        h.public,
        "GET",
        "/api/trip?trip_id=t_ice22&date=2026-12-22",
        None,
        &[("If-None-Match", &etag)],
    )
    .await;
    assert_eq!(tr_304.status, 304);

    h.stop().await;
}

#[tokio::test]
async fn departures_validation_clamping_filtering_dedup_and_honesty() {
    let h = Harness::default().await;
    let tt = Arc::new(build_departures_test_timetable());
    h.state.world.install_timetable(Arc::clone(&tt));
    h.clock.set(at(10, 0));

    // 1. Validation: 400 on missing/blank station or invalid numeric params; 404 on unknown station.
    for bad in [
        "/api/departures",
        "/api/departures?station=",
        "/api/departures?station=%20%20",
        "/api/departures?station=hub_p1&from_ts=abc",
        "/api/departures?station=hub_p1&window_min=abc",
        "/api/departures?station=hub_p1&window_min=-5",
        "/api/departures?station=hub_p1&limit=abc",
        "/api/departures?station=hub_p1&limit=-1",
    ] {
        let r = h.get(bad).await;
        assert_eq!(r.status, 400, "{bad}: {}", r.body);
    }
    assert_eq!(
        h.get("/api/departures?station=does_not_exist").await.status,
        404
    );

    // 2. Without live RT: dep_rt and dep_delay_min MUST be JSON null (never 0.0).
    let base_resp = h.get("/api/departures?station=hub_p1").await;
    assert_eq!(base_resp.status, 200, "{}", base_resp.body);
    assert_eq!(
        base_resp.headers.get("cache-control").map(String::as_str),
        Some("private, no-cache")
    );
    let bj = base_resp.json();
    assert_eq!(bj["station_name"], "Test Hbf");
    assert_eq!(bj["from_ts"], at(10, 0));
    assert_eq!(bj["window_min"], 90);
    assert!((bj["lat"].as_f64().unwrap() - 52.525).abs() < 1e-3);
    assert!((bj["lon"].as_f64().unwrap() - 13.369).abs() < 1e-3);

    let deps = bj["departures"].as_array().unwrap();
    // Without RT, t_early_delayed (09:55) is before 10:00; t_terminus and t_no_pickup are excluded;
    // t_loop appears once (seq 1, not seq 3). Remaining: t_ontime (10:02), t_canceled (10:10), t_loop (10:15).
    let ids: Vec<&str> = deps
        .iter()
        .map(|d| d["trip_id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["t_ontime", "t_canceled", "t_loop"]);

    // 2b. Querying a non-anchor child platform stop ID (`hub_p2`) must still expand to the full
    // cluster matching `station_id` (regression for Mannheim `79zt` / Pl. 2 transfer recovery).
    let child_resp = h.get("/api/departures?station=hub_p2").await;
    assert_eq!(child_resp.status, 200, "{}", child_resp.body);
    let cj = child_resp.json();
    assert_eq!(cj["station_id"], bj["station_id"]);
    let child_ids: Vec<&str> = cj["departures"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["trip_id"].as_str().unwrap())
        .collect();
    assert_eq!(child_ids, ids);

    // Verify null honesty + static platform + next-stop preview on t_ontime.
    assert!(deps[0]["dep_rt"].is_null(), "{}", deps[0]);
    assert!(deps[0]["dep_delay_min"].is_null(), "{}", deps[0]);
    assert_eq!(deps[0]["track"], "7");
    assert_eq!(deps[0]["track_changed"], false);
    assert_eq!(deps[0]["live_canceled"], false);
    assert_eq!(deps[0]["next_stop_id"], "mid_1");
    assert_eq!(deps[0]["next_stop_name"], "Berlin Südkreuz");
    assert!((deps[0]["next_stop_lat"].as_f64().unwrap() - 52.475).abs() < 1e-6);
    assert!((deps[0]["next_stop_lon"].as_f64().unwrap() - 13.365).abs() < 1e-6);
    assert_eq!(deps[0]["next_arr_sched"], at(10, 12));

    // Verify loop deduplication kept lowest pos (seq 1, stop_id hub_p1).
    assert_eq!(deps[2]["stop_id"], "hub_p1");
    assert_eq!(deps[2]["stop_seq"], 1);

    // 3. Window & limit clamping + `id` alias + cluster query (`e1:hub_p1` / name).
    let clamp_resp = h
        .get("/api/departures?id=Test%20Hbf&from_ts=&window_min=1&limit=0")
        .await;
    assert_eq!(clamp_resp.status, 200, "{}", clamp_resp.body);
    let cj = clamp_resp.json();
    assert_eq!(cj["window_min"], 5);
    assert_eq!(cj["departures"].as_array().unwrap().len(), 1);
    assert_eq!(cj["departures"][0]["trip_id"], "t_ontime");

    let max_win = h
        .get("/api/departures?station=e1:hub_p1&window_min=999&limit=500")
        .await;
    assert_eq!(max_win.status, 200);
    assert_eq!(max_win.json()["window_min"], 360);

    // 4. Live RT overlay: delayed trip enters window, track_changed + cancel surface, WAL untouched.
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    let tid_early = tt
        .trip_idx(&TripId::new("t_early_delayed").unwrap(), date)
        .unwrap();
    let tid_cancel = tt
        .trip_idx(&TripId::new("t_canceled").unwrap(), date)
        .unwrap();
    let tid_ontime = tt
        .trip_idx(&TripId::new("t_ontime").unwrap(), date)
        .unwrap();

    let mut overlay = RtOverlay::empty();
    overlay.generation = 1;
    overlay.snapshot_ts = Some(EpochSec::new(at(10, 0)));
    overlay.trips.insert(
        tid_early,
        TripRt {
            trip_delay_sec: Some(600), // 09:55 + 10m = 10:05
            state: RealtimeState::Delayed(600),
            stop_events: vec![StopEventRt {
                state: RealtimeState::Delayed(600),
                arr_delay_sec: Some(600),
                dep_delay_sec: Some(600),
                uncertainty_sec: None,
                track_changed: true,
            }],
            update_ts: Some(EpochSec::new(at(10, 0))),
            track_overrides: vec![(0, "9".to_string())],
            ..TripRt::default()
        },
    );
    overlay.trips.insert(
        tid_cancel,
        TripRt {
            state: RealtimeState::Cancelled,
            update_ts: Some(EpochSec::new(at(10, 0))),
            ..TripRt::default()
        },
    );
    overlay.trips.insert(
        tid_ontime,
        TripRt {
            trip_delay_sec: Some(0),
            state: RealtimeState::Scheduled,
            update_ts: Some(EpochSec::new(at(10, 0))),
            ..TripRt::default()
        },
    );
    overlay.feed_meta.push(FeedRtMeta {
        feed_id: FeedId::new("fv_free").unwrap(),
        feed_idx: None,
        feed_timestamp: Some(EpochSec::new(at(10, 0))),
        last_fetched_ts: EpochSec::new(at(10, 0)),
        last_entity_change_ts: EpochSec::new(at(10, 0)),
        payload_sha256: "test".to_string(),
        entity_count: 3,
        matched_trips: 3,
        unmatched_entities: 0,
        added_trips: 0,
        cancelled_trips: 1,
        license_tag: None,
    });
    let epoch = h.state.world.epoch();
    assert!(
        h.state
            .world
            .publish_overlay(epoch, overlay, HealthCounters::new(120),)
    );

    let live_resp = h.get("/api/departures?station=Test%20Hbf").await;
    assert_eq!(live_resp.status, 200, "{}", live_resp.body);
    let lj = live_resp.json();
    let ldeps = lj["departures"].as_array().unwrap();
    let live_ids: Vec<&str> = ldeps
        .iter()
        .map(|d| d["trip_id"].as_str().unwrap())
        .collect();
    // Order by eff_dep: t_ontime (10:02), t_early_delayed (eff 10:05), t_canceled (10:10), t_loop (10:15).
    assert_eq!(
        live_ids,
        vec!["t_ontime", "t_early_delayed", "t_canceled", "t_loop"]
    );

    // t_ontime now has live 0s RT -> dep_rt == dep_sched, dep_delay_min == 0.0
    assert_eq!(ldeps[0]["dep_rt"], at(10, 2));
    assert_eq!(ldeps[0]["dep_delay_min"], 0.0);

    // t_early_delayed -> dep_sched 09:55, dep_rt 10:05, dep_delay_min 10.0, track "9", track_changed true
    assert_eq!(ldeps[1]["dep_sched"], at(9, 55));
    assert_eq!(ldeps[1]["dep_rt"], at(10, 5));
    assert_eq!(ldeps[1]["dep_delay_min"], 10.0);
    assert_eq!(ldeps[1]["track"], "9");
    assert_eq!(ldeps[1]["track_changed"], true);
    assert_eq!(ldeps[1]["live_canceled"], false);

    // t_canceled -> live_canceled true, dep_rt null, dep_delay_min null
    assert_eq!(ldeps[2]["live_canceled"], true);
    assert!(ldeps[2]["dep_rt"].is_null());
    assert!(ldeps[2]["dep_delay_min"].is_null());

    // t_loop still has no RT -> dep_rt null, dep_delay_min null
    assert!(ldeps[3]["dep_rt"].is_null());
    assert!(ldeps[3]["dep_delay_min"].is_null());

    // Confirm GTFS-RT refresh helper works cleanly alongside /api/departures too.
    let rt_path = h.dir.path().join("rt.pb");
    std::fs::write(&rt_path, rt_frame("t_loop", 120, at(10, 1))).unwrap();
    let src: Arc<dyn RtFrameSource> = Arc::new(FileRtSource::new(&rt_path));
    h.clock.set(at(10, 1));
    refresh_once(&h.state, &src).await.unwrap();

    assert_eq!(h.state.world.calib_wal_offset(), 0);
    h.stop().await;
}
