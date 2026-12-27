//! Property-based invariant tests for `rtr-ingest`:
//! - `prop_midnight_carryover_and_dst_anchoring`
//! - `prop_track_overrides_dep_arr_and_ifopt_isolation`

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use chrono::NaiveDate;
#[cfg(feature = "openboards")]
use chrono::TimeZone;
#[cfg(feature = "openboards")]
use chrono_tz::Europe::Berlin;
use proptest::prelude::*;
use rtr_core::TzId as CoreTzId;
#[cfg(feature = "openboards")]
use rtr_core::{
    ClusterEpoch, EpochSec, FeedId, GatedPayload, LevelTag, OpenLicense, RouteId, SchedEpoch,
    StopId, TripId, TzId,
};
#[cfg(feature = "openboards")]
use rtr_ingest::{
    BoardConfiguration, BoardDirection, BoardEntry, BoardResponse, HealthCounters,
    OpenBoardsFetchResult, StationCrosswalk, TieredStopResolver, TripMatcher,
    decode_openboards_into_overlay,
};
use rtr_ingest::{parse_tz, resolve_gtfs_timestamp, service_day_anchor_utc};
#[cfg(feature = "openboards")]
use rtr_timetable::{
    LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
};

fn fmt_gtfs_hms(sec: i64) -> String {
    let h = sec / 3600;
    let m = (sec % 3600) / 60;
    let s = sec % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

#[cfg(feature = "openboards")]
fn track_token_strategy() -> impl Strategy<Value = String> {
    prop_oneof![
        Just("4".to_string()),
        Just("5".to_string()),
        Just("5 A".to_string()),
        Just("12 D-F".to_string()),
        Just("101".to_string()),
        Just("de:07334:35001:4:2".to_string()),
        Just("ch:1:sloid:90:0:1".to_string()),
    ]
}

#[cfg(feature = "openboards")]
fn build_single_hub_timetable(date: NaiveDate) -> (rtr_timetable::Timetable, i64, i64) {
    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("fv_free").unwrap(),
            OpenLicense::CcBy4,
            None,
            "synthetic".into(),
        )
        .unwrap();
    let s0 = b
        .add_stop(RawStop {
            feed,
            id: StopId::new("8000105").unwrap(),
            name: "Frankfurt(Main)Hbf".into(),
            lat: 50.107145,
            lon: 8.663789,
            level: LevelTag::Surface,
            kind: LocationKind::Platform,
            parent_id: None,
            global_ref: None,
            platform_code: None,
            tz: TzId::new("Europe/Berlin").unwrap(),
        })
        .unwrap();
    let s1 = b
        .add_stop(RawStop {
            feed,
            id: StopId::new("8000284").unwrap(),
            name: "Nürnberg Hbf".into(),
            lat: 49.445615,
            lon: 11.082989,
            level: LevelTag::Surface,
            kind: LocationKind::Platform,
            parent_id: None,
            global_ref: None,
            platform_code: None,
            tz: TzId::new("Europe/Berlin").unwrap(),
        })
        .unwrap();
    let s2 = b
        .add_stop(RawStop {
            feed,
            id: StopId::new("8002549").unwrap(),
            name: "Hamburg Hbf".into(),
            lat: 53.552736,
            lon: 10.006909,
            level: LevelTag::Surface,
            kind: LocationKind::Platform,
            parent_id: None,
            global_ref: None,
            platform_code: None,
            tz: TzId::new("Europe/Berlin").unwrap(),
        })
        .unwrap();
    let lk = b
        .add_line(RawLine {
            feed,
            id: RouteId::new("r_nj490").unwrap(),
            agency: None,
            agency_name: Some("ÖBB".into()),
            operator_uid: None,
            short_name: "NJ 490".into(),
            long_name: String::new(),
            route_type: 105,
            service_class: "NJ".into(),
            is_long_distance: true,
        })
        .unwrap();
    let tz = parse_tz(&CoreTzId::new("Europe/Berlin").unwrap()).unwrap();
    let t_dep0 = resolve_gtfs_timestamp(date, tz, "22:00:00").unwrap().get();
    let t_arr1 = resolve_gtfs_timestamp(date, tz, "24:57:00").unwrap().get();
    let t_dep1 = resolve_gtfs_timestamp(date, tz, "25:42:00").unwrap().get();
    let t_arr2 = resolve_gtfs_timestamp(date, tz, "31:00:00").unwrap().get();
    let st = |arr: i64, dep: i64, seq: u32| StopTime {
        arr: SchedEpoch::from_utc(arr),
        dep: SchedEpoch::from_utc(dep),
        seq,
        pickup: true,
        drop_off: true,
    };
    b.add_trip(RawTrip {
        feed,
        line_key: lk,
        id: TripId::new("nj490_prop").unwrap(),
        service_date: date,
        short_name: "490".into(),
        headsign: "Hamburg Hbf".into(),
        direction_id: None,
        block_id: None,
        stop_times: vec![
            (s0, st(t_dep0, t_dep0, 0)),
            (s1, st(t_arr1, t_dep1, 1)),
            (s2, st(t_arr2, t_arr2, 2)),
        ],
    });
    (b.build().unwrap(), t_arr1, t_dep1)
}

#[cfg(feature = "openboards")]
fn format_berlin_iso(epoch_sec: i64) -> String {
    Berlin
        .timestamp_opt(epoch_sec, 0)
        .single()
        .unwrap()
        .to_rfc3339()
}

proptest! {
    #![proptest_config(ProptestConfig { cases: std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(256), ..ProptestConfig::default() })]

    /// Invariant #2 (`71439ba`): GTFS noon-minus-12h anchoring across DST spring-forward,
    /// fall-back, leap-day, and year boundaries is strictly monotone and exact; overnight
    /// carryover predicate retains trips iff `max(arr, dep) >= 86400`.
    #[test]
    fn prop_midnight_carryover_and_dst_anchoring(
        date_idx in 0usize..6usize,
        sec_a in 0i64..(36 * 3600 - 60),
        delta in 1i64..=3600i64,
    ) {
        let dates = [
            NaiveDate::from_ymd_opt(2026, 3, 29).unwrap(),  // EU DST spring-forward (23h)
            NaiveDate::from_ymd_opt(2026, 10, 25).unwrap(), // EU DST fall-back (25h)
            NaiveDate::from_ymd_opt(2026, 12, 26).unwrap(), // Overnight rollover date
            NaiveDate::from_ymd_opt(2026, 12, 31).unwrap(), // Year boundary
            NaiveDate::from_ymd_opt(2027, 1, 1).unwrap(),   // New Year
            NaiveDate::from_ymd_opt(2028, 2, 29).unwrap(),  // Leap day
        ];
        let date = dates[date_idx];
        let tz_name = if date_idx % 2 == 0 { "Europe/Berlin" } else { "Europe/London" };
        let tz = parse_tz(&CoreTzId::new(tz_name).unwrap()).unwrap();
        let anchor = service_day_anchor_utc(date, tz).unwrap();
        let sec_b = (sec_a + delta).min(36 * 3600);

        let ts_a = resolve_gtfs_timestamp(date, tz, &fmt_gtfs_hms(sec_a)).unwrap();
        let ts_b = resolve_gtfs_timestamp(date, tz, &fmt_gtfs_hms(sec_b)).unwrap();

        prop_assert_eq!(ts_a.get(), anchor + sec_a);
        prop_assert_eq!(ts_b.get(), anchor + sec_b);
        prop_assert!(ts_b.get() > ts_a.get(), "strict monotonicity violated");
        prop_assert_eq!(ts_b.get() - ts_a.get(), sec_b - sec_a);

        // Overnight carryover check: trip spans midnight iff max(arr, dep) >= 86400
        let spans_midnight = sec_a.max(sec_b) >= 86_400;
        let next_day_midnight = resolve_gtfs_timestamp(date.succ_opt().unwrap(), tz, "00:00:00")
            .unwrap()
            .get();
        if date_idx >= 2 {
            prop_assert_eq!(ts_b.get() >= next_day_midnight, spans_midnight);
        }
    }
}

#[cfg(feature = "openboards")]
proptest! {
    #![proptest_config(ProptestConfig { cases: std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(128), ..ProptestConfig::default() })]

    /// Invariant #3/#6 (`cf42a19`): OpenBoards Departure and Arrival events in ANY
    /// arrival order preserve directional tracks (`live_dep_track_at` vs `live_arr_track_at`)
    /// and strictly isolate IFOPT quay strings from `track_overrides`.
    #[test]
    fn prop_track_overrides_dep_arr_and_ifopt_isolation(
        dep_track_raw in track_token_strategy(),
        arr_track_raw in track_token_strategy(),
        arr_first in any::<bool>(),
    ) {
        let date = NaiveDate::from_ymd_opt(2026, 12, 26).unwrap();
        let (tt, t_arr1, t_dep1) = build_single_hub_timetable(date);
        let mut cw = StationCrosswalk::empty();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut health = HealthCounters::with_defaults();

        let dep_entry: BoardEntry = serde_json::from_value(serde_json::json!({
            "evaNumber": "8000284",
            "journeyId": "synthetic-prop-nj490",
            "transport": {
                "category": "NJ",
                "journeyNumber": 490,
                "journeyDescription": "NJ 490",
                "type": "INTERCITY_TRAIN",
                "direction": { "stopPlaces": [{ "name": "Hamburg Hbf", "evaNumber": "8002549" }] }
            },
            "timeSchedule": format_berlin_iso(t_dep1),
            "time": format_berlin_iso(t_dep1 + 300),
            "timeType": "PREVIEW",
            "platformSchedule": { "name": "4" },
            "platform": { "name": dep_track_raw },
            "cancelled": false,
            "journeyCancelled": false,
        }))
        .unwrap();

        let arr_entry: BoardEntry = serde_json::from_value(serde_json::json!({
            "evaNumber": "8000284",
            "journeyId": "synthetic-prop-nj490",
            "transport": {
                "category": "NJ",
                "journeyNumber": 490,
                "journeyDescription": "NJ 490",
                "type": "INTERCITY_TRAIN",
                "origin": { "stopPlace": { "name": "Frankfurt(Main)Hbf", "evaNumber": "8000105" } }
            },
            "timeSchedule": format_berlin_iso(t_arr1),
            "time": format_berlin_iso(t_arr1 + 180),
            "timeType": "PREVIEW",
            "platformSchedule": { "name": "5" },
            "platform": { "name": arr_track_raw },
            "cancelled": false,
            "journeyCancelled": false,
        }))
        .unwrap();

        let dep_batch = GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
            direction: BoardDirection::Departure,
            requested_evas: vec!["8000284".into()],
            board_config: BoardConfiguration::None,
            response: BoardResponse {
                departures: vec![dep_entry],
                ..Default::default()
            },
            raw_sha256: "aa".repeat(32),
            truncated_types: vec![],
            elapsed: std::time::Duration::from_millis(1),
        });
        let arr_batch = GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
            direction: BoardDirection::Arrival,
            requested_evas: vec!["8000284".into()],
            board_config: BoardConfiguration::None,
            response: BoardResponse {
                arrivals: vec![arr_entry],
                ..Default::default()
            },
            raw_sha256: "bb".repeat(32),
            truncated_types: vec![],
            elapsed: std::time::Duration::from_millis(1),
        });

        let batches = if arr_first {
            vec![arr_batch, dep_batch]
        } else {
            vec![dep_batch, arr_batch]
        };

        let out = decode_openboards_into_overlay(
            &batches,
            FeedId::new("openboards").unwrap(),
            EpochSec::new(t_arr1),
            &tt,
            &mut cw,
            &resolver,
            &matcher,
            &mut health,
            1,
        );
        let ov = &out.inner().overlay;
        let tidx = tt.trip_idx(&TripId::new("nj490_prop").unwrap(), date).unwrap();
        let trt = ov.trip_rt(tidx).unwrap();

        // (1) IFOPT strings (containing `:`) MUST NEVER appear in track_overrides / dep / arr slots.
        for (_, trk) in trt
            .track_overrides
            .iter()
            .chain(trt.dep_track_overrides.iter())
            .chain(trt.arr_track_overrides.iter())
        {
            prop_assert!(!trk.contains(':'), "IFOPT leaked into track override: {trk}");
        }

        // (2) When both tracks are clean non-IFOPT labels, directional lookups NEVER clobber each other.
        let dep_is_ifopt = dep_track_raw.contains(':');
        let arr_is_ifopt = arr_track_raw.contains(':');
        if !dep_is_ifopt && !arr_is_ifopt {
            prop_assert_eq!(ov.live_dep_track_at(tidx, 1), Some(dep_track_raw.as_str()));
            prop_assert_eq!(ov.live_arr_track_at(tidx, 1), Some(arr_track_raw.as_str()));
        }
    }
}
