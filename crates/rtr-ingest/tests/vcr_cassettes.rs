//! Layer D: Local `axum` VCR cassette integration tests & 20-train Cancellation
//! Recall Benchmark (`>= 95%` gate) against `fixtures/adversarial/`.
//!
//! Zero external network: every HTTP request hits an ephemeral `127.0.0.1:0` stub.

#![cfg(all(feature = "openboards", feature = "gtfs"))]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::Response;
use axum::routing::post;
use chrono::NaiveDate;
use flate2::Compression;
use flate2::write::GzEncoder;
use rtr_core::{EpochSec, FeedId, TripId};
use rtr_ingest::{
    BoardConfiguration, BoardDirection, HealthCounters, IngestOptions, LicensedRtOverlay,
    OpenBoardsApiKey, OpenBoardsClient, OpenBoardsClientId, OpenBoardsConfig, StationCrosswalk,
    TieredStopResolver, TransportGroup, TripMatcher, decode_openboards_into_overlay,
    ingest_gtfs_pair_from_dir,
};
use rtr_timetable::Timetable;

fn adv_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/adversarial")
}

fn load_adversarial_timetable() -> Timetable {
    let dir = adv_dir();
    let d27 = NaiveDate::from_ymd_opt(2026, 12, 27).unwrap();
    let d26 = NaiveDate::from_ymd_opt(2026, 12, 26).unwrap();
    let mut opts = IngestOptions::for_date(d27);
    opts.overnight_carryover_date = Some(d26);
    let (tt, _report) = ingest_gtfs_pair_from_dir(&dir.join("gtfs"), &opts).unwrap();
    tt
}

#[derive(Clone)]
struct VcrState {
    dep_json: Arc<Vec<u8>>,
    arr_json: Arc<Vec<u8>>,
    gzip: bool,
}

fn make_response(bytes: &[u8], gzip: bool) -> Response {
    if gzip {
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(bytes).unwrap();
        let gz = enc.finish().unwrap();
        Response::builder()
            .status(StatusCode::OK)
            .header(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            )
            .header(header::CONTENT_ENCODING, HeaderValue::from_static("gzip"))
            .body(Body::from(gz))
            .unwrap()
    } else {
        Response::builder()
            .status(StatusCode::OK)
            .header(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            )
            .body(Body::from(bytes.to_vec()))
            .unwrap()
    }
}

async fn handle_departures(State(st): State<VcrState>) -> Response {
    make_response(&st.dep_json, st.gzip)
}

async fn handle_arrivals(State(st): State<VcrState>) -> Response {
    make_response(&st.arr_json, st.gzip)
}

async fn spawn_vcr_server(
    dep_json: Vec<u8>,
    arr_json: Vec<u8>,
    gzip: bool,
) -> (String, tokio::task::JoinHandle<()>) {
    let st = VcrState {
        dep_json: Arc::new(dep_json),
        arr_json: Arc::new(arr_json),
        gzip,
    };
    let app = Router::new()
        .route("/departures", post(handle_departures))
        .route("/arrivals", post(handle_arrivals))
        .with_state(st);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), handle)
}

fn test_ob_client(base_url: String) -> OpenBoardsClient {
    let mut cfg = OpenBoardsConfig::new(
        OpenBoardsApiKey::new("synthetic-test-key"),
        OpenBoardsClientId::new("synthetic-test-client"),
    );
    cfg.base_url = base_url;
    cfg.allow_http_loopback = true;
    cfg.max_req_per_min = 600;
    cfg.max_burst = 60;
    OpenBoardsClient::new(cfg).unwrap()
}

#[tokio::test]
async fn test_vcr_openboards_http_gzip_truncation_and_gated_isolation() {
    let cass =
        std::fs::read(adv_dir().join("openboards_cassettes/hub_truncation_50cap.json")).unwrap();
    let (base_url, srv) = spawn_vcr_server(cass, b"{\"arrivals\":[]}".to_vec(), true).await;
    let client = test_ob_client(base_url);

    let batch = client
        .fetch_board(
            BoardDirection::Departure,
            &["8000105"],
            BoardConfiguration::None,
            EpochSec::new(1_766_818_800),
            TransportGroup::All,
        )
        .await
        .unwrap();

    // License firewall: OpenBoards always returns commercial_gated GatedPayload.
    assert_eq!(batch.license_tag(), rtr_core::COMMERCIAL_GATED_TAG);
    assert!(batch.inner().is_truncated());
    assert_eq!(
        batch.inner().truncated_types,
        vec!["CITY_TRAIN".to_string()]
    );
    assert_eq!(client.metrics_snapshot().truncations_total, 1);

    // Converting a commercial_gated overlay into OpenPayload MUST fail.
    let gated = LicensedRtOverlay::Gated(rtr_core::GatedPayload::new_commercial_gated(
        rtr_timetable::RtOverlay::empty(),
    ));
    assert!(gated.is_commercial_gated());
    assert!(gated.into_open().is_err());

    srv.abort();
}

#[tokio::test]
async fn test_vcr_coupled_nj490_nj40420_both_orders_dep_arr_tracks() {
    let tt = load_adversarial_timetable();
    let d26 = NaiveDate::from_ymd_opt(2026, 12, 26).unwrap();
    let d27 = NaiveDate::from_ymd_opt(2026, 12, 27).unwrap();

    // Verify S02 calendar_dates.txt: HOLIDAY_26 overnight trips active, DAYTIME_REMOVED excluded.
    let t_490 = tt
        .trip_idx(&TripId::new("T_S02_NJ490").unwrap(), d26)
        .expect("NJ 490 carryover loaded");
    let t_40420 = tt
        .trip_idx(&TripId::new("T_S02_NJ40420").unwrap(), d26)
        .expect("NJ 40420 carryover loaded");
    assert!(
        tt.trip_idx(&TripId::new("T_S02_ICE906").unwrap(), d26)
            .is_some()
    );
    assert!(
        tt.trip_idx(&TripId::new("T_S02_ICE1080").unwrap(), d26)
            .is_some()
    );
    assert!(
        tt.trip_idx(&TripId::new("T_S02_REMOVED_27").unwrap(), d27)
            .is_none()
    );

    let dep_json =
        std::fs::read(adv_dir().join("openboards_cassettes/coupled_nj490_nj40420_dep.json"))
            .unwrap();
    let arr_json =
        std::fs::read(adv_dir().join("openboards_cassettes/coupled_nj490_nj40420_arr.json"))
            .unwrap();
    let (base_url, srv) = spawn_vcr_server(dep_json, arr_json, false).await;
    let client = test_ob_client(base_url);

    let dep_batch = client
        .fetch_board(
            BoardDirection::Departure,
            &["8000284"],
            BoardConfiguration::None,
            EpochSec::new(1_766_793_600),
            TransportGroup::All,
        )
        .await
        .unwrap();
    let arr_batch = client
        .fetch_board(
            BoardDirection::Arrival,
            &["8000284"],
            BoardConfiguration::None,
            EpochSec::new(1_766_793_600),
            TransportGroup::All,
        )
        .await
        .unwrap();

    for batches in [
        vec![dep_batch.clone(), arr_batch.clone()],
        vec![arr_batch, dep_batch],
    ] {
        let mut cw = StationCrosswalk::empty();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut health = HealthCounters::with_defaults();
        let out = decode_openboards_into_overlay(
            &batches,
            FeedId::new("openboards").unwrap(),
            EpochSec::new(1_766_793_600),
            &tt,
            &mut cw,
            &resolver,
            &matcher,
            &mut health,
            1,
        );
        let ov = &out.inner().overlay;
        assert_eq!(ov.stop_event(t_490, 1).arr_delay_sec, Some(540));
        assert_eq!(ov.stop_event(t_490, 1).dep_delay_sec, Some(1320));
        assert_eq!(ov.stop_event(t_40420, 1).arr_delay_sec, Some(2700));
        assert_eq!(ov.stop_event(t_40420, 1).dep_delay_sec, Some(1380));
        // Directional dep vs arr track invariant: Arrival Gl. 5 NEVER clobbers Departure Gl. 4!
        assert_eq!(ov.live_arr_track_at(t_490, 1), Some("5"));
        assert_eq!(ov.live_dep_track_at(t_490, 1), Some("4"));
        assert_eq!(ov.live_arr_track_at(t_40420, 1), Some("4"));
        assert_eq!(ov.live_dep_track_at(t_40420, 1), Some("4"));
    }

    srv.abort();
}

#[tokio::test]
async fn test_vcr_line_alias_endpoint_trap() {
    let tt = load_adversarial_timetable();
    let d27 = NaiveDate::from_ymd_opt(2026, 12, 27).unwrap();
    let t_ice680 = tt
        .trip_idx(&TripId::new("T_ALIAS_ICE680").unwrap(), d27)
        .unwrap();

    let dep_json =
        std::fs::read(adv_dir().join("openboards_cassettes/line_alias_endpoint_trap.json"))
            .unwrap();
    let (base_url, srv) = spawn_vcr_server(dep_json, b"{\"arrivals\":[]}".to_vec(), false).await;
    let client = test_ob_client(base_url);
    let dep_batch = client
        .fetch_board(
            BoardDirection::Departure,
            &["8000284"],
            BoardConfiguration::None,
            EpochSec::new(1_766_826_000),
            TransportGroup::All,
        )
        .await
        .unwrap();

    let mut cw = StationCrosswalk::empty();
    let resolver = TieredStopResolver::build(&tt, &cw);
    let matcher = TripMatcher::build(&tt);
    let mut health = HealthCounters::with_defaults();
    let out = decode_openboards_into_overlay(
        &[dep_batch],
        FeedId::new("openboards").unwrap(),
        EpochSec::new(1_766_826_000),
        &tt,
        &mut cw,
        &resolver,
        &matcher,
        &mut health,
        1,
    );
    // ICE 25 (Dortmund->Nürnberg) MUST NOT hijack ICE 680 (München->Hamburg)!
    assert!(
        out.inner().overlay.trip_rt(t_ice680).is_none(),
        "contradicting endpoint line-alias entry hijacked T_ALIAS_ICE680"
    );
    srv.abort();
}

#[tokio::test]
async fn test_openboards_cancellation_recall_ge_95pct() {
    let tt = load_adversarial_timetable();
    let d27 = NaiveDate::from_ymd_opt(2026, 12, 27).unwrap();
    let dep_json =
        std::fs::read(adv_dir().join("openboards_cassettes/cancel_recall_benchmark.json")).unwrap();
    let (base_url, srv) = spawn_vcr_server(dep_json, b"{\"arrivals\":[]}".to_vec(), true).await;
    let client = test_ob_client(base_url);

    let batch = client
        .fetch_board(
            BoardDirection::Departure,
            &["8000105", "8000284", "8000096", "8000244"],
            BoardConfiguration::None,
            EpochSec::new(1_766_822_400),
            TransportGroup::All,
        )
        .await
        .unwrap();

    let mut cw = StationCrosswalk::empty();
    let resolver = TieredStopResolver::build(&tt, &cw);
    let matcher = TripMatcher::build(&tt);
    let mut health = HealthCounters::with_defaults();
    let out = decode_openboards_into_overlay(
        &[batch],
        FeedId::new("openboards").unwrap(),
        EpochSec::new(1_766_822_400),
        &tt,
        &mut cw,
        &resolver,
        &matcher,
        &mut health,
        1,
    );
    let ov = &out.inner().overlay;

    let mut expected_canceled = Vec::new();
    for i in 1..=14 {
        expected_canceled.push(format!("T_CANC_LD_{i:02}"));
    }
    for i in 1..=6 {
        expected_canceled.push(format!("T_CANC_RV_{i:02}"));
    }
    assert_eq!(expected_canceled.len(), 20);

    let mut matched = 0usize;
    let mut missed = Vec::new();
    for tid in &expected_canceled {
        let tidx = tt.trip_idx(&TripId::new(tid).unwrap(), d27).unwrap();
        let trt = ov.trip_rt(tidx);
        let is_canc = trt.is_some_and(|rt| {
            rt.state.is_unavailable() || rt.stop_events.iter().any(|ev| ev.state.is_unavailable())
        });
        if is_canc {
            matched += 1;
        } else {
            missed.push(tid.clone());
        }
    }
    let recall_pct = 100.0 * (matched as f64) / (expected_canceled.len() as f64);
    assert!(
        recall_pct >= 95.0 && matched == 20,
        "cancellation recall {recall_pct:.1}% ({matched}/20) below 95% gate; missed={missed:?}"
    );

    // Zero false-positive cancellations on the 5 healthy control trains!
    for i in 1..=5 {
        let tid = format!("T_OK_LD_{i:02}");
        let tidx = tt.trip_idx(&TripId::new(&tid).unwrap(), d27).unwrap();
        let is_canc = ov.trip_rt(tidx).is_some_and(|rt| {
            rt.state.is_unavailable() || rt.stop_events.iter().any(|ev| ev.state.is_unavailable())
        });
        assert!(
            !is_canc,
            "false positive cancellation on healthy train {tid}"
        );
    }

    srv.abort();
}

#[test]
fn test_adversarial_stations_db_id_vs_uic_and_prefixes() {
    let tt = load_adversarial_timetable();
    let d27 = NaiveDate::from_ymd_opt(2026, 12, 27).unwrap();

    // S09: route_type=102 generic train MUST NOT blindly become "ICE"
    let t_fv = tt
        .trip_idx(&TripId::new("T_S09_FV1020").unwrap(), d27)
        .unwrap();
    let line_fv = tt.line(tt.trip(t_fv).unwrap().line).unwrap();
    assert_ne!(
        line_fv.service_class, "ICE",
        "generic route_type=102 must not become ICE"
    );

    let t_ecm = tt
        .trip_idx(&TripId::new("T_S09_ECM1").unwrap(), d27)
        .unwrap();
    let line_ecm = tt.line(tt.trip(t_ecm).unwrap().line).unwrap();
    assert_eq!(line_ecm.service_class, "ECM");

    let t_flx = tt
        .trip_idx(&TripId::new("T_S09_FLX10").unwrap(), d27)
        .unwrap();
    let line_flx = tt.line(tt.trip(t_flx).unwrap().line).unwrap();
    assert_eq!(line_flx.service_class, "FLX");

    // Verify stations_db_id_vs_uic.csv encodes the Basel SBB uic != db_id trap
    let csv = std::fs::read_to_string(adv_dir().join("stations_db_id_vs_uic.csv")).unwrap();
    let basel_line = csv.lines().find(|l| l.contains("Basel SBB")).unwrap();
    let cols: Vec<&str> = basel_line.split(';').collect();
    assert_eq!(cols[3], "8500010", "Basel SBB uic");
    assert_eq!(cols[4], "8000026", "Basel SBB db_id");
    assert_ne!(cols[3], cols[4]);
}
