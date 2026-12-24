//! Integration tests for Phase 2: SSE `/api/events`, semantic `overlay_gen`,
//! atomic stats-before-emit, `ETag`/`304`, `/api/bottlenecks?auto_threshold=true`,
//! and `POST /api/rt/refresh` lifecycle.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use rtr_core::{EpochSec, FeedId, OpenLicense, OpenPayload};
use rtr_ingest::HealthCounters;
use rtr_serve::{FileRtSource, RtFrameSource, ServeConfig, refresh_once};
use rtr_timetable::{FeedRtMeta, RtOverlay, TripRt};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

async fn open_sse(addr: std::net::SocketAddr) -> (TcpStream, String) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream
        .write_all(
            b"GET /api/events HTTP/1.1\r\nHost: localhost\r\nAccept: text/event-stream\r\n\r\n",
        )
        .await
        .unwrap();
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        let n = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut tmp))
            .await
            .expect("timeout waiting for initial SSE frame")
            .unwrap();
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        let s = String::from_utf8_lossy(&buf);
        if s.contains("\r\n\r\n") && s.contains("event: world\n") && s.contains("\n\n") {
            return (stream, s.into_owned());
        }
    }
    panic!(
        "did not receive initial SSE frame: {}",
        String::from_utf8_lossy(&buf)
    );
}

#[tokio::test]
async fn sse_initial_frame_headers_cap_and_fast_shutdown() {
    let cfg = ServeConfig {
        max_sse_clients: 2,
        ..ServeConfig::default()
    };
    let h = Harness::start(HarnessOpts {
        config: cfg,
        ..HarnessOpts::default()
    })
    .await;

    let (s1, raw1) = open_sse(h.public).await;
    let low = raw1.to_ascii_lowercase();
    assert!(low.contains("200 ok"), "{raw1}");
    assert!(low.contains("content-type: text/event-stream"), "{raw1}");
    assert!(
        low.contains("cache-control: no-cache, no-transform"),
        "{raw1}"
    );
    assert!(low.contains("x-accel-buffering: no"), "{raw1}");
    assert!(
        !low.contains("connection: keep-alive"),
        "should omit Connection: keep-alive: {raw1}"
    );
    let data_line = raw1
        .lines()
        .find_map(|l| l.strip_prefix("data: "))
        .expect("missing data line");
    let ev: serde_json::Value = serde_json::from_str(data_line).unwrap();
    assert_eq!(ev["boot_id"], h.state.world.boot_id());
    assert!(ev["berlin_date"].as_str().unwrap().len() == 10);
    assert!(ev["tt_gen"].as_u64().unwrap() >= 1);
    assert_eq!(ev["refresh_in_flight"], false);

    // 2nd stream succeeds; 3rd stream hits semaphore cap (503 + Retry-After: 5).
    let (s2, raw2) = open_sse(h.public).await;
    assert!(raw2.to_ascii_lowercase().contains("200 ok"));
    let overflow = h.get("/api/events").await;
    assert_eq!(overflow.status, 503);
    assert_eq!(
        overflow.headers.get("retry-after").map(String::as_str),
        Some("5")
    );

    // Server shutdown terminates open SSE streams quickly (<1s).
    let started = Instant::now();
    drop(s1);
    drop(s2);
    // Keep one stream genuinely open while shutting down!
    let (_open, _) = open_sse(h.public).await;
    h.stop().await;
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "shutdown hung on open SSE stream: {:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn public_router_sse_stays_open_past_initial_frame() {
    let h = Harness::default().await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = rtr_serve::public_router(Arc::clone(&h.state));
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let (mut stream, raw) = open_sse(addr).await;
    assert!(!raw.to_ascii_lowercase().contains("connection: keep-alive"));

    // Must NOT close immediately after initial frame (regression for dropped ShutdownSignal sender).
    let mut tmp = [0u8; 4096];
    let early_read = tokio::time::timeout(Duration::from_millis(200), stream.read(&mut tmp)).await;
    assert!(
        !matches!(early_read, Ok(Ok(0))),
        "public_router SSE closed immediately after initial frame"
    );

    // Must still deliver a subsequent world event on the same open stream.
    h.state.world.set_calib_wal_offset(123);
    let mut extra = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        let n = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut tmp))
            .await
            .expect("timeout waiting for second SSE frame on public_router")
            .unwrap();
        assert!(n > 0, "public_router SSE closed before second frame");
        extra.extend_from_slice(&tmp[..n]);
        if String::from_utf8_lossy(&extra).contains("\"calib_wal_offset\":123") {
            break;
        }
    }
    assert!(
        String::from_utf8_lossy(&extra).contains("\"calib_wal_offset\":123"),
        "did not receive updated event: {}",
        String::from_utf8_lossy(&extra)
    );

    drop(stream);
    task.abort();
    h.stop().await;
}

#[tokio::test]
async fn unchanged_rt_frame_does_not_bump_overlay_gen() {
    let h = Harness::default().await;
    let pb_path = h.dir.path().join("rt.pb");
    let src: Arc<dyn RtFrameSource> = Arc::new(FileRtSource::new(&pb_path));
    let frame = rt_frame("t_ice22", 300, at(9, 0));
    std::fs::write(&pb_path, &frame).unwrap();

    let o1 = refresh_once(&h.state, &src).await.unwrap();
    assert!(o1.changed);
    let gen_after_1 = h.state.world.current_overlay_generation();
    assert_eq!(o1.overlay_generation, gen_after_1);

    // Second identical frame must NOT bump overlay_gen.
    let o2 = refresh_once(&h.state, &src).await.unwrap();
    assert!(!o2.changed);
    let gen_after_2 = h.state.world.current_overlay_generation();
    assert_eq!(gen_after_2, gen_after_1);
    assert_eq!(o2.overlay_generation, gen_after_1);

    // Changed frame DOES bump overlay_gen.
    let frame2 = rt_frame("t_ice22", 600, at(9, 1));
    std::fs::write(&pb_path, &frame2).unwrap();
    let o3 = refresh_once(&h.state, &src).await.unwrap();
    assert!(o3.changed);
    let gen_after_3 = h.state.world.current_overlay_generation();
    assert!(gen_after_3 > gen_after_2);

    // Explicit Some(None) clears rt_unmatched_ratio back to None; None leaves it unchanged.
    h.state.world.set_rt_unmatched_ratio(Some(0.5));
    let epoch = h.state.world.epoch();
    let ov_keep = RtOverlay::empty();
    h.state
        .world
        .publish_overlay_with_meta(epoch, ov_keep, HealthCounters::new(900), false, None);
    assert_eq!(h.state.world.rt_unmatched_ratio(), Some(0.5));
    let ov_clear = RtOverlay::empty();
    h.state.world.publish_overlay_with_meta(
        epoch,
        ov_clear,
        HealthCounters::new(900),
        false,
        Some(None),
    );
    assert_eq!(h.state.world.rt_unmatched_ratio(), None);

    h.stop().await;
}

#[tokio::test]
async fn world_mutations_emit_watch_with_stats_stored_before_emit() {
    let h = Harness::default().await;
    let mut rx = h.state.subscribe_world_events();
    rx.borrow_and_update();

    // SIRI stats stored atomically before emit.
    let epoch = h.state.world.epoch();
    let mut siri_ov = RtOverlay::empty();
    siri_ov.generation = h.state.world.current_overlay_generation() + 1;
    siri_ov.snapshot_ts = Some(EpochSec::new(at(9, 1)));
    siri_ov.feed_meta.push(FeedRtMeta {
        feed_id: FeedId::new("siri-hasaname").unwrap(),
        feed_idx: None,
        feed_timestamp: Some(EpochSec::new(at(9, 1))),
        last_fetched_ts: EpochSec::new(at(9, 1)),
        last_entity_change_ts: EpochSec::new(at(9, 1)),
        payload_sha256: "siri1".to_string(),
        entity_count: 5,
        matched_trips: 3,
        unmatched_entities: 2,
        added_trips: 0,
        cancelled_trips: 0,
        license_tag: Some("cc_by_4".to_string()),
    });
    let ov_gen = h.state.world.publish_siri_overlay_with_meta(
        epoch,
        OpenPayload::new(OpenLicense::CcBy4, siri_ov),
        HealthCounters::new(900),
        true,
        Some(3),
        Some(at(9, 1)),
    );
    assert!(ov_gen.is_some());
    let snap = rx.borrow_and_update().clone();
    assert_eq!(snap.sources.siri.as_ref().unwrap().matched_trips, 3);
    assert_eq!(snap.sources.siri.as_ref().unwrap().ts, at(9, 1));

    // set_far_tier_ready emits forecast_warming transition.
    h.state.world.set_far_tier_ready(false);
    let snap2 = rx.borrow_and_update().clone();
    assert!(snap2.forecast_warming);

    // set_inference_failed emits degraded transition.
    h.state.world.set_inference_failed(true);
    let snap3 = rx.borrow_and_update().clone();
    assert!(snap3.health_rev > snap2.health_rev);

    // set_calib_wal_offset emits new offset.
    h.state.world.set_calib_wal_offset(42);
    let snap4 = rx.borrow_and_update().clone();
    assert_eq!(snap4.calib_wal_offset, 42);

    h.stop().await;
}

#[tokio::test]
async fn etag_304_on_trip_bottlenecks_and_non_sim_route() {
    let h = Harness::default().await;
    let tt = h.tt();
    let tid_22 = tt.trip_instances(&rtr_core::TripId::new("t_ice22").unwrap())[0];
    let tid_11 = tt.trip_instances(&rtr_core::TripId::new("t_ice11").unwrap())[0];

    let epoch = h.state.world.epoch();
    let mut ov = RtOverlay::empty();
    ov.generation = 1;
    ov.snapshot_ts = Some(EpochSec::new(at(9, 0)));
    ov.trips.insert(
        tid_22,
        TripRt {
            trip_delay_sec: Some(120),
            state: rtr_core::RealtimeState::Delayed(120),
            update_ts: Some(EpochSec::new(at(9, 0))),
            ..TripRt::default()
        },
    );
    h.state
        .world
        .publish_overlay(epoch, ov, HealthCounters::new(900));

    // 1. /api/trip ETag returns 304 on repeat and survives an UNRELATED trip change.
    let t1 = h.get("/api/trip?trip_id=t_ice22&date=2026-12-22").await;
    assert_eq!(t1.status, 200, "{}", t1.body);
    let t1_etag = t1.headers.get("etag").cloned().expect("missing trip etag");
    assert_eq!(
        t1.headers.get("cache-control").map(String::as_str),
        Some("private, no-cache")
    );
    let t1_json = t1.json();
    assert!(t1_json["trip_data_hash"].as_str().unwrap().len() == 16);
    let gen1 = h.state.world.current_overlay_generation();
    assert_eq!(t1_json["generations"]["overlay"], gen1);

    let t1_304 = http(
        h.public,
        "GET",
        "/api/trip?trip_id=t_ice22&date=2026-12-22",
        None,
        &[("If-None-Match", &t1_etag)],
    )
    .await;
    assert_eq!(t1_304.status, 304);

    // Update ONLY t_ice11 -> t_ice22 must still return 304!
    let mut ov2 = RtOverlay::empty();
    ov2.generation = 2;
    ov2.snapshot_ts = Some(EpochSec::new(at(9, 1)));
    ov2.trips.insert(
        tid_22,
        TripRt {
            trip_delay_sec: Some(120),
            state: rtr_core::RealtimeState::Delayed(120),
            update_ts: Some(EpochSec::new(at(9, 0))),
            ..TripRt::default()
        },
    );
    ov2.trips.insert(
        tid_11,
        TripRt {
            trip_delay_sec: Some(600),
            state: rtr_core::RealtimeState::Delayed(600),
            update_ts: Some(EpochSec::new(at(9, 1))),
            ..TripRt::default()
        },
    );
    h.state
        .world
        .publish_overlay(epoch, ov2, HealthCounters::new(900));
    let t1_still_304 = http(
        h.public,
        "GET",
        "/api/trip?trip_id=t_ice22&date=2026-12-22",
        None,
        &[("If-None-Match", &t1_etag)],
    )
    .await;
    assert_eq!(t1_still_304.status, 304);

    // Different from_id/to_id changes segment classification -> distinct ETag (200, not 304).
    let t_seg_a = h
        .get("/api/trip?trip_id=t_ice22&date=2026-12-22&from_id=2or8&to_id=2or8")
        .await;
    assert_eq!(t_seg_a.status, 200, "{}", t_seg_a.body);
    let seg_a_etag = t_seg_a.headers.get("etag").cloned().unwrap();
    let t_seg_b = http(
        h.public,
        "GET",
        "/api/trip?trip_id=t_ice22&date=2026-12-22&from_id=2or8&to_id=11vv",
        None,
        &[("If-None-Match", &seg_a_etag)],
    )
    .await;
    assert_eq!(t_seg_b.status, 200, "different from_id/to_id must not 304");
    assert_ne!(t_seg_b.headers.get("etag"), Some(&seg_a_etag));

    // 2. /api/bottlenecks?auto_threshold=true returns envelope + ETag + 304.
    let bn1 = h.get("/api/bottlenecks?limit=10&auto_threshold=true").await;
    assert_eq!(bn1.status, 200, "{}", bn1.body);
    let bn_etag = bn1.headers.get("etag").cloned().expect("missing bn etag");
    let bn_json = bn1.json();
    assert_eq!(bn_json["min_events_used"], 1);
    assert!(!bn_json["rows"].as_array().unwrap().is_empty());
    let bn_304 = http(
        h.public,
        "GET",
        "/api/bottlenecks?limit=10&auto_threshold=true",
        None,
        &[("If-None-Match", &bn_etag)],
    )
    .await;
    assert_eq!(bn_304.status, 304);

    // 3. /api/route non-sim ETag returns 304, busts on calib_wal_offset, omits manifest only on 304.
    let rp = h.route_path("");
    let r1 = h.get(&rp).await;
    assert_eq!(r1.status, 200, "{}", r1.body);
    assert!(r1.headers.contains_key("x-rtr-replay-manifest"));
    let r1_etag = r1.headers.get("etag").cloned().expect("missing route etag");
    let r1_304 = http(h.public, "GET", &rp, None, &[("If-None-Match", &r1_etag)]).await;
    assert_eq!(r1_304.status, 304);

    // Bumping calib_wal_offset busts the route ETag.
    h.state.world.set_calib_wal_offset(99);
    let r_busted = http(h.public, "GET", &rp, None, &[("If-None-Match", &r1_etag)]).await;
    assert_eq!(r_busted.status, 200);
    let r2_etag = r_busted.headers.get("etag").cloned().unwrap();
    assert_ne!(r2_etag, r1_etag);

    // Flipping far_tier_ready (forecast_warming) busts the route ETag even without forecast_gen bump.
    h.state.world.set_far_tier_ready(false);
    let r_warm = http(h.public, "GET", &rp, None, &[("If-None-Match", &r2_etag)]).await;
    assert_eq!(r_warm.status, 200);
    assert_ne!(r_warm.headers.get("etag"), Some(&r2_etag));
    assert_eq!(r_warm.json()["forecast_warming"], true);
    h.state.world.set_far_tier_ready(true);

    // Sim queries omit ETag.
    let r_sim = h.get(&h.route_path("&sim=t_ice22:10")).await;
    assert_eq!(r_sim.status, 200);
    assert!(!r_sim.headers.contains_key("etag"));

    // POST /api/route omits ETag (RFC 9110 §13.1.2).
    let post_req = rtr_core::QueryRequest {
        origin: h.fra.clone().unwrap(),
        destination: h.muc.clone().unwrap(),
        min_dep: rtr_core::SchedEpoch::from_utc(at(10, 0)),
        max_dep: rtr_core::SchedEpoch::from_utc(at(15, 0)),
        mode: rtr_core::TicketMode::Flex,
        walk_pace: rtr_core::WalkPace::Normal,
        max_transfers: 2,
        risk: rtr_core::RiskProfile::Balanced,
        theta: 0.025,
        include_alternatives: true,
        miss_penalty_min: None,
        deadline_min: None,
        limit: None,
        sim: Vec::new(),
    };
    let post_body = serde_json::to_string(&post_req).unwrap();
    let r_post = http(
        h.public,
        "POST",
        "/api/route",
        Some(&post_body),
        &[("If-None-Match", &r1_etag)],
    )
    .await;
    assert_eq!(r_post.status, 200, "{}", r_post.body);
    assert!(!r_post.headers.contains_key("etag"));

    // /api/health exposes health_rev and rt_changed_ts.
    let health = h.get("/api/health").await.json();
    assert!(health.get("health_rev").and_then(|v| v.as_u64()).is_some());
    assert!(
        health
            .get("rt_changed_ts")
            .and_then(|v| v.as_i64())
            .is_some()
    );

    h.stop().await;
}

#[tokio::test]
async fn gtfs_rt_source_freshness_uses_last_entity_change_ts() {
    let h = Harness::default().await;
    let now = h.state.now();
    let stale_change = EpochSec::new(now.get() - h.state.config.rt_freeze_threshold_sec - 60);
    let mut hc = HealthCounters::new(h.state.config.rt_freeze_threshold_sec);
    let fid = FeedId::new(&h.state.config.rt_feed_id).unwrap();
    hc.record_feed_payload_with_hash(fid.clone(), "frozen_hash".to_string(), stale_change, 1);
    // Repeat same payload hash at `now`: last_fetched_ts advances to `now`,
    // while last_entity_change_ts stays pinned at `stale_change`.
    hc.record_feed_payload_with_hash(fid, "frozen_hash".to_string(), now, 1);
    let epoch = h.state.world.epoch();
    h.state.world.publish_overlay(epoch, RtOverlay::empty(), hc);

    let sources = h.state.build_sources_snapshot(now);
    let gtfs = sources.gtfs_rt.expect("expected gtfs_rt source");
    assert!(
        !gtfs.fresh,
        "frozen feed with fresh last_fetched_ts must report fresh=false"
    );
    assert_eq!(gtfs.ts, stale_change.get());

    h.stop().await;
}

#[tokio::test]
async fn rt_refresh_returns_seq_and_broadcasts_completion() {
    let h = Harness::default().await;
    let pb_path = h.dir.path().join("rt_manual.pb");
    let src: Arc<dyn RtFrameSource> = Arc::new(FileRtSource::new(&pb_path));
    std::fs::write(&pb_path, rt_frame("t_ice22", 300, at(9, 0))).unwrap();

    let mut rx = h.state.subscribe_world_events();
    rx.borrow_and_update();

    let resp = http(h.public, "POST", "/api/rt/refresh", None, &[]).await;
    assert_eq!(resp.status, 202, "{}", resp.body);
    let j = resp.json();
    assert_eq!(j["status"], "accepted");
    assert_eq!(j["refresh_seq"], 1);
    assert_eq!(j["already_pending"], false);
    assert!(j["generations"]["timetable"].as_u64().unwrap() >= 1);

    // Executing refresh_once settles refresh_seq=1 and broadcasts completion over watch/SSE.
    let o1 = refresh_once(&h.state, &src).await.unwrap();
    assert!(o1.changed);
    let snap1 = rx.borrow_and_update().clone();
    assert_eq!(snap1.last_refresh_seq, 1);
    assert!(!snap1.refresh_in_flight);
    assert_eq!(snap1.last_refresh_outcome, "updated");

    // Second manual refresh with identical frame settles refresh_seq=2 as "no_change".
    let resp2 = http(h.public, "POST", "/api/rt/refresh", None, &[]).await;
    assert_eq!(resp2.status, 202);
    assert_eq!(resp2.json()["refresh_seq"], 2);
    let o2 = refresh_once(&h.state, &src).await.unwrap();
    assert!(!o2.changed);
    let snap2 = rx.borrow_and_update().clone();
    assert_eq!(snap2.last_refresh_seq, 2);
    assert!(!snap2.refresh_in_flight);
    assert_eq!(snap2.last_refresh_outcome, "no_change");

    let health = h.get("/api/health").await.json();
    assert_eq!(health["boot_id"], h.state.world.boot_id());
    assert!(health["berlin_date"].as_str().unwrap().len() == 10);
    assert_eq!(health["last_refresh_seq"], 2);
    assert_eq!(health["last_refresh_outcome"], "no_change");

    h.stop().await;
}
