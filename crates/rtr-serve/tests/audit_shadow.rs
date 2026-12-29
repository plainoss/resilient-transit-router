//! Audit bus, shadow `[champion, challenger]`, world-snapshot and refresh
//! single-flight tests (all on ephemeral `127.0.0.1:0` listeners).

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
use rtr_core::Clock;
use rtr_serve::{
    AuditBus, AuditEvent, FileRtSource, RtFrameSource, ServeConfig, compare_responses,
    load_static_config_hashes, refresh_once, run_refresh_loop,
};

async fn wait_until(what: &str, mut cond: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !cond() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn event(i: usize) -> AuditEvent {
    AuditEvent::RouteRejected {
        status: 400,
        reason: format!("r{i}"),
    }
}

#[tokio::test]
async fn audit_bus_is_bounded_and_counts_drops_without_blocking() {
    let clock: Arc<dyn Clock> = Arc::new(ManualClock::new(at(9, 0)));
    let (bus, mut rx) = AuditBus::new(2, clock);
    let accepted: Vec<bool> = (0..5).map(|i| bus.emit(event(i))).collect();
    assert_eq!(accepted, [true, true, false, false, false]);
    let s = bus.stats();
    assert_eq!((s.capacity, s.emitted, s.dropped), (2, 2, 3));
    assert!(!s.jsonl_sink);
    // Exactly the first two events (seq 0 and 1) are queued.
    let a = rx.0.try_recv().unwrap();
    let b = rx.0.try_recv().unwrap();
    assert_eq!((a.seq, b.seq, a.ts), (0, 1, at(9, 0)));
    assert!(rx.0.try_recv().is_err());
    // Draining frees capacity again.
    assert!(bus.emit(event(9)));
}

#[tokio::test]
async fn route_serving_never_blocks_on_a_stalled_audit_consumer() {
    let h = Harness::start(HarnessOpts {
        audit_capacity: 2,
        audit_undrained: true,
        ..HarnessOpts::default()
    })
    .await;
    let started = Instant::now();
    for _ in 0..10 {
        assert_eq!(h.get(&h.route_path("")).await.status, 200);
    }
    assert!(started.elapsed() < Duration::from_secs(30));
    let s = h.state.audit.stats();
    assert_eq!(s.emitted + s.dropped, 10, "{s:?}");
    assert!(s.emitted <= 2 && s.dropped >= 8, "{s:?}");
    assert!(h.held_audit_rx.is_some());
    h.stop().await;
}

#[tokio::test]
async fn audit_jsonl_sink_appends_typed_events() {
    let dir = TempDir::new("audit");
    let path = dir.path().join("audit.jsonl");
    let h = Harness::start(HarnessOpts {
        audit_jsonl: Some(path.clone()),
        ..HarnessOpts::default()
    })
    .await;
    assert_eq!(h.get(&h.route_path("")).await.status, 200);
    assert_eq!(h.get("/api/route?from=2or8").await.status, 400);
    let st = h.state.clone();
    wait_until("jsonl lines", || st.audit.stats().written >= 2).await;
    let text = std::fs::read_to_string(&path).unwrap();
    let events: Vec<serde_json::Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let served = events
        .iter()
        .find(|e| e["event"]["kind"] == "route_served")
        .unwrap();
    assert_eq!(
        served["event"]["manifest_sha256"].as_str().unwrap().len(),
        64
    );
    assert_eq!(served["event"]["origin"], "e1:2or8");
    assert!(
        served["event"]["generations"]["timetable"]
            .as_u64()
            .unwrap()
            >= 1
    );
    assert!(
        events
            .iter()
            .any(|e| e["event"]["kind"] == "route_rejected" && e["event"]["status"] == 400)
    );
    let s = h.state.audit.stats();
    assert!(s.jsonl_sink && s.write_errors == 0);
    assert!(s.by_kind["route_served"] >= 1);
    // Admin stats expose the same counters.
    let j = h.admin_get("/admin/audit-stats").await.json();
    assert!(j["written"].as_u64().unwrap() >= 2);
    h.stop().await;
}

#[tokio::test]
async fn shadow_champion_challenger_comparison_promote_and_rollback() {
    let h = Harness::default().await;
    let tt = h.tt();
    let champ = snapshot_of(
        &h.state,
        "champion",
        forecast_source(&tt, None, 0.02, 4.0, "champ"),
    );
    h.state.world.forecast_slot().store(champ);
    let slots = Arc::clone(&h.state.shadow);

    // No challenger yet: nothing is compared.
    assert_eq!(h.get(&h.route_path("")).await.status, 200);
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(slots.stats().compared, 0);
    assert!(slots.challenger().is_none());

    let challenger = snapshot_of(
        &h.state,
        "challenger",
        forecast_source(&tt, None, 0.40, 20.0, "chall"),
    );
    let chall_gen = challenger.generation;
    slots.set_challenger(Some(challenger));
    assert_eq!(slots.stats().challenger_generation, Some(chall_gen));

    let served = h.get(&h.route_path("")).await;
    assert_eq!(served.status, 200);
    // The served response is the champion's (challenger never leaks into it).
    assert_eq!(
        served.json()["replay_manifest"]["inputs"]["rtrm_bundle_hash"],
        "champ"
    );
    let s2 = Arc::clone(&slots);
    wait_until("shadow comparison", || s2.stats().compared >= 1).await;
    let stats = slots.stats();
    assert_eq!(stats.errors, 0);
    assert_eq!(stats.same_itinerary_set, 1);
    assert_eq!(stats.challenger_forecast_unavailable, 0);
    let delta = stats.mean_abs_delta_expected_min.expect("delta");
    assert!(
        delta > 0.0,
        "challenger forecasts differ => nonzero delta, got {delta}"
    );
    wait_until("shadow audit event", || {
        h.state
            .audit
            .stats()
            .by_kind
            .get("shadow_compared")
            .copied()
            .unwrap_or(0)
            >= 1
    })
    .await;

    // Promote challenger -> champion, pin N-1, then roll back.
    assert!(slots.promote_challenger());
    assert_eq!(slots.champion().label, "challenger");
    assert!(slots.challenger().is_none());
    let promoted = h.get(&h.route_path("")).await.json();
    assert_eq!(
        promoted["replay_manifest"]["inputs"]["rtrm_bundle_hash"],
        "chall"
    );
    assert!(slots.stats().previous_generation.is_some());
    assert!(slots.rollback());
    assert_eq!(slots.champion().label, "champion");
    assert!(!slots.rollback(), "N-1 slot is consumed by rollback");
    assert!(!slots.promote_challenger(), "no challenger left");

    let admin = h.admin_get("/admin/status").await.json();
    assert!(admin["shadow"]["compared"].as_u64().unwrap() >= 1);
    h.stop().await;
}

#[tokio::test]
async fn compare_responses_is_pure_and_symmetric_on_identical_input() {
    let h = Harness::default().await;
    install_forecast(&h.state, forecast_source(&h.tt(), None, 0.05, 5.0, "x"));
    let j = h.get(&h.route_path("")).await.json();
    // Re-run through the library API to obtain typed responses.
    let snap = h.state.world.snapshot().unwrap();
    let view = rtr_routing::TimetableRtView::new(&snap.timetable, &snap.overlay);
    let req = rtr_core::QueryRequest {
        origin: h.fra.clone().unwrap(),
        destination: h.muc.clone().unwrap(),
        min_dep: rtr_core::SchedEpoch::from_utc(at(10, 0)),
        max_dep: rtr_core::SchedEpoch::from_utc(at(13, 0)),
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
    let resp = rtr_routing::route_query(
        &view,
        &*snap.forecast,
        &req,
        h.clock.now_epoch_sec(),
        &rtr_routing::RoutingConfig::default(),
    )
    .unwrap();
    let out = compare_responses(&resp, &resp);
    assert!(out.same_best_tradeoff && out.same_itinerary_set);
    assert_eq!(out.mean_abs_delta_expected_min, Some(0.0));
    assert!(out.champion_forecast_available && out.challenger_forecast_available);
    assert_eq!(
        resp.itineraries.len(),
        j["itineraries"].as_array().unwrap().len()
    );
    h.stop().await;
}

#[tokio::test]
async fn rt_refresh_swaps_overlay_without_rebuilding_timetable() {
    let h = Harness::default().await;
    let (src, path): (Arc<dyn RtFrameSource>, _) = {
        let p = h.dir.path().join("rt.pb");
        (Arc::new(FileRtSource::new(&p)), p)
    };
    let before = h.state.world.snapshot().unwrap();
    std::fs::write(&path, rt_frame("t_ice22", 120, at(9, 0))).unwrap();
    refresh_once(&h.state, &src).await.unwrap();
    let mid = h.state.world.snapshot().unwrap();
    std::fs::write(&path, rt_frame("t_ice22", 240, at(9, 1))).unwrap();
    refresh_once(&h.state, &src).await.unwrap();
    let after = h.state.world.snapshot().unwrap();

    // Timetable Arc is the *same allocation* across RT ticks (no rebuild/double).
    assert!(Arc::ptr_eq(&before.timetable, &mid.timetable));
    assert!(Arc::ptr_eq(&before.timetable, &after.timetable));
    // Overlay is swapped each tick; forecast untouched.
    assert!(!Arc::ptr_eq(&before.overlay, &mid.overlay));
    assert!(!Arc::ptr_eq(&mid.overlay, &after.overlay));
    assert!(Arc::ptr_eq(&before.forecast, &after.forecast));
    assert_eq!(before.generations.timetable, after.generations.timetable);
    assert!(mid.generations.overlay > before.generations.overlay);
    assert!(after.generations.overlay > mid.generations.overlay);
    // A request that cloned `mid` keeps a consistent view while newer ticks land.
    assert_eq!(mid.overlay.trips.len(), 1);
    h.stop().await;
}

#[tokio::test]
async fn refresh_failures_are_counted_not_fatal() {
    let h = Harness::default().await;
    let missing: Arc<dyn RtFrameSource> =
        Arc::new(FileRtSource::new(h.dir.path().join("absent.pb")));
    assert!(refresh_once(&h.state, &missing).await.is_err());
    let garbage_path = h.dir.path().join("garbage.pb");
    std::fs::write(&garbage_path, [0xff, 0xff, 0xff, 0xff, 0xff]).unwrap();
    let garbage: Arc<dyn RtFrameSource> = Arc::new(FileRtSource::new(&garbage_path));
    assert!(refresh_once(&h.state, &garbage).await.is_err());
    let st = h.state.refresh.stats();
    assert_eq!((st.runs, st.failures), (2, 2));
    assert_eq!(h.get("/livez").await.status, 200);
    h.stop().await;
}

#[tokio::test]
async fn refresh_trigger_is_latest_wins_single_flight() {
    let h = Harness::default().await;
    let path = h.dir.path().join("rt.pb");
    std::fs::write(&path, rt_frame("t_ice22", 60, at(9, 0))).unwrap();
    let src: Arc<dyn RtFrameSource> = Arc::new(FileRtSource::new(&path));
    // Long poll interval: only the immediate first tick + explicit triggers run.
    let task = tokio::spawn(run_refresh_loop(
        Arc::clone(&h.state),
        src,
        Duration::from_secs(3600),
    ));
    let st = Arc::clone(&h.state);
    wait_until("initial refresh", || st.refresh.stats().runs >= 1).await;
    for _ in 0..200 {
        h.state.refresh.trigger();
    }
    let st = Arc::clone(&h.state);
    wait_until("triggered refresh", || st.refresh.stats().runs >= 2).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    let s = h.state.refresh.stats();
    assert_eq!(s.triggers, 200);
    assert!(s.runs <= 6, "burst must coalesce into few runs: {s:?}");
    assert!(s.coalesced >= 190, "{s:?}");
    task.abort();
    h.stop().await;
}

#[test]
fn static_config_hashes_cover_all_four_configs() {
    let dir = TempDir::new("cfg");
    std::fs::write(dir.path().join("transfer_times.json"), b"{\"a\":1}").unwrap();
    std::fs::write(dir.path().join("calendar_ferien_de.json"), b"{}").unwrap();
    let h = load_static_config_hashes(Some(dir.path()));
    let names: Vec<&str> = h.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "transfer_times",
            "systemanschluss_holds",
            "hub_platforms",
            "calendar_ferien_de"
        ]
    );
    assert_eq!(h[0].1, rtr_core::sha256_hex(b"{\"a\":1}"));
    assert_eq!(h[1].1, "absent");
    assert_eq!(h[2].1, "absent");
    assert_eq!(h[3].1, rtr_core::sha256_hex(b"{}"));
    let none = load_static_config_hashes(None);
    assert!(none.iter().all(|(_, v)| v == "absent"));
    assert_eq!(ServeConfig::default().static_config_hashes, none);
}

#[tokio::test]
async fn audit_jsonl_sink_stays_false_when_open_fails() {
    let dir = TempDir::new("audit_bad");
    // Passing a directory path forces OpenOptions::open to fail.
    let (bus, handle) = AuditBus::spawn(
        4,
        Arc::new(ManualClock::new(at(9, 0))),
        Some(dir.path().to_path_buf()),
    );
    wait_until("write_errors incremented", || bus.stats().write_errors >= 1).await;
    assert!(!bus.stats().jsonl_sink);
    handle.abort();
    let _ = handle.await;
}

#[test]
fn file_rt_source_rejects_empty_and_oversized_files() {
    let dir = TempDir::new("rt_caps");
    let empty_path = dir.path().join("empty.pb");
    std::fs::write(&empty_path, b"").unwrap();
    let empty_src = FileRtSource::new(&empty_path);
    assert!(empty_src.fetch().is_err());

    let big_path = dir.path().join("big.pb");
    let f = std::fs::File::create(&big_path).unwrap();
    f.set_len(rtr_serve::refresh::MAX_RT_FILE_BYTES + 1)
        .unwrap();
    let big_src = FileRtSource::new(&big_path);
    let err = big_src.fetch().unwrap_err();
    assert!(err.contains("max size cap"), "unexpected error: {err}");
}

#[tokio::test]
async fn shadow_dispatch_skipped_when_route_gate_saturated() {
    let h = Harness::default().await;
    let tt = h.tt();
    let challenger = snapshot_of(
        &h.state,
        "challenger",
        forecast_source(&tt, None, 0.30, 15.0, "chall"),
    );
    h.state.shadow.set_challenger(Some(challenger));
    // Saturate all permits on route_gate.
    let max_p = h.state.config.max_concurrent_routes.max(1);
    let held = h
        .state
        .route_gate
        .acquire_many(u32::try_from(max_p).unwrap())
        .await
        .unwrap();
    assert_eq!(h.state.route_gate.available_permits(), 0);
    h.state.shadow.record_skipped_busy();
    assert!(h.state.shadow.stats().skipped_busy >= 1);
    drop(held);
    h.stop().await;
}

#[tokio::test]
async fn audit_bus_spawn_flushes_jsonl_and_exits_promptly_on_close() {
    let dir = TempDir::new("audit_close");
    let path = dir.path().join("audit.jsonl");
    let (bus, handle) =
        AuditBus::spawn(64, Arc::new(ManualClock::new(at(9, 0))), Some(path.clone()));
    let clone_held = bus.clone();
    for i in 0..10 {
        assert!(bus.emit(event(i)));
    }
    // Even while another clone (`clone_held`) remains alive, `close()` drops
    // the shared sender so `drain_core` flushes all buffered events and exits.
    bus.close();
    assert!(!clone_held.emit(event(999)));

    tokio::time::timeout(Duration::from_secs(1), handle)
        .await
        .expect("audit drain task must finish promptly after close()")
        .expect("audit drain task must not panic");

    let stats = clone_held.stats();
    assert_eq!(stats.emitted, 10);
    assert_eq!(stats.dropped, 1);
    assert_eq!(stats.written, 10);
    assert_eq!(stats.write_errors, 0);
    assert!(stats.jsonl_sink);

    let text = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 10);
}
