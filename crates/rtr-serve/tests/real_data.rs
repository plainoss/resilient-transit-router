//! `#[ignore]` real-data smoke test over `RTR_GTFS_DIR` (+ optional `RTR_RT_FILE`).
//!
//! ```text
//! RTR_GTFS_DIR=<dir with fv_free.zip + rv_free.zip> [RTR_RT_FILE=<frame.pb>] \
//!   cargo test -p rtr-serve --test real_data --release -- --ignored --nocapture
//! ```
//!
//! Skips cleanly when `RTR_GTFS_DIR` is unset. Uses an ephemeral loopback port
//! and a manual clock fixed on the data's service date (`2026-12-22`, override
//! with `RTR_SERVICE_DATE=YYYY-MM-DD`). Never queries any live service.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::sync::Arc;
use std::time::Instant;

use common::*;
use rtr_serve::{FileRtSource, ReloadSource, RtFrameSource, ServeConfig, refresh_once};

#[tokio::test]
#[ignore = "requires RTR_GTFS_DIR with real DE fv_free.zip + rv_free.zip"]
async fn real_data_end_to_end_smoke() {
    let Ok(dir) = std::env::var("RTR_GTFS_DIR") else {
        eprintln!("skipping: RTR_GTFS_DIR not set");
        return;
    };
    let date = std::env::var("RTR_SERVICE_DATE")
        .ok()
        .and_then(|s| chrono::NaiveDate::parse_from_str(&s, "%Y-%m-%d").ok())
        .unwrap_or_else(|| chrono::NaiveDate::from_ymd_opt(2026, 12, 22).unwrap());
    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        config: ServeConfig {
            allow_no_forecast: true,
            ..ServeConfig::default()
        },
        reload_source: Some(ReloadSource {
            gtfs_dir: dir.into(),
            service_dates: vec![date],
        }),
        ..HarnessOpts::default()
    })
    .await;

    let t0 = Instant::now();
    let rl = http(h.admin, "POST", "/admin/reload", None, &[]).await;
    assert_eq!(rl.status, 200, "{}", rl.body);
    let rl = rl.json();
    eprintln!(
        "reload: stops={} clusters={} trips={} in {} ms (wall {:?})",
        rl["stops"],
        rl["clusters"],
        rl["trips"],
        rl["elapsed_ms"],
        t0.elapsed()
    );
    assert!(rl["stops"].as_u64().unwrap() > 1000);

    if let Ok(rt) = std::env::var("RTR_RT_FILE") {
        let src: Arc<dyn RtFrameSource> = Arc::new(FileRtSource::new(rt));
        let out = refresh_once(&h.state, &src).await.expect("rt refresh");
        eprintln!("rt: {out:?}");
        let j = h.get("/api/health").await.json();
        eprintln!(
            "health: active_delayed={} cumulative={} reason={}",
            j["active_delayed_trips"], j["cumulative_delayed_today"], j["degraded_reason"]
        );
    }

    let r = h.get("/readyz").await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["mode"], "no_forecast_allowed");

    let st = h.get("/api/stations?q=frankfurt&limit=3").await.json();
    eprintln!("stations: {st}");
    assert!(!st.as_array().unwrap().is_empty());

    // Frankfurt(Main)Hbf (2or8) -> München Hbf (11vv), 10:00-13:00 UTC window.
    let t1 = Instant::now();
    let r = h.get(&h.route_path("&mode=flex")).await;
    let route_elapsed = t1.elapsed();
    eprintln!("route FRA->MUC: status={} in {:?}", r.status, route_elapsed);
    if r.status == 404 {
        eprintln!("skipping route assertions: stop ids 2or8/11vv absent in this feed set");
        h.stop().await;
        return;
    }
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(
        route_elapsed.as_secs_f64() < 5.0,
        "FRA->MUC route query took too long: {route_elapsed:?}"
    );
    let j = r.json();
    assert_eq!(j["forecast_availability"]["status"], "missing");
    assert!(r.headers.contains_key("x-rtr-replay-manifest"));
    let itins = j["itineraries"].as_array().unwrap();
    assert!(!itins.is_empty(), "expected non-empty FRA->MUC itineraries");
    for it in itins {
        assert!(
            it["metrics"]["p90_duration_min"].is_null(),
            "no fabricated quantiles"
        );
    }
    eprintln!("itineraries: {}", itins.len());
    h.stop().await;
}
