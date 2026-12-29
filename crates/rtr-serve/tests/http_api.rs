//! HTTP integration tests on ephemeral `127.0.0.1:0` listeners.
//! (Never touches `:8080` / `:8082` / `:8090`.)

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::sync::Arc;

use common::*;
use rtr_core::{QueryRequest, RiskProfile, SchedEpoch, StudentNu, TicketMode, WalkPace};
use rtr_routing::{ForecastAvailability, ForecastSnapshotMeta, InMemoryForecastSource};
use rtr_serve::{FileRtSource, RtFrameSource, ServeConfig, refresh_once};
use serde_json::Value;

fn rt_source(h: &Harness) -> (Arc<dyn RtFrameSource>, std::path::PathBuf) {
    let path = h.dir.path().join("rt.pb");
    (Arc::new(FileRtSource::new(&path)), path)
}

fn fresh_forecast(h: &Harness) {
    // generated_at = None => never ages out (explicit "no clock" test model).
    install_forecast(
        &h.state,
        forecast_source(&h.tt(), None, 0.05, 5.0, "bundle-A"),
    );
}

#[tokio::test]
async fn livez_is_200_even_when_timetable_unloaded() {
    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        ..HarnessOpts::default()
    })
    .await;
    let r = h.get("/livez").await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["status"], "alive");
    let ready = h.get("/readyz").await;
    assert_eq!(ready.status, 503);
    assert_eq!(ready.json()["degraded_reason"], "missing_feed");
    assert_eq!(h.get("/api/stations?q=x").await.status, 503);
    h.stop().await;
}

#[tokio::test]
async fn readyz_healthy_with_fresh_forecast() {
    let h = Harness::default().await;
    fresh_forecast(&h);
    let r = h.get("/readyz").await;
    assert_eq!(r.status, 200, "{}", r.body);
    let j = r.json();
    assert_eq!(j["ready"], true);
    assert_eq!(j["degraded"], false);
    assert_eq!(j["degraded_reason"], "none");
    assert_eq!(j["mode"], "full");
    assert_eq!(j["forecast"]["availability"]["status"], "available");
    assert_eq!(j["forecast"]["bundle_sha256"], "bundle-A");
    assert!(j["generations"]["timetable"].as_u64().unwrap() >= 1);
    h.stop().await;
}

#[tokio::test]
async fn readyz_forecast_stale_after_900s_and_recovers() {
    let h = Harness::default().await;
    let tt = h.tt();
    let now = at(9, 0);
    install_forecast(
        &h.state,
        forecast_source(&tt, Some(now - 1000), 0.05, 5.0, "old"),
    );
    let r = h.get("/readyz").await;
    assert_eq!(r.status, 503);
    let j = r.json();
    assert_eq!(j["degraded_reason"], "forecast_stale");
    assert_eq!(j["ready"], false);
    assert_eq!(j["forecast"]["age_sec"], 1000);

    // Exactly at the boundary the snapshot is still fresh (> 900 s is stale).
    install_forecast(
        &h.state,
        forecast_source(&tt, Some(now - 900), 0.05, 5.0, "edge"),
    );
    assert_eq!(h.get("/readyz").await.status, 200);

    // Time passing alone makes a previously fresh forecast stale.
    h.clock.advance(1);
    let r = h.get("/readyz").await;
    assert_eq!(r.status, 503);
    assert_eq!(r.json()["degraded_reason"], "forecast_stale");

    install_forecast(
        &h.state,
        forecast_source(&tt, Some(h.clock.now_epoch_sec_i64()), 0.05, 5.0, "new"),
    );
    assert_eq!(h.get("/readyz").await.status, 200);
    h.stop().await;
}

trait ClockExt {
    fn now_epoch_sec_i64(&self) -> i64;
}
impl ClockExt for ManualClock {
    fn now_epoch_sec_i64(&self) -> i64 {
        use rtr_core::Clock;
        self.now_epoch_sec().get()
    }
}

#[tokio::test]
async fn readyz_rt_frozen_uses_content_hash_not_fetch_time() {
    let h = Harness::start(HarnessOpts {
        config: ServeConfig {
            require_rt: true,
            ..ServeConfig::default()
        },
        ..HarnessOpts::default()
    })
    .await;
    fresh_forecast(&h);
    // RT required but never received.
    let r = h.get("/readyz").await;
    assert_eq!(r.status, 503);
    assert_eq!(r.json()["degraded_reason"], "missing_feed");

    let (src, path) = rt_source(&h);
    std::fs::write(&path, rt_frame("t_ice22", 120, at(9, 0))).unwrap();
    refresh_once(&h.state, &src).await.unwrap();
    assert_eq!(h.get("/readyz").await.status, 200);

    // Same bytes re-fetched 1000 s later: HTTP-200-style refetch must NOT count.
    h.clock.advance(1000);
    let out = refresh_once(&h.state, &src).await.unwrap();
    assert!(!out.changed);
    let r = h.get("/readyz").await;
    assert_eq!(r.status, 503);
    assert_eq!(r.json()["degraded_reason"], "rt_frozen");
    let health = h.get("/api/health").await.json();
    assert_eq!(health["degraded_reason"], "rt_frozen");
    let feed = &health["feeds"][0];
    assert!(
        feed["last_fetched_ts"].as_i64().unwrap() > feed["last_entity_change_ts"].as_i64().unwrap()
    );

    // A changed payload advances last_entity_change_ts and clears the freeze.
    std::fs::write(&path, rt_frame("t_ice22", 180, at(9, 16))).unwrap();
    let out = refresh_once(&h.state, &src).await.unwrap();
    assert!(out.changed);
    assert_eq!(h.get("/readyz").await.status, 200);
    h.stop().await;
}

#[tokio::test]
async fn readyz_allow_no_forecast_is_ready_but_explicitly_degraded() {
    // Without the flag a missing forecast fails readiness.
    let strict = Harness::default().await;
    let r = strict.get("/readyz").await;
    assert_eq!(r.status, 503);
    assert_eq!(r.json()["degraded_reason"], "forecast_stale");
    assert_eq!(r.json()["forecast"]["availability"]["status"], "missing");
    strict.stop().await;

    let h = Harness::start(HarnessOpts {
        config: ServeConfig {
            allow_no_forecast: true,
            ..ServeConfig::default()
        },
        ..HarnessOpts::default()
    })
    .await;
    let r = h.get("/readyz").await;
    assert_eq!(r.status, 200);
    let j = r.json();
    assert_eq!(j["ready"], true);
    assert_eq!(j["degraded"], true);
    assert_eq!(j["mode"], "no_forecast_allowed");
    assert!(
        j["degraded_flags"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f == "no_forecast_allowed")
    );
    // A *stale* forecast still fails even with the flag.
    install_forecast(
        &h.state,
        forecast_source(&h.tt(), Some(at(9, 0) - 5000), 0.05, 5.0, "stale"),
    );
    assert_eq!(h.get("/readyz").await.status, 503);
    h.stop().await;
}

#[tokio::test]
async fn model_checksum_failure_surfaces_in_readyz() {
    let h = Harness::default().await;
    fresh_forecast(&h);
    h.state.world.set_model_checksum_failed(true);
    let r = h.get("/readyz").await;
    assert_eq!(r.status, 503);
    assert_eq!(r.json()["degraded_reason"], "model_checksum_failed");
    h.state.world.set_model_checksum_failed(false);
    assert_eq!(h.get("/readyz").await.status, 200);
    h.stop().await;
}

#[tokio::test]
async fn health_separates_active_from_cumulative_delayed_trips() {
    let h = Harness::default().await;
    fresh_forecast(&h);
    let (src, path) = rt_source(&h);
    std::fs::write(&path, rt_frame("t_ice22", 300, at(9, 0))).unwrap();
    let out = refresh_once(&h.state, &src).await.unwrap();
    assert_eq!(out.matched_trips, 1);

    let j = h.get("/api/health").await.json();
    assert_eq!(j["active_delayed_trips"], 1);
    assert_eq!(j["cumulative_delayed_today"], 1);
    assert_eq!(j["feeds"][0]["feed_id"], "gtfs_rt");
    assert_eq!(j["feeds"][0]["last_entity_change_ts"], at(9, 0));
    assert!(j["generations"]["overlay"].as_u64().unwrap() >= 2);
    assert_eq!(j["timetable"]["loaded"], true);

    // After ICE 22 (arr 14:40 +5 min) has completed it is no longer *active*,
    // but it stays in the cumulative count: the two counters diverge once the
    // next RT refresh updates the cached health counters.
    h.clock.set(at(16, 0));
    refresh_once(&h.state, &src).await.unwrap();
    let j = h.get("/api/health").await.json();
    assert_eq!(j["active_delayed_trips"], 0);
    assert_eq!(j["cumulative_delayed_today"], 1);
    h.stop().await;
}

#[tokio::test]
async fn stations_search_returns_hub_suggestions() {
    let h = Harness::default().await;
    let r = h.get("/api/stations?q=frank&limit=5").await;
    assert_eq!(r.status, 200);
    let arr = r.json();
    let arr = arr.as_array().unwrap();
    assert_eq!(arr.len(), 1);
    assert_eq!(arr[0]["name"], "Frankfurt(Main)Hbf");
    assert_eq!(arr[0]["anchor_stop_id"], "2or8");
    let none = h.get("/api/stations?q=zzzzzz").await.json();
    assert!(none.as_array().unwrap().is_empty());
    // limit=0 clamps to 1; limit=99999 clamps to 50; empty q lists top hubs.
    let top = h.get("/api/stations?limit=0").await.json();
    assert_eq!(top.as_array().unwrap().len(), 1);
    let capped = h.get("/api/stations?limit=99999").await;
    assert_eq!(capped.status, 200);
    assert!(capped.json().as_array().unwrap().len() <= 50);
    for bad in ["/api/stations?limit=abc", "/api/stations?limit=-5"] {
        let err = h.get(bad).await;
        assert_eq!(err.status, 400, "{bad}: {}", err.body);
        let ct = err.headers.get("content-type").cloned().unwrap_or_default();
        assert!(
            ct.contains("application/json"),
            "{bad}: expected JSON content-type, got {ct:?}"
        );
        let ej = err.json();
        assert!(ej["error"].is_string(), "{bad}: missing error in {ej}");
        assert!(ej["message"].is_string(), "{bad}: missing message in {ej}");
    }
    h.stop().await;
}

fn quantile_fields(itin: &Value) -> Vec<&Value> {
    let m = &itin["metrics"];
    [
        "p10_duration_min",
        "p50_duration_min",
        "p80_duration_min",
        "p90_duration_min",
        "p95_duration_min",
        "cvar90_duration_min",
        "entropic_score_min",
        "expected_duration_min",
    ]
    .iter()
    .map(|k| &m[*k])
    .collect()
}

#[tokio::test]
async fn route_get_without_forecast_has_zero_fabricated_quantiles() {
    let h = Harness::default().await;
    let r = h.get(&h.route_path("")).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let j = r.json();
    assert_eq!(j["forecast_availability"]["status"], "missing");
    assert_eq!(j["degraded"], true);
    assert!(
        j["degraded_flags"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f == "forecast_missing")
    );
    let its = j["itineraries"].as_array().unwrap();
    assert!(its.len() >= 2, "{its:?}");
    for it in its {
        assert_eq!(it["metrics"]["has_forecast"], false);
        for q in quantile_fields(it) {
            assert!(q.is_null(), "fabricated quantile leaked: {q}");
        }
        for leg in it["legs"].as_array().unwrap() {
            assert_eq!(leg["has_forecast"], false);
            assert!(leg["p_cancel"].is_null() && leg["p_delay_gt15"].is_null());
        }
    }
    // No literal placeholder offsets anywhere in the payload.
    for banned in [
        "\"p80_duration_min\":5",
        "\"p90_duration_min\":10",
        "\"p95_duration_min\":15",
        "\"cvar90_duration_min\":12",
    ] {
        assert!(!r.body.contains(banned), "found {banned}");
    }
    h.stop().await;
}

#[tokio::test]
async fn route_get_stamps_replay_manifest_with_six_inputs() {
    let h = Harness::start(HarnessOpts {
        config: ServeConfig {
            static_config_hashes: rtr_serve::load_static_config_hashes(None),
            ..ServeConfig::default()
        },
        ..HarnessOpts::default()
    })
    .await;
    fresh_forecast(&h);
    let (src, path) = rt_source(&h);
    std::fs::write(&path, rt_frame("t_ice22", 60, at(9, 0))).unwrap();
    refresh_once(&h.state, &src).await.unwrap();

    let r = h.get(&h.route_path("")).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let hdr = r
        .headers
        .get("x-rtr-replay-manifest")
        .expect("manifest header");
    assert_eq!(hdr.len(), 64);
    let j = r.json();
    let m = &j["replay_manifest"];
    assert_eq!(m["stamp_sha256"], hdr.as_str());
    let inputs = &m["inputs"];
    // 1. feed content hashes (static + RT payload)
    let feeds = inputs["feed_content_hashes"].as_array().unwrap();
    assert!(
        feeds
            .iter()
            .any(|f| f[0] == "static:fv_free" && f[1].as_str().unwrap().len() == 64)
    );
    assert!(feeds.iter().any(|f| f[0] == "rt:gtfs_rt"));
    // 2. rtrm bundle hash
    assert_eq!(inputs["rtrm_bundle_hash"], "bundle-A");
    // 3. wall clock
    assert_eq!(inputs["wall_clock_now"], at(9, 0));
    // 4. calib WAL offset
    assert_eq!(inputs["calib_wal_offset"], 0);
    // 5. four static configs
    let cfgs = inputs["static_config_hashes"].as_array().unwrap();
    let names: Vec<&str> = cfgs.iter().map(|c| c[0].as_str().unwrap()).collect();
    assert_eq!(
        names,
        [
            "transfer_times",
            "systemanschluss_holds",
            "hub_platforms",
            "calendar_ferien_de"
        ]
    );
    // 6. RNG + ISA/thread mode
    assert!(
        inputs["rng_algo_and_seed"]
            .as_str()
            .unwrap()
            .starts_with("xoshiro256ss")
    );
    assert!(
        inputs["isa_thread_mode"]
            .as_str()
            .unwrap()
            .contains("routing_threads=")
    );
    // generation ids of the three inner Arcs
    let g = &m["generations"];
    assert!(g["timetable"].as_u64().unwrap() >= 1);
    assert!(g["overlay"].as_u64().unwrap() >= 2);
    assert!(g["forecast"].as_u64().unwrap() >= 1);
    assert_eq!(j["generations"], *g);

    // Deterministic: same snapshot + same clock => identical stamp & itineraries.
    let r2 = h.get(&h.route_path("")).await;
    assert_eq!(
        r2.headers.get("x-rtr-replay-manifest"),
        r.headers.get("x-rtr-replay-manifest")
    );
    let ids = |v: &Value| -> Vec<Value> {
        v["itineraries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["id"].clone())
            .collect()
    };
    assert_eq!(ids(&r2.json()), ids(&j));

    // Advancing wall-clock changes input 3 and therefore the stamp.
    h.clock.advance(60);
    let r3 = h.get(&h.route_path("")).await;
    assert_ne!(
        r3.headers.get("x-rtr-replay-manifest"),
        r.headers.get("x-rtr-replay-manifest")
    );
    h.stop().await;
}

#[tokio::test]
async fn transfer_fallbacks_are_self_consistent_and_share_one_reference_arrival() {
    let h = Harness::default().await;
    let tt = build_transfer_timetable();
    // Incoming train is often late (30% > 15 min), outgoing trains are reliable.
    let mut src = InMemoryForecastSource::new(ForecastSnapshotMeta {
        availability: ForecastAvailability::Available,
        generated_at: None,
        bundle_sha256: Some("transfer".to_string()),
        copula_nu: StudentNu::new(4.5).unwrap(),
    });
    src.insert(juid_of(&tt, "t_in"), 2, stop_forecast(0.0, 0.30, 8.0, 25.0));
    for t in ["t_out1", "t_out2", "t_out3"] {
        src.insert(juid_of(&tt, t), 2, stop_forecast(0.0, 0.02, 1.0, 6.0));
    }
    h.state.world.install_timetable(Arc::new(tt));
    install_forecast(&h.state, src);

    let path = format!(
        "/api/route?from=aaaa&to=cccc&min_dep={}&max_dep={}&mode=flex",
        at(9, 55),
        at(10, 5)
    );
    let j = h.get(&path).await.json();
    let its = j["itineraries"].as_array().unwrap();
    let it = its
        .iter()
        .find(|i| i["legs"][1]["sched_dep"].as_i64() == Some(at(10, 38)))
        .unwrap_or_else(|| panic!("itinerary via the 10:38 train missing: {j}"));
    let tn = &it["transfer_nodes"][0];
    let catch = tn["catch_prob"].as_f64().unwrap();
    assert!(catch < 0.9, "scenario must be miss-prone, catch={catch}");
    let fbs = tn["fallbacks"].as_array().unwrap();
    assert!(!fbs.is_empty(), "no fallback offered: {tn}");

    // 1. Per transfer: P(catch) + sum of the fallbacks' conditional shares == 1.
    let sum_trigger: f64 = fbs
        .iter()
        .map(|f| f["trigger_prob"].as_f64().unwrap())
        .sum();
    assert!(
        (catch + sum_trigger - 1.0).abs() < 1e-6,
        "catch {catch} + sum(trigger) {sum_trigger} must be 1: {tn}"
    );

    // 2. For the first transfer the overall share equals the conditional one up to the (1%)
    //    chance that the origin train is cancelled and the transfer is never reached.
    for f in fbs {
        let trig = f["trigger_prob"].as_f64().unwrap();
        let joint = f["joint_prob"].as_f64().unwrap();
        assert!(joint <= trig + 1e-12 && joint >= 0.0);
    }

    // 3. One reference arrival: "+N m later" is scheduled fallback arrival minus the scheduled
    //    plan arrival, and the expected variant is measured against the same plan arrival
    //    (not against the itinerary-level Monte-Carlo mean).
    let plan_arr = it["arr_min"].as_i64().unwrap();
    let plan_eff_arr = it["effective_arr_min"].as_f64().unwrap_or(plan_arr as f64);
    for f in fbs {
        let sched = f["scheduled_final_arr_min"].as_i64().unwrap();
        assert_eq!(f["later_than_plan_min"].as_i64().unwrap(), sched - plan_arr);
        let exp_added = f["expected_added_delay_min"].as_f64().unwrap();
        let exp_arr = f["expected_final_arr_min"].as_f64().unwrap();
        assert!((exp_added - (exp_arr - plan_eff_arr)).abs() < 1e-6, "{f}");
    }
    // The first fallback is the 11:08 train: 30 minutes later than the planned 11:38 arrival.
    assert_eq!(fbs[0]["later_than_plan_min"], 30);
    h.stop().await;
}

#[tokio::test]
async fn route_with_forecast_reports_real_metrics() {
    let h = Harness::default().await;
    fresh_forecast(&h);
    let j = h
        .get(&h.route_path("&risk=p90&walk_pace=relaxed3&max_transfers=3"))
        .await
        .json();
    assert_eq!(j["forecast_availability"]["status"], "available");
    assert_eq!(j["risk_profile"], "p90");
    assert_eq!(j["walk_pace"], "relaxed3");
    assert_eq!(j["theta"], 0.075);
    let its = j["itineraries"].as_array().unwrap();
    assert!(its.iter().all(|i| i["metrics"]["has_forecast"] == true));
    assert!(
        its.iter()
            .all(|i| i["metrics"]["p90_duration_min"].is_number())
    );
    h.stop().await;
}

/// Forecast snapshot that is `Available` but covers no stop event at all (e.g. every trip is
/// outside the live inference window).
fn empty_available_forecast(h: &Harness) {
    install_forecast(
        &h.state,
        InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: None,
            bundle_sha256: Some("empty".to_string()),
            copula_nu: StudentNu::new(4.5).unwrap(),
        }),
    );
}

fn forecast_status_of(j: &Value) -> Vec<(String, Option<i64>, Vec<Option<String>>)> {
    j["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|it| {
            (
                it["forecast_status"].as_str().unwrap().to_string(),
                it["forecast_opens_in_min"].as_i64(),
                it["legs"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|l| l["forecast_reason"].as_str().map(str::to_string))
                    .collect(),
            )
        })
        .collect()
}

#[tokio::test]
async fn forecast_status_explains_why_an_itinerary_has_no_forecast() {
    // Fixture (Europe/Berlin day 2026-12-22): ICE 22 11:20-14:40, RE 70 11:30-16:00,
    // ICE 11 11:50-15:16 (UTC offsets are irrelevant: the epochs are UTC).
    // 1. Fully covered => `full`, no per-leg reason.
    let h = Harness::default().await;
    fresh_forecast(&h);
    let st = forecast_status_of(&h.get(&h.route_path("")).await.json());
    assert!(!st.is_empty());
    for (status, opens, reasons) in &st {
        assert_eq!(status, "full");
        assert_eq!(*opens, None);
        assert!(reasons.iter().all(Option::is_none));
    }

    // 2. Forecast model available but nothing inferred for these trips; they depart within the
    //    (default 36 h) horizon => `not_covered`, never a silent "No forecast".
    empty_available_forecast(&h);
    let st = forecast_status_of(&h.get(&h.route_path("")).await.json());
    for (status, opens, reasons) in &st {
        assert_eq!(status, "not_covered");
        assert_eq!(*opens, None);
        assert!(reasons.iter().all(|r| r.as_deref() == Some("not_covered")));
    }

    // 3. Clock moves past the trips' arrival => `completed` / `in_progress` (ICE 22 arrived 14:40,
    //    ICE 11 15:16 and RE 70 16:00 are still running at 15:00).
    h.clock.set(at(15, 0));
    empty_available_forecast(&h);
    let j = h.get(&h.route_path("")).await.json();
    for it in j["itineraries"].as_array().unwrap() {
        let line = it["legs"][0]["line_name"].as_str().unwrap();
        let status = it["forecast_status"].as_str().unwrap();
        let reason = it["legs"][0]["forecast_reason"].as_str().unwrap();
        match line {
            "ICE 22" => assert_eq!((status, reason), ("completed", "completed")),
            "ICE 11" | "RE 70" => assert_eq!((status, reason), ("in_progress", "not_covered")),
            other => panic!("unexpected line {other}"),
        }
    }
    h.stop().await;

    // 4. Departing beyond the forecast horizon => `beyond_horizon` + minutes until it opens.
    let h = Harness::start(HarnessOpts {
        config: ServeConfig {
            forecast_horizon_sec: 3600,
            ..ServeConfig::default()
        },
        ..HarnessOpts::default()
    })
    .await;
    empty_available_forecast(&h);
    let j = h.get(&h.route_path("")).await.json();
    let now = at(9, 0);
    for it in j["itineraries"].as_array().unwrap() {
        assert_eq!(it["forecast_status"], "beyond_horizon");
        let alight = it["legs"][0]["sched_arr"].as_i64().unwrap();
        let expect = (alight - 3600 - now + 59) / 60;
        assert_eq!(it["forecast_opens_in_min"].as_i64().unwrap(), expect);
        assert_eq!(it["legs"][0]["forecast_reason"], "beyond_horizon");
    }
    h.stop().await;

    // 5. No model at all => `model_unavailable` (distinct from the time-based reasons).
    let h = Harness::start(HarnessOpts {
        config: ServeConfig {
            allow_no_forecast: true,
            ..ServeConfig::default()
        },
        ..HarnessOpts::default()
    })
    .await;
    let st = forecast_status_of(&h.get(&h.route_path("")).await.json());
    assert!(!st.is_empty());
    for (status, _, reasons) in &st {
        assert_eq!(status, "model_unavailable");
        assert!(
            reasons
                .iter()
                .all(|r| r.as_deref() == Some("model_unavailable"))
        );
    }
    h.stop().await;
}

fn lines(j: &Value) -> Vec<String> {
    j["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|i| i["legs"].as_array().unwrap().iter())
        .map(|l| l["line_name"].as_str().unwrap().to_string())
        .collect()
}

#[tokio::test]
async fn route_mode_regional_excludes_long_distance() {
    let h = Harness::default().await;
    let flex = h.get(&h.route_path("&mode=flex")).await.json();
    assert!(lines(&flex).iter().any(|l| l == "ICE 22"));
    let reg = h.get(&h.route_path("&mode=regional")).await;
    assert_eq!(reg.status, 200);
    let reg = reg.json();
    assert_eq!(reg["mode"], "regional");
    let l = lines(&reg);
    assert!(!l.is_empty());
    assert!(l.iter().all(|n| n == "RE 70"), "{l:?}");
    h.stop().await;
}

#[tokio::test]
async fn route_post_typed_query_request_and_rt_delay_does_not_rewrite_schedule() {
    let h = Harness::default().await;
    fresh_forecast(&h);
    let (src, path) = rt_source(&h);
    std::fs::write(&path, rt_frame("t_ice22", 600, at(9, 0))).unwrap();
    refresh_once(&h.state, &src).await.unwrap();

    let req = QueryRequest {
        origin: h.fra.clone().unwrap(),
        destination: h.muc.clone().unwrap(),
        min_dep: SchedEpoch::from_utc(at(10, 0)),
        max_dep: SchedEpoch::from_utc(at(13, 0)),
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
    };
    let body = serde_json::to_string(&req).unwrap();
    let r = http(h.public, "POST", "/api/route", Some(&body), &[]).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(r.headers.contains_key("x-rtr-replay-manifest"));
    let j = r.json();
    assert_eq!(j["origin"], "e1:2or8");
    let ice22 = j["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["legs"][0]["line_name"] == "ICE 22")
        .expect("ICE 22 itinerary");
    let leg = &ice22["legs"][0];
    assert_eq!(
        leg["sched_dep"],
        at(11, 20),
        "schedule must never be overwritten by RT"
    );
    assert_eq!(leg["dep_delay_sec"], 600);
    assert_eq!(leg["rt_dep"], at(11, 30));

    // GET adapter and POST produce the same itinerary ids for the same query.
    let g = h.get(&h.route_path("")).await.json();
    let ids = |v: &Value| -> Vec<String> {
        let mut x: Vec<String> = v["itineraries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["id"].as_str().unwrap().to_string())
            .collect();
        x.sort();
        x
    };
    assert_eq!(ids(&g), ids(&j));
    h.stop().await;
}

#[tokio::test]
async fn route_include_alternatives_false_returns_single_itinerary() {
    let h = Harness::default().await;
    let all = h.get(&h.route_path("")).await.json();
    assert!(all["itineraries"].as_array().unwrap().len() >= 2);
    assert_eq!(all["alternatives_included"], true);
    let one = h.get(&h.route_path("&alternatives=false")).await.json();
    assert_eq!(one["itineraries"].as_array().unwrap().len(), 1);
    assert_eq!(one["alternatives_included"], false);
    h.stop().await;
}

#[tokio::test]
async fn route_invalid_requests_are_400_or_404() {
    let h = Harness::default().await;
    let post = |body: String| {
        let addr = h.public;
        async move { http(addr, "POST", "/api/route", Some(&body), &[]).await }
    };
    // Garbage / wrongly typed JSON.
    assert_eq!(post("not json".to_string()).await.status, 400);
    assert_eq!(post(r#"{"origin":"bogus"}"#.to_string()).await.status, 400);
    let err = post("{}".to_string()).await.json();
    assert_eq!(err["error"], "invalid_query");

    let fra = h.fra.clone().unwrap();
    let muc = h.muc.clone().unwrap();
    let base = QueryRequest {
        origin: fra.clone(),
        destination: muc.clone(),
        min_dep: SchedEpoch::from_utc(at(10, 0)),
        max_dep: SchedEpoch::from_utc(at(13, 0)),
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
    };
    let mut same_od = base.clone();
    same_od.destination = fra.clone();
    assert_eq!(
        post(serde_json::to_string(&same_od).unwrap()).await.status,
        400
    );

    let mut inverted = base.clone();
    inverted.min_dep = SchedEpoch::from_utc(at(14, 0));
    assert_eq!(
        post(serde_json::to_string(&inverted).unwrap()).await.status,
        400
    );

    let mut too_many = base.clone();
    too_many.max_transfers = 99;
    assert_eq!(
        post(serde_json::to_string(&too_many).unwrap()).await.status,
        400
    );

    let mut huge_window = base.clone();
    huge_window.max_dep = SchedEpoch::from_utc(at(10, 0) + 10 * 24 * 3600);
    assert_eq!(
        post(serde_json::to_string(&huge_window).unwrap())
            .await
            .status,
        400
    );

    // theta = -1 is rejected by QueryRequest::validate.
    let mut v = serde_json::to_value(&base).unwrap();
    v["theta"] = serde_json::json!(-1.0);
    assert_eq!(post(v.to_string()).await.status, 400);

    // Unknown cluster => 404 (valid shape, missing entity).
    let mut ghost = serde_json::to_value(&base).unwrap();
    ghost["origin"] = serde_json::json!({"epoch": 9, "anchor_id": "nope"});
    assert_eq!(post(ghost.to_string()).await.status, 404);

    // GET adapter validation.
    assert_eq!(h.get("/api/route?from=2or8").await.status, 400);
    assert_eq!(h.get(&h.route_path("&mode=bogus")).await.status, 400);
    assert_eq!(h.get(&h.route_path("&walk_pace=bogus")).await.status, 400);
    assert_eq!(h.get(&h.route_path("&risk=bogus")).await.status, 400);
    assert_eq!(h.get(&h.route_path("&theta=NaN")).await.status, 400);
    assert_eq!(h.get(&h.route_path("&max_transfers=99")).await.status, 400);
    assert_eq!(
        h.get(&h.route_path("&alternatives=maybe")).await.status,
        400
    );
    assert_eq!(h.get("/api/route?from=2or8&to=2or8").await.status, 400);
    assert_eq!(
        h.get("/api/route?from=2or8&to=nowhere-land").await.status,
        404
    );
    // Unknown API path is JSON 404, never the SPA shell.
    let nf = h.get("/api/nope").await;
    assert_eq!(nf.status, 404);
    assert_eq!(nf.json()["error"], "not_found");
    // Oversized body is rejected before parsing.
    let big = "x".repeat(128 * 1024);
    assert_eq!(
        http(h.public, "POST", "/api/route", Some(&big), &[])
            .await
            .status,
        413
    );
    h.stop().await;
}

#[tokio::test]
async fn route_get_resolves_hhmm_in_origin_timezone() {
    let h = Harness::default().await;
    // 2026-12-22 in Europe/Berlin is UTC+1: 11:00-13:00 local == 10:00-12:00 UTC,
    // so ICE 22 (11:20 UTC) is inside and ICE 11 (11:50 UTC) is inside,
    // but a 12:00-13:00 local window (11:00-12:00 UTC) excludes nothing at 11:20...
    let r = h
        .get("/api/route?from=2or8&to=11vv&date=2026-12-22&min_dep=12:30&max_dep=13:00&alternatives=true")
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    let j = r.json();
    // 12:30 local == 11:30 UTC: ICE 22 @ 11:20 UTC is outside the window.
    let l = lines(&j);
    assert!(!l.iter().any(|n| n == "ICE 22"), "{l:?}");
    assert!(l.iter().any(|n| n == "ICE 11" || n == "RE 70"), "{l:?}");
    assert_eq!(
        h.get("/api/route?from=2or8&to=11vv&min_dep=25:99")
            .await
            .status,
        400
    );
    assert_eq!(
        h.get("/api/route?from=2or8&to=11vv&date=22.12.2026")
            .await
            .status,
        400
    );
    h.stop().await;
}

#[tokio::test]
async fn route_date_param_pins_service_day_anchor_past_midnight() {
    let h = Harness::default().await;
    // Baseline: no `date` -> the anchor follows the calendar day of `min_dep` (2026-12-22).
    let base = h.get(&h.route_path("")).await;
    assert_eq!(base.status, 200, "{}", base.body);
    let bj = base.json();
    assert_eq!(bj["date"], "2026-12-22");
    let base_deps: Vec<i64> = bj["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["dep_min"].as_i64().unwrap())
        .collect();
    assert!(!base_deps.is_empty());
    assert!(
        base_deps.iter().all(|d| (0..1440).contains(d)),
        "{base_deps:?}"
    );

    // Same window, but pinned to the previous service day: a paging client that asked for
    // service day 2026-12-21 and a window past its local midnight must get `dep_min`
    // relative to 2026-12-21 (i.e. shifted by exactly one day), not re-anchored.
    let pinned = h.get(&h.route_path("&date=2026-12-21")).await;
    assert_eq!(pinned.status, 200, "{}", pinned.body);
    let pj = pinned.json();
    assert_eq!(pj["date"], "2026-12-21");
    let pinned_deps: Vec<i64> = pj["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["dep_min"].as_i64().unwrap())
        .collect();
    let mut shifted: Vec<i64> = base_deps.iter().map(|d| d + 1440).collect();
    shifted.sort_unstable();
    let mut got = pinned_deps.clone();
    got.sort_unstable();
    assert_eq!(got, shifted);
    let it = &pj["itineraries"][0];
    assert_eq!(it["scheduled_dep_min"], it["dep_min"]);
    assert!(it["dep_min"].as_i64().unwrap() >= 1440);
    assert!(it["arr_min"].as_i64().unwrap() > it["dep_min"].as_i64().unwrap());
    h.stop().await;
}

#[tokio::test]
async fn route_backpressure_returns_503_with_retry_after() {
    let h = Harness::start(HarnessOpts {
        config: ServeConfig {
            max_concurrent_routes: 1,
            ..ServeConfig::default()
        },
        ..HarnessOpts::default()
    })
    .await;
    let held = Arc::clone(&h.state.route_gate).try_acquire_owned().unwrap();
    let r = h.get(&h.route_path("")).await;
    assert_eq!(r.status, 503);
    assert_eq!(r.headers.get("retry-after").map(String::as_str), Some("1"));
    assert_eq!(r.json()["error"], "overloaded");
    assert_eq!(h.state.route_counters().overloaded, 1);
    drop(held);
    assert_eq!(h.get(&h.route_path("")).await.status, 200);
    h.stop().await;
}

#[tokio::test]
async fn admin_routes_are_isolated_from_public_listener() {
    let h = Harness::start(HarnessOpts {
        config: ServeConfig {
            admin_token: Some("s3cret".to_string()),
            ..ServeConfig::default()
        },
        ..HarnessOpts::default()
    })
    .await;
    // Public listener never serves /admin/*.
    for p in ["/admin/status", "/admin/audit-stats"] {
        assert_eq!(h.get(p).await.status, 404, "{p}");
    }
    assert_eq!(
        http(h.public, "POST", "/admin/reload", None, &[])
            .await
            .status,
        404
    );
    // Admin listener never serves the public API.
    for p in ["/api/route?from=2or8&to=11vv", "/api/health", "/livez"] {
        assert_eq!(h.admin_get(p).await.status, 404, "{p}");
    }
    // Token gate.
    assert_eq!(h.admin_get("/admin/status").await.status, 401);
    let bad = http(
        h.admin,
        "GET",
        "/admin/status",
        None,
        &[("Authorization", "Bearer nope")],
    )
    .await;
    assert_eq!(bad.status, 401);
    let auth = [("Authorization", "Bearer s3cret")];
    let ok = http(h.admin, "GET", "/admin/status", None, &auth).await;
    assert_eq!(ok.status, 200);
    let j = ok.json();
    assert_eq!(j["role"], "monolith");
    assert_eq!(j["spa_enabled"], false);
    assert_eq!(j["assessment"]["timetable_loaded"], true);
    assert_eq!(j["shadow"]["compared"], 0);
    assert_eq!(j["audit"]["capacity"], 256);
    let stats = http(h.admin, "GET", "/admin/audit-stats", None, &auth).await;
    assert_eq!(stats.status, 200);
    assert!(stats.json()["emitted"].is_number());
    // No gtfs-dir configured => 400, not a crash.
    let rl = http(h.admin, "POST", "/admin/reload", None, &auth).await;
    assert_eq!(rl.status, 400);
    h.stop().await;
}

#[tokio::test]
async fn admin_reload_loads_synthetic_gtfs_and_swaps_atomically() {
    let fixtures =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/synthetic");
    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        config: ServeConfig {
            allow_no_forecast: true,
            ..ServeConfig::default()
        },
        reload_source: Some(rtr_serve::ReloadSource {
            gtfs_dir: fixtures,
            service_dates: vec![chrono::NaiveDate::from_ymd_opt(2026, 12, 22).unwrap()],
        }),
        ..HarnessOpts::default()
    })
    .await;
    assert_eq!(
        h.get("/readyz").await.json()["degraded_reason"],
        "missing_feed"
    );
    let r = http(h.admin, "POST", "/admin/reload", None, &[]).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let j = r.json();
    assert_eq!(j["timetable_generation"], 1);
    assert!(j["stops"].as_u64().unwrap() > 0);
    assert!(j["trips"].as_u64().unwrap() > 0);
    assert_eq!(j["feeds"].as_array().unwrap().len(), 2);
    assert_eq!(h.get("/readyz").await.status, 200);
    let st = h.get("/api/stations?q=frankfurt").await;
    assert_eq!(st.status, 200);
    assert!(!st.json().as_array().unwrap().is_empty());
    let first = h.state.world.snapshot().unwrap();
    let r2 = http(h.admin, "POST", "/admin/reload", None, &[])
        .await
        .json();
    assert_eq!(r2["timetable_generation"], 2);
    let second = h.state.world.snapshot().unwrap();
    assert!(!Arc::ptr_eq(&first.timetable, &second.timetable));
    // Reload resets the overlay (new TripIdx space) with a newer generation.
    assert!(second.generations.overlay > first.generations.overlay);
    h.stop().await;
}

#[tokio::test]
async fn spa_is_served_when_dist_exists_and_absent_dist_never_fails_startup() {
    let dist = TempDir::new("dist");
    std::fs::write(
        dist.path().join("index.html"),
        "<!doctype html><title>rtr-spa</title>",
    )
    .unwrap();
    std::fs::write(dist.path().join("app.js"), "console.log('spa')").unwrap();
    let h = Harness::start(HarnessOpts {
        config: ServeConfig {
            web_dist: Some(dist.path().to_path_buf()),
            ..ServeConfig::default()
        },
        ..HarnessOpts::default()
    })
    .await;
    let root = h.get("/").await;
    assert_eq!(root.status, 200);
    assert!(root.body.contains("rtr-spa"));
    assert!(h.get("/app.js").await.body.contains("console.log"));
    // Client-side route falls back to index.html.
    assert!(h.get("/trip/deep/link").await.body.contains("rtr-spa"));
    // API + health still win over the SPA fallback; admin is not on this listener.
    assert_eq!(h.get("/livez").await.json()["status"], "alive");
    assert_eq!(h.get("/api").await.status, 404);
    assert_eq!(h.get("/api").await.json()["error"], "not_found");
    assert_eq!(h.get("/api/nope").await.status, 404);
    assert!(!h.get("/admin/status").await.body.contains("assessment"));
    h.stop().await;

    // Missing dist dir (and dir without index.html): startup succeeds, API-only.
    for web_dist in [
        Some(dist.path().join("does-not-exist")),
        Some(dist.path().join("app.js")),
        None,
    ] {
        let h = Harness::start(HarnessOpts {
            config: ServeConfig {
                web_dist,
                ..ServeConfig::default()
            },
            ..HarnessOpts::default()
        })
        .await;
        assert_eq!(h.get("/livez").await.status, 200);
        let r = h.get("/").await;
        assert_eq!(r.status, 404);
        assert_eq!(r.json()["error"], "not_found");
        h.stop().await;
    }
}

#[tokio::test]
async fn degraded_reason_precedence_matches_contract() {
    let h = Harness::start(HarnessOpts {
        config: ServeConfig {
            require_rt: true,
            ..ServeConfig::default()
        },
        ..HarnessOpts::default()
    })
    .await;
    fresh_forecast(&h);
    // Both missing RT feed and model_checksum_failed -> missing_feed wins per doc precedence.
    h.state.world.set_model_checksum_failed(true);
    let r = h.get("/readyz").await;
    assert_eq!(r.status, 503);
    assert_eq!(r.json()["degraded_reason"], "missing_feed");
    h.stop().await;
}

#[tokio::test]
async fn trimmed_empty_min_dep_uses_full_day_span_with_date() {
    let h = Harness::default().await;
    let tt = h.tt();
    let base = rtr_serve::query::RouteParams {
        from: Some(h.fra.as_ref().unwrap().to_string()),
        to: Some(h.muc.as_ref().unwrap().to_string()),
        date: Some("2026-12-22".to_string()),
        min_dep: None,
        max_dep: None,
        ..Default::default()
    };
    let empty_min = rtr_serve::query::RouteParams {
        min_dep: Some("   ".to_string()),
        ..rtr_serve::query::RouteParams {
            from: base.from.clone(),
            to: base.to.clone(),
            date: base.date.clone(),
            ..Default::default()
        }
    };
    let now = h.state.now();
    let req_none = rtr_serve::query::build_query_request(&tt, &base, now).unwrap();
    let req_empty = rtr_serve::query::build_query_request(&tt, &empty_min, now).unwrap();
    assert_eq!(req_none.min_dep, req_empty.min_dep);
    assert_eq!(req_none.max_dep, req_empty.max_dep);
    assert_eq!(req_empty.max_dep.get() - req_empty.min_dep.get(), 24 * 3600);
    h.stop().await;
}

#[tokio::test]
async fn prometheus_metrics_exposes_all_required_series() {
    let h = Harness::default().await;
    fresh_forecast(&h);
    h.state.world.set_calib_wal_offset(4096);
    assert_eq!(h.get(&h.route_path("")).await.status, 200);
    assert_eq!(h.get("/api/route?from=2or8").await.status, 400);

    let r = h.admin_get("/metrics").await;
    assert_eq!(r.status, 200);
    let ct = r.headers.get("content-type").cloned().unwrap_or_default();
    assert!(ct.contains("text/plain"), "unexpected content-type: {ct}");
    for metric in [
        "rtr_route_requests_total",
        "rtr_route_rejected_total",
        "rtr_route_overloaded_total",
        "rtr_active_delayed_trips",
        "rtr_cumulative_delayed_trips",
        "rtr_rt_entity_count",
        "rtr_rt_matched_trips",
        "rtr_skipped_stop_events",
        "rtr_trips_with_skipped_stops",
        "rtr_rt_last_entity_change_ts",
        "rtr_rt_failures_total",
        "rtr_forecast_generation",
        "rtr_forecast_age_sec",
        "rtr_calib_wal_offset",
        "rtr_audit_dropped_total",
        "rtr_audit_written_total",
        "rtr_ready",
    ] {
        assert!(
            r.body.contains(metric),
            "missing metric {metric} in:\n{}",
            r.body
        );
    }
    assert!(r.body.contains("rtr_calib_wal_offset 4096"));
    assert!(r.body.contains("rtr_route_requests_total 2"));
    assert!(r.body.contains("rtr_route_rejected_total 1"));
    assert!(r.body.contains("rtr_ready 1"));
    // Public router must never expose /metrics.
    assert_eq!(h.get("/metrics").await.status, 404);
    h.stop().await;
}

#[tokio::test]
async fn spawn_servers_refuses_non_loopback_admin_bind_without_token() {
    let clock: Arc<dyn rtr_core::Clock> = Arc::new(ManualClock::new(at(9, 0)));
    let (audit, _rx) = rtr_serve::AuditBus::new(8, Arc::clone(&clock));
    let state = rtr_serve::AppState::new(
        ServeConfig {
            admin_token: None,
            ..ServeConfig::default()
        },
        clock,
        audit,
        None,
    )
    .unwrap();
    let public_bind: std::net::SocketAddr = "127.0.0.1:0".parse().unwrap();
    let non_loopback: std::net::SocketAddr = "0.0.0.0:0".parse().unwrap();
    let err =
        match rtr_serve::spawn_servers(Arc::clone(&state), public_bind, Some(non_loopback)).await {
            Ok(handle) => {
                handle.shutdown().await;
                panic!("expected non-loopback admin_bind without token to be refused");
            }
            Err(e) => e,
        };
    assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);
    assert!(err.to_string().contains("RTR_ADMIN_TOKEN"));

    // Empty/whitespace token is also rejected.
    let clock2: Arc<dyn rtr_core::Clock> = Arc::new(ManualClock::new(at(9, 0)));
    let (audit2, _rx2) = rtr_serve::AuditBus::new(8, Arc::clone(&clock2));
    let state2 = rtr_serve::AppState::new(
        ServeConfig {
            admin_token: Some("   ".to_string()),
            ..ServeConfig::default()
        },
        clock2,
        audit2,
        None,
    )
    .unwrap();
    assert!(
        rtr_serve::spawn_servers(state2, public_bind, Some(non_loopback))
            .await
            .is_err()
    );
}

#[tokio::test]
async fn public_responses_include_security_headers() {
    let h = Harness::default().await;
    for path in ["/livez", "/api/health", "/api/unknown-endpoint"] {
        let r = h.get(path).await;
        assert_eq!(
            r.headers.get("x-content-type-options").map(String::as_str),
            Some("nosniff"),
            "{path}"
        );
        assert_eq!(
            r.headers.get("referrer-policy").map(String::as_str),
            Some("no-referrer"),
            "{path}"
        );
        assert_eq!(
            r.headers.get("x-frame-options").map(String::as_str),
            Some("DENY"),
            "{path}"
        );
    }
    h.stop().await;
}

#[tokio::test]
async fn calib_wal_offset_propagates_into_replay_manifest() {
    let h = Harness::default().await;
    fresh_forecast(&h);
    let r0 = h.get(&h.route_path("")).await;
    let stamp0 = r0.json()["replay_manifest"]["stamp_sha256"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        r0.json()["replay_manifest"]["inputs"]["calib_wal_offset"],
        0
    );

    h.state.world.set_calib_wal_offset(12345);
    let r1 = h.get(&h.route_path("")).await;
    let j1 = r1.json();
    assert_eq!(j1["replay_manifest"]["inputs"]["calib_wal_offset"], 12345);
    assert_ne!(
        j1["replay_manifest"]["stamp_sha256"].as_str().unwrap(),
        stamp0
    );
    h.stop().await;
}

struct StubReloader {
    fail: bool,
    calls: std::sync::atomic::AtomicUsize,
}

impl rtr_serve::ModelReloader for StubReloader {
    fn reload(&self) -> Result<rtr_serve::ModelReloadReport, String> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if self.fail {
            Err("bad signature".to_string())
        } else {
            Ok(rtr_serve::ModelReloadReport {
                reloaded: true,
                label: "champion".to_string(),
                bundle_sha256: Some("deadbeef".to_string()),
                challenger_bundle_sha256: None,
                model_checksum_failed: false,
                message: "ok".to_string(),
            })
        }
    }
}

#[tokio::test]
async fn admin_reload_model_and_shadow_promote_rollback() {
    let h = Harness::default().await;
    // Unconfigured reloader => 501.
    let unconf = http(h.admin, "POST", "/admin/reload-model", None, &[]).await;
    assert_eq!(unconf.status, 501);

    // Public router must never serve admin model/shadow endpoints.
    for p in [
        "/admin/reload-model",
        "/admin/shadow-promote",
        "/admin/shadow-rollback",
    ] {
        assert_eq!(http(h.public, "POST", p, None, &[]).await.status, 404);
    }

    // Configured reloader => 200.
    let stub = Arc::new(StubReloader {
        fail: false,
        calls: std::sync::atomic::AtomicUsize::new(0),
    });
    h.state
        .set_model_reloader(Arc::clone(&stub) as Arc<dyn rtr_serve::ModelReloader>);
    let ok = http(h.admin, "POST", "/admin/reload-model", None, &[]).await;
    assert_eq!(ok.status, 200, "{}", ok.body);
    assert_eq!(ok.json()["reloaded"], true);
    assert_eq!(ok.json()["bundle_sha256"], "deadbeef");
    assert_eq!(stub.calls.load(std::sync::atomic::Ordering::SeqCst), 1);

    // Failing reloader => 500.
    h.state.set_model_reloader(Arc::new(StubReloader {
        fail: true,
        calls: std::sync::atomic::AtomicUsize::new(0),
    }));
    let fail = http(h.admin, "POST", "/admin/reload-model", None, &[]).await;
    assert_eq!(fail.status, 500);

    // Shadow promote / rollback without challenger / previous => 409.
    assert_eq!(
        http(h.admin, "POST", "/admin/shadow-promote", None, &[])
            .await
            .status,
        409
    );
    assert_eq!(
        http(h.admin, "POST", "/admin/shadow-rollback", None, &[])
            .await
            .status,
        409
    );

    // Install challenger -> promote -> rollback works over HTTP.
    let tt = h.tt();
    let champ = snapshot_of(
        &h.state,
        "champion",
        forecast_source(&tt, None, 0.02, 4.0, "c1"),
    );
    let chall = snapshot_of(
        &h.state,
        "challenger",
        forecast_source(&tt, None, 0.10, 8.0, "c2"),
    );
    h.state.world.forecast_slot().store(champ);
    h.state.shadow.set_challenger(Some(chall));
    let prom = http(h.admin, "POST", "/admin/shadow-promote", None, &[]).await;
    assert_eq!(prom.status, 200, "{}", prom.body);
    assert_eq!(prom.json()["promoted"], true);
    assert_eq!(h.state.shadow.champion().label, "challenger");

    let rb = http(h.admin, "POST", "/admin/shadow-rollback", None, &[]).await;
    assert_eq!(rb.status, 200, "{}", rb.body);
    assert_eq!(rb.json()["rolled_back"], true);
    assert_eq!(h.state.shadow.champion().label, "champion");
    h.stop().await;
}

#[tokio::test]
async fn spa_compat_rt_refresh_trip_bottlenecks_and_aliases() {
    let h = Harness::default().await;
    let (src, path) = rt_source(&h);
    std::fs::write(&path, rt_frame("t_ice22", 600, at(9, 0))).unwrap();
    refresh_once(&h.state, &src).await.unwrap();

    // 1. POST /api/rt/refresh -> 202 JSON status + triggers coalesced refresh.
    let rr = http(h.public, "POST", "/api/rt/refresh", None, &[]).await;
    assert_eq!(rr.status, 202, "{}", rr.body);
    let rj = rr.json();
    assert_eq!(rj["status"], "accepted");
    assert_eq!(rj["triggered"], true);
    assert!(rj["refresh"]["triggers"].as_u64().unwrap() >= 1);

    // 2. GET /api/trip -> honest timetable + RT overlay trajectory; 400/404 on bad input.
    assert_eq!(h.get("/api/trip").await.status, 400);
    assert_eq!(
        h.get("/api/trip?trip_id=t_ice22&date=bad-date")
            .await
            .status,
        400
    );
    assert_eq!(h.get("/api/trip?trip_id=nonexistent").await.status, 404);
    let tr = h.get("/api/trip?trip_id=t_ice22&date=2026-12-22").await;
    assert_eq!(tr.status, 200, "{}", tr.body);
    let tj = tr.json();
    assert_eq!(tj["trip_id"], "t_ice22");
    assert_eq!(tj["route_short"], "ICE 22");
    assert_eq!(tj["total_stops"], 2);
    let stops = tj["stops"].as_array().unwrap();
    assert_eq!(stops[0]["live_dep_delay_min"], 10.0);
    assert_eq!(stops[0]["has_forecast"], false);
    assert_eq!(stops[0]["segment"], "ridden");

    // 3. GET /api/bottlenecks -> honest live stats, rho == 0.0, honors min_events.
    let bn = h.get("/api/bottlenecks?limit=10").await;
    assert_eq!(bn.status, 200, "{}", bn.body);
    let rows = bn.json();
    let rows = rows.as_array().unwrap();
    assert!(!rows.is_empty());
    assert_eq!(rows[0]["rho"], 0.0);
    assert!(rows[0]["avg_delay"].as_f64().unwrap() >= 9.9);
    let filtered = h
        .get("/api/bottlenecks?limit=10&min_events=2000")
        .await
        .json();
    assert!(filtered.as_array().unwrap().is_empty());

    // 4. GET /api/stations includes legacy SPA aliases alongside canonical fields.
    let st = h.get("/api/stations?q=frank&limit=5").await.json();
    assert_eq!(st[0]["anchor_stop_id"], "2or8");
    assert_eq!(st[0]["gtfs_id"], "2or8");
    assert_eq!(st[0]["id"], "e1:2or8");
    assert!(st[0]["daily_departures"].as_u64().unwrap() >= 1);

    // 5. GET /api/route accepts legacy SPA aliases without weakening validation.
    let leg = h
        .get(&format!(
            "{}&include_alternatives=false&miss_penalty=15",
            h.route_path("")
        ))
        .await;
    assert_eq!(leg.status, 200, "{}", leg.body);
    assert_eq!(leg.json()["alternatives_included"], false);
    assert_eq!(leg.json()["itineraries"].as_array().unwrap().len(), 1);
    h.stop().await;
}

#[tokio::test]
async fn skipped_stops_surface_in_rt_refresh_metrics_status_and_bottlenecks() {
    use prost::Message;
    use rtr_ingest::{
        FeedEntity, FeedHeader, FeedMessage, StopTimeUpdate, TripDescriptor, TripUpdate,
    };

    let build_msg = |entities: Vec<FeedEntity>, header_ts: i64| {
        FeedMessage {
            header: FeedHeader {
                gtfs_realtime_version: "2.0".to_string(),
                incrementality: None,
                timestamp: Some(u64::try_from(header_ts).unwrap()),
            },
            entity: entities,
        }
        .encode_to_vec()
    };
    let skipped_stu = |seq: u32| StopTimeUpdate {
        stop_sequence: Some(seq),
        arrival: None,
        departure: None,
        stop_id: None,
        schedule_relationship: Some(1), // SKIPPED
    };
    let ice22_skipped = FeedEntity {
        id: "e-t_ice22-skip".to_string(),
        is_deleted: None,
        trip_update: Some(TripUpdate {
            trip: TripDescriptor {
                trip_id: Some("t_ice22".to_string()),
                start_time: None,
                start_date: Some("20261222".to_string()),
                schedule_relationship: None,
                route_id: None,
            },
            stop_time_update: vec![skipped_stu(1), skipped_stu(2)],
            timestamp: Some(u64::try_from(at(9, 0)).unwrap()),
            delay: None,
        }),
    };

    let h = Harness::default().await;
    let (src, path) = rt_source(&h);
    std::fs::write(&path, build_msg(vec![ice22_skipped.clone()], at(9, 0))).unwrap();
    refresh_once(&h.state, &src).await.unwrap();

    // 1. POST /api/rt/refresh exposes stop-level skipped counts alongside legacy canceled_trips.
    let rr = http(h.public, "POST", "/api/rt/refresh", None, &[]).await;
    assert_eq!(rr.status, 202, "{}", rr.body);
    let rj = rr.json();
    assert_eq!(rj["canceled_trips"], 0);
    assert_eq!(rj["skipped_stop_events"], 2);
    assert_eq!(rj["trips_with_skipped_stops"], 1);

    // 2. Prometheus /metrics gauges match exactly.
    let m = h.admin_get("/metrics").await;
    assert_eq!(m.status, 200, "{}", m.body);
    let lines: Vec<&str> = m.body.lines().collect();
    assert!(
        lines.contains(&"rtr_skipped_stop_events 2"),
        "missing/wrong rtr_skipped_stop_events in:\n{}",
        m.body
    );
    assert!(
        lines.contains(&"rtr_trips_with_skipped_stops 1"),
        "missing/wrong rtr_trips_with_skipped_stops in:\n{}",
        m.body
    );

    // 3. /admin/status matches as well.
    let st = h.admin_get("/admin/status").await;
    assert_eq!(st.status, 200, "{}", st.body);
    let sj = st.json();
    assert_eq!(sj["skipped_stop_events"], 2);
    assert_eq!(sj["trips_with_skipped_stops"], 1);

    // 4. /api/bottlenecks reports cancel_rate > 0.0 at both skipped stops.
    let bn = h.get("/api/bottlenecks?limit=10").await;
    assert_eq!(bn.status, 200, "{}", bn.body);
    let rows = bn.json();
    let rows = rows.as_array().unwrap();
    assert_eq!(rows.len(), 2, "{rows:?}");
    for station_key in ["e1:2or8", "e1:11vv"] {
        let row = rows
            .iter()
            .find(|r| r["station_key"] == station_key)
            .unwrap_or_else(|| panic!("missing bottleneck row for {station_key}: {rows:?}"));
        let rate = row["cancel_rate"].as_f64().unwrap();
        assert!(
            rate > 0.0,
            "expected cancel_rate > 0.0 at {station_key}, got {rate}"
        );
    }

    // 5. Adding a trip-level CANCELED (3) trip increments canceled_trips without
    //    double-counting skipped_stop_events or trips_with_skipped_stops.
    let ice11_canceled = FeedEntity {
        id: "e-t_ice11-cancel".to_string(),
        is_deleted: None,
        trip_update: Some(TripUpdate {
            trip: TripDescriptor {
                trip_id: Some("t_ice11".to_string()),
                start_time: None,
                start_date: Some("20261222".to_string()),
                schedule_relationship: Some(3), // CANCELED
                route_id: None,
            },
            stop_time_update: vec![skipped_stu(1)],
            timestamp: Some(u64::try_from(at(9, 1)).unwrap()),
            delay: None,
        }),
    };
    std::fs::write(
        &path,
        build_msg(vec![ice22_skipped, ice11_canceled], at(9, 1)),
    )
    .unwrap();
    refresh_once(&h.state, &src).await.unwrap();

    let rr2 = http(h.public, "POST", "/api/rt/refresh", None, &[])
        .await
        .json();
    assert_eq!(rr2["canceled_trips"], 1);
    assert_eq!(rr2["skipped_stop_events"], 2);
    assert_eq!(rr2["trips_with_skipped_stops"], 1);

    h.stop().await;
}

#[tokio::test]
async fn inference_failed_is_split_from_model_checksum_failed() {
    let h = Harness::default().await;
    fresh_forecast(&h);

    // 1. inference_failed alone -> 503 with degraded_reason="inference_failed".
    h.state.world.set_inference_failed(true);
    let r = h.get("/readyz").await;
    assert_eq!(r.status, 503);
    let j = r.json();
    assert_eq!(j["degraded_reason"], "inference_failed");
    assert_eq!(j["inference_failed"], true);
    assert!(
        j["degraded_flags"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f == "inference_failed")
    );
    let hj = h.get("/api/health").await.json();
    assert_eq!(hj["degraded_reason"], "inference_failed");
    assert_eq!(hj["inference_failed"], true);
    let sj = h.admin_get("/admin/status").await.json();
    assert_eq!(sj["inference_failed"], true);
    assert_eq!(sj["assessment"]["inference_failed"], true);
    let m = h.admin_get("/metrics").await;
    assert!(m.body.contains("rtr_inference_failed 1"), "{}", m.body);
    assert!(m.body.contains("rtr_ready 0"), "{}", m.body);

    // 2. publish_forecast auto-clears inference_failed -> 200 ready.
    let gen1 = h.state.world.next_forecast_generation();
    let src = forecast_source(&h.tt(), Some(at(9, 0)), 0.05, 5.0, "fresh");
    h.state
        .world
        .publish_forecast(rtr_serve::ForecastSnapshot::new(
            gen1,
            rtr_core::EpochSec::new(at(9, 0)),
            "champion",
            Arc::new(src),
        ));
    let r2 = h.get("/readyz").await;
    assert_eq!(r2.status, 200);
    assert_eq!(r2.json()["degraded_reason"], "none");
    assert_eq!(r2.json()["inference_failed"], false);
    assert!(
        h.admin_get("/metrics")
            .await
            .body
            .contains("rtr_inference_failed 0")
    );

    // 3. Precedence: model_checksum_failed wins over inference_failed and stays
    //    sticky across publish_forecast (while inference_failed clears).
    h.state.world.set_model_checksum_failed(true);
    h.state.world.set_inference_failed(true);
    let r3 = h.get("/readyz").await;
    assert_eq!(r3.status, 503);
    assert_eq!(r3.json()["degraded_reason"], "model_checksum_failed");
    assert_eq!(r3.json()["inference_failed"], true);
    let gen2 = h.state.world.next_forecast_generation();
    let src2 = forecast_source(&h.tt(), Some(at(9, 0)), 0.05, 5.0, "fresh2");
    h.state
        .world
        .publish_forecast(rtr_serve::ForecastSnapshot::new(
            gen2,
            rtr_core::EpochSec::new(at(9, 0)),
            "champion",
            Arc::new(src2),
        ));
    let r4 = h.get("/readyz").await;
    assert_eq!(r4.status, 503);
    assert_eq!(r4.json()["degraded_reason"], "model_checksum_failed");
    assert_eq!(r4.json()["inference_failed"], false);
    h.stop().await;
}

#[tokio::test]
async fn observability_metrics_and_admin_status_expose_all_gauges_and_omit_nan() {
    let h = Harness::default().await;
    fresh_forecast(&h);

    // Unset optional float gauges must be omitted from /metrics and null in /admin/status.
    let m0 = h.admin_get("/metrics").await;
    assert_eq!(m0.status, 200);
    for absent in [
        "rtr_rt_unmatched_ratio",
        "rtr_calib_offset_min",
        "rtr_calib_cancel_offset_logit",
        "rtr_live_mae_min",
        "rtr_live_brier_gt15",
        "rtr_live_brier_cancel",
        "rtr_live_q90_cov",
        "rtr_feature_imputed_ratio",
        "rtr_owner_unk_ratio",
    ] {
        assert!(
            !m0.body.contains(absent),
            "unexpected {absent} in:\n{}",
            m0.body
        );
    }
    assert!(m0.body.contains("rtr_static_gtfs_age_sec -1"));
    assert!(m0.body.contains("rtr_static_gtfs_days_remaining -1"));
    assert!(m0.body.contains("rtr_inference_failed 0"));
    assert!(m0.body.contains("rtr_transfer_times_hubs 0"));

    // Populate all observability signals.
    let loaded_ts = at(9, 0) - 120;
    h.state.world.record_static_gtfs_loaded(
        loaded_ts,
        vec!["2026-12-22".to_string(), "2026-12-23".to_string()],
        Some("2026-12-22".to_string()),
        Some("2026-12-23".to_string()),
        1,
    );
    let tt_cfg = rtr_serve::parse_transfer_times_json(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/transfer_times.json"),
    )
    .unwrap();
    let expected_hubs = tt_cfg.hub_count() as u64;
    h.state.world.set_transfer_times(tt_cfg);
    h.state.world.set_rt_unmatched_ratio(Some(0.125));
    h.state
        .world
        .set_calibration_metrics(Some(1.5), 42, Some(-0.25));
    h.state
        .world
        .set_live_accuracy_metrics(Some(2.25), Some(0.08), Some(0.04), Some(0.91), 300);
    h.state
        .world
        .set_feature_drift_metrics(Some(0.02), Some(0.03));

    let m = h.admin_get("/metrics").await;
    assert_eq!(m.status, 200);
    for expected in [
        "rtr_static_gtfs_age_sec 120",
        "rtr_static_gtfs_days_remaining 1",
        "rtr_rt_unmatched_ratio 0.125",
        "rtr_calib_offset_min 1.5",
        "rtr_calib_sample_count 42",
        "rtr_calib_cancel_offset_logit -0.25",
        "rtr_live_mae_min 2.25",
        "rtr_live_brier_gt15 0.08",
        "rtr_live_brier_cancel 0.04",
        "rtr_live_q90_cov 0.91",
        "rtr_live_scored_n 300",
        "rtr_feature_imputed_ratio 0.02",
        "rtr_owner_unk_ratio 0.03",
        "rtr_inference_failed 0",
    ] {
        assert!(
            m.body.contains(expected),
            "missing '{expected}' in:\n{}",
            m.body
        );
    }
    assert!(
        m.body
            .contains(&format!("rtr_transfer_times_hubs {expected_hubs}"))
    );

    let st = h.admin_get("/admin/status").await.json();
    let obs = &st["observability"];
    assert_eq!(obs["static_gtfs_age_sec"], 120);
    assert_eq!(obs["static_gtfs_days_remaining"], 1);
    assert_eq!(obs["static_gtfs_min_date"], "2026-12-22");
    assert_eq!(obs["static_gtfs_max_date"], "2026-12-23");
    assert_eq!(obs["transfer_times_loaded_hubs"], expected_hubs);
    assert_eq!(obs["rt_unmatched_ratio"], 0.125);
    assert_eq!(obs["calib_offset_min"], 1.5);
    assert_eq!(obs["calib_sample_count"], 42);
    assert_eq!(obs["calib_cancel_offset_logit"], -0.25);
    assert_eq!(obs["live_mae_min"], 2.25);
    assert_eq!(obs["live_brier_gt15"], 0.08);
    assert_eq!(obs["live_brier_cancel"], 0.04);
    assert_eq!(obs["live_q90_cov"], 0.91);
    assert_eq!(obs["live_scored_n"], 300);
    assert_eq!(obs["feature_imputed_ratio"], 0.02);
    assert_eq!(obs["owner_unk_ratio"], 0.03);
    assert_eq!(obs["inference_failed"], false);

    // Non-finite floats are normalized back to None/omitted.
    h.state.world.set_live_accuracy_metrics(
        Some(f64::NAN),
        Some(f64::INFINITY),
        None,
        Some(f64::NEG_INFINITY),
        10,
    );
    let m2 = h.admin_get("/metrics").await;
    assert!(!m2.body.contains("rtr_live_mae_min"));
    assert!(!m2.body.contains("rtr_live_brier_gt15"));
    assert!(!m2.body.contains("rtr_live_brier_cancel"));
    assert!(!m2.body.contains("rtr_live_q90_cov"));
    assert!(m2.body.contains("rtr_live_scored_n 10"));
    h.stop().await;
}

#[tokio::test]
async fn admin_reload_uses_rolling_window_and_loads_transfer_times() {
    let fixtures =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/synthetic");
    let tt_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/transfer_times.json");
    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        config: ServeConfig {
            allow_no_forecast: true,
            service_days_ahead: 2,
            db_rail_only: true,
            transfer_times_path: Some(tt_path),
            ..ServeConfig::default()
        },
        reload_source: Some(rtr_serve::ReloadSource {
            gtfs_dir: fixtures,
            service_dates: Vec::new(),
        }),
        ..HarnessOpts::default()
    })
    .await;

    let r = http(h.admin, "POST", "/admin/reload", None, &[]).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let j = r.json();
    assert_eq!(
        j["service_dates"].as_array().unwrap().len(),
        3,
        "expected primary dates [today, today+1, today+2] excluding overnight carryover: {j}"
    );
    assert_eq!(j["service_dates"][0], "2026-12-22");
    assert_eq!(j["service_dates"][1], "2026-12-23");
    assert_eq!(j["service_dates"][2], "2026-12-24");
    assert!(j["transfer_times_hubs"].as_u64().unwrap() >= 10);

    let st = h.admin_get("/admin/status").await.json();
    assert_eq!(st["service_days_ahead"], 2);
    assert_eq!(st["db_rail_only"], true);
    assert_eq!(st["transfer_times_configured"], true);
    assert_eq!(st["observability"]["static_gtfs_age_sec"], 0);
    assert_eq!(st["observability"]["static_gtfs_days_remaining"], 2);
    assert_eq!(st["observability"]["static_gtfs_min_date"], "2026-12-22");
    assert_eq!(st["observability"]["static_gtfs_max_date"], "2026-12-24");
    h.stop().await;
}

#[tokio::test]
async fn admin_reload_rejects_malformed_explicit_transfer_times() {
    let fixtures =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/synthetic");
    let bad_dir = TempDir::new("bad-tt");
    let bad_file = bad_dir.path().join("transfer_times.json");
    std::fs::write(&bad_file, "{not valid json").unwrap();
    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        config: ServeConfig {
            allow_no_forecast: true,
            transfer_times_path: Some(bad_file),
            ..ServeConfig::default()
        },
        reload_source: Some(rtr_serve::ReloadSource {
            gtfs_dir: fixtures,
            service_dates: vec![chrono::NaiveDate::from_ymd_opt(2026, 12, 22).unwrap()],
        }),
        ..HarnessOpts::default()
    })
    .await;
    let r = http(h.admin, "POST", "/admin/reload", None, &[]).await;
    assert_eq!(r.status, 500, "{}", r.body);
    h.stop().await;
}

#[tokio::test]
async fn refresh_once_updates_rt_unmatched_ratio_and_detects_hash_changes() {
    let h = Harness::default().await;
    let (src, path) = rt_source(&h);
    let matched_pb = rt_frame("t_ice22", 180, at(9, 0));
    std::fs::write(&path, &matched_pb).unwrap();
    let o1 = refresh_once(&h.state, &src).await.unwrap();
    assert!(o1.changed);
    assert_eq!(o1.matched_trips, 1);
    assert_eq!(h.state.world.rt_unmatched_ratio(), Some(0.0));

    // Re-fetching identical bytes reports changed=false.
    let o2 = refresh_once(&h.state, &src).await.unwrap();
    assert!(!o2.changed);
    assert_eq!(h.state.world.rt_unmatched_ratio(), Some(0.0));

    // Unmatched trip reports changed=true and ratio=1.0.
    std::fs::write(&path, rt_frame("t_unknown", 180, at(9, 1))).unwrap();
    let o3 = refresh_once(&h.state, &src).await.unwrap();
    assert!(o3.changed);
    assert_eq!(o3.matched_trips, 0);
    assert_eq!(h.state.world.rt_unmatched_ratio(), Some(1.0));
    h.stop().await;
}

#[tokio::test]
async fn spa_api_contract_fields_present_with_and_without_forecast() {
    let h = Harness::default().await;
    let (src, path) = rt_source(&h);
    std::fs::write(&path, rt_frame("t_ice22", 600, at(9, 0))).unwrap();
    refresh_once(&h.state, &src).await.unwrap();

    // 1. /api/health exposes HealthResponse SPA fields alongside v2 fields.
    let hj = h.get("/api/health").await.json();
    assert!(hj["status"].is_string());
    assert!(hj["default_date"].is_string());
    let loaded_dates = hj["loaded_service_dates"].as_array().unwrap();
    assert!(
        loaded_dates
            .iter()
            .any(|v| v.as_str() == Some("2026-12-22")),
        "expected loaded_service_dates to include 2026-12-22, got {loaded_dates:?}"
    );
    assert_eq!(hj["service_date_min"].as_str(), Some("2026-12-22"));
    assert_eq!(hj["service_date_max"].as_str(), Some("2026-12-22"));
    assert!(hj["stations"].as_u64().unwrap() >= 1);
    assert!(hj["trips"].as_u64().unwrap() >= 1);
    assert!(hj["connections"].is_number());
    assert!(hj["model_events"].is_number());
    assert!(hj["live"].is_object());
    assert_eq!(hj["live"]["matched_trips"], 1);
    assert!(hj["live"]["simulated_trip_ids"].is_array());

    // 2. /api/route without forecast: all SPA-required structural fields exist with
    //    proper types, and NO forecast quantile is fabricated.
    let r_nofc = h.get(&h.route_path("")).await;
    assert_eq!(r_nofc.status, 200, "{}", r_nofc.body);
    let j = r_nofc.json();
    assert!(j["origin_name"].is_string());
    assert!(j["dest_name"].is_string());
    assert_eq!(j["date"], "2026-12-22");
    assert!(j["miss_penalty_min"].is_number());
    assert!(j["walk_offset_min"].is_number());
    assert!(j["fastest_expected_duration_min"].is_null());
    assert!(j["delay_bin_upper"].as_array().unwrap().len() == 15);
    assert!(j["delay_bin_labels"].as_array().unwrap().len() == 15);
    assert!(j["live"].is_object());
    assert!(j["live"]["simulated_trip_ids"].is_array());

    let its = j["itineraries"].as_array().unwrap();
    assert!(!its.is_empty());
    let mut saw_rt_delay = false;
    for it in its {
        // Local service-day minutes (Europe/Berlin, UTC+1 on 2026-12-22): 10:00..15:00 -> 600..900.
        let dep_min = it["dep_min"].as_i64().unwrap();
        let arr_min = it["arr_min"].as_i64().unwrap();
        assert!(
            (0..=1800).contains(&dep_min),
            "expected local service-day dep_min, got {dep_min}"
        );
        assert_eq!(it["scheduled_dep_min"], dep_min);
        assert_eq!(it["scheduled_arr_min"], arr_min);
        assert!(it["scheduled_wait_min"].is_number());
        assert!(it["transfer_nodes"].is_array());
        assert!(it["origin_cancel_fallbacks"].is_array());
        assert!(it["bottleneck_warnings"].is_array());
        assert!(it["is_canceled"].is_boolean());
        assert!(it.get("cvar90_arr_min").is_none());

        let m = &it["metrics"];
        assert_eq!(m["has_forecast"], false);
        assert!(m.get("p90_arr_min").unwrap().is_null());
        assert!(m.get("cvar90_arr_min").unwrap().is_null());
        assert!(m.get("expected_arr_min").unwrap().is_null());
        assert!(m.get("delta_vs_fastest_min").unwrap().is_null());
        assert!(m["arrival_peaks"].is_array());
        assert!(m["is_pareto_optimal"].is_boolean());
        assert!(m["is_fsd_dominated"].is_boolean());

        let legs = it["legs"].as_array().unwrap();
        assert_eq!(
            it["transfer_nodes"].as_array().unwrap().len(),
            legs.len().saturating_sub(1)
        );
        for lg in legs {
            assert!(lg["trip_id"].is_string());
            assert!(lg["raw_trip_id"].is_string());
            assert!(lg["route_short"].is_string());
            assert!(lg["train_cat"].is_string());
            assert!(lg["from_id"].is_string());
            assert!(lg["to_id"].is_string());
            assert!(lg["scheduled_dep_min"].is_number());
            assert!(lg["scheduled_arr_min"].is_number());
            assert!(lg["live_canceled"].is_boolean());
            assert!(lg["arr_delay_pmf"].is_array());
            if lg["line_name"] == "ICE 22" {
                assert_eq!(lg["trip_id"], "t_ice22");
                assert_eq!(lg["live_delay_min"], 10.0);
                assert_eq!(lg["live_dep_delay_min"], 10.0);
                assert_eq!(lg["live_arr_delay_min"], 10.0);
                saw_rt_delay = true;
            }
            // Returned trip_id must resolve directly against /api/trip.
            let tid = lg["trip_id"].as_str().unwrap();
            let tr = h
                .get(&format!("/api/trip?trip_id={tid}&date=2026-12-22"))
                .await;
            assert_eq!(
                tr.status, 200,
                "trip_id={tid} failed /api/trip: {}",
                tr.body
            );
        }
    }
    assert!(saw_rt_delay, "expected ICE 22 with live_delay_min == 10.0");

    // 3. /api/route with forecast: p90_arr_min / cvar90_arr_min / expected_arr_min are finite local minutes.
    fresh_forecast(&h);
    let j_fc = h.get(&h.route_path("")).await.json();
    assert!(j_fc["fastest_expected_duration_min"].is_number());
    assert!(j_fc["target_duration_bound_min"].is_number());
    for it in j_fc["itineraries"].as_array().unwrap() {
        let dep_min_local = it["scheduled_dep_min"].as_f64().unwrap();
        let m = &it["metrics"];
        assert_eq!(m["has_forecast"], true);
        let p90_dur = m["p90_duration_min"].as_f64().unwrap();
        let cvar_dur = m["cvar90_duration_min"].as_f64().unwrap();
        let p90_arr = m["p90_arr_min"].as_f64().unwrap();
        let cvar_arr = m["cvar90_arr_min"].as_f64().unwrap();
        let exp_arr = m["expected_arr_min"].as_f64().unwrap();
        assert!(p90_arr.is_finite() && (p90_arr - (dep_min_local + p90_dur)).abs() < 1.0);
        assert!(cvar_arr.is_finite() && (cvar_arr - (dep_min_local + cvar_dur)).abs() < 1.0);
        assert!(exp_arr.is_finite() && (0.0..=1800.0).contains(&exp_arr));
        assert!(m["delta_vs_fastest_min"].as_f64().unwrap() >= 0.0);
    }
    h.stop().await;
}

#[tokio::test]
async fn trip_cross_midnight_date_fallback_and_partial_rt_effective_consistency() {
    use prost::Message;
    use rtr_ingest::{
        FeedEntity, FeedHeader, FeedMessage, StopTimeEvent, StopTimeUpdate, TripDescriptor,
        TripUpdate,
    };

    let h = Harness::default().await;

    // 1. Warning 2: querying a trip with the next calendar date falls back to
    //    the closest existing service_date instance instead of returning 404.
    let tr = h.get("/api/trip?trip_id=t_ice22&date=2026-12-23").await;
    assert_eq!(tr.status, 200, "{}", tr.body);
    let tj = tr.json();
    assert_eq!(tj["trip_id"], "t_ice22");
    assert_eq!(tj["service_date"], "2026-12-22");

    // 2. Warning 5: partial RT update (departure-only StopTimeUpdate on stop 1)
    //    still yields consistent effective_dep_min, effective_arr_min, and
    //    effective_duration_min where eff_arr - eff_dep == eff_dur.
    let msg = FeedMessage {
        header: FeedHeader {
            gtfs_realtime_version: "2.0".to_string(),
            incrementality: None,
            timestamp: Some(u64::try_from(at(9, 0)).unwrap()),
        },
        entity: vec![FeedEntity {
            id: "e-t_ice22-dep-only".to_string(),
            is_deleted: None,
            trip_update: Some(TripUpdate {
                trip: TripDescriptor {
                    trip_id: Some("t_ice22".to_string()),
                    start_time: None,
                    start_date: Some("20261222".to_string()),
                    schedule_relationship: None,
                    route_id: None,
                },
                stop_time_update: vec![StopTimeUpdate {
                    stop_sequence: Some(1),
                    arrival: None,
                    departure: Some(StopTimeEvent {
                        delay: Some(360),
                        time: None,
                        uncertainty: None,
                    }),
                    stop_id: None,
                    schedule_relationship: None,
                }],
                timestamp: Some(u64::try_from(at(9, 0)).unwrap()),
                delay: None,
            }),
        }],
    }
    .encode_to_vec();
    let (src, path) = rt_source(&h);
    std::fs::write(&path, msg).unwrap();
    refresh_once(&h.state, &src).await.unwrap();

    let j = h.get(&h.route_path("")).await.json();
    let ice22 = j["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["legs"][0]["line_name"] == "ICE 22")
        .expect("ICE 22 itinerary");
    let eff_dep = ice22["effective_dep_min"]
        .as_f64()
        .expect("effective_dep_min");
    let eff_arr = ice22["effective_arr_min"]
        .as_f64()
        .expect("effective_arr_min");
    let eff_dur = ice22["effective_duration_min"]
        .as_f64()
        .expect("effective_duration_min");
    assert!(
        ((eff_arr - eff_dep) - eff_dur).abs() < 1e-6,
        "eff_arr ({eff_arr}) - eff_dep ({eff_dep}) != eff_dur ({eff_dur})"
    );
    assert_eq!(eff_dep, ice22["scheduled_dep_min"].as_f64().unwrap() + 6.0);
    h.stop().await;
}

#[tokio::test]
async fn detail_page_full_parity_multi_transfer_pmf_tracks_hub_walks_and_fallbacks() {
    use chrono::NaiveDate;
    use rtr_core::{
        AgencyId, ClusterEpoch, FeedId, LevelTag, OpenLicense, OperatorUid, RouteId, SchedEpoch,
        StopId, TripId, TzId,
    };
    use rtr_routing::{ForecastAvailability, ForecastSnapshotMeta, InMemoryForecastSource};
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
    };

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
    let mk = |b: &mut TimetableBuilder,
              id: &str,
              name: &str,
              lat: f64,
              lon: f64,
              plat: Option<&str>,
              level: LevelTag| {
        b.add_stop(RawStop {
            feed,
            id: StopId::new(id).unwrap(),
            name: name.to_string(),
            lat,
            lon,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level,
            platform_code: plat.map(ToOwned::to_owned),
            global_ref: None,
        })
        .unwrap()
    };
    let s_sch = mk(
        &mut b,
        "sch",
        "Schifferstadt",
        49.3897,
        8.3746,
        Some("de:07338:100:1:2"),
        LevelTag::Surface,
    );
    let s_ma = mk(
        &mut b,
        "ma",
        "Mannheim, Hauptbahnhof",
        49.4793,
        8.4689,
        Some("4"),
        LevelTag::Surface,
    );
    let s_st = mk(
        &mut b,
        "st",
        "Stuttgart Hauptbahnhof",
        48.7840,
        9.1816,
        Some("7"),
        LevelTag::Surface,
    );
    let s_bo = mk(
        &mut b,
        "bo",
        "Bondorf",
        48.5186,
        8.8364,
        Some("2"),
        LevelTag::Surface,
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
    let l_ice = add_line("lice", "ICE", "ICE", 101, true);
    let l_mex = add_line("lmex", "MEX14", "RE", 106, false);
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    let st_ev = |t: i64, seq: u32, p: bool, d: bool| StopTime {
        arr: SchedEpoch::from_utc(t),
        dep: SchedEpoch::from_utc(t),
        seq,
        pickup: p,
        drop_off: d,
    };
    // Primary 2-transfer itinerary: S3 (08:00-08:15) -> ICE 591 (08:25-09:05) -> MEX14 (09:20-09:50)
    // Later Plan B itinerary: S3b (08:30-08:45) -> ICE 593 (08:55-09:35) -> MEX14b (09:50-10:20)
    for (line, tid, short, a, d_t, b_s, a_t) in [
        (l_s3, "t_s3_1", "038331", s_sch, at(8, 0), s_ma, at(8, 15)),
        (l_ice, "t_ice_1", "000591", s_ma, at(8, 25), s_st, at(9, 5)),
        (l_mex, "t_mex_1", "017631", s_st, at(9, 20), s_bo, at(9, 50)),
        (l_s3, "t_s3_2", "038333", s_sch, at(8, 30), s_ma, at(8, 45)),
        (l_ice, "t_ice_2", "000593", s_ma, at(8, 55), s_st, at(9, 35)),
        (
            l_mex,
            "t_mex_2",
            "017633",
            s_st,
            at(9, 50),
            s_bo,
            at(10, 20),
        ),
    ] {
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new(tid).unwrap(),
            service_date: date,
            short_name: short.to_string(),
            headsign: "Dest".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (a, st_ev(d_t, 1, true, false)),
                (b_s, st_ev(a_t, 2, false, true)),
            ],
        });
    }
    let tt = b.build().unwrap();
    let h = Harness::default().await;
    let tt_cfg = rtr_serve::parse_transfer_times_json(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/transfer_times.json"),
    )
    .unwrap();
    h.state.world.set_transfer_times(tt_cfg);
    h.state.world.install_timetable(std::sync::Arc::new(tt));
    let snap = h.state.world.snapshot().unwrap();
    assert!(
        snap.hub_transfers
            .as_ref()
            .is_some_and(|ht| ht.matched_clusters() >= 2),
        "expected Mannheim and Stuttgart DELFI hub names to match transfer_times.json"
    );

    use rtr_core::Clock as _;
    let now = h.clock.now_epoch_sec();
    let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
        availability: ForecastAvailability::Available,
        generated_at: Some(now),
        bundle_sha256: Some("b".repeat(64)),
        copula_nu: rtr_core::StudentNu::GAUSSIAN_SENTINEL,
    });
    for tid in [
        "t_s3_1", "t_ice_1", "t_mex_1", "t_s3_2", "t_ice_2", "t_mex_2",
    ] {
        let uid = juid_of(&snap.timetable, tid);
        fc_src.insert(uid, 2, stop_forecast(0.02, 0.15, 2.0, 12.0));
    }
    h.state
        .world
        .publish_forecast(rtr_serve::ForecastSnapshot::new(
            h.state.world.next_forecast_generation(),
            now,
            "test-fc",
            Arc::new(fc_src),
        ));

    let origin_c = snap
        .timetable
        .cluster_id_of(rtr_timetable::StopIdx(s_sch))
        .unwrap()
        .canonical_key();
    let dest_c = snap
        .timetable
        .cluster_id_of(rtr_timetable::StopIdx(s_bo))
        .unwrap()
        .canonical_key();
    let path = format!(
        "/api/route?from={origin_c}&to={dest_c}&min_dep={}&max_dep={}&mode=flex",
        at(7, 50),
        at(8, 45)
    );
    let resp = h.get(&path).await;
    assert_eq!(resp.status, 200, "{}", resp.body);
    let j = resp.json();
    let its = j["itineraries"].as_array().unwrap();
    assert!(its.len() >= 2, "expected primary + Plan B itineraries: {j}");

    let primary = its
        .iter()
        .find(|i| i["legs"][0]["trip_id"] == "t_s3_1")
        .expect("primary itinerary");
    // Regional S3 / MEX14 labels vs LD ICE 591 label.
    assert_eq!(primary["legs"][0]["route_short"], "S3");
    assert_eq!(primary["legs"][1]["route_short"], "ICE 591");
    assert_eq!(primary["legs"][2]["route_short"], "MEX14");
    // Raw IFOPT suppressed on Schifferstadt, real tracks preserved on Mannheim/Stuttgart/Bondorf.
    assert!(primary["legs"][0]["dep_track"].is_null());
    assert_eq!(primary["legs"][0]["arr_track"], "4");
    assert_eq!(primary["legs"][1]["dep_track"], "4");
    assert_eq!(primary["legs"][1]["arr_track"], "7");
    assert_eq!(primary["legs"][2]["dep_track"], "7");
    assert_eq!(primary["legs"][2]["arr_track"], "2");
    // 15-bin arr_delay_pmf populated on every forecasted leg.
    for lg in primary["legs"].as_array().unwrap() {
        assert_eq!(lg["arr_delay_pmf"].as_array().unwrap().len(), 15);
    }
    // 2-transfer catch_prob populated on BOTH transfers + hub walks == 7m + fallbacks populated!
    let tns = primary["transfer_nodes"].as_array().unwrap();
    assert_eq!(tns.len(), 2);
    for tn in tns {
        assert!(tn["catch_prob"].is_number(), "missing catch_prob: {tn}");
        assert_eq!(tn["min_transfer_min"], 7, "expected 7m hub walk: {tn}");
        assert_eq!(tn["floor_walk_min"], 4, "expected 4m hub floor: {tn}");
        assert!(
            !tn["fallbacks"].as_array().unwrap().is_empty(),
            "expected Plan B fallback on {tn}"
        );
    }
    assert!(
        !primary["origin_cancel_fallbacks"]
            .as_array()
            .unwrap()
            .is_empty(),
        "expected origin_cancel_fallbacks on primary"
    );
    h.stop().await;
}

/// `hub_walks=<override_key>=<minutes>` per-request transfer-walk overrides flow through
/// RAPTOR feasibility, MC catch probability, and the `transfer_nodes` API view without
/// leaking into later requests or shared caches.
#[tokio::test]
async fn hub_walks_override_changes_feasibility_catch_prob_and_never_leaks() {
    use chrono::NaiveDate;
    use rtr_core::{
        AgencyId, ClusterEpoch, FeedId, LevelTag, OpenLicense, OperatorUid, RouteId, SchedEpoch,
        StopId, TripId, TzId,
    };
    use rtr_routing::{ForecastAvailability, ForecastSnapshotMeta, InMemoryForecastSource};
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
    };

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
    let mut mk = |id: &str, name: &str, lat: f64, lon: f64| {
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
            platform_code: None,
            global_ref: None,
        })
        .unwrap()
    };
    let s_sch = mk("sch", "Schifferstadt", 49.3897, 8.3746);
    let s_ma = mk("ma", "Mannheim, Hauptbahnhof", 49.4793, 8.4689);
    let s_st = mk("st", "Stuttgart Hauptbahnhof", 48.7840, 9.1816);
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
    let l_ice = add_line("lice", "ICE", "ICE", 101, true);
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    let ev = |t: i64, seq: u32, p: bool, d: bool| StopTime {
        arr: SchedEpoch::from_utc(t),
        dep: SchedEpoch::from_utc(t),
        seq,
        pickup: p,
        drop_off: d,
    };
    // Pair A: 8 min gap at Mannheim (tight vs the default 7 min hub walk).
    // Pair B: 12 min gap (comfortable at 7 min, zero slack for a 12 min walk).
    for (line, tid, short, a, d_t, c, a_t) in [
        (l_s3, "ta_s3", "038331", s_sch, at(8, 0), s_ma, at(8, 15)),
        (l_ice, "ta_ice", "000591", s_ma, at(8, 23), s_st, at(9, 3)),
        (l_s3, "tb_s3", "038333", s_sch, at(8, 30), s_ma, at(8, 45)),
        (l_ice, "tb_ice", "000593", s_ma, at(8, 57), s_st, at(9, 37)),
    ] {
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new(tid).unwrap(),
            service_date: date,
            short_name: short.to_string(),
            headsign: "Dest".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![(a, ev(d_t, 1, true, false)), (c, ev(a_t, 2, false, true))],
        });
    }
    let tt = b.build().unwrap();
    let h = Harness::default().await;
    let tt_cfg = rtr_serve::parse_transfer_times_json(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/transfer_times.json"),
    )
    .unwrap();
    h.state.world.set_transfer_times(tt_cfg);
    h.state.world.install_timetable(Arc::new(tt));
    let snap = h.state.world.snapshot().unwrap();

    use rtr_core::Clock as _;
    let now = h.clock.now_epoch_sec();
    let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
        availability: ForecastAvailability::Available,
        generated_at: Some(now),
        bundle_sha256: Some("b".repeat(64)),
        copula_nu: rtr_core::StudentNu::GAUSSIAN_SENTINEL,
    });
    for tid in ["ta_s3", "ta_ice", "tb_s3", "tb_ice"] {
        fc_src.insert(
            juid_of(&snap.timetable, tid),
            2,
            stop_forecast(0.02, 0.15, 2.0, 12.0),
        );
    }
    h.state
        .world
        .publish_forecast(rtr_serve::ForecastSnapshot::new(
            h.state.world.next_forecast_generation(),
            now,
            "test-fc",
            Arc::new(fc_src),
        ));
    let origin_c = snap
        .timetable
        .cluster_id_of(rtr_timetable::StopIdx(s_sch))
        .unwrap()
        .canonical_key();
    let dest_c = snap
        .timetable
        .cluster_id_of(rtr_timetable::StopIdx(s_st))
        .unwrap()
        .canonical_key();
    let base_path = format!(
        "/api/route?from={origin_c}&to={dest_c}&min_dep={}&max_dep={}&mode=flex",
        at(7, 50),
        at(8, 45)
    );

    // First TransferNode of the itinerary boarding `trip` as first leg (None if absent).
    let node = |j: &Value, trip: &str| -> Option<Value> {
        j["itineraries"]
            .as_array()
            .unwrap()
            .iter()
            .find(|i| i["legs"][0]["trip_id"] == trip && i["legs"][1]["trip_id"].is_string())
            .and_then(|i| {
                i["legs"][1]["trip_id"]
                    .as_str()
                    .filter(|t| t.ends_with(&trip.replace("_s3", "_ice")))?;
                Some(i["transfer_nodes"][0].clone())
            })
    };
    let catch = |n: &Value| n["catch_prob"].as_f64().expect("catch_prob");

    // ---- default request -------------------------------------------------------------
    let r0 = h.get(&base_path).await;
    assert_eq!(r0.status, 200, "{}", r0.body);
    let j0 = r0.json();
    assert_eq!(j0["active_hub_walks"], serde_json::json!({}));
    let a0 = node(&j0, "ta_s3").expect("pair A feasible at 7m");
    let b0 = node(&j0, "tb_s3").expect("pair B feasible at 7m");
    for n in [&a0, &b0] {
        assert_eq!(n["min_transfer_min"], 7);
        assert_eq!(n["default_walk_min"], 7);
        assert_eq!(n["is_user_override"], false);
        assert_eq!(n["override_key"], "mannheim hbf", "{n}");
    }
    let key = a0["override_key"].as_str().unwrap().replace(' ', "%20");
    let (ca0, cb0) = (catch(&a0), catch(&b0));
    let stamp0 = r0.headers["x-rtr-replay-manifest"].clone();

    // ---- 3 min override: tight transfer becomes safer -------------------------------
    let r3 = h.get(&format!("{base_path}&hub_walks={key}=3")).await;
    assert_eq!(r3.status, 200, "{}", r3.body);
    let j3 = r3.json();
    assert_eq!(j3["active_hub_walks"]["mannheim hbf"], 3.0);
    let a3 = node(&j3, "ta_s3").expect("pair A at 3m");
    assert_eq!(a3["min_transfer_min"], 3);
    assert_eq!(a3["default_walk_min"], 7);
    assert_eq!(a3["is_user_override"], true);
    assert_eq!(a3["override_key"], "mannheim hbf");
    assert!(
        catch(&a3) > ca0 + 0.02,
        "3m walk must raise catch prob on the 8 min gap: {} vs {ca0}",
        catch(&a3)
    );
    let b3 = node(&j3, "tb_s3").expect("pair B at 3m");
    assert!(catch(&b3) >= cb0 - 1e-9, "3m never lowers a roomy transfer");
    // buffer math the SPA shows: live gap (8) - walk (3) = +5.
    assert_eq!(a3["scheduled_buffer_min"].as_i64().unwrap() - 3, 5);
    // Same overrides through the SPA `station_id` fallback key (plain stop id).
    let r3s = h.get(&format!("{base_path}&hub_walks=ma=3")).await;
    assert_eq!(r3s.status, 200);
    let a3s = node(&r3s.json(), "ta_s3").unwrap();
    assert_eq!(a3s["min_transfer_min"], 3);
    assert_eq!(catch(&a3s), catch(&a3));
    assert_eq!(a3s["override_key"], "mannheim hbf");

    // ---- 12 min override: roomy transfer gets riskier; 8 min gap is infeasible -------
    let r12 = h.get(&format!("{base_path}&hub_walks={key}=12")).await;
    assert_eq!(r12.status, 200, "{}", r12.body);
    let j12 = r12.json();
    let b12 = node(&j12, "tb_s3").expect("pair B at 12m (exactly feasible)");
    assert_eq!(b12["min_transfer_min"], 12);
    assert_eq!(b12["is_user_override"], true);
    assert!(
        catch(&b12) < cb0 - 0.02,
        "12m walk must lower catch prob on the 12 min gap: {} vs {cb0}",
        catch(&b12)
    );
    assert!(
        node(&j12, "ta_s3").is_none(),
        "8 min gap is RAPTOR-infeasible with a 12 min walk"
    );

    // ---- no leakage into the next plain request / shared caches ---------------------
    let r_after = h.get(&base_path).await;
    assert_eq!(r_after.status, 200);
    let j_after = r_after.json();
    assert_eq!(j_after["active_hub_walks"], serde_json::json!({}));
    let a_after = node(&j_after, "ta_s3").expect("pair A feasible again at 7m");
    assert_eq!(a_after["min_transfer_min"], 7);
    assert_eq!(a_after["is_user_override"], false);
    assert_eq!(catch(&a_after), ca0);
    assert_eq!(catch(&node(&j_after, "tb_s3").unwrap()), cb0);
    assert_eq!(
        r_after.headers["x-rtr-replay-manifest"], stamp0,
        "snapshot-level replay stamp unchanged by earlier override requests"
    );
    // Replay: the same override request is bit-for-bit deterministic.
    let r3b = h.get(&format!("{base_path}&hub_walks={key}=3")).await;
    let a3b = node(&r3b.json(), "ta_s3").unwrap();
    assert_eq!(catch(&a3b), catch(&a3));

    // ---- malformed / unknown input ---------------------------------------------------
    for bad in [
        "mannheim%20hbf=abc",
        "mannheim%20hbf=-2",
        "mannheim%20hbf=NaN",
    ] {
        let r = h.get(&format!("{base_path}&hub_walks={bad}")).await;
        assert_eq!(r.status, 400, "{bad}: {}", r.body);
    }
    let many = (0..40)
        .map(|i| format!("k{i}=3"))
        .collect::<Vec<_>>()
        .join(",");
    assert_eq!(
        h.get(&format!("{base_path}&hub_walks={many}")).await.status,
        400
    );
    // Ignored: no '=', empty key, unknown key; plus whitespace tolerance.
    let r_ign = h
        .get(&format!(
            "{base_path}&hub_walks=garbage,=4,%20nowhere%20=5,%20mannheim%20hbf%20=%203%20"
        ))
        .await;
    assert_eq!(r_ign.status, 200, "{}", r_ign.body);
    let j_ign = r_ign.json();
    assert_eq!(j_ign["active_hub_walks"].as_object().unwrap().len(), 1);
    assert_eq!(node(&j_ign, "ta_s3").unwrap()["min_transfer_min"], 3);
    // Oversized minutes are clamped to 60 (=> nothing feasible, but still a valid 200).
    let r_big = h.get(&format!("{base_path}&hub_walks={key}=500")).await;
    assert_eq!(r_big.status, 200);
    assert_eq!(r_big.json()["active_hub_walks"]["mannheim hbf"], 60.0);
    h.stop().await;
}

#[tokio::test]
async fn b_rt1_http_route_exposes_dep_and_arr_delay_sec_with_or_fallback() {
    use prost::Message;
    use rtr_ingest::{
        FeedEntity, FeedHeader, FeedMessage, StopTimeEvent, StopTimeUpdate, TripDescriptor,
        TripUpdate,
    };

    let h = Harness::default().await;
    fresh_forecast(&h);
    // Stop 1 (boarding) has ONLY arrival delay (+240s); Stop 2 (alighting) has ONLY departure delay (+300s).
    let frame = FeedMessage {
        header: FeedHeader {
            gtfs_realtime_version: "2.0".to_string(),
            incrementality: None,
            timestamp: Some(u64::try_from(at(9, 0)).unwrap()),
        },
        entity: vec![FeedEntity {
            id: "e-b-rt1".to_string(),
            is_deleted: None,
            trip_update: Some(TripUpdate {
                trip: TripDescriptor {
                    trip_id: Some("t_ice22".to_string()),
                    start_time: None,
                    start_date: Some("20261222".to_string()),
                    schedule_relationship: None,
                    route_id: None,
                },
                stop_time_update: vec![
                    StopTimeUpdate {
                        stop_sequence: Some(1),
                        arrival: Some(StopTimeEvent {
                            delay: Some(240),
                            time: None,
                            uncertainty: None,
                        }),
                        departure: None,
                        stop_id: None,
                        schedule_relationship: None,
                    },
                    StopTimeUpdate {
                        stop_sequence: Some(2),
                        arrival: None,
                        departure: Some(StopTimeEvent {
                            delay: Some(300),
                            time: None,
                            uncertainty: None,
                        }),
                        stop_id: None,
                        schedule_relationship: None,
                    },
                ],
                timestamp: Some(u64::try_from(at(9, 0)).unwrap()),
                delay: None,
            }),
        }],
    }
    .encode_to_vec();
    let rt_path = h.dir.path().join("rt_brt1.pb");
    std::fs::write(&rt_path, frame).unwrap();
    let src: Arc<dyn RtFrameSource> = Arc::new(FileRtSource::new(&rt_path));
    refresh_once(&h.state, &src).await.unwrap();

    let r = h.get(&h.route_path("")).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let j = r.json();
    let ice22 = j["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|it| it["legs"][0]["trip_id"] == "t_ice22")
        .unwrap();
    let leg = &ice22["legs"][0];
    assert!(leg["rt_dep"].is_number());
    assert_eq!(leg["dep_delay_sec"], 240);
    assert!(leg["rt_arr"].is_number());
    assert_eq!(leg["arr_delay_sec"], 300);
    h.stop().await;
}

#[tokio::test]
async fn b_spa1_wires_miss_penalty_deadline_and_stateless_sim() {
    let h = Harness::default().await;
    // Use build_transfer_timetable so miss_penalty has an actual missed-transfer effect too,
    // plus start with default FRA->MUC harness for deadline + sim checks.
    fresh_forecast(&h);

    // 1. Baseline without deadline/sim.
    let base = h.get(&h.route_path("")).await.json();
    assert!(base["deadline_min"].is_null());
    assert_eq!(base["live"]["simulated_trip_ids"], serde_json::json!([]));
    let base_ice22 = base["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["legs"][0]["trip_id"] == "t_ice22")
        .unwrap()
        .clone();
    assert!(base_ice22["metrics"]["prob_arrive_by_deadline"].is_null());
    assert_eq!(base["best_tradeoff_id"], base_ice22["id"]);

    // 2. Deadline 16:00 Berlin (= 960 min, since at(14, 40) UTC is 15:40 Europe/Berlin)
    //    + miss_penalty=60: ICE 22 arrives 15:40 + 5m => high deadline prob;
    //    ICE 11 arrives 16:16 => ~0 deadline prob.
    let with_dl = h
        .get(&h.route_path("&date=2026-12-22&deadline=16:00&miss_penalty=60"))
        .await;
    assert_eq!(with_dl.status, 200, "{}", with_dl.body);
    let dj = with_dl.json();
    assert_eq!(dj["deadline_min"], 960);
    assert_eq!(dj["miss_penalty_min"], 60.0);
    let dl_ice22 = dj["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["legs"][0]["trip_id"] == "t_ice22")
        .unwrap();
    let dl_ice11 = dj["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["legs"][0]["trip_id"] == "t_ice11")
        .unwrap();
    assert!(
        dl_ice22["metrics"]["prob_arrive_by_deadline"]
            .as_f64()
            .unwrap()
            > 0.7
    );
    assert!(
        dl_ice11["metrics"]["prob_arrive_by_deadline"]
            .as_f64()
            .unwrap()
            < 0.05
    );

    // 3. Stateless sim delay (+30m on t_ice22 => 15:40 + 30m = 16:10 > 16:00 deadline).
    let with_sim = h
        .get(&h.route_path("&date=2026-12-22&deadline=16:00&sim=t_ice22:30"))
        .await;
    assert_eq!(with_sim.status, 200, "{}", with_sim.body);
    let sj = with_sim.json();
    assert_eq!(
        sj["live"]["simulated_trip_ids"],
        serde_json::json!(["t_ice22"])
    );
    let sim_ice22 = sj["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["legs"][0]["trip_id"] == "t_ice22")
        .unwrap();
    assert_eq!(sim_ice22["legs"][0]["dep_delay_sec"], 1800);
    assert_eq!(sim_ice22["legs"][0]["arr_delay_sec"], 1800);
    assert!(
        sim_ice22["metrics"]["prob_arrive_by_deadline"]
            .as_f64()
            .unwrap()
            < 0.05
    );

    // 4. Stateless sim cancellation + repeated `sim=` query params.
    let with_cancel = h
        .get(&h.route_path("&sim=t_ice22:cancel&sim=t_re70:15"))
        .await;
    assert_eq!(with_cancel.status, 200, "{}", with_cancel.body);
    let cj = with_cancel.json();
    assert_eq!(
        cj["live"]["simulated_trip_ids"],
        serde_json::json!(["t_ice22", "t_re70"])
    );
    let can_ice22 = cj["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["legs"][0]["trip_id"] == "t_ice22")
        .unwrap();
    assert_eq!(can_ice22["is_canceled"], true);
    assert_ne!(cj["best_tradeoff_id"], can_ice22["id"]);

    // 5. Stateless: plain request immediately afterward sees zero simulation leakage.
    let after = h.get(&h.route_path("")).await.json();
    assert_eq!(after["live"]["simulated_trip_ids"], serde_json::json!([]));
    assert_eq!(after["best_tradeoff_id"], base_ice22["id"]);
    let after_ice22 = after["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["legs"][0]["trip_id"] == "t_ice22")
        .unwrap();
    assert_eq!(after_ice22["is_canceled"], false);
    assert!(after_ice22["legs"][0]["dep_delay_sec"].is_null());

    // 6. POST /api/route parity (including structured SimAdjustment and backward-compatible JSON).
    let post_req = QueryRequest {
        origin: h.fra.clone().unwrap(),
        destination: h.muc.clone().unwrap(),
        min_dep: SchedEpoch::from_utc(at(10, 0)),
        max_dep: SchedEpoch::from_utc(at(13, 0)),
        mode: TicketMode::Flex,
        walk_pace: WalkPace::Normal,
        max_transfers: 2,
        risk: RiskProfile::Balanced,
        theta: 0.025,
        include_alternatives: true,
        miss_penalty_min: Some(45.0),
        deadline_min: Some(960),
        limit: Some(10),
        sim: vec![rtr_core::dto::SimAdjustment {
            trip_id: "t_ice22".to_string(),
            delay_min: Some(30),
            cancel: false,
        }],
    };
    let post_resp = http(
        h.public,
        "POST",
        "/api/route",
        Some(&serde_json::to_string(&post_req).unwrap()),
        &[],
    )
    .await;
    assert_eq!(post_resp.status, 200, "{}", post_resp.body);
    let pj = post_resp.json();
    assert_eq!(pj["miss_penalty_min"], 45.0);
    assert_eq!(pj["deadline_min"], 960);
    assert_eq!(
        pj["live"]["simulated_trip_ids"],
        serde_json::json!(["t_ice22"])
    );

    // 7. Validation: malformed miss_penalty, deadline, sim, limit return 400.
    for bad in [
        "&miss_penalty=-1",
        "&miss_penalty=300",
        "&miss_penalty=NaN",
        "&deadline=bad",
        "&deadline=35:00",
        "&sim=bad",
        "&sim=t_ice22:999",
        "&sim=:15",
        "&limit=0",
        "&limit=201",
        "&limit=abc",
    ] {
        let r = h.get(&h.route_path(bad)).await;
        assert_eq!(r.status, 400, "{bad}: {}", r.body);
    }
    h.stop().await;
}

#[tokio::test]
async fn b_cap1_b_dup1_and_b_alt1_cap_dedup_and_winner_consistency() {
    use chrono::NaiveDate;
    use rtr_core::{
        AgencyId, ClusterEpoch, FeedId, LevelTag, OpenLicense, OperatorUid, RouteId, StopId,
        TripId, TzId,
    };
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
    };

    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("fv_free").unwrap(),
            OpenLicense::CcBySa4,
            Some("v1".to_string()),
            "ab".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let stop = |id: &str, name: &str, lat: f64, lon: f64| RawStop {
        feed,
        id: StopId::new(id).unwrap(),
        name: name.to_string(),
        lat,
        lon,
        kind: LocationKind::Platform,
        parent_id: None,
        tz: tz.clone(),
        level: LevelTag::Surface,
        platform_code: None,
        global_ref: None,
    };
    let s_o = b.add_stop(stop("2or8", "Origin", 50.1071, 8.6638)).unwrap();
    let s_d = b.add_stop(stop("11vv", "Dest", 48.1402, 11.5583)).unwrap();
    let op = OperatorUid::from_parts(
        &FeedId::new("fv_free").unwrap(),
        &AgencyId::new("DB").unwrap(),
    )
    .unwrap();
    let line = b
        .add_line(RawLine {
            feed,
            id: RouteId::new("ice").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op.clone()),
            agency_name: None,
            short_name: "ICE 10".to_string(),
            long_name: "ICE 10".to_string(),
            route_type: 101,
            service_class: "ICE".to_string(),
            is_long_distance: true,
        })
        .unwrap();
    let line_nj = b
        .add_line(RawLine {
            feed,
            id: RouteId::new("nj").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op),
            agency_name: None,
            short_name: "NJ".to_string(),
            long_name: "NJ".to_string(),
            route_type: 105,
            service_class: "NJ".to_string(),
            is_long_distance: true,
        })
        .unwrap();
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    let st = |t: i64, seq: u32, p: bool, d: bool| StopTime {
        arr: SchedEpoch::from_utc(t),
        dep: SchedEpoch::from_utc(t),
        seq,
        pickup: p,
        drop_off: d,
    };
    // 55 distinct departures (09:00 .. 11:42 every 3m) + 1 duplicate display NJ pair at 09:01.
    for i in 0..55i64 {
        let dep = at(9, 0) + i * 180;
        let arr = dep + (90 + (i % 5) * 3) * 60;
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new(format!("t_{i}")).unwrap(),
            service_date: date,
            short_name: "ICE 10".to_string(),
            headsign: "Dest".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (s_o, st(dep, 1, true, false)),
                (s_d, st(arr, 2, false, true)),
            ],
        });
    }
    for dup_tid in ["t_nj_a", "t_nj_b"] {
        b.add_trip(RawTrip {
            feed,
            line_key: line_nj,
            id: TripId::new(dup_tid).unwrap(),
            service_date: date,
            short_name: "NJ".to_string(),
            headsign: "Dest".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (s_o, st(at(9, 1), 1, true, false)),
                (s_d, st(at(11, 0), 2, false, true)),
            ],
        });
    }
    let tt = b.build().unwrap();
    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        ..HarnessOpts::default()
    })
    .await;
    let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
        availability: ForecastAvailability::Available,
        generated_at: None,
        bundle_sha256: Some("cap-test".to_string()),
        copula_nu: StudentNu::new(4.5).unwrap(),
    });
    for i in 0..55 {
        // Give later/slower trains slightly different reliability vs duration so winners differ!
        let p_gt15 = if i == 0 { 0.30 } else { 0.02 };
        let exp = if i == 0 { 2.0 } else { 8.0 };
        fc_src.insert(
            juid_of(&tt, &format!("t_{i}")),
            2,
            stop_forecast(0.01, p_gt15, exp, exp + 8.0),
        );
    }
    fc_src.insert(
        juid_of(&tt, "t_nj_a"),
        2,
        stop_forecast(0.01, 0.05, 4.0, 12.0),
    );
    fc_src.insert(
        juid_of(&tt, "t_nj_b"),
        2,
        stop_forecast(0.01, 0.05, 4.0, 12.0),
    );
    h.state.world.install_timetable(Arc::new(tt));
    install_forecast(&h.state, fc_src);

    let q = format!(
        "/api/route?from=2or8&to=11vv&min_dep={}&max_dep={}",
        at(8, 55),
        at(12, 0)
    );
    // B-DUP1 + B-CAP1 default (40 cap out of 56 unique display candidates).
    let r_def_resp = h.get(&q).await;
    assert_eq!(r_def_resp.status, 200, "{}", r_def_resp.body);
    let r_def = r_def_resp.json();
    assert_eq!(r_def["itineraries"].as_array().unwrap().len(), 40);
    assert_eq!(r_def["truncated"], true);
    assert_eq!(r_def["total_candidates"], 56);

    // B-CAP1 limit=100 returns all 56 unique candidates (and NJ appears ONCE, not twice!).
    let r_100_resp = h.get(&format!("{q}&limit=100")).await;
    assert_eq!(r_100_resp.status, 200, "{}", r_100_resp.body);
    let r_100 = r_100_resp.json();
    let itins_100 = r_100["itineraries"].as_array().unwrap();
    assert_eq!(itins_100.len(), 56);
    assert_eq!(r_100["truncated"], false);
    assert_eq!(r_100["total_candidates"], 56);
    let nj_count = itins_100
        .iter()
        .filter(|i| i["legs"][0]["route_short"] == "NJ")
        .count();
    assert_eq!(nj_count, 1, "B-DUP1 must collapse duplicate NJ trip");

    // B-ALT1: alternatives=false leaves zero dangling winner IDs.
    let r_one = h.get(&format!("{q}&alternatives=false")).await.json();
    let one_itins = r_one["itineraries"].as_array().unwrap();
    assert_eq!(one_itins.len(), 1);
    assert_eq!(r_one["truncated"], false);
    let kept_id = one_itins[0]["id"].as_str().unwrap();
    for field in [
        "best_tradeoff_id",
        "best_reliable_id",
        "best_mean_id",
        "best_cvar90_id",
        "best_p90_id",
    ] {
        assert_eq!(
            r_one[field].as_str(),
            Some(kept_id),
            "{field} must not dangle when alternatives=false"
        );
    }

    // Also when limit=2 omits other winners, no winner ID may dangle outside `itineraries`.
    let r_2 = h.get(&format!("{q}&limit=2")).await.json();
    let ids_2: std::collections::HashSet<&str> = r_2["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids_2.len(), 2);
    assert_eq!(r_2["truncated"], true);
    for field in [
        "best_tradeoff_id",
        "best_reliable_id",
        "best_mean_id",
        "best_cvar90_id",
        "best_p90_id",
    ] {
        if let Some(wid) = r_2[field].as_str() {
            assert!(
                ids_2.contains(wid),
                "{field}={wid} omitted from itineraries"
            );
        }
    }
    h.stop().await;
}

#[tokio::test]
async fn b_fc1_partially_elapsed_multi_leg_itinerary_reports_full_forecast_status() {
    let tt = build_transfer_timetable();
    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        ..HarnessOpts::default()
    })
    .await;
    // Clock at 10:35: leg 0 (`t_in`, 10:00-10:30) already alighted; leg 1 (`t_out1`, 10:38-11:38)
    // is still in the future. Install forecast ONLY for future legs (`t_out1`, `t_out2`, `t_out3`).
    h.clock.set(at(10, 35));
    let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
        availability: ForecastAvailability::Available,
        generated_at: None,
        bundle_sha256: Some("b-fc1".to_string()),
        copula_nu: StudentNu::new(4.5).unwrap(),
    });
    for t in ["t_out1", "t_out2", "t_out3"] {
        fc_src.insert(juid_of(&tt, t), 2, stop_forecast(0.01, 0.05, 2.0, 10.0));
    }
    h.state.world.install_timetable(Arc::new(tt));
    install_forecast(&h.state, fc_src);

    let r = h
        .get(&format!(
            "/api/route?from=aaaa&to=cccc&min_dep={}&max_dep={}&mode=flex",
            at(9, 55),
            at(10, 10)
        ))
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    let j = r.json();
    let it = j["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["legs"][0]["trip_id"] == "t_in")
        .expect("partially elapsed itinerary missing");
    assert_eq!(it["metrics"]["has_forecast"], true);
    assert_eq!(it["forecast_status"], "full");
    assert_eq!(it["legs"][0]["is_ml_forecast"], false);
    assert_eq!(it["legs"][0]["forecast_reason"], "completed");
    assert_eq!(it["legs"][1]["is_ml_forecast"], true);
    assert!(it["legs"][1]["forecast_reason"].is_null());
    h.stop().await;
}

#[tokio::test]
async fn b_cancel1_canceled_itineraries_never_displace_viable_under_limit_and_dedup() {
    use chrono::NaiveDate;
    use prost::Message;
    use rtr_core::{
        AgencyId, ClusterEpoch, FeedId, LevelTag, OpenLicense, OperatorUid, RouteId, StopId,
        TripId, TzId,
    };
    use rtr_ingest::{FeedEntity, FeedHeader, FeedMessage, TripDescriptor, TripUpdate};
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
    };

    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("fv_free").unwrap(),
            OpenLicense::CcBySa4,
            Some("v1".to_string()),
            "ab".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let stop = |id: &str, name: &str, lat: f64, lon: f64| RawStop {
        feed,
        id: StopId::new(id).unwrap(),
        name: name.to_string(),
        lat,
        lon,
        kind: LocationKind::Platform,
        parent_id: None,
        tz: tz.clone(),
        level: LevelTag::Surface,
        platform_code: None,
        global_ref: None,
    };
    let s_o = b.add_stop(stop("orig", "Origin", 49.4, 8.4)).unwrap();
    let s_m1 = b.add_stop(stop("mid1", "Mid1", 49.2, 8.8)).unwrap();
    let s_m2 = b.add_stop(stop("mid2", "Mid2", 49.0, 9.0)).unwrap();
    let s_d = b.add_stop(stop("dest", "Dest", 48.5, 8.8)).unwrap();
    let op = OperatorUid::from_parts(
        &FeedId::new("fv_free").unwrap(),
        &AgencyId::new("DB").unwrap(),
    )
    .unwrap();
    let mk_line = |b: &mut TimetableBuilder, id: &str, short: &str| {
        b.add_line(RawLine {
            feed,
            id: RouteId::new(id).unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op.clone()),
            agency_name: None,
            short_name: short.to_string(),
            long_name: short.to_string(),
            route_type: 106,
            service_class: "RE".to_string(),
            is_long_distance: false,
        })
        .unwrap()
    };
    let l_feed = mk_line(&mut b, "s3", "S3");
    let l_hop = mk_line(&mut b, "s1", "S1");
    let l_re = mk_line(&mut b, "re", "RE14");
    let l_ok = mk_line(&mut b, "ok", "ICE");
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    let st = |t: i64, seq: u32, p: bool, d: bool| StopTime {
        arr: SchedEpoch::from_utc(t),
        dep: SchedEpoch::from_utc(t),
        seq,
        pickup: p,
        drop_off: d,
    };

    // Early 09:00..09:09 canceled itineraries (4 distinct canceled direct trains + 1 redundant
    // intermediate hop variant hitting t_can_0). All arrive BEFORE the viable 09:20..09:40 trains!
    for i in 0..4i64 {
        let dep = at(9, 0) + i * 180;
        let arr = dep + 45 * 60;
        b.add_trip(RawTrip {
            feed,
            line_key: l_re,
            id: TripId::new(format!("t_can_{i}")).unwrap(),
            service_date: date,
            short_name: format!("RE14_{i}"),
            headsign: "Dest".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (s_o, st(dep, 1, true, false)),
                (s_m1, st(dep + 15 * 60, 2, true, true)),
                (s_d, st(arr, 3, false, true)),
            ],
        });
    }
    // Redundant intermediate hop S3 -> RE14_0 (same dep 09:00, arr 09:45, hitting t_can_0).
    b.add_trip(RawTrip {
        feed,
        line_key: l_feed,
        id: TripId::new("t_s3_dup").unwrap(),
        service_date: date,
        short_name: "S3".to_string(),
        headsign: "Mid1".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_o, st(at(9, 0), 1, true, false)),
            (s_m1, st(at(9, 10), 2, false, true)),
        ],
    });
    // Distinct non-subsequence middle leg S1 (orig 09:00 -> mid2 09:12) -> t_can_extra (mid2 09:16 -> dest 09:45)
    // sharing (09:00, 09:45) and canceled t_can_0? No, let's connect S1 -> t_can_0 via mid1!
    // Even better: t_s1_alt (orig 09:00 -> mid2 09:12) and t_can_0 stops at mid2 too: already tested in unit tests.
    // Here also add 5 viable trains departing LATER (09:20..09:40, arriving 10:20..10:40).
    let _ = (s_m2, l_hop);
    for i in 0..5i64 {
        let dep = at(9, 20) + i * 300;
        let arr = dep + 60 * 60;
        b.add_trip(RawTrip {
            feed,
            line_key: l_ok,
            id: TripId::new(format!("t_ok_{i}")).unwrap(),
            service_date: date,
            short_name: format!("ICE_{i}"),
            headsign: "Dest".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (s_o, st(dep, 1, true, false)),
                (s_d, st(arr, 2, false, true)),
            ],
        });
    }

    let tt = b.build().unwrap();
    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        ..HarnessOpts::default()
    })
    .await;
    let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
        availability: ForecastAvailability::Available,
        generated_at: None,
        bundle_sha256: Some("cancel-cap".to_string()),
        copula_nu: StudentNu::new(4.5).unwrap(),
    });
    for i in 0..4 {
        fc_src.insert(
            juid_of(&tt, &format!("t_can_{i}")),
            3,
            stop_forecast(0.95, 0.05, 2.0, 8.0),
        );
    }
    for i in 0..5 {
        fc_src.insert(
            juid_of(&tt, &format!("t_ok_{i}")),
            2,
            stop_forecast(0.01, 0.02, 1.0, 5.0),
        );
    }
    h.state.world.install_timetable(Arc::new(tt));
    install_forecast(&h.state, fc_src);

    // Cancel t_can_0..t_can_3 via GTFS-RT.
    let entities = (0..4)
        .map(|i| FeedEntity {
            id: format!("can-{i}"),
            is_deleted: None,
            trip_update: Some(TripUpdate {
                trip: TripDescriptor {
                    trip_id: Some(format!("t_can_{i}")),
                    start_time: None,
                    start_date: Some("20261222".to_string()),
                    schedule_relationship: Some(3), // TRIP_REL_CANCELED
                    route_id: None,
                },
                stop_time_update: Vec::new(),
                timestamp: Some(u64::try_from(at(9, 0)).unwrap()),
                delay: None,
            }),
        })
        .collect();
    let frame = FeedMessage {
        header: FeedHeader {
            gtfs_realtime_version: "2.0".to_string(),
            incrementality: None,
            timestamp: Some(u64::try_from(at(9, 0)).unwrap()),
        },
        entity: entities,
    }
    .encode_to_vec();
    let rt_path = h.dir.path().join("rt_cancel_cap.pb");
    std::fs::write(&rt_path, frame).unwrap();
    let src: Arc<dyn RtFrameSource> = Arc::new(FileRtSource::new(&rt_path));
    refresh_once(&h.state, &src).await.unwrap();

    let base_q = format!(
        "/api/route?from=orig&to=dest&min_dep={}&max_dep={}",
        at(8, 55),
        at(9, 50)
    );

    // Under limit=5: ALL 5 viable non-canceled itineraries must survive; canceled rows must NOT
    // displace any viable itinerary even though the canceled trains arrive earlier!
    let r5 = h.get(&format!("{base_q}&limit=5")).await;
    assert_eq!(r5.status, 200, "{}", r5.body);
    let j5 = r5.json();
    let itins5 = j5["itineraries"].as_array().unwrap();
    assert_eq!(itins5.len(), 5);
    assert_eq!(j5["truncated"], true);
    assert!(
        itins5.iter().all(|it| it["is_canceled"] == false),
        "canceled itineraries displaced viable ones: {itins5:?}"
    );

    // Under limit=20: 5 viable + 4 deduplicated canceled = 9 total (S3 -> RE14_0 redundant hop
    // pruned/deduped), and chronological ordering is preserved.
    let r20 = h.get(&format!("{base_q}&limit=20")).await;
    assert_eq!(r20.status, 200, "{}", r20.body);
    let j20 = r20.json();
    let itins20 = j20["itineraries"].as_array().unwrap();
    assert_eq!(itins20.len(), 9);
    assert_eq!(j20["truncated"], false);
    assert_eq!(
        itins20
            .iter()
            .filter(|it| it["is_canceled"] == false)
            .count(),
        5
    );
    assert_eq!(
        itins20
            .iter()
            .filter(|it| it["is_canceled"] == true)
            .count(),
        4
    );
    let deps: Vec<i64> = itins20
        .iter()
        .map(|it| it["scheduled_dep_min"].as_i64().unwrap())
        .collect();
    assert!(
        deps.windows(2).all(|w| w[0] <= w[1]),
        "not sorted: {deps:?}"
    );
    h.stop().await;
}

#[tokio::test]
async fn f3_b_cancel1_orders_viable_before_canceled_at_equal_dep_and_preserves_sim_cancel_under_limit()
 {
    use chrono::NaiveDate;
    use prost::Message;
    use rtr_core::{
        AgencyId, ClusterEpoch, FeedId, LevelTag, OpenLicense, OperatorUid, RouteId, StopId,
        TripId, TzId,
    };
    use rtr_ingest::{FeedEntity, FeedHeader, FeedMessage, TripDescriptor, TripUpdate};
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
    };

    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("fv_free").unwrap(),
            OpenLicense::CcBySa4,
            Some("v1".to_string()),
            "ab".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let stop = |id: &str, name: &str, lat: f64, lon: f64| RawStop {
        feed,
        id: StopId::new(id).unwrap(),
        name: name.to_string(),
        lat,
        lon,
        kind: LocationKind::Platform,
        parent_id: None,
        tz: tz.clone(),
        level: LevelTag::Surface,
        platform_code: None,
        global_ref: None,
    };
    let s_o = b.add_stop(stop("orig", "Origin", 49.4, 8.4)).unwrap();
    let s_d = b.add_stop(stop("dest", "Dest", 48.5, 8.8)).unwrap();
    let op = OperatorUid::from_parts(
        &FeedId::new("fv_free").unwrap(),
        &AgencyId::new("DB").unwrap(),
    )
    .unwrap();
    let l_re = b
        .add_line(RawLine {
            feed,
            id: RouteId::new("re").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op.clone()),
            agency_name: None,
            short_name: "RE14".to_string(),
            long_name: "RE14".to_string(),
            route_type: 106,
            service_class: "RE".to_string(),
            is_long_distance: false,
        })
        .unwrap();
    let l_ok = b
        .add_line(RawLine {
            feed,
            id: RouteId::new("ice").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op),
            agency_name: None,
            short_name: "ICE".to_string(),
            long_name: "ICE".to_string(),
            route_type: 101,
            service_class: "ICE".to_string(),
            is_long_distance: true,
        })
        .unwrap();
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    let st = |t: i64, seq: u32, p: bool, d: bool| StopTime {
        arr: SchedEpoch::from_utc(t),
        dep: SchedEpoch::from_utc(t),
        seq,
        pickup: p,
        drop_off: d,
    };

    // Equal-departure pair at 09:00: `t_can_eq` arrives EARLIER (09:45) than `t_ok_0` (10:00),
    // plus 69 additional viable trains departing 09:02..11:18 (71 total > 64 pre-MC cap and > 40 limit).
    b.add_trip(RawTrip {
        feed,
        line_key: l_re,
        id: TripId::new("t_can_eq").unwrap(),
        service_date: date,
        short_name: "RE14".to_string(),
        headsign: "Dest".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_o, st(at(9, 0), 1, true, false)),
            (s_d, st(at(9, 45), 2, false, true)),
        ],
    });
    for i in 0..70i64 {
        let dep = at(9, 0) + i * 120;
        let arr = dep + 60 * 60;
        b.add_trip(RawTrip {
            feed,
            line_key: l_ok,
            id: TripId::new(format!("t_ok_{i}")).unwrap(),
            service_date: date,
            short_name: format!("ICE_{i}"),
            headsign: "Dest".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (s_o, st(dep, 1, true, false)),
                (s_d, st(arr, 2, false, true)),
            ],
        });
    }

    let tt = b.build().unwrap();
    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        ..HarnessOpts::default()
    })
    .await;
    let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
        availability: ForecastAvailability::Available,
        generated_at: None,
        bundle_sha256: Some("f3-test".to_string()),
        copula_nu: StudentNu::new(4.5).unwrap(),
    });
    fc_src.insert(
        juid_of(&tt, "t_can_eq"),
        2,
        stop_forecast(0.95, 0.05, 2.0, 8.0),
    );
    for i in 0..70 {
        fc_src.insert(
            juid_of(&tt, &format!("t_ok_{i}")),
            2,
            stop_forecast(0.01, 0.02, 1.0, 5.0),
        );
    }
    h.state.world.install_timetable(Arc::new(tt));
    install_forecast(&h.state, fc_src);

    // Cancel `t_can_eq` in live GTFS-RT.
    let frame = FeedMessage {
        header: FeedHeader {
            gtfs_realtime_version: "2.0".to_string(),
            incrementality: None,
            timestamp: Some(u64::try_from(at(9, 0)).unwrap()),
        },
        entity: vec![FeedEntity {
            id: "can-eq".to_string(),
            is_deleted: None,
            trip_update: Some(TripUpdate {
                trip: TripDescriptor {
                    trip_id: Some("t_can_eq".to_string()),
                    start_time: None,
                    start_date: Some("20261222".to_string()),
                    schedule_relationship: Some(3),
                    route_id: None,
                },
                stop_time_update: Vec::new(),
                timestamp: Some(u64::try_from(at(9, 0)).unwrap()),
                delay: None,
            }),
        }],
    }
    .encode_to_vec();
    let rt_path = h.dir.path().join("rt_f3_eq.pb");
    std::fs::write(&rt_path, frame).unwrap();
    let src: Arc<dyn RtFrameSource> = Arc::new(FileRtSource::new(&rt_path));
    refresh_once(&h.state, &src).await.unwrap();

    // 1. Even when `itineraries.len() <= effective_limit` (limit=200), at shared departure 09:00
    //    the viable `t_ok_0` MUST precede canceled `t_can_eq`!
    let r_all = h
        .get(&format!(
            "/api/route?from=orig&to=dest&min_dep={}&max_dep={}&limit=200",
            at(8, 55),
            at(11, 30)
        ))
        .await;
    assert_eq!(r_all.status, 200, "{}", r_all.body);
    let j_all = r_all.json();
    let itins_all = j_all["itineraries"].as_array().unwrap();
    assert_eq!(itins_all.len(), 71);
    assert_eq!(itins_all[0]["legs"][0]["trip_id"], "t_ok_0");
    assert_eq!(itins_all[0]["is_canceled"], false);
    assert_eq!(itins_all[1]["legs"][0]["trip_id"], "t_can_eq");
    assert_eq!(itins_all[1]["is_canceled"], true);

    // 2. Under default limit=40 (>64 raw candidates), `sim=t_ok_55:cancel` MUST preserve the
    //    simulated-canceled itinerary `t_ok_55` instead of dropping it behind earlier viable rows!
    let r_sim = h
        .get(&format!(
            "/api/route?from=orig&to=dest&min_dep={}&max_dep={}&sim=t_ok_55:cancel",
            at(8, 55),
            at(11, 30)
        ))
        .await;
    assert_eq!(r_sim.status, 200, "{}", r_sim.body);
    let j_sim = r_sim.json();
    let itins_sim = j_sim["itineraries"].as_array().unwrap();
    assert_eq!(itins_sim.len(), 40);
    assert_eq!(j_sim["truncated"], true);
    let sim_row = itins_sim
        .iter()
        .find(|it| it["legs"][0]["trip_id"] == "t_ok_55")
        .expect("simulated canceled trip t_ok_55 must survive limit=40 truncation");
    assert_eq!(sim_row["is_canceled"], true);
    h.stop().await;
}

#[tokio::test]
async fn same_cluster_ifopt_track_swap_surfaces_target_platform_code_on_route_and_trip() {
    use chrono::NaiveDate;
    use prost::Message as _;
    use rtr_core::{
        AgencyId, ClusterEpoch, FeedId, LevelTag, OpenLicense, OperatorUid, RouteId, SchedEpoch,
        StopId, TripId, TzId,
    };
    use rtr_ingest::gtfs_rt::{
        FeedEntity, FeedHeader, FeedMessage, StopTimeUpdate, TripDescriptor, TripUpdate,
    };
    use rtr_serve::{FileRtSource, RtFrameSource, refresh_once};
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
    };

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
    let orig_parent_id = StopId::new("de:08111:6115").unwrap();
    let _s_orig_parent = b
        .add_stop(RawStop {
            feed,
            id: orig_parent_id.clone(),
            name: "Stuttgart Hbf".into(),
            lat: 48.7840,
            lon: 9.1816,
            kind: LocationKind::Station,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        })
        .unwrap();
    let s_orig_p4 = b
        .add_stop(RawStop {
            feed,
            id: StopId::new("de:08111:6115:1:4").unwrap(),
            name: "Stuttgart Hbf".into(),
            lat: 48.7840,
            lon: 9.1816,
            kind: LocationKind::Platform,
            parent_id: Some(orig_parent_id.clone()),
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: Some("4".into()),
            global_ref: None,
        })
        .unwrap();
    let _s_orig_p7 = b
        .add_stop(RawStop {
            feed,
            id: StopId::new("de:08111:6115:1:7").unwrap(),
            name: "Stuttgart Hbf".into(),
            lat: 48.7840,
            lon: 9.1816,
            kind: LocationKind::Platform,
            parent_id: Some(orig_parent_id),
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: Some("7".into()),
            global_ref: None,
        })
        .unwrap();
    let dest_parent_id = StopId::new("de:08111:6000").unwrap();
    let _s_dest_parent = b
        .add_stop(RawStop {
            feed,
            id: dest_parent_id.clone(),
            name: "Esslingen".into(),
            lat: 48.7420,
            lon: 9.3000,
            kind: LocationKind::Station,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        })
        .unwrap();
    let s_dest_p2 = b
        .add_stop(RawStop {
            feed,
            id: StopId::new("de:08111:6000:1:2").unwrap(),
            name: "Esslingen".into(),
            lat: 48.7420,
            lon: 9.3000,
            kind: LocationKind::Platform,
            parent_id: Some(dest_parent_id.clone()),
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: Some("2".into()),
            global_ref: None,
        })
        .unwrap();
    let _s_dest_p_missing = b
        .add_stop(RawStop {
            feed,
            id: StopId::new("de:08111:6000:1:9").unwrap(),
            name: "Esslingen".into(),
            lat: 48.7420,
            lon: 9.3000,
            kind: LocationKind::Platform,
            parent_id: Some(dest_parent_id),
            tz,
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        })
        .unwrap();
    let op = OperatorUid::from_parts(
        &FeedId::new("delfi").unwrap(),
        &AgencyId::new("DB").unwrap(),
    )
    .unwrap();
    let line = b
        .add_line(RawLine {
            feed,
            id: RouteId::new("R_RE1").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op),
            agency_name: None,
            short_name: "RE 1".into(),
            long_name: "RE 1".into(),
            route_type: 106,
            service_class: "RE".into(),
            is_long_distance: false,
        })
        .unwrap();
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    b.add_trip(RawTrip {
        feed,
        line_key: line,
        id: TripId::new("t_ifopt_swap").unwrap(),
        service_date: date,
        short_name: "RE 1".into(),
        headsign: "Esslingen".into(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (
                s_orig_p4,
                StopTime {
                    arr: SchedEpoch::from_utc(at(9, 0)),
                    dep: SchedEpoch::from_utc(at(9, 0)),
                    seq: 1,
                    pickup: true,
                    drop_off: false,
                },
            ),
            (
                s_dest_p2,
                StopTime {
                    arr: SchedEpoch::from_utc(at(9, 20)),
                    dep: SchedEpoch::from_utc(at(9, 20)),
                    seq: 2,
                    pickup: false,
                    drop_off: true,
                },
            ),
        ],
    });
    let tt = b.build().unwrap();
    let h = Harness::default().await;
    h.state.world.install_timetable(Arc::new(tt));

    let frame = FeedMessage {
        header: FeedHeader {
            gtfs_realtime_version: "2.0".to_string(),
            incrementality: Some(0),
            timestamp: Some(u64::try_from(at(8, 55)).unwrap()),
        },
        entity: vec![FeedEntity {
            id: "e_swap".to_string(),
            is_deleted: None,
            trip_update: Some(TripUpdate {
                trip: TripDescriptor {
                    trip_id: Some("t_ifopt_swap".to_string()),
                    start_time: None,
                    start_date: Some("20261222".to_string()),
                    schedule_relationship: None,
                    route_id: None,
                },
                stop_time_update: vec![
                    // Origin swaps from IFOPT :4 (platform "4") to IFOPT :7 (platform "7").
                    StopTimeUpdate {
                        stop_sequence: Some(1),
                        stop_id: Some("de:08111:6115:1:7".to_string()),
                        arrival: None,
                        departure: None,
                        schedule_relationship: None,
                    },
                    // Destination swaps from IFOPT :2 (platform "2") to IFOPT :9 (platform None).
                    StopTimeUpdate {
                        stop_sequence: Some(2),
                        stop_id: Some("de:08111:6000:1:9".to_string()),
                        arrival: None,
                        departure: None,
                        schedule_relationship: None,
                    },
                ],
                timestamp: Some(u64::try_from(at(8, 55)).unwrap()),
                delay: None,
            }),
        }],
    }
    .encode_to_vec();
    let rt_path = h.dir.path().join("rt_ifopt_swap.pb");
    std::fs::write(&rt_path, frame).unwrap();
    let src: Arc<dyn RtFrameSource> = Arc::new(FileRtSource::new(&rt_path));
    refresh_once(&h.state, &src).await.unwrap();

    let snap = h.state.world.snapshot().unwrap();
    let origin_c = snap
        .timetable
        .cluster_id_of(rtr_timetable::StopIdx(s_orig_p4))
        .unwrap()
        .canonical_key();
    let dest_c = snap
        .timetable
        .cluster_id_of(rtr_timetable::StopIdx(s_dest_p2))
        .unwrap()
        .canonical_key();

    let r_route = h
        .get(&format!(
            "/api/route?from={origin_c}&to={dest_c}&min_dep={}&max_dep={}",
            at(8, 50),
            at(9, 30)
        ))
        .await;
    assert_eq!(r_route.status, 200, "{}", r_route.body);
    let j_route = r_route.json();
    let leg = &j_route["itineraries"][0]["legs"][0];
    assert_eq!(leg["trip_id"], "t_ifopt_swap");
    assert_eq!(leg["track_changed"], true);
    assert_eq!(leg["dep_track"], "7");
    assert!(
        leg["arr_track"].is_null(),
        "expected null arr_track when target stop lacks platform_code, got {}",
        leg["arr_track"]
    );

    let r_trip = h
        .get("/api/trip?trip_id=t_ifopt_swap&date=2026-12-22")
        .await;
    assert_eq!(r_trip.status, 200, "{}", r_trip.body);
    let j_trip = r_trip.json();
    assert_eq!(j_trip["stops"][0]["track"], "7");
    assert!(
        j_trip["stops"][1]["track"].is_null(),
        "expected null track on stop 1 when swapped stop lacks platform_code, got {}",
        j_trip["stops"][1]["track"]
    );
    h.stop().await;
}

#[tokio::test]
async fn hub_matching_resolves_unprefixed_stuttgart_and_plus_berlin_with_transfer_times() {
    use chrono::NaiveDate;
    use rtr_core::{
        AgencyId, ClusterEpoch, EpochSec, FeedId, LevelTag, OpenLicense, OperatorUid, RouteId,
        StopId, TripId, TzId,
    };
    use rtr_routing::{ServiceDate, TimetableRtView, TimetableView};
    use rtr_serve::parse_transfer_times_json;
    use rtr_timetable::{
        LocationKind, RawInterLevelEdge, RawLine, RawStop, RawTrip, RtOverlay, StopIdx, StopTime,
        TimetableBuilder, TransferPolicy,
    };

    let tt_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/transfer_times.json");
    let transfer_cfg = parse_transfer_times_json(&tt_path).unwrap();

    let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed = b
        .add_feed(
            FeedId::new("delfi").unwrap(),
            OpenLicense::CcBySa4,
            None,
            "ef".repeat(32),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let mk_stop = |b: &mut TimetableBuilder,
                   id: &str,
                   name: &str,
                   lat: f64,
                   lon: f64,
                   level: LevelTag,
                   plat: &str| {
        b.add_stop(RawStop {
            feed,
            id: StopId::new(id).unwrap(),
            name: name.to_string(),
            lat,
            lon,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level,
            platform_code: Some(plat.to_string()),
            global_ref: None,
        })
        .unwrap()
    };

    // Real DELFI names: unprefixed "Hauptbahnhof" / "Hauptbahnhof (tief)" at Stuttgart
    // (> 260 m apart -> 2 separate clusters) and "S+U Berlin Hauptbahnhof".
    let s_str_surf = mk_stop(
        &mut b,
        "de:08111:6115:0:15",
        "Hauptbahnhof",
        48.7834,
        9.1802,
        LevelTag::Surface,
        "15",
    );
    let s_str_tief = mk_stop(
        &mut b,
        "de:08111:6118:0:101",
        "Hauptbahnhof (tief)",
        48.78576,
        9.1802,
        LevelTag::Tief,
        "101",
    );
    let s_ber_oben = mk_stop(
        &mut b,
        "de:11000:900003201:0:1",
        "S+U Berlin Hauptbahnhof",
        52.5250,
        13.3694,
        LevelTag::Oben,
        "1",
    );
    let s_ber_tief = mk_stop(
        &mut b,
        "de:11000:900003201:0:5",
        "S+U Berlin Hauptbahnhof",
        52.5251,
        13.3695,
        LevelTag::Tief,
        "5",
    );
    let s_bondorf = mk_stop(
        &mut b,
        "de:08115:100:0:2",
        "Bondorf (b Herrenberg)",
        48.5186,
        8.8364,
        LevelTag::Surface,
        "2",
    );

    b.add_inter_level_edge(RawInterLevelEdge {
        from: s_str_surf,
        to: s_str_tief,
        walk_sec: 720,
        step_free: true,
    });
    b.add_inter_level_edge(RawInterLevelEdge {
        from: s_ber_oben,
        to: s_ber_tief,
        walk_sec: 540,
        step_free: true,
    });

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
            operator_uid: Some(op.clone()),
            agency_name: None,
            short_name: "ICE 101".to_string(),
            long_name: "ICE 101".to_string(),
            route_type: 101,
            service_class: "ICE".to_string(),
            is_long_distance: true,
        })
        .unwrap();
    let l_sb = b
        .add_line(RawLine {
            feed,
            id: RouteId::new("s1").unwrap(),
            agency: Some(AgencyId::new("DB").unwrap()),
            operator_uid: Some(op),
            agency_name: None,
            short_name: "S1".to_string(),
            long_name: "S1".to_string(),
            route_type: 109,
            service_class: "S".to_string(),
            is_long_distance: false,
        })
        .unwrap();
    let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    let st_ev = |t: i64, seq: u32, p: bool, d: bool| StopTime {
        arr: SchedEpoch::from_utc(t),
        dep: SchedEpoch::from_utc(t),
        seq,
        pickup: p,
        drop_off: d,
    };
    b.add_trip(RawTrip {
        feed,
        line_key: l_ice,
        id: TripId::new("t_ber_str").unwrap(),
        service_date: date,
        short_name: "101".to_string(),
        headsign: "Stuttgart".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_ber_oben, st_ev(at(7, 0), 1, true, false)),
            (s_ber_tief, st_ev(at(7, 30), 2, true, true)),
            (s_str_surf, st_ev(at(10, 0), 3, false, true)),
        ],
    });
    b.add_trip(RawTrip {
        feed,
        line_key: l_sb,
        id: TripId::new("t_str_bon").unwrap(),
        service_date: date,
        short_name: "S1".to_string(),
        headsign: "Bondorf".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (s_str_tief, st_ev(at(10, 20), 1, true, false)),
            (s_bondorf, st_ev(at(10, 55), 2, false, true)),
        ],
    });
    let tt = Arc::new(b.build().unwrap());

    // Direct compiler verification for both unprefixed Stuttgart and S+U Berlin.
    let compiled = transfer_cfg.to_hub_transfer_rules().compile_for(&tt);
    let d2026 = ServiceDate::from_ymd(2026, 12, 22);
    assert_eq!(
        compiled.resolve_transfer_on(&tt, StopIdx(s_str_surf), StopIdx(s_str_tief), d2026),
        Some((720, 420)),
        "unprefixed Stuttgart Hauptbahnhof -> Hauptbahnhof (tief) must resolve 12m/7m via IFOPT"
    );
    assert_eq!(
        compiled.resolve_transfer_on(&tt, StopIdx(s_ber_oben), StopIdx(s_ber_tief), d2026),
        Some((540, 300)),
        "S+U Berlin Hauptbahnhof oben -> tief must resolve 9m/5m"
    );

    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        config: ServeConfig {
            allow_no_forecast: true,
            ..ServeConfig::default()
        },
        ..HarnessOpts::default()
    })
    .await;
    h.state.world.install_timetable(Arc::clone(&tt));
    h.state.world.set_transfer_times(transfer_cfg);
    let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
        availability: ForecastAvailability::Available,
        generated_at: Some(EpochSec::new(at(6, 50))),
        bundle_sha256: Some("hub-match".to_string()),
        copula_nu: StudentNu::new(4.5).unwrap(),
    });
    for tid in ["t_ber_str", "t_str_bon"] {
        let tidx = tt.trip_idx(&TripId::new(tid).unwrap(), date).unwrap();
        let juid = TimetableRtView::new(&tt, &RtOverlay::empty())
            .trip_meta(tidx.0)
            .unwrap()
            .journey_uid;
        for st in tt.stop_times_of_trip(tidx) {
            fc_src.insert(juid.clone(), st.seq, stop_forecast(0.0, 0.05, 2.0, 6.0));
        }
    }
    install_forecast(&h.state, fc_src);

    let ov = RtOverlay::empty();
    let view = TimetableRtView::new(&tt, &ov);
    let ber_c = view.cluster_of_stop(s_ber_oben).unwrap().canonical_key();
    let bon_c = view.cluster_of_stop(s_bondorf).unwrap().canonical_key();
    let r = h
        .get(&format!(
            "/api/route?from={ber_c}&to={bon_c}&min_dep={}&max_dep={}",
            at(6, 50),
            at(7, 30)
        ))
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    let j = r.json();
    let its = j["itineraries"].as_array().unwrap();
    assert!(
        !its.is_empty(),
        "expected Berlin -> Stuttgart(surf)->Stuttgart(tief)->Bondorf itinerary"
    );
    let tn = &its[0]["transfer_nodes"][0];
    assert_eq!(tn["default_walk_min"], 12);
    assert_eq!(tn["floor_walk_min"], 7);
    assert_eq!(
        tn["override_key"], "stuttgart hbf",
        "cross-cluster Stuttgart surface <-> tief transfer must expose shared override_key: {tn}"
    );

    // Passing hub_walks=<override_key>=7 must override the cross-cluster transfer walk time.
    let ovr_key = tn["override_key"].as_str().unwrap().replace(' ', "%20");
    let r_ovr = h
        .get(&format!(
            "/api/route?from={ber_c}&to={bon_c}&min_dep={}&max_dep={}&hub_walks={ovr_key}=7",
            at(6, 50),
            at(7, 30)
        ))
        .await;
    assert_eq!(r_ovr.status, 200, "{}", r_ovr.body);
    let tn_ovr = &r_ovr.json()["itineraries"][0]["transfer_nodes"][0];
    assert_eq!(tn_ovr["override_key"], "stuttgart hbf");
    assert_eq!(tn_ovr["is_user_override"], true);
    assert_eq!(tn_ovr["min_transfer_min"], 7);
    assert_eq!(tn_ovr["default_walk_min"], 12);
    h.stop().await;
}

#[tokio::test]
async fn horizon_store_serves_cross_namespace_future_dates_dst_and_trip_detail() {
    use chrono::NaiveDate;
    use rtr_core::{
        AgencyId, ClusterEpoch, FeedId, LevelTag, OpenLicense, OperatorUid, RouteId, SchedEpoch,
        StopId, TripId, TzId,
    };
    use rtr_serve::rtr_ingest::{FeedInput, HorizonOptions, TemplateHorizon};
    use rtr_serve::rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
    };

    // Build a primary timetable using gtfs.de-style IDs loaded ONLY for 2026-12-22.
    let mut pb = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let pf_id = FeedId::new("gtfs_de").unwrap();
    let pf = pb
        .add_feed(
            pf_id.clone(),
            OpenLicense::CcBy4,
            None,
            "primary-sha".to_string(),
        )
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let s1 = pb
        .add_stop(RawStop {
            feed: pf,
            id: StopId::new("3mnt").unwrap(),
            name: "Stuttgart Hbf".to_string(),
            lat: 48.7840,
            lon: 9.1816,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        })
        .unwrap();
    let s2 = pb
        .add_stop(RawStop {
            feed: pf,
            id: StopId::new("4xyz").unwrap(),
            name: "Köln Messe/Deutz".to_string(),
            lat: 50.9409,
            lon: 6.9750,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        })
        .unwrap();
    let pl = pb
        .add_line(RawLine {
            feed: pf,
            id: RouteId::new("r_p").unwrap(),
            agency: None,
            agency_name: None,
            operator_uid: Some(
                OperatorUid::from_parts(&pf_id, &AgencyId::new("80").unwrap()).unwrap(),
            ),
            short_name: "ICE 100".to_string(),
            long_name: String::new(),
            route_type: 2,
            service_class: "ICE".to_string(),
            is_long_distance: true,
        })
        .unwrap();
    let today = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    pb.add_trip(RawTrip {
        feed: pf,
        line_key: pl,
        id: TripId::new("3528678097").unwrap(),
        service_date: today,
        short_name: "ICE 100".to_string(),
        headsign: "Köln".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (
                s1,
                StopTime {
                    arr: SchedEpoch::from_utc(at(10, 0)),
                    dep: SchedEpoch::from_utc(at(10, 0)),
                    seq: 1,
                    pickup: true,
                    drop_off: false,
                },
            ),
            (
                s2,
                StopTime {
                    arr: SchedEpoch::from_utc(at(12, 30)),
                    dep: SchedEpoch::from_utc(at(12, 30)),
                    seq: 2,
                    pickup: false,
                    drop_off: true,
                },
            ),
        ],
    });
    pb.set_primary_service_dates(vec![today]);
    let primary_tt = pb.build().unwrap();

    // Build a DELFI-style horizon directory spanning 2026-12-05..2027-03-31 with 0% stop_id overlap.
    let tmp_dir = std::env::temp_dir().join(format!("rtr_horizon_api_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let files: &[(&str, &str)] = &[
        (
            "agency.txt",
            "agency_id,agency_name,agency_url,agency_timezone\n\
             80,DB Fernverkehr AG,https://bahn.de,Europe/Berlin\n",
        ),
        (
            "stops.txt",
            "stop_id,stop_name,stop_lat,stop_lon,location_type\n\
             de:08111:1:1:1,Stuttgart Hbf,48.7841,9.1817,0\n\
             de:05315:2:1:1,Köln Messe/Deutz Bf,50.9410,6.9751,0\n",
        ),
        (
            "routes.txt",
            "route_id,agency_id,route_short_name,route_long_name,route_type\n\
             r_delfi,80,ICE 610,,101\n",
        ),
        (
            "calendar.txt",
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n\
             all,1,1,1,1,1,1,1,20261205,20270331\n",
        ),
        (
            "calendar_dates.txt",
            "service_id,date,exception_type\n\
             all,20270102,2\n",
        ),
        (
            "trips.txt",
            "route_id,service_id,trip_id,trip_short_name,trip_headsign\n\
             r_delfi,all,3528678097,610,Köln\n",
        ),
        (
            "stop_times.txt",
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n\
             3528678097,10:00:00,10:00:00,de:08111:1:1:1,1\n\
             3528678097,12:15:00,12:15:00,de:05315:2:1:1,2\n",
        ),
    ];
    for (name, body) in files {
        std::fs::write(tmp_dir.join(name), body.as_bytes()).unwrap();
    }
    let feed = FeedInput::from_dir(
        FeedId::new("delfi_static").unwrap(),
        OpenLicense::CcBy4,
        &tmp_dir,
    );
    let (template, _) =
        TemplateHorizon::from_gtfs_feeds(&[feed], &HorizonOptions::default()).unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let store = Arc::new(rtr_serve::HorizonStore::new(
        Arc::new(template),
        "delfi_static.zip".to_string(),
        false,
        1,
        4,
    ));

    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        ..HarnessOpts::default()
    })
    .await;
    h.state.world.install_timetable(Arc::new(primary_tt));
    let store_ref = Arc::clone(&store);
    h.state.world.set_horizon(store);

    // 0. Before model loads, horizon ETag reflects missing forecast.
    let r_pre = h
        .get("/api/route?from=e1:3mnt&to=e1:4xyz&date=2027-01-01&min_dep=09:00&max_dep=12:00")
        .await;
    assert_eq!(r_pre.status, 200, "{}", r_pre.body);
    let etag_pre = r_pre.headers.get("etag").unwrap().clone();
    assert_eq!(
        r_pre.json()["itineraries"][0]["forecast_status"].as_str(),
        Some("model_unavailable")
    );

    install_forecast(
        &h.state,
        InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(h.state.now()),
            bundle_sha256: Some("horizon-fc-test".to_string()),
            copula_nu: StudentNu::new(4.5).unwrap(),
        }),
    );

    // After model loads, sending pre-model ETag must return 200 (not stale 304) with beyond_horizon!
    let r_post = http(
        h.public,
        "GET",
        "/api/route?from=e1:3mnt&to=e1:4xyz&date=2027-01-01&min_dep=09:00&max_dep=12:00",
        None,
        &[("If-None-Match", &etag_pre)],
    )
    .await;
    assert_eq!(r_post.status, 200, "forecast warmup must bust horizon ETag");
    assert_eq!(
        r_post.json()["itineraries"][0]["forecast_status"].as_str(),
        Some("beyond_horizon")
    );
    let etag_post = r_post.headers.get("etag").unwrap().clone();
    assert_ne!(etag_pre, etag_post);

    // 1. /api/health advertises the full DELFI horizon end date.
    let hj = h.get("/api/health").await.json();
    assert_eq!(hj["service_date_max"].as_str(), Some("2027-03-31"));
    assert_eq!(hj["horizon_source"].as_str(), Some("delfi_static.zip"));
    assert_eq!(hj["horizon_template_trips"].as_u64(), Some(1));
    assert_eq!(hj["horizon_date_min"].as_str(), Some("2026-12-05"));
    assert_eq!(hj["horizon_date_max"].as_str(), Some("2027-03-31"));

    // 2. Query Fri 1 Jan 2027 using gtfs.de cluster IDs -> crosswalked seamlessly to DELFI!
    let r_jan1 = h
        .get("/api/route?from=e1:3mnt&to=e1:4xyz&date=2027-01-01&min_dep=09:00&max_dep=12:00")
        .await;
    assert_eq!(r_jan1.status, 200, "{}", r_jan1.body);
    let j_jan1 = r_jan1.json();
    let its_jan1 = j_jan1["itineraries"].as_array().unwrap();
    assert_eq!(
        its_jan1.len(),
        1,
        "expected DELFI trip on 2027-01-01: {j_jan1}"
    );
    let leg0 = &its_jan1[0]["legs"][0];
    assert_eq!(leg0["trip_id"].as_str(), Some("3528678097"));
    assert_eq!(leg0["dep_min"].as_i64(), Some(600));
    assert_eq!(leg0["arr_min"].as_i64(), Some(735));
    assert_eq!(j_jan1["date"].as_str(), Some("2027-01-01"));
    assert_eq!(
        its_jan1[0]["forecast_status"].as_str(),
        Some("beyond_horizon"),
        "healthy live model + future horizon day must report beyond_horizon: {}",
        its_jan1[0]
    );
    assert!(
        its_jan1[0]["forecast_opens_in_min"].as_f64().unwrap_or(0.0) > 2880.0,
        "expected forecast_opens_in_min > 48h for 2027-01-01: {}",
        its_jan1[0]
    );

    // 3. /api/trip resolves the future DELFI trip on 2027-01-01 (even when primary shares the same trip_id on today!).
    let r_trip = h.get("/api/trip?trip_id=3528678097&date=2027-01-01").await;
    assert_eq!(r_trip.status, 200, "{}", r_trip.body);
    let j_trip = r_trip.json();
    assert_eq!(j_trip["stops"].as_array().unwrap().len(), 2);
    assert_eq!(
        j_trip["service_date"].as_str(),
        Some("2027-01-01"),
        "colliding primary trip_id must not shadow future DELFI trip: {j_trip}"
    );

    // 4. DST spring-forward date 2027-03-28 (CEST +02:00): 10:00 local = 08:00 UTC.
    // Querying with explicit UTC epochs [07:45 UTC, 08:15 UTC] must match the 10:00 CEST train
    // (NOT 09:00 UTC as CET would!).
    let dst_dep_utc = NaiveDate::from_ymd_opt(2027, 3, 28)
        .unwrap()
        .and_hms_opt(8, 0, 0)
        .unwrap()
        .and_utc()
        .timestamp();
    let r_dst = h
        .get(&format!(
            "/api/route?from=e1:3mnt&to=e1:4xyz&date=2027-03-28&min_dep={}&max_dep={}",
            dst_dep_utc - 900,
            dst_dep_utc + 900
        ))
        .await;
    assert_eq!(r_dst.status, 200, "{}", r_dst.body);
    let j_dst = r_dst.json();
    let its_dst = j_dst["itineraries"].as_array().unwrap();
    assert_eq!(
        its_dst.len(),
        1,
        "expected 10:00 CEST trip at 08:00 UTC: {j_dst}"
    );
    assert_eq!(its_dst[0]["legs"][0]["dep_min"].as_i64(), Some(600));

    // 5. Excluded date (2027-01-02 via exception_type=2) returns 0 itineraries cleanly.
    let r_off = h
        .get("/api/route?from=e1:3mnt&to=e1:4xyz&date=2027-01-02&min_dep=09:00&max_dep=12:00")
        .await;
    assert_eq!(r_off.status, 200, "{}", r_off.body);
    assert!(r_off.json()["itineraries"].as_array().unwrap().is_empty());

    // 6. invalidate_cache() drops materialized days and bumps generation (busts ETag).
    assert!(store_ref.cached_day_count() >= 1);
    let gen_before = store_ref.generation();
    let gen_after = store_ref.invalidate_cache();
    assert_eq!(store_ref.cached_day_count(), 0);
    assert_eq!(gen_after, gen_before + 1);

    h.stop().await;
}

#[tokio::test]
async fn future_horizon_and_primary_beyond_horizon_routes_get_ml_forecasts_and_cache() {
    use chrono::NaiveDate;
    use rtr_core::{
        AgencyId, ClusterEpoch, EpochSec, FactorVec, FeedId, JourneyUidV2, LevelTag, OpenLicense,
        OperatorUid, RouteId, SchedEpoch, StopId, TripId, TzId,
    };
    use rtr_ingest::FeedInput;
    use rtr_ingest::horizon::{HorizonOptions, TemplateHorizon};
    use rtr_routing::StopEventForecast;
    use rtr_serve::{FutureForecastScorer, FutureTripTarget};
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
    };
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct StubFutureScorer {
        sha: std::sync::Mutex<Option<String>>,
        calls: AtomicUsize,
        fail: AtomicBool,
        delay_ms: std::sync::atomic::AtomicU64,
    }

    impl FutureForecastScorer for StubFutureScorer {
        fn bundle_sha256(&self) -> Option<String> {
            self.sha.lock().unwrap().clone()
        }

        fn score_future_trips(
            &self,
            tt: &Arc<rtr_timetable::Timetable>,
            trip_juids: &[Option<JourneyUidV2>],
            targets: &[FutureTripTarget],
            now: EpochSec,
        ) -> Result<
            Option<(
                ForecastSnapshotMeta,
                std::collections::HashMap<(JourneyUidV2, u32), StopEventForecast>,
            )>,
            String,
        > {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let delay = self.delay_ms.load(Ordering::SeqCst);
            if delay > 0 {
                std::thread::sleep(std::time::Duration::from_millis(delay));
            }
            if self.fail.load(Ordering::SeqCst) {
                return Err("injected scorer failure".to_string());
            }
            let sha = self.bundle_sha256();
            let mut out = std::collections::HashMap::new();
            for target in targets {
                let Some(uid) = trip_juids.get(target.trip_idx.idx()).and_then(Clone::clone) else {
                    continue;
                };
                let mut pmf = [0.0f32; rtr_routing::NUM_DELAY_BINS];
                pmf[0] = 0.5;
                pmf[4] = 0.25;
                pmf[6] = 0.15;
                pmf[8] = 0.10;
                for st in tt.stop_times_of_trip(target.trip_idx) {
                    out.insert(
                        (uid.clone(), st.seq),
                        StopEventForecast::from_factor_vec_with_stats(
                            0.01,
                            0.25,
                            0.10,
                            5.5,
                            2.0,
                            6.0,
                            12.0,
                            18.0,
                            24.0,
                            pmf,
                            None,
                            FactorVec([0.1; FactorVec::DIM]),
                        ),
                    );
                }
            }
            Ok(Some((
                ForecastSnapshotMeta {
                    availability: ForecastAvailability::Available,
                    generated_at: Some(now),
                    bundle_sha256: sha,
                    copula_nu: StudentNu::new(4.5).unwrap(),
                },
                out,
            )))
        }
    }

    let tmp_dir = std::env::temp_dir().join(format!(
        "rtr_future_ml_horizon_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    std::fs::write(
        tmp_dir.join("agency.txt"),
        "agency_id,agency_name,agency_url,agency_timezone\n\
         db,DB Fernverkehr AG,https://example.org,Europe/Berlin\n",
    )
    .unwrap();
    std::fs::write(
        tmp_dir.join("stops.txt"),
        "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\n\
         de:05314:1:1:1,Bonn Hbf,50.7320,7.0971,0,\n\
         de:07338:1:1:1,Schifferstadt,49.3928,8.3649,0,\n",
    )
    .unwrap();
    std::fs::write(
        tmp_dir.join("routes.txt"),
        "route_id,agency_id,route_short_name,route_long_name,route_type\n\
         r_ice,db,ICE 11,Bonn - Schifferstadt,101\n",
    )
    .unwrap();
    std::fs::write(
        tmp_dir.join("calendar.txt"),
        "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n\
         daily,1,1,1,1,1,1,1,20261205,20270331\n",
    )
    .unwrap();
    std::fs::write(
        tmp_dir.join("trips.txt"),
        "route_id,service_id,trip_id,trip_headsign\n\
         r_ice,daily,3529415089,Schifferstadt\n",
    )
    .unwrap();
    std::fs::write(
        tmp_dir.join("stop_times.txt"),
        "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n\
         3529415089,10:00:00,10:00:00,de:05314:1:1:1,1\n\
         3529415089,12:15:00,12:15:00,de:07338:1:1:1,2\n",
    )
    .unwrap();

    let mut pb = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
    let feed_id = FeedId::new("fv_free").unwrap();
    let f = pb
        .add_feed(feed_id.clone(), OpenLicense::CcBySa4, None, "p".to_string())
        .unwrap();
    let tz = TzId::new("Europe/Berlin").unwrap();
    let s1 = pb
        .add_stop(RawStop {
            feed: f,
            id: StopId::new("avvx").unwrap(),
            name: "Bonn Hbf".to_string(),
            lat: 50.7320,
            lon: 7.0971,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: Some("de:05314:1".to_string()),
        })
        .unwrap();
    let s2 = pb
        .add_stop(RawStop {
            feed: f,
            id: StopId::new("bmf0").unwrap(),
            name: "Schifferstadt".to_string(),
            lat: 49.3928,
            lon: 8.3649,
            kind: LocationKind::Platform,
            parent_id: None,
            tz,
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: Some("de:07338:1".to_string()),
        })
        .unwrap();
    let line = pb
        .add_line(RawLine {
            feed: f,
            id: RouteId::new("r1").unwrap(),
            agency: None,
            agency_name: Some("DB Fernverkehr AG".to_string()),
            operator_uid: Some(
                OperatorUid::from_parts(&feed_id, &AgencyId::new("80").unwrap()).unwrap(),
            ),
            short_name: "ICE 11".to_string(),
            long_name: "Bonn - Schifferstadt".to_string(),
            route_type: 101,
            service_class: "ICE".to_string(),
            is_long_distance: true,
        })
        .unwrap();
    // Primary day +7 (well past Harness's default clock) to verify uncovered primary beyond-horizon scoring.
    let d_today = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
    let d_day2 = NaiveDate::from_ymd_opt(2026, 12, 29).unwrap();
    let d_day2_dep = d_day2.and_hms_opt(9, 0, 0).unwrap().and_utc().timestamp();
    let d_day2_arr = d_day2.and_hms_opt(11, 15, 0).unwrap().and_utc().timestamp();
    pb.add_trip(RawTrip {
        feed: f,
        line_key: line,
        id: TripId::new("prim-d2").unwrap(),
        service_date: d_day2,
        short_name: "ICE 11".to_string(),
        headsign: "Schifferstadt".to_string(),
        direction_id: Some(0),
        block_id: None,
        stop_times: vec![
            (
                s1,
                StopTime {
                    arr: SchedEpoch::from_utc(d_day2_dep),
                    dep: SchedEpoch::from_utc(d_day2_dep),
                    seq: 1,
                    pickup: true,
                    drop_off: false,
                },
            ),
            (
                s2,
                StopTime {
                    arr: SchedEpoch::from_utc(d_day2_arr),
                    dep: SchedEpoch::from_utc(d_day2_arr),
                    seq: 2,
                    pickup: false,
                    drop_off: true,
                },
            ),
        ],
    });
    pb.set_primary_service_dates(vec![d_today, d_day2]);
    let primary_tt = pb.build().unwrap();

    let feed = FeedInput::from_dir(
        FeedId::new("delfi_static").unwrap(),
        OpenLicense::CcBy4,
        &tmp_dir,
    );
    let (template, _) =
        TemplateHorizon::from_gtfs_feeds(&[feed], &HorizonOptions::default()).unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let store = Arc::new(rtr_serve::HorizonStore::new(
        Arc::new(template),
        "delfi_static.zip".to_string(),
        false,
        1,
        4,
    ));

    let h = Harness::start(HarnessOpts {
        load_timetable: false,
        ..HarnessOpts::default()
    })
    .await;
    h.state.world.install_timetable(Arc::new(primary_tt));
    h.state.world.set_horizon(store);
    install_forecast(
        &h.state,
        InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(h.state.now()),
            bundle_sha256: Some("sha-a".to_string()),
            copula_nu: StudentNu::new(4.5).unwrap(),
        }),
    );

    let scorer = Arc::new(StubFutureScorer {
        sha: std::sync::Mutex::new(Some("sha-a".to_string())),
        calls: AtomicUsize::new(0),
        fail: AtomicBool::new(false),
        delay_ms: std::sync::atomic::AtomicU64::new(0),
    });
    h.state
        .set_future_forecast_scorer(Arc::clone(&scorer) as Arc<dyn FutureForecastScorer>);

    // 1. Failing scorer degrades gracefully to HTTP 200 `beyond_horizon` without poisoning cache.
    scorer.fail.store(true, Ordering::SeqCst);
    let r_fail = h
        .get("/api/route?from=e1:avvx&to=e1:bmf0&date=2027-01-03&min_dep=09:00&max_dep=12:00")
        .await;
    assert_eq!(r_fail.status, 200, "{}", r_fail.body);
    assert_eq!(
        r_fail.json()["itineraries"][0]["forecast_status"].as_str(),
        Some("beyond_horizon")
    );
    assert_eq!(scorer.calls.load(Ordering::SeqCst), 1);

    // 2. Healthy scorer populates full ML forecast on 2027-01-03 (Bonn -> Schifferstadt).
    scorer.fail.store(false, Ordering::SeqCst);
    let r1 = h
        .get("/api/route?from=e1:avvx&to=e1:bmf0&date=2027-01-03&min_dep=09:00&max_dep=12:00")
        .await;
    assert_eq!(r1.status, 200, "{}", r1.body);
    let j1 = r1.json();
    let it1 = &j1["itineraries"][0];
    assert_eq!(it1["forecast_status"].as_str(), Some("full"), "{it1}");
    assert_eq!(it1["metrics"]["has_forecast"].as_bool(), Some(true));
    assert!(it1["forecast_opens_in_min"].is_null());
    assert!(it1["metrics"]["expected_duration_min"].as_f64().unwrap() > 130.0);
    assert_eq!(it1["legs"][0]["is_ml_forecast"].as_bool(), Some(true));
    assert_eq!(scorer.calls.load(Ordering::SeqCst), 2);

    // 3. Repeated request for the same day/bundle hits the per-day cache (no extra ML call).
    let r2 = h
        .get("/api/route?from=e1:avvx&to=e1:bmf0&date=2027-01-03&min_dep=09:00&max_dep=12:00")
        .await;
    assert_eq!(r2.status, 200, "{}", r2.body);
    assert_eq!(
        r2.json()["itineraries"][0]["forecast_status"].as_str(),
        Some("full")
    );
    let etag_sha_a = r2.headers.get("etag").expect("etag header").clone();
    assert_eq!(scorer.calls.load(Ordering::SeqCst), 2);

    // 3b. `/api/trip` on cached horizon trip reuses ML forecasts with zero extra calls.
    let trip_h = h.get("/api/trip?trip_id=3529415089&date=2027-01-03").await;
    assert_eq!(trip_h.status, 200, "{}", trip_h.body);
    let trip_h_stops = trip_h.json()["stops"].as_array().cloned().unwrap();
    assert!(!trip_h_stops.is_empty());
    assert!(
        trip_h_stops
            .iter()
            .all(|s| s["has_forecast"].as_bool() == Some(true)
                && (s["expected_delay_min"].as_f64().unwrap() - 5.5).abs() < 1e-6),
        "{trip_h_stops:?}"
    );
    assert_eq!(scorer.calls.load(Ordering::SeqCst), 2);

    // 4. Changing champion bundle_sha256 invalidates both ETag (no stale 304!) and cache.
    *scorer.sha.lock().unwrap() = Some("sha-b".to_string());
    let r3 = http(
        h.public,
        "GET",
        "/api/route?from=e1:avvx&to=e1:bmf0&date=2027-01-03&min_dep=09:00&max_dep=12:00",
        None,
        &[("If-None-Match", &etag_sha_a)],
    )
    .await;
    assert_eq!(
        r3.status, 200,
        "expected 200 after bundle reload, got {}",
        r3.status
    );
    let etag_sha_b = r3.headers.get("etag").expect("etag header").clone();
    assert_ne!(etag_sha_a, etag_sha_b);
    assert_eq!(
        r3.json()["itineraries"][0]["forecast_status"].as_str(),
        Some("full")
    );
    assert_eq!(scorer.calls.load(Ordering::SeqCst), 3);

    // 5. Primary timetable day+7 (past forecast_horizon_sec) gets on-demand ML forecasts
    // on both `/api/route` and `/api/trip` (with `/api/trip` reusing the cache).
    let r_d2 = h
        .get("/api/route?from=e1:avvx&to=e1:bmf0&date=2026-12-29&min_dep=09:00&max_dep=12:00")
        .await;
    assert_eq!(r_d2.status, 200, "{}", r_d2.body);
    let it_d2 = &r_d2.json()["itineraries"][0];
    assert_eq!(it_d2["forecast_status"].as_str(), Some("full"), "{it_d2}");
    assert_eq!(it_d2["metrics"]["has_forecast"].as_bool(), Some(true));
    assert_eq!(scorer.calls.load(Ordering::SeqCst), 4);

    let trip_d2 = h.get("/api/trip?trip_id=prim-d2&date=2026-12-29").await;
    assert_eq!(trip_d2.status, 200, "{}", trip_d2.body);
    let trip_d2_stops = trip_d2.json()["stops"].as_array().cloned().unwrap();
    assert!(
        trip_d2_stops
            .iter()
            .all(|s| s["has_forecast"].as_bool() == Some(true)
                && (s["expected_delay_min"].as_f64().unwrap() - 5.5).abs() < 1e-6),
        "{trip_d2_stops:?}"
    );
    assert_eq!(scorer.calls.load(Ordering::SeqCst), 4);

    // 6. Cold `/api/trip` on an uncached future date scores on-demand and caches.
    let trip_cold = h.get("/api/trip?trip_id=3529415089&date=2027-01-05").await;
    assert_eq!(trip_cold.status, 200, "{}", trip_cold.body);
    assert!(
        trip_cold.json()["stops"]
            .as_array()
            .unwrap()
            .iter()
            .all(|s| s["has_forecast"].as_bool() == Some(true)),
        "{}",
        trip_cold.body
    );
    assert_eq!(scorer.calls.load(Ordering::SeqCst), 5);

    // 7. Concurrent cold `/api/route` requests for the same uncached date single-flight to 1 ML call.
    scorer.delay_ms.store(150, Ordering::SeqCst);
    let url_conc = "/api/route?from=e1:avvx&to=e1:bmf0&date=2027-01-04&min_dep=09:00&max_dep=12:00";
    let (rc1, rc2) = tokio::join!(h.get(url_conc), h.get(url_conc));
    assert_eq!(rc1.status, 200, "{}", rc1.body);
    assert_eq!(rc2.status, 200, "{}", rc2.body);
    assert_eq!(
        rc1.json()["itineraries"][0]["forecast_status"].as_str(),
        Some("full")
    );
    assert_eq!(
        rc2.json()["itineraries"][0]["forecast_status"].as_str(),
        Some("full")
    );
    assert_eq!(scorer.calls.load(Ordering::SeqCst), 6);

    h.stop().await;
}

#[tokio::test]
async fn readyz_supports_strict_traffic_invalid_and_draining_without_health_rev_flap() {
    let h = Harness::default().await;
    // Timetable is loaded, forecast is missing -> strict is 503, traffic is 200.
    let strict_default = h.get("/readyz").await;
    assert_eq!(strict_default.status, 503);
    assert_eq!(strict_default.json()["ready"], false);
    assert_eq!(strict_default.json()["draining"], false);
    assert_eq!(strict_default.json()["degraded_reason"], "forecast_stale");
    assert_eq!(strict_default.json()["mode"], "full");
    let rev_after_first = h.state.world.health_rev();

    let strict_explicit = h.get("/readyz?mode=strict").await;
    assert_eq!(strict_explicit.status, 503);
    assert_eq!(h.get("/readyz?mode=").await.status, 503);
    assert_eq!(h.get("/readyz?mode=STRICT").await.status, 503);

    let traffic = h.get("/readyz?mode=traffic").await;
    assert_eq!(traffic.status, 200, "{}", traffic.body);
    let tj = traffic.json();
    assert_eq!(tj["ready"], true);
    assert_eq!(tj["degraded"], true);
    assert_eq!(tj["degraded_reason"], "forecast_stale");
    assert_eq!(tj["draining"], false);
    assert_eq!(tj["mode"], "full");
    assert_eq!(
        tj["degraded_flags"],
        strict_default.json()["degraded_flags"]
    );
    assert_eq!(h.get("/readyz?mode=TRAFFIC").await.status, 200);
    // Alternating strict/traffic must not flap health_rev.
    assert_eq!(h.state.world.health_rev(), rev_after_first);

    let bogus = h.get("/readyz?mode=bogus").await;
    assert_eq!(bogus.status, 400, "{}", bogus.body);

    // Even in traffic mode and with fresh forecast, draining always forces 503.
    fresh_forecast(&h);
    assert_eq!(h.get("/readyz").await.status, 200);
    let rev_before_drain = h.state.world.health_rev();
    h.state.set_draining();
    let drained_strict = h.get("/readyz").await;
    assert_eq!(drained_strict.status, 503);
    let dj = drained_strict.json();
    assert_eq!(dj["ready"], false);
    assert_eq!(dj["degraded"], true);
    assert_eq!(dj["degraded_reason"], "draining");
    assert_eq!(dj["draining"], true);
    assert!(
        dj["degraded_flags"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "draining")
    );
    let drained_traffic = h.get("/readyz?mode=traffic").await;
    assert_eq!(drained_traffic.status, 503);
    let dtj = drained_traffic.json();
    assert_eq!(dtj["ready"], false);
    assert_eq!(dtj["draining"], true);
    assert_eq!(dtj["degraded_reason"], "draining");
    assert!(
        dtj["degraded_flags"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "draining")
    );
    assert_eq!(h.state.world.health_rev(), rev_before_drain);
    let metrics = h.admin_get("/metrics").await;
    assert!(metrics.body.contains("rtr_ready 0"));

    h.stop().await;
}

#[tokio::test]
async fn route_sim_delay_cancel_populates_live_counts_and_bypasses_etag() {
    let h = Harness::default().await;
    fresh_forecast(&h);

    let route_url = h.route_path("");
    let base = h.get(&route_url).await;
    assert_eq!(base.status, 200, "{}", base.body);
    let base_etag = base
        .headers
        .get("etag")
        .cloned()
        .expect("baseline /api/route must emit an etag");
    let base_json = base.json();
    assert_eq!(base_json["live"]["canceled_trips"], 0);
    assert_eq!(
        base_json["live"]["simulated_trip_ids"],
        serde_json::json!([])
    );

    let cached = http(
        h.public,
        "GET",
        &route_url,
        None,
        &[("If-None-Match", &base_etag)],
    )
    .await;
    assert_eq!(cached.status, 304);

    // Delay sim with a matching baseline ETag must bypass 304, omit ETag, and leave world overlay clean.
    let sim_delay = http(
        h.public,
        "GET",
        &h.route_path("&sim=t_ice22:20"),
        None,
        &[("If-None-Match", &base_etag)],
    )
    .await;
    assert_eq!(sim_delay.status, 200, "{}", sim_delay.body);
    assert!(
        !sim_delay.headers.contains_key("etag"),
        "sim response must omit etag"
    );
    let dj = sim_delay.json();
    assert_eq!(dj["live"]["canceled_trips"], 0);
    assert_eq!(
        dj["live"]["simulated_trip_ids"],
        serde_json::json!(["t_ice22"])
    );
    let delayed_ice22 = dj["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["legs"][0]["trip_id"] == "t_ice22")
        .expect("ICE 22 itinerary");
    assert_eq!(delayed_ice22["is_canceled"], false);
    assert_eq!(delayed_ice22["legs"][0]["dep_delay_sec"], 1200);
    assert_eq!(delayed_ice22["legs"][0]["arr_delay_sec"], 1200);
    assert_eq!(h.state.world.overlay_counts().cancelled_trips, 0);

    // Cancel + delay sim updates live.canceled_trips and simulated_trip_ids without mutating shared state.
    let sim_cancel = http(
        h.public,
        "GET",
        &h.route_path("&sim=t_ice22:cancel&sim=t_re70:15"),
        None,
        &[("If-None-Match", &base_etag)],
    )
    .await;
    assert_eq!(sim_cancel.status, 200, "{}", sim_cancel.body);
    assert!(!sim_cancel.headers.contains_key("etag"));
    let cj = sim_cancel.json();
    assert_eq!(cj["live"]["canceled_trips"], 1);
    assert_eq!(
        cj["live"]["simulated_trip_ids"],
        serde_json::json!(["t_ice22", "t_re70"])
    );
    let canceled_ice22 = cj["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["legs"][0]["trip_id"] == "t_ice22")
        .expect("ICE 22 itinerary");
    let delayed_re70 = cj["itineraries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["legs"][0]["trip_id"] == "t_re70")
        .expect("RE 70 itinerary");
    assert_eq!(canceled_ice22["is_canceled"], true);
    assert_eq!(delayed_re70["is_canceled"], false);
    assert_eq!(delayed_re70["legs"][0]["dep_delay_sec"], 900);
    assert_eq!(h.state.world.overlay_counts().cancelled_trips, 0);

    // Unmatched sim trip ID still bypasses ETag without fabricating simulated_trip_ids.
    let sim_unknown = http(
        h.public,
        "GET",
        &h.route_path("&sim=unknown_trip:10"),
        None,
        &[("If-None-Match", &base_etag)],
    )
    .await;
    assert_eq!(sim_unknown.status, 200, "{}", sim_unknown.body);
    assert!(!sim_unknown.headers.contains_key("etag"));
    let uj = sim_unknown.json();
    assert_eq!(uj["live"]["canceled_trips"], 0);
    assert_eq!(uj["live"]["simulated_trip_ids"], serde_json::json!([]));

    // Subsequent non-sim request with the baseline ETag still resolves to 304.
    let after = http(
        h.public,
        "GET",
        &route_url,
        None,
        &[("If-None-Match", &base_etag)],
    )
    .await;
    assert_eq!(after.status, 304);

    h.stop().await;
}
