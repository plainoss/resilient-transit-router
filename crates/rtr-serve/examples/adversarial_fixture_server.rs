//! Deterministic zero-network fixture server for headless Playwright E2E CI tests.
//!
//! Loads `fixtures/adversarial/` with `ManualClock` frozen at `2026-12-27T07:30:00+01:00`,
//! installs deterministic `RtOverlay` + `InMemoryForecastSource` + `TransferTimesConfig`,
//! serves `web-app/dist`, exposes `POST /admin/test-clock` to step across midnight,
//! and prints `READY http://127.0.0.1:<port>` on stdout when bound (< 400 ms boot).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::HashMap;
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use chrono::NaiveDate;
use rtr_core::{Clock, EpochSec, FactorVec, RealtimeState, StudentNu, TripId};
use rtr_ingest::{HealthCounters, IngestOptions, ingest_gtfs_pair_from_dir};
use rtr_routing::{
    ForecastAvailability, ForecastSnapshotMeta, InMemoryForecastSource, NUM_DELAY_BINS,
    StopEventForecast, TimetableRtView, TimetableView,
};
use rtr_serve::{
    AppState, AuditBus, ForecastSnapshot, ServeConfig, TransferTimesConfig, public_router,
};
use rtr_timetable::{RtOverlay, StopEventRt, Timetable, TripIdx, TripRt};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::net::TcpListener;

struct ManualClock(AtomicI64);

impl ManualClock {
    fn new(epoch: i64) -> Self {
        Self(AtomicI64::new(epoch))
    }
    fn set(&self, epoch: i64) {
        self.0.store(epoch, Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now_epoch_sec(&self) -> EpochSec {
        EpochSec::new(self.0.load(Ordering::SeqCst))
    }
}

#[derive(Deserialize)]
struct TestClockReq {
    epoch: i64,
}

async fn set_test_clock(
    State(clock): State<Arc<ManualClock>>,
    Json(body): Json<TestClockReq>,
) -> Json<Value> {
    clock.set(body.epoch);
    Json(json!({ "ok": true, "epoch": body.epoch }))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn build_adversarial_overlay(tt: &Timetable, now_ts: EpochSec) -> RtOverlay {
    let d27 = NaiveDate::from_ymd_opt(2026, 12, 27).unwrap();
    let d26 = NaiveDate::from_ymd_opt(2026, 12, 26).unwrap();
    let mut trips: HashMap<TripIdx, TripRt> = HashMap::new();

    // S01: NJ 420 arrives 13m early at Frankfurt (-780s), ICE 49 arrives 3m early at München (-180s)
    if let Some(t_nj420) = tt.trip_idx(&TripId::new("T_S01_NJ420").unwrap(), d27) {
        trips.insert(
            t_nj420,
            TripRt {
                trip_delay_sec: Some(-780),
                state: RealtimeState::Early(-780),
                stop_events: vec![
                    StopEventRt::from_delays(Some(0), Some(0)),
                    StopEventRt::from_delays(Some(-780), Some(-780)),
                ],
                update_ts: Some(now_ts),
                dep_track_overrides: vec![(0, "4".into())],
                arr_track_overrides: vec![(1, "7".into())],
                ..TripRt::default()
            },
        );
    }
    if let Some(t_ice49) = tt.trip_idx(&TripId::new("T_S01_ICE49").unwrap(), d27) {
        trips.insert(
            t_ice49,
            TripRt {
                trip_delay_sec: Some(0),
                state: RealtimeState::Scheduled,
                stop_events: vec![
                    StopEventRt::from_delays(Some(0), Some(0)),
                    StopEventRt::from_delays(Some(-180), Some(-180)),
                ],
                update_ts: Some(now_ts),
                dep_track_overrides: vec![(0, "8".into())],
                arr_track_overrides: vec![(1, "20".into())],
                ..TripRt::default()
            },
        );
    }

    // S02/S04: Coupled overnight NJ 490 & NJ 40420 with directional dep/arr shunt tracks at NUN
    if let Some(t_nj490) = tt.trip_idx(&TripId::new("T_S02_NJ490").unwrap(), d26) {
        trips.insert(
            t_nj490,
            TripRt {
                trip_delay_sec: Some(540),
                state: RealtimeState::Delayed(540),
                stop_events: vec![
                    StopEventRt::from_delays(Some(0), Some(0)),
                    StopEventRt::from_delays(Some(540), Some(1320)),
                    StopEventRt::from_delays(Some(1320), Some(1320)),
                ],
                update_ts: Some(now_ts),
                track_overrides: vec![(1, "5".into())],
                dep_track_overrides: vec![(1, "4".into())],
                arr_track_overrides: vec![(1, "5".into())],
                train_number_override: Some("490".into()),
                ..TripRt::default()
            },
        );
    }
    if let Some(t_nj40420) = tt.trip_idx(&TripId::new("T_S02_NJ40420").unwrap(), d26) {
        trips.insert(
            t_nj40420,
            TripRt {
                trip_delay_sec: Some(1380),
                state: RealtimeState::Delayed(1380),
                stop_events: vec![
                    StopEventRt::from_delays(Some(0), Some(0)),
                    StopEventRt::from_delays(Some(2700), Some(1380)),
                    StopEventRt::from_delays(Some(1380), Some(1380)),
                ],
                update_ts: Some(now_ts),
                track_overrides: vec![(1, "4".into())],
                dep_track_overrides: vec![(1, "4".into())],
                arr_track_overrides: vec![(1, "4".into())],
                train_number_override: Some("40420".into()),
                ..TripRt::default()
            },
        );
    }

    // S08: ICE 701 with IFOPT in platform_ifopt_overrides (never in track_overrides!) & track swap 5 -> 11
    if let Some(t_ice701) = tt.trip_idx(&TripId::new("T_S08_ICE701").unwrap(), d27) {
        let mut s1 = StopEventRt::from_delays(Some(1500), Some(300));
        s1.track_changed = true;
        trips.insert(
            t_ice701,
            TripRt {
                trip_delay_sec: Some(120),
                state: RealtimeState::Delayed(120),
                stop_events: vec![
                    StopEventRt::from_delays(Some(1080), Some(120)),
                    s1,
                    StopEventRt::from_delays(Some(300), Some(300)),
                    StopEventRt::from_delays(Some(300), Some(300)),
                ],
                update_ts: Some(now_ts),
                track_overrides: vec![(0, "7 A".into()), (1, "11".into())],
                dep_track_overrides: vec![(0, "7 A".into()), (1, "11".into())],
                arr_track_overrides: vec![(1, "11".into()), (3, "20".into())],
                platform_ifopt_overrides: vec![(0, "de:07334:35001:4:2".into())],
                ..TripRt::default()
            },
        );
    }

    // S10: Partial cancellation on T_S06_IC87 (canceled leg inside 2-leg SCH->STU->BON itinerary)
    if let Some(t_ic87) = tt.trip_idx(&TripId::new("T_S06_IC87").unwrap(), d27) {
        trips.insert(
            t_ic87,
            TripRt {
                state: RealtimeState::Cancelled,
                update_ts: Some(now_ts),
                ..TripRt::default()
            },
        );
    }
    if let Some(t_canc1) = tt.trip_idx(&TripId::new("T_CANC_LD_01").unwrap(), d27) {
        trips.insert(
            t_canc1,
            TripRt {
                state: RealtimeState::Cancelled,
                update_ts: Some(now_ts),
                ..TripRt::default()
            },
        );
    }

    let mut ov = RtOverlay::empty();
    ov.trips = trips;
    ov.snapshot_ts = Some(now_ts);
    ov
}

fn build_adversarial_forecast(tt: &Timetable, adv_dir: &Path) -> InMemoryForecastSource {
    let raw = std::fs::read_to_string(adv_dir.join("forecasts/non_neg_pmf15_only.json")).unwrap();
    let doc: Value = serde_json::from_str(&raw).unwrap();
    let mut pmf15 = [0.0f32; NUM_DELAY_BINS];
    for (i, v) in doc["pmf15"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .take(NUM_DELAY_BINS)
    {
        pmf15[i] = v.as_f64().unwrap() as f32;
    }
    let p_cancel = doc["p_cancel"].as_f64().unwrap_or(0.01);
    let fc = StopEventForecast::from_factor_vec_with_stats(
        p_cancel,
        0.15,
        0.04,
        3.2,
        2.0,
        5.0,
        10.0,
        15.0,
        20.0,
        pmf15,
        None,
        FactorVec::zero(),
    );

    let mut src = InMemoryForecastSource::new(ForecastSnapshotMeta {
        availability: ForecastAvailability::Available,
        bundle_sha256: Some("cc".repeat(32)),
        generated_at: None,
        copula_nu: StudentNu::new(8.0).unwrap(),
    });
    let empty_rt = RtOverlay::empty();
    let view = TimetableRtView::new(tt, &empty_rt);
    for idx in 0..tt.n_trips() {
        let tidx = TripIdx(idx as u32);
        let Some(meta) = view.trip_meta(tidx.0) else {
            continue;
        };
        for st in tt.stop_times_of_trip(tidx) {
            src.insert(meta.journey_uid.clone(), st.seq, fc.clone());
        }
    }
    src
}

#[tokio::main]
async fn main() {
    let mut port: u16 = 0;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--port"
            && let Some(v) = args.next()
        {
            port = v.parse().expect("valid --port u16");
        }
    }

    let root = repo_root();
    let adv_dir = root.join("fixtures/adversarial");
    let web_dist = root.join("web-app/dist");

    let d27 = NaiveDate::from_ymd_opt(2026, 12, 27).unwrap();
    let d26 = NaiveDate::from_ymd_opt(2026, 12, 26).unwrap();
    let mut opts = IngestOptions::for_date(d27);
    opts.overnight_carryover_date = Some(d26);
    let (tt, _report) = ingest_gtfs_pair_from_dir(&adv_dir.join("gtfs"), &opts).unwrap();

    // Frozen clock: 2026-12-27T07:30:00+01:00 = 1798353000 UTC
    let frozen_epoch = 1_798_353_000i64;
    let clock = Arc::new(ManualClock::new(frozen_epoch));
    let dyn_clock: Arc<dyn Clock> = clock.clone();
    let (audit, _audit_handle) = AuditBus::spawn(256, Arc::clone(&dyn_clock), None);

    let mut cfg = ServeConfig::default();
    if web_dist.join("index.html").is_file() {
        cfg.web_dist = Some(web_dist);
    }

    let state = AppState::new(cfg, dyn_clock, audit, None).unwrap();
    let overlay = build_adversarial_overlay(&tt, EpochSec::new(frozen_epoch));
    let forecast = build_adversarial_forecast(&tt, &adv_dir);

    let tt_arc = Arc::new(tt);
    state.world.install_timetable(Arc::clone(&tt_arc));
    let tt_times: TransferTimesConfig = serde_json::from_str(
        &std::fs::read_to_string(adv_dir.join("transfer_times.json")).unwrap(),
    )
    .unwrap();
    state.world.set_transfer_times(tt_times);
    let epoch = state.world.epoch();
    let published = state
        .world
        .publish_overlay(epoch, overlay, HealthCounters::with_defaults());
    assert!(published, "failed to publish adversarial overlay");
    let snap = Arc::new(ForecastSnapshot::new(
        state.world.next_forecast_generation(),
        EpochSec::new(frozen_epoch),
        "adversarial-champion",
        Arc::new(forecast),
    ));
    state.world.forecast_slot().store(snap);

    let app: Router = public_router(Arc::clone(&state)).route(
        "/admin/test-clock",
        post(set_test_clock).with_state(Arc::clone(&clock)),
    );

    let bind_addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let listener = TcpListener::bind(bind_addr).await.unwrap();
    let local_addr = listener.local_addr().unwrap();
    println!("READY http://{local_addr}");
    let _ = std::io::stdout().flush();

    axum::serve(listener, app).await.unwrap();
}
