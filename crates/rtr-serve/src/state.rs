//! Shared application state.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock};
use std::time::Duration;

use chrono::NaiveDate;
use rtr_core::{Clock, DegradedReason, EpochSec, JourneyUidV2};
use rtr_routing::{ForecastSnapshotMeta, RoutingConfig, RoutingPool, StopEventForecast};
use rtr_timetable::{Timetable, TripIdx};
use serde::Serialize;
use std::path::PathBuf;
use tokio::sync::{Semaphore, watch};

use crate::audit::{AuditBus, AuditEvent};
use crate::config::ServeConfig;
use crate::error::ServeError;
use crate::refresh::RefreshTrigger;
use crate::shadow::ShadowForecastSlots;
use crate::world::{LiveSourceFreshness, LiveSourcesSnapshot, World, WorldEventSnapshot};

/// Where `/admin/reload` re-reads the static GTFS pair from.
#[derive(Debug, Clone)]
pub struct ReloadSource {
    pub gtfs_dir: PathBuf,
    /// Explicit service dates; empty means "today in Europe/Berlin".
    pub service_dates: Vec<NaiveDate>,
}

/// Summary returned by [`ModelReloader::reload`] (`POST /admin/reload-model`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelReloadReport {
    pub reloaded: bool,
    pub label: String,
    pub bundle_sha256: Option<String>,
    pub challenger_bundle_sha256: Option<String>,
    pub model_checksum_failed: bool,
    pub message: String,
}

/// Optional control-plane hook invoked by `POST /admin/reload-model`.
///
/// Implemented by `bins/rtr`'s `control` feature so `rtr-serve` stays free of
/// `rtr-ml` / `rtr-archive` / `zstd-sys` dependencies.
pub trait ModelReloader: Send + Sync {
    fn reload(&self) -> Result<ModelReloadReport, String>;
}

/// Optional hook notified after a timetable reload or RT overlay publish so
/// out-of-band workers (e.g. `rtr-ml` inference) can coalesce and run.
pub trait WorldUpdateObserver: Send + Sync {
    fn on_world_updated(&self);
}

/// Candidate trip stop span requested for on-demand schedule-only ML scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FutureTripTarget {
    pub trip_idx: TripIdx,
    pub first_pos: usize,
    pub last_pos: usize,
}

/// Optional control-plane hook that runs on-demand schedule-only ML inference
/// for future candidate trips not covered by the rolling near/far live passes
/// (e.g. DELFI horizon dates such as `2027-01-03` or day+2 primary trips past
/// `forecast_horizon_sec`).
///
/// Implemented by `bins/rtr`'s `control` feature so `rtr-serve` stays free of
/// `rtr-ml` dependencies.
pub trait FutureForecastScorer: Send + Sync {
    /// Active champion bundle SHA-256 hex digest, or `None` if no model is loaded.
    fn bundle_sha256(&self) -> Option<String>;

    /// Scores `targets` on `tt` with an empty `RtOverlay` (schedule + calendar +
    /// topology + operator/class features + unanchored empirical prior guard).
    #[allow(clippy::type_complexity)]
    fn score_future_trips(
        &self,
        tt: &Arc<Timetable>,
        trip_juids: &[Option<JourneyUidV2>],
        targets: &[FutureTripTarget],
        now: EpochSec,
    ) -> Result<
        Option<(
            ForecastSnapshotMeta,
            HashMap<(JourneyUidV2, u32), StopEventForecast>,
        )>,
        String,
    >;
}

/// Upper bounds (in milliseconds) for `/api/route` latency histogram buckets.
pub const ROUTE_DURATION_BUCKETS_MS: [u64; 9] = [10, 25, 50, 100, 250, 500, 1000, 2500, 5000];

/// Snapshot of the lock-free `/api/route` latency histogram (cumulative buckets).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouteDurationSnapshot {
    pub cumulative_buckets: [u64; ROUTE_DURATION_BUCKETS_MS.len()],
    pub count: u64,
    pub sum_sec: f64,
}

/// Route request and SSE admission counters.
#[derive(Debug, Default)]
pub struct RouteCounters {
    pub served: AtomicU64,
    pub rejected: AtomicU64,
    pub overloaded: AtomicU64,
    pub sse_rejected: AtomicU64,
    /// Non-cumulative per-bucket counts corresponding to [`ROUTE_DURATION_BUCKETS_MS`].
    duration_buckets: [AtomicU64; ROUTE_DURATION_BUCKETS_MS.len()],
    /// Observations strictly above the largest finite bucket bound.
    duration_overflow: AtomicU64,
    /// Cumulative duration sum in microseconds.
    duration_sum_us: AtomicU64,
}

impl RouteCounters {
    /// Records one served `/api/route` duration into a single non-cumulative bucket.
    ///
    /// Bucket boundaries are evaluated in microseconds so sub-millisecond rounding
    /// cannot misclassify values right at a millisecond edge.
    pub fn observe_route_duration(&self, elapsed: Duration) {
        let us = u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX);
        self.duration_sum_us.fetch_add(us, Ordering::Relaxed);
        for (bound_ms, slot) in ROUTE_DURATION_BUCKETS_MS
            .iter()
            .zip(self.duration_buckets.iter())
        {
            if us <= bound_ms.saturating_mul(1_000) {
                slot.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        self.duration_overflow.fetch_add(1, Ordering::Relaxed);
    }

    /// Returns a guaranteed-monotonic cumulative histogram snapshot where
    /// `count == sum(buckets) + overflow >= last finite cumulative bucket`.
    pub fn route_duration_snapshot(&self) -> RouteDurationSnapshot {
        let mut cumulative = [0u64; ROUTE_DURATION_BUCKETS_MS.len()];
        let mut running = 0u64;
        for (slot, out) in self.duration_buckets.iter().zip(cumulative.iter_mut()) {
            running = running.saturating_add(slot.load(Ordering::Relaxed));
            *out = running;
        }
        let count = running.saturating_add(self.duration_overflow.load(Ordering::Relaxed));
        let sum_us = self.duration_sum_us.load(Ordering::Relaxed);
        RouteDurationSnapshot {
            cumulative_buckets: cumulative,
            count,
            sum_sec: (sum_us as f64) / 1_000_000.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct RouteCountersSnapshot {
    pub served: u64,
    pub rejected: u64,
    pub overloaded: u64,
    pub sse_rejected: u64,
}

pub struct AppState {
    pub world: World,
    pub config: ServeConfig,
    pub clock: Arc<dyn Clock>,
    pub pool: Arc<RoutingPool>,
    pub routing_config: Arc<RoutingConfig>,
    pub route_gate: Arc<Semaphore>,
    pub sse_gate: Arc<Semaphore>,
    pub audit: AuditBus,
    pub shadow: Arc<ShadowForecastSlots>,
    pub refresh: RefreshTrigger,
    pub reload_gate: tokio::sync::Mutex<()>,
    pub reload_source: Option<ReloadSource>,
    pub counters: RouteCounters,
    pub started_at: EpochSec,
    world_events_tx: watch::Sender<WorldEventSnapshot>,
    model_reloader: RwLock<Option<Arc<dyn ModelReloader>>>,
    world_observer: RwLock<Option<Arc<dyn WorldUpdateObserver>>>,
    future_forecast_scorer: RwLock<Option<Arc<dyn FutureForecastScorer>>>,
    last_readiness: AtomicU8,
    draining: AtomicBool,
}

impl std::fmt::Debug for AppState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AppState")
            .field("role", &self.config.role)
            .finish_non_exhaustive()
    }
}

impl AppState {
    /// Builds the state, including the dedicated routing pool. The timetable
    /// starts *unloaded*; call [`World::install_timetable`] or
    /// [`crate::reload::reload_timetable`].
    pub fn new(
        config: ServeConfig,
        clock: Arc<dyn Clock>,
        audit: AuditBus,
        reload_source: Option<ReloadSource>,
    ) -> Result<Arc<Self>, ServeError> {
        let pool = RoutingPool::new(config.routing_threads)
            .map_err(|e| ServeError::Pool(e.to_string()))?;
        let started_at = clock.now_epoch_sec();
        let world = World::new(config.rt_freeze_threshold_sec, started_at);
        world.set_rt_merge_mode(config.merge_mode());
        world.set_rt_openboards_enabled(config.rt_openboards_enabled);
        world.set_rt_openboards_feed_id(config.rt_openboards_feed_id.clone());
        world.set_rt_siri_configured(config.rt_siri_url.is_some());
        let shadow = Arc::new(ShadowForecastSlots::new(world.forecast_slot()));
        let routing_config = Arc::new(config.routing.clone());
        let gate = Semaphore::new(config.max_concurrent_routes.max(1));
        let sse_gate = Semaphore::new(config.max_sse_clients.max(1));
        let initial_event = WorldEventSnapshot {
            boot_id: world.boot_id().to_string(),
            tt_gen: world.current_tt_generation(),
            overlay_gen: world.current_overlay_generation(),
            forecast_gen: world.current_forecast_generation(),
            calib_wal_offset: world.calib_wal_offset(),
            health_rev: world.health_rev(),
            server_ts: started_at.get(),
            berlin_date: crate::reload::berlin_date(started_at)
                .map(|d| d.format("%Y-%m-%d").to_string())
                .unwrap_or_default(),
            feed_ts: 0,
            rt_changed_ts: world.rt_changed_ts(),
            matched_trips: 0,
            delayed_trips: 0,
            canceled_trips: 0,
            source: "none".to_string(),
            ready: false,
            degraded: true,
            degraded_reason: "missing_feed".to_string(),
            degraded_flags: vec!["missing_feed".to_string()],
            forecast_warming: !world.far_tier_ready(),
            sources: LiveSourcesSnapshot::default(),
            refresh_in_flight: false,
            last_refresh_seq: 0,
            last_refresh_outcome: "idle".to_string(),
        };
        let (world_events_tx, _) = watch::channel(initial_event);
        let state = Arc::new(Self {
            world,
            routing_config,
            route_gate: Arc::new(gate),
            sse_gate: Arc::new(sse_gate),
            pool: Arc::new(pool),
            audit,
            shadow,
            refresh: RefreshTrigger::default(),
            reload_gate: tokio::sync::Mutex::new(()),
            reload_source,
            counters: RouteCounters::default(),
            started_at,
            world_events_tx,
            model_reloader: RwLock::new(None),
            world_observer: RwLock::new(None),
            future_forecast_scorer: RwLock::new(None),
            last_readiness: AtomicU8::new(u8::MAX),
            draining: AtomicBool::new(false),
            clock,
            config,
        });
        let weak = Arc::downgrade(&state);
        state.world.set_event_hook(Arc::new(move || {
            if let Some(st) = weak.upgrade() {
                st.emit_world_event();
            }
        }));
        Ok(state)
    }

    /// Builds a license-clean aggregate snapshot of all RT lanes for SSE / `/api/health`.
    pub fn build_sources_snapshot(&self, now: EpochSec) -> LiveSourcesSnapshot {
        let rt_src = self.world.rt_sources_snapshot();
        let threshold = self.config.rt_freeze_threshold_sec.max(1);
        let health_snap = self.world.health().snapshot(now);
        let gtfs_feed = health_snap
            .feeds
            .iter()
            .find(|f| f.feed_id.as_str() == self.config.rt_feed_id);
        let gtfs_rt = gtfs_feed.map(|f| {
            let ts = f.last_entity_change_ts.get();
            LiveSourceFreshness {
                fresh: ts > 0 && now.get().saturating_sub(ts) <= threshold,
                ts,
                matched_trips: self
                    .world
                    .overlay()
                    .feed_meta
                    .iter()
                    .filter(|m| m.feed_id.as_str() == self.config.rt_feed_id)
                    .map(|m| m.matched_trips)
                    .sum(),
                degraded: false,
                circuit_open: false,
            }
        });
        let openboards =
            if self.config.rt_openboards_enabled || rt_src.openboards_last_success_ts > 0 {
                let ts = rt_src.openboards_last_success_ts;
                Some(LiveSourceFreshness {
                    fresh: !rt_src.openboards_circuit_open
                        && ts > 0
                        && now.get().saturating_sub(ts) <= threshold,
                    ts,
                    matched_trips: rt_src.openboards_matched_trips,
                    degraded: rt_src.openboards_circuit_open,
                    circuit_open: rt_src.openboards_circuit_open,
                })
            } else {
                None
            };
        let siri = if self.config.rt_siri_url.is_some() || rt_src.siri_last_success_ts > 0 {
            let ts = rt_src.siri_last_success_ts;
            Some(LiveSourceFreshness {
                fresh: !rt_src.siri_degraded && ts > 0 && now.get().saturating_sub(ts) <= threshold,
                ts,
                matched_trips: rt_src.siri_matched_trips,
                degraded: rt_src.siri_degraded,
                circuit_open: false,
            })
        } else {
            None
        };
        LiveSourcesSnapshot {
            gtfs_rt,
            openboards,
            siri,
        }
    }

    pub fn build_world_event_snapshot(&self) -> WorldEventSnapshot {
        let now = self.now();
        let a = crate::readiness::assess(self, now);
        let source =
            crate::api::live_refresh_source_label(&a.rt.active_sources, a.rt.matched_trips)
                .to_string();
        let lifecycle = self.refresh.lifecycle();
        let berlin_date = crate::reload::berlin_date(now)
            .map(|d| d.format("%Y-%m-%d").to_string())
            .unwrap_or_default();
        WorldEventSnapshot {
            boot_id: self.world.boot_id().to_string(),
            tt_gen: a.generations.timetable,
            overlay_gen: a.generations.overlay,
            forecast_gen: a.generations.forecast,
            calib_wal_offset: self.world.calib_wal_offset(),
            health_rev: self.world.health_rev(),
            server_ts: now.get(),
            berlin_date,
            feed_ts: a.rt.snapshot_ts.map_or(0, EpochSec::get),
            rt_changed_ts: self.world.rt_changed_ts(),
            matched_trips: a.rt.matched_trips,
            delayed_trips: a.health.active_delayed_trips,
            canceled_trips: self.world.overlay_cancelled_trips(),
            source,
            ready: a.ready,
            degraded: a.degraded,
            degraded_reason: a.degraded_reason_str().to_string(),
            degraded_flags: a.degraded_flags.into_iter().map(str::to_string).collect(),
            forecast_warming: !self.world.far_tier_ready(),
            sources: self.build_sources_snapshot(now),
            refresh_in_flight: lifecycle.in_flight,
            last_refresh_seq: lifecycle.last_refresh_seq,
            last_refresh_outcome: lifecycle.last_refresh_outcome.to_string(),
        }
    }

    /// Recomputes and broadcasts the latest `WorldEventSnapshot` if any semantic field changed.
    pub fn emit_world_event(&self) {
        let next = self.build_world_event_snapshot();
        self.world_events_tx.send_if_modified(|cur| {
            if cur.semantically_equal(&next) {
                false
            } else {
                *cur = next;
                true
            }
        });
    }

    pub fn subscribe_world_events(&self) -> watch::Receiver<WorldEventSnapshot> {
        self.world_events_tx.subscribe()
    }

    pub fn now(&self) -> EpochSec {
        self.clock.now_epoch_sec()
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    pub fn set_draining(&self) {
        self.draining.store(true, Ordering::Release);
    }

    pub fn route_counters(&self) -> RouteCountersSnapshot {
        RouteCountersSnapshot {
            served: self.counters.served.load(Ordering::Relaxed),
            rejected: self.counters.rejected.load(Ordering::Relaxed),
            overloaded: self.counters.overloaded.load(Ordering::Relaxed),
            sse_rejected: self.counters.sse_rejected.load(Ordering::Relaxed),
        }
    }

    pub fn route_duration_snapshot(&self) -> RouteDurationSnapshot {
        self.counters.route_duration_snapshot()
    }

    pub fn set_model_reloader(&self, reloader: Arc<dyn ModelReloader>) {
        let mut slot = self
            .model_reloader
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        *slot = Some(reloader);
    }

    pub fn model_reloader(&self) -> Option<Arc<dyn ModelReloader>> {
        self.model_reloader
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn set_world_observer(&self, observer: Arc<dyn WorldUpdateObserver>) {
        let mut slot = self
            .world_observer
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        *slot = Some(observer);
    }

    pub fn set_future_forecast_scorer(&self, scorer: Arc<dyn FutureForecastScorer>) {
        let mut slot = self
            .future_forecast_scorer
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        *slot = Some(scorer);
    }

    pub fn future_forecast_scorer(&self) -> Option<Arc<dyn FutureForecastScorer>> {
        self.future_forecast_scorer
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn notify_world_updated(&self) {
        let observer = self
            .world_observer
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        if let Some(obs) = observer {
            obs.on_world_updated();
        }
    }

    /// Emits a `ReadinessChanged` audit event and SSE update when readiness flips.
    pub(crate) fn note_readiness(&self, ready: bool, reason: DegradedReason) {
        let code = (u8::from(ready) << 7) | (reason_code(reason) & 0x7f);
        let prev = self.last_readiness.swap(code, Ordering::Relaxed);
        if prev != code {
            self.audit.emit(AuditEvent::ReadinessChanged {
                ready,
                degraded_reason: reason,
            });
            self.world.bump_health_rev();
        }
    }
}

const fn reason_code(r: DegradedReason) -> u8 {
    match r {
        DegradedReason::None => 0,
        DegradedReason::ForecastStale => 1,
        DegradedReason::RtFrozen => 2,
        DegradedReason::ModelChecksumFailed => 3,
        DegradedReason::MissingFeed => 4,
    }
}
