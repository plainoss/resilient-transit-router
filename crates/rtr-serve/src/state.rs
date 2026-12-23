//! Shared application state.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

use chrono::NaiveDate;
use rtr_core::{Clock, DegradedReason, EpochSec};
use rtr_routing::{RoutingConfig, RoutingPool};
use serde::Serialize;
use std::path::PathBuf;
use tokio::sync::Semaphore;

use crate::audit::{AuditBus, AuditEvent};
use crate::config::ServeConfig;
use crate::error::ServeError;
use crate::refresh::RefreshTrigger;
use crate::shadow::ShadowForecastSlots;
use crate::world::World;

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

/// Route request counters.
#[derive(Debug, Default)]
pub struct RouteCounters {
    pub served: AtomicU64,
    pub rejected: AtomicU64,
    pub overloaded: AtomicU64,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct RouteCountersSnapshot {
    pub served: u64,
    pub rejected: u64,
    pub overloaded: u64,
}

pub struct AppState {
    pub world: World,
    pub config: ServeConfig,
    pub clock: Arc<dyn Clock>,
    pub pool: Arc<RoutingPool>,
    pub routing_config: Arc<RoutingConfig>,
    pub route_gate: Arc<Semaphore>,
    pub audit: AuditBus,
    pub shadow: Arc<ShadowForecastSlots>,
    pub refresh: RefreshTrigger,
    pub reload_gate: tokio::sync::Mutex<()>,
    pub reload_source: Option<ReloadSource>,
    pub counters: RouteCounters,
    pub started_at: EpochSec,
    model_reloader: RwLock<Option<Arc<dyn ModelReloader>>>,
    world_observer: RwLock<Option<Arc<dyn WorldUpdateObserver>>>,
    last_readiness: AtomicU8,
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
        Ok(Arc::new(Self {
            world,
            routing_config,
            route_gate: Arc::new(gate),
            pool: Arc::new(pool),
            audit,
            shadow,
            refresh: RefreshTrigger::default(),
            reload_gate: tokio::sync::Mutex::new(()),
            reload_source,
            counters: RouteCounters::default(),
            started_at,
            model_reloader: RwLock::new(None),
            world_observer: RwLock::new(None),
            last_readiness: AtomicU8::new(u8::MAX),
            clock,
            config,
        }))
    }

    pub fn now(&self) -> EpochSec {
        self.clock.now_epoch_sec()
    }

    pub fn route_counters(&self) -> RouteCountersSnapshot {
        RouteCountersSnapshot {
            served: self.counters.served.load(Ordering::Relaxed),
            rejected: self.counters.rejected.load(Ordering::Relaxed),
            overloaded: self.counters.overloaded.load(Ordering::Relaxed),
        }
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

    /// Emits a `ReadinessChanged` audit event when readiness flips.
    pub(crate) fn note_readiness(&self, ready: bool, reason: DegradedReason) {
        let code = (u8::from(ready) << 7) | (reason_code(reason) & 0x7f);
        let prev = self.last_readiness.swap(code, Ordering::Relaxed);
        if prev != code {
            self.audit.emit(AuditEvent::ReadinessChanged {
                ready,
                degraded_reason: reason,
            });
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
