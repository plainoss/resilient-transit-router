//! Shared application state.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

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
