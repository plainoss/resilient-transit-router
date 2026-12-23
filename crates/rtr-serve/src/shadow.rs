//! `[champion, challenger]` in-binary shadow slots with comparison counters.
//!
//! The *champion* slot is the very same `ArcSwap<ForecastSnapshot>` that
//! serves traffic (shared with [`crate::World`]). The optional *challenger*
//! (for example a candidate `.rtrm` v2 bundle once `rtr-ml` lands) is scored
//! after the champion response has been produced, on a detached blocking task
//! guarded by a single-permit gate: if a comparison is already running the new
//! one is skipped and counted, so shadow evaluation can never slow down or
//! queue behind `/api/route`.
//!
//! `previous` pins the `N-1` champion so a bad promotion can be rolled back.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use arc_swap::{ArcSwap, ArcSwapOption};
use rtr_core::{EpochSec, QueryRequest};
use rtr_routing::{
    RouteResponse, RoutingConfig, RoutingPool, TimetableRtView, route_query_in_pool_with_corridor,
};
use serde::Serialize;
use tokio::sync::Semaphore;

use crate::audit::{AuditBus, AuditEvent};
use crate::forecast::ForecastSnapshot;
use crate::world::WorldSnapshot;

/// Counters of the champion-vs-challenger comparison.
#[derive(Debug, Default)]
struct Counters {
    compared: AtomicU64,
    skipped_busy: AtomicU64,
    errors: AtomicU64,
    same_best_tradeoff: AtomicU64,
    diff_best_tradeoff: AtomicU64,
    same_itinerary_set: AtomicU64,
    diff_itinerary_set: AtomicU64,
    challenger_forecast_unavailable: AtomicU64,
    delta_sum_micro_min: AtomicU64,
    delta_n: AtomicU64,
}

/// Serializable snapshot of the comparison counters.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ShadowStats {
    pub champion_generation: u64,
    pub challenger_generation: Option<u64>,
    pub previous_generation: Option<u64>,
    pub compared: u64,
    pub skipped_busy: u64,
    pub errors: u64,
    pub same_best_tradeoff: u64,
    pub diff_best_tradeoff: u64,
    pub same_itinerary_set: u64,
    pub diff_itinerary_set: u64,
    pub challenger_forecast_unavailable: u64,
    pub mean_abs_delta_expected_min: Option<f64>,
}

/// Result of comparing one champion response with one challenger response.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ShadowOutcome {
    pub same_best_tradeoff: bool,
    pub same_itinerary_set: bool,
    pub mean_abs_delta_expected_min: Option<f64>,
    pub champion_forecast_available: bool,
    pub challenger_forecast_available: bool,
}

/// Compares two route responses (pure; used by the runner and by tests).
pub fn compare_responses(champion: &RouteResponse, challenger: &RouteResponse) -> ShadowOutcome {
    let mut champ_ids: Vec<&str> = champion.itineraries.iter().map(|i| i.id.as_str()).collect();
    let mut chall_ids: Vec<&str> = challenger
        .itineraries
        .iter()
        .map(|i| i.id.as_str())
        .collect();
    champ_ids.sort_unstable();
    chall_ids.sort_unstable();

    let mut sum = 0.0f64;
    let mut n = 0u32;
    for c in &champion.itineraries {
        let Some(other) = challenger.itineraries.iter().find(|o| o.id == c.id) else {
            continue;
        };
        if let (Some(a), Some(b)) = (
            c.metrics.expected_duration_min,
            other.metrics.expected_duration_min,
        ) {
            sum += (a - b).abs();
            n += 1;
        }
    }
    ShadowOutcome {
        same_best_tradeoff: champion.best_tradeoff_id == challenger.best_tradeoff_id,
        same_itinerary_set: champ_ids == chall_ids,
        mean_abs_delta_expected_min: (n > 0).then(|| sum / f64::from(n)),
        champion_forecast_available: champion.forecast_availability.is_available(),
        challenger_forecast_available: challenger.forecast_availability.is_available(),
    }
}

/// Everything the detached shadow task needs (all owned / `Arc`).
pub struct ShadowJob {
    pub snapshot: WorldSnapshot,
    pub request: QueryRequest,
    pub now: EpochSec,
    pub champion_response: Arc<RouteResponse>,
    pub pool: Arc<RoutingPool>,
    pub routing: Arc<RoutingConfig>,
    pub audit: AuditBus,
}

/// `[champion, challenger]` slots + comparison counters + isolated 1-thread pool
/// so shadow evaluations never contend with foreground `/api/route` traffic.
pub struct ShadowForecastSlots {
    champion: Arc<ArcSwap<ForecastSnapshot>>,
    challenger: ArcSwapOption<ForecastSnapshot>,
    previous: ArcSwapOption<ForecastSnapshot>,
    transition_lock: Mutex<()>,
    gate: Arc<Semaphore>,
    shadow_pool: Arc<RoutingPool>,
    counters: Counters,
}

impl std::fmt::Debug for ShadowForecastSlots {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShadowForecastSlots")
            .finish_non_exhaustive()
    }
}

impl ShadowForecastSlots {
    pub fn new(champion: Arc<ArcSwap<ForecastSnapshot>>) -> Self {
        let shadow_pool = RoutingPool::new(1).unwrap_or_else(|_| {
            // Unreachable unless OS refuses thread creation; fall back safely via pool_size=1.
            #[allow(clippy::expect_used)]
            RoutingPool::new(1).expect("shadow RoutingPool")
        });
        Self {
            champion,
            challenger: ArcSwapOption::from(None),
            previous: ArcSwapOption::from(None),
            transition_lock: Mutex::new(()),
            gate: Arc::new(Semaphore::new(1)),
            shadow_pool: Arc::new(shadow_pool),
            counters: Counters::default(),
        }
    }

    pub fn champion(&self) -> Arc<ForecastSnapshot> {
        self.champion.load_full()
    }

    pub fn challenger(&self) -> Option<Arc<ForecastSnapshot>> {
        self.challenger.load_full()
    }

    pub fn previous(&self) -> Option<Arc<ForecastSnapshot>> {
        self.previous.load_full()
    }

    pub fn set_challenger(&self, challenger: Option<Arc<ForecastSnapshot>>) {
        let _guard = self
            .transition_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.challenger.store(challenger);
    }

    /// Promotes the challenger to champion, pinning the old champion as `N-1`.
    pub fn promote_challenger(&self) -> bool {
        let _guard = self
            .transition_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(next) = self.challenger.swap(None) else {
            return false;
        };
        let old = self.champion.swap(next);
        self.previous.store(Some(old));
        true
    }

    /// Restores the pinned `N-1` champion (e.g. after checksum/NaN failure).
    /// Consumes the `N-1` slot so a second rollback is a no-op.
    pub fn rollback(&self) -> bool {
        let _guard = self
            .transition_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(prev) = self.previous.swap(None) else {
            return false;
        };
        let restored_generation = prev.generation;
        let bad = self.champion.swap(prev);
        tracing::warn!(
            rolled_back_generation = bad.generation,
            restored_generation,
            "rolled back champion forecast to N-1"
        );
        true
    }

    /// Counts a skipped shadow dispatch (e.g. route gate saturated).
    pub fn record_skipped_busy(&self) {
        self.counters.skipped_busy.fetch_add(1, Ordering::Relaxed);
    }

    pub fn stats(&self) -> ShadowStats {
        let c = &self.counters;
        let n = c.delta_n.load(Ordering::Relaxed);
        let sum = c.delta_sum_micro_min.load(Ordering::Relaxed);
        ShadowStats {
            champion_generation: self.champion.load().generation,
            challenger_generation: self.challenger.load().as_ref().map(|s| s.generation),
            previous_generation: self.previous.load().as_ref().map(|s| s.generation),
            compared: c.compared.load(Ordering::Relaxed),
            skipped_busy: c.skipped_busy.load(Ordering::Relaxed),
            errors: c.errors.load(Ordering::Relaxed),
            same_best_tradeoff: c.same_best_tradeoff.load(Ordering::Relaxed),
            diff_best_tradeoff: c.diff_best_tradeoff.load(Ordering::Relaxed),
            same_itinerary_set: c.same_itinerary_set.load(Ordering::Relaxed),
            diff_itinerary_set: c.diff_itinerary_set.load(Ordering::Relaxed),
            challenger_forecast_unavailable: c
                .challenger_forecast_unavailable
                .load(Ordering::Relaxed),
            mean_abs_delta_expected_min: (n > 0).then(|| sum as f64 / 1_000_000.0 / n as f64),
        }
    }

    /// Records a comparison outcome into the counters.
    pub fn record(&self, outcome: &ShadowOutcome) {
        let c = &self.counters;
        c.compared.fetch_add(1, Ordering::Relaxed);
        if outcome.same_best_tradeoff {
            c.same_best_tradeoff.fetch_add(1, Ordering::Relaxed);
        } else {
            c.diff_best_tradeoff.fetch_add(1, Ordering::Relaxed);
        }
        if outcome.same_itinerary_set {
            c.same_itinerary_set.fetch_add(1, Ordering::Relaxed);
        } else {
            c.diff_itinerary_set.fetch_add(1, Ordering::Relaxed);
        }
        if !outcome.challenger_forecast_available {
            c.challenger_forecast_unavailable
                .fetch_add(1, Ordering::Relaxed);
        }
        if let Some(d) = outcome.mean_abs_delta_expected_min {
            let micro = (d.max(0.0) * 1_000_000.0).round();
            if micro.is_finite() {
                c.delta_sum_micro_min
                    .fetch_add(micro as u64, Ordering::Relaxed);
                c.delta_n.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Spawns a detached blocking comparison if a challenger is installed and
    /// no other comparison is running. Never awaits; never fails the caller.
    pub fn spawn_comparison(self: &Arc<Self>, job: ShadowJob) {
        let Some(challenger) = self.challenger.load_full() else {
            return;
        };
        let Ok(permit) = Arc::clone(&self.gate).try_acquire_owned() else {
            self.counters.skipped_busy.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let slots = Arc::clone(self);
        let bg_pool = Arc::clone(&self.shadow_pool);
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let view = TimetableRtView::new(&job.snapshot.timetable, &job.snapshot.overlay)
                .with_hub_transfers(job.snapshot.hub_transfers.as_deref())
                .with_trip_juids(Some(&job.snapshot.trip_juids));
            let dest_key = job.request.destination.canonical_key();
            let cached_corr = job.snapshot.corridor_cache.get(&dest_key, job.request.mode);
            let result = route_query_in_pool_with_corridor(
                &bg_pool,
                &view,
                &*challenger,
                &job.request,
                job.now,
                &job.routing,
                cached_corr.as_deref(),
            );
            match result {
                Ok(challenger_resp) => {
                    let outcome = compare_responses(&job.champion_response, &challenger_resp);
                    slots.record(&outcome);
                    job.audit.emit(AuditEvent::ShadowCompared {
                        same_best_tradeoff: outcome.same_best_tradeoff,
                        same_itinerary_set: outcome.same_itinerary_set,
                        mean_abs_delta_expected_min: outcome.mean_abs_delta_expected_min,
                    });
                }
                Err(err) => {
                    slots.counters.errors.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(error = %err, "shadow challenger routing failed");
                }
            }
        });
    }
}
