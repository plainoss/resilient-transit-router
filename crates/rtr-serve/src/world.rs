//! The serving "world": three independent `ArcSwap`s plus health counters.
//!
//! * `ArcSwapOption<Timetable>` — immutable, swapped only on (rare) reloads.
//!   `None` means *unloaded* and surfaces as `degraded_reason = missing_feed`.
//! * `ArcSwap<RtOverlay>` — swapped on every RT tick; the `Timetable` is never
//!   rebuilt or duplicated by RT refreshes.
//! * `Arc<ArcSwap<ForecastSnapshot>>` — the champion forecast (shared with
//!   [`crate::ShadowForecastSlots`]).
//!
//! A request clones all three `Arc`s at entry via [`World::snapshot`], which is
//! protected by a small seqlock (`swap_epoch`) so a request can never observe a
//! *new* timetable paired with an *old* overlay (their `TripIdx` spaces differ).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use arc_swap::{ArcSwap, ArcSwapOption};
use rtr_core::EpochSec;
use rtr_ingest::HealthCounters;
use rtr_timetable::{RtOverlay, Timetable};
use serde::Serialize;

use crate::forecast::ForecastSnapshot;

/// Generation ids of the three swapped inputs (stamped into `ReplayManifest`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Generations {
    pub timetable: u64,
    pub overlay: u64,
    pub forecast: u64,
}

/// Why a [`WorldSnapshot`] could not be taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotError {
    /// No timetable has been loaded yet.
    Unloaded,
    /// A timetable swap was in flight for too long (retry).
    Busy,
}

/// Consistent clone of all three inner `Arc`s taken at request entry.
#[derive(Debug, Clone)]
pub struct WorldSnapshot {
    pub timetable: Arc<Timetable>,
    pub overlay: Arc<RtOverlay>,
    pub forecast: Arc<ForecastSnapshot>,
    pub generations: Generations,
}

/// See module docs.
pub struct World {
    timetable: ArcSwapOption<Timetable>,
    overlay: ArcSwap<RtOverlay>,
    forecast: Arc<ArcSwap<ForecastSnapshot>>,
    health: ArcSwap<HealthCounters>,
    rt_freeze_threshold_sec: i64,
    swap_epoch: AtomicU64,
    swap_lock: Mutex<()>,
    tt_generation: AtomicU64,
    overlay_generation: AtomicU64,
    forecast_generation: AtomicU64,
    calib_wal_offset: AtomicU64,
    model_checksum_failed: AtomicBool,
}

impl std::fmt::Debug for World {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("World")
            .field("timetable_loaded", &self.timetable.load().is_some())
            .finish_non_exhaustive()
    }
}

const SNAPSHOT_SPINS: usize = 10_000;

impl World {
    pub fn new(rt_freeze_threshold_sec: i64, now: EpochSec) -> Self {
        Self {
            timetable: ArcSwapOption::from(None),
            overlay: ArcSwap::from_pointee(RtOverlay::empty()),
            forecast: Arc::new(ArcSwap::from_pointee(ForecastSnapshot::none(0, now))),
            health: ArcSwap::from_pointee(HealthCounters::new(rt_freeze_threshold_sec)),
            rt_freeze_threshold_sec,
            swap_epoch: AtomicU64::new(0),
            swap_lock: Mutex::new(()),
            tt_generation: AtomicU64::new(0),
            overlay_generation: AtomicU64::new(0),
            forecast_generation: AtomicU64::new(0),
            calib_wal_offset: AtomicU64::new(0),
            model_checksum_failed: AtomicBool::new(false),
        }
    }

    /// Champion forecast slot shared with [`crate::ShadowForecastSlots`].
    pub fn forecast_slot(&self) -> Arc<ArcSwap<ForecastSnapshot>> {
        Arc::clone(&self.forecast)
    }

    pub fn is_loaded(&self) -> bool {
        self.timetable.load().is_some()
    }

    pub fn timetable(&self) -> Option<Arc<Timetable>> {
        self.timetable.load_full()
    }

    pub fn overlay(&self) -> Arc<RtOverlay> {
        self.overlay.load_full()
    }

    pub fn calib_wal_offset(&self) -> u64 {
        self.calib_wal_offset.load(Ordering::Acquire)
    }

    pub fn set_calib_wal_offset(&self, offset: u64) {
        self.calib_wal_offset.store(offset, Ordering::Release);
    }

    pub fn epoch(&self) -> u64 {
        self.swap_epoch.load(Ordering::SeqCst)
    }

    pub fn health(&self) -> Arc<HealthCounters> {
        self.health.load_full()
    }

    pub fn next_overlay_generation(&self) -> u64 {
        self.overlay_generation.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn next_forecast_generation(&self) -> u64 {
        self.forecast_generation.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn model_checksum_failed(&self) -> bool {
        self.model_checksum_failed.load(Ordering::Relaxed)
    }

    pub fn set_model_checksum_failed(&self, failed: bool) {
        self.model_checksum_failed.store(failed, Ordering::Relaxed);
    }

    /// Installs a champion forecast (bumping nothing: caller supplies the
    /// generation, normally from [`Self::next_forecast_generation`]).
    pub fn set_forecast(&self, snapshot: ForecastSnapshot) {
        self.forecast.store(Arc::new(snapshot));
    }

    /// Atomically (w.r.t. [`Self::snapshot`]) installs a new timetable together
    /// with a fresh empty overlay and reset health counters. Returns the new
    /// timetable generation.
    pub fn install_timetable(&self, tt: Arc<Timetable>) -> u64 {
        let _guard = self
            .swap_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.swap_epoch.fetch_add(1, Ordering::SeqCst); // odd: swap in flight
        let generation = self.tt_generation.fetch_add(1, Ordering::SeqCst) + 1;
        self.timetable.store(Some(tt));
        let mut empty = RtOverlay::empty();
        empty.generation = self.next_overlay_generation();
        self.overlay.store(Arc::new(empty));
        self.health
            .store(Arc::new(HealthCounters::new(self.rt_freeze_threshold_sec)));
        self.swap_epoch.fetch_add(1, Ordering::SeqCst); // even: stable
        generation
    }

    /// Publishes a freshly decoded overlay (and updated health counters) only
    /// if no timetable swap happened since `expected_epoch` was read. Returns
    /// `false` (dropping the overlay) when the decode raced a reload.
    pub fn publish_overlay(
        &self,
        expected_epoch: u64,
        overlay: RtOverlay,
        health: HealthCounters,
    ) -> bool {
        let _guard = self
            .swap_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if self.swap_epoch.load(Ordering::SeqCst) != expected_epoch {
            return false;
        }
        self.overlay.store(Arc::new(overlay));
        self.health.store(Arc::new(health));
        true
    }

    /// Clones `(Arc<Timetable>, Arc<RtOverlay>, Arc<ForecastSnapshot>)`.
    pub fn snapshot(&self) -> Result<WorldSnapshot, SnapshotError> {
        for _ in 0..SNAPSHOT_SPINS {
            let e1 = self.swap_epoch.load(Ordering::SeqCst);
            if e1 & 1 == 1 {
                std::thread::yield_now();
                continue;
            }
            let Some(timetable) = self.timetable.load_full() else {
                return Err(SnapshotError::Unloaded);
            };
            let overlay = self.overlay.load_full();
            let forecast = self.forecast.load_full();
            let tt_generation = self.tt_generation.load(Ordering::SeqCst);
            if self.swap_epoch.load(Ordering::SeqCst) != e1 {
                continue;
            }
            let generations = Generations {
                timetable: tt_generation,
                overlay: overlay.generation,
                forecast: forecast.generation,
            };
            return Ok(WorldSnapshot {
                timetable,
                overlay,
                forecast,
                generations,
            });
        }
        Err(SnapshotError::Busy)
    }
}
