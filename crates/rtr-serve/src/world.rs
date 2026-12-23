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

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use arc_swap::{ArcSwap, ArcSwapOption};
use rtr_core::{EpochSec, JourneyUidV2, RealtimeState, TicketMode};
use rtr_ingest::HealthCounters;
use rtr_routing::{
    BackwardCorridorBound, CompiledHubTransfers, OverlayExtraRoutes, StaticCorridorGraph,
    TimetableCouplingIndex, TimetableRtView, build_static_corridor_graph,
    compute_route_delay_bounds,
};
use rtr_timetable::station_search::StationSearchIndex;
use rtr_timetable::{RtOverlay, Timetable, TripIdx, TripRt};
use serde::Serialize;

/// Retention window for last-known live RT observations (4 hours) so in-progress
/// and recently-departed trips keep displaying live DB delays/cancellations even
/// after DELFI-RT drops passed stops.
pub const RT_HISTORY_TTL_SEC: i64 = 4 * 3600;
/// Hard cap on retained RT trips to bound RSS.
const RT_HISTORY_MAX_TRIPS: usize = 50_000;

/// Atomically swapped overlay state so `snapshot()` can never observe a new
/// `corridor_cache` paired with an old `overlay` (or mismatched `cancelled_trips`
/// / precomputed RT view indices).
#[derive(Debug, Clone)]
struct OverlayBundle {
    overlay: Arc<RtOverlay>,
    extra_routes: Arc<OverlayExtraRoutes>,
    route_max_pos_delay: Arc<Vec<i32>>,
    route_max_neg_delay: Arc<Vec<i32>>,
    cancelled_trips: u64,
    corridor_cache: Arc<CorridorCache>,
}

impl OverlayBundle {
    fn empty(generation: u64) -> Self {
        let mut empty = RtOverlay::empty();
        empty.generation = generation;
        Self {
            overlay: Arc::new(empty),
            extra_routes: Arc::new(OverlayExtraRoutes::default()),
            route_max_pos_delay: Arc::new(Vec::new()),
            route_max_neg_delay: Arc::new(Vec::new()),
            cancelled_trips: 0,
            corridor_cache: Arc::new(CorridorCache::default()),
        }
    }
}

/// Precomputed static reverse CSR corridor graphs for `Regional` and `Flex`/`Sparpreis`.
#[derive(Debug, Clone, Default)]
pub struct StaticCorridorPair {
    regional: Option<Arc<StaticCorridorGraph>>,
    flex: Option<Arc<StaticCorridorGraph>>,
}

impl StaticCorridorPair {
    fn build(
        tt: &Timetable,
        hub_transfers: Option<&CompiledHubTransfers>,
        couplings: &TimetableCouplingIndex,
    ) -> Self {
        let empty_rt = RtOverlay::empty();
        let empty_extra = OverlayExtraRoutes::default();
        let view = TimetableRtView::new_cached(tt, &empty_rt, couplings, &empty_extra, &[], &[])
            .with_hub_transfers(hub_transfers);
        let regional = Arc::new(build_static_corridor_graph(&view, TicketMode::Regional));
        let flex = Arc::new(build_static_corridor_graph(&view, TicketMode::Flex));
        Self {
            regional: Some(regional),
            flex: Some(flex),
        }
    }

    pub fn for_mode(&self, mode: TicketMode) -> Option<Arc<StaticCorridorGraph>> {
        match mode {
            TicketMode::Regional => self.regional.clone(),
            TicketMode::Flex | TicketMode::Sparpreis => self.flex.clone(),
        }
    }
}

/// Merges fresh RT observations into `history`, prunes entries older than
/// `RT_HISTORY_TTL_SEC`, and backfills missing/`NoData` trips and stops in
/// `overlay` from `history` without overwriting any fresh observation.
fn retain_and_backfill_rt(
    history: &mut HashMap<TripIdx, (EpochSec, TripRt)>,
    overlay: &mut RtOverlay,
    now_ts: EpochSec,
) {
    let cutoff = now_ts.get().saturating_sub(RT_HISTORY_TTL_SEC);
    history.retain(|_, (ts, _)| ts.get() >= cutoff);

    // 1. Update history from fresh overlay observations.
    for (&tidx, fresh) in &overlay.trips {
        let fresh_ts = fresh.update_ts.unwrap_or(now_ts);
        if fresh.state == RealtimeState::NoData
            && fresh.stop_events.is_empty()
            && fresh.track_overrides.is_empty()
        {
            continue;
        }
        match history.get_mut(&tidx) {
            Some((prev_ts, prev)) => {
                *prev_ts = fresh_ts.max(*prev_ts);
                // Preserve previously observed non-NoData stop events when fresh drops them.
                if fresh.state.is_unavailable() {
                    *prev = fresh.clone();
                } else if !prev.state.is_unavailable() {
                    let mut merged_events = fresh.stop_events.clone();
                    if merged_events.is_empty() && !prev.stop_events.is_empty() {
                        merged_events = prev.stop_events.clone();
                    } else if !prev.stop_events.is_empty() {
                        for (fe, pe) in merged_events.iter_mut().zip(prev.stop_events.iter()) {
                            if fe.state == RealtimeState::NoData
                                && pe.state != RealtimeState::NoData
                            {
                                *fe = *pe;
                            }
                        }
                    }
                    let mut merged_tracks = fresh.track_overrides.clone();
                    for (pos, trk) in &prev.track_overrides {
                        if !merged_tracks.iter().any(|(fp, _)| fp == pos) {
                            merged_tracks.push((*pos, trk.clone()));
                        }
                    }
                    prev.trip_delay_sec = fresh.trip_delay_sec.or(prev.trip_delay_sec);
                    if fresh.state != RealtimeState::NoData {
                        prev.state = fresh.state;
                    }
                    prev.stop_events = merged_events;
                    prev.update_ts = Some(*prev_ts);
                    prev.track_overrides = merged_tracks;
                }
            }
            None => {
                let mut cloned = fresh.clone();
                cloned.update_ts = Some(fresh_ts);
                history.insert(tidx, (fresh_ts, cloned));
            }
        }
    }

    // Hard cap history size by dropping oldest entries if exceeded.
    if history.len() > RT_HISTORY_MAX_TRIPS {
        let mut by_age: Vec<(EpochSec, TripIdx)> =
            history.iter().map(|(&k, (ts, _))| (*ts, k)).collect();
        by_age.sort_unstable_by_key(|&(ts, _)| ts.get());
        let drop_n = history.len().saturating_sub(RT_HISTORY_MAX_TRIPS);
        for (_, tidx) in by_age.into_iter().take(drop_n) {
            history.remove(&tidx);
        }
    }

    // 2. Backfill vanished trips and dropped stop events into serving overlay.
    for (&tidx, (_, saved)) in history.iter() {
        match overlay.trips.get_mut(&tidx) {
            None => {
                overlay.trips.insert(tidx, saved.clone());
            }
            Some(fresh) => {
                if fresh.state.is_unavailable() || saved.state.is_unavailable() {
                    continue;
                }
                if fresh.stop_events.is_empty() && !saved.stop_events.is_empty() {
                    fresh.stop_events = saved.stop_events.clone();
                } else {
                    for (fe, se) in fresh.stop_events.iter_mut().zip(saved.stop_events.iter()) {
                        if fe.state == RealtimeState::NoData && se.state != RealtimeState::NoData {
                            *fe = *se;
                        }
                    }
                }
                for (pos, trk) in &saved.track_overrides {
                    if !fresh.track_overrides.iter().any(|(fp, _)| fp == pos) {
                        fresh.track_overrides.push((*pos, trk.clone()));
                    }
                }
                if fresh.state == RealtimeState::NoData && saved.state != RealtimeState::NoData {
                    fresh.state = saved.state;
                }
                if fresh.trip_delay_sec.is_none() {
                    fresh.trip_delay_sec = saved.trip_delay_sec;
                }
            }
        }
    }
}

use crate::config::TransferTimesConfig;
use crate::forecast::ForecastSnapshot;

fn load_opt_f64(slot: &AtomicU64) -> Option<f64> {
    let v = f64::from_bits(slot.load(Ordering::Acquire));
    v.is_finite().then_some(v)
}

fn store_opt_f64(slot: &AtomicU64, value: Option<f64>) {
    let bits = value
        .filter(|v| v.is_finite())
        .unwrap_or(f64::NAN)
        .to_bits();
    slot.store(bits, Ordering::Release);
}

/// Lock-free / low-contention runtime freshness, calibration, drift, and
/// live-accuracy metrics exposed via `/metrics` and `/admin/status`.
#[derive(Debug)]
pub struct RuntimeObservability {
    static_gtfs_loaded_ts: AtomicI64,
    static_gtfs_days_remaining: AtomicI64,
    static_gtfs_min_date: RwLock<Option<String>>,
    static_gtfs_max_date: RwLock<Option<String>>,
    loaded_service_dates: RwLock<Vec<String>>,
    transfer_times: RwLock<Option<Arc<TransferTimesConfig>>>,
    transfer_times_loaded_hubs: AtomicU64,
    rt_unmatched_ratio_bits: AtomicU64,
    calib_offset_min_bits: AtomicU64,
    calib_sample_count: AtomicU64,
    calib_cancel_offset_logit_bits: AtomicU64,
    live_mae_min_bits: AtomicU64,
    live_brier_gt15_bits: AtomicU64,
    live_brier_cancel_bits: AtomicU64,
    live_q90_cov_bits: AtomicU64,
    live_scored_n: AtomicU64,
    feature_imputed_ratio_bits: AtomicU64,
    owner_unk_ratio_bits: AtomicU64,
}

impl Default for RuntimeObservability {
    fn default() -> Self {
        let nan = f64::NAN.to_bits();
        Self {
            static_gtfs_loaded_ts: AtomicI64::new(0),
            static_gtfs_days_remaining: AtomicI64::new(-1),
            static_gtfs_min_date: RwLock::new(None),
            static_gtfs_max_date: RwLock::new(None),
            loaded_service_dates: RwLock::new(Vec::new()),
            transfer_times: RwLock::new(None),
            transfer_times_loaded_hubs: AtomicU64::new(0),
            rt_unmatched_ratio_bits: AtomicU64::new(nan),
            calib_offset_min_bits: AtomicU64::new(nan),
            calib_sample_count: AtomicU64::new(0),
            calib_cancel_offset_logit_bits: AtomicU64::new(nan),
            live_mae_min_bits: AtomicU64::new(nan),
            live_brier_gt15_bits: AtomicU64::new(nan),
            live_brier_cancel_bits: AtomicU64::new(nan),
            live_q90_cov_bits: AtomicU64::new(nan),
            live_scored_n: AtomicU64::new(0),
            feature_imputed_ratio_bits: AtomicU64::new(nan),
            owner_unk_ratio_bits: AtomicU64::new(nan),
        }
    }
}

/// Point-in-time snapshot of [`RuntimeObservability`] plus `inference_failed`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RuntimeObservabilitySnapshot {
    pub static_gtfs_loaded_ts: i64,
    pub static_gtfs_age_sec: Option<i64>,
    pub static_gtfs_days_remaining: i64,
    pub static_gtfs_min_date: Option<String>,
    pub static_gtfs_max_date: Option<String>,
    pub loaded_service_dates: Vec<String>,
    pub transfer_times_loaded_hubs: u64,
    pub rt_unmatched_ratio: Option<f64>,
    pub calib_offset_min: Option<f64>,
    pub calib_sample_count: u64,
    pub calib_cancel_offset_logit: Option<f64>,
    pub live_mae_min: Option<f64>,
    pub live_brier_gt15: Option<f64>,
    pub live_brier_cancel: Option<f64>,
    pub live_q90_cov: Option<f64>,
    pub live_scored_n: u64,
    pub feature_imputed_ratio: Option<f64>,
    pub owner_unk_ratio: Option<f64>,
    pub inference_failed: bool,
}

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

/// Bounded LRU-like cache of `(dest_cluster, mode) -> Arc<BackwardCorridorBound>`
/// scoped to one `(timetable, overlay)` generation. Automatically cleared on
/// every `install_timetable` and `publish_overlay`.
const CORRIDOR_CACHE_CAP: usize = 128;

#[derive(Default)]
pub struct CorridorCache {
    entries: Mutex<Vec<(String, TicketMode, Arc<BackwardCorridorBound>)>>,
}

impl std::fmt::Debug for CorridorCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CorridorCache").finish_non_exhaustive()
    }
}

impl CorridorCache {
    pub fn get(&self, dest: &str, mode: TicketMode) -> Option<Arc<BackwardCorridorBound>> {
        let mut guard = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        let pos = guard.iter().position(|(d, m, _)| *m == mode && d == dest)?;
        let item = guard.remove(pos);
        let out = Arc::clone(&item.2);
        guard.push(item);
        Some(out)
    }

    pub fn insert(&self, dest: String, mode: TicketMode, bound: Arc<BackwardCorridorBound>) {
        let mut guard = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(pos) = guard.iter().position(|(d, m, _)| *m == mode && d == &dest) {
            guard.remove(pos);
        } else if guard.len() >= CORRIDOR_CACHE_CAP {
            guard.remove(0);
        }
        guard.push((dest, mode, bound));
    }

    pub fn clear(&self) {
        self.entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }
}

/// Consistent clone of all three inner `Arc`s (plus compiled hub transfers,
/// precomputed `JourneyUidV2` indices, and precomputed overlay counts) taken at
/// request entry.
#[derive(Debug, Clone)]
pub struct WorldSnapshot {
    pub timetable: Arc<Timetable>,
    pub overlay: Arc<RtOverlay>,
    pub extra_routes: Arc<OverlayExtraRoutes>,
    pub route_max_pos_delay: Arc<Vec<i32>>,
    pub route_max_neg_delay: Arc<Vec<i32>>,
    pub coupling_index: Arc<TimetableCouplingIndex>,
    pub static_corridors: Arc<StaticCorridorPair>,
    pub forecast: Arc<ForecastSnapshot>,
    pub hub_transfers: Option<Arc<CompiledHubTransfers>>,
    pub trip_juids: Arc<Vec<Option<JourneyUidV2>>>,
    pub trips_by_juid: Arc<HashMap<JourneyUidV2, Vec<TripIdx>>>,
    pub corridor_cache: Arc<CorridorCache>,
    pub cancelled_trips: u64,
    pub generations: Generations,
}

/// See module docs.
pub struct World {
    timetable: ArcSwapOption<Timetable>,
    overlay_bundle: ArcSwap<OverlayBundle>,
    rt_history: Mutex<HashMap<TripIdx, (EpochSec, TripRt)>>,
    forecast: Arc<ArcSwap<ForecastSnapshot>>,
    hub_transfers: ArcSwapOption<CompiledHubTransfers>,
    coupling_index: ArcSwap<TimetableCouplingIndex>,
    station_index: ArcSwapOption<StationSearchIndex>,
    static_corridors: ArcSwap<StaticCorridorPair>,
    trip_juids: ArcSwap<Vec<Option<JourneyUidV2>>>,
    trips_by_juid: ArcSwap<HashMap<JourneyUidV2, Vec<TripIdx>>>,
    health: ArcSwap<HealthCounters>,
    rt_freeze_threshold_sec: i64,
    swap_epoch: AtomicU64,
    swap_lock: Mutex<()>,
    tt_generation: AtomicU64,
    overlay_generation: AtomicU64,
    forecast_generation: AtomicU64,
    calib_wal_offset: AtomicU64,
    model_checksum_failed: AtomicBool,
    inference_failed: AtomicBool,
    observability: RuntimeObservability,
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
            overlay_bundle: ArcSwap::from_pointee(OverlayBundle::empty(0)),
            rt_history: Mutex::new(HashMap::new()),
            forecast: Arc::new(ArcSwap::from_pointee(ForecastSnapshot::none(0, now))),
            hub_transfers: ArcSwapOption::from(None),
            coupling_index: ArcSwap::from_pointee(TimetableCouplingIndex::default()),
            station_index: ArcSwapOption::from(None),
            static_corridors: ArcSwap::from_pointee(StaticCorridorPair::default()),
            trip_juids: ArcSwap::from_pointee(Vec::new()),
            trips_by_juid: ArcSwap::from_pointee(HashMap::new()),
            health: ArcSwap::from_pointee(HealthCounters::new(rt_freeze_threshold_sec)),
            rt_freeze_threshold_sec,
            swap_epoch: AtomicU64::new(0),
            swap_lock: Mutex::new(()),
            tt_generation: AtomicU64::new(0),
            overlay_generation: AtomicU64::new(0),
            forecast_generation: AtomicU64::new(0),
            calib_wal_offset: AtomicU64::new(0),
            model_checksum_failed: AtomicBool::new(false),
            inference_failed: AtomicBool::new(false),
            observability: RuntimeObservability::default(),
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

    pub fn station_index(&self) -> Option<Arc<StationSearchIndex>> {
        self.station_index.load_full()
    }

    pub fn overlay(&self) -> Arc<RtOverlay> {
        Arc::clone(&self.overlay_bundle.load().overlay)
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

    pub fn inference_failed(&self) -> bool {
        self.inference_failed.load(Ordering::Acquire)
    }

    pub fn set_inference_failed(&self, failed: bool) {
        self.inference_failed.store(failed, Ordering::Release);
    }

    pub fn static_gtfs_loaded_ts(&self) -> i64 {
        self.observability
            .static_gtfs_loaded_ts
            .load(Ordering::Acquire)
    }

    pub fn set_static_gtfs_loaded_ts(&self, ts: i64) {
        self.observability
            .static_gtfs_loaded_ts
            .store(ts, Ordering::Release);
    }

    pub fn static_gtfs_days_remaining(&self) -> i64 {
        self.observability
            .static_gtfs_days_remaining
            .load(Ordering::Acquire)
    }

    pub fn set_static_gtfs_days_remaining(&self, days: i64) {
        self.observability
            .static_gtfs_days_remaining
            .store(days, Ordering::Release);
    }

    pub fn static_gtfs_date_bounds(&self) -> (Option<String>, Option<String>) {
        let min_date = self
            .observability
            .static_gtfs_min_date
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let max_date = self
            .observability
            .static_gtfs_max_date
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        (min_date, max_date)
    }

    pub fn set_static_gtfs_date_bounds(&self, min_date: Option<String>, max_date: Option<String>) {
        *self
            .observability
            .static_gtfs_min_date
            .write()
            .unwrap_or_else(PoisonError::into_inner) = min_date;
        *self
            .observability
            .static_gtfs_max_date
            .write()
            .unwrap_or_else(PoisonError::into_inner) = max_date;
    }

    pub fn loaded_service_dates(&self) -> Vec<String> {
        self.observability
            .loaded_service_dates
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn set_loaded_service_dates(&self, dates: Vec<String>) {
        *self
            .observability
            .loaded_service_dates
            .write()
            .unwrap_or_else(PoisonError::into_inner) = dates;
    }

    /// Atomically updates static GTFS freshness metadata after a reload.
    pub fn record_static_gtfs_loaded(
        &self,
        loaded_ts: i64,
        dates: Vec<String>,
        min_date: Option<String>,
        max_date: Option<String>,
        days_remaining: i64,
    ) {
        self.set_loaded_service_dates(dates);
        self.set_static_gtfs_date_bounds(min_date, max_date);
        self.set_static_gtfs_days_remaining(days_remaining);
        self.set_static_gtfs_loaded_ts(loaded_ts);
    }

    pub fn set_transfer_times(&self, config: TransferTimesConfig) {
        let _guard = self
            .swap_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.swap_epoch.fetch_add(1, Ordering::SeqCst); // odd: swap in flight
        let hubs = config.hub_count() as u64;
        let rules = config.to_hub_transfer_rules();
        *self
            .observability
            .transfer_times
            .write()
            .unwrap_or_else(PoisonError::into_inner) = Some(Arc::new(config));
        self.observability
            .transfer_times_loaded_hubs
            .store(hubs, Ordering::Release);
        let compiled = self
            .timetable
            .load_full()
            .map(|tt| Arc::new(rules.compile_for(&tt)));
        let couplings = self.coupling_index.load_full();
        let corridors = self
            .timetable
            .load_full()
            .map(|tt| StaticCorridorPair::build(&tt, compiled.as_deref(), &couplings))
            .unwrap_or_default();
        self.hub_transfers.store(compiled);
        self.static_corridors.store(Arc::new(corridors));
        let cur_bundle = self.overlay_bundle.load_full();
        self.overlay_bundle.store(Arc::new(OverlayBundle {
            overlay: Arc::clone(&cur_bundle.overlay),
            extra_routes: Arc::clone(&cur_bundle.extra_routes),
            route_max_pos_delay: Arc::clone(&cur_bundle.route_max_pos_delay),
            route_max_neg_delay: Arc::clone(&cur_bundle.route_max_neg_delay),
            cancelled_trips: cur_bundle.cancelled_trips,
            corridor_cache: Arc::new(CorridorCache::default()),
        }));
        self.swap_epoch.fetch_add(1, Ordering::SeqCst); // even: stable
    }

    pub fn transfer_times(&self) -> Option<Arc<TransferTimesConfig>> {
        self.observability
            .transfer_times
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn transfer_times_hubs(&self) -> u64 {
        self.observability
            .transfer_times_loaded_hubs
            .load(Ordering::Acquire)
    }

    pub fn set_rt_unmatched_ratio(&self, ratio: Option<f64>) {
        store_opt_f64(&self.observability.rt_unmatched_ratio_bits, ratio);
    }

    pub fn rt_unmatched_ratio(&self) -> Option<f64> {
        load_opt_f64(&self.observability.rt_unmatched_ratio_bits)
    }

    pub fn set_calibration_metrics(
        &self,
        offset_min: Option<f64>,
        sample_count: u64,
        cancel_offset_logit: Option<f64>,
    ) {
        store_opt_f64(&self.observability.calib_offset_min_bits, offset_min);
        self.observability
            .calib_sample_count
            .store(sample_count, Ordering::Release);
        store_opt_f64(
            &self.observability.calib_cancel_offset_logit_bits,
            cancel_offset_logit,
        );
    }

    pub fn set_live_accuracy_metrics(
        &self,
        mae_min: Option<f64>,
        brier_gt15: Option<f64>,
        brier_cancel: Option<f64>,
        q90_cov: Option<f64>,
        scored_n: u64,
    ) {
        store_opt_f64(&self.observability.live_mae_min_bits, mae_min);
        store_opt_f64(&self.observability.live_brier_gt15_bits, brier_gt15);
        store_opt_f64(&self.observability.live_brier_cancel_bits, brier_cancel);
        store_opt_f64(&self.observability.live_q90_cov_bits, q90_cov);
        self.observability
            .live_scored_n
            .store(scored_n, Ordering::Release);
    }

    pub fn set_feature_drift_metrics(
        &self,
        imputed_ratio: Option<f64>,
        owner_unk_ratio: Option<f64>,
    ) {
        store_opt_f64(
            &self.observability.feature_imputed_ratio_bits,
            imputed_ratio,
        );
        store_opt_f64(&self.observability.owner_unk_ratio_bits, owner_unk_ratio);
    }

    pub fn observability_snapshot(&self, now: EpochSec) -> RuntimeObservabilitySnapshot {
        let loaded_ts = self.static_gtfs_loaded_ts();
        let static_gtfs_age_sec = (loaded_ts > 0).then(|| now.get().saturating_sub(loaded_ts));
        let (static_gtfs_min_date, static_gtfs_max_date) = self.static_gtfs_date_bounds();
        RuntimeObservabilitySnapshot {
            static_gtfs_loaded_ts: loaded_ts,
            static_gtfs_age_sec,
            static_gtfs_days_remaining: self.static_gtfs_days_remaining(),
            static_gtfs_min_date,
            static_gtfs_max_date,
            loaded_service_dates: self.loaded_service_dates(),
            transfer_times_loaded_hubs: self.transfer_times_hubs(),
            rt_unmatched_ratio: self.rt_unmatched_ratio(),
            calib_offset_min: load_opt_f64(&self.observability.calib_offset_min_bits),
            calib_sample_count: self
                .observability
                .calib_sample_count
                .load(Ordering::Acquire),
            calib_cancel_offset_logit: load_opt_f64(
                &self.observability.calib_cancel_offset_logit_bits,
            ),
            live_mae_min: load_opt_f64(&self.observability.live_mae_min_bits),
            live_brier_gt15: load_opt_f64(&self.observability.live_brier_gt15_bits),
            live_brier_cancel: load_opt_f64(&self.observability.live_brier_cancel_bits),
            live_q90_cov: load_opt_f64(&self.observability.live_q90_cov_bits),
            live_scored_n: self.observability.live_scored_n.load(Ordering::Acquire),
            feature_imputed_ratio: load_opt_f64(&self.observability.feature_imputed_ratio_bits),
            owner_unk_ratio: load_opt_f64(&self.observability.owner_unk_ratio_bits),
            inference_failed: self.inference_failed(),
        }
    }

    /// Installs a champion forecast (bumping nothing: caller supplies the
    /// generation, normally from [`Self::next_forecast_generation`]).
    pub fn set_forecast(&self, snapshot: ForecastSnapshot) {
        self.forecast.store(Arc::new(snapshot));
    }

    /// Installs a successfully produced champion forecast and auto-clears
    /// `inference_failed`. `model_checksum_failed` remains sticky until
    /// explicitly cleared by a verified model reload.
    pub fn publish_forecast(&self, snapshot: ForecastSnapshot) {
        self.forecast.store(Arc::new(snapshot));
        self.inference_failed.store(false, Ordering::Release);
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
        let compiled_hubs = self
            .transfer_times()
            .map(|cfg| Arc::new(cfg.to_hub_transfer_rules().compile_for(&tt)));
        let couplings = Arc::new(TimetableCouplingIndex::build(&tt));
        let station_idx = Arc::new(StationSearchIndex::build(&tt));
        let corridors = Arc::new(StaticCorridorPair::build(
            &tt,
            compiled_hubs.as_deref(),
            &couplings,
        ));
        let juids = TimetableRtView::precompute_trip_juids(&tt);
        let mut by_juid: HashMap<JourneyUidV2, Vec<TripIdx>> = HashMap::new();
        for (i, slot) in juids.iter().enumerate() {
            if let Some(uid) = slot {
                by_juid
                    .entry(uid.clone())
                    .or_default()
                    .push(TripIdx(i as u32));
            }
        }
        self.hub_transfers.store(compiled_hubs);
        self.coupling_index.store(couplings);
        self.station_index.store(Some(station_idx));
        self.static_corridors.store(corridors);
        self.trip_juids.store(Arc::new(juids));
        self.trips_by_juid.store(Arc::new(by_juid));
        self.timetable.store(Some(tt));
        self.rt_history
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        let ov_gen = self.next_overlay_generation();
        self.overlay_bundle
            .store(Arc::new(OverlayBundle::empty(ov_gen)));
        self.health
            .store(Arc::new(HealthCounters::new(self.rt_freeze_threshold_sec)));
        self.swap_epoch.fetch_add(1, Ordering::SeqCst); // even: stable
        generation
    }

    /// Publishes a freshly decoded overlay (and updated health counters) only
    /// if no timetable swap happened since `expected_epoch` was read. Returns
    /// `false` (dropping the overlay) when the decode raced a reload.
    ///
    /// Keeps `cancelled_trips` computed from the **fresh** feed while
    /// backfilling departed/dropped stops and trips from a 4-hour in-memory
    /// history so in-progress journeys retain live observations.
    pub fn publish_overlay(
        &self,
        expected_epoch: u64,
        mut overlay: RtOverlay,
        health: HealthCounters,
    ) -> bool {
        let _guard = self
            .swap_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if self.swap_epoch.load(Ordering::SeqCst) != expected_epoch {
            return false;
        }
        let cancelled = overlay.count_cancelled();
        let ref_ts = overlay
            .feed_meta
            .iter()
            .map(|m| m.feed_timestamp.unwrap_or(m.last_fetched_ts))
            .max()
            .unwrap_or(EpochSec::new(0));
        if ref_ts.get() > 0 {
            let mut hist = self
                .rt_history
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            retain_and_backfill_rt(&mut hist, &mut overlay, ref_ts);
        }
        let (extra_routes, route_max_pos_delay, route_max_neg_delay) =
            if let Some(tt) = self.timetable.load_full() {
                overlay.rebuild_fast_index(tt.n_trips());
                let (max_pos, max_neg) = compute_route_delay_bounds(&tt, &overlay);
                (
                    Arc::new(OverlayExtraRoutes::build(&tt, &overlay)),
                    Arc::new(max_pos),
                    Arc::new(max_neg),
                )
            } else {
                (
                    Arc::new(OverlayExtraRoutes::default()),
                    Arc::new(Vec::new()),
                    Arc::new(Vec::new()),
                )
            };
        self.overlay_bundle.store(Arc::new(OverlayBundle {
            overlay: Arc::new(overlay),
            extra_routes,
            route_max_pos_delay,
            route_max_neg_delay,
            cancelled_trips: cancelled,
            corridor_cache: Arc::new(CorridorCache::default()),
        }));
        self.health.store(Arc::new(health));
        true
    }

    pub fn overlay_cancelled_trips(&self) -> u64 {
        self.overlay_bundle.load().cancelled_trips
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
            let bundle = self.overlay_bundle.load_full();
            let forecast = self.forecast.load_full();
            let hub_transfers = self.hub_transfers.load_full();
            let coupling_index = self.coupling_index.load_full();
            let static_corridors = self.static_corridors.load_full();
            let trip_juids = self.trip_juids.load_full();
            let trips_by_juid = self.trips_by_juid.load_full();
            let tt_generation = self.tt_generation.load(Ordering::SeqCst);
            if self.swap_epoch.load(Ordering::SeqCst) != e1 {
                continue;
            }
            let generations = Generations {
                timetable: tt_generation,
                overlay: bundle.overlay.generation,
                forecast: forecast.generation,
            };
            return Ok(WorldSnapshot {
                timetable,
                overlay: Arc::clone(&bundle.overlay),
                extra_routes: Arc::clone(&bundle.extra_routes),
                route_max_pos_delay: Arc::clone(&bundle.route_max_pos_delay),
                route_max_neg_delay: Arc::clone(&bundle.route_max_neg_delay),
                coupling_index,
                static_corridors,
                forecast,
                hub_transfers,
                trip_juids,
                trips_by_juid,
                corridor_cache: Arc::clone(&bundle.corridor_cache),
                cancelled_trips: bundle.cancelled_trips,
                generations,
            });
        }
        Err(SnapshotError::Busy)
    }
}
