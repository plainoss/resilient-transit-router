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

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use arc_swap::{ArcSwap, ArcSwapOption};
use rtr_core::{
    COMMERCIAL_GATED_TAG, EpochSec, FeedId, GatedPayload, JourneyUidV2, OpenPayload, RealtimeState,
    TicketMode,
};
use rtr_ingest::HealthCounters;
use rtr_routing::{
    BackwardCorridorBound, CompiledHubTransfers, OverlayExtraRoutes, PlatformLayoutIndex,
    PlatformLayoutsConfig, StaticCorridorGraph, TimetableCouplingIndex, TimetableRtView,
    build_static_corridor_graph, compute_route_delay_bounds, normalize_hub_name,
    normalize_platform_base,
};
use rtr_timetable::rt_overlay::{RtCouplingHint, RtCouplingKind, sanitize_overlay};
use rtr_timetable::station_search::StationSearchIndex;
use rtr_timetable::{
    CancelStickiness, FeedRtMeta, RtOverlay, StopWinner, Timetable, TripIdx, TripRt,
    choose_stop_winner_with_policy, merge_open_rt_overlays, merge_rt_overlays,
};
use serde::Serialize;
use sha2::{Digest, Sha256};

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
    skipped_stop_events: u64,
    trips_with_skipped_stops: u64,
    corridor_cache: Arc<CorridorCache>,
}

/// Cached aggregate overlay counts read lock-free from the active [`OverlayBundle`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OverlayCounts {
    pub cancelled_trips: u64,
    pub skipped_stop_events: u64,
    pub trips_with_skipped_stops: u64,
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
            skipped_stop_events: 0,
            trips_with_skipped_stops: 0,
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

pub(crate) fn build_trip_juids_and_map(
    tt: &Timetable,
) -> (
    Vec<Option<JourneyUidV2>>,
    HashMap<JourneyUidV2, Vec<TripIdx>>,
) {
    let juids = TimetableRtView::precompute_trip_juids(tt);
    let mut by_juid: HashMap<JourneyUidV2, Vec<TripIdx>> = HashMap::new();
    for (i, slot) in juids.iter().enumerate() {
        if let Some(uid) = slot {
            by_juid
                .entry(uid.clone())
                .or_default()
                .push(TripIdx(i as u32));
        }
    }
    (juids, by_juid)
}

impl StaticCorridorPair {
    pub(crate) fn build(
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

fn is_reinstatement(tr: &TripRt) -> bool {
    !tr.state.is_unavailable()
        && (tr.state != RealtimeState::NoData
            || tr
                .stop_events
                .iter()
                .any(|e| e.state != RealtimeState::NoData && !e.is_unavailable()))
}

fn coupling_hint_key(
    h: &RtCouplingHint,
) -> (RtCouplingKind, u32, &str, Option<&str>, Option<&str>) {
    (
        h.kind,
        h.at_pos,
        h.partner_category.as_str(),
        h.partner_number.as_deref(),
        h.partner_line.as_deref(),
    )
}

fn merge_coupling_hints(newer: &[RtCouplingHint], older: &[RtCouplingHint]) -> Vec<RtCouplingHint> {
    if newer.is_empty() && older.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<RtCouplingHint> = Vec::with_capacity(newer.len() + older.len());
    for hint in newer.iter().chain(older.iter()) {
        if let Some(existing) = out
            .iter_mut()
            .find(|e| coupling_hint_key(e) == coupling_hint_key(hint))
        {
            if existing.partner_dest_eva.is_none() {
                existing.partner_dest_eva = hint.partner_dest_eva.clone();
            }
            if existing.separation_eva.is_none() {
                existing.separation_eva = hint.separation_eva.clone();
            }
            if existing.matched_partner_trip.is_none() {
                existing.matched_partner_trip = hint.matched_partner_trip;
            }
        } else {
            out.push(hint.clone());
        }
    }
    out
}

fn merge_non_unavailable(
    newer: &TripRt,
    older: &TripRt,
    newer_ts: EpochSec,
    older_ts: EpochSec,
    merged_ts: EpochSec,
) -> TripRt {
    let mut merged_events = newer.stop_events.clone();
    if merged_events.is_empty() {
        // Only copy older stop_events when newer carries no trip-level delay;
        // otherwise older stop events would mask newer's fresher trip_delay_sec
        // because TripRt::event_at prefers stop_events over trip_delay_sec.
        if newer.trip_delay_sec.is_none() && !older.stop_events.is_empty() {
            merged_events = older.stop_events.clone();
        }
    } else if !older.stop_events.is_empty() {
        for (ne, oe) in merged_events.iter_mut().zip(older.stop_events.iter()) {
            let winner = choose_stop_winner_with_policy(
                oe.state,
                Some(older_ts),
                ne.state,
                Some(newer_ts),
                CancelStickiness::SameSource,
            );
            if winner == StopWinner::Base {
                *ne = *oe;
            } else if !ne.is_unavailable()
                && !oe.is_unavailable()
                && oe.state != RealtimeState::NoData
            {
                ne.arr_delay_sec = ne.arr_delay_sec.or(oe.arr_delay_sec);
                ne.dep_delay_sec = ne.dep_delay_sec.or(oe.dep_delay_sec);
                ne.uncertainty_sec = ne.uncertainty_sec.or(oe.uncertainty_sec);
                ne.track_changed |= oe.track_changed;
            }
        }
        if let Some(tail) = older.stop_events.get(merged_events.len()..) {
            merged_events.extend_from_slice(tail);
        }
    }
    let mut merged_tracks = newer.track_overrides.clone();
    for (pos, trk) in &older.track_overrides {
        if !merged_tracks.iter().any(|(np, _)| np == pos) {
            merged_tracks.push((*pos, trk.clone()));
        }
    }
    let mut merged_dep_tracks = newer.dep_track_overrides.clone();
    for (pos, trk) in &older.dep_track_overrides {
        if !merged_dep_tracks.iter().any(|(np, _)| np == pos)
            && !newer.track_overrides.iter().any(|(np, _)| np == pos)
        {
            merged_dep_tracks.push((*pos, trk.clone()));
        }
    }
    let mut merged_arr_tracks = newer.arr_track_overrides.clone();
    for (pos, trk) in &older.arr_track_overrides {
        if !merged_arr_tracks.iter().any(|(np, _)| np == pos)
            && !newer.track_overrides.iter().any(|(np, _)| np == pos)
        {
            merged_arr_tracks.push((*pos, trk.clone()));
        }
    }
    let mut merged_ifopts = newer.platform_ifopt_overrides.clone();
    for (pos, ifopt) in &older.platform_ifopt_overrides {
        if !merged_ifopts.iter().any(|(np, _)| np == pos) {
            merged_ifopts.push((*pos, ifopt.clone()));
        }
    }
    let mut merged_track_prov = newer.track_override_provenance.clone();
    for (pos, prov) in &older.track_override_provenance {
        if !merged_track_prov.iter().any(|(np, _)| np == pos) {
            merged_track_prov.push((*pos, prov.clone()));
        }
    }
    let mut merged_coupled = newer.coupled_train_numbers.clone();
    for num in &older.coupled_train_numbers {
        if !merged_coupled.contains(num) {
            merged_coupled.push(num.clone());
        }
    }
    let (train_number_override, train_number_provenance) = if newer.train_number_override.is_some()
    {
        (
            newer.train_number_override.clone(),
            newer.train_number_provenance.clone(),
        )
    } else {
        (
            older.train_number_override.clone(),
            older.train_number_provenance.clone(),
        )
    };
    let merged_hints = merge_coupling_hints(&newer.coupling_hints, &older.coupling_hints);
    TripRt {
        trip_delay_sec: newer.trip_delay_sec.or(older.trip_delay_sec),
        state: if newer.state != RealtimeState::NoData {
            newer.state
        } else {
            older.state
        },
        stop_events: merged_events,
        update_ts: Some(merged_ts),
        track_overrides: merged_tracks,
        dep_track_overrides: merged_dep_tracks,
        arr_track_overrides: merged_arr_tracks,
        platform_ifopt_overrides: merged_ifopts,
        coupling_hints: merged_hints,
        vehicle_sequence_available: newer
            .vehicle_sequence_available
            .or(older.vehicle_sequence_available),
        train_number_override,
        coupled_train_numbers: merged_coupled,
        train_number_provenance,
        track_override_provenance: merged_track_prov,
    }
}

/// Merges fresh RT observations into `history`, prunes entries older than
/// `RT_HISTORY_TTL_SEC`, and backfills missing/`NoData` trips and stops in
/// `overlay` from `history` without overwriting any fresher observation.
///
/// A fresher non-`NoData` observation (`fresh_ts > *prev_ts` or newer explicit
/// reinstatement such as `Scheduled`/`Delayed`) overwrites a prior
/// `Cancelled`/`Skipped` entry in both history and serving overlay; stale
/// cancellations never resurrect over fresher live data.
type DirSkipHistory = HashMap<TripIdx, (EpochSec, Vec<u32>, Vec<u32>)>;

/// Retains and backfills sparse directional partial-stop skips
/// (`differingOrigin` / `differingDestination`) alongside `retain_and_backfill_rt`
/// so transient poll misses never drop a cancelled departure/arrival, while a
/// fresh running delay on that direction clears the saved skip immediately.
fn retain_and_backfill_dir_skips(
    skip_history: &mut DirSkipHistory,
    overlay: &mut RtOverlay,
    now_ts: EpochSec,
) {
    let cutoff = now_ts.get().saturating_sub(RT_HISTORY_TTL_SEC);
    skip_history.retain(|_, (ts, _, _)| ts.get() >= cutoff);

    // 1. Update history from fresh skips.
    let mut touched: HashSet<TripIdx> = HashSet::new();
    for &tidx in overlay
        .dep_skipped_stops
        .keys()
        .chain(overlay.arr_skipped_stops.keys())
    {
        touched.insert(tidx);
    }
    for tidx in touched {
        let fresh_ts = overlay
            .trips
            .get(&tidx)
            .and_then(|t| t.update_ts)
            .unwrap_or(now_ts);
        let deps = overlay
            .dep_skipped_stops
            .get(&tidx)
            .cloned()
            .unwrap_or_default();
        let arrs = overlay
            .arr_skipped_stops
            .get(&tidx)
            .cloned()
            .unwrap_or_default();
        skip_history.insert(tidx, (fresh_ts, deps, arrs));
    }

    // 2. Clear saved skips when a fresh observation reinstates that direction
    //    or marks the whole trip unavailable.
    skip_history.retain(|&tidx, (saved_ts, deps, arrs)| {
        let Some(fresh) = overlay.trips.get(&tidx) else {
            return true;
        };
        if fresh.state.is_unavailable() {
            return false;
        }
        let fresh_ts = fresh.update_ts.unwrap_or(now_ts);
        if fresh_ts >= *saved_ts {
            deps.retain(|&p| {
                fresh
                    .stop_events
                    .get(p as usize)
                    .is_none_or(|ev| ev.dep_delay_sec.is_none())
            });
            arrs.retain(|&p| {
                fresh
                    .stop_events
                    .get(p as usize)
                    .is_none_or(|ev| ev.arr_delay_sec.is_none())
            });
        }
        !(deps.is_empty() && arrs.is_empty())
    });

    // 3. Backfill surviving directional skips into the serving overlay.
    let to_restore: Vec<(TripIdx, Vec<u32>, Vec<u32>)> = skip_history
        .iter()
        .map(|(&tidx, (_, deps, arrs))| (tidx, deps.clone(), arrs.clone()))
        .collect();
    for (tidx, deps, arrs) in to_restore {
        for p in deps {
            overlay.set_dep_skipped(tidx, p, true);
        }
        for p in arrs {
            overlay.set_arr_skipped(tidx, p, true);
        }
    }
}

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
            && fresh.dep_track_overrides.is_empty()
            && fresh.arr_track_overrides.is_empty()
            && fresh.platform_ifopt_overrides.is_empty()
            && fresh.coupling_hints.is_empty()
            && fresh.vehicle_sequence_available.is_none()
            && fresh.train_number_override.is_none()
            && fresh.coupled_train_numbers.is_empty()
        {
            continue;
        }
        match history.get_mut(&tidx) {
            Some((prev_ts, prev)) => {
                if fresh.state.is_unavailable() {
                    if fresh_ts >= *prev_ts {
                        *prev_ts = fresh_ts;
                        let mut cancelled = fresh.clone();
                        cancelled.update_ts = Some(fresh_ts);
                        *prev = cancelled;
                    }
                } else if prev.state.is_unavailable() {
                    if fresh_ts > *prev_ts && is_reinstatement(fresh) {
                        *prev_ts = fresh_ts;
                        let mut reinstated = fresh.clone();
                        if reinstated.state == RealtimeState::NoData {
                            reinstated.state = RealtimeState::Scheduled;
                        }
                        reinstated.update_ts = Some(fresh_ts);
                        *prev = reinstated;
                    }
                } else if fresh_ts >= *prev_ts {
                    let prev_ts_val = *prev_ts;
                    *prev_ts = fresh_ts;
                    *prev = merge_non_unavailable(fresh, prev, fresh_ts, prev_ts_val, fresh_ts);
                } else {
                    *prev = merge_non_unavailable(prev, fresh, *prev_ts, fresh_ts, *prev_ts);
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
    for (&tidx, (saved_ts, saved)) in history.iter() {
        match overlay.trips.get_mut(&tidx) {
            None => {
                overlay.trips.insert(tidx, saved.clone());
            }
            Some(fresh) => {
                let fresh_ts = fresh.update_ts.unwrap_or(now_ts);
                if fresh.state.is_unavailable() {
                    if !saved.state.is_unavailable()
                        && *saved_ts > fresh_ts
                        && is_reinstatement(saved)
                    {
                        *fresh = saved.clone();
                    }
                    continue;
                }
                if saved.state.is_unavailable() {
                    if !(fresh_ts > *saved_ts && is_reinstatement(fresh)) {
                        *fresh = saved.clone();
                    }
                    continue;
                }
                if fresh_ts >= *saved_ts {
                    *fresh = merge_non_unavailable(fresh, saved, fresh_ts, *saved_ts, fresh_ts);
                } else {
                    *fresh = merge_non_unavailable(saved, fresh, *saved_ts, fresh_ts, *saved_ts);
                }
            }
        }
    }
}

use crate::config::{DEFAULT_RT_OPENBOARDS_FEED_ID, RtMergeMode, TransferTimesConfig};
use crate::forecast::ForecastSnapshot;

/// Atomic observability counters for multi-source RT ingest (OpenBoards, SIRI-ET,
/// and merge/fallback mode state).
#[derive(Debug, Default)]
struct RtSourcesObservability {
    openboards_requests: AtomicU64,
    openboards_errors: AtomicU64,
    openboards_429s: AtomicU64,
    openboards_truncations: AtomicU64,
    openboards_circuit_open: AtomicBool,
    openboards_matched_trips: AtomicU64,
    openboards_platform_swaps: AtomicU64,
    openboards_cancels: AtomicU64,
    openboards_poll_duration_ms: AtomicU64,
    openboards_last_success_ts: AtomicI64,
    siri_requests: AtomicU64,
    siri_errors: AtomicU64,
    siri_degraded: AtomicBool,
    siri_matched_trips: AtomicU64,
    siri_last_success_ts: AtomicI64,
    fallback_active: AtomicBool,
    commercial_gated_active: AtomicBool,
}

/// Point-in-time snapshot of multi-source RT observability counters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RtSourcesObservabilitySnapshot {
    pub openboards_requests: u64,
    pub openboards_errors: u64,
    pub openboards_429s: u64,
    pub openboards_truncations: u64,
    pub openboards_circuit_open: bool,
    pub openboards_matched_trips: u64,
    pub openboards_platform_swaps: u64,
    pub openboards_cancels: u64,
    pub openboards_poll_duration_ms: u64,
    pub openboards_last_success_ts: i64,
    pub siri_requests: u64,
    pub siri_errors: u64,
    pub siri_degraded: bool,
    pub siri_matched_trips: u64,
    pub siri_last_success_ts: i64,
    pub fallback_active: bool,
    pub commercial_gated_active: bool,
}

fn overlay_ref_ts(overlay: &RtOverlay) -> EpochSec {
    overlay
        .feed_meta
        .iter()
        .map(|m| m.feed_timestamp.unwrap_or(m.last_fetched_ts))
        .max()
        .or(overlay.snapshot_ts)
        .unwrap_or(EpochSec::new(0))
}

fn clone_overlay_with_gen(overlay: &RtOverlay, generation: u64) -> RtOverlay {
    let mut cloned = overlay.clone();
    cloned.generation = generation;
    cloned
}

/// Per-lane health snapshots kept under `World::swap_lock` so concurrent
/// publishes across GTFS-RT, SIRI-ET, and OpenBoards never clobber one
/// another's `FeedHealth` entries.
#[derive(Debug, Default)]
struct LaneHealthState {
    base: Option<HealthCounters>,
    siri: Option<HealthCounters>,
    gated: Option<HealthCounters>,
    siri_seen_in_own_lane: bool,
    gated_seen_in_own_lane: bool,
}

/// Inserts or updates `feed_id` in `target`, keeping the freshest
/// `(last_fetched_ts, last_entity_change_ts)` and preserving pinned
/// `last_entity_change_ts` when `fetched_ts > change_ts` (frozen feed).
fn record_feed_preserving_change_ts(
    target: &mut HealthCounters,
    feed_id: FeedId,
    digest: String,
    fetched_ts: EpochSec,
    change_ts: EpochSec,
    entity_count: u64,
) {
    if let Some(existing) = target.feed_state(&feed_id)
        && (existing.last_fetched_ts, existing.last_entity_change_ts) > (fetched_ts, change_ts)
    {
        return;
    }
    target.record_feed_payload_with_hash(feed_id.clone(), digest.clone(), change_ts, entity_count);
    if fetched_ts > change_ts {
        target.record_feed_payload_with_hash(feed_id, digest, fetched_ts, entity_count);
    }
}

fn copy_lane_feeds(target: &mut HealthCounters, source: &HealthCounters, excluded: &HashSet<&str>) {
    let snap = source.snapshot(EpochSec::new(0));
    for fh in snap.feeds {
        if excluded.contains(fh.feed_id.as_str()) {
            continue;
        }
        let digest = source
            .feed_state(&fh.feed_id)
            .map(|s| s.last_payload_sha256.clone())
            .unwrap_or_default();
        record_feed_preserving_change_ts(
            target,
            fh.feed_id,
            digest,
            fh.last_fetched_ts,
            fh.last_entity_change_ts,
            fh.entity_count,
        );
    }
}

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
    static_gtfs_meta: ArcSwap<StaticGtfsLoadMeta>,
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
            static_gtfs_meta: ArcSwap::from_pointee(StaticGtfsLoadMeta::default()),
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

/// Consistent `(transfer_times, platform_layouts, horizon_cache_epoch)` tuple
/// returned by [`World::horizon_configs_for`].
pub type HorizonConfigs = (
    Option<Arc<TransferTimesConfig>>,
    Option<Arc<PlatformLayoutIndex>>,
    u64,
);

/// Static GTFS freshness metadata committed atomically with a timetable swap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticGtfsLoadMeta {
    pub loaded_ts: i64,
    pub dates: Vec<String>,
    pub min_date: Option<String>,
    pub max_date: Option<String>,
    pub days_remaining: i64,
}

impl Default for StaticGtfsLoadMeta {
    fn default() -> Self {
        Self {
            loaded_ts: 0,
            dates: Vec::new(),
            min_date: None,
            max_date: None,
            days_remaining: -1,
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

/// Per-source freshness summary exposed in SSE `world` events and `/api/health`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LiveSourceFreshness {
    pub fresh: bool,
    pub ts: i64,
    pub matched_trips: u64,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub degraded: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub circuit_open: bool,
}

/// Aggregate freshness across active RT lanes (license-clean aggregates only).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct LiveSourcesSnapshot {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gtfs_rt: Option<LiveSourceFreshness>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub openboards: Option<LiveSourceFreshness>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub siri: Option<LiveSourceFreshness>,
}

/// License-clean aggregate event snapshot pushed over `GET /api/events` (SSE).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WorldEventSnapshot {
    pub boot_id: String,
    pub tt_gen: u64,
    pub overlay_gen: u64,
    pub forecast_gen: u64,
    pub calib_wal_offset: u64,
    pub health_rev: u64,
    pub server_ts: i64,
    pub berlin_date: String,
    pub feed_ts: i64,
    pub rt_changed_ts: i64,
    pub matched_trips: u64,
    pub delayed_trips: u64,
    pub canceled_trips: u64,
    pub source: String,
    pub ready: bool,
    pub degraded: bool,
    pub degraded_reason: String,
    pub degraded_flags: Vec<String>,
    pub forecast_warming: bool,
    pub sources: LiveSourcesSnapshot,
    pub refresh_in_flight: bool,
    pub last_refresh_seq: u64,
    pub last_refresh_outcome: String,
}

impl WorldEventSnapshot {
    /// Returns true if any client-meaningful field changed (ignoring wall-clock `server_ts`).
    pub fn semantically_equal(&self, other: &Self) -> bool {
        self.boot_id == other.boot_id
            && self.tt_gen == other.tt_gen
            && self.overlay_gen == other.overlay_gen
            && self.forecast_gen == other.forecast_gen
            && self.calib_wal_offset == other.calib_wal_offset
            && self.health_rev == other.health_rev
            && self.berlin_date == other.berlin_date
            && self.feed_ts == other.feed_ts
            && self.rt_changed_ts == other.rt_changed_ts
            && self.matched_trips == other.matched_trips
            && self.delayed_trips == other.delayed_trips
            && self.canceled_trips == other.canceled_trips
            && self.source == other.source
            && self.ready == other.ready
            && self.degraded == other.degraded
            && self.degraded_reason == other.degraded_reason
            && self.degraded_flags == other.degraded_flags
            && self.forecast_warming == other.forecast_warming
            && self.sources == other.sources
            && self.refresh_in_flight == other.refresh_in_flight
            && self.last_refresh_seq == other.last_refresh_seq
            && self.last_refresh_outcome == other.last_refresh_outcome
    }
}

/// Bundled OpenBoards stats stored atomically before SSE emission.
#[derive(Debug, Clone, Copy, Default)]
pub struct OpenBoardsPublishStats {
    pub matched_trips: u64,
    pub platform_swaps: u64,
    pub cancels: u64,
    pub poll_duration_ms: u64,
    pub last_success_ts: i64,
}

/// Memoized `/api/bottlenecks` response JSON keyed by `(tt_gen, overlay_gen, limit, min_events_or_auto)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BottlenecksCacheKey {
    pub tt_gen: u64,
    pub overlay_gen: u64,
    pub limit: usize,
    /// `None` represents `auto_threshold=true`.
    pub min_events: Option<u64>,
}

const BOTTLENECKS_CACHE_CAP: usize = 16;

#[derive(Debug, Default)]
struct BottlenecksMemoCache {
    entries: Vec<(BottlenecksCacheKey, Arc<str>, Arc<str>)>, // (key, json, etag)
}

static BOOT_ID_SEQ: AtomicU64 = AtomicU64::new(0);

fn generate_boot_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let pid = std::process::id();
    let seq = BOOT_ID_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut hasher = Sha256::new();
    hasher.update(nanos.to_le_bytes());
    hasher.update(pid.to_le_bytes());
    hasher.update(seq.to_le_bytes());
    let digest = hasher.finalize();
    let encoded = hex::encode(digest);
    encoded.chars().take(16).collect()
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

#[derive(Debug, Clone, Default)]
pub struct PlatformLayoutsExtras {
    pub p_swap_by_hub_cat: Option<HashMap<String, HashMap<String, f64>>>,
    pub hub_islands: Option<BTreeMap<String, BTreeMap<String, String>>>,
    pub kopfbahnhof_keys: Option<HashSet<String>>,
}

pub(crate) fn compile_platform_layouts(
    config: &PlatformLayoutsConfig,
    extras: &PlatformLayoutsExtras,
) -> PlatformLayoutIndex {
    let mut cfg = config.clone();
    if let Some(islands) = &extras.hub_islands {
        for st in &mut cfg.stations {
            let hk = st
                .hub_key
                .as_deref()
                .map(normalize_hub_name)
                .unwrap_or_else(|| normalize_hub_name(&st.name));
            if let Some(track_map) = islands.get(&hk) {
                for tr in &mut st.tracks {
                    if tr.island_group.is_none() {
                        let tb = normalize_platform_base(&tr.track);
                        if let Some(ig) = track_map.get(&tb) {
                            tr.island_group = Some(ig.clone());
                        }
                    }
                }
            }
        }
    }
    let mut idx = PlatformLayoutIndex::compile(cfg);
    if let Some(p_swap) = &extras.p_swap_by_hub_cat {
        idx = idx.with_p_swap(p_swap.clone());
    }
    if let Some(keys) = &extras.kopfbahnhof_keys {
        idx = idx.with_kopfbahnhof_keys(keys.clone());
    }
    idx
}

/// Consistent clone of all three inner `Arc`s (plus compiled hub transfers,
/// platform layouts, precomputed `JourneyUidV2` indices, and precomputed overlay counts)
/// taken at request entry.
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
    pub platform_layouts: Option<Arc<PlatformLayoutIndex>>,
    pub trip_juids: Arc<Vec<Option<JourneyUidV2>>>,
    pub trips_by_juid: Arc<HashMap<JourneyUidV2, Vec<TripIdx>>>,
    pub corridor_cache: Arc<CorridorCache>,
    pub cancelled_trips: u64,
    pub generations: Generations,
}

/// See module docs.
pub struct World {
    timetable: ArcSwapOption<Timetable>,
    /// Latest GTFS-RT base overlay (open license only).
    rt_base_overlay: ArcSwap<RtOverlay>,
    /// Latest optional SIRI-ET overlay (open license only).
    rt_siri_overlay: ArcSwapOption<OpenPayload<RtOverlay>>,
    /// Merged open-only overlay (`rt_base_overlay` + optional `rt_siri_overlay`).
    /// Guaranteed free of `commercial_gated` data for ML/WAL/scoring consumers.
    open_base_overlay: ArcSwap<RtOverlay>,
    /// Optional commercial-gated overlay (e.g. DB OpenBoards), never unwrapped
    /// outside private `publish_gated_overlay` retention and only borrowed via
    /// [`GatedPayload::inner`] during serving merge.
    gated_overlay: ArcSwapOption<GatedPayload<RtOverlay>>,
    /// Served overlay bundle (open base merged with gated primary per `rt_merge_mode`).
    overlay_bundle: ArcSwap<OverlayBundle>,
    rt_history_base: Mutex<HashMap<TripIdx, (EpochSec, TripRt)>>,
    rt_history_siri: Mutex<HashMap<TripIdx, (EpochSec, TripRt)>>,
    rt_history_gated: Mutex<HashMap<TripIdx, (EpochSec, TripRt)>>,
    rt_history_gated_skips: Mutex<DirSkipHistory>,
    forecast: Arc<ArcSwap<ForecastSnapshot>>,
    hub_transfers: ArcSwapOption<CompiledHubTransfers>,
    platform_layouts: ArcSwapOption<PlatformLayoutIndex>,
    platform_layouts_config: RwLock<Option<PlatformLayoutsConfig>>,
    platform_layouts_extras: RwLock<PlatformLayoutsExtras>,
    coupling_index: ArcSwap<TimetableCouplingIndex>,
    station_index: ArcSwapOption<StationSearchIndex>,
    static_corridors: ArcSwap<StaticCorridorPair>,
    horizon: ArcSwapOption<crate::horizon::HorizonStore>,
    horizon_loading: AtomicBool,
    horizon_reload_pending: AtomicBool,
    horizon_stamp: RwLock<Option<(std::path::PathBuf, u64, u64, u32)>>,
    trip_juids: ArcSwap<Vec<Option<JourneyUidV2>>>,
    trips_by_juid: ArcSwap<HashMap<JourneyUidV2, Vec<TripIdx>>>,
    health: ArcSwap<HealthCounters>,
    lane_health: Mutex<LaneHealthState>,
    rt_freeze_threshold_sec: i64,
    rt_merge_mode: AtomicU8,
    rt_openboards_enabled: AtomicBool,
    rt_siri_configured: AtomicBool,
    rt_openboards_feed_id: RwLock<String>,
    rt_siri_feed_id: RwLock<Option<String>>,
    swap_epoch: AtomicU64,
    swap_lock: Mutex<()>,
    snapshot_busy_total: AtomicU64,
    tt_generation: AtomicU64,
    horizon_generation: AtomicU64,
    overlay_generation: AtomicU64,
    forecast_generation: AtomicU64,
    calib_wal_offset: AtomicU64,
    health_rev: AtomicU64,
    rt_changed_ts: AtomicI64,
    boot_id: String,
    model_checksum_failed: AtomicBool,
    inference_failed: AtomicBool,
    far_tier_ready: AtomicBool,
    observability: RuntimeObservability,
    rt_sources: RtSourcesObservability,
    event_hook: RwLock<Option<Arc<dyn Fn() + Send + Sync>>>,
    bottlenecks_cache: Mutex<BottlenecksMemoCache>,
    future_forecasts: Mutex<crate::forecast::FutureForecastCache>,
    future_score_lock: Mutex<()>,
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
        let empty_open = Arc::new(RtOverlay::empty());
        Self {
            timetable: ArcSwapOption::from(None),
            rt_base_overlay: ArcSwap::from(Arc::clone(&empty_open)),
            rt_siri_overlay: ArcSwapOption::from(None),
            open_base_overlay: ArcSwap::from(empty_open),
            gated_overlay: ArcSwapOption::from(None),
            overlay_bundle: ArcSwap::from_pointee(OverlayBundle::empty(0)),
            rt_history_base: Mutex::new(HashMap::new()),
            rt_history_siri: Mutex::new(HashMap::new()),
            rt_history_gated: Mutex::new(HashMap::new()),
            rt_history_gated_skips: Mutex::new(HashMap::new()),
            forecast: Arc::new(ArcSwap::from_pointee(ForecastSnapshot::none(0, now))),
            hub_transfers: ArcSwapOption::from(None),
            platform_layouts: ArcSwapOption::from(None),
            platform_layouts_config: RwLock::new(None),
            platform_layouts_extras: RwLock::new(PlatformLayoutsExtras::default()),
            coupling_index: ArcSwap::from_pointee(TimetableCouplingIndex::default()),
            station_index: ArcSwapOption::from(None),
            static_corridors: ArcSwap::from_pointee(StaticCorridorPair::default()),
            horizon: ArcSwapOption::from(None),
            horizon_loading: AtomicBool::new(false),
            horizon_reload_pending: AtomicBool::new(false),
            horizon_stamp: RwLock::new(None),
            trip_juids: ArcSwap::from_pointee(Vec::new()),
            trips_by_juid: ArcSwap::from_pointee(HashMap::new()),
            health: ArcSwap::from_pointee(HealthCounters::new(rt_freeze_threshold_sec)),
            lane_health: Mutex::new(LaneHealthState::default()),
            rt_freeze_threshold_sec,
            rt_merge_mode: AtomicU8::new(RtMergeMode::Layered.to_code()),
            rt_openboards_enabled: AtomicBool::new(false),
            rt_siri_configured: AtomicBool::new(false),
            rt_openboards_feed_id: RwLock::new(DEFAULT_RT_OPENBOARDS_FEED_ID.to_string()),
            rt_siri_feed_id: RwLock::new(None),
            swap_epoch: AtomicU64::new(0),
            swap_lock: Mutex::new(()),
            snapshot_busy_total: AtomicU64::new(0),
            tt_generation: AtomicU64::new(0),
            horizon_generation: AtomicU64::new(0),
            overlay_generation: AtomicU64::new(0),
            forecast_generation: AtomicU64::new(0),
            calib_wal_offset: AtomicU64::new(0),
            health_rev: AtomicU64::new(0),
            rt_changed_ts: AtomicI64::new(0),
            boot_id: generate_boot_id(),
            model_checksum_failed: AtomicBool::new(false),
            inference_failed: AtomicBool::new(false),
            far_tier_ready: AtomicBool::new(true),
            observability: RuntimeObservability::default(),
            rt_sources: RtSourcesObservability::default(),
            event_hook: RwLock::new(None),
            bottlenecks_cache: Mutex::new(BottlenecksMemoCache::default()),
            future_forecasts: Mutex::new(crate::forecast::FutureForecastCache::default()),
            future_score_lock: Mutex::new(()),
        }
    }

    /// Unique identifier generated once per `World` instance (flushes client caches on restart).
    pub fn boot_id(&self) -> &str {
        &self.boot_id
    }

    pub(crate) fn future_forecasts(&self) -> &Mutex<crate::forecast::FutureForecastCache> {
        &self.future_forecasts
    }

    pub(crate) fn future_score_lock(&self) -> &Mutex<()> {
        &self.future_score_lock
    }

    pub fn health_rev(&self) -> u64 {
        self.health_rev.load(Ordering::Acquire)
    }

    pub fn bump_health_rev(&self) -> u64 {
        let rev = self.health_rev.fetch_add(1, Ordering::AcqRel) + 1;
        self.notify_event();
        rev
    }

    pub fn rt_changed_ts(&self) -> i64 {
        self.rt_changed_ts.load(Ordering::Acquire)
    }

    pub fn horizon(&self) -> Option<Arc<crate::horizon::HorizonStore>> {
        self.horizon.load_full()
    }

    pub fn next_horizon_generation(&self) -> u64 {
        self.horizon_generation.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn try_begin_horizon_load(&self) -> bool {
        self.horizon_loading
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    pub fn finish_horizon_load(&self) {
        self.horizon_loading.store(false, Ordering::Release);
    }

    pub fn request_horizon_reload_pending(&self) {
        self.horizon_reload_pending.store(true, Ordering::Release);
    }

    pub fn take_horizon_reload_pending(&self) -> bool {
        self.horizon_reload_pending.swap(false, Ordering::AcqRel)
    }

    pub fn horizon_stamp(&self) -> Option<(std::path::PathBuf, u64, u64, u32)> {
        self.horizon_stamp
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn set_horizon_stamp(&self, stamp: Option<(std::path::PathBuf, u64, u64, u32)>) {
        *self
            .horizon_stamp
            .write()
            .unwrap_or_else(PoisonError::into_inner) = stamp;
    }

    pub fn set_horizon(&self, store: Arc<crate::horizon::HorizonStore>) {
        self.horizon.store(Some(store));
        self.health_rev.fetch_add(1, Ordering::AcqRel);
        self.notify_event();
    }

    pub fn clear_horizon(&self) {
        self.horizon.store(None);
        self.health_rev.fetch_add(1, Ordering::AcqRel);
        self.notify_event();
    }

    pub fn current_tt_generation(&self) -> u64 {
        self.tt_generation.load(Ordering::Acquire)
    }

    pub fn current_overlay_generation(&self) -> u64 {
        self.overlay_bundle.load().overlay.generation
    }

    pub fn current_forecast_generation(&self) -> u64 {
        self.forecast.load().generation
    }

    pub fn set_event_hook(&self, hook: Arc<dyn Fn() + Send + Sync>) {
        *self
            .event_hook
            .write()
            .unwrap_or_else(PoisonError::into_inner) = Some(hook);
    }

    pub fn notify_event(&self) {
        let hook = self
            .event_hook
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        if let Some(h) = hook {
            h();
        }
    }

    pub fn get_bottlenecks_cached(
        &self,
        key: &BottlenecksCacheKey,
    ) -> Option<(Arc<str>, Arc<str>)> {
        let guard = self
            .bottlenecks_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard
            .entries
            .iter()
            .find(|(k, _, _)| k == key)
            .map(|(_, json, etag)| (Arc::clone(json), Arc::clone(etag)))
    }

    pub fn put_bottlenecks_cached(&self, key: BottlenecksCacheKey, json: Arc<str>, etag: Arc<str>) {
        let mut guard = self
            .bottlenecks_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard
            .entries
            .retain(|(k, _, _)| k.tt_gen == key.tt_gen && k.overlay_gen == key.overlay_gen);
        if let Some(pos) = guard.entries.iter().position(|(k, _, _)| k == &key) {
            guard.entries.remove(pos);
        } else if guard.entries.len() >= BOTTLENECKS_CACHE_CAP {
            guard.entries.remove(0);
        }
        guard.entries.push((key, json, etag));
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

    /// Returns the open-only merged overlay (`gtfs_rt` + optional `siri`),
    /// guaranteed free of `commercial_gated` data for ML/WAL/scoring consumers.
    pub fn open_overlay(&self) -> Arc<RtOverlay> {
        self.open_base_overlay.load_full()
    }

    pub fn rt_merge_mode(&self) -> RtMergeMode {
        RtMergeMode::from_code(self.rt_merge_mode.load(Ordering::Acquire))
    }

    /// Updates the multi-source RT merge mode and rebuilds the served overlay.
    pub fn set_rt_merge_mode(&self, mode: RtMergeMode) {
        let changed = {
            let _guard = self
                .swap_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let prev = self.rt_merge_mode.swap(mode.to_code(), Ordering::AcqRel);
            if prev != mode.to_code() {
                let next_gen = self.next_overlay_generation();
                self.rebuild_served_overlay_locked(next_gen, None);
                self.health_rev.fetch_add(1, Ordering::AcqRel);
                true
            } else {
                false
            }
        };
        if changed {
            self.notify_event();
        }
    }

    pub fn rt_openboards_enabled(&self) -> bool {
        self.rt_openboards_enabled.load(Ordering::Acquire)
    }

    pub fn set_rt_openboards_enabled(&self, enabled: bool) {
        self.rt_openboards_enabled.store(enabled, Ordering::Release);
    }

    pub fn rt_openboards_feed_id(&self) -> String {
        self.rt_openboards_feed_id
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn set_rt_openboards_feed_id(&self, feed_id: impl Into<String>) {
        *self
            .rt_openboards_feed_id
            .write()
            .unwrap_or_else(PoisonError::into_inner) = feed_id.into();
    }

    pub fn rt_siri_configured(&self) -> bool {
        self.rt_siri_configured.load(Ordering::Acquire)
    }

    pub fn set_rt_siri_configured(&self, configured: bool) {
        self.rt_siri_configured.store(configured, Ordering::Release);
    }

    pub fn rt_siri_feed_id(&self) -> Option<String> {
        self.rt_siri_feed_id
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn record_openboards_request(&self) {
        self.rt_sources
            .openboards_requests
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_openboards_error(&self) {
        self.rt_sources
            .openboards_errors
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_openboards_429(&self) {
        self.rt_sources
            .openboards_429s
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_openboards_truncation(&self) {
        self.rt_sources
            .openboards_truncations
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn set_openboards_circuit_open(&self, open: bool) {
        let changed = {
            let _guard = self
                .swap_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let prev = self
                .rt_sources
                .openboards_circuit_open
                .swap(open, Ordering::Release);
            if prev != open {
                let next_gen = self.next_overlay_generation();
                self.rebuild_served_overlay_locked(next_gen, None);
                self.health_rev.fetch_add(1, Ordering::AcqRel);
                true
            } else {
                false
            }
        };
        if changed {
            self.notify_event();
        }
    }

    pub fn set_openboards_stats(
        &self,
        matched_trips: u64,
        platform_swaps: u64,
        cancels: u64,
        poll_duration_ms: u64,
        last_success_ts: i64,
    ) {
        self.rt_sources
            .openboards_matched_trips
            .store(matched_trips, Ordering::Release);
        self.rt_sources
            .openboards_platform_swaps
            .store(platform_swaps, Ordering::Release);
        self.rt_sources
            .openboards_cancels
            .store(cancels, Ordering::Release);
        self.rt_sources
            .openboards_poll_duration_ms
            .store(poll_duration_ms, Ordering::Release);
        if last_success_ts > 0 {
            self.rt_sources
                .openboards_last_success_ts
                .store(last_success_ts, Ordering::Release);
        }
    }

    pub fn record_siri_request(&self) {
        self.rt_sources
            .siri_requests
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_siri_error(&self) {
        self.rt_sources.siri_errors.fetch_add(1, Ordering::Relaxed);
    }

    pub fn set_siri_degraded(&self, degraded: bool) {
        let prev = self
            .rt_sources
            .siri_degraded
            .swap(degraded, Ordering::Release);
        if prev != degraded {
            self.health_rev.fetch_add(1, Ordering::AcqRel);
            self.notify_event();
        }
    }

    pub fn set_siri_stats(&self, matched_trips: u64, last_success_ts: i64) {
        self.rt_sources
            .siri_matched_trips
            .store(matched_trips, Ordering::Release);
        if last_success_ts > 0 {
            self.rt_sources
                .siri_last_success_ts
                .store(last_success_ts, Ordering::Release);
        }
    }

    pub fn rt_fallback_active(&self) -> bool {
        self.rt_sources.fallback_active.load(Ordering::Acquire)
    }

    pub fn rt_commercial_gated_active(&self) -> bool {
        self.rt_sources
            .commercial_gated_active
            .load(Ordering::Acquire)
    }

    pub fn rt_sources_snapshot(&self) -> RtSourcesObservabilitySnapshot {
        RtSourcesObservabilitySnapshot {
            openboards_requests: self.rt_sources.openboards_requests.load(Ordering::Relaxed),
            openboards_errors: self.rt_sources.openboards_errors.load(Ordering::Relaxed),
            openboards_429s: self.rt_sources.openboards_429s.load(Ordering::Relaxed),
            openboards_truncations: self
                .rt_sources
                .openboards_truncations
                .load(Ordering::Relaxed),
            openboards_circuit_open: self
                .rt_sources
                .openboards_circuit_open
                .load(Ordering::Acquire),
            openboards_matched_trips: self
                .rt_sources
                .openboards_matched_trips
                .load(Ordering::Acquire),
            openboards_platform_swaps: self
                .rt_sources
                .openboards_platform_swaps
                .load(Ordering::Acquire),
            openboards_cancels: self.rt_sources.openboards_cancels.load(Ordering::Acquire),
            openboards_poll_duration_ms: self
                .rt_sources
                .openboards_poll_duration_ms
                .load(Ordering::Acquire),
            openboards_last_success_ts: self
                .rt_sources
                .openboards_last_success_ts
                .load(Ordering::Acquire),
            siri_requests: self.rt_sources.siri_requests.load(Ordering::Relaxed),
            siri_errors: self.rt_sources.siri_errors.load(Ordering::Relaxed),
            siri_degraded: self.rt_sources.siri_degraded.load(Ordering::Acquire),
            siri_matched_trips: self.rt_sources.siri_matched_trips.load(Ordering::Acquire),
            siri_last_success_ts: self.rt_sources.siri_last_success_ts.load(Ordering::Acquire),
            fallback_active: self.rt_sources.fallback_active.load(Ordering::Acquire),
            commercial_gated_active: self
                .rt_sources
                .commercial_gated_active
                .load(Ordering::Acquire),
        }
    }

    pub fn calib_wal_offset(&self) -> u64 {
        self.calib_wal_offset.load(Ordering::Acquire)
    }

    pub fn set_calib_wal_offset(&self, offset: u64) {
        let prev = self.calib_wal_offset.swap(offset, Ordering::Release);
        if prev != offset {
            self.notify_event();
        }
    }

    pub fn epoch(&self) -> u64 {
        self.swap_epoch.load(Ordering::SeqCst)
    }

    pub fn snapshot_busy_total(&self) -> u64 {
        self.snapshot_busy_total.load(Ordering::Relaxed)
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
        let prev = self.inference_failed.swap(failed, Ordering::Release);
        if prev != failed {
            self.health_rev.fetch_add(1, Ordering::AcqRel);
            self.notify_event();
        }
    }

    pub fn static_gtfs_loaded_ts(&self) -> i64 {
        self.observability.static_gtfs_meta.load().loaded_ts
    }

    pub fn set_static_gtfs_loaded_ts(&self, ts: i64) {
        self.observability.static_gtfs_meta.rcu(|cur| {
            let mut next = (**cur).clone();
            next.loaded_ts = ts;
            Arc::new(next)
        });
    }

    pub fn static_gtfs_days_remaining(&self) -> i64 {
        self.observability.static_gtfs_meta.load().days_remaining
    }

    pub fn set_static_gtfs_days_remaining(&self, days: i64) {
        self.observability.static_gtfs_meta.rcu(|cur| {
            let mut next = (**cur).clone();
            next.days_remaining = days;
            Arc::new(next)
        });
    }

    pub fn static_gtfs_date_bounds(&self) -> (Option<String>, Option<String>) {
        let meta = self.observability.static_gtfs_meta.load();
        (meta.min_date.clone(), meta.max_date.clone())
    }

    pub fn set_static_gtfs_date_bounds(&self, min_date: Option<String>, max_date: Option<String>) {
        self.observability.static_gtfs_meta.rcu(|cur| {
            let mut next = (**cur).clone();
            next.min_date = min_date.clone();
            next.max_date = max_date.clone();
            Arc::new(next)
        });
    }

    pub fn loaded_service_dates(&self) -> Vec<String> {
        self.observability.static_gtfs_meta.load().dates.clone()
    }

    pub fn set_loaded_service_dates(&self, dates: Vec<String>) {
        self.observability.static_gtfs_meta.rcu(|cur| {
            let mut next = (**cur).clone();
            next.dates = dates.clone();
            Arc::new(next)
        });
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
        self.observability
            .static_gtfs_meta
            .store(Arc::new(StaticGtfsLoadMeta {
                loaded_ts,
                dates,
                min_date,
                max_date,
                days_remaining,
            }));
    }

    pub fn set_transfer_times(&self, config: TransferTimesConfig) {
        let _guard = self
            .swap_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let hubs = config.hub_count() as u64;
        let rules = config.to_hub_transfer_rules();
        let new_cfg = Arc::new(config);
        let tt_opt = self.timetable.load_full();
        let compiled = tt_opt.as_ref().map(|tt| Arc::new(rules.compile_for(tt)));
        let couplings = self.coupling_index.load_full();
        let new_corridors = Arc::new(
            tt_opt
                .as_ref()
                .map(|tt| StaticCorridorPair::build(tt, compiled.as_deref(), &couplings))
                .unwrap_or_default(),
        );
        let cur_bundle = self.overlay_bundle.load_full();
        let new_bundle = Arc::new(OverlayBundle {
            overlay: Arc::clone(&cur_bundle.overlay),
            extra_routes: Arc::clone(&cur_bundle.extra_routes),
            route_max_pos_delay: Arc::clone(&cur_bundle.route_max_pos_delay),
            route_max_neg_delay: Arc::clone(&cur_bundle.route_max_neg_delay),
            cancelled_trips: cur_bundle.cancelled_trips,
            skipped_stop_events: cur_bundle.skipped_stop_events,
            trips_with_skipped_stops: cur_bundle.trips_with_skipped_stops,
            corridor_cache: Arc::new(CorridorCache::default()),
        });

        self.swap_epoch.fetch_add(1, Ordering::SeqCst); // odd: swap in flight
        let old_cfg = self
            .observability
            .transfer_times
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .replace(new_cfg);
        self.observability
            .transfer_times_loaded_hubs
            .store(hubs, Ordering::Release);
        let old_hubs = self.hub_transfers.swap(compiled);
        let old_corridors = self.static_corridors.swap(new_corridors);
        let old_bundle = self.overlay_bundle.swap(new_bundle);
        let horizon_opt = self.horizon.load_full();
        let displaced_horizon = horizon_opt.as_ref().map(|h| h.invalidate_cache_deferred());
        self.swap_epoch.fetch_add(1, Ordering::SeqCst); // even: stable

        drop(_guard);
        drop((
            old_cfg,
            old_hubs,
            old_corridors,
            old_bundle,
            tt_opt,
            couplings,
            cur_bundle,
            horizon_opt,
            displaced_horizon,
        ));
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

    pub fn set_platform_layouts(&self, config: PlatformLayoutsConfig) {
        let _guard = self
            .swap_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let extras = self
            .platform_layouts_extras
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let compiled = Arc::new(compile_platform_layouts(&config, &extras));

        self.swap_epoch.fetch_add(1, Ordering::SeqCst); // odd: swap in flight
        let old_cfg = self
            .platform_layouts_config
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .replace(config);
        let old_layouts = self.platform_layouts.swap(Some(compiled));
        let horizon_opt = self.horizon.load_full();
        let displaced_horizon = horizon_opt.as_ref().map(|h| h.invalidate_cache_deferred());
        self.swap_epoch.fetch_add(1, Ordering::SeqCst); // even: stable

        drop(_guard);
        drop((old_cfg, old_layouts, extras, horizon_opt, displaced_horizon));
    }

    pub fn set_platform_layouts_with_extras(
        &self,
        config: PlatformLayoutsConfig,
        extras: PlatformLayoutsExtras,
    ) {
        let _guard = self
            .swap_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let compiled = Arc::new(compile_platform_layouts(&config, &extras));

        self.swap_epoch.fetch_add(1, Ordering::SeqCst); // odd: swap in flight
        let old_extras = std::mem::replace(
            &mut *self
                .platform_layouts_extras
                .write()
                .unwrap_or_else(PoisonError::into_inner),
            extras,
        );
        let old_cfg = self
            .platform_layouts_config
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .replace(config);
        let old_layouts = self.platform_layouts.swap(Some(compiled));
        let horizon_opt = self.horizon.load_full();
        let displaced_horizon = horizon_opt.as_ref().map(|h| h.invalidate_cache_deferred());
        self.swap_epoch.fetch_add(1, Ordering::SeqCst); // even: stable

        drop(_guard);
        drop((
            old_extras,
            old_cfg,
            old_layouts,
            horizon_opt,
            displaced_horizon,
        ));
    }

    pub fn platform_layouts(&self) -> Option<Arc<PlatformLayoutIndex>> {
        self.platform_layouts.load_full()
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
        let gtfs = self.observability.static_gtfs_meta.load();
        let loaded_ts = gtfs.loaded_ts;
        let static_gtfs_age_sec = (loaded_ts > 0).then(|| now.get().saturating_sub(loaded_ts));
        RuntimeObservabilitySnapshot {
            static_gtfs_loaded_ts: loaded_ts,
            static_gtfs_age_sec,
            static_gtfs_days_remaining: gtfs.days_remaining,
            static_gtfs_min_date: gtfs.min_date.clone(),
            static_gtfs_max_date: gtfs.max_date.clone(),
            loaded_service_dates: gtfs.dates.clone(),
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
        let prev_inf = self.inference_failed.swap(false, Ordering::Release);
        self.forecast.store(Arc::new(snapshot));
        if prev_inf {
            self.health_rev.fetch_add(1, Ordering::AcqRel);
        }
        self.notify_event();
    }

    /// True once the initial far-tier inference pass has completed (or when
    /// far-tier inference is not enabled). Defaults to `true` so standalone
    /// `rtr-serve` deployments and tests never report spurious warming.
    pub fn far_tier_ready(&self) -> bool {
        self.far_tier_ready.load(Ordering::Acquire)
    }

    /// Updates whether the initial far-tier inference pass has completed.
    pub fn set_far_tier_ready(&self, ready: bool) {
        let prev = self.far_tier_ready.swap(ready, Ordering::Release);
        if prev != ready {
            self.health_rev.fetch_add(1, Ordering::AcqRel);
            self.notify_event();
        }
    }

    /// Atomically (w.r.t. [`Self::snapshot`]) installs a new timetable together
    /// with optional updated `transfer_times`, `platform_layouts`, and static
    /// GTFS observability metadata, a fresh empty overlay, and reset health
    /// counters. Returns the new timetable generation.
    ///
    /// All derived indices and replacement `Arc`s are compiled **before** flipping
    /// `swap_epoch` odd, and all displaced `Arc`/history allocations are dropped
    /// **after** flipping even and releasing `swap_lock`.
    pub fn install_timetable_with_bundle(
        &self,
        tt: Arc<Timetable>,
        transfer_times: Option<TransferTimesConfig>,
        platform_layouts: Option<(PlatformLayoutsConfig, PlatformLayoutsExtras)>,
        static_gtfs_meta: Option<StaticGtfsLoadMeta>,
    ) -> u64 {
        let _guard = self
            .swap_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let invalidate_horizon = transfer_times.is_some() || platform_layouts.is_some();

        let (new_transfer_times, new_transfer_hubs, compiled_hubs) = match transfer_times {
            Some(cfg) => {
                let hubs = cfg.hub_count() as u64;
                let compiled = Arc::new(cfg.to_hub_transfer_rules().compile_for(&tt));
                (Some(Arc::new(cfg)), hubs, Some(compiled))
            }
            None => {
                let compiled = self
                    .transfer_times()
                    .map(|cfg| Arc::new(cfg.to_hub_transfer_rules().compile_for(&tt)));
                (None, 0, compiled)
            }
        };
        let (new_platform_layouts, compiled_layouts) = match platform_layouts {
            Some((cfg, extras)) => {
                let compiled = Arc::new(compile_platform_layouts(&cfg, &extras));
                (Some((cfg, extras)), Some(compiled))
            }
            None => {
                let cfg_opt = self
                    .platform_layouts_config
                    .read()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone();
                let extras = self
                    .platform_layouts_extras
                    .read()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone();
                let compiled = cfg_opt.map(|cfg| Arc::new(compile_platform_layouts(&cfg, &extras)));
                (None, compiled)
            }
        };
        let couplings = Arc::new(TimetableCouplingIndex::build(&tt));
        let station_idx = Arc::new(StationSearchIndex::build(&tt));
        let corridors = Arc::new(StaticCorridorPair::build(
            &tt,
            compiled_hubs.as_deref(),
            &couplings,
        ));
        let (juids, by_juid) = build_trip_juids_and_map(&tt);
        let juids = Arc::new(juids);
        let by_juid = Arc::new(by_juid);
        let ov_gen = self.next_overlay_generation();
        let mut empty_open = RtOverlay::empty();
        empty_open.generation = ov_gen;
        let empty_open = Arc::new(empty_open);
        let empty_open_base = Arc::clone(&empty_open);
        let new_bundle = Arc::new(OverlayBundle::empty(ov_gen));
        let new_health = Arc::new(HealthCounters::new(self.rt_freeze_threshold_sec));

        self.swap_epoch.fetch_add(1, Ordering::SeqCst); // odd: swap in flight
        let generation = self.tt_generation.fetch_add(1, Ordering::SeqCst) + 1;
        let old_tt_cfg = if let Some(cfg_arc) = new_transfer_times {
            let prev = self
                .observability
                .transfer_times
                .write()
                .unwrap_or_else(PoisonError::into_inner)
                .replace(cfg_arc);
            self.observability
                .transfer_times_loaded_hubs
                .store(new_transfer_hubs, Ordering::Release);
            prev
        } else {
            None
        };
        let (old_pl_cfg, old_pl_extras) = if let Some((pl_cfg, pl_extras)) = new_platform_layouts {
            let prev_extras = std::mem::replace(
                &mut *self
                    .platform_layouts_extras
                    .write()
                    .unwrap_or_else(PoisonError::into_inner),
                pl_extras,
            );
            let prev_cfg = self
                .platform_layouts_config
                .write()
                .unwrap_or_else(PoisonError::into_inner)
                .replace(pl_cfg);
            (prev_cfg, Some(prev_extras))
        } else {
            (None, None)
        };
        let old_gtfs_meta =
            static_gtfs_meta.map(|meta| self.observability.static_gtfs_meta.swap(Arc::new(meta)));
        let old_hubs = self.hub_transfers.swap(compiled_hubs);
        let old_layouts = if compiled_layouts.is_some() {
            self.platform_layouts.swap(compiled_layouts)
        } else {
            None
        };
        let old_couplings = self.coupling_index.swap(couplings);
        let old_station_idx = self.station_index.swap(Some(station_idx));
        let old_corridors = self.static_corridors.swap(corridors);
        let old_juids = self.trip_juids.swap(juids);
        let old_by_juid = self.trips_by_juid.swap(by_juid);
        let old_tt = self.timetable.swap(Some(tt));
        let old_rt_base = self.rt_base_overlay.swap(empty_open_base);
        let old_rt_siri = self.rt_siri_overlay.swap(None);
        let old_open_base = self.open_base_overlay.swap(empty_open);
        let old_gated = self.gated_overlay.swap(None);
        let old_bundle = self.overlay_bundle.swap(new_bundle);
        let old_health = self.health.swap(new_health);
        let old_hist_base = std::mem::take(
            &mut *self
                .rt_history_base
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        let old_hist_siri = std::mem::take(
            &mut *self
                .rt_history_siri
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        let old_hist_gated = std::mem::take(
            &mut *self
                .rt_history_gated
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        let old_hist_skips = std::mem::take(
            &mut *self
                .rt_history_gated_skips
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        let old_lane_health = std::mem::take(
            &mut *self
                .lane_health
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        self.rt_sources
            .fallback_active
            .store(false, Ordering::Release);
        self.rt_sources
            .commercial_gated_active
            .store(false, Ordering::Release);
        let horizon_opt = if invalidate_horizon {
            self.horizon.load_full()
        } else {
            None
        };
        let displaced_horizon = horizon_opt.as_ref().map(|h| h.invalidate_cache_deferred());
        self.swap_epoch.fetch_add(1, Ordering::SeqCst); // even: stable

        self.health_rev.fetch_add(1, Ordering::AcqRel);
        drop(_guard);
        drop((
            old_tt_cfg,
            old_pl_cfg,
            old_pl_extras,
            old_gtfs_meta,
            old_hubs,
            old_layouts,
            old_couplings,
            old_station_idx,
            old_corridors,
            old_juids,
            old_by_juid,
            old_tt,
            old_rt_base,
            old_rt_siri,
            old_open_base,
            old_gated,
            old_bundle,
            old_health,
            old_hist_base,
            old_hist_siri,
            old_hist_gated,
            old_hist_skips,
            old_lane_health,
            horizon_opt,
            displaced_horizon,
        ));
        self.notify_event();
        generation
    }

    /// Atomically (w.r.t. [`Self::snapshot`]) installs a new timetable together
    /// with optional updated `transfer_times` and `platform_layouts` configs, a
    /// fresh empty overlay, and reset health counters. Returns the new timetable
    /// generation.
    pub fn install_timetable_with_configs(
        &self,
        tt: Arc<Timetable>,
        transfer_times: Option<TransferTimesConfig>,
        platform_layouts: Option<(PlatformLayoutsConfig, PlatformLayoutsExtras)>,
    ) -> u64 {
        self.install_timetable_with_bundle(tt, transfer_times, platform_layouts, None)
    }

    /// Atomically (w.r.t. [`Self::snapshot`]) installs a new timetable together
    /// with a fresh empty overlay and reset health counters. Returns the new
    /// timetable generation.
    pub fn install_timetable(&self, tt: Arc<Timetable>) -> u64 {
        self.install_timetable_with_configs(tt, None, None)
    }

    /// Guarantees strictly monotonically increasing overlay generation ids
    /// across concurrent lane publishes while preserving `refresh.rs`'s exact
    /// pre-allocated generation when uncontested.
    ///
    /// Caller MUST hold `self.swap_lock`.
    fn monotonic_overlay_gen_locked(&self, incoming_gen: u64) -> u64 {
        let cur = self.overlay_bundle.load().overlay.generation;
        if incoming_gen > cur {
            self.overlay_generation
                .fetch_max(incoming_gen, Ordering::SeqCst);
            incoming_gen
        } else {
            let next = self.next_overlay_generation();
            if next > cur {
                next
            } else {
                let bumped = cur.saturating_add(1);
                self.overlay_generation.fetch_max(bumped, Ordering::SeqCst);
                bumped
            }
        }
    }

    /// Rebuilds the unified `HealthCounters` by merging feeds across all active
    /// lanes without clobbering sibling feeds, and recomputes
    /// `active_delayed_trips` / `cumulative_delayed_today` against the merged
    /// served overlay in multi-lane mode.
    ///
    /// Caller MUST hold `self.swap_lock`.
    fn rebuild_health_locked(&self, tt_opt: Option<&Timetable>, served: &RtOverlay) {
        let lanes = self
            .lane_health
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let siri_fid = self.rt_siri_feed_id();
        let ob_fid = self.rt_openboards_feed_id();
        let mut excluded: HashSet<&str> = HashSet::new();
        if lanes.siri_seen_in_own_lane
            && lanes.siri.is_none()
            && let Some(ref sid) = siri_fid
        {
            excluded.insert(sid.as_str());
        }
        if lanes.gated_seen_in_own_lane && lanes.gated.is_none() {
            excluded.insert(ob_fid.as_str());
        }

        let multi_lane = lanes.siri.is_some() || lanes.gated.is_some();
        let mut merged = if !multi_lane && excluded.is_empty() {
            lanes
                .base
                .clone()
                .unwrap_or_else(|| HealthCounters::new(self.rt_freeze_threshold_sec))
        } else if let Some(ref base) = lanes.base {
            let base_has_excluded = !excluded.is_empty()
                && base
                    .snapshot(EpochSec::new(0))
                    .feeds
                    .iter()
                    .any(|f| excluded.contains(f.feed_id.as_str()));
            if base_has_excluded {
                let mut fresh = HealthCounters::new(self.rt_freeze_threshold_sec);
                copy_lane_feeds(&mut fresh, base, &excluded);
                fresh
            } else {
                base.clone()
            }
        } else if let Some(ref siri) = lanes.siri {
            siri.clone()
        } else if let Some(ref gated) = lanes.gated {
            gated.clone()
        } else {
            HealthCounters::new(self.rt_freeze_threshold_sec)
        };

        let empty_excl: HashSet<&str> = HashSet::new();
        if let Some(ref siri) = lanes.siri {
            copy_lane_feeds(&mut merged, siri, &empty_excl);
        }
        if let Some(ref gated) = lanes.gated {
            copy_lane_feeds(&mut merged, gated, &empty_excl);
        }
        if multi_lane && let Some(tt) = tt_opt {
            let max_fetched = merged
                .snapshot(EpochSec::new(0))
                .feeds
                .iter()
                .map(|f| f.last_fetched_ts)
                .max()
                .unwrap_or_else(|| overlay_ref_ts(served));
            if max_fetched.get() > 0 {
                merged.update_from_overlay(tt, served, max_fetched);
            }
        }
        self.health.store(Arc::new(merged));
    }

    /// Rebuilds `open_base_overlay` (GTFS-RT + optional SIRI, open-only) and
    /// the served `overlay_bundle` (applying `gated_overlay` per `rt_merge_mode`).
    ///
    /// Caller MUST hold `self.swap_lock`.
    fn rebuild_served_overlay_locked(
        &self,
        served_gen: u64,
        single_feed_fresh_cancelled: Option<u64>,
    ) {
        let tt_opt = self.timetable.load_full();
        let base = self.rt_base_overlay.load_full();
        let siri = self.rt_siri_overlay.load_full();
        let gated = self.gated_overlay.load_full();
        let mode = self.rt_merge_mode();

        // 1. Build strictly open-only base overlay (never commercial_gated).
        let open_base: Arc<RtOverlay> = match (&tt_opt, &siri) {
            (Some(tt), Some(siri_payload)) => {
                let siri_inner = siri_payload.inner();
                let base_empty = base.trips.is_empty()
                    && base.added_trips.is_empty()
                    && base.feed_meta.is_empty();
                if base_empty {
                    if siri_inner.contains_commercial_gated() {
                        tracing::warn!("rejecting commercial_gated SIRI overlay from open base");
                        Arc::new(RtOverlay::empty())
                    } else {
                        Arc::new(clone_overlay_with_gen(siri_inner, served_gen))
                    }
                } else {
                    match merge_open_rt_overlays(tt, &base, siri_inner, served_gen) {
                        Ok(merged) => Arc::new(merged),
                        Err(e) => {
                            tracing::warn!(error = %e, "merge_open_rt_overlays rejected tainted input");
                            if !base.contains_commercial_gated() {
                                Arc::clone(&base)
                            } else if !siri_inner.contains_commercial_gated() {
                                Arc::new(clone_overlay_with_gen(siri_inner, served_gen))
                            } else {
                                Arc::new(RtOverlay::empty())
                            }
                        }
                    }
                }
            }
            (None, Some(siri_payload)) => {
                let siri_inner = siri_payload.inner();
                if !siri_inner.contains_commercial_gated()
                    && base.trips.is_empty()
                    && base.added_trips.is_empty()
                {
                    Arc::new(clone_overlay_with_gen(siri_inner, served_gen))
                } else if !base.contains_commercial_gated() {
                    Arc::clone(&base)
                } else {
                    Arc::new(RtOverlay::empty())
                }
            }
            (_, None) => {
                if base.contains_commercial_gated() {
                    tracing::warn!("rejecting commercial_gated base overlay from open base");
                    Arc::new(RtOverlay::empty())
                } else {
                    Arc::clone(&base)
                }
            }
        };
        self.open_base_overlay.store(Arc::clone(&open_base));

        // 2. Check freshness of the gated overlay (for Failover + fallback flag).
        // Note: compares against the freshest known open/health timestamp (since
        // rebuild_served_overlay_locked has no wall-clock `now` parameter);
        // `readiness.rs` additionally enforces wall-clock `now` per feed.
        let openboards_enabled = self.rt_openboards_enabled.load(Ordering::Acquire);
        let circuit_open = self
            .rt_sources
            .openboards_circuit_open
            .load(Ordering::Acquire);
        let latest_health_fetch = self
            .health
            .load()
            .snapshot(EpochSec::new(0))
            .feeds
            .iter()
            .map(|f| f.last_fetched_ts)
            .max()
            .unwrap_or(EpochSec::new(0));
        let gated_fresh = gated.as_ref().is_some_and(|g| {
            if circuit_open {
                return false;
            }
            let ob_ts = overlay_ref_ts(g.inner());
            let ref_ts = overlay_ref_ts(&open_base).max(latest_health_fetch);
            if ref_ts.get() > 0 && ob_ts.get() > 0 {
                ref_ts.get().saturating_sub(ob_ts.get()) <= self.rt_freeze_threshold_sec.max(1)
            } else {
                true
            }
        });

        // 3. Build served overlay borrowing gated via GatedPayload::inner().
        let (mut served, fallback_active, already_sanitized) = match (mode, &gated) {
            (RtMergeMode::Layered, Some(g)) if !circuit_open => match &tt_opt {
                Some(tt) => (
                    merge_rt_overlays(tt, &open_base, g.inner(), served_gen),
                    openboards_enabled && !gated_fresh,
                    true,
                ),
                None => (
                    clone_overlay_with_gen(g.inner(), served_gen),
                    openboards_enabled && !gated_fresh,
                    false,
                ),
            },
            (RtMergeMode::Layered, _) => (
                clone_overlay_with_gen(&open_base, served_gen),
                openboards_enabled,
                false,
            ),
            (RtMergeMode::Failover, Some(g)) if gated_fresh => {
                (clone_overlay_with_gen(g.inner(), served_gen), false, false)
            }
            (RtMergeMode::Failover, _) => (
                clone_overlay_with_gen(&open_base, served_gen),
                openboards_enabled,
                false,
            ),
            (RtMergeMode::PrimaryOnly, Some(g)) => {
                (clone_overlay_with_gen(g.inner(), served_gen), false, false)
            }
            (RtMergeMode::PrimaryOnly, None) => {
                let mut empty = RtOverlay::empty();
                empty.generation = served_gen;
                (empty, false, true)
            }
        };
        if !already_sanitized && let Some(tt) = tt_opt.as_ref() {
            sanitize_overlay(tt, &mut served);
        }

        let commercial_gated_active = served.contains_commercial_gated()
            || matches!(
                (mode, &gated),
                (RtMergeMode::Layered, Some(_)) if !circuit_open
            )
            || matches!((mode, &gated), (RtMergeMode::Failover, Some(_)) if gated_fresh)
            || matches!((mode, &gated), (RtMergeMode::PrimaryOnly, Some(_)));
        self.rt_sources
            .fallback_active
            .store(fallback_active, Ordering::Release);
        self.rt_sources
            .commercial_gated_active
            .store(commercial_gated_active, Ordering::Release);

        let cancelled =
            if siri.is_none() && !commercial_gated_active && mode != RtMergeMode::PrimaryOnly {
                single_feed_fresh_cancelled.unwrap_or_else(|| served.count_cancelled())
            } else {
                served.count_cancelled()
            };
        let skipped_stop_events = served.count_skipped_stop_events();
        let trips_with_skipped_stops = served.count_trips_with_skipped_stops();

        let (extra_routes, route_max_pos_delay, route_max_neg_delay) =
            if let Some(tt) = tt_opt.as_deref() {
                served.rebuild_fast_index(tt.n_trips());
                let (max_pos, max_neg) = compute_route_delay_bounds(tt, &served);
                (
                    Arc::new(OverlayExtraRoutes::build(tt, &served)),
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

        let served_arc = Arc::new(served);
        self.overlay_bundle.store(Arc::new(OverlayBundle {
            overlay: Arc::clone(&served_arc),
            extra_routes,
            route_max_pos_delay,
            route_max_neg_delay,
            cancelled_trips: cancelled,
            skipped_stop_events,
            trips_with_skipped_stops,
            corridor_cache: Arc::new(CorridorCache::default()),
        }));
        self.rebuild_health_locked(tt_opt.as_deref(), &served_arc);
    }

    /// Publishes a freshly decoded GTFS-RT base overlay (and updated health
    /// counters) only if no timetable swap happened since `expected_epoch` was
    /// read. Returns `false` when the decode raced a reload or when a
    /// `commercial_gated` overlay is mistakenly passed into the open base slot.
    ///
    /// Preserves any active SIRI-ET and `gated_overlay` layers by re-merging
    /// under `swap_lock`.
    ///
    /// Keeps `cancelled_trips` computed from the **fresh** feed (when no other
    /// layer is active) while backfilling departed/dropped stops and trips from
    /// a 4-hour in-memory history so in-progress journeys retain live observations.
    pub fn publish_overlay(
        &self,
        expected_epoch: u64,
        overlay: RtOverlay,
        health: HealthCounters,
    ) -> bool {
        self.publish_overlay_with_meta(expected_epoch, overlay, health, true, None)
            .is_some()
    }

    /// Publishes a GTFS-RT base overlay with semantic change detection and
    /// atomic `unmatched_ratio` update before notifying SSE listeners.
    ///
    /// Returns `Some(served_gen)` when accepted, or `None` if rejected or raced.
    /// When `changed == false` (and a base overlay already exists), `overlay_gen`
    /// is **not** bumped — only health timestamps are refreshed.
    pub fn publish_overlay_with_meta(
        &self,
        expected_epoch: u64,
        mut overlay: RtOverlay,
        health: HealthCounters,
        changed: bool,
        unmatched_ratio: Option<Option<f64>>,
    ) -> Option<u64> {
        if overlay.contains_commercial_gated() {
            tracing::warn!("World::publish_overlay rejected commercial_gated overlay");
            return None;
        }
        let guard = self
            .swap_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if self.swap_epoch.load(Ordering::SeqCst) != expected_epoch {
            return None;
        }
        if !changed && self.rt_base_overlay.load().generation > 0 {
            let cur_gen = self.overlay_bundle.load().overlay.generation;
            self.lane_health
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .base = Some(health);
            let tt_opt = self.timetable.load();
            let served_arc = Arc::clone(&self.overlay_bundle.load().overlay);
            self.rebuild_health_locked(tt_opt.as_deref(), &served_arc);
            if let Some(ratio) = unmatched_ratio {
                self.set_rt_unmatched_ratio(ratio);
            }
            drop(guard);
            self.notify_event();
            return Some(cur_gen);
        }
        let cancelled = overlay.count_cancelled();
        let ref_ts = overlay_ref_ts(&overlay);
        if ref_ts.get() > 0 {
            let mut hist = self
                .rt_history_base
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            retain_and_backfill_rt(&mut hist, &mut overlay, ref_ts);
        }
        let served_gen = self.monotonic_overlay_gen_locked(overlay.generation);
        overlay.generation = served_gen;
        self.rt_base_overlay.store(Arc::new(overlay));
        self.lane_health
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .base = Some(health);
        if let Some(ratio) = unmatched_ratio {
            self.set_rt_unmatched_ratio(ratio);
        }
        if ref_ts.get() > 0 {
            self.rt_changed_ts.fetch_max(ref_ts.get(), Ordering::AcqRel);
        }
        self.rebuild_served_overlay_locked(served_gen, Some(cancelled));
        drop(guard);
        self.notify_event();
        Some(served_gen)
    }

    /// Publishes an open-licensed SIRI-ET overlay (`OpenPayload<RtOverlay>`)
    /// into the open SIRI lane, merges it into `open_base_overlay` via
    /// [`merge_open_rt_overlays`], and re-merges the served overlay under
    /// `swap_lock`.
    pub fn publish_siri_overlay(
        &self,
        expected_epoch: u64,
        payload: OpenPayload<RtOverlay>,
        health: HealthCounters,
    ) -> bool {
        self.publish_siri_overlay_with_meta(expected_epoch, payload, health, true, None, None)
            .is_some()
    }

    /// Same as [`Self::publish_siri_overlay`], preserving `overlay_gen` on
    /// unchanged frames and updating SIRI stats *before* emitting SSE events.
    pub fn publish_siri_overlay_with_meta(
        &self,
        expected_epoch: u64,
        payload: OpenPayload<RtOverlay>,
        health: HealthCounters,
        changed: bool,
        matched_override: Option<u64>,
        stats_ts_override: Option<i64>,
    ) -> Option<u64> {
        if payload.inner().contains_commercial_gated() {
            tracing::warn!("World::publish_siri_overlay rejected commercial_gated overlay");
            return None;
        }
        let guard = self
            .swap_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if self.swap_epoch.load(Ordering::SeqCst) != expected_epoch {
            return None;
        }
        let ref_ts = overlay_ref_ts(payload.inner());
        let matched = matched_override.unwrap_or_else(|| {
            payload
                .inner()
                .feed_meta
                .iter()
                .map(|m| m.matched_trips)
                .sum()
        });
        let stats_ts = stats_ts_override.unwrap_or_else(|| ref_ts.get());
        if !changed && self.rt_siri_overlay.load().is_some() {
            let cur_gen = self.overlay_bundle.load().overlay.generation;
            self.rt_sources
                .siri_degraded
                .store(false, Ordering::Release);
            self.set_siri_stats(matched, stats_ts);
            {
                let mut lanes = self
                    .lane_health
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                lanes.siri = Some(health);
                lanes.siri_seen_in_own_lane = true;
            }
            let tt_opt = self.timetable.load();
            let served_arc = Arc::clone(&self.overlay_bundle.load().overlay);
            self.rebuild_health_locked(tt_opt.as_deref(), &served_arc);
            drop(guard);
            self.notify_event();
            return Some(cur_gen);
        }
        let license = payload.license();
        let mut inner = payload.into_inner();
        if ref_ts.get() > 0 {
            let mut hist = self
                .rt_history_siri
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            retain_and_backfill_rt(&mut hist, &mut inner, ref_ts);
        }
        if let Some(first_meta) = inner.feed_meta.first() {
            *self
                .rt_siri_feed_id
                .write()
                .unwrap_or_else(PoisonError::into_inner) = Some(first_meta.feed_id.to_string());
        }
        let served_gen = self.monotonic_overlay_gen_locked(inner.generation);
        inner.generation = served_gen;
        self.rt_siri_overlay
            .store(Some(Arc::new(OpenPayload::new(license, inner))));
        self.rt_siri_configured.store(true, Ordering::Release);
        self.rt_sources
            .siri_degraded
            .store(false, Ordering::Release);
        self.set_siri_stats(matched, stats_ts);
        if ref_ts.get() > 0 {
            self.rt_changed_ts.fetch_max(ref_ts.get(), Ordering::AcqRel);
        }
        {
            let mut lanes = self
                .lane_health
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            lanes.siri = Some(health);
            lanes.siri_seen_in_own_lane = true;
        }
        self.rebuild_served_overlay_locked(served_gen, None);
        drop(guard);
        self.notify_event();
        Some(served_gen)
    }

    /// Publishes a commercial-gated overlay (`GatedPayload<RtOverlay>`, e.g. DB
    /// OpenBoards) into the isolated gated lane.
    ///
    /// Runs 4-hour retention against the dedicated `rt_history_gated` map and
    /// immediately re-wraps in `GatedPayload` inside `self.gated_overlay`.
    /// Never writes to `open_base_overlay`.
    pub fn publish_gated_overlay(
        &self,
        expected_epoch: u64,
        payload: GatedPayload<RtOverlay>,
        health: HealthCounters,
    ) -> bool {
        self.publish_gated_overlay_with_stats(expected_epoch, payload, health, true, None)
            .is_some()
    }

    /// Same as [`Self::publish_gated_overlay`], preserving `overlay_gen` on
    /// unchanged frames and storing OpenBoards stats *before* emitting SSE events.
    pub fn publish_gated_overlay_with_stats(
        &self,
        expected_epoch: u64,
        payload: GatedPayload<RtOverlay>,
        health: HealthCounters,
        changed: bool,
        ob_stats: Option<OpenBoardsPublishStats>,
    ) -> Option<u64> {
        let guard = self
            .swap_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if self.swap_epoch.load(Ordering::SeqCst) != expected_epoch {
            return None;
        }
        let ref_ts_peek = overlay_ref_ts(payload.inner());
        if !changed && self.gated_overlay.load().is_some() {
            let cur_gen = self.overlay_bundle.load().overlay.generation;
            if let Some(st) = ob_stats {
                self.set_openboards_stats(
                    st.matched_trips,
                    st.platform_swaps,
                    st.cancels,
                    st.poll_duration_ms,
                    st.last_success_ts,
                );
            } else if ref_ts_peek.get() > 0 {
                self.rt_sources
                    .openboards_last_success_ts
                    .store(ref_ts_peek.get(), Ordering::Release);
            }
            {
                let mut lanes = self
                    .lane_health
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                lanes.gated = Some(health);
                lanes.gated_seen_in_own_lane = true;
            }
            let tt_opt = self.timetable.load();
            let served_arc = Arc::clone(&self.overlay_bundle.load().overlay);
            self.rebuild_health_locked(tt_opt.as_deref(), &served_arc);
            drop(guard);
            self.notify_event();
            return Some(cur_gen);
        }
        // Strictly private clone-and-rewrap inside `GatedPayload` boundary
        // (rtr-core::GatedPayload intentionally exposes no `into_inner()`).
        let mut inner = payload.inner().clone();
        let ref_ts = overlay_ref_ts(&inner);
        if !inner.contains_commercial_gated() {
            if inner.feed_meta.is_empty() {
                let fid_raw = self.rt_openboards_feed_id();
                if let Ok(feed_id) =
                    FeedId::new(&fid_raw).or_else(|_| FeedId::new(DEFAULT_RT_OPENBOARDS_FEED_ID))
                {
                    inner.feed_meta.push(FeedRtMeta {
                        feed_id,
                        feed_idx: None,
                        feed_timestamp: inner.snapshot_ts,
                        last_fetched_ts: ref_ts,
                        last_entity_change_ts: ref_ts,
                        payload_sha256: String::new(),
                        entity_count: inner.trips.len() as u64,
                        matched_trips: inner.trips.len() as u64,
                        unmatched_entities: 0,
                        added_trips: inner.added_trips.len() as u64,
                        cancelled_trips: inner.count_cancelled(),
                        license_tag: Some(COMMERCIAL_GATED_TAG.to_string()),
                    });
                }
            } else {
                for fm in &mut inner.feed_meta {
                    fm.license_tag = Some(COMMERCIAL_GATED_TAG.to_string());
                }
            }
        }
        if ref_ts.get() > 0 {
            let mut hist = self
                .rt_history_gated
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            retain_and_backfill_rt(&mut hist, &mut inner, ref_ts);
            let mut skip_hist = self
                .rt_history_gated_skips
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            retain_and_backfill_dir_skips(&mut skip_hist, &mut inner, ref_ts);
        }
        let matched: u64 = inner.feed_meta.iter().map(|m| m.matched_trips).sum();
        let served_gen = self.monotonic_overlay_gen_locked(inner.generation);
        inner.generation = served_gen;
        self.gated_overlay
            .store(Some(Arc::new(GatedPayload::new_commercial_gated(inner))));
        if let Some(st) = ob_stats {
            self.set_openboards_stats(
                st.matched_trips,
                st.platform_swaps,
                st.cancels,
                st.poll_duration_ms,
                st.last_success_ts,
            );
        } else {
            self.rt_sources
                .openboards_matched_trips
                .store(matched, Ordering::Release);
            if ref_ts.get() > 0 {
                self.rt_sources
                    .openboards_last_success_ts
                    .store(ref_ts.get(), Ordering::Release);
            }
        }
        if ref_ts.get() > 0 {
            self.rt_changed_ts.fetch_max(ref_ts.get(), Ordering::AcqRel);
        }
        {
            let mut lanes = self
                .lane_health
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            lanes.gated = Some(health);
            lanes.gated_seen_in_own_lane = true;
        }
        self.rebuild_served_overlay_locked(served_gen, None);
        drop(guard);
        self.notify_event();
        Some(served_gen)
    }

    /// Clears the commercial-gated overlay and its dedicated retention history,
    /// cleanly falling back to the open base overlay.
    pub fn clear_gated_overlay(&self) {
        let changed = {
            let _guard = self
                .swap_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let had = self.gated_overlay.swap(None).is_some();
            self.rt_history_gated
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clear();
            self.rt_history_gated_skips
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clear();
            self.lane_health
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .gated = None;
            self.rt_sources
                .openboards_matched_trips
                .store(0, Ordering::Release);
            if had {
                let next_gen = self.next_overlay_generation();
                self.rebuild_served_overlay_locked(next_gen, None);
                self.health_rev.fetch_add(1, Ordering::AcqRel);
            }
            had
        };
        if changed {
            self.notify_event();
        }
    }

    /// Clears the SIRI-ET overlay and its dedicated retention history without
    /// touching the GTFS-RT base lane or the commercial-gated lane.
    pub fn clear_siri_overlay(&self) {
        let changed = {
            let _guard = self
                .swap_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let had = self.rt_siri_overlay.swap(None).is_some();
            self.rt_history_siri
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clear();
            self.lane_health
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .siri = None;
            self.rt_sources
                .siri_matched_trips
                .store(0, Ordering::Release);
            if had {
                let next_gen = self.next_overlay_generation();
                self.rebuild_served_overlay_locked(next_gen, None);
                self.health_rev.fetch_add(1, Ordering::AcqRel);
            }
            had
        };
        if changed {
            self.notify_event();
        }
    }

    pub fn overlay_counts(&self) -> OverlayCounts {
        let bundle = self.overlay_bundle.load();
        OverlayCounts {
            cancelled_trips: bundle.cancelled_trips,
            skipped_stop_events: bundle.skipped_stop_events,
            trips_with_skipped_stops: bundle.trips_with_skipped_stops,
        }
    }

    pub fn overlay_cancelled_trips(&self) -> u64 {
        self.overlay_counts().cancelled_trips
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
            let platform_layouts = self.platform_layouts.load_full();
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
                platform_layouts,
                trip_juids,
                trips_by_juid,
                corridor_cache: Arc::clone(&bundle.corridor_cache),
                cancelled_trips: bundle.cancelled_trips,
                generations,
            });
        }
        self.snapshot_busy_total.fetch_add(1, Ordering::Relaxed);
        Err(SnapshotError::Busy)
    }

    /// Reads `(transfer_times, platform_layouts, horizon.cache_epoch())`
    /// consistently under the `swap_epoch` seqlock so an in-flight config swap
    /// and deferred horizon invalidation cannot tear or poison the horizon LRU.
    pub fn horizon_configs_for(
        &self,
        horizon: &crate::horizon::HorizonStore,
    ) -> Result<HorizonConfigs, SnapshotError> {
        for _ in 0..SNAPSHOT_SPINS {
            let e1 = self.swap_epoch.load(Ordering::SeqCst);
            if e1 & 1 == 1 {
                std::thread::yield_now();
                continue;
            }
            let transfer_times = self.transfer_times();
            let platform_layouts = self.platform_layouts();
            let cache_epoch = horizon.cache_epoch();
            if self.swap_epoch.load(Ordering::SeqCst) != e1 {
                continue;
            }
            return Ok((transfer_times, platform_layouts, cache_epoch));
        }
        self.snapshot_busy_total.fetch_add(1, Ordering::Relaxed);
        Err(SnapshotError::Busy)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use chrono::NaiveDate;
    use rtr_core::{
        ClusterEpoch, FeedId, LevelTag, OpenLicense, RouteId, SchedEpoch, StopId, TripId, TzId,
    };
    use rtr_timetable::{
        FeedRtMeta, LocationKind, RawLine, RawStop, RawTrip, StopEventRt, StopTime,
        TimetableBuilder, TransferPolicy,
    };

    fn test_timetable() -> (Arc<Timetable>, TripIdx) {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let fv = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("S1").unwrap(),
                name: "S1".into(),
                lat: 50.0,
                lon: 8.0,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("1".into()),
                global_ref: None,
            })
            .unwrap();
        let s2 = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("S2").unwrap(),
                name: "S2".into(),
                lat: 50.1,
                lon: 8.1,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("2".into()),
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed: fv,
                id: RouteId::new("R1").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "ICE 1".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();
        b.add_trip(RawTrip {
            feed: fv,
            line_key: line,
            id: TripId::new("T1").unwrap(),
            service_date: d,
            short_name: "ICE 1".into(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(1_000),
                        dep: SchedEpoch::from_utc(1_000),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s2,
                    StopTime {
                        arr: SchedEpoch::from_utc(2_000),
                        dep: SchedEpoch::from_utc(2_000),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = Arc::new(b.build().unwrap());
        let tidx = tt.trip_idx(&TripId::new("T1").unwrap(), d).unwrap();
        (tt, tidx)
    }

    fn make_overlay(
        feed: &str,
        license_tag: Option<&str>,
        ts: i64,
        tidx: TripIdx,
        tr: TripRt,
    ) -> RtOverlay {
        let mut ov = RtOverlay::empty();
        ov.snapshot_ts = Some(EpochSec::new(ts));
        ov.set_trip(tidx, tr);
        ov.feed_meta.push(FeedRtMeta {
            feed_id: FeedId::new(feed).unwrap(),
            feed_idx: None,
            feed_timestamp: Some(EpochSec::new(ts)),
            last_fetched_ts: EpochSec::new(ts),
            last_entity_change_ts: EpochSec::new(ts),
            payload_sha256: format!("sha-{feed}-{ts}"),
            entity_count: 1,
            matched_trips: 1,
            unmatched_entities: 0,
            added_trips: 0,
            cancelled_trips: 0,
            license_tag: license_tag.map(str::to_string),
        });
        ov
    }

    #[test]
    fn retain_and_backfill_reinstates_cancelled_trip_on_fresher_observation() {
        let mut hist = HashMap::new();
        let tidx = TripIdx(0);

        // t=1000: trip cancelled
        let mut ov1 = RtOverlay::empty();
        ov1.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Cancelled,
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        retain_and_backfill_rt(&mut hist, &mut ov1, EpochSec::new(1000));
        assert_eq!(
            ov1.trips.get(&tidx).unwrap().state,
            RealtimeState::Cancelled
        );

        // t=1000 equal-ts or t=1030 non-reinstatement stub: history AND overlay stay Cancelled.
        let mut ov_stub = RtOverlay::empty();
        ov_stub.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::NoData,
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(1030)),
                track_overrides: vec![(0, "7".into())],
                ..TripRt::NO_DATA
            },
        );
        retain_and_backfill_rt(&mut hist, &mut ov_stub, EpochSec::new(1030));
        assert_eq!(hist.get(&tidx).unwrap().1.state, RealtimeState::Cancelled);
        assert_eq!(
            ov_stub.trips.get(&tidx).unwrap().state,
            RealtimeState::Cancelled
        );

        // t=1060: fresher explicit reinstatement overwrites history and overlay
        let mut ov2 = RtOverlay::empty();
        ov2.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: Some(120),
                state: RealtimeState::Delayed(120),
                stop_events: vec![StopEventRt::from_delays(Some(120), Some(120))],
                update_ts: Some(EpochSec::new(1060)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        retain_and_backfill_rt(&mut hist, &mut ov2, EpochSec::new(1060));
        assert_eq!(
            hist.get(&tidx).unwrap().1.state,
            RealtimeState::Delayed(120)
        );
        assert_eq!(
            ov2.trips.get(&tidx).unwrap().state,
            RealtimeState::Delayed(120)
        );
        assert_eq!(ov2.trips.get(&tidx).unwrap().trip_delay_sec, Some(120));

        // t=1030 (stale cancel arriving late): must NOT resurrect cancel in history OR overlay
        let mut ov3 = RtOverlay::empty();
        ov3.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Cancelled,
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(1030)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        retain_and_backfill_rt(&mut hist, &mut ov3, EpochSec::new(1070));
        assert_eq!(
            hist.get(&tidx).unwrap().1.state,
            RealtimeState::Delayed(120)
        );
        assert_eq!(
            ov3.trips.get(&tidx).unwrap().state,
            RealtimeState::Delayed(120)
        );

        // t=1070+TTL+1: expired entry is pruned from history
        let mut ov4 = RtOverlay::empty();
        retain_and_backfill_rt(
            &mut hist,
            &mut ov4,
            EpochSec::new(1060 + RT_HISTORY_TTL_SEC + 1),
        );
        assert!(!hist.contains_key(&tidx));
        assert!(!ov4.trips.contains_key(&tidx));
    }

    #[test]
    fn open_overlay_stays_clean_across_gated_publishes_backfills_and_clears() {
        let (tt, tidx) = test_timetable();
        let world = World::new(900, EpochSec::new(1000));
        world.install_timetable(tt);
        world.set_rt_openboards_enabled(true);
        let epoch = world.epoch();

        // Publish GTFS-RT base (open).
        let base_ov = make_overlay(
            "gtfs_rt",
            Some("cc_by_sa_4"),
            1000,
            tidx,
            TripRt {
                trip_delay_sec: Some(60),
                state: RealtimeState::Delayed(60),
                stop_events: vec![StopEventRt::from_delays(Some(60), Some(60))],
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        assert!(world.publish_overlay(epoch, base_ov, HealthCounters::new(900)));
        assert!(!world.open_overlay().contains_commercial_gated());
        assert!(!world.overlay().contains_commercial_gated());

        // Publish gated OpenBoards overlay #1 (t=1010, delay=300, track=5).
        let ob_ov1 = make_overlay(
            "openboards",
            Some(COMMERCIAL_GATED_TAG),
            1010,
            tidx,
            TripRt {
                trip_delay_sec: Some(300),
                state: RealtimeState::Delayed(300),
                stop_events: vec![StopEventRt::from_delays(Some(300), Some(300))],
                update_ts: Some(EpochSec::new(1010)),
                track_overrides: vec![(0, "5".into())],
                ..TripRt::NO_DATA
            },
        );
        assert!(world.publish_gated_overlay(
            epoch,
            GatedPayload::new_commercial_gated(ob_ov1),
            HealthCounters::new(900),
        ));
        assert!(!world.open_overlay().contains_commercial_gated());
        assert!(world.overlay().contains_commercial_gated());
        assert_eq!(world.overlay().live_track_at(tidx, 0), Some("5"));

        // Publish gated OpenBoards overlay #2 (t=1020, empty trips -> backfilled from rt_history_gated).
        let mut ob_ov2 = RtOverlay::empty();
        ob_ov2.snapshot_ts = Some(EpochSec::new(1020));
        ob_ov2.feed_meta.push(FeedRtMeta {
            feed_id: FeedId::new("openboards").unwrap(),
            feed_idx: None,
            feed_timestamp: Some(EpochSec::new(1020)),
            last_fetched_ts: EpochSec::new(1020),
            last_entity_change_ts: EpochSec::new(1020),
            payload_sha256: "sha-ob-1020".into(),
            entity_count: 0,
            matched_trips: 0,
            unmatched_entities: 0,
            added_trips: 0,
            cancelled_trips: 0,
            license_tag: Some(COMMERCIAL_GATED_TAG.into()),
        });
        assert!(world.publish_gated_overlay(
            epoch,
            GatedPayload::new_commercial_gated(ob_ov2),
            HealthCounters::new(900),
        ));
        assert!(!world.open_overlay().contains_commercial_gated());
        assert!(world.overlay().contains_commercial_gated());
        assert_eq!(world.overlay().live_track_at(tidx, 0), Some("5"));

        // Open base publish MUST preserve gated overlay AND reject gated payloads.
        let base_ov2 = make_overlay(
            "gtfs_rt",
            Some("cc_by_sa_4"),
            1030,
            tidx,
            TripRt {
                trip_delay_sec: Some(90),
                state: RealtimeState::Delayed(90),
                stop_events: vec![StopEventRt::from_delays(Some(90), Some(90))],
                update_ts: Some(EpochSec::new(1030)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        assert!(world.publish_overlay(epoch, base_ov2, HealthCounters::new(900)));
        assert!(!world.open_overlay().contains_commercial_gated());
        assert!(world.overlay().contains_commercial_gated());
        assert_eq!(world.overlay().live_track_at(tidx, 0), Some("5"));
        assert_eq!(world.open_overlay().arr_delay_sec(tidx, 0), Some(90));

        let tainted = make_overlay(
            "evil",
            Some(COMMERCIAL_GATED_TAG),
            1040,
            tidx,
            TripRt {
                trip_delay_sec: Some(999),
                state: RealtimeState::Delayed(999),
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(1040)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        assert!(!world.publish_overlay(epoch, tainted, HealthCounters::new(900)));

        // Clearing gated overlay cleanly falls back to open base and wipes rt_history_gated.
        world.clear_gated_overlay();
        assert!(!world.open_overlay().contains_commercial_gated());
        assert!(!world.overlay().contains_commercial_gated());
        assert_eq!(world.overlay().live_track_at(tidx, 0), None);
        assert_eq!(world.overlay().arr_delay_sec(tidx, 0), Some(90));
        assert!(world.rt_fallback_active());
        assert!(!world.rt_commercial_gated_active());
        assert!(world.rt_history_gated.lock().unwrap().is_empty());
    }

    #[test]
    fn siri_merges_into_open_overlay_and_clears_independently() {
        let (tt, tidx) = test_timetable();
        let world = World::new(900, EpochSec::new(1000));
        world.install_timetable(tt);
        let epoch = world.epoch();

        let base_ov = make_overlay(
            "gtfs_rt",
            Some("cc_by_sa_4"),
            1000,
            tidx,
            TripRt {
                trip_delay_sec: Some(60),
                state: RealtimeState::Delayed(60),
                stop_events: vec![StopEventRt::from_delays(Some(60), Some(60))],
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        assert!(world.publish_overlay(epoch, base_ov, HealthCounters::new(900)));

        let siri_ov = make_overlay(
            "siri_hasaname",
            Some("cc_by_4"),
            1010,
            tidx,
            TripRt {
                trip_delay_sec: Some(180),
                state: RealtimeState::Delayed(180),
                stop_events: vec![StopEventRt::from_delays(Some(180), Some(180))],
                update_ts: Some(EpochSec::new(1010)),
                track_overrides: vec![(0, "7".into())],
                ..TripRt::NO_DATA
            },
        );
        assert!(world.publish_siri_overlay(
            epoch,
            OpenPayload::new(OpenLicense::CcBy4, siri_ov),
            HealthCounters::new(900),
        ));
        assert!(!world.open_overlay().contains_commercial_gated());
        assert_eq!(world.open_overlay().live_track_at(tidx, 0), Some("7"));
        assert_eq!(world.overlay().live_track_at(tidx, 0), Some("7"));
        assert_eq!(world.rt_siri_feed_id().as_deref(), Some("siri_hasaname"));

        world.clear_siri_overlay();
        assert_eq!(world.open_overlay().live_track_at(tidx, 0), None);
        assert_eq!(world.open_overlay().arr_delay_sec(tidx, 0), Some(60));
    }

    #[test]
    fn merge_mode_failover_and_primary_only_switch_cleanly() {
        let (tt, tidx) = test_timetable();
        let world = World::new(900, EpochSec::new(1000));
        world.install_timetable(tt);
        world.set_rt_openboards_enabled(true);
        let epoch = world.epoch();

        let base_ov = make_overlay(
            "gtfs_rt",
            Some("cc_by_sa_4"),
            1000,
            tidx,
            TripRt {
                trip_delay_sec: Some(60),
                state: RealtimeState::Delayed(60),
                stop_events: vec![StopEventRt::from_delays(Some(60), Some(60))],
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        assert!(world.publish_overlay(epoch, base_ov, HealthCounters::new(900)));

        let ob_ov = make_overlay(
            "openboards",
            Some(COMMERCIAL_GATED_TAG),
            1010,
            tidx,
            TripRt {
                trip_delay_sec: Some(300),
                state: RealtimeState::Delayed(300),
                stop_events: vec![StopEventRt::from_delays(Some(300), Some(300))],
                update_ts: Some(EpochSec::new(1010)),
                track_overrides: vec![(0, "9".into())],
                ..TripRt::NO_DATA
            },
        );
        assert!(world.publish_gated_overlay(
            epoch,
            GatedPayload::new_commercial_gated(ob_ov),
            HealthCounters::new(900),
        ));

        world.set_rt_merge_mode(RtMergeMode::Failover);
        assert!(world.overlay().contains_commercial_gated());
        assert!(!world.rt_fallback_active());

        // Tripping OpenBoards circuit breaker falls back to open base in Failover mode.
        world.set_openboards_circuit_open(true);
        assert!(!world.overlay().contains_commercial_gated());
        assert!(world.rt_fallback_active());
        assert_eq!(world.overlay().arr_delay_sec(tidx, 0), Some(60));

        // PrimaryOnly serves gated only (even when circuit breaker is tripped).
        world.set_rt_merge_mode(RtMergeMode::PrimaryOnly);
        assert!(world.overlay().contains_commercial_gated());
        assert_eq!(world.overlay().live_track_at(tidx, 0), Some("9"));
        assert!(!world.open_overlay().contains_commercial_gated());
    }

    #[test]
    fn three_lane_health_counters_merge_without_clobbering_and_clear_cleanly() {
        let (tt, tidx) = test_timetable();
        let world = World::new(900, EpochSec::new(2000));
        world.install_timetable(tt);
        world.set_rt_openboards_enabled(true);
        world.set_rt_siri_configured(true);
        let epoch = world.epoch();

        // Base lane publishes gtfs_rt only.
        let mut hc_base = HealthCounters::new(900);
        hc_base.record_feed_payload(
            FeedId::new("gtfs_rt").unwrap(),
            b"gtfs-v1",
            EpochSec::new(2000),
            5,
        );
        let base_ov = make_overlay(
            "gtfs_rt",
            Some("cc_by_sa_4"),
            2000,
            tidx,
            TripRt {
                trip_delay_sec: Some(60),
                state: RealtimeState::Delayed(60),
                stop_events: vec![StopEventRt::from_delays(Some(60), Some(60))],
                update_ts: Some(EpochSec::new(2000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        assert!(world.publish_overlay(epoch, base_ov, hc_base));

        // SIRI lane publishes siri_hasaname only.
        let mut hc_siri = HealthCounters::new(900);
        hc_siri.record_feed_payload(
            FeedId::new("siri_hasaname").unwrap(),
            b"siri-v1",
            EpochSec::new(2005),
            3,
        );
        let siri_ov = make_overlay(
            "siri_hasaname",
            Some("cc_by_4"),
            2005,
            tidx,
            TripRt {
                trip_delay_sec: Some(120),
                state: RealtimeState::Delayed(120),
                stop_events: vec![StopEventRt::from_delays(Some(120), Some(120))],
                update_ts: Some(EpochSec::new(2005)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        assert!(world.publish_siri_overlay(
            epoch,
            OpenPayload::new(OpenLicense::CcBy4, siri_ov),
            hc_siri,
        ));

        // OpenBoards lane publishes openboards only (frozen: fetched=2010, changed=1000).
        let mut hc_ob = HealthCounters::new(900);
        hc_ob.record_feed_payload(
            FeedId::new("openboards").unwrap(),
            b"ob-v1",
            EpochSec::new(1000),
            7,
        );
        hc_ob.record_feed_payload(
            FeedId::new("openboards").unwrap(),
            b"ob-v1",
            EpochSec::new(2010),
            7,
        );
        let ob_ov = make_overlay(
            "openboards",
            Some(COMMERCIAL_GATED_TAG),
            2010,
            tidx,
            TripRt {
                trip_delay_sec: Some(180),
                state: RealtimeState::Delayed(180),
                stop_events: vec![StopEventRt::from_delays(Some(180), Some(180))],
                update_ts: Some(EpochSec::new(2010)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        assert!(world.publish_gated_overlay(
            epoch,
            GatedPayload::new_commercial_gated(ob_ov),
            hc_ob,
        ));

        // All 3 feeds must coexist in merged health, with pinned last_entity_change_ts preserved.
        let snap = world.health().snapshot(EpochSec::new(2015));
        assert_eq!(snap.feeds.len(), 3);
        let ids: Vec<&str> = snap.feeds.iter().map(|f| f.feed_id.as_str()).collect();
        assert_eq!(ids, vec!["gtfs_rt", "openboards", "siri_hasaname"]);
        let ob_fh = snap
            .feeds
            .iter()
            .find(|f| f.feed_id.as_str() == "openboards")
            .unwrap();
        assert_eq!(ob_fh.last_fetched_ts, EpochSec::new(2010));
        assert_eq!(ob_fh.last_entity_change_ts, EpochSec::new(1000));

        // Re-publishing base using a clone of world.health() (like refresh.rs) preserves all 3 feeds.
        let mut hc_base2 = (*world.health()).clone();
        hc_base2.record_feed_payload(
            FeedId::new("gtfs_rt").unwrap(),
            b"gtfs-v2",
            EpochSec::new(2020),
            6,
        );
        let base_ov2 = make_overlay(
            "gtfs_rt",
            Some("cc_by_sa_4"),
            2020,
            tidx,
            TripRt {
                trip_delay_sec: Some(60),
                state: RealtimeState::Delayed(60),
                stop_events: vec![StopEventRt::from_delays(Some(60), Some(60))],
                update_ts: Some(EpochSec::new(2020)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        assert!(world.publish_overlay(epoch, base_ov2, hc_base2));
        assert_eq!(world.health().snapshot(EpochSec::new(2020)).feeds.len(), 3);

        // Clearing SIRI and gated lanes removes them even though base had cloned world.health().
        world.clear_siri_overlay();
        let after_siri_clear: Vec<String> = world
            .health()
            .snapshot(EpochSec::new(2020))
            .feeds
            .into_iter()
            .map(|f| f.feed_id.to_string())
            .collect();
        assert_eq!(after_siri_clear, vec!["gtfs_rt", "openboards"]);

        world.clear_gated_overlay();
        let after_gated_clear: Vec<String> = world
            .health()
            .snapshot(EpochSec::new(2020))
            .feeds
            .into_iter()
            .map(|f| f.feed_id.to_string())
            .collect();
        assert_eq!(after_gated_clear, vec!["gtfs_rt"]);
    }

    #[test]
    fn monotonic_overlay_generation_across_out_of_order_lane_publishes() {
        let (tt, tidx) = test_timetable();
        let world = World::new(900, EpochSec::new(1000));
        world.install_timetable(tt);
        let epoch = world.epoch();

        let mut ov1 = make_overlay(
            "gtfs_rt",
            Some("cc_by_sa_4"),
            1000,
            tidx,
            TripRt {
                trip_delay_sec: Some(60),
                state: RealtimeState::Delayed(60),
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(1000)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        ov1.generation = 10;
        assert!(world.publish_overlay(epoch, ov1, HealthCounters::new(900)));
        let g1 = world.overlay().generation;
        assert_eq!(g1, 10);

        // Second lane publishes with stale generation=0 -> must strictly increase!
        let mut ov2 = make_overlay(
            "siri_hasaname",
            Some("cc_by_4"),
            1005,
            tidx,
            TripRt {
                trip_delay_sec: Some(120),
                state: RealtimeState::Delayed(120),
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(1005)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        ov2.generation = 0;
        assert!(world.publish_siri_overlay(
            epoch,
            OpenPayload::new(OpenLicense::CcBy4, ov2),
            HealthCounters::new(900),
        ));
        let g2 = world.overlay().generation;
        assert!(g2 > g1, "expected g2 ({g2}) > g1 ({g1})");

        // Third lane publishes with older generation=5 -> must strictly increase!
        let mut ov3 = make_overlay(
            "openboards",
            Some(COMMERCIAL_GATED_TAG),
            1010,
            tidx,
            TripRt {
                trip_delay_sec: Some(180),
                state: RealtimeState::Delayed(180),
                stop_events: Vec::new(),
                update_ts: Some(EpochSec::new(1010)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        ov3.generation = 5;
        assert!(world.publish_gated_overlay(
            epoch,
            GatedPayload::new_commercial_gated(ov3),
            HealthCounters::new(900),
        ));
        let g3 = world.overlay().generation;
        assert!(g3 > g2, "expected g3 ({g3}) > g2 ({g2})");
    }

    #[test]
    fn merge_non_unavailable_preserves_fresher_trip_delay_tail_stops_and_half_events() {
        // 1. Newer trip_delay_sec=300 with empty stop_events must NOT be masked by older stop_events.
        let older = TripRt {
            trip_delay_sec: Some(60),
            state: RealtimeState::Delayed(60),
            stop_events: vec![
                StopEventRt::from_delays(Some(60), Some(60)),
                StopEventRt::from_delays(Some(90), Some(90)),
            ],
            update_ts: Some(EpochSec::new(1000)),
            track_overrides: Vec::new(),
            ..TripRt::NO_DATA
        };
        let newer_trip_delay = TripRt {
            trip_delay_sec: Some(300),
            state: RealtimeState::Delayed(300),
            stop_events: Vec::new(),
            update_ts: Some(EpochSec::new(1060)),
            track_overrides: Vec::new(),
            ..TripRt::NO_DATA
        };
        let merged1 = merge_non_unavailable(
            &newer_trip_delay,
            &older,
            EpochSec::new(1060),
            EpochSec::new(1000),
            EpochSec::new(1060),
        );
        assert!(merged1.stop_events.is_empty());
        assert_eq!(merged1.trip_delay_sec, Some(300));

        // 2. Shorter newer stop_events preserves older tail stop and backfills missing half-event + track_changed.
        let older_full = TripRt {
            trip_delay_sec: None,
            state: RealtimeState::Delayed(120),
            stop_events: vec![
                StopEventRt {
                    arr_delay_sec: Some(120),
                    dep_delay_sec: Some(100),
                    state: RealtimeState::Delayed(120),
                    track_changed: true,
                    uncertainty_sec: Some(30),
                },
                StopEventRt::from_delays(Some(150), Some(150)),
            ],
            update_ts: Some(EpochSec::new(1000)),
            track_overrides: Vec::new(),
            ..TripRt::NO_DATA
        };
        let newer_half = TripRt {
            trip_delay_sec: None,
            state: RealtimeState::Delayed(180),
            stop_events: vec![StopEventRt {
                arr_delay_sec: None,
                dep_delay_sec: Some(180),
                state: RealtimeState::Delayed(180),
                track_changed: false,
                uncertainty_sec: None,
            }],
            update_ts: Some(EpochSec::new(1060)),
            track_overrides: Vec::new(),
            ..TripRt::NO_DATA
        };
        let merged2 = merge_non_unavailable(
            &newer_half,
            &older_full,
            EpochSec::new(1060),
            EpochSec::new(1000),
            EpochSec::new(1060),
        );
        assert_eq!(merged2.stop_events.len(), 2);
        let ev0 = merged2.stop_events.first().unwrap();
        assert_eq!(ev0.dep_delay_sec, Some(180));
        assert_eq!(ev0.arr_delay_sec, Some(120));
        assert_eq!(ev0.uncertainty_sec, Some(30));
        assert!(ev0.track_changed);
        let ev1 = merged2.stop_events.get(1).unwrap();
        assert_eq!(ev1.arr_delay_sec, Some(150));

        // Equal-timestamp partial Skipped stop must NOT be overwritten by Scheduled,
        // while a strictly newer same-lane observation reinstates it.
        let older_skipped = TripRt {
            trip_delay_sec: None,
            state: RealtimeState::Scheduled,
            stop_events: vec![StopEventRt {
                state: RealtimeState::Skipped,
                ..StopEventRt::NO_DATA
            }],
            update_ts: Some(EpochSec::new(1060)),
            track_overrides: Vec::new(),
            ..TripRt::NO_DATA
        };
        let same_ts_sched = TripRt {
            trip_delay_sec: None,
            state: RealtimeState::Scheduled,
            stop_events: vec![StopEventRt::from_delays(Some(0), Some(0))],
            update_ts: Some(EpochSec::new(1060)),
            track_overrides: Vec::new(),
            ..TripRt::NO_DATA
        };
        let kept_skip = merge_non_unavailable(
            &same_ts_sched,
            &older_skipped,
            EpochSec::new(1060),
            EpochSec::new(1060),
            EpochSec::new(1060),
        );
        assert_eq!(
            kept_skip.stop_events.first().unwrap().state,
            RealtimeState::Skipped
        );
        let reinstated = merge_non_unavailable(
            &same_ts_sched,
            &older_skipped,
            EpochSec::new(1061),
            EpochSec::new(1060),
            EpochSec::new(1061),
        );
        assert_eq!(
            reinstated.stop_events.first().unwrap().state,
            RealtimeState::Scheduled
        );
    }

    #[test]
    fn publish_gated_overlay_defensively_tags_empty_feed_meta() {
        let (tt, tidx) = test_timetable();
        let world = World::new(900, EpochSec::new(1000));
        world.install_timetable(tt);
        world.set_rt_openboards_enabled(true);
        let epoch = world.epoch();

        let mut bare_ob = RtOverlay::empty();
        bare_ob.snapshot_ts = Some(EpochSec::new(1010));
        bare_ob.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: Some(240),
                state: RealtimeState::Delayed(240),
                stop_events: vec![StopEventRt::from_delays(Some(240), Some(240))],
                update_ts: Some(EpochSec::new(1010)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        assert!(bare_ob.feed_meta.is_empty());
        assert!(!bare_ob.contains_commercial_gated());

        assert!(world.publish_gated_overlay(
            epoch,
            GatedPayload::new_commercial_gated(bare_ob),
            HealthCounters::new(900),
        ));
        assert!(world.overlay().contains_commercial_gated());
        assert!(!world.open_overlay().contains_commercial_gated());
        assert!(world.rt_commercial_gated_active());
    }

    #[test]
    fn failover_primary_only_and_circuit_open_paths_sanitize_terminus_mismatch() {
        let make_terminus_ov = |dep_delay: i32, ts: i64| {
            let mut ov = RtOverlay::empty();
            ov.snapshot_ts = Some(EpochSec::new(ts));
            ov.set_trip(
                TripIdx(0),
                TripRt {
                    trip_delay_sec: None,
                    state: RealtimeState::Early(dep_delay),
                    stop_events: vec![
                        StopEventRt::from_delays(Some(0), Some(0)),
                        StopEventRt::from_delays(Some(0), Some(dep_delay)),
                    ],
                    update_ts: Some(EpochSec::new(ts)),
                    track_overrides: Vec::new(),
                    ..TripRt::NO_DATA
                },
            );
            ov
        };

        // 1. PrimaryOnly: 0/-900 terminus mismatch repaired -> arr=0, dep=None, Scheduled.
        let (tt, tidx) = test_timetable();
        let w_primary = World::new(900, EpochSec::new(1000));
        w_primary.install_timetable(Arc::clone(&tt));
        w_primary.set_rt_merge_mode(RtMergeMode::PrimaryOnly);
        let ep = w_primary.epoch();
        assert!(w_primary.publish_gated_overlay(
            ep,
            GatedPayload::new_commercial_gated(make_terminus_ov(-900, 1010)),
            HealthCounters::new(900),
        ));
        let ov_p = w_primary.overlay();
        assert_eq!(ov_p.arr_delay_sec(tidx, 1), Some(0));
        assert_eq!(ov_p.dep_delay_sec(tidx, 1), None);
        assert_eq!(ov_p.stop_event(tidx, 1).state, RealtimeState::Scheduled);
        assert_eq!(ov_p.trip_state(tidx), RealtimeState::Scheduled);

        // 2. Failover (fresh gated): 0/-900 repaired, while < 15m (0/-600) stays untouched.
        let w_fail = World::new(900, EpochSec::new(1000));
        w_fail.install_timetable(Arc::clone(&tt));
        w_fail.set_rt_merge_mode(RtMergeMode::Failover);
        let ep = w_fail.epoch();
        assert!(w_fail.publish_gated_overlay(
            ep,
            GatedPayload::new_commercial_gated(make_terminus_ov(-900, 1010)),
            HealthCounters::new(900),
        ));
        assert_eq!(w_fail.overlay().dep_delay_sec(tidx, 1), None);
        assert_eq!(w_fail.overlay().trip_state(tidx), RealtimeState::Scheduled);

        assert!(w_fail.publish_gated_overlay(
            ep,
            GatedPayload::new_commercial_gated(make_terminus_ov(-600, 1020)),
            HealthCounters::new(900),
        ));
        assert_eq!(w_fail.overlay().dep_delay_sec(tidx, 1), Some(-600));
        assert_eq!(
            w_fail.overlay().trip_state(tidx),
            RealtimeState::Early(-600)
        );

        // 3. Layered circuit-open (open_base re-combining arr=0 and dep=-900 via history).
        let w_cb = World::new(900, EpochSec::new(1000));
        w_cb.install_timetable(Arc::clone(&tt));
        w_cb.set_rt_merge_mode(RtMergeMode::Layered);
        w_cb.set_rt_openboards_enabled(true);
        w_cb.set_openboards_circuit_open(true);
        let ep = w_cb.epoch();
        let mut t1 = RtOverlay::empty();
        t1.snapshot_ts = Some(EpochSec::new(1010));
        t1.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Scheduled,
                stop_events: vec![
                    StopEventRt::from_delays(Some(0), Some(0)),
                    StopEventRt::from_delays(Some(0), None),
                ],
                update_ts: Some(EpochSec::new(1010)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let mut t2 = RtOverlay::empty();
        t2.snapshot_ts = Some(EpochSec::new(1020));
        t2.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Early(-900),
                stop_events: vec![
                    StopEventRt::from_delays(Some(0), Some(0)),
                    StopEventRt::from_delays(None, Some(-900)),
                ],
                update_ts: Some(EpochSec::new(1020)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        assert!(w_cb.publish_overlay(ep, t1, HealthCounters::new(900)));
        assert!(w_cb.publish_overlay(ep, t2, HealthCounters::new(900)));
        let ov_cb = w_cb.overlay();
        assert_eq!(ov_cb.arr_delay_sec(tidx, 1), Some(0));
        assert_eq!(ov_cb.dep_delay_sec(tidx, 1), None);
        assert_eq!(ov_cb.stop_event(tidx, 1).state, RealtimeState::Scheduled);
        assert_eq!(ov_cb.trip_state(tidx), RealtimeState::Scheduled);
    }

    #[test]
    fn retain_and_backfill_preserves_ifopt_coupling_hints_and_isolates_gated_history() {
        let (tt, tidx) = test_timetable();
        let world = World::new(900, EpochSec::new(1000));
        world.install_timetable(tt);
        world.set_rt_openboards_enabled(true);
        let epoch = world.epoch();

        let ob_ov1 = make_overlay(
            "openboards",
            Some(COMMERCIAL_GATED_TAG),
            1010,
            tidx,
            TripRt {
                state: RealtimeState::Scheduled,
                update_ts: Some(EpochSec::new(1010)),
                platform_ifopt_overrides: vec![(0, "de:08111:6115:0:15".to_string())],
                coupling_hints: vec![RtCouplingHint {
                    kind: RtCouplingKind::TravelsWith,
                    at_pos: 0,
                    partner_category: "RE".to_string(),
                    partner_number: Some("17697".to_string()),
                    partner_line: Some("RE 14b".to_string()),
                    partner_dest_eva: Some("8000096".to_string()),
                    separation_eva: Some("8001071".to_string()),
                    matched_partner_trip: None,
                }],
                vehicle_sequence_available: Some(true),
                ..TripRt::NO_DATA
            },
        );
        assert!(world.publish_gated_overlay(
            epoch,
            GatedPayload::new_commercial_gated(ob_ov1),
            HealthCounters::new(900),
        ));

        // Newer gated update at pos=0 with another pos=1 IFOPT must keep pos=0 IFOPT,
        // coupling_hints, and vehicle_sequence_available, while keeping open_overlay clean.
        let ob_ov2 = make_overlay(
            "openboards",
            Some(COMMERCIAL_GATED_TAG),
            1020,
            tidx,
            TripRt {
                state: RealtimeState::Delayed(60),
                trip_delay_sec: Some(60),
                update_ts: Some(EpochSec::new(1020)),
                platform_ifopt_overrides: vec![(1, "de:08111:6115:0:16".to_string())],
                ..TripRt::NO_DATA
            },
        );
        assert!(world.publish_gated_overlay(
            epoch,
            GatedPayload::new_commercial_gated(ob_ov2),
            HealthCounters::new(900),
        ));

        let served = world.overlay();
        assert_eq!(
            served.live_platform_ifopt_at(tidx, 0),
            Some("de:08111:6115:0:15")
        );
        assert_eq!(
            served.live_platform_ifopt_at(tidx, 1),
            Some("de:08111:6115:0:16")
        );
        let tr = served.trip_rt(tidx).unwrap();
        assert_eq!(tr.coupling_hints.len(), 1);
        assert_eq!(tr.vehicle_sequence_available, Some(true));

        let open = world.open_overlay();
        assert!(!open.contains_commercial_gated());
        assert_eq!(open.live_platform_ifopt_at(tidx, 0), None);
        assert!(open.trip_rt(tidx).is_none());
    }

    #[test]
    fn world_platform_layouts_recompiles_on_install_timetable_with_extras() {
        let (tt, _) = test_timetable();
        let world = World::new(900, EpochSec::new(1000));
        let raw_pl = include_str!("../../../data/platform_layouts.json");
        let cfg = PlatformLayoutsConfig::from_json_str(raw_pl).unwrap();
        let p_swap = PlatformLayoutIndex::parse_hub_platforms_p_swap(include_str!(
            "../../../data/hub_platforms.json"
        ))
        .unwrap();
        let hub_islands =
            crate::config::parse_hub_islands_json(include_str!("../../../data/hub_platforms.json"))
                .unwrap();
        let kopf_keys = PlatformLayoutIndex::parse_kopfbahnhof_keys(include_str!(
            "../../../data/cross_border_stations.json"
        ))
        .unwrap();

        world.set_platform_layouts_with_extras(
            cfg,
            PlatformLayoutsExtras {
                p_swap_by_hub_cat: Some(p_swap),
                hub_islands: Some(hub_islands),
                kopfbahnhof_keys: Some(kopf_keys),
            },
        );
        assert!(world.platform_layouts().is_some());

        world.install_timetable(tt);
        let snap = world.snapshot().unwrap();
        let pl = snap.platform_layouts.as_ref().expect("compiled layouts");
        assert!(pl.stations().len() >= 37);
    }

    #[test]
    fn install_timetable_with_configs_bumps_once_and_readers_never_busy() {
        let (tt, _tidx) = test_timetable();
        let world = Arc::new(World::new(900, EpochSec::new(1000)));
        let tt_cfg = crate::config::parse_transfer_times_json(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../data/transfer_times.json"),
        )
        .unwrap();
        let expected_hubs = tt_cfg.hub_count() as u64;
        let raw_pl = include_str!("../../../data/platform_layouts.json");
        let pl_cfg = PlatformLayoutsConfig::from_json_str(raw_pl).unwrap();

        let e0 = world.epoch();
        let g1 = world.install_timetable_with_configs(
            Arc::clone(&tt),
            Some(tt_cfg.clone()),
            Some((pl_cfg.clone(), PlatformLayoutsExtras::default())),
        );
        assert_eq!(g1, 1);
        assert_eq!(world.current_tt_generation(), 1);
        assert_eq!(world.epoch(), e0 + 2);
        assert_eq!(world.transfer_times_hubs(), expected_hubs);
        assert!(world.platform_layouts().is_some());

        let stop = Arc::new(AtomicBool::new(false));
        let mut readers = Vec::new();
        for _ in 0..4 {
            let w = Arc::clone(&world);
            let s = Arc::clone(&stop);
            readers.push(std::thread::spawn(move || {
                let mut ok_reads = 0u64;
                while !s.load(Ordering::Relaxed) {
                    let snap = w.snapshot().expect("snapshot must not return Busy");
                    assert!(snap.generations.timetable >= 1);
                    ok_reads += 1;
                }
                ok_reads
            }));
        }

        for _ in 0..25 {
            world.install_timetable_with_configs(
                Arc::clone(&tt),
                Some(tt_cfg.clone()),
                Some((pl_cfg.clone(), PlatformLayoutsExtras::default())),
            );
            world.set_transfer_times(tt_cfg.clone());
            world.set_platform_layouts(pl_cfg.clone());
            world
                .set_platform_layouts_with_extras(pl_cfg.clone(), PlatformLayoutsExtras::default());
        }
        stop.store(true, Ordering::Relaxed);
        let total_reads: u64 = readers.into_iter().map(|h| h.join().unwrap()).sum();
        assert!(total_reads > 0);
        assert_eq!(world.snapshot_busy_total(), 0);
    }

    #[test]
    fn overlay_counts_matches_overlay_scans_and_survives_set_transfer_times() {
        let (tt, tidx) = test_timetable();
        let world = World::new(900, EpochSec::new(1000));
        world.install_timetable(tt);
        let epoch = world.epoch();

        let mut ov = RtOverlay::empty();
        ov.snapshot_ts = Some(EpochSec::new(1010));
        ov.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: Some(60),
                state: RealtimeState::Delayed(60),
                stop_events: vec![
                    StopEventRt {
                        state: RealtimeState::Skipped,
                        ..StopEventRt::NO_DATA
                    },
                    StopEventRt {
                        state: RealtimeState::Skipped,
                        ..StopEventRt::NO_DATA
                    },
                ],
                update_ts: Some(EpochSec::new(1010)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        assert!(world.publish_overlay(epoch, ov, HealthCounters::new(900)));
        let served = world.overlay();
        let expected = OverlayCounts {
            cancelled_trips: served.count_cancelled(),
            skipped_stop_events: served.count_skipped_stop_events(),
            trips_with_skipped_stops: served.count_trips_with_skipped_stops(),
        };
        assert_eq!(expected.skipped_stop_events, 2);
        assert_eq!(expected.trips_with_skipped_stops, 1);
        assert_eq!(world.overlay_counts(), expected);
        assert_eq!(world.overlay_cancelled_trips(), expected.cancelled_trips);

        let tt_cfg = crate::config::parse_transfer_times_json(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../data/transfer_times.json"),
        )
        .unwrap();
        world.set_transfer_times(tt_cfg);
        assert_eq!(world.overlay_counts(), expected);
    }

    #[test]
    fn snapshot_busy_total_increments_when_epoch_stays_odd() {
        let (tt, _) = test_timetable();
        let world = World::new(900, EpochSec::new(1000));
        world.install_timetable(tt);
        world.swap_epoch.fetch_add(1, Ordering::SeqCst);
        assert_eq!(world.snapshot().unwrap_err(), SnapshotError::Busy);
        assert_eq!(world.snapshot_busy_total(), 1);
        world.swap_epoch.fetch_add(1, Ordering::SeqCst);
        assert!(world.snapshot().is_ok());
    }

    fn test_horizon_store() -> Arc<crate::horizon::HorizonStore> {
        static TEST_SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "rtr_world_horizon_test_{}_{}",
            std::process::id(),
            TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("agency.txt"),
            "agency_id,agency_name,agency_url,agency_timezone\n80,DB,https://bahn.de,Europe/Berlin\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("stops.txt"),
            "stop_id,stop_name,stop_lat,stop_lon\ns1,Frankfurt Hbf,50.107,8.663\ns2,Muenchen Hbf,48.140,11.558\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("routes.txt"),
            "route_id,agency_id,route_short_name,route_type\nr1,80,ICE 1,101\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("calendar.txt"),
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n\
             daily,1,1,1,1,1,1,1,20270101,20270110\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("trips.txt"),
            "route_id,service_id,trip_id\nr1,daily,t1\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("stop_times.txt"),
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n\
             t1,10:00:00,10:00:00,s1,1\nt1,12:00:00,12:00:00,s2,2\n",
        )
        .unwrap();

        let feed = rtr_ingest::FeedInput::from_dir(
            FeedId::new("delfi").unwrap(),
            OpenLicense::CcBy4,
            &dir,
        );
        let (th, _) = rtr_ingest::TemplateHorizon::from_gtfs_feeds(
            &[feed],
            &rtr_ingest::HorizonOptions::default(),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        Arc::new(crate::horizon::HorizonStore::new(
            Arc::new(th),
            "test".to_string(),
            true,
            1,
            4,
        ))
    }

    #[test]
    fn config_mutations_and_install_invalidate_horizon_cache() {
        let (tt, _) = test_timetable();
        let world = World::new(900, EpochSec::new(1000));
        let horizon = test_horizon_store();
        world.set_horizon(Arc::clone(&horizon));

        let day = NaiveDate::from_ymd_opt(2027, 1, 5).unwrap();
        let populate = || {
            let (tt_cfg, pl, ep) = world.horizon_configs_for(&horizon).unwrap();
            let _ = horizon
                .get_or_materialize_at_epoch(day, false, tt_cfg.as_deref(), pl.as_ref(), Some(ep))
                .unwrap();
            assert_eq!(horizon.cached_day_count(), 1);
            ep
        };

        let tt_cfg = crate::config::parse_transfer_times_json(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../data/transfer_times.json"),
        )
        .unwrap();
        let raw_pl = include_str!("../../../data/platform_layouts.json");
        let pl_cfg = PlatformLayoutsConfig::from_json_str(raw_pl).unwrap();

        // 1. set_transfer_times invalidates horizon cache.
        let ep0 = populate();
        let gen0 = horizon.generation();
        world.set_transfer_times(tt_cfg.clone());
        assert_eq!(horizon.cached_day_count(), 0);
        assert_eq!(horizon.cache_epoch(), ep0 + 1);
        assert_eq!(horizon.generation(), gen0 + 1);

        // 2. set_platform_layouts invalidates horizon cache.
        let ep1 = populate();
        let gen1 = horizon.generation();
        world.set_platform_layouts(pl_cfg.clone());
        assert_eq!(horizon.cached_day_count(), 0);
        assert_eq!(horizon.cache_epoch(), ep1 + 1);
        assert_eq!(horizon.generation(), gen1 + 1);

        // 3. set_platform_layouts_with_extras invalidates horizon cache.
        let ep2 = populate();
        let gen2 = horizon.generation();
        world.set_platform_layouts_with_extras(pl_cfg.clone(), PlatformLayoutsExtras::default());
        assert_eq!(horizon.cached_day_count(), 0);
        assert_eq!(horizon.cache_epoch(), ep2 + 1);
        assert_eq!(horizon.generation(), gen2 + 1);

        // 4. install_timetable_with_configs(None, None) keeps cached horizon entries intact,
        //    whereas Some(...) invalidates them.
        let ep3 = populate();
        let gen3 = horizon.generation();
        world.install_timetable_with_configs(Arc::clone(&tt), None, None);
        assert_eq!(horizon.cached_day_count(), 1);
        assert_eq!(horizon.cache_epoch(), ep3);
        assert_eq!(horizon.generation(), gen3);

        world.install_timetable_with_configs(
            tt,
            Some(tt_cfg),
            Some((pl_cfg, PlatformLayoutsExtras::default())),
        );
        assert_eq!(horizon.cached_day_count(), 0);
        assert_eq!(horizon.cache_epoch(), ep3 + 1);
        assert_eq!(horizon.generation(), gen3 + 1);
    }

    #[test]
    fn horizon_configs_for_stays_seqlock_consistent_and_counts_busy() {
        let (tt, _) = test_timetable();
        let world = Arc::new(World::new(900, EpochSec::new(1000)));
        world.install_timetable(tt);
        let horizon = test_horizon_store();
        world.set_horizon(Arc::clone(&horizon));

        let tt_cfg = crate::config::parse_transfer_times_json(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../data/transfer_times.json"),
        )
        .unwrap();
        let raw_pl = include_str!("../../../data/platform_layouts.json");
        let pl_cfg = PlatformLayoutsConfig::from_json_str(raw_pl).unwrap();

        // Busy error when swap_epoch stays odd.
        world.swap_epoch.fetch_add(1, Ordering::SeqCst);
        assert_eq!(
            world.horizon_configs_for(&horizon).unwrap_err(),
            SnapshotError::Busy
        );
        assert_eq!(world.snapshot_busy_total(), 1);
        world.swap_epoch.fetch_add(1, Ordering::SeqCst);

        // Concurrent readers always see `cache_epoch >= 1` once `set_transfer_times` runs,
        // and never see `Busy` under normal swaps.
        let stop = Arc::new(AtomicBool::new(false));
        let mut readers = Vec::new();
        for _ in 0..4 {
            let w = Arc::clone(&world);
            let h = Arc::clone(&horizon);
            let s = Arc::clone(&stop);
            readers.push(std::thread::spawn(move || {
                let mut prev_ep = 0u64;
                let mut reads = 0u64;
                while !s.load(Ordering::Relaxed) {
                    let (cfg, pl, ep) = w
                        .horizon_configs_for(&h)
                        .expect("horizon_configs_for must not return Busy");
                    assert!(
                        ep >= prev_ep,
                        "cache_epoch regressed from {prev_ep} to {ep}"
                    );
                    if ep > 0 {
                        assert!(cfg.is_some() || pl.is_some());
                    }
                    prev_ep = ep;
                    reads += 1;
                }
                reads
            }));
        }

        for _ in 0..20 {
            world.set_transfer_times(tt_cfg.clone());
            world.set_platform_layouts(pl_cfg.clone());
        }
        stop.store(true, Ordering::Relaxed);
        let total: u64 = readers.into_iter().map(|r| r.join().unwrap()).sum();
        assert!(total > 0);
        assert_eq!(world.snapshot_busy_total(), 1);
    }

    #[test]
    fn install_timetable_with_bundle_commits_static_gtfs_meta_before_notify() {
        let (tt, _) = test_timetable();
        let world = Arc::new(World::new(900, EpochSec::new(1000)));
        let observed = Arc::new(Mutex::new(None));

        let w_hook = Arc::clone(&world);
        let obs_hook = Arc::clone(&observed);
        world.set_event_hook(Arc::new(move || {
            let snap = w_hook.observability_snapshot(EpochSec::new(2050));
            *obs_hook.lock().unwrap() = Some((w_hook.current_tt_generation(), snap));
        }));

        let meta = StaticGtfsLoadMeta {
            loaded_ts: 2000,
            dates: vec!["2026-12-23".to_string(), "2026-12-24".to_string()],
            min_date: Some("2026-12-23".to_string()),
            max_date: Some("2026-12-24".to_string()),
            days_remaining: 1,
        };
        let generation = world.install_timetable_with_bundle(tt, None, None, Some(meta));
        assert_eq!(generation, 1);

        let (hook_gen, hook_snap) = observed
            .lock()
            .unwrap()
            .take()
            .expect("notify_event hook must have fired");
        assert_eq!(hook_gen, 1);
        assert_eq!(hook_snap.static_gtfs_loaded_ts, 2000);
        assert_eq!(hook_snap.static_gtfs_age_sec, Some(50));
        assert_eq!(hook_snap.static_gtfs_days_remaining, 1);
        assert_eq!(
            hook_snap.static_gtfs_min_date.as_deref(),
            Some("2026-12-23")
        );
        assert_eq!(
            hook_snap.static_gtfs_max_date.as_deref(),
            Some("2026-12-24")
        );
        assert_eq!(
            hook_snap.loaded_service_dates,
            vec!["2026-12-23".to_string(), "2026-12-24".to_string()]
        );
    }

    #[test]
    fn observability_snapshot_never_sees_torn_static_gtfs_meta_under_concurrent_swaps() {
        let (tt, _) = test_timetable();
        let world = Arc::new(World::new(900, EpochSec::new(1000)));
        let make_meta = |idx: usize| {
            let d = format!("2027-{:02}-{:02}", (idx / 28) + 1, (idx % 28) + 1);
            StaticGtfsLoadMeta {
                loaded_ts: 2000 + i64::try_from(idx).unwrap(),
                dates: vec![d.clone()],
                min_date: Some(d.clone()),
                max_date: Some(d),
                days_remaining: i64::try_from(idx).unwrap(),
            }
        };
        world.install_timetable_with_bundle(Arc::clone(&tt), None, None, Some(make_meta(0)));

        let stop = Arc::new(AtomicBool::new(false));
        let mut readers = Vec::new();
        for _ in 0..4 {
            let w = Arc::clone(&world);
            let s = Arc::clone(&stop);
            readers.push(std::thread::spawn(move || {
                let mut reads = 0u64;
                while !s.load(Ordering::Relaxed) {
                    let snap = w.observability_snapshot(EpochSec::new(10_000));
                    let idx = usize::try_from(snap.static_gtfs_loaded_ts - 2000).unwrap();
                    let expected_d = format!("2027-{:02}-{:02}", (idx / 28) + 1, (idx % 28) + 1);
                    assert_eq!(snap.static_gtfs_days_remaining, i64::try_from(idx).unwrap());
                    assert_eq!(
                        snap.static_gtfs_min_date.as_deref(),
                        Some(expected_d.as_str())
                    );
                    assert_eq!(
                        snap.static_gtfs_max_date.as_deref(),
                        Some(expected_d.as_str())
                    );
                    assert_eq!(snap.loaded_service_dates, vec![expected_d]);
                    reads += 1;
                }
                reads
            }));
        }

        for idx in 1..=30 {
            world.install_timetable_with_bundle(Arc::clone(&tt), None, None, Some(make_meta(idx)));
        }
        stop.store(true, Ordering::Relaxed);
        let total: u64 = readers.into_iter().map(|r| r.join().unwrap()).sum();
        assert!(total > 0);
    }
}
