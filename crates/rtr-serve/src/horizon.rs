//! Lazy on-demand future-date routing backed by [`rtr_ingest::TemplateHorizon`].
//!
//! Keeps the hot live [`Timetable`] small (rolling `today..today+2`, full RT &
//! ML) while serving any future date covered by the compact template index
//! (e.g. official DELFI's full 117-day `2026-12-05..2027-03-31` span) inside
//! a bounded LRU cache of materialized per-day [`Timetable`] snapshots.
//!
//! Supports both:
//! - **Same-namespace** mode (e.g. primary DELFI + horizon DELFI, or `gtfs.de`
//!   primary + `gtfs.de` horizon): exact `ClusterId` match.
//! - **Cross-namespace** hybrid mode (e.g. `gtfs.de` primary + official DELFI
//!   horizon): resolves origin/destination clusters via IFOPT/global_ref,
//!   normalized station name + Haversine distance, token overlap, and tight
//!   geo proximity — keeping saved commutes, URLs, and `realtime.gtfs.de`
//!   matching 100% intact.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use chrono::NaiveDate;
use rtr_core::{ClusterId, EpochSec, JourneyUidV2, StopId, TripId};
use rtr_ingest::{
    TemplateHorizon, ifopt_station_prefix, normalize_ifopt_ref, normalize_station_name,
};
use rtr_routing::{
    CompiledHubTransfers, OverlayExtraRoutes, PlatformLayoutIndex, TimetableCouplingIndex,
};
use rtr_timetable::{ClusterIdx, RtOverlay, Timetable, TripIdx, haversine_m};

use crate::config::TransferTimesConfig;
use crate::error::ApiError;
use crate::forecast::{ForecastSnapshot, FutureForecastCache};
use crate::world::{
    CorridorCache, Generations, StaticCorridorPair, WorldSnapshot, build_trip_juids_and_map,
};

/// Default maximum materialized horizon days kept in LRU memory.
pub const DEFAULT_HORIZON_CACHE_DAYS: usize = 4;

/// Maximum Haversine distance (m) for exact normalized station-name matching.
const EXACT_NAME_MAX_M: f64 = 500.0;
/// Maximum Haversine distance (m) for token-overlap station-name matching.
const TOKEN_OVERLAP_MAX_M: f64 = 250.0;
/// Maximum Haversine distance (m) for pure coordinate fallback matching.
const TIGHT_GEO_MAX_M: f64 = 150.0;

/// Cache key distinguishing single-day (`[date]`) from overnight-extended
/// (`[date, date+1]`) materialized timetables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct HorizonCacheKey {
    date: NaiveDate,
    include_next_day: bool,
}

/// One materialized schedule-only horizon day wrapped for [`WorldSnapshot`].
pub struct CachedHorizonDay {
    pub date: NaiveDate,
    pub include_next_day: bool,
    pub timetable: Arc<Timetable>,
    pub overlay: Arc<RtOverlay>,
    pub extra_routes: Arc<OverlayExtraRoutes>,
    pub route_max_pos_delay: Arc<Vec<i32>>,
    pub route_max_neg_delay: Arc<Vec<i32>>,
    pub coupling_index: Arc<TimetableCouplingIndex>,
    pub static_corridors: Arc<StaticCorridorPair>,
    pub hub_transfers: Option<Arc<CompiledHubTransfers>>,
    pub platform_layouts: Option<Arc<PlatformLayoutIndex>>,
    pub trip_juids: Arc<Vec<Option<JourneyUidV2>>>,
    pub trips_by_juid: Arc<HashMap<JourneyUidV2, Vec<TripIdx>>>,
    pub corridor_cache: Arc<CorridorCache>,
    pub future_forecasts: Mutex<FutureForecastCache>,
    pub future_score_lock: Mutex<()>,
}

#[derive(Default)]
struct HorizonCacheState {
    epoch: u64,
    entries: VecDeque<(HorizonCacheKey, Arc<CachedHorizonDay>)>,
    inflight: HashMap<HorizonCacheKey, Arc<Mutex<()>>>,
}

/// Thread-safe bounded LRU store over a compact [`TemplateHorizon`].
pub struct HorizonStore {
    horizon: Arc<TemplateHorizon>,
    source_label: String,
    same_namespace: bool,
    generation: AtomicU64,
    max_cached_days: usize,
    cache: Mutex<HorizonCacheState>,
}

impl std::fmt::Debug for HorizonStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HorizonStore")
            .field("source_label", &self.source_label)
            .field("same_namespace", &self.same_namespace)
            .field("generation", &self.generation())
            .field("template_trips", &self.horizon.template_trip_count())
            .finish_non_exhaustive()
    }
}

impl HorizonStore {
    pub fn new(
        horizon: Arc<TemplateHorizon>,
        source_label: String,
        same_namespace: bool,
        generation: u64,
        max_cached_days: usize,
    ) -> Self {
        Self {
            horizon,
            source_label,
            same_namespace,
            generation: AtomicU64::new(generation),
            max_cached_days: max_cached_days.max(1),
            cache: Mutex::new(HorizonCacheState::default()),
        }
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub fn cache_epoch(&self) -> u64 {
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .epoch
    }

    /// Clears cached horizon days and bumps `epoch` and `generation`, returning
    /// the displaced day `Arc`s so callers holding an outer seqlock can drop
    /// heavy allocations after releasing locks.
    pub(crate) fn invalidate_cache_deferred(&self) -> (u64, Vec<Arc<CachedHorizonDay>>) {
        let displaced = {
            let mut guard = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
            guard.epoch = guard.epoch.saturating_add(1);
            guard.entries.drain(..).map(|(_, day)| day).collect()
        };
        let new_gen = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        (new_gen, displaced)
    }

    /// Drops all materialized cached days and bumps generation (e.g. after
    /// `transfer_times.json` or `platform_layouts.json` changes without
    /// replacing the underlying DELFI zip).
    pub fn invalidate_cache(&self) -> u64 {
        let (new_gen, displaced) = self.invalidate_cache_deferred();
        drop(displaced);
        new_gen
    }

    pub fn source_label(&self) -> &str {
        &self.source_label
    }

    pub fn same_namespace(&self) -> bool {
        self.same_namespace
    }

    pub fn template_trip_count(&self) -> usize {
        self.horizon.template_trip_count()
    }

    pub fn date_bounds(&self) -> Option<(NaiveDate, NaiveDate)> {
        self.horizon.date_bounds()
    }

    pub fn date_bounds_iso(&self) -> (Option<String>, Option<String>) {
        match self.horizon.date_bounds() {
            Some((min_d, max_d)) => (
                Some(min_d.format("%Y-%m-%d").to_string()),
                Some(max_d.format("%Y-%m-%d").to_string()),
            ),
            None => (None, None),
        }
    }

    pub fn active_date_count(&self) -> usize {
        self.horizon.active_dates().len()
    }

    #[inline]
    pub fn covers_date(&self, date: NaiveDate) -> bool {
        self.horizon.covers_date(date)
    }

    /// Returns the number of currently materialized days in the LRU cache.
    pub fn cached_day_count(&self) -> usize {
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entries
            .len()
    }

    fn lookup_cached_locked(
        entries: &mut VecDeque<(HorizonCacheKey, Arc<CachedHorizonDay>)>,
        key: HorizonCacheKey,
        want_next: bool,
    ) -> Option<Arc<CachedHorizonDay>> {
        if let Some(pos) = entries.iter().position(|(k, _)| *k == key)
            && let Some(entry) = entries.remove(pos)
        {
            let out = Arc::clone(&entry.1);
            entries.push_back(entry);
            return Some(out);
        }
        // If we already cached `(date, include_next_day: true)`, reuse it for single-day reads.
        if !want_next {
            let sup_key = HorizonCacheKey {
                date: key.date,
                include_next_day: true,
            };
            if let Some(pos) = entries.iter().position(|(k, _)| *k == sup_key)
                && let Some(entry) = entries.remove(pos)
            {
                let out = Arc::clone(&entry.1);
                entries.push_back(entry);
                return Some(out);
            }
        }
        None
    }

    /// Fetches a cached day or materializes it synchronously (call on
    /// `spawn_blocking`, never on the Tokio async runtime thread).
    /// Uses per-key single-flight serialization so concurrent cold misses for
    /// the same date materialize once instead of spiking RSS.
    pub fn get_or_materialize(
        &self,
        date: NaiveDate,
        include_next_day: bool,
        transfer_times: Option<&TransferTimesConfig>,
        platform_layouts: Option<&Arc<PlatformLayoutIndex>>,
    ) -> Result<Arc<CachedHorizonDay>, ApiError> {
        self.get_or_materialize_at_epoch(
            date,
            include_next_day,
            transfer_times,
            platform_layouts,
            None,
        )
    }

    /// Like [`Self::get_or_materialize`], but only inserts the newly
    /// materialized day into the LRU cache when `guard.epoch` still matches
    /// `expected_epoch` (or the local `start_epoch` if `None`), preventing
    /// stale pre-swap configs from poisoning a post-invalidation cache epoch.
    pub fn get_or_materialize_at_epoch(
        &self,
        date: NaiveDate,
        include_next_day: bool,
        transfer_times: Option<&TransferTimesConfig>,
        platform_layouts: Option<&Arc<PlatformLayoutIndex>>,
        expected_epoch: Option<u64>,
    ) -> Result<Arc<CachedHorizonDay>, ApiError> {
        let want_next = include_next_day
            && date
                .succ_opt()
                .is_some_and(|next| self.horizon.covers_date(next));
        let key = HorizonCacheKey {
            date,
            include_next_day: want_next,
        };
        let key_lock = {
            let mut guard = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(hit) = Self::lookup_cached_locked(&mut guard.entries, key, want_next) {
                return Ok(hit);
            }
            Arc::clone(
                guard
                    .inflight
                    .entry(key)
                    .or_insert_with(|| Arc::new(Mutex::new(()))),
            )
        };

        let _flight = key_lock.lock().unwrap_or_else(PoisonError::into_inner);
        let start_epoch = {
            let mut guard = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(hit) = Self::lookup_cached_locked(&mut guard.entries, key, want_next) {
                return Ok(hit);
            }
            guard.epoch
        };
        let target_epoch = expected_epoch.unwrap_or(start_epoch);

        let mut dates = vec![date];
        if want_next && let Some(next_d) = date.succ_opt() {
            dates.push(next_d);
        }
        let carryover = date.pred_opt();
        let build_res =
            (|| -> Result<Arc<CachedHorizonDay>, ApiError> {
                let tt = Arc::new(self.horizon.materialize_dates(&dates, carryover).map_err(
                    |e| ApiError::Internal(format!("horizon materialization failed: {e}")),
                )?);
                let compiled_hubs = transfer_times
                    .map(|cfg| Arc::new(cfg.to_hub_transfer_rules().compile_for(&tt)));
                let couplings = Arc::new(TimetableCouplingIndex::build(&tt));
                let static_corridors = Arc::new(StaticCorridorPair::build(
                    &tt,
                    compiled_hubs.as_deref(),
                    &couplings,
                ));
                let (trip_juids, trips_by_juid) = build_trip_juids_and_map(&tt);
                Ok(Arc::new(CachedHorizonDay {
                    date,
                    include_next_day: want_next,
                    timetable: tt,
                    overlay: Arc::new(RtOverlay::empty()),
                    extra_routes: Arc::new(OverlayExtraRoutes::default()),
                    route_max_pos_delay: Arc::new(Vec::new()),
                    route_max_neg_delay: Arc::new(Vec::new()),
                    coupling_index: couplings,
                    static_corridors,
                    hub_transfers: compiled_hubs,
                    platform_layouts: platform_layouts.cloned(),
                    trip_juids: Arc::new(trip_juids),
                    trips_by_juid: Arc::new(trips_by_juid),
                    corridor_cache: Arc::new(CorridorCache::default()),
                    future_forecasts: Mutex::new(FutureForecastCache::default()),
                    future_score_lock: Mutex::new(()),
                }))
            })();

        let mut guard = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        if guard
            .inflight
            .get(&key)
            .is_some_and(|cur| Arc::ptr_eq(cur, &key_lock))
        {
            guard.inflight.remove(&key);
        }
        let day = build_res?;
        if guard.epoch == target_epoch {
            if let Some(pos) = guard.entries.iter().position(|(k, _)| *k == key) {
                guard.entries.remove(pos);
            }
            while guard.entries.len() >= self.max_cached_days {
                guard.entries.pop_front();
            }
            guard.entries.push_back((key, Arc::clone(&day)));
        }
        Ok(day)
    }

    /// Wraps a materialized [`CachedHorizonDay`] into a schedule-only
    /// [`WorldSnapshot`] (zero RT overlay; preserves model availability metadata
    /// with zero predictions so future dates report `beyond_horizon` rather than
    /// `model_unavailable` when a live model is healthy).
    pub fn snapshot_for_day(
        &self,
        day: &CachedHorizonDay,
        now: EpochSec,
        base_forecast: Option<&ForecastSnapshot>,
    ) -> WorldSnapshot {
        let forecast = match base_forecast {
            Some(bf) => {
                use rtr_routing::ForecastSource;
                let meta = bf.meta();
                if meta.availability == rtr_routing::ForecastAvailability::Available {
                    let empty = rtr_routing::InMemoryForecastSource::new(meta.clone());
                    Arc::new(ForecastSnapshot::new(
                        bf.generation,
                        bf.loaded_at,
                        "horizon_empty",
                        Arc::new(empty),
                    ))
                } else {
                    Arc::new(ForecastSnapshot::none(0, now))
                }
            }
            None => Arc::new(ForecastSnapshot::none(0, now)),
        };
        let fc_gen = forecast.generation;
        WorldSnapshot {
            timetable: Arc::clone(&day.timetable),
            overlay: Arc::clone(&day.overlay),
            extra_routes: Arc::clone(&day.extra_routes),
            route_max_pos_delay: Arc::clone(&day.route_max_pos_delay),
            route_max_neg_delay: Arc::clone(&day.route_max_neg_delay),
            coupling_index: Arc::clone(&day.coupling_index),
            static_corridors: Arc::clone(&day.static_corridors),
            forecast,
            hub_transfers: day.hub_transfers.clone(),
            platform_layouts: day.platform_layouts.clone(),
            trip_juids: Arc::clone(&day.trip_juids),
            trips_by_juid: Arc::clone(&day.trips_by_juid),
            corridor_cache: Arc::clone(&day.corridor_cache),
            cancelled_trips: 0,
            generations: Generations {
                timetable: self.generation(),
                overlay: 0,
                forecast: fc_gen,
            },
        }
    }

    /// Searches currently cached horizon days for `(trip_id, juid, date)`.
    pub fn find_trip_in_cached(
        &self,
        trip_id_raw: Option<&str>,
        juid_raw: Option<&str>,
        date: Option<NaiveDate>,
        now: EpochSec,
        base_forecast: Option<&ForecastSnapshot>,
    ) -> Option<(WorldSnapshot, TripIdx, Option<JourneyUidV2>)> {
        self.find_trip_in_cached_with_day(trip_id_raw, juid_raw, date, now, base_forecast)
            .map(|(_, snap, tidx, juid)| (snap, tidx, juid))
    }

    /// Like [`Self::find_trip_in_cached`], but also returns the owning
    /// [`CachedHorizonDay`] so callers can read/populate its per-day future ML cache.
    pub fn find_trip_in_cached_with_day(
        &self,
        trip_id_raw: Option<&str>,
        juid_raw: Option<&str>,
        date: Option<NaiveDate>,
        now: EpochSec,
        base_forecast: Option<&ForecastSnapshot>,
    ) -> Option<(
        Arc<CachedHorizonDay>,
        WorldSnapshot,
        TripIdx,
        Option<JourneyUidV2>,
    )> {
        let guard = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        let candidates: Vec<Arc<CachedHorizonDay>> = guard
            .entries
            .iter()
            .rev()
            .filter(|(k, _)| {
                date.is_none_or(|d| {
                    k.date == d || (k.include_next_day && k.date.succ_opt() == Some(d))
                })
            })
            .map(|(_, d)| Arc::clone(d))
            .collect();
        drop(guard);

        for day in candidates {
            if let Some((tidx, juid)) = find_trip_on_tt(
                &day.timetable,
                &day.trip_juids,
                &day.trips_by_juid,
                trip_id_raw,
                juid_raw,
                date,
            ) {
                let snap = self.snapshot_for_day(&day, now, base_forecast);
                return Some((day, snap, tidx, juid));
            }
        }
        None
    }
}

fn find_trip_on_tt(
    tt: &Timetable,
    trip_juids: &[Option<JourneyUidV2>],
    trips_by_juid: &HashMap<JourneyUidV2, Vec<TripIdx>>,
    trip_id_raw: Option<&str>,
    juid_raw: Option<&str>,
    date: Option<NaiveDate>,
) -> Option<(TripIdx, Option<JourneyUidV2>)> {
    if let Some(raw) = trip_id_raw
        && let Ok(tid) = TripId::new(raw)
    {
        let found = match date {
            Some(d) => tt
                .trip_idx(&tid, d)
                .or_else(|| tt.trip_instances(&tid).first().copied()),
            None => tt.trip_instances(&tid).first().copied(),
        };
        if let Some(tidx) = found {
            let juid = trip_juids.get(tidx.idx()).cloned().flatten();
            return Some((tidx, juid));
        }
    }
    let wanted_juid = juid_raw
        .or_else(|| trip_id_raw.filter(|s| s.starts_with("jv2_")))
        .and_then(|s| JourneyUidV2::parse(s).ok());
    if let Some(ref target) = wanted_juid
        && let Some(matches) = trips_by_juid.get(target)
    {
        let picked = match date {
            Some(d) => matches
                .iter()
                .copied()
                .find(|&tidx| tt.trip(tidx).is_some_and(|t| t.service_date == d))
                .or_else(|| matches.first().copied()),
            None => matches.first().copied(),
        };
        if let Some(tidx) = picked {
            return Some((tidx, Some(target.clone())));
        }
    }
    None
}

fn cluster_served_count(tt: &Timetable, cidx: ClusterIdx) -> usize {
    tt.cluster_served_stops(cidx).count()
}

fn cluster_ifopt_prefixes(tt: &Timetable, cidx: ClusterIdx) -> HashSet<String> {
    let mut out = HashSet::new();
    let Some(cl) = tt.cluster(cidx) else {
        return out;
    };
    for &sidx in &cl.members {
        let Some(stop) = tt.stop(sidx) else {
            continue;
        };
        if let Some(ref gr) = stop.global_ref
            && let Some(pref) = ifopt_station_prefix(gr)
        {
            out.insert(pref);
        }
        if let Some(pref) = ifopt_station_prefix(stop.id.as_str()) {
            out.insert(pref);
        }
        if let Some(norm) = normalize_ifopt_ref(stop.id.as_str())
            && !norm.is_empty()
        {
            out.insert(norm);
        }
    }
    out
}

fn is_generic_station_token(tok: &str) -> bool {
    matches!(
        tok,
        "hbf"
            | "bf"
            | "s"
            | "u"
            | "su"
            | "bahn"
            | "nord"
            | "sued"
            | "ost"
            | "west"
            | "mitte"
            | "tief"
            | "ober"
            | "unter"
    )
}

fn token_overlap_score(a_tokens: &HashSet<&str>, b_norm: &str) -> (usize, usize) {
    let mut shared = 0usize;
    let mut non_generic = 0usize;
    for tok in b_norm.split_whitespace() {
        if a_tokens.contains(tok) {
            shared = shared.saturating_add(1);
            if !is_generic_station_token(tok) {
                non_generic = non_generic.saturating_add(1);
            }
        }
    }
    (shared, non_generic)
}

/// Maps a `ClusterId` from the primary live [`Timetable`] onto the equivalent
/// `ClusterId` on a horizon [`Timetable`].
///
/// Tiered resolution:
/// 1. Exact `ClusterId` match (same namespace).
/// 2. Exact `anchor_id` `StopId` match.
/// 3. Normalized IFOPT station-prefix match (e.g. `de:06412:10`).
/// 4. Exact `normalize_station_name` match within 500 m Haversine.
/// 5. Token-overlap match within 250 m Haversine.
/// 6. Closest served cluster within 150 m Haversine.
pub fn resolve_cluster_on_horizon(
    primary_tt: &Timetable,
    primary_cluster_id: &ClusterId,
    horizon_tt: &Timetable,
) -> Option<ClusterId> {
    if horizon_tt.cluster_idx(primary_cluster_id).is_some() {
        return Some(primary_cluster_id.clone());
    }
    if let Ok(anchor_sid) = StopId::new(primary_cluster_id.anchor_id().as_str())
        && let Some(sidx) = horizon_tt.stop_idx(&anchor_sid)
        && let Some(cid) = horizon_tt.cluster_id_of(sidx)
    {
        return Some(cid.clone());
    }

    let p_cidx = primary_tt.cluster_idx(primary_cluster_id)?;
    let p_cluster = primary_tt.cluster(p_cidx)?;
    let p_lat = p_cluster.lat;
    let p_lon = p_cluster.lon;
    let p_norm = normalize_station_name(&p_cluster.name);
    let p_ifopts = cluster_ifopt_prefixes(primary_tt, p_cidx);

    if !p_ifopts.is_empty() {
        let mut best_ifopt: Option<(usize, f64, &ClusterId)> = None;
        for (i, hc) in horizon_tt.clusters().iter().enumerate() {
            let hcidx = ClusterIdx(i as u32);
            let h_ifopts = cluster_ifopt_prefixes(horizon_tt, hcidx);
            if h_ifopts.iter().any(|pref| p_ifopts.contains(pref)) {
                let served = cluster_served_count(horizon_tt, hcidx);
                let has_served = served > 0;
                let dist = haversine_m(p_lat, p_lon, hc.lat, hc.lon);
                let replace = best_ifopt.is_none_or(|(b_served, b_dist, _)| {
                    let b_has = b_served > 0;
                    if has_served != b_has {
                        has_served
                    } else if (dist - b_dist).abs() > 1.0 {
                        dist < b_dist
                    } else {
                        served > b_served
                    }
                });
                if replace {
                    best_ifopt = Some((served, dist, &hc.id));
                }
            }
        }
        if let Some((_, dist, cid)) = best_ifopt
            && dist <= 2_000.0
        {
            return Some(cid.clone());
        }
    }

    let p_tokens: HashSet<&str> = p_norm.split_whitespace().collect();
    let mut best_exact: Option<(bool, f64, usize, &ClusterId)> = None;
    let mut best_token: Option<(bool, usize, f64, usize, &ClusterId)> = None;
    let mut best_geo: Option<(f64, usize, &ClusterId)> = None;

    for (i, hc) in horizon_tt.clusters().iter().enumerate() {
        let dist = haversine_m(p_lat, p_lon, hc.lat, hc.lon);
        if dist > EXACT_NAME_MAX_M {
            continue;
        }
        let hcidx = ClusterIdx(i as u32);
        let served = cluster_served_count(horizon_tt, hcidx);
        let has_served = served > 0;
        let h_norm = normalize_station_name(&hc.name);

        if !p_norm.is_empty() && h_norm == p_norm {
            let replace = best_exact.is_none_or(|(bs, bd, bcnt, _)| {
                if has_served != bs {
                    has_served
                } else if (dist - bd).abs() > 1.0 {
                    dist < bd
                } else {
                    served > bcnt
                }
            });
            if replace {
                best_exact = Some((has_served, dist, served, &hc.id));
            }
            continue;
        }

        if dist <= TOKEN_OVERLAP_MAX_M && !p_tokens.is_empty() && !h_norm.is_empty() {
            let (shared, non_generic) = token_overlap_score(&p_tokens, &h_norm);
            if shared >= 2 || non_generic >= 1 {
                let replace = best_token.is_none_or(|(bs, bsh, bd, bcnt, _)| {
                    if has_served != bs {
                        has_served
                    } else if shared != bsh {
                        shared > bsh
                    } else if (dist - bd).abs() > 1.0 {
                        dist < bd
                    } else {
                        served > bcnt
                    }
                });
                if replace {
                    best_token = Some((has_served, shared, dist, served, &hc.id));
                }
            }
        }

        if dist <= TIGHT_GEO_MAX_M && has_served {
            let replace = best_geo.is_none_or(|(bd, bcnt, _)| {
                if (dist - bd).abs() > 1.0 {
                    dist < bd
                } else {
                    served > bcnt
                }
            });
            if replace {
                best_geo = Some((dist, served, &hc.id));
            }
        }
    }

    best_exact
        .map(|(_, _, _, cid)| cid.clone())
        .or_else(|| best_token.map(|(_, _, _, _, cid)| cid.clone()))
        .or_else(|| best_geo.map(|(_, _, cid)| cid.clone()))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use rtr_core::{ClusterEpoch, FeedId, LevelTag, OpenLicense, TzId};
    use rtr_timetable::{LocationKind, RawStop, TimetableBuilder, TransferPolicy};

    fn make_tt(stops: &[(&str, &str, f64, f64, Option<&str>)]) -> Timetable {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let f = b
            .add_feed(
                FeedId::new("test").unwrap(),
                OpenLicense::CcBy4,
                None,
                "abc".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        for &(id, name, lat, lon, gref) in stops {
            b.add_stop(RawStop {
                feed: f,
                id: StopId::new(id).unwrap(),
                name: name.to_string(),
                lat,
                lon,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: gref.map(str::to_string),
            })
            .unwrap();
        }
        b.build().unwrap()
    }

    #[test]
    fn resolves_cross_namespace_clusters_by_ifopt_name_and_geo() {
        let primary = make_tt(&[
            (
                "gtfsde_ffm",
                "Frankfurt (Main) Hbf",
                50.1071,
                8.6638,
                Some("de:06412:10"),
            ),
            ("gtfsde_deutz", "Köln Messe/Deutz", 50.9409, 6.9750, None),
            ("gtfsde_muc", "München Hbf", 48.1402, 11.5583, None),
        ]);
        let horizon = make_tt(&[
            (
                "de:06412:10:15:3",
                "Frankfurt(Main)Hbf",
                50.1072,
                8.6639,
                None,
            ),
            (
                "de:05315:2:1:1",
                "Köln Messe/Deutz Bf",
                50.9410,
                6.9751,
                None,
            ),
            (
                "de:09162:100:1:1",
                "Munich Central Station",
                48.14025,
                11.55835,
                None,
            ),
        ]);

        let p_ffm = primary
            .cluster_id_of(primary.stop_idx_str("gtfsde_ffm").unwrap())
            .unwrap();
        let h_ffm = resolve_cluster_on_horizon(&primary, p_ffm, &horizon).unwrap();
        assert_eq!(h_ffm.anchor_id().as_str(), "de:06412:10:15:3");

        let p_deutz = primary
            .cluster_id_of(primary.stop_idx_str("gtfsde_deutz").unwrap())
            .unwrap();
        let h_deutz = resolve_cluster_on_horizon(&primary, p_deutz, &horizon).unwrap();
        assert_eq!(h_deutz.anchor_id().as_str(), "de:05315:2:1:1");

        // Pure geo match requires served stops on target; unserved falls back to None.
        let p_muc = primary
            .cluster_id_of(primary.stop_idx_str("gtfsde_muc").unwrap())
            .unwrap();
        assert!(resolve_cluster_on_horizon(&primary, p_muc, &horizon).is_none());
    }

    #[test]
    fn token_overlap_rejects_single_generic_token_match() {
        let primary = make_tt(&[("p_a", "Süd Hbf", 50.0, 8.0, None)]);
        let horizon = make_tt(&[("h_b", "Nord Hbf", 50.001, 8.001, None)]);
        let p_a = primary
            .cluster_id_of(primary.stop_idx_str("p_a").unwrap())
            .unwrap();
        assert!(
            resolve_cluster_on_horizon(&primary, p_a, &horizon).is_none(),
            "single generic token 'hbf' must not match unrelated stops"
        );
    }

    fn make_test_horizon_store() -> HorizonStore {
        static TEST_SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "rtr_horizon_test_{}_{}",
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
        let (th, _) =
            TemplateHorizon::from_gtfs_feeds(&[feed], &rtr_ingest::HorizonOptions::default())
                .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        HorizonStore::new(Arc::new(th), "test".to_string(), true, 1, 4)
    }

    #[test]
    fn get_or_materialize_at_epoch_does_not_poison_cache_on_stale_epoch() {
        let store = make_test_horizon_store();
        let day = NaiveDate::from_ymd_opt(2027, 1, 5).unwrap();
        let stale_epoch = store.cache_epoch();

        // Simulate a concurrent config invalidation bumping cache epoch E0 -> E1.
        let (gen_after, displaced) = store.invalidate_cache_deferred();
        assert_eq!(gen_after, 2);
        assert!(displaced.is_empty());
        let current_epoch = store.cache_epoch();
        assert_eq!(current_epoch, stale_epoch + 1);

        // Stale-epoch request still gets its own materialized day, without
        // inserting it into `guard.entries` at the newer epoch.
        let stale_day = store
            .get_or_materialize_at_epoch(day, false, None, None, Some(stale_epoch))
            .unwrap();
        assert_eq!(stale_day.date, day);
        assert_eq!(store.cached_day_count(), 0);

        // Current-epoch request populates the cache normally.
        let fresh_day = store
            .get_or_materialize_at_epoch(day, false, None, None, Some(current_epoch))
            .unwrap();
        assert_eq!(store.cached_day_count(), 1);
        assert!(!Arc::ptr_eq(&stale_day, &fresh_day));

        // Subsequent lookup hits the cached entry.
        let hit = store
            .get_or_materialize_at_epoch(day, false, None, None, Some(current_epoch))
            .unwrap();
        assert!(Arc::ptr_eq(&fresh_day, &hit));

        // Deferred invalidation returns displaced days and bumps epoch/gen.
        let (gen_after_2, displaced_2) = store.invalidate_cache_deferred();
        assert_eq!(gen_after_2, 3);
        assert_eq!(store.cache_epoch(), current_epoch + 1);
        assert_eq!(store.cached_day_count(), 0);
        assert_eq!(displaced_2.len(), 1);
        assert!(Arc::ptr_eq(displaced_2.first().unwrap(), &fresh_day));
    }
}
