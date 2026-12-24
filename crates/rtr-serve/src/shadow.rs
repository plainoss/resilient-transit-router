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

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use arc_swap::{ArcSwap, ArcSwapOption};
use rtr_core::{EpochSec, QueryRequest};
use rtr_routing::{
    BoardingScoringContext, CandidateItinerary, NoopFormationProvider, RouteResponse,
    RoutingConfig, RoutingPool, TimetableRtView, discover_candidates_with_corridor,
    score_candidates_with_context,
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

/// Shared pre-MC candidate cap so both foreground `/api/route` and shadow
/// challenger comparisons evaluate the exact same candidate subset.
pub(crate) const MAX_PRE_MC_CANDIDATES: usize = 64;
const MIN_TRANSFER_RESERVE: usize = 16;

/// Prunes extreme detours and caps candidates before running Student-t MC.
///
/// Guarantees:
/// - Never drops all candidates (falls back to all candidates when every leg is unavailable).
/// - Uses effective RT arrival/duration rather than stale scheduled times.
/// - Always preserves `sim`-touched candidates first.
/// - Reserves up to `cap / 4` (when `cap >= 10`) earliest primary canceled
///   representatives — the single best per `(eff_dep_min, eff_arr_min)` slot —
///   so canceled-trip recall survives `pre_mc_cap` even on busy corridors.
/// - Preserves up to `MIN_TRANSFER_RESERVE` lowest-transfer non-unavailable candidates
///   so slower-but-safer direct trains within the detour bound reach MC scoring.
pub(crate) fn prune_candidates_pre_mc_to_cap(
    cands: &mut Vec<CandidateItinerary>,
    cap: usize,
    sim_trip_idxs: &HashSet<u32>,
    sim_juids: &HashSet<String>,
) {
    if cands.len() <= cap {
        return;
    }
    let eff_dep = |c: &CandidateItinerary| {
        if c.from_static_pass {
            c.dep_sched.get()
        } else {
            c.dep_rt.map_or(c.dep_sched.get(), |r| r.get())
        }
    };
    let eff_arr = |c: &CandidateItinerary| c.eff_arr_sec();
    let eff_dur_min = |c: &CandidateItinerary| ((eff_arr(c) - eff_dep(c)) as f64 / 60.0).max(0.0);
    let is_unavail = |c: &CandidateItinerary| c.legs.iter().any(|l| l.rt_state.is_unavailable());
    let touches_sim = |c: &CandidateItinerary| {
        if sim_trip_idxs.is_empty() && sim_juids.is_empty() {
            return false;
        }
        c.legs.iter().any(|l| {
            sim_trip_idxs.contains(&l.trip_idx)
                || sim_juids.contains(l.run_key.journey_uid().as_str())
        })
    };

    let min_dur = cands
        .iter()
        .filter(|c| !is_unavail(c))
        .map(eff_dur_min)
        .min_by(f64::total_cmp)
        .or_else(|| cands.iter().map(eff_dur_min).min_by(f64::total_cmp));
    if let Some(min_dur) = min_dur {
        let max_detour = min_dur * 2.5 + 45.0;
        if cands
            .iter()
            .any(|c| touches_sim(c) || eff_dur_min(c) <= max_detour)
        {
            cands.retain(|c| touches_sim(c) || eff_dur_min(c) <= max_detour);
        }
    }
    if cands.len() <= cap {
        return;
    }

    // Identify primary canceled representatives (one best per `(dep_min, arr_min)` slot)
    // before sorting so busy corridors with > cap viable options never hide live cancels.
    let max_primary_canceled = if cap >= 10 { cap / 4 } else { 0 };
    let mut primary_canceled: HashSet<usize> = HashSet::new();
    cands.sort_by_key(|c| {
        let sim = touches_sim(c);
        let unavail = is_unavail(c);
        let arr = eff_arr(c);
        let dep = eff_dep(c);
        let dur = (arr - dep).max(0);
        (!sim, unavail, arr, c.transfers, dur, dep)
    });
    if max_primary_canceled > 0 {
        let mut best_by_slot: HashMap<(i64, i64), usize> = HashMap::new();
        for (i, c) in cands.iter().enumerate() {
            if !is_unavail(c) || touches_sim(c) {
                continue;
            }
            let key = (eff_dep(c).div_euclid(60), eff_arr(c).div_euclid(60));
            best_by_slot.entry(key).or_insert(i);
        }
        let mut slots: Vec<usize> = best_by_slot.into_values().collect();
        slots.sort_by_key(|&i| {
            cands.get(i).map_or((i64::MAX, u8::MAX, i64::MAX), |c| {
                let arr = eff_arr(c);
                let dur = (arr - eff_dep(c)).max(0);
                (arr, c.transfers, dur)
            })
        });
        slots.truncate(max_primary_canceled);
        primary_canceled.extend(slots);
    }

    let min_transfers = cands
        .iter()
        .filter(|c| !is_unavail(c))
        .map(|c| c.transfers)
        .min();

    let reserve = cap.min(MIN_TRANSFER_RESERVE);
    let mut selected = vec![false; cands.len()];
    let mut picked = 0usize;
    for (i, c) in cands.iter().enumerate() {
        if picked >= cap {
            break;
        }
        if touches_sim(c) {
            if let Some(slot) = selected.get_mut(i) {
                *slot = true;
            }
            picked += 1;
        }
    }
    if let Some(mt) = min_transfers {
        for (i, c) in cands.iter().enumerate() {
            if picked >= reserve {
                break;
            }
            if !selected.get(i).copied().unwrap_or(false) && !is_unavail(c) && c.transfers <= mt {
                if let Some(slot) = selected.get_mut(i) {
                    *slot = true;
                }
                picked += 1;
            }
        }
    }
    // Keep earliest primary canceled representatives within the cap (competing on arr
    // time inside `truncate_keeping_primary_canceled` after MC scoring).
    let mut ordered_primary: Vec<usize> = primary_canceled.into_iter().collect();
    ordered_primary.sort_unstable();
    for i in ordered_primary {
        if picked >= cap {
            break;
        }
        if !selected.get(i).copied().unwrap_or(false) {
            if let Some(slot) = selected.get_mut(i) {
                *slot = true;
            }
            picked += 1;
        }
    }
    for sel in &mut selected {
        if picked >= cap {
            break;
        }
        if !*sel {
            *sel = true;
            picked += 1;
        }
    }

    let mut idx = 0usize;
    cands.retain(|_| {
        let keep = selected.get(idx).copied().unwrap_or(false);
        idx += 1;
        keep
    });
}

pub(crate) fn prune_candidates_pre_mc(cands: &mut Vec<CandidateItinerary>) {
    let empty_u32 = HashSet::new();
    let empty_str = HashSet::new();
    prune_candidates_pre_mc_to_cap(cands, MAX_PRE_MC_CANDIDATES, &empty_u32, &empty_str);
}

/// Everything the detached shadow task needs (all owned / `Arc`).
pub struct ShadowJob {
    pub snapshot: WorldSnapshot,
    pub request: QueryRequest,
    pub now: EpochSec,
    pub champion_response: Arc<RouteResponse>,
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
    shadow_pool: Option<Arc<RoutingPool>>,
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
        let shadow_pool = match RoutingPool::new(1) {
            Ok(pool) => Some(Arc::new(pool)),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "failed to initialize dedicated shadow RoutingPool; shadow comparisons disabled"
                );
                None
            }
        };
        Self {
            champion,
            challenger: ArcSwapOption::from(None),
            previous: ArcSwapOption::from(None),
            transition_lock: Mutex::new(()),
            gate: Arc::new(Semaphore::new(1)),
            shadow_pool,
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
        let Some(bg_pool) = self.shadow_pool.as_ref().map(Arc::clone) else {
            self.counters.skipped_busy.fetch_add(1, Ordering::Relaxed);
            return;
        };
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let view = TimetableRtView::new_cached(
                &job.snapshot.timetable,
                &job.snapshot.overlay,
                &job.snapshot.coupling_index,
                &job.snapshot.extra_routes,
                &job.snapshot.route_max_pos_delay,
                &job.snapshot.route_max_neg_delay,
            )
            .with_hub_transfers(job.snapshot.hub_transfers.as_deref())
            .with_platform_layouts(job.snapshot.platform_layouts.as_deref())
            .with_trip_juids(Some(&job.snapshot.trip_juids));
            let cached_corr = if job.routing.raptor.enable_corridor_pruning {
                let dest_key = job.request.destination.canonical_key();
                job.snapshot.corridor_cache.get(&dest_key, job.request.mode)
            } else {
                None
            };
            let noop_formation = NoopFormationProvider;
            let boarding_ctx = job.snapshot.platform_layouts.as_deref().map(|pl| {
                BoardingScoringContext::new(&view, pl, &noop_formation)
                    .with_hub_transfers(job.snapshot.hub_transfers.as_deref())
            });
            let result = bg_pool.install(|| {
                let mut cands = discover_candidates_with_corridor(
                    &view,
                    &*challenger,
                    &job.request,
                    &job.routing.raptor,
                    cached_corr.as_deref(),
                )?;
                prune_candidates_pre_mc(&mut cands);
                Ok::<RouteResponse, rtr_routing::RoutingError>(score_candidates_with_context(
                    cands,
                    &*challenger,
                    &job.request,
                    job.now,
                    &job.routing,
                    boarding_ctx.as_ref(),
                ))
            });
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

#[cfg(test)]
mod tests {
    use super::*;
    use rtr_core::{
        AgencyId, FeedId, JourneyUidV2, LegKind, OperatorUid, RealtimeState, RtEpoch, SchedEpoch,
        StopId, TransitRunKey,
    };
    use rtr_routing::CandidateTransitLeg;

    fn make_cand(
        id: u32,
        dep_sec: i64,
        arr_sec: i64,
        arr_rt_sec: Option<i64>,
        transfers: u8,
        state: RealtimeState,
    ) -> Result<CandidateItinerary, rtr_core::RtrError> {
        let stop_a = StopId::new(format!("sA_{id}"))?;
        let stop_b = StopId::new(format!("sB_{id}"))?;
        let feed = FeedId::new("f0")?;
        let agency = AgencyId::new("op")?;
        let op = OperatorUid::from_parts(&feed, &agency)?;
        let juid = JourneyUidV2::parse(&format!("jv2_{id:016x}"))?;
        let run_key = TransitRunKey::try_new(
            LegKind::Transit,
            op,
            juid,
            stop_a.clone(),
            stop_b.clone(),
            SchedEpoch::from_utc(dep_sec),
        )?;
        let leg = CandidateTransitLeg {
            trip_idx: id,
            line_name: format!("L{id}"),
            service_class: "RE".to_owned(),
            is_long_distance: false,
            board_stop_idx: id,
            alight_stop_idx: id + 1,
            board_stop: stop_a,
            alight_stop: stop_b,
            board_stop_name: "A".to_owned(),
            alight_stop_name: "B".to_owned(),
            board_seq: 1,
            alight_seq: 2,
            sched_dep: SchedEpoch::from_utc(dep_sec),
            sched_arr: SchedEpoch::from_utc(arr_sec),
            rt_dep: None,
            rt_arr: arr_rt_sec.map(RtEpoch::from_utc),
            dep_delay_sec: None,
            arr_delay_sec: arr_rt_sec.map(|r| (r - arr_sec) as i32),
            rt_state: state,
            track_changed: false,
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: 0,
            base_transfer_walk_before_sec: 0,
            is_user_override: false,
            default_transfer_walk_before_sec: 0,
            transfer_is_same_platform: false,
            transfer_is_same_island: false,
            transfer_distance_m: None,
            board_pos: None,
            alight_pos: None,
            run_key,
        };
        Ok(CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(dep_sec),
            arr_sched: SchedEpoch::from_utc(arr_sec),
            dep_rt: None,
            arr_rt: arr_rt_sec.map(RtEpoch::from_utc),
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers,
            transit_keys: vec![leg.run_key.clone()],
            legs: vec![leg],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        })
    }

    #[test]
    fn prune_all_unavailable_never_returns_empty() -> Result<(), rtr_core::RtrError> {
        let mut cands: Vec<_> = (0..80u32)
            .map(|i| {
                make_cand(
                    i,
                    1_000,
                    1_000 + 60 * 120 + i64::from(i) * 60,
                    None,
                    1,
                    RealtimeState::Cancelled,
                )
            })
            .collect::<Result<_, _>>()?;
        prune_candidates_pre_mc(&mut cands);
        assert_eq!(cands.len(), MAX_PRE_MC_CANDIDATES);
        Ok(())
    }

    #[test]
    fn prune_preserves_slower_direct_and_demotes_cancelled_and_delayed()
    -> Result<(), rtr_core::RtrError> {
        let mut cands = Vec::new();
        // 70 earlier-arriving 2-transfer scheduled candidates (duration 60m).
        for i in 0..70u32 {
            cands.push(make_cand(
                i,
                1_000,
                1_000 + 60 * 60 + i64::from(i) * 10,
                None,
                2,
                RealtimeState::Scheduled,
            )?);
        }
        // Slower-but-safer direct train (+30m vs fastest, within +45m detour).
        cands.push(make_cand(
            900,
            1_000,
            1_000 + 90 * 60,
            None,
            0,
            RealtimeState::Scheduled,
        )?);
        // Early-sched primary cancelled train (must survive pre-MC cap) + duplicate at same slot (demoted).
        cands.push(make_cand(
            901,
            1_000,
            1_000 + 55 * 60,
            None,
            1,
            RealtimeState::Cancelled,
        )?);
        cands.push(make_cand(
            903,
            1_000,
            1_000 + 55 * 60,
            None,
            2,
            RealtimeState::Cancelled,
        )?);
        // Early-sched (+55m) but heavily delayed (+100m real arrival).
        cands.push(make_cand(
            902,
            1_000,
            1_000 + 55 * 60,
            Some(1_000 + 155 * 60),
            1,
            RealtimeState::Delayed(6_000),
        )?);
        prune_candidates_pre_mc(&mut cands);
        assert_eq!(cands.len(), MAX_PRE_MC_CANDIDATES);
        let ids: Vec<u32> = cands
            .iter()
            .filter_map(|c| c.legs.first().map(|l| l.trip_idx))
            .collect();
        assert!(
            ids.contains(&900),
            "slower direct train must survive pre-MC cap"
        );
        assert!(
            ids.contains(&901),
            "primary early cancelled train must survive pre-MC cap"
        );
        assert!(
            !ids.contains(&903),
            "duplicate cancelled variant in same slot must be demoted"
        );
        assert!(
            !ids.contains(&902),
            "heavily RT-delayed train must be demoted"
        );
        Ok(())
    }
}
