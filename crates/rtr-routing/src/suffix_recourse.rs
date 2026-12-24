//! Single-pass reverse suffix recourse sweep for transfer-hub fallbacks.
//!
//! Replaces up to 12 nested forward RAPTOR queries (`collect_timetable_hub_fallbacks`)
//! with one backward sweep starting at the destination cluster across **all**
//! needing `(hub_cluster, win_min, win_max)` windows simultaneously:
//! - Every destination-bound route is scanned **once**, regardless of hub count.
//! - Eliminates nested `rayon` pool contention and the `MAX_HUB_FALLBACK_QUERIES`
//!   truncation cliff (e.g. skipped backups at secondary hubs like Minden(Westf)).
//! - Enforces `max_transfer_wait_sec` on every intermediate transfer, preventing
//!   absurd overnight layovers inside synthesized fallback chains.
//! - Keeps a dominance-safe bounded frontier per stop: suffix `(d1, a1)` dominates
//!   `(d2, a2)` iff `d1 >= d2 && d1 - d2 <= max_transfer_wait_sec && a1 <= a2`.

use std::collections::{HashMap, HashSet};

use rtr_core::{
    ClusterId, LegKind, RealtimeState, RtEpoch, SchedEpoch, TicketMode, TransitRunKey, WalkPace,
};

use crate::corridor::BackwardCorridorBound;
use crate::raptor::{CandidateItinerary, CandidateTransitLeg, scale_intermediate_transfer_sec};
use crate::timetable_view::{TimetableView, ViewStopRt, ViewTripMeta, mode_allows_service};

/// Configuration for [`compute_hub_suffix_recourse`].
#[derive(Debug, Clone, Copy)]
pub struct SuffixRecourseConfig {
    /// Maximum transfer legs allowed in a suffix (`max_legs = max_transfers + 1`).
    pub max_transfers: u8,
    /// Maximum waiting time (seconds) allowed above the minimum transfer walk
    /// at each intermediate transfer inside a fallback chain.
    pub max_transfer_wait_sec: i64,
    /// Maximum number of non-dominated intermediate suffixes kept per stop.
    pub max_frontier_per_stop: usize,
    /// Maximum number of returned candidate suffixes per hub window.
    pub max_cands_per_hub: usize,
    /// Ticket mode restriction (`Flex`, `Sparpreis`, `Regional`).
    pub mode: TicketMode,
    /// Walk pace preset used to scale minimum transfer walks.
    pub walk_pace: WalkPace,
}

impl Default for SuffixRecourseConfig {
    fn default() -> Self {
        Self {
            max_transfers: 2,
            max_transfer_wait_sec: 3600,
            max_frontier_per_stop: 12,
            max_cands_per_hub: 16,
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
        }
    }
}

/// One requested departure window `[win_min_sec, win_max_sec]` at a transfer hub.
#[derive(Debug, Clone)]
pub struct HubRecourseWindow {
    pub hub_cluster: ClusterId,
    pub win_min_sec: i64,
    pub win_max_sec: i64,
}

#[derive(Debug, Clone)]
struct SuffixLegRef {
    trip_idx: u32,
    board_pos: u16,
    alight_pos: u16,
    board_stop: u32,
    alight_stop: u32,
    base_walk_before_sec: u32,
}

#[derive(Debug, Clone)]
struct SuffixState {
    eff_dep: i64,
    eff_arr: i64,
    legs: Vec<SuffixLegRef>,
}

/// Returns `true` when `a` safely dominates `b` inside a **fixed hub window**
/// bucket (rider starts at the hub and has already committed to `[wmin, wmax]`):
/// departing at or later and arriving at or earlier at the destination.
#[inline]
fn suffix_window_dominates(a: &SuffixState, b: &SuffixState) -> bool {
    a.eff_dep >= b.eff_dep
        && a.eff_arr <= b.eff_arr
        && (a.eff_dep > b.eff_dep || a.eff_arr < b.eff_arr || a.legs.len() <= b.legs.len())
}

/// Strict wait-window-safe dominance for **intermediate** frontiers:
/// When `max_transfer_wait_sec` is finite, a later departure `d1 > d2` must NOT
/// dominate `d2` because an incoming feeder may catch `d2` within `max_wait`
/// while violating `max_wait` for `d1`. Only equal-departure states can dominate.
#[inline]
fn intermediate_dominates(a: &SuffixState, b: &SuffixState) -> bool {
    a.eff_dep == b.eff_dep
        && a.eff_arr <= b.eff_arr
        && (a.eff_arr < b.eff_arr || a.legs.len() <= b.legs.len())
}

fn insert_frontier(
    bucket: &mut Vec<SuffixState>,
    cand: SuffixState,
    window_mode: bool,
    max_len: usize,
) -> bool {
    let dom = |x: &SuffixState, y: &SuffixState| {
        if window_mode {
            suffix_window_dominates(x, y)
        } else {
            intermediate_dominates(x, y)
        }
    };
    if bucket.iter().any(|existing| dom(existing, &cand)) {
        return false;
    }
    bucket.retain(|existing| !dom(&cand, existing));
    bucket.push(cand);
    bucket.sort_unstable_by_key(|s| (s.eff_dep, s.eff_arr, s.legs.len()));
    if bucket.len() > max_len {
        // Keep earliest-departing suffixes evenly thinned rather than dropping late windows.
        let keep_step = bucket.len() as f64 / max_len as f64;
        let mut thinned = Vec::with_capacity(max_len);
        for i in 0..max_len {
            let idx = ((i as f64 * keep_step).floor() as usize).min(bucket.len() - 1);
            if let Some(item) = bucket.get(idx) {
                thinned.push(item.clone());
            }
        }
        *bucket = thinned;
    }
    true
}

#[inline]
fn stop_eff_times(
    trip_has_rt: bool,
    rt: ViewStopRt,
    sched_dep: SchedEpoch,
    sched_arr: SchedEpoch,
) -> (i64, i64) {
    let eff_dep = if trip_has_rt {
        rt.rt_dep(sched_dep).map_or(sched_dep.get(), RtEpoch::get)
    } else {
        sched_dep.get()
    };
    let eff_arr = if trip_has_rt {
        rt.rt_arr(sched_arr).map_or(sched_arr.get(), RtEpoch::get)
    } else {
        sched_arr.get()
    };
    (eff_dep, eff_arr)
}

/// Computes Pareto-optimal onward suffix itineraries `(hub_cluster -> destination)`
/// for **all** requested `windows` in a single backward sweep from `destination`.
///
/// Returned map is keyed by `window_idx` (aligned 1:1 with `windows`), so callers
/// with multiple disjoint windows at the same hub receive exact window-scoped results.
pub fn compute_hub_suffix_recourse<T: TimetableView>(
    view: &T,
    destination: &ClusterId,
    windows: &[HubRecourseWindow],
    cfg: &SuffixRecourseConfig,
    corridor: Option<&BackwardCorridorBound>,
) -> Vec<Vec<CandidateItinerary>> {
    let mut out_raw: Vec<Vec<SuffixState>> = vec![Vec::new(); windows.len()];
    if windows.is_empty() {
        return vec![Vec::new(); windows.len()];
    }
    let dest_access = view.cluster_access_stops(destination);
    if dest_access.is_empty() {
        return vec![Vec::new(); windows.len()];
    }
    let n_stops = view.n_stops();
    let mut is_dest_stop = vec![false; n_stops];
    let mut dest_access_map: HashMap<u32, u32> = HashMap::with_capacity(dest_access.len());
    for da in &dest_access {
        if let Some(slot) = is_dest_stop.get_mut(da.stop as usize) {
            *slot = true;
        }
        dest_access_map.insert(da.stop, da.access_sec);
    }

    let mut hub_windows: HashMap<&ClusterId, Vec<(usize, i64, i64)>> = HashMap::new();
    let mut global_min_dep = i64::MAX;
    let mut global_max_dep = i64::MIN;
    for (wi, w) in windows.iter().enumerate() {
        if &w.hub_cluster == destination {
            continue;
        }
        global_min_dep = global_min_dep.min(w.win_min_sec);
        global_max_dep = global_max_dep.max(w.win_max_sec);
        hub_windows
            .entry(&w.hub_cluster)
            .or_default()
            .push((wi, w.win_min_sec, w.win_max_sec));
    }
    if hub_windows.is_empty() || global_min_dep > global_max_dep {
        return vec![Vec::new(); windows.len()];
    }
    // Bound latest arrival we consider so overnight dead-end trains are skipped immediately.
    let max_suffix_span_sec: i64 = 8 * 3600;
    let global_max_arr = global_max_dep.saturating_add(max_suffix_span_sec);

    // Helper: record a candidate suffix at any stop whose cluster matches a requested window.
    let record_if_hub = |stop_idx: u32, state: &SuffixState, out_raw: &mut [Vec<SuffixState>]| {
        let Some(cl) = view.cluster_of_stop(stop_idx) else {
            return;
        };
        let Some(wlist) = hub_windows.get(cl) else {
            return;
        };
        // Reject suffixes that loop back through the starting hub cluster.
        for leg in state.legs.iter().skip(1) {
            if view.cluster_of_stop(leg.board_stop) == Some(cl)
                || view.cluster_of_stop(leg.alight_stop) == Some(cl)
            {
                return;
            }
        }
        if view.cluster_of_stop(state.legs[0].alight_stop) == Some(cl) {
            return;
        }
        for &(wi, wmin, wmax) in wlist {
            if state.eff_dep >= wmin
                && state.eff_dep <= wmax
                && let Some(bucket) = out_raw.get_mut(wi)
            {
                insert_frontier(
                    bucket,
                    state.clone(),
                    true,
                    cfg.max_cands_per_hub.saturating_mul(2).max(16),
                );
            }
        }
    };

    let mut cur_frontier: HashMap<u32, Vec<SuffixState>> = HashMap::new();
    let mut marked_stops: Vec<u32> = Vec::new();
    let mut meta_cache: HashMap<u32, ViewTripMeta> = HashMap::new();
    let mut seen_routes: HashSet<u32> = HashSet::new();
    let mut trip_allowed_cache: HashMap<u32, bool> = HashMap::new();

    let is_trip_allowed = |trip: u32,
                           cache: &mut HashMap<u32, bool>,
                           meta_cache: &mut HashMap<u32, ViewTripMeta>|
     -> bool {
        if let Some(&ok) = cache.get(&trip) {
            return ok;
        }
        let ok = if view.trip_state(trip).is_unavailable() {
            false
        } else if let Some(meta) = meta_cache.get(&trip).cloned().or_else(|| {
            let m = view.trip_meta(trip)?;
            meta_cache.insert(trip, m.clone());
            Some(m)
        }) {
            mode_allows_service(cfg.mode, meta.is_long_distance)
        } else {
            false
        };
        cache.insert(trip, ok);
        ok
    };

    // Round 0: direct suffixes reaching `destination`.
    seen_routes.clear();
    for da in &dest_access {
        for (route_idx, _pos) in view.routes_at_stop(da.stop) {
            if !seen_routes.insert(route_idx) {
                continue;
            }
            for trip in view.route_trips(route_idx) {
                if !is_trip_allowed(trip, &mut trip_allowed_cache, &mut meta_cache) {
                    continue;
                }
                let trip_has_rt = view.has_trip_rt(trip);
                let mut best_alight: Option<(usize, u32, i64)> = None;
                view.with_trip_stop_times(trip, |sts| {
                    if !trip_has_rt
                        && !sts.is_empty()
                        && let (Some(first), Some(last)) = (sts.get(0), sts.get(sts.len() - 1))
                        && (last.sched_arr.get() < global_min_dep
                            || first.sched_dep.get() > global_max_arr)
                    {
                        return;
                    }
                    for pos in (0..sts.len()).rev() {
                        let Some(st) = sts.get(pos) else {
                            continue;
                        };
                        let rt = if trip_has_rt {
                            view.trip_stop_rt(trip, pos)
                        } else {
                            ViewStopRt::NO_DATA
                        };
                        if trip_has_rt && rt.is_unavailable() {
                            continue;
                        }
                        let (eff_dep, eff_arr) =
                            stop_eff_times(trip_has_rt, rt, st.sched_dep, st.sched_arr);
                        let is_dest = is_dest_stop.get(st.stop as usize).copied().unwrap_or(false)
                            || view.cluster_of_stop(st.stop) == Some(destination);
                        if is_dest
                            && st.drop_off
                            && eff_arr >= global_min_dep
                            && eff_arr <= global_max_arr
                        {
                            best_alight = Some((pos, st.stop, eff_arr));
                            continue;
                        }
                        let Some((apos, astop, a_eff_arr)) = best_alight else {
                            continue;
                        };
                        // Intermediate legs may depart after `global_max_dep` (up to `global_max_arr`)
                        // so 1-/2-transfer backups departing near the end of a hub window are kept.
                        // `record_if_hub` still enforces exact `[win_min_sec, win_max_sec]` bounds.
                        if !st.pickup || eff_dep < global_min_dep || eff_dep > global_max_arr {
                            continue;
                        }
                        if eff_dep > a_eff_arr || is_dest {
                            continue;
                        }
                        if let Some(corr) = corridor
                            && !corr.is_stop_reachable(st.stop)
                        {
                            continue;
                        }
                        let state = SuffixState {
                            eff_dep,
                            eff_arr: a_eff_arr,
                            legs: vec![SuffixLegRef {
                                trip_idx: trip,
                                board_pos: pos as u16,
                                alight_pos: apos as u16,
                                board_stop: st.stop,
                                alight_stop: astop,
                                base_walk_before_sec: 0,
                            }],
                        };
                        record_if_hub(st.stop, &state, &mut out_raw);
                        if cfg.max_transfers > 0 {
                            let bucket = cur_frontier.entry(st.stop).or_default();
                            if insert_frontier(bucket, state, false, cfg.max_frontier_per_stop) {
                                marked_stops.push(st.stop);
                            }
                        }
                    }
                });
            }
        }
    }

    // Rounds 1..=max_transfers: expand backward across footpaths into earlier transit legs.
    for _round in 1..=cfg.max_transfers {
        if marked_stops.is_empty() {
            break;
        }
        // Build arrival target references `v -> Vec<(walk_base, min_tx_scaled, from_u, suffix_idx)>`
        // without cloning `SuffixState`s across every footpath neighbor.
        let mut target_stops: HashSet<u32> = HashSet::new();
        let mut unique_marked: Vec<u32> = std::mem::take(&mut marked_stops);
        unique_marked.sort_unstable();
        unique_marked.dedup();

        let mut arrival_targets: HashMap<u32, Vec<(u32, i64, u32, usize)>> = HashMap::new();
        for u in unique_marked {
            let Some(suffixes) = cur_frontier.get(&u) else {
                continue;
            };
            if suffixes.is_empty() {
                continue;
            }
            // Same-stop transfer target.
            let same_base = view.base_transfer_sec(u, u);
            let same_scaled = i64::from(scale_intermediate_transfer_sec(
                same_base,
                cfg.walk_pace,
                1.0,
            ));
            let same_entry = arrival_targets.entry(u).or_default();
            for s_idx in 0..suffixes.len() {
                same_entry.push((same_base, same_scaled, u, s_idx));
            }
            target_stops.insert(u);
            // Footpath-connected transfer targets (assuming footpaths are symmetric;
            // verify real transfer cost with `base_transfer_sec(v, u)`).
            for fp in view.footpaths_from(u) {
                let v = fp.to_stop;
                if v == u || is_dest_stop.get(v as usize).copied().unwrap_or(false) {
                    continue;
                }
                if let Some(corr) = corridor
                    && !corr.is_stop_reachable(v)
                {
                    continue;
                }
                let base_w = view.base_transfer_sec(v, u);
                let scaled_w =
                    i64::from(scale_intermediate_transfer_sec(base_w, cfg.walk_pace, 1.0));
                let entry = arrival_targets.entry(v).or_default();
                for s_idx in 0..suffixes.len() {
                    entry.push((base_w, scaled_w, u, s_idx));
                }
                target_stops.insert(v);
            }
        }

        seen_routes.clear();
        for &v in &target_stops {
            for (route_idx, _pos) in view.routes_at_stop(v) {
                seen_routes.insert(route_idx);
            }
        }

        let mut next_frontier: HashMap<u32, Vec<SuffixState>> = HashMap::new();
        let mut next_marked: Vec<u32> = Vec::new();
        let route_list: Vec<u32> = seen_routes.iter().copied().collect();

        for route_idx in route_list {
            for trip in view.route_trips(route_idx) {
                if !is_trip_allowed(trip, &mut trip_allowed_cache, &mut meta_cache) {
                    continue;
                }
                let trip_has_rt = view.has_trip_rt(trip);
                // Retain a bounded list of distinct onward continuations so a faster
                // continuation that later revisits a boarding hub cluster cannot shadow
                // a slightly slower clean continuation discovered earlier on the trip.
                const MAX_CONT_PER_TRIP: usize = 8;
                let mut conts: Vec<(usize, u32, i64, u32, &SuffixState)> = Vec::new();
                view.with_trip_stop_times(trip, |sts| {
                    if !trip_has_rt
                        && !sts.is_empty()
                        && let (Some(first), Some(last)) = (sts.get(0), sts.get(sts.len() - 1))
                        && (last.sched_arr.get() < global_min_dep
                            || first.sched_dep.get() > global_max_arr)
                    {
                        return;
                    }
                    for pos in (0..sts.len()).rev() {
                        let Some(st) = sts.get(pos) else {
                            continue;
                        };
                        let rt = if trip_has_rt {
                            view.trip_stop_rt(trip, pos)
                        } else {
                            ViewStopRt::NO_DATA
                        };
                        if trip_has_rt && rt.is_unavailable() {
                            continue;
                        }
                        let (eff_dep, eff_arr) =
                            stop_eff_times(trip_has_rt, rt, st.sched_dep, st.sched_arr);
                        let is_dest = is_dest_stop.get(st.stop as usize).copied().unwrap_or(false)
                            || view.cluster_of_stop(st.stop) == Some(destination);

                        // Check whether alighting here transfers into a suffix from `target_stops`.
                        if !is_dest
                            && st.drop_off
                            && eff_arr >= global_min_dep
                            && eff_arr <= global_max_arr
                            && let Some(cands) = arrival_targets.get(&st.stop)
                        {
                            let al_cl = view.cluster_of_stop(st.stop);
                            for (base_w, scaled_w, from_u, s_idx) in cands {
                                let Some(onward) =
                                    cur_frontier.get(from_u).and_then(|v| v.get(*s_idx))
                                else {
                                    continue;
                                };
                                let wait = onward.eff_dep.saturating_sub(eff_arr);
                                if wait < *scaled_w
                                    || wait > scaled_w.saturating_add(cfg.max_transfer_wait_sec)
                                {
                                    continue;
                                }
                                if onward.legs.iter().any(|l| l.trip_idx == trip) {
                                    continue;
                                }
                                // Avoid revisiting this transfer cluster later in `onward`.
                                if let Some(cl) = al_cl
                                    && onward
                                        .legs
                                        .iter()
                                        .any(|l| view.cluster_of_stop(l.alight_stop) == Some(cl))
                                {
                                    continue;
                                }
                                let onward_touches = |cl_opt: Option<&ClusterId>| {
                                    onward.legs.iter().any(|ol| {
                                        view.cluster_of_stop(ol.board_stop) == cl_opt
                                            || view.cluster_of_stop(ol.alight_stop) == cl_opt
                                    })
                                };
                                let dominated_by_existing =
                                    conts.iter().any(|(_, _, _, _, cur)| {
                                        if (cur.eff_arr, cur.legs.len())
                                            > (onward.eff_arr, onward.legs.len())
                                        {
                                            return false;
                                        }
                                        // `cur` dominates `onward` only if every cluster touched by `cur`
                                        // is already touched by `onward` (so `cur` never fails a loop
                                        // check that `onward` would pass).
                                        cur.legs.iter().all(|l| {
                                            onward_touches(view.cluster_of_stop(l.board_stop))
                                                && onward_touches(
                                                    view.cluster_of_stop(l.alight_stop),
                                                )
                                        })
                                    });
                                if !dominated_by_existing {
                                    conts.push((pos, st.stop, eff_arr, *base_w, onward));
                                    conts.sort_unstable_by_key(|(_, _, _, _, c)| {
                                        (c.eff_arr, c.legs.len())
                                    });
                                    conts.truncate(MAX_CONT_PER_TRIP);
                                }
                            }
                        }

                        if conts.is_empty()
                            || is_dest
                            || !st.pickup
                            || eff_dep < global_min_dep
                            || eff_dep > global_max_arr
                        {
                            continue;
                        }
                        if let Some(corr) = corridor
                            && !corr.is_stop_reachable(st.stop)
                        {
                            continue;
                        }
                        let bcl = view.cluster_of_stop(st.stop);
                        for (apos, astop, a_eff_arr, base_w, onward) in &conts {
                            if pos >= *apos || eff_dep > *a_eff_arr {
                                continue;
                            }
                            // Reject cycling back to an already-visited cluster later in the suffix.
                            if let Some(bcl_id) = bcl
                                && onward.legs.iter().any(|l| {
                                    view.cluster_of_stop(l.board_stop) == Some(bcl_id)
                                        || view.cluster_of_stop(l.alight_stop) == Some(bcl_id)
                                })
                            {
                                continue;
                            }
                            let mut legs = Vec::with_capacity(1 + onward.legs.len());
                            legs.push(SuffixLegRef {
                                trip_idx: trip,
                                board_pos: pos as u16,
                                alight_pos: *apos as u16,
                                board_stop: st.stop,
                                alight_stop: *astop,
                                base_walk_before_sec: 0,
                            });
                            for (oi, oleg) in onward.legs.iter().enumerate() {
                                let mut cloned = oleg.clone();
                                if oi == 0 {
                                    cloned.base_walk_before_sec = *base_w;
                                }
                                legs.push(cloned);
                            }
                            let state = SuffixState {
                                eff_dep,
                                eff_arr: onward.eff_arr,
                                legs,
                            };
                            record_if_hub(st.stop, &state, &mut out_raw);
                            if _round < cfg.max_transfers {
                                let bucket = next_frontier.entry(st.stop).or_default();
                                if insert_frontier(bucket, state, false, cfg.max_frontier_per_stop)
                                {
                                    next_marked.push(st.stop);
                                }
                            }
                            // Continuations are sorted fastest-first; take the first clean one per boarding stop.
                            break;
                        }
                    }
                });
            }
        }
        cur_frontier = next_frontier;
        marked_stops = next_marked;
    }

    // Materialize `CandidateItinerary` outputs per window.
    let mut result = Vec::with_capacity(windows.len());
    for mut states in out_raw {
        states.sort_unstable_by_key(|s| (s.eff_dep, s.eff_arr, s.legs.len()));
        states.truncate(cfg.max_cands_per_hub);
        let mut cands = Vec::with_capacity(states.len());
        for state in states {
            if let Some(cand) = materialize_suffix(
                view,
                &state,
                &dest_access_map,
                cfg.walk_pace,
                &mut meta_cache,
            ) {
                cands.push(cand);
            }
        }
        result.push(cands);
    }
    result
}

fn materialize_suffix<T: TimetableView>(
    view: &T,
    state: &SuffixState,
    dest_access_map: &HashMap<u32, u32>,
    walk_pace: WalkPace,
    meta_cache: &mut HashMap<u32, ViewTripMeta>,
) -> Option<CandidateItinerary> {
    if state.legs.is_empty() {
        return None;
    }
    let mut legs = Vec::with_capacity(state.legs.len());
    let mut transit_keys = Vec::with_capacity(state.legs.len());
    let mut first_sched_dep = 0i64;
    let mut last_sched_arr = 0i64;
    let mut first_rt_dep = None;
    let mut last_rt_arr = None;

    for (li, lref) in state.legs.iter().enumerate() {
        let meta = if let Some(m) = meta_cache.get(&lref.trip_idx) {
            m.clone()
        } else {
            let m = view.trip_meta(lref.trip_idx)?;
            meta_cache.insert(lref.trip_idx, m.clone());
            m
        };
        let trip_has_rt = view.has_trip_rt(lref.trip_idx);
        let (board_st, alight_st) = view.with_trip_stop_times(lref.trip_idx, |sts| {
            (
                sts.get(lref.board_pos as usize),
                sts.get(lref.alight_pos as usize),
            )
        });
        let (board_st, alight_st) = (board_st?, alight_st?);
        let board_rt = if trip_has_rt {
            view.trip_stop_rt(lref.trip_idx, lref.board_pos as usize)
        } else {
            ViewStopRt::NO_DATA
        };
        let alight_rt = if trip_has_rt {
            view.trip_stop_rt(lref.trip_idx, lref.alight_pos as usize)
        } else {
            ViewStopRt::NO_DATA
        };
        if trip_has_rt && (board_rt.is_unavailable() || alight_rt.is_unavailable()) {
            return None;
        }
        let dep_delay_sec = if trip_has_rt && !board_rt.is_unavailable() {
            board_rt.dep_delay_sec.or(board_rt.arr_delay_sec)
        } else {
            None
        };
        let arr_delay_sec = if trip_has_rt && !alight_rt.is_unavailable() {
            alight_rt.arr_delay_sec.or(alight_rt.dep_delay_sec)
        } else {
            None
        };
        let rt_dep = dep_delay_sec.and_then(|d| board_st.sched_dep.apply_delay_sec(d));
        let rt_arr = arr_delay_sec.and_then(|d| alight_st.sched_arr.apply_delay_sec(d));
        let rt_state = if trip_has_rt {
            if board_rt.track_changed || alight_rt.track_changed {
                RealtimeState::TrackChanged
            } else if let Some(d) = arr_delay_sec.or(dep_delay_sec) {
                if d > 0 {
                    RealtimeState::Delayed(d)
                } else if d < 0 {
                    RealtimeState::Early(d)
                } else {
                    RealtimeState::Scheduled
                }
            } else {
                board_rt.state
            }
        } else {
            RealtimeState::Scheduled
        };
        let board_sid = view.stop_id(board_st.stop)?.clone();
        let alight_sid = view.stop_id(alight_st.stop)?.clone();
        if li == 0 {
            first_sched_dep = board_st.sched_dep.get();
            first_rt_dep = rt_dep;
        }
        if li + 1 == state.legs.len() {
            last_sched_arr = alight_st.sched_arr.get();
            last_rt_arr = rt_arr;
        }
        let run_key = TransitRunKey::try_new(
            LegKind::Transit,
            meta.operator_uid.clone(),
            meta.journey_uid.clone(),
            board_sid.clone(),
            alight_sid.clone(),
            board_st.sched_dep,
        )
        .ok()?;
        transit_keys.push(run_key.clone());
        let scaled_walk = if li == 0 {
            0
        } else {
            scale_intermediate_transfer_sec(lref.base_walk_before_sec, walk_pace, 1.0)
        };
        legs.push(CandidateTransitLeg {
            trip_idx: lref.trip_idx,
            line_name: meta.line_name.clone(),
            service_class: meta.service_class.clone(),
            is_long_distance: meta.is_long_distance,
            board_stop_idx: board_st.stop,
            alight_stop_idx: alight_st.stop,
            board_stop: board_sid,
            alight_stop: alight_sid,
            board_stop_name: view.stop_name(board_st.stop).to_string(),
            alight_stop_name: view.stop_name(alight_st.stop).to_string(),
            board_seq: board_st.seq,
            alight_seq: alight_st.seq,
            board_pos: Some(u32::from(lref.board_pos)),
            alight_pos: Some(u32::from(lref.alight_pos)),
            sched_dep: board_st.sched_dep,
            sched_arr: alight_st.sched_arr,
            rt_dep,
            rt_arr,
            dep_delay_sec: rt_dep.and(dep_delay_sec),
            arr_delay_sec: rt_arr.and(arr_delay_sec),
            rt_state,
            track_changed: trip_has_rt && (board_rt.track_changed || alight_rt.track_changed),
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: scaled_walk,
            base_transfer_walk_before_sec: if li == 0 {
                0
            } else {
                lref.base_walk_before_sec
            },
            is_user_override: false,
            default_transfer_walk_before_sec: 0,
            transfer_is_same_platform: false,
            transfer_is_same_island: false,
            transfer_distance_m: None,
            run_key,
        });
    }
    let last_stop = state.legs.last()?.alight_stop;
    let dest_access_sec = dest_access_map.get(&last_stop).copied().unwrap_or(0);
    Some(CandidateItinerary {
        dep_sched: SchedEpoch::from_utc(first_sched_dep),
        arr_sched: SchedEpoch::from_utc(last_sched_arr),
        dep_rt: first_rt_dep,
        arr_rt: last_rt_arr,
        origin_access_sec: 0,
        dest_access_sec,
        transfers: state.legs.len().saturating_sub(1) as u8,
        transit_keys,
        legs,
        from_static_pass: false,
        risk_upper_bound: 0,
        k_sweep_scale_bps: 10_000,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::timetable_view::{SyntheticTimetable, ViewStopTime};
    use rtr_core::{
        AgencyId, ClusterEpoch, FeedId, JourneyUidKey, JourneyUidV2, LevelTag, OperatorUid, StopId,
    };

    fn mk_meta(
        trip_idx: u32,
        line: &str,
        cls: &str,
        is_ld: bool,
        orig: &ClusterId,
        dest: &ClusterId,
    ) -> ViewTripMeta {
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let uid = JourneyUidV2::compute(&JourneyUidKey {
            operator_uid: op.clone(),
            service_class: cls.into(),
            line_token: line.into(),
            origin_cluster: orig.clone(),
            dest_cluster: dest.clone(),
            service_date: "2026-12-24".into(),
            disambig: format!("t{trip_idx}"),
        })
        .unwrap();
        ViewTripMeta {
            trip_idx,
            line_name: line.into(),
            service_class: cls.into(),
            is_long_distance: is_ld,
            operator_uid: op,
            journey_uid: uid,
            is_added_or_duplicated: false,
            stay_seated_next: None,
            block_id: None,
            coupling_peers: Vec::new(),
        }
    }

    #[test]
    fn reverse_suffix_sweep_finds_direct_and_transfer_backups_and_rejects_overnight_wait() {
        let mut tt = SyntheticTimetable::new().with_policy(180, 300);
        let c_hub = ClusterId::new(ClusterEpoch(1), StopId::new("hub").unwrap());
        let c_mid = ClusterId::new(ClusterEpoch(1), StopId::new("mid").unwrap());
        let c_dest = ClusterId::new(ClusterEpoch(1), StopId::new("dest").unwrap());
        let s_hub = tt.add_stop(
            StopId::new("hub").unwrap(),
            "Minden(Westf)",
            c_hub.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_mid = tt.add_stop(
            StopId::new("mid").unwrap(),
            "Fulda",
            c_mid.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_dest = tt.add_stop(
            StopId::new("dest").unwrap(),
            "Würzburg Hbf",
            c_dest.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let base = 1_766_500_000i64;
        // Direct train hub -> dest (dep +60m, arr +180m)
        tt.add_route_with_trip(
            mk_meta(0, "ICE 501", "ICE", true, &c_hub, &c_dest),
            vec![
                ViewStopTime {
                    stop: s_hub,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(base + 60 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 60 * 60),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: s_dest,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(base + 180 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 180 * 60),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::Scheduled,
        );

        // 1-transfer feasible hub -> mid (+30m..+80m) -> mid -> dest (+95m..+170m) (15m wait, beats +180m direct)
        tt.add_route_with_trip(
            mk_meta(1, "RE 60", "RE", false, &c_hub, &c_mid),
            vec![
                ViewStopTime {
                    stop: s_hub,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(base + 30 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 30 * 60),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: s_mid,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(base + 80 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 80 * 60),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::Scheduled,
        );

        tt.add_route_with_trip(
            mk_meta(2, "ICE 503", "ICE", true, &c_mid, &c_dest),
            vec![
                ViewStopTime {
                    stop: s_mid,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(base + 95 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 95 * 60),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: s_dest,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(base + 170 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 170 * 60),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::Scheduled,
        );
        // Overnight train departing mid after 560m layover (+640m..+700m) — must NOT be chained!
        tt.add_route_with_trip(
            mk_meta(3, "ICE 999", "ICE", true, &c_mid, &c_dest),
            vec![
                ViewStopTime {
                    stop: s_mid,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(base + 640 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 640 * 60),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: s_dest,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(base + 700 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 700 * 60),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::Scheduled,
        );

        // Canceled direct train hub -> dest (must be skipped!)
        tt.add_route_with_trip(
            mk_meta(4, "ICE 505", "ICE", true, &c_hub, &c_dest),
            vec![
                ViewStopTime {
                    stop: s_hub,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(base + 45 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 45 * 60),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: s_dest,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(base + 150 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 150 * 60),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::Cancelled,
        );

        let windows = vec![
            HubRecourseWindow {
                hub_cluster: c_hub,
                win_min_sec: base,
                win_max_sec: base + 120 * 60,
            },
            HubRecourseWindow {
                hub_cluster: c_mid,
                win_min_sec: base + 60 * 60,
                win_max_sec: base + 120 * 60,
            },
        ];
        let res = compute_hub_suffix_recourse(
            &tt,
            &c_dest,
            &windows,
            &SuffixRecourseConfig::default(),
            None,
        );
        assert_eq!(res.len(), 2);
        // Hub finds RE 60 + ICE 503 (+30m -> +190m) AND direct ICE 501 (+60m -> +180m), skips canceled ICE 505.
        let hub_lines: Vec<Vec<&str>> = res[0]
            .iter()
            .map(|c| c.legs.iter().map(|l| l.line_name.as_str()).collect())
            .collect();
        assert_eq!(hub_lines, vec![vec!["RE 60", "ICE 503"], vec!["ICE 501"]]);
        // Every leg carries exact (board_pos, alight_pos).
        assert_eq!(res[0][0].legs[0].board_pos, Some(0));
        assert_eq!(res[0][0].legs[0].alight_pos, Some(1));
        // Mid finds only ICE 503 (overnight ICE 999 outside win_max).
        assert_eq!(res[1].len(), 1);
        assert_eq!(res[1][0].legs[0].line_name, "ICE 503");
    }

    #[test]
    fn reverse_suffix_sweep_handles_more_than_twelve_hubs_without_cap() {
        let mut tt = SyntheticTimetable::new().with_policy(120, 180);
        let c_dest = ClusterId::new(ClusterEpoch(1), StopId::new("dest").unwrap());
        let s_dest = tt.add_stop(
            StopId::new("dest").unwrap(),
            "Dest",
            c_dest.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let base = 1_766_500_000i64;
        let mut windows = Vec::new();
        for i in 0..15u32 {
            let cid = ClusterId::new(ClusterEpoch(1), StopId::new(format!("h{i}")).unwrap());
            let sid = tt.add_stop(
                StopId::new(format!("h{i}")).unwrap(),
                format!("Hub {i}"),
                cid.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            tt.add_route_with_trip(
                mk_meta(i, &format!("RE {i}"), "RE", false, &cid, &c_dest),
                vec![
                    ViewStopTime {
                        stop: sid,
                        seq: 1,
                        sched_arr: SchedEpoch::from_utc(base + 30 * 60),
                        sched_dep: SchedEpoch::from_utc(base + 30 * 60),
                        pickup: true,
                        drop_off: false,
                    },
                    ViewStopTime {
                        stop: s_dest,
                        seq: 2,
                        sched_arr: SchedEpoch::from_utc(base + 90 * 60),
                        sched_dep: SchedEpoch::from_utc(base + 90 * 60),
                        pickup: false,
                        drop_off: true,
                    },
                ],
                vec![ViewStopRt::NO_DATA; 2],
                RealtimeState::Scheduled,
            );
            windows.push(HubRecourseWindow {
                hub_cluster: cid,
                win_min_sec: base,
                win_max_sec: base + 60 * 60,
            });
        }
        let res = compute_hub_suffix_recourse(
            &tt,
            &c_dest,
            &windows,
            &SuffixRecourseConfig::default(),
            None,
        );
        assert_eq!(res.len(), 15);
        for (i, hub_cands) in res.iter().enumerate() {
            assert_eq!(hub_cands.len(), 1, "hub {i} must not be truncated");
            assert_eq!(hub_cands[0].legs[0].line_name, format!("RE {i}"));
        }
    }

    #[test]
    fn reverse_suffix_sweep_keeps_transfer_onward_after_global_max_dep() {
        let mut tt = SyntheticTimetable::new().with_policy(120, 180);
        let c_hub = ClusterId::new(ClusterEpoch(1), StopId::new("hub").unwrap());
        let c_mid = ClusterId::new(ClusterEpoch(1), StopId::new("mid").unwrap());
        let c_dest = ClusterId::new(ClusterEpoch(1), StopId::new("dest").unwrap());
        let s_hub = tt.add_stop(
            StopId::new("hub").unwrap(),
            "Hub",
            c_hub.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_mid = tt.add_stop(
            StopId::new("mid").unwrap(),
            "Mid",
            c_mid.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_dest = tt.add_stop(
            StopId::new("dest").unwrap(),
            "Dest",
            c_dest.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let base = 1_766_500_000i64;
        // Feeder departs hub at +55m (inside [0, 60m] window), arrives mid at +80m.
        tt.add_route_with_trip(
            mk_meta(0, "RE 1", "RE", false, &c_hub, &c_mid),
            vec![
                ViewStopTime {
                    stop: s_hub,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(base + 55 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 55 * 60),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: s_mid,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(base + 80 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 80 * 60),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::Scheduled,
        );
        // Onward departs mid at +90m (AFTER global_max_dep = +60m!), arrives dest at +150m.
        tt.add_route_with_trip(
            mk_meta(1, "ICE 2", "ICE", true, &c_mid, &c_dest),
            vec![
                ViewStopTime {
                    stop: s_mid,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(base + 90 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 90 * 60),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: s_dest,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(base + 150 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 150 * 60),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::Scheduled,
        );
        let windows = vec![HubRecourseWindow {
            hub_cluster: c_hub,
            win_min_sec: base,
            win_max_sec: base + 60 * 60,
        }];
        let res = compute_hub_suffix_recourse(
            &tt,
            &c_dest,
            &windows,
            &SuffixRecourseConfig::default(),
            None,
        );
        assert_eq!(
            res[0].len(),
            1,
            "onward leg after global_max_dep must remain reachable"
        );
        assert_eq!(res[0][0].legs.len(), 2);
        assert_eq!(res[0][0].legs[0].line_name, "RE 1");
        assert_eq!(res[0][0].legs[1].line_name, "ICE 2");
    }

    #[test]
    fn reverse_suffix_sweep_does_not_dominate_earlier_onward_past_max_wait() {
        let mut tt = SyntheticTimetable::new().with_policy(120, 180);
        let c_hub = ClusterId::new(ClusterEpoch(1), StopId::new("hub").unwrap());
        let c_mid = ClusterId::new(ClusterEpoch(1), StopId::new("mid").unwrap());
        let c_dest = ClusterId::new(ClusterEpoch(1), StopId::new("dest").unwrap());
        let s_hub = tt.add_stop(
            StopId::new("hub").unwrap(),
            "Hub",
            c_hub.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_mid = tt.add_stop(
            StopId::new("mid").unwrap(),
            "Mid",
            c_mid.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_dest = tt.add_stop(
            StopId::new("dest").unwrap(),
            "Dest",
            c_dest.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let base = 1_766_500_000i64;
        // Feeder arrives mid at +50m. With max_transfer_wait=60m, valid onward dep is [+52m, +112m].
        tt.add_route_with_trip(
            mk_meta(0, "RE 1", "RE", false, &c_hub, &c_mid),
            vec![
                ViewStopTime {
                    stop: s_hub,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(base + 10 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 10 * 60),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: s_mid,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(base + 50 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 50 * 60),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::Scheduled,
        );
        // Suffix B: departs mid at +60m (wait 10m -> VALID!), arrives dest at +210m.
        tt.add_route_with_trip(
            mk_meta(1, "RE B", "RE", false, &c_mid, &c_dest),
            vec![
                ViewStopTime {
                    stop: s_mid,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(base + 60 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 60 * 60),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: s_dest,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(base + 210 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 210 * 60),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::Scheduled,
        );
        // Suffix A: departs mid at +120m (wait 70m -> TOO LATE!), arrives dest at +180m (faster).
        // Old `suffix_dominates` let A kill B because 120m-60m == 60m <= max_wait.
        tt.add_route_with_trip(
            mk_meta(2, "ICE A", "ICE", true, &c_mid, &c_dest),
            vec![
                ViewStopTime {
                    stop: s_mid,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(base + 120 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 120 * 60),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: s_dest,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(base + 180 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 180 * 60),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::Scheduled,
        );
        let windows = vec![HubRecourseWindow {
            hub_cluster: c_hub,
            win_min_sec: base,
            win_max_sec: base + 60 * 60,
        }];
        let res = compute_hub_suffix_recourse(
            &tt,
            &c_dest,
            &windows,
            &SuffixRecourseConfig {
                max_transfer_wait_sec: 3600,
                ..SuffixRecourseConfig::default()
            },
            None,
        );
        assert_eq!(
            res[0].len(),
            1,
            "Suffix B must survive intermediate frontier pruning"
        );
        assert_eq!(res[0][0].legs[1].line_name, "RE B");
    }

    #[test]
    fn reverse_suffix_sweep_falls_back_from_looping_continuation_to_clean_one() {
        let mut tt = SyntheticTimetable::new().with_policy(120, 180);
        let c_hub = ClusterId::new(ClusterEpoch(1), StopId::new("hub").unwrap());
        let c_m1 = ClusterId::new(ClusterEpoch(1), StopId::new("m1").unwrap());
        let c_m2 = ClusterId::new(ClusterEpoch(1), StopId::new("m2").unwrap());
        let c_dest = ClusterId::new(ClusterEpoch(1), StopId::new("dest").unwrap());
        let s_hub = tt.add_stop(
            StopId::new("hub").unwrap(),
            "Hub",
            c_hub.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_m1 = tt.add_stop(
            StopId::new("m1").unwrap(),
            "Mid1",
            c_m1.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_m2 = tt.add_stop(
            StopId::new("m2").unwrap(),
            "Mid2",
            c_m2.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_dest = tt.add_stop(
            StopId::new("dest").unwrap(),
            "Dest",
            c_dest.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let base = 1_766_500_000i64;
        // Trip 0: Hub (+10m) -> Mid1 (+20m) -> Mid2 (+30m)
        tt.add_route_with_trip(
            mk_meta(0, "RE 0", "RE", false, &c_hub, &c_m2),
            vec![
                ViewStopTime {
                    stop: s_hub,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(base + 10 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 10 * 60),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: s_m1,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(base + 20 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 21 * 60),
                    pickup: true,
                    drop_off: true,
                },
                ViewStopTime {
                    stop: s_m2,
                    seq: 3,
                    sched_arr: SchedEpoch::from_utc(base + 30 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 30 * 60),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![ViewStopRt::NO_DATA; 3],
            RealtimeState::Scheduled,
        );
        // Faster 2-leg suffix from Mid2 (+40m) -> Hub (+48m) -> Dest (+80m): explicitly loops through Hub!
        tt.add_route_with_trip(
            mk_meta(1, "RE LOOP1", "RE", false, &c_m2, &c_hub),
            vec![
                ViewStopTime {
                    stop: s_m2,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(base + 40 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 40 * 60),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: s_hub,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(base + 48 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 48 * 60),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::Scheduled,
        );
        tt.add_route_with_trip(
            mk_meta(3, "ICE LOOP2", "ICE", true, &c_hub, &c_dest),
            vec![
                ViewStopTime {
                    stop: s_hub,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(base + 55 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 55 * 60),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: s_dest,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(base + 80 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 80 * 60),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::Scheduled,
        );
        // Clean slower continuation from Mid1 (+35m) -> Dest (+95m).
        tt.add_route_with_trip(
            mk_meta(2, "ICE CLEAN", "ICE", true, &c_m1, &c_dest),
            vec![
                ViewStopTime {
                    stop: s_m1,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(base + 35 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 35 * 60),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: s_dest,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(base + 95 * 60),
                    sched_dep: SchedEpoch::from_utc(base + 95 * 60),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::Scheduled,
        );
        let windows = vec![HubRecourseWindow {
            hub_cluster: c_hub,
            win_min_sec: base,
            win_max_sec: base + 30 * 60,
        }];
        let res = compute_hub_suffix_recourse(
            &tt,
            &c_dest,
            &windows,
            &SuffixRecourseConfig {
                max_transfers: 2,
                ..SuffixRecourseConfig::default()
            },
            None,
        );
        let lines: Vec<Vec<&str>> = res[0]
            .iter()
            .map(|c| c.legs.iter().map(|l| l.line_name.as_str()).collect())
            .collect();
        assert!(
            lines.contains(&vec!["RE 0", "ICE CLEAN"]),
            "clean Mid1 continuation must not be shadowed by faster looping Mid2 suffix; got {lines:?}"
        );
    }
}
