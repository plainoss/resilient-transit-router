//! Provably admissible backward corridor bound (plan §5.2 item 3).
//!
//! Computes lower-bound remaining travel seconds `lb_sec_to_dest[stop]` from
//! every stop to the destination cluster using:
//! `min(static_time, rt_time) - max_recovery_margin`
//!
//! Accounts for:
//! - Early trains (`RealtimeState::Early` + `max_early_sec` margin)
//! - Hurdle-MoLN `-15 min` early recovery margin (`MOLN_MAX_RECOVERY_SEC`)
//! - `ADDED` / `DUPLICATED` overlay trips
//! - Zero-penalty inter-level edges
//! - `min(TransferPolicy)` across all cluster overrides
//! - Zero-penalty stay-seated (`block_id`) and split/join coupling links

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

use rtr_core::{ClusterId, RealtimeState, SchedEpoch, TicketMode};

use crate::forecast::MOLN_MAX_RECOVERY_SEC;
use crate::timetable_view::{TimetableView, mode_allows_service};

/// Unreachable sentinel used by [`BackwardCorridorBound`].
pub const UNREACHABLE_SEC: i64 = i64::MAX / 4;

/// Configuration for the admissible backward corridor bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CorridorConfig {
    /// Additional margin (seconds) covering early-running trains beyond RT report.
    pub max_early_sec: i64,
    /// Hurdle-MoLN negative recovery shift (defaults to `-15 min` = `900 s`).
    pub moln_recovery_sec: i64,
}

impl Default for CorridorConfig {
    fn default() -> Self {
        Self {
            max_early_sec: 15 * 60,
            moln_recovery_sec: MOLN_MAX_RECOVERY_SEC,
        }
    }
}

impl CorridorConfig {
    pub const fn max_recovery_margin_sec(self) -> i64 {
        self.max_early_sec.saturating_add(self.moln_recovery_sec)
    }
}

/// Admissible lower bound on remaining travel seconds to the destination cluster.
#[derive(Debug, Clone)]
pub struct BackwardCorridorBound {
    /// Per-stop lower bound (`UNREACHABLE_SEC` if no admissible path exists).
    pub lb_sec_to_dest: Vec<i64>,
    pub config: CorridorConfig,
}

impl BackwardCorridorBound {
    /// Returns true if `stop` can still reach destination within `slack_budget_sec`.
    #[inline]
    pub fn is_stop_reachable(&self, stop: u32) -> bool {
        self.lb_sec_to_dest
            .get(stop as usize)
            .is_some_and(|&v| v < UNREACHABLE_SEC)
    }

    /// Lower-bound remaining travel seconds from `stop` to destination cluster.
    #[inline]
    pub fn lower_bound_from(&self, stop: u32) -> i64 {
        self.lb_sec_to_dest
            .get(stop as usize)
            .copied()
            .unwrap_or(UNREACHABLE_SEC)
    }

    /// Checks whether arriving at `stop` at `earliest_arr_sec` could still reach
    /// destination by `target_arr_limit_sec` (admissible pruning predicate).
    #[inline]
    pub fn can_beat_limit(
        &self,
        stop: u32,
        earliest_arr_sec: i64,
        target_arr_limit_sec: i64,
    ) -> bool {
        let lb = self.lower_bound_from(stop);
        if lb >= UNREACHABLE_SEC {
            return false;
        }
        earliest_arr_sec.saturating_add(lb) <= target_arr_limit_sec
    }
}

/// Computes the provably admissible backward corridor lower bound via reverse
/// Dijkstra over the relaxed graph.
///
/// Every edge weight in this reverse graph is guaranteed `<=` the actual minimum
/// travel time of any feasible transit leg, transfer, inter-level walk, early
/// train, Hurdle-MoLN `-15 min` recovery, or `ADDED`/`DUPLICATED` trip.
pub fn compute_backward_corridor_bound<T: TimetableView>(
    view: &T,
    dest_cluster: &ClusterId,
    mode: TicketMode,
    config: CorridorConfig,
) -> BackwardCorridorBound {
    let n_stops = view.n_stops();
    let mut rev_adj: Vec<Vec<(u32, i64)>> = vec![Vec::new(); n_stops];
    let margin = config.max_recovery_margin_sec().max(0);
    let min_policy_walk = i64::from(view.min_policy_transfer_sec());

    // 1. Reverse footpath edges (inter-level edges relaxed to 0 penalty;
    //    horizontal footpaths clamped to min(walk_sec * 0.70, min_policy_walk)).
    for u in 0..n_stops {
        for fp in view.footpaths_from(u as u32) {
            let v = fp.to_stop as usize;
            if v >= n_stops || v == u {
                continue;
            }
            let relaxed = if fp.is_inter_level {
                0
            } else {
                let fast_scaled = (f64::from(fp.walk_sec) * 0.70).floor() as i64;
                fast_scaled.max(0).min(min_policy_walk)
            };
            rev_adj[v].push((u as u32, relaxed));
        }
    }

    // 2. Reverse transit edges across ALL trips (including ADDED/DUPLICATED,
    //    excluding Cancelled trips and services forbidden by TicketMode).
    let n_trips = view.n_trips();
    for trip in 0..n_trips {
        let tid = trip as u32;
        if view.trip_state(tid) == RealtimeState::Cancelled {
            continue;
        }
        let Some(meta) = view.trip_meta(tid) else {
            continue;
        };
        if !mode_allows_service(mode, meta.is_long_distance) {
            continue;
        }
        let sts = view.trip_stop_times(tid);
        if sts.len() < 2 {
            continue;
        }
        for pos in 0..(sts.len() - 1) {
            let a = sts[pos];
            let b = sts[pos + 1];
            let rt_a = view.trip_stop_rt(tid, pos);
            let rt_b = view.trip_stop_rt(tid, pos + 1);
            if rt_a.is_unavailable() && rt_b.is_unavailable() {
                continue;
            }
            let sched_dur = b.sched_arr.get().saturating_sub(a.sched_dep.get()).max(0);
            let eff_dep_rt = rt_a
                .rt_dep(a.sched_dep)
                .map(|r| r.get())
                .unwrap_or_else(|| a.sched_dep.get());
            let eff_arr_rt = rt_b
                .rt_arr(b.sched_arr)
                .map(|r| r.get())
                .unwrap_or_else(|| b.sched_arr.get());
            let rt_dur = eff_arr_rt.saturating_sub(eff_dep_rt).max(0);
            let min_dur = sched_dur.min(rt_dur);
            // Subtract max recovery margin (early trains + Hurdle-MoLN -15m) per hop,
            // floored at 0 so Dijkstra weights stay non-negative and admissible.
            let lb_w = min_dur.saturating_sub(margin).max(0);
            let u = a.stop as usize;
            let v = b.stop as usize;
            if u < n_stops && v < n_stops {
                rev_adj[v].push((a.stop, lb_w));
            }
        }

        // Stay-seated continuation (`block_id`): 0-penalty edge connecting last
        // stop of `tid` to first stop of `next_tid`.
        if let Some(next_tid) = view.stay_seated_next(tid)
            && view.trip_state(next_tid) != RealtimeState::Cancelled
            && let Some(next_meta) = view.trip_meta(next_tid)
            && mode_allows_service(mode, next_meta.is_long_distance)
        {
            let next_sts = view.trip_stop_times(next_tid);
            if let (Some(last), Some(first)) = (sts.last(), next_sts.first()) {
                let u = last.stop as usize;
                let v = first.stop as usize;
                if u < n_stops && v < n_stops {
                    rev_adj[v].push((last.stop, 0));
                }
            }
        }

        // Wing-train split/join couplings: 0-penalty at shared coupling stop
        // (already same stop, kept explicit for multi-stop platform variants).
        for st in &sts {
            for peer in view.coupling_peers_at(tid, st.stop) {
                if view.trip_state(peer) == RealtimeState::Cancelled {
                    continue;
                }
                let peer_sts = view.trip_stop_times(peer);
                if let Some(peer_st) = peer_sts.first() {
                    let u = st.stop as usize;
                    let v = peer_st.stop as usize;
                    if u < n_stops && v < n_stops && u != v {
                        rev_adj[v].push((st.stop, 0));
                    }
                }
            }
        }
    }

    // 3. Seed reverse Dijkstra at ALL destination cluster platforms with 0 s
    //    (inter-level destination access is conservatively relaxed to 0).
    let mut dist = vec![UNREACHABLE_SEC; n_stops];
    let mut heap: BinaryHeap<Reverse<(i64, u32)>> = BinaryHeap::new();
    for acc in view.cluster_access_stops(dest_cluster) {
        let s = acc.stop as usize;
        if s < n_stops && dist[s] > 0 {
            dist[s] = 0;
            heap.push(Reverse((0, acc.stop)));
        }
    }

    while let Some(Reverse((d, u))) = heap.pop() {
        let ui = u as usize;
        if ui >= n_stops || d > dist[ui] {
            continue;
        }
        for &(prev, w) in &rev_adj[ui] {
            let pi = prev as usize;
            let nd = d.saturating_add(w);
            if pi < n_stops && nd < dist[pi] {
                dist[pi] = nd;
                heap.push(Reverse((nd, prev)));
            }
        }
    }

    BackwardCorridorBound {
        lb_sec_to_dest: dist,
        config,
    }
}

/// Unpruned brute-force transit-sequence baseline used ONLY for CI recall proofs
/// verifying that backward corridor pruning + RAPTOR never drop any feasible
/// candidate.
#[allow(clippy::too_many_arguments)]
pub fn brute_force_feasible_sequences<T: TimetableView>(
    view: &T,
    origin_cluster: &ClusterId,
    dest_cluster: &ClusterId,
    min_dep: SchedEpoch,
    max_dep: SchedEpoch,
    mode: TicketMode,
    max_transfers: u8,
    use_rt: bool,
) -> HashSet<Vec<rtr_core::TransitRunKey>> {
    let dest_stops: HashSet<u32> = view
        .cluster_access_stops(dest_cluster)
        .into_iter()
        .map(|a| a.stop)
        .collect();
    let origin_stops: Vec<u32> = view
        .cluster_access_stops(origin_cluster)
        .into_iter()
        .map(|a| a.stop)
        .collect();
    let max_legs = usize::from(max_transfers) + 1;
    let mut results: HashSet<Vec<rtr_core::TransitRunKey>> = HashSet::new();

    #[allow(clippy::too_many_arguments)]
    fn dfs<T: TimetableView>(
        view: &T,
        cur_stop: u32,
        ready_sec: i64,
        legs_so_far: &mut Vec<rtr_core::TransitRunKey>,
        prev_trip: Option<u32>,
        dest_stops: &HashSet<u32>,
        min_dep: SchedEpoch,
        max_dep: SchedEpoch,
        mode: TicketMode,
        max_legs: usize,
        use_rt: bool,
        visited_trips: &mut HashSet<u32>,
        out: &mut HashSet<Vec<rtr_core::TransitRunKey>>,
    ) {
        if !legs_so_far.is_empty() && dest_stops.contains(&cur_stop) {
            out.insert(legs_so_far.clone());
        }
        if legs_so_far.len() >= max_legs {
            return;
        }
        // Candidate next stops via zero walk (same stop) + all footpaths.
        let mut board_stops: Vec<(u32, u32)> = vec![(cur_stop, 0)];
        for fp in view.footpaths_from(cur_stop) {
            board_stops.push((fp.to_stop, fp.walk_sec));
        }

        for (bs, walk_sec) in board_stops {
            let routes = view.routes_at_stop(bs);
            for (route, pos) in routes {
                for trip in view.route_trips(route) {
                    if visited_trips.contains(&trip) {
                        continue;
                    }
                    if use_rt && view.trip_state(trip) == RealtimeState::Cancelled {
                        continue;
                    }
                    let Some(meta) = view.trip_meta(trip) else {
                        continue;
                    };
                    if !mode_allows_service(mode, meta.is_long_distance) {
                        continue;
                    }
                    // Static pass skips ADDED/DUPLICATED trips only when !use_rt.
                    if !use_rt && meta.is_added_or_duplicated {
                        continue;
                    }
                    let sts = view.trip_stop_times(trip);
                    let Some(board_st) = sts.get(pos as usize) else {
                        continue;
                    };
                    if !board_st.pickup {
                        continue;
                    }
                    let board_rt = view.trip_stop_rt(trip, pos as usize);
                    if use_rt && board_rt.is_unavailable() {
                        continue;
                    }
                    // First transit leg bounded strictly on scheduled departure.
                    if legs_so_far.is_empty() {
                        if board_st.sched_dep < min_dep || board_st.sched_dep > max_dep {
                            continue;
                        }
                    } else {
                        let is_stay_seated = prev_trip
                            .and_then(|pt| view.stay_seated_next(pt))
                            .is_some_and(|nt| nt == trip);
                        let transfer_req = if is_stay_seated {
                            0i64
                        } else if bs == cur_stop {
                            i64::from(view.base_transfer_sec(cur_stop, bs))
                        } else {
                            i64::from(walk_sec)
                        };
                        let eff_dep = if use_rt {
                            board_rt
                                .rt_dep(board_st.sched_dep)
                                .map(|r| r.get())
                                .unwrap_or_else(|| board_st.sched_dep.get())
                        } else {
                            board_st.sched_dep.get()
                        };
                        if eff_dep < ready_sec.saturating_add(transfer_req) {
                            continue;
                        }
                    }

                    let Some(board_sid) = view.stop_id(board_st.stop).cloned() else {
                        continue;
                    };
                    visited_trips.insert(trip);
                    for (apos, alight_st) in sts.iter().enumerate().skip(pos as usize + 1) {
                        if !alight_st.drop_off {
                            continue;
                        }
                        let alight_rt = view.trip_stop_rt(trip, apos);
                        if use_rt && alight_rt.is_unavailable() {
                            continue;
                        }
                        let Some(alight_sid) = view.stop_id(alight_st.stop).cloned() else {
                            continue;
                        };
                        let Ok(key) = rtr_core::TransitRunKey::try_new(
                            rtr_core::LegKind::Transit,
                            meta.operator_uid.clone(),
                            meta.journey_uid.clone(),
                            board_sid.clone(),
                            alight_sid,
                            board_st.sched_dep,
                        ) else {
                            continue;
                        };
                        let eff_arr = if use_rt {
                            alight_rt
                                .rt_arr(alight_st.sched_arr)
                                .map(|r| r.get())
                                .unwrap_or_else(|| alight_st.sched_arr.get())
                        } else {
                            alight_st.sched_arr.get()
                        };
                        legs_so_far.push(key);
                        dfs(
                            view,
                            alight_st.stop,
                            eff_arr,
                            legs_so_far,
                            Some(trip),
                            dest_stops,
                            min_dep,
                            max_dep,
                            mode,
                            max_legs,
                            use_rt,
                            visited_trips,
                            out,
                        );
                        legs_so_far.pop();
                    }
                    visited_trips.remove(&trip);
                }
            }
        }
    }

    for os in origin_stops {
        let mut legs = Vec::new();
        let mut visited = HashSet::new();
        dfs(
            view,
            os,
            min_dep.get(),
            &mut legs,
            None,
            &dest_stops,
            min_dep,
            max_dep,
            mode,
            max_legs,
            use_rt,
            &mut visited,
            &mut results,
        );
    }
    results
}
