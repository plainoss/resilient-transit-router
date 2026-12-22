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
        self.can_beat_limit_with_legs(stop, earliest_arr_sec, target_arr_limit_sec, 1)
    }

    /// Admissible pruning predicate accounting for at most `remaining_legs`
    /// transit legs left to reach the destination (each able to recover up to
    /// `max_recovery_margin_sec()`).
    #[inline]
    pub fn can_beat_limit_with_legs(
        &self,
        stop: u32,
        earliest_arr_sec: i64,
        target_arr_limit_sec: i64,
        remaining_legs: u8,
    ) -> bool {
        let lb = self.lower_bound_from(stop);
        if lb >= UNREACHABLE_SEC {
            return false;
        }
        let recovery = self
            .config
            .max_recovery_margin_sec()
            .max(0)
            .saturating_mul(i64::from(remaining_legs));
        let adj_lb = lb.saturating_sub(recovery).max(0);
        earliest_arr_sec.saturating_add(adj_lb) <= target_arr_limit_sec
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
    let min_policy_walk = i64::from(view.min_policy_transfer_sec());
    let has_couplings = view.has_any_couplings();

    // Collect directed reverse edges `(from_v, to_u, weight)` into one flat buffer,
    // then pack into CSR (2 allocations instead of `n_stops` Vec allocations).
    let mut flat_edges: Vec<(u32, u32, i64)> = Vec::new();
    let mut deg: Vec<u32> = vec![0u32; n_stops];
    let mut push_edge = |v: usize, u: u32, w: i64| {
        if v < n_stops && (u as usize) < n_stops {
            flat_edges.push((v as u32, u, w));
            deg[v] = deg[v].saturating_add(1);
        }
    };

    // 1. Reverse footpath edges (inter-level edges relaxed to 0 penalty;
    //    horizontal footpaths clamped to min(walk_sec * 0.70, min_policy_walk)).
    for u in 0..n_stops {
        view.visit_footpaths_from(u as u32, &mut |fp| {
            let v = fp.to_stop as usize;
            if v >= n_stops || v == u {
                return;
            }
            let relaxed = if fp.is_inter_level {
                0
            } else {
                let fast_scaled = (f64::from(fp.walk_sec) * 0.70).floor() as i64;
                fast_scaled.max(0).min(min_policy_walk)
            };
            push_edge(v, u as u32, relaxed);
        });
    }

    // 2. Reverse transit edges across ALL trips (including ADDED/DUPLICATED and
    //    RT-Cancelled/Skipped trips so the static fallback pass never loses a
    //    valid itinerary; excluding only services forbidden by TicketMode).
    let mut st_buf = Vec::new();
    let mut peer_buf = Vec::new();
    let mut hop_min: Vec<i64> = Vec::new();
    let mut route_stops_buf: Vec<u32> = Vec::new();

    let n_routes = view.n_routes();
    let mut used_route_fast_path = false;
    if n_routes > 0 && view.route_trip_range(0).is_some() {
        used_route_fast_path = true;
        for r in 0..n_routes {
            let rid = r as u32;
            let Some((first_trip, n_trips)) = view.route_trip_range(rid) else {
                continue;
            };
            if n_trips == 0 {
                continue;
            }
            if let Some(is_ld) = view.route_is_long_distance(rid)
                && !mode_allows_service(mode, is_ld)
            {
                continue;
            }
            // Grab canonical stop list from first trip once per route.
            view.fill_trip_stop_times(first_trip, &mut st_buf);
            if st_buf.len() < 2 {
                continue;
            }
            let n_hops = st_buf.len() - 1;
            route_stops_buf.clear();
            route_stops_buf.extend(st_buf.iter().map(|s| s.stop));
            hop_min.clear();
            hop_min.resize(n_hops, i64::MAX);

            for k in 0..n_trips {
                let tid = first_trip.saturating_add(k);
                let trip_has_rt = view.has_trip_rt(tid);
                view.fill_trip_stop_times(tid, &mut st_buf);
                if st_buf.len() < 2 {
                    continue;
                }
                let local_hops = (st_buf.len() - 1).min(n_hops);
                for pos in 0..local_hops {
                    let a = st_buf[pos];
                    let b = st_buf[pos + 1];
                    let sched_dur = b.sched_arr.get().saturating_sub(a.sched_dep.get()).max(0);
                    let min_dur = if trip_has_rt {
                        let rt_a = view.trip_stop_rt(tid, pos);
                        let rt_b = view.trip_stop_rt(tid, pos + 1);
                        let eff_dep_rt = if rt_a.is_unavailable() {
                            a.sched_dep.get()
                        } else {
                            rt_a.rt_dep(a.sched_dep)
                                .map(|r| r.get())
                                .unwrap_or_else(|| a.sched_dep.get())
                        };
                        let eff_arr_rt = if rt_b.is_unavailable() {
                            b.sched_arr.get()
                        } else {
                            rt_b.rt_arr(b.sched_arr)
                                .map(|r| r.get())
                                .unwrap_or_else(|| b.sched_arr.get())
                        };
                        let rt_dur = eff_arr_rt.saturating_sub(eff_dep_rt).max(0);
                        sched_dur.min(rt_dur)
                    } else {
                        sched_dur
                    };
                    let lb_w = min_dur;
                    if lb_w < hop_min[pos] {
                        hop_min[pos] = lb_w;
                    }
                }

                // Stay-seated continuation (`block_id`): 0-penalty edge connecting last
                // stop of `tid` to first stop of `next_tid`.
                if let Some(next_tid) = view.stay_seated_next(tid)
                    && view
                        .trip_is_long_distance(next_tid)
                        .is_some_and(|ld| mode_allows_service(mode, ld))
                    && let (Some(last), Some(first)) =
                        (st_buf.last(), view.trip_stop_at(next_tid, 0))
                {
                    push_edge(first.stop as usize, last.stop, 0);
                }

                // Wing-train split/join couplings (skipped when timetable has none).
                if has_couplings {
                    for st in &st_buf {
                        view.fill_coupling_peers_at(tid, st.stop, &mut peer_buf);
                        for &peer in &peer_buf {
                            if let Some(peer_st) = view.trip_stop_at(peer, 0)
                                && st.stop != peer_st.stop
                            {
                                push_edge(peer_st.stop as usize, st.stop, 0);
                            }
                        }
                    }
                }
            }

            // Emit at most one collapsed reverse edge per hop for the entire route.
            for (pos, &lb_w) in hop_min.iter().enumerate() {
                if lb_w < i64::MAX {
                    let u = route_stops_buf[pos];
                    let v = route_stops_buf[pos + 1] as usize;
                    push_edge(v, u, lb_w);
                }
            }
        }
    }

    if !used_route_fast_path {
        let n_trips = view.n_trips();
        for trip in 0..n_trips {
            let tid = trip as u32;
            let Some(is_ld) = view.trip_is_long_distance(tid) else {
                continue;
            };
            if !mode_allows_service(mode, is_ld) {
                continue;
            }
            let trip_has_rt = view.has_trip_rt(tid);
            view.fill_trip_stop_times(tid, &mut st_buf);
            if st_buf.len() < 2 {
                continue;
            }
            for pos in 0..(st_buf.len() - 1) {
                let a = st_buf[pos];
                let b = st_buf[pos + 1];
                let sched_dur = b.sched_arr.get().saturating_sub(a.sched_dep.get()).max(0);
                let min_dur = if trip_has_rt {
                    let rt_a = view.trip_stop_rt(tid, pos);
                    let rt_b = view.trip_stop_rt(tid, pos + 1);
                    let eff_dep_rt = if rt_a.is_unavailable() {
                        a.sched_dep.get()
                    } else {
                        rt_a.rt_dep(a.sched_dep)
                            .map(|r| r.get())
                            .unwrap_or_else(|| a.sched_dep.get())
                    };
                    let eff_arr_rt = if rt_b.is_unavailable() {
                        b.sched_arr.get()
                    } else {
                        rt_b.rt_arr(b.sched_arr)
                            .map(|r| r.get())
                            .unwrap_or_else(|| b.sched_arr.get())
                    };
                    let rt_dur = eff_arr_rt.saturating_sub(eff_dep_rt).max(0);
                    sched_dur.min(rt_dur)
                } else {
                    sched_dur
                };
                let lb_w = min_dur;
                push_edge(b.stop as usize, a.stop, lb_w);
            }

            if let Some(next_tid) = view.stay_seated_next(tid)
                && view
                    .trip_is_long_distance(next_tid)
                    .is_some_and(|ld| mode_allows_service(mode, ld))
                && let (Some(last), Some(first)) = (st_buf.last(), view.trip_stop_at(next_tid, 0))
            {
                push_edge(first.stop as usize, last.stop, 0);
            }

            if has_couplings {
                for st in &st_buf {
                    view.fill_coupling_peers_at(tid, st.stop, &mut peer_buf);
                    for &peer in &peer_buf {
                        if let Some(peer_st) = view.trip_stop_at(peer, 0)
                            && st.stop != peer_st.stop
                        {
                            push_edge(peer_st.stop as usize, st.stop, 0);
                        }
                    }
                }
            }
        }
    }

    // Pack flat edges into CSR.
    let mut offsets: Vec<usize> = Vec::with_capacity(n_stops + 1);
    let mut acc = 0usize;
    offsets.push(0);
    for &d in &deg {
        acc = acc.saturating_add(d as usize);
        offsets.push(acc);
    }
    let mut cursor = offsets[..n_stops].to_vec();
    let mut edges: Vec<(u32, i64)> = vec![(0, 0); acc];
    for (v, u, w) in flat_edges {
        let vi = v as usize;
        let idx = cursor[vi];
        edges[idx] = (u, w);
        cursor[vi] = idx + 1;
    }

    // 3. Seed reverse Dijkstra at ALL destination cluster platforms with 0 s
    //    (inter-level destination access is conservatively relaxed to 0).
    let mut dist = vec![UNREACHABLE_SEC; n_stops];
    let mut heap: BinaryHeap<Reverse<(i64, u32)>> = BinaryHeap::new();
    for acc_stop in view.cluster_access_stops(dest_cluster) {
        let s = acc_stop.stop as usize;
        if s < n_stops && dist[s] > 0 {
            dist[s] = 0;
            heap.push(Reverse((0, acc_stop.stop)));
        }
    }

    while let Some(Reverse((d, u))) = heap.pop() {
        let ui = u as usize;
        if ui >= n_stops || d > dist[ui] {
            continue;
        }
        let start = offsets[ui];
        let end = offsets[ui + 1];
        for &(prev, w) in &edges[start..end] {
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
