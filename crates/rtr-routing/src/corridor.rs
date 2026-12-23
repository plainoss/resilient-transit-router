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

/// Precomputed static reverse CSR graph (compact `u32` edge weights) built once
/// per immutable [`Timetable`] (and transfer policy). On every cache miss,
/// [`compute_backward_corridor_bound_with_static`] skips scanning all static trips
/// and only layers RT-faster-than-static hops + virtual `ADDED`/`DUPLICATED` trips
/// before running a single fast `u32` reverse Dijkstra.
#[derive(Debug, Clone)]
pub struct StaticCorridorGraph {
    n_stops: usize,
    mode: TicketMode,
    offsets: Vec<usize>,
    edges: Vec<(u32, u32)>,
}

impl StaticCorridorGraph {
    #[inline]
    pub fn n_stops(&self) -> usize {
        self.n_stops
    }

    #[inline]
    pub fn mode(&self) -> TicketMode {
        self.mode
    }
}

/// Admissible relaxed reverse-edge weight of a footpath (inter-level edges relax to `0`;
/// horizontal footpaths to `min(0.35 * walk, min_policy_walk)`, i.e. `0.70` for
/// `WalkPace::Fast` times the `0.50` minimum K-sweep scale).
#[inline]
fn relaxed_footpath_weight(is_inter_level: bool, walk_sec: u32, min_policy_walk: i64) -> i64 {
    if is_inter_level {
        0
    } else {
        let fast_scaled = (f64::from(walk_sec) * 0.35).floor() as i64;
        fast_scaled.max(0).min(min_policy_walk)
    }
}

/// Builds a [`StaticCorridorGraph`] for `mode` using static schedules, relaxed
/// footpaths (`min_policy_transfer_sec`), stay-seated links, and wing couplings.
pub fn build_static_corridor_graph<T: TimetableView>(
    view: &T,
    mode: TicketMode,
) -> StaticCorridorGraph {
    let n_stops = view.n_stops();
    let min_policy_walk = i64::from(view.min_policy_transfer_sec());
    let has_couplings = view.has_any_couplings();

    let mut flat_edges: Vec<(u32, u32, u32)> = Vec::new();
    let mut deg: Vec<u32> = vec![0u32; n_stops];
    let mut push_edge = |v: usize, u: u32, w: i64| {
        if v < n_stops && (u as usize) < n_stops {
            let wu = u32::try_from(w.max(0)).unwrap_or(u32::MAX);
            flat_edges.push((v as u32, u, wu));
            deg[v] = deg[v].saturating_add(1);
        }
    };

    for u in 0..n_stops {
        view.visit_footpaths_from(u as u32, &mut |fp| {
            let v = fp.to_stop as usize;
            if v >= n_stops || v == u {
                return;
            }
            let relaxed = relaxed_footpath_weight(fp.is_inter_level, fp.walk_sec, min_policy_walk);
            push_edge(v, u as u32, relaxed);
        });
    }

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
                view.fill_trip_stop_times(tid, &mut st_buf);
                if st_buf.len() < 2 {
                    continue;
                }
                let local_hops = (st_buf.len() - 1).min(n_hops);
                for pos in 0..local_hops {
                    let a = st_buf[pos];
                    let b = st_buf[pos + 1];
                    let sched_dur = b.sched_arr.get().saturating_sub(a.sched_dep.get()).max(0);
                    if sched_dur < hop_min[pos] {
                        hop_min[pos] = sched_dur;
                    }
                }
                if let Some(next_tid) = view.stay_seated_next(tid)
                    && view
                        .trip_is_long_distance(next_tid)
                        .is_some_and(|ld| mode_allows_service(mode, ld))
                    && let (Some(last), Some(first)) =
                        (st_buf.last(), view.trip_stop_at(next_tid, 0))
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
            for (pos, &lb_w) in hop_min.iter().enumerate() {
                if lb_w < i64::MAX {
                    push_edge(
                        route_stops_buf[pos + 1] as usize,
                        route_stops_buf[pos],
                        lb_w,
                    );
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
            view.fill_trip_stop_times(tid, &mut st_buf);
            if st_buf.len() < 2 {
                continue;
            }
            for pos in 0..(st_buf.len() - 1) {
                let a = st_buf[pos];
                let b = st_buf[pos + 1];
                let sched_dur = b.sched_arr.get().saturating_sub(a.sched_dep.get()).max(0);
                push_edge(b.stop as usize, a.stop, sched_dur);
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

    let mut offsets: Vec<usize> = Vec::with_capacity(n_stops + 1);
    let mut acc = 0usize;
    offsets.push(0);
    for &d in &deg {
        acc = acc.saturating_add(d as usize);
        offsets.push(acc);
    }
    let mut cursor = offsets[..n_stops].to_vec();
    let mut edges: Vec<(u32, u32)> = vec![(0, 0); acc];
    for (v, u, w) in flat_edges {
        let vi = v as usize;
        let idx = cursor[vi];
        edges[idx] = (u, w);
        cursor[vi] = idx + 1;
    }

    StaticCorridorGraph {
        n_stops,
        mode,
        offsets,
        edges,
    }
}

/// Fast provably admissible backward corridor bound using a precomputed
/// [`StaticCorridorGraph`]: only inspects trips with RT overlay entries (plus
/// virtual `ADDED`/`DUPLICATED` trips) instead of rescanning all static trips.
pub fn compute_backward_corridor_bound_with_static<T: TimetableView>(
    view: &T,
    static_graph: &StaticCorridorGraph,
    dest_cluster: &ClusterId,
    config: CorridorConfig,
) -> BackwardCorridorBound {
    let n_stops = static_graph.n_stops;
    let mode = static_graph.mode;
    if n_stops != view.n_stops() {
        return compute_backward_corridor_bound(view, dest_cluster, mode, config);
    }
    let mut rt_edges: Vec<(u32, u32, u32)> = Vec::new();
    let mut rt_deg: Vec<u32> = vec![0u32; n_stops];
    let mut st_buf = Vec::new();

    let supported = view.visit_rt_trip_ids(&mut |tid| {
        let Some(is_ld) = view.trip_is_long_distance(tid) else {
            return;
        };
        if !mode_allows_service(mode, is_ld) {
            return;
        }
        view.fill_trip_stop_times(tid, &mut st_buf);
        if st_buf.len() < 2 {
            return;
        }
        let is_virtual = view.trip_is_added_or_duplicated(tid);
        let mut last_avail: Option<(usize, u32, i64, i64)> = None;
        for (pos, &s) in st_buf.iter().enumerate() {
            let rt = view.trip_stop_rt(tid, pos);
            if rt.is_unavailable() {
                continue;
            }
            let eff_arr_rt = rt
                .rt_arr(s.sched_arr)
                .map(|r| r.get())
                .unwrap_or_else(|| s.sched_arr.get());
            let eff_dep_rt = rt
                .rt_dep(s.sched_dep)
                .map(|r| r.get())
                .unwrap_or_else(|| s.sched_dep.get());
            if let Some((prev_pos, prev_stop, prev_sched_dep, prev_eff_dep_rt)) = last_avail {
                let bridged = prev_pos + 1 != pos;
                let sched_span = s.sched_arr.get().saturating_sub(prev_sched_dep).max(0);
                let rt_span = eff_arr_rt.saturating_sub(prev_eff_dep_rt).max(0);
                if (is_virtual || bridged || rt_span < sched_span) && s.stop != prev_stop {
                    let v = s.stop as usize;
                    if v < n_stops && (prev_stop as usize) < n_stops {
                        let w = u32::try_from(rt_span.min(sched_span)).unwrap_or(u32::MAX);
                        rt_edges.push((v as u32, prev_stop, w));
                        rt_deg[v] = rt_deg[v].saturating_add(1);
                    }
                }
            }
            last_avail = Some((pos, s.stop, s.sched_dep.get(), eff_dep_rt));
        }
    });
    if !supported {
        return compute_backward_corridor_bound(view, dest_cluster, mode, config);
    }

    // Per-request user transfer-walk overrides (`hub_walks`): the cached static graph was
    // built WITHOUT them, so a LOWER override would make its footpath edges inadmissible.
    // Re-add the overridden clusters' footpath edges (relaxed exactly like the static ones,
    // `min(0.35 * walk, min_policy)`) into the RT layer; the reverse Dijkstra takes the
    // minimum over both layers, so the bound stays admissible (never larger than the
    // override-aware true lower bound) while the cached graph stays untouched.
    let min_policy_walk = i64::from(view.min_policy_transfer_sec());
    view.visit_user_override_stops(&mut |u| {
        view.visit_footpaths_from(u, &mut |fp| {
            let v = fp.to_stop as usize;
            if v >= n_stops || v == u as usize {
                return;
            }
            let w = relaxed_footpath_weight(fp.is_inter_level, fp.walk_sec, min_policy_walk);
            rt_edges.push((v as u32, u, u32::try_from(w.max(0)).unwrap_or(u32::MAX)));
            rt_deg[v] = rt_deg[v].saturating_add(1);
        });
    });

    let (rt_offsets, rt_csr) = if rt_edges.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        let mut offsets = Vec::with_capacity(n_stops + 1);
        let mut acc = 0usize;
        offsets.push(0);
        for &d in &rt_deg {
            acc = acc.saturating_add(d as usize);
            offsets.push(acc);
        }
        let mut cursor = offsets[..n_stops].to_vec();
        let mut csr = vec![(0u32, 0u32); acc];
        for (v, u, w) in rt_edges {
            let vi = v as usize;
            let idx = cursor[vi];
            csr[idx] = (u, w);
            cursor[vi] = idx + 1;
        }
        (offsets, csr)
    };
    let has_rt_csr = !rt_offsets.is_empty();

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
        let s_start = static_graph.offsets[ui];
        let s_end = static_graph.offsets[ui + 1];
        for &(prev, w) in &static_graph.edges[s_start..s_end] {
            let pi = prev as usize;
            let nd = d.saturating_add(i64::from(w));
            if pi < n_stops && nd < dist[pi] {
                dist[pi] = nd;
                heap.push(Reverse((nd, prev)));
            }
        }
        if has_rt_csr {
            let r_start = rt_offsets[ui];
            let r_end = rt_offsets[ui + 1];
            for &(prev, w) in &rt_csr[r_start..r_end] {
                let pi = prev as usize;
                let nd = d.saturating_add(i64::from(w));
                if pi < n_stops && nd < dist[pi] {
                    dist[pi] = nd;
                    heap.push(Reverse((nd, prev)));
                }
            }
        }
    }

    BackwardCorridorBound {
        lb_sec_to_dest: dist,
        config,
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
    //    horizontal footpaths clamped to min(walk_sec * 0.70 * 0.50, min_policy_walk)
    //    to remain strictly admissible under WalkPace::Fast (0.70) and the minimum
    //    k_sweep_scale floor (0.50) in scale_intermediate_transfer_sec).
    for u in 0..n_stops {
        view.visit_footpaths_from(u as u32, &mut |fp| {
            let v = fp.to_stop as usize;
            if v >= n_stops || v == u {
                return;
            }
            let relaxed = relaxed_footpath_weight(fp.is_inter_level, fp.walk_sec, min_policy_walk);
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
                    if sched_dur < hop_min[pos] {
                        hop_min[pos] = sched_dur;
                    }
                }
                if trip_has_rt {
                    let mut last_avail: Option<(usize, u32, i64, i64)> = None;
                    for (pos, &s) in st_buf.iter().enumerate() {
                        let rt = view.trip_stop_rt(tid, pos);
                        if rt.is_unavailable() {
                            continue;
                        }
                        let eff_arr_rt = rt
                            .rt_arr(s.sched_arr)
                            .map(|r| r.get())
                            .unwrap_or_else(|| s.sched_arr.get());
                        let eff_dep_rt = rt
                            .rt_dep(s.sched_dep)
                            .map(|r| r.get())
                            .unwrap_or_else(|| s.sched_dep.get());
                        if let Some((prev_pos, prev_stop, prev_sched_dep, prev_eff_dep_rt)) =
                            last_avail
                        {
                            let sched_span =
                                s.sched_arr.get().saturating_sub(prev_sched_dep).max(0);
                            let rt_span = eff_arr_rt.saturating_sub(prev_eff_dep_rt).max(0);
                            let lb_w = sched_span.min(rt_span);
                            if prev_pos + 1 == pos && prev_pos < local_hops {
                                if lb_w < hop_min[prev_pos] {
                                    hop_min[prev_pos] = lb_w;
                                }
                            } else if s.stop != prev_stop {
                                push_edge(s.stop as usize, prev_stop, lb_w);
                            }
                        }
                        last_avail = Some((pos, s.stop, s.sched_dep.get(), eff_dep_rt));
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
                push_edge(b.stop as usize, a.stop, sched_dur);
            }
            if trip_has_rt {
                let mut last_avail: Option<(usize, u32, i64, i64)> = None;
                for (pos, &s) in st_buf.iter().enumerate() {
                    let rt = view.trip_stop_rt(tid, pos);
                    if rt.is_unavailable() {
                        continue;
                    }
                    let eff_arr_rt = rt
                        .rt_arr(s.sched_arr)
                        .map(|r| r.get())
                        .unwrap_or_else(|| s.sched_arr.get());
                    let eff_dep_rt = rt
                        .rt_dep(s.sched_dep)
                        .map(|r| r.get())
                        .unwrap_or_else(|| s.sched_dep.get());
                    if let Some((prev_pos, prev_stop, prev_sched_dep, prev_eff_dep_rt)) = last_avail
                    {
                        let bridged = prev_pos + 1 != pos;
                        let sched_span = s.sched_arr.get().saturating_sub(prev_sched_dep).max(0);
                        let rt_span = eff_arr_rt.saturating_sub(prev_eff_dep_rt).max(0);
                        if (bridged || rt_span < sched_span) && s.stop != prev_stop {
                            push_edge(s.stop as usize, prev_stop, sched_span.min(rt_span));
                        }
                    }
                    last_avail = Some((pos, s.stop, s.sched_dep.get(), eff_dep_rt));
                }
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::forecast::NoForecastSource;
    use crate::raptor::{RaptorConfig, discover_candidates, scale_intermediate_transfer_sec};
    use crate::timetable_view::{SyntheticTimetable, ViewStopRt, ViewStopTime};
    use rtr_core::{
        AgencyId, FeedId, JourneyUidKey, JourneyUidV2, LevelTag, OperatorUid, QueryRequest,
        RiskProfile, StopId, WalkPace,
    };

    fn vst(stop: u32, seq: u32, arr: i64, dep: i64) -> ViewStopTime {
        ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        }
    }

    fn make_uid(op: &OperatorUid, line: &str, o: &ClusterId, d: &ClusterId) -> JourneyUidV2 {
        JourneyUidV2::compute(&JourneyUidKey {
            operator_uid: op.clone(),
            service_class: "ICE".to_string(),
            line_token: line.to_string(),
            origin_cluster: o.clone(),
            dest_cluster: d.clone(),
            service_date: "2026-12-22".to_string(),
            disambig: line.to_string(),
        })
        .unwrap()
    }

    #[test]
    fn corridor_horizontal_footpath_relaxation_is_admissible_for_fast_and_k_sweep() {
        let paces = [
            WalkPace::Fast,
            WalkPace::Normal,
            WalkPace::Relaxed3,
            WalkPace::Relaxed5,
        ];
        let scales = [0.1, 0.5, 0.7, 0.85, 1.0, 1.25];
        for walk_sec in 0..=2000u32 {
            let relaxed = (f64::from(walk_sec) * 0.35).floor() as i64;
            for pace in paces {
                for &k in &scales {
                    let actual = i64::from(scale_intermediate_transfer_sec(walk_sec, pace, k));
                    assert!(
                        relaxed <= actual,
                        "inadmissible relaxation for walk_sec={walk_sec}, pace={pace:?}, k={k}: relaxed={relaxed} > actual={actual}"
                    );
                }
            }
        }
    }

    #[test]
    fn corridor_bound_retains_fast_k_sweep_horizontal_footpath_route() {
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let c_o = SyntheticTimetable::cluster("o").unwrap();
        let c_a = SyntheticTimetable::cluster("a").unwrap();
        let c_b = SyntheticTimetable::cluster("b").unwrap();
        let c_d = SyntheticTimetable::cluster("d").unwrap();
        // High min_policy_walk so the horizontal footpath relaxation factor (0.35 vs 0.70) governs.
        let mut tt = SyntheticTimetable::new().with_policy(1000, 1000);
        let s_o = tt.add_stop(
            StopId::new("o").unwrap(),
            "O",
            c_o.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_a = tt.add_stop(
            StopId::new("a").unwrap(),
            "A",
            c_a.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_b = tt.add_stop(
            StopId::new("b").unwrap(),
            "B",
            c_b.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_d = tt.add_stop(
            StopId::new("d").unwrap(),
            "D",
            c_d.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        // Horizontal 600s footpath between A and B:
        // - old 0.70 factor -> 420s
        // - new 0.35 factor -> 210s (matches Fast + min k=0.50: 600*0.70*0.50 = 210s)
        tt.add_footpath(s_a, s_b, 600, false, true);

        // Trip 1: O(10:00) -> A(10:10)
        let t1 = SyntheticTimetable::make_trip_meta(
            "ICE 1",
            "ICE",
            true,
            op.clone(),
            make_uid(&op, "ICE 1", &c_o, &c_a),
            false,
        );
        tt.add_route_with_trip(
            t1,
            vec![vst(s_o, 1, 36_000, 36_000), vst(s_a, 2, 36_600, 36_600)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        // Trip 2: B(10:13:30 = 36810, reachable ONLY under Fast+k=0.50 walk=210s) -> D(10:20)
        let t2 = SyntheticTimetable::make_trip_meta(
            "ICE 2",
            "ICE",
            true,
            op.clone(),
            make_uid(&op, "ICE 2", &c_b, &c_d),
            false,
        );
        tt.add_route_with_trip(
            t2,
            vec![vst(s_b, 1, 36_810, 36_810), vst(s_d, 2, 37_200, 37_200)],
            Vec::new(),
            RealtimeState::Scheduled,
        );

        let corr =
            compute_backward_corridor_bound(&tt, &c_d, TicketMode::Flex, CorridorConfig::default());
        // B -> D = 390s; A -> B relaxed = 210s; total A -> D = 600s (old 0.70 would have been 810s!).
        assert_eq!(corr.lower_bound_from(s_b), 390);
        assert_eq!(corr.lower_bound_from(s_a), 600);

        let req = QueryRequest {
            origin: c_o,
            destination: c_d,
            min_dep: SchedEpoch::from_utc(35_000),
            max_dep: SchedEpoch::from_utc(37_000),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Fast,
            max_transfers: 2,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        let cfg = RaptorConfig {
            k_sweep_scales: vec![0.5],
            enable_corridor_pruning: true,
            ..RaptorConfig::default()
        };
        let cands = discover_candidates(&tt, &NoForecastSource, &req, &cfg).unwrap();
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].legs.len(), 2);
        assert_eq!(cands[0].legs[1].base_transfer_walk_before_sec, 600);
        assert_eq!(cands[0].legs[1].transfer_walk_before_sec, 210);
    }

    #[test]
    fn corridor_bridges_skipped_stops_directly_for_both_static_and_full_paths() {
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let c_a = SyntheticTimetable::cluster("a").unwrap();
        let c_m = SyntheticTimetable::cluster("m").unwrap();
        let c_b = SyntheticTimetable::cluster("b").unwrap();
        let mut tt = SyntheticTimetable::new().with_policy(60, 60);
        let s_a = tt.add_stop(
            StopId::new("a").unwrap(),
            "A",
            c_a.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_m = tt.add_stop(
            StopId::new("m").unwrap(),
            "M",
            c_m.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_b = tt.add_stop(
            StopId::new("b").unwrap(),
            "B",
            c_b.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let t = SyntheticTimetable::make_trip_meta(
            "ICE 7",
            "ICE",
            true,
            op.clone(),
            make_uid(&op, "ICE 7", &c_a, &c_b),
            false,
        );
        // Stop M is skipped in RT; A departs +600 late and B arrives on time (rt_span=1200 < sched_span=1800).
        tt.add_route_with_trip(
            t,
            vec![
                vst(s_a, 1, 10_000, 10_000),
                vst(s_m, 2, 10_900, 11_000),
                vst(s_b, 3, 11_800, 11_800),
            ],
            vec![
                ViewStopRt {
                    state: RealtimeState::Delayed(600),
                    arr_delay_sec: Some(600),
                    dep_delay_sec: Some(600),
                    track_changed: false,
                },
                ViewStopRt {
                    state: RealtimeState::Skipped,
                    arr_delay_sec: None,
                    dep_delay_sec: None,
                    track_changed: false,
                },
                ViewStopRt {
                    state: RealtimeState::Scheduled,
                    arr_delay_sec: Some(0),
                    dep_delay_sec: Some(0),
                    track_changed: false,
                },
            ],
            RealtimeState::Delayed(600),
        );
        let full =
            compute_backward_corridor_bound(&tt, &c_b, TicketMode::Flex, CorridorConfig::default());
        assert_eq!(full.lower_bound_from(s_a), 1_200);
        // Static edge A->M->B stays preserved for static fallback (M->B = 800).
        assert_eq!(full.lower_bound_from(s_m), 800);
    }
}
