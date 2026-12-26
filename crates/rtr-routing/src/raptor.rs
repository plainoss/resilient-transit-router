//! Stochastic-safe RAPTOR / McRAPTOR over dense indices with:
//! - Unscaled origin/destination cluster expansion (`access_sec` never K-sweep scaled)
//! - `[min_dep, max_dep]` bounded strictly on first transit leg's `SchedEpoch`
//! - `block_id` stay-seated continuation & wing-train coupling support
//! - Transitively closed footpaths honoring `WalkPace` & `TransferPolicy`
//! - Provably admissible backward corridor bound pruning
//! - Risk-augmented Pareto dominance `(arr, transfers, risk_upper_bound)` + `ε`-slack
//! - Explicit retention of non-dominated direct & 1-transfer candidates up to `min_arr + slack`
//! - `Vec<TransitRunKey>` transit-only dedup across K-sweep profiles & static-vs-RT passes

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock, PoisonError};

use rtr_core::{
    JourneyUidV2, LegKind, QueryRequest, RealtimeState, RtEpoch, SchedEpoch, StopId, TicketMode,
    TransitRunKey, WalkPace,
};
use serde::{Deserialize, Serialize};

use crate::corridor::{BackwardCorridorBound, CorridorConfig, compute_backward_corridor_bound};
use crate::error::{Result, RoutingError};
use crate::forecast::{ForecastSource, StopEventForecast};
use crate::timetable_view::{
    ClusterAccess, TimetableView, TripStopTimes, ViewFootpath, ViewStopTime, ViewTripMeta,
    mode_allows_service,
};

/// Default `ε`-slack (45 min) for stochastic-safe RAPTOR dominance.
pub const DEFAULT_RISK_SLACK_SEC: i64 = 45 * 60;

/// Default maximum wait (12 h) between consecutive legs at a single transfer.
/// Preserves legitimate overnight connections while pruning multi-day layovers.
pub const DEFAULT_MAX_TRANSFER_WAIT_SEC: i64 = 12 * 3600;

/// Default K-sweep intermediate transfer-time multipliers.
pub const DEFAULT_K_SWEEP_SCALES: [f64; 4] = [1.0, 0.85, 0.70, 1.25];

/// Default K-sweep multipliers for the static fallback pass.
pub const DEFAULT_STATIC_K_SWEEP_SCALES: [f64; 2] = [1.0, 0.70];

/// Configuration for RAPTOR/McRAPTOR candidate discovery.
#[derive(Debug, Clone)]
pub struct RaptorConfig {
    /// `ε`-slack (seconds) added to `min_arr` for retaining slower-but-safer
    /// alternatives (plan §5.2 item 4 recommends `+30..60 min`).
    pub risk_slack_sec: i64,
    /// K-sweep scaling factors applied strictly to intermediate transfers
    /// (NEVER to origin/destination `access_sec`).
    pub k_sweep_scales: Vec<f64>,
    /// K-sweep scaling factors for the static fallback pass (defaults to
    /// `[1.0, 0.70]`). An empty slice skips the static fallback pass entirely.
    pub static_k_sweep_scales: Vec<f64>,
    /// Maximum Pareto labels kept per `(stop, round)` bag to bound work.
    pub max_labels_per_bag: usize,
    /// Enables provably admissible backward corridor bound pruning.
    pub enable_corridor_pruning: bool,
    /// Early-train / MoLN recovery margins for the backward corridor bound.
    pub corridor_config: CorridorConfig,
    /// Optional exact departure-group preservation: if true, avoids letting an
    /// earlier arrival prune a distinct later departure when `risk_slack_sec > 0`.
    pub retain_direct_and_one_transfer: bool,
    /// Adaptive transfer-round stopping once at least one destination arrival is
    /// found at `first_hit` transfers.
    ///
    /// - `None`: always expand up to `req.max_transfers`.
    /// - `Some(0)`: strictly stop after the `first_hit` transfer round finishes.
    /// - `Some(extra)` (`extra >= 1`, default `Some(1)`): tapers extra rounds by
    ///   transfer depth so direct ODs still explore 1- and 2-transfer alternatives
    ///   while deep regional queries avoid wasteful 4+ transfer expansions:
    ///   - `first_hit == 0` -> `first_hit + extra.max(2)` (default `2`)
    ///   - `first_hit == 1..=2` -> `first_hit + extra` (default `2` / `3`)
    ///   - `first_hit >= 3` -> `first_hit` (`0` extra rounds)
    pub adaptive_extra_rounds: Option<u8>,
    /// Maximum wait (seconds) between consecutive legs at a single transfer,
    /// measured as `eff_dep - ready_sec` (where `ready_sec` already includes
    /// arrival time and transfer walk time). Negative values are clamped to `0`.
    /// `None` disables the cap.
    pub max_transfer_wait_sec: Option<i64>,
}

impl Default for RaptorConfig {
    fn default() -> Self {
        Self {
            risk_slack_sec: DEFAULT_RISK_SLACK_SEC,
            k_sweep_scales: DEFAULT_K_SWEEP_SCALES.to_vec(),
            static_k_sweep_scales: DEFAULT_STATIC_K_SWEEP_SCALES.to_vec(),
            max_labels_per_bag: 64,
            enable_corridor_pruning: true,
            corridor_config: CorridorConfig::default(),
            retain_direct_and_one_transfer: true,
            adaptive_extra_rounds: Some(1),
            max_transfer_wait_sec: Some(DEFAULT_MAX_TRANSFER_WAIT_SEC),
        }
    }
}

/// One transit leg inside a discovered [`CandidateItinerary`].
///
/// Scheduled and realtime epochs remain strictly separate types.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateTransitLeg {
    pub trip_idx: u32,
    pub line_name: String,
    pub service_class: String,
    pub is_long_distance: bool,
    pub board_stop_idx: u32,
    pub alight_stop_idx: u32,
    pub board_stop: StopId,
    pub alight_stop: StopId,
    pub board_stop_name: String,
    pub alight_stop_name: String,
    pub board_seq: u32,
    pub alight_seq: u32,
    /// Stop-array index along `trip_idx` for O(1) stop lookups in post-filters
    /// (populated by `materialize_raw_candidate`; `None` for legacy deserialized legs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub board_pos: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alight_pos: Option<u32>,
    pub sched_dep: SchedEpoch,
    pub sched_arr: SchedEpoch,
    pub rt_dep: Option<RtEpoch>,
    pub rt_arr: Option<RtEpoch>,
    pub dep_delay_sec: Option<i32>,
    pub arr_delay_sec: Option<i32>,
    pub rt_state: RealtimeState,
    pub track_changed: bool,
    pub is_stay_seated_from_prev: bool,
    /// Intermediate transfer walk seconds BEFORE this leg (`0` for leg 0 or stay-seated),
    /// scaled by `walk_pace` and `k_sweep_scale`.
    pub transfer_walk_before_sec: u32,
    /// Unscaled base intermediate transfer walk seconds BEFORE this leg (`0` for leg 0
    /// or stay-seated), used by MC scoring so `walk_pace` is applied once and never
    /// multiplied by `k_sweep_scale`.
    #[serde(default)]
    pub base_transfer_walk_before_sec: u32,
    /// `true` when the transfer before this leg uses a per-request user walk override
    /// (`hub_walks`); `base_transfer_walk_before_sec` is then the user's deliberate walk.
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_user_override: bool,
    /// Default (non-overridden) base transfer walk seconds for a user-overridden transfer
    /// (`0` when `is_user_override` is `false`), so APIs can report `default_walk_min`.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub default_transfer_walk_before_sec: u32,
    /// `true` when the transfer before this leg stays on the exact same platform/track.
    #[serde(default, skip_serializing_if = "is_false")]
    pub transfer_is_same_platform: bool,
    /// `true` when the transfer before this leg crosses to the opposite track of one island platform.
    #[serde(default, skip_serializing_if = "is_false")]
    pub transfer_is_same_island: bool,
    /// Best-available physical transfer distance (metres) before this leg.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer_distance_m: Option<f64>,
    pub run_key: TransitRunKey,
}

#[inline]
pub(crate) fn is_false(v: &bool) -> bool {
    !*v
}

#[inline]
pub(crate) fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

impl CandidateTransitLeg {
    /// Effective departure epoch (RT if available and in RT pass, else scheduled).
    #[inline]
    pub fn eff_dep_sec(&self) -> i64 {
        self.rt_dep
            .map(|r| r.get())
            .unwrap_or_else(|| self.sched_dep.get())
    }

    /// Effective arrival epoch (RT if available and in RT pass, else scheduled).
    #[inline]
    pub fn eff_arr_sec(&self) -> i64 {
        self.rt_arr
            .map(|r| r.get())
            .unwrap_or_else(|| self.sched_arr.get())
    }
}

/// Deduplicated candidate itinerary returned by RAPTOR prior to MEAT DP / MC scoring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateItinerary {
    /// First non-footpath (transit) leg scheduled departure.
    pub dep_sched: SchedEpoch,
    /// Last non-footpath (transit) leg scheduled arrival.
    pub arr_sched: SchedEpoch,
    /// First non-footpath (transit) leg realtime departure (when reported).
    pub dep_rt: Option<RtEpoch>,
    /// Last non-footpath (transit) leg realtime arrival (when reported).
    pub arr_rt: Option<RtEpoch>,
    /// Unscaled origin cluster access seconds (never mutates `dep_sched`!).
    pub origin_access_sec: u32,
    /// Unscaled destination cluster access seconds (never mutates `arr_sched`!).
    pub dest_access_sec: u32,
    /// Number of real transfers (stay-seated `block_id` continuations count as 0).
    pub transfers: u8,
    /// Transit-only sequence used strictly for deduplication.
    pub transit_keys: Vec<TransitRunKey>,
    pub legs: Vec<CandidateTransitLeg>,
    /// Whether this candidate came from the static fallback pass.
    pub from_static_pass: bool,
    /// Risk upper bound score accumulated across legs (lower is safer).
    pub risk_upper_bound: i64,
    /// K-sweep profile multiplier that produced this candidate.
    pub k_sweep_scale_bps: u32,
}

impl CandidateItinerary {
    /// Effective arrival seconds for sorting/comparison.
    #[inline]
    pub fn eff_arr_sec(&self) -> i64 {
        if self.from_static_pass {
            self.arr_sched.get()
        } else {
            self.arr_rt
                .map(|r| r.get())
                .unwrap_or_else(|| self.arr_sched.get())
        }
    }

    /// Effective departure seconds of first transit leg.
    #[inline]
    pub fn eff_dep_sec(&self) -> i64 {
        if self.from_static_pass {
            self.dep_sched.get()
        } else {
            self.dep_rt
                .map(|r| r.get())
                .unwrap_or_else(|| self.dep_sched.get())
        }
    }

    /// Scheduled departure in whole minutes (since Unix epoch).
    #[inline]
    pub const fn dep_min(&self) -> i64 {
        self.dep_sched.get().div_euclid(60)
    }

    /// Scheduled arrival in whole minutes (since Unix epoch).
    #[inline]
    pub const fn arr_min(&self) -> i64 {
        self.arr_sched.get().div_euclid(60)
    }
}

/// Scales an **intermediate** transfer walk duration by `WalkPace` and K-sweep multiplier.
///
/// NOTE: Origin and destination `access_sec` MUST NEVER be passed to this function.
#[inline]
pub fn scale_intermediate_transfer_sec(
    base_sec: u32,
    walk_pace: WalkPace,
    k_sweep_scale: f64,
) -> u32 {
    let paced = match walk_pace {
        WalkPace::Fast => (f64::from(base_sec) * 0.70).round().max(0.0),
        WalkPace::Normal => f64::from(base_sec),
        WalkPace::Relaxed3 => f64::from(base_sec) + 180.0,
        WalkPace::Relaxed5 => f64::from(base_sec) + 300.0,
    };
    let scaled = (paced * k_sweep_scale.max(0.5)).round().max(0.0);
    if scaled.is_finite() {
        scaled as u32
    } else {
        base_sec
    }
}

const NO_PARENT: u32 = u32::MAX;
const NO_CLUSTER: u32 = u32::MAX;

/// Compact zero-allocation arena label used during RAPTOR discovery (`64 B`,
/// one cache line). Strings, scheduled/RT timestamps, delays, `TransitRunKey`,
/// and `JourneyUidV2` SHA-256 hashes are materialized ONLY for surviving
/// deduplicated destination itineraries after search completes.
#[derive(Debug, Clone, Copy)]
struct FastLabel {
    dep_sched_sec: i64,
    arr_sec: i64,
    risk_upper_bound: i64,
    /// Rolling hash over `(trip, board_pos, alight_pos)` chain gating `same_transit_seq`.
    seq_hash: u64,
    stop: u32,
    trip: u32,
    parent: u32,
    origin_access_sec: u32,
    base_transfer_walk_before_sec: u32,
    board_cluster: u32,
    board_pos: u16,
    alight_pos: u16,
    transfers: u8,
    leg_count: u8,
    is_stay_seated: bool,
}

#[inline]
fn extend_seq_hash(prev_hash: u64, trip: u32, board_pos: u16, alight_pos: u16) -> u64 {
    let step = (u64::from(trip) << 32) | (u64::from(board_pos) << 16) | u64::from(alight_pos);
    let mut x = prev_hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ step;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 27)
}

#[inline]
fn is_doomed_dest_label(
    dest_frontier: &DestFrontier,
    retain_direct_and_one_transfer: bool,
    dep_sched_sec: i64,
    arr_sec: i64,
    transfers: u8,
    slack_sec: i64,
) -> bool {
    retain_direct_and_one_transfer
        && transfers > 1
        && dest_frontier
            .best_arr_at_or_after(dep_sched_sec, transfers)
            .is_some_and(|best_later_arr| arr_sec > best_later_arr.saturating_add(slack_sec))
}

/// Builds a dense `stop_idx -> cluster_idx` table once per query so cycle /
/// U-turn checks inside RAPTOR are O(1) array lookups with zero hashing.
fn build_stop_cluster_map<T: TimetableView>(
    view: &T,
    origin_cluster_id: &rtr_core::ClusterId,
    origin_access: &[ClusterAccess],
) -> (Vec<u32>, u32) {
    let n_stops = view.n_stops();
    let mut map: HashMap<&rtr_core::ClusterId, u32> = HashMap::new();
    let mut out = vec![NO_CLUSTER; n_stops];
    let mut next_id = 0u32;
    let origin_id = {
        map.insert(origin_cluster_id, next_id);
        let id = next_id;
        next_id = next_id.saturating_add(1);
        id
    };
    // Alias clusters of direct origin-access stops (e.g. Stuttgart Hbf (tief) 1uod <-> 1rk4
    // via InterLevel) to `origin_id` so Round 2+ cannot emit U-turns back into a stop
    // already reachable before Round 1 (e.g. S1 -> Bad Cannstatt -> MEX 12 -> 1rk4 -> ICE 11).
    for oa in origin_access {
        if let Some(cid) = view.cluster_of_stop(oa.stop) {
            map.insert(cid, origin_id);
        }
    }
    for (s, slot) in out.iter_mut().enumerate() {
        if let Some(cid) = view.cluster_of_stop(s as u32) {
            let id = *map.entry(cid).or_insert_with(|| {
                let assigned = next_id;
                next_id = next_id.saturating_add(1);
                assigned
            });
            *slot = id;
        }
    }
    let _ = origin_id;
    (out, origin_id)
}

#[inline]
fn stop_cluster_of(stop_clusters: &[u32], stop: u32) -> u32 {
    stop_clusters
        .get(stop as usize)
        .copied()
        .unwrap_or(NO_CLUSTER)
}

/// Zero-allocation stop -> cluster lookup when the [`TimetableView`] provides
/// O(1) dense cluster indices (e.g. [`TimetableRtView`]), falling back to a
/// per-query dense table otherwise (e.g. [`SyntheticTimetable`]).
struct StopClusterLookup<'a, T: TimetableView> {
    view: &'a T,
    dense: Vec<u32>,
    origin_cluster: u32,
    /// Small list of extra cluster indices aliased to `origin_cluster` (e.g.
    /// direct InterLevel neighbors of the origin cluster such as 1uod <-> 1rk4).
    origin_aliases: Vec<u32>,
    direct: bool,
}

impl<'a, T: TimetableView> StopClusterLookup<'a, T> {
    fn build(
        view: &'a T,
        origin_cluster_id: &rtr_core::ClusterId,
        origin_access: &[ClusterAccess],
    ) -> Self {
        if let Some(origin_cluster) = view.cluster_idx(origin_cluster_id) {
            let mut origin_aliases = Vec::new();
            for oa in origin_access {
                if let Some(cid) = view.stop_cluster_idx(oa.stop)
                    && cid != origin_cluster
                    && !origin_aliases.contains(&cid)
                {
                    origin_aliases.push(cid);
                }
            }
            return Self {
                view,
                dense: Vec::new(),
                origin_cluster,
                origin_aliases,
                direct: true,
            };
        }
        let (dense, origin_cluster) =
            build_stop_cluster_map(view, origin_cluster_id, origin_access);
        Self {
            view,
            dense,
            origin_cluster,
            origin_aliases: Vec::new(),
            direct: false,
        }
    }

    #[inline]
    fn origin_cluster(&self) -> u32 {
        self.origin_cluster
    }

    #[inline]
    fn cluster_of(&self, stop: u32) -> u32 {
        if self.direct {
            let Some(cid) = self.view.stop_cluster_idx(stop) else {
                return NO_CLUSTER;
            };
            if cid == self.origin_cluster || self.origin_aliases.contains(&cid) {
                self.origin_cluster
            } else {
                cid
            }
        } else {
            stop_cluster_of(&self.dense, stop)
        }
    }
}

/// True if alighting at `target_cluster` would form a hub U-turn or cluster
/// cycle (re-entering the origin cluster, hopping intra-cluster via transit,
/// or revisiting any ancestor leg's boarding or alighting cluster). Inter-level
/// / stay-seated transfers at the *current* transfer cluster remain fully
/// allowed because the next leg leaves that cluster to a distinct `target_cluster`.
#[inline]
fn visited_cluster<T: TimetableView>(
    nodes: &[FastLabel],
    stop_clusters: &StopClusterLookup<'_, T>,
    origin_cluster: u32,
    board_cluster: u32,
    mut label_idx: u32,
    target_cluster: u32,
) -> bool {
    if target_cluster == NO_CLUSTER {
        return false;
    }
    if target_cluster == origin_cluster || target_cluster == board_cluster {
        return true;
    }
    while label_idx != NO_PARENT {
        let Some(node) = nodes.get(label_idx as usize) else {
            break;
        };
        if stop_clusters.cluster_of(node.stop) == target_cluster
            || node.board_cluster == target_cluster
        {
            return true;
        }
        label_idx = node.parent;
    }
    false
}

/// True if `label_idx`'s ancestor chain (excluding its own current stop, but
/// including its own boarding stop and all ancestor boarding/alighting stops)
/// already visited `target_cluster` (used to block footpath walk-backs into
/// origin or earlier hubs).
#[inline]
fn visited_ancestor_cluster<T: TimetableView>(
    nodes: &[FastLabel],
    stop_clusters: &StopClusterLookup<'_, T>,
    origin_cluster: u32,
    cur_cluster: u32,
    mut label_idx: u32,
    target_cluster: u32,
) -> bool {
    if target_cluster == NO_CLUSTER || target_cluster == cur_cluster {
        return false;
    }
    if target_cluster == origin_cluster {
        return true;
    }
    let Some(first) = nodes.get(label_idx as usize) else {
        return false;
    };
    if first.board_cluster == target_cluster {
        return true;
    }
    label_idx = first.parent;
    while label_idx != NO_PARENT {
        let Some(node) = nodes.get(label_idx as usize) else {
            break;
        };
        if stop_clusters.cluster_of(node.stop) == target_cluster
            || node.board_cluster == target_cluster
        {
            return true;
        }
        label_idx = node.parent;
    }
    false
}

/// Stochastic-safe profile Pareto dominance check: `a` strictly dominates `b`
/// only if `a` departs no earlier (`a.dep_sched >= b.dep_sched`), beats `b` by
/// more than `slack_sec` on arrival, has `<=` transfers, AND has `<=` risk
/// upper bound.
#[inline]
fn label_dominates(a: &FastLabel, b: &FastLabel, slack_sec: i64) -> bool {
    a.dep_sched_sec >= b.dep_sched_sec
        && a.transfers <= b.transfers
        && a.risk_upper_bound <= b.risk_upper_bound
        && a.arr_sec.saturating_add(slack_sec) < b.arr_sec
}

/// True if `trip` was already boarded somewhere along `label_idx`'s ancestor chain.
#[inline]
fn visited_trip(nodes: &[FastLabel], mut label_idx: u32, trip: u32) -> bool {
    while label_idx != NO_PARENT {
        let Some(node) = nodes.get(label_idx as usize) else {
            break;
        };
        if node.trip == trip {
            return true;
        }
        label_idx = node.parent;
    }
    false
}

/// True if two labels share the exact same `(trip, board_pos, alight_pos)` chain.
#[inline]
fn same_transit_seq(nodes: &[FastLabel], a: &FastLabel, b: &FastLabel) -> bool {
    if a.leg_count != b.leg_count {
        return false;
    }
    if a.trip != b.trip || a.board_pos != b.board_pos || a.alight_pos != b.alight_pos {
        return false;
    }
    let mut pa = a.parent;
    let mut pb = b.parent;
    while pa != NO_PARENT && pb != NO_PARENT {
        let (Some(na), Some(nb)) = (nodes.get(pa as usize), nodes.get(pb as usize)) else {
            return false;
        };
        if na.trip != nb.trip || na.board_pos != nb.board_pos || na.alight_pos != nb.alight_pos {
            return false;
        }
        pa = na.parent;
        pb = nb.parent;
    }
    pa == pb
}

/// Suffix-min skyline per transfer count: within each transfer bucket `t`,
/// `(dep_sched_sec, arr_sec)` pairs are strictly increasing in BOTH `dep` and `arr`.
/// Therefore `partition_point(|&(d, _)| d < dep_sec)` yields the exact minimum
/// arrival across all destination labels with `d >= dep_sec` and `transfers == t`.
#[derive(Debug, Clone)]
struct DestFrontier {
    by_transfers: Vec<Vec<(i64, i64)>>,
}

impl DestFrontier {
    fn new(max_transfers: u8) -> Self {
        Self {
            by_transfers: vec![Vec::new(); usize::from(max_transfers) + 1],
        }
    }

    fn clear(&mut self) {
        for v in &mut self.by_transfers {
            v.clear();
        }
    }

    fn ensure_transfers(&mut self, max_transfers: u8) {
        let need = usize::from(max_transfers) + 1;
        if self.by_transfers.len() < need {
            self.by_transfers.resize_with(need, Vec::new);
        }
        self.clear();
    }

    fn clone_from_other(&mut self, other: &Self) {
        for (dst, src) in self.by_transfers.iter_mut().zip(other.by_transfers.iter()) {
            dst.clear();
            dst.extend_from_slice(src);
        }
    }

    #[inline]
    fn push(&mut self, dep_sec: i64, arr_sec: i64, transfers: u8) {
        let Some(sky) = self.by_transfers.get_mut(usize::from(transfers)) else {
            return;
        };
        let pos = sky.partition_point(|&(d, _)| d < dep_sec);
        // If any entry with d >= dep_sec already has arr <= arr_sec, `dep_sec, arr_sec` is redundant.
        if let Some(&(_, a_right)) = sky.get(pos)
            && a_right <= arr_sec
        {
            return;
        }
        // Remove entries on the left (d <= dep_sec) that are now dominated (a >= arr_sec).
        let mut keep_left = pos;
        while keep_left > 0 && sky[keep_left - 1].1 >= arr_sec {
            keep_left -= 1;
        }
        if keep_left < pos {
            sky.drain(keep_left..pos);
        }
        // If an entry with exact same dep_sec remains at `keep_left`, we already checked it was
        // strictly better (a_right < arr_sec) so the early return above fired.
        sky.insert(keep_left, (dep_sec, arr_sec));
    }

    #[inline]
    fn best_arr_at_or_after(&self, dep_sec: i64, max_t: u8) -> Option<i64> {
        let limit = usize::from(max_t).min(self.by_transfers.len().saturating_sub(1));
        let mut best: Option<i64> = None;
        for sky in &self.by_transfers[..=limit] {
            let pos = sky.partition_point(|&(d, _)| d < dep_sec);
            if let Some(&(_, a)) = sky.get(pos) {
                best = Some(best.map_or(a, |b| b.min(a)));
            }
        }
        best
    }

    #[inline]
    fn max_dep_for_direct(&self) -> Option<i64> {
        self.by_transfers
            .first()
            .and_then(|sky| sky.last())
            .map(|&(d, _)| d)
    }
}

/// Allocates a label slot in `nodes`, reusing a dead slot evicted earlier in
/// the same round whenever `free_list` is non-empty.
#[inline]
fn alloc_node(nodes: &mut Vec<FastLabel>, free_list: &mut Vec<u32>, cand: FastLabel) -> u32 {
    if let Some(idx) = free_list.pop()
        && let Some(slot) = nodes.get_mut(idx as usize)
    {
        *slot = cand;
        return idx;
    }
    let idx = nodes.len() as u32;
    nodes.push(cand);
    idx
}

/// Inserts `cand` into a stop bag of arena indices using risk-augmented Pareto
/// dominance. Only allocates a node slot if accepted, and immediately recycles
/// evicted same-round indices (`>= recycle_floor`) onto `free_list` so dead
/// labels never bloat the arena during high-fanout rounds.
#[inline]
fn insert_fast_label(
    nodes: &mut Vec<FastLabel>,
    free_list: &mut Vec<u32>,
    recycle_floor: u32,
    bag: &mut Vec<u32>,
    cand: FastLabel,
    slack_sec: i64,
    max_len: usize,
) -> bool {
    let mut best_dup_pos: Option<usize> = None;
    let mut dominated = false;
    let mut has_dominated_existing = false;
    let cand_seq_hash = cand.seq_hash;
    let cand_trip = cand.trip;
    let cand_bp = cand.board_pos;
    let cand_ap = cand.alight_pos;
    let cand_legs = cand.leg_count;
    let cand_dep = cand.dep_sched_sec;
    let cand_arr = cand.arr_sec;
    let cand_tr = cand.transfers;
    let cand_risk = cand.risk_upper_bound;

    for (pos, &idx) in bag.iter().enumerate() {
        let existing = &nodes[idx as usize];
        // Fast inline duplicate check: gate parent-chain walk behind rolling `seq_hash`.
        if existing.seq_hash == cand_seq_hash
            && existing.leg_count == cand_legs
            && existing.trip == cand_trip
            && existing.board_pos == cand_bp
            && existing.alight_pos == cand_ap
            && same_transit_seq(nodes, existing, &cand)
        {
            best_dup_pos = Some(pos);
            break;
        }
        if existing.dep_sched_sec >= cand_dep
            && existing.transfers <= cand_tr
            && existing.risk_upper_bound <= cand_risk
            && existing.arr_sec.saturating_add(slack_sec) < cand_arr
        {
            dominated = true;
            break;
        }
        if cand_dep >= existing.dep_sched_sec
            && cand_tr <= existing.transfers
            && cand_risk <= existing.risk_upper_bound
            && cand_arr.saturating_add(slack_sec) < existing.arr_sec
        {
            has_dominated_existing = true;
        }
    }

    if let Some(pos) = best_dup_pos {
        let existing_idx = bag[pos];
        if cand_arr < nodes[existing_idx as usize].arr_sec {
            if existing_idx >= recycle_floor {
                nodes[existing_idx as usize] = cand;
            } else {
                // Keep immutable Round-1 snapshot nodes intact by allocating a fresh slot.
                let new_idx = alloc_node(nodes, free_list, cand);
                bag[pos] = new_idx;
            }
            return true;
        }
        return false;
    }

    if dominated {
        return false;
    }

    if has_dominated_existing {
        bag.retain(|&idx| {
            let drop_it = label_dominates(&cand, &nodes[idx as usize], slack_sec);
            if drop_it && idx >= recycle_floor {
                free_list.push(idx);
            }
            !drop_it
        });
    }

    let new_idx = alloc_node(nodes, free_list, cand);
    bag.push(new_idx);

    if bag.len() >= max_len.saturating_mul(2).max(16) {
        trim_bag(nodes, free_list, recycle_floor, bag, max_len);
    }
    true
}

#[inline]
fn trim_bag(
    nodes: &[FastLabel],
    free_list: &mut Vec<u32>,
    recycle_floor: u32,
    bag: &mut Vec<u32>,
    max_len: usize,
) {
    if bag.len() > max_len {
        bag.sort_unstable_by_key(|&idx| {
            let l = &nodes[idx as usize];
            (l.transfers, l.arr_sec, l.risk_upper_bound)
        });
        for &evicted in &bag[max_len..] {
            if evicted >= recycle_floor {
                free_list.push(evicted);
            }
        }
        bag.truncate(max_len);
    }
}

/// Cached minimal forecast key for trips when a forecast snapshot is active.
struct ForecastRiskCache<'a, F: ForecastSource> {
    forecast: &'a F,
    enabled: bool,
    /// Dense 1-bit-per-trip negative cache: bit set => trip has NO forecast in
    /// this snapshot (skips 85%+ of trips in 1 CPU cycle with zero hashing).
    no_fc_bits: Vec<u64>,
    /// Per-trip cached sorted forecast slice when `forecast.trip_events()` is supported.
    events_by_trip: HashMap<u32, &'a [(u32, StopEventForecast)]>,
    /// Fallback per-trip `JourneyUidV2` cache for custom `ForecastSource` impls.
    juid_by_trip: HashMap<u32, Option<JourneyUidV2>>,
}

impl<'a, F: ForecastSource> ForecastRiskCache<'a, F> {
    fn new(forecast: &'a F, n_trips: usize) -> Self {
        let enabled = forecast.meta().availability.is_available();
        let no_fc_bits = if enabled {
            vec![0u64; n_trips.div_ceil(64)]
        } else {
            Vec::new()
        };
        Self {
            forecast,
            enabled,
            no_fc_bits,
            events_by_trip: HashMap::new(),
            juid_by_trip: HashMap::new(),
        }
    }

    #[inline]
    fn is_no_fc(&self, trip: u32) -> bool {
        let i = trip as usize;
        self.no_fc_bits
            .get(i / 64)
            .is_some_and(|&w| (w & (1u64 << (i & 63))) != 0)
    }

    #[inline]
    fn mark_no_fc(&mut self, trip: u32) {
        let i = trip as usize;
        if let Some(w) = self.no_fc_bits.get_mut(i / 64) {
            *w |= 1u64 << (i & 63);
        }
    }

    #[inline]
    fn score_from_slice(slice: &[(u32, StopEventForecast)], alight_seq: u32) -> i64 {
        slice
            .binary_search_by_key(&alight_seq, |&(s, _)| s)
            .ok()
            .and_then(|idx| slice.get(idx))
            .map(|(_, fc)| fc.risk_upper_bound_score())
            .unwrap_or(0)
    }

    #[inline]
    fn risk_score<T: TimetableView>(&mut self, view: &T, trip: u32, alight_seq: u32) -> i64 {
        if !self.enabled || self.is_no_fc(trip) {
            return 0;
        }
        if let Some(slice) = self.events_by_trip.get(&trip) {
            return Self::score_from_slice(slice, alight_seq);
        }
        if let Some(cached) = self.juid_by_trip.get(&trip) {
            return cached
                .as_ref()
                .and_then(|uid| self.forecast.event_forecast(uid, alight_seq))
                .map(|fc| fc.risk_upper_bound_score())
                .unwrap_or(0);
        }
        let Some(uid) = view.trip_juid(trip) else {
            self.mark_no_fc(trip);
            return 0;
        };
        if let Some(res) = self.forecast.trip_events(&uid) {
            return match res {
                Some(slice) => {
                    let score = Self::score_from_slice(slice, alight_seq);
                    self.events_by_trip.insert(trip, slice);
                    score
                }
                None => {
                    self.mark_no_fc(trip);
                    0
                }
            };
        }
        let score = self
            .forecast
            .event_forecast(&uid, alight_seq)
            .map(|fc| fc.risk_upper_bound_score())
            .unwrap_or(0);
        self.juid_by_trip.insert(trip, Some(uid));
        score
    }
}

/// Lightweight unmaterialized destination candidate returned by
/// [`run_rounds_from_r1`] so duplicate chains across K-sweep profiles and
/// RT/static passes are eliminated BEFORE calling `materialize_raw_candidate`.
#[derive(Debug, Clone)]
struct RawDestCandidate {
    /// Compact `(trip, board_pos, alight_pos)` chain (origin -> dest order).
    chain: Vec<(u32, u16, u16)>,
    /// Per-leg `(base_transfer_walk_before_sec, is_stay_seated)` aligned with `chain`.
    leg_meta: Vec<(u32, bool)>,
    dest_stop: u32,
    origin_access_sec: u32,
    eff_arr_sec: i64,
    transfers: u8,
    risk_upper_bound: i64,
    from_static_pass: bool,
    k_sweep_scale_bps: u32,
    k_sweep_scale: f64,
}

fn extract_raw_dest_candidate(
    nodes: &[FastLabel],
    dest_label_idx: u32,
    use_rt: bool,
    scale_bps: u32,
    k_sweep_scale: f64,
) -> Option<RawDestCandidate> {
    let dest_node = nodes.get(dest_label_idx as usize)?;
    let cap = usize::from(dest_node.leg_count);
    let mut chain = Vec::with_capacity(cap);
    let mut leg_meta = Vec::with_capacity(cap);
    let mut cur = dest_label_idx;
    while cur != NO_PARENT {
        let node = nodes.get(cur as usize)?;
        chain.push((node.trip, node.board_pos, node.alight_pos));
        leg_meta.push((node.base_transfer_walk_before_sec, node.is_stay_seated));
        cur = node.parent;
    }
    if chain.is_empty() {
        return None;
    }
    chain.reverse();
    leg_meta.reverse();
    Some(RawDestCandidate {
        chain,
        leg_meta,
        dest_stop: dest_node.stop,
        origin_access_sec: dest_node.origin_access_sec,
        eff_arr_sec: dest_node.arr_sec,
        transfers: dest_node.transfers,
        risk_upper_bound: dest_node.risk_upper_bound,
        from_static_pass: !use_rt,
        k_sweep_scale_bps: scale_bps,
        k_sweep_scale,
    })
}

#[inline]
fn state_from_delay_sec(delay_sec: i32) -> RealtimeState {
    if delay_sec > 0 {
        RealtimeState::Delayed(delay_sec)
    } else if delay_sec < 0 {
        RealtimeState::Early(delay_sec)
    } else {
        RealtimeState::Scheduled
    }
}

/// Resolves a leg's headline [`RealtimeState`] from its boarding and alighting
/// stop states and effective delays.
///
/// Unavailable states (`Cancelled` / `Skipped`) always win (boarding first),
/// `Scheduled`/`NoData` is refined when the corresponding leg delay is nonzero
/// (e.g. `StopEventRt::from_delays` picked `dep_delay_sec == 0` at the alighting
/// stop despite nonzero `arr_delay_sec`), and active boarding perturbations
/// (`Delayed` / `Early`) are preserved when alighting is `Scheduled` or `NoData`.
#[inline]
fn resolve_leg_rt_state(
    board_rt: RealtimeState,
    alight_rt: RealtimeState,
    dep_delay_sec: Option<i32>,
    arr_delay_sec: Option<i32>,
) -> RealtimeState {
    if board_rt.is_unavailable() {
        return board_rt;
    }
    if alight_rt.is_unavailable() {
        return alight_rt;
    }
    let eff_alight = match (alight_rt, arr_delay_sec) {
        (RealtimeState::Scheduled | RealtimeState::NoData, Some(d)) if d != 0 => {
            state_from_delay_sec(d)
        }
        // Refine away onward-departure delay leaked into `alight_rt.state`
        // (e.g. `StopEventRt::from_delays` preferring `dep_delay_sec` over `arr_delay_sec == 0`).
        (RealtimeState::Delayed(_) | RealtimeState::Early(_), Some(d)) => state_from_delay_sec(d),
        _ => alight_rt,
    };
    let eff_board = match (board_rt, dep_delay_sec) {
        (RealtimeState::Scheduled | RealtimeState::NoData, Some(d)) if d != 0 => {
            state_from_delay_sec(d)
        }
        _ => board_rt,
    };
    match (eff_board, eff_alight) {
        (b, RealtimeState::NoData) if b != RealtimeState::NoData => b,
        (
            b @ (RealtimeState::Delayed(_) | RealtimeState::Early(_)),
            RealtimeState::Scheduled | RealtimeState::TrackChanged,
        ) => b,
        (_, a) => a,
    }
}

/// Computes `(transfer_is_same_platform, transfer_is_same_island, transfer_distance_m)`
/// for a non-stay-seated transfer from `(prev_trip, prev_ap, prev_stop)` to
/// `(next_trip, next_bp, next_stop)`.
fn compute_transfer_platform_info<T: TimetableView>(
    view: &T,
    prev_trip: u32,
    prev_ap: usize,
    prev_stop: u32,
    next_trip: u32,
    next_bp: usize,
    next_stop: u32,
) -> (bool, bool, Option<f64>) {
    let prev_track = view
        .platform_ifopt_at(prev_trip, prev_ap)
        .or_else(|| view.track_at(prev_trip, prev_ap))
        .or_else(|| view.stop_platform_code(prev_stop).map(str::to_string));
    let next_track = view
        .platform_ifopt_at(next_trip, next_bp)
        .or_else(|| view.track_at(next_trip, next_bp))
        .or_else(|| view.stop_platform_code(next_stop).map(str::to_string));
    let same_plat = view.stop_level(prev_stop) == view.stop_level(next_stop)
        && (prev_stop == next_stop
            || (view.cluster_of_stop(prev_stop).is_some()
                && view.cluster_of_stop(prev_stop) == view.cluster_of_stop(next_stop)))
        && matches!(
            (prev_track.as_deref(), next_track.as_deref()),
            (Some(a), Some(b)) if {
                let na = crate::hub_transfers::normalize_platform_base(a);
                !na.is_empty() && na == crate::hub_transfers::normalize_platform_base(b)
            }
        );
    let same_island = !same_plat
        && view.same_island_for_tracks(
            prev_stop,
            prev_track.as_deref(),
            next_stop,
            next_track.as_deref(),
        );
    let dist = view.transfer_distance_m(prev_stop, next_stop);
    (same_plat, same_island, dist)
}

/// Materializes a surviving deduplicated [`RawDestCandidate`] into a full
/// [`CandidateItinerary`] using a shared per-query `meta_cache`.
fn materialize_raw_candidate<T: TimetableView>(
    view: &T,
    raw: &RawDestCandidate,
    dest_access_map: &HashMap<u32, u32>,
    walk_pace: WalkPace,
    meta_cache: &mut HashMap<u32, ViewTripMeta>,
) -> Option<CandidateItinerary> {
    // Live data is always attached, even to candidates found by the static (schedule-only)
    // fallback pass: that pass exists to keep schedule-feasible itineraries visible when the
    // live delay breaks a connection, so hiding the delay there made exactly the itineraries
    // that most need a warning look like clean "scheduled" ones (`from_static_pass` only
    // affects ranking via `eff_arr_sec` / `eff_dep_sec`).
    let use_rt = true;
    let mut legs = Vec::with_capacity(raw.chain.len());
    let mut transit_keys = Vec::with_capacity(raw.chain.len());
    let mut first_sched_dep = 0i64;
    let mut last_sched_arr = 0i64;
    let mut first_rt_dep = None;
    let mut last_rt_arr = None;
    for (ci, (&(trip, bp16, ap16), &(base_walk, is_stay_seated))) in
        raw.chain.iter().zip(raw.leg_meta.iter()).enumerate()
    {
        if !meta_cache.contains_key(&trip)
            && let Some(m) = view.trip_meta(trip)
        {
            meta_cache.insert(trip, m);
        }
        let meta = meta_cache.get(&trip)?;
        let bp = usize::from(bp16);
        let ap = usize::from(ap16);
        let board_st = view.trip_stop_at(trip, bp)?;
        let alight_st = view.trip_stop_at(trip, ap)?;
        let trip_has_rt = use_rt && view.has_trip_rt(trip);
        let board_rt = if trip_has_rt {
            view.trip_stop_rt(trip, bp)
        } else {
            crate::timetable_view::ViewStopRt::NO_DATA
        };
        let alight_rt = if trip_has_rt {
            view.trip_stop_rt(trip, ap)
        } else {
            crate::timetable_view::ViewStopRt::NO_DATA
        };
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
        let dep_delay_sec = rt_dep.and(dep_delay_sec);
        let arr_delay_sec = rt_arr.and(arr_delay_sec);
        if ci == 0 {
            first_sched_dep = board_st.sched_dep.get();
            first_rt_dep = rt_dep;
        }
        if ci + 1 == raw.chain.len() {
            last_sched_arr = alight_st.sched_arr.get();
            last_rt_arr = rt_arr;
        }
        let board_sid = view.stop_id(board_st.stop)?.clone();
        let alight_sid = view.stop_id(alight_st.stop)?.clone();
        let prev_alight_stop = legs.last().map(|l: &CandidateTransitLeg| l.alight_stop_idx);
        let (is_user_override, default_transfer_walk_before_sec) =
            match prev_alight_stop.filter(|_| ci > 0 && !is_stay_seated && base_walk > 0) {
                Some(prev)
                    if view.user_override_transfer_sec(prev, board_st.stop) == Some(base_walk) =>
                {
                    (true, view.default_transfer_sec(prev, board_st.stop))
                }
                _ => (false, 0),
            };
        let (transfer_is_same_platform, transfer_is_same_island, transfer_distance_m) = if ci > 0
            && !is_stay_seated
            && let (Some(prev_leg), Some(&(_, _, prev_ap16))) = (legs.last(), raw.chain.get(ci - 1))
        {
            compute_transfer_platform_info(
                view,
                prev_leg.trip_idx,
                usize::from(prev_ap16),
                prev_leg.alight_stop_idx,
                trip,
                bp,
                board_st.stop,
            )
        } else {
            (false, false, None)
        };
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
        legs.push(CandidateTransitLeg {
            trip_idx: trip,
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
            board_pos: Some(u32::from(bp16)),
            alight_pos: Some(u32::from(ap16)),
            sched_dep: board_st.sched_dep,
            sched_arr: alight_st.sched_arr,
            rt_dep,
            rt_arr,
            dep_delay_sec,
            arr_delay_sec,
            rt_state: if use_rt {
                resolve_leg_rt_state(
                    board_rt.state,
                    alight_rt.state,
                    dep_delay_sec,
                    arr_delay_sec,
                )
            } else {
                RealtimeState::Scheduled
            },
            track_changed: trip_has_rt && (board_rt.track_changed || alight_rt.track_changed),
            is_stay_seated_from_prev: is_stay_seated,
            transfer_walk_before_sec: if is_stay_seated || ci == 0 {
                0
            } else {
                scale_intermediate_transfer_sec(base_walk, walk_pace, raw.k_sweep_scale)
            },
            base_transfer_walk_before_sec: base_walk,
            is_user_override,
            default_transfer_walk_before_sec,
            transfer_is_same_platform,
            transfer_is_same_island,
            transfer_distance_m,
            run_key,
        });
    }

    let dest_access_sec = dest_access_map.get(&raw.dest_stop).copied().unwrap_or(0);
    Some(CandidateItinerary {
        dep_sched: SchedEpoch::from_utc(first_sched_dep),
        arr_sched: SchedEpoch::from_utc(last_sched_arr),
        dep_rt: first_rt_dep,
        arr_rt: last_rt_arr,
        origin_access_sec: raw.origin_access_sec,
        dest_access_sec,
        transfers: raw.transfers,
        transit_keys,
        legs,
        from_static_pass: raw.from_static_pass,
        risk_upper_bound: raw.risk_upper_bound,
        k_sweep_scale_bps: raw.k_sweep_scale_bps,
    })
}

/// Transfer arrival waiting at a boarding stop in rounds `r >= 1`.
#[derive(Debug, Clone, Copy)]
struct BoardArrival {
    label_idx: u32,
    prev_trip: u32,
    ready_sec: i64,
    dep_sched_sec: i64,
    risk_upper_bound: i64,
    origin_access_sec: u32,
    walk_sec: u32,
    base_walk_sec: u32,
    next_transfers: u8,
    prev_leg_count: u8,
}

/// Direct stay-seated or coupling continuation queued for a single trip.
#[derive(Debug, Clone, Copy)]
struct StaySeatedItem {
    label_idx: u32,
    from_stop: u32,
    next_trip: u32,
    arr_sec: i64,
    dep_sched_sec: i64,
    risk_upper_bound: i64,
    origin_access_sec: u32,
    transfers: u8,
    prev_leg_count: u8,
}

/// Reusable scratch buffers shared across K-sweep profiles and RT/static passes.
struct RaptorScratch {
    nodes: Vec<FastLabel>,
    free_list: Vec<u32>,
    cur_bags: Vec<Vec<u32>>,
    cur_touched: Vec<u32>,
    next_bags: Vec<Vec<u32>>,
    next_touched: Vec<u32>,
    next_gen: Vec<u32>,
    board_bags: Vec<Vec<BoardArrival>>,
    board_touched: Vec<u32>,
    board_gen: Vec<u32>,
    gen_counter: u32,
    dest_labels: Vec<u32>,
    dest_frontier: DestFrontier,
    fp_buf: Vec<ViewFootpath>,
    /// Pre-filtered footpaths for current `from_stop`:
    /// `(to_stop, to_cluster, scaled_walk_sec, base_walk_sec)`.
    fp_filtered: Vec<(u32, u32, u32, u32)>,
    /// Pre-filtered valid alighting positions for current `(route, board_pos)`:
    /// `(alight_pos, stop, target_cluster, is_dest)`.
    valid_apos: Vec<(u16, u32, u32, bool)>,
    route_buf: Vec<(u32, u32)>,
    peer_buf: Vec<u32>,
    stay_items: Vec<StaySeatedItem>,
    eligible_buf: Vec<BoardArrival>,
}

impl RaptorScratch {
    fn new(n_stops: usize, max_transfers: u8) -> Self {
        Self {
            nodes: Vec::new(),
            free_list: Vec::new(),
            cur_bags: vec![Vec::new(); n_stops],
            cur_touched: Vec::new(),
            next_bags: vec![Vec::new(); n_stops],
            next_touched: Vec::new(),
            next_gen: vec![0u32; n_stops],
            board_bags: vec![Vec::new(); n_stops],
            board_touched: Vec::new(),
            board_gen: vec![0u32; n_stops],
            gen_counter: 1,
            dest_labels: Vec::new(),
            dest_frontier: DestFrontier::new(max_transfers),
            fp_buf: Vec::new(),
            fp_filtered: Vec::new(),
            valid_apos: Vec::new(),
            route_buf: Vec::new(),
            peer_buf: Vec::new(),
            stay_items: Vec::new(),
            eligible_buf: Vec::new(),
        }
    }

    fn bump_gen(&mut self) -> u32 {
        self.gen_counter = self.gen_counter.wrapping_add(1);
        if self.gen_counter == 0 {
            self.next_gen.fill(0);
            self.board_gen.fill(0);
            self.gen_counter = 1;
        }
        self.gen_counter
    }

    fn clear_all(&mut self) {
        self.nodes.clear();
        self.free_list.clear();
        for &s in &self.cur_touched {
            if let Some(b) = self.cur_bags.get_mut(s as usize) {
                b.clear();
            }
        }
        self.cur_touched.clear();
        for &s in &self.next_touched {
            if let Some(b) = self.next_bags.get_mut(s as usize) {
                b.clear();
            }
        }
        self.next_touched.clear();
        for &s in &self.board_touched {
            if let Some(b) = self.board_bags.get_mut(s as usize) {
                b.clear();
            }
        }
        self.board_touched.clear();
        self.dest_labels.clear();
        self.dest_frontier.clear();
    }

    fn reset_for(&mut self, n_stops: usize, max_transfers: u8) {
        self.clear_all();
        if self.cur_bags.len() < n_stops {
            self.cur_bags.resize_with(n_stops, Vec::new);
            self.next_bags.resize_with(n_stops, Vec::new);
            self.next_gen.resize(n_stops, 0);
            self.board_bags.resize_with(n_stops, Vec::new);
            self.board_gen.resize(n_stops, 0);
        }
        self.dest_frontier.ensure_transfers(max_transfers);
    }
}

fn scratch_pool() -> &'static Mutex<Vec<RaptorScratch>> {
    static POOL: OnceLock<Mutex<Vec<RaptorScratch>>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(Vec::new()))
}

struct ScratchGuard {
    scratch: Option<RaptorScratch>,
    max_pooled: usize,
}

impl std::ops::Deref for ScratchGuard {
    type Target = RaptorScratch;
    fn deref(&self) -> &Self::Target {
        // SAFETY invariant: `scratch` is `Some` until `Drop`.
        #[allow(clippy::unreachable)]
        match self.scratch.as_ref() {
            Some(s) => s,
            None => unreachable!(),
        }
    }
}

impl std::ops::DerefMut for ScratchGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        #[allow(clippy::unreachable)]
        match self.scratch.as_mut() {
            Some(s) => s,
            None => unreachable!(),
        }
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        if let Some(mut sc) = self.scratch.take() {
            sc.clear_all();
            let mut guard = scratch_pool()
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if guard.len() < self.max_pooled {
                guard.push(sc);
            }
        }
    }
}

fn acquire_scratch(n_stops: usize, max_transfers: u8) -> ScratchGuard {
    // Cap at 1 scratch per rayon thread (clamped to 1..=8) to halve warm idle
    // RSS while preserving full concurrency on typical t=8 M1 Max / VPS hosts.
    let max_pooled = rayon::current_num_threads().clamp(1, 8);
    let pooled = scratch_pool()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .pop();
    let sc = match pooled {
        Some(mut existing) => {
            existing.reset_for(n_stops, max_transfers);
            existing
        }
        None => RaptorScratch::new(n_stops, max_transfers),
    };
    ScratchGuard {
        scratch: Some(sc),
        max_pooled,
    }
}

/// Snapshot of Round 1 state (independent of `k_sweep_scale` and `walk_pace`).
struct Round1Snapshot {
    nodes_len: usize,
    marked_bags: Vec<(u32, Vec<u32>)>,
    dest_labels: Vec<u32>,
    dest_frontier: DestFrontier,
}

/// Executes Round 1 (first transit leg from ALL origin cluster platforms).
/// Origin `access_sec` is UNSCALED and NEVER shifts `sched_dep` or `[min_dep, max_dep]`.
#[inline]
fn is_dest_stop_at(is_dest_stop: &[bool], stop: u32) -> bool {
    is_dest_stop.get(stop as usize).copied().unwrap_or(false)
}

#[allow(clippy::too_many_arguments)]
fn run_round_1<T: TimetableView, F: ForecastSource>(
    view: &T,
    fc_cache: &mut ForecastRiskCache<'_, F>,
    scratch: &mut RaptorScratch,
    origin_access: &[ClusterAccess],
    is_dest_stop: &[bool],
    stop_clusters: &StopClusterLookup<'_, T>,
    origin_cluster: u32,
    min_dep: SchedEpoch,
    max_dep: SchedEpoch,
    mode: TicketMode,
    use_rt: bool,
    config: &RaptorConfig,
    corridor: Option<&BackwardCorridorBound>,
) -> Round1Snapshot {
    let n_stops = view.n_stops();
    let slack_sec = config.risk_slack_sec.max(0);
    scratch.clear_all();
    let mark_gen = scratch.bump_gen();
    let recycle_floor = 0u32;

    for oa in origin_access {
        view.fill_routes_at_stop(oa.stop, &mut scratch.route_buf);
        for r_idx in 0..scratch.route_buf.len() {
            let (route, board_pos) = scratch.route_buf[r_idx];
            let Ok(bp16) = u16::try_from(board_pos) else {
                continue;
            };
            if let Some(is_ld) = view.route_is_long_distance(route)
                && !mode_allows_service(mode, is_ld)
            {
                continue;
            }
            let is_fifo_static = view.route_is_fifo_static(route);
            let start_off = if is_fifo_static {
                view.first_route_trip_at_or_after(route, board_pos as usize, min_dep)
                    .unwrap_or(0)
            } else {
                0
            };
            let range = view.route_trip_range(route);

            // Pre-filter valid alighting positions once per `(route, board_pos)` on
            // contiguous routes.
            let use_valid_apos = range.is_some();
            if use_valid_apos {
                scratch.valid_apos.clear();
                view.with_route_trip_stop_times(route, 0, |sts| {
                    for apos in (board_pos as usize + 1)..sts.len() {
                        let Ok(ap16) = u16::try_from(apos) else {
                            break;
                        };
                        let Some(stop) = sts.stop_at(apos) else {
                            continue;
                        };
                        let is_dest = is_dest_stop_at(is_dest_stop, stop);
                        let target_cluster = stop_clusters.cluster_of(stop);
                        if !is_dest && target_cluster == origin_cluster {
                            continue;
                        }
                        if let Some(corr) = corridor
                            && !corr.is_stop_reachable(stop)
                        {
                            continue;
                        }
                        scratch
                            .valid_apos
                            .push((ap16, stop, target_cluster, is_dest));
                    }
                });
                if scratch.valid_apos.is_empty() {
                    continue;
                }
            }

            let mut process_trip_sts = |trip: u32, sts: TripStopTimes<'_>| -> bool {
                let Some(board_st) = sts.get(board_pos as usize) else {
                    return true;
                };
                if board_st.sched_dep > max_dep {
                    return !is_fifo_static;
                }
                if board_st.sched_dep < min_dep || !board_st.pickup {
                    return true;
                }
                if use_rt && view.trip_state(trip) == RealtimeState::Cancelled {
                    return true;
                }
                let Some(is_ld) = view.trip_is_long_distance(trip) else {
                    return true;
                };
                if !mode_allows_service(mode, is_ld) {
                    return true;
                }
                if !use_rt && view.trip_is_added_or_duplicated(trip) {
                    return true;
                }
                let trip_has_rt = use_rt && view.has_trip_rt(trip);
                if trip_has_rt && view.trip_stop_rt(trip, board_pos as usize).is_unavailable() {
                    return true;
                }

                let mut emit_alight = |ap16: u16, is_dest: bool| {
                    let apos = usize::from(ap16);
                    let Some(alight_st) = sts.get(apos) else {
                        return;
                    };
                    if !alight_st.drop_off {
                        return;
                    }
                    let rt_arr = if trip_has_rt {
                        let rt = view.trip_stop_rt(trip, apos);
                        if rt.is_unavailable() {
                            return;
                        }
                        rt.rt_arr(alight_st.sched_arr)
                    } else {
                        None
                    };
                    let eff_arr = rt_arr
                        .map(|r| r.get())
                        .unwrap_or_else(|| alight_st.sched_arr.get());

                    // Profile- and transfer-admissible backward corridor check.
                    // Exact zero-margin bound (`rem_legs = 0`): corridor already incorporates
                    // `min(sched_span, rt_span)` across all RT trips (including early trains and
                    // skipped-stop bridges), and RAPTOR never samples MoLN shifts.
                    if let Some(corr) = corridor
                        && !config.retain_direct_and_one_transfer
                        && let Some(best_later_arr) = scratch
                            .dest_frontier
                            .best_arr_at_or_after(board_st.sched_dep.get(), 0)
                        && !corr.can_beat_limit_with_legs(
                            alight_st.stop,
                            eff_arr,
                            best_later_arr.saturating_add(slack_sec),
                            0,
                        )
                    {
                        return;
                    }

                    let risk_score = fc_cache.risk_score(view, trip, alight_st.seq);
                    let label = FastLabel {
                        dep_sched_sec: board_st.sched_dep.get(),
                        arr_sec: eff_arr,
                        risk_upper_bound: risk_score,
                        seq_hash: extend_seq_hash(0, trip, bp16, ap16),
                        stop: alight_st.stop,
                        trip,
                        parent: NO_PARENT,
                        origin_access_sec: oa.access_sec,
                        base_transfer_walk_before_sec: 0,
                        board_cluster: origin_cluster,
                        board_pos: bp16,
                        alight_pos: ap16,
                        transfers: 0,
                        leg_count: 1,
                        is_stay_seated: false,
                    };

                    if is_dest {
                        scratch
                            .dest_frontier
                            .push(label.dep_sched_sec, label.arr_sec, 0);
                        insert_fast_label(
                            &mut scratch.nodes,
                            &mut scratch.free_list,
                            recycle_floor,
                            &mut scratch.dest_labels,
                            label,
                            slack_sec,
                            config.max_labels_per_bag * 4,
                        );
                    } else if (alight_st.stop as usize) < n_stops
                        && insert_fast_label(
                            &mut scratch.nodes,
                            &mut scratch.free_list,
                            recycle_floor,
                            &mut scratch.cur_bags[alight_st.stop as usize],
                            label,
                            slack_sec,
                            config.max_labels_per_bag,
                        )
                        && scratch.next_gen[alight_st.stop as usize] != mark_gen
                    {
                        scratch.next_gen[alight_st.stop as usize] = mark_gen;
                        scratch.cur_touched.push(alight_st.stop);
                    }
                };

                if use_valid_apos {
                    for ai in 0..scratch.valid_apos.len() {
                        let (ap16, _, _, is_dest) = scratch.valid_apos[ai];
                        emit_alight(ap16, is_dest);
                    }
                } else {
                    for apos in (board_pos as usize + 1)..sts.len() {
                        let Ok(ap16) = u16::try_from(apos) else {
                            break;
                        };
                        let Some(stop) = sts.stop_at(apos) else {
                            continue;
                        };
                        let is_dest = is_dest_stop_at(is_dest_stop, stop);
                        if !is_dest && stop_clusters.cluster_of(stop) == origin_cluster {
                            continue;
                        }
                        if let Some(corr) = corridor
                            && !corr.is_stop_reachable(stop)
                        {
                            continue;
                        }
                        emit_alight(ap16, is_dest);
                    }
                }
                true
            };

            if let Some((first_trip, n_trips)) = range {
                for k in start_off..n_trips {
                    let trip = first_trip.saturating_add(k);
                    let keep_going = view
                        .with_route_trip_stop_times(route, k, |sts| process_trip_sts(trip, sts));
                    if !keep_going {
                        break;
                    }
                }
            } else {
                for trip in view.route_trips(route) {
                    let keep_going =
                        view.with_trip_stop_times(trip, |sts| process_trip_sts(trip, sts));
                    if !keep_going {
                        break;
                    }
                }
            }
        }
    }

    scratch.cur_touched.sort_unstable();
    trim_bag(
        &scratch.nodes,
        &mut scratch.free_list,
        recycle_floor,
        &mut scratch.dest_labels,
        config.max_labels_per_bag * 4,
    );
    for &s in &scratch.cur_touched {
        trim_bag(
            &scratch.nodes,
            &mut scratch.free_list,
            recycle_floor,
            &mut scratch.cur_bags[s as usize],
            config.max_labels_per_bag,
        );
    }
    scratch.free_list.clear();
    let marked_bags: Vec<(u32, Vec<u32>)> = scratch
        .cur_touched
        .iter()
        .map(|&s| (s, scratch.cur_bags[s as usize].clone()))
        .collect();
    Round1Snapshot {
        nodes_len: scratch.nodes.len(),
        marked_bags,
        dest_labels: scratch.dest_labels.clone(),
        dest_frontier: scratch.dest_frontier.clone(),
    }
}

#[inline]
fn min_dest_transfers(nodes: &[FastLabel], dest_labels: &[u32]) -> Option<u8> {
    dest_labels
        .iter()
        .filter_map(|&idx| nodes.get(idx as usize).map(|l| l.transfers))
        .min()
}

/// Computes the effective maximum transfer count allowed once at least one
/// destination arrival has been found at `first_hit` transfers.
#[inline]
fn adaptive_transfer_cap(
    first_hit: u8,
    adaptive_extra_rounds: Option<u8>,
    max_transfers: u8,
) -> u8 {
    let Some(extra) = adaptive_extra_rounds else {
        return max_transfers;
    };
    let cap = if extra == 0 {
        first_hit
    } else {
        let effective_extra = match first_hit {
            0 => extra.max(2),
            1..=2 => extra,
            _ => 0,
        };
        first_hit.saturating_add(effective_extra)
    };
    cap.min(max_transfers)
}

#[derive(Debug, Clone, Copy)]
struct SeedLabel {
    prev: u32,
    trip: u32,
    board_cluster: u32,
    stop_cluster: u32,
}

#[inline]
fn seed_visited_trip(seed_nodes: &[SeedLabel], mut idx: u32, trip: u32) -> bool {
    while idx != NO_PARENT {
        let Some(node) = seed_nodes.get(idx as usize) else {
            break;
        };
        if node.trip == trip {
            return true;
        }
        idx = node.prev;
    }
    false
}

#[inline]
fn seed_visited_cluster(
    seed_nodes: &[SeedLabel],
    origin_cluster: u32,
    board_cluster: u32,
    mut idx: u32,
    target_cluster: u32,
) -> bool {
    if target_cluster == NO_CLUSTER {
        return false;
    }
    if target_cluster == origin_cluster || target_cluster == board_cluster {
        return true;
    }
    while idx != NO_PARENT {
        let Some(node) = seed_nodes.get(idx as usize) else {
            break;
        };
        if node.stop_cluster == target_cluster || node.board_cluster == target_cluster {
            return true;
        }
        idx = node.prev;
    }
    false
}

#[inline]
fn seed_visited_ancestor_cluster(
    seed_nodes: &[SeedLabel],
    origin_cluster: u32,
    cur_cluster: u32,
    mut idx: u32,
    target_cluster: u32,
) -> bool {
    if target_cluster == NO_CLUSTER || target_cluster == cur_cluster {
        return false;
    }
    if target_cluster == origin_cluster {
        return true;
    }
    let Some(first) = seed_nodes.get(idx as usize) else {
        return false;
    };
    if first.board_cluster == target_cluster {
        return true;
    }
    idx = first.prev;
    while idx != NO_PARENT {
        let Some(node) = seed_nodes.get(idx as usize) else {
            break;
        };
        if node.stop_cluster == target_cluster || node.board_cluster == target_cluster {
            return true;
        }
        idx = node.prev;
    }
    false
}

/// Fast scalar earliest-arrival RAPTOR run when Round 1 finishes with an empty
/// destination frontier (`r1.dest_labels.is_empty()`).
///
/// Tracks `(best_arr, best_dep)` per stop plus a compact `SeedLabel` chain for
/// cycle safety — no Pareto bags, no forecasts, no `trip_meta` materialization.
/// Every returned `(dep_sched_sec, arr_sec, transfers)` tuple represents a
/// genuinely feasible itinerary under `use_rt`, `mode`, `walk_pace`, and
/// `seed_scale` (so passing `seed_scale >= k_sweep_scale` makes every seed
/// mathematically admissible for `DestFrontier`).
#[allow(clippy::too_many_arguments)]
fn seed_dest_frontier<T: TimetableView>(
    view: &T,
    r1: &Round1Snapshot,
    r1_nodes: &[FastLabel],
    is_dest_stop: &[bool],
    stop_clusters: &StopClusterLookup<'_, T>,
    origin_cluster: u32,
    mode: TicketMode,
    walk_pace: WalkPace,
    seed_scale: f64,
    max_transfers: u8,
    max_transfer_wait_sec: Option<i64>,
    use_rt: bool,
    corridor: &BackwardCorridorBound,
) -> Vec<(i64, i64, u8)> {
    let n_stops = view.n_stops();
    if n_stops == 0 || max_transfers == 0 || r1.marked_bags.is_empty() {
        return Vec::new();
    }

    let unreachable = crate::corridor::UNREACHABLE_SEC;
    let mut best_arr = vec![unreachable; n_stops];
    let mut best_dep = vec![i64::MIN; n_stops];
    let mut best_node = vec![NO_PARENT; n_stops];

    let mut next_arr = vec![unreachable; n_stops];
    let mut next_dep = vec![i64::MIN; n_stops];
    let mut next_node = vec![NO_PARENT; n_stops];
    let mut next_gen = vec![0u32; n_stops];
    let mut next_touched: Vec<u32> = Vec::new();

    let mut board_ready = vec![unreachable; n_stops];
    let mut board_dep = vec![i64::MIN; n_stops];
    let mut board_node = vec![NO_PARENT; n_stops];
    let mut board_gen = vec![0u32; n_stops];
    let mut board_touched: Vec<u32> = Vec::new();

    let mut seed_nodes: Vec<SeedLabel> = Vec::new();
    let mut cur_touched: Vec<u32> = Vec::new();
    let mut fp_buf: Vec<ViewFootpath> = Vec::new();
    let mut route_buf: Vec<(u32, u32)> = Vec::new();

    // Seed round 0 from Round-1 alightings (transfers == 0).
    for (stop, bag) in &r1.marked_bags {
        let s = *stop as usize;
        if s >= n_stops || !corridor.is_stop_reachable(*stop) || bag.is_empty() {
            continue;
        }
        let mut s_arr = unreachable;
        let mut s_dep = i64::MIN;
        let mut s_trip = NO_PARENT;
        let mut s_board_cluster = origin_cluster;
        for &lidx in bag {
            let Some(l) = r1_nodes.get(lidx as usize) else {
                continue;
            };
            if l.arr_sec < s_arr || (l.arr_sec == s_arr && l.dep_sched_sec > s_dep) {
                s_arr = l.arr_sec;
                s_dep = l.dep_sched_sec;
                s_trip = l.trip;
                s_board_cluster = l.board_cluster;
            }
        }
        if s_arr < unreachable {
            let nid = seed_nodes.len() as u32;
            seed_nodes.push(SeedLabel {
                prev: NO_PARENT,
                trip: s_trip,
                board_cluster: s_board_cluster,
                stop_cluster: stop_clusters.cluster_of(*stop),
            });
            best_arr[s] = s_arr;
            best_dep[s] = s_dep;
            best_node[s] = nid;
            cur_touched.push(*stop);
        }
    }

    let mut mark_gen = 0u32;
    let mut seeds: Vec<(i64, i64, u8)> = Vec::new();

    for round in 1..=max_transfers {
        if cur_touched.is_empty() {
            break;
        }
        mark_gen = mark_gen.wrapping_add(1);
        if mark_gen == 0 {
            next_gen.fill(0);
            board_gen.fill(0);
            mark_gen = 1;
        }
        let recycle_floor = seed_nodes.len() as u32;
        board_touched.clear();
        next_touched.clear();

        // Relax footpaths from all stops improved in the previous round.
        for &from_stop in &cur_touched {
            let fs = from_stop as usize;
            let arr = best_arr[fs];
            let dep = best_dep[fs];
            let nid = best_node[fs];
            let from_cluster = stop_clusters.cluster_of(from_stop);

            let same_walk = scale_intermediate_transfer_sec(
                view.base_transfer_sec(from_stop, from_stop),
                walk_pace,
                seed_scale,
            );
            let same_ready = arr.saturating_add(i64::from(same_walk));
            if board_gen[fs] != mark_gen {
                board_gen[fs] = mark_gen;
                board_ready[fs] = same_ready;
                board_dep[fs] = dep;
                board_node[fs] = nid;
                board_touched.push(from_stop);
            } else if same_ready < board_ready[fs]
                || (same_ready == board_ready[fs] && dep > board_dep[fs])
            {
                board_ready[fs] = same_ready;
                board_dep[fs] = dep;
                board_node[fs] = nid;
            }

            view.fill_footpaths_from(from_stop, &mut fp_buf);
            for fp in &fp_buf {
                let bs = fp.to_stop as usize;
                if bs >= n_stops
                    || is_dest_stop_at(is_dest_stop, fp.to_stop)
                    || !corridor.is_stop_reachable(fp.to_stop)
                {
                    continue;
                }
                let to_cluster = stop_clusters.cluster_of(fp.to_stop);
                if to_cluster != NO_CLUSTER
                    && to_cluster != from_cluster
                    && to_cluster == origin_cluster
                {
                    continue;
                }
                if seed_visited_ancestor_cluster(
                    &seed_nodes,
                    origin_cluster,
                    from_cluster,
                    nid,
                    to_cluster,
                ) {
                    continue;
                }
                let scaled_walk =
                    scale_intermediate_transfer_sec(fp.walk_sec, walk_pace, seed_scale);
                let ready = arr.saturating_add(i64::from(scaled_walk));
                if board_gen[bs] != mark_gen {
                    board_gen[bs] = mark_gen;
                    board_ready[bs] = ready;
                    board_dep[bs] = dep;
                    board_node[bs] = nid;
                    board_touched.push(fp.to_stop);
                } else if ready < board_ready[bs]
                    || (ready == board_ready[bs] && dep > board_dep[bs])
                {
                    board_ready[bs] = ready;
                    board_dep[bs] = dep;
                    board_node[bs] = nid;
                }
            }
        }

        board_touched.sort_unstable();
        let mut best_dest_arr = unreachable;

        for &board_stop in &board_touched {
            let bs = board_stop as usize;
            let ready_sec = board_ready[bs];
            let orig_dep = board_dep[bs];
            let prev_nid = board_node[bs];
            let board_cluster = stop_clusters.cluster_of(board_stop);
            if !corridor.is_stop_reachable(board_stop) {
                continue;
            }

            view.fill_routes_at_stop(board_stop, &mut route_buf);
            for &(route, board_pos) in &route_buf {
                if let Some(is_ld) = view.route_is_long_distance(route)
                    && !mode_allows_service(mode, is_ld)
                {
                    continue;
                }
                let is_fifo_static = view.route_is_fifo_static(route);
                let start_off = if is_fifo_static {
                    let delay_pad = if use_rt {
                        view.route_max_pos_delay_sec(route)
                            .map(|d| i64::from(d.max(0)))
                    } else {
                        Some(0)
                    };
                    if let Some(pad) = delay_pad {
                        view.first_route_trip_at_or_after(
                            route,
                            board_pos as usize,
                            SchedEpoch::from_utc(ready_sec.saturating_sub(pad)),
                        )
                        .unwrap_or(0)
                    } else {
                        0
                    }
                } else {
                    0
                };
                let early_pad = if is_fifo_static {
                    if use_rt {
                        view.route_max_neg_delay_sec(route)
                            .map(|d| i64::from(d.max(0)))
                    } else {
                        Some(0)
                    }
                } else {
                    None
                };

                let mut scan_trip = |trip: u32, sts: TripStopTimes<'_>| -> bool {
                    let Some(board_st) = sts.get(board_pos as usize) else {
                        return true;
                    };
                    if let Some(ep) = early_pad {
                        let sched_lb = board_st.sched_dep.get().saturating_sub(ep);
                        if (best_dest_arr < unreachable && sched_lb > best_dest_arr)
                            || max_transfer_wait_sec
                                .is_some_and(|mw| sched_lb > ready_sec.saturating_add(mw.max(0)))
                        {
                            return false;
                        }
                    }
                    if !board_st.pickup {
                        return true;
                    }
                    if seed_visited_trip(&seed_nodes, prev_nid, trip) {
                        return true;
                    }
                    if use_rt && view.trip_state(trip) == RealtimeState::Cancelled {
                        return true;
                    }
                    let Some(is_ld) = view.trip_is_long_distance(trip) else {
                        return true;
                    };
                    if !mode_allows_service(mode, is_ld) {
                        return true;
                    }
                    if !use_rt && view.trip_is_added_or_duplicated(trip) {
                        return true;
                    }
                    let trip_has_rt = use_rt && view.has_trip_rt(trip);
                    let rt_dep = if trip_has_rt {
                        let rt = view.trip_stop_rt(trip, board_pos as usize);
                        if rt.is_unavailable() {
                            return true;
                        }
                        rt.rt_dep(board_st.sched_dep)
                    } else {
                        None
                    };
                    let eff_dep = rt_dep
                        .map(|r| r.get())
                        .unwrap_or_else(|| board_st.sched_dep.get());
                    if eff_dep < ready_sec {
                        return true;
                    }
                    // Keep seeds strictly admissible under `max_transfer_wait_sec`
                    // so a pruned >cap wait cannot push a phantom bound into `DestFrontier`.
                    if let Some(max_wait) = max_transfer_wait_sec
                        && eff_dep.saturating_sub(ready_sec) > max_wait.max(0)
                    {
                        return true;
                    }

                    for apos in (board_pos as usize + 1)..sts.len() {
                        let Some(alight_st) = sts.get(apos) else {
                            continue;
                        };
                        if !alight_st.drop_off {
                            continue;
                        }
                        let st_idx = alight_st.stop as usize;
                        if st_idx >= n_stops || !corridor.is_stop_reachable(alight_st.stop) {
                            continue;
                        }
                        let is_dest = is_dest_stop_at(is_dest_stop, alight_st.stop);
                        let target_cluster = stop_clusters.cluster_of(alight_st.stop);
                        if !is_dest
                            && seed_visited_cluster(
                                &seed_nodes,
                                origin_cluster,
                                board_cluster,
                                prev_nid,
                                target_cluster,
                            )
                        {
                            continue;
                        }
                        let rt_arr = if trip_has_rt {
                            let rt = view.trip_stop_rt(trip, apos);
                            if rt.is_unavailable() {
                                continue;
                            }
                            rt.rt_arr(alight_st.sched_arr)
                        } else {
                            None
                        };
                        let eff_arr = rt_arr
                            .map(|r| r.get())
                            .unwrap_or_else(|| alight_st.sched_arr.get());
                        if eff_arr < eff_dep {
                            continue;
                        }

                        // Strict improvement over previous rounds and any staged update in this round.
                        let beats_best = eff_arr < best_arr[st_idx]
                            || (eff_arr == best_arr[st_idx] && orig_dep > best_dep[st_idx]);
                        if !beats_best {
                            continue;
                        }
                        let beats_next = next_gen[st_idx] != mark_gen
                            || eff_arr < next_arr[st_idx]
                            || (eff_arr == next_arr[st_idx] && orig_dep > next_dep[st_idx]);
                        if !beats_next {
                            continue;
                        }

                        let cand_label = SeedLabel {
                            prev: prev_nid,
                            trip,
                            board_cluster,
                            stop_cluster: target_cluster,
                        };
                        if next_gen[st_idx] != mark_gen {
                            next_gen[st_idx] = mark_gen;
                            let nid = seed_nodes.len() as u32;
                            seed_nodes.push(cand_label);
                            next_node[st_idx] = nid;
                            next_touched.push(alight_st.stop);
                        } else if next_node[st_idx] >= recycle_floor {
                            seed_nodes[next_node[st_idx] as usize] = cand_label;
                        } else {
                            let nid = seed_nodes.len() as u32;
                            seed_nodes.push(cand_label);
                            next_node[st_idx] = nid;
                        }
                        next_arr[st_idx] = eff_arr;
                        next_dep[st_idx] = orig_dep;
                        if is_dest && eff_arr < best_dest_arr {
                            best_dest_arr = eff_arr;
                        }
                    }
                    true
                };

                if let Some((first_trip, n_trips)) = view.route_trip_range(route) {
                    for k in start_off..n_trips {
                        let trip = first_trip.saturating_add(k);
                        let keep_going =
                            view.with_route_trip_stop_times(route, k, |sts| scan_trip(trip, sts));
                        if !keep_going {
                            break;
                        }
                    }
                } else {
                    for trip in view.route_trips(route) {
                        let keep_going =
                            view.with_trip_stop_times(trip, |sts| scan_trip(trip, sts));
                        if !keep_going {
                            break;
                        }
                    }
                }
            }
        }

        cur_touched.clear();
        for &stop in &next_touched {
            let s = stop as usize;
            best_arr[s] = next_arr[s];
            best_dep[s] = next_dep[s];
            best_node[s] = next_node[s];
            if is_dest_stop_at(is_dest_stop, stop) {
                seeds.push((next_dep[s], next_arr[s], round));
            } else {
                cur_touched.push(stop);
            }
        }
        if !seeds.is_empty() {
            break;
        }
        cur_touched.sort_unstable();
    }

    seeds
}

/// Executes rounds `1..max_legs` starting from a reusable [`Round1Snapshot`]
/// for one K-sweep intermediate transfer-time multiplier.
#[allow(clippy::too_many_arguments)]
fn run_rounds_from_r1<T: TimetableView, F: ForecastSource>(
    view: &T,
    fc_cache: &mut ForecastRiskCache<'_, F>,
    scratch: &mut RaptorScratch,
    r1: &Round1Snapshot,
    is_dest_stop: &[bool],
    dest_route_max_pos: &[u32],
    stop_clusters: &StopClusterLookup<'_, T>,
    origin_cluster: u32,
    mode: TicketMode,
    walk_pace: WalkPace,
    max_transfers: u8,
    k_sweep_scale: f64,
    use_rt: bool,
    config: &RaptorConfig,
    corridor: Option<&BackwardCorridorBound>,
) -> Vec<RawDestCandidate> {
    let n_stops = view.n_stops();
    let max_legs = usize::from(max_transfers) + 1;
    let slack_sec = config.risk_slack_sec.max(0);
    let has_couplings = view.has_any_couplings();

    // Restore Round 1 state without reallocating full stop-bag arrays.
    scratch.nodes.truncate(r1.nodes_len);
    scratch.free_list.clear();
    for &s in &scratch.cur_touched {
        if let Some(b) = scratch.cur_bags.get_mut(s as usize) {
            b.clear();
        }
    }
    scratch.cur_touched.clear();
    for (s, bag) in &r1.marked_bags {
        scratch.cur_bags[*s as usize].extend_from_slice(bag);
        scratch.cur_touched.push(*s);
    }
    scratch.dest_labels.clear();
    scratch.dest_labels.extend_from_slice(&r1.dest_labels);
    scratch.dest_frontier.clone_from_other(&r1.dest_frontier);

    for round in 1..max_legs {
        if scratch.cur_touched.is_empty() {
            break;
        }
        let effective_max_transfers = min_dest_transfers(&scratch.nodes, &scratch.dest_labels)
            .map_or(max_transfers, |fh| {
                adaptive_transfer_cap(fh, config.adaptive_extra_rounds, max_transfers)
            });
        let effective_max_legs = usize::from(effective_max_transfers) + 1;
        if round >= effective_max_legs {
            break;
        }
        // Only slots allocated during this round have zero children pointing to them
        // and can be safely recycled immediately upon dominance/trim eviction.
        let recycle_floor = scratch.nodes.len() as u32;
        scratch.free_list.clear();
        let is_final_round = round + 1 == effective_max_legs;
        let b_gen = scratch.bump_gen();
        let n_gen = b_gen;
        scratch.board_touched.clear();
        scratch.stay_items.clear();

        // Step 1: Relax footpaths from all marked stops, grouping boarding arrivals
        // per `board_stop` so each `(route, board_pos)` is scanned at most once per round.
        for ti in 0..scratch.cur_touched.len() {
            let from_stop = scratch.cur_touched[ti];
            if scratch.cur_bags[from_stop as usize].is_empty() {
                continue;
            }
            let same_walk = view.base_transfer_sec(from_stop, from_stop);
            let same_scaled = scale_intermediate_transfer_sec(same_walk, walk_pace, k_sweep_scale);
            let from_cluster = stop_clusters.cluster_of(from_stop);
            view.fill_footpaths_from(from_stop, &mut scratch.fp_buf);
            // Hoist label-independent footpath filtering & scaling out of the bag loop.
            scratch.fp_filtered.clear();
            for fp_i in 0..scratch.fp_buf.len() {
                let fp = scratch.fp_buf[fp_i];
                let bs = fp.to_stop as usize;
                if bs >= n_stops {
                    continue;
                }
                // Never walk into the destination cluster just to board another train out of it.
                if is_dest_stop_at(is_dest_stop, fp.to_stop) {
                    continue;
                }
                if let Some(corr) = corridor
                    && !corr.is_stop_reachable(fp.to_stop)
                {
                    continue;
                }
                let to_cluster = stop_clusters.cluster_of(fp.to_stop);
                // Block direct walk-backs into origin cluster (same-cluster inter-level kept).
                if to_cluster != NO_CLUSTER
                    && to_cluster != from_cluster
                    && to_cluster == origin_cluster
                {
                    continue;
                }
                let scaled_walk =
                    scale_intermediate_transfer_sec(fp.walk_sec, walk_pace, k_sweep_scale);
                scratch
                    .fp_filtered
                    .push((fp.to_stop, to_cluster, scaled_walk, fp.walk_sec));
            }

            for li in 0..scratch.cur_bags[from_stop as usize].len() {
                let label_idx = scratch.cur_bags[from_stop as usize][li];
                let label = scratch.nodes[label_idx as usize];

                // Queue stay-seated (`block_id`) continuation (0 walk, same transfer count).
                if let Some(next_tid) = view.stay_seated_next(label.trip) {
                    scratch.stay_items.push(StaySeatedItem {
                        label_idx,
                        from_stop,
                        next_trip: next_tid,
                        arr_sec: label.arr_sec,
                        dep_sched_sec: label.dep_sched_sec,
                        risk_upper_bound: label.risk_upper_bound,
                        origin_access_sec: label.origin_access_sec,
                        transfers: label.transfers,
                        prev_leg_count: label.leg_count,
                    });
                }
                if has_couplings {
                    view.fill_coupling_peers_at(label.trip, from_stop, &mut scratch.peer_buf);
                    for &peer in &scratch.peer_buf {
                        scratch.stay_items.push(StaySeatedItem {
                            label_idx,
                            from_stop,
                            next_trip: peer,
                            arr_sec: label.arr_sec,
                            dep_sched_sec: label.dep_sched_sec,
                            risk_upper_bound: label.risk_upper_bound,
                            origin_access_sec: label.origin_access_sec,
                            transfers: label.transfers,
                            prev_leg_count: label.leg_count,
                        });
                    }
                }

                // Regular transfer requires `label.transfers + 1 <= effective_max_transfers`.
                let next_transfers = label.transfers.saturating_add(1);
                if next_transfers > effective_max_transfers {
                    continue;
                }

                // Same-stop transfer target.
                if (from_stop as usize) < n_stops {
                    if scratch.board_gen[from_stop as usize] != b_gen {
                        scratch.board_gen[from_stop as usize] = b_gen;
                        scratch.board_touched.push(from_stop);
                    }
                    scratch.board_bags[from_stop as usize].push(BoardArrival {
                        label_idx,
                        prev_trip: label.trip,
                        ready_sec: label.arr_sec.saturating_add(i64::from(same_scaled)),
                        dep_sched_sec: label.dep_sched_sec,
                        risk_upper_bound: label.risk_upper_bound,
                        origin_access_sec: label.origin_access_sec,
                        walk_sec: same_scaled,
                        base_walk_sec: same_walk,
                        next_transfers,
                        prev_leg_count: label.leg_count,
                    });
                }

                // Pre-filtered closed footpath targets.
                for fp_i in 0..scratch.fp_filtered.len() {
                    let (to_stop, to_cluster, scaled_walk, base_walk) = scratch.fp_filtered[fp_i];
                    // Block footpath walk-backs into previously visited ancestor clusters
                    // (while keeping intra-cluster / inter-level transfers at `from_cluster`).
                    if visited_ancestor_cluster(
                        &scratch.nodes,
                        stop_clusters,
                        origin_cluster,
                        from_cluster,
                        label_idx,
                        to_cluster,
                    ) {
                        continue;
                    }
                    let bs = to_stop as usize;
                    if scratch.board_gen[bs] != b_gen {
                        scratch.board_gen[bs] = b_gen;
                        scratch.board_touched.push(to_stop);
                    }
                    scratch.board_bags[bs].push(BoardArrival {
                        label_idx,
                        prev_trip: label.trip,
                        ready_sec: label.arr_sec.saturating_add(i64::from(scaled_walk)),
                        dep_sched_sec: label.dep_sched_sec,
                        risk_upper_bound: label.risk_upper_bound,
                        origin_access_sec: label.origin_access_sec,
                        walk_sec: scaled_walk,
                        base_walk_sec: base_walk,
                        next_transfers,
                        prev_leg_count: label.leg_count,
                    });
                }
            }
        }

        // Step 2: Handle direct stay-seated / coupling continuations.
        for si in 0..scratch.stay_items.len() {
            let item = scratch.stay_items[si];
            let trip = item.next_trip;
            if visited_trip(&scratch.nodes, item.label_idx, trip) {
                continue;
            }
            if use_rt && view.trip_state(trip) == RealtimeState::Cancelled {
                continue;
            }
            let Some(is_ld) = view.trip_is_long_distance(trip) else {
                continue;
            };
            if !mode_allows_service(mode, is_ld) {
                continue;
            }
            if !use_rt && view.trip_is_added_or_duplicated(trip) {
                continue;
            }
            let board_cluster = stop_clusters.cluster_of(item.from_stop);
            view.with_trip_stop_times(trip, |sts| {
                let mut found_bp = None;
                for pos in 0..sts.len() {
                    if let Some(st) = sts.get(pos)
                        && st.stop == item.from_stop
                        && st.pickup
                    {
                        found_bp = Some((pos, st));
                        break;
                    }
                }
                let Some((board_pos, board_st)) = found_bp else {
                    return;
                };
                let Ok(bp16) = u16::try_from(board_pos) else {
                    return;
                };
                let trip_has_rt = use_rt && view.has_trip_rt(trip);
                let rt_dep = if trip_has_rt {
                    let rt = view.trip_stop_rt(trip, board_pos);
                    if rt.is_unavailable() {
                        return;
                    }
                    rt.rt_dep(board_st.sched_dep)
                } else {
                    None
                };
                let eff_dep = rt_dep
                    .map(|r| r.get())
                    .unwrap_or_else(|| board_st.sched_dep.get());
                if eff_dep < item.arr_sec {
                    return;
                }

                for apos in (board_pos + 1)..sts.len() {
                    let Ok(ap16) = u16::try_from(apos) else {
                        break;
                    };
                    let Some(alight_st) = sts.get(apos) else {
                        continue;
                    };
                    if !alight_st.drop_off {
                        continue;
                    }
                    let is_dest = is_dest_stop_at(is_dest_stop, alight_st.stop);
                    if is_final_round && !is_dest {
                        continue;
                    }
                    let target_cluster = stop_clusters.cluster_of(alight_st.stop);
                    if !is_dest
                        && visited_cluster(
                            &scratch.nodes,
                            stop_clusters,
                            origin_cluster,
                            board_cluster,
                            item.label_idx,
                            target_cluster,
                        )
                    {
                        continue;
                    }
                    if let Some(corr) = corridor
                        && !corr.is_stop_reachable(alight_st.stop)
                    {
                        continue;
                    }
                    let rt_arr = if trip_has_rt {
                        let rt = view.trip_stop_rt(trip, apos);
                        if rt.is_unavailable() {
                            continue;
                        }
                        rt.rt_arr(alight_st.sched_arr)
                    } else {
                        None
                    };
                    let eff_arr = rt_arr
                        .map(|r| r.get())
                        .unwrap_or_else(|| alight_st.sched_arr.get());

                    // Stay-seated / coupling continuation uses `item.transfers` (0 extra transfers).
                    // Zero-margin admissible check (`rem_legs = 0`): corridor includes `min(sched, rt)`
                    // for all trips including early trains and skipped-stop bridges.
                    if let Some(corr) = corridor {
                        let skip_frontier =
                            config.retain_direct_and_one_transfer && item.transfers == 0;
                        if !skip_frontier
                            && let Some(best_later_arr) = scratch
                                .dest_frontier
                                .best_arr_at_or_after(item.dep_sched_sec, item.transfers)
                            && !corr.can_beat_limit_with_legs(
                                alight_st.stop,
                                eff_arr,
                                best_later_arr.saturating_add(slack_sec),
                                0,
                            )
                        {
                            continue;
                        }
                    }

                    if is_dest
                        && is_doomed_dest_label(
                            &scratch.dest_frontier,
                            config.retain_direct_and_one_transfer,
                            item.dep_sched_sec,
                            eff_arr,
                            item.transfers,
                            slack_sec,
                        )
                    {
                        continue;
                    }
                    let leg_risk = fc_cache.risk_score(view, trip, alight_st.seq);
                    let parent_hash = scratch.nodes[item.label_idx as usize].seq_hash;
                    let new_label = FastLabel {
                        dep_sched_sec: item.dep_sched_sec,
                        arr_sec: eff_arr,
                        risk_upper_bound: item.risk_upper_bound.saturating_add(leg_risk),
                        seq_hash: extend_seq_hash(parent_hash, trip, bp16, ap16),
                        stop: alight_st.stop,
                        trip,
                        parent: item.label_idx,
                        origin_access_sec: item.origin_access_sec,
                        base_transfer_walk_before_sec: 0,
                        board_cluster,
                        board_pos: bp16,
                        alight_pos: ap16,
                        transfers: item.transfers,
                        leg_count: item.prev_leg_count.saturating_add(1),
                        is_stay_seated: true,
                    };
                    if is_dest {
                        scratch.dest_frontier.push(
                            new_label.dep_sched_sec,
                            new_label.arr_sec,
                            new_label.transfers,
                        );
                        insert_fast_label(
                            &mut scratch.nodes,
                            &mut scratch.free_list,
                            recycle_floor,
                            &mut scratch.dest_labels,
                            new_label,
                            slack_sec,
                            config.max_labels_per_bag * 4,
                        );
                    } else if (alight_st.stop as usize) < n_stops
                        && insert_fast_label(
                            &mut scratch.nodes,
                            &mut scratch.free_list,
                            recycle_floor,
                            &mut scratch.next_bags[alight_st.stop as usize],
                            new_label,
                            slack_sec,
                            config.max_labels_per_bag,
                        )
                        && scratch.next_gen[alight_st.stop as usize] != n_gen
                    {
                        scratch.next_gen[alight_st.stop as usize] = n_gen;
                        scratch.next_touched.push(alight_st.stop);
                    }
                }
            });
        }

        // Step 3: Route-grouped scan over each touched boarding stop (deterministic order).
        scratch.board_touched.sort_unstable();
        let n_board_stops = scratch.board_touched.len();
        for bi in 0..n_board_stops {
            let board_stop = scratch.board_touched[bi];
            let board_cluster = stop_clusters.cluster_of(board_stop);
            let arrivals = &mut scratch.board_bags[board_stop as usize];
            if arrivals.is_empty() {
                continue;
            }
            if let Some(corr) = corridor
                && !corr.is_stop_reachable(board_stop)
            {
                arrivals.clear();
                continue;
            }
            // Stop-level frontier filter FIRST (before sorting) so doomed arrivals
            // are dropped without paying sort cost (never prunes `next_transfers == 0`).
            if let Some(corr) = corridor {
                let retain_flag = config.retain_direct_and_one_transfer;
                arrivals.retain(|a| {
                    if retain_flag && a.next_transfers == 0 {
                        return true;
                    }
                    let Some(best_later) = scratch
                        .dest_frontier
                        .best_arr_at_or_after(a.dep_sched_sec, a.next_transfers)
                    else {
                        return true;
                    };
                    corr.can_beat_limit_with_legs(
                        board_stop,
                        a.ready_sec,
                        best_later.saturating_add(slack_sec),
                        0,
                    )
                });
                if arrivals.is_empty() {
                    continue;
                }
            }
            // Lossless dedup per `label_idx` (when multiple footpaths lead from the
            // same label to `board_stop`, keep only the smallest `ready_sec`).
            if arrivals.len() > 1 {
                arrivals.sort_unstable_by_key(|a| (a.label_idx, a.ready_sec, a.walk_sec));
                arrivals.dedup_by_key(|a| a.label_idx);
                if arrivals.len() > 1 {
                    arrivals.sort_unstable_by_key(|a| {
                        (
                            a.ready_sec,
                            a.next_transfers,
                            a.risk_upper_bound,
                            a.dep_sched_sec,
                        )
                    });
                }
            }

            let min_ready = arrivals[0].ready_sec;
            view.fill_routes_at_stop(board_stop, &mut scratch.route_buf);

            for ri in 0..scratch.route_buf.len() {
                let (route, board_pos) = scratch.route_buf[ri];
                let Ok(bp16) = u16::try_from(board_pos) else {
                    continue;
                };
                if is_final_round {
                    let Some(&max_dest_pos) = dest_route_max_pos.get(route as usize) else {
                        continue;
                    };
                    if max_dest_pos == u32::MAX || board_pos >= max_dest_pos {
                        continue;
                    }
                }
                if let Some(is_ld) = view.route_is_long_distance(route)
                    && !mode_allows_service(mode, is_ld)
                {
                    continue;
                }
                let is_fifo_static = view.route_is_fifo_static(route);
                let start_off = if is_fifo_static {
                    let delay_pad = if use_rt {
                        view.route_max_pos_delay_sec(route)
                            .map(|d| i64::from(d.max(0)))
                    } else {
                        Some(0)
                    };
                    if let Some(pad) = delay_pad {
                        view.first_route_trip_at_or_after(
                            route,
                            board_pos as usize,
                            SchedEpoch::from_utc(min_ready.saturating_sub(pad)),
                        )
                        .unwrap_or(0)
                    } else {
                        0
                    }
                } else {
                    0
                };
                let range = view.route_trip_range(route);

                // Pre-filter valid alighting positions AND compute `min_adj_lb` in a single pass
                // once per `(route, board_pos)` on contiguous routes. On `is_final_round` this
                // jumps straight to the 1-2 destination platform indices.
                let use_valid_apos = range.is_some();
                let mut min_adj_lb = crate::corridor::UNREACHABLE_SEC;
                if use_valid_apos {
                    scratch.valid_apos.clear();
                    view.with_route_trip_stop_times(route, 0, |sts| {
                        for apos in (board_pos as usize + 1)..sts.len() {
                            let Ok(ap16) = u16::try_from(apos) else {
                                break;
                            };
                            let Some(stop) = sts.stop_at(apos) else {
                                continue;
                            };
                            let is_dest = is_dest_stop_at(is_dest_stop, stop);
                            if is_final_round && !is_dest {
                                continue;
                            }
                            let target_cluster = stop_clusters.cluster_of(stop);
                            if !is_dest
                                && target_cluster != NO_CLUSTER
                                && (target_cluster == origin_cluster
                                    || target_cluster == board_cluster)
                            {
                                continue;
                            }
                            if let Some(corr) = corridor {
                                let lb = corr.lower_bound_from(stop);
                                if lb >= crate::corridor::UNREACHABLE_SEC {
                                    continue;
                                }
                                if lb < min_adj_lb {
                                    min_adj_lb = lb;
                                }
                            } else {
                                min_adj_lb = 0;
                            }
                            scratch
                                .valid_apos
                                .push((ap16, stop, target_cluster, is_dest));
                        }
                    });
                    if scratch.valid_apos.is_empty() {
                        continue;
                    }
                }

                // Admissible FIFO upper `break`: once `sched_dep - early_pad + min_adj_lb > global_max_limit`,
                // no later trip on this FIFO-ordered route can beat any arrival's destination limit.
                let fifo_early_pad: Option<i64> = if is_fifo_static {
                    if use_rt {
                        view.route_max_neg_delay_sec(route)
                            .map(|d| i64::from(d.max(0)))
                    } else {
                        Some(0)
                    }
                } else {
                    None
                };
                // Independent of `dest_frontier`: once `sched_dep - early_pad > max_ready + max_transfer_wait_sec`,
                // no arrival in `board_bags[board_stop]` can satisfy `eff_dep - ready_sec <= max_wait`.
                let max_wait_break: Option<(i64, i64)> = if let Some(early_pad) = fifo_early_pad
                    && let Some(max_wait) = config.max_transfer_wait_sec
                    && let Some(last_arr) = scratch.board_bags[board_stop as usize].last()
                {
                    Some((
                        early_pad,
                        last_arr.ready_sec.saturating_add(max_wait.max(0)),
                    ))
                } else {
                    None
                };
                let fifo_break: Option<(i64, i64, i64)> = if use_valid_apos
                    && let Some(_corr) = corridor
                    && let Some(early_pad) = fifo_early_pad
                {
                    let retain_flag = config.retain_direct_and_one_transfer;
                    let arrivals_ref = &scratch.board_bags[board_stop as usize];
                    let mut global_max_limit = i64::MIN;
                    let mut ok = !arrivals_ref.is_empty();
                    for a in arrivals_ref {
                        if retain_flag && a.next_transfers == 0 {
                            ok = false;
                            break;
                        }
                        match scratch
                            .dest_frontier
                            .best_arr_at_or_after(a.dep_sched_sec, a.next_transfers)
                        {
                            Some(best_later) => {
                                let lim = best_later.saturating_add(slack_sec);
                                if lim > global_max_limit {
                                    global_max_limit = lim;
                                }
                            }
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        let lb_eff = if is_final_round { 0 } else { min_adj_lb };
                        Some((early_pad, lb_eff, global_max_limit))
                    } else {
                        None
                    }
                } else {
                    None
                };

                let mut scan_trip_sts = |trip: u32, sts: TripStopTimes<'_>| -> bool {
                    let Some(board_st) = sts.get(board_pos as usize) else {
                        return true;
                    };
                    if let Some((early_pad, min_lb, global_max_limit)) = fifo_break
                        && board_st
                            .sched_dep
                            .get()
                            .saturating_sub(early_pad)
                            .saturating_add(min_lb)
                            > global_max_limit
                    {
                        return false;
                    }
                    if let Some((early_pad, max_dep_limit)) = max_wait_break
                        && board_st.sched_dep.get().saturating_sub(early_pad) > max_dep_limit
                    {
                        return false;
                    }
                    if !board_st.pickup {
                        return true;
                    }
                    if use_rt && view.trip_state(trip) == RealtimeState::Cancelled {
                        return true;
                    }
                    let Some(is_ld) = view.trip_is_long_distance(trip) else {
                        return true;
                    };
                    if !mode_allows_service(mode, is_ld) {
                        return true;
                    }
                    if !use_rt && view.trip_is_added_or_duplicated(trip) {
                        return true;
                    }
                    let trip_has_rt = use_rt && view.has_trip_rt(trip);
                    let board_rt = if trip_has_rt {
                        let rt = view.trip_stop_rt(trip, board_pos as usize);
                        if rt.is_unavailable() {
                            return true;
                        }
                        rt
                    } else {
                        crate::timetable_view::ViewStopRt::NO_DATA
                    };
                    let rt_dep = if trip_has_rt {
                        board_rt.rt_dep(board_st.sched_dep)
                    } else {
                        None
                    };
                    let eff_dep = rt_dep
                        .map(|r| r.get())
                        .unwrap_or_else(|| board_st.sched_dep.get());

                    let arrivals_ref = &scratch.board_bags[board_stop as usize];
                    let n_elig = arrivals_ref.partition_point(|a| a.ready_sec <= eff_dep);
                    let start_elig = if let Some(max_wait) = config.max_transfer_wait_sec {
                        // Negative values clamp to `0` (exact-match transfer wait only).
                        let min_ready = eff_dep.saturating_sub(max_wait.max(0));
                        arrivals_ref[..n_elig].partition_point(|a| a.ready_sec < min_ready)
                    } else {
                        0
                    };
                    if start_elig >= n_elig {
                        return true;
                    }

                    // Collect eligible non-cyclic arrivals once per trip, keeping only
                    // arrivals that are not strictly dominated on the exact same train
                    // (`dep_sched_sec >=`, `next_transfers <=`, `risk_upper_bound <=`).
                    scratch.eligible_buf.clear();
                    for ba in &arrivals_ref[start_elig..n_elig] {
                        let trip_hit = if round == 1 {
                            ba.prev_trip == trip
                        } else {
                            visited_trip(&scratch.nodes, ba.label_idx, trip)
                        };
                        if trip_hit {
                            continue;
                        }
                        let mut dom = false;
                        let mut any_dom = false;
                        for prev in &scratch.eligible_buf {
                            if prev.dep_sched_sec >= ba.dep_sched_sec
                                && prev.next_transfers <= ba.next_transfers
                                && prev.risk_upper_bound <= ba.risk_upper_bound
                            {
                                dom = true;
                                break;
                            }
                            if ba.dep_sched_sec >= prev.dep_sched_sec
                                && ba.next_transfers <= prev.next_transfers
                                && ba.risk_upper_bound <= prev.risk_upper_bound
                                && (ba.dep_sched_sec > prev.dep_sched_sec
                                    || ba.next_transfers < prev.next_transfers
                                    || ba.risk_upper_bound < prev.risk_upper_bound)
                            {
                                any_dom = true;
                            }
                        }
                        if dom {
                            continue;
                        }
                        if any_dom {
                            scratch.eligible_buf.retain(|prev| {
                                !(ba.dep_sched_sec >= prev.dep_sched_sec
                                    && ba.next_transfers <= prev.next_transfers
                                    && ba.risk_upper_bound <= prev.risk_upper_bound
                                    && (ba.dep_sched_sec > prev.dep_sched_sec
                                        || ba.next_transfers < prev.next_transfers
                                        || ba.risk_upper_bound < prev.risk_upper_bound))
                            });
                        }
                        scratch.eligible_buf.push(*ba);
                    }
                    if scratch.eligible_buf.is_empty() {
                        return true;
                    }

                    let retain_flag = config.retain_direct_and_one_transfer;

                    // Precompute conservative upper bound on destination frontier limit across
                    // `eligible_buf` so we can skip an entire `(trip, alight_stop)` in O(1)
                    // instead of checking every eligible arrival inside the inner loop.
                    let mut trip_can_skip_frontier = corridor.is_some();
                    let mut trip_max_limit = i64::MIN;
                    if trip_can_skip_frontier {
                        let mut max_dep_by_tr: [i64; 8] = [i64::MIN; 8];
                        let mut seen_tr: u8 = 0;
                        for ba in &scratch.eligible_buf {
                            if (retain_flag && ba.next_transfers == 0) || ba.next_transfers >= 8 {
                                trip_can_skip_frontier = false;
                                break;
                            }
                            let ti = ba.next_transfers as usize;
                            seen_tr |= 1u8 << ti;
                            if ba.dep_sched_sec > max_dep_by_tr[ti] {
                                max_dep_by_tr[ti] = ba.dep_sched_sec;
                            }
                        }
                        if trip_can_skip_frontier {
                            for (ti, &max_dep) in max_dep_by_tr.iter().enumerate() {
                                if seen_tr & (1u8 << ti) == 0 {
                                    continue;
                                }
                                match scratch
                                    .dest_frontier
                                    .best_arr_at_or_after(max_dep, ti as u8)
                                {
                                    Some(lim) => {
                                        let lim_s = lim.saturating_add(slack_sec);
                                        if lim_s > trip_max_limit {
                                            trip_max_limit = lim_s;
                                        }
                                    }
                                    None => {
                                        trip_can_skip_frontier = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    let mut emit_alight = |ap16: u16, target_cluster: u32, is_dest: bool| {
                        let apos = usize::from(ap16);
                        let Some(alight_st) = sts.get(apos) else {
                            return;
                        };
                        if !alight_st.drop_off {
                            return;
                        }
                        let rt_arr = if trip_has_rt {
                            let rt = view.trip_stop_rt(trip, apos);
                            if rt.is_unavailable() {
                                return;
                            }
                            rt.rt_arr(alight_st.sched_arr)
                        } else {
                            None
                        };
                        let eff_arr = rt_arr
                            .map(|r| r.get())
                            .unwrap_or_else(|| alight_st.sched_arr.get());
                        if trip_can_skip_frontier
                            && let Some(corr) = corridor
                            && !corr.can_beat_limit_with_legs(
                                alight_st.stop,
                                eff_arr,
                                trip_max_limit,
                                0,
                            )
                        {
                            return;
                        }
                        let mut leg_risk_opt: Option<i64> = None;

                        for ei in 0..scratch.eligible_buf.len() {
                            let ba = scratch.eligible_buf[ei];
                            let cycle_hit = if !is_dest {
                                if round == 1 {
                                    // Fast O(1) check for cross-cluster footpath U-turns
                                    // (`O -> C1 --[footpath]--> C2 -> C1`).
                                    target_cluster != NO_CLUSTER
                                        && target_cluster
                                            == stop_clusters.cluster_of(
                                                scratch.nodes[ba.label_idx as usize].stop,
                                            )
                                } else {
                                    visited_cluster(
                                        &scratch.nodes,
                                        stop_clusters,
                                        origin_cluster,
                                        board_cluster,
                                        ba.label_idx,
                                        target_cluster,
                                    )
                                }
                            } else {
                                false
                            };
                            if cycle_hit {
                                continue;
                            }
                            if let Some(corr) = corridor {
                                let skip_frontier = retain_flag && ba.next_transfers == 0;
                                if !skip_frontier
                                    && let Some(best_later_arr) = scratch
                                        .dest_frontier
                                        .best_arr_at_or_after(ba.dep_sched_sec, ba.next_transfers)
                                    && !corr.can_beat_limit_with_legs(
                                        alight_st.stop,
                                        eff_arr,
                                        best_later_arr.saturating_add(slack_sec),
                                        0,
                                    )
                                {
                                    continue;
                                }
                            }
                            if is_dest
                                && is_doomed_dest_label(
                                    &scratch.dest_frontier,
                                    retain_flag,
                                    ba.dep_sched_sec,
                                    eff_arr,
                                    ba.next_transfers,
                                    slack_sec,
                                )
                            {
                                continue;
                            }
                            let leg_risk = *leg_risk_opt.get_or_insert_with(|| {
                                fc_cache.risk_score(view, trip, alight_st.seq)
                            });
                            let parent_hash = scratch.nodes[ba.label_idx as usize].seq_hash;

                            let new_label = FastLabel {
                                dep_sched_sec: ba.dep_sched_sec,
                                arr_sec: eff_arr,
                                risk_upper_bound: ba.risk_upper_bound.saturating_add(leg_risk),
                                seq_hash: extend_seq_hash(parent_hash, trip, bp16, ap16),
                                stop: alight_st.stop,
                                trip,
                                parent: ba.label_idx,
                                origin_access_sec: ba.origin_access_sec,
                                base_transfer_walk_before_sec: ba.base_walk_sec,
                                board_cluster,
                                board_pos: bp16,
                                alight_pos: ap16,
                                transfers: ba.next_transfers,
                                leg_count: ba.prev_leg_count.saturating_add(1),
                                is_stay_seated: false,
                            };

                            if is_dest {
                                scratch.dest_frontier.push(
                                    new_label.dep_sched_sec,
                                    new_label.arr_sec,
                                    new_label.transfers,
                                );
                                insert_fast_label(
                                    &mut scratch.nodes,
                                    &mut scratch.free_list,
                                    recycle_floor,
                                    &mut scratch.dest_labels,
                                    new_label,
                                    slack_sec,
                                    config.max_labels_per_bag * 4,
                                );
                            } else if (alight_st.stop as usize) < n_stops
                                && insert_fast_label(
                                    &mut scratch.nodes,
                                    &mut scratch.free_list,
                                    recycle_floor,
                                    &mut scratch.next_bags[alight_st.stop as usize],
                                    new_label,
                                    slack_sec,
                                    config.max_labels_per_bag,
                                )
                                && scratch.next_gen[alight_st.stop as usize] != n_gen
                            {
                                scratch.next_gen[alight_st.stop as usize] = n_gen;
                                scratch.next_touched.push(alight_st.stop);
                            }
                        }
                    };

                    if use_valid_apos {
                        for ai in 0..scratch.valid_apos.len() {
                            let (ap16, _, target_cluster, is_dest) = scratch.valid_apos[ai];
                            emit_alight(ap16, target_cluster, is_dest);
                        }
                    } else {
                        for apos in (board_pos as usize + 1)..sts.len() {
                            let Ok(ap16) = u16::try_from(apos) else {
                                break;
                            };
                            let Some(stop) = sts.stop_at(apos) else {
                                continue;
                            };
                            let is_dest = is_dest_stop_at(is_dest_stop, stop);
                            if is_final_round && !is_dest {
                                continue;
                            }
                            let target_cluster = stop_clusters.cluster_of(stop);
                            if !is_dest
                                && target_cluster != NO_CLUSTER
                                && (target_cluster == origin_cluster
                                    || target_cluster == board_cluster)
                            {
                                continue;
                            }
                            if let Some(corr) = corridor
                                && !corr.is_stop_reachable(stop)
                            {
                                continue;
                            }
                            emit_alight(ap16, target_cluster, is_dest);
                        }
                    }
                    true
                };

                if let Some((first_trip, n_trips)) = range {
                    for k in start_off..n_trips {
                        let trip = first_trip.saturating_add(k);
                        let keep_going = view
                            .with_route_trip_stop_times(route, k, |sts| scan_trip_sts(trip, sts));
                        if !keep_going {
                            break;
                        }
                    }
                } else {
                    for trip in view.route_trips(route) {
                        let keep_going =
                            view.with_trip_stop_times(trip, |sts| scan_trip_sts(trip, sts));
                        if !keep_going {
                            break;
                        }
                    }
                }
            }
            scratch.board_bags[board_stop as usize].clear();
        }
        scratch.board_touched.clear();

        // Swap `cur_bags` and `next_bags`, trimming deferred overflows back to `max_len`.
        trim_bag(
            &scratch.nodes,
            &mut scratch.free_list,
            recycle_floor,
            &mut scratch.dest_labels,
            config.max_labels_per_bag * 4,
        );
        for &s in &scratch.next_touched {
            if let Some(b) = scratch.next_bags.get_mut(s as usize) {
                trim_bag(
                    &scratch.nodes,
                    &mut scratch.free_list,
                    recycle_floor,
                    b,
                    config.max_labels_per_bag,
                );
            }
        }
        for &s in &scratch.cur_touched {
            if let Some(b) = scratch.cur_bags.get_mut(s as usize) {
                b.clear();
            }
        }
        scratch.cur_touched.clear();
        std::mem::swap(&mut scratch.cur_bags, &mut scratch.next_bags);
        std::mem::swap(&mut scratch.cur_touched, &mut scratch.next_touched);
        scratch.cur_touched.sort_unstable();
    }

    // Return compact unmaterialized destination chains so cross-job dedup runs
    // BEFORE `materialize_raw_candidate`.
    let scale_bps = (k_sweep_scale * 10_000.0).round() as u32;
    let mut out = Vec::with_capacity(scratch.dest_labels.len());
    for &label_idx in &scratch.dest_labels {
        let l = scratch.nodes[label_idx as usize];
        if is_doomed_dest_label(
            &scratch.dest_frontier,
            config.retain_direct_and_one_transfer,
            l.dep_sched_sec,
            l.arr_sec,
            l.transfers,
            slack_sec,
        ) {
            continue;
        }
        if let Some(raw) =
            extract_raw_dest_candidate(&scratch.nodes, label_idx, use_rt, scale_bps, k_sweep_scale)
        {
            out.push(raw);
        }
    }
    out
}

fn cmp_transit_key(a: &TransitRunKey, b: &TransitRunKey) -> std::cmp::Ordering {
    a.operator_uid()
        .as_str()
        .cmp(b.operator_uid().as_str())
        .then_with(|| a.journey_uid().as_str().cmp(b.journey_uid().as_str()))
        .then_with(|| a.board_stop().as_str().cmp(b.board_stop().as_str()))
        .then_with(|| a.alight_stop().as_str().cmp(b.alight_stop().as_str()))
        .then_with(|| a.sched_dep().get().cmp(&b.sched_dep().get()))
}

fn cmp_transit_keys(a: &[TransitRunKey], b: &[TransitRunKey]) -> std::cmp::Ordering {
    for (ka, kb) in a.iter().zip(b.iter()) {
        let ord = cmp_transit_key(ka, kb);
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    a.len().cmp(&b.len())
}

/// Deduplicates candidate itineraries across K-sweep profiles and static-vs-RT
/// passes strictly on `Vec<TransitRunKey>`.
///
/// Rule (plan §5.2 item 2): keep a `static_pass` entry ONLY when NO RT
/// counterpart shares the exact same `Vec<TransitRunKey>`.
pub fn deduplicate_candidates(candidates: Vec<CandidateItinerary>) -> Vec<CandidateItinerary> {
    let mut by_key: HashMap<Vec<TransitRunKey>, CandidateItinerary> = HashMap::new();
    for cand in candidates {
        match by_key.get(&cand.transit_keys) {
            None => {
                by_key.insert(cand.transit_keys.clone(), cand);
            }
            Some(existing) => {
                let replace = match (existing.from_static_pass, cand.from_static_pass) {
                    // RT ALWAYS replaces static counterpart with same transit sequence.
                    (true, false) => true,
                    // Never let static overwrite an RT entry.
                    (false, true) => false,
                    // Both same kind: prefer earlier arrival, then fewer transfers,
                    // then lower risk bound, then lower K-sweep scale (deterministic tie-break).
                    _ => {
                        (
                            cand.eff_arr_sec(),
                            cand.transfers,
                            cand.risk_upper_bound,
                            cand.k_sweep_scale_bps,
                        ) < (
                            existing.eff_arr_sec(),
                            existing.transfers,
                            existing.risk_upper_bound,
                            existing.k_sweep_scale_bps,
                        )
                    }
                };
                if replace {
                    by_key.insert(cand.transit_keys.clone(), cand);
                }
            }
        }
    }
    let mut out: Vec<CandidateItinerary> = by_key.into_values().collect();
    out.sort_by(|a, b| {
        (
            a.dep_sched.get(),
            a.arr_sched.get(),
            a.transfers,
            a.risk_upper_bound,
        )
            .cmp(&(
                b.dep_sched.get(),
                b.arr_sched.get(),
                b.transfers,
                b.risk_upper_bound,
            ))
            .then_with(|| cmp_transit_keys(&a.transit_keys, &b.transit_keys))
    });
    out
}

const SPACED_FV_CATEGORIES: &[&str] = &["ICE", "IC", "EC", "ECE", "RJ", "RJX", "TGV", "NJ", "EN"];

/// Formats a train/line short name with its service category using canonical DB spacing:
/// - Pure digits + non-empty `cat` (`"000695"`, `"ICE"`) -> `"ICE 695"`.
/// - Unspaced Fernverkehr `<CAT><digits>` (`"ICE1651"`, `"ICE"`, or `"IC0087"`, `"IC"`) ->
///   `"ICE 1651"`, `"IC 87"`.
/// - Preserves private/regional forms such as `"FLX30"`, `"RE1"`, `"RB16"`, `"S3"`.
#[must_use]
pub fn format_display_train_label(raw_short: &str, train_cat: &str) -> String {
    let raw = raw_short.trim();
    let cat = train_cat.trim();
    if !raw.is_empty() && !cat.is_empty() && raw.bytes().all(|b| b.is_ascii_digit()) {
        let trimmed = raw.trim_start_matches('0');
        let num = if trimmed.is_empty() { "0" } else { trimmed };
        return format!("{cat} {num}");
    }
    if !raw.is_empty() {
        for &fv in SPACED_FV_CATEGORIES {
            let matches_cat = cat.is_empty()
                || cat.eq_ignore_ascii_case(fv)
                || matches!(cat.to_ascii_uppercase().as_str(), "FV" | "HS" | "IC");
            if matches_cat
                && raw.len() > fv.len()
                && raw
                    .get(..fv.len())
                    .is_some_and(|p| p.eq_ignore_ascii_case(fv))
                && let Some(rest) = raw.get(fv.len()..)
                && rest.bytes().all(|b| b.is_ascii_digit())
            {
                let trimmed = rest.trim_start_matches('0');
                let num = if trimmed.is_empty() { "0" } else { trimmed };
                return format!("{fv} {num}");
            }
        }
    }
    raw.to_string()
}

#[inline]
fn format_display_route_label(raw_short: &str, train_cat: &str) -> String {
    format_display_train_label(raw_short, train_cat)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct DisplayLegKey {
    route_label: String,
    service_class: String,
    board_cluster: String,
    alight_cluster: String,
    sched_dep: i64,
    sched_arr: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct DisplaySignature {
    dep_sched: i64,
    arr_sched: i64,
    legs: Vec<DisplayLegKey>,
}

#[inline]
fn canonical_display_route_key(raw_short: &str, train_cat: &str) -> String {
    format_display_route_label(raw_short, train_cat)
        .chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(char::to_uppercase)
        .collect()
}

fn display_signature<T: TimetableView>(
    view: &T,
    cand: &CandidateItinerary,
) -> Option<DisplaySignature> {
    if cand.legs.is_empty() {
        return None;
    }
    let legs = cand
        .legs
        .iter()
        .map(|l| {
            let effective_label = view
                .display_train_label(l.trip_idx)
                .unwrap_or_else(|| format_display_route_label(&l.line_name, &l.service_class));
            DisplayLegKey {
                route_label: canonical_display_route_key(&effective_label, &l.service_class),
                service_class: l.service_class.trim().to_ascii_uppercase(),
                board_cluster: view
                    .cluster_of_stop(l.board_stop_idx)
                    .map(ToString::to_string)
                    .unwrap_or_else(|| l.board_stop.to_string()),
                alight_cluster: view
                    .cluster_of_stop(l.alight_stop_idx)
                    .map(ToString::to_string)
                    .unwrap_or_else(|| l.alight_stop.to_string()),
                sched_dep: l.sched_dep.get(),
                sched_arr: l.sched_arr.get(),
            }
        })
        .collect();
    Some(DisplaySignature {
        dep_sched: cand.dep_sched.get(),
        arr_sched: cand.arr_sched.get(),
        legs,
    })
}

fn display_candidate_rank<T: TimetableView, F: ForecastSource>(
    view: &T,
    cand: &CandidateItinerary,
    forecast: &F,
    fc_enabled: bool,
) -> (bool, bool, bool, bool, i64, u32, u8, i64, u32, bool) {
    let any_unavail = cand.legs.iter().any(|l| l.rt_state.is_unavailable());
    let has_full_fc = fc_enabled
        && cand.legs.iter().all(|l| {
            forecast
                .event_forecast(l.run_key.journey_uid(), l.alight_seq)
                .is_some()
        });
    let has_any_rt = cand
        .legs
        .iter()
        .any(|l| l.rt_dep.is_some() || l.rt_arr.is_some() || l.rt_state != RealtimeState::NoData);
    let total_walk: u32 = cand.legs.iter().map(|l| l.transfer_walk_before_sec).sum();
    let has_spaced_label = cand.legs.iter().any(|l| {
        view.display_train_label(l.trip_idx)
            .unwrap_or_else(|| format_display_route_label(&l.line_name, &l.service_class))
            .contains(' ')
    });
    (
        any_unavail,
        cand.from_static_pass,
        !has_full_fc,
        !has_any_rt,
        cand.eff_arr_sec(),
        total_walk,
        cand.transfers,
        cand.risk_upper_bound,
        cand.k_sweep_scale_bps,
        !has_spaced_label,
    )
}

/// Deduplicates display-identical candidates (e.g. coupled/dual-feed GTFS trips
/// sharing the same visible line, board/alight clusters, and scheduled times
/// while differing only in internal `trip_idx`/`journey_uid`).
fn deduplicate_display_candidates<T: TimetableView, F: ForecastSource>(
    view: &T,
    forecast: &F,
    candidates: Vec<CandidateItinerary>,
) -> Vec<CandidateItinerary> {
    let fc_enabled = forecast.meta().availability.is_available();
    let mut by_sig: HashMap<DisplaySignature, CandidateItinerary> = HashMap::new();
    let mut passthrough: Vec<CandidateItinerary> = Vec::new();
    for cand in candidates {
        let Some(sig) = display_signature(view, &cand) else {
            passthrough.push(cand);
            continue;
        };
        match by_sig.get(&sig) {
            None => {
                by_sig.insert(sig, cand);
            }
            Some(existing) => {
                let r_new = display_candidate_rank(view, &cand, forecast, fc_enabled);
                let r_old = display_candidate_rank(view, existing, forecast, fc_enabled);
                let replace = r_new < r_old
                    || (r_new == r_old
                        && cmp_transit_keys(&cand.transit_keys, &existing.transit_keys)
                            == std::cmp::Ordering::Less);
                if replace {
                    by_sig.insert(sig, cand);
                }
            }
        }
    }
    let mut out: Vec<CandidateItinerary> = by_sig.into_values().chain(passthrough).collect();
    sort_candidates_deterministic(&mut out);
    out
}

fn sort_candidates_deterministic(out: &mut [CandidateItinerary]) {
    out.sort_by(|a, b| {
        (
            a.dep_sched.get(),
            a.arr_sched.get(),
            a.transfers,
            a.risk_upper_bound,
        )
            .cmp(&(
                b.dep_sched.get(),
                b.arr_sched.get(),
                b.transfers,
                b.risk_upper_bound,
            ))
            .then_with(|| cmp_transit_keys(&a.transit_keys, &b.transit_keys))
    });
}

/// Prunes overshoot-and-backtrack candidates where:
/// - a non-final leg (`i < legs.len() - 1`) passes strictly through the destination
///   cluster with `drop_off` allowed and not selectively skipped/unavailable in live RT;
/// - a non-initial leg (`i > 0`) passes strictly through the origin cluster with
///   `pickup` allowed and not selectively skipped/unavailable in live RT (e.g.
///   `Schifferstadt -> Speyer -> S3 (calling at Schifferstadt) -> Mannheim`); or
/// - a later leg (`i > 1`) passes strictly through an earlier transfer hub cluster
///   (`j < i - 1`) with `pickup` allowed, not skipped/unavailable in live RT, and
///   departing late enough that the traveler could have transferred directly there.
#[allow(clippy::too_many_arguments)]
fn prune_overshoot_backtrack<T: TimetableView>(
    view: &T,
    is_origin_stop: &[bool],
    origin_cluster: &rtr_core::ClusterId,
    is_dest_stop: &[bool],
    dest_cluster: &rtr_core::ClusterId,
    walk_pace: WalkPace,
    mut candidates: Vec<CandidateItinerary>,
) -> Vec<CandidateItinerary> {
    candidates.retain(|cand| {
        if cand.legs.len() <= 1 {
            return true;
        }
        let non_final_len = cand.legs.len() - 1;
        // Precompute each leg's alighting cluster for earlier-hub pass-through checks.
        let alight_clusters: Vec<Option<&rtr_core::ClusterId>> = cand
            .legs
            .iter()
            .map(|l| view.cluster_of_stop(l.alight_stop_idx))
            .collect();

        for (li, l) in cand.legs.iter().enumerate() {
            let check_dest = li < non_final_len;
            let check_origin = li > 0;
            let check_earlier_hubs = li > 1;
            if !check_dest && !check_origin && !check_earlier_hubs {
                continue;
            }
            let trip_unavail = view.trip_state(l.trip_idx).is_unavailable();
            let trip_has_rt = view.has_trip_rt(l.trip_idx);
            let leg_state_unavail = l.rt_state.is_unavailable();
            let mut has_backtrack = false;
            view.with_trip_stop_times(l.trip_idx, |sts| {
                let mut bp_opt: Option<usize> = None;
                let mut leg_viable = !trip_unavail && !leg_state_unavail;
                let (scan_start, scan_end) = match (l.board_pos, l.alight_pos) {
                    (Some(bp), Some(ap))
                        if (bp as usize) < (ap as usize) && (ap as usize) < sts.len() =>
                    {
                        let bp_u = bp as usize;
                        bp_opt = Some(bp_u);
                        if leg_viable
                            && trip_has_rt
                            && view.trip_stop_rt(l.trip_idx, bp_u).is_unavailable()
                        {
                            leg_viable = false;
                        }
                        (bp_u + 1, ap as usize)
                    }
                    _ => (0, sts.len()),
                };
                for pos in scan_start..scan_end {
                    let Some(st) = sts.get(pos) else {
                        continue;
                    };
                    if bp_opt.is_none() {
                        if st.stop == l.board_stop_idx
                            && st.seq == l.board_seq
                            && st.sched_dep == l.sched_dep
                        {
                            bp_opt = Some(pos);
                            if leg_viable
                                && trip_has_rt
                                && view.trip_stop_rt(l.trip_idx, pos).is_unavailable()
                            {
                                leg_viable = false;
                            }
                        }
                        continue;
                    }
                    if st.stop == l.alight_stop_idx
                        && st.seq == l.alight_seq
                        && st.sched_arr == l.sched_arr
                    {
                        break;
                    }

                    let st_cluster = view.cluster_of_stop(st.stop);
                    let matches_dest = check_dest
                        && st.drop_off
                        && (is_dest_stop_at(is_dest_stop, st.stop)
                            || st_cluster == Some(dest_cluster));
                    let matches_origin = check_origin
                        && st.pickup
                        && (is_dest_stop_at(is_origin_stop, st.stop)
                            || st_cluster == Some(origin_cluster));
                    let matching_earlier_hub = if check_earlier_hubs && st.pickup {
                        let hub_match = |j: usize| -> bool {
                            let Some(prev_leg) = cand.legs.get(j) else {
                                return false;
                            };
                            if st.stop == prev_leg.alight_stop_idx {
                                return true;
                            }
                            matches!(
                                (st_cluster, alight_clusters.get(j).copied().flatten()),
                                (Some(a), Some(b)) if a == b
                            )
                        };
                        (0..(li - 1)).find(|&j| hub_match(j))
                    } else {
                        None
                    };
                    if !matches_dest && !matches_origin && matching_earlier_hub.is_none() {
                        continue;
                    }

                    let stop_rt = if trip_has_rt {
                        view.trip_stop_rt(l.trip_idx, pos)
                    } else {
                        crate::timetable_view::ViewStopRt::NO_DATA
                    };
                    if leg_viable && trip_has_rt && stop_rt.is_unavailable() {
                        continue;
                    }
                    if matches_dest || matches_origin {
                        has_backtrack = true;
                        break;
                    }
                    if let Some(j) = matching_earlier_hub
                        && let Some(prev_leg) = cand.legs.get(j)
                    {
                        let min_tx = scale_intermediate_transfer_sec(
                            view.base_transfer_sec(prev_leg.alight_stop_idx, st.stop),
                            walk_pace,
                            1.0,
                        );
                        let st_eff_dep = if trip_has_rt && !stop_rt.is_unavailable() {
                            stop_rt
                                .rt_dep(st.sched_dep)
                                .map_or(st.sched_dep.get(), RtEpoch::get)
                        } else {
                            st.sched_dep.get()
                        };
                        let eff_ok =
                            st_eff_dep >= prev_leg.eff_arr_sec().saturating_add(i64::from(min_tx));
                        let sched_ok = !cand.from_static_pass
                            || st.sched_dep.get()
                                >= prev_leg.sched_arr.get().saturating_add(i64::from(min_tx));
                        if eff_ok && sched_ok {
                            has_backtrack = true;
                            break;
                        }
                    }
                }
            });
            if has_backtrack {
                return false;
            }
        }
        true
    });
    candidates
}

/// Prunes same-train bypass detours where a traveler exits a viable leg `l_i`
/// early only to board a bypass leg `l_{i+1}` reaching a stop/cluster that
/// `l_i` itself still serves strictly later (with `drop_off` allowed and not
/// skipped/unavailable in live RT) at an equal-or-earlier arrival time:
/// - **Final-leg bypass** (`i == legs.len() - 2`): `l_i` reaches `dest_cluster`
///   at `st_eff_arr <= l_{i+1}.eff_arr_sec()`.
/// - **Mid-leg bypass** (`i < legs.len() - 2`): `l_i` reaches `l_{i+2}`'s boarding
///   cluster at `st_eff_arr <= l_{i+1}.eff_arr_sec()` with a feasible paced transfer
///   buffer `buf_stay >= 0 && buf_stay >= buf_bypass` (and matching `sched` checks
///   on `from_static_pass`).
fn prune_same_train_bypass<T: TimetableView>(
    view: &T,
    is_dest_stop: &[bool],
    dest_cluster: &rtr_core::ClusterId,
    walk_pace: WalkPace,
    mut candidates: Vec<CandidateItinerary>,
) -> Vec<CandidateItinerary> {
    candidates.retain(|cand| {
        if cand.legs.len() < 2 {
            return true;
        }
        let n_legs = cand.legs.len();
        for i in 0..(n_legs - 1) {
            let (Some(l_i), Some(l_next)) = (cand.legs.get(i), cand.legs.get(i + 1)) else {
                continue;
            };
            // Never prune stay-seated continuations or detours around a broken/canceled leg.
            if l_next.is_stay_seated_from_prev
                || l_i.rt_state.is_unavailable()
                || view.trip_state(l_i.trip_idx).is_unavailable()
            {
                continue;
            }
            let l_onward = cand.legs.get(i + 2);
            if l_onward.is_some_and(|lo| lo.is_stay_seated_from_prev) {
                continue;
            }
            let target_cluster = match l_onward {
                None => Some(dest_cluster),
                Some(lo) => view.cluster_of_stop(lo.board_stop_idx),
            };
            let trip_has_rt = view.has_trip_rt(l_i.trip_idx);
            let buf_bypass = l_onward.map_or(0, |lo| leg_transfer_buf_sec(l_next, lo, walk_pace));
            let next_eff_arr = l_next.eff_arr_sec();
            let next_sched_arr = l_next.sched_arr.get();

            let mut has_bypass = false;
            view.with_trip_stop_times(l_i.trip_idx, |sts| {
                let (mut past_alight, scan_start) = match l_i.alight_pos {
                    Some(ap) if (ap as usize) < sts.len() => (true, ap as usize + 1),
                    _ => (false, 0),
                };
                for pos in scan_start..sts.len() {
                    let Some(st) = sts.get(pos) else {
                        continue;
                    };
                    if !past_alight {
                        if st.stop == l_i.alight_stop_idx
                            && st.seq == l_i.alight_seq
                            && st.sched_arr == l_i.sched_arr
                        {
                            past_alight = true;
                        }
                        continue;
                    }
                    if !st.drop_off {
                        continue;
                    }
                    let st_cluster = view.cluster_of_stop(st.stop);
                    let matches_target = match l_onward {
                        None => {
                            is_dest_stop_at(is_dest_stop, st.stop)
                                || st_cluster == Some(dest_cluster)
                        }
                        Some(lo) => {
                            st.stop == lo.board_stop_idx
                                || matches!((st_cluster, target_cluster), (Some(a), Some(b)) if a == b)
                        }
                    };
                    if !matches_target {
                        continue;
                    }
                    let stop_rt = if trip_has_rt {
                        view.trip_stop_rt(l_i.trip_idx, pos)
                    } else {
                        crate::timetable_view::ViewStopRt::NO_DATA
                    };
                    if trip_has_rt && stop_rt.is_unavailable() {
                        continue;
                    }
                    let st_eff_arr = if trip_has_rt && !stop_rt.is_unavailable() {
                        stop_rt
                            .rt_arr(st.sched_arr)
                            .map_or(st.sched_arr.get(), RtEpoch::get)
                    } else {
                        st.sched_arr.get()
                    };
                    let impossible_missed_bypass = cand.from_static_pass
                        && l_i.eff_arr_sec() > l_next.eff_dep_sec()
                        && st.sched_arr.get() <= next_sched_arr;
                    if st_eff_arr > next_eff_arr && !impossible_missed_bypass {
                        continue;
                    }
                    if cand.from_static_pass && st.sched_arr.get() > next_sched_arr {
                        continue;
                    }
                    if let Some(lo) = l_onward {
                        let min_tx = scale_intermediate_transfer_sec(
                            view.base_transfer_sec(st.stop, lo.board_stop_idx),
                            walk_pace,
                            1.0,
                        );
                        let buf_stay = lo
                            .eff_dep_sec()
                            .saturating_sub(st_eff_arr)
                            .saturating_sub(i64::from(min_tx));
                        if buf_stay < 0 || buf_stay < buf_bypass {
                            continue;
                        }
                        if cand.from_static_pass {
                            let sched_buf_stay = lo
                                .sched_dep
                                .get()
                                .saturating_sub(st.sched_arr.get())
                                .saturating_sub(i64::from(min_tx));
                            if sched_buf_stay < 0 {
                                continue;
                            }
                        }
                    }
                    has_bypass = true;
                    break;
                }
            });
            if has_bypass {
                return false;
            }
            // Symmetric backward bypass: drop feeder `l_i` (e.g. `S3 Hamburg Hbf -> Harburg`)
            // when `l_next` (e.g. `ICE 1079 Harburg -> Stuttgart`) already picked up at `l_i`'s
            // boarding cluster at or after `l_i`'s departure without worsening the transfer buffer.
            if !l_next.rt_state.is_unavailable() && !view.trip_state(l_next.trip_idx).is_unavailable()
            {
                let l_prev = i.checked_sub(1).and_then(|pi| cand.legs.get(pi));
                if l_prev.is_none_or(|_| !l_i.is_stay_seated_from_prev) {
                    let board_target_cluster = view.cluster_of_stop(l_i.board_stop_idx);
                    let next_has_rt = view.has_trip_rt(l_next.trip_idx);
                    let buf_orig = l_prev.map_or(0, |lp| leg_transfer_buf_sec(lp, l_i, walk_pace));
                    let i_eff_dep = l_i.eff_dep_sec();
                    let i_sched_dep = l_i.sched_dep.get();
                    let mut has_back_bypass = false;
                    view.with_trip_stop_times(l_next.trip_idx, |sts| {
                        for pos in 0..sts.len() {
                            let Some(st) = sts.get(pos) else {
                                continue;
                            };
                            if st.stop == l_next.board_stop_idx
                                && st.seq == l_next.board_seq
                                && st.sched_dep == l_next.sched_dep
                            {
                                break;
                            }
                            if !st.pickup {
                                continue;
                            }
                            let st_cluster = view.cluster_of_stop(st.stop);
                            let matches_board = st.stop == l_i.board_stop_idx
                                || matches!(
                                    (st_cluster, board_target_cluster),
                                    (Some(a), Some(b)) if a == b
                                );
                            if !matches_board {
                                continue;
                            }
                            let stop_rt = if next_has_rt {
                                view.trip_stop_rt(l_next.trip_idx, pos)
                            } else {
                                crate::timetable_view::ViewStopRt::NO_DATA
                            };
                            if next_has_rt && stop_rt.is_unavailable() {
                                continue;
                            }
                            let st_eff_dep = if next_has_rt && !stop_rt.is_unavailable() {
                                stop_rt
                                    .rt_dep(st.sched_dep)
                                    .map_or(st.sched_dep.get(), RtEpoch::get)
                            } else {
                                st.sched_dep.get()
                            };
                            if st_eff_dep < i_eff_dep {
                                continue;
                            }
                            if cand.from_static_pass && st.sched_dep.get() < i_sched_dep {
                                continue;
                            }
                            if let Some(lp) = l_prev {
                                let min_tx = scale_intermediate_transfer_sec(
                                    view.base_transfer_sec(lp.alight_stop_idx, st.stop),
                                    walk_pace,
                                    1.0,
                                );
                                let buf_direct = st_eff_dep
                                    .saturating_sub(lp.eff_arr_sec())
                                    .saturating_sub(i64::from(min_tx));
                                if buf_direct < 0 || buf_direct < buf_orig {
                                    continue;
                                }
                                if cand.from_static_pass {
                                    let sched_buf_direct = st
                                        .sched_dep
                                        .get()
                                        .saturating_sub(lp.sched_arr.get())
                                        .saturating_sub(i64::from(min_tx));
                                    if sched_buf_direct < 0 {
                                        continue;
                                    }
                                }
                            }
                            has_back_bypass = true;
                            break;
                        }
                    });
                    if has_back_bypass {
                        return false;
                    }
                }
            }
        }
        true
    });
    candidates
}

#[inline]
fn real_eff_arr_sec(cand: &CandidateItinerary) -> i64 {
    cand.legs
        .last()
        .map_or_else(|| cand.eff_arr_sec(), CandidateTransitLeg::eff_arr_sec)
}

#[inline]
fn leg_transfer_buf_sec(
    prev: &CandidateTransitLeg,
    next: &CandidateTransitLeg,
    walk_pace: WalkPace,
) -> i64 {
    if next.is_stay_seated_from_prev {
        return i64::MAX;
    }
    let paced_walk = if next.base_transfer_walk_before_sec > 0 {
        scale_intermediate_transfer_sec(next.base_transfer_walk_before_sec, walk_pace, 1.0)
    } else {
        next.transfer_walk_before_sec
    };
    next.eff_dep_sec()
        .saturating_sub(prev.eff_arr_sec())
        .saturating_sub(i64::from(paced_walk))
}

#[inline]
fn same_logical_trip(a: &CandidateTransitLeg, b: &CandidateTransitLeg) -> bool {
    a.trip_idx == b.trip_idx
        || (a.run_key.operator_uid() == b.run_key.operator_uid()
            && a.run_key.journey_uid() == b.run_key.journey_uid())
}

#[inline]
fn min_transfer_buf_sec(cand: &CandidateItinerary, walk_pace: WalkPace) -> i64 {
    let mut min_buf = i64::MAX;
    for pair in cand.legs.windows(2) {
        if let (Some(prev), Some(next)) = (pair.first(), pair.get(1)) {
            min_buf = min_buf.min(leg_transfer_buf_sec(prev, next, walk_pace));
        }
    }
    min_buf
}

#[inline]
fn total_transfer_walk_sec(cand: &CandidateItinerary, walk_pace: WalkPace) -> u32 {
    cand.legs
        .iter()
        .skip(1)
        .filter(|l| !l.is_stay_seated_from_prev)
        .map(|l| {
            if l.base_transfer_walk_before_sec > 0 {
                scale_intermediate_transfer_sec(l.base_transfer_walk_before_sec, walk_pace, 1.0)
            } else {
                l.transfer_walk_before_sec
            }
        })
        .sum()
}

#[inline]
fn leg_subsumes(a: &CandidateTransitLeg, b: &CandidateTransitLeg) -> bool {
    if a.run_key == b.run_key {
        return true;
    }
    same_logical_trip(a, b) && a.board_seq <= b.board_seq && a.alight_seq >= b.alight_seq
}

fn shortcut_dominates(
    a: &CandidateItinerary,
    b: &CandidateItinerary,
    walk_pace: WalkPace,
    matched_buf: &mut Vec<usize>,
) -> bool {
    let a_len = a.legs.len();
    let b_len = b.legs.len();
    if a_len == 0 || a_len > b_len {
        return false;
    }
    if a.from_static_pass && !b.from_static_pass {
        return false;
    }
    if real_eff_arr_sec(a) > real_eff_arr_sec(b) {
        return false;
    }
    if !b.from_static_pass && a.eff_arr_sec() > b.eff_arr_sec() {
        return false;
    }

    if a_len == b_len {
        if a.dep_sched != b.dep_sched || a.arr_sched != b.arr_sched {
            return false;
        }
        let a_unavail = a.legs.iter().any(|l| l.rt_state.is_unavailable());
        let b_unavail = b.legs.iter().any(|l| l.rt_state.is_unavailable());
        if a_unavail && !b_unavail {
            return false;
        }
        for (al, bl) in a.legs.iter().zip(b.legs.iter()) {
            if !same_logical_trip(al, bl) {
                return false;
            }
            if al.rt_state.is_unavailable() && !bl.rt_state.is_unavailable() {
                return false;
            }
        }
        if a.transfers > b.transfers {
            return false;
        }
        if !b_unavail {
            let a_rank = (
                std::cmp::Reverse(min_transfer_buf_sec(a, walk_pace)),
                total_transfer_walk_sec(a, walk_pace),
                a.risk_upper_bound,
                a.origin_access_sec.saturating_add(a.dest_access_sec),
            );
            let b_rank = (
                std::cmp::Reverse(min_transfer_buf_sec(b, walk_pace)),
                total_transfer_walk_sec(b, walk_pace),
                b.risk_upper_bound,
                b.origin_access_sec.saturating_add(b.dest_access_sec),
            );
            if a_rank > b_rank {
                return false;
            }
        }
        return true;
    }

    if a.dep_sched < b.dep_sched || a.arr_sched > b.arr_sched {
        return false;
    }
    if a.risk_upper_bound > b.risk_upper_bound {
        return false;
    }

    matched_buf.clear();
    let mut b_pos = 0usize;
    for a_leg in &a.legs {
        let mut found = None;
        while let Some(b_leg) = b.legs.get(b_pos) {
            if leg_subsumes(a_leg, b_leg) {
                found = Some(b_pos);
                b_pos += 1;
                break;
            }
            b_pos += 1;
        }
        let Some(idx) = found else {
            return false;
        };
        if a_leg.rt_state.is_unavailable()
            && b.legs
                .get(idx)
                .is_some_and(|bl| !bl.rt_state.is_unavailable())
        {
            return false;
        }
        matched_buf.push(idx);
    }

    for k in 0..(a_len - 1) {
        let Some(&m_left) = matched_buf.get(k) else {
            return false;
        };
        let Some(&m_right) = matched_buf.get(k + 1) else {
            return false;
        };
        if m_right <= m_left + 1 {
            continue;
        }
        let (Some(a_prev), Some(a_next), Some(b_next)) =
            (a.legs.get(k), a.legs.get(k + 1), b.legs.get(m_right))
        else {
            return false;
        };
        if a_next.rt_state.is_unavailable() && b_next.rt_state.is_unavailable() {
            continue;
        }
        let has_unavail_intermediate = b.legs[(m_left + 1)..m_right]
            .iter()
            .any(|l| l.rt_state.is_unavailable());
        if has_unavail_intermediate && !a_next.rt_state.is_unavailable() {
            continue;
        }
        let buf_a = leg_transfer_buf_sec(a_prev, a_next, walk_pace);
        let mut min_buf_b = i64::MAX;
        for j in m_left..m_right {
            if let (Some(bp), Some(bn)) = (b.legs.get(j), b.legs.get(j + 1)) {
                min_buf_b = min_buf_b.min(leg_transfer_buf_sec(bp, bn, walk_pace));
            }
        }
        if buf_a < min_buf_b {
            return false;
        }
    }

    true
}

/// Reconstructs and collapses self-shortcuts when wide-window RAPTOR omitted the direct
/// shortcut `X -> Y` (e.g. due to per-stop skyline / `eligible_buf` limits) and only
/// emitted `X -> Z -> Y` with redundant intermediate leg(s) `(i+1..j)`.
fn collapse_self_shortcuts<T: TimetableView, F: ForecastSource>(
    view: &T,
    forecast: &F,
    origin_cluster: &rtr_core::ClusterId,
    walk_pace: WalkPace,
    candidates: Vec<CandidateItinerary>,
) -> Vec<CandidateItinerary> {
    if !candidates.iter().any(|c| c.legs.len() >= 3) {
        return candidates;
    }
    let mut origin_clusters: std::collections::HashSet<&rtr_core::ClusterId> =
        std::collections::HashSet::new();
    origin_clusters.insert(origin_cluster);
    let origin_access = view.cluster_access_stops(origin_cluster);
    for oa in &origin_access {
        if let Some(cid) = view.cluster_of_stop(oa.stop) {
            origin_clusters.insert(cid);
        }
    }
    let mut fc_cache = ForecastRiskCache::new(forecast, view.n_trips());
    let mut fp_buf: Vec<ViewFootpath> = Vec::new();
    let mut out = Vec::with_capacity(candidates.len());

    for mut cand in candidates {
        if cand.legs.len() < 3 {
            out.push(cand);
            continue;
        }
        let max_iters = cand.legs.len();
        for _ in 0..max_iters {
            let n_legs = cand.legs.len();
            if n_legs < 3 {
                break;
            }
            struct SplicePlan {
                i: usize,
                j: usize,
                new_x_alight_stop_idx: u32,
                new_x_alight_stop: StopId,
                new_x_alight_stop_name: String,
                new_x_alight_seq: u32,
                new_x_sched_arr: SchedEpoch,
                new_x_rt_arr: Option<RtEpoch>,
                new_x_arr_delay_sec: Option<i32>,
                new_x_rt_state: RealtimeState,
                new_x_track_changed: bool,
                new_x_run_key: TransitRunKey,
                new_y_board_stop_idx: u32,
                new_y_board_stop: StopId,
                new_y_board_stop_name: String,
                new_y_board_seq: u32,
                new_y_sched_dep: SchedEpoch,
                new_y_rt_dep: Option<RtEpoch>,
                new_y_dep_delay_sec: Option<i32>,
                new_y_rt_state: RealtimeState,
                new_y_track_changed: bool,
                new_y_stay_seated: bool,
                new_y_walk_sec: u32,
                new_y_base_walk_sec: u32,
                new_y_is_user_override: bool,
                new_y_default_walk_sec: u32,
                new_y_transfer_is_same_platform: bool,
                new_y_transfer_is_same_island: bool,
                new_y_transfer_distance_m: Option<f64>,
                new_y_run_key: TransitRunKey,
                new_k_bps: u32,
                new_risk: i64,
                rank: (bool, usize, std::cmp::Reverse<i64>, u32, usize, usize),
            }

            let mut best_plan: Option<SplicePlan> = None;
            let k_scale = f64::from(cand.k_sweep_scale_bps) / 10_000.0;

            for i in 0..(n_legs - 2) {
                for j in (i + 2)..n_legs {
                    let (Some(x_leg), Some(y_leg)) = (cand.legs.get(i), cand.legs.get(j)) else {
                        continue;
                    };
                    if same_logical_trip(x_leg, y_leg) {
                        continue;
                    }
                    let mut min_buf_b = i64::MAX;
                    for k in i..j {
                        if let (Some(bp), Some(bn)) = (cand.legs.get(k), cand.legs.get(k + 1)) {
                            min_buf_b = min_buf_b.min(leg_transfer_buf_sec(bp, bn, walk_pace));
                        }
                    }
                    let has_unavail_intermediate = cand.legs[(i + 1)..j]
                        .iter()
                        .any(|l| l.rt_state.is_unavailable());

                    // Clusters visited prior to `x_leg`'s alighting (must not U-turn into them
                    // if choosing an earlier stop `xp < x_ap` along `x_leg`).
                    let mut forbidden_clusters: std::collections::HashSet<&rtr_core::ClusterId> =
                        origin_clusters.clone();
                    for prev_l in &cand.legs[..i] {
                        if let Some(c) = view.cluster_of_stop(prev_l.board_stop_idx) {
                            forbidden_clusters.insert(c);
                        }
                        if let Some(c) = view.cluster_of_stop(prev_l.alight_stop_idx) {
                            forbidden_clusters.insert(c);
                        }
                    }
                    if let Some(c) = view.cluster_of_stop(x_leg.board_stop_idx) {
                        forbidden_clusters.insert(c);
                    }

                    let mut x_stops: Vec<(usize, ViewStopTime)> = Vec::new();
                    let mut x_bp_opt: Option<usize> = None;
                    let mut x_ap_opt: Option<usize> = None;
                    view.with_trip_stop_times(x_leg.trip_idx, |sts| {
                        for pos in 0..sts.len() {
                            let Some(st) = sts.get(pos) else {
                                continue;
                            };
                            if x_bp_opt.is_none()
                                && st.stop == x_leg.board_stop_idx
                                && st.seq == x_leg.board_seq
                                && st.sched_dep == x_leg.sched_dep
                            {
                                x_bp_opt = Some(pos);
                                continue;
                            }
                            if x_bp_opt.is_some() {
                                if st.drop_off {
                                    x_stops.push((pos, st));
                                }
                                if st.stop == x_leg.alight_stop_idx
                                    && st.seq == x_leg.alight_seq
                                    && st.sched_arr == x_leg.sched_arr
                                {
                                    x_ap_opt = Some(pos);
                                    break;
                                }
                            }
                        }
                    });
                    let (Some(x_bp), Some(x_ap)) = (x_bp_opt, x_ap_opt) else {
                        continue;
                    };

                    let mut y_stops: Vec<(usize, ViewStopTime)> = Vec::new();
                    let mut y_ap_opt: Option<usize> = None;
                    view.with_trip_stop_times(y_leg.trip_idx, |sts| {
                        for pos in 0..sts.len() {
                            let Some(st) = sts.get(pos) else {
                                continue;
                            };
                            if st.stop == y_leg.alight_stop_idx
                                && st.seq == y_leg.alight_seq
                                && st.sched_arr == y_leg.sched_arr
                            {
                                y_ap_opt = Some(pos);
                                break;
                            }
                            if st.pickup {
                                y_stops.push((pos, st));
                            }
                        }
                    });
                    let Some(y_ap) = y_ap_opt else {
                        continue;
                    };
                    if x_stops.is_empty() || y_stops.is_empty() {
                        continue;
                    }

                    let x_trip_state = view.trip_state(x_leg.trip_idx);
                    let x_trip_unavail = x_trip_state.is_unavailable();
                    let x_has_rt = view.has_trip_rt(x_leg.trip_idx);
                    let x_board_rt = if x_has_rt {
                        view.trip_stop_rt(x_leg.trip_idx, x_bp)
                    } else {
                        crate::timetable_view::ViewStopRt::NO_DATA
                    };

                    let y_trip_state = view.trip_state(y_leg.trip_idx);
                    let y_trip_unavail = y_trip_state.is_unavailable();
                    let y_has_rt = view.has_trip_rt(y_leg.trip_idx);
                    let y_alight_rt = if y_has_rt {
                        view.trip_stop_rt(y_leg.trip_idx, y_ap)
                    } else {
                        crate::timetable_view::ViewStopRt::NO_DATA
                    };
                    let y_leg_unavail = y_leg.rt_state.is_unavailable();
                    let x_leg_unavail = x_leg.rt_state.is_unavailable();

                    let prefix_suffix_risk: i64 = cand
                        .legs
                        .iter()
                        .enumerate()
                        .filter(|&(idx, _)| idx < i || idx > j)
                        .map(|(_, l)| fc_cache.risk_score(view, l.trip_idx, l.alight_seq))
                        .sum();
                    let y_leg_risk = fc_cache.risk_score(view, y_leg.trip_idx, y_leg.alight_seq);

                    for &(xp, x_st) in &x_stops {
                        if xp < x_ap
                            && let Some(xc) = view.cluster_of_stop(x_st.stop)
                            && forbidden_clusters.contains(xc)
                        {
                            continue;
                        }
                        let x_rt = if x_has_rt {
                            view.trip_stop_rt(x_leg.trip_idx, xp)
                        } else {
                            crate::timetable_view::ViewStopRt::NO_DATA
                        };
                        let x_new_unavail =
                            x_trip_unavail || x_board_rt.is_unavailable() || x_rt.is_unavailable();
                        if !x_leg_unavail && x_new_unavail {
                            continue;
                        }
                        let x_arr_delay_sec = if x_has_rt && !x_rt.is_unavailable() {
                            x_rt.arr_delay_sec.or(x_rt.dep_delay_sec)
                        } else {
                            None
                        };
                        let x_rt_arr =
                            x_arr_delay_sec.and_then(|d| x_st.sched_arr.apply_delay_sec(d));
                        let x_arr_delay_sec = x_rt_arr.and(x_arr_delay_sec);
                        let x_eff_arr = x_rt_arr.map_or(x_st.sched_arr.get(), RtEpoch::get);
                        if x_st.sched_arr < x_leg.sched_dep || x_eff_arr < x_leg.eff_dep_sec() {
                            continue;
                        }

                        let x_leg_risk = fc_cache.risk_score(view, x_leg.trip_idx, x_st.seq);
                        let new_risk = prefix_suffix_risk
                            .saturating_add(x_leg_risk)
                            .saturating_add(y_leg_risk);
                        if new_risk > cand.risk_upper_bound {
                            continue;
                        }

                        view.fill_footpaths_from(x_st.stop, &mut fp_buf);

                        for &(yp, y_st) in &y_stops {
                            if xp < x_ap
                                && let Some(yc) = view.cluster_of_stop(y_st.stop)
                                && forbidden_clusters.contains(yc)
                            {
                                continue;
                            }
                            let is_stay_seated = x_st.stop == y_st.stop
                                && (view.stay_seated_next(x_leg.trip_idx) == Some(y_leg.trip_idx)
                                    || view
                                        .coupling_peers_at(x_leg.trip_idx, x_st.stop)
                                        .contains(&y_leg.trip_idx));
                            let base_walk = if is_stay_seated {
                                0
                            } else if x_st.stop == y_st.stop {
                                view.base_transfer_sec(x_st.stop, x_st.stop)
                            } else if let Some(fp) =
                                fp_buf.iter().find(|fp| fp.to_stop == y_st.stop)
                            {
                                fp.walk_sec
                            } else {
                                continue;
                            };

                            let y_rt = if y_has_rt {
                                view.trip_stop_rt(y_leg.trip_idx, yp)
                            } else {
                                crate::timetable_view::ViewStopRt::NO_DATA
                            };
                            let y_new_unavail = y_trip_unavail
                                || y_rt.is_unavailable()
                                || y_alight_rt.is_unavailable();
                            if !y_leg_unavail && y_new_unavail {
                                continue;
                            }
                            let y_dep_delay_sec = if y_has_rt && !y_rt.is_unavailable() {
                                y_rt.dep_delay_sec.or(y_rt.arr_delay_sec)
                            } else {
                                None
                            };
                            let y_rt_dep =
                                y_dep_delay_sec.and_then(|d| y_st.sched_dep.apply_delay_sec(d));
                            let y_dep_delay_sec = y_rt_dep.and(y_dep_delay_sec);
                            let y_eff_dep = y_rt_dep.map_or(y_st.sched_dep.get(), RtEpoch::get);
                            if y_st.sched_dep > y_leg.sched_arr || y_eff_dep > y_leg.eff_arr_sec() {
                                continue;
                            }

                            let walk_paced = if is_stay_seated {
                                0
                            } else {
                                scale_intermediate_transfer_sec(base_walk, walk_pace, 1.0)
                            };
                            let walk_k_scaled = if is_stay_seated {
                                0
                            } else {
                                scale_intermediate_transfer_sec(base_walk, walk_pace, k_scale)
                            };
                            let sched_gap =
                                y_st.sched_dep.get().saturating_sub(x_st.sched_arr.get());
                            let eff_gap = y_eff_dep.saturating_sub(x_eff_arr);
                            let min_req_walk = walk_k_scaled.min(walk_paced);
                            let buf_direct = if is_stay_seated {
                                i64::MAX
                            } else {
                                eff_gap.saturating_sub(i64::from(walk_paced))
                            };

                            if cand.from_static_pass {
                                if sched_gap < i64::from(min_req_walk) {
                                    continue;
                                }
                            } else if eff_gap < i64::from(min_req_walk) {
                                continue;
                            }

                            let matching_canceled_y = y_leg_unavail && y_new_unavail;
                            if !matching_canceled_y
                                && !has_unavail_intermediate
                                && buf_direct < min_buf_b
                            {
                                continue;
                            }
                            if matching_canceled_y && !cand.from_static_pass && buf_direct < 0 {
                                continue;
                            }

                            let Some(x_alight_sid) = view.stop_id(x_st.stop).cloned() else {
                                continue;
                            };
                            let Some(y_board_sid) = view.stop_id(y_st.stop).cloned() else {
                                continue;
                            };
                            let Ok(new_x_run_key) = TransitRunKey::try_new(
                                LegKind::Transit,
                                x_leg.run_key.operator_uid().clone(),
                                x_leg.run_key.journey_uid().clone(),
                                x_leg.board_stop.clone(),
                                x_alight_sid.clone(),
                                x_leg.sched_dep,
                            ) else {
                                continue;
                            };
                            let Ok(new_y_run_key) = TransitRunKey::try_new(
                                LegKind::Transit,
                                y_leg.run_key.operator_uid().clone(),
                                y_leg.run_key.journey_uid().clone(),
                                y_board_sid.clone(),
                                y_leg.alight_stop.clone(),
                                y_st.sched_dep,
                            ) else {
                                continue;
                            };

                            let new_x_rt_state = resolve_leg_rt_state(
                                x_board_rt.state,
                                x_rt.state,
                                x_leg.dep_delay_sec,
                                x_arr_delay_sec,
                            );
                            let new_y_rt_state = resolve_leg_rt_state(
                                y_rt.state,
                                y_alight_rt.state,
                                y_dep_delay_sec,
                                y_leg.arr_delay_sec,
                            );

                            let (new_y_walk_sec, new_k_bps) = if is_stay_seated {
                                (0, cand.k_sweep_scale_bps)
                            } else if walk_k_scaled > walk_paced
                                && (if cand.from_static_pass {
                                    sched_gap < i64::from(walk_k_scaled)
                                } else {
                                    eff_gap < i64::from(walk_k_scaled)
                                })
                            {
                                (walk_paced, 10_000)
                            } else {
                                (walk_k_scaled, cand.k_sweep_scale_bps)
                            };

                            let (new_y_is_user_override, new_y_default_walk_sec) =
                                if !is_stay_seated
                                    && base_walk > 0
                                    && view.user_override_transfer_sec(x_st.stop, y_st.stop)
                                        == Some(base_walk)
                                {
                                    (true, view.default_transfer_sec(x_st.stop, y_st.stop))
                                } else {
                                    (false, 0)
                                };

                            let (
                                new_y_transfer_is_same_platform,
                                new_y_transfer_is_same_island,
                                new_y_transfer_distance_m,
                            ) = if is_stay_seated {
                                (false, false, None)
                            } else {
                                compute_transfer_platform_info(
                                    view,
                                    x_leg.trip_idx,
                                    xp,
                                    x_st.stop,
                                    y_leg.trip_idx,
                                    yp,
                                    y_st.stop,
                                )
                            };
                            let removed_legs = j - i - 1;
                            let rank = (
                                x_new_unavail || y_new_unavail,
                                usize::MAX - removed_legs,
                                std::cmp::Reverse(buf_direct),
                                walk_paced,
                                xp,
                                yp,
                            );
                            if best_plan.as_ref().is_none_or(|b| rank < b.rank) {
                                best_plan = Some(SplicePlan {
                                    i,
                                    j,
                                    new_x_alight_stop_idx: x_st.stop,
                                    new_x_alight_stop: x_alight_sid,
                                    new_x_alight_stop_name: view.stop_name(x_st.stop).to_string(),
                                    new_x_alight_seq: x_st.seq,
                                    new_x_sched_arr: x_st.sched_arr,
                                    new_x_rt_arr: x_rt_arr,
                                    new_x_arr_delay_sec: x_arr_delay_sec,
                                    new_x_rt_state,
                                    new_x_track_changed: x_has_rt
                                        && (x_board_rt.track_changed || x_rt.track_changed),
                                    new_x_run_key,
                                    new_y_board_stop_idx: y_st.stop,
                                    new_y_board_stop: y_board_sid,
                                    new_y_board_stop_name: view.stop_name(y_st.stop).to_string(),
                                    new_y_board_seq: y_st.seq,
                                    new_y_sched_dep: y_st.sched_dep,
                                    new_y_rt_dep: y_rt_dep,
                                    new_y_dep_delay_sec: y_dep_delay_sec,
                                    new_y_rt_state,
                                    new_y_track_changed: y_has_rt
                                        && (y_rt.track_changed || y_alight_rt.track_changed),
                                    new_y_stay_seated: is_stay_seated,
                                    new_y_walk_sec,
                                    new_y_base_walk_sec: base_walk,
                                    new_y_is_user_override,
                                    new_y_default_walk_sec,
                                    new_y_transfer_is_same_platform,
                                    new_y_transfer_is_same_island,
                                    new_y_transfer_distance_m,
                                    new_y_run_key,
                                    new_k_bps,
                                    new_risk,
                                    rank,
                                });
                            }
                        }
                    }
                }
            }

            let Some(plan) = best_plan else {
                break;
            };
            if let Some(xl) = cand.legs.get_mut(plan.i) {
                xl.alight_stop_idx = plan.new_x_alight_stop_idx;
                xl.alight_stop = plan.new_x_alight_stop;
                xl.alight_stop_name = plan.new_x_alight_stop_name;
                xl.alight_seq = plan.new_x_alight_seq;
                xl.sched_arr = plan.new_x_sched_arr;
                xl.rt_arr = plan.new_x_rt_arr;
                xl.arr_delay_sec = plan.new_x_arr_delay_sec;
                xl.rt_state = plan.new_x_rt_state;
                xl.track_changed = plan.new_x_track_changed;
                xl.run_key = plan.new_x_run_key.clone();
            }
            if let Some(yl) = cand.legs.get_mut(plan.j) {
                yl.board_stop_idx = plan.new_y_board_stop_idx;
                yl.board_stop = plan.new_y_board_stop;
                yl.board_stop_name = plan.new_y_board_stop_name;
                yl.board_seq = plan.new_y_board_seq;
                yl.sched_dep = plan.new_y_sched_dep;
                yl.rt_dep = plan.new_y_rt_dep;
                yl.dep_delay_sec = plan.new_y_dep_delay_sec;
                yl.rt_state = plan.new_y_rt_state;
                yl.track_changed = plan.new_y_track_changed;
                yl.is_stay_seated_from_prev = plan.new_y_stay_seated;
                yl.transfer_walk_before_sec = plan.new_y_walk_sec;
                yl.base_transfer_walk_before_sec = plan.new_y_base_walk_sec;
                yl.is_user_override = plan.new_y_is_user_override;
                yl.default_transfer_walk_before_sec = plan.new_y_default_walk_sec;
                yl.transfer_is_same_platform = plan.new_y_transfer_is_same_platform;
                yl.transfer_is_same_island = plan.new_y_transfer_is_same_island;
                yl.transfer_distance_m = plan.new_y_transfer_distance_m;
                yl.run_key = plan.new_y_run_key.clone();
            }
            cand.legs.drain((plan.i + 1)..plan.j);
            cand.transit_keys = cand.legs.iter().map(|l| l.run_key.clone()).collect();
            cand.transfers = cand
                .legs
                .iter()
                .skip(1)
                .filter(|l| !l.is_stay_seated_from_prev)
                .count() as u8;
            cand.risk_upper_bound = plan.new_risk;
            cand.k_sweep_scale_bps = plan.new_k_bps;
        }
        out.push(cand);
    }
    out
}

/// Prunes redundant intermediate-hop / same-trip-shortcut variants where a shorter
/// (or equal-length same-trip-sequence) candidate `A` already connects the same
/// subsequence of trips without worse departure, arrival, availability, risk bound,
/// or transfer viability.
fn prune_redundant_shortcuts(
    mut candidates: Vec<CandidateItinerary>,
    walk_pace: WalkPace,
) -> Vec<CandidateItinerary> {
    if candidates.len() <= 1 {
        return candidates;
    }
    // Evaluate shorter leg-count candidates first so transitive shortcuts survive,
    // and among equal leg-count candidates rank viable, safer, higher-buffer ones first.
    candidates.sort_by(|a, b| {
        let a_unavail = a.legs.iter().any(|l| l.rt_state.is_unavailable());
        let b_unavail = b.legs.iter().any(|l| l.rt_state.is_unavailable());
        a.legs
            .len()
            .cmp(&b.legs.len())
            .then_with(|| a_unavail.cmp(&b_unavail))
            .then_with(|| a.from_static_pass.cmp(&b.from_static_pass))
            .then_with(|| real_eff_arr_sec(a).cmp(&real_eff_arr_sec(b)))
            .then_with(|| a.eff_arr_sec().cmp(&b.eff_arr_sec()))
            .then_with(|| a.dep_sched.get().cmp(&b.dep_sched.get()))
            .then_with(|| a.arr_sched.get().cmp(&b.arr_sched.get()))
            .then_with(|| a.transfers.cmp(&b.transfers))
            .then_with(|| {
                min_transfer_buf_sec(b, walk_pace).cmp(&min_transfer_buf_sec(a, walk_pace))
            })
            .then_with(|| {
                total_transfer_walk_sec(a, walk_pace).cmp(&total_transfer_walk_sec(b, walk_pace))
            })
            .then_with(|| a.risk_upper_bound.cmp(&b.risk_upper_bound))
            .then_with(|| cmp_transit_keys(&a.transit_keys, &b.transit_keys))
    });
    let mut kept: Vec<CandidateItinerary> = Vec::with_capacity(candidates.len());
    let mut matched_buf: Vec<usize> = Vec::new();
    for cand in candidates {
        let dominated = kept
            .iter()
            .take_while(|a| a.legs.len() <= cand.legs.len())
            .any(|a| shortcut_dominates(a, &cand, walk_pace, &mut matched_buf));
        if !dominated {
            kept.push(cand);
        }
    }
    sort_candidates_deterministic(&mut kept);
    kept
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CanceledLegSignature {
    journey_uid: JourneyUidV2,
    state_tag: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CanceledGroupKey {
    dep_sched: i64,
    arr_sched: i64,
    canceled_legs: Vec<CanceledLegSignature>,
}

fn canceled_candidate_rank<F: ForecastSource>(
    cand: &CandidateItinerary,
    forecast: &F,
    fc_enabled: bool,
) -> (u8, usize, bool, bool, bool, i64, u32, i64, u32) {
    let has_full_fc = fc_enabled
        && cand.legs.iter().all(|l| {
            forecast
                .event_forecast(l.run_key.journey_uid(), l.alight_seq)
                .is_some()
        });
    let has_any_rt = cand
        .legs
        .iter()
        .any(|l| l.rt_dep.is_some() || l.rt_arr.is_some() || l.rt_state != RealtimeState::NoData);
    let total_walk: u32 = cand.legs.iter().map(|l| l.transfer_walk_before_sec).sum();
    (
        cand.transfers,
        cand.legs.len(),
        cand.from_static_pass,
        !has_full_fc,
        !has_any_rt,
        cand.eff_arr_sec(),
        total_walk,
        cand.risk_upper_bound,
        cand.k_sweep_scale_bps,
    )
}

/// Deduplicates canceled itineraries sharing the same `(dep_sched, arr_sched)` and
/// the exact same canceled/skipped leg signature, retaining the simplest representative.
fn deduplicate_canceled_candidates<F: ForecastSource>(
    forecast: &F,
    candidates: Vec<CandidateItinerary>,
) -> Vec<CandidateItinerary> {
    let fc_enabled = forecast.meta().availability.is_available();
    let mut by_cancel: HashMap<CanceledGroupKey, CandidateItinerary> = HashMap::new();
    let mut out: Vec<CandidateItinerary> = Vec::with_capacity(candidates.len());
    for cand in candidates {
        let canceled_legs: Vec<CanceledLegSignature> = cand
            .legs
            .iter()
            .filter(|l| l.rt_state.is_unavailable())
            .map(|l| CanceledLegSignature {
                journey_uid: l.run_key.journey_uid().clone(),
                state_tag: match l.rt_state {
                    RealtimeState::Cancelled => 1,
                    RealtimeState::Skipped => 2,
                    _ => 3,
                },
            })
            .collect();
        if canceled_legs.is_empty() {
            out.push(cand);
            continue;
        }
        let key = CanceledGroupKey {
            dep_sched: cand.dep_sched.get(),
            arr_sched: cand.arr_sched.get(),
            canceled_legs,
        };
        match by_cancel.get(&key) {
            None => {
                by_cancel.insert(key, cand);
            }
            Some(existing) => {
                let r_new = canceled_candidate_rank(&cand, forecast, fc_enabled);
                let r_old = canceled_candidate_rank(existing, forecast, fc_enabled);
                let replace = r_new < r_old
                    || (r_new == r_old
                        && cmp_transit_keys(&cand.transit_keys, &existing.transit_keys)
                            == std::cmp::Ordering::Less);
                if replace {
                    by_cancel.insert(key, cand);
                }
            }
        }
    }
    out.extend(by_cancel.into_values());
    sort_candidates_deterministic(&mut out);
    out
}

/// Extracts a conservative canonical major-city prefix for non-adjacent
/// loopback detection (e.g. `"Frankfurt(Main)Hbf (tief)"` and
/// `"Frankfurt(M) Flughafen Fernbf"` both map to `"frankfurt"`).
/// Returns `None` for generic prefixes (`"Bad"`, `"Neu"`, `"Sankt"`, etc.) or
/// tokens shorter than 4 characters so distinct towns never collide.
fn canonical_major_city_key(raw: &str) -> Option<String> {
    let mut s = String::with_capacity(raw.len());
    let mut depth = 0usize;
    for ch in raw.chars() {
        match ch {
            '(' => {
                depth += 1;
                s.push(' ');
            }
            ')' => {
                depth = depth.saturating_sub(1);
                s.push(' ');
            }
            '-' | '/' | ',' => {
                if depth == 0 {
                    s.push(' ');
                }
            }
            _ => {
                if depth == 0 {
                    s.push(ch);
                }
            }
        }
    }
    let lowered = s.to_lowercase();
    let first = lowered.split_whitespace().next()?;
    let trimmed = first.trim_matches(|c: char| !c.is_alphanumeric());
    if trimmed.chars().count() < 4 {
        return None;
    }
    const GENERIC_PREFIXES: &[&str] = &[
        "bad", "sankt", "st", "neu", "alt", "groß", "gross", "klein", "ober", "unter", "nieder",
        "hohen", "kirch", "burg", "stein", "walde", "bahnhof", "hbf", "nord", "west", "ost", "süd",
        "sued", "mitte", "dorf", "markt", "feld", "berg", "haus", "halle",
    ];
    if GENERIC_PREFIXES.contains(&trimmed) {
        return None;
    }
    Some(trimmed.to_string())
}

fn haversine_m_local(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let r = 6_371_000.0f64;
    let dlat = (lat2 - lat1).to_radians();
    let dlon = (lon2 - lon1).to_radians();
    let a = (dlat / 2.0).sin().powi(2)
        + lat1.to_radians().cos() * lat2.to_radians().cos() * (dlon / 2.0).sin().powi(2);
    let c = 2.0 * a.sqrt().atan2((1.0 - a).max(0.0).sqrt());
    r * c
}

/// Returns `true` when an itinerary leaves a city station `a`, transfers at an
/// intermediate stop `mid` in a *different* city, and returns to another station
/// `b` in the same major city as `a` (e.g.
/// `Frankfurt Hbf (tief) -> Rüsselsheim -> Frankfurt(M) Flughafen -> München`),
/// with a clear geometric U-turn when coordinates are available.
fn candidate_has_non_adjacent_city_loopback<T: TimetableView>(
    view: &T,
    cand: &CandidateItinerary,
) -> bool {
    if cand.legs.len() < 2 {
        return false;
    }
    // Build ordered sequence of visited stops at leg boundaries:
    // `[leg0.board, leg0.alight, leg1.board, leg1.alight, ...]`, deduplicating consecutive equals.
    let mut seq: Vec<u32> = Vec::with_capacity(cand.legs.len() * 2);
    for l in &cand.legs {
        if seq.last().copied() != Some(l.board_stop_idx) {
            seq.push(l.board_stop_idx);
        }
        if seq.last().copied() != Some(l.alight_stop_idx) {
            seq.push(l.alight_stop_idx);
        }
    }
    if seq.len() < 3 {
        return false;
    }
    let cities: Vec<Option<String>> = seq
        .iter()
        .map(|&s| canonical_major_city_key(view.stop_name(s)))
        .collect();
    for i in 0..seq.len() {
        let Some(ref city_a) = cities[i] else {
            continue;
        };
        let mut saw_other_city = false;
        let mut mid_stop = seq[i];
        for j in (i + 1)..seq.len() {
            match cities[j].as_deref() {
                Some(c) if c == city_a.as_str() => {
                    if !saw_other_city {
                        continue;
                    }
                    // Found non-adjacent same-city revisit `seq[i] -> mid_stop -> seq[j]`.
                    let coords = (
                        view.stop_coords(seq[i]),
                        view.stop_coords(mid_stop),
                        view.stop_coords(seq[j]),
                    );
                    if let (Some((alat, alon)), Some((mlat, mlon)), Some((blat, blon))) = coords {
                        let d_am = haversine_m_local(alat, alon, mlat, mlon);
                        let d_mb = haversine_m_local(mlat, mlon, blat, blon);
                        let d_ab = haversine_m_local(alat, alon, blat, blon);
                        // Guard against homonymous distant cities (e.g. Frankfurt(Main) vs Frankfurt(Oder)).
                        if d_ab > 40_000.0 || d_am < 3_000.0 || d_mb < 3_000.0 {
                            continue;
                        }
                        let cos_lat = mlat.to_radians().cos();
                        let ux = (mlon - alon) * cos_lat;
                        let uy = mlat - alat;
                        let vx = (blon - mlon) * cos_lat;
                        let vy = blat - mlat;
                        let denom = (ux * ux + uy * uy).sqrt() * (vx * vx + vy * vy).sqrt();
                        let cos_turn = if denom > 1e-12 {
                            (ux * vx + uy * vy) / denom
                        } else {
                            1.0
                        };
                        if d_ab < d_am * 0.85 || cos_turn < -0.25 {
                            return true;
                        }
                    } else {
                        return true;
                    }
                }
                _ => {
                    if !saw_other_city {
                        mid_stop = seq[j];
                    }
                    saw_other_city = true;
                }
            }
        }
    }
    false
}

/// Drops non-adjacent same-city loopback detours (e.g.
/// `Frankfurt Hbf (tief) -> Rüsselsheim -> Frankfurt(M) Flughafen -> München`)
/// whenever at least one non-loopback candidate exists.
fn prune_city_loopback_detours<T: TimetableView>(
    view: &T,
    mut candidates: Vec<CandidateItinerary>,
) -> Vec<CandidateItinerary> {
    if candidates.len() <= 1 {
        return candidates;
    }
    let has_clean = candidates
        .iter()
        .any(|c| !candidate_has_non_adjacent_city_loopback(view, c));
    if has_clean {
        candidates.retain(|c| !candidate_has_non_adjacent_city_loopback(view, c));
    }
    candidates
}

fn is_temporally_valid_candidate(cand: &CandidateItinerary) -> bool {
    if cand.legs.is_empty() {
        return false;
    }
    let first_eff_dep = cand
        .legs
        .first()
        .map_or(0, CandidateTransitLeg::eff_dep_sec);
    let last_eff_arr = cand.legs.last().map_or(0, CandidateTransitLeg::eff_arr_sec);
    if last_eff_arr < first_eff_dep {
        return false;
    }
    let mut prev: Option<&CandidateTransitLeg> = None;
    for leg in &cand.legs {
        if leg.eff_arr_sec() < leg.eff_dep_sec() {
            return false;
        }
        if let Some(p) = prev {
            // Schedule-only fallback warnings must be schedule-ordered;
            // RT-pass candidates must be effectively ordered (`prev.eff_arr <= next.eff_dep`)
            // so delayed-earlier-catch transfers (`prev.sched_arr > next.sched_dep`, yet
            // `prev.eff_arr + walk <= next.eff_dep`) stay alive.
            if cand.from_static_pass {
                if p.sched_arr.get() > leg.sched_dep.get() {
                    return false;
                }
            } else if p.eff_arr_sec() > leg.eff_dep_sec() {
                return false;
            }
        }
        prev = Some(leg);
    }
    true
}

/// Runs full K-sweep + RT + static-fallback stochastic-safe RAPTOR discovery.
pub fn discover_candidates<T: TimetableView, F: ForecastSource>(
    view: &T,
    forecast: &F,
    req: &QueryRequest,
    config: &RaptorConfig,
) -> Result<Vec<CandidateItinerary>> {
    discover_candidates_with_corridor(view, forecast, req, config, None)
}

/// Like [`discover_candidates`], reusing a precomputed [`BackwardCorridorBound`]
/// when provided (e.g. from a generation-scoped LRU cache in `rtr-serve`).
pub fn discover_candidates_with_corridor<T: TimetableView, F: ForecastSource>(
    view: &T,
    forecast: &F,
    req: &QueryRequest,
    config: &RaptorConfig,
    precomputed_corridor: Option<&BackwardCorridorBound>,
) -> Result<Vec<CandidateItinerary>> {
    req.validate()?;
    let origin_access = view.cluster_access_stops(&req.origin);
    if origin_access.is_empty() {
        return Err(RoutingError::UnknownOriginCluster(req.origin.to_string()));
    }
    let dest_access = view.cluster_access_stops(&req.destination);
    if dest_access.is_empty() {
        return Err(RoutingError::UnknownDestinationCluster(
            req.destination.to_string(),
        ));
    }
    let dest_access_map: HashMap<u32, u32> =
        dest_access.iter().map(|a| (a.stop, a.access_sec)).collect();
    let mut is_origin_stop = vec![false; view.n_stops()];
    for oa in &origin_access {
        if let Some(slot) = is_origin_stop.get_mut(oa.stop as usize) {
            *slot = true;
        }
    }
    let mut is_dest_stop = vec![false; view.n_stops()];
    for da in &dest_access {
        if let Some(slot) = is_dest_stop.get_mut(da.stop as usize) {
            *slot = true;
        }
    }

    let owned_corridor = if config.enable_corridor_pruning && precomputed_corridor.is_none() {
        Some(compute_backward_corridor_bound(
            view,
            &req.destination,
            req.mode,
            config.corridor_config,
        ))
    } else {
        None
    };
    let corridor: Option<&BackwardCorridorBound> = if config.enable_corridor_pruning {
        precomputed_corridor.or(owned_corridor.as_ref())
    } else {
        None
    };

    let rt_scales: &[f64] = if config.k_sweep_scales.is_empty() {
        &[1.0]
    } else {
        &config.k_sweep_scales
    };
    let static_scales: &[f64] = &config.static_k_sweep_scales;
    let run_static = !static_scales.is_empty();

    let mut dest_route_max_pos = vec![u32::MAX; view.n_routes()];
    for da in &dest_access {
        view.visit_routes_at_stop(da.stop, &mut |r, p| {
            if let Some(slot) = dest_route_max_pos.get_mut(r as usize)
                && (*slot == u32::MAX || p > *slot)
            {
                *slot = p;
            }
        });
    }

    // Run with `max_transfers == 0` check: origin_cluster == dest_cluster safety.
    let stop_clusters = StopClusterLookup::build(view, &req.origin, &origin_access);
    let origin_cluster = stop_clusters.origin_cluster();

    // Run RT and static fallback Round 1 (each shared across all K-sweep profiles),
    // then run the `2 * scales.len()` independent K-sweep passes in parallel with rayon.
    // Every pass writes to thread-local scratch buffers and `deduplicate_candidates`
    // sorts deterministically, guaranteeing bit-for-bit identical results regardless
    // of thread scheduling.
    let mut r1_rt_scratch = acquire_scratch(view.n_stops(), req.max_transfers);
    let mut r1_st_scratch = run_static.then(|| acquire_scratch(view.n_stops(), req.max_transfers));
    use rayon::prelude::*;
    let n_trips = view.n_trips();
    let (mut r1_rt, mut r1_st) = if let Some(ref mut st_scratch) = r1_st_scratch {
        if req.max_transfers > 0 {
            let (rt, st) = rayon::join(
                || {
                    let mut fc_cache = ForecastRiskCache::new(forecast, n_trips);
                    run_round_1(
                        view,
                        &mut fc_cache,
                        &mut r1_rt_scratch,
                        &origin_access,
                        &is_dest_stop,
                        &stop_clusters,
                        origin_cluster,
                        req.min_dep,
                        req.max_dep,
                        req.mode,
                        true,
                        config,
                        corridor,
                    )
                },
                || {
                    let mut fc_cache = ForecastRiskCache::new(forecast, n_trips);
                    run_round_1(
                        view,
                        &mut fc_cache,
                        st_scratch,
                        &origin_access,
                        &is_dest_stop,
                        &stop_clusters,
                        origin_cluster,
                        req.min_dep,
                        req.max_dep,
                        req.mode,
                        false,
                        config,
                        corridor,
                    )
                },
            );
            (rt, Some(st))
        } else {
            let mut fc_cache = ForecastRiskCache::new(forecast, n_trips);
            let rt = run_round_1(
                view,
                &mut fc_cache,
                &mut r1_rt_scratch,
                &origin_access,
                &is_dest_stop,
                &stop_clusters,
                origin_cluster,
                req.min_dep,
                req.max_dep,
                req.mode,
                true,
                config,
                corridor,
            );
            let st = run_round_1(
                view,
                &mut fc_cache,
                st_scratch,
                &origin_access,
                &is_dest_stop,
                &stop_clusters,
                origin_cluster,
                req.min_dep,
                req.max_dep,
                req.mode,
                false,
                config,
                corridor,
            );
            (rt, Some(st))
        }
    } else {
        let mut fc_cache = ForecastRiskCache::new(forecast, n_trips);
        let rt = run_round_1(
            view,
            &mut fc_cache,
            &mut r1_rt_scratch,
            &origin_access,
            &is_dest_stop,
            &stop_clusters,
            origin_cluster,
            req.min_dep,
            req.max_dep,
            req.mode,
            true,
            config,
            corridor,
        );
        (rt, None)
    };
    // Fast scalar earliest-arrival seed when Round 1 found no direct arrivals.
    // Runs strictly per `use_rt` view at `max(scales)` so every pushed bound is
    // genuinely feasible across all K-sweep profiles of that pass.
    if req.max_transfers >= 2
        && let Some(corr) = corridor
    {
        let req_max_dep_sec = req.max_dep.get();
        let need_rt = r1_rt
            .dest_frontier
            .max_dep_for_direct()
            .is_none_or(|d| d < req_max_dep_sec);
        let need_st = r1_st.as_ref().is_some_and(|st| {
            st.dest_frontier
                .max_dep_for_direct()
                .is_none_or(|d| d < req_max_dep_sec)
        });
        let rt_seed_scale = rt_scales.iter().copied().fold(0.5_f64, f64::max);
        let st_seed_scale = static_scales.iter().copied().fold(0.5_f64, f64::max);
        let (rt_seeds, st_seeds) = if need_rt
            && need_st
            && let Some(st_snap) = r1_st.as_ref()
            && let Some(st_scratch) = r1_st_scratch.as_ref()
        {
            rayon::join(
                || {
                    seed_dest_frontier(
                        view,
                        &r1_rt,
                        &r1_rt_scratch.nodes,
                        &is_dest_stop,
                        &stop_clusters,
                        origin_cluster,
                        req.mode,
                        req.walk_pace,
                        rt_seed_scale,
                        req.max_transfers,
                        config.max_transfer_wait_sec,
                        true,
                        corr,
                    )
                },
                || {
                    seed_dest_frontier(
                        view,
                        st_snap,
                        &st_scratch.nodes,
                        &is_dest_stop,
                        &stop_clusters,
                        origin_cluster,
                        req.mode,
                        req.walk_pace,
                        st_seed_scale,
                        req.max_transfers,
                        config.max_transfer_wait_sec,
                        false,
                        corr,
                    )
                },
            )
        } else {
            let rt_s = if need_rt {
                seed_dest_frontier(
                    view,
                    &r1_rt,
                    &r1_rt_scratch.nodes,
                    &is_dest_stop,
                    &stop_clusters,
                    origin_cluster,
                    req.mode,
                    req.walk_pace,
                    rt_seed_scale,
                    req.max_transfers,
                    config.max_transfer_wait_sec,
                    true,
                    corr,
                )
            } else {
                Vec::new()
            };
            let st_s = if need_st
                && let Some(st_snap) = r1_st.as_ref()
                && let Some(st_scratch) = r1_st_scratch.as_ref()
            {
                seed_dest_frontier(
                    view,
                    st_snap,
                    &st_scratch.nodes,
                    &is_dest_stop,
                    &stop_clusters,
                    origin_cluster,
                    req.mode,
                    req.walk_pace,
                    st_seed_scale,
                    req.max_transfers,
                    config.max_transfer_wait_sec,
                    false,
                    corr,
                )
            } else {
                Vec::new()
            };
            (rt_s, st_s)
        };
        for (dep, arr, transfers) in rt_seeds {
            r1_rt.dest_frontier.push(dep, arr, transfers);
        }
        if let Some(ref mut st_snap) = r1_st {
            for (dep, arr, transfers) in st_seeds {
                st_snap.dest_frontier.push(dep, arr, transfers);
            }
        }
    }

    let jobs: Vec<(bool, f64)> = rt_scales
        .iter()
        .map(|&s| (true, s))
        .chain(static_scales.iter().map(|&s| (false, s)))
        .collect();

    let pass_results: Vec<Vec<RawDestCandidate>> = if jobs.len() <= 1 || req.max_transfers == 0 {
        let mut fc_cache = ForecastRiskCache::new(forecast, n_trips);
        jobs.iter()
            .map(|&(use_rt, scale)| {
                let (r1, sc) = if use_rt {
                    (&r1_rt, &mut r1_rt_scratch)
                } else {
                    match (r1_st.as_ref(), r1_st_scratch.as_mut()) {
                        (Some(st_snap), Some(st_sc)) => (st_snap, st_sc),
                        _ => return Vec::new(),
                    }
                };
                run_rounds_from_r1(
                    view,
                    &mut fc_cache,
                    sc,
                    r1,
                    &is_dest_stop,
                    &dest_route_max_pos,
                    &stop_clusters,
                    origin_cluster,
                    req.mode,
                    req.walk_pace,
                    req.max_transfers,
                    scale,
                    use_rt,
                    config,
                    corridor,
                )
            })
            .collect()
    } else {
        // Move Round-1 node slices out and return both scratch guards to the warm
        // pool BEFORE `jobs.par_iter()` so all rayon workers hit warm scratch buffers.
        let r1_rt_nodes = std::mem::take(&mut r1_rt_scratch.nodes);
        let r1_st_nodes = r1_st_scratch
            .as_mut()
            .map(|sc| std::mem::take(&mut sc.nodes))
            .unwrap_or_default();
        drop(r1_rt_scratch);
        drop(r1_st_scratch);
        jobs.par_iter()
            .map(|&(use_rt, scale)| {
                let mut sc = acquire_scratch(view.n_stops(), req.max_transfers);
                let (r1, r1_nodes) = if use_rt {
                    (&r1_rt, r1_rt_nodes.as_slice())
                } else {
                    match r1_st.as_ref() {
                        Some(st_snap) => (st_snap, r1_st_nodes.as_slice()),
                        None => return Vec::new(),
                    }
                };
                sc.nodes.extend_from_slice(r1_nodes);
                let mut fc_cache = ForecastRiskCache::new(forecast, n_trips);
                run_rounds_from_r1(
                    view,
                    &mut fc_cache,
                    &mut sc,
                    r1,
                    &is_dest_stop,
                    &dest_route_max_pos,
                    &stop_clusters,
                    origin_cluster,
                    req.mode,
                    req.walk_pace,
                    req.max_transfers,
                    scale,
                    use_rt,
                    config,
                    corridor,
                )
            })
            .collect()
    };

    // Compact cross-job dedup on `(trip, board_pos, alight_pos)` chains BEFORE
    // materializing full itineraries with a single shared `meta_cache`.
    let mut best_raw: HashMap<Vec<(u32, u16, u16)>, RawDestCandidate> = HashMap::new();
    for found in pass_results {
        for cand in found {
            match best_raw.get(&cand.chain) {
                None => {
                    best_raw.insert(cand.chain.clone(), cand);
                }
                Some(existing) => {
                    let replace = match (existing.from_static_pass, cand.from_static_pass) {
                        (true, false) => true,
                        (false, true) => false,
                        _ => {
                            (
                                cand.eff_arr_sec,
                                cand.transfers,
                                cand.risk_upper_bound,
                                cand.k_sweep_scale_bps,
                            ) < (
                                existing.eff_arr_sec,
                                existing.transfers,
                                existing.risk_upper_bound,
                                existing.k_sweep_scale_bps,
                            )
                        }
                    };
                    if replace {
                        best_raw.insert(cand.chain.clone(), cand);
                    }
                }
            }
        }
    }

    let mut meta_cache: HashMap<u32, ViewTripMeta> = HashMap::new();
    let mut all_candidates = Vec::with_capacity(best_raw.len());
    for raw in best_raw.into_values() {
        if let Some(cand) =
            materialize_raw_candidate(view, &raw, &dest_access_map, req.walk_pace, &mut meta_cache)
            && is_temporally_valid_candidate(&cand)
        {
            all_candidates.push(cand);
        }
    }

    let deduped = deduplicate_candidates(all_candidates);
    let display_deduped = deduplicate_display_candidates(view, forecast, deduped);
    let no_overshoot = prune_overshoot_backtrack(
        view,
        &is_origin_stop,
        &req.origin,
        &is_dest_stop,
        &req.destination,
        req.walk_pace,
        display_deduped,
    );
    let collapsed =
        collapse_self_shortcuts(view, forecast, &req.origin, req.walk_pace, no_overshoot);
    let re_deduped =
        deduplicate_display_candidates(view, forecast, deduplicate_candidates(collapsed));
    let shortcut_pruned = prune_redundant_shortcuts(re_deduped, req.walk_pace);
    // Re-run backtrack pruning after `collapse_self_shortcuts` & `prune_redundant_shortcuts`
    // so any leg spliced backward across a sibling origin/dest/earlier-hub stop
    // (e.g. Heidelberg `2586`, Köln `d6lf`) is also eliminated.
    let no_backtrack_final = prune_overshoot_backtrack(
        view,
        &is_origin_stop,
        &req.origin,
        &is_dest_stop,
        &req.destination,
        req.walk_pace,
        shortcut_pruned,
    );
    let no_bypass = prune_same_train_bypass(
        view,
        &is_dest_stop,
        &req.destination,
        req.walk_pace,
        no_backtrack_final,
    );
    let no_city_loop = prune_city_loopback_detours(view, no_bypass);
    let temporally_valid: Vec<CandidateItinerary> = no_city_loop
        .into_iter()
        .filter(is_temporally_valid_candidate)
        .collect();
    Ok(deduplicate_canceled_candidates(forecast, temporally_valid))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use rtr_core::{
        AgencyId, ClusterEpoch, ClusterId, FeedId, JourneyUidKey, JourneyUidV2, OperatorUid,
    };

    fn mk_cand(
        line: &str,
        from_static_pass: bool,
        dep: i64,
        arr: i64,
        rt_arr: Option<i64>,
        k_bps: u32,
    ) -> CandidateItinerary {
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let o = ClusterId::new(ClusterEpoch(1), StopId::new("a").unwrap());
        let d = ClusterId::new(ClusterEpoch(1), StopId::new("b").unwrap());
        let uid = JourneyUidV2::compute(&JourneyUidKey {
            operator_uid: op.clone(),
            service_class: "ICE".to_string(),
            line_token: line.to_string(),
            origin_cluster: o,
            dest_cluster: d,
            service_date: "2026-12-22".to_string(),
            disambig: line.to_string(),
        })
        .unwrap();
        let key = TransitRunKey::try_new(
            LegKind::Transit,
            op,
            uid,
            StopId::new("a").unwrap(),
            StopId::new("b").unwrap(),
            SchedEpoch::from_utc(dep),
        )
        .unwrap();
        CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(dep),
            arr_sched: SchedEpoch::from_utc(arr),
            dep_rt: None,
            arr_rt: rt_arr.map(RtEpoch::from_utc),
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 0,
            transit_keys: vec![key],
            legs: Vec::new(),
            from_static_pass,
            risk_upper_bound: 0,
            k_sweep_scale_bps: k_bps,
        }
    }

    #[test]
    fn dedup_prefers_rt_and_keeps_static_only_without_rt_counterpart() {
        let list = vec![
            mk_cand("ICE 40", true, 1000, 5000, None, 10_000),
            mk_cand("ICE 40", false, 1000, 5000, Some(5120), 8_500),
            mk_cand("ICE 40", false, 1000, 5000, Some(5120), 12_500),
            mk_cand("ICE 99", true, 2000, 6000, None, 10_000),
        ];
        let deduped = deduplicate_candidates(list);
        assert_eq!(deduped.len(), 2);
        let ice40 = deduped.iter().find(|c| c.dep_sched.get() == 1000).unwrap();
        assert!(!ice40.from_static_pass);
        assert_eq!(ice40.arr_rt.unwrap().get(), 5120);
        let ice99 = deduped.iter().find(|c| c.dep_sched.get() == 2000).unwrap();
        assert!(ice99.from_static_pass);
    }

    #[test]
    fn intermediate_scale_respects_walk_pace_presets() {
        assert_eq!(
            scale_intermediate_transfer_sec(300, WalkPace::Fast, 1.0),
            210
        );
        assert_eq!(
            scale_intermediate_transfer_sec(300, WalkPace::Normal, 1.0),
            300
        );
        assert_eq!(
            scale_intermediate_transfer_sec(300, WalkPace::Relaxed3, 1.0),
            480
        );
        assert_eq!(
            scale_intermediate_transfer_sec(300, WalkPace::Relaxed5, 1.0),
            600
        );
        assert_eq!(
            scale_intermediate_transfer_sec(300, WalkPace::Normal, 1.25),
            375
        );
    }

    #[test]
    fn dedup_sort_tie_breaks_deterministically_on_transit_keys() {
        let a = mk_cand("ICE 10", false, 1000, 5000, None, 10_000);
        let b = mk_cand("ICE 20", false, 1000, 5000, None, 10_000);
        let d1 = deduplicate_candidates(vec![a.clone(), b.clone()]);
        let d2 = deduplicate_candidates(vec![b, a]);
        assert_eq!(d1.len(), 2);
        assert_eq!(d1[0].transit_keys, d2[0].transit_keys);
        assert_eq!(d1[1].transit_keys, d2[1].transit_keys);
    }

    #[test]
    fn visited_cluster_blocks_inter_cluster_footpath_board_loop() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let c_o = SyntheticTimetable::cluster("o").unwrap();
        let c_a = SyntheticTimetable::cluster("a").unwrap();
        let c_b = SyntheticTimetable::cluster("b").unwrap();
        let c_c = SyntheticTimetable::cluster("c").unwrap();
        let c_d = SyntheticTimetable::cluster("d").unwrap();

        let mk_uid = |line: &str| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "ICE".to_string(),
                line_token: line.to_string(),
                origin_cluster: c_o.clone(),
                dest_cluster: c_d.clone(),
                service_date: "2026-12-22".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };

        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };

        let mut tt = SyntheticTimetable::new().with_policy(60, 60);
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
        let s_c = tt.add_stop(
            StopId::new("c").unwrap(),
            "C",
            c_c.clone(),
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

        // Inter-cluster footpath A -> B so leg2 boards at cluster B (not A).
        tt.add_footpath(s_a, s_b, 60, false, true);
        // Also an inter-cluster footpath C -> B to test walk-back blocking.
        tt.add_footpath(s_c, s_b, 60, false, true);

        // Leg 1: O -> A
        let (_, t1) = tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta("T1", "ICE", true, op.clone(), mk_uid("T1"), false),
            vec![vst(s_o, 1, 10_000, 10_000), vst(s_a, 2, 10_600, 10_600)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        // Leg 2: B -> C (after walking A -> B)
        let (_, t2) = tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta("T2", "ICE", true, op.clone(), mk_uid("T2"), false),
            vec![vst(s_b, 1, 10_800, 10_800), vst(s_c, 2, 11_400, 11_400)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        // Leg 3: C -> B (loops back into cluster B!)
        let (_, t3_loop) = tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta("T3", "ICE", true, op.clone(), mk_uid("T3"), false),
            vec![vst(s_c, 1, 11_600, 11_600), vst(s_b, 2, 12_000, 12_000)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        // Leg 3 good: C -> D
        let (_, t3_ok) = tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta("T4", "ICE", true, op.clone(), mk_uid("T4"), false),
            vec![vst(s_c, 1, 11_600, 11_600), vst(s_d, 2, 12_600, 12_600)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        let _ = (t3_loop, t3_ok);

        let stop_clusters = StopClusterLookup::build(&tt, &c_o, &[]);
        let origin_cluster = stop_clusters.origin_cluster();
        let cluster_b = stop_clusters.cluster_of(s_b);
        let cluster_c = stop_clusters.cluster_of(s_c);
        let cluster_d = stop_clusters.cluster_of(s_d);

        let nodes = vec![
            FastLabel {
                dep_sched_sec: 10_000,
                arr_sec: 10_600,
                risk_upper_bound: 0,
                seq_hash: 0,
                stop: s_a,
                trip: t1,
                parent: NO_PARENT,
                origin_access_sec: 0,
                base_transfer_walk_before_sec: 0,
                board_cluster: origin_cluster,
                board_pos: 0,
                alight_pos: 1,
                transfers: 0,
                leg_count: 1,
                is_stay_seated: false,
            },
            FastLabel {
                dep_sched_sec: 10_000,
                arr_sec: 11_400,
                risk_upper_bound: 0,
                seq_hash: 0,
                stop: s_c,
                trip: t2,
                parent: 0,
                origin_access_sec: 0,
                base_transfer_walk_before_sec: 60,
                board_cluster: cluster_b,
                board_pos: 0,
                alight_pos: 1,
                transfers: 1,
                leg_count: 2,
                is_stay_seated: false,
            },
        ];

        // Visiting B after O -> A (walk) -> B -> C must be blocked by BOTH checks.
        assert!(visited_cluster(
            &nodes,
            &stop_clusters,
            origin_cluster,
            cluster_c,
            1,
            cluster_b
        ));
        assert!(visited_ancestor_cluster(
            &nodes,
            &stop_clusters,
            origin_cluster,
            cluster_c,
            1,
            cluster_b
        ));
        // Continuing to fresh cluster D remains allowed.
        assert!(!visited_cluster(
            &nodes,
            &stop_clusters,
            origin_cluster,
            cluster_c,
            1,
            cluster_d
        ));

        // End-to-end discovery finds O -> A (walk) -> B -> C -> D and never loops via B.
        let req = QueryRequest {
            origin: c_o,
            destination: c_d.clone(),
            min_dep: SchedEpoch::from_utc(9_000),
            max_dep: SchedEpoch::from_utc(11_000),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 3,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        let cands =
            discover_candidates(&tt, &NoForecastSource, &req, &RaptorConfig::default()).unwrap();
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].legs.len(), 3);
        assert_eq!(cands[0].legs[2].line_name, "T4");
    }

    #[test]
    fn stay_seated_chain_keeps_round_budget_recovery_margin_and_reuses_scratch_pool() {
        use crate::timetable_view::{SyntheticTimetable, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let c_o = SyntheticTimetable::cluster("o").unwrap();
        let c_a = SyntheticTimetable::cluster("a").unwrap();
        let c_b = SyntheticTimetable::cluster("b").unwrap();
        let c_d = SyntheticTimetable::cluster("d").unwrap();

        let mk_uid = |line: &str| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "ICE".to_string(),
                line_token: line.to_string(),
                origin_cluster: c_o.clone(),
                dest_cluster: c_d.clone(),
                service_date: "2026-12-22".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };

        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };

        let mut tt = SyntheticTimetable::new().with_policy(60, 60);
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

        // Chained stay-seated 3-leg trip: O -> A -> B -> D (0 transfers, 3 rounds).
        let (_, t1) = tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta("S1", "ICE", true, op.clone(), mk_uid("S1"), false),
            vec![vst(s_o, 1, 10_000, 10_000), vst(s_a, 2, 11_000, 11_000)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        let (_, t2) = tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta("S2", "ICE", true, op.clone(), mk_uid("S2"), false),
            vec![vst(s_a, 1, 11_000, 11_000), vst(s_b, 2, 12_000, 12_000)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        let (_, t3) = tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta("S3", "ICE", true, op.clone(), mk_uid("S3"), false),
            vec![vst(s_b, 1, 12_000, 12_000), vst(s_d, 2, 13_000, 13_000)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        tt.set_stay_seated(t1, t2);
        tt.set_stay_seated(t2, t3);

        // Also add a fast 0-transfer alternative with higher risk so dest_frontier
        // is populated at 11_500 without dominating the safer stay-seated 3-leg chain.
        let f1_uid = mk_uid("F1");
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "F1",
                "ICE",
                true,
                op.clone(),
                f1_uid.clone(),
                false,
            ),
            vec![vst(s_o, 1, 10_000, 10_000), vst(s_d, 2, 11_500, 11_500)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        let mut fc_src =
            crate::forecast::InMemoryForecastSource::new(crate::forecast::ForecastSnapshotMeta {
                availability: crate::forecast::ForecastAvailability::Available,
                generated_at: Some(rtr_core::EpochSec::new(10_000)),
                bundle_sha256: None,
                copula_nu: rtr_core::StudentNu::GAUSSIAN_SENTINEL,
            });
        fc_src.insert(
            f1_uid,
            2,
            crate::forecast::StopEventForecast::from_factor_vec_with_stats(
                0.5,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                [
                    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                None,
                rtr_core::FactorVec::zero(),
            ),
        );

        let req = QueryRequest {
            origin: c_o,
            destination: c_d.clone(),
            min_dep: SchedEpoch::from_utc(9_000),
            max_dep: SchedEpoch::from_utc(11_000),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 2,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        // Wave 7 (P0-1): RAPTOR now uses an exact zero-margin corridor bound (`rem_legs = 0`,
        // no `recovery_margin` overshoot or double-counting) because `corridor.rs` already
        // incorporates `min(sched_span, rt_span)` for all trips including early trains and
        // skipped-stop bridges, and RAPTOR never samples MoLN shifts. Verify round-budget
        // `can_beat_limit_with_legs` explicitly AND verify the 3-leg stay-seated chain survives
        // under `risk_slack_sec = 1500` (matching the 13_000 vs 11_500 arrival gap) with pool reuse.
        let corr = compute_backward_corridor_bound(
            &tt,
            &c_d,
            TicketMode::Flex,
            CorridorConfig {
                max_early_sec: 900,
                moln_recovery_sec: 0,
            },
        );
        assert!(corr.can_beat_limit_with_legs(s_b, 11_100, 11_500, 1));
        assert!(!corr.can_beat_limit_with_legs(s_b, 11_100, 11_500, 0));

        let cfg = RaptorConfig {
            retain_direct_and_one_transfer: false,
            risk_slack_sec: 1500,
            ..RaptorConfig::default()
        };
        let cands = discover_candidates(&tt, &fc_src, &req, &cfg).unwrap();
        assert!(
            cands.iter().any(|c| c.legs.len() == 3),
            "expected stay-seated 3-leg chain to survive round-budget corridor pruning, got {cands:?}"
        );
        // Repeated query reuses pooled scratch without exceeding cap.
        // Parallel unit tests may concurrently pop from the shared pool, so
        // `pooled_len` may momentarily be `0`; only the upper bound is race-free.
        let cands2 = discover_candidates(&tt, &fc_src, &req, &cfg).unwrap();
        assert_eq!(cands, cands2);
        let max_pooled = rayon::current_num_threads().clamp(1, 8);
        let pooled_len = scratch_pool()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len();
        assert!(
            pooled_len <= max_pooled,
            "pooled_len={pooled_len} exceeded max_pooled={max_pooled}"
        );
    }

    #[test]
    fn adaptive_transfer_cap_tapers_by_first_hit_depth() {
        // Default `Some(1)` tapers extra rounds by transfer depth.
        assert_eq!(adaptive_transfer_cap(0, Some(1), 8), 2);
        assert_eq!(adaptive_transfer_cap(1, Some(1), 8), 2);
        assert_eq!(adaptive_transfer_cap(2, Some(1), 8), 3);
        assert_eq!(adaptive_transfer_cap(3, Some(1), 8), 3);
        assert_eq!(adaptive_transfer_cap(4, Some(1), 8), 4);
        // Always bounded by `req.max_transfers`.
        assert_eq!(adaptive_transfer_cap(0, Some(1), 1), 1);
        assert_eq!(adaptive_transfer_cap(2, Some(1), 2), 2);
        // Explicit `Some(0)` strictly caps at `first_hit`.
        assert_eq!(adaptive_transfer_cap(0, Some(0), 8), 0);
        assert_eq!(adaptive_transfer_cap(2, Some(0), 8), 2);
        // `None` disables adaptive stopping.
        assert_eq!(adaptive_transfer_cap(0, None, 8), 8);
        assert_eq!(adaptive_transfer_cap(3, None, 6), 6);
    }

    #[test]
    fn adaptive_stopping_caps_extra_rounds_and_deepens_past_two_when_needed() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let mk_cluster = |id: &str| SyntheticTimetable::cluster(id).unwrap();
        let mk_uid = |line: &str, o: &ClusterId, d: &ClusterId| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "RE".to_string(),
                line_token: line.to_string(),
                origin_cluster: o.clone(),
                dest_cluster: d.clone(),
                service_date: "2026-12-22".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };
        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };
        let add_stop = |tt: &mut SyntheticTimetable, id: &str| {
            let cl = mk_cluster(id);
            (
                tt.add_stop(
                    StopId::new(id).unwrap(),
                    id,
                    cl.clone(),
                    LevelTag::Surface,
                    0,
                    true,
                ),
                cl,
            )
        };
        let add_leg = |tt: &mut SyntheticTimetable,
                       line: &str,
                       a: u32,
                       b: u32,
                       ca: &ClusterId,
                       cb: &ClusterId,
                       dep: i64,
                       arr: i64| {
            tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    line,
                    "RE",
                    false,
                    op.clone(),
                    mk_uid(line, ca, cb),
                    false,
                ),
                vec![vst(a, 1, dep, dep), vst(b, 2, arr, arr)],
                Vec::new(),
                RealtimeState::Scheduled,
            );
        };

        // Case 1: 3-transfer-only chain (plus a slower 4-transfer alternative).
        // With `max_transfers = 6` and default `adaptive_extra_rounds = Some(1)`,
        // RAPTOR must deepen past 2, find the 3-transfer route, and stop before 4.
        let mut tt3 = SyntheticTimetable::new().with_policy(60, 60);
        let (o, co) = add_stop(&mut tt3, "o");
        let (a1, ca1) = add_stop(&mut tt3, "a1");
        let (a2, ca2) = add_stop(&mut tt3, "a2");
        let (a3, ca3) = add_stop(&mut tt3, "a3");
        let (b1, cb1) = add_stop(&mut tt3, "b1");
        let (b2, cb2) = add_stop(&mut tt3, "b2");
        let (b3, cb3) = add_stop(&mut tt3, "b3");
        let (b4, cb4) = add_stop(&mut tt3, "b4");
        let (d, cd) = add_stop(&mut tt3, "d");

        // 3-transfer route: O -> A1 -> A2 -> A3 -> D (arr 14_000).
        add_leg(&mut tt3, "R3_1", o, a1, &co, &ca1, 10_000, 10_600);
        add_leg(&mut tt3, "R3_2", a1, a2, &ca1, &ca2, 10_900, 11_500);
        add_leg(&mut tt3, "R3_3", a2, a3, &ca2, &ca3, 11_800, 12_400);
        add_leg(&mut tt3, "R3_4", a3, d, &ca3, &cd, 12_700, 14_000);

        // Faster 4-transfer route (arr 13_800) so `dest_frontier` does NOT prune it;
        // only adaptive stopping at `first_hit = 3` keeps it out.
        add_leg(&mut tt3, "R4_1", o, b1, &co, &cb1, 10_000, 10_500);
        add_leg(&mut tt3, "R4_2", b1, b2, &cb1, &cb2, 10_700, 11_200);
        add_leg(&mut tt3, "R4_3", b2, b3, &cb2, &cb3, 11_400, 11_900);
        add_leg(&mut tt3, "R4_4", b3, b4, &cb3, &cb4, 12_100, 12_600);
        add_leg(&mut tt3, "R4_5", b4, d, &cb4, &cd, 12_800, 13_800);

        let req = QueryRequest {
            origin: co.clone(),
            destination: cd.clone(),
            min_dep: SchedEpoch::from_utc(9_000),
            max_dep: SchedEpoch::from_utc(11_000),
            mode: TicketMode::Regional,
            walk_pace: WalkPace::Normal,
            max_transfers: 6,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };

        let cands_adaptive =
            discover_candidates(&tt3, &NoForecastSource, &req, &RaptorConfig::default()).unwrap();
        assert_eq!(cands_adaptive.len(), 1);
        assert_eq!(cands_adaptive[0].transfers, 3);

        let cfg_unbounded = RaptorConfig {
            adaptive_extra_rounds: None,
            ..RaptorConfig::default()
        };
        let cands_unbounded =
            discover_candidates(&tt3, &NoForecastSource, &req, &cfg_unbounded).unwrap();
        assert!(cands_unbounded.iter().any(|c| c.transfers == 3));
        assert!(cands_unbounded.iter().any(|c| c.transfers == 4));

        // Case 2: Direct route exists (`first_hit = 0`) alongside a faster 2-transfer
        // and a faster 4-transfer route. Default `Some(1)` keeps 0 and 2, stops before 4;
        // `Some(0)` keeps only 0.
        add_leg(&mut tt3, "DIRECT", o, d, &co, &cd, 10_000, 15_000);
        let cands_direct_adaptive =
            discover_candidates(&tt3, &NoForecastSource, &req, &RaptorConfig::default()).unwrap();
        assert!(cands_direct_adaptive.iter().any(|c| c.transfers == 0));
        assert!(
            !cands_direct_adaptive.iter().any(|c| c.transfers >= 3),
            "expected adaptive stopping to cap at 2 transfers when direct exists, got {cands_direct_adaptive:?}"
        );

        let cfg_zero = RaptorConfig {
            adaptive_extra_rounds: Some(0),
            ..RaptorConfig::default()
        };
        let cands_zero = discover_candidates(&tt3, &NoForecastSource, &req, &cfg_zero).unwrap();
        assert_eq!(cands_zero.len(), 1);
        assert_eq!(cands_zero[0].transfers, 0);
    }

    #[test]
    fn seed_dest_frontier_emits_only_feasible_bounds_and_respects_rt_and_scale() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopRt, ViewStopTime};
        use rtr_core::LevelTag;

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let mk_cluster = |id: &str| SyntheticTimetable::cluster(id).unwrap();
        let mk_uid = |line: &str, o: &ClusterId, d: &ClusterId| {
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
        };
        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };

        let mut tt = SyntheticTimetable::new().with_policy(300, 300);
        let co = mk_cluster("o");
        let ca = mk_cluster("a");
        let cb = mk_cluster("b");
        let cd = mk_cluster("d");
        let s_o = tt.add_stop(
            StopId::new("o").unwrap(),
            "O",
            co.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_a = tt.add_stop(
            StopId::new("a").unwrap(),
            "A",
            ca.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_b = tt.add_stop(
            StopId::new("b").unwrap(),
            "B",
            cb.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_d = tt.add_stop(
            StopId::new("d").unwrap(),
            "D",
            cd.clone(),
            LevelTag::Surface,
            0,
            true,
        );

        // Adversarial short walk-back footpath B -> A (30s) smaller than same-stop transfer (300s)
        // to prove seed cycle checks reject non-simple paths.
        tt.add_footpath(s_b, s_a, 30, false, true);

        // O -> A: dep 10_000, arr 10_600.
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "L1",
                "ICE",
                true,
                op.clone(),
                mk_uid("L1", &co, &ca),
                false,
            ),
            vec![vst(s_o, 1, 10_000, 10_000), vst(s_a, 2, 10_600, 10_600)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        // Tight transfer A -> B: dep 10_920 (320s gap: feasible at scale 1.0 (300s),
        // INFEASIBLE at scale 1.25 (375s)!).
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "L2_TIGHT",
                "ICE",
                true,
                op.clone(),
                mk_uid("L2_TIGHT", &ca, &cb),
                false,
            ),
            vec![vst(s_a, 1, 10_920, 10_920), vst(s_b, 2, 11_000, 11_000)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        // B -> D: dep 11_400, arr 12_000 (RT cancelled! Static-only!).
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "L3_CANCELLED",
                "ICE",
                true,
                op.clone(),
                mk_uid("L3_CANCELLED", &cb, &cd),
                false,
            ),
            vec![vst(s_b, 1, 11_400, 11_400), vst(s_d, 2, 12_000, 12_000)],
            vec![
                ViewStopRt {
                    state: RealtimeState::Cancelled,
                    arr_delay_sec: None,
                    dep_delay_sec: None,
                    track_changed: false,
                },
                ViewStopRt {
                    state: RealtimeState::Cancelled,
                    arr_delay_sec: None,
                    dep_delay_sec: None,
                    track_changed: false,
                },
            ],
            RealtimeState::Cancelled,
        );
        // Slower A -> D direct-from-A backup: dep 11_200 (600s gap: feasible at 1.25),
        // arr 14_000. Only active in RT (added trip -> excluded from static pass!).
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "L2_RT_ONLY",
                "ICE",
                true,
                op.clone(),
                mk_uid("L2_RT_ONLY", &ca, &cd),
                true,
            ),
            vec![vst(s_a, 1, 11_200, 11_200), vst(s_d, 2, 14_000, 14_000)],
            vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
            RealtimeState::Added,
        );

        let origin_access = tt.cluster_access_stops(&co);
        let dest_access = tt.cluster_access_stops(&cd);
        let mut is_dest_stop = vec![false; tt.n_stops()];
        for da in &dest_access {
            is_dest_stop[da.stop as usize] = true;
        }
        let stop_clusters = StopClusterLookup::build(&tt, &co, &origin_access);
        let origin_cluster = stop_clusters.origin_cluster();
        let corr =
            compute_backward_corridor_bound(&tt, &cd, TicketMode::Flex, CorridorConfig::default());
        let cfg = RaptorConfig::default();

        let mut sc_st = acquire_scratch(tt.n_stops(), 3);
        let mut fc_st = ForecastRiskCache::new(&NoForecastSource, tt.n_trips());
        let r1_st = run_round_1(
            &tt,
            &mut fc_st,
            &mut sc_st,
            &origin_access,
            &is_dest_stop,
            &stop_clusters,
            origin_cluster,
            SchedEpoch::from_utc(9_000),
            SchedEpoch::from_utc(11_000),
            TicketMode::Flex,
            false,
            &cfg,
            Some(&corr),
        );
        assert!(r1_st.dest_labels.is_empty());

        // Static at scale 1.0 finds the 2-transfer (10_000 -> 12_000, t=2) seed.
        let st_seeds_10 = seed_dest_frontier(
            &tt,
            &r1_st,
            &sc_st.nodes,
            &is_dest_stop,
            &stop_clusters,
            origin_cluster,
            TicketMode::Flex,
            WalkPace::Normal,
            1.0,
            3,
            Some(DEFAULT_MAX_TRANSFER_WAIT_SEC),
            false,
            &corr,
        );
        assert_eq!(st_seeds_10, vec![(10_000, 12_000, 2)]);

        // Static at scale 1.25 cannot make the 320s transfer (needs 375s) and excludes
        // the RT-added trip -> returns empty (never emits an infeasible bound).
        let st_seeds_125 = seed_dest_frontier(
            &tt,
            &r1_st,
            &sc_st.nodes,
            &is_dest_stop,
            &stop_clusters,
            origin_cluster,
            TicketMode::Flex,
            WalkPace::Normal,
            1.25,
            3,
            Some(DEFAULT_MAX_TRANSFER_WAIT_SEC),
            false,
            &corr,
        );
        assert!(st_seeds_125.is_empty());

        // RT at scale 1.25 skips the cancelled leg and finds the RT-only 1-transfer
        // (10_000 -> 14_000, t=1) seed.
        let mut sc_rt = acquire_scratch(tt.n_stops(), 3);
        let mut fc_rt = ForecastRiskCache::new(&NoForecastSource, tt.n_trips());
        let r1_rt = run_round_1(
            &tt,
            &mut fc_rt,
            &mut sc_rt,
            &origin_access,
            &is_dest_stop,
            &stop_clusters,
            origin_cluster,
            SchedEpoch::from_utc(9_000),
            SchedEpoch::from_utc(11_000),
            TicketMode::Flex,
            true,
            &cfg,
            Some(&corr),
        );
        let rt_seeds_125 = seed_dest_frontier(
            &tt,
            &r1_rt,
            &sc_rt.nodes,
            &is_dest_stop,
            &stop_clusters,
            origin_cluster,
            TicketMode::Flex,
            WalkPace::Normal,
            1.25,
            3,
            Some(DEFAULT_MAX_TRANSFER_WAIT_SEC),
            true,
            &corr,
        );
        assert_eq!(rt_seeds_125, vec![(10_000, 14_000, 1)]);
    }

    #[test]
    fn b_rt1_materialize_preserves_delay_fallback_and_blocks_unavailable() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopRt, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let co = SyntheticTimetable::cluster("o").unwrap();
        let cd = SyntheticTimetable::cluster("d").unwrap();
        let uid = JourneyUidV2::compute(&JourneyUidKey {
            operator_uid: op.clone(),
            service_class: "ICE".to_string(),
            line_token: "ICE 42".to_string(),
            origin_cluster: co.clone(),
            dest_cluster: cd.clone(),
            service_date: "2026-12-22".to_string(),
            disambig: "42".to_string(),
        })
        .unwrap();

        let mut tt = SyntheticTimetable::new();
        let so = tt.add_stop(
            StopId::new("o").unwrap(),
            "Origin",
            co.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let sd = tt.add_stop(
            StopId::new("d").unwrap(),
            "Dest",
            cd.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        // Boarding stop carries only arr_delay_sec (+240s), alighting stop carries only dep_delay_sec (+300s).
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta("ICE 42", "ICE", true, op, uid, false),
            vec![
                ViewStopTime {
                    stop: so,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(10_000),
                    sched_dep: SchedEpoch::from_utc(10_000),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: sd,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(12_000),
                    sched_dep: SchedEpoch::from_utc(12_000),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![
                ViewStopRt {
                    state: RealtimeState::Delayed(240),
                    arr_delay_sec: Some(240),
                    dep_delay_sec: None,
                    track_changed: false,
                },
                ViewStopRt {
                    state: RealtimeState::Delayed(300),
                    arr_delay_sec: None,
                    dep_delay_sec: Some(300),
                    track_changed: false,
                },
            ],
            RealtimeState::Delayed(300),
        );

        let req = QueryRequest {
            origin: co,
            destination: cd,
            min_dep: SchedEpoch::from_utc(9_500),
            max_dep: SchedEpoch::from_utc(11_000),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 0,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        let cands =
            discover_candidates(&tt, &NoForecastSource, &req, &RaptorConfig::default()).unwrap();
        assert_eq!(cands.len(), 1);
        let leg = &cands[0].legs[0];
        assert_eq!(leg.rt_dep, Some(RtEpoch::from_utc(10_240)));
        assert_eq!(leg.dep_delay_sec, Some(240));
        assert_eq!(leg.rt_arr, Some(RtEpoch::from_utc(12_300)));
        assert_eq!(leg.arr_delay_sec, Some(300));
    }

    #[test]
    fn b_dup1_deduplicates_display_identical_trips_across_different_juids() {
        use crate::forecast::{
            ForecastAvailability, ForecastSnapshotMeta, InMemoryForecastSource, StopEventForecast,
        };
        use crate::timetable_view::{SyntheticTimetable, ViewStopRt, ViewStopTime};
        use rtr_core::{FactorVec, LevelTag, QueryRequest, RiskProfile, StudentNu};

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let co = SyntheticTimetable::cluster("5lht").unwrap();
        let cd = SyntheticTimetable::cluster("b2zs").unwrap();
        let uid_a = JourneyUidV2::compute(&JourneyUidKey {
            operator_uid: op.clone(),
            service_class: "NJ".to_string(),
            line_token: "NJ".to_string(),
            origin_cluster: co.clone(),
            dest_cluster: cd.clone(),
            service_date: "2026-12-25".to_string(),
            disambig: "trip_a".to_string(),
        })
        .unwrap();
        let uid_b = JourneyUidV2::compute(&JourneyUidKey {
            operator_uid: op.clone(),
            service_class: "NJ".to_string(),
            line_token: "NJ".to_string(),
            origin_cluster: co.clone(),
            dest_cluster: cd.clone(),
            service_date: "2026-12-25".to_string(),
            disambig: "trip_b".to_string(),
        })
        .unwrap();

        let mut tt = SyntheticTimetable::new();
        let so1 = tt.add_stop(
            StopId::new("5lht_p1").unwrap(),
            "Origin",
            co.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let so2 = tt.add_stop(
            StopId::new("5lht_p2").unwrap(),
            "Origin",
            co.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let sd = tt.add_stop(
            StopId::new("b2zs").unwrap(),
            "Dest",
            cd.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta("NJ", "NJ", true, op.clone(), uid_a, false),
            vec![
                ViewStopTime {
                    stop: so1,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(10_000),
                    sched_dep: SchedEpoch::from_utc(10_000),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: sd,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(28_000),
                    sched_dep: SchedEpoch::from_utc(28_000),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA],
            RealtimeState::NoData,
        );
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta("NJ", "NJ", true, op, uid_b.clone(), false),
            vec![
                ViewStopTime {
                    stop: so2,
                    seq: 1,
                    sched_arr: SchedEpoch::from_utc(10_000),
                    sched_dep: SchedEpoch::from_utc(10_000),
                    pickup: true,
                    drop_off: false,
                },
                ViewStopTime {
                    stop: sd,
                    seq: 2,
                    sched_arr: SchedEpoch::from_utc(28_000),
                    sched_dep: SchedEpoch::from_utc(28_000),
                    pickup: false,
                    drop_off: true,
                },
            ],
            vec![
                ViewStopRt {
                    state: RealtimeState::Delayed(120),
                    arr_delay_sec: Some(120),
                    dep_delay_sec: Some(120),
                    track_changed: false,
                },
                ViewStopRt {
                    state: RealtimeState::Delayed(120),
                    arr_delay_sec: Some(120),
                    dep_delay_sec: Some(120),
                    track_changed: false,
                },
            ],
            RealtimeState::Delayed(120),
        );

        let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(rtr_core::EpochSec::new(9_000)),
            bundle_sha256: None,
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        });
        fc_src.insert(
            uid_b.clone(),
            2,
            StopEventForecast::from_factor_vec_with_stats(
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                [
                    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                None,
                FactorVec::zero(),
            ),
        );

        let req = QueryRequest {
            origin: co,
            destination: cd,
            min_dep: SchedEpoch::from_utc(9_500),
            max_dep: SchedEpoch::from_utc(11_000),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Fast,
            max_transfers: 0,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        let cands = discover_candidates(&tt, &fc_src, &req, &RaptorConfig::default()).unwrap();
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].legs[0].run_key.journey_uid(), &uid_b);
    }

    #[test]
    fn b_prune1_prunes_redundant_intermediate_hop_same_trip_shortcut() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let co = SyntheticTimetable::cluster("sch").unwrap();
        let cm = SyntheticTimetable::cluster("ma").unwrap();
        let cs = SyntheticTimetable::cluster("stutt").unwrap();
        let cb = SyntheticTimetable::cluster("boeb").unwrap();
        let cd = SyntheticTimetable::cluster("bond").unwrap();

        let mk_uid = |line: &str, o: &ClusterId, d: &ClusterId| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "RE".to_string(),
                line_token: line.to_string(),
                origin_cluster: o.clone(),
                dest_cluster: d.clone(),
                service_date: "2026-12-22".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };
        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };

        let mut tt = SyntheticTimetable::new().with_policy(120, 120);
        let s_o = tt.add_stop(
            StopId::new("sch").unwrap(),
            "Schifferstadt",
            co.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_m = tt.add_stop(
            StopId::new("ma").unwrap(),
            "Mannheim",
            cm.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_stutt = tt.add_stop(
            StopId::new("stutt").unwrap(),
            "Stuttgart",
            cs.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_boeb = tt.add_stop(
            StopId::new("boeb").unwrap(),
            "Boeblingen",
            cb.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_d = tt.add_stop(
            StopId::new("bond").unwrap(),
            "Bondorf",
            cd.clone(),
            LevelTag::Surface,
            0,
            true,
        );

        // S3: Schifferstadt 10:00 -> Mannheim 10:15
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "S3",
                "S",
                false,
                op.clone(),
                mk_uid("S3", &co, &cm),
                false,
            ),
            vec![vst(s_o, 1, 10_000, 10_000), vst(s_m, 2, 10_900, 10_900)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        // ICE 22: Mannheim 10:25 -> Stuttgart 11:05
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "ICE 22",
                "ICE",
                true,
                op.clone(),
                mk_uid("ICE 22", &cm, &cs),
                false,
            ),
            vec![vst(s_m, 1, 11_500, 11_500), vst(s_stutt, 2, 13_900, 13_900)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        // S1: Stuttgart 11:15 -> Boeblingen 11:35 (pointless intermediate hop!)
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "S1",
                "S",
                false,
                op.clone(),
                mk_uid("S1", &cs, &cb),
                false,
            ),
            vec![
                vst(s_stutt, 1, 14_500, 14_500),
                vst(s_boeb, 2, 15_700, 15_700),
            ],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        // MEX14: Stuttgart 11:25 -> Boeblingen 11:45 -> Bondorf 12:10
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "MEX14",
                "RE",
                false,
                op.clone(),
                mk_uid("MEX14", &cs, &cd),
                false,
            ),
            vec![
                vst(s_stutt, 1, 15_100, 15_100),
                vst(s_boeb, 2, 16_300, 16_300),
                vst(s_d, 3, 17_800, 17_800),
            ],
            Vec::new(),
            RealtimeState::Scheduled,
        );

        let req = QueryRequest {
            origin: co,
            destination: cd,
            min_dep: SchedEpoch::from_utc(9_500),
            max_dep: SchedEpoch::from_utc(10_500),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 4,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        let cands =
            discover_candidates(&tt, &NoForecastSource, &req, &RaptorConfig::default()).unwrap();
        assert_eq!(cands.len(), 1, "redundant S1 hop must be pruned: {cands:?}");
        let lines: Vec<&str> = cands[0].legs.iter().map(|l| l.line_name.as_str()).collect();
        assert_eq!(lines, vec!["S3", "ICE 22", "MEX14"]);
    }

    #[test]
    fn b_prune1_and_b_cancel1_prunes_and_dedups_canceled_variants() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopRt, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let co = SyntheticTimetable::cluster("sch").unwrap();
        let cm = SyntheticTimetable::cluster("ma").unwrap();
        let cs = SyntheticTimetable::cluster("stutt").unwrap();
        let cb = SyntheticTimetable::cluster("boeb").unwrap();
        let cd = SyntheticTimetable::cluster("bond").unwrap();

        let mk_uid = |line: &str, o: &ClusterId, d: &ClusterId| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "RE".to_string(),
                line_token: line.to_string(),
                origin_cluster: o.clone(),
                dest_cluster: d.clone(),
                service_date: "2026-12-22".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };
        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };

        let mut tt = SyntheticTimetable::new().with_policy(120, 120);
        let s_o = tt.add_stop(
            StopId::new("sch").unwrap(),
            "Schifferstadt",
            co.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_m = tt.add_stop(
            StopId::new("ma").unwrap(),
            "Mannheim",
            cm.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_stutt = tt.add_stop(
            StopId::new("stutt").unwrap(),
            "Stuttgart",
            cs.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_boeb = tt.add_stop(
            StopId::new("boeb").unwrap(),
            "Boeblingen",
            cb.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_d = tt.add_stop(
            StopId::new("bond").unwrap(),
            "Bondorf",
            cd.clone(),
            LevelTag::Surface,
            0,
            true,
        );

        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "S3",
                "S",
                false,
                op.clone(),
                mk_uid("S3", &co, &cm),
                false,
            ),
            vec![vst(s_o, 1, 10_000, 10_000), vst(s_m, 2, 10_900, 10_900)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "ICE 42",
                "ICE",
                true,
                op.clone(),
                mk_uid("ICE 42", &cm, &cs),
                false,
            ),
            vec![vst(s_m, 1, 11_500, 11_500), vst(s_stutt, 2, 13_900, 13_900)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        // Distinct non-subsequence alternative middle leg (IC 99 Mannheim->Boeblingen)
        // also hitting the same canceled RE14a with identical (dep_sched, arr_sched)!
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "IC 99",
                "IC",
                true,
                op.clone(),
                mk_uid("IC 99", &cm, &cb),
                false,
            ),
            vec![vst(s_m, 1, 11_600, 11_600), vst(s_boeb, 2, 15_700, 15_700)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        // Redundant S1 hop Stuttgart -> Boeblingen
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "S1",
                "S",
                false,
                op.clone(),
                mk_uid("S1", &cs, &cb),
                false,
            ),
            vec![
                vst(s_stutt, 1, 14_500, 14_500),
                vst(s_boeb, 2, 15_700, 15_700),
            ],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        // RE14a: CANCELED in live feed!
        let cancel_rt = ViewStopRt {
            state: RealtimeState::Cancelled,
            arr_delay_sec: None,
            dep_delay_sec: None,
            track_changed: false,
        };
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "RE14a",
                "RE",
                false,
                op.clone(),
                mk_uid("RE14a", &cs, &cd),
                false,
            ),
            vec![
                vst(s_stutt, 1, 15_100, 15_100),
                vst(s_boeb, 2, 16_300, 16_300),
                vst(s_d, 3, 17_800, 17_800),
            ],
            vec![cancel_rt, cancel_rt, cancel_rt],
            RealtimeState::Cancelled,
        );
        // Another canceled train at a different arrival time (18_400) must be preserved.
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "RE14b",
                "RE",
                false,
                op.clone(),
                mk_uid("RE14b", &cs, &cd),
                false,
            ),
            vec![vst(s_stutt, 1, 15_600, 15_600), vst(s_d, 2, 18_400, 18_400)],
            vec![cancel_rt, cancel_rt],
            RealtimeState::Cancelled,
        );

        let req = QueryRequest {
            origin: co,
            destination: cd,
            min_dep: SchedEpoch::from_utc(9_500),
            max_dep: SchedEpoch::from_utc(10_500),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 4,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        let cands =
            discover_candidates(&tt, &NoForecastSource, &req, &RaptorConfig::default()).unwrap();
        // Expect 2 canceled itineraries total: 1 for RE14a (17_800, 3 legs) and 1 for RE14b (18_400).
        let re14a_cands: Vec<&CandidateItinerary> = cands
            .iter()
            .filter(|c| c.arr_sched.get() == 17_800)
            .collect();
        assert_eq!(
            re14a_cands.len(),
            1,
            "expected S3->ICE42->RE14a to collapse S1 and IC99 variants: {re14a_cands:?}"
        );
        assert_eq!(re14a_cands[0].legs.len(), 3);
        assert!(cands.iter().any(|c| c.arr_sched.get() == 18_400));
    }

    #[test]
    fn b_prune1_prunes_overshoot_backtrack_but_preserves_skipped_dest_detour() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopRt, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("rv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let co = SyntheticTimetable::cluster("stutt").unwrap();
        let cd = SyntheticTimetable::cluster("bond").unwrap();
        let ce = SyntheticTimetable::cluster("eut").unwrap();

        let mk_uid = |line: &str| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "RE".to_string(),
                line_token: line.to_string(),
                origin_cluster: co.clone(),
                dest_cluster: cd.clone(),
                service_date: "2026-12-22".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };
        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };

        let build_tt = |skip_bondorf: bool| {
            let mut tt = SyntheticTimetable::new().with_policy(120, 120);
            let s_o = tt.add_stop(
                StopId::new("stutt").unwrap(),
                "Stuttgart",
                co.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let s_d = tt.add_stop(
                StopId::new("bond").unwrap(),
                "Bondorf",
                cd.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let s_e = tt.add_stop(
                StopId::new("eut").unwrap(),
                "Eutingen",
                ce.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let d_rt = if skip_bondorf {
                ViewStopRt {
                    state: RealtimeState::Skipped,
                    arr_delay_sec: None,
                    dep_delay_sec: None,
                    track_changed: false,
                }
            } else {
                ViewStopRt::NO_DATA
            };
            // MEX14_fwd: Stuttgart 10:00 -> Bondorf 10:40 -> Eutingen 10:50
            tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    "MEX14_fwd",
                    "RE",
                    false,
                    op.clone(),
                    mk_uid("MEX14_fwd"),
                    false,
                ),
                vec![
                    vst(s_o, 1, 10_000, 10_000),
                    vst(s_d, 2, 12_400, 12_400),
                    vst(s_e, 3, 13_000, 13_000),
                ],
                vec![ViewStopRt::NO_DATA, d_rt, ViewStopRt::NO_DATA],
                RealtimeState::Scheduled,
            );
            // MEX14_back: Eutingen 11:00 -> Bondorf 11:10 (only 30m after 10:40 -> within 45m slack!)
            tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    "MEX14_back",
                    "RE",
                    false,
                    op.clone(),
                    mk_uid("MEX14_back"),
                    false,
                ),
                vec![vst(s_e, 1, 13_600, 13_600), vst(s_d, 2, 14_200, 14_200)],
                Vec::new(),
                RealtimeState::Scheduled,
            );
            tt
        };

        let req = QueryRequest {
            origin: co.clone(),
            destination: cd.clone(),
            min_dep: SchedEpoch::from_utc(9_500),
            max_dep: SchedEpoch::from_utc(10_500),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 3,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };

        // Case 1: Normal call at Bondorf -> overshoot+backtrack is pruned.
        let tt_norm = build_tt(false);
        let cands_norm =
            discover_candidates(&tt_norm, &NoForecastSource, &req, &RaptorConfig::default())
                .unwrap();
        assert_eq!(cands_norm.len(), 1);
        assert_eq!(cands_norm[0].legs.len(), 1);
        assert_eq!(cands_norm[0].legs[0].line_name, "MEX14_fwd");

        // Case 2: Bondorf is Skipped in live RT -> overshoot+backtrack MUST survive as live detour.
        let tt_skip = build_tt(true);
        let cands_skip =
            discover_candidates(&tt_skip, &NoForecastSource, &req, &RaptorConfig::default())
                .unwrap();
        assert!(
            cands_skip
                .iter()
                .any(|c| !c.from_static_pass && c.legs.len() == 2),
            "skipped destination stop must allow overshoot+backtrack detour: {cands_skip:?}"
        );
    }

    #[test]
    fn b_prune1_preserves_safer_multi_transfer_and_rt_over_static_backups() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopRt, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let co = SyntheticTimetable::cluster("o").unwrap();
        let ch1 = SyntheticTimetable::cluster("h1").unwrap();
        let ch2 = SyntheticTimetable::cluster("h2").unwrap();
        let cd = SyntheticTimetable::cluster("d").unwrap();

        let mk_uid = |line: &str| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "ICE".to_string(),
                line_token: line.to_string(),
                origin_cluster: co.clone(),
                dest_cluster: cd.clone(),
                service_date: "2026-12-22".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };
        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };

        // Scenario A: Direct X -> Y has a tighter transfer (120s gap on 120s walk -> 0s buffer,
        // and in fact with 0.7x k-sweep or tight buffer vs Z's 600s buffers!)
        // Wait: X arrives H1 at 10:00 (10_600). Y departs H1 at 10:03 (10_780, 180s gap) and
        // takes a slow detour arriving H2 at 10:35 (12_700), D at 11:00 (14_200).
        // Z departs H1 at 10:10 (11_200, 600s gap!) and arrives H2 at 10:25 (12_100, 600s gap to Y!).
        // Both arrive D at 11:00, same dep_sched 10_000, yet B (X->Z->Y) has min buffer 480s > A's 60s!
        let mut tt = SyntheticTimetable::new().with_policy(120, 120);
        let s_o = tt.add_stop(
            StopId::new("o").unwrap(),
            "O",
            co.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_h1 = tt.add_stop(
            StopId::new("h1").unwrap(),
            "H1",
            ch1.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_h2 = tt.add_stop(
            StopId::new("h2").unwrap(),
            "H2",
            ch2.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_d = tt.add_stop(
            StopId::new("d").unwrap(),
            "D",
            cd.clone(),
            LevelTag::Surface,
            0,
            true,
        );

        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta("X", "ICE", true, op.clone(), mk_uid("X"), false),
            vec![vst(s_o, 1, 10_000, 10_000), vst(s_h1, 2, 10_600, 10_600)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta("Z", "ICE", true, op.clone(), mk_uid("Z"), false),
            vec![vst(s_h1, 1, 11_200, 11_200), vst(s_h2, 2, 12_100, 12_100)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta("Y", "ICE", true, op.clone(), mk_uid("Y"), false),
            vec![
                vst(s_h1, 1, 10_780, 10_780),
                vst(s_h2, 2, 12_700, 12_700),
                vst(s_d, 3, 14_200, 14_200),
            ],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        // Non-subsequence backup Y2 (departs H1 at 10:15, arrives D at 14_500).
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta("Y2", "ICE", true, op.clone(), mk_uid("Y2"), false),
            vec![vst(s_h1, 1, 11_500, 11_500), vst(s_d, 2, 14_500, 14_500)],
            Vec::new(),
            RealtimeState::Scheduled,
        );

        let req = QueryRequest {
            origin: co,
            destination: cd,
            min_dep: SchedEpoch::from_utc(9_500),
            max_dep: SchedEpoch::from_utc(10_500),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 3,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        let cands =
            discover_candidates(&tt, &NoForecastSource, &req, &RaptorConfig::default()).unwrap();
        assert!(
            cands
                .iter()
                .any(|c| c.legs.len() == 2 && c.legs[1].line_name == "Y"),
            "direct X->Y must survive"
        );
        assert!(
            cands
                .iter()
                .any(|c| c.legs.len() == 3 && c.legs[1].line_name == "Z"),
            "safer X->Z->Y with strictly larger min buffer (480s vs 60s) must NOT be pruned: {cands:?}"
        );
        assert!(
            cands
                .iter()
                .any(|c| c.legs.len() == 2 && c.legs[1].line_name == "Y2"),
            "non-subsequence X->Y2 must NOT be pruned"
        );

        // Also check directly: static-pass A (missed in RT) must NEVER prune RT-pass B!
        let mut a_static = cands
            .iter()
            .find(|c| c.legs.len() == 2 && c.legs[1].line_name == "Y")
            .unwrap()
            .clone();
        a_static.from_static_pass = true;
        let mut b_rt = cands
            .iter()
            .find(|c| c.legs.len() == 3 && c.legs[1].line_name == "Z")
            .unwrap()
            .clone();
        b_rt.from_static_pass = false;
        let _ = ViewStopRt::NO_DATA;
        let mut buf = Vec::new();
        assert!(!shortcut_dominates(
            &a_static,
            &b_rt,
            WalkPace::Normal,
            &mut buf
        ));
    }

    #[test]
    fn f1_part_a_collapses_equal_length_same_trip_sequence_variants() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let co = SyntheticTimetable::cluster("stutt").unwrap();
        let cv = SyntheticTimetable::cluster("vaih").unwrap();
        let cb = SyntheticTimetable::cluster("boeb").unwrap();
        let ch = SyntheticTimetable::cluster("herr").unwrap();
        let cd = SyntheticTimetable::cluster("bond").unwrap();

        let mk_uid = |line: &str| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "RE".to_string(),
                line_token: line.to_string(),
                origin_cluster: co.clone(),
                dest_cluster: cd.clone(),
                service_date: "2026-12-22".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };
        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };

        let mut tt = SyntheticTimetable::new().with_policy(120, 120);
        let s_o = tt.add_stop(
            StopId::new("stutt").unwrap(),
            "Stuttgart",
            co.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_v = tt.add_stop(
            StopId::new("vaih").unwrap(),
            "Vaihingen",
            cv.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_b = tt.add_stop(
            StopId::new("boeb").unwrap(),
            "Boeblingen",
            cb.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_h = tt.add_stop(
            StopId::new("herr").unwrap(),
            "Herrenberg",
            ch.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_d = tt.add_stop(
            StopId::new("bond").unwrap(),
            "Bondorf",
            cd.clone(),
            LevelTag::Surface,
            0,
            true,
        );

        // S1: Stuttgart 10:00 -> Vaihingen 10:15 -> Boeblingen 10:25 -> Herrenberg 10:38
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta("S1", "S", false, op.clone(), mk_uid("S1"), false),
            vec![
                vst(s_o, 1, 10_000, 10_000),
                vst(s_v, 2, 10_900, 10_900),
                vst(s_b, 3, 11_500, 11_500),
                vst(s_h, 4, 12_280, 12_280),
            ],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        // RE14a: Vaihingen 10:25 (600s gap) -> Boeblingen 10:30 (300s gap) -> Herrenberg 10:42 (240s gap) -> Bondorf 10:55
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "RE14a",
                "RE",
                false,
                op.clone(),
                mk_uid("RE14a"),
                false,
            ),
            vec![
                vst(s_v, 1, 11_500, 11_500),
                vst(s_b, 2, 11_800, 11_800),
                vst(s_h, 3, 12_520, 12_520),
                vst(s_d, 4, 13_300, 13_300),
            ],
            Vec::new(),
            RealtimeState::Scheduled,
        );

        let req = QueryRequest {
            origin: co,
            destination: cd,
            min_dep: SchedEpoch::from_utc(9_500),
            max_dep: SchedEpoch::from_utc(10_500),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 3,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        let cands =
            discover_candidates(&tt, &NoForecastSource, &req, &RaptorConfig::default()).unwrap();
        assert_eq!(
            cands.len(),
            1,
            "same-trip-sequence variants must collapse to 1 row: {cands:?}"
        );
        assert_eq!(cands[0].legs.len(), 2);
        assert_eq!(
            cands[0].legs[0].alight_stop_name, "Vaihingen",
            "should keep highest min-transfer-buffer stop"
        );
    }

    #[test]
    fn f1_part_b_collapses_self_shortcuts_when_direct_omitted_from_pool() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let co = SyntheticTimetable::cluster("sch").unwrap();
        let cm = SyntheticTimetable::cluster("ma").unwrap();
        let cs = SyntheticTimetable::cluster("stutt").unwrap();
        let cb = SyntheticTimetable::cluster("boeb").unwrap();
        let cd = SyntheticTimetable::cluster("bond").unwrap();

        let mk_uid = |line: &str, o: &ClusterId, d: &ClusterId| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "RE".to_string(),
                line_token: line.to_string(),
                origin_cluster: o.clone(),
                dest_cluster: d.clone(),
                service_date: "2026-12-22".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };
        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };

        let mut tt = SyntheticTimetable::new().with_policy(420, 420);
        let s_o = tt.add_stop(
            StopId::new("sch").unwrap(),
            "Schifferstadt",
            co.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_m = tt.add_stop(
            StopId::new("ma").unwrap(),
            "Mannheim",
            cm.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_stutt_surf = tt.add_stop(
            StopId::new("stutt_surf").unwrap(),
            "Stuttgart Hbf",
            cs.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_stutt_tief = tt.add_stop(
            StopId::new("stutt_tief").unwrap(),
            "Stuttgart Hbf (tief)",
            cs.clone(),
            LevelTag::Tief,
            120,
            true,
        );
        let s_boeb = tt.add_stop(
            StopId::new("boeb").unwrap(),
            "Boeblingen",
            cb.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_d = tt.add_stop(
            StopId::new("bond").unwrap(),
            "Bondorf",
            cd.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        tt.add_footpath(s_stutt_surf, s_stutt_tief, 720, true, true);
        tt.close_footpaths();

        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "S3",
                "S",
                false,
                op.clone(),
                mk_uid("S3", &co, &cm),
                false,
            ),
            vec![vst(s_o, 1, 10_000, 10_000), vst(s_m, 2, 10_900, 10_900)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "ICE 22",
                "ICE",
                true,
                op.clone(),
                mk_uid("ICE 22", &cm, &cs),
                false,
            ),
            vec![
                vst(s_m, 1, 11_500, 11_500),
                vst(s_stutt_surf, 2, 13_900, 13_900),
            ],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "S1",
                "S",
                false,
                op.clone(),
                mk_uid("S1", &cs, &cb),
                false,
            ),
            vec![
                vst(s_stutt_tief, 1, 14_700, 14_700),
                vst(s_boeb, 2, 15_900, 15_900),
            ],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "MEX14",
                "RE",
                false,
                op.clone(),
                mk_uid("MEX14", &cs, &cd),
                false,
            ),
            vec![
                vst(s_stutt_surf, 1, 14_800, 14_800),
                vst(s_boeb, 2, 16_400, 16_400),
                vst(s_d, 3, 17_800, 17_800),
            ],
            Vec::new(),
            RealtimeState::Scheduled,
        );

        let dest_map = HashMap::from([(s_d, 0u32)]);
        let mut meta_cache = HashMap::new();
        // Materialize ONLY the 4-leg S3 -> ICE 22 -> S1 -> MEX14 detour (simulating
        // wide-window RAPTOR dropping the 3-leg direct shortcut from its pool).
        let raw_4leg = RawDestCandidate {
            chain: vec![(0, 0, 1), (1, 0, 1), (2, 0, 1), (3, 1, 2)],
            leg_meta: vec![(0, false), (420, false), (720, false), (420, false)],
            dest_stop: s_d,
            origin_access_sec: 0,
            eff_arr_sec: 17_800,
            transfers: 3,
            risk_upper_bound: 0,
            from_static_pass: false,
            k_sweep_scale_bps: 10_000,
            k_sweep_scale: 1.0,
        };
        let cand_4leg =
            materialize_raw_candidate(&tt, &raw_4leg, &dest_map, WalkPace::Normal, &mut meta_cache)
                .unwrap();
        assert_eq!(cand_4leg.legs.len(), 4);

        let collapsed = collapse_self_shortcuts(
            &tt,
            &NoForecastSource,
            &co,
            WalkPace::Normal,
            vec![cand_4leg],
        );
        let pruned = prune_redundant_shortcuts(deduplicate_candidates(collapsed), WalkPace::Normal);
        assert_eq!(pruned.len(), 1);
        let c = &pruned[0];
        let lines: Vec<&str> = c.legs.iter().map(|l| l.line_name.as_str()).collect();
        assert_eq!(lines, vec!["S3", "ICE 22", "MEX14"]);
        assert_eq!(c.transfers, 2);
        assert_eq!(c.legs[2].board_stop_idx, s_stutt_surf);
        assert_eq!(c.legs[2].board_seq, 1);
        assert_eq!(c.legs[2].sched_dep.get(), 14_800);
        assert_eq!(c.legs[2].transfer_walk_before_sec, 420);
        assert_eq!(c.transit_keys.len(), 3);

        // Also ensure full discover_candidates yields only the clean 3-leg shortcut.
        let req = QueryRequest {
            origin: co,
            destination: cd,
            min_dep: SchedEpoch::from_utc(9_500),
            max_dep: SchedEpoch::from_utc(10_500),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 4,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        let cands =
            discover_candidates(&tt, &NoForecastSource, &req, &RaptorConfig::default()).unwrap();
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].legs.len(), 3);
    }

    #[test]
    fn f2_prunes_unavailable_skipped_leg_overshoot_backtrack() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopRt, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("rv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let co = SyntheticTimetable::cluster("stutt").unwrap();
        let cd = SyntheticTimetable::cluster("bond").unwrap();
        let ce = SyntheticTimetable::cluster("eut").unwrap();

        let mk_uid = |line: &str| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "RE".to_string(),
                line_token: line.to_string(),
                origin_cluster: co.clone(),
                dest_cluster: cd.clone(),
                service_date: "2026-12-22".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };
        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };

        let mut tt = SyntheticTimetable::new().with_policy(120, 120);
        let s_o = tt.add_stop(
            StopId::new("stutt").unwrap(),
            "Stuttgart",
            co.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_d = tt.add_stop(
            StopId::new("bond").unwrap(),
            "Bondorf",
            cd.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_e = tt.add_stop(
            StopId::new("eut").unwrap(),
            "Eutingen",
            ce.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let skipped = ViewStopRt {
            state: RealtimeState::Skipped,
            arr_delay_sec: None,
            dep_delay_sec: None,
            track_changed: false,
        };
        let sched_rt = ViewStopRt {
            state: RealtimeState::Scheduled,
            arr_delay_sec: Some(0),
            dep_delay_sec: Some(0),
            track_changed: false,
        };
        // RE14a(8z7): Stuttgart (Skipped) -> Bondorf (Skipped) -> Eutingen (Scheduled)
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "RE14a",
                "RE",
                false,
                op.clone(),
                mk_uid("RE14a"),
                false,
            ),
            vec![
                vst(s_o, 1, 10_000, 10_000),
                vst(s_d, 2, 12_400, 12_400),
                vst(s_e, 3, 13_000, 13_000),
            ],
            vec![skipped, skipped, sched_rt],
            RealtimeState::Scheduled,
        );
        // RE14b: Eutingen -> Bondorf (Scheduled)
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "RE14b",
                "RE",
                false,
                op.clone(),
                mk_uid("RE14b"),
                false,
            ),
            vec![vst(s_e, 1, 13_600, 13_600), vst(s_d, 2, 14_200, 14_200)],
            Vec::new(),
            RealtimeState::Scheduled,
        );

        let req = QueryRequest {
            origin: co,
            destination: cd,
            min_dep: SchedEpoch::from_utc(9_500),
            max_dep: SchedEpoch::from_utc(10_500),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 3,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        let cands =
            discover_candidates(&tt, &NoForecastSource, &req, &RaptorConfig::default()).unwrap();
        assert!(
            cands.iter().all(|c| c.legs.len() == 1),
            "unavailable Skipped leg must NOT exempt Bondorf for overshoot-backtrack: {cands:?}"
        );
        assert_eq!(cands.len(), 1);
        assert!(cands[0].legs[0].rt_state.is_unavailable());
    }

    #[test]
    fn resolve_leg_rt_state_preserves_active_perturbations() {
        use RealtimeState::{Cancelled, Delayed, Early, NoData, Scheduled, Skipped};

        // Boarding active perturbation with alighting Scheduled preserves boarding state.
        assert_eq!(
            resolve_leg_rt_state(Delayed(120), Scheduled, Some(120), Some(0)),
            Delayed(120)
        );
        assert_eq!(
            resolve_leg_rt_state(Early(-120), Scheduled, Some(-120), Some(0)),
            Early(-120)
        );
        // Alighting active perturbation with boarding Scheduled preserves alighting state.
        assert_eq!(
            resolve_leg_rt_state(Scheduled, Early(-60), Some(0), Some(-60)),
            Early(-60)
        );
        assert_eq!(
            resolve_leg_rt_state(Scheduled, Delayed(180), Some(0), Some(180)),
            Delayed(180)
        );
        // NoData combinations preserve whichever side carries active RT data.
        assert_eq!(
            resolve_leg_rt_state(NoData, Delayed(120), None, Some(120)),
            Delayed(120)
        );
        assert_eq!(
            resolve_leg_rt_state(Delayed(120), NoData, Some(120), None),
            Delayed(120)
        );
        // Unavailable states always win (boarding first).
        assert_eq!(
            resolve_leg_rt_state(Cancelled, Delayed(120), None, Some(120)),
            Cancelled
        );
        assert_eq!(
            resolve_leg_rt_state(Skipped, Scheduled, None, Some(0)),
            Skipped
        );
        assert_eq!(
            resolve_leg_rt_state(Delayed(120), Cancelled, Some(120), None),
            Cancelled
        );
        assert_eq!(
            resolve_leg_rt_state(Delayed(120), Skipped, Some(120), None),
            Skipped
        );
        // Alighting state derived from dep=0 (e.g. StopEventRt::from_delays) must not mask nonzero arr_delay_sec.
        assert_eq!(
            resolve_leg_rt_state(Scheduled, Scheduled, Some(0), Some(-24)),
            Early(-24)
        );
        assert_eq!(
            resolve_leg_rt_state(NoData, Scheduled, None, Some(-60)),
            Early(-60)
        );
        assert_eq!(
            resolve_leg_rt_state(Early(-42), Scheduled, Some(-42), Some(-54)),
            Early(-54)
        );
        // On-time and missing-data pairs remain unchanged.
        assert_eq!(
            resolve_leg_rt_state(Scheduled, Scheduled, Some(0), Some(0)),
            Scheduled
        );
        assert_eq!(resolve_leg_rt_state(NoData, NoData, None, None), NoData);
        assert_eq!(
            resolve_leg_rt_state(Scheduled, NoData, Some(0), None),
            Scheduled
        );
        assert_eq!(
            resolve_leg_rt_state(NoData, Scheduled, None, Some(0)),
            Scheduled
        );
        assert_eq!(
            resolve_leg_rt_state(Delayed(240), Delayed(300), Some(240), Some(300)),
            Delayed(300)
        );
        // Active boarding perturbation survives TrackChanged alighting (track_changed bool carries platform swap).
        assert_eq!(
            resolve_leg_rt_state(Delayed(120), RealtimeState::TrackChanged, Some(120), None),
            Delayed(120)
        );
        assert_eq!(
            resolve_leg_rt_state(Early(-60), RealtimeState::TrackChanged, Some(-60), None),
            Early(-60)
        );
        assert_eq!(
            resolve_leg_rt_state(Scheduled, RealtimeState::TrackChanged, Some(0), None),
            RealtimeState::TrackChanged
        );
        // Onward departure delay leaked into alight_rt.state must be refined using arr_delay_sec == Some(0).
        assert_eq!(
            resolve_leg_rt_state(Delayed(120), Delayed(300), Some(120), Some(0)),
            Delayed(120)
        );
        assert_eq!(
            resolve_leg_rt_state(Scheduled, Delayed(300), Some(0), Some(0)),
            Scheduled
        );
        assert_eq!(
            resolve_leg_rt_state(NoData, Delayed(300), None, Some(0)),
            Scheduled
        );

        // End-to-end check through `discover_candidates` + `materialize_raw_candidate`:
        // ICE 42 departs +120s delayed and arrives on time (0s) -> leg rt_state is Delayed(120).
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopRt, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let co = SyntheticTimetable::cluster("c_o").unwrap();
        let cd = SyntheticTimetable::cluster("c_d").unwrap();
        let mk_uid = |line: &str| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "ICE".to_string(),
                line_token: line.to_string(),
                origin_cluster: co.clone(),
                dest_cluster: cd.clone(),
                service_date: "2026-12-23".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };
        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };
        let mut tt = SyntheticTimetable::new();
        let s_o = tt.add_stop(
            StopId::new("O").unwrap(),
            "Origin",
            co.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_d = tt.add_stop(
            StopId::new("D").unwrap(),
            "Dest",
            cd.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "ICE 42",
                "ICE",
                true,
                op.clone(),
                mk_uid("ICE42_delayed_dep"),
                false,
            ),
            vec![vst(s_o, 1, 10_000, 10_000), vst(s_d, 2, 13_600, 13_600)],
            vec![
                ViewStopRt {
                    state: Delayed(120),
                    arr_delay_sec: Some(120),
                    dep_delay_sec: Some(120),
                    track_changed: false,
                },
                ViewStopRt {
                    state: Scheduled,
                    arr_delay_sec: Some(0),
                    dep_delay_sec: Some(0),
                    track_changed: false,
                },
            ],
            Delayed(120),
        );
        let req = QueryRequest {
            origin: co,
            destination: cd,
            min_dep: SchedEpoch::from_utc(9_500),
            max_dep: SchedEpoch::from_utc(10_500),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 1,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        let cands =
            discover_candidates(&tt, &NoForecastSource, &req, &RaptorConfig::default()).unwrap();
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].legs[0].dep_delay_sec, Some(120));
        assert_eq!(cands[0].legs[0].arr_delay_sec, Some(0));
        assert_eq!(cands[0].legs[0].rt_state, Delayed(120));
    }

    #[test]
    fn discover_candidates_prunes_multi_day_layover_while_keeping_overnight() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let co = SyntheticTimetable::cluster("c_o").unwrap();
        let ch = SyntheticTimetable::cluster("c_h").unwrap();
        let cd = SyntheticTimetable::cluster("c_d").unwrap();
        let mk_uid = |line: &str| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "ICE".to_string(),
                line_token: line.to_string(),
                origin_cluster: co.clone(),
                dest_cluster: cd.clone(),
                service_date: "2026-12-23".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };
        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };
        let mut tt = SyntheticTimetable::new().with_policy(180, 180);
        let s_o = tt.add_stop(
            StopId::new("O").unwrap(),
            "Origin",
            co.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_h = tt.add_stop(
            StopId::new("H").unwrap(),
            "Hub",
            ch,
            LevelTag::Surface,
            0,
            true,
        );
        let s_d = tt.add_stop(
            StopId::new("D").unwrap(),
            "Dest",
            cd.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        tt.add_footpath(s_h, s_h, 180, false, true);

        // Feeder RE4: 22:00 -> 22:10
        let feeder_dep = 10_000;
        let feeder_arr = feeder_dep + 600;
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "RE4",
                "RE",
                false,
                op.clone(),
                mk_uid("RE4_feeder"),
                false,
            ),
            vec![
                vst(s_o, 1, feeder_dep, feeder_dep),
                vst(s_h, 2, feeder_arr, feeder_arr),
            ],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        // Three onward ICE 28 trips from Hub -> Dest (wait 20m, 8h overnight, 45h multi-day).
        for (name, wait_sec) in [
            ("ICE_20m", 20 * 60),
            ("ICE_8h", 8 * 3600),
            ("ICE_45h", 45 * 3600),
        ] {
            let dep = feeder_arr + wait_sec;
            let arr = dep + 3600;
            tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    name,
                    "ICE",
                    true,
                    op.clone(),
                    mk_uid(name),
                    false,
                ),
                vec![vst(s_h, 1, dep, dep), vst(s_d, 2, arr, arr)],
                Vec::new(),
                RealtimeState::Scheduled,
            );
        }

        let req = QueryRequest {
            origin: co,
            destination: cd,
            min_dep: SchedEpoch::from_utc(feeder_dep - 600),
            max_dep: SchedEpoch::from_utc(feeder_dep + 600),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 2,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };

        // Use wide risk slack so all three onward legs would survive Pareto dominance if uncapped.
        let capped_cfg = RaptorConfig {
            risk_slack_sec: 72 * 3600,
            ..RaptorConfig::default()
        };
        let capped = discover_candidates(&tt, &NoForecastSource, &req, &capped_cfg).unwrap();
        let capped_second_legs: Vec<&str> = capped
            .iter()
            .filter_map(|c| c.legs.get(1).map(|l| l.line_name.as_str()))
            .collect();
        assert!(
            capped_second_legs.contains(&"ICE_20m"),
            "short transfer must be kept: {capped_second_legs:?}"
        );
        assert!(
            capped_second_legs.contains(&"ICE_8h"),
            "legitimate 8h overnight transfer must be kept: {capped_second_legs:?}"
        );
        assert!(
            !capped_second_legs.contains(&"ICE_45h"),
            "45h multi-day layover must be pruned: {capped_second_legs:?}"
        );

        let uncapped_cfg = RaptorConfig {
            risk_slack_sec: 72 * 3600,
            max_transfer_wait_sec: None,
            ..RaptorConfig::default()
        };
        let uncapped = discover_candidates(&tt, &NoForecastSource, &req, &uncapped_cfg).unwrap();
        let uncapped_second_legs: Vec<&str> = uncapped
            .iter()
            .filter_map(|c| c.legs.get(1).map(|l| l.line_name.as_str()))
            .collect();
        assert!(
            uncapped_second_legs.contains(&"ICE_45h"),
            "disabling max_transfer_wait_sec must restore long layover: {uncapped_second_legs:?}"
        );
    }

    #[test]
    fn max_transfer_wait_boundary_exact_match_and_plus_one() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let co = SyntheticTimetable::cluster("c_o").unwrap();
        let ch = SyntheticTimetable::cluster("c_h").unwrap();
        let cd = SyntheticTimetable::cluster("c_d").unwrap();
        let mk_uid = |line: &str| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "ICE".to_string(),
                line_token: line.to_string(),
                origin_cluster: co.clone(),
                dest_cluster: cd.clone(),
                service_date: "2026-12-23".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };
        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };
        let walk_sec = 180u32;
        let max_wait = 3_600i64;
        let mut tt = SyntheticTimetable::new().with_policy(walk_sec, walk_sec);
        let s_o = tt.add_stop(
            StopId::new("O").unwrap(),
            "Origin",
            co.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_h = tt.add_stop(
            StopId::new("H").unwrap(),
            "Hub",
            ch,
            LevelTag::Surface,
            0,
            true,
        );
        let s_d = tt.add_stop(
            StopId::new("D").unwrap(),
            "Dest",
            cd.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        tt.add_footpath(s_h, s_h, walk_sec, false, true);
        let feeder_dep = 10_000i64;
        let feeder_arr = 10_600i64;
        let ready_sec = feeder_arr + i64::from(walk_sec);
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "RE_F",
                "RE",
                false,
                op.clone(),
                mk_uid("RE_F"),
                false,
            ),
            vec![
                vst(s_o, 1, feeder_dep, feeder_dep),
                vst(s_h, 2, feeder_arr, feeder_arr),
            ],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        for (name, extra_sec) in [("ICE_EXACT", 0i64), ("ICE_PLUS_ONE", 1i64)] {
            let dep = ready_sec + max_wait + extra_sec;
            let arr = dep + 1_200;
            tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    name,
                    "ICE",
                    true,
                    op.clone(),
                    mk_uid(name),
                    false,
                ),
                vec![vst(s_h, 1, dep, dep), vst(s_d, 2, arr, arr)],
                Vec::new(),
                RealtimeState::Scheduled,
            );
        }
        let req = QueryRequest {
            origin: co,
            destination: cd,
            min_dep: SchedEpoch::from_utc(feeder_dep - 60),
            max_dep: SchedEpoch::from_utc(feeder_dep + 60),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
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
            risk_slack_sec: 72 * 3600,
            max_transfer_wait_sec: Some(max_wait),
            k_sweep_scales: vec![1.0],
            static_k_sweep_scales: vec![1.0],
            ..RaptorConfig::default()
        };
        let cands = discover_candidates(&tt, &NoForecastSource, &req, &cfg).unwrap();
        let second_legs: Vec<&str> = cands
            .iter()
            .filter_map(|c| c.legs.get(1).map(|l| l.line_name.as_str()))
            .collect();
        assert_eq!(second_legs, vec!["ICE_EXACT"]);
    }

    #[test]
    fn seed_dest_frontier_respects_max_transfer_wait_sec() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let co = SyntheticTimetable::cluster("c_o").unwrap();
        let ch1 = SyntheticTimetable::cluster("c_h1").unwrap();
        let ch2 = SyntheticTimetable::cluster("c_h2").unwrap();
        let cm = SyntheticTimetable::cluster("c_m").unwrap();
        let cd = SyntheticTimetable::cluster("c_d").unwrap();
        let mk_uid = |line: &str| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "ICE".to_string(),
                line_token: line.to_string(),
                origin_cluster: co.clone(),
                dest_cluster: cd.clone(),
                service_date: "2026-12-23".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };
        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };
        let mut tt = SyntheticTimetable::new().with_policy(0, 0);
        let s_o = tt.add_stop(
            StopId::new("O").unwrap(),
            "Origin",
            co.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_h1 = tt.add_stop(
            StopId::new("H1").unwrap(),
            "Hub1",
            ch1,
            LevelTag::Surface,
            0,
            true,
        );
        let s_h2 = tt.add_stop(
            StopId::new("H2").unwrap(),
            "Hub2",
            ch2,
            LevelTag::Surface,
            0,
            true,
        );
        let s_m = tt.add_stop(
            StopId::new("M").unwrap(),
            "Mid",
            cm,
            LevelTag::Surface,
            0,
            true,
        );
        let s_d = tt.add_stop(
            StopId::new("D").unwrap(),
            "Dest",
            cd.clone(),
            LevelTag::Surface,
            0,
            true,
        );

        // No direct train (so `r1.dest_labels.is_empty()` triggers `seed_dest_frontier`).
        // Later-departing 1-transfer path has a 13h wait (> 12h cap) but arrives at 58_400.
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "F_LATE",
                "RE",
                false,
                op.clone(),
                mk_uid("F_LATE"),
                false,
            ),
            vec![vst(s_o, 1, 10_500, 10_500), vst(s_h1, 2, 11_000, 11_000)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "EXP_13H",
                "ICE",
                true,
                op.clone(),
                mk_uid("EXP_13H"),
                false,
            ),
            vec![vst(s_h1, 1, 57_800, 57_800), vst(s_d, 2, 58_400, 58_400)],
            Vec::new(),
            RealtimeState::Scheduled,
        );

        // Earlier-departing valid 2-transfer path has <= 3.1h waits (well under 12h),
        // arriving at 62_000 (> 58_400 + 45m slack). An unguarded seed from EXP_13H would
        // spuriously prune this valid itinerary.
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "F_EARLY",
                "RE",
                false,
                op.clone(),
                mk_uid("F_EARLY"),
                false,
            ),
            vec![vst(s_o, 1, 10_000, 10_000), vst(s_h2, 2, 11_000, 11_000)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "MID_LEG",
                "RE",
                false,
                op.clone(),
                mk_uid("MID_LEG"),
                false,
            ),
            vec![vst(s_h2, 1, 22_000, 22_000), vst(s_m, 2, 40_000, 40_000)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "LAST_LEG",
                "RE",
                false,
                op.clone(),
                mk_uid("LAST_LEG"),
                false,
            ),
            vec![vst(s_m, 1, 51_000, 51_000), vst(s_d, 2, 62_000, 62_000)],
            Vec::new(),
            RealtimeState::Scheduled,
        );

        let req = QueryRequest {
            origin: co,
            destination: cd,
            min_dep: SchedEpoch::from_utc(9_500),
            max_dep: SchedEpoch::from_utc(11_000),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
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
            enable_corridor_pruning: true,
            risk_slack_sec: 45 * 60,
            max_transfer_wait_sec: Some(DEFAULT_MAX_TRANSFER_WAIT_SEC),
            ..RaptorConfig::default()
        };
        let cands = discover_candidates(&tt, &NoForecastSource, &req, &cfg).unwrap();
        assert_eq!(
            cands.len(),
            1,
            "valid 2-transfer path must survive: {cands:?}"
        );
        let lines: Vec<&str> = cands[0].legs.iter().map(|l| l.line_name.as_str()).collect();
        assert_eq!(lines, vec!["F_EARLY", "MID_LEG", "LAST_LEG"]);
    }

    #[test]
    fn collapse_self_shortcuts_preserves_perturbed_rt_state() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopRt, ViewStopTime};
        use rtr_core::LevelTag;

        let op = OperatorUid::from_parts(
            &FeedId::new("rv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let co = SyntheticTimetable::cluster("c_o").unwrap();
        let ch = SyntheticTimetable::cluster("c_h").unwrap();
        let cd = SyntheticTimetable::cluster("c_d").unwrap();
        let mk_uid = |line: &str| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "RE".to_string(),
                line_token: line.to_string(),
                origin_cluster: co.clone(),
                dest_cluster: cd.clone(),
                service_date: "2026-12-23".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };
        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };
        let mut tt = SyntheticTimetable::new().with_policy(120, 120);
        let s_o = tt.add_stop(
            StopId::new("O").unwrap(),
            "Origin",
            co.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_h = tt.add_stop(
            StopId::new("H").unwrap(),
            "Hub",
            ch,
            LevelTag::Surface,
            0,
            true,
        );
        let s_m = tt.add_stop(
            StopId::new("M").unwrap(),
            "Mid",
            SyntheticTimetable::cluster("c_m").unwrap(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_d = tt.add_stop(
            StopId::new("D").unwrap(),
            "Dest",
            cd.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        tt.add_footpath(s_h, s_h, 120, false, true);
        tt.add_footpath(s_m, s_m, 120, false, true);

        // Trip 0 (T_X): O (Delayed +120s) -> H (Scheduled 0s) -> M (Scheduled 0s)
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "RE_X",
                "RE",
                false,
                op.clone(),
                mk_uid("RE_X"),
                false,
            ),
            vec![
                vst(s_o, 1, 10_000, 10_000),
                vst(s_h, 2, 10_600, 10_600),
                vst(s_m, 3, 11_200, 11_200),
            ],
            vec![
                ViewStopRt {
                    state: RealtimeState::Delayed(120),
                    arr_delay_sec: Some(120),
                    dep_delay_sec: Some(120),
                    track_changed: false,
                },
                ViewStopRt {
                    state: RealtimeState::Scheduled,
                    arr_delay_sec: Some(0),
                    dep_delay_sec: Some(0),
                    track_changed: false,
                },
                ViewStopRt {
                    state: RealtimeState::Scheduled,
                    arr_delay_sec: Some(0),
                    dep_delay_sec: Some(0),
                    track_changed: false,
                },
            ],
            RealtimeState::Delayed(120),
        );
        // Trip 1 (T_HOP): M -> H (intermediate hop to collapse away)
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "S_HOP",
                "S",
                false,
                op.clone(),
                mk_uid("S_HOP"),
                false,
            ),
            vec![vst(s_m, 1, 11_500, 11_500), vst(s_h, 2, 12_000, 12_000)],
            Vec::new(),
            RealtimeState::Scheduled,
        );
        // Trip 2 (T_Y): H (Delayed +180s) -> D (Scheduled 0s)
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "RE_Y",
                "RE",
                false,
                op.clone(),
                mk_uid("RE_Y"),
                false,
            ),
            vec![vst(s_h, 1, 12_400, 12_400), vst(s_d, 2, 13_200, 13_200)],
            vec![
                ViewStopRt {
                    state: RealtimeState::Delayed(180),
                    arr_delay_sec: Some(180),
                    dep_delay_sec: Some(180),
                    track_changed: false,
                },
                ViewStopRt {
                    state: RealtimeState::Scheduled,
                    arr_delay_sec: Some(0),
                    dep_delay_sec: Some(0),
                    track_changed: false,
                },
            ],
            RealtimeState::Delayed(180),
        );

        let dest_map = HashMap::from([(s_d, 0u32)]);
        let mut meta_cache = HashMap::new();
        let raw_3leg = RawDestCandidate {
            chain: vec![(0, 0, 2), (1, 0, 1), (2, 0, 1)],
            leg_meta: vec![(0, false), (120, false), (120, false)],
            dest_stop: s_d,
            origin_access_sec: 0,
            eff_arr_sec: 13_200,
            transfers: 2,
            risk_upper_bound: 0,
            from_static_pass: false,
            k_sweep_scale_bps: 10_000,
            k_sweep_scale: 1.0,
        };
        let cand_3leg =
            materialize_raw_candidate(&tt, &raw_3leg, &dest_map, WalkPace::Normal, &mut meta_cache)
                .unwrap();
        let collapsed = collapse_self_shortcuts(
            &tt,
            &NoForecastSource,
            &co,
            WalkPace::Normal,
            vec![cand_3leg],
        );
        assert_eq!(collapsed.len(), 1);
        assert_eq!(collapsed[0].legs.len(), 2);
        assert_eq!(collapsed[0].legs[0].rt_state, RealtimeState::Delayed(120));
        assert_eq!(collapsed[0].legs[1].rt_state, RealtimeState::Delayed(180));
    }

    #[test]
    fn temporally_valid_candidate_rejects_backward_arrivals_and_transfers() {
        let mk_leg = |line: &str, dep: i64, arr: i64, rt_dep: Option<i64>, rt_arr: Option<i64>| {
            let base = mk_cand(line, false, dep, arr, rt_arr, 10_000);
            let key = base.transit_keys[0].clone();
            CandidateTransitLeg {
                trip_idx: 0,
                line_name: line.to_string(),
                service_class: "ICE".to_string(),
                is_long_distance: true,
                board_stop_idx: 0,
                alight_stop_idx: 1,
                board_stop: StopId::new("a").unwrap(),
                alight_stop: StopId::new("b").unwrap(),
                board_stop_name: "A".to_string(),
                alight_stop_name: "B".to_string(),
                board_seq: 1,
                alight_seq: 2,
                sched_dep: SchedEpoch::from_utc(dep),
                sched_arr: SchedEpoch::from_utc(arr),
                rt_dep: rt_dep.map(RtEpoch::from_utc),
                rt_arr: rt_arr.map(RtEpoch::from_utc),
                dep_delay_sec: None,
                arr_delay_sec: None,
                rt_state: RealtimeState::NoData,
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
                run_key: key,
            }
        };

        let mut valid = mk_cand("ICE 1", false, 1_000, 2_000, Some(2_100), 10_000);
        valid.legs = vec![mk_leg("ICE 1", 1_000, 2_000, None, Some(2_100))];
        assert!(is_temporally_valid_candidate(&valid));

        // Single leg arriving before departure (eff_arr < eff_dep).
        valid.legs[0].rt_dep = Some(RtEpoch::from_utc(2_500));
        valid.legs[0].rt_arr = Some(RtEpoch::from_utc(2_000));
        assert!(!is_temporally_valid_candidate(&valid));

        // Multi-leg RT-pass transfer where prev_leg.eff_arr > next_leg.eff_dep (Oberhausen->DUS repro).
        let mut backward_transfer = mk_cand("RE 5", false, 1_000, 2_400, Some(2_400), 10_000);
        backward_transfer.legs = vec![
            mk_leg("RE 5", 1_000, 2_000, None, Some(2_500)),
            mk_leg("ICE 10", 2_100, 2_800, Some(1_800), Some(2_800)),
        ];
        assert!(!is_temporally_valid_candidate(&backward_transfer));

        // Overall itinerary arriving before first leg departs (even on static pass).
        let mut backward_overall = mk_cand("RE 5", true, 1_000, 2_400, Some(900), 10_000);
        backward_overall.legs = vec![
            mk_leg("RE 5", 1_000, 1_500, Some(2_000), Some(2_200)),
            mk_leg("ICE 10", 1_600, 1_900, Some(1_600), Some(1_900)),
        ];
        assert!(!is_temporally_valid_candidate(&backward_overall));

        // Schedule-feasible static-pass fallback where live delay breaks the transfer
        // stays visible (so UI warns the traveler) as long as overall arrival >= departure.
        let mut static_warn = mk_cand("RE 5", true, 1_000, 3_000, Some(3_000), 10_000);
        static_warn.legs = vec![
            mk_leg("RE 5", 1_000, 2_000, None, Some(2_700)),
            mk_leg("ICE 10", 2_200, 3_000, None, Some(3_000)),
        ];
        assert!(is_temporally_valid_candidate(&static_warn));
    }

    #[test]
    fn transfer_is_same_platform_requires_known_matching_tracks() {
        use crate::forecast::NoForecastSource;
        use crate::rtr_timetable_adapter::TimetableRtView;
        use chrono::NaiveDate;
        use rtr_core::{LevelTag, OpenLicense, RiskProfile, RouteId, TripId, TzId};
        use rtr_timetable::{
            LocationKind, RawLine, RawStop, RawTrip, RtOverlay, StopIdx, StopTime,
            TimetableBuilder, TransferPolicy,
        };

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "h".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();

        let mk_stop = |b: &mut TimetableBuilder,
                       id: &str,
                       name: &str,
                       lat: f64,
                       lon: f64,
                       plat: Option<&str>| {
            b.add_stop(RawStop {
                feed,
                id: StopId::new(id).unwrap(),
                name: name.to_string(),
                lat,
                lon,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: plat.map(str::to_string),
                global_ref: None,
            })
            .unwrap()
        };
        let s_o = mk_stop(&mut b, "s_o", "Origin", 49.30, 8.30, None);
        let s_hub_no_plat = mk_stop(&mut b, "s_hub_np", "Mannheim Hbf", 49.4793, 8.4689, None);
        let s_hub_gl4 = mk_stop(
            &mut b,
            "s_hub_4",
            "Mannheim Hbf",
            49.4794,
            8.4690,
            Some("4"),
        );
        let s_d = mk_stop(&mut b, "s_d", "Dest", 48.50, 8.80, None);

        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("RE1").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                operator_uid: None,
                agency_name: None,
                short_name: "RE 1".to_string(),
                long_name: "RE 1".to_string(),
                route_type: 106,
                service_class: "RE".to_string(),
                is_long_distance: false,
            })
            .unwrap();
        let st = |t: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(1_766_390_400 + t),
            dep: SchedEpoch::from_utc(1_766_390_400 + t),
            seq,
            pickup: true,
            drop_off: true,
        };
        // Unplatformed transfer at the same StopIdx (`s_hub_np == s_hub_np`, platform_code = None)
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("t_np_1").unwrap(),
            service_date: date,
            short_name: "RE 1".to_string(),
            headsign: "Mannheim".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![(s_o, st(0, 1)), (s_hub_no_plat, st(600, 2))],
        });
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("t_np_2").unwrap(),
            service_date: date,
            short_name: "RE 1".to_string(),
            headsign: "Dest".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![(s_hub_no_plat, st(1200, 1)), (s_d, st(2400, 2))],
        });
        // Platformed transfer on the same track (`Some("4") == Some("4")`)
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("t_p_1").unwrap(),
            service_date: date,
            short_name: "RE 1".to_string(),
            headsign: "Mannheim".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![(s_o, st(3000, 1)), (s_hub_gl4, st(3600, 2))],
        });
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("t_p_2").unwrap(),
            service_date: date,
            short_name: "RE 1".to_string(),
            headsign: "Dest".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![(s_hub_gl4, st(4200, 1)), (s_d, st(5400, 2))],
        });

        let tt = b.build().unwrap();
        let rt = RtOverlay::empty();
        let view = TimetableRtView::new(&tt, &rt);
        let o_clu = tt.cluster_id_of(StopIdx(s_o)).unwrap().clone();
        let d_clu = tt.cluster_id_of(StopIdx(s_d)).unwrap().clone();

        // 1. Same StopIdx with platform_code: None must yield transfer_is_same_platform == false
        let req_np = QueryRequest {
            origin: o_clu.clone(),
            destination: d_clu.clone(),
            min_dep: SchedEpoch::from_utc(1_766_390_400 - 60),
            max_dep: SchedEpoch::from_utc(1_766_390_400 + 60),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 2,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        let cands_np =
            discover_candidates(&view, &NoForecastSource, &req_np, &RaptorConfig::default())
                .unwrap();
        assert_eq!(cands_np.len(), 1);
        assert_eq!(cands_np[0].legs.len(), 2);
        assert!(!cands_np[0].legs[1].transfer_is_same_platform);

        // 2. Same StopIdx with verified matching platform_code: Some("4") yields true
        let req_p = QueryRequest {
            min_dep: SchedEpoch::from_utc(1_766_390_400 + 2900),
            max_dep: SchedEpoch::from_utc(1_766_390_400 + 3100),
            ..req_np
        };
        let cands_p =
            discover_candidates(&view, &NoForecastSource, &req_p, &RaptorConfig::default())
                .unwrap();
        assert_eq!(cands_p.len(), 1);
        assert_eq!(cands_p[0].legs.len(), 2);
        assert!(cands_p[0].legs[1].transfer_is_same_platform);
    }

    #[test]
    fn prunes_origin_backtrack_and_earlier_hub_passthrough_with_negative_guards() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopRt, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("rv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let c_schiff = SyntheticTimetable::cluster("schiff").unwrap();
        let c_speyer = SyntheticTimetable::cluster("speyer").unwrap();
        let c_mann = SyntheticTimetable::cluster("mann").unwrap();
        let c_bond = SyntheticTimetable::cluster("bond").unwrap();

        let mk_uid = |line: &str| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "S".to_string(),
                line_token: line.to_string(),
                origin_cluster: c_schiff.clone(),
                dest_cluster: c_bond.clone(),
                service_date: "2026-12-24".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };
        let vst =
            |stop: u32, seq: u32, arr: i64, dep: i64, pickup: bool, drop_off: bool| ViewStopTime {
                stop,
                seq,
                sched_arr: SchedEpoch::from_utc(arr),
                sched_dep: SchedEpoch::from_utc(dep),
                pickup,
                drop_off,
            };

        let t0 = 1_798_095_000i64; // base epoch
        let m = |min: i64| t0 + min * 60;

        // 1. Live repro: Schifferstadt 07:50 -> Speyer 07:59 -> S3(m3zp) Speyer 08:02
        //    -> Schifferstadt 08:11 -> Mannheim 08:26 -> Bondorf 10:10
        let build_origin_tt = |pickup_at_schiff: bool,
                               skip_schiff_rt: bool,
                               nonstop_express: bool,
                               cancel_m3zp: bool| {
            let mut tt = SyntheticTimetable::new().with_policy(120, 120);
            let s_sch = tt.add_stop(
                StopId::new("schiff").unwrap(),
                "Schifferstadt",
                c_schiff.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let s_sch_p2 = tt.add_stop(
                StopId::new("schiff_p2").unwrap(),
                "Schifferstadt Gl.2",
                c_schiff.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let s_spe = tt.add_stop(
                StopId::new("speyer").unwrap(),
                "Speyer Hbf",
                c_speyer.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let s_man = tt.add_stop(
                StopId::new("mann").unwrap(),
                "Mannheim Hbf",
                c_mann.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let s_bon = tt.add_stop(
                StopId::new("bond").unwrap(),
                "Bondorf",
                c_bond.clone(),
                LevelTag::Surface,
                0,
                true,
            );

            // S3 x75: Schifferstadt (0) -> Speyer (9)
            tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    "S3_x75",
                    "S",
                    false,
                    op.clone(),
                    mk_uid("S3_x75"),
                    false,
                ),
                vec![
                    vst(s_sch, 1, m(0), m(0), true, true),
                    vst(s_spe, 2, m(9), m(9), true, true),
                ],
                vec![ViewStopRt::NO_DATA; 2],
                RealtimeState::NoData,
            );

            // S3 m3zp: Speyer (12) -> [Schifferstadt (21)] -> Mannheim (36)
            let (m3_stops, m3_rt) = if nonstop_express {
                (
                    vec![
                        vst(s_spe, 1, m(12), m(12), true, true),
                        vst(s_man, 2, m(36), m(36), true, true),
                    ],
                    vec![ViewStopRt::NO_DATA; 2],
                )
            } else {
                let sch_rt = if skip_schiff_rt {
                    ViewStopRt {
                        state: RealtimeState::Skipped,
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        track_changed: false,
                    }
                } else {
                    ViewStopRt::NO_DATA
                };
                let trip_rt = if cancel_m3zp {
                    ViewStopRt {
                        state: RealtimeState::Cancelled,
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        track_changed: false,
                    }
                } else {
                    ViewStopRt::NO_DATA
                };
                (
                    vec![
                        vst(s_spe, 1, m(12), m(12), true, true),
                        vst(s_sch_p2, 2, m(21), m(21), pickup_at_schiff, true),
                        vst(s_man, 3, m(36), m(36), true, true),
                    ],
                    if cancel_m3zp {
                        vec![trip_rt; 3]
                    } else {
                        vec![ViewStopRt::NO_DATA, sch_rt, ViewStopRt::NO_DATA]
                    },
                )
            };
            tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    "S3_m3zp",
                    "S",
                    false,
                    op.clone(),
                    mk_uid("S3_m3zp"),
                    false,
                ),
                m3_stops,
                m3_rt,
                if cancel_m3zp {
                    RealtimeState::Cancelled
                } else {
                    RealtimeState::NoData
                },
            );

            // ICE11: Mannheim (46) -> Bondorf (140)
            tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    "ICE11",
                    "ICE",
                    true,
                    op.clone(),
                    mk_uid("ICE11"),
                    false,
                ),
                vec![
                    vst(s_man, 1, m(46), m(46), true, true),
                    vst(s_bon, 2, m(140), m(140), true, true),
                ],
                vec![ViewStopRt::NO_DATA; 2],
                RealtimeState::NoData,
            );
            tt
        };

        let mk_req = |max_min: i64| QueryRequest {
            origin: c_schiff.clone(),
            destination: c_bond.clone(),
            min_dep: SchedEpoch::from_utc(m(-10)),
            max_dep: SchedEpoch::from_utc(m(max_min)),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 4,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        let has_speyer_loop = |cands: &[CandidateItinerary]| {
            cands
                .iter()
                .any(|c| c.legs.iter().any(|l| l.line_name == "S3_x75"))
        };

        // Wide window: Speyer loop pruned, direct S3_m3zp -> ICE11 retained.
        let tt_repro = build_origin_tt(true, false, false, false);
        let cands_wide = discover_candidates(
            &tt_repro,
            &NoForecastSource,
            &mk_req(60),
            &RaptorConfig::default(),
        )
        .unwrap();
        assert!(!has_speyer_loop(&cands_wide));
        assert!(
            cands_wide
                .iter()
                .any(|c| c.legs.len() == 2 && c.legs[0].line_name == "S3_m3zp")
        );

        // Narrow window where 08:11 > max_dep (08:00): Speyer loop STILL pruned!
        let cands_narrow = discover_candidates(
            &tt_repro,
            &NoForecastSource,
            &mk_req(10),
            &RaptorConfig::default(),
        )
        .unwrap();
        assert!(!has_speyer_loop(&cands_narrow));

        // Negative guards: pickup=false, RT Skipped, and non-stop express stay allowed.
        let tt_no_pickup = build_origin_tt(false, false, false, false);
        let cands_np = discover_candidates(
            &tt_no_pickup,
            &NoForecastSource,
            &mk_req(60),
            &RaptorConfig::default(),
        )
        .unwrap();
        assert!(has_speyer_loop(&cands_np));

        let tt_skipped = build_origin_tt(true, true, false, false);
        let cands_sk = discover_candidates(
            &tt_skipped,
            &NoForecastSource,
            &mk_req(60),
            &RaptorConfig::default(),
        )
        .unwrap();
        assert!(has_speyer_loop(&cands_sk));

        let tt_express = build_origin_tt(true, false, true, false);
        let cands_ex = discover_candidates(
            &tt_express,
            &NoForecastSource,
            &mk_req(60),
            &RaptorConfig::default(),
        )
        .unwrap();
        assert!(has_speyer_loop(&cands_ex));

        // Canceled S3_m3zp calling at Schifferstadt still prunes the useless Speyer loop.
        let tt_cancel = build_origin_tt(true, false, false, true);
        let cands_can = discover_candidates(
            &tt_cancel,
            &NoForecastSource,
            &mk_req(60),
            &RaptorConfig::default(),
        )
        .unwrap();
        assert!(!has_speyer_loop(&cands_can));

        // Direct train (li == 0) passing through a second platform in origin_cluster is KEPT.
        let mut tt_direct = SyntheticTimetable::new().with_policy(120, 120);
        let s_o1 = tt_direct.add_stop(
            StopId::new("schiff").unwrap(),
            "Schifferstadt",
            c_schiff.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_o2 = tt_direct.add_stop(
            StopId::new("schiff_p2").unwrap(),
            "Schifferstadt Gl.2",
            c_schiff.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_m = tt_direct.add_stop(
            StopId::new("mann").unwrap(),
            "Mannheim Hbf",
            c_mann.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_b = tt_direct.add_stop(
            StopId::new("bond").unwrap(),
            "Bondorf",
            c_bond.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        tt_direct.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "DIR1",
                "S",
                false,
                op.clone(),
                mk_uid("DIR1"),
                false,
            ),
            vec![
                vst(s_o1, 1, m(0), m(0), true, true),
                vst(s_o2, 2, m(2), m(2), true, true),
                vst(s_m, 3, m(20), m(20), true, true),
            ],
            vec![ViewStopRt::NO_DATA; 3],
            RealtimeState::NoData,
        );
        tt_direct.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "DIR2",
                "ICE",
                true,
                op.clone(),
                mk_uid("DIR2"),
                false,
            ),
            vec![
                vst(s_m, 1, m(30), m(30), true, true),
                vst(s_b, 2, m(90), m(90), true, true),
            ],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::NoData,
        );
        let cands_dir = discover_candidates(
            &tt_direct,
            &NoForecastSource,
            &mk_req(60),
            &RaptorConfig::default(),
        )
        .unwrap();
        assert!(!cands_dir.is_empty());

        // 2. Earlier-transfer hub pass-through (li > 1):
        //    A -> B (arr 08:00) -> C -> (leg 2 calls at B at b_pass_min, pickup=true, min_tx=5m) -> D
        let check_earlier_hub = |b_pass_min: i64| -> bool {
            let c_a = SyntheticTimetable::cluster("hub_a").unwrap();
            let c_b = SyntheticTimetable::cluster("hub_b").unwrap();
            let c_c = SyntheticTimetable::cluster("hub_c").unwrap();
            let c_d = SyntheticTimetable::cluster("hub_d").unwrap();
            let mut tt = SyntheticTimetable::new().with_policy(300, 300);
            let sa = tt.add_stop(
                StopId::new("a").unwrap(),
                "A",
                c_a.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let sb = tt.add_stop(
                StopId::new("b").unwrap(),
                "B",
                c_b.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let sc = tt.add_stop(
                StopId::new("c").unwrap(),
                "C",
                c_c.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let sd = tt.add_stop(
                StopId::new("d").unwrap(),
                "D",
                c_d.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    "L1",
                    "RE",
                    false,
                    op.clone(),
                    mk_uid("L1"),
                    false,
                ),
                vec![
                    vst(sa, 1, m(0), m(0), true, true),
                    vst(sb, 2, m(10), m(10), true, true),
                ],
                vec![ViewStopRt::NO_DATA; 2],
                RealtimeState::NoData,
            );
            tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    "L2",
                    "RE",
                    false,
                    op.clone(),
                    mk_uid("L2"),
                    false,
                ),
                vec![
                    vst(sb, 1, m(16), m(16), true, true),
                    vst(sc, 2, m(20), m(20), true, true),
                ],
                vec![ViewStopRt::NO_DATA; 2],
                RealtimeState::NoData,
            );
            tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    "L3",
                    "RE",
                    false,
                    op.clone(),
                    mk_uid("L3"),
                    false,
                ),
                vec![
                    vst(sc, 1, m(26), m(26), true, true),
                    vst(sb, 2, m(b_pass_min), m(b_pass_min), true, true),
                    vst(sd, 3, m(60), m(60), true, true),
                ],
                vec![ViewStopRt::NO_DATA; 3],
                RealtimeState::NoData,
            );
            let mk_leg =
                |line: &str, bs: u32, as_: u32, bseq: u32, aseq: u32, dep: i64, arr: i64| {
                    let base = mk_cand(line, false, dep, arr, None, 10_000);
                    CandidateTransitLeg {
                        trip_idx: 0,
                        line_name: line.to_string(),
                        service_class: "RE".to_string(),
                        is_long_distance: false,
                        board_stop_idx: bs,
                        alight_stop_idx: as_,
                        board_stop: StopId::new("a").unwrap(),
                        alight_stop: StopId::new("b").unwrap(),
                        board_stop_name: "A".to_string(),
                        alight_stop_name: "B".to_string(),
                        board_seq: bseq,
                        alight_seq: aseq,
                        sched_dep: SchedEpoch::from_utc(dep),
                        sched_arr: SchedEpoch::from_utc(arr),
                        rt_dep: None,
                        rt_arr: None,
                        dep_delay_sec: None,
                        arr_delay_sec: None,
                        rt_state: RealtimeState::NoData,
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
                        run_key: base.transit_keys[0].clone(),
                    }
                };
            let mut l1 = mk_leg("L1", sa, sb, 1, 2, m(0), m(10));
            l1.trip_idx = 0;
            let mut l2 = mk_leg("L2", sb, sc, 1, 2, m(16), m(20));
            l2.trip_idx = 1;
            let mut l3 = mk_leg("L3", sc, sd, 1, 3, m(26), m(60));
            l3.trip_idx = 2;
            let mut cand = mk_cand("L1", false, m(0), m(60), None, 10_000);
            cand.legs = vec![l1, l2, l3];
            let is_orig = vec![true, false, false, false];
            let is_dest = vec![false, false, false, true];
            let kept = prune_overshoot_backtrack(
                &tt,
                &is_orig,
                &c_a,
                &is_dest,
                &c_d,
                WalkPace::Normal,
                vec![cand],
            );
            !kept.is_empty()
        };

        // At 35m (>= 10m + 5m min_tx): traveler could wait at B -> PRUNED.
        assert!(!check_earlier_hub(35));
        // If pass-through at B were before L1 arrived + min_tx (e.g. 12m < 15m): KEPT.
        assert!(check_earlier_hub(12));
    }

    #[test]
    fn prunes_same_train_bypass_and_post_collapse_sibling_origin() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopRt, ViewStopTime};
        use rtr_core::LevelTag;

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let c_hh = SyntheticTimetable::cluster("hh").unwrap();
        let c_uel = SyntheticTimetable::cluster("uel").unwrap();
        let c_han = SyntheticTimetable::cluster("han").unwrap();
        let mk_uid = |line: &str| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "ICE".to_string(),
                line_token: line.to_string(),
                origin_cluster: c_hh.clone(),
                dest_cluster: c_han.clone(),
                service_date: "2026-12-24".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };
        let vst =
            |stop: u32, seq: u32, arr: i64, dep: i64, pickup: bool, drop_off: bool| ViewStopTime {
                stop,
                seq,
                sched_arr: SchedEpoch::from_utc(arr),
                sched_dep: SchedEpoch::from_utc(dep),
                pickup,
                drop_off,
            };
        let t0 = 1_798_095_000i64;
        let m = |min: i64| t0 + min * 60;

        let mk_leg = |trip_idx: u32,
                      line: &str,
                      bs: u32,
                      as_: u32,
                      bseq: u32,
                      aseq: u32,
                      dep: i64,
                      arr: i64,
                      stay_seated: bool,
                      walk_sec: u32,
                      rt_state: RealtimeState| {
            let base = mk_cand(line, false, dep, arr, None, 10_000);
            CandidateTransitLeg {
                trip_idx,
                line_name: line.to_string(),
                service_class: "ICE".to_string(),
                is_long_distance: true,
                board_stop_idx: bs,
                alight_stop_idx: as_,
                board_stop: StopId::new("a").unwrap(),
                alight_stop: StopId::new("b").unwrap(),
                board_stop_name: "A".to_string(),
                alight_stop_name: "B".to_string(),
                board_seq: bseq,
                alight_seq: aseq,
                sched_dep: SchedEpoch::from_utc(dep),
                sched_arr: SchedEpoch::from_utc(arr),
                rt_dep: None,
                rt_arr: None,
                dep_delay_sec: None,
                arr_delay_sec: None,
                rt_state,
                track_changed: false,
                is_stay_seated_from_prev: stay_seated,
                transfer_walk_before_sec: walk_sec,
                base_transfer_walk_before_sec: walk_sec,
                is_user_override: false,
                default_transfer_walk_before_sec: 0,
                transfer_is_same_platform: false,
                transfer_is_same_island: false,
                transfer_distance_m: None,
                board_pos: None,
                alight_pos: None,
                run_key: base.transit_keys[0].clone(),
            }
        };

        // 1. Final-leg bypass: ICE 20 (HH->Uelzen->Hannover@829) vs exiting at Uelzen to RE2 (Hannover@re2_arr).
        let check_final_bypass = |re2_arr: i64,
                                  drop_off_han: bool,
                                  skip_han_rt: bool,
                                  nonstop: bool,
                                  stay_seated: bool,
                                  cancel_ice: bool| {
            let mut tt = SyntheticTimetable::new().with_policy(180, 180);
            let s_hh = tt.add_stop(
                StopId::new("hh").unwrap(),
                "Hamburg Hbf",
                c_hh.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let s_uel = tt.add_stop(
                StopId::new("uel").unwrap(),
                "Uelzen",
                c_uel.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let s_han = tt.add_stop(
                StopId::new("han").unwrap(),
                "Hannover Hbf",
                c_han.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let (ice_stops, ice_rts) = if nonstop {
                (
                    vec![
                        vst(s_hh, 1, m(0), m(0), true, true),
                        vst(s_uel, 2, m(40), m(42), true, true),
                    ],
                    vec![ViewStopRt::NO_DATA; 2],
                )
            } else {
                let han_rt = if skip_han_rt {
                    ViewStopRt {
                        state: RealtimeState::Skipped,
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        track_changed: false,
                    }
                } else {
                    ViewStopRt::NO_DATA
                };
                (
                    vec![
                        vst(s_hh, 1, m(0), m(0), true, true),
                        vst(s_uel, 2, m(40), m(42), true, true),
                        vst(s_han, 3, m(80), m(84), true, drop_off_han),
                    ],
                    vec![ViewStopRt::NO_DATA, ViewStopRt::NO_DATA, han_rt],
                )
            };
            tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    "ICE20",
                    "ICE",
                    true,
                    op.clone(),
                    mk_uid("ICE20"),
                    false,
                ),
                ice_stops,
                ice_rts,
                if cancel_ice {
                    RealtimeState::Cancelled
                } else {
                    RealtimeState::NoData
                },
            );
            tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    "RE2",
                    "RE",
                    false,
                    op.clone(),
                    mk_uid("RE2"),
                    false,
                ),
                vec![
                    vst(s_uel, 1, m(45), m(45), true, true),
                    vst(s_han, 2, m(re2_arr), m(re2_arr), true, true),
                ],
                vec![ViewStopRt::NO_DATA; 2],
                RealtimeState::NoData,
            );
            let mut cand = mk_cand("ICE20", false, m(0), m(re2_arr), None, 10_000);
            cand.legs = vec![
                mk_leg(
                    0,
                    "ICE20",
                    s_hh,
                    s_uel,
                    1,
                    2,
                    m(0),
                    m(40),
                    false,
                    0,
                    if cancel_ice {
                        RealtimeState::Cancelled
                    } else {
                        RealtimeState::NoData
                    },
                ),
                mk_leg(
                    1,
                    "RE2",
                    s_uel,
                    s_han,
                    1,
                    2,
                    m(45),
                    m(re2_arr),
                    stay_seated,
                    180,
                    RealtimeState::NoData,
                ),
            ];
            let is_dest = vec![false, false, true];
            !prune_same_train_bypass(&tt, &is_dest, &c_han, WalkPace::Fast, vec![cand]).is_empty()
        };

        // RE2 arrives at 106m > ICE 20 at 80m (+26m later) -> PRUNED.
        assert!(!check_final_bypass(106, true, false, false, false, false));
        // Negative guards: faster overtake (75 < 80), drop_off=false, RT Skipped, non-stop, stay_seated, canceled l_i -> KEPT.
        assert!(check_final_bypass(75, true, false, false, false, false));
        assert!(check_final_bypass(106, false, false, false, false, false));
        assert!(check_final_bypass(106, true, true, false, false, false));
        assert!(check_final_bypass(106, true, false, true, false, false));
        assert!(check_final_bypass(106, true, false, false, true, false));
        assert!(check_final_bypass(106, true, false, false, false, true));

        // 2. Mid-leg bypass: S3 (HD->LU Mitte@20->LU Hbf@22) vs exiting at LU Mitte for S6 (LU Hbf@36) -> RE4 (dep@44).
        let c_hd = SyntheticTimetable::cluster("hd").unwrap();
        let c_lum = SyntheticTimetable::cluster("lum").unwrap();
        let c_luh = SyntheticTimetable::cluster("luh").unwrap();
        let c_ka = SyntheticTimetable::cluster("ka").unwrap();
        let check_mid_bypass = |s6_arr: i64| {
            let mut tt = SyntheticTimetable::new().with_policy(300, 300);
            let s_hd = tt.add_stop(
                StopId::new("hd").unwrap(),
                "HD",
                c_hd.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let s_lum = tt.add_stop(
                StopId::new("lum").unwrap(),
                "LU Mitte",
                c_lum.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let s_luh = tt.add_stop(
                StopId::new("luh").unwrap(),
                "LU Hbf",
                c_luh.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            let s_ka = tt.add_stop(
                StopId::new("ka").unwrap(),
                "KA",
                c_ka.clone(),
                LevelTag::Surface,
                0,
                true,
            );
            tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    "S3",
                    "S",
                    false,
                    op.clone(),
                    mk_uid("S3"),
                    false,
                ),
                vec![
                    vst(s_hd, 1, m(0), m(0), true, true),
                    vst(s_lum, 2, m(20), m(20), true, true),
                    vst(s_luh, 3, m(22), m(23), true, true),
                ],
                vec![ViewStopRt::NO_DATA; 3],
                RealtimeState::NoData,
            );
            tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    "S6",
                    "S",
                    false,
                    op.clone(),
                    mk_uid("S6"),
                    false,
                ),
                vec![
                    vst(s_lum, 1, m(34), m(34), true, true),
                    vst(s_luh, 2, m(s6_arr), m(s6_arr), true, true),
                ],
                vec![ViewStopRt::NO_DATA; 2],
                RealtimeState::NoData,
            );
            tt.add_route_with_trip(
                SyntheticTimetable::make_trip_meta(
                    "RE4",
                    "RE",
                    false,
                    op.clone(),
                    mk_uid("RE4"),
                    false,
                ),
                vec![
                    vst(s_luh, 1, m(44), m(44), true, true),
                    vst(s_ka, 2, m(99), m(99), true, true),
                ],
                vec![ViewStopRt::NO_DATA; 2],
                RealtimeState::NoData,
            );
            let mut cand = mk_cand("S3", false, m(0), m(99), None, 10_000);
            cand.legs = vec![
                mk_leg(
                    0,
                    "S3",
                    s_hd,
                    s_lum,
                    1,
                    2,
                    m(0),
                    m(20),
                    false,
                    0,
                    RealtimeState::NoData,
                ),
                mk_leg(
                    1,
                    "S6",
                    s_lum,
                    s_luh,
                    1,
                    2,
                    m(34),
                    m(s6_arr),
                    false,
                    300,
                    RealtimeState::NoData,
                ),
                mk_leg(
                    2,
                    "RE4",
                    s_luh,
                    s_ka,
                    1,
                    2,
                    m(44),
                    m(99),
                    false,
                    300,
                    RealtimeState::NoData,
                ),
            ];
            let is_dest = vec![false, false, false, true];
            !prune_same_train_bypass(&tt, &is_dest, &c_ka, WalkPace::Fast, vec![cand]).is_empty()
        };
        // S6 arrives at 36m >= S3 at 22m, and S3 makes RE4 with larger buffer -> PRUNED.
        assert!(!check_mid_bypass(36));
        // If S6 somehow overtook S3 and arrived at 20m < 22m -> KEPT.
        assert!(check_mid_bypass(20));

        // 3. Post-collapse sibling-cluster origin backtrack (fixes #422 Heidelberg `2586` & Köln `d6lf`):
        //    Leg 0: 19hng (blb6 -> 16a1); Leg 1: mid (16a1 -> ckxl); Leg 2: 17enq (ckxl -> 2586 -> upb).
        //    `collapse_self_shortcuts` splices out `mid`, leaving `19hng -> 17enq` passing sibling `2586`!
        let c_hd_o = SyntheticTimetable::cluster("28v4").unwrap();
        let c_kirch = SyntheticTimetable::cluster("kirch").unwrap();
        let c_schiff = SyntheticTimetable::cluster("bmf0").unwrap();
        let mut tt_sib = SyntheticTimetable::new().with_policy(180, 180);
        let s_blb6 = tt_sib.add_stop(
            StopId::new("blb6").unwrap(),
            "Heidelberg Hbf",
            c_hd_o.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_2586 = tt_sib.add_stop(
            StopId::new("2586").unwrap(),
            "Heidelberg Hbf",
            c_hd_o.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_16a1 = tt_sib.add_stop(
            StopId::new("16a1").unwrap(),
            "Kirchheim",
            c_kirch.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_ckxl = tt_sib.add_stop(
            StopId::new("ckxl").unwrap(),
            "Kirchheim",
            c_kirch.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_upb = tt_sib.add_stop(
            StopId::new("upb").unwrap(),
            "Schifferstadt",
            c_schiff.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        tt_sib.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "19hng",
                "S",
                false,
                op.clone(),
                mk_uid("19hng"),
                false,
            ),
            vec![
                vst(s_blb6, 1, m(0), m(0), true, true),
                vst(s_16a1, 2, m(3), m(3), true, true),
            ],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::NoData,
        );
        tt_sib.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "mid_tr",
                "S",
                false,
                op.clone(),
                mk_uid("mid_tr"),
                false,
            ),
            vec![
                vst(s_16a1, 1, m(10), m(10), true, true),
                vst(s_ckxl, 2, m(12), m(12), true, true),
            ],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::NoData,
        );
        tt_sib.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "17enq",
                "S",
                false,
                op.clone(),
                mk_uid("17enq"),
                false,
            ),
            vec![
                vst(s_ckxl, 1, m(68), m(68), true, true),
                vst(s_2586, 2, m(71), m(73), true, true),
                vst(s_upb, 3, m(106), m(106), true, true),
            ],
            vec![ViewStopRt::NO_DATA; 3],
            RealtimeState::NoData,
        );
        let mut spliced_cand = mk_cand("19hng", false, m(0), m(106), None, 10_000);
        spliced_cand.legs = vec![
            mk_leg(
                0,
                "19hng",
                s_blb6,
                s_16a1,
                1,
                2,
                m(0),
                m(3),
                false,
                0,
                RealtimeState::NoData,
            ),
            mk_leg(
                1,
                "mid_tr",
                s_16a1,
                s_ckxl,
                1,
                2,
                m(10),
                m(12),
                false,
                180,
                RealtimeState::NoData,
            ),
            mk_leg(
                2,
                "17enq",
                s_ckxl,
                s_upb,
                1,
                3,
                m(68),
                m(106),
                false,
                180,
                RealtimeState::NoData,
            ),
        ];
        // Note: simulate post-collapse re-prune pipeline.
        let collapsed = collapse_self_shortcuts(
            &tt_sib,
            &NoForecastSource,
            &c_hd_o,
            WalkPace::Normal,
            vec![spliced_cand],
        );
        let is_orig = vec![true, true, false, false, false];
        let is_dest = vec![false, false, false, false, true];
        let final_kept = prune_overshoot_backtrack(
            &tt_sib,
            &is_orig,
            &c_hd_o,
            &is_dest,
            &c_schiff,
            WalkPace::Normal,
            collapsed,
        );
        assert!(
            final_kept.is_empty(),
            "post-collapse sibling origin pass-through (2586) must be pruned"
        );
    }

    #[test]
    fn delayed_earlier_catch_survives_discover_candidates_and_c14_bypass_pruned() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::{SyntheticTimetable, ViewStopRt, ViewStopTime};
        use rtr_core::{LevelTag, QueryRequest, RiskProfile};

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let c_a = SyntheticTimetable::cluster("a_orig").unwrap();
        let c_h = SyntheticTimetable::cluster("h_mid").unwrap();
        let c_b = SyntheticTimetable::cluster("b_dest").unwrap();
        let mk_uid = |line: &str| {
            JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: "ICE".to_string(),
                line_token: line.to_string(),
                origin_cluster: c_a.clone(),
                dest_cluster: c_b.clone(),
                service_date: "2026-12-24".to_string(),
                disambig: line.to_string(),
            })
            .unwrap()
        };
        let vst = |stop: u32, seq: u32, arr: i64, dep: i64| ViewStopTime {
            stop,
            seq,
            sched_arr: SchedEpoch::from_utc(arr),
            sched_dep: SchedEpoch::from_utc(dep),
            pickup: true,
            drop_off: true,
        };
        let t0 = 1_798_095_000i64;
        let m = |min: i64| t0 + min * 60;

        // 1. End-to-end discover_candidates test for delayed-earlier-catch (fixes #446 P0):
        //    Leg 0 arrives 10:30 (sched & RT).
        //    Leg 1 was scheduled to depart 10:05 (< 10:30!), delayed +40m -> eff_dep 10:45.
        //    10:30 + 3m walk <= 10:45 -> 100% physically valid RT transfer!
        let mut tt = SyntheticTimetable::new().with_policy(180, 180);
        let sa = tt.add_stop(
            StopId::new("sa").unwrap(),
            "A",
            c_a.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let sh = tt.add_stop(
            StopId::new("sh").unwrap(),
            "H",
            c_h.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let sb = tt.add_stop(
            StopId::new("sb").unwrap(),
            "B",
            c_b.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "RE1",
                "RE",
                false,
                op.clone(),
                mk_uid("RE1"),
                false,
            ),
            vec![vst(sa, 1, m(0), m(0)), vst(sh, 2, m(30), m(30))],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::NoData,
        );
        tt.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "ICE10",
                "ICE",
                true,
                op.clone(),
                mk_uid("ICE10"),
                false,
            ),
            vec![vst(sh, 1, m(5), m(5)), vst(sb, 2, m(45), m(45))],
            vec![
                ViewStopRt {
                    state: RealtimeState::Delayed(40 * 60),
                    arr_delay_sec: Some(40 * 60),
                    dep_delay_sec: Some(40 * 60),
                    track_changed: false,
                },
                ViewStopRt {
                    state: RealtimeState::Delayed(40 * 60),
                    arr_delay_sec: Some(40 * 60),
                    dep_delay_sec: Some(40 * 60),
                    track_changed: false,
                },
            ],
            RealtimeState::Delayed(40 * 60),
        );
        let req = QueryRequest {
            origin: c_a.clone(),
            destination: c_b.clone(),
            min_dep: SchedEpoch::from_utc(m(-5)),
            max_dep: SchedEpoch::from_utc(m(15)),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 2,
            risk: RiskProfile::Balanced,
            theta: 0.025,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        let cands =
            discover_candidates(&tt, &NoForecastSource, &req, &RaptorConfig::default()).unwrap();
        let late_catch = cands
            .iter()
            .find(|c| c.legs.len() == 2 && !c.from_static_pass)
            .expect("RT delayed-earlier-catch transfer must survive pruning");
        assert!(late_catch.legs[0].sched_arr.get() > late_catch.legs[1].sched_dep.get());
        assert!(late_catch.legs[0].eff_arr_sec() + 180 <= late_catch.legs[1].eff_dep_sec());

        // 2. c14 static-pass impossible bypass: ICE 12 (Offenburg +21m -> Freiburg +16m)
        //    vs getting off at Offenburg for RE7 (0m, already left 14m before ICE 12 arrives!).
        let mut tt_c14 = SyntheticTimetable::new().with_policy(180, 180);
        let sm = tt_c14.add_stop(
            StopId::new("ma").unwrap(),
            "Mannheim",
            c_a.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let so = tt_c14.add_stop(
            StopId::new("off").unwrap(),
            "Offenburg",
            c_h.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let sf = tt_c14.add_stop(
            StopId::new("fr").unwrap(),
            "Freiburg",
            c_b.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        tt_c14.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "ICE12",
                "ICE",
                true,
                op.clone(),
                mk_uid("ICE12"),
                false,
            ),
            vec![
                vst(sm, 1, m(0), m(0)),
                vst(so, 2, m(53), m(54)),
                vst(sf, 3, m(86), m(88)),
            ],
            vec![
                ViewStopRt {
                    state: RealtimeState::Delayed(23 * 60),
                    arr_delay_sec: Some(23 * 60),
                    dep_delay_sec: Some(23 * 60),
                    track_changed: false,
                },
                ViewStopRt {
                    state: RealtimeState::Delayed(21 * 60),
                    arr_delay_sec: Some(21 * 60),
                    dep_delay_sec: Some(22 * 60),
                    track_changed: false,
                },
                ViewStopRt {
                    state: RealtimeState::Delayed(16 * 60),
                    arr_delay_sec: Some(16 * 60),
                    dep_delay_sec: Some(16 * 60),
                    track_changed: false,
                },
            ],
            RealtimeState::Delayed(21 * 60),
        );
        tt_c14.add_route_with_trip(
            SyntheticTimetable::make_trip_meta(
                "RE7",
                "RE",
                false,
                op.clone(),
                mk_uid("RE7"),
                false,
            ),
            vec![vst(so, 1, m(60), m(60)), vst(sf, 2, m(98), m(98))],
            vec![ViewStopRt::NO_DATA; 2],
            RealtimeState::NoData,
        );
        let mk_c14_leg = |trip_idx: u32,
                          line: &str,
                          bs: u32,
                          as_: u32,
                          bseq: u32,
                          aseq: u32,
                          dep: i64,
                          arr: i64,
                          rt_dep: Option<i64>,
                          rt_arr: Option<i64>| {
            let base = mk_cand(line, true, dep, arr, rt_arr, 10_000);
            CandidateTransitLeg {
                trip_idx,
                line_name: line.to_string(),
                service_class: "ICE".to_string(),
                is_long_distance: true,
                board_stop_idx: bs,
                alight_stop_idx: as_,
                board_stop: StopId::new("a").unwrap(),
                alight_stop: StopId::new("b").unwrap(),
                board_stop_name: "A".to_string(),
                alight_stop_name: "B".to_string(),
                board_seq: bseq,
                alight_seq: aseq,
                sched_dep: SchedEpoch::from_utc(dep),
                sched_arr: SchedEpoch::from_utc(arr),
                rt_dep: rt_dep.map(RtEpoch::from_utc),
                rt_arr: rt_arr.map(RtEpoch::from_utc),
                dep_delay_sec: None,
                arr_delay_sec: None,
                rt_state: RealtimeState::NoData,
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
                run_key: base.transit_keys[0].clone(),
            }
        };
        let mut c14_cand = mk_cand("ICE12", true, m(0), m(98), Some(m(98)), 10_000);
        c14_cand.legs = vec![
            mk_c14_leg(
                0,
                "ICE12",
                sm,
                so,
                1,
                2,
                m(0),
                m(53),
                Some(m(23)),
                Some(m(74)),
            ),
            mk_c14_leg(1, "RE7", so, sf, 1, 2, m(60), m(98), None, None),
        ];
        let is_dest = vec![false, false, true];
        assert!(
            prune_same_train_bypass(&tt_c14, &is_dest, &c_b, WalkPace::Normal, vec![c14_cand])
                .is_empty(),
            "c14 impossible static-pass bypass (ICE 12 +21m -> RE7 already left) must be pruned"
        );

        // Negative guard: if ICE 12 IS actually on time to catch a faster overtake RE7 (arr 98 < ICE 102), KEEP.
        let mut overtake = mk_cand("ICE12", true, m(0), m(98), Some(m(98)), 10_000);
        overtake.legs = vec![
            mk_c14_leg(
                0,
                "ICE12",
                sm,
                so,
                1,
                2,
                m(0),
                m(53),
                Some(m(0)),
                Some(m(53)),
            ),
            mk_c14_leg(1, "RE7", so, sf, 1, 2, m(60), m(98), None, None),
        ];
        assert!(
            !prune_same_train_bypass(&tt_c14, &is_dest, &c_b, WalkPace::Normal, vec![overtake])
                .is_empty(),
            "catchable faster overtake must remain allowed"
        );
    }

    #[test]
    fn display_signature_collapses_whitespace_and_casing_preferring_spaced_label() {
        use crate::forecast::NoForecastSource;
        use crate::timetable_view::SyntheticTimetable;
        use rtr_core::LevelTag;

        let mut tt = SyntheticTimetable::new();
        let c_a = ClusterId::new(ClusterEpoch(1), StopId::new("a").unwrap());
        let c_b = ClusterId::new(ClusterEpoch(1), StopId::new("b").unwrap());
        let sa = tt.add_stop(
            StopId::new("a").unwrap(),
            "A",
            c_a.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let sb = tt.add_stop(
            StopId::new("b").unwrap(),
            "B",
            c_b.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let op_fv = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let op_rv = OperatorUid::from_parts(
            &FeedId::new("rv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let mk_cand_alias = |op: OperatorUid, line: &str, class: &str, t_idx: u32, id: &str| {
            let uid = JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: class.to_string(),
                line_token: line.to_string(),
                origin_cluster: c_a.clone(),
                dest_cluster: c_b.clone(),
                service_date: "2026-12-24".to_string(),
                disambig: id.to_string(),
            })
            .unwrap();
            let rk = TransitRunKey::try_new(
                LegKind::Transit,
                op,
                uid,
                StopId::new("a").unwrap(),
                StopId::new("b").unwrap(),
                SchedEpoch::from_utc(3600),
            )
            .unwrap();
            CandidateItinerary {
                dep_sched: SchedEpoch::from_utc(3600),
                arr_sched: SchedEpoch::from_utc(7200),
                dep_rt: Some(RtEpoch::from_utc(3600)),
                arr_rt: Some(RtEpoch::from_utc(7200)),
                origin_access_sec: 0,
                dest_access_sec: 0,
                transfers: 0,
                transit_keys: vec![rk.clone()],
                legs: vec![CandidateTransitLeg {
                    trip_idx: t_idx,
                    line_name: line.to_string(),
                    service_class: class.to_string(),
                    is_long_distance: true,
                    board_stop_idx: sa,
                    alight_stop_idx: sb,
                    board_stop: StopId::new("a").unwrap(),
                    alight_stop: StopId::new("b").unwrap(),
                    board_stop_name: "A".to_string(),
                    alight_stop_name: "B".to_string(),
                    board_seq: 1,
                    alight_seq: 2,
                    sched_dep: SchedEpoch::from_utc(3600),
                    sched_arr: SchedEpoch::from_utc(7200),
                    rt_dep: Some(RtEpoch::from_utc(3600)),
                    rt_arr: Some(RtEpoch::from_utc(7200)),
                    dep_delay_sec: Some(0),
                    arr_delay_sec: Some(0),
                    rt_state: RealtimeState::Scheduled,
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
                    run_key: rk,
                }],
                from_static_pass: false,
                risk_upper_bound: 0,
                k_sweep_scale_bps: 10_000,
            }
        };
        let c_unspaced = mk_cand_alias(op_rv, "IC87", "ic", 0, "t_rv");
        let c_spaced = mk_cand_alias(op_fv, "IC 87", "IC", 1, "t_fv");
        let out =
            deduplicate_display_candidates(&tt, &NoForecastSource, vec![c_unspaced, c_spaced]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].legs[0].line_name, "IC 87");
    }

    #[test]
    fn prune_same_train_bypass_drops_feeder_when_next_leg_picks_up_at_board_cluster() {
        use crate::timetable_view::SyntheticTimetable;
        use rtr_core::LevelTag;

        let mut tt = SyntheticTimetable::new();
        let c_hh = ClusterId::new(ClusterEpoch(1), StopId::new("hh").unwrap());
        let c_harburg = ClusterId::new(ClusterEpoch(1), StopId::new("har").unwrap());
        let c_stgt = ClusterId::new(ClusterEpoch(1), StopId::new("stgt").unwrap());
        let s_hh = tt.add_stop(
            StopId::new("hh").unwrap(),
            "Hamburg Hbf",
            c_hh.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_har = tt.add_stop(
            StopId::new("har").unwrap(),
            "Harburg",
            c_harburg.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let s_stgt = tt.add_stop(
            StopId::new("stgt").unwrap(),
            "Stuttgart",
            c_stgt.clone(),
            LevelTag::Surface,
            0,
            true,
        );
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let mut mk_trip = |id: &str, line: &str, stops: Vec<(u32, u32, i64, i64)>| {
            let uid = JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: line.into(),
                line_token: line.into(),
                origin_cluster: c_hh.clone(),
                dest_cluster: c_stgt.clone(),
                service_date: "2026-12-24".into(),
                disambig: id.into(),
            })
            .unwrap();
            let vstops = stops
                .into_iter()
                .map(|(stop, seq, arr, dep)| ViewStopTime {
                    stop,
                    seq,
                    sched_arr: SchedEpoch::from_utc(arr),
                    sched_dep: SchedEpoch::from_utc(dep),
                    pickup: true,
                    drop_off: true,
                })
                .collect();
            let (_, tidx) = tt.add_route_with_trip(
                ViewTripMeta {
                    trip_idx: 0,
                    line_name: line.into(),
                    service_class: line.into(),
                    is_long_distance: line.starts_with("ICE"),
                    operator_uid: op.clone(),
                    journey_uid: uid.clone(),
                    is_added_or_duplicated: false,
                    stay_seated_next: None,
                    block_id: None,
                    coupling_peers: Vec::new(),
                },
                vstops,
                Vec::new(),
                RealtimeState::NoData,
            );
            (tidx, uid)
        };
        let (t_s3, u_s3) = mk_trip(
            "s3",
            "S3",
            vec![(s_hh, 0, 1000, 1000), (s_har, 1, 1600, 1600)],
        );
        let (t_ice, u_ice) = mk_trip(
            "ice1079",
            "ICE 1079",
            vec![
                (s_hh, 0, 1200, 1200),
                (s_har, 1, 1900, 1900),
                (s_stgt, 2, 18000, 18000),
            ],
        );
        let leg_s3 = CandidateTransitLeg {
            trip_idx: t_s3,
            line_name: "S3".into(),
            service_class: "S".into(),
            is_long_distance: false,
            board_stop: StopId::new("hh").unwrap(),
            alight_stop: StopId::new("har").unwrap(),
            board_stop_name: "Hamburg Hbf".into(),
            alight_stop_name: "Harburg".into(),
            board_stop_idx: s_hh,
            alight_stop_idx: s_har,
            board_seq: 0,
            alight_seq: 1,
            sched_dep: SchedEpoch::from_utc(1000),
            sched_arr: SchedEpoch::from_utc(1600),
            rt_dep: None,
            rt_arr: None,
            dep_delay_sec: None,
            arr_delay_sec: None,
            rt_state: RealtimeState::NoData,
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
            run_key: TransitRunKey::try_new(
                LegKind::Transit,
                op.clone(),
                u_s3,
                StopId::new("hh").unwrap(),
                StopId::new("har").unwrap(),
                SchedEpoch::from_utc(1000),
            )
            .unwrap(),
        };
        let leg_ice_from_har = CandidateTransitLeg {
            trip_idx: t_ice,
            line_name: "ICE 1079".into(),
            service_class: "ICE".into(),
            is_long_distance: true,
            board_stop: StopId::new("har").unwrap(),
            alight_stop: StopId::new("stgt").unwrap(),
            board_stop_name: "Harburg".into(),
            alight_stop_name: "Stuttgart".into(),
            board_stop_idx: s_har,
            alight_stop_idx: s_stgt,
            board_seq: 1,
            alight_seq: 2,
            sched_dep: SchedEpoch::from_utc(1900),
            sched_arr: SchedEpoch::from_utc(18000),
            rt_dep: None,
            rt_arr: None,
            dep_delay_sec: None,
            arr_delay_sec: None,
            rt_state: RealtimeState::NoData,
            track_changed: false,
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: 180,
            base_transfer_walk_before_sec: 180,
            is_user_override: false,
            default_transfer_walk_before_sec: 180,
            transfer_is_same_platform: false,
            transfer_is_same_island: false,
            transfer_distance_m: None,
            board_pos: None,
            alight_pos: None,
            run_key: TransitRunKey::try_new(
                LegKind::Transit,
                op.clone(),
                u_ice.clone(),
                StopId::new("har").unwrap(),
                StopId::new("stgt").unwrap(),
                SchedEpoch::from_utc(1900),
            )
            .unwrap(),
        };
        let mut leg_ice_direct = leg_ice_from_har.clone();
        leg_ice_direct.board_stop = StopId::new("hh").unwrap();
        leg_ice_direct.board_stop_name = "Hamburg Hbf".into();
        leg_ice_direct.board_stop_idx = s_hh;
        leg_ice_direct.board_seq = 0;
        leg_ice_direct.sched_dep = SchedEpoch::from_utc(1200);
        leg_ice_direct.transfer_walk_before_sec = 0;
        leg_ice_direct.base_transfer_walk_before_sec = 0;
        leg_ice_direct.run_key = TransitRunKey::try_new(
            LegKind::Transit,
            op,
            u_ice,
            StopId::new("hh").unwrap(),
            StopId::new("stgt").unwrap(),
            SchedEpoch::from_utc(1200),
        )
        .unwrap();

        let feeder_bypass = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(1000),
            arr_sched: SchedEpoch::from_utc(18000),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: vec![leg_s3.run_key.clone(), leg_ice_from_har.run_key.clone()],
            legs: vec![leg_s3, leg_ice_from_har],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        let direct = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(1200),
            arr_sched: SchedEpoch::from_utc(18000),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 0,
            transit_keys: vec![leg_ice_direct.run_key.clone()],
            legs: vec![leg_ice_direct],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        let is_dest = vec![false, false, true];
        let out = prune_same_train_bypass(
            &tt,
            &is_dest,
            &c_stgt,
            WalkPace::Normal,
            vec![feeder_bypass, direct],
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].transfers, 0);
        assert_eq!(out[0].legs[0].line_name, "ICE 1079");
    }

    #[test]
    fn format_display_train_label_spaces_unspaced_fv_and_preserves_flx_regional() {
        assert_eq!(format_display_train_label("ICE1651", "ICE"), "ICE 1651");
        assert_eq!(format_display_train_label("ICE1651", "FV"), "ICE 1651");
        assert_eq!(format_display_train_label("ICE1651", "HS"), "ICE 1651");
        assert_eq!(format_display_train_label("ICE1651", ""), "ICE 1651");
        assert_eq!(format_display_train_label("IC0087", "IC"), "IC 87");
        assert_eq!(format_display_train_label("EC8", "EC"), "EC 8");
        assert_eq!(format_display_train_label("EC8", "IC"), "EC 8");
        assert_eq!(format_display_train_label("ECE151", "ECE"), "ECE 151");
        assert_eq!(format_display_train_label("RJX63", "RJX"), "RJX 63");
        assert_eq!(format_display_train_label("000695", "ICE"), "ICE 695");
        assert_eq!(format_display_train_label("FLX30", "FLX"), "FLX30");
        assert_eq!(format_display_train_label("RE1", "RE"), "RE1");
        assert_eq!(format_display_train_label("RB16", "RB"), "RB16");
        assert_eq!(format_display_train_label("S3", "S"), "S3");
        assert_eq!(format_display_train_label("ICE 11", "ICE"), "ICE 11");
    }

    #[test]
    fn prune_city_loopback_drops_frankfurt_ruesselsheim_flughafen_uturn() {
        let mut tt = crate::SyntheticTimetable::new();
        let c_fra_hbf = ClusterId::new(ClusterEpoch(1), StopId::new("fra_hbf").unwrap());
        let c_russelsheim = ClusterId::new(ClusterEpoch(1), StopId::new("ruess").unwrap());
        let c_fra_air = ClusterId::new(ClusterEpoch(1), StopId::new("fra_air").unwrap());
        let c_muc = ClusterId::new(ClusterEpoch(1), StopId::new("muc").unwrap());
        let s_hbf = tt.add_stop(
            StopId::new("fra_hbf").unwrap(),
            "Frankfurt Hbf (tief)",
            c_fra_hbf.clone(),
            rtr_core::LevelTag::Surface,
            0,
            true,
        );
        let s_ruess = tt.add_stop(
            StopId::new("ruess").unwrap(),
            "Rüsselsheim",
            c_russelsheim,
            rtr_core::LevelTag::Surface,
            0,
            true,
        );
        let s_air = tt.add_stop(
            StopId::new("fra_air").unwrap(),
            "Frankfurt(M) Flughafen Fernbf",
            c_fra_air,
            rtr_core::LevelTag::Surface,
            0,
            true,
        );
        let s_muc = tt.add_stop(
            StopId::new("muc").unwrap(),
            "München Hbf",
            c_muc.clone(),
            rtr_core::LevelTag::Surface,
            0,
            true,
        );
        tt.set_stop_coords(s_hbf, 50.107, 8.663);
        tt.set_stop_coords(s_ruess, 49.991, 8.414);
        tt.set_stop_coords(s_air, 50.053, 8.571);
        tt.set_stop_coords(s_muc, 48.140, 11.558);

        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let mk_leg = |trip_idx: u32,
                      line: &str,
                      cls: &str,
                      b_idx: u32,
                      b_id: &str,
                      b_name: &str,
                      a_idx: u32,
                      a_id: &str,
                      a_name: &str,
                      dep: i64,
                      arr: i64| {
            let uid = JourneyUidV2::compute(&JourneyUidKey {
                operator_uid: op.clone(),
                service_class: cls.into(),
                line_token: line.into(),
                origin_cluster: c_fra_hbf.clone(),
                dest_cluster: c_muc.clone(),
                service_date: "2026-12-24".into(),
                disambig: format!("t{trip_idx}"),
            })
            .unwrap();
            let bs = StopId::new(b_id).unwrap();
            let as_ = StopId::new(a_id).unwrap();
            let rk = TransitRunKey::try_new(
                LegKind::Transit,
                op.clone(),
                uid,
                bs.clone(),
                as_.clone(),
                SchedEpoch::from_utc(dep),
            )
            .unwrap();
            CandidateTransitLeg {
                trip_idx,
                line_name: line.into(),
                service_class: cls.into(),
                is_long_distance: cls == "ICE",
                board_stop_idx: b_idx,
                alight_stop_idx: a_idx,
                board_stop: bs,
                alight_stop: as_,
                board_stop_name: b_name.into(),
                alight_stop_name: a_name.into(),
                board_seq: 1,
                alight_seq: 2,
                sched_dep: SchedEpoch::from_utc(dep),
                sched_arr: SchedEpoch::from_utc(arr),
                rt_dep: None,
                rt_arr: None,
                dep_delay_sec: None,
                arr_delay_sec: None,
                rt_state: RealtimeState::NoData,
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
                run_key: rk,
            }
        };

        let loopback = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(1000),
            arr_sched: SchedEpoch::from_utc(16000),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 2,
            transit_keys: vec![],
            legs: vec![
                mk_leg(
                    1,
                    "S8",
                    "S",
                    s_hbf,
                    "fra_hbf",
                    "Frankfurt Hbf (tief)",
                    s_ruess,
                    "ruess",
                    "Rüsselsheim",
                    1000,
                    2600,
                ),
                mk_leg(
                    2,
                    "S8",
                    "S",
                    s_ruess,
                    "ruess",
                    "Rüsselsheim",
                    s_air,
                    "fra_air",
                    "Frankfurt(M) Flughafen Fernbf",
                    3000,
                    3800,
                ),
                mk_leg(
                    3,
                    "ICE 623",
                    "ICE",
                    s_air,
                    "fra_air",
                    "Frankfurt(M) Flughafen Fernbf",
                    s_muc,
                    "muc",
                    "München Hbf",
                    4500,
                    16000,
                ),
            ],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        let clean = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(1200),
            arr_sched: SchedEpoch::from_utc(15000),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 0,
            transit_keys: vec![],
            legs: vec![mk_leg(
                4,
                "ICE 621",
                "ICE",
                s_hbf,
                "fra_hbf",
                "Frankfurt Hbf (tief)",
                s_muc,
                "muc",
                "München Hbf",
                1200,
                15000,
            )],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        let out = prune_city_loopback_detours(&tt, vec![loopback.clone(), clean]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].legs[0].line_name, "ICE 621");

        // Adjacent same-city transfer (Frankfurt Hbf -> Frankfurt Flughafen -> München) stays allowed.
        assert!(!candidate_has_non_adjacent_city_loopback(
            &tt,
            &CandidateItinerary {
                dep_sched: SchedEpoch::from_utc(1000),
                arr_sched: SchedEpoch::from_utc(15000),
                dep_rt: None,
                arr_rt: None,
                origin_access_sec: 0,
                dest_access_sec: 0,
                transfers: 1,
                transit_keys: vec![],
                legs: vec![
                    mk_leg(
                        5,
                        "S3",
                        "S",
                        s_hbf,
                        "fra_hbf",
                        "Frankfurt Hbf (tief)",
                        s_air,
                        "fra_air",
                        "Frankfurt(M) Flughafen Fernbf",
                        1000,
                        1800,
                    ),
                    mk_leg(
                        6,
                        "ICE 623",
                        "ICE",
                        s_air,
                        "fra_air",
                        "Frankfurt(M) Flughafen Fernbf",
                        s_muc,
                        "muc",
                        "München Hbf",
                        2400,
                        15000,
                    ),
                ],
                from_static_pass: false,
                risk_upper_bound: 0,
                k_sweep_scale_bps: 10_000,
            }
        ));

        // If ONLY loopback exists, preserve it rather than returning empty.
        let only_loop = prune_city_loopback_detours(&tt, vec![loopback]);
        assert_eq!(only_loop.len(), 1);

        // Homonymous distant cities (Frankfurt(Main) vs Frankfurt(Oder), >40km apart)
        // must NOT trigger a same-city U-turn loopback.
        let s_fra_oder = tt.add_stop(
            StopId::new("fra_oder").unwrap(),
            "Frankfurt (Oder)",
            ClusterId::new(ClusterEpoch(1), StopId::new("fra_oder").unwrap()),
            rtr_core::LevelTag::Surface,
            0,
            true,
        );
        tt.set_stop_coords(s_fra_oder, 52.337, 14.546);
        let s_kassel = tt.add_stop(
            StopId::new("kassel").unwrap(),
            "Kassel-Wilhelmshöhe",
            ClusterId::new(ClusterEpoch(1), StopId::new("kassel").unwrap()),
            rtr_core::LevelTag::Surface,
            0,
            true,
        );
        tt.set_stop_coords(s_kassel, 51.313, 9.446);
        assert!(!candidate_has_non_adjacent_city_loopback(
            &tt,
            &CandidateItinerary {
                dep_sched: SchedEpoch::from_utc(1000),
                arr_sched: SchedEpoch::from_utc(20000),
                dep_rt: None,
                arr_rt: None,
                origin_access_sec: 0,
                dest_access_sec: 0,
                transfers: 1,
                transit_keys: vec![],
                legs: vec![
                    mk_leg(
                        7,
                        "ICE 1",
                        "ICE",
                        s_hbf,
                        "fra_hbf",
                        "Frankfurt Hbf (tief)",
                        s_kassel,
                        "kassel",
                        "Kassel-Wilhelmshöhe",
                        1000,
                        6000,
                    ),
                    mk_leg(
                        8,
                        "ICE 2",
                        "ICE",
                        s_kassel,
                        "kassel",
                        "Kassel-Wilhelmshöhe",
                        s_fra_oder,
                        "fra_oder",
                        "Frankfurt (Oder)",
                        6600,
                        20000,
                    ),
                ],
                from_static_pass: false,
                risk_upper_bound: 0,
                k_sweep_scale_bps: 10_000,
            }
        ));
    }
}
