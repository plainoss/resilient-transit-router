//! Dense-index [`TimetableView`] trait decoupling `rtr-routing` algorithms from
//! concrete timetable storage, plus an in-crate [`SyntheticTimetable`] builder
//! for deterministic unit tests, regression fixtures, and recall proofs.

use std::collections::HashMap;

use rtr_core::{
    ClusterEpoch, ClusterId, JourneyUidV2, LevelTag, OperatorUid, RealtimeState, RtEpoch,
    SchedEpoch, StopId, TicketMode,
};
use rtr_timetable::{haversine_m, rt_overlay::RtCouplingHint};
use serde::{Deserialize, Serialize};

use crate::hub_transfers::ServiceDate;

/// Origin/destination cluster member platform with UNSCALED `access_sec`.
///
/// Same-level platforms default to `0` s; explicit inter-level/elevator edges
/// preserve their exact duration and are NEVER scaled by K-sweep
/// `transfer_time_settings`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ClusterAccess {
    pub stop: u32,
    pub access_sec: u32,
    pub level: LevelTag,
    pub step_free: bool,
}

/// Directed transitively-closed footpath edge (never carries RT data).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ViewFootpath {
    pub to_stop: u32,
    pub walk_sec: u32,
    pub is_inter_level: bool,
    pub step_free: bool,
}

/// Immutable scheduled event metadata for one `(trip, stop_pos)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ViewStopTime {
    pub stop: u32,
    pub seq: u32,
    pub sched_arr: SchedEpoch,
    pub sched_dep: SchedEpoch,
    pub pickup: bool,
    pub drop_off: bool,
}

/// Separate realtime overlay view for one `(trip, stop_pos)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ViewStopRt {
    pub state: RealtimeState,
    pub arr_delay_sec: Option<i32>,
    pub dep_delay_sec: Option<i32>,
    pub track_changed: bool,
}

impl ViewStopRt {
    pub const NO_DATA: Self = Self {
        state: RealtimeState::NoData,
        arr_delay_sec: None,
        dep_delay_sec: None,
        track_changed: false,
    };

    #[inline]
    pub fn rt_arr(self, sched: SchedEpoch) -> Option<RtEpoch> {
        if self.is_unavailable() {
            return None;
        }
        let d = self.arr_delay_sec.or(self.dep_delay_sec)?;
        sched.apply_delay_sec(d)
    }

    #[inline]
    pub fn rt_dep(self, sched: SchedEpoch) -> Option<RtEpoch> {
        if self.is_unavailable() {
            return None;
        }
        let d = self.dep_delay_sec.or(self.arr_delay_sec)?;
        sched.apply_delay_sec(d)
    }

    #[inline]
    pub const fn is_unavailable(self) -> bool {
        self.state.is_unavailable()
    }
}

/// Wing-train coupling kind exposed through [`TimetableView`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewCouplingKind {
    Split,
    Join,
}

/// Static split/join coupling link between two trips at `at_stop`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ViewCoupling {
    pub kind: ViewCouplingKind,
    pub at_stop: u32,
    pub peer_trip: u32,
}

/// Static route/trip metadata required by RAPTOR, mode masking, and dedup.
#[derive(Debug, Clone)]
pub struct ViewTripMeta {
    pub trip_idx: u32,
    pub line_name: String,
    pub service_class: String,
    pub is_long_distance: bool,
    pub operator_uid: OperatorUid,
    pub journey_uid: JourneyUidV2,
    pub is_added_or_duplicated: bool,
    pub stay_seated_next: Option<u32>,
    pub block_id: Option<String>,
    pub coupling_peers: Vec<u32>,
}

/// Check whether a service matches [`TicketMode`]'s allowed class mask.
#[inline]
pub fn mode_allows_service(mode: TicketMode, is_long_distance: bool) -> bool {
    match mode {
        TicketMode::Regional => !is_long_distance,
        TicketMode::Flex | TicketMode::Sparpreis => true,
    }
}

/// Zero-copy borrowed view of one trip's stop-times (either contiguous
/// [`ViewStopTime`]s or split SoA slices from [`rtr_timetable::Timetable`]).
#[derive(Clone, Copy)]
pub enum TripStopTimes<'a> {
    Flat(&'a [ViewStopTime]),
    Split {
        stops: &'a [rtr_timetable::idx::StopIdx],
        times: &'a [rtr_timetable::StopTime],
    },
}

impl<'a> TripStopTimes<'a> {
    #[inline]
    pub fn len(self) -> usize {
        match self {
            Self::Flat(s) => s.len(),
            Self::Split { stops, times } => stops.len().min(times.len()),
        }
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get(self, pos: usize) -> Option<ViewStopTime> {
        match self {
            Self::Flat(s) => s.get(pos).copied(),
            Self::Split { stops, times } => {
                let s = *stops.get(pos)?;
                let st = times.get(pos)?;
                Some(ViewStopTime {
                    stop: s.0,
                    seq: st.seq,
                    sched_arr: st.arr,
                    sched_dep: st.dep,
                    pickup: st.pickup,
                    drop_off: st.drop_off,
                })
            }
        }
    }

    #[inline]
    pub fn stop_at(self, pos: usize) -> Option<u32> {
        match self {
            Self::Flat(s) => s.get(pos).map(|v| v.stop),
            Self::Split { stops, .. } => stops.get(pos).map(|s| s.0),
        }
    }

    #[inline]
    pub fn sched_dep_at(self, pos: usize) -> Option<SchedEpoch> {
        match self {
            Self::Flat(s) => s.get(pos).map(|v| v.sched_dep),
            Self::Split { times, .. } => times.get(pos).map(|st| st.dep),
        }
    }
}

/// Abstract dense-index timetable + realtime overlay view consumed by
/// `rtr-routing`.
pub trait TimetableView: Sync {
    fn n_stops(&self) -> usize;
    fn n_routes(&self) -> usize;
    fn n_trips(&self) -> usize;

    fn stop_id(&self, stop: u32) -> Option<&StopId>;
    fn stop_name(&self, stop: u32) -> &str;
    fn stop_level(&self, stop: u32) -> LevelTag;
    fn cluster_of_stop(&self, stop: u32) -> Option<&ClusterId>;

    /// Expands a cluster ID to ALL served child platform stops with UNSCALED
    /// `access_sec` (`0` on same level; explicit inter-level/elevator seconds
    /// when a platform sits on a different level from the cluster anchor).
    fn cluster_access_stops(&self, cluster: &ClusterId) -> Vec<ClusterAccess>;

    /// Returns `(route_idx, stop_pos)` pairs calling at `stop`.
    fn routes_at_stop(&self, stop: u32) -> Vec<(u32, u32)>;

    /// Ordered stop indices along `route`.
    fn route_stops(&self, route: u32) -> Vec<u32>;

    /// Ordered trip indices along `route`.
    fn route_trips(&self, route: u32) -> Vec<u32>;

    /// Scheduled stop-event sequence along `trip`.
    fn trip_stop_times(&self, trip: u32) -> Vec<ViewStopTime>;

    /// Realtime overlay state/delays for `(trip, pos)`.
    fn trip_stop_rt(&self, trip: u32, pos: usize) -> ViewStopRt;

    /// Trip-level realtime state (`Added`, `Duplicated`, `Cancelled`, ...).
    fn trip_state(&self, trip: u32) -> RealtimeState;

    /// Static + identity metadata for `trip`.
    fn trip_meta(&self, trip: u32) -> Option<ViewTripMeta>;

    /// Transitively closed directed footpaths leaving `stop`.
    fn footpaths_from(&self, stop: u32) -> Vec<ViewFootpath>;

    /// Base hub/cluster minimum change time (seconds) for an intermediate transfer
    /// between `from_stop` and `to_stop` (before `WalkPace` / K-sweep scaling).
    fn base_transfer_sec(&self, from_stop: u32, to_stop: u32) -> u32;

    /// Global minimum possible transfer penalty (seconds) across all
    /// `TransferPolicy` overrides (used by the admissible backward bound).
    fn min_policy_transfer_sec(&self) -> u32;

    /// Per-request user walk override (base seconds) that applies to an intermediate
    /// transfer between `from_stop` and `to_stop`, if any. Views without user overrides
    /// return `None`.
    #[inline]
    fn user_override_transfer_sec(&self, _from_stop: u32, _to_stop: u32) -> Option<u32> {
        None
    }

    /// Base transfer seconds ignoring any per-request user override (what the transfer
    /// would be by default). Equals [`Self::base_transfer_sec`] when no override applies.
    #[inline]
    fn default_transfer_sec(&self, from_stop: u32, to_stop: u32) -> u32 {
        self.base_transfer_sec(from_stop, to_stop)
    }

    /// Visits every stop whose outgoing horizontal footpaths carry a per-request user
    /// override. The cached static corridor graph is built WITHOUT overrides, so the
    /// corridor layer re-adds these (possibly shorter) footpath edges to stay admissible.
    #[inline]
    fn visit_user_override_stops(&self, _f: &mut dyn FnMut(u32)) {}

    /// Optional stay-seated continuation trip index (`block_id`).
    fn stay_seated_next(&self, trip: u32) -> Option<u32>;

    /// Optional wing-train split/join peer trip indices at `at_stop`.
    fn coupling_peers_at(&self, trip: u32, at_stop: u32) -> Vec<u32>;

    /// Optional track label at `(trip, pos)` for display / oracle normalization.
    fn track_at(&self, _trip: u32, _pos: usize) -> Option<String> {
        None
    }

    // ---- Boarding position & platform/pathway hooks (defaulted for compat) ----

    /// Canonical IFOPT or EVA/UIC identifier for `stop`, if known.
    #[inline]
    fn stop_global_ref(&self, _stop: u32) -> Option<&str> {
        None
    }

    /// Static `platform_code` (or `<island>:<track>`) for `stop`, if known.
    #[inline]
    fn stop_platform_code(&self, _stop: u32) -> Option<&str> {
        None
    }

    /// WGS84 `(lat, lon)` coordinates for `stop`, if known.
    #[inline]
    fn stop_coords(&self, _stop: u32) -> Option<(f64, f64)> {
        None
    }

    /// Contracted GTFS `pathways.txt` length (metres) between `from_stop` and `to_stop`.
    #[inline]
    fn pathway_length_m(&self, _from_stop: u32, _to_stop: u32) -> Option<f32> {
        None
    }

    /// Live quay IFOPT override at `(trip, pos)`, if available.
    #[inline]
    fn platform_ifopt_at(&self, _trip: u32, _pos: usize) -> Option<String> {
        None
    }

    /// Static `platform_code` at `(trip, pos)`.
    #[inline]
    fn static_track_at(&self, trip: u32, pos: usize) -> Option<String> {
        self.trip_stop_at(trip, pos)
            .and_then(|st| self.stop_platform_code(st.stop).map(str::to_string))
    }

    /// Service date of `trip`.
    #[inline]
    fn trip_service_date(&self, _trip: u32) -> Option<ServiceDate> {
        None
    }

    /// Static headsign (`trip_headsign`) of `trip`.
    #[inline]
    fn trip_headsign(&self, _trip: u32) -> Option<&str> {
        None
    }

    /// Static `direction_id` of `trip`.
    #[inline]
    fn trip_direction_id(&self, _trip: u32) -> Option<u8> {
        None
    }

    /// Static split/join couplings involving `trip`.
    #[inline]
    fn trip_couplings(&self, _trip: u32) -> Vec<ViewCoupling> {
        Vec::new()
    }

    /// Live coupling/replacement hints attached to `trip`.
    #[inline]
    fn trip_rt_coupling_hints(&self, _trip: u32) -> Vec<RtCouplingHint> {
        Vec::new()
    }

    /// Whether upstream live vehicle-sequence / consist data is flagged available for `trip`.
    #[inline]
    fn trip_vehicle_sequence_available(&self, _trip: u32) -> Option<bool> {
        None
    }

    /// Cluster display name of `stop`'s cluster, if known.
    #[inline]
    fn cluster_name(&self, _stop: u32) -> Option<&str> {
        None
    }

    /// Canonical display train label for `trip` (incorporating live
    /// `train_number_override` on long-distance Fernverkehr trips when available).
    /// Returns `None` when the adapter has no override beyond `trip_meta().line_name`.
    #[inline]
    fn display_train_label(&self, _trip: u32) -> Option<String> {
        None
    }

    /// Best-available physical transfer distance (metres) between `from_stop` and `to_stop`
    /// (`pathway_length_m` first, then `haversine_m` between stop coordinates).
    #[inline]
    fn transfer_distance_m(&self, from_stop: u32, to_stop: u32) -> Option<f64> {
        if from_stop == to_stop {
            return Some(0.0);
        }
        if let Some(len) = self.pathway_length_m(from_stop, to_stop)
            && len.is_finite()
            && len >= 0.0
        {
            return Some(f64::from(len));
        }
        let (lat1, lon1) = self.stop_coords(from_stop)?;
        let (lat2, lon2) = self.stop_coords(to_stop)?;
        let d = haversine_m(lat1, lon1, lat2, lon2);
        (d.is_finite() && d >= 0.0).then_some(d)
    }

    /// Coordinates of stop at `(trip, pos)`.
    #[inline]
    fn trip_stop_coords(&self, trip: u32, pos: usize) -> Option<(f64, f64)> {
        self.trip_stop_at(trip, pos)
            .and_then(|st| self.stop_coords(st.stop))
    }

    /// Returns `true` when `stop_a` (with optional resolved `track_a`) and `stop_b`
    /// (with optional resolved `track_b`) share the same physical platform island.
    #[inline]
    fn same_island_for_tracks(
        &self,
        _stop_a: u32,
        _track_a: Option<&str>,
        _stop_b: u32,
        _track_b: Option<&str>,
    ) -> bool {
        false
    }

    // ---- Fast zero-allocation / metadata-light hooks (defaulted for compat) ----

    /// Lightweight check for `is_long_distance` without computing `JourneyUidV2`.
    #[inline]
    fn trip_is_long_distance(&self, trip: u32) -> Option<bool> {
        self.trip_meta(trip).map(|m| m.is_long_distance)
    }

    /// Lightweight `JourneyUidV2` lookup without building full `ViewTripMeta`.
    #[inline]
    fn trip_juid(&self, trip: u32) -> Option<JourneyUidV2> {
        self.trip_meta(trip).map(|m| m.journey_uid)
    }

    /// Lightweight check for `is_added_or_duplicated` without computing `JourneyUidV2`.
    #[inline]
    fn trip_is_added_or_duplicated(&self, trip: u32) -> bool {
        self.trip_meta(trip)
            .is_some_and(|m| m.is_added_or_duplicated)
    }

    /// Returns `false` if `trip` is definitely absent from the realtime overlay.
    #[inline]
    fn has_trip_rt(&self, _trip: u32) -> bool {
        true
    }

    /// Returns `false` if the timetable contains no split/join couplings at all.
    #[inline]
    fn has_any_couplings(&self) -> bool {
        true
    }

    /// Returns contiguous `(first_trip, n_trips)` for `route` when available.
    #[inline]
    fn route_trip_range(&self, _route: u32) -> Option<(u32, u32)> {
        None
    }

    /// True if trips in `route` are sorted monotonically in FIFO static departure order.
    #[inline]
    fn route_is_fifo_static(&self, _route: u32) -> bool {
        false
    }

    /// Upper bound (seconds, `>= 0`) on the maximum positive RT delay across all
    /// trips/stops on `route`, used for lossless RT FIFO binary search.
    /// Returns `None` if unknown (caller falls back to scanning from trip offset `0`).
    #[inline]
    fn route_max_pos_delay_sec(&self, _route: u32) -> Option<i32> {
        None
    }

    /// Upper bound (seconds, `>= 0`) on the magnitude of the most negative (early)
    /// RT delay across all trips/stops on `route`, used for lossless FIFO upper
    /// `break` pruning in RAPTOR. Returns `None` if unknown.
    #[inline]
    fn route_max_neg_delay_sec(&self, _route: u32) -> Option<i32> {
        None
    }

    /// Visits trip indices that have realtime overlay records (plus unmatched virtual
    /// trips). Returns `false` if unsupported (caller scans all `0..n_trips()`).
    fn visit_rt_trip_ids(&self, _f: &mut dyn FnMut(u32)) -> bool {
        false
    }

    /// Lightweight `is_long_distance` check for all trips on `route`.
    #[inline]
    fn route_is_long_distance(&self, route: u32) -> Option<bool> {
        self.route_trip_range(route)
            .filter(|&(_, n)| n > 0)
            .and_then(|(first, _)| self.trip_is_long_distance(first))
    }

    /// Number of stops on `route`.
    #[inline]
    fn route_n_stops(&self, route: u32) -> usize {
        self.route_stops(route).len()
    }

    /// Scheduled departure at `(trip, pos)` without allocating the full trip vector.
    #[inline]
    fn trip_sched_dep_at(&self, trip: u32, pos: usize) -> Option<SchedEpoch> {
        self.trip_stop_times(trip).get(pos).map(|st| st.sched_dep)
    }

    /// Single stop-time event at `(trip, pos)` without allocating the full trip vector.
    #[inline]
    fn trip_stop_at(&self, trip: u32, pos: usize) -> Option<ViewStopTime> {
        self.trip_stop_times(trip).get(pos).copied()
    }

    /// Visits `(route_idx, stop_pos)` pairs calling at `stop` without allocating.
    fn visit_routes_at_stop(&self, stop: u32, f: &mut dyn FnMut(u32, u32)) {
        for (r, p) in self.routes_at_stop(stop) {
            f(r, p);
        }
    }

    /// Visits trip indices along `route` without allocating.
    fn visit_route_trips(&self, route: u32, f: &mut dyn FnMut(u32)) {
        for t in self.route_trips(route) {
            f(t);
        }
    }

    /// Visits transitively closed footpaths leaving `stop` without allocating.
    fn visit_footpaths_from(&self, stop: u32, f: &mut dyn FnMut(ViewFootpath)) {
        for fp in self.footpaths_from(stop) {
            f(fp);
        }
    }

    /// Appends scheduled stop-time events of `trip` into `out` (cleared first).
    fn fill_trip_stop_times(&self, trip: u32, out: &mut Vec<ViewStopTime>) {
        out.clear();
        out.extend(self.trip_stop_times(trip));
    }

    /// Optional O(1) dense cluster index for `stop`, letting callers skip
    /// building a per-query `stop -> cluster` table when supported.
    #[inline]
    fn stop_cluster_idx(&self, _stop: u32) -> Option<u32> {
        None
    }

    /// Optional O(1) dense cluster index for a [`ClusterId`], paired with
    /// [`Self::stop_cluster_idx`].
    #[inline]
    fn cluster_idx(&self, _cluster: &ClusterId) -> Option<u32> {
        None
    }

    /// Invokes `f` with a zero-copy [`TripStopTimes`] view of `trip`.
    #[inline]
    fn with_trip_stop_times<R>(&self, trip: u32, f: impl FnOnce(TripStopTimes<'_>) -> R) -> R
    where
        Self: Sized,
    {
        let owned = self.trip_stop_times(trip);
        f(TripStopTimes::Flat(&owned))
    }

    /// Invokes `f` with a zero-copy [`TripStopTimes`] view of trip offset `k`
    /// on contiguous `route`.
    #[inline]
    fn with_route_trip_stop_times<R>(
        &self,
        route: u32,
        k: u32,
        f: impl FnOnce(TripStopTimes<'_>) -> R,
    ) -> R
    where
        Self: Sized,
    {
        if let Some((first, _)) = self.route_trip_range(route) {
            self.with_trip_stop_times(first.saturating_add(k), f)
        } else {
            f(TripStopTimes::Flat(&[]))
        }
    }

    /// Appends coupling peer trip indices at `(trip, at_stop)` into `out` (cleared first).
    fn fill_coupling_peers_at(&self, trip: u32, at_stop: u32, out: &mut Vec<u32>) {
        out.clear();
        out.extend(self.coupling_peers_at(trip, at_stop));
    }

    /// Binary-searches the first trip index offset on `route` whose scheduled
    /// departure at `pos` is `>= min_dep` (only valid when `route_is_fifo_static`).
    fn first_route_trip_at_or_after(
        &self,
        route: u32,
        pos: usize,
        min_dep: SchedEpoch,
    ) -> Option<u32> {
        let (first, n) = self.route_trip_range(route)?;
        let (mut lo, mut hi) = (0u32, n);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let dep = self.trip_sched_dep_at(first.saturating_add(mid), pos)?;
            if dep < min_dep {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Some(lo)
    }

    /// Appends footpaths leaving `stop` into `out` (cleared first).
    fn fill_footpaths_from(&self, stop: u32, out: &mut Vec<ViewFootpath>) {
        out.clear();
        out.extend(self.footpaths_from(stop));
    }

    /// Appends `(route, pos)` pairs calling at `stop` into `out` (cleared first).
    fn fill_routes_at_stop(&self, stop: u32, out: &mut Vec<(u32, u32)>) {
        out.clear();
        out.extend(self.routes_at_stop(stop));
    }
}

/// Deterministic in-crate synthetic timetable implementing [`TimetableView`].
#[derive(Debug, Clone)]
pub struct SyntheticTimetable {
    stops: Vec<SyntheticStop>,
    clusters: HashMap<ClusterId, Vec<ClusterAccess>>,
    routes: Vec<SyntheticRoute>,
    stop_routes: Vec<Vec<(u32, u32)>>,
    trips: Vec<SyntheticTrip>,
    footpaths: Vec<Vec<ViewFootpath>>,
    couplings: HashMap<(u32, u32), Vec<u32>>,
    same_stop_sec: u32,
    same_cluster_sec: u32,
    cluster_overrides: HashMap<ClusterId, u32>,
    stop_coords: HashMap<u32, (f64, f64)>,
}

#[derive(Debug, Clone)]
pub struct SyntheticStop {
    pub id: StopId,
    pub name: String,
    pub cluster: ClusterId,
    pub level: LevelTag,
    pub access_sec: u32,
    pub step_free: bool,
}

#[derive(Debug, Clone)]
pub struct SyntheticRoute {
    pub stops: Vec<u32>,
    pub trips: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct SyntheticTrip {
    pub meta: ViewTripMeta,
    pub stop_times: Vec<ViewStopTime>,
    pub stop_rt: Vec<ViewStopRt>,
    pub state: RealtimeState,
}

impl Default for SyntheticTimetable {
    fn default() -> Self {
        Self::new()
    }
}

impl SyntheticTimetable {
    pub fn new() -> Self {
        Self {
            stops: Vec::new(),
            clusters: HashMap::new(),
            routes: Vec::new(),
            stop_routes: Vec::new(),
            trips: Vec::new(),
            footpaths: Vec::new(),
            couplings: HashMap::new(),
            same_stop_sec: 120,
            same_cluster_sec: 300,
            cluster_overrides: HashMap::new(),
            stop_coords: HashMap::new(),
        }
    }

    pub fn set_stop_coords(&mut self, stop: u32, lat: f64, lon: f64) {
        self.stop_coords.insert(stop, (lat, lon));
    }

    pub fn with_policy(mut self, same_stop_sec: u32, same_cluster_sec: u32) -> Self {
        self.same_stop_sec = same_stop_sec;
        self.same_cluster_sec = same_cluster_sec;
        self
    }

    pub fn set_cluster_override(&mut self, cluster: ClusterId, sec: u32) {
        self.cluster_overrides.insert(cluster, sec);
    }

    pub fn add_stop(
        &mut self,
        id: StopId,
        name: impl Into<String>,
        cluster: ClusterId,
        level: LevelTag,
        access_sec: u32,
        step_free: bool,
    ) -> u32 {
        let idx = self.stops.len() as u32;
        self.stops.push(SyntheticStop {
            id,
            name: name.into(),
            cluster: cluster.clone(),
            level,
            access_sec,
            step_free,
        });
        self.clusters
            .entry(cluster)
            .or_default()
            .push(ClusterAccess {
                stop: idx,
                access_sec,
                level,
                step_free,
            });
        self.stop_routes.push(Vec::new());
        self.footpaths.push(Vec::new());
        idx
    }

    pub fn add_footpath(
        &mut self,
        from: u32,
        to: u32,
        walk_sec: u32,
        is_inter_level: bool,
        step_free: bool,
    ) {
        if let Some(list) = self.footpaths.get_mut(from as usize) {
            list.push(ViewFootpath {
                to_stop: to,
                walk_sec,
                is_inter_level,
                step_free,
            });
        }
    }

    /// Computes Floyd-Warshall-like transitive footpath closure so per-hub
    /// overrides breaking triangle inequality are fully resolved.
    #[allow(clippy::needless_range_loop)]
    pub fn close_footpaths(&mut self) {
        let n = self.stops.len();
        let mut dist: Vec<Vec<Option<ViewFootpath>>> = vec![vec![None; n]; n];
        for (u, edges) in self.footpaths.iter().enumerate() {
            for &e in edges {
                let v = e.to_stop as usize;
                if u == v || v >= n {
                    continue;
                }
                let replace = dist[u][v].is_none_or(|cur| e.walk_sec < cur.walk_sec);
                if replace {
                    dist[u][v] = Some(e);
                }
            }
        }
        for k in 0..n {
            for i in 0..n {
                let Some(ik) = dist[i][k] else {
                    continue;
                };
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let Some(kj) = dist[k][j] else {
                        continue;
                    };
                    let cand_sec = ik.walk_sec.saturating_add(kj.walk_sec);
                    let replace = dist[i][j].is_none_or(|cur| cand_sec < cur.walk_sec);
                    if replace {
                        dist[i][j] = Some(ViewFootpath {
                            to_stop: j as u32,
                            walk_sec: cand_sec,
                            is_inter_level: ik.is_inter_level || kj.is_inter_level,
                            step_free: ik.step_free && kj.step_free,
                        });
                    }
                }
            }
        }
        for (u, row) in dist.into_iter().enumerate() {
            self.footpaths[u] = row.into_iter().flatten().collect();
        }
    }

    pub fn add_route_with_trip(
        &mut self,
        meta_without_idx: ViewTripMeta,
        stop_times: Vec<ViewStopTime>,
        stop_rt: Vec<ViewStopRt>,
        state: RealtimeState,
    ) -> (u32, u32) {
        let trip_idx = self.trips.len() as u32;
        let route_stops: Vec<u32> = stop_times.iter().map(|st| st.stop).collect();
        let route_idx = self.routes.len() as u32;
        for (pos, &s) in route_stops.iter().enumerate() {
            if let Some(sr) = self.stop_routes.get_mut(s as usize) {
                sr.push((route_idx, pos as u32));
            }
        }
        let mut meta = meta_without_idx;
        meta.trip_idx = trip_idx;
        self.routes.push(SyntheticRoute {
            stops: route_stops,
            trips: vec![trip_idx],
        });
        let padded_rt = if stop_rt.len() == stop_times.len() {
            stop_rt
        } else {
            vec![ViewStopRt::NO_DATA; stop_times.len()]
        };
        self.trips.push(SyntheticTrip {
            meta,
            stop_times,
            stop_rt: padded_rt,
            state,
        });
        (route_idx, trip_idx)
    }

    pub fn set_stay_seated(&mut self, from_trip: u32, to_trip: u32) {
        if let Some(t) = self.trips.get_mut(from_trip as usize) {
            t.meta.stay_seated_next = Some(to_trip);
        }
    }

    pub fn add_coupling(&mut self, at_stop: u32, trip_a: u32, trip_b: u32) {
        self.couplings
            .entry((trip_a, at_stop))
            .or_default()
            .push(trip_b);
        self.couplings
            .entry((trip_b, at_stop))
            .or_default()
            .push(trip_a);
    }

    pub fn make_trip_meta(
        line_name: &str,
        service_class: &str,
        is_long_distance: bool,
        operator_uid: OperatorUid,
        journey_uid: JourneyUidV2,
        is_added_or_duplicated: bool,
    ) -> ViewTripMeta {
        ViewTripMeta {
            trip_idx: 0,
            line_name: line_name.to_string(),
            service_class: service_class.to_string(),
            is_long_distance,
            operator_uid,
            journey_uid,
            is_added_or_duplicated,
            stay_seated_next: None,
            block_id: None,
            coupling_peers: Vec::new(),
        }
    }

    /// Helper creating a deterministic synthetic `ClusterId` at epoch 1.
    pub fn cluster(anchor: &str) -> crate::error::Result<ClusterId> {
        let sid = StopId::new(anchor)?;
        Ok(ClusterId::new(ClusterEpoch(1), sid))
    }
}

impl TimetableView for SyntheticTimetable {
    fn n_stops(&self) -> usize {
        self.stops.len()
    }

    fn n_routes(&self) -> usize {
        self.routes.len()
    }

    fn n_trips(&self) -> usize {
        self.trips.len()
    }

    fn stop_id(&self, stop: u32) -> Option<&StopId> {
        self.stops.get(stop as usize).map(|s| &s.id)
    }

    fn stop_name(&self, stop: u32) -> &str {
        self.stops
            .get(stop as usize)
            .map(|s| s.name.as_str())
            .unwrap_or("")
    }

    fn stop_coords(&self, stop: u32) -> Option<(f64, f64)> {
        self.stop_coords.get(&stop).copied()
    }

    fn stop_level(&self, stop: u32) -> LevelTag {
        self.stops
            .get(stop as usize)
            .map(|s| s.level)
            .unwrap_or(LevelTag::Surface)
    }

    fn cluster_of_stop(&self, stop: u32) -> Option<&ClusterId> {
        self.stops.get(stop as usize).map(|s| &s.cluster)
    }

    fn cluster_access_stops(&self, cluster: &ClusterId) -> Vec<ClusterAccess> {
        self.clusters
            .get(cluster)
            .map(|members| {
                members
                    .iter()
                    .copied()
                    .filter(|m| {
                        self.stop_routes
                            .get(m.stop as usize)
                            .is_some_and(|r| !r.is_empty())
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    fn routes_at_stop(&self, stop: u32) -> Vec<(u32, u32)> {
        self.stop_routes
            .get(stop as usize)
            .cloned()
            .unwrap_or_default()
    }

    fn route_stops(&self, route: u32) -> Vec<u32> {
        self.routes
            .get(route as usize)
            .map(|r| r.stops.clone())
            .unwrap_or_default()
    }

    fn route_trips(&self, route: u32) -> Vec<u32> {
        self.routes
            .get(route as usize)
            .map(|r| r.trips.clone())
            .unwrap_or_default()
    }

    fn trip_stop_times(&self, trip: u32) -> Vec<ViewStopTime> {
        self.trips
            .get(trip as usize)
            .map(|t| t.stop_times.clone())
            .unwrap_or_default()
    }

    fn trip_stop_rt(&self, trip: u32, pos: usize) -> ViewStopRt {
        self.trips
            .get(trip as usize)
            .and_then(|t| t.stop_rt.get(pos).copied())
            .unwrap_or(ViewStopRt::NO_DATA)
    }

    fn trip_state(&self, trip: u32) -> RealtimeState {
        self.trips
            .get(trip as usize)
            .map(|t| t.state)
            .unwrap_or(RealtimeState::NoData)
    }

    fn trip_meta(&self, trip: u32) -> Option<ViewTripMeta> {
        self.trips.get(trip as usize).map(|t| t.meta.clone())
    }

    fn footpaths_from(&self, stop: u32) -> Vec<ViewFootpath> {
        self.footpaths
            .get(stop as usize)
            .cloned()
            .unwrap_or_default()
    }

    fn base_transfer_sec(&self, from_stop: u32, to_stop: u32) -> u32 {
        if from_stop == to_stop {
            return self.same_stop_sec;
        }
        let Some(from) = self.stops.get(from_stop as usize) else {
            return self.same_cluster_sec;
        };
        if let Some(to) = self.stops.get(to_stop as usize)
            && from.cluster == to.cluster
            && let Some(&ov) = self.cluster_overrides.get(&from.cluster)
        {
            return ov;
        }
        self.same_cluster_sec
    }

    fn min_policy_transfer_sec(&self) -> u32 {
        let mut m = self.same_stop_sec.min(self.same_cluster_sec);
        for &ov in self.cluster_overrides.values() {
            m = m.min(ov);
        }
        m
    }

    fn stay_seated_next(&self, trip: u32) -> Option<u32> {
        self.trips
            .get(trip as usize)
            .and_then(|t| t.meta.stay_seated_next)
    }

    fn coupling_peers_at(&self, trip: u32, at_stop: u32) -> Vec<u32> {
        self.couplings
            .get(&(trip, at_stop))
            .cloned()
            .unwrap_or_default()
    }

    fn trip_is_long_distance(&self, trip: u32) -> Option<bool> {
        self.trips
            .get(trip as usize)
            .map(|t| t.meta.is_long_distance)
    }

    fn trip_is_added_or_duplicated(&self, trip: u32) -> bool {
        self.trips
            .get(trip as usize)
            .is_some_and(|t| t.meta.is_added_or_duplicated)
    }

    fn has_any_couplings(&self) -> bool {
        !self.couplings.is_empty()
    }

    fn route_n_stops(&self, route: u32) -> usize {
        self.routes.get(route as usize).map_or(0, |r| r.stops.len())
    }

    fn trip_sched_dep_at(&self, trip: u32, pos: usize) -> Option<SchedEpoch> {
        self.trips
            .get(trip as usize)
            .and_then(|t| t.stop_times.get(pos))
            .map(|st| st.sched_dep)
    }

    fn trip_stop_at(&self, trip: u32, pos: usize) -> Option<ViewStopTime> {
        self.trips
            .get(trip as usize)
            .and_then(|t| t.stop_times.get(pos).copied())
    }

    fn visit_routes_at_stop(&self, stop: u32, f: &mut dyn FnMut(u32, u32)) {
        if let Some(list) = self.stop_routes.get(stop as usize) {
            for &(r, p) in list {
                f(r, p);
            }
        }
    }

    fn visit_route_trips(&self, route: u32, f: &mut dyn FnMut(u32)) {
        if let Some(r) = self.routes.get(route as usize) {
            for &t in &r.trips {
                f(t);
            }
        }
    }

    fn visit_footpaths_from(&self, stop: u32, f: &mut dyn FnMut(ViewFootpath)) {
        if let Some(list) = self.footpaths.get(stop as usize) {
            for &fp in list {
                f(fp);
            }
        }
    }

    fn fill_trip_stop_times(&self, trip: u32, out: &mut Vec<ViewStopTime>) {
        out.clear();
        if let Some(t) = self.trips.get(trip as usize) {
            out.extend_from_slice(&t.stop_times);
        }
    }

    #[inline]
    fn with_trip_stop_times<R>(&self, trip: u32, f: impl FnOnce(TripStopTimes<'_>) -> R) -> R {
        let slice = self
            .trips
            .get(trip as usize)
            .map_or(&[][..], |t| t.stop_times.as_slice());
        f(TripStopTimes::Flat(slice))
    }

    fn fill_coupling_peers_at(&self, trip: u32, at_stop: u32, out: &mut Vec<u32>) {
        out.clear();
        if let Some(list) = self.couplings.get(&(trip, at_stop)) {
            out.extend_from_slice(list);
        }
    }

    fn fill_footpaths_from(&self, stop: u32, out: &mut Vec<ViewFootpath>) {
        out.clear();
        if let Some(list) = self.footpaths.get(stop as usize) {
            out.extend_from_slice(list);
        }
    }

    fn fill_routes_at_stop(&self, stop: u32, out: &mut Vec<(u32, u32)>) {
        out.clear();
        if let Some(list) = self.stop_routes.get(stop as usize) {
            out.extend_from_slice(list);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn view_stop_rt_returns_none_when_unavailable() {
        let sched = SchedEpoch::from_utc(1_766_398_800);
        for state in [RealtimeState::Cancelled, RealtimeState::Skipped] {
            let rt = ViewStopRt {
                state,
                arr_delay_sec: Some(240),
                dep_delay_sec: Some(300),
                track_changed: false,
            };
            assert_eq!(rt.rt_arr(sched), None);
            assert_eq!(rt.rt_dep(sched), None);
        }
        let delayed = ViewStopRt {
            state: RealtimeState::Delayed(240),
            arr_delay_sec: Some(240),
            dep_delay_sec: None,
            track_changed: false,
        };
        assert_eq!(
            delayed.rt_dep(sched),
            Some(RtEpoch::from_utc(1_766_398_800 + 240))
        );
        assert_eq!(
            delayed.rt_arr(sched),
            Some(RtEpoch::from_utc(1_766_398_800 + 240))
        );
    }
}
