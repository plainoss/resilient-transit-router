//! The immutable [`Timetable`] and its RAPTOR-friendly lookups.

use std::collections::HashMap;

use chrono::NaiveDate;
use rtr_core::{ClusterEpoch, ClusterId, RouteId, SchedEpoch, StopId, TripId, TzId};

use crate::idx::{BlockIdx, ClusterIdx, FeedIdx, LineIdx, RouteIdx, StopIdx, TripIdx};
use crate::model::{
    Block, Cluster, Coupling, FeedInfo, Footpath, InterLevelEdge, Line, PathwayPrior, Route, Stop,
    StopTime, TransferPolicy, Trip,
};

/// A `(route, position)` pair: route `route` calls at the stop at index `pos`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RouteStop {
    pub route: RouteIdx,
    pub pos: u32,
}

/// Counters describing what the builder dropped or renamed (never silently).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BuildReport {
    pub trips_in: u64,
    pub trips_kept: u64,
    pub trips_rejected_non_monotonic: u64,
    pub trips_rejected_too_short: u64,
    pub stops_deduplicated_cross_feed: u64,
    pub stops_namespaced_on_conflict: u64,
    pub lines_namespaced_on_conflict: u64,
    pub trips_namespaced_on_conflict: u64,
    pub fifo_route_splits: u64,
    pub footpaths_base: u64,
    pub footpaths_closed: u64,
}

/// Immutable, owned, `Send + Sync` timetable over a window of service dates.
///
/// # Immutable-load contract
///
/// A `Timetable` is built once (by `rtr-ingest` or the [`crate::TimetableBuilder`])
/// into fully **owned** heap memory and is never mutated afterwards: there are
/// no interior-mutability cells, no `unsafe`, and no memory-mapped files. Hold
/// it in an `Arc<Timetable>` and swap whole instances (e.g. via `ArcSwap`);
/// realtime data lives separately in an [`crate::RtOverlay`] so per-tick RT
/// swaps never duplicate the timetable. `memmap2` is deliberately **not** used
/// (see the module docs of the crate root for the rationale).
///
/// # Indexing
///
/// Every entity is addressed by a dense `u32` index; trips of one RAPTOR
/// route are contiguous and sorted by departure at the route's first stop,
/// and no trip overtakes another within a route (FIFO), so earliest-trip
/// lookups may binary-search. All lookup methods are total: out-of-range
/// indices yield `None` or an empty slice, never a panic.
#[derive(Debug, Clone)]
pub struct Timetable {
    pub(crate) cluster_epoch: ClusterEpoch,
    pub(crate) feeds: Vec<FeedInfo>,
    pub(crate) tz_ids: Vec<TzId>,
    pub(crate) stops: Vec<Stop>,
    pub(crate) clusters: Vec<Cluster>,
    pub(crate) lines: Vec<Line>,
    pub(crate) routes: Vec<Route>,
    pub(crate) trips: Vec<Trip>,
    pub(crate) stop_times: Vec<StopTime>,
    pub(crate) stop_routes_offsets: Vec<u32>,
    pub(crate) stop_routes: Vec<RouteStop>,
    pub(crate) fp_offsets: Vec<u32>,
    pub(crate) footpaths: Vec<Footpath>,
    /// Sorted by `from`.
    pub(crate) inter_level: Vec<InterLevelEdge>,
    /// Contracted `pathways.txt` priors sorted by `(from, to)`.
    pub(crate) pathway_priors: Vec<PathwayPrior>,
    pub(crate) blocks: Vec<Block>,
    pub(crate) stay_seated_next: Vec<Option<TripIdx>>,
    pub(crate) stay_seated_prev: Vec<Option<TripIdx>>,
    pub(crate) couplings: Vec<Coupling>,
    pub(crate) policy: TransferPolicy,
    pub(crate) service_dates: Vec<NaiveDate>,
    pub(crate) primary_service_dates: Vec<NaiveDate>,
    pub(crate) stop_by_id: HashMap<StopId, StopIdx>,
    pub(crate) cluster_by_id: HashMap<ClusterId, ClusterIdx>,
    pub(crate) line_by_id: HashMap<RouteId, LineIdx>,
    pub(crate) trips_by_id: HashMap<TripId, Vec<TripIdx>>,
    pub(crate) report: BuildReport,
}

fn csr_slice<'a, T>(offsets: &[u32], data: &'a [T], i: usize) -> &'a [T] {
    let (Some(&a), Some(&b)) = (offsets.get(i), offsets.get(i.wrapping_add(1))) else {
        return &[];
    };
    data.get(a as usize..b as usize).unwrap_or(&[])
}

impl Timetable {
    // ---- global metadata -------------------------------------------------

    /// Clustering epoch of every [`ClusterId`] in this timetable.
    pub fn cluster_epoch(&self) -> ClusterEpoch {
        self.cluster_epoch
    }

    pub fn feeds(&self) -> &[FeedInfo] {
        &self.feeds
    }

    pub fn feed(&self, f: FeedIdx) -> Option<&FeedInfo> {
        self.feeds.get(f.idx())
    }

    /// Interned IANA timezones referenced by [`Stop::tz`].
    pub fn tz_ids(&self) -> &[TzId] {
        &self.tz_ids
    }

    /// Timezone of a stop (for display and service-date derivation only).
    pub fn stop_tz(&self, s: StopIdx) -> Option<&TzId> {
        self.stop(s).and_then(|st| self.tz_ids.get(st.tz.idx()))
    }

    pub fn transfer_policy(&self) -> &TransferPolicy {
        &self.policy
    }

    /// All service dates materialized in this timetable (sorted, unique),
    /// including any previous-day overnight carryover date.
    pub fn service_dates(&self) -> &[NaiveDate] {
        &self.service_dates
    }

    /// Fully queryable primary service dates (sorted, unique), excluding any
    /// previous-day overnight carryover date whose daytime trips are not loaded.
    ///
    /// Defaults to [`Self::service_dates`] when not explicitly configured.
    pub fn primary_service_dates(&self) -> &[NaiveDate] {
        &self.primary_service_dates
    }

    pub fn build_report(&self) -> &BuildReport {
        &self.report
    }

    // ---- stops & clusters ------------------------------------------------

    pub fn n_stops(&self) -> usize {
        self.stops.len()
    }

    pub fn stops(&self) -> &[Stop] {
        &self.stops
    }

    pub fn stop(&self, s: StopIdx) -> Option<&Stop> {
        self.stops.get(s.idx())
    }

    pub fn stop_idx(&self, id: &StopId) -> Option<StopIdx> {
        self.stop_by_id.get(id).copied()
    }

    /// Convenience: resolves a raw stop id string.
    pub fn stop_idx_str(&self, id: &str) -> Option<StopIdx> {
        StopId::new(id).ok().and_then(|sid| self.stop_idx(&sid))
    }

    pub fn clusters(&self) -> &[Cluster] {
        &self.clusters
    }

    pub fn cluster(&self, c: ClusterIdx) -> Option<&Cluster> {
        self.clusters.get(c.idx())
    }

    pub fn cluster_idx(&self, id: &ClusterId) -> Option<ClusterIdx> {
        self.cluster_by_id.get(id).copied()
    }

    /// Cluster of a stop.
    pub fn cluster_of(&self, s: StopIdx) -> Option<ClusterIdx> {
        self.stop(s).map(|st| st.cluster)
    }

    /// Stable cluster id of a stop.
    pub fn cluster_id_of(&self, s: StopIdx) -> Option<&ClusterId> {
        self.cluster_of(s)
            .and_then(|c| self.cluster(c))
            .map(|c| &c.id)
    }

    /// Member stops of a cluster that are served by at least one route
    /// (the platforms routing expands origin/destination clusters to).
    pub fn cluster_served_stops(&self, c: ClusterIdx) -> impl Iterator<Item = StopIdx> + '_ {
        self.cluster(c)
            .map(|cl| cl.members.as_slice())
            .unwrap_or(&[])
            .iter()
            .copied()
            .filter(|&s| !self.routes_at_stop(s).is_empty())
    }

    // ---- lines, routes, trips -------------------------------------------

    pub fn lines(&self) -> &[Line] {
        &self.lines
    }

    pub fn line(&self, l: LineIdx) -> Option<&Line> {
        self.lines.get(l.idx())
    }

    pub fn line_idx(&self, id: &RouteId) -> Option<LineIdx> {
        self.line_by_id.get(id).copied()
    }

    pub fn n_routes(&self) -> usize {
        self.routes.len()
    }

    pub fn routes(&self) -> &[Route] {
        &self.routes
    }

    pub fn route(&self, r: RouteIdx) -> Option<&Route> {
        self.routes.get(r.idx())
    }

    /// All RAPTOR route indices `0..n_routes`.
    pub fn route_ids(&self) -> impl ExactSizeIterator<Item = RouteIdx> + use<> {
        let n = u32::try_from(self.routes.len()).unwrap_or(u32::MAX);
        (0..n).map(RouteIdx)
    }

    /// GTFS route id (`RouteId`) of a RAPTOR route.
    pub fn route_line_id(&self, r: RouteIdx) -> Option<&RouteId> {
        self.route(r)
            .and_then(|rt| self.line(rt.line))
            .map(|l| &l.id)
    }

    pub fn n_trips(&self) -> usize {
        self.trips.len()
    }

    pub fn trips(&self) -> &[Trip] {
        &self.trips
    }

    pub fn trip(&self, t: TripIdx) -> Option<&Trip> {
        self.trips.get(t.idx())
    }

    /// All dated instances of a GTFS trip id (one per service date).
    pub fn trip_instances(&self, id: &TripId) -> &[TripIdx] {
        self.trips_by_id.get(id).map_or(&[], Vec::as_slice)
    }

    /// The instance of `id` on `service_date`.
    pub fn trip_idx(&self, id: &TripId, service_date: NaiveDate) -> Option<TripIdx> {
        self.trip_instances(id).iter().copied().find(|&t| {
            self.trip(t)
                .is_some_and(|tr| tr.service_date == service_date)
        })
    }

    /// Stop pattern of a trip.
    pub fn stops_of_trip(&self, t: TripIdx) -> &[StopIdx] {
        self.trip(t)
            .and_then(|tr| self.route(tr.route))
            .map_or(&[], |r| r.stops.as_slice())
    }

    /// Scheduled stop events of a trip, aligned with [`Self::stops_of_trip`].
    pub fn stop_times_of_trip(&self, t: TripIdx) -> &[StopTime] {
        let Some(route) = self.trip(t).and_then(|tr| self.route(tr.route)) else {
            return &[];
        };
        let n = route.stops.len();
        let k = t.0.wrapping_sub(route.first_trip.0) as usize;
        let start = route.st_offset.saturating_add(k.saturating_mul(n));
        self.stop_times
            .get(start..start.saturating_add(n))
            .unwrap_or(&[])
    }

    /// One scheduled stop event.
    pub fn stop_time(&self, t: TripIdx, pos: usize) -> Option<&StopTime> {
        self.stop_times_of_trip(t).get(pos)
    }

    /// Routes calling at a stop, with the stop's position in each route.
    pub fn routes_at_stop(&self, s: StopIdx) -> &[RouteStop] {
        csr_slice(&self.stop_routes_offsets, &self.stop_routes, s.idx())
    }

    /// Every trip calling at a stop, with the stop's position in the trip.
    pub fn trips_serving_stop(&self, s: StopIdx) -> impl Iterator<Item = (TripIdx, u32)> + '_ {
        self.routes_at_stop(s).iter().flat_map(move |rs| {
            self.route(rs.route)
                .into_iter()
                .flat_map(|r| r.trips())
                .map(move |t| (t, rs.pos))
        })
    }

    /// Binary-searches the first trip index offset on `route` whose scheduled
    /// departure at position `pos` is `>= min_dep` (relies on route FIFO order).
    #[inline]
    pub fn first_trip_offset_at_or_after(
        &self,
        route: RouteIdx,
        pos: usize,
        min_dep: SchedEpoch,
    ) -> Option<u32> {
        let r = self.route(route)?;
        let n = r.stops.len();
        if pos >= n {
            return None;
        }
        let st_offset = r.st_offset;
        let (mut lo, mut hi) = (0u32, r.n_trips);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let i = st_offset
                .checked_add((mid as usize).checked_mul(n)?)?
                .checked_add(pos)?;
            if self.stop_times.get(i)?.dep < min_dep {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Some(lo)
    }

    /// Zero-copy scheduled stops and stop-times slice for trip offset `k` on `route`.
    #[inline]
    pub fn route_trip_stop_times(&self, route: RouteIdx, k: u32) -> (&[StopIdx], &[StopTime]) {
        let Some(r) = self.route(route) else {
            return (&[], &[]);
        };
        if k >= r.n_trips {
            return (r.stops.as_slice(), &[]);
        }
        let n = r.stops.len();
        let start = r.st_offset.saturating_add((k as usize).saturating_mul(n));
        let times = self
            .stop_times
            .get(start..start.saturating_add(n))
            .unwrap_or(&[]);
        (r.stops.as_slice(), times)
    }

    /// Earliest trip of `route` departing at position `pos` no earlier than
    /// `t` with boarding allowed (binary search; relies on route FIFO order).
    pub fn earliest_trip(&self, route: RouteIdx, pos: usize, t: SchedEpoch) -> Option<TripIdx> {
        let r = self.route(route)?;
        let lo = self.first_trip_offset_at_or_after(route, pos, t)?;
        (lo..r.n_trips)
            .map(|k| TripIdx(r.first_trip.0.saturating_add(k)))
            .find(|&tr| self.stop_time(tr, pos).is_some_and(|st| st.pickup))
    }

    // ---- footpaths, levels, transfers -----------------------------------

    /// Transitively closed walking edges from a stop. Never RT-adjusted.
    pub fn footpaths_from(&self, s: StopIdx) -> &[Footpath] {
        csr_slice(&self.fp_offsets, &self.footpaths, s.idx())
    }

    /// The explicit vertical inter-level edge table (sorted by `from`).
    pub fn inter_level_edges(&self) -> &[InterLevelEdge] {
        &self.inter_level
    }

    /// Inter-level edges leaving a stop.
    pub fn inter_level_from(&self, s: StopIdx) -> &[InterLevelEdge] {
        let lo = self.inter_level.partition_point(|e| e.from < s);
        let hi = self.inter_level.partition_point(|e| e.from <= s);
        self.inter_level.get(lo..hi).unwrap_or(&[])
    }

    /// All contracted GTFS `pathways.txt` priors (sorted by `(from, to)`).
    pub fn pathway_priors(&self) -> &[PathwayPrior] {
        &self.pathway_priors
    }

    /// Contracted GTFS `pathways.txt` priors leaving stop `s`.
    pub fn pathway_priors_from(&self, s: StopIdx) -> &[PathwayPrior] {
        let lo = self.pathway_priors.partition_point(|p| p.from < s);
        let hi = self.pathway_priors.partition_point(|p| p.from <= s);
        self.pathway_priors.get(lo..hi).unwrap_or(&[])
    }

    /// Contracted GTFS `pathways.txt` prior for `(from, to)`, if present.
    pub fn pathway_prior(&self, from: StopIdx, to: StopIdx) -> Option<&PathwayPrior> {
        let slice = self.pathway_priors_from(from);
        slice
            .binary_search_by_key(&to, |p| p.to)
            .ok()
            .and_then(|idx| slice.get(idx))
    }

    /// Contracted GTFS `pathways.txt` length (metres) for `(from, to)`, if recorded.
    pub fn pathway_length_m(&self, from: StopIdx, to: StopIdx) -> Option<f32> {
        self.pathway_prior(from, to)
            .and_then(|p| p.pathway_length_m)
    }

    /// Minimum change seconds between arriving at `from` and departing at `to`
    /// (`same_stop_sec` for the same stop, else the closed footpath's walk).
    pub fn min_change_sec(&self, from: StopIdx, to: StopIdx) -> Option<u32> {
        if from == to {
            return Some(self.policy.same_stop_sec);
        }
        self.footpaths_from(from)
            .iter()
            .find(|f| f.to == to)
            .map(|f| f.walk_sec)
    }

    // ---- blocks & couplings ---------------------------------------------

    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    pub fn block(&self, b: BlockIdx) -> Option<&Block> {
        self.blocks.get(b.idx())
    }

    /// Next trip of the same vehicle the passenger can stay seated into.
    pub fn stay_seated_next(&self, t: TripIdx) -> Option<TripIdx> {
        self.stay_seated_next.get(t.idx()).copied().flatten()
    }

    /// Previous trip of the same vehicle feeding into `t` seated.
    pub fn stay_seated_prev(&self, t: TripIdx) -> Option<TripIdx> {
        self.stay_seated_prev.get(t.idx()).copied().flatten()
    }

    /// All split/join couplings.
    pub fn couplings(&self) -> &[Coupling] {
        &self.couplings
    }

    /// Couplings involving a trip.
    pub fn couplings_of(&self, t: TripIdx) -> impl Iterator<Item = &Coupling> + '_ {
        self.couplings.iter().filter(move |c| c.a == t || c.b == t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync + 'static>() {}

    #[test]
    fn timetable_is_send_sync() {
        assert_send_sync::<Timetable>();
        assert_send_sync::<crate::RtOverlay>();
    }
}
