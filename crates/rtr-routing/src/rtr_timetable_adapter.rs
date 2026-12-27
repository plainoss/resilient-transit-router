//! Zero-copy adapter implementing [`TimetableView`] for an immutable
//! [`rtr_timetable::Timetable`] paired with a separate
//! [`rtr_timetable::RtOverlay`].

use std::borrow::Cow;
use std::collections::HashMap;

use rtr_core::{
    AgencyId, ClusterEpoch, ClusterId, FeedId, JourneyUidKey, JourneyUidV2, LevelTag, OperatorUid,
    RealtimeState, StopId,
};
use rtr_timetable::idx::{RouteIdx, StopIdx, TripIdx};
use rtr_timetable::rt_overlay::RtCouplingHint;
use rtr_timetable::{AddedTrip, CouplingKind, RtOverlay, Timetable};

use crate::boarding::PlatformLayoutIndex;
use crate::hub_transfers::{CompiledHubTransfers, ServiceDate, UserHubWalks};
use crate::timetable_view::{
    ClusterAccess, TimetableView, TripStopTimes, ViewCoupling, ViewCouplingKind, ViewFootpath,
    ViewStopRt, ViewStopTime, ViewTripMeta,
};

/// Precomputed coupling maps derived solely from an immutable [`Timetable`].
/// Built once per timetable reload so `/api/route` never allocates them.
#[derive(Debug, Clone, Default)]
pub struct TimetableCouplingIndex {
    pub couplings_by_trip_stop: HashMap<(u32, u32), Vec<u32>>,
    pub couplings_by_trip: HashMap<u32, Vec<u32>>,
}

impl TimetableCouplingIndex {
    pub fn build(timetable: &Timetable) -> Self {
        let mut couplings_by_trip_stop: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        let mut couplings_by_trip: HashMap<u32, Vec<u32>> = HashMap::new();
        for c in timetable.couplings() {
            couplings_by_trip.entry(c.a.0).or_default().push(c.b.0);
            if c.b != c.a {
                couplings_by_trip.entry(c.b.0).or_default().push(c.a.0);
            }
            if matches!(c.kind, CouplingKind::Split | CouplingKind::Join) {
                couplings_by_trip_stop
                    .entry((c.a.0, c.at_stop.0))
                    .or_default()
                    .push(c.b.0);
                couplings_by_trip_stop
                    .entry((c.b.0, c.at_stop.0))
                    .or_default()
                    .push(c.a.0);
            }
        }
        Self {
            couplings_by_trip_stop,
            couplings_by_trip,
        }
    }
}

/// Precomputed virtual-route index for unmatched `ADDED`/`DUPLICATED` trips on
/// one [`RtOverlay`]. Built once per RT publish so `/api/route` never rebuilds it.
#[derive(Debug, Clone, Default)]
pub struct OverlayExtraRoutes {
    /// Indices into `rt.added_trips` for unmatched virtual trips.
    pub extra_trip_indices: Vec<usize>,
    /// Map from `stop_idx` to `(virtual_route_idx, stop_pos)`.
    pub extra_stop_routes: HashMap<u32, Vec<(u32, u32)>>,
}

impl OverlayExtraRoutes {
    pub fn build(timetable: &Timetable, rt: &RtOverlay) -> Self {
        let base_routes = timetable.n_routes() as u32;
        let mut extra_trip_indices = Vec::new();
        let mut extra_stop_routes: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
        for (raw_idx, added) in rt.added_trips.iter().enumerate() {
            if added.matched_static.is_some()
                || added.stops.len() < 2
                || added.stops.len() != added.sched_times.len()
            {
                continue;
            }
            let v_route = base_routes.saturating_add(extra_trip_indices.len() as u32);
            for (pos, &s) in added.stops.iter().enumerate() {
                extra_stop_routes
                    .entry(s.0)
                    .or_default()
                    .push((v_route, pos as u32));
            }
            extra_trip_indices.push(raw_idx);
        }
        Self {
            extra_trip_indices,
            extra_stop_routes,
        }
    }
}

/// Computes per-route upper bounds (seconds, `>= 0`) on positive delays and
/// magnitudes of negative (early) RT delays in a single pass over `rt.trips`,
/// for lossless RT FIFO binary search and upper `break` pruning in RAPTOR.
pub fn compute_route_delay_bounds(timetable: &Timetable, rt: &RtOverlay) -> (Vec<i32>, Vec<i32>) {
    let n_routes = timetable.n_routes();
    let mut max_pos = vec![0i32; n_routes];
    let mut max_neg = vec![0i32; n_routes];
    for (&tidx, tr) in &rt.trips {
        if tr.state.is_unavailable() {
            continue;
        }
        let Some(trip) = timetable.trip(tidx) else {
            continue;
        };
        let mut trip_pos = tr.trip_delay_sec.unwrap_or(0).max(0);
        let mut trip_neg = tr
            .trip_delay_sec
            .filter(|&d| d < 0)
            .map_or(0, i32::saturating_neg);
        for ev in &tr.stop_events {
            if ev.is_unavailable() || ev.state == RealtimeState::NoData {
                continue;
            }
            if let Some(d) = ev.dep_delay_sec {
                if d > trip_pos {
                    trip_pos = d;
                } else if d < 0 {
                    let neg = d.saturating_neg();
                    if neg > trip_neg {
                        trip_neg = neg;
                    }
                }
            }
            if let Some(d) = ev.arr_delay_sec {
                if d > trip_pos {
                    trip_pos = d;
                } else if d < 0 {
                    let neg = d.saturating_neg();
                    if neg > trip_neg {
                        trip_neg = neg;
                    }
                }
            }
        }
        let r_idx = trip.route.0 as usize;
        if trip_pos > 0
            && let Some(slot) = max_pos.get_mut(r_idx)
            && trip_pos > *slot
        {
            *slot = trip_pos;
        }
        if trip_neg > 0
            && let Some(slot) = max_neg.get_mut(r_idx)
            && trip_neg > *slot
        {
            *slot = trip_neg;
        }
    }
    (max_pos, max_neg)
}

/// Computes per-route upper bounds (seconds, `>= 0`) on positive RT delays for
/// lossless RT FIFO binary search in RAPTOR.
pub fn compute_route_max_pos_delay(timetable: &Timetable, rt: &RtOverlay) -> Vec<i32> {
    compute_route_delay_bounds(timetable, rt).0
}

/// Adapter wrapping `(Arc<Timetable>, Arc<RtOverlay>)` borrows for routing.
///
/// Unmatched `ADDED`/`DUPLICATED` overlay trips are appended as virtual routes
/// and trips without mutating or cloning the immutable [`Timetable`].
pub struct TimetableRtView<'a> {
    timetable: &'a Timetable,
    rt: &'a RtOverlay,
    extra: Cow<'a, OverlayExtraRoutes>,
    couplings: Cow<'a, TimetableCouplingIndex>,
    route_max_pos_delay: Option<&'a [i32]>,
    route_max_neg_delay: Option<&'a [i32]>,
    hub_transfers: Option<&'a CompiledHubTransfers>,
    user_walks: Option<&'a UserHubWalks>,
    platform_layouts: Option<&'a PlatformLayoutIndex>,
    trip_juids: Option<&'a [Option<JourneyUidV2>]>,
    min_policy_transfer_sec: u32,
}

impl<'a> TimetableRtView<'a> {
    pub fn new(timetable: &'a Timetable, rt: &'a RtOverlay) -> Self {
        let extra = OverlayExtraRoutes::build(timetable, rt);
        let couplings = TimetableCouplingIndex::build(timetable);
        let min_policy_transfer_sec = Self::compute_min_policy(timetable);
        Self {
            timetable,
            rt,
            extra: Cow::Owned(extra),
            couplings: Cow::Owned(couplings),
            route_max_pos_delay: None,
            route_max_neg_delay: None,
            hub_transfers: None,
            user_walks: None,
            platform_layouts: None,
            trip_juids: None,
            min_policy_transfer_sec,
        }
    }

    /// Zero-allocation constructor using indices cached on `World` / `OverlayBundle`.
    pub fn new_cached(
        timetable: &'a Timetable,
        rt: &'a RtOverlay,
        couplings: &'a TimetableCouplingIndex,
        extra: &'a OverlayExtraRoutes,
        route_max_pos_delay: &'a [i32],
        route_max_neg_delay: &'a [i32],
    ) -> Self {
        let min_policy_transfer_sec = Self::compute_min_policy(timetable);
        Self {
            timetable,
            rt,
            extra: Cow::Borrowed(extra),
            couplings: Cow::Borrowed(couplings),
            route_max_pos_delay: Some(route_max_pos_delay),
            route_max_neg_delay: Some(route_max_neg_delay),
            hub_transfers: None,
            user_walks: None,
            platform_layouts: None,
            trip_juids: None,
            min_policy_transfer_sec,
        }
    }

    fn compute_min_policy(timetable: &Timetable) -> u32 {
        let p = timetable.transfer_policy();
        let mut min_policy_transfer_sec = p.same_stop_sec.min(p.same_cluster_sec);
        for &(_, s) in &p.cluster_overrides {
            min_policy_transfer_sec = min_policy_transfer_sec.min(s);
        }
        min_policy_transfer_sec
    }

    #[inline]
    fn extra_trip(&self, idx: usize) -> Option<&'a AddedTrip> {
        let &raw = self.extra.extra_trip_indices.get(idx)?;
        self.rt.added_trips.get(raw)
    }

    #[inline]
    fn extra_trips_len(&self) -> usize {
        self.extra.extra_trip_indices.len()
    }

    /// Attaches precomputed per-`TripIdx` `JourneyUidV2` table so RAPTOR never
    /// recomputes SHA-256 on hot paths.
    pub fn with_trip_juids(mut self, trip_juids: Option<&'a [Option<JourneyUidV2>]>) -> Self {
        self.trip_juids = trip_juids;
        self
    }

    /// Attaches precompiled hub transfer walk overrides (from `transfer_times.json`).
    /// Keeps `min_policy_transfer_sec` admissible for backward corridor bounds.
    pub fn with_hub_transfers(mut self, hub_transfers: Option<&'a CompiledHubTransfers>) -> Self {
        self.hub_transfers = hub_transfers;
        if let Some(ht) = hub_transfers
            && let Some(m) = ht.min_walk_sec()
        {
            self.min_policy_transfer_sec = self.min_policy_transfer_sec.min(m);
        }
        self
    }

    /// Attaches a small per-request overlay of user transfer-walk overrides
    /// (`hub_walks`), layered ON TOP of [`CompiledHubTransfers`]. Overridden clusters use the
    /// user's base walk for every same-cluster transfer; scaling by `WalkPace`/K-sweep is
    /// applied by the router as for every other base walk.
    ///
    /// Lowers `min_policy_transfer_sec` to the smallest override so non-cached backward
    /// corridor bounds stay admissible; cached static corridor graphs are patched via
    /// [`TimetableView::visit_user_override_stops`].
    pub fn with_user_hub_walks(mut self, user_walks: Option<&'a UserHubWalks>) -> Self {
        self.user_walks = user_walks.filter(|w| !w.is_empty());
        if let Some(m) = self.user_walks.and_then(UserHubWalks::min_walk_sec) {
            self.min_policy_transfer_sec = self.min_policy_transfer_sec.min(m);
        }
        self
    }

    /// Attaches compiled 1D platform/island layouts so RAPTOR can populate
    /// `transfer_is_same_island` directly from `PlatformLayoutIndex`.
    pub fn with_platform_layouts(
        mut self,
        platform_layouts: Option<&'a PlatformLayoutIndex>,
    ) -> Self {
        self.platform_layouts = platform_layouts;
        self
    }

    #[inline]
    fn user_walk_sec(&self, from_stop: u32, to_stop: u32) -> Option<u32> {
        self.user_walks?
            .walk_sec(self.timetable, StopIdx(from_stop), StopIdx(to_stop))
    }

    #[inline]
    fn is_hub_walk_footpath_kind(kind: rtr_timetable::FootpathKind) -> bool {
        matches!(
            kind,
            rtr_timetable::FootpathKind::SameCluster
                | rtr_timetable::FootpathKind::InterLevel
                | rtr_timetable::FootpathKind::GtfsTransfer
                | rtr_timetable::FootpathKind::Closure
        )
    }

    /// Hub/policy footpath walk ignoring per-request user overrides.
    #[inline]
    fn default_hub_walk_sec(
        &self,
        from_stop: u32,
        to_stop: u32,
        kind: rtr_timetable::FootpathKind,
        default_sec: u32,
    ) -> u32 {
        if let Some(ht) = self.hub_transfers
            && Self::is_hub_walk_footpath_kind(kind)
            && let Some((walk_sec, _floor_sec)) =
                ht.resolve_same_cluster(self.timetable, StopIdx(from_stop), StopIdx(to_stop))
        {
            return walk_sec;
        }
        default_sec
    }

    #[inline]
    fn override_hub_walk_sec(
        &self,
        from_stop: u32,
        to_stop: u32,
        kind: rtr_timetable::FootpathKind,
        default_sec: u32,
    ) -> u32 {
        if Self::is_hub_walk_footpath_kind(kind)
            && let Some(sec) = self.user_walk_sec(from_stop, to_stop)
        {
            return sec;
        }
        self.default_hub_walk_sec(from_stop, to_stop, kind, default_sec)
    }

    fn default_base_transfer_sec(&self, from_stop: u32, to_stop: u32) -> u32 {
        if let Some(ht) = self.hub_transfers
            && let Some((walk_sec, _floor_sec)) =
                ht.resolve_same_cluster(self.timetable, StopIdx(from_stop), StopIdx(to_stop))
        {
            return walk_sec;
        }
        self.timetable
            .min_change_sec(StopIdx(from_stop), StopIdx(to_stop))
            .unwrap_or_else(|| self.timetable.transfer_policy().same_cluster_sec)
    }

    /// Computes canonical `JourneyUidV2` for every static trip in parallel so
    /// hot-path RAPTOR routing and `/api/trip?journey_uid=...` never recompute
    /// SHA-256 per request.
    pub fn precompute_trip_juids(tt: &Timetable) -> Vec<Option<JourneyUidV2>> {
        use rayon::prelude::*;
        let n = tt.n_trips();
        (0..n)
            .into_par_iter()
            .map(|i| {
                let tidx = TripIdx(i as u32);
                let t = tt.trip(tidx)?;
                let line = tt.line(t.line)?;
                let feed = tt.feed(t.feed);
                let op = match line.operator_uid.clone() {
                    Some(op) => op,
                    None => {
                        let fid = feed
                            .map(|f| f.id.clone())
                            .or_else(|| FeedId::new("gtfs").ok())?;
                        Self::fallback_operator_uid(&fid)?
                    }
                };
                let stops = tt.stops_of_trip(tidx);
                let service_date = t.service_date.format("%Y-%m-%d").to_string();
                Self::compute_juid_for(
                    tt,
                    &op,
                    &line.service_class,
                    &line.short_name,
                    stops.first().copied(),
                    stops.last().copied(),
                    &service_date,
                    t.gtfs_id.as_str(),
                )
            })
            .collect()
    }

    pub fn timetable(&self) -> &'a Timetable {
        self.timetable
    }

    pub fn rt_overlay(&self) -> &'a RtOverlay {
        self.rt
    }

    fn fallback_operator_uid(feed_id: &FeedId) -> Option<OperatorUid> {
        AgencyId::new("UNKNOWN")
            .ok()
            .and_then(|ag| OperatorUid::from_parts(feed_id, &ag).ok())
            .or_else(|| OperatorUid::parse("gtfs:UNKNOWN").ok())
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_juid_for(
        tt: &Timetable,
        op: &OperatorUid,
        service_class: &str,
        line_name: &str,
        first_stop: Option<StopIdx>,
        last_stop: Option<StopIdx>,
        service_date: &str,
        disambig: &str,
    ) -> Option<JourneyUidV2> {
        let fallback_cluster = || {
            StopId::new("unknown")
                .map(|s| ClusterId::new(ClusterEpoch(0), s))
                .ok()
        };
        let origin_cluster = first_stop
            .and_then(|s| tt.cluster_id_of(s).cloned())
            .or_else(fallback_cluster);
        let dest_cluster = last_stop
            .and_then(|s| tt.cluster_id_of(s).cloned())
            .or_else(fallback_cluster);
        if let (Some(oc), Some(dc)) = (origin_cluster, dest_cluster) {
            let key = JourneyUidKey {
                operator_uid: op.clone(),
                service_class: service_class.to_string(),
                line_token: line_name.to_string(),
                origin_cluster: oc,
                dest_cluster: dc,
                service_date: service_date.to_string(),
                disambig: disambig.to_string(),
            };
            if let Ok(uid) = JourneyUidV2::compute(&key) {
                return Some(uid);
            }
        }
        // Deterministic fallback derived from raw hash if service_date is malformed.
        let raw_hash = rtr_core::sha256_hex(
            format!("{op}|{service_class}|{line_name}|{service_date}|{disambig}").as_bytes(),
        );
        let prefix = raw_hash.get(0..16).unwrap_or("0000000000000000");
        JourneyUidV2::parse(&format!("jv2_{prefix}")).ok()
    }
}

impl<'a> TimetableView for TimetableRtView<'a> {
    fn n_stops(&self) -> usize {
        self.timetable.n_stops()
    }

    fn n_routes(&self) -> usize {
        self.timetable.n_routes() + self.extra_trips_len()
    }

    fn n_trips(&self) -> usize {
        self.timetable.n_trips() + self.extra_trips_len()
    }

    fn stop_id(&self, stop: u32) -> Option<&StopId> {
        self.timetable.stop(StopIdx(stop)).map(|s| &s.id)
    }

    fn stop_name(&self, stop: u32) -> &str {
        self.timetable
            .stop(StopIdx(stop))
            .map(|s| s.name.as_str())
            .unwrap_or("")
    }

    fn stop_level(&self, stop: u32) -> LevelTag {
        self.timetable
            .stop(StopIdx(stop))
            .map(|s| s.level)
            .unwrap_or(LevelTag::Surface)
    }

    fn cluster_of_stop(&self, stop: u32) -> Option<&ClusterId> {
        self.timetable.cluster_id_of(StopIdx(stop))
    }

    fn cluster_access_stops(&self, cluster: &ClusterId) -> Vec<ClusterAccess> {
        let Some(cidx) = self.timetable.cluster_idx(cluster) else {
            return Vec::new();
        };
        let Some(cl) = self.timetable.cluster(cidx) else {
            return Vec::new();
        };
        let anchor = cl.anchor;
        let anchor_level = self.stop_level(anchor.0);
        let anchor_edges = self.timetable.inter_level_from(anchor);
        let mut out = Vec::new();
        let mut idx_by_stop: HashMap<u32, usize> = HashMap::new();
        for s in self.timetable.cluster_served_stops(cidx) {
            let level = self.stop_level(s.0);
            let step_free = true;
            let (access_sec, sf) = if level == anchor_level {
                (0u32, step_free)
            } else if let Some(edge) = anchor_edges.iter().find(|e| e.to == s) {
                (edge.walk_sec, edge.step_free)
            } else {
                // Reverse lookup if edge only stored one way.
                let rev = self
                    .timetable
                    .inter_level_from(s)
                    .iter()
                    .find(|e| e.to == anchor);
                if let Some(edge) = rev {
                    (edge.walk_sec, edge.step_free)
                } else {
                    (0u32, step_free)
                }
            };
            idx_by_stop.insert(s.0, out.len());
            out.push(ClusterAccess {
                stop: s.0,
                access_sec,
                level,
                step_free: sf,
            });
        }
        // Include direct InterLevel neighbor stops (e.g. Stuttgart Hbf (tief) 1uod <-> 1rk4)
        // with their exact unscaled walk_sec, taking min if already present so existing
        // same-cluster / same-level access_sec = 0 invariants stay unchanged.
        let mut upsert = |to: StopIdx, walk_sec: u32, step_free: bool| {
            let has_routes = !self.timetable.routes_at_stop(to).is_empty()
                || self.extra.extra_stop_routes.contains_key(&to.0);
            if !has_routes {
                return;
            }
            if let Some(&pos) = idx_by_stop.get(&to.0) {
                if let Some(existing) = out.get_mut(pos) {
                    if walk_sec < existing.access_sec {
                        existing.access_sec = walk_sec;
                        existing.step_free = step_free;
                    } else if walk_sec == existing.access_sec {
                        existing.step_free = existing.step_free || step_free;
                    }
                }
            } else {
                idx_by_stop.insert(to.0, out.len());
                out.push(ClusterAccess {
                    stop: to.0,
                    access_sec: walk_sec,
                    level: self.stop_level(to.0),
                    step_free,
                });
            }
        };
        for &src in &cl.members {
            for edge in self.timetable.inter_level_from(src) {
                upsert(edge.to, edge.walk_sec, edge.step_free);
            }
            for fp in self.timetable.footpaths_from(src) {
                if matches!(fp.kind, rtr_timetable::FootpathKind::InterLevel) {
                    upsert(fp.to, fp.walk_sec, fp.step_free);
                }
            }
        }
        out
    }

    fn routes_at_stop(&self, stop: u32) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = self
            .timetable
            .routes_at_stop(StopIdx(stop))
            .iter()
            .map(|rs| (rs.route.0, rs.pos))
            .collect();
        if let Some(extra) = self.extra.extra_stop_routes.get(&stop) {
            out.extend_from_slice(extra);
        }
        out
    }

    fn route_stops(&self, route: u32) -> Vec<u32> {
        let base = self.timetable.n_routes() as u32;
        if route < base {
            self.timetable
                .route(RouteIdx(route))
                .map(|r| r.stops.iter().map(|s| s.0).collect())
                .unwrap_or_default()
        } else {
            let idx = (route - base) as usize;
            self.extra_trip(idx)
                .map(|t| t.stops.iter().map(|s| s.0).collect())
                .unwrap_or_default()
        }
    }

    fn route_trips(&self, route: u32) -> Vec<u32> {
        let base_r = self.timetable.n_routes() as u32;
        let base_t = self.timetable.n_trips() as u32;
        if route < base_r {
            self.timetable
                .route(RouteIdx(route))
                .map(|r| r.trips().map(|t| t.0).collect())
                .unwrap_or_default()
        } else {
            let idx = route - base_r;
            if (idx as usize) < self.extra_trips_len() {
                vec![base_t.saturating_add(idx)]
            } else {
                Vec::new()
            }
        }
    }

    fn trip_stop_times(&self, trip: u32) -> Vec<ViewStopTime> {
        let base_t = self.timetable.n_trips() as u32;
        if trip < base_t {
            let tidx = TripIdx(trip);
            let stops = self.timetable.stops_of_trip(tidx);
            let sts = self.timetable.stop_times_of_trip(tidx);
            stops
                .iter()
                .zip(sts.iter())
                .map(|(&s, st)| ViewStopTime {
                    stop: s.0,
                    seq: st.seq,
                    sched_arr: st.arr,
                    sched_dep: st.dep,
                    pickup: st.pickup,
                    drop_off: st.drop_off,
                })
                .collect()
        } else {
            let idx = (trip - base_t) as usize;
            let Some(added) = self.extra_trip(idx) else {
                return Vec::new();
            };
            added
                .stops
                .iter()
                .zip(added.sched_times.iter())
                .map(|(&s, st)| ViewStopTime {
                    stop: s.0,
                    seq: st.seq,
                    sched_arr: st.arr,
                    sched_dep: st.dep,
                    pickup: st.pickup,
                    drop_off: st.drop_off,
                })
                .collect()
        }
    }

    fn trip_stop_rt(&self, trip: u32, pos: usize) -> ViewStopRt {
        let base_t = self.timetable.n_trips() as u32;
        let (ev, trip_delay_sec, trip_state, stop_events) = if trip < base_t {
            match self.rt.trip_rt(TripIdx(trip)) {
                Some(tr) => (
                    tr.event_at(pos),
                    tr.trip_delay_sec,
                    tr.state,
                    tr.stop_events.as_slice(),
                ),
                None => return ViewStopRt::NO_DATA,
            }
        } else {
            let idx = (trip - base_t) as usize;
            let (ev, st, events) = self
                .extra_trip(idx)
                .map(|t| {
                    (
                        t.rt_events.get(pos).copied().unwrap_or_default(),
                        t.state,
                        t.rt_events.as_slice(),
                    )
                })
                .unwrap_or((Default::default(), RealtimeState::NoData, &[]));
            (ev, None, st, events)
        };
        let trip_unavailable = trip_state.is_unavailable();
        let mut state = if trip_unavailable && !ev.is_unavailable() {
            trip_state
        } else {
            ev.state
        };
        let (arr_delay_sec, dep_delay_sec) = if trip_unavailable || ev.is_unavailable() {
            (None, None)
        } else if ev.state == RealtimeState::NoData
            || (ev.arr_delay_sec.is_none()
                && ev.dep_delay_sec.is_none()
                && trip_delay_sec.is_none())
        {
            // When an intermediate stop is missing live RT data on a trip that already
            // observed a delay upstream, propagate the most recent upstream delay so
            // routing never assumes the train magically snapped back to schedule.
            let upstream_d = stop_events
                .get(..pos.min(stop_events.len()))
                .into_iter()
                .flatten()
                .rev()
                .find_map(|prev| {
                    (!prev.is_unavailable() && prev.state != RealtimeState::NoData)
                        .then_some(prev.dep_delay_sec.or(prev.arr_delay_sec))
                        .flatten()
                })
                // Never propagate an upstream early arrival (< 0) forward as a
                // departure/arrival delay — German passenger trains wait for Planabfahrt.
                .map(|d| d.max(0));
            if let Some(d) = upstream_d {
                if state == RealtimeState::NoData {
                    state = if d > 0 {
                        RealtimeState::Delayed(d)
                    } else {
                        RealtimeState::Scheduled
                    };
                }
                (Some(d), Some(d))
            } else {
                (None, None)
            }
        } else {
            (
                ev.arr_delay_sec.or(trip_delay_sec),
                ev.dep_delay_sec.or(trip_delay_sec),
            )
        };
        ViewStopRt {
            state,
            arr_delay_sec,
            dep_delay_sec,
            track_changed: ev.track_changed,
        }
    }

    fn trip_state(&self, trip: u32) -> RealtimeState {
        let base_t = self.timetable.n_trips() as u32;
        if trip < base_t {
            self.rt.trip_state(TripIdx(trip))
        } else {
            let idx = (trip - base_t) as usize;
            self.extra_trip(idx)
                .map(|t| t.state)
                .unwrap_or(RealtimeState::Added)
        }
    }

    fn trip_meta(&self, trip: u32) -> Option<ViewTripMeta> {
        let base_t = self.timetable.n_trips() as u32;
        if trip < base_t {
            let tidx = TripIdx(trip);
            let t = self.timetable.trip(tidx)?;
            let line = self.timetable.line(t.line)?;
            let feed = self.timetable.feed(t.feed);
            let op = match line.operator_uid.clone() {
                Some(op) => op,
                None => {
                    let fid = feed
                        .map(|f| f.id.clone())
                        .or_else(|| FeedId::new("gtfs").ok())?;
                    Self::fallback_operator_uid(&fid)?
                }
            };
            let stops = self.timetable.stops_of_trip(tidx);
            let line_name = if !line.is_long_distance && !line.short_name.is_empty() {
                line.short_name.clone()
            } else if !t.short_name.is_empty() {
                t.short_name.clone()
            } else {
                line.short_name.clone()
            };
            let juid = if let Some(Some(pre)) = self.trip_juids.and_then(|v| v.get(trip as usize)) {
                pre.clone()
            } else {
                let service_date = t.service_date.format("%Y-%m-%d").to_string();
                Self::compute_juid_for(
                    self.timetable,
                    &op,
                    &line.service_class,
                    &line.short_name,
                    stops.first().copied(),
                    stops.last().copied(),
                    &service_date,
                    t.gtfs_id.as_str(),
                )?
            };
            let rt_state = self.rt.trip_state(tidx);
            let is_added = matches!(rt_state, RealtimeState::Added | RealtimeState::Duplicated);
            let block_id = t
                .block
                .and_then(|b| self.timetable.block(b))
                .map(|b| b.id.clone());
            let stay_seated_next = self.timetable.stay_seated_next(tidx).map(|nt| nt.0);
            let coupling_peers = self
                .couplings
                .couplings_by_trip
                .get(&trip)
                .cloned()
                .unwrap_or_default();
            Some(ViewTripMeta {
                trip_idx: trip,
                line_name,
                service_class: line.service_class.clone(),
                is_long_distance: line.is_long_distance,
                operator_uid: op,
                journey_uid: juid,
                is_added_or_duplicated: is_added,
                stay_seated_next,
                block_id,
                coupling_peers,
            })
        } else {
            let idx = (trip - base_t) as usize;
            let added = self.extra_trip(idx)?;
            let line_name = added.signature.line_token.clone();
            let service_class = added.signature.service_class.clone();
            let is_ld = added
                .line
                .as_ref()
                .map(|l| l.is_long_distance)
                .unwrap_or_else(|| is_long_distance_service_class(&service_class));
            let op = match added.line.as_ref().and_then(|l| l.operator_uid.clone()) {
                Some(op) => op,
                None => Self::fallback_operator_uid(&added.feed)?,
            };
            let service_date = added.signature.service_date.format("%Y-%m-%d").to_string();
            let juid = Self::compute_juid_for(
                self.timetable,
                &op,
                &service_class,
                &line_name,
                added.stops.first().copied(),
                added.stops.last().copied(),
                &service_date,
                added.rt_trip_id.as_str(),
            )?;
            Some(ViewTripMeta {
                trip_idx: trip,
                line_name,
                service_class,
                is_long_distance: is_ld,
                operator_uid: op,
                journey_uid: juid,
                is_added_or_duplicated: true,
                stay_seated_next: None,
                block_id: None,
                coupling_peers: Vec::new(),
            })
        }
    }

    fn footpaths_from(&self, stop: u32) -> Vec<ViewFootpath> {
        self.timetable
            .footpaths_from(StopIdx(stop))
            .iter()
            .map(|fp| ViewFootpath {
                to_stop: fp.to.0,
                walk_sec: self.override_hub_walk_sec(stop, fp.to.0, fp.kind, fp.walk_sec),
                is_inter_level: matches!(fp.kind, rtr_timetable::FootpathKind::InterLevel),
                step_free: fp.step_free,
            })
            .collect()
    }

    fn base_transfer_sec(&self, from_stop: u32, to_stop: u32) -> u32 {
        if let Some(sec) = self.user_walk_sec(from_stop, to_stop) {
            return sec;
        }
        self.default_base_transfer_sec(from_stop, to_stop)
    }

    fn user_override_transfer_sec(&self, from_stop: u32, to_stop: u32) -> Option<u32> {
        self.user_walk_sec(from_stop, to_stop)
    }

    fn default_transfer_sec(&self, from_stop: u32, to_stop: u32) -> u32 {
        if from_stop != to_stop {
            // Prefer the (hub-aware) footpath walk, as RAPTOR does for cross-stop transfers.
            if let Some(fp) = self
                .timetable
                .footpaths_from(StopIdx(from_stop))
                .iter()
                .find(|fp| fp.to.0 == to_stop)
            {
                return self.default_hub_walk_sec(from_stop, to_stop, fp.kind, fp.walk_sec);
            }
        }
        self.default_base_transfer_sec(from_stop, to_stop)
    }

    fn visit_user_override_stops(&self, f: &mut dyn FnMut(u32)) {
        let Some(w) = self.user_walks else {
            return;
        };
        for c in w.clusters() {
            if let Some(cl) = self.timetable.cluster(c) {
                for m in &cl.members {
                    f(m.0);
                }
            }
        }
    }

    fn min_policy_transfer_sec(&self) -> u32 {
        self.min_policy_transfer_sec
    }

    fn stay_seated_next(&self, trip: u32) -> Option<u32> {
        if trip >= self.timetable.n_trips() as u32 {
            return None;
        }
        self.timetable.stay_seated_next(TripIdx(trip)).map(|t| t.0)
    }

    fn coupling_peers_at(&self, trip: u32, at_stop: u32) -> Vec<u32> {
        self.couplings
            .couplings_by_trip_stop
            .get(&(trip, at_stop))
            .cloned()
            .unwrap_or_default()
    }

    fn track_at(&self, trip: u32, pos: usize) -> Option<String> {
        if trip >= self.timetable.n_trips() as u32 {
            return None;
        }
        self.rt
            .live_track_at(TripIdx(trip), pos as u32)
            .map(str::to_string)
    }

    fn stop_global_ref(&self, stop: u32) -> Option<&str> {
        self.timetable
            .stop(StopIdx(stop))
            .and_then(|s| s.global_ref.as_deref())
    }

    fn stop_platform_code(&self, stop: u32) -> Option<&str> {
        self.timetable
            .stop(StopIdx(stop))
            .and_then(|s| s.platform_code.as_deref())
    }

    fn stop_coords(&self, stop: u32) -> Option<(f64, f64)> {
        self.timetable.stop(StopIdx(stop)).map(|s| (s.lat, s.lon))
    }

    fn pathway_length_m(&self, from_stop: u32, to_stop: u32) -> Option<f32> {
        self.timetable
            .pathway_length_m(StopIdx(from_stop), StopIdx(to_stop))
    }

    fn platform_ifopt_at(&self, trip: u32, pos: usize) -> Option<String> {
        if trip >= self.timetable.n_trips() as u32 {
            return None;
        }
        self.rt
            .live_platform_ifopt_at(TripIdx(trip), pos as u32)
            .map(str::to_string)
    }

    fn trip_service_date(&self, trip: u32) -> Option<ServiceDate> {
        let base_t = self.timetable.n_trips() as u32;
        if trip < base_t {
            self.timetable
                .trip(TripIdx(trip))
                .and_then(|t| ServiceDate::from_display(&t.service_date))
        } else {
            let idx = (trip - base_t) as usize;
            self.extra_trip(idx)
                .and_then(|a| ServiceDate::from_display(&a.signature.service_date))
        }
    }

    fn trip_headsign(&self, trip: u32) -> Option<&str> {
        if trip >= self.timetable.n_trips() as u32 {
            return None;
        }
        self.timetable
            .trip(TripIdx(trip))
            .map(|t| t.headsign.as_str())
    }

    fn trip_direction_id(&self, trip: u32) -> Option<u8> {
        if trip >= self.timetable.n_trips() as u32 {
            return None;
        }
        self.timetable
            .trip(TripIdx(trip))
            .and_then(|t| t.direction_id)
    }

    fn trip_couplings(&self, trip: u32) -> Vec<ViewCoupling> {
        if trip >= self.timetable.n_trips() as u32 {
            return Vec::new();
        }
        self.timetable
            .couplings_of(TripIdx(trip))
            .filter_map(|c| {
                let kind = match c.kind {
                    CouplingKind::Split => ViewCouplingKind::Split,
                    CouplingKind::Join => ViewCouplingKind::Join,
                };
                let peer_trip = if c.a.0 == trip {
                    c.b.0
                } else if c.b.0 == trip {
                    c.a.0
                } else {
                    return None;
                };
                Some(ViewCoupling {
                    kind,
                    at_stop: c.at_stop.0,
                    peer_trip,
                })
            })
            .collect()
    }

    fn trip_rt_coupling_hints(&self, trip: u32) -> Vec<RtCouplingHint> {
        if trip >= self.timetable.n_trips() as u32 {
            return Vec::new();
        }
        self.rt
            .trip_rt(TripIdx(trip))
            .map(|tr| tr.coupling_hints.clone())
            .unwrap_or_default()
    }

    fn trip_vehicle_sequence_available(&self, trip: u32) -> Option<bool> {
        if trip >= self.timetable.n_trips() as u32 {
            return None;
        }
        self.rt
            .trip_rt(TripIdx(trip))
            .and_then(|tr| tr.vehicle_sequence_available)
    }

    fn cluster_name(&self, stop: u32) -> Option<&str> {
        self.timetable
            .cluster_of(StopIdx(stop))
            .and_then(|c| self.timetable.cluster(c))
            .map(|cl| cl.name.as_str())
    }

    fn display_train_label(&self, trip: u32) -> Option<String> {
        let base_t = self.timetable.trips().len() as u32;
        if trip >= base_t {
            return None;
        }
        let tidx = TripIdx(trip);
        let t = self.timetable.trip(tidx)?;
        let line = self.timetable.line(t.line)?;
        let live_override = if line.is_long_distance {
            self.rt
                .trip_rt(tidx)
                .and_then(|tr| tr.train_number_override.as_deref())
                .filter(|s| !s.is_empty())
        } else {
            None
        };
        let raw = if let Some(ov) = live_override {
            ov
        } else if !line.is_long_distance && !line.short_name.is_empty() {
            line.short_name.as_str()
        } else if !t.short_name.is_empty() {
            t.short_name.as_str()
        } else {
            line.short_name.as_str()
        };
        Some(crate::raptor::format_display_train_label(
            raw,
            &line.service_class,
        ))
    }

    fn same_island_for_tracks(
        &self,
        stop_a: u32,
        track_a: Option<&str>,
        stop_b: u32,
        track_b: Option<&str>,
    ) -> bool {
        let date = self
            .timetable
            .primary_service_dates()
            .first()
            .and_then(ServiceDate::from_display);
        if let Some(pl) = self.platform_layouts {
            return pl.is_same_island(self, stop_a, track_a, stop_b, track_b, date);
        }
        if stop_a == stop_b || self.stop_level(stop_a) != self.stop_level(stop_b) {
            return false;
        }
        let raw_a = track_a.or_else(|| self.stop_platform_code(stop_a));
        let raw_b = track_b.or_else(|| self.stop_platform_code(stop_b));
        if let (Some(ca), Some(cb)) = (self.cluster_of_stop(stop_a), self.cluster_of_stop(stop_b))
            && ca == cb
            && let (Some(ra), Some(rb)) = (raw_a, raw_b)
            && let (Some((ia, ta)), Some((ib, tb))) = (ra.split_once(':'), rb.split_once(':'))
            && !ta.contains(':')
            && !tb.contains(':')
        {
            return ia.trim() == ib.trim() && !ia.trim().is_empty() && ta.trim() != tb.trim();
        }
        false
    }

    fn trip_is_long_distance(&self, trip: u32) -> Option<bool> {
        let base_t = self.timetable.n_trips() as u32;
        if trip < base_t {
            let t = self.timetable.trip(TripIdx(trip))?;
            self.timetable.line(t.line).map(|l| l.is_long_distance)
        } else {
            let idx = (trip - base_t) as usize;
            let added = self.extra_trip(idx)?;
            Some(
                added
                    .line
                    .as_ref()
                    .map(|l| l.is_long_distance)
                    .unwrap_or_else(|| {
                        is_long_distance_service_class(&added.signature.service_class)
                    }),
            )
        }
    }

    #[inline]
    fn trip_juid(&self, trip: u32) -> Option<JourneyUidV2> {
        let base_t = self.timetable.n_trips() as u32;
        if trip < base_t
            && let Some(slot) = self.trip_juids.and_then(|v| v.get(trip as usize))
        {
            return slot.clone();
        }
        self.trip_meta(trip).map(|m| m.journey_uid)
    }

    fn trip_is_added_or_duplicated(&self, trip: u32) -> bool {
        let base_t = self.timetable.n_trips() as u32;
        if trip < base_t {
            matches!(
                self.rt.trip_state(TripIdx(trip)),
                RealtimeState::Added | RealtimeState::Duplicated
            )
        } else {
            true
        }
    }

    fn has_trip_rt(&self, trip: u32) -> bool {
        let base_t = self.timetable.n_trips() as u32;
        if trip < base_t {
            self.rt.contains_trip(TripIdx(trip))
        } else {
            true
        }
    }

    fn has_any_couplings(&self) -> bool {
        !self.couplings.couplings_by_trip_stop.is_empty()
    }

    fn route_trip_range(&self, route: u32) -> Option<(u32, u32)> {
        let base_r = self.timetable.n_routes() as u32;
        if route < base_r {
            let r = self.timetable.route(RouteIdx(route))?;
            Some((r.first_trip.0, r.n_trips))
        } else {
            let idx = route - base_r;
            if (idx as usize) < self.extra_trips_len() {
                let base_t = self.timetable.n_trips() as u32;
                Some((base_t.saturating_add(idx), 1))
            } else {
                None
            }
        }
    }

    fn route_is_fifo_static(&self, route: u32) -> bool {
        route < self.timetable.n_routes() as u32
    }

    #[inline]
    fn route_max_pos_delay_sec(&self, route: u32) -> Option<i32> {
        let slice = self.route_max_pos_delay?;
        slice.get(route as usize).copied()
    }

    #[inline]
    fn route_max_neg_delay_sec(&self, route: u32) -> Option<i32> {
        let slice = self.route_max_neg_delay?;
        slice.get(route as usize).copied()
    }

    fn visit_rt_trip_ids(&self, f: &mut dyn FnMut(u32)) -> bool {
        for &tidx in self.rt.trips.keys() {
            f(tidx.0);
        }
        let base_t = self.timetable.n_trips() as u32;
        for i in 0..self.extra_trips_len() {
            f(base_t.saturating_add(i as u32));
        }
        true
    }

    fn route_is_long_distance(&self, route: u32) -> Option<bool> {
        let base_r = self.timetable.n_routes() as u32;
        if route < base_r {
            let r = self.timetable.route(RouteIdx(route))?;
            self.timetable.line(r.line).map(|l| l.is_long_distance)
        } else {
            let base_t = self.timetable.n_trips() as u32;
            self.trip_is_long_distance(base_t.saturating_add(route - base_r))
        }
    }

    fn route_n_stops(&self, route: u32) -> usize {
        let base_r = self.timetable.n_routes() as u32;
        if route < base_r {
            self.timetable
                .route(RouteIdx(route))
                .map_or(0, |r| r.stops.len())
        } else {
            let idx = (route - base_r) as usize;
            self.extra_trip(idx).map_or(0, |t| t.stops.len())
        }
    }

    fn trip_sched_dep_at(&self, trip: u32, pos: usize) -> Option<rtr_core::SchedEpoch> {
        let base_t = self.timetable.n_trips() as u32;
        if trip < base_t {
            self.timetable
                .stop_time(TripIdx(trip), pos)
                .map(|st| st.dep)
        } else {
            let idx = (trip - base_t) as usize;
            self.extra_trip(idx)
                .and_then(|t| t.sched_times.get(pos))
                .map(|st| st.dep)
        }
    }

    fn trip_stop_at(&self, trip: u32, pos: usize) -> Option<ViewStopTime> {
        let base_t = self.timetable.n_trips() as u32;
        if trip < base_t {
            let tidx = TripIdx(trip);
            let s = *self.timetable.stops_of_trip(tidx).get(pos)?;
            let st = self.timetable.stop_time(tidx, pos)?;
            Some(ViewStopTime {
                stop: s.0,
                seq: st.seq,
                sched_arr: st.arr,
                sched_dep: st.dep,
                pickup: st.pickup,
                drop_off: st.drop_off,
            })
        } else {
            let idx = (trip - base_t) as usize;
            let added = self.extra_trip(idx)?;
            let s = *added.stops.get(pos)?;
            let st = added.sched_times.get(pos)?;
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

    fn visit_routes_at_stop(&self, stop: u32, f: &mut dyn FnMut(u32, u32)) {
        for rs in self.timetable.routes_at_stop(StopIdx(stop)) {
            f(rs.route.0, rs.pos);
        }
        if let Some(extra) = self.extra.extra_stop_routes.get(&stop) {
            for &(r, p) in extra {
                f(r, p);
            }
        }
    }

    fn visit_route_trips(&self, route: u32, f: &mut dyn FnMut(u32)) {
        if let Some((first, n)) = self.route_trip_range(route) {
            for k in 0..n {
                f(first.saturating_add(k));
            }
        }
    }

    fn visit_footpaths_from(&self, stop: u32, f: &mut dyn FnMut(ViewFootpath)) {
        for fp in self.timetable.footpaths_from(StopIdx(stop)) {
            f(ViewFootpath {
                to_stop: fp.to.0,
                walk_sec: self.override_hub_walk_sec(stop, fp.to.0, fp.kind, fp.walk_sec),
                is_inter_level: matches!(fp.kind, rtr_timetable::FootpathKind::InterLevel),
                step_free: fp.step_free,
            });
        }
    }

    #[inline]
    fn stop_cluster_idx(&self, stop: u32) -> Option<u32> {
        self.timetable.cluster_of(StopIdx(stop)).map(|c| c.0)
    }

    #[inline]
    fn cluster_idx(&self, cluster: &ClusterId) -> Option<u32> {
        self.timetable.cluster_idx(cluster).map(|c| c.0)
    }

    #[inline]
    fn with_trip_stop_times<R>(&self, trip: u32, f: impl FnOnce(TripStopTimes<'_>) -> R) -> R {
        let base_t = self.timetable.n_trips() as u32;
        if trip < base_t {
            let tidx = TripIdx(trip);
            let stops = self.timetable.stops_of_trip(tidx);
            let times = self.timetable.stop_times_of_trip(tidx);
            f(TripStopTimes::Split { stops, times })
        } else {
            let idx = (trip - base_t) as usize;
            if let Some(added) = self.extra_trip(idx) {
                f(TripStopTimes::Split {
                    stops: added.stops.as_slice(),
                    times: added.sched_times.as_slice(),
                })
            } else {
                f(TripStopTimes::Flat(&[]))
            }
        }
    }

    #[inline]
    fn with_route_trip_stop_times<R>(
        &self,
        route: u32,
        k: u32,
        f: impl FnOnce(TripStopTimes<'_>) -> R,
    ) -> R {
        let base_r = self.timetable.n_routes() as u32;
        if route < base_r {
            let (stops, times) = self.timetable.route_trip_stop_times(RouteIdx(route), k);
            f(TripStopTimes::Split { stops, times })
        } else {
            let idx = (route - base_r) as usize;
            if let Some(added) = self.extra_trip(idx) {
                f(TripStopTimes::Split {
                    stops: added.stops.as_slice(),
                    times: added.sched_times.as_slice(),
                })
            } else {
                f(TripStopTimes::Flat(&[]))
            }
        }
    }

    fn first_route_trip_at_or_after(
        &self,
        route: u32,
        pos: usize,
        min_dep: rtr_core::SchedEpoch,
    ) -> Option<u32> {
        let base_r = self.timetable.n_routes() as u32;
        if route < base_r {
            self.timetable
                .first_trip_offset_at_or_after(RouteIdx(route), pos, min_dep)
        } else {
            Some(0)
        }
    }

    fn fill_trip_stop_times(&self, trip: u32, out: &mut Vec<ViewStopTime>) {
        out.clear();
        let base_t = self.timetable.n_trips() as u32;
        if trip < base_t {
            let tidx = TripIdx(trip);
            let stops = self.timetable.stops_of_trip(tidx);
            let sts = self.timetable.stop_times_of_trip(tidx);
            out.reserve(stops.len().saturating_sub(out.capacity()));
            for (&s, st) in stops.iter().zip(sts.iter()) {
                out.push(ViewStopTime {
                    stop: s.0,
                    seq: st.seq,
                    sched_arr: st.arr,
                    sched_dep: st.dep,
                    pickup: st.pickup,
                    drop_off: st.drop_off,
                });
            }
        } else {
            let idx = (trip - base_t) as usize;
            if let Some(added) = self.extra_trip(idx) {
                for (&s, st) in added.stops.iter().zip(added.sched_times.iter()) {
                    out.push(ViewStopTime {
                        stop: s.0,
                        seq: st.seq,
                        sched_arr: st.arr,
                        sched_dep: st.dep,
                        pickup: st.pickup,
                        drop_off: st.drop_off,
                    });
                }
            }
        }
    }

    fn fill_coupling_peers_at(&self, trip: u32, at_stop: u32, out: &mut Vec<u32>) {
        out.clear();
        if let Some(list) = self.couplings.couplings_by_trip_stop.get(&(trip, at_stop)) {
            out.extend_from_slice(list);
        }
    }

    fn fill_footpaths_from(&self, stop: u32, out: &mut Vec<ViewFootpath>) {
        out.clear();
        for fp in self.timetable.footpaths_from(StopIdx(stop)) {
            out.push(ViewFootpath {
                to_stop: fp.to.0,
                walk_sec: self.override_hub_walk_sec(stop, fp.to.0, fp.kind, fp.walk_sec),
                is_inter_level: matches!(fp.kind, rtr_timetable::FootpathKind::InterLevel),
                step_free: fp.step_free,
            });
        }
    }

    fn fill_routes_at_stop(&self, stop: u32, out: &mut Vec<(u32, u32)>) {
        out.clear();
        for rs in self.timetable.routes_at_stop(StopIdx(stop)) {
            out.push((rs.route.0, rs.pos));
        }
        if let Some(extra) = self.extra.extra_stop_routes.get(&stop) {
            out.extend_from_slice(extra);
        }
    }
}

fn is_long_distance_service_class(service_class: &str) -> bool {
    matches!(
        service_class.trim().to_ascii_uppercase().as_str(),
        "ICE"
            | "ECE"
            | "IC"
            | "EC"
            | "ECM"
            | "NJ"
            | "EN"
            | "TGV"
            | "THA"
            | "EST"
            | "ES"
            | "FLX"
            | "RJX"
            | "RJ"
            | "WB"
            | "IRX"
            | "FV"
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use chrono::NaiveDate;
    use rtr_core::{OpenLicense, RouteId, SchedEpoch, TripId, TzId};
    use rtr_timetable::{
        LocationKind, RawInterLevelEdge, RawLine, RawStop, RawTransfer, RawTrip, StopTime,
        TimetableBuilder, TransferPolicy,
    };

    #[test]
    fn cluster_access_keeps_same_level_zero_and_takes_min_inter_level() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBySa4,
                Some("v1".to_string()),
                "h".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();

        // Cluster A: anchor (Surface, unserved Station) + plat_a (Surface, served) + plat_tief (Tief, served)
        let a_parent = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("a_parent").unwrap(),
                name: "Hub A".to_string(),
                lat: 48.7834,
                lon: 9.1802,
                kind: LocationKind::Station,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let a_surf = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("a_surf").unwrap(),
                name: "Hub A Gl.1".to_string(),
                lat: 48.7834,
                lon: 9.1802,
                kind: LocationKind::Platform,
                parent_id: Some(StopId::new("a_parent").unwrap()),
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("1".to_string()),
                global_ref: None,
            })
            .unwrap();
        let a_tief = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("a_tief").unwrap(),
                name: "Hub A (tief) Gl.101".to_string(),
                lat: 48.7834,
                lon: 9.1802,
                kind: LocationKind::Platform,
                parent_id: Some(StopId::new("a_parent").unwrap()),
                tz: tz.clone(),
                level: LevelTag::Tief,
                platform_code: Some("101".to_string()),
                global_ref: None,
            })
            .unwrap();
        // Separate cluster B connected via two explicit InterLevel edges (280s from parent, 195s from a_tief).
        let b_surf = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("b_surf").unwrap(),
                name: "Hub B".to_string(),
                lat: 48.7900,
                lon: 9.1900,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("10".to_string()),
                global_ref: None,
            })
            .unwrap();
        // Separate cluster C connected ONLY via a GTFS transfer (NOT InterLevel) — must NOT be added.
        let c_surf = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("c_surf").unwrap(),
                name: "Hub C".to_string(),
                lat: 48.7950,
                lon: 9.1950,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("2".to_string()),
                global_ref: None,
            })
            .unwrap();

        b.add_inter_level_edge(RawInterLevelEdge {
            from: a_parent,
            to: a_tief,
            walk_sec: 360,
            step_free: false,
        });
        b.add_inter_level_edge(RawInterLevelEdge {
            from: a_surf,
            to: a_tief,
            walk_sec: 210,
            step_free: true,
        });
        b.add_inter_level_edge(RawInterLevelEdge {
            from: a_parent,
            to: b_surf,
            walk_sec: 280,
            step_free: false,
        });
        b.add_inter_level_edge(RawInterLevelEdge {
            from: a_tief,
            to: b_surf,
            walk_sec: 195,
            step_free: true,
        });
        b.add_transfer(RawTransfer {
            from: a_surf,
            to: c_surf,
            min_transfer_sec: 150,
        });

        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("l1").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                operator_uid: None,
                agency_name: None,
                short_name: "RE1".to_string(),
                long_name: "RE1".to_string(),
                route_type: 106,
                service_class: "RE".to_string(),
                is_long_distance: false,
            })
            .unwrap();
        let st = |s: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(1_766_397_600 + s),
            dep: SchedEpoch::from_utc(1_766_397_600 + s),
            seq,
            pickup: true,
            drop_off: true,
        };
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("t1").unwrap(),
            service_date: date,
            short_name: "RE1".to_string(),
            headsign: "Hub C".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (a_surf, st(0, 1)),
                (a_tief, st(300, 2)),
                (b_surf, st(600, 3)),
                (c_surf, st(900, 4)),
            ],
        });

        let tt = b.build().unwrap();
        let rt = RtOverlay::empty();
        let view = TimetableRtView::new(&tt, &rt);

        let a_surf_idx = tt.stop_idx_str("a_surf").unwrap();
        let a_tief_idx = tt.stop_idx_str("a_tief").unwrap();
        let b_surf_idx = tt.stop_idx_str("b_surf").unwrap();
        let c_surf_idx = tt.stop_idx_str("c_surf").unwrap();
        let cluster_a = tt.cluster_id_of(a_surf_idx).unwrap();
        let access = view.cluster_access_stops(cluster_a);

        // Same-level member stays 0 s.
        let ea_surf = access.iter().find(|a| a.stop == a_surf_idx.0).unwrap();
        assert_eq!(ea_surf.access_sec, 0);

        // Different-level member takes min(360, 210) = 210 s and step_free = true.
        let ea_tief = access.iter().find(|a| a.stop == a_tief_idx.0).unwrap();
        assert_eq!(ea_tief.access_sec, 210);
        assert!(ea_tief.step_free);

        // Direct InterLevel cross-cluster neighbor takes min(280, 195) = 195 s and step_free = true.
        let eb = access.iter().find(|a| a.stop == b_surf_idx.0).unwrap();
        assert_eq!(eb.access_sec, 195);
        assert!(eb.step_free);

        // Non-InterLevel GTFS transfer neighbor must NOT be added.
        assert!(access.iter().all(|a| a.stop != c_surf_idx.0));
    }

    #[test]
    fn trip_meta_and_route_query_use_line_short_name_for_juid() {
        use crate::forecast::{
            ForecastAvailability, ForecastSnapshotMeta, InMemoryForecastSource, NUM_DELAY_BINS,
            StopEventForecast,
        };
        use crate::meat::{RoutingConfig, route_query};
        use rtr_core::{
            FactorVec, OpenLicense, QueryRequest, RiskProfile, RouteId, SchedEpoch, StudentNu,
            TicketMode, TripId, TzId, WalkPace,
        };

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                OpenLicense::CcBySa4,
                Some("v1".to_string()),
                "h".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();

        let origin = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("berlin_hbf").unwrap(),
                name: "Berlin Hbf".to_string(),
                lat: 52.5251,
                lon: 13.3694,
                kind: LocationKind::Station,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let dest = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("koeln_hbf").unwrap(),
                name: "Köln Hbf".to_string(),
                lat: 50.9429,
                lon: 6.9589,
                kind: LocationKind::Station,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();

        let op = OperatorUid::from_parts(
            &FeedId::new("delfi").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("r_ice11").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                operator_uid: Some(op.clone()),
                agency_name: Some("DB Fernverkehr".to_string()),
                short_name: "ICE 11".to_string(),
                long_name: "ICE 11".to_string(),
                route_type: 101,
                service_class: "ICE".to_string(),
                is_long_distance: true,
            })
            .unwrap();

        let dep_epoch = SchedEpoch::from_utc(1_766_412_000);
        let arr_epoch = SchedEpoch::from_utc(1_766_426_400);
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("t_delfi_695").unwrap(),
            service_date: date,
            short_name: "000695".to_string(),
            headsign: "Köln Hbf".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    origin,
                    StopTime {
                        arr: dep_epoch,
                        dep: dep_epoch,
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    dest,
                    StopTime {
                        arr: arr_epoch,
                        dep: arr_epoch,
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });

        let tt = b.build().unwrap();
        let rt = RtOverlay::empty();
        let view = TimetableRtView::new(&tt, &rt);

        let origin_idx = tt.stop_idx_str("berlin_hbf").unwrap();
        let dest_idx = tt.stop_idx_str("koeln_hbf").unwrap();
        let origin_cluster = tt.cluster_id_of(origin_idx).unwrap().clone();
        let dest_cluster = tt.cluster_id_of(dest_idx).unwrap().clone();

        let expected_juid = JourneyUidV2::compute(&JourneyUidKey {
            operator_uid: op.clone(),
            service_class: "ICE".to_string(),
            line_token: "ICE 11".to_string(),
            origin_cluster: origin_cluster.clone(),
            dest_cluster: dest_cluster.clone(),
            service_date: "2026-12-22".to_string(),
            disambig: "t_delfi_695".to_string(),
        })
        .unwrap();
        let wrong_juid = JourneyUidV2::compute(&JourneyUidKey {
            operator_uid: op,
            service_class: "ICE".to_string(),
            line_token: "000695".to_string(),
            origin_cluster: origin_cluster.clone(),
            dest_cluster: dest_cluster.clone(),
            service_date: "2026-12-22".to_string(),
            disambig: "t_delfi_695".to_string(),
        })
        .unwrap();
        assert_ne!(expected_juid, wrong_juid);

        let meta = view.trip_meta(0).expect("trip 0 meta");
        assert_eq!(meta.line_name, "000695");
        assert_eq!(meta.journey_uid, expected_juid);

        let mut fc_source = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: None,
            bundle_sha256: Some("test-bundle".to_string()),
            copula_nu: StudentNu::GAUSSIAN_SENTINEL,
        });
        let mut pmf15 = [0.0f32; NUM_DELAY_BINS];
        pmf15[0] = 0.5;
        pmf15[3] = 0.3;
        pmf15[6] = 0.2;
        let fc = StopEventForecast::from_factor_vec_with_stats(
            0.02,
            0.25,
            0.08,
            4.5,
            2.0,
            7.0,
            12.0,
            18.0,
            16.0,
            pmf15,
            None,
            FactorVec::zero(),
        );
        fc_source.insert(expected_juid.clone(), 1, fc.clone());
        fc_source.insert(expected_juid, 2, fc);

        let req = QueryRequest {
            origin: origin_cluster,
            destination: dest_cluster,
            min_dep: SchedEpoch::from_utc(dep_epoch.get() - 300),
            max_dep: SchedEpoch::from_utc(dep_epoch.get() + 300),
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
        let resp = route_query(
            &view,
            &fc_source,
            &req,
            rtr_core::EpochSec::new(dep_epoch.get() - 600),
            &RoutingConfig::default(),
        )
        .unwrap();
        assert_eq!(resp.itineraries.len(), 1);
        let it = &resp.itineraries[0];
        assert!(it.metrics.has_forecast, "expected forecast on itinerary");
        assert!(it.legs[0].has_forecast, "expected forecast on leg 0");
        assert!(it.metrics.expected_duration_min.is_some_and(f64::is_finite));
        assert!(it.metrics.p50_duration_min.is_some_and(f64::is_finite));
        assert!(it.metrics.p90_duration_min.is_some_and(f64::is_finite));
        assert!(it.metrics.cvar90_duration_min.is_some_and(f64::is_finite));
    }

    #[test]
    fn trip_meta_prefers_line_short_for_regional_and_trip_short_for_ld() {
        use chrono::NaiveDate;
        use rtr_core::{AgencyId, OpenLicense, OperatorUid, RouteId, StopId, TripId, TzId};
        use rtr_timetable::{RawLine, RawStop, RawTrip, StopTime};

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
        let op = OperatorUid::from_parts(
            &FeedId::new("delfi").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("S1").unwrap(),
                name: "Mannheim, Hauptbahnhof".to_string(),
                lat: 49.4793,
                lon: 8.4689,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("4".to_string()),
                global_ref: None,
            })
            .unwrap();
        let s2 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("S2").unwrap(),
                name: "Stuttgart Hauptbahnhof".to_string(),
                lat: 48.7840,
                lon: 9.1816,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("7".to_string()),
                global_ref: None,
            })
            .unwrap();
        let s3 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("S3").unwrap(),
                name: "Stuttgart Hauptbahnhof (tief)".to_string(),
                lat: 48.7841,
                lon: 9.1817,
                kind: LocationKind::Platform,
                parent_id: Some(StopId::new("S2").unwrap()),
                tz,
                level: LevelTag::Tief,
                platform_code: Some("102".to_string()),
                global_ref: None,
            })
            .unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let dep = SchedEpoch::from_utc(1_766_390_400);
        let arr = SchedEpoch::from_utc(1_766_392_200);

        let l_reg = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("l_s3").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                operator_uid: Some(op.clone()),
                agency_name: None,
                short_name: "S3".to_string(),
                long_name: "S3".to_string(),
                route_type: 109,
                service_class: "S".to_string(),
                is_long_distance: false,
            })
            .unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: l_reg,
            id: TripId::new("3529353361").unwrap(),
            service_date: date,
            short_name: "038331".to_string(),
            headsign: "Karlsruhe".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    s1,
                    StopTime {
                        seq: 1,
                        arr: dep,
                        dep,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    s2,
                    StopTime {
                        seq: 2,
                        arr,
                        dep: arr,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });

        let l_ld = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("l_ice").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                operator_uid: Some(op),
                agency_name: None,
                short_name: "ICE".to_string(),
                long_name: "ICE".to_string(),
                route_type: 101,
                service_class: "ICE".to_string(),
                is_long_distance: true,
            })
            .unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: l_ld,
            id: TripId::new("3529416374").unwrap(),
            service_date: date,
            short_name: "000591".to_string(),
            headsign: "München".to_string(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    s1,
                    StopTime {
                        seq: 1,
                        arr: dep,
                        dep,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    s2,
                    StopTime {
                        seq: 2,
                        arr,
                        dep: arr,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });

        let tt = b.build().unwrap();
        let rt = RtOverlay::empty();
        let mut rules = crate::hub_transfers::HubTransferRules::new();
        rules.insert(
            "stuttgart hbf",
            crate::hub_transfers::HubTransferRule {
                same_zone_sec: 420,
                same_zone_floor_sec: 240,
                zone_same_sec: [("tief".to_string(), (180, 120))].into_iter().collect(),
                zone_pairs: vec![crate::hub_transfers::HubZonePairRule {
                    from_zone: "main".to_string(),
                    to_zone: "tief".to_string(),
                    walk_sec: 720,
                    floor_sec: 420,
                    ..crate::hub_transfers::HubZonePairRule::default()
                }],
                ..crate::hub_transfers::HubTransferRule::default()
            },
        );
        rules.insert(
            "mannheim hbf",
            crate::hub_transfers::HubTransferRule {
                same_zone_sec: 420,
                same_zone_floor_sec: 240,
                zone_same_sec: Default::default(),
                zone_pairs: Vec::new(),
                ..crate::hub_transfers::HubTransferRule::default()
            },
        );
        let compiled = rules.compile_for(&tt);
        let view = TimetableRtView::new(&tt, &rt).with_hub_transfers(Some(&compiled));

        // Regional uses line.short_name ("S3"), LD keeps trip.short_name ("000591").
        assert_eq!(view.trip_meta(0).unwrap().line_name, "S3");
        assert_eq!(view.trip_meta(1).unwrap().line_name, "000591");

        // Hub transfer overrides match DELFI names and keep min_policy_transfer_sec admissible.
        assert_eq!(view.base_transfer_sec(s2, s3), 720);
        assert_eq!(view.base_transfer_sec(s3, s2), 720);
        assert_eq!(view.min_policy_transfer_sec(), 120);
        assert!(compiled.matched_clusters() >= 2);
    }

    #[test]
    fn added_trips_without_static_line_classify_all_ld_service_classes() {
        use rtr_timetable::{AddedTrip, AddedTripSignature};

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "ab".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("S1").unwrap(),
                name: "Köln Hbf".to_string(),
                lat: 50.943,
                lon: 6.958,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("1".to_string()),
                global_ref: None,
            })
            .unwrap();
        let s2 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("S2").unwrap(),
                name: "Aachen Hbf".to_string(),
                lat: 50.767,
                lon: 6.091,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("2".to_string()),
                global_ref: None,
            })
            .unwrap();
        let tt = b.build().unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let dep = SchedEpoch::from_utc(1_766_390_400);
        let arr = SchedEpoch::from_utc(1_766_392_200);

        let mk_added = |rt_id: &str, cls: &str, tok: &str| AddedTrip {
            rt_trip_id: TripId::new(rt_id).unwrap(),
            feed: FeedId::new("delfi").unwrap(),
            signature: AddedTripSignature {
                service_date: date,
                service_class: cls.to_string(),
                line_token: tok.to_string(),
                origin_stop: StopId::new("S1").unwrap(),
                dest_stop: StopId::new("S2").unwrap(),
                first_dep: dep,
            },
            line: None,
            stops: vec![StopIdx(s1), StopIdx(s2)],
            sched_times: vec![
                StopTime {
                    arr: dep,
                    dep,
                    seq: 1,
                    pickup: true,
                    drop_off: false,
                },
                StopTime {
                    arr,
                    dep: arr,
                    seq: 2,
                    pickup: false,
                    drop_off: true,
                },
            ],
            rt_events: vec![rtr_timetable::StopEventRt::NO_DATA; 2],
            state: RealtimeState::Added,
            matched_static: None,
        };

        let mut ov = RtOverlay::empty();
        ov.added_trips = vec![
            mk_added("ADD_THA", "THA", "THA 9400"),
            mk_added("ADD_ECM", "ECM", "ECM 1"),
            mk_added("ADD_FV", "FV", "82"),
            mk_added("ADD_EST", "EST", "EST 9000"),
            mk_added("ADD_ES", "ES", "ES 12"),
            mk_added("ADD_WB", "WB", "WB 900"),
            mk_added("ADD_IRX", "IRX", "IRX 100"),
            mk_added("ADD_RE", "RE", "RE 1"),
        ];
        let view = TimetableRtView::new(&tt, &ov);
        let base_t = tt.n_trips() as u32;

        for (offset, expected_ld, label) in [
            (0u32, true, "THA"),
            (1, true, "ECM"),
            (2, true, "FV"),
            (3, true, "EST"),
            (4, true, "ES"),
            (5, true, "WB"),
            (6, true, "IRX"),
            (7, false, "RE"),
        ] {
            let tidx = base_t + offset;
            assert_eq!(
                view.trip_is_long_distance(tidx),
                Some(expected_ld),
                "trip_is_long_distance mismatch for ADDED {label}"
            );
            assert_eq!(
                view.trip_meta(tidx).map(|m| m.is_long_distance),
                Some(expected_ld),
                "trip_meta.is_long_distance mismatch for ADDED {label}"
            );
        }
    }

    #[test]
    fn trip_stop_rt_propagates_upstream_delay_into_missing_intermediate_stop() {
        use rtr_timetable::{StopEventRt, TripRt};
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mk_stop = |b: &mut TimetableBuilder, id: &str, name: &str, lat: f64, lon: f64| {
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
                platform_code: None,
                global_ref: None,
            })
            .unwrap()
        };
        let s0 = mk_stop(&mut b, "duisburg", "Duisburg Hbf", 51.43, 6.77);
        let s1 = mk_stop(&mut b, "dus_air", "Düsseldorf Flughafen", 51.29, 6.77);
        let s2 = mk_stop(&mut b, "dus_hbf", "Düsseldorf Hbf", 51.22, 6.79);
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("RE11").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "RE 11".into(),
                long_name: "RE 11".into(),
                route_type: 106,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("re11_2tte").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 23).unwrap(),
            short_name: "RE11".into(),
            headsign: String::new(),
            block_id: None,
            direction_id: Some(0),
            stop_times: vec![
                (
                    s0,
                    StopTime {
                        arr: SchedEpoch::from_utc(1_000),
                        dep: SchedEpoch::from_utc(1_000),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(1_600),
                        dep: SchedEpoch::from_utc(1_600),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s2,
                    StopTime {
                        arr: SchedEpoch::from_utc(2_200),
                        dep: SchedEpoch::from_utc(2_200),
                        seq: 3,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let mut ov = RtOverlay::empty();
        ov.trips.insert(
            TripIdx(0),
            TripRt {
                state: RealtimeState::Delayed(2220),
                trip_delay_sec: None,
                stop_events: vec![
                    StopEventRt {
                        state: RealtimeState::Delayed(2220),
                        arr_delay_sec: Some(2220),
                        dep_delay_sec: Some(2220),
                        uncertainty_sec: None,
                        track_changed: false,
                    },
                    StopEventRt::NO_DATA,
                    StopEventRt {
                        state: RealtimeState::Delayed(2220),
                        arr_delay_sec: Some(2220),
                        dep_delay_sec: Some(2220),
                        uncertainty_sec: None,
                        track_changed: false,
                    },
                ],
                ..TripRt::default()
            },
        );
        let view = TimetableRtView::new(&tt, &ov);
        let mid_rt = view.trip_stop_rt(0, 1);
        assert_eq!(mid_rt.arr_delay_sec, Some(2220));
        assert_eq!(mid_rt.dep_delay_sec, Some(2220));
        assert_eq!(mid_rt.state, RealtimeState::Delayed(2220));
    }
}
