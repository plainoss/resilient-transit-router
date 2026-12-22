//! Zero-copy adapter implementing [`TimetableView`] for an immutable
//! [`rtr_timetable::Timetable`] paired with a separate
//! [`rtr_timetable::RtOverlay`].

use std::collections::HashMap;

use rtr_core::{
    AgencyId, ClusterEpoch, ClusterId, FeedId, JourneyUidKey, JourneyUidV2, LevelTag, OperatorUid,
    RealtimeState, StopId,
};
use rtr_timetable::idx::{RouteIdx, StopIdx, TripIdx};
use rtr_timetable::{AddedTrip, CouplingKind, RtOverlay, Timetable};

use crate::timetable_view::{
    ClusterAccess, TimetableView, ViewFootpath, ViewStopRt, ViewStopTime, ViewTripMeta,
};

/// Adapter wrapping `(Arc<Timetable>, Arc<RtOverlay>)` borrows for routing.
///
/// Unmatched `ADDED`/`DUPLICATED` overlay trips are appended as virtual routes
/// and trips without mutating or cloning the immutable [`Timetable`].
pub struct TimetableRtView<'a> {
    timetable: &'a Timetable,
    rt: &'a RtOverlay,
    extra_trips: Vec<&'a AddedTrip>,
    extra_stop_routes: HashMap<u32, Vec<(u32, u32)>>,
    couplings_by_trip_stop: HashMap<(u32, u32), Vec<u32>>,
    min_policy_transfer_sec: u32,
}

impl<'a> TimetableRtView<'a> {
    pub fn new(timetable: &'a Timetable, rt: &'a RtOverlay) -> Self {
        let base_routes = timetable.n_routes() as u32;
        let mut extra_trips = Vec::new();
        let mut extra_stop_routes: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
        for added in &rt.added_trips {
            if added.matched_static.is_some()
                || added.stops.len() < 2
                || added.stops.len() != added.sched_times.len()
            {
                continue;
            }
            let v_route = base_routes.saturating_add(extra_trips.len() as u32);
            for (pos, &s) in added.stops.iter().enumerate() {
                extra_stop_routes
                    .entry(s.0)
                    .or_default()
                    .push((v_route, pos as u32));
            }
            extra_trips.push(added);
        }
        let mut couplings_by_trip_stop: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for c in timetable.couplings() {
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
        let p = timetable.transfer_policy();
        let mut min_policy_transfer_sec = p.same_stop_sec.min(p.same_cluster_sec);
        for &(_, s) in &p.cluster_overrides {
            min_policy_transfer_sec = min_policy_transfer_sec.min(s);
        }
        Self {
            timetable,
            rt,
            extra_trips,
            extra_stop_routes,
            couplings_by_trip_stop,
            min_policy_transfer_sec,
        }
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
    fn compute_juid(
        &self,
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
            .and_then(|s| self.timetable.cluster_id_of(s).cloned())
            .or_else(fallback_cluster);
        let dest_cluster = last_stop
            .and_then(|s| self.timetable.cluster_id_of(s).cloned())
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
        self.timetable.n_routes() + self.extra_trips.len()
    }

    fn n_trips(&self) -> usize {
        self.timetable.n_trips() + self.extra_trips.len()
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
            out.push(ClusterAccess {
                stop: s.0,
                access_sec,
                level,
                step_free: sf,
            });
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
        if let Some(extra) = self.extra_stop_routes.get(&stop) {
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
            self.extra_trips
                .get(idx)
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
            if (idx as usize) < self.extra_trips.len() {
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
            let Some(added) = self.extra_trips.get(idx) else {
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
        let (ev, trip_delay_sec, trip_state) = if trip < base_t {
            match self.rt.trip_rt(TripIdx(trip)) {
                Some(tr) => (tr.event_at(pos), tr.trip_delay_sec, tr.state),
                None => return ViewStopRt::NO_DATA,
            }
        } else {
            let idx = (trip - base_t) as usize;
            let (ev, st) = self
                .extra_trips
                .get(idx)
                .map(|t| (t.rt_events.get(pos).copied().unwrap_or_default(), t.state))
                .unwrap_or((Default::default(), RealtimeState::NoData));
            (ev, None, st)
        };
        let trip_unavailable = trip_state.is_unavailable();
        let state = if trip_unavailable && !ev.is_unavailable() {
            trip_state
        } else {
            ev.state
        };
        let (arr_delay_sec, dep_delay_sec) =
            if trip_unavailable || ev.is_unavailable() || ev.state == RealtimeState::NoData {
                (None, None)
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
            self.extra_trips
                .get(idx)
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
            let service_date = t.service_date.format("%Y-%m-%d").to_string();
            let line_name = if t.short_name.is_empty() {
                line.short_name.clone()
            } else {
                t.short_name.clone()
            };
            let juid = self.compute_juid(
                &op,
                &line.service_class,
                &line_name,
                stops.first().copied(),
                stops.last().copied(),
                &service_date,
                t.gtfs_id.as_str(),
            )?;
            let rt_state = self.rt.trip_state(tidx);
            let is_added = matches!(rt_state, RealtimeState::Added | RealtimeState::Duplicated);
            let block_id = t
                .block
                .and_then(|b| self.timetable.block(b))
                .map(|b| b.id.clone());
            let stay_seated_next = self.timetable.stay_seated_next(tidx).map(|nt| nt.0);
            let coupling_peers = self
                .timetable
                .couplings_of(tidx)
                .map(|c| if c.a == tidx { c.b.0 } else { c.a.0 })
                .collect();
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
            let added = self.extra_trips.get(idx)?;
            let line_name = added.signature.line_token.clone();
            let service_class = added.signature.service_class.clone();
            let is_ld = added
                .line
                .as_ref()
                .map(|l| l.is_long_distance)
                .unwrap_or_else(|| {
                    matches!(
                        service_class.to_ascii_uppercase().as_str(),
                        "ICE" | "IC" | "EC" | "ECE" | "NJ" | "EN" | "TGV" | "FLX" | "RJ" | "RJX"
                    )
                });
            let op = match added.line.as_ref().and_then(|l| l.operator_uid.clone()) {
                Some(op) => op,
                None => Self::fallback_operator_uid(&added.feed)?,
            };
            let service_date = added.signature.service_date.format("%Y-%m-%d").to_string();
            let juid = self.compute_juid(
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
                walk_sec: fp.walk_sec,
                is_inter_level: matches!(fp.kind, rtr_timetable::FootpathKind::InterLevel),
                step_free: fp.step_free,
            })
            .collect()
    }

    fn base_transfer_sec(&self, from_stop: u32, to_stop: u32) -> u32 {
        self.timetable
            .min_change_sec(StopIdx(from_stop), StopIdx(to_stop))
            .unwrap_or_else(|| self.timetable.transfer_policy().same_cluster_sec)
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
        self.couplings_by_trip_stop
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

    fn trip_is_long_distance(&self, trip: u32) -> Option<bool> {
        let base_t = self.timetable.n_trips() as u32;
        if trip < base_t {
            let t = self.timetable.trip(TripIdx(trip))?;
            self.timetable.line(t.line).map(|l| l.is_long_distance)
        } else {
            let idx = (trip - base_t) as usize;
            let added = self.extra_trips.get(idx)?;
            Some(
                added
                    .line
                    .as_ref()
                    .map(|l| l.is_long_distance)
                    .unwrap_or_else(|| {
                        matches!(
                            added.signature.service_class.to_ascii_uppercase().as_str(),
                            "ICE"
                                | "IC"
                                | "EC"
                                | "ECE"
                                | "NJ"
                                | "EN"
                                | "TGV"
                                | "FLX"
                                | "RJ"
                                | "RJX"
                        )
                    }),
            )
        }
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
            self.rt.trips.contains_key(&TripIdx(trip))
        } else {
            true
        }
    }

    fn has_any_couplings(&self) -> bool {
        !self.couplings_by_trip_stop.is_empty()
    }

    fn route_trip_range(&self, route: u32) -> Option<(u32, u32)> {
        let base_r = self.timetable.n_routes() as u32;
        if route < base_r {
            let r = self.timetable.route(RouteIdx(route))?;
            Some((r.first_trip.0, r.n_trips))
        } else {
            let idx = route - base_r;
            if (idx as usize) < self.extra_trips.len() {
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
            self.extra_trips.get(idx).map_or(0, |t| t.stops.len())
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
            self.extra_trips
                .get(idx)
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
            let added = self.extra_trips.get(idx)?;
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
        if let Some(extra) = self.extra_stop_routes.get(&stop) {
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
                walk_sec: fp.walk_sec,
                is_inter_level: matches!(fp.kind, rtr_timetable::FootpathKind::InterLevel),
                step_free: fp.step_free,
            });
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
            if let Some(added) = self.extra_trips.get(idx) {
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
        if let Some(list) = self.couplings_by_trip_stop.get(&(trip, at_stop)) {
            out.extend_from_slice(list);
        }
    }

    fn fill_footpaths_from(&self, stop: u32, out: &mut Vec<ViewFootpath>) {
        out.clear();
        for fp in self.timetable.footpaths_from(StopIdx(stop)) {
            out.push(ViewFootpath {
                to_stop: fp.to.0,
                walk_sec: fp.walk_sec,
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
        if let Some(extra) = self.extra_stop_routes.get(&stop) {
            out.extend_from_slice(extra);
        }
    }
}
