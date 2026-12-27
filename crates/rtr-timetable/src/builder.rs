//! Error type, station clustering, transitive footpath closure, and
//! [`TimetableBuilder`] turning raw multi-feed records into an immutable
//! [`Timetable`].

use std::collections::{BTreeSet, HashMap, HashSet};

use chrono::NaiveDate;
use rtr_core::{
    AgencyId, ClusterEpoch, ClusterId, FeedId, LevelTag, OpenLicense, OperatorUid, RouteId,
    SchedEpoch, StopId, TripId, TzId,
};
use thiserror::Error;

use crate::idx::{BlockIdx, ClusterIdx, FeedIdx, LineIdx, RouteIdx, StopIdx, TripIdx, TzIdx};
use crate::model::{
    Block, Cluster, Coupling, CouplingKind, FeedInfo, Footpath, FootpathKind, InterLevelEdge, Line,
    LocationKind, PathwayPrior, Route, Stop, StopTime, TransferPolicy, Trip,
};
use crate::timetable::{BuildReport, RouteStop, Timetable};

/// Errors produced when building a [`Timetable`].
#[derive(Debug, Clone, PartialEq, Error)]
pub enum TimetableError {
    #[error("no feeds provided")]
    NoFeeds,

    #[error("index overflow for {0} (exceeds u32::MAX)")]
    IndexOverflow(&'static str),

    #[error("invalid transfer policy: {0}")]
    InvalidPolicy(String),

    #[error("unknown reference: {0}")]
    UnknownRef(String),
}

/// Great-circle distance in metres between two WGS84 coordinates (haversine).
pub fn haversine_m(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    const EARTH_RADIUS_M: f64 = 6_371_000.0;
    let dlat = (lat2 - lat1).to_radians();
    let dlon = (lon2 - lon1).to_radians();
    let la1 = lat1.to_radians();
    let la2 = lat2.to_radians();
    let sin_dlat = (dlat * 0.5).sin();
    let sin_dlon = (dlon * 0.5).sin();
    let a = (sin_dlat * sin_dlat + la1.cos() * la2.cos() * sin_dlon * sin_dlon).clamp(0.0, 1.0);
    2.0 * EARTH_RADIUS_M * a.sqrt().atan2((1.0 - a).clamp(0.0, 1.0).sqrt())
}

/// Raw stop record fed into [`TimetableBuilder`].
#[derive(Debug, Clone)]
pub struct RawStop {
    pub feed: FeedIdx,
    pub id: StopId,
    pub name: String,
    pub lat: f64,
    pub lon: f64,
    pub kind: LocationKind,
    pub parent_id: Option<StopId>,
    pub tz: TzId,
    pub level: LevelTag,
    pub platform_code: Option<String>,
    pub global_ref: Option<String>,
}

/// Raw line (`routes.txt`) record fed into [`TimetableBuilder`].
#[derive(Debug, Clone)]
pub struct RawLine {
    pub feed: FeedIdx,
    pub id: RouteId,
    pub agency: Option<AgencyId>,
    pub agency_name: Option<String>,
    pub operator_uid: Option<OperatorUid>,
    pub short_name: String,
    pub long_name: String,
    pub route_type: u16,
    pub service_class: String,
    pub is_long_distance: bool,
}

/// Raw dated trip record fed into [`TimetableBuilder`].
#[derive(Debug, Clone)]
pub struct RawTrip {
    pub feed: FeedIdx,
    pub line_key: u32,
    pub id: TripId,
    pub service_date: NaiveDate,
    pub short_name: String,
    pub headsign: String,
    pub direction_id: Option<u8>,
    pub block_id: Option<String>,
    /// Stop indices (keys returned by [`TimetableBuilder::add_stop`]) and their
    /// scheduled UTC stop events.
    pub stop_times: Vec<(u32, StopTime)>,
}

/// Raw explicit vertical inter-level edge fed into [`TimetableBuilder`].
#[derive(Debug, Clone, Copy)]
pub struct RawInterLevelEdge {
    pub from: u32,
    pub to: u32,
    pub walk_sec: u32,
    pub step_free: bool,
}

/// Raw GTFS `transfers.txt` (type 2) edge fed into [`TimetableBuilder`].
#[derive(Debug, Clone, Copy)]
pub struct RawTransfer {
    pub from: u32,
    pub to: u32,
    pub min_transfer_sec: u32,
}

/// Raw contracted GTFS `pathways.txt` prior fed into [`TimetableBuilder`].
#[derive(Debug, Clone, Copy)]
pub struct RawPathwayPrior {
    pub from: u32,
    pub to: u32,
    pub walk_sec: u32,
    pub step_free: bool,
    pub pathway_length_m: Option<f32>,
}

/// Raw wing-train split/join coupling fed into [`TimetableBuilder`].
#[derive(Debug, Clone)]
pub struct RawCoupling {
    pub kind: CouplingKind,
    pub at_stop: u32,
    pub trip_a: TripId,
    pub trip_b: TripId,
    pub service_date: NaiveDate,
}

/// Builder assembling an immutable [`Timetable`] from raw multi-feed records.
#[derive(Debug, Clone)]
pub struct TimetableBuilder {
    cluster_epoch: ClusterEpoch,
    policy: TransferPolicy,
    feeds: Vec<FeedInfo>,
    tz_ids: Vec<TzId>,
    tz_map: HashMap<TzId, TzIdx>,
    stops: Vec<RawStop>,
    stop_key_by_id: HashMap<StopId, u32>,
    lines: Vec<RawLine>,
    trips: Vec<RawTrip>,
    inter_level: Vec<RawInterLevelEdge>,
    transfers: Vec<RawTransfer>,
    pathway_priors: Vec<RawPathwayPrior>,
    couplings: Vec<RawCoupling>,
    cluster_override_anchors: HashMap<StopId, u32>,
    primary_service_dates: Option<Vec<NaiveDate>>,
    report: BuildReport,
}

impl TimetableBuilder {
    pub fn new(cluster_epoch: ClusterEpoch, policy: TransferPolicy) -> Self {
        Self {
            cluster_epoch,
            policy,
            feeds: Vec::new(),
            tz_ids: Vec::new(),
            tz_map: HashMap::new(),
            stops: Vec::new(),
            stop_key_by_id: HashMap::new(),
            lines: Vec::new(),
            trips: Vec::new(),
            inter_level: Vec::new(),
            transfers: Vec::new(),
            pathway_priors: Vec::new(),
            couplings: Vec::new(),
            cluster_override_anchors: HashMap::new(),
            primary_service_dates: None,
            report: BuildReport::default(),
        }
    }

    /// Sets the fully queryable primary service dates (excluding any
    /// previous-day overnight carryover date). Sorted and deduplicated.
    pub fn set_primary_service_dates(&mut self, mut dates: Vec<NaiveDate>) {
        dates.sort_unstable();
        dates.dedup();
        self.primary_service_dates = Some(dates);
    }

    pub fn add_feed(
        &mut self,
        id: FeedId,
        license: OpenLicense,
        version: Option<String>,
        content_sha256: String,
    ) -> Result<FeedIdx, TimetableError> {
        let idx =
            FeedIdx::from_usize(self.feeds.len()).ok_or(TimetableError::IndexOverflow("feeds"))?;
        self.feeds.push(FeedInfo {
            id,
            license,
            version,
            content_sha256,
        });
        Ok(idx)
    }

    fn intern_tz(&mut self, tz: TzId) -> Result<TzIdx, TimetableError> {
        if let Some(&idx) = self.tz_map.get(&tz) {
            return Ok(idx);
        }
        let idx =
            TzIdx::from_usize(self.tz_ids.len()).ok_or(TimetableError::IndexOverflow("tz_ids"))?;
        self.tz_ids.push(tz.clone());
        self.tz_map.insert(tz, idx);
        Ok(idx)
    }

    /// Adds a stop, deduplicating identical `StopId`s across feeds (gtfs.de
    /// feeds share one stop_id namespace). Returns the builder's stop key.
    pub fn add_stop(&mut self, stop: RawStop) -> Result<u32, TimetableError> {
        if let Some(&existing) = self.stop_key_by_id.get(&stop.id) {
            self.report.stops_deduplicated_cross_feed =
                self.report.stops_deduplicated_cross_feed.saturating_add(1);
            return Ok(existing);
        }
        let key =
            u32::try_from(self.stops.len()).map_err(|_| TimetableError::IndexOverflow("stops"))?;
        self.stop_key_by_id.insert(stop.id.clone(), key);
        self.stops.push(stop);
        Ok(key)
    }

    pub fn add_line(&mut self, line: RawLine) -> Result<u32, TimetableError> {
        let key =
            u32::try_from(self.lines.len()).map_err(|_| TimetableError::IndexOverflow("lines"))?;
        self.lines.push(line);
        Ok(key)
    }

    pub fn add_trip(&mut self, trip: RawTrip) {
        self.report.trips_in = self.report.trips_in.saturating_add(1);
        self.trips.push(trip);
    }

    pub fn add_inter_level_edge(&mut self, edge: RawInterLevelEdge) {
        self.inter_level.push(edge);
    }

    pub fn add_transfer(&mut self, transfer: RawTransfer) {
        self.transfers.push(transfer);
    }

    pub fn add_pathway_prior(&mut self, prior: RawPathwayPrior) {
        self.pathway_priors.push(prior);
    }

    pub fn add_coupling(&mut self, coupling: RawCoupling) {
        self.couplings.push(coupling);
    }

    /// Sets a per-cluster minimum change time override keyed by anchor stop id.
    pub fn set_cluster_override_sec(&mut self, anchor_stop_id: StopId, min_change_sec: u32) {
        self.cluster_override_anchors
            .insert(anchor_stop_id, min_change_sec);
    }

    pub fn find_stop_key(&self, id: &StopId) -> Option<u32> {
        self.stop_key_by_id.get(id).copied()
    }

    /// Builds the immutable [`Timetable`].
    pub fn build(mut self) -> Result<Timetable, TimetableError> {
        if self.feeds.is_empty() {
            return Err(TimetableError::NoFeeds);
        }
        if !self.policy.clique_radius_m.is_finite() || self.policy.clique_radius_m < 0.0 {
            return Err(TimetableError::InvalidPolicy(
                "clique_radius_m must be finite and >= 0".to_string(),
            ));
        }
        if !self.policy.walk_speed_mps.is_finite() || self.policy.walk_speed_mps <= 0.0 {
            return Err(TimetableError::InvalidPolicy(
                "walk_speed_mps must be finite and > 0".to_string(),
            ));
        }

        // 1. Intern timezones and finalize stop structs with parent indices.
        let n_stops = self.stops.len();
        let mut stops: Vec<Stop> = Vec::with_capacity(n_stops);
        let mut stop_by_id: HashMap<StopId, StopIdx> = HashMap::with_capacity(n_stops);

        for (i, rs) in self.stops.iter().enumerate() {
            let sidx = StopIdx::from_usize(i).ok_or(TimetableError::IndexOverflow("stops"))?;
            stop_by_id.insert(rs.id.clone(), sidx);
        }

        let raw_stops = std::mem::take(&mut self.stops);
        for rs in raw_stops {
            let tz = self.intern_tz(rs.tz)?;
            let parent = rs
                .parent_id
                .as_ref()
                .and_then(|pid| stop_by_id.get(pid).copied());
            let level = if rs.level == LevelTag::Surface && name_has_tief(&rs.name) {
                LevelTag::Tief
            } else {
                rs.level
            };
            stops.push(Stop {
                id: rs.id,
                name: rs.name,
                lat: rs.lat,
                lon: rs.lon,
                kind: rs.kind,
                parent,
                feed: rs.feed,
                tz,
                level,
                cluster: ClusterIdx(0),
                platform_code: rs.platform_code,
                global_ref: rs.global_ref,
            });
        }

        // 2. Build stable epoch-versioned stop clusters (<= clique_radius_m, cross-feed).
        let (mut clusters, cluster_by_id) =
            build_clusters(&mut stops, self.cluster_epoch, self.policy.clique_radius_m)?;

        // Map cluster overrides from anchor StopId -> ClusterIdx.
        let mut cluster_overrides: Vec<(ClusterIdx, u32)> = self
            .cluster_override_anchors
            .iter()
            .filter_map(|(anchor_id, &sec)| {
                let cid = ClusterId::new(self.cluster_epoch, anchor_id.clone());
                cluster_by_id.get(&cid).copied().map(|cidx| (cidx, sec))
            })
            .collect();
        cluster_overrides.sort_by_key(|(c, _)| *c);
        self.policy.cluster_overrides = cluster_overrides;

        // 3. Finalize lines, resolving cross-feed RouteId collisions cleanly.
        let mut lines: Vec<Line> = Vec::with_capacity(self.lines.len());
        let mut line_by_id: HashMap<RouteId, LineIdx> = HashMap::with_capacity(self.lines.len());
        let mut seen_line_ids: HashSet<RouteId> = HashSet::with_capacity(self.lines.len());

        for (i, rl) in self.lines.into_iter().enumerate() {
            let lidx = LineIdx::from_usize(i).ok_or(TimetableError::IndexOverflow("lines"))?;
            let unique_id = if seen_line_ids.insert(rl.id.clone()) {
                rl.id.clone()
            } else {
                self.report.lines_namespaced_on_conflict =
                    self.report.lines_namespaced_on_conflict.saturating_add(1);
                let feed_name = self
                    .feeds
                    .get(rl.feed.idx())
                    .map(|f| f.id.as_str())
                    .unwrap_or("feed");
                let base = format!("{feed_name}:{}", rl.id);
                let mut candidate = RouteId::new(&base).unwrap_or_else(|_| rl.id.clone());
                let mut suffix = 2u32;
                while !seen_line_ids.insert(candidate.clone()) {
                    let next = format!("{base}#{suffix}");
                    candidate = match RouteId::new(&next) {
                        Ok(id) => id,
                        Err(_) => break,
                    };
                    suffix = suffix.saturating_add(1);
                }
                candidate
            };
            line_by_id.insert(unique_id.clone(), lidx);
            lines.push(Line {
                id: unique_id,
                gtfs_id: rl.id,
                feed: rl.feed,
                agency: rl.agency,
                agency_name: rl.agency_name,
                operator_uid: rl.operator_uid,
                short_name: rl.short_name,
                long_name: rl.long_name,
                route_type: rl.route_type,
                service_class: rl.service_class,
                is_long_distance: rl.is_long_distance,
            });
        }

        // 4. Filter/validate trips and group into FIFO RAPTOR routes.
        let mut valid_trips: Vec<(RawTrip, Vec<StopIdx>, Vec<StopTime>)> = Vec::new();
        let mut service_dates_set: BTreeSet<NaiveDate> = BTreeSet::new();

        for mut rt in self.trips {
            if rt.stop_times.len() < 2 {
                self.report.trips_rejected_too_short =
                    self.report.trips_rejected_too_short.saturating_add(1);
                continue;
            }
            rt.stop_times.sort_by_key(|(_, st)| st.seq);
            let mut prev_arr = SchedEpoch::from_utc(i64::MIN);
            let mut monotonic = true;
            let mut pat: Vec<StopIdx> = Vec::with_capacity(rt.stop_times.len());
            let mut times: Vec<StopTime> = Vec::with_capacity(rt.stop_times.len());
            for (skey, st) in &rt.stop_times {
                if st.arr < prev_arr || st.dep < st.arr || (*skey as usize) >= n_stops {
                    monotonic = false;
                    break;
                }
                prev_arr = st.dep;
                pat.push(StopIdx(*skey));
                times.push(*st);
            }
            if !monotonic {
                self.report.trips_rejected_non_monotonic =
                    self.report.trips_rejected_non_monotonic.saturating_add(1);
                continue;
            }
            service_dates_set.insert(rt.service_date);
            self.report.trips_kept = self.report.trips_kept.saturating_add(1);
            valid_trips.push((rt, pat, times));
        }

        // Group by (line_key, stop pattern), then split any overtaking trips into FIFO routes.
        let mut pattern_groups: HashMap<(u32, Vec<StopIdx>), Vec<usize>> = HashMap::new();
        for (idx, (rt, pat, _)) in valid_trips.iter().enumerate() {
            pattern_groups
                .entry((rt.line_key, pat.clone()))
                .or_default()
                .push(idx);
        }
        let mut group_keys: Vec<(u32, Vec<StopIdx>)> = pattern_groups.keys().cloned().collect();
        group_keys.sort();

        let mut routes: Vec<Route> = Vec::new();
        let mut trips: Vec<Trip> = Vec::with_capacity(valid_trips.len());
        let mut stop_times: Vec<StopTime> = Vec::new();
        let mut trips_by_id: HashMap<TripId, Vec<TripIdx>> = HashMap::new();
        let mut seen_trip_id_date: HashSet<(TripId, NaiveDate)> = HashSet::new();
        let mut block_map: HashMap<(FeedIdx, String, NaiveDate), Vec<TripIdx>> = HashMap::new();

        for gkey in group_keys {
            let Some(mut members) = pattern_groups.remove(&gkey) else {
                continue;
            };
            members.sort_by_key(|&i| {
                valid_trips
                    .get(i)
                    .and_then(|(_, _, st)| st.first())
                    .map_or(i64::MAX, |s| s.dep.get())
            });

            // Partition into FIFO buckets: a trip enters the first bucket whose
            // last trip has arr <= candidate.arr and dep <= candidate.dep at every stop.
            let mut buckets: Vec<Vec<usize>> = Vec::new();
            for m in members {
                let Some((_, _, cand_times)) = valid_trips.get(m) else {
                    continue;
                };
                let mut placed = false;
                for bucket in &mut buckets {
                    if let Some(&last_m) = bucket.last()
                        && let Some((_, _, last_times)) = valid_trips.get(last_m)
                    {
                        let fifo = last_times
                            .iter()
                            .zip(cand_times.iter())
                            .all(|(a, b)| a.arr <= b.arr && a.dep <= b.dep);
                        if fifo {
                            bucket.push(m);
                            placed = true;
                            break;
                        }
                    }
                }
                if !placed {
                    if !buckets.is_empty() {
                        self.report.fifo_route_splits =
                            self.report.fifo_route_splits.saturating_add(1);
                    }
                    buckets.push(vec![m]);
                }
            }

            let line_idx = LineIdx(gkey.0);
            let pat = gkey.1;
            for bucket in buckets {
                let ridx = RouteIdx::from_usize(routes.len())
                    .ok_or(TimetableError::IndexOverflow("routes"))?;
                let first_trip = TripIdx::from_usize(trips.len())
                    .ok_or(TimetableError::IndexOverflow("trips"))?;
                let st_offset = stop_times.len();
                let n_trips = u32::try_from(bucket.len())
                    .map_err(|_| TimetableError::IndexOverflow("route.n_trips"))?;

                for m in bucket {
                    let Some((rt, _, times)) = valid_trips.get(m) else {
                        continue;
                    };
                    let tidx = TripIdx::from_usize(trips.len())
                        .ok_or(TimetableError::IndexOverflow("trips"))?;
                    let unique_id = if seen_trip_id_date.insert((rt.id.clone(), rt.service_date)) {
                        rt.id.clone()
                    } else {
                        self.report.trips_namespaced_on_conflict =
                            self.report.trips_namespaced_on_conflict.saturating_add(1);
                        let feed_name = self
                            .feeds
                            .get(rt.feed.idx())
                            .map(|f| f.id.as_str())
                            .unwrap_or("feed");
                        let base = format!("{feed_name}:{}", rt.id);
                        let mut candidate = TripId::new(&base).unwrap_or_else(|_| rt.id.clone());
                        let mut suffix = 2u32;
                        while !seen_trip_id_date.insert((candidate.clone(), rt.service_date)) {
                            let next = format!("{base}#{suffix}");
                            candidate = match TripId::new(&next) {
                                Ok(id) => id,
                                Err(_) => break,
                            };
                            suffix = suffix.saturating_add(1);
                        }
                        candidate
                    };

                    if let Some(ref bid) = rt.block_id
                        && !bid.trim().is_empty()
                    {
                        block_map
                            .entry((rt.feed, bid.trim().to_string(), rt.service_date))
                            .or_default()
                            .push(tidx);
                    }

                    trips_by_id.entry(unique_id.clone()).or_default().push(tidx);
                    trips.push(Trip {
                        id: unique_id,
                        gtfs_id: rt.id.clone(),
                        feed: rt.feed,
                        line: line_idx,
                        route: ridx,
                        service_date: rt.service_date,
                        short_name: rt.short_name.clone(),
                        headsign: rt.headsign.clone(),
                        direction_id: rt.direction_id,
                        block: None,
                    });
                    stop_times.extend_from_slice(times);
                }

                routes.push(Route {
                    line: line_idx,
                    stops: pat.clone(),
                    first_trip,
                    n_trips,
                    st_offset,
                });
            }
        }

        // 5. Build stop -> routes CSR.
        let mut stop_routes_lists: Vec<Vec<RouteStop>> = vec![Vec::new(); n_stops];
        for (ri, r) in routes.iter().enumerate() {
            let ridx = RouteIdx(ri as u32);
            for (pos, &sidx) in r.stops.iter().enumerate() {
                if let Some(list) = stop_routes_lists.get_mut(sidx.idx()) {
                    list.push(RouteStop {
                        route: ridx,
                        pos: pos as u32,
                    });
                }
            }
        }
        let mut stop_routes_offsets: Vec<u32> = Vec::with_capacity(n_stops + 1);
        let mut stop_routes: Vec<RouteStop> = Vec::new();
        for list in stop_routes_lists {
            stop_routes_offsets.push(
                u32::try_from(stop_routes.len())
                    .map_err(|_| TimetableError::IndexOverflow("stop_routes"))?,
            );
            stop_routes.extend(list);
        }
        stop_routes_offsets.push(
            u32::try_from(stop_routes.len())
                .map_err(|_| TimetableError::IndexOverflow("stop_routes"))?,
        );

        // 5b. Refine display names ONLY (ClusterId/anchor remain immutable)
        // when the anchor's name is generic (e.g. "Hauptbahnhof" without a city prefix).
        refine_generic_cluster_names(
            &stops,
            &mut clusters,
            &routes,
            &stop_routes_offsets,
            &stop_routes,
        );

        // 6. Build blocks and stay-seated continuation links.
        let mut block_keys: Vec<(FeedIdx, String, NaiveDate)> = block_map.keys().cloned().collect();
        block_keys.sort();
        let mut blocks: Vec<Block> = Vec::with_capacity(block_keys.len());
        let mut stay_seated_next: Vec<Option<TripIdx>> = vec![None; trips.len()];
        let mut stay_seated_prev: Vec<Option<TripIdx>> = vec![None; trips.len()];

        for (feed_idx, bid, date) in block_keys {
            let Some(mut bt) = block_map.remove(&(feed_idx, bid.clone(), date)) else {
                continue;
            };
            let bidx = BlockIdx::from_usize(blocks.len())
                .ok_or(TimetableError::IndexOverflow("blocks"))?;
            bt.sort_by_key(|&t| {
                trip_first_dep(&routes, &trips, &stop_times, t).unwrap_or(i64::MAX)
            });
            for &t in &bt {
                if let Some(tr) = trips.get_mut(t.idx()) {
                    tr.block = Some(bidx);
                }
            }
            for pair in bt.windows(2) {
                let (Some(&a), Some(&b)) = (pair.first(), pair.get(1)) else {
                    continue;
                };
                if can_stay_seated(&stops, &routes, &trips, &stop_times, a, b) {
                    if let Some(slot) = stay_seated_next.get_mut(a.idx()) {
                        *slot = Some(b);
                    }
                    if let Some(slot) = stay_seated_prev.get_mut(b.idx()) {
                        *slot = Some(a);
                    }
                }
            }
            let feed_name = self
                .feeds
                .get(feed_idx.idx())
                .map(|f| f.id.as_str())
                .unwrap_or("feed");
            blocks.push(Block {
                id: format!("{feed_name}:{bid}"),
                service_date: date,
                trips: bt,
            });
        }

        // 7. Build explicit inter-level edge table (plus inferred tief <-> base links).
        let mut inter_level: Vec<InterLevelEdge> = self
            .inter_level
            .into_iter()
            .filter_map(|e| {
                let from_stop = stops.get(e.from as usize)?;
                let to_stop = stops.get(e.to as usize)?;
                Some(InterLevelEdge {
                    from: StopIdx(e.from),
                    to: StopIdx(e.to),
                    from_level: from_stop.level,
                    to_level: to_stop.level,
                    walk_sec: e.walk_sec,
                    step_free: e.step_free,
                })
            })
            .collect();
        infer_tief_inter_level_edges(&stops, &clusters, &mut inter_level);
        inter_level.sort_by_key(|e| (e.from, e.to));
        inter_level.dedup();

        // 8. Build base footpaths + transitive closure.
        let (fp_offsets, footpaths, base_count, closed_count) = build_footpaths(
            &stops,
            &clusters,
            &inter_level,
            &self.transfers,
            &self.policy,
        )?;
        self.report.footpaths_base = base_count;
        self.report.footpaths_closed = closed_count;

        // 8b. Normalize and deduplicate contracted pathway priors (sorted by (from, to)).
        let mut pathway_priors: Vec<PathwayPrior> = self
            .pathway_priors
            .into_iter()
            .filter_map(|p| {
                if (p.from as usize) >= n_stops || (p.to as usize) >= n_stops || p.from == p.to {
                    return None;
                }
                let length_m = p.pathway_length_m.filter(|l| l.is_finite() && *l > 0.0);
                Some(PathwayPrior {
                    from: StopIdx(p.from),
                    to: StopIdx(p.to),
                    walk_sec: p.walk_sec,
                    step_free: p.step_free,
                    pathway_length_m: length_m,
                })
            })
            .collect();
        pathway_priors.sort_by(|a, b| {
            (
                a.from,
                a.to,
                a.walk_sec,
                !a.step_free,
                a.pathway_length_m.is_none(),
            )
                .cmp(&(
                    b.from,
                    b.to,
                    b.walk_sec,
                    !b.step_free,
                    b.pathway_length_m.is_none(),
                ))
        });
        pathway_priors.dedup_by(|a, b| a.from == b.from && a.to == b.to);

        // 9. Resolve split/join couplings.
        let couplings: Vec<Coupling> = self
            .couplings
            .into_iter()
            .filter_map(|c| {
                let a = trips_by_id.get(&c.trip_a)?.iter().copied().find(|&t| {
                    trips
                        .get(t.idx())
                        .is_some_and(|tr| tr.service_date == c.service_date)
                })?;
                let b = trips_by_id.get(&c.trip_b)?.iter().copied().find(|&t| {
                    trips
                        .get(t.idx())
                        .is_some_and(|tr| tr.service_date == c.service_date)
                })?;
                if (c.at_stop as usize) >= n_stops {
                    return None;
                }
                Some(Coupling {
                    kind: c.kind,
                    at_stop: StopIdx(c.at_stop),
                    a,
                    b,
                })
            })
            .collect();

        let service_dates: Vec<NaiveDate> = service_dates_set.iter().copied().collect();
        let primary_service_dates = self
            .primary_service_dates
            .map(|dates| {
                dates
                    .into_iter()
                    .filter(|d| service_dates_set.contains(d))
                    .collect()
            })
            .unwrap_or_else(|| service_dates.clone());

        Ok(Timetable {
            cluster_epoch: self.cluster_epoch,
            feeds: self.feeds,
            tz_ids: self.tz_ids,
            stops,
            clusters,
            lines,
            routes,
            trips,
            stop_times,
            stop_routes_offsets,
            stop_routes,
            fp_offsets,
            footpaths,
            inter_level,
            pathway_priors,
            blocks,
            stay_seated_next,
            stay_seated_prev,
            couplings,
            policy: self.policy,
            service_dates,
            primary_service_dates,
            stop_by_id,
            cluster_by_id,
            line_by_id,
            trips_by_id,
            report: self.report,
        })
    }
}

fn trip_first_dep(
    routes: &[Route],
    trips: &[Trip],
    stop_times: &[StopTime],
    t: TripIdx,
) -> Option<i64> {
    let tr = trips.get(t.idx())?;
    let r = routes.get(tr.route.idx())?;
    let k = t.0.checked_sub(r.first_trip.0)? as usize;
    let i = r.st_offset.checked_add(k.checked_mul(r.stops.len())?)?;
    stop_times.get(i).map(|s| s.dep.get())
}

fn trip_last_arr_and_stop(
    routes: &[Route],
    trips: &[Trip],
    stop_times: &[StopTime],
    t: TripIdx,
) -> Option<(StopIdx, i64)> {
    let tr = trips.get(t.idx())?;
    let r = routes.get(tr.route.idx())?;
    let n = r.stops.len();
    if n == 0 {
        return None;
    }
    let last_stop = *r.stops.last()?;
    let k = t.0.checked_sub(r.first_trip.0)? as usize;
    let i = r
        .st_offset
        .checked_add(k.checked_mul(n)?)?
        .checked_add(n - 1)?;
    stop_times.get(i).map(|s| (last_stop, s.arr.get()))
}

fn can_stay_seated(
    stops: &[Stop],
    routes: &[Route],
    trips: &[Trip],
    stop_times: &[StopTime],
    a: TripIdx,
    b: TripIdx,
) -> bool {
    let Some((last_a, arr_a)) = trip_last_arr_and_stop(routes, trips, stop_times, a) else {
        return false;
    };
    let Some(tr_b) = trips.get(b.idx()) else {
        return false;
    };
    let Some(r_b) = routes.get(tr_b.route.idx()) else {
        return false;
    };
    let Some(&first_b) = r_b.stops.first() else {
        return false;
    };
    let Some(dep_b) = trip_first_dep(routes, trips, stop_times, b) else {
        return false;
    };
    if dep_b < arr_a {
        return false;
    }
    match (stops.get(last_a.idx()), stops.get(first_b.idx())) {
        (Some(sa), Some(sb)) => sa.cluster == sb.cluster,
        _ => false,
    }
}

/// Union-Find with path compression.
struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        let mut root = x;
        while let Some(&p) = self.parent.get(root) {
            if p == root {
                break;
            }
            root = p;
        }
        while let Some(slot) = self.parent.get_mut(x) {
            let next = *slot;
            if next == root {
                break;
            }
            *slot = root;
            x = next;
        }
        root
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb
            && let Some(slot) = self.parent.get_mut(rb)
        {
            *slot = ra;
        }
    }
}

fn lon_cell_for_row(cell_lat: f64, gy: i64) -> f64 {
    let row_lat = ((gy as f64) + 0.5) * cell_lat;
    let cos_lat = row_lat.to_radians().cos().abs().max(0.05);
    (cell_lat / cos_lat).max(1e-6)
}

/// Spatial grid bucketing co-located parent/standalone stops into cliques
/// of diameter `<= radius_m` (haversine).
///
/// Parent-child star exception: per GTFS semantics, child stops with an
/// explicit `parent_station` always attach to their parent's cluster (forming
/// a star centered on the parent) even if two sibling platforms lie slightly
/// farther than `radius_m` apart. The all-pairs clique diameter guard
/// therefore runs over `top_level` stops (parent stations + standalone stops),
/// preventing transitive chaining across unrelated stations while preserving
/// real multi-feed station merges (e.g. `2or8`/`1ok1`, `d57m`/`88lx`).
fn build_clusters(
    stops: &mut [Stop],
    epoch: ClusterEpoch,
    radius_m: f64,
) -> Result<(Vec<Cluster>, HashMap<ClusterId, ClusterIdx>), TimetableError> {
    let n = stops.len();
    let mut uf = UnionFind::new(n);

    // First union every child stop with its parent station (parent-child star
    // exception: children follow their declared GTFS parent regardless of
    // sibling-to-sibling haversine distance).
    for i in 0..n {
        if let Some(p) = stops.get(i).and_then(|s| s.parent)
            && p.idx() < n
        {
            uf.union(i, p.idx());
        }
    }

    // Spatial hash over top-level stops (parent stations + parentless stops).
    if radius_m > 0.0 {
        let cell_lat = (radius_m / 111_000.0).max(1e-6);
        let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        let mut top_level: Vec<usize> = Vec::new();
        for (i, s) in stops.iter().enumerate() {
            if s.parent.is_some() {
                continue;
            }
            if !s.lat.is_finite() || !s.lon.is_finite() {
                continue;
            }
            let gy = (s.lat / cell_lat).floor() as i64;
            let cell_lon = lon_cell_for_row(cell_lat, gy);
            let gx = (s.lon / cell_lon).floor() as i64;
            grid.entry((gy, gx)).or_default().push(i);
            top_level.push(i);
        }

        // Collect all candidate pairs within radius_m.
        let mut edges: Vec<(usize, usize)> = Vec::new();
        for &i in &top_level {
            let Some(si) = stops.get(i) else {
                continue;
            };
            let gy = (si.lat / cell_lat).floor() as i64;
            for dy in -1..=1 {
                let ny = gy + dy;
                let ncell_lon = lon_cell_for_row(cell_lat, ny);
                let ngx = (si.lon / ncell_lon).floor() as i64;
                for dx in -1..=1 {
                    let Some(bucket) = grid.get(&(ny, ngx + dx)) else {
                        continue;
                    };
                    for &j in bucket {
                        if j <= i {
                            continue;
                        }
                        let Some(sj) = stops.get(j) else {
                            continue;
                        };
                        if haversine_m(si.lat, si.lon, sj.lat, sj.lon) <= radius_m {
                            edges.push((i, j));
                        }
                    }
                }
            }
        }
        // Sort deterministically so clique merging is independent of HashMap order.
        edges.sort_by_key(|&(a, b)| {
            let id_a = stops.get(a).map(|s| s.id.as_str()).unwrap_or("");
            let id_b = stops.get(b).map(|s| s.id.as_str()).unwrap_or("");
            (id_a, id_b)
        });
        // Merge only if every top-level pair across the two groups is <= radius_m
        // (true clique constraint over top-level stops prevents transitive
        // chaining across a city while honoring parent-child star membership).
        let mut top_members: HashMap<usize, Vec<usize>> = HashMap::new();
        for &i in &top_level {
            let root = uf.find(i);
            top_members.entry(root).or_default().push(i);
        }
        for (a, b) in edges {
            let ra = uf.find(a);
            let rb = uf.find(b);
            if ra == rb {
                continue;
            }
            let can_merge = match (top_members.get(&ra), top_members.get(&rb)) {
                (Some(ma), Some(mb)) => ma.iter().all(|&ia| {
                    mb.iter().all(|&ib| match (stops.get(ia), stops.get(ib)) {
                        (Some(sa), Some(sb)) => {
                            haversine_m(sa.lat, sa.lon, sb.lat, sb.lon) <= radius_m
                        }
                        _ => false,
                    })
                }),
                _ => false,
            };
            if can_merge {
                uf.union(ra, rb);
                let new_root = uf.find(ra);
                let other_root = if new_root == ra { rb } else { ra };
                if let Some(other_list) = top_members.remove(&other_root) {
                    top_members.entry(new_root).or_default().extend(other_list);
                }
            }
        }
    }

    // Surgical post-clique merge for duplicate main Hbf parent stations split
    // slightly past `clique_radius_m` (e.g. `100h` "Bremen Hauptbahnhof" and
    // `asjv` "Bremen Hbf" at 171.7 m, which hosts FlixTrain child `aywl`).
    // Never raises `clique_radius_m` globally and never merges Vorplatz /
    // Bahnhofstr / (HSB) / (tief) / ZOB stations.
    const SAME_HBF_MERGE_RADIUS_M: f64 = 250.0;
    if radius_m >= 50.0 {
        let mut hbf_buckets: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, s) in stops.iter().enumerate() {
            if s.kind != LocationKind::Station
                || s.parent.is_some()
                || !s.lat.is_finite()
                || !s.lon.is_finite()
            {
                continue;
            }
            if let Some(key) = normalized_hbf_merge_key(&s.name) {
                hbf_buckets.entry(key).or_default().push(i);
            }
        }
        let mut hbf_keys: Vec<String> = hbf_buckets.keys().cloned().collect();
        hbf_keys.sort();
        for key in hbf_keys {
            let Some(mut members) = hbf_buckets.remove(&key) else {
                continue;
            };
            if members.len() < 2 {
                continue;
            }
            members.sort_by(|&a, &b| {
                let id_a = stops.get(a).map(|s| s.id.as_str()).unwrap_or("");
                let id_b = stops.get(b).map(|s| s.id.as_str()).unwrap_or("");
                id_a.cmp(id_b).then_with(|| a.cmp(&b))
            });
            for idx_a in 0..members.len() {
                let ia = members[idx_a];
                let Some(sa) = stops.get(ia) else {
                    continue;
                };
                for &ib in &members[idx_a + 1..] {
                    let Some(sb) = stops.get(ib) else {
                        continue;
                    };
                    if haversine_m(sa.lat, sa.lon, sb.lat, sb.lon) <= SAME_HBF_MERGE_RADIUS_M {
                        uf.union(ia, ib);
                    }
                }
            }
        }
    }

    // Group all stops by their union-find root.
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let r = uf.find(i);
        groups.entry(r).or_default().push(i);
    }

    let mut clusters: Vec<Cluster> = Vec::with_capacity(groups.len());
    for (_, mut members_usize) in groups {
        members_usize.sort_by(|&a, &b| {
            let sa = stops.get(a).map(|s| s.id.as_str()).unwrap_or("");
            let sb = stops.get(b).map(|s| s.id.as_str()).unwrap_or("");
            sa.cmp(sb)
        });
        let anchor_usize = pick_cluster_anchor(stops, &members_usize);
        let Some(anchor_stop) = stops.get(anchor_usize) else {
            continue;
        };
        let cid = ClusterId::new(epoch, anchor_stop.id.clone());
        // Display name prefers a Station member (lowest StopId) when the stable
        // anchor happens to be a platform (e.g. a platform carrying a global_ref),
        // without changing ClusterId identity.
        let name = if anchor_stop.kind == LocationKind::Station {
            anchor_stop.name.clone()
        } else {
            members_usize
                .iter()
                .copied()
                .filter_map(|i| stops.get(i).filter(|s| s.kind == LocationKind::Station))
                .next()
                .map_or_else(|| anchor_stop.name.clone(), |s| s.name.clone())
        };
        let lat = anchor_stop.lat;
        let lon = anchor_stop.lon;
        let members: Vec<StopIdx> = members_usize
            .into_iter()
            .map(|i| StopIdx(i as u32))
            .collect();
        clusters.push(Cluster {
            id: cid,
            anchor: StopIdx(anchor_usize as u32),
            members,
            name,
            lat,
            lon,
        });
    }

    // Sort clusters strictly by ClusterId (epoch, anchor_id) — never by stop_name.
    clusters.sort_by(|a, b| a.id.cmp(&b.id));

    let mut cluster_by_id: HashMap<ClusterId, ClusterIdx> = HashMap::with_capacity(clusters.len());
    for (ci, cl) in clusters.iter().enumerate() {
        let cidx = ClusterIdx::from_usize(ci).ok_or(TimetableError::IndexOverflow("clusters"))?;
        cluster_by_id.insert(cl.id.clone(), cidx);
        for &m in &cl.members {
            if let Some(st) = stops.get_mut(m.idx()) {
                st.cluster = cidx;
            }
        }
    }

    Ok((clusters, cluster_by_id))
}

/// Returns a canonical `"<city> hbf"` key for clean main-station parent names
/// (folding `"Hauptbahnhof"` -> `"Hbf"` and ignoring commas/whitespace), or
/// `None` if the name is bare (`"Hauptbahnhof"`/`"Hbf"`) or carries qualifiers
/// like `(Vorplatz)`, `Bahnhofstr`, `(HSB)`, `(tief)`, `ZOB`, `Bus`, `S+U`, etc.
fn normalized_hbf_merge_key(name: &str) -> Option<String> {
    let lower = name.to_ascii_lowercase().replace(',', " ");
    let mut tokens: Vec<&str> = Vec::new();
    for raw in lower.split_whitespace() {
        if raw.contains('(')
            || raw.contains(')')
            || raw.contains('/')
            || raw.contains("vorplatz")
            || raw.contains("bahnhofstr")
            || raw.contains("zob")
            || raw.contains("tief")
            || raw.contains("hsb")
            || raw.contains("bus")
            || matches!(raw, "s" | "u" | "s+u")
        {
            return None;
        }
        tokens.push(if raw == "hauptbahnhof" { "hbf" } else { raw });
    }
    if tokens.len() < 2 || tokens.last().copied() != Some("hbf") {
        return None;
    }
    Some(tokens.join(" "))
}

/// Replaces generic cluster display names (e.g. `"Hauptbahnhof"`,
/// `"Hauptbahnhof (tief)"`, `"Hbf"` without a city prefix) or ugly
/// sub-hub/bus/tief/S+U anchor names (e.g. `"Hamburg, HBF/Kirchenallee"`,
/// `"S+U Berlin Hauptbahnhof"`, `"Frankfurt (Main) Hauptbahnhof tief"`,
/// `"Leipzig Hbf (tief)"`, `"S Ostkreuz Bhf (Berlin)"`) with the cleanest
/// highest-departure served member stop name (aggregated across member stops
/// sharing the exact name).
///
/// Display name ONLY: never modifies `Cluster::id`, `Cluster::anchor`, or
/// `Cluster::members`.
fn refine_generic_cluster_names(
    stops: &[Stop],
    clusters: &mut [Cluster],
    routes: &[Route],
    stop_routes_offsets: &[u32],
    stop_routes: &[RouteStop],
) {
    for cl in clusters.iter_mut() {
        let cl_generic = crate::station_search::is_generic_station_name(&cl.name);
        let cl_penalty = crate::station_search::display_name_sub_hub_penalty(&cl.name);
        let cl_junk = crate::station_search::has_display_qualifier_junk(&cl.name);
        if !cl_generic && cl_penalty == 0 && !cl_junk {
            continue;
        }
        let mut deps_by_name: HashMap<&str, u32> = HashMap::new();
        for &m in &cl.members {
            let Some(st) = stops.get(m.idx()) else {
                continue;
            };
            if crate::station_search::is_generic_station_name(&st.name) {
                continue;
            }
            let (Some(&a), Some(&b)) = (
                stop_routes_offsets.get(m.idx()),
                stop_routes_offsets.get(m.idx().wrapping_add(1)),
            ) else {
                continue;
            };
            let mut stop_deps = 0u32;
            if let Some(slice) = stop_routes.get(a as usize..b as usize) {
                for rs in slice {
                    if let Some(r) = routes.get(rs.route.idx()) {
                        stop_deps = stop_deps.saturating_add(r.n_trips);
                    }
                }
            }
            if stop_deps > 0 {
                let entry = deps_by_name.entry(st.name.as_str()).or_insert(0);
                *entry = entry.saturating_add(stop_deps);
            }
        }
        let best = deps_by_name
            .into_iter()
            .filter_map(|(name, deps)| {
                let pen = crate::station_search::display_name_sub_hub_penalty(name);
                let junk = crate::station_search::has_display_qualifier_junk(name);
                if !cl_generic && (junk || pen > cl_penalty || (pen == cl_penalty && !cl_junk)) {
                    return None;
                }
                let norm = crate::station_search::norm_station(name);
                let has_hbf = norm.split_whitespace().any(|t| t == "hbf");
                let has_level = norm.split_whitespace().any(|t| t == "tief" || t == "oben");
                Some((name, deps, pen, junk, has_hbf, has_level))
            })
            .max_by(|a, b| {
                b.2.cmp(&a.2) // strictly lower sub-hub penalty wins
                    .then_with(|| (!a.3).cmp(&(!b.3))) // avoid Gl./(FlixTrain)/(S-Bahn)/Central Station
                    .then_with(|| a.1.cmp(&b.1)) // higher aggregated departures
                    .then_with(|| a.4.cmp(&b.4)) // prefer hbf token
                    .then_with(|| b.5.cmp(&a.5)) // avoid tief/oben
                    .then_with(|| b.0.cmp(a.0)) // lexicographically smaller name
            });
        if let Some((name, _, _, _, _, _)) = best {
            cl.name = name.to_string();
        } else if cl_generic && let Some(city) = ifopt_generic_hub_city(cl.id.anchor_id().as_str())
        {
            cl.name = format!("{city} {}", cl.name.trim());
        }
    }
}

/// Official German AGS/ARS city prefix fallback for DELFI clusters whose every
/// member stop carries a bare generic name (e.g. VVS names Stuttgart Hbf
/// `de:08111:6115` / `de:08111:6118` simply `"Hauptbahnhof"` / `"Hauptbahnhof (tief)"`).
fn ifopt_generic_hub_city(stop_id: &str) -> Option<&'static str> {
    if stop_id.starts_with("de:08111:") {
        Some("Stuttgart")
    } else {
        None
    }
}

/// Deterministic cluster anchor selection:
/// 1. Member with canonical IFOPT/UIC `global_ref` (lowest ref, tie-broken by lowest `StopId`).
/// 2. Else lowest immutable `StopId` among `LocationKind::Station` members.
/// 3. Else lowest immutable `StopId` among all members.
///
/// Never inspects `stop_name` and never hashes the member list.
fn pick_cluster_anchor(stops: &[Stop], members: &[usize]) -> usize {
    let best_ref = members
        .iter()
        .copied()
        .filter_map(|i| {
            let s = stops.get(i)?;
            let r = s.global_ref.as_deref()?.trim();
            if r.is_empty() {
                None
            } else {
                Some((r, s.id.as_str(), i))
            }
        })
        .min_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(b.1)))
        .map(|(_, _, i)| i);
    if let Some(i) = best_ref {
        return i;
    }

    let best_station = members
        .iter()
        .copied()
        .filter_map(|i| {
            let s = stops.get(i)?;
            if s.kind == LocationKind::Station {
                Some((s.id.as_str(), i))
            } else {
                None
            }
        })
        .min_by(|a, b| a.0.cmp(b.0))
        .map(|(_, i)| i);
    if let Some(i) = best_station {
        return i;
    }

    members
        .iter()
        .copied()
        .filter_map(|i| stops.get(i).map(|s| (s.id.as_str(), i)))
        .min_by(|a, b| a.0.cmp(b.0))
        .map_or(0, |(_, i)| i)
}

/// Maximum anchor-to-anchor distance (metres) for inferring bidirectional
/// `tief <-> surface/oben` inter-level edges between split clusters sharing
/// the same normalized base station name (e.g. Stuttgart Hbf / Stuttgart Hbf (tief)).
const INTER_LEVEL_TIEF_MAX_DIST_M: f64 = 400.0;

/// Coarse latitude delta pre-filter corresponding to > 400 m (`400 / 111_000 ≈ 0.0036°`).
const INTER_LEVEL_TIEF_LAT_BOX_DEG: f64 = 0.005;

/// Returns `true` when `name` contains `"tief"` as a standalone word
/// (e.g. `"Stuttgart Hbf (tief)"`, `"Hauptbahnhof tief"`), ignoring words
/// like `"Tiefenbach"`.
fn name_has_tief(name: &str) -> bool {
    name.split(|c: char| !c.is_alphanumeric())
        .any(|tok| tok.eq_ignore_ascii_case("tief"))
}

/// Normalizes a station name via [`crate::station_search::norm_station`],
/// strips standalone `"tief"` (and optionally `"oben"` for surface/base
/// matching), and strips leading standalone `"s"`/`"u"` transit-mode prefixes
/// when non-prefix tokens remain.
fn normalized_base_name(raw: &str, strip_oben: bool) -> String {
    let norm = crate::station_search::norm_station(raw);
    let mut out = String::with_capacity(norm.len());
    for tok in norm.split_whitespace() {
        if tok == "tief" || (strip_oben && tok == "oben") {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(tok);
    }
    let mut rest = out.as_str();
    while let Some(after) = rest.strip_prefix("s ").or_else(|| rest.strip_prefix("u ")) {
        rest = after;
    }
    if rest.is_empty() || rest == "s" || rest == "u" {
        out
    } else {
        rest.to_string()
    }
}

/// Unscaled inter-level walking seconds between a `tief` cluster and its
/// matching surface/base cluster: `max(180, ceil(dist_m / 1.2) + 60)`.
fn inter_level_tief_walk_sec(dist_m: f64) -> u32 {
    if !dist_m.is_finite() || dist_m <= 0.0 {
        return 180;
    }
    let raw = (dist_m / 1.2).ceil() + 60.0;
    if !raw.is_finite() || raw <= 180.0 {
        180
    } else {
        raw.min(f64::from(u32::MAX)) as u32
    }
}

/// Adds bidirectional inferred [`InterLevelEdge`]s between split `Tief`
/// clusters and matching surface/base clusters within
/// [`INTER_LEVEL_TIEF_MAX_DIST_M`] when their normalized base names match.
///
/// Horizontal cliques (`<= 150 m`) and immutable `(epoch, anchor_id)`
/// `ClusterId`s are untouched. Existing explicit edges in `inter_level` are
/// never overwritten or duplicated.
fn infer_tief_inter_level_edges(
    stops: &[Stop],
    clusters: &[Cluster],
    inter_level: &mut Vec<InterLevelEdge>,
) {
    let mut tief_indices: Vec<usize> = Vec::new();
    let mut is_tief_flag: Vec<bool> = Vec::with_capacity(clusters.len());
    for (ci, cl) in clusters.iter().enumerate() {
        let anchor_is_tief = stops
            .get(cl.anchor.idx())
            .is_some_and(|s| s.level == LevelTag::Tief);
        let name_is_tief = name_has_tief(&cl.name);
        let mut boardable_total = 0usize;
        let mut boardable_tief = 0usize;
        for &m in &cl.members {
            if let Some(s) = stops.get(m.idx())
                && s.kind.is_boardable()
            {
                boardable_total += 1;
                if s.level == LevelTag::Tief {
                    boardable_tief += 1;
                }
            }
        }
        let is_tief = anchor_is_tief
            || name_is_tief
            || (boardable_total > 0 && boardable_tief == boardable_total);
        is_tief_flag.push(is_tief);
        if is_tief {
            tief_indices.push(ci);
        }
    }
    if tief_indices.is_empty() {
        return;
    }

    let mut existing_pairs: HashSet<(StopIdx, StopIdx)> =
        inter_level.iter().map(|e| (e.from, e.to)).collect();

    let mut tief_names: HashSet<String> = HashSet::new();
    let mut base_names: HashSet<String> = HashSet::new();
    let mut tief_stops: Vec<StopIdx> = Vec::new();
    let mut base_stops: Vec<StopIdx> = Vec::new();

    for tci in tief_indices {
        let Some(t_cl) = clusters.get(tci) else {
            continue;
        };
        if !t_cl.lat.is_finite() || !t_cl.lon.is_finite() {
            continue;
        }
        tief_names.clear();
        let cl_base = normalized_base_name(&t_cl.name, false);
        if !cl_base.is_empty() {
            tief_names.insert(cl_base);
        }
        if let Some(anchor) = stops.get(t_cl.anchor.idx()) {
            let a_base = normalized_base_name(&anchor.name, false);
            if !a_base.is_empty() {
                tief_names.insert(a_base);
            }
        }
        tief_stops.clear();
        let has_tief_boardable = t_cl.members.iter().any(|&m| {
            stops
                .get(m.idx())
                .is_some_and(|s| s.kind.is_boardable() && s.level == LevelTag::Tief)
        });
        for &m in &t_cl.members {
            let Some(s) = stops.get(m.idx()) else {
                continue;
            };
            if !has_tief_boardable || s.level == LevelTag::Tief {
                let m_base = normalized_base_name(&s.name, false);
                if !m_base.is_empty() {
                    tief_names.insert(m_base);
                }
            }
            if s.kind.is_boardable() && (!has_tief_boardable || s.level == LevelTag::Tief) {
                tief_stops.push(m);
            }
        }
        if tief_names.is_empty() {
            continue;
        }
        if tief_stops.is_empty() {
            tief_stops.push(t_cl.anchor);
        }

        for (bci, b_cl) in clusters.iter().enumerate() {
            if bci == tci || is_tief_flag.get(bci).copied().unwrap_or(false) {
                continue;
            }
            if !b_cl.lat.is_finite() || !b_cl.lon.is_finite() {
                continue;
            }
            if (b_cl.lat - t_cl.lat).abs() > INTER_LEVEL_TIEF_LAT_BOX_DEG {
                continue;
            }
            let anchor_dist = haversine_m(t_cl.lat, t_cl.lon, b_cl.lat, b_cl.lon);
            if anchor_dist > INTER_LEVEL_TIEF_MAX_DIST_M {
                continue;
            }

            base_names.clear();
            let b_cl_base = normalized_base_name(&b_cl.name, true);
            if !b_cl_base.is_empty() {
                base_names.insert(b_cl_base);
            }
            if let Some(anchor) = stops.get(b_cl.anchor.idx()) {
                let a_base = normalized_base_name(&anchor.name, true);
                if !a_base.is_empty() {
                    base_names.insert(a_base);
                }
            }
            base_stops.clear();
            for &m in &b_cl.members {
                let Some(s) = stops.get(m.idx()) else {
                    continue;
                };
                if s.level != LevelTag::Tief {
                    let m_base = normalized_base_name(&s.name, true);
                    if !m_base.is_empty() {
                        base_names.insert(m_base);
                    }
                    if s.kind.is_boardable() {
                        base_stops.push(m);
                    }
                }
            }
            if !tief_names.iter().any(|n| base_names.contains(n)) {
                continue;
            }
            if base_stops.is_empty() {
                // Fallback to any boardable member, else anchor (handles Station-only clusters).
                for &m in &b_cl.members {
                    if stops.get(m.idx()).is_some_and(|s| s.kind.is_boardable()) {
                        base_stops.push(m);
                    }
                }
                if base_stops.is_empty() {
                    base_stops.push(b_cl.anchor);
                }
            }

            for &a in &tief_stops {
                let Some(sa) = stops.get(a.idx()) else {
                    continue;
                };
                for &b in &base_stops {
                    if a == b {
                        continue;
                    }
                    let Some(sb) = stops.get(b.idx()) else {
                        continue;
                    };
                    let d = if sa.lat.is_finite()
                        && sa.lon.is_finite()
                        && sb.lat.is_finite()
                        && sb.lon.is_finite()
                    {
                        haversine_m(sa.lat, sa.lon, sb.lat, sb.lon)
                    } else {
                        anchor_dist
                    };
                    let walk_sec = inter_level_tief_walk_sec(d);
                    if existing_pairs.insert((a, b)) {
                        inter_level.push(InterLevelEdge {
                            from: a,
                            to: b,
                            from_level: sa.level,
                            to_level: sb.level,
                            walk_sec,
                            step_free: true,
                        });
                    }
                    if existing_pairs.insert((b, a)) {
                        inter_level.push(InterLevelEdge {
                            from: b,
                            to: a,
                            from_level: sb.level,
                            to_level: sa.level,
                            walk_sec,
                            step_free: true,
                        });
                    }
                }
            }
        }
    }
}

/// Builds base footpaths (same-cluster same-level, inter-level, transfers.txt,
/// optional proximity) and runs per-source Dijkstra to produce the transitive
/// closure over all reachable pairs.
fn build_footpaths(
    stops: &[Stop],
    clusters: &[Cluster],
    inter_level: &[InterLevelEdge],
    transfers: &[RawTransfer],
    policy: &TransferPolicy,
) -> Result<(Vec<u32>, Vec<Footpath>, u64, u64), TimetableError> {
    let n = stops.len();
    let mut adj: Vec<HashMap<StopIdx, Footpath>> = vec![HashMap::new(); n];

    let relax = |adj: &mut [HashMap<StopIdx, Footpath>], from: StopIdx, cand: Footpath| {
        if from == cand.to {
            return;
        }
        let Some(map) = adj.get_mut(from.idx()) else {
            return;
        };
        match map.get_mut(&cand.to) {
            Some(existing) => {
                if cand.walk_sec < existing.walk_sec
                    || (cand.walk_sec == existing.walk_sec && cand.step_free && !existing.step_free)
                {
                    *existing = cand;
                }
            }
            None => {
                map.insert(cand.to, cand);
            }
        }
    };

    // 1. Same-cluster, same-level footpaths (all boardable pairs within each cluster level).
    for (ci, cl) in clusters.iter().enumerate() {
        let change_sec = policy.cluster_change_sec(ClusterIdx(ci as u32));
        for &a in &cl.members {
            let Some(sa) = stops.get(a.idx()) else {
                continue;
            };
            if !sa.kind.is_boardable() {
                continue;
            }
            for &b in &cl.members {
                if a == b {
                    continue;
                }
                let Some(sb) = stops.get(b.idx()) else {
                    continue;
                };
                if !sb.kind.is_boardable() || sa.level != sb.level {
                    continue;
                }
                relax(
                    &mut adj,
                    a,
                    Footpath {
                        to: b,
                        walk_sec: change_sec,
                        kind: FootpathKind::SameCluster,
                        step_free: true,
                    },
                );
            }
        }
    }

    // 2. Explicit inter-level edges.
    for e in inter_level {
        relax(
            &mut adj,
            e.from,
            Footpath {
                to: e.to,
                walk_sec: e.walk_sec,
                kind: FootpathKind::InterLevel,
                step_free: e.step_free,
            },
        );
    }

    // 3. Explicit GTFS transfers.txt edges.
    for t in transfers {
        if (t.from as usize) < n && (t.to as usize) < n {
            relax(
                &mut adj,
                StopIdx(t.from),
                Footpath {
                    to: StopIdx(t.to),
                    walk_sec: t.min_transfer_sec,
                    kind: FootpathKind::GtfsTransfer,
                    step_free: true,
                },
            );
        }
    }

    // 4. Optional cross-cluster proximity edges.
    if policy.proximity_radius_m > 0.0 {
        let r = policy.proximity_radius_m;
        let cell_lat = (r / 111_000.0).max(1e-6);
        let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        for (i, s) in stops.iter().enumerate() {
            if !s.kind.is_boardable() || !s.lat.is_finite() || !s.lon.is_finite() {
                continue;
            }
            let gy = (s.lat / cell_lat).floor() as i64;
            let cell_lon = lon_cell_for_row(cell_lat, gy);
            grid.entry((gy, (s.lon / cell_lon).floor() as i64))
                .or_default()
                .push(i);
        }
        for (i, si) in stops.iter().enumerate() {
            if !si.kind.is_boardable() || !si.lat.is_finite() || !si.lon.is_finite() {
                continue;
            }
            let gy = (si.lat / cell_lat).floor() as i64;
            for dy in -1..=1 {
                let ny = gy + dy;
                let ncell_lon = lon_cell_for_row(cell_lat, ny);
                let ngx = (si.lon / ncell_lon).floor() as i64;
                for dx in -1..=1 {
                    let Some(bucket) = grid.get(&(ny, ngx + dx)) else {
                        continue;
                    };
                    for &j in bucket {
                        if j <= i {
                            continue;
                        }
                        let Some(sj) = stops.get(j) else {
                            continue;
                        };
                        if sj.cluster == si.cluster {
                            continue;
                        }
                        let d = haversine_m(si.lat, si.lon, sj.lat, sj.lon);
                        if d <= r {
                            let sec = (d / policy.walk_speed_mps).ceil() as u32;
                            relax(
                                &mut adj,
                                StopIdx(i as u32),
                                Footpath {
                                    to: StopIdx(j as u32),
                                    walk_sec: sec,
                                    kind: FootpathKind::Proximity,
                                    step_free: true,
                                },
                            );
                            relax(
                                &mut adj,
                                StopIdx(j as u32),
                                Footpath {
                                    to: StopIdx(i as u32),
                                    walk_sec: sec,
                                    kind: FootpathKind::Proximity,
                                    step_free: true,
                                },
                            );
                        }
                    }
                }
            }
        }
    }

    let base_count: u64 = adj.iter().map(|m| m.len() as u64).sum();

    // 5. Transitive closure via bounded per-source Dijkstra.
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let base_lists: Vec<Vec<Footpath>> = adj
        .iter()
        .map(|m| {
            let mut v: Vec<Footpath> = m.values().copied().collect();
            v.sort_by_key(|f| f.to);
            v
        })
        .collect();

    let mut offsets: Vec<u32> = Vec::with_capacity(n + 1);
    let mut flat: Vec<Footpath> = Vec::new();
    let mut closed_added = 0u64;

    for src in 0..n {
        offsets.push(
            u32::try_from(flat.len()).map_err(|_| TimetableError::IndexOverflow("footpaths"))?,
        );
        let Some(direct) = base_lists.get(src) else {
            continue;
        };
        if direct.is_empty() {
            continue;
        }
        let mut best: HashMap<StopIdx, (u32, bool, FootpathKind)> = HashMap::new();
        let mut heap: BinaryHeap<Reverse<(u32, StopIdx, bool)>> = BinaryHeap::new();
        for fp in direct {
            best.insert(fp.to, (fp.walk_sec, fp.step_free, fp.kind));
            heap.push(Reverse((fp.walk_sec, fp.to, fp.step_free)));
        }
        while let Some(Reverse((dist, u, sf))) = heap.pop() {
            if let Some(&(cur, _, _)) = best.get(&u)
                && dist > cur
            {
                continue;
            }
            let Some(nexts) = base_lists.get(u.idx()) else {
                continue;
            };
            for nxt in nexts {
                if nxt.to.idx() == src {
                    continue;
                }
                let nd = dist.saturating_add(nxt.walk_sec);
                let nsf = sf && nxt.step_free;
                let improve = match best.get(&nxt.to) {
                    None => true,
                    Some(&(old_d, old_sf, _)) => nd < old_d || (nd == old_d && nsf && !old_sf),
                };
                if improve {
                    best.insert(nxt.to, (nd, nsf, FootpathKind::Closure));
                    heap.push(Reverse((nd, nxt.to, nsf)));
                }
            }
        }
        let mut row: Vec<Footpath> = best
            .into_iter()
            .map(|(to, (walk_sec, step_free, kind))| {
                if kind == FootpathKind::Closure {
                    closed_added = closed_added.saturating_add(1);
                }
                Footpath {
                    to,
                    walk_sec,
                    kind,
                    step_free,
                }
            })
            .collect();
        row.sort_by_key(|f| f.to);
        flat.extend(row);
    }
    offsets
        .push(u32::try_from(flat.len()).map_err(|_| TimetableError::IndexOverflow("footpaths"))?);

    Ok((offsets, flat, base_count, closed_added))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn third_line_and_trip_collision_gets_deterministic_hash_suffix() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let f = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed: f,
                id: StopId::new("S1").unwrap(),
                name: "Start".into(),
                lat: 50.0,
                lon: 8.0,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s2 = b
            .add_stop(RawStop {
                feed: f,
                id: StopId::new("S2").unwrap(),
                name: "End".into(),
                lat: 51.0,
                lon: 9.0,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let mut line_keys = Vec::new();
        for i in 0..3 {
            line_keys.push(
                b.add_line(RawLine {
                    feed: f,
                    id: RouteId::new("R1").unwrap(),
                    agency: None,
                    operator_uid: None,
                    agency_name: None,
                    short_name: format!("ICE {i}"),
                    long_name: String::new(),
                    route_type: 101,
                    service_class: "ICE".into(),
                    is_long_distance: true,
                })
                .unwrap(),
            );
        }
        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        for (i, &lk) in line_keys.iter().enumerate() {
            let t0 = 1_000 + (i as i64) * 100;
            b.add_trip(RawTrip {
                feed: f,
                line_key: lk,
                id: TripId::new("T1").unwrap(),
                service_date: d,
                short_name: format!("ICE {i}"),
                headsign: String::new(),
                direction_id: None,
                block_id: None,
                stop_times: vec![
                    (
                        s1,
                        StopTime {
                            arr: SchedEpoch::from_utc(t0),
                            dep: SchedEpoch::from_utc(t0),
                            seq: 1,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                    (
                        s2,
                        StopTime {
                            arr: SchedEpoch::from_utc(t0 + 600),
                            dep: SchedEpoch::from_utc(t0 + 600),
                            seq: 2,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                ],
            });
        }
        let tt = b.build().unwrap();
        let line_ids: Vec<&str> = tt.lines().iter().map(|l| l.id.as_str()).collect();
        assert_eq!(line_ids, vec!["R1", "fv:R1", "fv:R1#2"]);
        let trip_ids: Vec<&str> = tt.trips().iter().map(|t| t.id.as_str()).collect();
        assert_eq!(trip_ids, vec!["T1", "fv:T1", "fv:T1#2"]);
        assert_eq!(tt.build_report().lines_namespaced_on_conflict, 2);
        assert_eq!(tt.build_report().trips_namespaced_on_conflict, 2);
    }

    #[test]
    fn stuttgart_tief_and_surface_clusters_get_bidirectional_inter_level_edge() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let fv = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let dist = haversine_m(48.78473, 9.183172, 48.783386, 9.180225);
        assert!(
            dist > 150.0 && dist < 400.0,
            "expected ~262.6 m separation, got {dist:.2} m"
        );
        b.add_stop(RawStop {
            feed: fv,
            id: StopId::new("1rk4").unwrap(),
            name: "Hauptbahnhof".into(),
            lat: 48.78473,
            lon: 9.183172,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        })
        .unwrap();
        b.add_stop(RawStop {
            feed: fv,
            id: StopId::new("1uod").unwrap(),
            name: "Hauptbahnhof (tief)".into(),
            lat: 48.783386,
            lon: 9.180225,
            kind: LocationKind::Platform,
            parent_id: None,
            tz,
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        })
        .unwrap();

        let tt = b.build().unwrap();
        let oben = tt.stop_idx_str("1rk4").unwrap();
        let tief = tt.stop_idx_str("1uod").unwrap();

        // Horizontal clique <= 150 m invariant preserved; ClusterIds unchanged.
        let c_oben = tt.stop(oben).unwrap().cluster;
        let c_tief = tt.stop(tief).unwrap().cluster;
        assert_ne!(c_oben, c_tief);
        assert_eq!(tt.cluster(c_oben).unwrap().id.to_string(), "e1:1rk4");
        assert_eq!(tt.cluster(c_tief).unwrap().id.to_string(), "e1:1uod");

        // Empty level_id with "(tief)" in name inferred as LevelTag::Tief.
        assert_eq!(tt.stop(oben).unwrap().level, LevelTag::Surface);
        assert_eq!(tt.stop(tief).unwrap().level, LevelTag::Tief);

        // Bidirectional InterLevelEdge connecting 1uod <-> 1rk4 (~279 s).
        let e_up = tt
            .inter_level_from(tief)
            .iter()
            .find(|e| e.to == oben)
            .expect("missing 1uod -> 1rk4 InterLevelEdge");
        let e_dn = tt
            .inter_level_from(oben)
            .iter()
            .find(|e| e.to == tief)
            .expect("missing 1rk4 -> 1uod InterLevelEdge");
        assert_eq!(e_up.from_level, LevelTag::Tief);
        assert_eq!(e_up.to_level, LevelTag::Surface);
        assert_eq!(e_dn.from_level, LevelTag::Surface);
        assert_eq!(e_dn.to_level, LevelTag::Tief);
        assert!(e_up.step_free && e_dn.step_free);
        assert_eq!(e_up.walk_sec, 279);
        assert_eq!(e_dn.walk_sec, 279);

        // Bidirectional Footpath (InterLevel) visible to RAPTOR.
        let fp_up = tt
            .footpaths_from(tief)
            .iter()
            .find(|f| f.to == oben)
            .expect("missing 1uod -> 1rk4 Footpath");
        let fp_dn = tt
            .footpaths_from(oben)
            .iter()
            .find(|f| f.to == tief)
            .expect("missing 1rk4 -> 1uod Footpath");
        assert_eq!(fp_up.kind, FootpathKind::InterLevel);
        assert_eq!(fp_dn.kind, FootpathKind::InterLevel);
        assert_eq!(fp_up.walk_sec, 279);
        assert_eq!(fp_dn.walk_sec, 279);
        assert!(fp_up.step_free && fp_dn.step_free);
    }

    #[test]
    fn stuttgart_parent_child_tief_edges_respect_bounds_names_and_explicit_overrides() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let fv = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let add = |b: &mut TimetableBuilder,
                   id: &str,
                   name: &str,
                   lat: f64,
                   lon: f64,
                   kind: LocationKind,
                   parent: Option<&str>| {
            b.add_stop(RawStop {
                feed: fv,
                id: StopId::new(id).unwrap(),
                name: name.into(),
                lat,
                lon,
                kind,
                parent_id: parent.map(|p| StopId::new(p).unwrap()),
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap()
        };

        // Stuttgart Hbf parent + 2 surface platforms.
        add(
            &mut b,
            "1rk4",
            "Hauptbahnhof",
            48.78473,
            9.183172,
            LocationKind::Station,
            None,
        );
        let p1 = add(
            &mut b,
            "1rk4_p1",
            "Stuttgart Hbf",
            48.78473,
            9.183172,
            LocationKind::Platform,
            Some("1rk4"),
        );
        let _p2 = add(
            &mut b,
            "1rk4_p2",
            "Stuttgart Hbf",
            48.78473,
            9.183172,
            LocationKind::Platform,
            Some("1rk4"),
        );

        // Stuttgart Hbf (tief) parent + platform (empty level_id in input).
        add(
            &mut b,
            "1uod",
            "Hauptbahnhof (tief)",
            48.783386,
            9.180225,
            LocationKind::Station,
            None,
        );
        let ptief = add(
            &mut b,
            "1uod_p101",
            "Stuttgart Hbf (tief)",
            48.783386,
            9.180225,
            LocationKind::Platform,
            Some("1uod"),
        );

        // Beyond 400 m: must NOT link to 1rk4.
        add(
            &mut b,
            "far_tief",
            "Hauptbahnhof (tief)",
            48.7800,
            9.1760,
            LocationKind::Platform,
            None,
        );
        // Within 400 m (> 150 m from both 1rk4 and 1uod) but different base name: must NOT link.
        add(
            &mut b,
            "hbf_nord",
            "Hauptbahnhof Nord",
            48.7850,
            9.1790,
            LocationKind::Platform,
            None,
        );
        // Standalone word check: "Tiefenbach" (> 150 m from both, < 400 m) must stay Surface.
        add(
            &mut b,
            "tiefenbach",
            "Tiefenbach",
            48.7855,
            9.1790,
            LocationKind::Platform,
            None,
        );

        // Explicit edge on ptief -> p1 must be preserved without overwrite.
        b.add_inter_level_edge(RawInterLevelEdge {
            from: ptief,
            to: p1,
            walk_sec: 195,
            step_free: false,
        });

        let tt = b.build().unwrap();
        let s_p1 = tt.stop_idx_str("1rk4_p1").unwrap();
        let s_p2 = tt.stop_idx_str("1rk4_p2").unwrap();
        let s_tief = tt.stop_idx_str("1uod_p101").unwrap();
        let s_far = tt.stop_idx_str("far_tief").unwrap();
        let s_nord = tt.stop_idx_str("hbf_nord").unwrap();
        let s_tb = tt.stop_idx_str("tiefenbach").unwrap();

        assert_ne!(
            tt.stop(s_p1).unwrap().cluster,
            tt.stop(s_tief).unwrap().cluster
        );
        assert_ne!(
            tt.stop(s_nord).unwrap().cluster,
            tt.stop(s_tief).unwrap().cluster
        );
        assert_ne!(
            tt.stop(s_nord).unwrap().cluster,
            tt.stop(s_p1).unwrap().cluster
        );
        assert_eq!(tt.stop(s_tief).unwrap().level, LevelTag::Tief);
        assert_eq!(tt.stop(s_tb).unwrap().level, LevelTag::Surface);

        // Explicit edge preserved (not duplicated or overwritten).
        let explicit: Vec<_> = tt
            .inter_level_from(s_tief)
            .iter()
            .filter(|e| e.to == s_p1)
            .collect();
        assert_eq!(explicit.len(), 1);
        assert_eq!(explicit[0].walk_sec, 195);
        assert!(!explicit[0].step_free);

        // Inferred direct edge on second platform avoids bloated closure penalty (~279s, not 579s).
        let fp_p2 = tt
            .footpaths_from(s_tief)
            .iter()
            .find(|f| f.to == s_p2)
            .expect("missing 1uod_p101 -> 1rk4_p2 footpath");
        assert_eq!(fp_p2.kind, FootpathKind::InterLevel);
        assert_eq!(fp_p2.walk_sec, 279);
        assert!(fp_p2.step_free);

        let fp_rev = tt
            .footpaths_from(s_p2)
            .iter()
            .find(|f| f.to == s_tief)
            .expect("missing 1rk4_p2 -> 1uod_p101 footpath");
        assert_eq!(fp_rev.kind, FootpathKind::InterLevel);
        assert_eq!(fp_rev.walk_sec, 279);

        // Negative checks: > 400 m and mismatched base names have zero inter-level edges.
        assert!(tt.inter_level_from(s_far).is_empty());
        assert!(tt.inter_level_from(s_nord).is_empty());
        assert!(tt.inter_level_from(s_tb).is_empty());
    }

    #[test]
    fn refine_cluster_display_names_prefers_clean_served_members_without_touching_ids() {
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
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("R1").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "RE 1".into(),
                long_name: "RE 1".into(),
                route_type: 106,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();

        let mk_station = |b: &mut TimetableBuilder, id: &str, name: &str, lat: f64, lon: f64| {
            b.add_stop(RawStop {
                feed,
                id: StopId::new(id).unwrap(),
                name: name.to_string(),
                lat,
                lon,
                kind: LocationKind::Station,
                parent_id: None,
                tz: tz.clone(),
                level: if name_has_tief(name) {
                    LevelTag::Tief
                } else {
                    LevelTag::Surface
                },
                platform_code: None,
                global_ref: None,
            })
            .unwrap()
        };
        let mk_child =
            |b: &mut TimetableBuilder, id: &str, name: &str, parent: &str, lat: f64, lon: f64| {
                b.add_stop(RawStop {
                    feed,
                    id: StopId::new(id).unwrap(),
                    name: name.to_string(),
                    lat,
                    lon,
                    kind: LocationKind::Platform,
                    parent_id: Some(StopId::new(parent).unwrap()),
                    tz: tz.clone(),
                    level: if name_has_tief(name) {
                        LevelTag::Tief
                    } else {
                        LevelTag::Surface
                    },
                    platform_code: None,
                    global_ref: None,
                })
                .unwrap()
            };
        let mut trip_seq = 0usize;
        let mut serve = |b: &mut TimetableBuilder, from: u32, to: u32, n: usize| {
            for _ in 0..n {
                trip_seq += 1;
                b.add_trip(RawTrip {
                    feed,
                    line_key: line,
                    id: TripId::new(format!("T_{trip_seq}")).unwrap(),
                    service_date: d,
                    short_name: "RE 1".into(),
                    headsign: String::new(),
                    block_id: None,
                    direction_id: Some(0),
                    stop_times: vec![
                        (
                            from,
                            StopTime {
                                arr: SchedEpoch::from_utc(1_000 + trip_seq as i64 * 60),
                                dep: SchedEpoch::from_utc(1_000 + trip_seq as i64 * 60),
                                seq: 1,
                                pickup: true,
                                drop_off: true,
                            },
                        ),
                        (
                            to,
                            StopTime {
                                arr: SchedEpoch::from_utc(3_600 + trip_seq as i64 * 60),
                                dep: SchedEpoch::from_utc(3_600 + trip_seq as i64 * 60),
                                seq: 2,
                                pickup: true,
                                drop_off: true,
                            },
                        ),
                    ],
                });
            }
        };

        // 1. Hamburg: ugly bus anchor "Hamburg, HBF/Kirchenallee" -> "Hamburg Hbf"
        let hh_a = mk_station(&mut b, "88lx", "Hamburg, HBF/Kirchenallee", 53.553, 10.007);
        let hh_clean = mk_child(&mut b, "88lx_p1", "Hamburg Hbf", "88lx", 53.553, 10.007);
        let hh_junk = mk_child(
            &mut b,
            "88lx_p2",
            "Hamburg Hbf (FlixTrain)",
            "88lx",
            53.553,
            10.007,
        );

        // 2. Berlin: "S+U Berlin Hauptbahnhof" -> "Berlin Hbf"
        let ber_a = mk_station(&mut b, "4030", "S+U Berlin Hauptbahnhof", 52.525, 13.369);
        let ber_clean = mk_child(&mut b, "4030_p1", "Berlin Hbf", "4030", 52.525, 13.369);
        let ber_junk = mk_child(
            &mut b,
            "4030_p2",
            "Berlin Central Station",
            "4030",
            52.525,
            13.369,
        );

        // 3. Frankfurt: "Frankfurt (Main) Hauptbahnhof tief" -> "Frankfurt(Main)Hbf"
        let fra_a = mk_station(
            &mut b,
            "1ok1",
            "Frankfurt (Main) Hauptbahnhof tief",
            50.107,
            8.663,
        );
        let fra_clean = mk_child(
            &mut b,
            "1ok1_p1",
            "Frankfurt(Main)Hbf",
            "1ok1",
            50.107,
            8.663,
        );
        let fra_clean2 = mk_child(
            &mut b,
            "1ok1_p2",
            "Frankfurt(Main)Hbf",
            "1ok1",
            50.107,
            8.663,
        );
        let fra_other = mk_child(
            &mut b,
            "1ok1_p3",
            "Frankfurt (Main) Hauptbahnhof",
            "1ok1",
            50.107,
            8.663,
        );

        // 4. Leipzig: "Leipzig Hbf (tief)" -> "Leipzig Hbf"
        let lej_a = mk_station(&mut b, "1a18", "Leipzig Hbf (tief)", 51.345, 12.382);
        let lej_clean = mk_child(&mut b, "1a18_p1", "Leipzig Hbf", "1a18", 51.345, 12.382);

        // 5. Berlin Ostkreuz: "S Ostkreuz Bhf (Berlin)" -> "Berlin Ostkreuz"
        let okz_a = mk_station(&mut b, "xwp", "S Ostkreuz Bhf (Berlin)", 52.503, 13.469);
        let okz_clean = mk_child(&mut b, "xwp_p1", "Berlin Ostkreuz", "xwp", 52.503, 13.469);
        let okz_junk = mk_child(
            &mut b,
            "xwp_p2",
            "Berlin Ostkreuz (S-Bahn)",
            "xwp",
            52.503,
            13.469,
        );

        // 6. Standalone tief-only cluster stays "Some City Hbf (tief)"
        let solo_tief = mk_station(&mut b, "tief_only", "Some City Hbf (tief)", 49.0, 9.0);
        let solo_tief_p = mk_child(
            &mut b,
            "tief_only_p1",
            "Some City Hbf (tief)",
            "tief_only",
            49.0,
            9.0,
        );

        // 7. Only junk cleaner member keeps anchor name (never displays Gl./(FlixTrain))
        let only_junk_a = mk_station(&mut b, "junk_a", "Teststadt, HBF/Kirchenallee", 48.0, 10.0);
        let only_junk_p = mk_child(
            &mut b,
            "junk_a_p1",
            "Teststadt Hbf (Gl. 1)",
            "junk_a",
            48.0,
            10.0,
        );

        // 8. Magdeburg: junk anchor "Magdeburg Gl. 8" -> "Magdeburg Hbf"
        let mag_a = mk_station(&mut b, "41g7", "Magdeburg Gl. 8", 52.130, 11.627);
        let mag_clean = mk_child(&mut b, "41g7_p1", "Magdeburg Hbf", "41g7", 52.130, 11.627);

        // 9. Heilbronn: plaza suffix "Heilbronn Hbf/Willy-Brandt-Pl." -> "Heilbronn Hbf"
        let hbn_a = mk_station(
            &mut b,
            "5qbv",
            "Heilbronn Hbf/Willy-Brandt-Pl.",
            49.143,
            9.208,
        );
        let hbn_clean = mk_child(&mut b, "5qbv_p1", "Heilbronn Hbf", "5qbv", 49.143, 9.208);

        // 10. Mönchengladbach: compound plaza suffix "MG Hbf /Europaplatz" -> "Mönchengladbach Hbf"
        let mg_a = mk_station(&mut b, "7nrd", "MG Hbf /Europaplatz", 51.196, 6.446);
        let mg_clean = mk_child(
            &mut b,
            "7nrd_p1",
            "Mönchengladbach Hbf",
            "7nrd",
            51.196,
            6.446,
        );
        // Non-Hbf plaza station stays untouched even with a different served member name.
        let kp_a = mk_station(&mut b, "kp1", "Karlsplatz", 48.139, 11.566);
        let kp_other = mk_child(&mut b, "kp1_p1", "Stachus", "kp1", 48.139, 11.566);

        // Serve all stops so departure aggregation picks clean high-departure names.
        serve(&mut b, hh_a, ber_a, 10);
        serve(&mut b, hh_clean, ber_clean, 2);
        serve(&mut b, hh_junk, ber_junk, 20);
        serve(&mut b, fra_clean, lej_clean, 3);
        serve(&mut b, fra_clean2, lej_clean, 3);
        serve(&mut b, fra_other, lej_clean, 1);
        serve(&mut b, fra_a, lej_a, 10);
        serve(&mut b, okz_clean, solo_tief_p, 2);
        serve(&mut b, okz_junk, solo_tief_p, 20);
        serve(&mut b, okz_a, solo_tief, 10);
        serve(&mut b, only_junk_a, only_junk_p, 5);
        serve(&mut b, mag_a, mag_clean, 5);
        serve(&mut b, hbn_a, hbn_clean, 5);
        serve(&mut b, mg_a, mg_clean, 5);
        serve(&mut b, kp_a, kp_other, 5);

        let tt = b.build().unwrap();

        let check = |anchor_id: &str, expected_name: &str, expected_members: usize| {
            let sidx = tt.stop_idx_str(anchor_id).unwrap();
            let cidx = tt.cluster_of(sidx).unwrap();
            let cl = tt.cluster(cidx).unwrap();
            assert_eq!(cl.id.canonical_key(), format!("e1:{anchor_id}"));
            assert_eq!(cl.anchor, sidx);
            assert_eq!(cl.members.len(), expected_members);
            assert_eq!(cl.name, expected_name, "anchor={anchor_id}");
        };

        check("88lx", "Hamburg Hbf", 3);
        check("4030", "Berlin Hbf", 3);
        check("1ok1", "Frankfurt(Main)Hbf", 4);
        check("1a18", "Leipzig Hbf", 2);
        check("xwp", "Berlin Ostkreuz", 3);
        check("tief_only", "Some City Hbf (tief)", 2);
        check("junk_a", "Teststadt, HBF/Kirchenallee", 2);
        check("41g7", "Magdeburg Hbf", 2);
        check("5qbv", "Heilbronn Hbf", 2);
        check("7nrd", "Mönchengladbach Hbf", 2);
        check("kp1", "Karlsplatz", 2);
        assert_eq!(
            crate::station_search::display_name_sub_hub_penalty("Platz der Republik"),
            0
        );
        assert_eq!(
            crate::station_search::display_name_sub_hub_penalty("Willy-Brandt-Platz"),
            0
        );
        assert_eq!(
            crate::station_search::display_name_sub_hub_penalty("MG Hbf /Europaplatz"),
            25
        );

        // Aliases remain searchable via StationSearchIndex / search_hubs.
        let idx = crate::station_search::StationSearchIndex::build(&tt);
        assert_eq!(idx.search("Hamburg", 1)[0].name, "Hamburg Hbf");
        assert_eq!(
            idx.search("Hamburg, HBF/Kirchenallee", 1)[0].name,
            "Hamburg Hbf"
        );
        assert_eq!(idx.search("Berlin", 1)[0].name, "Berlin Hbf");
        assert_eq!(idx.search("Frankfurt", 1)[0].name, "Frankfurt(Main)Hbf");
        assert_eq!(idx.search("Leipzig", 1)[0].name, "Leipzig Hbf");
        assert_eq!(idx.search("Ostkreuz", 1)[0].name, "Berlin Ostkreuz");
        assert_eq!(idx.search("Magdeburg", 1)[0].name, "Magdeburg Hbf");
        assert_eq!(idx.search("Heilbronn", 1)[0].name, "Heilbronn Hbf");
        assert_eq!(
            idx.search("Mönchengladbach", 1)[0].name,
            "Mönchengladbach Hbf"
        );
    }

    #[test]
    fn merges_split_duplicate_hbf_parents_within_250m_with_negative_guards() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "h".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mk_stop = |b: &mut TimetableBuilder,
                       id: &str,
                       name: &str,
                       lat: f64,
                       lon: f64,
                       kind: LocationKind,
                       parent: Option<&str>| {
            StopIdx(
                b.add_stop(RawStop {
                    feed,
                    id: StopId::new(id).unwrap(),
                    name: name.to_string(),
                    lat,
                    lon,
                    kind,
                    parent_id: parent.map(|p| StopId::new(p).unwrap()),
                    tz: tz.clone(),
                    level: LevelTag::Surface,
                    platform_code: None,
                    global_ref: None,
                })
                .unwrap(),
            )
        };

        // Bremen Hbf split: 100h <-> asjv is 171.7 m (> 150 m clique_radius_m).
        let s_100h = mk_stop(
            &mut b,
            "100h",
            "Bremen Hauptbahnhof",
            53.081_783,
            8.813_086,
            LocationKind::Station,
            None,
        );
        let s_6133 = mk_stop(
            &mut b,
            "6133",
            "Bremen Hbf",
            53.081_806,
            8.814_023,
            LocationKind::Platform,
            Some("100h"),
        );
        let s_asjv = mk_stop(
            &mut b,
            "asjv",
            "Bremen Hbf",
            53.083_256,
            8.813_857,
            LocationKind::Station,
            None,
        );
        let s_aywl = mk_stop(
            &mut b,
            "aywl",
            "Bremen Central Station (FlixTrain)",
            53.083_515,
            8.813_323,
            LocationKind::Platform,
            Some("asjv"),
        );

        // Negative guard 1: Karlsruhe Hauptbahnhof <-> KA Hauptbahnhof (Vorplatz) (151.2 m)
        let s_ka = mk_stop(
            &mut b,
            "dive",
            "Karlsruhe Hauptbahnhof",
            48.993_51,
            8.401_42,
            LocationKind::Station,
            None,
        );
        let s_ka_vor = mk_stop(
            &mut b,
            "3qso",
            "KA Hauptbahnhof (Vorplatz)",
            48.994_68,
            8.400_39,
            LocationKind::Station,
            None,
        );

        // Negative guard 2: Chemnitz, Hauptbahnhof <-> Chemnitz, Hbf Bahnhofstr (191.5 m)
        let s_ch = mk_stop(
            &mut b,
            "3aix",
            "Chemnitz, Hauptbahnhof",
            50.839_80,
            12.930_40,
            LocationKind::Station,
            None,
        );
        let s_ch_str = mk_stop(
            &mut b,
            "3lid",
            "Chemnitz, Hbf Bahnhofstr",
            50.838_20,
            12.929_40,
            LocationKind::Station,
            None,
        );

        // Negative guard 3: Wernigerode Hbf <-> Wernigerode Hbf (HSB) (179.0 m)
        let s_we = mk_stop(
            &mut b,
            "1bjj",
            "Wernigerode Hbf",
            51.838_50,
            10.785_60,
            LocationKind::Station,
            None,
        );
        let s_we_hsb = mk_stop(
            &mut b,
            "c6ws",
            "Wernigerode Hbf (HSB)",
            51.839_70,
            10.787_30,
            LocationKind::Station,
            None,
        );

        // Negative guard 4: identical normalized Hbf name > 250 m (~300 m) stays split.
        let s_far_a = mk_stop(
            &mut b,
            "fara",
            "Beispielstadt Hauptbahnhof",
            50.000_00,
            8.000_00,
            LocationKind::Station,
            None,
        );
        let s_far_b = mk_stop(
            &mut b,
            "farb",
            "Beispielstadt Hbf",
            50.002_70,
            8.000_00,
            LocationKind::Station,
            None,
        );

        let tt = b.build().unwrap();
        let c_100h = tt.cluster_of(s_100h).unwrap();
        assert_eq!(tt.cluster(c_100h).unwrap().id.canonical_key(), "e1:100h");
        assert_eq!(tt.cluster_of(s_6133).unwrap(), c_100h);
        assert_eq!(tt.cluster_of(s_asjv).unwrap(), c_100h);
        assert_eq!(tt.cluster_of(s_aywl).unwrap(), c_100h);
        assert_eq!(tt.cluster(c_100h).unwrap().members.len(), 4);

        assert_ne!(
            tt.cluster_of(s_ka).unwrap(),
            tt.cluster_of(s_ka_vor).unwrap()
        );
        assert_ne!(
            tt.cluster_of(s_ch).unwrap(),
            tt.cluster_of(s_ch_str).unwrap()
        );
        assert_ne!(
            tt.cluster_of(s_we).unwrap(),
            tt.cluster_of(s_we_hsb).unwrap()
        );
        assert_ne!(
            tt.cluster_of(s_far_a).unwrap(),
            tt.cluster_of(s_far_b).unwrap()
        );
    }

    #[test]
    fn primary_service_dates_intersects_materialized_dates_and_excludes_carryover() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("f").unwrap(),
                OpenLicense::Cc0,
                None,
                "abc".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s0 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("S0").unwrap(),
                name: "A".into(),
                lat: 49.0,
                lon: 8.0,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("S1").unwrap(),
                name: "B".into(),
                lat: 49.01,
                lon: 8.01,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("L1").unwrap(),
                agency: None,
                agency_name: Some("DB".into()),
                operator_uid: None,
                short_name: "RE1".into(),
                long_name: String::new(),
                route_type: 100,
                service_class: "REG".into(),
                is_long_distance: false,
            })
            .unwrap();
        let yesterday = NaiveDate::from_ymd_opt(2026, 12, 21).unwrap();
        let today = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let missing = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();
        for (idx, d) in [(1, yesterday), (2, today)] {
            b.add_trip(RawTrip {
                feed,
                line_key: line,
                id: TripId::new(format!("T{idx}")).unwrap(),
                service_date: d,
                short_name: String::new(),
                headsign: String::new(),
                direction_id: None,
                block_id: None,
                stop_times: vec![
                    (
                        s0,
                        StopTime {
                            arr: SchedEpoch::from_utc(1000 * idx),
                            dep: SchedEpoch::from_utc(1000 * idx),
                            seq: 0,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                    (
                        s1,
                        StopTime {
                            arr: SchedEpoch::from_utc(1000 * idx + 600),
                            dep: SchedEpoch::from_utc(1000 * idx + 600),
                            seq: 1,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                ],
            });
        }
        // Unsorted + duplicate + unmaterialized future date must normalize & intersect.
        b.set_primary_service_dates(vec![missing, today, today]);
        let tt = b.build().unwrap();
        assert_eq!(tt.service_dates(), &[yesterday, today]);
        assert_eq!(tt.primary_service_dates(), &[today]);
    }
}
