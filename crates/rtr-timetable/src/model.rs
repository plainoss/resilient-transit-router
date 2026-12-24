//! Plain data records stored inside an immutable [`crate::Timetable`].

use chrono::NaiveDate;
use rtr_core::{
    AgencyId, ClusterId, FeedId, LevelTag, OpenLicense, OperatorUid, RouteId, SchedEpoch, StopId,
    TripId,
};
use serde::{Deserialize, Serialize};

use crate::idx::{BlockIdx, ClusterIdx, FeedIdx, LineIdx, RouteIdx, StopIdx, TripIdx, TzIdx};

/// One source feed (e.g. `fv_free`, `rv_free`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedInfo {
    pub id: FeedId,
    pub license: OpenLicense,
    /// `feed_info.txt::feed_version` when present.
    pub version: Option<String>,
    /// Lower-case hex SHA-256 of the raw feed bytes (ReplayManifest input).
    pub content_sha256: String,
}

/// GTFS `location_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum LocationKind {
    /// `0` / empty: a boardable stop or platform.
    #[default]
    Platform,
    /// `1`: a parent station (not boardable).
    Station,
    /// `2`: entrance / exit.
    Entrance,
    /// `3`: generic node.
    GenericNode,
    /// `4`: boarding area.
    BoardingArea,
}

impl LocationKind {
    /// Parses GTFS `location_type`; unknown values map to `None`.
    pub fn from_gtfs(raw: &str) -> Option<Self> {
        match raw.trim() {
            "" | "0" => Some(Self::Platform),
            "1" => Some(Self::Station),
            "2" => Some(Self::Entrance),
            "3" => Some(Self::GenericNode),
            "4" => Some(Self::BoardingArea),
            _ => None,
        }
    }

    /// Whether trips may call at a stop of this kind.
    pub const fn is_boardable(self) -> bool {
        matches!(self, Self::Platform | Self::BoardingArea)
    }
}

/// A stop, platform or parent station. Stops with the same `stop_id` in
/// several feeds are deduplicated (gtfs.de feeds share one id namespace).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stop {
    pub id: StopId,
    pub name: String,
    /// WGS84 latitude (always finite; non-finite inputs are rejected at ingest).
    pub lat: f64,
    /// WGS84 longitude (always finite).
    pub lon: f64,
    pub kind: LocationKind,
    pub parent: Option<StopIdx>,
    /// Feed in which the stop was first seen.
    pub feed: FeedIdx,
    /// Per-stop IANA timezone (index into [`crate::Timetable::tz_ids`]).
    pub tz: TzIdx,
    pub level: LevelTag,
    pub cluster: ClusterIdx,
    pub platform_code: Option<String>,
    /// Canonical IFOPT (`de:06412:10`) or UIC/EVA identifier if known; preferred cluster anchor.
    pub global_ref: Option<String>,
}

/// A co-located stop clique (`<= 150 m`, merged across feeds), identified by a
/// stable epoch-versioned [`ClusterId`] `(cluster_epoch, anchor_id)`.
///
/// The anchor is the member with a canonical IFOPT/UIC reference (lowest such
/// reference wins), else the lexicographically lowest immutable `StopId` among
/// the parent stations, else among all members. Never derived from
/// `stop_name` and never from a hash of the full member list, so renaming or
/// adding a platform keeps the id unchanged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cluster {
    pub id: ClusterId,
    pub anchor: StopIdx,
    /// All member stops (parents and children) sorted by immutable `StopId`.
    pub members: Vec<StopIdx>,
    /// Display name (taken from the anchor stop; display only).
    pub name: String,
    pub lat: f64,
    pub lon: f64,
}

/// A GTFS route (`routes.txt` row), e.g. `ICE 22`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Line {
    /// Timetable-unique route id. Equal to the GTFS `route_id` when unique
    /// across feeds, else namespaced as `<feed>:<route_id>`.
    pub id: RouteId,
    /// Raw GTFS `route_id` in its feed.
    pub gtfs_id: RouteId,
    pub feed: FeedIdx,
    pub agency: Option<AgencyId>,
    /// Raw GTFS `agency_name` (used to extract leading operator token for `owner_vocab`
    /// without colliding on sequential `agency_id`s).
    #[serde(default)]
    pub agency_name: Option<String>,
    pub operator_uid: Option<OperatorUid>,
    pub short_name: String,
    pub long_name: String,
    pub route_type: u16,
    /// Upper-case service class (`ICE`, `IC`, `ECE`, `RE`, `RB`, `S`, `BUS`, ...).
    pub service_class: String,
    /// True for long-distance products (FV): ICE/IC/EC/ECE/NJ/FLX/...
    pub is_long_distance: bool,
}

/// One scheduled stop event of a trip. Times are absolute UTC [`SchedEpoch`]s,
/// already resolved from GTFS `HH:MM:SS` via the stop's timezone and the
/// service-day "local noon minus 12h" anchor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StopTime {
    pub arr: SchedEpoch,
    pub dep: SchedEpoch,
    /// GTFS `stop_sequence` (used to match GTFS-RT `StopTimeUpdate`s).
    pub seq: u32,
    /// Boarding allowed (`pickup_type != 1`).
    pub pickup: bool,
    /// Alighting allowed (`drop_off_type != 1`).
    pub drop_off: bool,
}

/// A RAPTOR route: an ordered stop pattern whose trips never overtake each
/// other (FIFO at every stop). Trips are contiguous in the trip table:
/// `first_trip .. first_trip + n_trips`, sorted by departure at stop 0.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Route {
    pub line: LineIdx,
    pub stops: Vec<StopIdx>,
    pub first_trip: TripIdx,
    pub n_trips: u32,
    /// Offset of this route's first stop time in the flat stop-time table.
    pub(crate) st_offset: usize,
}

impl Route {
    /// Trip indices of this route, sorted by departure at the first stop.
    pub fn trips(&self) -> impl ExactSizeIterator<Item = TripIdx> + Clone + use<> {
        let start = self.first_trip.0;
        let end = start.saturating_add(self.n_trips);
        (start..end).map(TripIdx)
    }

    /// Number of stops in this pattern.
    pub fn n_stops(&self) -> usize {
        self.stops.len()
    }
}

/// A dated trip instance (one GTFS trip on one service date).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Trip {
    /// Timetable-unique GTFS trip id (namespaced `<feed>:<trip_id>` only on a cross-feed collision).
    pub id: TripId,
    /// Raw GTFS `trip_id` in its feed.
    pub gtfs_id: TripId,
    pub feed: FeedIdx,
    pub line: LineIdx,
    pub route: RouteIdx,
    /// GTFS service date (the local calendar day the `HH:MM:SS` times are relative to).
    pub service_date: NaiveDate,
    /// `trip_short_name` or, when empty, the line's short name.
    pub short_name: String,
    pub headsign: String,
    pub direction_id: Option<u8>,
    pub block: Option<BlockIdx>,
}

/// How a [`Footpath`] arose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FootpathKind {
    /// Between two stops of the same cluster on the same level.
    SameCluster,
    /// Explicit vertical `oben <-> tief` (or other level) edge.
    InterLevel,
    /// Between nearby stops of different clusters (proximity radius).
    Proximity,
    /// From `transfers.txt` (type 2 with `min_transfer_time`).
    GtfsTransfer,
    /// Derived by transitive closure over the other kinds.
    Closure,
}

/// A directed walking edge. Footpaths never carry realtime data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Footpath {
    pub to: StopIdx,
    /// Unscaled walking seconds (routing applies `WalkPace` itself).
    pub walk_sec: u32,
    pub kind: FootpathKind,
    /// Whether the whole path is step-free (elevator/ramp).
    pub step_free: bool,
}

/// Explicit vertical inter-level edge (e.g. Frankfurt Hbf surface `<->` tief).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InterLevelEdge {
    pub from: StopIdx,
    pub to: StopIdx,
    pub from_level: LevelTag,
    pub to_level: LevelTag,
    pub walk_sec: u32,
    pub step_free: bool,
}

/// Contracted GTFS `pathways.txt` walking prior between two boardable stops.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PathwayPrior {
    pub from: StopIdx,
    pub to: StopIdx,
    pub walk_sec: u32,
    pub step_free: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pathway_length_m: Option<f32>,
}

/// A GTFS `block_id` on one service date: trips run by the same vehicle,
/// sorted by first departure. Passengers may stay seated between consecutive
/// trips whose last/first stops coincide (same cluster) in time order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Block {
    /// `<feed>:<block_id>`.
    pub id: String,
    pub service_date: NaiveDate,
    pub trips: Vec<TripIdx>,
}

/// Wing-train coupling kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CouplingKind {
    /// *Flügelung*: a combined train splits at `at_stop`; `a` and `b` run
    /// together before it and separately after it.
    Split,
    /// *Vereinigung*: `a` and `b` run separately before `at_stop` and
    /// together after it.
    Join,
}

/// Split/join link between two trips of the same block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Coupling {
    pub kind: CouplingKind,
    pub at_stop: StopIdx,
    pub a: TripIdx,
    pub b: TripIdx,
}

/// Minimum-change-time policy. Per-cluster overrides break the triangle
/// inequality, which is why footpaths are transitively closed at build time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransferPolicy {
    /// Minimum change time when staying at the very same stop/platform.
    pub same_stop_sec: u32,
    /// Default walking seconds between platforms of one cluster (same level).
    pub same_cluster_sec: u32,
    /// Walking speed used for proximity footpaths (metres per second).
    pub walk_speed_mps: f64,
    /// Radius for clustering co-located stops into one clique (metres).
    pub clique_radius_m: f64,
    /// Radius for proximity footpaths between different clusters (metres; 0 disables).
    pub proximity_radius_m: f64,
    /// Per-cluster minimum change seconds overriding `same_cluster_sec`
    /// (sorted by `ClusterIdx`).
    pub cluster_overrides: Vec<(ClusterIdx, u32)>,
}

impl Default for TransferPolicy {
    fn default() -> Self {
        Self {
            same_stop_sec: 120,
            same_cluster_sec: 300,
            walk_speed_mps: 1.1,
            clique_radius_m: 150.0,
            proximity_radius_m: 0.0,
            cluster_overrides: Vec::new(),
        }
    }
}

impl TransferPolicy {
    /// Minimum change seconds within `cluster` (override or default).
    pub fn cluster_change_sec(&self, cluster: ClusterIdx) -> u32 {
        match self
            .cluster_overrides
            .binary_search_by_key(&cluster, |(c, _)| *c)
        {
            Ok(i) => self
                .cluster_overrides
                .get(i)
                .map_or(self.same_cluster_sec, |(_, s)| *s),
            Err(_) => self.same_cluster_sec,
        }
    }
}
