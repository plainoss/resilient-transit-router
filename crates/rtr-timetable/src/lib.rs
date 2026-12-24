#![forbid(unsafe_code)]
//! Immutable timetable, [`RtOverlay`], stable epoch-versioned stop cliques,
//! explicit inter-level edges, [`TransferPolicy`], block/split-join metadata,
//! station search, and optional compact wire delta codec (`feature = "wire"`).
//!
//! # Immutable-load contract
//!
//! `rtr-timetable` loads timetables into **owned** safe-Rust memory (`Vec`s
//! indexed by dense `u32` newtypes). `memmap2` is intentionally not used:
//! owned loads eliminate any possibility of UB from truncated/mutated files
//! and keep `rtr-timetable` 100% `#![forbid(unsafe_code)]`. Real-time updates
//! live in a separate [`RtOverlay`] so callers swap `Arc<RtOverlay>` per tick
//! without duplicating the `Arc<Timetable>`.

pub mod builder;
pub mod idx;
pub mod model;
pub mod rt_overlay;
pub mod station_search;
pub mod timetable;
#[cfg(feature = "wire")]
pub mod wire;

pub use rtr_core;

pub use builder::{
    RawCoupling, RawInterLevelEdge, RawLine, RawStop, RawTransfer, RawTrip, TimetableBuilder,
    TimetableError, haversine_m,
};
pub use idx::{BlockIdx, ClusterIdx, FeedIdx, LineIdx, RouteIdx, StopIdx, TripIdx, TzIdx};
pub use model::{
    Block, Cluster, Coupling, CouplingKind, FeedInfo, Footpath, FootpathKind, InterLevelEdge, Line,
    LocationKind, Route, Stop, StopTime, TransferPolicy, Trip,
};
pub use rt_overlay::{
    AddedTrip, AddedTripSignature, CancelStickiness, FeedRtMeta, OverrideProvenance,
    PRIMARY_CANCEL_STICKY_SEC, RtOverlay, StopEventRt, StopProvenance, StopWinner, TripRt,
    choose_stop_winner_with_policy, merge_open_rt_overlays, merge_rt_overlays,
};
pub use timetable::{BuildReport, RouteStop, Timetable};
