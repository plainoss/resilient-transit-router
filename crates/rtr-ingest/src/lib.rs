#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]
//! Fuzz-hardened external feed parsers and pre-parse health tracking.
//!
//! - `gtfs` (default): GTFS static zip/dir ingestion + GTFS-RT v2 protobuf
//!   decoding into [`rtr_timetable::Timetable`] and [`rtr_timetable::RtOverlay`].
//! - `http`: conditional-GET HTTP GTFS / GTFS-RT fetcher (rustls only, off by default).
//! - `eu-xml`: compiling stub module (**deferred to Stage 6**).
//! - `openboards`: compiling stub module emitting [`rtr_core::GatedPayload`]
//!   only (**deferred to Stage 6**).

pub mod error;
pub mod health;
pub mod time;

#[cfg(feature = "gtfs")]
pub mod gtfs;
#[cfg(feature = "gtfs")]
pub mod gtfs_rt;

#[cfg(feature = "http")]
pub mod http;

#[cfg(feature = "eu-xml")]
pub mod eu_xml;
#[cfg(feature = "openboards")]
pub mod openboards;

pub use rtr_core;
pub use rtr_timetable;

pub use error::IngestError;
pub use health::{DEFAULT_RT_FREEZE_THRESHOLD_SEC, FeedChangeState, HealthCounters};
pub use time::{
    parse_gtfs_time_sec, parse_tz, parse_yyyymmdd, resolve_gtfs_timestamp, service_day_anchor_utc,
};

#[cfg(feature = "gtfs")]
pub use gtfs::{
    FeedInput, FeedKind, FeedSource, IngestOptions, InterLevelCsvRow, ParseReport,
    ingest_gtfs_feeds, ingest_gtfs_pair_from_dir, is_db_rail_agency, is_rail_route_type,
    load_cluster_epoch, parse_levels_csv, save_cluster_epoch,
};
#[cfg(feature = "gtfs")]
pub use gtfs_rt::{
    FeedEntity, FeedHeader, FeedMessage, StopTimeEvent, StopTimeUpdate, TripDescriptor, TripUpdate,
    decode_gtfs_rt_into_overlay,
};
#[cfg(feature = "http")]
pub use http::{
    DEFAULT_BASE_BACKOFF, DEFAULT_CONNECT_TIMEOUT, DEFAULT_MAX_BYTES, DEFAULT_MAX_RETRIES,
    DEFAULT_REQUEST_TIMEOUT, GtfsRefreshOutcome, HttpCacheState, HttpConditionalFetcher,
    HttpFeedConfig, HttpFetchError, HttpFetchOutcome, HttpGtfsFetcher,
};
