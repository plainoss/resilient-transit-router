#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]
//! Fuzz-hardened external feed parsers and pre-parse health tracking.
//!
//! - `gtfs` (default): GTFS static zip/dir ingestion + GTFS-RT v2 protobuf
//!   decoding into [`rtr_timetable::Timetable`] and [`rtr_timetable::RtOverlay`].
//! - `http`: conditional-GET HTTP GTFS / GTFS-RT fetcher (rustls only, off by default).
//! - `crosswalk`: shared station/IFOPT/EVA crosswalk, tiered stop resolver,
//!   platform normalization, and UTC trip matcher.
//! - `eu-xml`: NeTEx / SIRI-ET / EU XML parsers.
//! - `openboards`: commercial-gated DB OpenBoards poller emitting
//!   [`rtr_core::GatedPayload`] exclusively.

pub mod crosswalk;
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

pub use crosswalk::{
    DEFAULT_MAX_GEO_MATCH_M, HubEntry, StationCrosswalk, StationRef, StopResolveOutcome,
    StopResolveTier, TieredStopResolver, TripEventKind, TripMatch, TripMatchKey, TripMatcher,
    clean_platform_label, ifopt_station_prefix, is_foreign_stop_ref, normalize_eva_ref,
    normalize_ifopt_ref, normalize_platform_base, normalize_station_name, normalize_train_category,
    normalize_train_number, train_category_family,
};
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
    Alert, EntitySelector, FeedEntity, FeedHeader, FeedMessage, GtfsRtDecodeStats,
    MAX_PLAUSIBLE_EARLY_SEC, RawFeedEntity, RawFeedMessage, StopTimeEvent, StopTimeUpdate,
    TimeRange, TranslatedString, Translation, TripDescriptor, TripUpdate,
    decode_gtfs_rt_into_overlay, decode_gtfs_rt_into_overlay_with_license,
    decode_gtfs_rt_into_overlay_with_stats, sanitize_delay,
};
#[cfg(feature = "http")]
pub use http::{
    DEFAULT_BASE_BACKOFF, DEFAULT_CONNECT_TIMEOUT, DEFAULT_MAX_BYTES, DEFAULT_MAX_RETRIES,
    DEFAULT_REQUEST_TIMEOUT, GtfsRefreshOutcome, HttpCacheState, HttpConditionalFetcher,
    HttpFeedConfig, HttpFetchError, HttpFetchOutcome, HttpGtfsFetcher,
};
#[cfg(feature = "openboards")]
pub use openboards::{
    BoardConfiguration, BoardDirection, BoardEntry, BoardResponse,
    DEFAULT_CONNECT_TIMEOUT as OPENBOARDS_DEFAULT_CONNECT_TIMEOUT, DEFAULT_LOOKAHEAD_MIN,
    DEFAULT_LOOKBACK_MIN, DEFAULT_MAX_BURST, DEFAULT_MAX_BYTES as OPENBOARDS_DEFAULT_MAX_BYTES,
    DEFAULT_MAX_REQ_PER_MIN, DEFAULT_OPENBOARDS_BASE_URL,
    DEFAULT_REQUEST_TIMEOUT as OPENBOARDS_DEFAULT_REQUEST_TIMEOUT, HARD_CAP_BURST,
    HARD_CAP_REQ_PER_MIN, MAX_ENTRIES_PER_TRANSPORT_TYPE, NormalizedBoardEvent, OpenBoardsApiKey,
    OpenBoardsClient, OpenBoardsClientId, OpenBoardsConfig, OpenBoardsDecodeStats, OpenBoardsError,
    OpenBoardsFetchResult, OpenBoardsMetricsSnapshot, OpenBoardsOverlayResult, OpenBoardsRecord,
    TimeType, TransportGroup, canonical_board_sha256, decode_openboards_into_overlay,
    wrap_openboards_record,
};
