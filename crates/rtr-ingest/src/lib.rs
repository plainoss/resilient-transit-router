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
#[cfg(feature = "gtfs")]
pub mod horizon;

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

#[cfg(feature = "eu-xml")]
pub use eu_xml::SiriEtAdapter;
#[cfg(feature = "gtfs")]
pub use gtfs::{
    FeedInput, FeedKind, FeedSource, IngestOptions, InterLevelCsvRow, ParseReport,
    ingest_gtfs_feeds, ingest_gtfs_pair_from_dir, is_db_rail_agency, is_rail_route_type,
    load_cluster_epoch, parse_levels_csv, save_cluster_epoch,
};
#[cfg(feature = "gtfs")]
pub use gtfs_rt::{
    Alert, EntitySelector, FeedEntity, FeedHeader, FeedMessage, GtfsRtAdapter, GtfsRtDecodeStats,
    MAX_PLAUSIBLE_EARLY_SEC, RawFeedEntity, RawFeedMessage, StopTimeEvent, StopTimeUpdate,
    TimeRange, TranslatedString, Translation, TripDescriptor, TripUpdate,
    decode_gtfs_rt_into_overlay, decode_gtfs_rt_into_overlay_with_license,
    decode_gtfs_rt_into_overlay_with_stats, sanitize_delay,
};
#[cfg(feature = "gtfs")]
pub use horizon::{DEFAULT_MAX_HORIZON_SPAN_DAYS, HorizonOptions, TemplateHorizon};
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
    HARD_CAP_REQ_PER_MIN, MAX_ENTRIES_PER_TRANSPORT_TYPE, MAX_LOOKAHEAD_MIN, NormalizedBoardEvent,
    OpenBoardsAdapter, OpenBoardsApiKey, OpenBoardsClient, OpenBoardsClientId, OpenBoardsConfig,
    OpenBoardsDecodeStats, OpenBoardsError, OpenBoardsFetchResult, OpenBoardsMetricsSnapshot,
    OpenBoardsOverlayResult, OpenBoardsRecord, TimeType, TransportGroup, canonical_board_sha256,
    decode_openboards_into_overlay, wrap_openboards_record,
};

/// License-preserving wrapper around a decoded [`rtr_timetable::RtOverlay`].
///
/// Enforces strict separation between open-licensed feeds (`OpenPayload`) and
/// commercial-restricted feeds (`GatedPayload`, e.g. DB `open-boards/v1`).
#[derive(Debug, Clone)]
pub enum LicensedRtOverlay {
    Open(rtr_core::OpenPayload<rtr_timetable::RtOverlay>),
    Gated(rtr_core::GatedPayload<rtr_timetable::RtOverlay>),
}

impl LicensedRtOverlay {
    #[inline]
    pub const fn is_commercial_gated(&self) -> bool {
        matches!(self, Self::Gated(_))
    }

    #[inline]
    pub const fn license_tag(&self) -> &'static str {
        match self {
            Self::Open(payload) => payload.license().as_tag(),
            Self::Gated(payload) => payload.license_tag(),
        }
    }

    #[inline]
    pub const fn overlay(&self) -> &rtr_timetable::RtOverlay {
        match self {
            Self::Open(payload) => payload.inner(),
            Self::Gated(payload) => payload.inner(),
        }
    }

    /// Unwraps an open payload, rejecting `commercial_gated` overlays with
    /// [`rtr_core::RtrError::InvalidLicense`].
    pub fn into_open(
        self,
    ) -> Result<rtr_core::OpenPayload<rtr_timetable::RtOverlay>, rtr_core::RtrError> {
        match self {
            Self::Open(payload) => Ok(payload),
            Self::Gated(_) => Err(rtr_core::RtrError::InvalidLicense {
                tag: rtr_core::COMMERCIAL_GATED_TAG.to_string(),
                reason: "commercial_gated overlay cannot be unwrapped as OpenPayload".to_string(),
            }),
        }
    }
}

/// Unified live realtime / board decoder adapter across `open-boards/v1`
/// (`GatedPayload`, `commercial_gated`), `has-a.name` SIRI-ET (`OpenPayload`,
/// `CcBy4`), and `realtime.gtfs.de` (`OpenPayload`, `CcBySa4`).
pub trait LiveRtAdapter {
    fn feed_id(&self) -> &str;
    fn is_commercial_gated(&self) -> bool;
    fn license_tag(&self) -> &'static str;

    #[allow(clippy::too_many_arguments)]
    fn decode_bytes_into_overlay(
        &self,
        bytes: &[u8],
        fetched_ts: rtr_core::EpochSec,
        tt: &rtr_timetable::Timetable,
        crosswalk: &mut StationCrosswalk,
        resolver: &TieredStopResolver,
        matcher: &TripMatcher,
        health: &mut HealthCounters,
        generation: u64,
    ) -> Result<LicensedRtOverlay, IngestError>;
}
