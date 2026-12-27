//! Commercial-gated DB OpenBoards v1 poller and decoder.
//!
//! # License invariant
//! Every decoded response, batch, fetch result, and overlay returned by this
//! module is wrapped **exclusively** in [`GatedPayload<T>`] — never
//! [`rtr_core::OpenPayload<T>`] and never an unwrapped [`RtOverlay`].
//! All emitted [`FeedRtMeta`] and [`StopProvenance`] entries stamp
//! `license_tag = Some("commercial_gated")`.
//!
//! # Operational guards (from Phase 0 live probes & design review)
//! - `boardConfigurations: ["DIRECT"]` strictly sends **1 EVA per POST**
//!   (multi-hub `DIRECT` returns HTTP 400). Multi-hub batching uses `["NONE"]`
//!   only for single-level Tier-2 hubs.
//! - `maxEntriesPerTransportType` is hard-capped at `50`; saturation on any
//!   `transport.type` (`>= 50` entries) triggers truncation counters and
//!   optional LD vs REG/CITY split retries.
//! - Token bucket (`<= 55 rpm`, default `40 rpm`), burst (`<= 10`, default `5`),
//!   `x-ratelimit-remaining` awareness, `429 Retry-After` (`1..=120 s`), and
//!   circuit breaker (`401`/`403` -> `15 min` open + single ERROR; 5 consecutive
//!   `5xx`/timeouts -> `60..=300 s` exponential backoff).
//! - Manual `flate2::read::GzDecoder` with streaming hard cap (no `reqwest`
//!   `gzip` feature).
//! - Zero secret leakage (`OpenBoardsApiKey` / `OpenBoardsClientId` redact in
//!   `Debug`).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;
use std::io::Read;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::{DateTime, NaiveDate, TimeZone, Utc};
use flate2::read::GzDecoder;
use reqwest::header::{
    ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue,
    RETRY_AFTER, USER_AGENT,
};
use reqwest::redirect::Policy as RedirectPolicy;
use reqwest::{Client, StatusCode};
use rtr_core::{
    COMMERCIAL_GATED_TAG, EpochSec, FeedId, GatedPayload, RealtimeState, SchedEpoch, StopId, TripId,
};
use rtr_timetable::{
    AddedTrip, AddedTripSignature, ClusterIdx, FeedRtMeta, RtOverlay, StopEventRt, StopIdx,
    StopProvenance, StopTime, Timetable, TripIdx, TripRt,
    rt_overlay::{RtCouplingHint, RtCouplingKind},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use url::{Host, Url};

use crate::crosswalk::{
    DEFAULT_TRIP_MATCH_TOLERANCE_SEC, StationCrosswalk, StopResolveOutcome, TieredStopResolver,
    TripEventKind, TripMatchKey, TripMatcher, clean_platform_label, infer_category_from_line_name,
    normalize_eva_ref, normalize_ifopt_ref, normalize_platform_base, normalize_train_category,
    normalize_train_number, train_category_family,
};
use crate::error::IngestError;
use crate::health::HealthCounters;
use crate::{LicensedRtOverlay, LiveRtAdapter};

/// Default DB OpenBoards v1 base URL.
pub const DEFAULT_OPENBOARDS_BASE_URL: &str =
    "https://apis.deutschebahn.com/db-api-marketplace/apis/open-boards/v1";
/// Default sustained request budget (requests per minute).
pub const DEFAULT_MAX_REQ_PER_MIN: u32 = 40;
/// Hard cap on sustained request budget (requests per minute).
pub const HARD_CAP_REQ_PER_MIN: u32 = 55;
/// Default token-bucket burst capacity.
pub const DEFAULT_MAX_BURST: u32 = 5;
/// Hard cap on token-bucket burst capacity.
pub const HARD_CAP_BURST: u32 = 10;
/// Default TCP/TLS connect timeout.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// Default per-request timeout.
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
/// Default hard maximum response body size (both wire and decompressed, `8 MiB`).
pub const DEFAULT_MAX_BYTES: usize = 8 * 1024 * 1024;
/// Default lookback before `now` for `timeWindow.timeStart` (minutes).
pub const DEFAULT_LOOKBACK_MIN: u32 = 5;
/// Default lookahead after `now` for `timeWindow.timeEnd` (minutes).
pub const DEFAULT_LOOKAHEAD_MIN: u32 = 45;
/// Hard cap on `timeWindow.timeEnd` lookahead after `now` (minutes).
/// Live-probed DB OpenBoards v1 accepts 3–4h windows in a single POST.
pub const MAX_LOOKAHEAD_MIN: u32 = 240;
/// Per-transport-type effective lookahead (minutes) used when splitting a
/// saturated OpenBoards board response. Long-distance trains keep the full
/// configured window (e.g. `180m`), while high-frequency regional/urban rail
/// focuses splits on the near-term actionable window instead of wasting split
/// budget on far-future S-Bahn departures.
pub fn adaptive_split_lookahead_min(transport_type: &str, configured_lookahead_min: u32) -> u32 {
    let clamped = configured_lookahead_min.clamp(1, MAX_LOOKAHEAD_MIN);
    match transport_type {
        "HIGH_SPEED_TRAIN" | "INTERCITY_TRAIN" => clamped,
        // Regional rail (RE/RB/MEX) fits comfortably inside two 60m halves even
        // at mega-hubs like Stuttgart Hbf (e.g. 20 + 16 entries vs 50 cap),
        // catching cancellations/delays 60–120m out without extra split calls.
        "REGIONAL_TRAIN" => clamped.min(120),
        "CITY_TRAIN" | "SUBURBAN_TRAIN" | "METRO" | "TRAM" | "BUS" => clamped.min(45),
        _ => clamped,
    }
}

/// Split priority rank: lower values receive split budget first so urban rail
/// never starves long-distance trains when `max_splits` is tight.
fn split_priority(transport_type: &str) -> u8 {
    match transport_type {
        "HIGH_SPEED_TRAIN" => 0,
        "INTERCITY_TRAIN" => 1,
        "REGIONAL_TRAIN" => 2,
        "CITY_TRAIN" | "SUBURBAN_TRAIN" => 3,
        "METRO" | "TRAM" | "BUS" => 4,
        _ => 5,
    }
}

/// Default maximum recursive time-window split depth for saturated transport types
/// (`depth 1` -> ~25m halves, `depth 2` -> ~12–13m quarters).
pub const DEFAULT_MAX_SPLIT_DEPTH: u8 = 2;
/// Default hard cap on extra split POST requests per board direction so
/// saturated hubs (e.g. `CITY_TRAIN` at Berlin Ostkreuz / München Hbf) never
/// trigger HTTP 429s.
pub const DEFAULT_MAX_SPLIT_REQUESTS_PER_BOARD: u32 = 4;
/// Minimum sub-window width (seconds) below which splitting stops.
const MIN_SPLIT_WINDOW_SEC: i64 = 10 * 60;
/// Minimum `x-ratelimit-remaining` headroom required before issuing optional
/// truncation-split requests.
const MIN_RATELIMIT_HEADROOM_FOR_SPLIT: u64 = 2;
/// DB OpenBoards API hard max for `maxEntriesPerTransportType`.
pub const MAX_ENTRIES_PER_TRANSPORT_TYPE: u32 = 50;

const MIN_RETRY_AFTER_SEC: u64 = 1;
const MAX_RETRY_AFTER_SEC: u64 = 120;
const AUTH_CIRCUIT_OPEN_DURATION: Duration = Duration::from_secs(15 * 60);
const SERVER_ERROR_THRESHOLD: u32 = 5;
const SERVER_BACKOFF_BASE_SEC: u64 = 60;
const SERVER_BACKOFF_MAX_SEC: u64 = 300;
const MAX_PLAUSIBLE_EARLY_SEC: i32 = -900;
const GZIP_MAGIC: &[u8; 2] = &[0x1f, 0x8b];
const GZIP_READ_CHUNK_BYTES: usize = 16 * 1024;

const HEADER_DB_API_KEY: HeaderName = HeaderName::from_static("db-api-key");
const HEADER_DB_CLIENT_ID: HeaderName = HeaderName::from_static("db-client-id");
const HEADER_RATELIMIT_REMAINING: HeaderName = HeaderName::from_static("x-ratelimit-remaining");

/// Opaque OpenBoards record placeholder (kept compatible with earlier stub).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenBoardsRecord {
    pub station_eva: String,
    pub payload_json: String,
}

/// Wraps a raw OpenBoards record exclusively in a [`GatedPayload`].
pub fn wrap_openboards_record(record: OpenBoardsRecord) -> GatedPayload<OpenBoardsRecord> {
    GatedPayload::new_commercial_gated(record)
}

/// Secret-redacting wrapper for `DB-Api-Key`.
#[derive(Clone, PartialEq, Eq)]
pub struct OpenBoardsApiKey(String);

impl OpenBoardsApiKey {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    pub(crate) fn expose(&self) -> &str {
        self.0.trim()
    }
}

impl fmt::Debug for OpenBoardsApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("OpenBoardsApiKey(<redacted>)")
    }
}

/// Secret-redacting wrapper for `DB-Client-Id`.
#[derive(Clone, PartialEq, Eq)]
pub struct OpenBoardsClientId(String);

impl OpenBoardsClientId {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    pub(crate) fn expose(&self) -> &str {
        self.0.trim()
    }
}

impl fmt::Debug for OpenBoardsClientId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("OpenBoardsClientId(<redacted>)")
    }
}

/// Configuration for [`OpenBoardsClient`].
#[derive(Debug, Clone)]
pub struct OpenBoardsConfig {
    pub base_url: String,
    pub api_key: OpenBoardsApiKey,
    pub client_id: OpenBoardsClientId,
    /// Sustained rate limit (clamped to `1..=55`).
    pub max_req_per_min: u32,
    /// Burst capacity (clamped to `1..=10`).
    pub max_burst: u32,
    pub connect_timeout: Duration,
    pub request_timeout: Duration,
    pub max_bytes: usize,
    pub lookback_min: u32,
    pub lookahead_min: u32,
    /// Max recursive time-window split depth for saturated transport types (`0..=2`).
    pub max_split_depth: u8,
    /// Hard cap on extra split requests issued per board direction (`0` disables splitting).
    pub max_split_requests_per_board: u32,
    /// Test-only allowance for plaintext `http://` loopback targets.
    pub allow_http_loopback: bool,
    pub user_agent: String,
}

impl OpenBoardsConfig {
    pub fn new(api_key: OpenBoardsApiKey, client_id: OpenBoardsClientId) -> Self {
        Self {
            base_url: DEFAULT_OPENBOARDS_BASE_URL.to_string(),
            api_key,
            client_id,
            max_req_per_min: DEFAULT_MAX_REQ_PER_MIN,
            max_burst: DEFAULT_MAX_BURST,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            max_bytes: DEFAULT_MAX_BYTES,
            lookback_min: DEFAULT_LOOKBACK_MIN,
            lookahead_min: DEFAULT_LOOKAHEAD_MIN,
            max_split_depth: DEFAULT_MAX_SPLIT_DEPTH,
            max_split_requests_per_board: DEFAULT_MAX_SPLIT_REQUESTS_PER_BOARD,
            allow_http_loopback: false,
            user_agent: "resilient-transit-router/0.2 (openboards)".to_string(),
        }
    }

    pub fn validate(&self) -> Result<(), OpenBoardsError> {
        if self.api_key.expose().is_empty() {
            return Err(OpenBoardsError::InvalidConfig(
                "DB-Api-Key must not be empty".to_string(),
            ));
        }
        if self.client_id.expose().is_empty() {
            return Err(OpenBoardsError::InvalidConfig(
                "DB-Client-Id must not be empty".to_string(),
            ));
        }
        if self.max_bytes == 0 {
            return Err(OpenBoardsError::InvalidConfig(
                "max_bytes must be > 0".to_string(),
            ));
        }
        let parsed = Url::parse(self.base_url.trim())
            .map_err(|e| OpenBoardsError::InvalidConfig(format!("invalid base_url: {e}")))?;
        ensure_url_allowed(&parsed, self.allow_http_loopback)?;
        Ok(())
    }
}

/// Errors returned by [`OpenBoardsClient`].
#[derive(Debug, Error)]
pub enum OpenBoardsError {
    #[error("invalid OpenBoards config: {0}")]
    InvalidConfig(String),

    #[error("insecure non-loopback HTTP URL rejected: {0}")]
    InsecureUrl(String),

    #[error("failed to build OpenBoards HTTP client: {0}")]
    ClientBuild(String),

    #[error("OpenBoards circuit breaker open; retry after {retry_after:?}")]
    CircuitOpen { retry_after: Duration },

    #[error("OpenBoards rate limited (429); retry after {retry_after:?}")]
    RateLimited { retry_after: Duration },

    #[error("OpenBoards authentication rejected (HTTP {status})")]
    Unauthorized { status: u16 },

    #[error("unexpected OpenBoards HTTP status {status}")]
    HttpStatus { status: u16 },

    #[error("OpenBoards request failed: {0}")]
    Request(String),

    #[error("OpenBoards response exceeded hard limit of {max_bytes} bytes")]
    TooLarge { max_bytes: usize },

    #[error("OpenBoards gzip decompression failed: {0}")]
    Decompress(String),

    #[error("OpenBoards JSON decode failed: {0}")]
    Json(String),
}

/// Board endpoint direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BoardDirection {
    Departure,
    Arrival,
}

/// Allowed `stopPlaceOrStation.boardConfigurations` values verified in Phase 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum BoardConfiguration {
    None,
    Direct,
    Walk,
    LongWalk,
}

/// Transport type split groups for retrying saturated hubs (`>= 50` entries).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransportGroup {
    All,
    LongDistance,
    RegionalAndCity,
}

impl TransportGroup {
    pub const fn transport_types(self) -> Option<&'static [&'static str]> {
        match self {
            Self::All => None,
            Self::LongDistance => Some(&[
                "HIGH_SPEED_TRAIN",
                "INTERCITY_TRAIN",
                "INTER_REGIONAL_TRAIN",
            ]),
            Self::RegionalAndCity => Some(&["REGIONAL_TRAIN", "CITY_TRAIN"]),
        }
    }
}

/// Forecast precision rank (`REAL > PREVIEW > SCHEDULE > Unknown`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TimeType {
    Real,
    Preview,
    Schedule,
    Unknown(String),
}

impl TimeType {
    pub const fn rank(&self) -> u8 {
        match self {
            Self::Real => 3,
            Self::Preview => 2,
            Self::Schedule => 1,
            Self::Unknown(_) => 0,
        }
    }

    pub fn from_raw(raw: Option<&str>) -> Self {
        let Some(s) = raw else {
            return Self::Unknown(String::new());
        };
        match s.trim().to_ascii_uppercase().as_str() {
            "REAL" => Self::Real,
            "PREVIEW" => Self::Preview,
            "SCHEDULE" => Self::Schedule,
            other => Self::Unknown(other.to_string()),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::Real => "REAL",
            Self::Preview => "PREVIEW",
            Self::Schedule => "SCHEDULE",
            Self::Unknown(s) => s.as_str(),
        }
    }
}

// --- Serde DTOs matching live OpenBoards v1 JSON schema (#5/#7/#10) ---------

/// Platform field supporting both plain strings and `{ name, ifopt }` objects.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum PlatformField {
    Name(String),
    Object {
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        ifopt: Option<String>,
    },
}

impl PlatformField {
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::Name(s) => Some(s.as_str()),
            Self::Object { name, .. } => name.as_deref(),
        }
    }

    pub fn ifopt(&self) -> Option<&str> {
        match self {
            Self::Name(_) => None,
            Self::Object { ifopt, .. } => ifopt.as_deref(),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct BoardMeta {
    #[serde(default, rename = "consideredStopPlaces")]
    pub considered_stop_places: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct StopPlaceRef {
    #[serde(default, rename = "evaNumber")]
    pub eva_number: Option<String>,
    #[serde(default)]
    pub cancelled: bool,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct LineInfo {
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct DirectionInfo {
    #[serde(default, rename = "stopPlaces")]
    pub stop_places: Vec<StopPlaceRef>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct TransportInfo {
    #[serde(default, rename = "administrationId")]
    pub administration_id: Option<String>,
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default, rename = "categoryInternal")]
    pub category_internal: Option<String>,
    #[serde(default)]
    pub dfid: Option<String>,
    #[serde(default)]
    pub dtid: Option<String>,
    #[serde(default, rename = "journeyDescription")]
    pub journey_description: Option<String>,
    #[serde(default, rename = "journeyNumber")]
    pub journey_number: Option<i64>,
    #[serde(default, rename = "operationalJourneyNumber")]
    pub operational_journey_number: Option<String>,
    #[serde(default)]
    pub line: Option<LineInfo>,
    #[serde(default, rename = "type")]
    pub transport_type: Option<String>,
    #[serde(default)]
    pub direction: Option<DirectionInfo>,
    #[serde(default)]
    pub via: Vec<StopPlaceRef>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct JourneyInfo {
    #[serde(default, rename = "type")]
    pub journey_type: Option<String>,
    #[serde(default, rename = "journeyCancelled")]
    pub journey_cancelled: bool,
    #[serde(default, rename = "scheduledStartTime")]
    pub scheduled_start_time: Option<String>,
    #[serde(default, rename = "headerAdministrationId")]
    pub header_administration_id: Option<String>,
    #[serde(default, rename = "headerJourneyNumber")]
    pub header_journey_number: Option<i64>,
    #[serde(default)]
    pub origin: Option<StopPlaceRef>,
    #[serde(default)]
    pub destination: Option<StopPlaceRef>,
    #[serde(default, rename = "transportAtStart")]
    pub transport_at_start: Option<TransportInfo>,
}

/// Nested coupling / replacement entry (`travelsWith` / `continuationFor` / `replacementFor` / `replacedBy`).
/// Handles live casing quirk where nested entries use uppercase `journeyID`.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct CoupledJourney {
    #[serde(default, rename = "journeyID", alias = "journeyId")]
    pub journey_id: Option<String>,
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default, rename = "journeyDescription")]
    pub journey_description: Option<String>,
    #[serde(default, rename = "journeyNumber")]
    pub journey_number: Option<i64>,
    #[serde(default, rename = "operationalJourneyNumber")]
    pub operational_journey_number: Option<String>,
    #[serde(default)]
    pub line: Option<LineInfo>,
    #[serde(default)]
    pub destination: Option<StopPlaceRef>,
    #[serde(default)]
    pub origin: Option<StopPlaceRef>,
    #[serde(default, rename = "separationAt")]
    pub separation_at: Option<StopPlaceRef>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct BoardEntry {
    #[serde(default, rename = "departureId")]
    pub departure_id: Option<String>,
    #[serde(default, rename = "arrivalId")]
    pub arrival_id: Option<String>,
    /// Top-level EVA of this event (may differ from requested hub under `DIRECT`).
    /// Entries missing `evaNumber` are dropped & counted — never defaulted to `batch[0]`.
    #[serde(default, rename = "evaNumber")]
    pub eva_number: Option<String>,
    #[serde(default, rename = "journeyId", alias = "journeyID")]
    pub journey_id: Option<String>,
    /// Double-`l` stop-level cancellation flag.
    #[serde(default)]
    pub cancelled: bool,
    #[serde(default)]
    pub time: Option<String>,
    #[serde(default, rename = "timeSchedule")]
    pub time_schedule: Option<String>,
    #[serde(default, rename = "timeType")]
    pub time_type: Option<String>,
    #[serde(default)]
    pub platform: Option<PlatformField>,
    #[serde(default, rename = "platformSchedule")]
    pub platform_schedule: Option<PlatformField>,
    #[serde(default, rename = "journeyInfo")]
    pub journey_info: Option<JourneyInfo>,
    #[serde(default)]
    pub transport: Option<TransportInfo>,
    #[serde(default)]
    pub messages: Vec<i64>,
    #[serde(default, rename = "travelsWith")]
    pub travels_with: Vec<CoupledJourney>,
    #[serde(default, rename = "continuationFor")]
    pub continuation_for: Vec<CoupledJourney>,
    #[serde(default, rename = "replacementFor")]
    pub replacement_for: Vec<CoupledJourney>,
    #[serde(default, rename = "replacedBy")]
    pub replaced_by: Vec<CoupledJourney>,
    #[serde(default, rename = "vehicleSequenceAvailable")]
    pub vehicle_sequence_available: bool,
    #[serde(default)]
    pub additional: bool,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct LocalizedText {
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct MessageItem {
    #[serde(default)]
    pub code: Option<String>,
    #[serde(default, rename = "messageID")]
    pub message_id: Option<i64>,
    #[serde(default)]
    pub descriptions: Vec<LocalizedText>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct LocalizedName {
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct StationMeta {
    #[serde(default)]
    pub stada: Option<String>,
    #[serde(default, rename = "localizedNames")]
    pub localized_names: Vec<LocalizedName>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct StopPlaceMeta {
    #[serde(default, rename = "evaNumber")]
    pub eva_number: Option<String>,
    #[serde(default)]
    pub ifopt: Option<String>,
    #[serde(default)]
    pub stada: Option<String>,
    #[serde(default, rename = "localizedNames")]
    pub localized_names: Vec<LocalizedName>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct AdministrationMeta {
    #[serde(default, rename = "administrationId")]
    pub administration_id: Option<String>,
    #[serde(default, rename = "operatorCode")]
    pub operator_code: Option<String>,
    #[serde(default, rename = "operatorName")]
    pub operator_name: Option<String>,
}

/// Top-level DB OpenBoards v1 response (`departures` or `arrivals`).
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct BoardResponse {
    #[serde(default)]
    pub meta: Option<BoardMeta>,
    #[serde(default)]
    pub departures: Vec<BoardEntry>,
    #[serde(default)]
    pub arrivals: Vec<BoardEntry>,
    /// Keyed by category (`attributes`, `disruptions`, `notes`, `risCauseCodes`,
    /// `risQualityDeviations`).
    #[serde(default)]
    pub messages: BTreeMap<String, Vec<MessageItem>>,
    #[serde(default)]
    pub stations: Vec<StationMeta>,
    #[serde(default, rename = "stopPlaces")]
    pub stop_places: Vec<StopPlaceMeta>,
    #[serde(default)]
    pub administrations: Vec<AdministrationMeta>,
}

impl BoardResponse {
    /// Counts returned entries per `transport.type` for the given `direction`.
    pub fn transport_type_counts(&self, direction: BoardDirection) -> BTreeMap<String, usize> {
        let items = match direction {
            BoardDirection::Departure => &self.departures,
            BoardDirection::Arrival => &self.arrivals,
        };
        let mut counts = BTreeMap::new();
        for item in items {
            let ttype = item
                .transport
                .as_ref()
                .and_then(|t| t.transport_type.as_deref())
                .unwrap_or("UNKNOWN");
            *counts.entry(ttype.to_string()).or_insert(0usize) += 1;
        }
        counts
    }

    /// Returns transport types that hit or exceeded `MAX_ENTRIES_PER_TRANSPORT_TYPE` (`50`).
    pub fn truncated_transport_types(&self, direction: BoardDirection) -> Vec<String> {
        self.transport_type_counts(direction)
            .into_iter()
            .filter(|&(_, n)| n >= MAX_ENTRIES_PER_TRANSPORT_TYPE as usize)
            .map(|(k, _)| k)
            .collect()
    }
}

/// Result of one OpenBoards HTTP fetch (always wrapped in [`GatedPayload`]).
#[derive(Debug, Clone)]
pub struct OpenBoardsFetchResult {
    pub direction: BoardDirection,
    pub requested_evas: Vec<String>,
    pub board_config: BoardConfiguration,
    pub response: BoardResponse,
    pub raw_sha256: String,
    pub truncated_types: Vec<String>,
    pub elapsed: Duration,
}

impl OpenBoardsFetchResult {
    pub fn is_truncated(&self) -> bool {
        !self.truncated_types.is_empty()
    }
}

/// Snapshot of client-side telemetry counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OpenBoardsMetricsSnapshot {
    pub requests_total: u64,
    pub errors_total: u64,
    pub rate_limited_429_total: u64,
    pub auth_errors_total: u64,
    pub truncations_total: u64,
    pub circuit_open: bool,
}

#[derive(Debug, Default)]
struct ClientMetrics {
    requests_total: AtomicU64,
    errors_total: AtomicU64,
    rate_limited_429_total: AtomicU64,
    auth_errors_total: AtomicU64,
    truncations_total: AtomicU64,
    circuit_open: AtomicBool,
}

struct RateState {
    tokens: f64,
    max_burst: f64,
    refill_per_sec: f64,
    last_refill: Instant,
    last_ratelimit_remaining: Option<u64>,
    pause_until: Option<Instant>,
    circuit_open_until: Option<Instant>,
    consecutive_server_errors: u32,
    auth_error_logged: bool,
}

impl RateState {
    fn new(max_req_per_min: u32, max_burst: u32) -> Self {
        let rpm = max_req_per_min.clamp(1, HARD_CAP_REQ_PER_MIN);
        let burst = max_burst.clamp(1, HARD_CAP_BURST) as f64;
        Self {
            tokens: burst,
            max_burst: burst,
            refill_per_sec: (rpm as f64) / 60.0,
            last_refill: Instant::now(),
            last_ratelimit_remaining: None,
            pause_until: None,
            circuit_open_until: None,
            consecutive_server_errors: 0,
            auth_error_logged: false,
        }
    }

    fn refill(&mut self, now: Instant) {
        let elapsed = now
            .saturating_duration_since(self.last_refill)
            .as_secs_f64();
        self.last_refill = now;
        self.tokens = (self.tokens + elapsed * self.refill_per_sec).min(self.max_burst);
    }

    fn check_circuit(&mut self, now: Instant) -> Option<Duration> {
        if let Some(until) = self.circuit_open_until {
            if now < until {
                return Some(until.saturating_duration_since(now));
            }
            self.circuit_open_until = None;
            self.auth_error_logged = false;
        }
        None
    }

    fn reserve_delay(&mut self, now: Instant) -> Duration {
        self.refill(now);
        let mut wait = Duration::ZERO;
        if let Some(pause) = self.pause_until
            && pause > now
        {
            wait = wait.max(pause.saturating_duration_since(now));
        }
        if self.tokens >= 1.0 {
            self.tokens -= 1.0;
        } else {
            let needed = 1.0 - self.tokens;
            let token_wait = Duration::from_secs_f64((needed / self.refill_per_sec).max(0.0));
            self.tokens = 0.0;
            wait = wait.max(token_wait);
        }
        wait
    }

    fn note_success(&mut self) {
        self.consecutive_server_errors = 0;
        self.auth_error_logged = false;
        self.circuit_open_until = None;
    }

    fn note_ratelimit_remaining(&mut self, remaining: u64, now: Instant) {
        self.last_ratelimit_remaining = Some(remaining);
        if remaining == 0 {
            let min_pause_sec = (1.0 / self.refill_per_sec).ceil().max(1.0) as u64;
            let until = now + Duration::from_secs(min_pause_sec);
            self.pause_until = Some(self.pause_until.map_or(until, |p| p.max(until)));
            self.tokens = 0.0;
        }
    }

    fn can_afford_optional_split(&mut self, now: Instant) -> bool {
        if self.check_circuit(now).is_some() {
            return false;
        }
        if self.pause_until.is_some_and(|p| p > now) {
            return false;
        }
        if self
            .last_ratelimit_remaining
            .is_some_and(|r| r <= MIN_RATELIMIT_HEADROOM_FOR_SPLIT)
        {
            return false;
        }
        self.refill(now);
        self.tokens >= 1.0
    }

    fn note_429(&mut self, retry_after: Duration, now: Instant) {
        let until = now + retry_after;
        self.pause_until = Some(self.pause_until.map_or(until, |p| p.max(until)));
        self.tokens = 0.0;
    }

    /// Opens the circuit breaker for `15 min` immediately on `401`/`403`.
    /// Returns `true` on the first open transition (so callers emit a single ERROR log).
    fn note_auth_error(&mut self, now: Instant) -> bool {
        self.circuit_open_until = Some(now + AUTH_CIRCUIT_OPEN_DURATION);
        if self.auth_error_logged {
            false
        } else {
            self.auth_error_logged = true;
            true
        }
    }

    fn note_server_error(&mut self, now: Instant) -> Option<Duration> {
        self.consecutive_server_errors = self.consecutive_server_errors.saturating_add(1);
        if self.consecutive_server_errors >= SERVER_ERROR_THRESHOLD {
            let exp = self
                .consecutive_server_errors
                .saturating_sub(SERVER_ERROR_THRESHOLD)
                .min(4);
            let secs = SERVER_BACKOFF_BASE_SEC
                .saturating_mul(1u64 << exp)
                .min(SERVER_BACKOFF_MAX_SEC);
            let dur = Duration::from_secs(secs);
            self.circuit_open_until = Some(now + dur);
            Some(dur)
        } else {
            None
        }
    }
}

/// Async DB OpenBoards v1 HTTP client enforcing token-bucket rate limiting,
/// circuit breaking, `DIRECT` single-hub rule, manual gzip decompression, and
/// exclusive [`GatedPayload`] outputs.
#[derive(Clone)]
pub struct OpenBoardsClient {
    http: Client,
    cfg: Arc<OpenBoardsConfig>,
    rate: Arc<Mutex<RateState>>,
    metrics: Arc<ClientMetrics>,
}

impl fmt::Debug for OpenBoardsClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenBoardsClient")
            .field("cfg", &self.cfg)
            .field("metrics", &self.metrics_snapshot())
            .finish()
    }
}

impl OpenBoardsClient {
    pub fn new(cfg: OpenBoardsConfig) -> Result<Self, OpenBoardsError> {
        cfg.validate()?;
        let base_parsed = Url::parse(cfg.base_url.trim())
            .map_err(|e| OpenBoardsError::InvalidConfig(format!("invalid base_url: {e}")))?;
        let pinned_origin = (
            base_parsed.scheme().to_ascii_lowercase(),
            base_parsed.host_str().map(str::to_ascii_lowercase),
            base_parsed.port_or_known_default(),
        );
        // Pin redirects strictly to the exact origin of base_url so custom
        // DB-Api-Key / DB-Client-Id headers can never leak cross-origin.
        let redirect_policy = RedirectPolicy::custom(move |attempt| {
            if attempt.previous().len() >= 3 {
                return attempt.error(OpenBoardsError::Request("too many redirects".to_string()));
            }
            let next = attempt.url();
            let next_origin = (
                next.scheme().to_ascii_lowercase(),
                next.host_str().map(str::to_ascii_lowercase),
                next.port_or_known_default(),
            );
            if next_origin != pinned_origin {
                let bad_url = next.to_string();
                return attempt.error(OpenBoardsError::InsecureUrl(format!(
                    "cross-origin redirect rejected: {bad_url}"
                )));
            }
            attempt.follow()
        });
        let http = Client::builder()
            .use_rustls_tls()
            .connect_timeout(cfg.connect_timeout)
            .timeout(cfg.request_timeout)
            .redirect(redirect_policy)
            .build()
            .map_err(|e| OpenBoardsError::ClientBuild(e.to_string()))?;

        let rate = RateState::new(cfg.max_req_per_min, cfg.max_burst);
        Ok(Self {
            http,
            cfg: Arc::new(cfg),
            rate: Arc::new(Mutex::new(rate)),
            metrics: Arc::new(ClientMetrics::default()),
        })
    }

    pub fn metrics_snapshot(&self) -> OpenBoardsMetricsSnapshot {
        let open = self
            .rate
            .lock()
            .ok()
            .is_some_and(|mut r| r.check_circuit(Instant::now()).is_some());
        self.metrics.circuit_open.store(open, Ordering::Relaxed);
        OpenBoardsMetricsSnapshot {
            requests_total: self.metrics.requests_total.load(Ordering::Relaxed),
            errors_total: self.metrics.errors_total.load(Ordering::Relaxed),
            rate_limited_429_total: self.metrics.rate_limited_429_total.load(Ordering::Relaxed),
            auth_errors_total: self.metrics.auth_errors_total.load(Ordering::Relaxed),
            truncations_total: self.metrics.truncations_total.load(Ordering::Relaxed),
            circuit_open: open,
        }
    }

    /// Fetches departures wrapped exclusively in [`GatedPayload`].
    pub async fn fetch_departures(
        &self,
        evas: &[&str],
        board_config: BoardConfiguration,
        now: EpochSec,
        group: TransportGroup,
    ) -> Result<GatedPayload<OpenBoardsFetchResult>, OpenBoardsError> {
        self.fetch_board(BoardDirection::Departure, evas, board_config, now, group)
            .await
    }

    /// Fetches arrivals wrapped exclusively in [`GatedPayload`].
    pub async fn fetch_arrivals(
        &self,
        evas: &[&str],
        board_config: BoardConfiguration,
        now: EpochSec,
        group: TransportGroup,
    ) -> Result<GatedPayload<OpenBoardsFetchResult>, OpenBoardsError> {
        self.fetch_board(BoardDirection::Arrival, evas, board_config, now, group)
            .await
    }

    /// Fetches a single board (`departures` or `arrivals`) enforcing the Phase 0
    /// `DIRECT` single-hub rule client-side.
    pub async fn fetch_board(
        &self,
        direction: BoardDirection,
        evas: &[&str],
        board_config: BoardConfiguration,
        now: EpochSec,
        group: TransportGroup,
    ) -> Result<GatedPayload<OpenBoardsFetchResult>, OpenBoardsError> {
        let start_sec = now
            .get()
            .saturating_sub(i64::from(self.cfg.lookback_min.min(60)) * 60);
        let end_sec = now
            .get()
            .saturating_add(i64::from(self.cfg.lookahead_min.clamp(1, MAX_LOOKAHEAD_MIN)) * 60);
        self.fetch_board_window(direction, evas, board_config, start_sec, end_sec, group)
            .await
    }

    /// Fetches a single board for an explicit `[start_sec, end_sec]` UTC window.
    pub async fn fetch_board_window(
        &self,
        direction: BoardDirection,
        evas: &[&str],
        board_config: BoardConfiguration,
        start_sec: i64,
        end_sec: i64,
        group: TransportGroup,
    ) -> Result<GatedPayload<OpenBoardsFetchResult>, OpenBoardsError> {
        self.fetch_board_window_for_types(
            direction,
            evas,
            board_config,
            start_sec,
            end_sec,
            group.transport_types(),
        )
        .await
    }

    /// Fetches a single board for an explicit `[start_sec, end_sec]` UTC window
    /// and optional explicit `transportTypes` filter slice (used to retry only
    /// saturated transport types such as `["CITY_TRAIN"]`).
    pub async fn fetch_board_window_for_types(
        &self,
        direction: BoardDirection,
        evas: &[&str],
        board_config: BoardConfiguration,
        start_sec: i64,
        end_sec: i64,
        transport_types: Option<&[&str]>,
    ) -> Result<GatedPayload<OpenBoardsFetchResult>, OpenBoardsError> {
        if evas.is_empty() {
            return Err(OpenBoardsError::InvalidConfig(
                "at least one EVA number is required".to_string(),
            ));
        }
        if board_config != BoardConfiguration::None && evas.len() > 1 {
            return Err(OpenBoardsError::InvalidConfig(format!(
                "boardConfigurations={board_config:?} requires exactly 1 EVA per POST (got {})",
                evas.len()
            )));
        }

        // Check circuit breaker and acquire token without holding Mutex across .await.
        let wait = {
            let mut guard = self
                .rate
                .lock()
                .map_err(|_| OpenBoardsError::Request("rate limiter lock poisoned".to_string()))?;
            let instant = Instant::now();
            if let Some(retry_after) = guard.check_circuit(instant) {
                self.metrics.circuit_open.store(true, Ordering::Relaxed);
                return Err(OpenBoardsError::CircuitOpen { retry_after });
            }
            self.metrics.circuit_open.store(false, Ordering::Relaxed);
            guard.reserve_delay(instant)
        };
        if !wait.is_zero() {
            tokio::time::sleep(wait).await;
        }

        let endpoint = match direction {
            BoardDirection::Departure => "departures",
            BoardDirection::Arrival => "arrivals",
        };
        let base = self.cfg.base_url.trim().trim_end_matches('/');
        let url_str = format!("{base}/{endpoint}");
        let parsed_url = Url::parse(&url_str)
            .map_err(|e| OpenBoardsError::InvalidConfig(format!("invalid endpoint URL: {e}")))?;
        ensure_url_allowed(&parsed_url, self.cfg.allow_http_loopback)?;

        let payload = build_request_body_window_types(
            evas,
            board_config,
            start_sec,
            end_sec,
            transport_types,
        );
        let body_bytes =
            serde_json::to_vec(&payload).map_err(|e| OpenBoardsError::Json(e.to_string()))?;

        let api_key_hdr = HeaderValue::from_str(self.cfg.api_key.expose()).map_err(|_| {
            OpenBoardsError::InvalidConfig("invalid DB-Api-Key header value".to_string())
        })?;
        let client_id_hdr = HeaderValue::from_str(self.cfg.client_id.expose()).map_err(|_| {
            OpenBoardsError::InvalidConfig("invalid DB-Client-Id header value".to_string())
        })?;
        let ua_hdr = HeaderValue::from_str(&self.cfg.user_agent)
            .unwrap_or_else(|_| HeaderValue::from_static("resilient-transit-router/0.2"));

        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        let started = Instant::now();
        let resp = match self
            .http
            .post(parsed_url)
            .header(HEADER_DB_API_KEY, api_key_hdr)
            .header(HEADER_DB_CLIENT_ID, client_id_hdr)
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .header(ACCEPT_ENCODING, HeaderValue::from_static("gzip"))
            .header(USER_AGENT, ua_hdr)
            .body(body_bytes)
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                self.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
                if let Ok(mut guard) = self.rate.lock()
                    && guard.note_server_error(Instant::now()).is_some()
                {
                    self.metrics.circuit_open.store(true, Ordering::Relaxed);
                }
                return Err(OpenBoardsError::Request(e.to_string()));
            }
        };

        let status = resp.status();
        let headers = resp.headers().clone();

        if let Some(rem) = parse_ratelimit_remaining(&headers)
            && let Ok(mut guard) = self.rate.lock()
        {
            guard.note_ratelimit_remaining(rem, Instant::now());
        }

        if status == StatusCode::TOO_MANY_REQUESTS {
            let retry_after = parse_retry_after(&headers);
            self.metrics
                .rate_limited_429_total
                .fetch_add(1, Ordering::Relaxed);
            self.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut guard) = self.rate.lock() {
                guard.note_429(retry_after, Instant::now());
            }
            return Err(OpenBoardsError::RateLimited { retry_after });
        }

        if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
            self.metrics
                .auth_errors_total
                .fetch_add(1, Ordering::Relaxed);
            self.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
            self.metrics.circuit_open.store(true, Ordering::Relaxed);
            let first_open = self
                .rate
                .lock()
                .ok()
                .is_some_and(|mut g| g.note_auth_error(Instant::now()));
            if first_open {
                eprintln!(
                    "ERROR openboards: auth rejected (HTTP {}), circuit breaker open for 15m",
                    status.as_u16()
                );
            }
            return Err(OpenBoardsError::Unauthorized {
                status: status.as_u16(),
            });
        }

        if status.is_server_error() {
            self.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut guard) = self.rate.lock()
                && guard.note_server_error(Instant::now()).is_some()
            {
                self.metrics.circuit_open.store(true, Ordering::Relaxed);
            }
            return Err(OpenBoardsError::HttpStatus {
                status: status.as_u16(),
            });
        }

        if !status.is_success() {
            self.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
            return Err(OpenBoardsError::HttpStatus {
                status: status.as_u16(),
            });
        }

        let is_gzip_hdr = headers
            .get(CONTENT_ENCODING)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|s| s.to_ascii_lowercase().contains("gzip"));
        let raw_wire = read_capped_body(resp, self.cfg.max_bytes).await?;
        let json_bytes = maybe_gunzip(&raw_wire, is_gzip_hdr, self.cfg.max_bytes)?;
        let raw_sha256 = HealthCounters::payload_hash(&json_bytes);
        let response: BoardResponse = serde_json::from_slice(&json_bytes)
            .map_err(|e| OpenBoardsError::Json(e.to_string()))?;

        if let Ok(mut guard) = self.rate.lock() {
            guard.note_success();
        }
        self.metrics.circuit_open.store(false, Ordering::Relaxed);

        let is_split_subrequest = transport_types.is_some();
        let truncated_types = response.truncated_transport_types(direction);
        if !truncated_types.is_empty() {
            self.metrics
                .truncations_total
                .fetch_add(1, Ordering::Relaxed);
            if let Some(level) = classify_truncation_log(&truncated_types, is_split_subrequest) {
                eprintln!(
                    "{level} openboards: truncation detected (evas={evas:?}, direction={direction:?}, split={is_split_subrequest}, types={truncated_types:?})"
                );
            }
        }

        Ok(GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
            direction,
            requested_evas: evas.iter().map(|s| (*s).to_string()).collect(),
            board_config,
            response,
            raw_sha256,
            truncated_types,
            elapsed: started.elapsed(),
        }))
    }

    /// Multi-hub batch fetch using `boardConfigurations: ["NONE"]` strictly for
    /// single-level Tier-2 hubs.
    pub async fn fetch_tier2_batch_none(
        &self,
        direction: BoardDirection,
        evas: &[&str],
        now: EpochSec,
    ) -> Result<GatedPayload<OpenBoardsFetchResult>, OpenBoardsError> {
        self.fetch_board(
            direction,
            evas,
            BoardConfiguration::None,
            now,
            TransportGroup::All,
        )
        .await
    }

    /// Fetches departures and arrivals for one Tier-1 hub using `["DIRECT"]`.
    ///
    /// Because `maxEntriesPerTransportType = 50` is already per transport type,
    /// retries on saturation perform a bounded adaptive time-window split
    /// (up to `max_split_depth` -> ~12–15 min quarters) targeting **only** the
    /// saturated transport type(s) (e.g. `["CITY_TRAIN"]`) instead of
    /// re-fetching already-complete `HIGH_SPEED_TRAIN`/`INTERCITY_TRAIN`/
    /// `REGIONAL_TRAIN` entries. Every optional split request is strictly gated
    /// by `max_split_requests_per_board` and token-bucket / rate-limit headroom.
    pub async fn fetch_hub_direct_pair(
        &self,
        eva: &str,
        now: EpochSec,
    ) -> Result<Vec<GatedPayload<OpenBoardsFetchResult>>, OpenBoardsError> {
        let start_sec = now
            .get()
            .saturating_sub(i64::from(self.cfg.lookback_min.min(60)) * 60);
        let end_sec = now
            .get()
            .saturating_add(i64::from(self.cfg.lookahead_min.clamp(1, MAX_LOOKAHEAD_MIN)) * 60);
        let max_depth = self.cfg.max_split_depth.min(2);
        let max_splits = self.cfg.max_split_requests_per_board;

        let mut out = Vec::with_capacity(4);
        for dir in [BoardDirection::Departure, BoardDirection::Arrival] {
            let res = self
                .fetch_board_window_for_types(
                    dir,
                    &[eva],
                    BoardConfiguration::Direct,
                    start_sec,
                    end_sec,
                    None,
                )
                .await?;
            let mut saturated_types: Vec<String> = res
                .inner()
                .truncated_types
                .iter()
                .filter(|t| t.as_str() != "UNKNOWN")
                .cloned()
                .collect();
            saturated_types.sort_by_key(|t| (split_priority(t), t.clone()));
            out.push(res);

            if saturated_types.is_empty() || max_depth == 0 || max_splits == 0 {
                continue;
            }

            let mut queue: VecDeque<(u8, i64, i64, String)> = VecDeque::new();
            for ttype in saturated_types {
                let type_lookahead = adaptive_split_lookahead_min(&ttype, self.cfg.lookahead_min);
                let type_end_sec = now
                    .get()
                    .saturating_add(i64::from(type_lookahead) * 60)
                    .min(end_sec);
                let mid_sec = start_sec + (type_end_sec.saturating_sub(start_sec) / 2);
                if mid_sec.saturating_sub(start_sec) < MIN_SPLIT_WINDOW_SEC
                    || type_end_sec.saturating_sub(mid_sec) < MIN_SPLIT_WINDOW_SEC
                {
                    continue;
                }
                queue.push_back((1, start_sec, mid_sec, ttype.clone()));
                queue.push_back((1, mid_sec, type_end_sec, ttype));
            }
            if queue.is_empty() {
                continue;
            }

            let mut splits_used = 0u32;
            while let Some((depth, ws, we, ttype)) = queue.pop_front() {
                if splits_used >= max_splits {
                    break;
                }
                let can_split = self
                    .rate
                    .lock()
                    .ok()
                    .is_some_and(|mut g| g.can_afford_optional_split(Instant::now()));
                if !can_split {
                    break;
                }
                splits_used = splits_used.saturating_add(1);
                let single_type = [ttype.as_str()];
                match self
                    .fetch_board_window_for_types(
                        dir,
                        &[eva],
                        BoardConfiguration::Direct,
                        ws,
                        we,
                        Some(&single_type),
                    )
                    .await
                {
                    Ok(sub_res) => {
                        let still_saturated =
                            sub_res.inner().truncated_types.iter().any(|t| t == &ttype);
                        out.push(sub_res);
                        if still_saturated && depth < max_depth {
                            let sub_mid = ws + (we.saturating_sub(ws) / 2);
                            if sub_mid.saturating_sub(ws) >= MIN_SPLIT_WINDOW_SEC
                                && we.saturating_sub(sub_mid) >= MIN_SPLIT_WINDOW_SEC
                            {
                                queue.push_back((depth + 1, ws, sub_mid, ttype.clone()));
                                queue.push_back((depth + 1, sub_mid, we, ttype));
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
        }
        Ok(out)
    }
}

fn build_request_body_window_types(
    evas: &[&str],
    board_config: BoardConfiguration,
    start_sec: i64,
    end_sec: i64,
    transport_types: Option<&[&str]>,
) -> serde_json::Value {
    let start_dt = Utc
        .timestamp_opt(start_sec, 0)
        .single()
        .unwrap_or(DateTime::<Utc>::UNIX_EPOCH);
    let end_dt = Utc
        .timestamp_opt(end_sec, 0)
        .single()
        .unwrap_or(DateTime::<Utc>::UNIX_EPOCH);

    let bc_str = match board_config {
        BoardConfiguration::None => "NONE",
        BoardConfiguration::Direct => "DIRECT",
        BoardConfiguration::Walk => "WALK",
        BoardConfiguration::LongWalk => "LONG_WALK",
    };

    let mut body = serde_json::json!({
        "stopPlaceOrStation": {
            "evaNumbers": evas,
            "boardConfigurations": [bc_str]
        },
        "timeWindow": {
            "timeStart": start_dt.to_rfc3339(),
            "timeEnd": end_dt.to_rfc3339()
        },
        "maxEntriesPerTransportType": MAX_ENTRIES_PER_TRANSPORT_TYPE
    });
    if let Some(types) = transport_types
        && let Some(obj) = body.as_object_mut()
    {
        obj.insert("transportTypes".to_string(), serde_json::json!(types));
    }
    body
}

fn is_loopback_host(host: &Host<&str>) -> bool {
    match host {
        Host::Domain(d) => d.eq_ignore_ascii_case("localhost"),
        Host::Ipv4(ip) => ip.is_loopback(),
        Host::Ipv6(ip) => ip.is_loopback(),
    }
}

fn ensure_url_allowed(url: &Url, allow_http_loopback: bool) -> Result<(), OpenBoardsError> {
    match url.scheme() {
        "https" => Ok(()),
        "http" => {
            if allow_http_loopback && url.host().is_some_and(|h| is_loopback_host(&h)) {
                Ok(())
            } else {
                Err(OpenBoardsError::InsecureUrl(url.to_string()))
            }
        }
        _ => Err(OpenBoardsError::InvalidConfig(format!(
            "unsupported URL scheme: {}",
            url.scheme()
        ))),
    }
}

fn parse_ratelimit_remaining(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(HEADER_RATELIMIT_REMAINING)?
        .to_str()
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
}

fn parse_retry_after(headers: &HeaderMap) -> Duration {
    let raw = headers
        .get(RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim);
    let secs = match raw {
        Some(s) => {
            if let Ok(n) = s.parse::<u64>() {
                n
            } else if let Ok(dt) = DateTime::parse_from_rfc2822(s) {
                let now_sec = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0i64, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX));
                let delta = dt.timestamp().saturating_sub(now_sec);
                if delta > 0 {
                    delta as u64
                } else {
                    MIN_RETRY_AFTER_SEC
                }
            } else {
                MIN_RETRY_AFTER_SEC
            }
        }
        None => MIN_RETRY_AFTER_SEC,
    };
    Duration::from_secs(secs.clamp(MIN_RETRY_AFTER_SEC, MAX_RETRY_AFTER_SEC))
}

async fn read_capped_body(
    mut resp: reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, OpenBoardsError> {
    let mut buf = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| OpenBoardsError::Request(e.to_string()))?
    {
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(OpenBoardsError::TooLarge { max_bytes });
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

fn maybe_gunzip(
    bytes: &[u8],
    is_gzip_header: bool,
    max_bytes: usize,
) -> Result<Vec<u8>, OpenBoardsError> {
    let has_magic = bytes.get(..2) == Some(GZIP_MAGIC.as_slice());
    if !is_gzip_header && !has_magic {
        return Ok(bytes.to_vec());
    }
    let mut decoder = GzDecoder::new(bytes);
    let mut out = Vec::new();
    let mut chunk = [0u8; GZIP_READ_CHUNK_BYTES];
    loop {
        let n = decoder
            .read(&mut chunk)
            .map_err(|e| OpenBoardsError::Decompress(e.to_string()))?;
        if n == 0 {
            break;
        }
        if out.len().saturating_add(n) > max_bytes {
            return Err(OpenBoardsError::TooLarge { max_bytes });
        }
        if let Some(slice) = chunk.get(..n) {
            out.extend_from_slice(slice);
        }
    }
    Ok(out)
}

/// Classifies log severity for OpenBoards 50-entry transport-type truncation.
///
/// Expected `CITY_TRAIN` saturation on major S-Bahn hubs (e.g. `8011162`
/// Berlin Ostbahnhof) logs once at `INFO` on the initial unsplit request and
/// stays quiet on capped adaptive split sub-requests, while unexpected
/// non-`CITY_TRAIN` saturation logs `WARN` on the initial request.
fn classify_truncation_log(
    truncated_types: &[String],
    is_split_subrequest: bool,
) -> Option<&'static str> {
    if truncated_types.is_empty() {
        return None;
    }
    let has_non_city = truncated_types.iter().any(|t| t != "CITY_TRAIN");
    if is_split_subrequest {
        if has_non_city { Some("INFO") } else { None }
    } else if has_non_city {
        Some("WARN")
    } else {
        Some("INFO")
    }
}

// --- Normalization, dedup, canonical hashing, and RtOverlay decoding ---------

/// Normalized coupling/replacement hint extracted from a [`BoardEntry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedCouplingHint {
    pub kind: RtCouplingKind,
    pub partner_category: String,
    pub partner_number: Option<String>,
    pub partner_line: Option<String>,
    pub partner_dest_eva: Option<String>,
    pub separation_eva: Option<String>,
}

/// Normalized, deduplicated OpenBoards event suitable for canonical hashing
/// and overlay construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedBoardEvent {
    pub direction: BoardDirection,
    pub journey_id: String,
    pub eva_number: String,
    pub single_hub_parent_eva: Option<String>,
    pub time_schedule_epoch: i64,
    pub time_epoch: Option<i64>,
    pub time_type: TimeType,
    pub stop_cancelled: bool,
    pub journey_cancelled: bool,
    pub downstream_only_cancelled: bool,
    pub is_extra: bool,
    pub additional: bool,
    pub vehicle_sequence_available: bool,
    pub platform_name: Option<String>,
    pub platform_ifopt: Option<String>,
    pub platform_schedule_name: Option<String>,
    pub stop_place_ifopt: Option<String>,
    pub stop_place_name: Option<String>,
    pub category: String,
    pub train_number: Option<String>,
    pub line_name: Option<String>,
    pub service_date: Option<NaiveDate>,
    pub origin_eva: Option<String>,
    pub dest_eva: Option<String>,
    pub scheduled_start_epoch: Option<i64>,
    pub coupling_hints: Vec<NormalizedCouplingHint>,
}

/// Statistics emitted when decoding OpenBoards responses into an [`RtOverlay`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OpenBoardsDecodeStats {
    pub raw_entries: u64,
    pub deduped_entries: u64,
    pub dropped_missing_eva: u64,
    pub sub_eva_resolved: u64,
    pub matched_trips: u64,
    pub unmatched_entries: u64,
    pub extra_trips: u64,
    pub platform_swaps: u64,
    pub stop_skips: u64,
    pub trip_cancels: u64,
    pub downstream_only_cancels: u64,
    pub early_clamped: u64,
    pub ifopt_prefixes_learned: u64,
}

/// Output of [`decode_openboards_into_overlay`], always wrapped in [`GatedPayload`].
#[derive(Debug, Clone)]
pub struct OpenBoardsOverlayResult {
    pub overlay: RtOverlay,
    pub stats: OpenBoardsDecodeStats,
    pub canonical_sha256: String,
}

/// Computes a deterministic SHA-256 hex hash over sorted normalized events
/// for anti-freeze detection (independent of HTTP headers or JSON key order).
pub fn canonical_board_sha256(events: &[NormalizedBoardEvent]) -> String {
    let mut keys: Vec<_> = events
        .iter()
        .map(|e| {
            (
                e.direction,
                e.journey_id.as_str(),
                e.eva_number.as_str(),
                e.time_schedule_epoch,
                e.time_type.rank(),
                e.time_epoch,
                e.platform_name.as_deref(),
                e.stop_cancelled,
                e.journey_cancelled,
            )
        })
        .collect();
    keys.sort_unstable();
    let mut hasher = Sha256::new();
    for (dir, jid, eva, t_sched, rank, t_live, plat, stop_c, j_c) in keys {
        hasher.update(match dir {
            BoardDirection::Departure => b"D".as_slice(),
            BoardDirection::Arrival => b"A".as_slice(),
        });
        hasher.update(b"|");
        hasher.update(jid.as_bytes());
        hasher.update(b"|");
        hasher.update(eva.as_bytes());
        hasher.update(b"|");
        hasher.update(t_sched.to_le_bytes());
        hasher.update([rank]);
        hasher.update(t_live.unwrap_or(i64::MIN).to_le_bytes());
        hasher.update(plat.unwrap_or("").as_bytes());
        hasher.update([u8::from(stop_c), u8::from(j_c)]);
        hasher.update(b"\n");
    }
    hex::encode(hasher.finalize())
}

fn parse_rfc3339_epoch_sec(raw: &str) -> Option<(i64, NaiveDate)> {
    let dt = DateTime::parse_from_rfc3339(raw.trim()).ok()?;
    Some((dt.timestamp(), dt.date_naive()))
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct DedupKey {
    journey_id: String,
    eva_number: String,
    time_schedule_epoch: i64,
    direction: BoardDirection,
}

fn should_replace_dedup(existing: &NormalizedBoardEvent, candidate: &NormalizedBoardEvent) -> bool {
    let er = existing.time_type.rank();
    let cr = candidate.time_type.rank();
    if cr != er {
        return cr > er;
    }
    let e_has_live = existing.time_epoch.is_some();
    let c_has_live = candidate.time_epoch.is_some();
    if c_has_live != e_has_live {
        return c_has_live;
    }
    let e_has_plat = existing.platform_name.is_some();
    let c_has_plat = candidate.platform_name.is_some();
    if c_has_plat != e_has_plat {
        return c_has_plat;
    }
    false
}

/// [`LiveRtAdapter`] implementation for DB `open-boards/v1` JSON payloads,
/// strictly emitting [`GatedPayload<RtOverlay>`] (`commercial_gated`).
#[derive(Debug, Clone)]
pub struct OpenBoardsAdapter {
    pub feed_id: FeedId,
    pub direction: BoardDirection,
    pub requested_evas: Vec<String>,
    pub board_config: BoardConfiguration,
}

impl OpenBoardsAdapter {
    pub fn new(
        feed_id: FeedId,
        direction: BoardDirection,
        requested_evas: Vec<String>,
        board_config: BoardConfiguration,
    ) -> Self {
        Self {
            feed_id,
            direction,
            requested_evas,
            board_config,
        }
    }
}

impl LiveRtAdapter for OpenBoardsAdapter {
    fn feed_id(&self) -> &str {
        self.feed_id.as_str()
    }

    fn is_commercial_gated(&self) -> bool {
        true
    }

    fn license_tag(&self) -> &'static str {
        COMMERCIAL_GATED_TAG
    }

    fn decode_bytes_into_overlay(
        &self,
        bytes: &[u8],
        fetched_ts: EpochSec,
        tt: &Timetable,
        crosswalk: &mut StationCrosswalk,
        resolver: &TieredStopResolver,
        matcher: &TripMatcher,
        health: &mut HealthCounters,
        generation: u64,
    ) -> Result<LicensedRtOverlay, IngestError> {
        let json_bytes = maybe_gunzip(bytes, false, DEFAULT_MAX_BYTES).map_err(|e| {
            IngestError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                e.to_string(),
            ))
        })?;
        let response: BoardResponse = serde_json::from_slice(&json_bytes).map_err(|e| {
            IngestError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                e.to_string(),
            ))
        })?;
        let raw_sha256 = HealthCounters::payload_hash(&json_bytes);
        let batch = GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
            direction: self.direction,
            requested_evas: self.requested_evas.clone(),
            board_config: self.board_config,
            response,
            raw_sha256,
            truncated_types: Vec::new(),
            elapsed: Duration::ZERO,
        });
        let res = decode_openboards_inner(
            &[batch],
            self.feed_id.clone(),
            fetched_ts,
            tt,
            crosswalk,
            resolver,
            matcher,
            health,
            generation,
        );
        Ok(LicensedRtOverlay::Gated(
            GatedPayload::new_commercial_gated(res.overlay),
        ))
    }
}

fn normalize_coupled_journey(
    kind: RtCouplingKind,
    cj: &CoupledJourney,
) -> Option<NormalizedCouplingHint> {
    let partner_line = cj
        .line
        .as_ref()
        .and_then(|l| l.name.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let raw_cat = cj.category.as_deref().unwrap_or("");
    let partner_category = if !raw_cat.trim().is_empty() {
        normalize_train_category(raw_cat)
    } else if let Some(ref ln) = partner_line {
        let alpha: String = ln.chars().take_while(|c| c.is_ascii_alphabetic()).collect();
        normalize_train_category(&alpha)
    } else {
        String::new()
    };
    let partner_number = cj
        .journey_number
        .map(|n| n.to_string())
        .or_else(|| cj.operational_journey_number.clone())
        .or_else(|| {
            cj.journey_description
                .as_deref()
                .and_then(normalize_train_number)
        })
        .and_then(|s| normalize_train_number(&s));
    if partner_category.is_empty() && partner_number.is_none() && partner_line.is_none() {
        return None;
    }
    Some(NormalizedCouplingHint {
        kind,
        partner_category,
        partner_number,
        partner_line,
        partner_dest_eva: cj
            .destination
            .as_ref()
            .and_then(|d| d.eva_number.as_deref())
            .and_then(normalize_eva_ref),
        separation_eva: cj
            .separation_at
            .as_ref()
            .and_then(|s| s.eva_number.as_deref())
            .and_then(normalize_eva_ref),
    })
}

fn upsert_pos_override(vec: &mut Vec<(u32, String)>, pos_u32: u32, value: &str) {
    if let Some((_, existing)) = vec.iter_mut().find(|(p, _)| *p == pos_u32) {
        *existing = value.to_string();
    } else {
        vec.push((pos_u32, value.to_string()));
    }
}

/// Decodes one or more [`GatedPayload<OpenBoardsFetchResult>`] batches into a
/// commercial-gated [`RtOverlay`], enforcing all Phase 0 & design-review guards.
///
/// Never unwraps `GatedPayload` into open types; returns
/// `GatedPayload<OpenBoardsOverlayResult>` exclusively.
#[allow(clippy::too_many_arguments)]
pub fn decode_openboards_into_overlay(
    batches: &[GatedPayload<OpenBoardsFetchResult>],
    feed_id: FeedId,
    fetched_ts: EpochSec,
    tt: &Timetable,
    crosswalk: &mut StationCrosswalk,
    resolver: &TieredStopResolver,
    matcher: &TripMatcher,
    health: &mut HealthCounters,
    generation: u64,
) -> GatedPayload<OpenBoardsOverlayResult> {
    GatedPayload::new_commercial_gated(decode_openboards_inner(
        batches, feed_id, fetched_ts, tt, crosswalk, resolver, matcher, health, generation,
    ))
}

#[allow(clippy::too_many_arguments)]
fn decode_openboards_inner(
    batches: &[GatedPayload<OpenBoardsFetchResult>],
    feed_id: FeedId,
    fetched_ts: EpochSec,
    tt: &Timetable,
    crosswalk: &mut StationCrosswalk,
    resolver: &TieredStopResolver,
    matcher: &TripMatcher,
    health: &mut HealthCounters,
    generation: u64,
) -> OpenBoardsOverlayResult {
    let mut stats = OpenBoardsDecodeStats::default();
    let mut dedup: HashMap<DedupKey, NormalizedBoardEvent> = HashMap::new();

    for batch in batches {
        let fetch = batch.inner();
        let resp = &fetch.response;
        let single_hub_parent = if fetch.requested_evas.len() == 1 {
            fetch
                .requested_evas
                .first()
                .and_then(|e| normalize_eva_ref(e))
        } else {
            None
        };

        // Build per-response stopPlaces map and learn missing IFOPT prefixes dynamically.
        let mut stop_place_ifopt: HashMap<String, String> = HashMap::new();
        let mut stop_place_name: HashMap<String, String> = HashMap::new();
        for sp in &resp.stop_places {
            let Some(eva) = sp.eva_number.as_deref().and_then(normalize_eva_ref) else {
                continue;
            };
            if let Some(ref raw_ifopt) = sp.ifopt {
                if crosswalk.learn_ifopt_prefix(&eva, raw_ifopt) {
                    stats.ifopt_prefixes_learned = stats.ifopt_prefixes_learned.saturating_add(1);
                }
                if let Some(norm) = normalize_ifopt_ref(raw_ifopt) {
                    stop_place_ifopt.insert(eva.clone(), norm);
                }
            }
            if let Some(name) = sp
                .localized_names
                .iter()
                .find_map(|ln| ln.name.as_deref())
                .filter(|s| !s.trim().is_empty())
            {
                stop_place_name.insert(eva, name.to_string());
            }
        }

        let items = match fetch.direction {
            BoardDirection::Departure => &resp.departures,
            BoardDirection::Arrival => &resp.arrivals,
        };

        for entry in items {
            stats.raw_entries = stats.raw_entries.saturating_add(1);

            // Guard #1: NEVER default missing evaNumber to batch[0].
            let Some(eva_number) = entry.eva_number.as_deref().and_then(normalize_eva_ref) else {
                stats.dropped_missing_eva = stats.dropped_missing_eva.saturating_add(1);
                continue;
            };
            let Some(journey_id) = entry
                .journey_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
            else {
                stats.unmatched_entries = stats.unmatched_entries.saturating_add(1);
                continue;
            };
            let Some((time_schedule_epoch, sched_date)) = entry
                .time_schedule
                .as_deref()
                .and_then(parse_rfc3339_epoch_sec)
            else {
                stats.unmatched_entries = stats.unmatched_entries.saturating_add(1);
                continue;
            };
            let time_epoch = entry
                .time
                .as_deref()
                .and_then(parse_rfc3339_epoch_sec)
                .map(|(t, _)| t);
            let time_type = TimeType::from_raw(entry.time_type.as_deref());

            let jinfo = entry.journey_info.as_ref();
            let journey_cancelled = jinfo.is_some_and(|ji| ji.journey_cancelled);
            let dest_cancelled = jinfo
                .and_then(|ji| ji.destination.as_ref())
                .is_some_and(|d| d.cancelled);
            let stop_cancelled = entry.cancelled;
            let downstream_only_cancelled = dest_cancelled && !stop_cancelled && !journey_cancelled;
            let is_extra = jinfo
                .and_then(|ji| ji.journey_type.as_deref())
                .is_some_and(|t| t.eq_ignore_ascii_case("EXTRA"))
                || entry.additional;

            let tr = entry
                .transport
                .as_ref()
                .or_else(|| jinfo.and_then(|ji| ji.transport_at_start.as_ref()));
            let raw_cat = tr
                .and_then(|t| t.category.as_deref().or(t.category_internal.as_deref()))
                .unwrap_or("");
            let line_name = tr
                .and_then(|t| t.line.as_ref())
                .and_then(|l| l.name.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let mut category = normalize_train_category(raw_cat);
            if category.is_empty() || train_category_family(&category) == "OTHER" {
                if let Some(inferred) = line_name.as_deref().and_then(infer_category_from_line_name)
                {
                    category = inferred;
                } else if let Some(ttype) = tr.and_then(|t| t.transport_type.as_deref()) {
                    match ttype.trim().to_ascii_uppercase().as_str() {
                        "REGIONAL_TRAIN" => category = "REG".to_string(),
                        "CITY_TRAIN" => category = "S".to_string(),
                        _ => {}
                    }
                }
            }
            let train_number = tr
                .and_then(|t| {
                    t.journey_number
                        .map(|n| n.to_string())
                        .or_else(|| t.operational_journey_number.clone())
                        .or_else(|| {
                            t.journey_description
                                .as_deref()
                                .and_then(normalize_train_number)
                        })
                })
                .or_else(|| {
                    jinfo
                        .and_then(|ji| ji.header_journey_number)
                        .map(|n| n.to_string())
                })
                .and_then(|s| normalize_train_number(&s));

            let scheduled_start = jinfo
                .and_then(|ji| ji.scheduled_start_time.as_deref())
                .and_then(parse_rfc3339_epoch_sec);
            let service_date = scheduled_start.map(|(_, d)| d).or(Some(sched_date));
            let scheduled_start_epoch = scheduled_start.map(|(t, _)| t);

            let platform_name = entry
                .platform
                .as_ref()
                .and_then(PlatformField::name)
                .and_then(|s| clean_platform_label(Some(s)));
            let platform_ifopt = entry
                .platform
                .as_ref()
                .and_then(PlatformField::ifopt)
                .and_then(normalize_ifopt_ref);
            let platform_schedule_name = entry
                .platform_schedule
                .as_ref()
                .and_then(PlatformField::name)
                .and_then(|s| clean_platform_label(Some(s)));

            let mut coupling_hints = Vec::with_capacity(
                entry.travels_with.len()
                    + entry.continuation_for.len()
                    + entry.replacement_for.len()
                    + entry.replaced_by.len(),
            );
            for (kind, list) in [
                (RtCouplingKind::TravelsWith, &entry.travels_with),
                (RtCouplingKind::ContinuationFor, &entry.continuation_for),
                (RtCouplingKind::ReplacementFor, &entry.replacement_for),
                (RtCouplingKind::ReplacedBy, &entry.replaced_by),
            ] {
                for cj in list {
                    if let Some(hint) = normalize_coupled_journey(kind, cj) {
                        coupling_hints.push(hint);
                    }
                }
            }

            let ev = NormalizedBoardEvent {
                direction: fetch.direction,
                journey_id: journey_id.clone(),
                eva_number: eva_number.clone(),
                single_hub_parent_eva: single_hub_parent.clone(),
                time_schedule_epoch,
                time_epoch,
                time_type,
                stop_cancelled,
                journey_cancelled,
                downstream_only_cancelled,
                is_extra,
                additional: entry.additional,
                vehicle_sequence_available: entry.vehicle_sequence_available,
                platform_name,
                platform_ifopt,
                platform_schedule_name,
                stop_place_ifopt: stop_place_ifopt.get(&eva_number).cloned(),
                stop_place_name: stop_place_name.get(&eva_number).cloned(),
                category,
                train_number,
                line_name,
                service_date,
                origin_eva: jinfo
                    .and_then(|ji| ji.origin.as_ref())
                    .and_then(|o| o.eva_number.as_deref())
                    .and_then(normalize_eva_ref),
                dest_eva: jinfo
                    .and_then(|ji| ji.destination.as_ref())
                    .and_then(|d| d.eva_number.as_deref())
                    .and_then(normalize_eva_ref)
                    .or_else(|| {
                        tr.and_then(|t| t.direction.as_ref())
                            .and_then(|dir| dir.stop_places.first())
                            .and_then(|sp| sp.eva_number.as_deref())
                            .and_then(normalize_eva_ref)
                    }),
                scheduled_start_epoch,
                coupling_hints,
            };

            // Guard #2: dedup strictly by (journeyId, evaNumber, timeSchedule, direction)
            // — NEVER departureId (which is non-unique in live responses).
            let key = DedupKey {
                journey_id,
                eva_number,
                time_schedule_epoch,
                direction: fetch.direction,
            };
            match dedup.get_mut(&key) {
                Some(existing) => {
                    if should_replace_dedup(existing, &ev) {
                        *existing = ev;
                    }
                }
                None => {
                    dedup.insert(key, ev);
                }
            }
        }
    }

    let mut events: Vec<NormalizedBoardEvent> = dedup.into_values().collect();
    // Deterministic ordering so overlay construction and hashing are reproducible.
    events.sort_by(|a, b| {
        (
            a.direction,
            a.journey_id.as_str(),
            a.eva_number.as_str(),
            a.time_schedule_epoch,
        )
            .cmp(&(
                b.direction,
                b.journey_id.as_str(),
                b.eva_number.as_str(),
                b.time_schedule_epoch,
            ))
    });
    stats.deduped_entries = events.len() as u64;

    let canonical_sha256 = canonical_board_sha256(&events);
    let _changed = health.record_feed_payload_with_hash(
        feed_id.clone(),
        canonical_sha256.clone(),
        fetched_ts,
        stats.deduped_entries,
    );
    let last_entity_change_ts = health
        .feed_state(&feed_id)
        .map_or(fetched_ts, |s| s.last_entity_change_ts);

    let mut overlay = RtOverlay::empty();
    overlay.snapshot_ts = Some(fetched_ts);
    overlay.generation = generation;
    let mut best_event_rank: HashMap<(TripIdx, usize, BoardDirection), u8> = HashMap::new();
    let mut cancel_rank: HashMap<TripIdx, u8> = HashMap::new();
    let mut dir_skipped_rank: HashMap<(TripIdx, usize, BoardDirection), u8> = HashMap::new();
    let mut dir_running: HashSet<(TripIdx, usize, BoardDirection)> = HashSet::new();

    // Pass 1: resolve every event against the static TripMatcher and record
    // unambiguous `journey_id -> TripIdx` mappings (with `None` as a conflict
    // sentinel if a single journey ever maps to multiple distinct trips).
    struct ResolvedEvent<'a> {
        ev: &'a NormalizedBoardEvent,
        cluster: rtr_timetable::ClusterIdx,
        resolved_stop: Option<rtr_timetable::StopIdx>,
        delay_sec: Option<i32>,
        event_kind: TripEventKind,
        matched: Vec<crate::crosswalk::TripMatch>,
    }
    let mut resolved_events: Vec<ResolvedEvent<'_>> = Vec::with_capacity(events.len());
    let mut journey_trips: HashMap<&str, Option<TripIdx>> = HashMap::new();

    for ev in &events {
        if ev.downstream_only_cancelled {
            stats.downstream_only_cancels = stats.downstream_only_cancels.saturating_add(1);
        }

        // Resolve hub / DIRECT sub-EVA (e.g. 8098160, 8089021, 8098105) preserving level.
        let (cluster, resolved_stop) = match resolve_board_stop(ev, crosswalk, resolver, &mut stats)
        {
            Some(pair) => pair,
            None => {
                stats.unmatched_entries = stats.unmatched_entries.saturating_add(1);
                continue;
            }
        };

        // Guard: non-cancelled `SCHEDULE` rows carry static timetable times only —
        // never emit `Some(0)` live delay (which would clobber real delays from
        // `gtfs.de` / SIRI in `Layered` mode).
        let is_live_time = matches!(ev.time_type, TimeType::Real | TimeType::Preview);
        let delay_sec = if is_live_time {
            ev.time_epoch.and_then(|t_live| {
                let delta = t_live.checked_sub(ev.time_schedule_epoch)?;
                let d = i32::try_from(delta).ok()?;
                if d < MAX_PLAUSIBLE_EARLY_SEC {
                    stats.early_clamped = stats.early_clamped.saturating_add(1);
                    None
                } else {
                    Some(d)
                }
            })
        } else {
            None
        };

        let event_kind = match ev.direction {
            BoardDirection::Departure => TripEventKind::Departure,
            BoardDirection::Arrival => TripEventKind::Arrival,
        };
        let match_key = TripMatchKey {
            service_date: ev.service_date,
            category: &ev.category,
            train_number: ev.train_number.as_deref(),
            line_name: ev.line_name.as_deref(),
            cluster,
            sched_epoch_sec: ev.time_schedule_epoch,
            event_kind,
            tolerance_sec: DEFAULT_TRIP_MATCH_TOLERANCE_SEC,
        };
        let origin_cluster = ev.origin_eva.as_deref().and_then(|e| {
            match resolver.resolve(Some(e), None, None, None, crosswalk) {
                StopResolveOutcome::Resolved { cluster, .. } => Some(cluster),
                _ => None,
            }
        });
        let dest_cluster = ev.dest_eva.as_deref().and_then(|e| {
            match resolver.resolve(Some(e), None, None, None, crosswalk) {
                StopResolveOutcome::Resolved { cluster, .. } => Some(cluster),
                _ => None,
            }
        });
        // Reject a `match_trip` hit when the static trip only carries a line-name
        // alias in `short_name` (e.g. `fv_free.zip` `"ICE 25"` with no trip number)
        // and contradicts a known origin or destination (prevents e.g. `ICE 25`
        // Dortmund->Nürnberg 12:30 from hijacking `ICE 680` München->Hamburg 12:28).
        let is_line_alias_contradicting_endpoints = |m: crate::crosswalk::TripMatch| -> bool {
            let Some(tr) = tt.trip(m.trip_idx) else {
                return false;
            };
            let line_short = tt
                .line(tr.line)
                .map(|l| l.short_name.as_str())
                .unwrap_or("");
            let is_line_alias = tr.short_name.is_empty()
                || crate::crosswalk::normalize_line_name(&tr.short_name)
                    == crate::crosswalk::normalize_line_name(line_short);
            if !is_line_alias {
                return false;
            }
            let stops = tt.stops_of_trip(m.trip_idx);
            let ok_origin = origin_cluster.is_none_or(|o| {
                stops
                    .get(..=m.stop_pos)
                    .is_some_and(|sl| sl.iter().any(|&s| tt.cluster_of(s) == Some(o)))
            });
            let ok_dest = dest_cluster.is_none_or(|d| {
                stops
                    .get(m.stop_pos..)
                    .is_some_and(|sl| sl.iter().any(|&s| tt.cluster_of(s) == Some(d)))
            });
            !(ok_origin && ok_dest)
        };
        let direct_match = matcher
            .match_trip(tt, &match_key)
            .filter(|&m| !is_line_alias_contradicting_endpoints(m));
        let matched: Vec<crate::crosswalk::TripMatch> = if let Some(m) = direct_match {
            vec![m]
        } else {
            // Fallback for tied cross-feed/cross-agency duplicates (e.g.
            // `fv_free` `IC 87` vs `rv_free` codeshare `IC87`, or `ODEG` vs
            // `Ostdeutsche Eisenbahn` `RE1`) and opaque GTFS feeds lacking
            // `trip_short_name`.
            let dup_matches: Vec<crate::crosswalk::TripMatch> = matcher
                .match_trip_duplicates(tt, &match_key, origin_cluster, dest_cluster)
                .into_iter()
                .filter(|&m| !is_line_alias_contradicting_endpoints(m))
                .collect();
            if !dup_matches.is_empty() {
                dup_matches
            } else {
                let aimed_ts = EpochSec::new(ev.time_schedule_epoch);
                matcher
                    .match_by_single_stop_and_endpoints(
                        tt,
                        cluster,
                        event_kind,
                        aimed_ts,
                        &ev.category,
                        origin_cluster,
                        dest_cluster,
                        DEFAULT_TRIP_MATCH_TOLERANCE_SEC,
                    )
                    .or_else(|| {
                        // `gtfs.de` `fv_free.zip` classifies private/foreign LD
                        // operators such as WESTbahn (`WS`) as generic `"FV"`.
                        // Retry strictly against `"FV"` with a tight `60s` window
                        // (matching `eu_xml.rs`).
                        matches!(train_category_family(&ev.category), "HS" | "IC").then(|| {
                            matcher.match_by_single_stop_and_endpoints(
                                tt,
                                cluster,
                                event_kind,
                                aimed_ts,
                                "FV",
                                origin_cluster,
                                dest_cluster,
                                60,
                            )
                        })?
                    })
                    .and_then(|tidx| {
                        let stop_pos = matcher.find_stop_pos_near(
                            tt,
                            tidx,
                            cluster,
                            event_kind,
                            aimed_ts,
                            DEFAULT_TRIP_MATCH_TOLERANCE_SEC,
                        )?;
                        Some(vec![crate::crosswalk::TripMatch {
                            trip_idx: tidx,
                            stop_pos,
                        }])
                    })
                    .unwrap_or_default()
            }
        };

        if let [only] = matched.as_slice() {
            let tidx = only.trip_idx;
            journey_trips
                .entry(ev.journey_id.as_str())
                .and_modify(|slot| {
                    if *slot != Some(tidx) {
                        *slot = None;
                    }
                })
                .or_insert(Some(tidx));
        } else if matched.len() > 1 {
            journey_trips.insert(ev.journey_id.as_str(), None);
        }
        resolved_events.push(ResolvedEvent {
            ev,
            cluster,
            resolved_stop,
            delay_sec,
            event_kind,
            matched,
        });
    }

    // Pass 2: disambiguate unmatched non-extra events (e.g. coupled Nightjet
    // departures sharing the same `dep_sched` & destination when static GTFS
    // omits `trip_short_name`) using an unambiguous sibling event sharing the
    // exact same OpenBoards `journey_id` within this sweep.
    for item in &mut resolved_events {
        if item.matched.is_empty()
            && !item.ev.is_extra
            && let Some(Some(tidx)) = journey_trips.get(item.ev.journey_id.as_str()).copied()
            && let Some(stop_pos) = matcher.find_stop_pos_near(
                tt,
                tidx,
                item.cluster,
                item.event_kind,
                EpochSec::new(item.ev.time_schedule_epoch),
                DEFAULT_TRIP_MATCH_TOLERANCE_SEC,
            )
        {
            item.matched.push(crate::crosswalk::TripMatch {
                trip_idx: tidx,
                stop_pos,
            });
        }
    }

    for ResolvedEvent {
        ev,
        cluster,
        resolved_stop,
        delay_sec,
        event_kind,
        matched,
    } in resolved_events
    {
        if matched.is_empty() {
            if ev.is_extra {
                record_extra_trip(
                    &mut overlay,
                    &feed_id,
                    ev,
                    resolved_stop,
                    delay_sec,
                    &mut stats,
                );
            } else {
                stats.unmatched_entries = stats.unmatched_entries.saturating_add(1);
            }
            continue;
        }

        for m in matched {
            let tidx = m.trip_idx;
            let pos = m.stop_pos;
            let ev_rank = ev.time_type.rank();
            let n_stops = tt.stop_times_of_trip(tidx).len();
            let static_platform = tt
                .stops_of_trip(tidx)
                .get(pos)
                .and_then(|&s| tt.stop(s))
                .and_then(|s| clean_platform_label(s.platform_code.as_deref()));
            // Prefer OpenBoards' own per-journey `platformSchedule.name` over
            // static `stop.platform_code` (which is always `None` on `gtfs.de` and
            // may differ from a specific train run's planned track on DELFI).
            let sched_platform = ev
                .platform_schedule_name
                .as_deref()
                .or(static_platform.as_deref());
            let live_platform = ev.platform_name.as_deref();
            let track_changed = match (sched_platform, live_platform) {
                (Some(s), Some(l)) => normalize_platform_base(s) != normalize_platform_base(l),
                _ => false,
            };
            if track_changed {
                stats.platform_swaps = stats.platform_swaps.saturating_add(1);
            }

            let trip_rt = overlay.trips.entry(tidx).or_insert_with(|| TripRt {
                trip_delay_sec: None,
                state: RealtimeState::NoData,
                stop_events: vec![StopEventRt::NO_DATA; n_stops],
                update_ts: Some(fetched_ts),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            });
            if trip_rt.stop_events.len() < n_stops {
                trip_rt.stop_events.resize(n_stops, StopEventRt::NO_DATA);
            }
            trip_rt.update_ts = Some(fetched_ts);

            let rank_key = (tidx, pos, ev.direction);
            let prev_rank = best_event_rank.get(&rank_key).copied();
            let wins_rank = prev_rank.is_none_or(|pr| ev_rank >= pr);
            let supersedes_cancel = !ev.journey_cancelled
                && !ev.stop_cancelled
                && delay_sec.is_some()
                && matches!(cancel_rank.get(&tidx).copied(), Some(cr) if ev.time_type == TimeType::Real && ev_rank > cr);

            if ev.journey_cancelled {
                let cur_cr = cancel_rank.get(&tidx).copied().unwrap_or(0);
                if trip_rt.state != RealtimeState::Cancelled {
                    stats.trip_cancels = stats.trip_cancels.saturating_add(1);
                }
                trip_rt.state = RealtimeState::Cancelled;
                trip_rt.trip_delay_sec = None;
                cancel_rank.insert(tidx, cur_cr.max(ev_rank));
            } else if ev.stop_cancelled {
                if wins_rank && let Some(slot) = trip_rt.stop_events.get_mut(pos) {
                    let opp_dir = match ev.direction {
                        BoardDirection::Departure => BoardDirection::Arrival,
                        BoardDirection::Arrival => BoardDirection::Departure,
                    };
                    dir_skipped_rank.insert(rank_key, ev_rank);
                    dir_running.remove(&rank_key);
                    let opp_running = dir_running.contains(&(tidx, pos, opp_dir));
                    if opp_running {
                        // Preserve the running opposite side at a differingOrigin
                        // (arrival cancelled, departure running) or differingDestination
                        // (arrival running, departure cancelled).
                        let (arr_d, dep_d) = match ev.direction {
                            BoardDirection::Departure => (slot.arr_delay_sec, None),
                            BoardDirection::Arrival => (None, slot.dep_delay_sec),
                        };
                        let mut next_ev = StopEventRt::from_delays(arr_d, dep_d);
                        next_ev.track_changed = slot.track_changed;
                        if next_ev.track_changed && next_ev.state == RealtimeState::NoData {
                            next_ev.state = RealtimeState::TrackChanged;
                        }
                        *slot = next_ev;
                    } else {
                        if slot.state != RealtimeState::Skipped {
                            stats.stop_skips = stats.stop_skips.saturating_add(1);
                        }
                        *slot = StopEventRt {
                            arr_delay_sec: None,
                            dep_delay_sec: None,
                            state: RealtimeState::Skipped,
                            track_changed: false,
                            uncertainty_sec: None,
                        };
                    }
                    best_event_rank.insert(rank_key, ev_rank);
                }
            } else if wins_rank && let Some(slot) = trip_rt.stop_events.get_mut(pos) {
                // Keep a stop-level Skipped sticky only for the *same* direction unless
                // strictly higher-rank REAL supersedes it. At a differingOrigin (arr
                // cancelled, dep running) or differingDestination (arr running, dep
                // cancelled), the running direction must not be blocked by the opposite
                // direction's cancellation.
                let same_dir_skip_rank = dir_skipped_rank.get(&rank_key).copied();
                let may_override_skip = match same_dir_skip_rank {
                    None => true,
                    Some(sr) => ev.time_type == TimeType::Real && ev_rank > sr,
                };
                let has_running_signal =
                    delay_sec.is_some() || track_changed || ev.time_type != TimeType::Schedule;
                if may_override_skip && (has_running_signal || slot.state != RealtimeState::Skipped)
                {
                    if has_running_signal {
                        dir_skipped_rank.remove(&rank_key);
                        dir_running.insert(rank_key);
                    }
                    if slot.state == RealtimeState::Skipped {
                        stats.stop_skips = stats.stop_skips.saturating_sub(1);
                    }
                    let (arr_d, dep_d) = match ev.direction {
                        BoardDirection::Departure => {
                            (slot.arr_delay_sec, delay_sec.or(slot.dep_delay_sec))
                        }
                        BoardDirection::Arrival => {
                            (delay_sec.or(slot.arr_delay_sec), slot.dep_delay_sec)
                        }
                    };
                    let mut next_ev = StopEventRt::from_delays(arr_d, dep_d);
                    next_ev.track_changed = slot.track_changed || track_changed;
                    if next_ev.track_changed && next_ev.state == RealtimeState::NoData {
                        next_ev.state = RealtimeState::TrackChanged;
                    }
                    *slot = next_ev;
                    if delay_sec.is_some() || track_changed {
                        best_event_rank.insert(rank_key, ev_rank);
                    }
                }
            }

            // Always record directional departure/arrival platform overrides when live platform
            // is known so a shunted departure track never leaks into arrival lookups (or vice versa).
            if let Some(live) = live_platform
                && wins_rank
                && let Ok(pos_u32) = u32::try_from(pos)
            {
                match ev.direction {
                    BoardDirection::Departure => {
                        upsert_pos_override(&mut trip_rt.dep_track_overrides, pos_u32, live);
                    }
                    BoardDirection::Arrival => {
                        upsert_pos_override(&mut trip_rt.arr_track_overrides, pos_u32, live);
                    }
                }
                if track_changed || static_platform.is_none() {
                    upsert_pos_override(&mut trip_rt.track_overrides, pos_u32, live);
                }
                let prov = rtr_timetable::OverrideProvenance {
                    source_id: feed_id.to_string(),
                    license_tag: rtr_core::COMMERCIAL_GATED_TAG.to_string(),
                    recorded_at: Some(fetched_ts),
                };
                if let Some((_, existing_p)) = trip_rt
                    .track_override_provenance
                    .iter_mut()
                    .find(|(p, _)| *p == pos_u32)
                {
                    *existing_p = prov;
                } else {
                    trip_rt.track_override_provenance.push((pos_u32, prov));
                }
            }

            // Populate live quay IFOPT IDs strictly separate from `track_overrides`
            // so UI `Gl.` labels never leak raw IFOPTs.
            if let Some(ref ifopt) = ev.platform_ifopt
                && wins_rank
                && let Ok(pos_u32) = u32::try_from(pos)
            {
                upsert_pos_override(&mut trip_rt.platform_ifopt_overrides, pos_u32, ifopt);
            }

            // Propagate vehicleSequenceAvailable and coupling/replacement hints.
            trip_rt.vehicle_sequence_available = Some(
                trip_rt.vehicle_sequence_available.unwrap_or(false)
                    || ev.vehicle_sequence_available,
            );
            // Propagate live numeric train number strictly for long-distance
            // Fernverkehr runs (never regional `RE`/`RB`/`S`/`MEX`, and never
            // from dual-branded `category="RE"` entries such as `RE IC87 50185`).
            if wins_rank
                && let Some(raw_num) = ev.train_number.as_deref()
                && let Some(tr_cls) = tt
                    .trip(tidx)
                    .and_then(|tr| tt.line(tr.line))
                    .filter(|l| l.is_long_distance)
                    .map(|l| l.service_class.as_str())
                && let Some(value) =
                    crate::crosswalk::format_fv_train_number_override(&ev.category, raw_num, tr_cls)
            {
                trip_rt.train_number_override = Some(value);
                trip_rt.train_number_provenance = Some(rtr_timetable::OverrideProvenance {
                    source_id: feed_id.to_string(),
                    license_tag: rtr_core::COMMERCIAL_GATED_TAG.to_string(),
                    recorded_at: Some(fetched_ts),
                });
            }
            if let Ok(pos_u32) = u32::try_from(pos) {
                for nh in &ev.coupling_hints {
                    let matched_partner_trip = if nh.kind == RtCouplingKind::TravelsWith
                        && (!nh.partner_category.is_empty() || nh.partner_line.is_some())
                    {
                        matcher
                            .match_trip(
                                tt,
                                &TripMatchKey {
                                    service_date: ev.service_date,
                                    category: &nh.partner_category,
                                    train_number: nh.partner_number.as_deref(),
                                    line_name: nh.partner_line.as_deref(),
                                    cluster,
                                    sched_epoch_sec: ev.time_schedule_epoch,
                                    event_kind,
                                    tolerance_sec: DEFAULT_TRIP_MATCH_TOLERANCE_SEC,
                                },
                            )
                            .map(|pm| pm.trip_idx)
                    } else {
                        None
                    };
                    if nh.kind == RtCouplingKind::TravelsWith
                        && let Some(pnum) = nh.partner_number.as_deref()
                        && let Some(tr_cls) = tt
                            .trip(tidx)
                            .and_then(|tr| tt.line(tr.line))
                            .filter(|l| l.is_long_distance)
                            .map(|l| l.service_class.as_str())
                    {
                        let pcat = if nh.partner_category.is_empty() {
                            tr_cls
                        } else {
                            nh.partner_category.as_str()
                        };
                        if let Some(coupled_num) =
                            crate::crosswalk::format_fv_train_number_override(pcat, pnum, tr_cls)
                            && !trip_rt.coupled_train_numbers.contains(&coupled_num)
                        {
                            trip_rt.coupled_train_numbers.push(coupled_num);
                        }
                    }
                    if let Some(existing) = trip_rt.coupling_hints.iter_mut().find(|h| {
                        h.kind == nh.kind
                            && h.at_pos == pos_u32
                            && h.partner_category == nh.partner_category
                            && h.partner_number == nh.partner_number
                            && h.partner_line == nh.partner_line
                    }) {
                        if existing.partner_dest_eva.is_none() {
                            existing.partner_dest_eva = nh.partner_dest_eva.clone();
                        }
                        if existing.separation_eva.is_none() {
                            existing.separation_eva = nh.separation_eva.clone();
                        }
                        if existing.matched_partner_trip.is_none() {
                            existing.matched_partner_trip = matched_partner_trip;
                        }
                    } else {
                        trip_rt.coupling_hints.push(RtCouplingHint {
                            kind: nh.kind,
                            at_pos: pos_u32,
                            partner_category: nh.partner_category.clone(),
                            partner_number: nh.partner_number.clone(),
                            partner_line: nh.partner_line.clone(),
                            partner_dest_eva: nh.partner_dest_eva.clone(),
                            separation_eva: nh.separation_eva.clone(),
                            matched_partner_trip,
                        });
                    }
                }
            }

            // Keep journey_cancelled sticky within the sweep unless strictly higher-rank
            // REAL telemetry supersedes a lower-rank (SCHEDULE/PREVIEW) cancel.
            if supersedes_cancel {
                cancel_rank.remove(&tidx);
                trip_rt.state =
                    recompute_trip_state(&trip_rt.stop_events, &trip_rt.track_overrides);
            } else if !ev.journey_cancelled && trip_rt.state != RealtimeState::Cancelled {
                trip_rt.state =
                    recompute_trip_state(&trip_rt.stop_events, &trip_rt.track_overrides);
            }

            overlay.set_stop_provenance(
                tidx,
                pos,
                StopProvenance {
                    obs_ts: Some(fetched_ts),
                    source_id: Some(feed_id.clone()),
                    license_tag: Some(COMMERCIAL_GATED_TAG.to_string()),
                },
            );
        }
    }

    // Persist directional partial-stop skips (`differingOrigin` / `differingDestination`)
    // so a running opposite-direction event (e.g. Arrival `la=0.0` at Stuttgart Hbf)
    // never silently erases a cancelled departure (`MEX18 19342`, `MEX12 19344`).
    for &(tidx, pos, dir) in dir_skipped_rank.keys() {
        let Ok(pos_u32) = u32::try_from(pos) else {
            continue;
        };
        match dir {
            BoardDirection::Departure => overlay.set_dep_skipped(tidx, pos_u32, true),
            BoardDirection::Arrival => overlay.set_arr_skipped(tidx, pos_u32, true),
        }
    }

    // Count unique matched trips (not raw event count).
    stats.matched_trips = overlay.trips.len() as u64;

    overlay.feed_meta.push(FeedRtMeta {
        feed_id,
        feed_idx: None,
        feed_timestamp: Some(fetched_ts),
        last_fetched_ts: fetched_ts,
        last_entity_change_ts,
        payload_sha256: canonical_sha256.clone(),
        entity_count: stats.deduped_entries,
        matched_trips: stats.matched_trips,
        unmatched_entities: stats.unmatched_entries,
        added_trips: stats.extra_trips,
        cancelled_trips: stats.trip_cancels,
        license_tag: Some(COMMERCIAL_GATED_TAG.to_string()),
    });

    overlay.rebuild_fast_index(tt.n_trips());
    health.update_from_overlay(tt, &overlay, fetched_ts);

    OpenBoardsOverlayResult {
        overlay,
        stats,
        canonical_sha256,
    }
}

fn resolve_board_stop(
    ev: &NormalizedBoardEvent,
    crosswalk: &StationCrosswalk,
    resolver: &TieredStopResolver,
    stats: &mut OpenBoardsDecodeStats,
) -> Option<(ClusterIdx, Option<StopIdx>)> {
    let is_sub_eva = crosswalk.hub(&ev.eva_number).is_none();
    // 1. Try exact platform IFOPT (preserves tief/surface level), then stopPlace IFOPT.
    let best_ifopt = ev
        .platform_ifopt
        .as_deref()
        .or(ev.stop_place_ifopt.as_deref());
    if let StopResolveOutcome::Resolved { cluster, stop, .. } = resolver.resolve(
        Some(&ev.eva_number),
        best_ifopt,
        ev.stop_place_name.as_deref(),
        None,
        crosswalk,
    ) {
        if is_sub_eva {
            stats.sub_eva_resolved = stats.sub_eva_resolved.saturating_add(1);
        }
        return Some((cluster, stop));
    }

    // 2. For DIRECT sub-EVAs (e.g. 8098160, 8089021, 8098105), fall back to the
    //    strictly single-hub parent context when available.
    if let Some(ref parent_eva) = ev.single_hub_parent_eva
        && parent_eva != &ev.eva_number
        && let StopResolveOutcome::Resolved { cluster, stop, .. } = resolver.resolve(
            Some(parent_eva),
            ev.platform_ifopt.as_deref(),
            None,
            None,
            crosswalk,
        )
    {
        stats.sub_eva_resolved = stats.sub_eva_resolved.saturating_add(1);
        return Some((cluster, stop));
    }

    None
}

fn record_extra_trip(
    overlay: &mut RtOverlay,
    feed_id: &FeedId,
    ev: &NormalizedBoardEvent,
    resolved_stop: Option<StopIdx>,
    delay_sec: Option<i32>,
    stats: &mut OpenBoardsDecodeStats,
) {
    let Ok(rt_trip_id) = TripId::new(&ev.journey_id) else {
        stats.unmatched_entries = stats.unmatched_entries.saturating_add(1);
        return;
    };
    let Ok(origin_stop) = StopId::new(ev.origin_eva.as_deref().unwrap_or(&ev.eva_number))
        .or_else(|_| StopId::new(&ev.eva_number))
    else {
        stats.unmatched_entries = stats.unmatched_entries.saturating_add(1);
        return;
    };
    let dest_stop = ev
        .dest_eva
        .as_deref()
        .and_then(|s| StopId::new(s).ok())
        .unwrap_or_else(|| origin_stop.clone());
    let Some(sdate) = ev.service_date else {
        stats.unmatched_entries = stats.unmatched_entries.saturating_add(1);
        return;
    };
    let first_dep =
        SchedEpoch::from_utc(ev.scheduled_start_epoch.unwrap_or(ev.time_schedule_epoch));
    let line_token = ev.line_name.clone().unwrap_or_else(|| ev.category.clone());
    let sig = AddedTripSignature {
        service_date: sdate,
        service_class: ev.category.clone(),
        line_token,
        origin_stop,
        dest_stop,
        first_dep,
    };

    let mut stops = Vec::new();
    let mut sched_times = Vec::new();
    let mut rt_events = Vec::new();
    if let Some(sidx) = resolved_stop {
        let sched = SchedEpoch::from_utc(ev.time_schedule_epoch);
        let stop_ev = if ev.stop_cancelled || ev.journey_cancelled {
            StopEventRt {
                arr_delay_sec: None,
                dep_delay_sec: None,
                state: RealtimeState::Skipped,
                track_changed: false,
                uncertainty_sec: None,
            }
        } else {
            let (a, d) = match ev.direction {
                BoardDirection::Departure => (None, delay_sec),
                BoardDirection::Arrival => (delay_sec, None),
            };
            StopEventRt::from_delays(a, d)
        };
        stops.push(sidx);
        sched_times.push(StopTime {
            arr: sched,
            dep: sched,
            seq: 1,
            pickup: ev.direction == BoardDirection::Departure,
            drop_off: ev.direction == BoardDirection::Arrival,
        });
        rt_events.push(stop_ev);
    }

    let state = if ev.journey_cancelled {
        RealtimeState::Cancelled
    } else {
        RealtimeState::Added
    };
    let idx = overlay.added_trips.len();
    overlay.added_by_signature.entry(sig.clone()).or_insert(idx);
    overlay.added_trips.push(AddedTrip {
        rt_trip_id,
        feed: feed_id.clone(),
        signature: sig,
        line: None,
        stops,
        sched_times,
        rt_events,
        state,
        matched_static: None,
    });
    stats.extra_trips = stats.extra_trips.saturating_add(1);
}

fn recompute_trip_state(
    stop_events: &[StopEventRt],
    track_overrides: &[(u32, String)],
) -> RealtimeState {
    let mut max_pos: Option<i32> = None;
    let mut min_neg: Option<i32> = None;
    let mut any_track = !track_overrides.is_empty();
    let mut any_scheduled = false;
    for ev in stop_events {
        if ev.is_unavailable() || ev.state == RealtimeState::NoData {
            continue;
        }
        any_track |= ev.track_changed || ev.state == RealtimeState::TrackChanged;
        any_scheduled |= ev.state == RealtimeState::Scheduled;
        for d in [ev.arr_delay_sec, ev.dep_delay_sec].into_iter().flatten() {
            if d > 0 {
                max_pos = Some(max_pos.map_or(d, |c| c.max(d)));
            } else if d < 0 {
                min_neg = Some(min_neg.map_or(d, |c| c.min(d)));
            }
        }
    }
    if let Some(d) = max_pos {
        RealtimeState::Delayed(d)
    } else if let Some(d) = min_neg {
        RealtimeState::Early(d)
    } else if any_track {
        RealtimeState::TrackChanged
    } else if any_scheduled {
        RealtimeState::Scheduled
    } else {
        RealtimeState::NoData
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use rtr_core::{ClusterEpoch, LevelTag, OpenLicense, RouteId, TzId};
    use rtr_timetable::{
        LocationKind, RawLine, RawStop, RawTrip, TimetableBuilder, TransferPolicy, TripIdx,
    };
    use std::io::Write;
    use std::path::Path;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn load_fixture(name: &str) -> String {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/openboards")
            .join(name);
        std::fs::read_to_string(p).unwrap()
    }

    fn make_ffm_timetable(with_platform_codes: bool) -> (Timetable, TripIdx, TripIdx, TripIdx) {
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
        let ffm_p8 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:06412:10:15:3").unwrap(),
                name: "Frankfurt (Main) Hbf".into(),
                lat: 50.107149,
                lon: 8.663785,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: with_platform_codes.then(|| "8".into()),
                global_ref: Some("8000105".into()),
            })
            .unwrap();
        let ffm_tief = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:06412:10:101:1").unwrap(),
                name: "Frankfurt (Main) Hbf tief".into(),
                lat: 50.107150,
                lon: 8.663790,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Tief,
                platform_code: with_platform_codes.then(|| "101".into()),
                global_ref: Some("8098105".into()),
            })
            .unwrap();
        let dest = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08222:2417:1:2").unwrap(),
                name: "Mannheim Hbf".into(),
                lat: 49.479354,
                lon: 8.468921,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: with_platform_codes.then(|| "2".into()),
                global_ref: Some("8000244".into()),
            })
            .unwrap();

        let re60 = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("R_RE60").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "RE 60".into(),
                long_name: String::new(),
                route_type: 106,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        let rb10 = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("R_RB10").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "RB 10".into(),
                long_name: String::new(),
                route_type: 106,
                service_class: "RB".into(),
                is_long_distance: false,
            })
            .unwrap();
        let re14 = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("R_RE14").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "RE 14".into(),
                long_name: String::new(),
                route_type: 106,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();

        let d = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();
        let mk_ts =
            |s: &str| SchedEpoch::from_utc(DateTime::parse_from_rfc3339(s).unwrap().timestamp());
        // Fixture RE60: dep 2026-12-23T20:34:00+01:00 -> 20:40:00+01:00 (+360s)
        let t_re60 = TripId::new("T_RE60").unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: re60,
            id: t_re60.clone(),
            service_date: d,
            short_name: "4681".into(),
            headsign: "Mannheim".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    ffm_p8,
                    StopTime {
                        arr: mk_ts("2026-12-23T20:34:00+01:00"),
                        dep: mk_ts("2026-12-23T20:34:00+01:00"),
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    dest,
                    StopTime {
                        arr: mk_ts("2026-12-23T21:15:00+01:00"),
                        dep: mk_ts("2026-12-23T21:15:00+01:00"),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        // Fixture RB10 (journeyCancelled): dep 2026-12-23T20:53:00+01:00
        let t_rb10 = TripId::new("T_RB10").unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: rb10,
            id: t_rb10.clone(),
            service_date: d,
            short_name: "25032".into(),
            headsign: "Neuwied".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    ffm_p8,
                    StopTime {
                        arr: mk_ts("2026-12-23T20:53:00+01:00"),
                        dep: mk_ts("2026-12-23T20:53:00+01:00"),
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    dest,
                    StopTime {
                        arr: mk_ts("2026-12-23T21:55:00+01:00"),
                        dep: mk_ts("2026-12-23T21:55:00+01:00"),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        // Fixture RE14 (platform swap 2 -> 3): dep 2026-12-23T20:38:00+01:00
        let t_re14 = TripId::new("T_RE14").unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: re14,
            id: t_re14.clone(),
            service_date: d,
            short_name: "4759".into(),
            headsign: "Mannheim".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    ffm_tief,
                    StopTime {
                        arr: mk_ts("2026-12-23T20:38:00+01:00"),
                        dep: mk_ts("2026-12-23T20:38:00+01:00"),
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    dest,
                    StopTime {
                        arr: mk_ts("2026-12-23T21:30:00+01:00"),
                        dep: mk_ts("2026-12-23T21:30:00+01:00"),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        (
            tt.clone(),
            tt.trip_idx(&t_re60, d).unwrap(),
            tt.trip_idx(&t_rb10, d).unwrap(),
            tt.trip_idx(&t_re14, d).unwrap(),
        )
    }

    type MockResponse = (u16, Vec<(&'static str, String)>, Vec<u8>);

    async fn spawn_mock_server(responses: Vec<MockResponse>) -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let rec_clone = Arc::clone(&recorded);
        tokio::spawn(async move {
            for (status, headers, body) in responses {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(buf.get(..n).unwrap_or(&[])).to_string();
                rec_clone.lock().unwrap().push(req);
                let mut head = format!(
                    "HTTP/1.1 {status} OK\r\nContent-Length: {}\r\nConnection: close\r\n",
                    body.len()
                );
                for (k, v) in headers {
                    head.push_str(&format!("{k}: {v}\r\n"));
                }
                head.push_str("\r\n");
                let _ = sock.write_all(head.as_bytes()).await;
                let _ = sock.write_all(&body).await;
                let _ = sock.shutdown().await;
            }
        });
        (format!("http://{addr}/v1"), recorded)
    }

    #[test]
    fn secrets_are_redacted_in_debug() {
        let cfg = OpenBoardsConfig::new(
            OpenBoardsApiKey::new("super-secret-api-key"),
            OpenBoardsClientId::new("super-secret-client-id"),
        );
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("super-secret-api-key"));
        assert!(!dbg.contains("super-secret-client-id"));
        assert!(dbg.contains("<redacted>"));
    }

    #[test]
    fn decodes_phase0_fixtures_with_all_neon_guards() {
        let dep_resp: BoardResponse =
            serde_json::from_str(&load_fixture("departures_sample.json")).unwrap();
        let arr_resp: BoardResponse =
            serde_json::from_str(&load_fixture("arrivals_sample.json")).unwrap();
        assert_eq!(dep_resp.departures.len(), 7);
        assert_eq!(arr_resp.arrivals.len(), 3);
        assert!(!dep_resp.messages.is_empty());
        assert!(!dep_resp.stations.is_empty());
        assert!(!dep_resp.stop_places.is_empty());
        assert!(!dep_resp.administrations.is_empty());
        // Uppercase journeyID parsed cleanly in travelsWith / continuationFor.
        assert!(
            dep_resp
                .departures
                .iter()
                .flat_map(|d| d.travels_with.iter().chain(d.continuation_for.iter()))
                .any(|c| c.journey_id.is_some())
        );

        let (tt, t_re60, t_rb10, t_re14) = make_ffm_timetable(true);
        let mut cw = StationCrosswalk::load_hubs_json_file(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/openboards_hubs.json"),
        )
        .unwrap();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut health = HealthCounters::new(900);
        let now = EpochSec::new(1_766_518_500);

        let batches = vec![
            GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
                direction: BoardDirection::Departure,
                requested_evas: vec!["8000105".into()],
                board_config: BoardConfiguration::Direct,
                response: dep_resp,
                raw_sha256: "aa".repeat(32),
                truncated_types: vec![],
                elapsed: Duration::from_millis(5),
            }),
            GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
                direction: BoardDirection::Arrival,
                requested_evas: vec!["8000105".into()],
                board_config: BoardConfiguration::Direct,
                response: arr_resp,
                raw_sha256: "bb".repeat(32),
                truncated_types: vec![],
                elapsed: Duration::from_millis(5),
            }),
        ];

        let gated = decode_openboards_into_overlay(
            &batches,
            FeedId::new("openboards").unwrap(),
            now,
            &tt,
            &mut cw,
            &resolver,
            &matcher,
            &mut health,
            1,
        );
        assert_eq!(gated.license_tag(), COMMERCIAL_GATED_TAG);
        let res = gated.inner();
        assert!(res.overlay.contains_commercial_gated());
        assert_eq!(
            res.overlay
                .feed_meta
                .first()
                .unwrap()
                .license_tag
                .as_deref(),
            Some(COMMERCIAL_GATED_TAG)
        );
        // Non-unique departureId ("8000105_D_1") must NOT collapse all 7 rows!
        assert_eq!(res.stats.deduped_entries, 10);
        // RE60: +6 min (+360s)
        assert_eq!(res.overlay.dep_delay_sec(t_re60, 0), Some(360));
        // RB10: journeyCancelled -> Cancelled
        assert_eq!(res.overlay.trip_state(t_rb10), RealtimeState::Cancelled);
        // RE14: live platform 3 vs static platform 101 -> track_changed=true
        assert!(res.overlay.stop_event(t_re14, 0).track_changed);
        assert_eq!(res.overlay.live_track_at(t_re14, 0), Some("3"));
        // EXTRA ICE 2804 recorded in added_trips
        assert!(res.stats.extra_trips >= 1);
        assert!(
            res.overlay
                .stop_provenance_at(t_re60, 0)
                .unwrap()
                .is_commercial_gated()
        );
    }

    #[test]
    fn guards_missing_eva_sub_eva_dedup_precedence_downstream_cancel_and_clamps() {
        let (tt, t_re60, t_rb10, t_re14) = make_ffm_timetable(false);
        let mut cw = StationCrosswalk::load_hubs_json_file(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/openboards_hubs.json"),
        )
        .unwrap();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut health = HealthCounters::new(900);
        let now = EpochSec::new(1_766_518_500);

        let resp = BoardResponse {
            departures: vec![
                // 1) Missing evaNumber -> dropped & counted (NEVER batch[0])
                BoardEntry {
                    eva_number: None,
                    journey_id: Some("MISSING_EVA".into()),
                    time_schedule: Some("2026-12-23T20:34:00+01:00".into()),
                    time: Some("2026-12-23T20:40:00+01:00".into()),
                    ..Default::default()
                },
                // 2) Duplicate RE60: SCHEDULE (+1m) vs REAL (+4h, must win & NOT cap +3h!)
                BoardEntry {
                    departure_id: Some("DUP".into()),
                    eva_number: Some("8000105".into()),
                    journey_id: Some("J_RE60".into()),
                    time_schedule: Some("2026-12-23T20:34:00+01:00".into()),
                    time: Some("2026-12-23T20:35:00+01:00".into()),
                    time_type: Some("SCHEDULE".into()),
                    platform: Some(PlatformField::Name("6D-F".into())),
                    platform_schedule: Some(PlatformField::Name("6".into())),
                    transport: Some(TransportInfo {
                        category: Some("RE".into()),
                        journey_number: Some(4681),
                        line: Some(LineInfo {
                            name: Some("RE60".into()),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                BoardEntry {
                    departure_id: Some("DUP".into()),
                    eva_number: Some("8000105".into()),
                    journey_id: Some("J_RE60".into()),
                    time_schedule: Some("2026-12-23T20:34:00+01:00".into()),
                    time: Some("2026-12-24T00:34:00+01:00".into()), // +4h = +14400s
                    time_type: Some("REAL".into()),
                    platform: Some(PlatformField::Name("6D-F".into())),
                    platform_schedule: Some(PlatformField::Name("6".into())),
                    transport: Some(TransportInfo {
                        category: Some("RE".into()),
                        journey_number: Some(4681),
                        line: Some(LineInfo {
                            name: Some("RE60".into()),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                // 3) Downstream-only destination.cancelled must NOT cancel/skip current hub stop
                BoardEntry {
                    eva_number: Some("8000105".into()),
                    journey_id: Some("J_RB10".into()),
                    time_schedule: Some("2026-12-23T20:53:00+01:00".into()),
                    time: Some("2026-12-23T20:30:00+01:00".into()), // -23m -> clamped!
                    time_type: Some("PREVIEW".into()),
                    cancelled: false,
                    journey_info: Some(JourneyInfo {
                        journey_cancelled: false,
                        destination: Some(StopPlaceRef {
                            eva_number: Some("8000276".into()),
                            cancelled: true,
                        }),
                        ..Default::default()
                    }),
                    transport: Some(TransportInfo {
                        category: Some("RB".into()),
                        journey_number: Some(25032),
                        line: Some(LineInfo {
                            name: Some("RB10".into()),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                // 4) DIRECT sub-EVA 8098105 (tief) resolved via platform.ifopt, preserving level
                BoardEntry {
                    eva_number: Some("8098105".into()),
                    journey_id: Some("J_RE14".into()),
                    time_schedule: Some("2026-12-23T20:38:00+01:00".into()),
                    time: Some("2026-12-23T20:39:00+01:00".into()),
                    time_type: Some("PREVIEW".into()),
                    cancelled: true, // stop-level Skipped only
                    platform: Some(PlatformField::Object {
                        name: Some("101".into()),
                        ifopt: Some("de:06412:10:101:1".into()),
                    }),
                    transport: Some(TransportInfo {
                        category: Some("RE".into()),
                        journey_number: Some(4759),
                        line: Some(LineInfo {
                            name: Some("RE14".into()),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        let batches = vec![GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
            direction: BoardDirection::Departure,
            requested_evas: vec!["8000105".into()],
            board_config: BoardConfiguration::Direct,
            response: resp,
            raw_sha256: "cc".repeat(32),
            truncated_types: vec![],
            elapsed: Duration::from_millis(1),
        })];
        let res = decode_openboards_into_overlay(
            &batches,
            FeedId::new("openboards").unwrap(),
            now,
            &tt,
            &mut cw,
            &resolver,
            &matcher,
            &mut health,
            1,
        );
        let inner = res.inner();
        assert_eq!(inner.stats.dropped_missing_eva, 1);
        assert_eq!(inner.stats.downstream_only_cancels, 1);
        assert_eq!(inner.stats.early_clamped, 1);
        assert_eq!(inner.stats.sub_eva_resolved, 1);
        assert_eq!(inner.stats.stop_skips, 1);
        assert_eq!(inner.stats.trip_cancels, 0);
        // REAL won over SCHEDULE and +14400s (+4h) was NOT capped.
        assert_eq!(inner.overlay.dep_delay_sec(t_re60, 0), Some(14_400));
        // "6D-F" vs "6" -> base match -> track_changed=false, still displayed in track_overrides.
        assert!(!inner.overlay.stop_event(t_re60, 0).track_changed);
        assert_eq!(inner.overlay.live_track_at(t_re60, 0), Some("6D-F"));
        // Downstream-only cancel kept RB10 non-cancelled and clamped -23m to None.
        assert_ne!(inner.overlay.trip_state(t_rb10), RealtimeState::Cancelled);
        assert_eq!(inner.overlay.dep_delay_sec(t_rb10, 0), None);
        // Stop-level cancel marked RE14 stop 0 Skipped (not whole trip Cancelled).
        assert_eq!(
            inner.overlay.stop_event(t_re14, 0).state,
            RealtimeState::Skipped
        );
        assert_ne!(inner.overlay.trip_state(t_re14), RealtimeState::Cancelled);
    }

    #[test]
    fn differing_origin_arrival_cancel_does_not_skip_running_departure() {
        // Reproduces live ICE 1555 (5kk6) at Frankfurt(Main)Hbf (8000105):
        // OpenBoards emits Arrival cancelled=true (SCHEDULE) and Departure
        // cancelled=false (PREVIEW, delay=0) at the same stop (pos=0).
        // Test BOTH batch orders so order-independence holds, plus symmetric
        // differingDestination (Arrival running, Departure cancelled) and
        // full both-direction cancellation (both cancelled -> Skipped).
        let (tt, t_re60, t_rb10, t_re14) = make_ffm_timetable(false);
        let mk_transport = |cat: &str, num: i64, line: &str| TransportInfo {
            category: Some(cat.into()),
            journey_number: Some(num),
            line: Some(LineInfo {
                name: Some(line.into()),
            }),
            ..Default::default()
        };
        let mk_batch = |direction: BoardDirection, resp: BoardResponse| {
            GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
                direction,
                requested_evas: vec!["8000105".into()],
                board_config: BoardConfiguration::Direct,
                response: resp,
                raw_sha256: "test".into(),
                truncated_types: Vec::new(),
                elapsed: Duration::ZERO,
            })
        };
        let arr_cancel_re60 = BoardEntry {
            arrival_id: Some("A_RE60".into()),
            eva_number: Some("8000105".into()),
            journey_id: Some("J_RE60".into()),
            time_schedule: Some("2026-12-23T20:34:00+01:00".into()),
            time: Some("2026-12-23T20:34:00+01:00".into()),
            time_type: Some("SCHEDULE".into()),
            cancelled: true,
            transport: Some(mk_transport("RE", 4681, "RE60")),
            ..Default::default()
        };
        let dep_run_re60 = BoardEntry {
            departure_id: Some("D_RE60".into()),
            eva_number: Some("8000105".into()),
            journey_id: Some("J_RE60".into()),
            time_schedule: Some("2026-12-23T20:34:00+01:00".into()),
            time: Some("2026-12-23T20:34:00+01:00".into()),
            time_type: Some("PREVIEW".into()),
            cancelled: false,
            platform: Some(PlatformField::Name("8".into())),
            transport: Some(mk_transport("RE", 4681, "RE60")),
            ..Default::default()
        };
        let arr_run_rb10 = BoardEntry {
            arrival_id: Some("A_RB10".into()),
            eva_number: Some("8000105".into()),
            journey_id: Some("J_RB10".into()),
            time_schedule: Some("2026-12-23T20:53:00+01:00".into()),
            time: Some("2026-12-23T20:54:00+01:00".into()),
            time_type: Some("PREVIEW".into()),
            cancelled: false,
            transport: Some(mk_transport("RB", 25032, "RB10")),
            ..Default::default()
        };
        let dep_cancel_rb10 = BoardEntry {
            departure_id: Some("D_RB10".into()),
            eva_number: Some("8000105".into()),
            journey_id: Some("J_RB10".into()),
            time_schedule: Some("2026-12-23T20:53:00+01:00".into()),
            time: Some("2026-12-23T20:53:00+01:00".into()),
            time_type: Some("SCHEDULE".into()),
            cancelled: true,
            transport: Some(mk_transport("RB", 25032, "RB10")),
            ..Default::default()
        };
        let arr_cancel_re14 = BoardEntry {
            arrival_id: Some("A_RE14".into()),
            eva_number: Some("8000105".into()),
            journey_id: Some("J_RE14".into()),
            time_schedule: Some("2026-12-23T20:38:00+01:00".into()),
            time: Some("2026-12-23T20:38:00+01:00".into()),
            time_type: Some("SCHEDULE".into()),
            cancelled: true,
            transport: Some(mk_transport("RE", 4759, "RE14")),
            ..Default::default()
        };
        let dep_cancel_re14 = BoardEntry {
            departure_id: Some("D_RE14".into()),
            eva_number: Some("8000105".into()),
            journey_id: Some("J_RE14".into()),
            time_schedule: Some("2026-12-23T20:38:00+01:00".into()),
            time: Some("2026-12-23T20:38:00+01:00".into()),
            time_type: Some("SCHEDULE".into()),
            cancelled: true,
            transport: Some(mk_transport("RE", 4759, "RE14")),
            ..Default::default()
        };

        for arr_first in [true, false] {
            let mut cw = StationCrosswalk::load_hubs_json_file(
                &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/openboards_hubs.json"),
            )
            .unwrap();
            let resolver = TieredStopResolver::build(&tt, &cw);
            let matcher = TripMatcher::build(&tt);
            let mut health = HealthCounters::new(900);
            let now = EpochSec::new(1_766_518_500);
            let b_arr = mk_batch(
                BoardDirection::Arrival,
                BoardResponse {
                    arrivals: vec![
                        arr_cancel_re60.clone(),
                        arr_run_rb10.clone(),
                        arr_cancel_re14.clone(),
                    ],
                    ..Default::default()
                },
            );
            let b_dep = mk_batch(
                BoardDirection::Departure,
                BoardResponse {
                    departures: vec![
                        dep_run_re60.clone(),
                        dep_cancel_rb10.clone(),
                        dep_cancel_re14.clone(),
                    ],
                    ..Default::default()
                },
            );
            let batches = if arr_first {
                vec![b_arr, b_dep]
            } else {
                vec![b_dep, b_arr]
            };
            let res = decode_openboards_into_overlay(
                &batches,
                FeedId::new("openboards").unwrap(),
                now,
                &tt,
                &mut cw,
                &resolver,
                &matcher,
                &mut health,
                1,
            );
            let ov = &res.inner().overlay;
            // differingOrigin: Departure stays running (not Skipped), Arrival delay cleared.
            let ev_re60 = ov.stop_event(t_re60, 0);
            assert_ne!(
                ev_re60.state,
                RealtimeState::Skipped,
                "arr_first={arr_first}"
            );
            assert_eq!(ev_re60.dep_delay_sec, Some(0), "arr_first={arr_first}");
            assert_eq!(ev_re60.arr_delay_sec, None, "arr_first={arr_first}");
            assert!(ov.is_arr_skipped(t_re60, 0), "arr_first={arr_first}");
            assert!(!ov.is_dep_skipped(t_re60, 0), "arr_first={arr_first}");
            // differingDestination: Arrival stays running (not Skipped), Departure delay cleared
            // AND directional departure skip preserved so /api/departures marks it cancelled.
            let ev_rb10 = ov.stop_event(t_rb10, 0);
            assert_ne!(
                ev_rb10.state,
                RealtimeState::Skipped,
                "arr_first={arr_first}"
            );
            assert_eq!(ev_rb10.arr_delay_sec, Some(60), "arr_first={arr_first}");
            assert_eq!(ev_rb10.dep_delay_sec, None, "arr_first={arr_first}");
            assert!(!ov.is_arr_skipped(t_rb10, 0), "arr_first={arr_first}");
            assert!(ov.is_dep_skipped(t_rb10, 0), "arr_first={arr_first}");
            // Both directions cancelled -> Skipped.
            assert_eq!(
                ov.stop_event(t_re14, 0).state,
                RealtimeState::Skipped,
                "arr_first={arr_first}"
            );
            assert_eq!(res.inner().stats.stop_skips, 1, "arr_first={arr_first}");
        }

        // Bare SCHEDULE (delay_sec=None, track_changed=false) on the opposite side must NOT
        // wipe out a real stop-level Skipped in either batch order.
        let dep_bare_sched_re14 = BoardEntry {
            departure_id: Some("D_RE14_SCHED".into()),
            eva_number: Some("8000105".into()),
            journey_id: Some("J_RE14".into()),
            time_schedule: Some("2026-12-23T20:38:00+01:00".into()),
            time: Some("2026-12-23T20:38:00+01:00".into()),
            time_type: Some("SCHEDULE".into()),
            cancelled: false,
            transport: Some(mk_transport("RE", 4759, "RE14")),
            ..Default::default()
        };
        for arr_first in [true, false] {
            let mut cw = StationCrosswalk::load_hubs_json_file(
                &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/openboards_hubs.json"),
            )
            .unwrap();
            let resolver = TieredStopResolver::build(&tt, &cw);
            let matcher = TripMatcher::build(&tt);
            let mut health = HealthCounters::new(900);
            let now = EpochSec::new(1_766_518_500);
            let b_arr = mk_batch(
                BoardDirection::Arrival,
                BoardResponse {
                    arrivals: vec![arr_cancel_re14.clone()],
                    ..Default::default()
                },
            );
            let b_dep = mk_batch(
                BoardDirection::Departure,
                BoardResponse {
                    departures: vec![dep_bare_sched_re14.clone()],
                    ..Default::default()
                },
            );
            let batches = if arr_first {
                vec![b_arr, b_dep]
            } else {
                vec![b_dep, b_arr]
            };
            let res = decode_openboards_into_overlay(
                &batches,
                FeedId::new("openboards").unwrap(),
                now,
                &tt,
                &mut cw,
                &resolver,
                &matcher,
                &mut health,
                1,
            );
            assert_eq!(
                res.inner().overlay.stop_event(t_re14, 0).state,
                RealtimeState::Skipped,
                "bare SCHEDULE must preserve Skipped, arr_first={arr_first}"
            );
            assert_eq!(res.inner().stats.stop_skips, 1, "arr_first={arr_first}");
        }
    }

    #[tokio::test]
    async fn loopback_gzip_truncation_direct_guard_429_and_401_circuit_breaker() {
        let mut payload = load_fixture("departures_sample.json");
        // Build a synthetic 50-entry CITY_TRAIN board to verify truncation detection.
        let mut v: serde_json::Value = serde_json::from_str(&payload).unwrap();
        let template = v.get("departures").and_then(|d| d.get(0)).cloned().unwrap();
        let mut deps = Vec::new();
        for i in 0..50 {
            let mut item = template.clone();
            if let Some(obj) = item.as_object_mut() {
                obj.insert(
                    "journeyId".to_string(),
                    serde_json::json!(format!("CITY-{i}")),
                );
                if let Some(tr) = obj.get_mut("transport").and_then(|t| t.as_object_mut()) {
                    tr.insert("type".to_string(), serde_json::json!("CITY_TRAIN"));
                }
            }
            deps.push(item);
        }
        if let Some(obj) = v.as_object_mut() {
            obj.insert("departures".to_string(), serde_json::Value::Array(deps));
        }
        payload = serde_json::to_string(&v).unwrap();
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(payload.as_bytes()).unwrap();
        let gz_bytes = enc.finish().unwrap();

        let (base_url, recorded) = spawn_mock_server(vec![
            (
                200,
                vec![
                    ("Content-Encoding", "gzip".into()),
                    ("x-ratelimit-remaining", "9".into()),
                ],
                gz_bytes,
            ),
            (429, vec![("Retry-After", "999".into())], b"{}".to_vec()),
            (401, vec![], b"{}".to_vec()),
        ])
        .await;

        let mut cfg = OpenBoardsConfig::new(
            OpenBoardsApiKey::new("test-key"),
            OpenBoardsClientId::new("test-client"),
        );
        cfg.base_url = base_url;
        cfg.allow_http_loopback = true;
        cfg.max_req_per_min = 55;
        cfg.max_burst = 10;
        let client = OpenBoardsClient::new(cfg).unwrap();
        let now = EpochSec::new(1_766_518_500);

        // Multi-hub DIRECT must be rejected client-side before hitting the server.
        assert!(matches!(
            client
                .fetch_departures(
                    &["8000105", "8011160"],
                    BoardConfiguration::Direct,
                    now,
                    TransportGroup::All
                )
                .await,
            Err(OpenBoardsError::InvalidConfig(_))
        ));

        // 200 gzip response + truncation detection (>= 50 CITY_TRAIN).
        let ok = client
            .fetch_departures(
                &["8000105"],
                BoardConfiguration::Direct,
                now,
                TransportGroup::All,
            )
            .await
            .unwrap();
        assert!(ok.inner().is_truncated());
        assert_eq!(ok.inner().truncated_types, vec!["CITY_TRAIN"]);

        // Verify request sent DB headers, boardConfigurations inside stopPlaceOrStation, and timeWindow.{timeStart,timeEnd}.
        let first_req = recorded
            .lock()
            .unwrap()
            .first()
            .unwrap()
            .to_ascii_lowercase();
        assert!(first_req.contains("db-api-key: test-key"));
        assert!(first_req.contains("db-client-id: test-client"));
        assert!(first_req.contains("boardconfigurations"));
        assert!(first_req.contains("timestart"));
        assert!(first_req.contains("timeend"));

        // 429 clamps Retry-After (999 -> 120s).
        let err_429 = client
            .fetch_departures(
                &["8000105"],
                BoardConfiguration::Direct,
                now,
                TransportGroup::All,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err_429, OpenBoardsError::RateLimited { retry_after } if retry_after == Duration::from_secs(120))
        );

        // Reset pause_until so we can immediately test 401 circuit breaker.
        client.rate.lock().unwrap().pause_until = None;
        let err_401 = client
            .fetch_departures(
                &["8000105"],
                BoardConfiguration::Direct,
                now,
                TransportGroup::All,
            )
            .await
            .unwrap_err();
        assert!(matches!(
            err_401,
            OpenBoardsError::Unauthorized { status: 401 }
        ));

        // Subsequent call fails fast with CircuitOpen (~15m).
        let err_open = client
            .fetch_departures(
                &["8000105"],
                BoardConfiguration::Direct,
                now,
                TransportGroup::All,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err_open, OpenBoardsError::CircuitOpen { retry_after } if retry_after > Duration::from_secs(800))
        );
        assert!(client.metrics_snapshot().circuit_open);
    }

    #[tokio::test]
    async fn five_consecutive_5xx_open_circuit_with_backoff() {
        let responses = (0..5).map(|_| (503, vec![], b"{}".to_vec())).collect();
        let (base_url, _) = spawn_mock_server(responses).await;
        let mut cfg =
            OpenBoardsConfig::new(OpenBoardsApiKey::new("k"), OpenBoardsClientId::new("c"));
        cfg.base_url = base_url;
        cfg.allow_http_loopback = true;
        cfg.max_req_per_min = 55;
        cfg.max_burst = 10;
        let client = OpenBoardsClient::new(cfg).unwrap();
        let now = EpochSec::new(1_766_518_500);
        for _ in 0..5 {
            assert!(matches!(
                client
                    .fetch_departures(
                        &["8000105"],
                        BoardConfiguration::Direct,
                        now,
                        TransportGroup::All
                    )
                    .await,
                Err(OpenBoardsError::HttpStatus { status: 503 })
            ));
        }
        let err = client
            .fetch_departures(
                &["8000105"],
                BoardConfiguration::Direct,
                now,
                TransportGroup::All,
            )
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            OpenBoardsError::CircuitOpen { retry_after } if retry_after >= Duration::from_secs(55) && retry_after <= Duration::from_secs(61)
        ));
    }

    #[test]
    fn schedule_emits_no_data_sticky_journey_cancel_sub_eva_rank_and_unique_matched_trips() {
        let (tt, t_re60, t_rb10, _t_re14) = make_ffm_timetable(true);
        let mut cw = StationCrosswalk::load_hubs_json_file(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/openboards_hubs.json"),
        )
        .unwrap();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut health = HealthCounters::new(900);
        let now = EpochSec::new(1_766_518_500);

        let resp = BoardResponse {
            departures: vec![
                // Non-cancelled SCHEDULE on RB10 must emit NoData (no live Some(0) delay).
                BoardEntry {
                    eva_number: Some("8000105".into()),
                    journey_id: Some("J_RB10_SCHED".into()),
                    time_schedule: Some("2026-12-23T20:53:00+01:00".into()),
                    time: Some("2026-12-23T20:53:00+01:00".into()),
                    time_type: Some("SCHEDULE".into()),
                    transport: Some(TransportInfo {
                        category: Some("RB".into()),
                        journey_number: Some(25032),
                        line: Some(LineInfo {
                            name: Some("RB10".into()),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                // Two distinct sub-EVAs matching same (t_re60, pos=0, Departure):
                // REAL (+600s) MUST beat PREVIEW (+120s) regardless of sort order!
                BoardEntry {
                    eva_number: Some("8000105".into()),
                    journey_id: Some("J_RE60_A".into()),
                    time_schedule: Some("2026-12-23T20:34:00+01:00".into()),
                    time: Some("2026-12-23T20:44:00+01:00".into()), // +600s
                    time_type: Some("REAL".into()),
                    transport: Some(TransportInfo {
                        category: Some("RE".into()),
                        journey_number: Some(4681),
                        line: Some(LineInfo {
                            name: Some("RE60".into()),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                BoardEntry {
                    eva_number: Some("8098105".into()),
                    journey_id: Some("J_RE60_B".into()),
                    time_schedule: Some("2026-12-23T20:34:00+01:00".into()),
                    time: Some("2026-12-23T20:36:00+01:00".into()), // +120s
                    time_type: Some("PREVIEW".into()),
                    transport: Some(TransportInfo {
                        category: Some("RE".into()),
                        journey_number: Some(4681),
                        line: Some(LineInfo {
                            name: Some("RE60".into()),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let batches = vec![GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
            direction: BoardDirection::Departure,
            requested_evas: vec!["8000105".into()],
            board_config: BoardConfiguration::Direct,
            response: resp,
            raw_sha256: "dd".repeat(32),
            truncated_types: vec![],
            elapsed: Duration::from_millis(1),
        })];
        let out = decode_openboards_into_overlay(
            &batches,
            FeedId::new("openboards").unwrap(),
            now,
            &tt,
            &mut cw,
            &resolver,
            &matcher,
            &mut health,
            1,
        );
        let inner = out.inner();
        // SCHEDULE row must NOT emit Some(0) live delay!
        assert_eq!(inner.overlay.dep_delay_sec(t_rb10, 0), None);
        assert_eq!(
            inner.overlay.stop_event(t_rb10, 0).state,
            RealtimeState::NoData
        );
        // REAL (+600s) beat PREVIEW (+120s) even though PREVIEW sorted later.
        assert_eq!(inner.overlay.dep_delay_sec(t_re60, 0), Some(600));
        // Unique matched trips: 2 (t_re60 + t_rb10), NOT 3 events!
        assert_eq!(inner.stats.matched_trips, 2);
        assert_eq!(inner.overlay.feed_meta.first().unwrap().matched_trips, 2);

        // Sticky journey_cancelled: secondary non-cancelled event must NOT clobber cancel.
        let cancel_resp = BoardResponse {
            departures: vec![
                BoardEntry {
                    eva_number: Some("8000105".into()),
                    journey_id: Some("J_CANCEL_1".into()),
                    time_schedule: Some("2026-12-23T20:34:00+01:00".into()),
                    time: Some("2026-12-23T20:34:00+01:00".into()),
                    time_type: Some("PREVIEW".into()),
                    journey_info: Some(JourneyInfo {
                        journey_cancelled: true,
                        ..Default::default()
                    }),
                    transport: Some(TransportInfo {
                        category: Some("RE".into()),
                        journey_number: Some(4681),
                        line: Some(LineInfo {
                            name: Some("RE60".into()),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                BoardEntry {
                    eva_number: Some("8098105".into()),
                    journey_id: Some("J_CANCEL_2".into()),
                    time_schedule: Some("2026-12-23T20:34:00+01:00".into()),
                    time: Some("2026-12-23T20:40:00+01:00".into()),
                    time_type: Some("PREVIEW".into()),
                    journey_info: Some(JourneyInfo {
                        journey_cancelled: false,
                        ..Default::default()
                    }),
                    transport: Some(TransportInfo {
                        category: Some("RE".into()),
                        journey_number: Some(4681),
                        line: Some(LineInfo {
                            name: Some("RE60".into()),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let batches_c = vec![GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
            direction: BoardDirection::Departure,
            requested_evas: vec!["8000105".into()],
            board_config: BoardConfiguration::Direct,
            response: cancel_resp,
            raw_sha256: "ee".repeat(32),
            truncated_types: vec![],
            elapsed: Duration::from_millis(1),
        })];
        let out_c = decode_openboards_into_overlay(
            &batches_c,
            FeedId::new("openboards").unwrap(),
            now,
            &tt,
            &mut cw,
            &resolver,
            &matcher,
            &mut health,
            2,
        );
        assert_eq!(
            out_c.inner().overlay.trip_state(t_re60),
            RealtimeState::Cancelled
        );
        assert_eq!(out_c.inner().stats.trip_cancels, 1);

        // Two journey_cancelled events where REAL follows SCHEDULE must STAY Cancelled.
        let both_cancel_resp = BoardResponse {
            departures: vec![
                BoardEntry {
                    eva_number: Some("8000105".into()),
                    journey_id: Some("J_BC_1".into()),
                    time_schedule: Some("2026-12-23T20:34:00+01:00".into()),
                    time: Some("2026-12-23T20:34:00+01:00".into()),
                    time_type: Some("SCHEDULE".into()),
                    journey_info: Some(JourneyInfo {
                        journey_cancelled: true,
                        ..Default::default()
                    }),
                    transport: Some(TransportInfo {
                        category: Some("RE".into()),
                        journey_number: Some(4681),
                        line: Some(LineInfo {
                            name: Some("RE60".into()),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                BoardEntry {
                    eva_number: Some("8098105".into()),
                    journey_id: Some("J_BC_2".into()),
                    time_schedule: Some("2026-12-23T20:34:00+01:00".into()),
                    time: Some("2026-12-23T20:34:00+01:00".into()),
                    time_type: Some("REAL".into()),
                    journey_info: Some(JourneyInfo {
                        journey_cancelled: true,
                        ..Default::default()
                    }),
                    transport: Some(TransportInfo {
                        category: Some("RE".into()),
                        journey_number: Some(4681),
                        line: Some(LineInfo {
                            name: Some("RE60".into()),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let batches_bc = vec![GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
            direction: BoardDirection::Departure,
            requested_evas: vec!["8000105".into()],
            board_config: BoardConfiguration::Direct,
            response: both_cancel_resp,
            raw_sha256: "ff".repeat(32),
            truncated_types: vec![],
            elapsed: Duration::from_millis(1),
        })];
        let out_bc = decode_openboards_into_overlay(
            &batches_bc,
            FeedId::new("openboards").unwrap(),
            now,
            &tt,
            &mut cw,
            &resolver,
            &matcher,
            &mut health,
            3,
        );
        assert_eq!(
            out_bc.inner().overlay.trip_state(t_re60),
            RealtimeState::Cancelled
        );
        assert_eq!(out_bc.inner().stats.trip_cancels, 1);
    }

    #[test]
    fn fv_free_line_only_ice_matches_by_single_stop_and_endpoints_and_rejects_ties() {
        use rtr_core::{LevelTag, RouteId, SchedEpoch, StopId, TripId, TzId};
        use rtr_timetable::{
            LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
        };

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s_fra = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("8000105").unwrap(),
                name: "Frankfurt (Main) Hbf".into(),
                lat: 50.107,
                lon: 8.663,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("9".into()),
                global_ref: None,
            })
            .unwrap();
        let s_bln = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("8011160").unwrap(),
                name: "Berlin Hbf".into(),
                lat: 52.525,
                lon: 13.369,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("12".into()),
                global_ref: None,
            })
            .unwrap();
        let s_mun = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("8000261").unwrap(),
                name: "München Hbf".into(),
                lat: 48.140,
                lon: 11.558,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("20".into()),
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("R_ICE11").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: Some("DB Fernverkehr AG".into()),
                short_name: "ICE 11".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let d23 = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();
        let t_dep = parse_rfc3339_epoch_sec("2026-12-23T20:30:00+01:00")
            .unwrap()
            .0;
        let t_arr = t_dep + 14_400;
        let mk_st = |ts: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_epoch(EpochSec::new(ts)),
            dep: SchedEpoch::from_epoch(EpochSec::new(ts)),
            seq,
            pickup: true,
            drop_off: true,
        };
        // Two ICE trips depart FRA at exact same minute (different destinations -> disambiguated by dest_eva!).
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("fv_ice_bln").unwrap(),
            service_date: d23,
            short_name: String::new(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![(s_fra, mk_st(t_dep, 0)), (s_bln, mk_st(t_arr, 1))],
        });
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("fv_ice_mun").unwrap(),
            service_date: d23,
            short_name: String::new(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![(s_fra, mk_st(t_dep, 0)), (s_mun, mk_st(t_arr, 1))],
        });
        // Add an exact duplicate tied trip to Berlin at t_dep + 3600 to prove tie rejection.
        let t_tie = t_dep + 3600;
        for tid in ["fv_ice_tie_1", "fv_ice_tie_2"] {
            b.add_trip(RawTrip {
                feed,
                line_key: line,
                id: TripId::new(tid).unwrap(),
                service_date: d23,
                short_name: String::new(),
                headsign: String::new(),
                direction_id: None,
                block_id: None,
                stop_times: vec![(s_fra, mk_st(t_tie, 0)), (s_bln, mk_st(t_tie + 14_400, 1))],
            });
        }
        let tt = b.build().unwrap();
        let mut cw = StationCrosswalk::empty();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut health = HealthCounters::with_defaults();

        let resp = BoardResponse {
            departures: vec![
                BoardEntry {
                    eva_number: Some("8000105".into()),
                    journey_id: Some("J_ICE929".into()),
                    time_schedule: Some("2026-12-23T20:30:00+01:00".into()),
                    time: Some("2026-12-23T20:37:00+01:00".into()),
                    time_type: Some("REAL".into()),
                    journey_info: Some(JourneyInfo {
                        origin: Some(StopPlaceRef {
                            eva_number: Some("8000105".into()),
                            ..Default::default()
                        }),
                        destination: Some(StopPlaceRef {
                            eva_number: Some("8011160".into()),
                            ..Default::default()
                        }),
                        ..Default::default()
                    }),
                    transport: Some(TransportInfo {
                        category: Some("ICE".into()),
                        journey_number: Some(929),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                BoardEntry {
                    eva_number: Some("8000105".into()),
                    journey_id: Some("J_ICE930_TIE".into()),
                    time_schedule: Some("2026-12-23T21:30:00+01:00".into()),
                    time: Some("2026-12-23T21:35:00+01:00".into()),
                    time_type: Some("REAL".into()),
                    journey_info: Some(JourneyInfo {
                        origin: Some(StopPlaceRef {
                            eva_number: Some("8000105".into()),
                            ..Default::default()
                        }),
                        destination: Some(StopPlaceRef {
                            eva_number: Some("8011160".into()),
                            ..Default::default()
                        }),
                        ..Default::default()
                    }),
                    transport: Some(TransportInfo {
                        category: Some("ICE".into()),
                        journey_number: Some(930),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let batches = vec![GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
            direction: BoardDirection::Departure,
            requested_evas: vec!["8000105".into()],
            board_config: BoardConfiguration::Direct,
            response: resp,
            raw_sha256: "aa".repeat(32),
            truncated_types: vec![],
            elapsed: Duration::from_millis(1),
        })];
        let out = decode_openboards_into_overlay(
            &batches,
            FeedId::new("openboards").unwrap(),
            EpochSec::new(t_dep),
            &tt,
            &mut cw,
            &resolver,
            &matcher,
            &mut health,
            1,
        );
        assert_eq!(out.inner().stats.matched_trips, 1);
        assert_eq!(out.inner().stats.unmatched_entries, 1);
        let t_bln = tt
            .trip_idx(&TripId::new("fv_ice_bln").unwrap(), d23)
            .unwrap();
        assert_eq!(
            out.inner()
                .overlay
                .trips
                .get(&t_bln)
                .and_then(|t| t.stop_events.first())
                .and_then(|e| e.dep_delay_sec),
            Some(420)
        );
    }

    #[test]
    fn platform_schedule_flags_track_changed_even_when_static_platform_code_is_none() {
        let (tt, t_re60, _t_rb10, _t_re14) = make_ffm_timetable(false); // platform_code: None
        let mut cw = StationCrosswalk::load_hubs_json_file(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/openboards_hubs.json"),
        )
        .unwrap();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut health = HealthCounters::new(900);
        let now = EpochSec::new(1_766_518_500);

        let resp = BoardResponse {
            departures: vec![BoardEntry {
                eva_number: Some("8000105".into()),
                journey_id: Some("ICE_24_SWAP".into()),
                time_schedule: Some("2026-12-23T20:34:00+01:00".into()),
                time: Some("2026-12-23T20:35:00+01:00".into()),
                time_type: Some("PREVIEW".into()),
                platform: Some(PlatformField::Name("5".into())),
                platform_schedule: Some(PlatformField::Name("17".into())),
                transport: Some(TransportInfo {
                    category: Some("RE".into()),
                    journey_number: Some(4681),
                    line: Some(LineInfo {
                        name: Some("RE60".into()),
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        };
        let batches = vec![GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
            direction: BoardDirection::Departure,
            requested_evas: vec!["8000105".into()],
            board_config: BoardConfiguration::Direct,
            response: resp,
            raw_sha256: "ab".repeat(32),
            truncated_types: vec![],
            elapsed: Duration::from_millis(1),
        })];
        let out = decode_openboards_into_overlay(
            &batches,
            FeedId::new("openboards").unwrap(),
            now,
            &tt,
            &mut cw,
            &resolver,
            &matcher,
            &mut health,
            1,
        );
        assert!(out.inner().overlay.stop_event(t_re60, 0).track_changed);
        assert_eq!(out.inner().overlay.live_track_at(t_re60, 0), Some("5"));
        assert_eq!(out.inner().stats.platform_swaps, 1);
    }

    fn make_saturated_city_board(n_city: usize, with_hs_and_reg: bool) -> Vec<u8> {
        let mut deps = Vec::with_capacity(n_city + 2);
        for i in 0..n_city {
            deps.push(serde_json::json!({
                "journeyId": format!("CITY-{i}"),
                "evaNumber": "8011162",
                "timeSchedule": "2026-12-23T20:30:00+01:00",
                "time": "2026-12-23T20:30:00+01:00",
                "timeType": "PREVIEW",
                "transport": { "type": "CITY_TRAIN", "category": "S" }
            }));
        }
        if with_hs_and_reg {
            deps.push(serde_json::json!({
                "journeyId": "HS-1",
                "evaNumber": "8011162",
                "timeSchedule": "2026-12-23T20:32:00+01:00",
                "time": "2026-12-23T20:32:00+01:00",
                "timeType": "PREVIEW",
                "transport": { "type": "HIGH_SPEED_TRAIN", "category": "ICE" }
            }));
            deps.push(serde_json::json!({
                "journeyId": "REG-1",
                "evaNumber": "8011162",
                "timeSchedule": "2026-12-23T20:34:00+01:00",
                "time": "2026-12-23T20:34:00+01:00",
                "timeType": "PREVIEW",
                "transport": { "type": "REGIONAL_TRAIN", "category": "RE" }
            }));
        }
        serde_json::to_vec(&serde_json::json!({ "departures": deps, "arrivals": [] })).unwrap()
    }

    #[tokio::test]
    async fn adaptive_split_targets_only_city_train_and_respects_max_split_requests_cap() {
        let sat_body = make_saturated_city_board(50, true);
        let ok_arr_body =
            serde_json::to_vec(&serde_json::json!({ "departures": [], "arrivals": [] })).unwrap();
        let hdrs = vec![("x-ratelimit-remaining", "9".to_string())];
        // Departures: 1 initial (50 CITY_TRAIN + 1 HS + 1 REG) + 4 max splits (all stay 50 CITY_TRAIN).
        // Arrivals: 1 initial (empty, no splits). Total = 6 requests strictly!
        let responses = vec![
            (200, hdrs.clone(), sat_body.clone()),
            (200, hdrs.clone(), sat_body.clone()),
            (200, hdrs.clone(), sat_body.clone()),
            (200, hdrs.clone(), sat_body.clone()),
            (200, hdrs.clone(), sat_body),
            (200, hdrs, ok_arr_body),
        ];
        let (base_url, recorded) = spawn_mock_server(responses).await;
        let mut cfg =
            OpenBoardsConfig::new(OpenBoardsApiKey::new("k"), OpenBoardsClientId::new("c"));
        cfg.base_url = base_url;
        cfg.allow_http_loopback = true;
        cfg.max_req_per_min = 55;
        cfg.max_burst = 10;
        cfg.max_split_depth = 2;
        cfg.max_split_requests_per_board = 4;
        let client = OpenBoardsClient::new(cfg).unwrap();
        let now = EpochSec::new(1_766_518_500);

        let results = client.fetch_hub_direct_pair("8011162", now).await.unwrap();
        // 1 full dep + 4 CITY_TRAIN splits (capped at max_split_requests_per_board=4) + 1 arr.
        assert_eq!(results.len(), 6);
        let reqs = recorded.lock().unwrap().clone();
        assert_eq!(reqs.len(), 6);

        // First request (full dep) must NOT filter transportTypes.
        assert!(!reqs.first().unwrap().contains("transportTypes"));
        // Next 4 requests (splits: 2 half windows + 2 quarter windows) must filter ONLY CITY_TRAIN.
        for split_req in reqs.iter().skip(1).take(4) {
            assert!(
                split_req.contains("\"CITY_TRAIN\""),
                "split must target CITY_TRAIN only: {split_req}"
            );
            assert!(!split_req.contains("HIGH_SPEED_TRAIN"));
            assert!(!split_req.contains("REGIONAL_TRAIN"));
            assert!(!split_req.contains("INTERCITY_TRAIN"));
        }

        // Verify low x-ratelimit-remaining (<= 2) skips optional splits immediately (no 429 risk).
        let sat_body2 = make_saturated_city_board(50, false);
        let low_hdrs = vec![("x-ratelimit-remaining", "2".to_string())];
        let arr_body2 =
            serde_json::to_vec(&serde_json::json!({ "departures": [], "arrivals": [] })).unwrap();
        let (base_url2, recorded2) = spawn_mock_server(vec![
            (200, low_hdrs.clone(), sat_body2),
            (200, low_hdrs, arr_body2),
        ])
        .await;
        let mut cfg2 =
            OpenBoardsConfig::new(OpenBoardsApiKey::new("k"), OpenBoardsClientId::new("c"));
        cfg2.base_url = base_url2;
        cfg2.allow_http_loopback = true;
        cfg2.max_req_per_min = 55;
        cfg2.max_burst = 10;
        let client2 = OpenBoardsClient::new(cfg2).unwrap();
        let res2 = client2.fetch_hub_direct_pair("8000261", now).await.unwrap();
        assert_eq!(
            res2.len(),
            2,
            "must not issue split retries when headroom <= 2"
        );
        assert_eq!(recorded2.lock().unwrap().len(), 2);
    }

    #[test]
    fn truncation_log_classifies_expected_city_train_splits_quietly() {
        assert_eq!(classify_truncation_log(&[], false), None);
        assert_eq!(classify_truncation_log(&[], true), None);

        let city = vec!["CITY_TRAIN".to_string()];
        assert_eq!(classify_truncation_log(&city, false), Some("INFO"));
        assert_eq!(classify_truncation_log(&city, true), None);

        let hs = vec!["HIGH_SPEED_TRAIN".to_string()];
        assert_eq!(classify_truncation_log(&hs, false), Some("WARN"));
        assert_eq!(classify_truncation_log(&hs, true), Some("INFO"));

        let mixed = vec!["CITY_TRAIN".to_string(), "REGIONAL_TRAIN".to_string()];
        assert_eq!(classify_truncation_log(&mixed, false), Some("WARN"));
        assert_eq!(classify_truncation_log(&mixed, true), Some("INFO"));
    }

    #[test]
    fn openboards_populates_ifopt_overrides_coupling_hints_vehicle_seq_and_adapter_boundary() {
        let dep_bytes = load_fixture("departures_sample.json").into_bytes();
        let dep_resp: BoardResponse = serde_json::from_slice(&dep_bytes).unwrap();
        // Fixture entries expose vehicleSequenceAvailable=true cleanly.
        assert!(
            dep_resp
                .departures
                .first()
                .is_some_and(|d| d.vehicle_sequence_available)
        );

        let (tt, t_re60, _t_rb10, t_re14) = make_ffm_timetable(true);
        let mut cw = StationCrosswalk::load_hubs_json_file(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/openboards_hubs.json"),
        )
        .unwrap();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut health = HealthCounters::new(900);
        let now = EpochSec::new(1_766_518_500);

        // Decode departures_sample.json via OpenBoardsAdapter (commercial_gated only).
        let adapter = OpenBoardsAdapter::new(
            FeedId::new("openboards").unwrap(),
            BoardDirection::Departure,
            vec!["8000105".into()],
            BoardConfiguration::Direct,
        );
        assert_eq!(adapter.feed_id(), "openboards");
        assert!(adapter.is_commercial_gated());
        assert_eq!(adapter.license_tag(), COMMERCIAL_GATED_TAG);

        let licensed = adapter
            .decode_bytes_into_overlay(
                &dep_bytes,
                now,
                &tt,
                &mut cw,
                &resolver,
                &matcher,
                &mut health,
                1,
            )
            .unwrap();
        assert!(licensed.is_commercial_gated());
        assert_eq!(licensed.license_tag(), COMMERCIAL_GATED_TAG);
        assert!(licensed.overlay().contains_commercial_gated());
        assert!(licensed.clone().into_open().is_err());

        // RE60 matched: live IFOPT populated on platform_ifopt_overrides, NOT leaked into track_overrides.
        assert_eq!(
            licensed.overlay().live_platform_ifopt_at(t_re60, 0),
            Some("de:06412:10:16:12")
        );
        assert!(
            licensed
                .overlay()
                .trip_rt(t_re60)
                .unwrap()
                .track_overrides
                .iter()
                .all(|(_, t)| !t.starts_with("de:"))
        );
        assert_eq!(
            licensed
                .overlay()
                .trip_rt(t_re60)
                .unwrap()
                .vehicle_sequence_available,
            Some(true)
        );

        // Verify replacementFor, replacedBy, additional, travelsWith, continuationFor
        // and separationAt on BoardEntry JSON + overlay.
        let json_payload = serde_json::json!({
            "departures": [
                {
                    "evaNumber": "8000105",
                    "journeyId": "J_RE60_COUPLED",
                    "timeSchedule": "2026-12-23T20:34:00+01:00",
                    "time": "2026-12-23T20:36:00+01:00",
                    "timeType": "REAL",
                    "vehicleSequenceAvailable": true,
                    "additional": false,
                    "platform": { "name": "8", "ifopt": "de:06412:10:15:3" },
                    "platformSchedule": { "name": "8", "ifopt": "de:06412:10:15:3" },
                    "transport": {
                        "category": "RE",
                        "journeyNumber": 4681,
                        "line": { "name": "RE60" }
                    },
                    "travelsWith": [
                        {
                            "category": "RE",
                            "journeyNumber": 4683,
                            "line": { "name": "RE60" },
                            "destination": { "evaNumber": "8000244" },
                            "separationAt": { "evaNumber": "8000068" }
                        }
                    ],
                    "continuationFor": [
                        {
                            "category": "RB",
                            "journeyNumber": 25186,
                            "line": { "name": "RB82" }
                        }
                    ],
                    "replacementFor": [
                        {
                            "category": "RE",
                            "journeyNumber": 4600
                        }
                    ],
                    "replacedBy": [
                        {
                            "category": "ICE",
                            "journeyNumber": 2804
                        }
                    ]
                },
                {
                    "evaNumber": "8000105",
                    "journeyId": "J_EXTRA_ADD",
                    "timeSchedule": "2026-12-23T20:45:00+01:00",
                    "time": "2026-12-23T20:45:00+01:00",
                    "timeType": "PREVIEW",
                    "additional": true,
                    "transport": {
                        "category": "ICE",
                        "journeyNumber": 2899
                    }
                }
            ]
        });
        let licensed2 = adapter
            .decode_bytes_into_overlay(
                &serde_json::to_vec(&json_payload).unwrap(),
                now,
                &tt,
                &mut cw,
                &resolver,
                &matcher,
                &mut health,
                2,
            )
            .unwrap();
        let trt = licensed2.overlay().trip_rt(t_re60).unwrap();
        assert_eq!(trt.vehicle_sequence_available, Some(true));
        assert_eq!(
            licensed2.overlay().live_platform_ifopt_at(t_re60, 0),
            Some("de:06412:10:15:3")
        );
        // Track didn't swap (8 == 8) and static_platform was "8", so track_overrides stays clean.
        assert!(trt.track_overrides.is_empty());
        assert_eq!(trt.coupling_hints.len(), 4);
        assert_eq!(
            trt.coupling_hints.first().map(|h| h.kind),
            Some(RtCouplingKind::TravelsWith)
        );
        assert_eq!(
            trt.coupling_hints
                .first()
                .and_then(|h| h.separation_eva.as_deref()),
            Some("8000068")
        );
        assert_eq!(
            trt.coupling_hints.get(1).map(|h| h.kind),
            Some(RtCouplingKind::ContinuationFor)
        );
        assert_eq!(
            trt.coupling_hints.get(2).map(|h| h.kind),
            Some(RtCouplingKind::ReplacementFor)
        );
        assert_eq!(
            trt.coupling_hints.get(3).map(|h| h.kind),
            Some(RtCouplingKind::ReplacedBy)
        );
        // Additional=true unmatched train recorded as added trip.
        assert_eq!(licensed2.overlay().added_trips.len(), 1);
        let _ = t_re14;
    }

    #[test]
    fn decode_openboards_fans_out_platform_to_cross_agency_re1_duplicates() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("rv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "33".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let t_dep = 1_798_103_760_i64; // 2026-12-24T10:16:00+01:00

        let mut add_s = |id: &str, name: &str, lat: f64, lon: f64| -> u32 {
            b.add_stop(RawStop {
                feed,
                id: StopId::new(id).unwrap(),
                name: name.into(),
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
        let s_brb = add_s("8010060", "Brandenburg Hbf", 52.4005, 12.5658);
        let s_bln = add_s("8011160", "Berlin Hbf", 52.5255, 13.3695);
        let s_ffo = add_s("8010113", "Frankfurt (Oder)", 52.3365, 14.5466);

        let l_odeg = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("lt").unwrap(),
                agency: Some(rtr_core::AgencyId::new("o").unwrap()),
                agency_name: Some("ODEG HAFAS".into()),
                operator_uid: None,
                short_name: "RE1".into(),
                long_name: String::new(),
                route_type: 2,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        let l_oe = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("p8").unwrap(),
                agency: Some(rtr_core::AgencyId::new("3b").unwrap()),
                agency_name: Some("Ostdeutsche Eisenbahn GmbH".into()),
                operator_uid: None,
                short_name: "RE1".into(),
                long_name: String::new(),
                route_type: 2,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        let mk_st = |t: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(t),
            dep: SchedEpoch::from_utc(t),
            seq,
            pickup: true,
            drop_off: true,
        };
        for (tid, lk) in [("h46", l_odeg), ("187f6", l_oe)] {
            b.add_trip(RawTrip {
                feed,
                line_key: lk,
                id: TripId::new(tid).unwrap(),
                service_date: d,
                short_name: String::new(),
                headsign: String::new(),
                direction_id: None,
                block_id: None,
                stop_times: vec![
                    (s_brb, mk_st(t_dep - 3180, 0)),
                    (s_bln, mk_st(t_dep, 1)),
                    (s_ffo, mk_st(t_dep + 4500, 2)),
                ],
            });
        }
        let tt = b.build().unwrap();
        let mut cw = StationCrosswalk::load_hubs_json_file(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/openboards_hubs.json"),
        )
        .unwrap();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut health = HealthCounters::with_defaults();
        let resp = BoardResponse {
            departures: vec![BoardEntry {
                eva_number: Some("8011160".into()),
                journey_id: Some("20261224-re1-h46".into()),
                time_schedule: Some("2026-12-24T10:16:00+01:00".into()),
                time: Some("2026-12-24T10:18:00+01:00".into()),
                time_type: Some("PREVIEW".into()),
                platform: Some(PlatformField::Object {
                    name: Some("12".into()),
                    ifopt: Some("de:11000:900003201:1:51".into()),
                }),
                platform_schedule: Some(PlatformField::Object {
                    name: Some("12".into()),
                    ifopt: Some("de:11000:900003201:1:51".into()),
                }),
                journey_info: Some(JourneyInfo {
                    origin: Some(StopPlaceRef {
                        eva_number: Some("8010060".into()),
                        ..Default::default()
                    }),
                    destination: Some(StopPlaceRef {
                        eva_number: Some("8010113".into()),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                transport: Some(TransportInfo {
                    category: Some("OE".into()),
                    category_internal: Some("DRE".into()),
                    journey_number: Some(73763),
                    line: Some(LineInfo {
                        name: Some("RE1".into()),
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        };
        let batches = vec![GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
            direction: BoardDirection::Departure,
            requested_evas: vec!["8011160".into()],
            board_config: BoardConfiguration::Direct,
            response: resp,
            raw_sha256: "bb".repeat(32),
            truncated_types: vec![],
            elapsed: Duration::from_millis(1),
        })];
        let out = decode_openboards_into_overlay(
            &batches,
            FeedId::new("openboards").unwrap(),
            EpochSec::new(t_dep),
            &tt,
            &mut cw,
            &resolver,
            &matcher,
            &mut health,
            1,
        );
        let res = out.inner();
        assert_eq!(res.stats.matched_trips, 2);
        assert_eq!(res.stats.unmatched_entries, 0);
        for tid in ["h46", "187f6"] {
            let tidx = tt.trip_idx(&TripId::new(tid).unwrap(), d).unwrap();
            assert_eq!(res.overlay.live_track_at(tidx, 1), Some("12"));
            assert_eq!(
                res.overlay
                    .trip_rt(tidx)
                    .and_then(|t| t.stop_events.get(1))
                    .and_then(|e| e.dep_delay_sec),
                Some(120)
            );
        }
    }

    #[tokio::test]
    async fn fetch_board_clamps_lookahead_between_1_and_240_minutes() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let mut windows = Vec::new();
            for _ in 0..3 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap();
                let slice = buf.get(..n).unwrap();
                let req = String::from_utf8_lossy(slice);
                let body = req.split("\r\n\r\n").nth(1).unwrap_or("");
                let parsed: serde_json::Value = serde_json::from_str(body).unwrap();
                let tw = parsed.get("timeWindow").unwrap();
                windows.push((
                    tw.get("timeStart").unwrap().as_str().unwrap().to_string(),
                    tw.get("timeEnd").unwrap().as_str().unwrap().to_string(),
                ));
                let payload = br#"{"departures":[]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    payload.len()
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
                sock.write_all(payload).await.unwrap();
            }
            windows
        });

        let now = EpochSec::new(1_798_103_400); // 2026-12-24T09:10:00Z
        for lookahead in [0u32, 180, 999] {
            let mut cfg =
                OpenBoardsConfig::new(OpenBoardsApiKey::new("k"), OpenBoardsClientId::new("c"));
            cfg.base_url = format!("http://{addr}");
            cfg.allow_http_loopback = true;
            cfg.lookback_min = 5;
            cfg.lookahead_min = lookahead;
            cfg.max_req_per_min = 55;
            cfg.max_burst = 10;
            let client = OpenBoardsClient::new(cfg).unwrap();
            let _ = client
                .fetch_departures(
                    &["8001080"],
                    BoardConfiguration::Direct,
                    now,
                    TransportGroup::All,
                )
                .await
                .unwrap();
        }
        let windows = server.await.unwrap();
        let parse_span_min = |pair: &(String, String)| -> i64 {
            let s = DateTime::parse_from_rfc3339(&pair.0).unwrap().timestamp();
            let e = DateTime::parse_from_rfc3339(&pair.1).unwrap().timestamp();
            (e - s) / 60
        };
        assert_eq!(windows.len(), 3);
        // 0 clamped to 1m, 180 preserved, 999 clamped to 240m.
        assert_eq!(parse_span_min(windows.first().unwrap()), 5 + 1);
        assert_eq!(parse_span_min(windows.get(1).unwrap()), 5 + 180);
        assert_eq!(parse_span_min(windows.get(2).unwrap()), 5 + 240);
    }

    #[test]
    fn openboards_sets_train_number_override_for_ld_only_not_regional_or_re_ic87() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "44".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let t_dep = 1_798_104_780_i64; // 2026-12-24T10:33:00+01:00

        let mut add_s = |id: &str, name: &str, lat: f64, lon: f64| -> u32 {
            b.add_stop(RawStop {
                feed,
                id: StopId::new(id).unwrap(),
                name: name.into(),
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
        let s_man = add_s("8000244", "Mannheim Hbf", 49.4793, 8.4689);
        let s_stu = add_s("8000096", "Stuttgart Hbf", 48.7840, 9.1816);
        let s_mun = add_s("8000261", "München Hbf", 48.1402, 11.5583);
        let mk_st = |t: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(t),
            dep: SchedEpoch::from_utc(t),
            seq,
            pickup: true,
            drop_off: true,
        };
        let mut add_line_trip =
            |tid: &str, line_name: &str, cls: &str, ld: bool, off: i64, origin: u32, dest: u32| {
                let lk = b
                    .add_line(RawLine {
                        feed,
                        id: RouteId::new(tid).unwrap(),
                        agency: Some(rtr_core::AgencyId::new("5").unwrap()),
                        agency_name: None,
                        operator_uid: None,
                        short_name: line_name.into(),
                        long_name: String::new(),
                        route_type: 2,
                        service_class: cls.into(),
                        is_long_distance: ld,
                    })
                    .unwrap();
                b.add_trip(RawTrip {
                    feed,
                    line_key: lk,
                    id: TripId::new(tid).unwrap(),
                    service_date: d,
                    short_name: String::new(),
                    headsign: String::new(),
                    direction_id: None,
                    block_id: None,
                    stop_times: vec![
                        (origin, mk_st(t_dep + off, 0)),
                        (dest, mk_st(t_dep + off + 2400, 1)),
                    ],
                });
            };
        add_line_trip("ice11", "ICE 11", "ICE", true, 0, s_man, s_mun);
        add_line_trip("s3", "S3", "S", false, 300, s_man, s_stu);
        add_line_trip("ic87", "IC 87", "IC", true, 600, s_man, s_stu);

        let tt = b.build().unwrap();
        let mut cw = StationCrosswalk::load_hubs_json_file(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/openboards_hubs.json"),
        )
        .unwrap();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut health = HealthCounters::with_defaults();

        let resp = BoardResponse {
            departures: vec![
                BoardEntry {
                    eva_number: Some("8000244".into()),
                    journey_id: Some("j_ice593".into()),
                    time_schedule: Some("2026-12-24T10:33:00+01:00".into()),
                    time: Some("2026-12-24T10:33:00+01:00".into()),
                    time_type: Some("REAL".into()),
                    journey_info: Some(JourneyInfo {
                        origin: Some(StopPlaceRef {
                            eva_number: Some("8000244".into()),
                            ..Default::default()
                        }),
                        destination: Some(StopPlaceRef {
                            eva_number: Some("8000261".into()),
                            ..Default::default()
                        }),
                        ..Default::default()
                    }),
                    transport: Some(TransportInfo {
                        category: Some("ICE".into()),
                        journey_number: Some(593),
                        line: Some(LineInfo {
                            name: Some("ICE 11".into()),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                BoardEntry {
                    eva_number: Some("8000244".into()),
                    journey_id: Some("j_s3".into()),
                    time_schedule: Some("2026-12-24T10:38:00+01:00".into()),
                    time: Some("2026-12-24T10:38:00+01:00".into()),
                    time_type: Some("REAL".into()),
                    transport: Some(TransportInfo {
                        category: Some("S".into()),
                        journey_number: Some(38331),
                        line: Some(LineInfo {
                            name: Some("S3".into()),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                BoardEntry {
                    eva_number: Some("8000244".into()),
                    journey_id: Some("j_re_ic87".into()),
                    time_schedule: Some("2026-12-24T10:43:00+01:00".into()),
                    time: Some("2026-12-24T10:43:00+01:00".into()),
                    time_type: Some("REAL".into()),
                    transport: Some(TransportInfo {
                        category: Some("RE".into()),
                        journey_number: Some(50185),
                        line: Some(LineInfo {
                            name: Some("IC87".into()),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let batches = vec![GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
            direction: BoardDirection::Departure,
            requested_evas: vec!["8000244".into()],
            board_config: BoardConfiguration::Direct,
            response: resp,
            raw_sha256: "cc".repeat(32),
            truncated_types: vec![],
            elapsed: Duration::from_millis(1),
        })];
        let out = decode_openboards_into_overlay(
            &batches,
            FeedId::new("openboards").unwrap(),
            EpochSec::new(t_dep),
            &tt,
            &mut cw,
            &resolver,
            &matcher,
            &mut health,
            1,
        );
        let ov = &out.inner().overlay;
        let t_ice = tt.trip_idx(&TripId::new("ice11").unwrap(), d).unwrap();
        let t_s3 = tt.trip_idx(&TripId::new("s3").unwrap(), d).unwrap();
        let t_ic87 = tt.trip_idx(&TripId::new("ic87").unwrap(), d).unwrap();
        assert_eq!(
            ov.trip_rt(t_ice)
                .and_then(|t| t.train_number_override.as_deref()),
            Some("593")
        );
        assert_eq!(
            ov.trip_rt(t_s3)
                .and_then(|t| t.train_number_override.as_deref()),
            None
        );
        assert_eq!(
            ov.trip_rt(t_ic87)
                .and_then(|t| t.train_number_override.as_deref()),
            None
        );
    }

    #[test]
    fn openboards_matches_westbahn_fv_route_with_tight_tolerance_and_number() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "77".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let t_dep = 1_798_109_100_i64; // 2026-12-24T11:45:00+01:00
        let muc = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("8000261").unwrap(),
                name: "München Hbf".into(),
                lat: 48.1402,
                lon: 11.5583,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let muc_ost = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("8000262").unwrap(),
                name: "München Ost".into(),
                lat: 48.1271,
                lon: 11.6048,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let lk = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("ws").unwrap(),
                agency: None,
                agency_name: Some("WESTbahn".into()),
                operator_uid: None,
                short_name: "WS".into(),
                long_name: String::new(),
                route_type: 2,
                service_class: "FV".into(),
                is_long_distance: true,
            })
            .unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: lk,
            id: TripId::new("mnt9").unwrap(),
            service_date: d,
            short_name: String::new(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    muc,
                    StopTime {
                        arr: SchedEpoch::from_utc(t_dep),
                        dep: SchedEpoch::from_utc(t_dep),
                        seq: 0,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    muc_ost,
                    StopTime {
                        arr: SchedEpoch::from_utc(t_dep + 660),
                        dep: SchedEpoch::from_utc(t_dep + 660),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let mut cw = StationCrosswalk::load_hubs_json_file(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/openboards_hubs.json"),
        )
        .unwrap();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut health = HealthCounters::with_defaults();
        let resp = BoardResponse {
            departures: vec![BoardEntry {
                eva_number: Some("8000261".into()),
                journey_id: Some("j_wb965".into()),
                time_schedule: Some("2026-12-24T11:45:00+01:00".into()),
                time: Some("2026-12-24T11:45:00+01:00".into()),
                time_type: Some("SCHEDULE".into()),
                platform: Some(PlatformField::Object {
                    name: Some("8".into()),
                    ifopt: None,
                }),
                journey_info: Some(JourneyInfo {
                    origin: Some(StopPlaceRef {
                        eva_number: Some("8000261".into()),
                        ..Default::default()
                    }),
                    destination: Some(StopPlaceRef {
                        eva_number: Some("8100003".into()),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                transport: Some(TransportInfo {
                    category: Some("WB".into()),
                    journey_number: Some(965),
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        };
        let batches = vec![GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
            direction: BoardDirection::Departure,
            requested_evas: vec!["8000261".into()],
            board_config: BoardConfiguration::Direct,
            response: resp,
            raw_sha256: "dd".repeat(32),
            truncated_types: vec![],
            elapsed: Duration::from_millis(1),
        })];
        let out = decode_openboards_into_overlay(
            &batches,
            FeedId::new("openboards").unwrap(),
            EpochSec::new(t_dep),
            &tt,
            &mut cw,
            &resolver,
            &matcher,
            &mut health,
            1,
        );
        let ov = &out.inner().overlay;
        let t_wb = tt.trip_idx(&TripId::new("mnt9").unwrap(), d).unwrap();
        assert_eq!(ov.live_track_at(t_wb, 0), Some("8"));
        assert_eq!(
            ov.trip_rt(t_wb)
                .and_then(|t| t.train_number_override.as_deref()),
            Some("WB 965")
        );
    }

    #[test]
    fn ice_25_line_alias_does_not_hijack_ice_680_from_different_origin() {
        let d = NaiveDate::from_ymd_opt(2026, 12, 26).unwrap();
        let t_muc = d.and_hms_opt(10, 20, 0).unwrap().and_utc().timestamp();
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let tz = TzId::new("Europe/Berlin").unwrap();
        let feed = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "88".repeat(32),
            )
            .unwrap();
        let s_muc = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("8000261").unwrap(),
                name: "München Hbf".into(),
                lat: 48.1405,
                lon: 11.5576,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s_nue = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("8000284").unwrap(),
                name: "Nürnberg Hbf".into(),
                lat: 49.4456,
                lon: 11.0830,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s_ham = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("8002549").unwrap(),
                name: "Hamburg Hbf".into(),
                lat: 53.5530,
                lon: 10.0067,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let _s_dor = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("8000080").unwrap(),
                name: "Dortmund Hbf".into(),
                lat: 51.5179,
                lon: 7.4593,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let lk = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("2x").unwrap(),
                agency: None,
                agency_name: Some("DB Fernverkehr".into()),
                operator_uid: None,
                short_name: "ICE 25".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        // `14obq`: München (11:20 CET) -> Nürnberg (12:28/12:31 CET) -> Hamburg (16:57 CET)
        // with whitespace-variant line alias `"ICE25"` vs line `"ICE 25"`.
        b.add_trip(RawTrip {
            feed,
            line_key: lk,
            id: TripId::new("14obq").unwrap(),
            service_date: d,
            short_name: "ICE25".into(),
            headsign: "Hamburg Hbf".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    s_muc,
                    StopTime {
                        arr: SchedEpoch::from_utc(t_muc),
                        dep: SchedEpoch::from_utc(t_muc),
                        seq: 0,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s_nue,
                    StopTime {
                        arr: SchedEpoch::from_utc(t_muc + 68 * 60),
                        dep: SchedEpoch::from_utc(t_muc + 71 * 60),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s_ham,
                    StopTime {
                        arr: SchedEpoch::from_utc(t_muc + 337 * 60),
                        dep: SchedEpoch::from_utc(t_muc + 337 * 60),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let mut cw = StationCrosswalk::load_hubs_json_file(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/openboards_hubs.json"),
        )
        .unwrap();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut health = HealthCounters::with_defaults();
        let resp = BoardResponse {
            arrivals: vec![
                BoardEntry {
                    eva_number: Some("8000284".into()),
                    journey_id: Some("j_ice680".into()),
                    time_schedule: Some("2026-12-26T12:28:00+01:00".into()),
                    time: Some("2026-12-26T12:28:00+01:00".into()),
                    time_type: Some("SCHEDULE".into()),
                    platform: Some(PlatformField::Object {
                        name: Some("7".into()),
                        ifopt: None,
                    }),
                    journey_info: Some(JourneyInfo {
                        origin: Some(StopPlaceRef {
                            eva_number: Some("8000261".into()),
                            ..Default::default()
                        }),
                        destination: Some(StopPlaceRef {
                            eva_number: Some("8002549".into()),
                            ..Default::default()
                        }),
                        header_journey_number: Some(680),
                        ..Default::default()
                    }),
                    transport: Some(TransportInfo {
                        category: Some("ICE".into()),
                        journey_number: Some(680),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                BoardEntry {
                    eva_number: Some("8000284".into()),
                    journey_id: Some("j_ice25".into()),
                    time_schedule: Some("2026-12-26T12:30:00+01:00".into()),
                    time: Some("2026-12-26T12:30:00+01:00".into()),
                    time_type: Some("PREVIEW".into()),
                    platform: Some(PlatformField::Object {
                        name: Some("9".into()),
                        ifopt: None,
                    }),
                    journey_info: Some(JourneyInfo {
                        origin: Some(StopPlaceRef {
                            eva_number: Some("8000080".into()),
                            ..Default::default()
                        }),
                        destination: Some(StopPlaceRef {
                            eva_number: Some("8000284".into()),
                            ..Default::default()
                        }),
                        header_journey_number: Some(25),
                        ..Default::default()
                    }),
                    transport: Some(TransportInfo {
                        category: Some("ICE".into()),
                        journey_number: Some(25),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let batches = vec![GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
            direction: BoardDirection::Arrival,
            requested_evas: vec!["8000284".into()],
            board_config: BoardConfiguration::Direct,
            response: resp,
            raw_sha256: "ee".repeat(32),
            truncated_types: vec![],
            elapsed: Duration::from_millis(1),
        })];
        let out = decode_openboards_into_overlay(
            &batches,
            FeedId::new("openboards").unwrap(),
            EpochSec::new(t_muc),
            &tt,
            &mut cw,
            &resolver,
            &matcher,
            &mut health,
            1,
        );
        let ov = &out.inner().overlay;
        let t_14obq = tt.trip_idx(&TripId::new("14obq").unwrap(), d).unwrap();
        assert_eq!(ov.live_track_at(t_14obq, 1), Some("7"));
        assert_eq!(
            ov.trip_rt(t_14obq)
                .and_then(|t| t.train_number_override.as_deref()),
            Some("680")
        );
    }

    #[test]
    fn adaptive_split_lookahead_focuses_urban_and_preserves_long_distance() {
        assert_eq!(adaptive_split_lookahead_min("HIGH_SPEED_TRAIN", 180), 180);
        assert_eq!(adaptive_split_lookahead_min("INTERCITY_TRAIN", 180), 180);
        assert_eq!(adaptive_split_lookahead_min("REGIONAL_TRAIN", 180), 120);
        assert_eq!(adaptive_split_lookahead_min("CITY_TRAIN", 180), 45);
        assert_eq!(adaptive_split_lookahead_min("SUBURBAN_TRAIN", 180), 45);
        // Never exceeds configured smaller window or MAX_LOOKAHEAD_MIN.
        assert_eq!(adaptive_split_lookahead_min("REGIONAL_TRAIN", 30), 30);
        assert_eq!(
            adaptive_split_lookahead_min("HIGH_SPEED_TRAIN", 999),
            MAX_LOOKAHEAD_MIN
        );
        // Long-distance types take split priority over regional/urban rail.
        let mut order = vec![
            "BUS",
            "CITY_TRAIN",
            "REGIONAL_TRAIN",
            "INTERCITY_TRAIN",
            "HIGH_SPEED_TRAIN",
        ];
        order.sort_by_key(|t| split_priority(t));
        assert_eq!(
            order,
            vec![
                "HIGH_SPEED_TRAIN",
                "INTERCITY_TRAIN",
                "REGIONAL_TRAIN",
                "CITY_TRAIN",
                "BUS"
            ]
        );
    }

    #[test]
    fn coupled_nightjet_dep_uses_sibling_journey_id_from_unambiguous_arrival() {
        let d = NaiveDate::from_ymd_opt(2026, 12, 26).unwrap();
        let d_next = NaiveDate::from_ymd_opt(2026, 12, 27).unwrap();
        let t_fre = d.and_hms_opt(20, 48, 0).unwrap().and_utc().timestamp();
        let t_kuf = d.and_hms_opt(20, 52, 0).unwrap().and_utc().timestamp();
        let t_arr_490 = d_next.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp() - 3 * 60;
        let t_arr_40420 = d_next.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp() - 19 * 60;
        let t_dep_shared = d_next.and_hms_opt(0, 42, 0).unwrap().and_utc().timestamp();
        let t_ham = d_next.and_hms_opt(7, 56, 0).unwrap().and_utc().timestamp();

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let tz = TzId::new("Europe/Berlin").unwrap();
        let feed = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "99".repeat(32),
            )
            .unwrap();
        let mk_stop = |b: &mut TimetableBuilder, id: &str, name: &str, lat: f64, lon: f64| {
            b.add_stop(RawStop {
                feed,
                id: StopId::new(id).unwrap(),
                name: name.into(),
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
        let s_fre = mk_stop(&mut b, "8000109", "Freilassing", 47.8369, 12.9765);
        let s_kuf = mk_stop(&mut b, "8100062", "Kufstein", 47.5831, 12.1666);
        let s_nue = mk_stop(&mut b, "8000284", "Nürnberg Hbf", 49.4456, 11.0830);
        let s_ham = mk_stop(&mut b, "8002553", "Hamburg-Altona", 53.5527, 9.9355);
        let lk = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("nj").unwrap(),
                agency: None,
                agency_name: Some("ÖBB".into()),
                operator_uid: None,
                short_name: "NJ".into(),
                long_name: String::new(),
                route_type: 2,
                service_class: "NJ".into(),
                is_long_distance: true,
            })
            .unwrap();
        let st = |arr: i64, dep: i64, seq: u32| StopTime {
            arr: SchedEpoch::from_utc(arr),
            dep: SchedEpoch::from_utc(dep),
            seq,
            pickup: true,
            drop_off: true,
        };
        // Both trips omit trip_short_name and share dep_sched=01:42+01:00 and dest=Hamburg-Altona.
        b.add_trip(RawTrip {
            feed,
            line_key: lk,
            id: TripId::new("pz2z").unwrap(),
            service_date: d,
            short_name: String::new(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (s_fre, st(t_fre, t_fre, 0)),
                (s_nue, st(t_arr_490, t_dep_shared, 1)),
                (s_ham, st(t_ham, t_ham, 2)),
            ],
        });
        b.add_trip(RawTrip {
            feed,
            line_key: lk,
            id: TripId::new("2cf3").unwrap(),
            service_date: d,
            short_name: String::new(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (s_kuf, st(t_kuf, t_kuf, 0)),
                (s_nue, st(t_arr_40420, t_dep_shared, 1)),
                (s_ham, st(t_ham, t_ham, 2)),
            ],
        });
        let tt = b.build().unwrap();
        let mut cw = StationCrosswalk::load_hubs_json_file(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/openboards_hubs.json"),
        )
        .unwrap();
        let resolver = TieredStopResolver::build(&tt, &cw);
        let matcher = TripMatcher::build(&tt);
        let mut health = HealthCounters::with_defaults();

        let mk_entry = |jid: &str, num: i64, t_sched: &str, t_live: &str, plat: &str| BoardEntry {
            eva_number: Some("8000284".into()),
            journey_id: Some(jid.into()),
            time_schedule: Some(t_sched.into()),
            time: Some(t_live.into()),
            time_type: Some("PREVIEW".into()),
            platform: Some(PlatformField::Object {
                name: Some(plat.into()),
                ifopt: None,
            }),
            platform_schedule: Some(PlatformField::Object {
                name: Some(plat.into()),
                ifopt: None,
            }),
            transport: Some(TransportInfo {
                category: Some("NJ".into()),
                journey_number: Some(num),
                journey_description: Some(format!("NJ {num}")),
                direction: Some(DirectionInfo {
                    stop_places: vec![StopPlaceRef {
                        eva_number: Some("8002553".into()),
                        ..Default::default()
                    }],
                }),
                ..Default::default()
            }),
            journey_info: Some(JourneyInfo {
                scheduled_start_time: Some("2026-12-26T18:10:00+01:00".into()),
                destination: Some(StopPlaceRef {
                    eva_number: Some("8002553".into()),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };

        let dep_batch = GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
            direction: BoardDirection::Departure,
            requested_evas: vec!["8000284".into()],
            board_config: BoardConfiguration::None,
            response: BoardResponse {
                departures: vec![
                    mk_entry(
                        "20261226-nj490",
                        490,
                        "2026-12-27T01:42:00+01:00",
                        "2026-12-27T02:04:00+01:00",
                        "4",
                    ),
                    mk_entry(
                        "20261226-nj40420",
                        40420,
                        "2026-12-27T01:42:00+01:00",
                        "2026-12-27T02:05:00+01:00",
                        "4",
                    ),
                ],
                ..Default::default()
            },
            raw_sha256: "aa".repeat(32),
            truncated_types: vec![],
            elapsed: Duration::from_millis(1),
        });
        let arr_batch = GatedPayload::new_commercial_gated(OpenBoardsFetchResult {
            direction: BoardDirection::Arrival,
            requested_evas: vec!["8000284".into()],
            board_config: BoardConfiguration::None,
            response: BoardResponse {
                arrivals: vec![
                    mk_entry(
                        "20261226-nj490",
                        490,
                        "2026-12-27T00:57:00+01:00",
                        "2026-12-27T01:06:00+01:00",
                        "5",
                    ),
                    mk_entry(
                        "20261226-nj40420",
                        40420,
                        "2026-12-27T00:41:00+01:00",
                        "2026-12-27T01:26:00+01:00",
                        "4",
                    ),
                ],
                ..Default::default()
            },
            raw_sha256: "bb".repeat(32),
            truncated_types: vec![],
            elapsed: Duration::from_millis(1),
        });

        let out = decode_openboards_into_overlay(
            &[dep_batch, arr_batch],
            FeedId::new("openboards").unwrap(),
            EpochSec::new(t_arr_40420),
            &tt,
            &mut cw,
            &resolver,
            &matcher,
            &mut health,
            1,
        );
        let ov = &out.inner().overlay;
        let t_490 = tt.trip_idx(&TripId::new("pz2z").unwrap(), d).unwrap();
        let t_40420 = tt.trip_idx(&TripId::new("2cf3").unwrap(), d).unwrap();
        assert_eq!(ov.stop_event(t_490, 1).arr_delay_sec, Some(540));
        assert_eq!(ov.stop_event(t_490, 1).dep_delay_sec, Some(1320));
        // Equal-rank Arrival runs after Departure in sorted order and owns the single track_overrides slot.
        assert_eq!(ov.live_track_at(t_490, 1), Some("5"));
        assert_eq!(ov.stop_event(t_40420, 1).arr_delay_sec, Some(2700));
        assert_eq!(ov.stop_event(t_40420, 1).dep_delay_sec, Some(1380));
        assert_eq!(ov.live_track_at(t_40420, 1), Some("4"));
    }
}
