#![forbid(unsafe_code)]
//! Core domain model and safety invariants for Resilient Transit Router v2.
//!
//! All types in this crate are shared across the 9-crate workspace so that
//! licensing boundaries, temporal separation (`SchedEpoch` vs `RtEpoch`),
//! causal observation gating (`&dyn Clock`), and determinism stamps are
//! enforced uniformly from ingestion through serving.

pub mod causal;
pub mod dto;
pub mod error;
pub mod ids;
pub mod journey;
pub mod license;
pub mod schema;
pub mod time;

pub use causal::{
    BucketedAt, Clock, FINAL_LOCK_SEC, FixedClock, MAX_CANCEL_RIS_PROB, MAX_OBS_UPSTREAM_WEIGHT,
    MIN_LEAD_SEC, SETTLE_LAG_SEC, SettledAt, SystemClock,
};
pub use dto::{
    DegradedReason, FeedHealth, HealthSnapshot, QueryRequest, RiskProfile, TicketMode, WalkPace,
};
pub use error::{Result, RtrError};
pub use ids::{
    AgencyId, ClusterEpoch, ClusterId, FactorVec, FeedId, LevelTag, OperatorUid, RouteId, StopId,
    TripId, TzId,
};
pub use journey::{
    DEFAULT_TIME_TOL_SEC, JourneyUidKey, JourneyUidV2, ParsedJourneyUid, norm_line_token,
    parse_journey_uid_dual_read, within_tolerance_sec,
};
pub use license::{COMMERCIAL_GATED_TAG, GatedPayload, OpenLicense, OpenPayload};
pub use schema::{
    FeatureField, FeatureSchema, FieldDtype, RTRM_ALIGNMENT, RTRM_HEADER_SIZE, RTRM_MAGIC,
    RTRM_TRAILER_SIZE, RTRM_VERSION, ReplayManifest, RtrmHeader, RtrmManifest, RtrmSection,
    RtrmTrailer, SILVER_SCHEMA, SilverField, StudentNu, XMaskPolarity, crc32c, sha256_bytes,
    sha256_hex,
};
pub use time::{EpochSec, LegKind, RealtimeState, RtEpoch, SchedEpoch, TransitRunKey};
