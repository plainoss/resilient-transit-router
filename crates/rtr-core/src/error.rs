use thiserror::Error;

/// Unified error type for `rtr-core` invariant and validation failures.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum RtrError {
    #[error("invalid identifier for {kind}: {reason}")]
    InvalidId {
        kind: &'static str,
        reason: String,
    },

    #[error("invalid service date {value:?}: expected YYYY-MM-DD")]
    InvalidServiceDate { value: String },

    #[error("invalid journey_uid {value:?}: {reason}")]
    InvalidJourneyUid { value: String, reason: String },

    #[error("disallowed license tag {tag:?}: {reason}")]
    InvalidLicense { tag: String, reason: String },

    #[error("causal leakage rejected for {gate}: {reason}")]
    CausalViolation { gate: &'static str, reason: String },

    #[error("invalid query request: {reason}")]
    InvalidQuery { reason: String },

    #[error("footpath leg cannot form a TransitRunKey")]
    FootpathNotTransitRun,

    #[error("invalid feature schema: {reason}")]
    InvalidSchema { reason: String },

    #[error("invalid .rtrm v2 container: {reason}")]
    InvalidRtrm { reason: String },

    #[error("invalid Student-t degrees of freedom {nu}: expected 0.0 (Gaussian) or finite >= 3.0")]
    InvalidStudentNu { nu: f32 },

    #[error("serialization error: {0}")]
    Serialization(String),
}

pub type Result<T> = std::result::Result<T, RtrError>;
