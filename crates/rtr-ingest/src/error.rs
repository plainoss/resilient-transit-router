//! Error types for `rtr-ingest`.

use thiserror::Error;

/// Errors returned by feed ingestion and realtime decoding.
#[derive(Debug, Error)]
pub enum IngestError {
    #[error(
        "FV-only feed rejected: load fv_free and rv_free together (or set allow_single_feed_override = true)"
    )]
    FvOnlyRejected,

    #[error("no static GTFS feeds supplied")]
    NoFeeds,

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("missing required GTFS file {file} in feed {feed}")]
    MissingFile { feed: String, file: String },

    #[error("invalid zip archive in feed {feed}: {reason}")]
    InvalidZip { feed: String, reason: String },

    #[error("CSV parse error in feed {feed}/{file}: {reason}")]
    Csv {
        feed: String,
        file: String,
        reason: String,
    },

    #[error("invalid timezone {tz:?}: {reason}")]
    InvalidTimezone { tz: String, reason: String },

    #[error("invalid service date {value:?}")]
    InvalidDate { value: String },

    #[error("invalid GTFS-RT protobuf payload: {0}")]
    Protobuf(String),

    #[error(
        "unsupported GTFS-RT FeedHeader.incrementality value {value} (only FULL_DATASET=0 is supported)"
    )]
    UnsupportedIncrementality { value: i32 },

    #[error("timetable build error: {0}")]
    Timetable(#[from] rtr_timetable::TimetableError),

    #[error("invalid station crosswalk: {0}")]
    InvalidCrosswalk(String),
}
