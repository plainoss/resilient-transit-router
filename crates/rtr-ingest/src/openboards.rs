//! Commercial-gated DB OpenBoards poller stub.
//!
//! **Deferred to Stage 6.** Always emits [`GatedPayload<T>`] — never
//! [`rtr_core::OpenPayload<T>`] — so commercial-restricted data cannot leak
//! into Silver archiving, cross-border stitching, or open releases.

use rtr_core::GatedPayload;

/// Opaque OpenBoards record placeholder (Stage 6).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenBoardsRecord {
    pub station_eva: String,
    pub payload_json: String,
}

/// Stage 6 stub returning a [`GatedPayload`] exclusively.
pub fn wrap_openboards_record(record: OpenBoardsRecord) -> GatedPayload<OpenBoardsRecord> {
    GatedPayload::new_commercial_gated(record)
}
