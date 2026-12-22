//! Static timetable (re)load: `fv_free` + `rv_free` -> `Arc<Timetable>`.
//!
//! Runs on `spawn_blocking` (never on the routing pool) under a single-flight
//! gate. The swap is atomic w.r.t. request snapshots ([`crate::World`]).

use std::sync::Arc;

use chrono::{DateTime, NaiveDate};
use chrono_tz::Europe::Berlin;
use rtr_core::EpochSec;
use rtr_ingest::{IngestOptions, ingest_gtfs_pair_from_dir};
use serde::Serialize;

use crate::audit::AuditEvent;
use crate::error::ApiError;
use crate::state::AppState;

/// Summary of a completed reload.
#[derive(Debug, Clone, Serialize)]
pub struct ReloadReport {
    pub timetable_generation: u64,
    pub stops: usize,
    pub clusters: usize,
    pub trips: usize,
    pub feeds: Vec<(String, String)>,
    pub bad_rows: u64,
    pub elapsed_ms: u64,
}

/// Today's date in `Europe/Berlin` for the given UTC instant.
pub fn berlin_date(now: EpochSec) -> Option<NaiveDate> {
    DateTime::from_timestamp(now.get(), 0).map(|dt| dt.with_timezone(&Berlin).date_naive())
}

/// Loads the static GTFS pair from the configured [`crate::ReloadSource`] and
/// swaps it in (resetting the overlay), then triggers an RT refresh.
pub async fn reload_timetable(state: &Arc<AppState>) -> Result<ReloadReport, ApiError> {
    let Some(source) = state.reload_source.clone() else {
        return Err(ApiError::BadRequest(
            "no --gtfs-dir configured; nothing to reload".to_string(),
        ));
    };
    let Ok(_gate) = state.reload_gate.try_lock() else {
        return Err(ApiError::Conflict("reload already in progress".to_string()));
    };
    let dates = if source.service_dates.is_empty() {
        let today = berlin_date(state.now())
            .ok_or_else(|| ApiError::Internal("clock out of range".to_string()))?;
        vec![today]
    } else {
        source.service_dates.clone()
    };
    let started = std::time::Instant::now();
    let dir = source.gtfs_dir.clone();
    let loaded = tokio::task::spawn_blocking(move || {
        let first = dates.first().copied().unwrap_or(NaiveDate::MIN);
        let mut opts = IngestOptions::for_date(first);
        opts.service_dates = dates;
        ingest_gtfs_pair_from_dir(&dir, &opts)
    })
    .await
    .map_err(|e| ApiError::Internal(format!("reload task failed: {e}")))?
    .map_err(|e| ApiError::Internal(format!("reload failed: {e}")))?;
    let (tt, report) = loaded;
    let bad_rows = report
        .bad_stop_rows
        .saturating_add(report.bad_route_rows)
        .saturating_add(report.bad_calendar_rows)
        .saturating_add(report.bad_trip_rows)
        .saturating_add(report.bad_stop_time_rows)
        .saturating_add(report.bad_transfer_rows)
        .saturating_add(report.bad_level_rows);
    let tt = Arc::new(tt);
    let out = ReloadReport {
        timetable_generation: 0,
        stops: tt.n_stops(),
        clusters: tt.clusters().len(),
        trips: tt.n_trips(),
        feeds: tt
            .feeds()
            .iter()
            .map(|f| (f.id.to_string(), f.content_sha256.clone()))
            .collect(),
        bad_rows,
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    };
    let generation = state.world.install_timetable(tt);
    state.audit.emit(AuditEvent::TimetableReloaded {
        timetable_generation: generation,
        stops: out.stops,
        trips: out.trips,
    });
    state.refresh.trigger();
    state.notify_world_updated();
    Ok(ReloadReport {
        timetable_generation: generation,
        ..out
    })
}
