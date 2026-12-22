//! Static timetable (re)load: `fv_free` + `rv_free` -> `Arc<Timetable>`.
//!
//! Runs on `spawn_blocking` (never on the routing pool) under a single-flight
//! gate. The swap is atomic w.r.t. request snapshots ([`crate::World`]).

use std::sync::Arc;

use chrono::{DateTime, Days, NaiveDate};
use chrono_tz::Europe::Berlin;
use rtr_core::EpochSec;
use rtr_ingest::{IngestOptions, ingest_gtfs_pair_from_dir};
use serde::Serialize;

use crate::audit::AuditEvent;
use crate::config::{parse_transfer_times_json, resolve_transfer_times_path};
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
    pub service_dates: Vec<String>,
    pub transfer_times_hubs: u64,
    pub bad_rows: u64,
    pub elapsed_ms: u64,
}

/// Today's date in `Europe/Berlin` for the given UTC instant.
pub fn berlin_date(now: EpochSec) -> Option<NaiveDate> {
    DateTime::from_timestamp(now.get(), 0).map(|dt| dt.with_timezone(&Berlin).date_naive())
}

/// Generates the inclusive rolling service-date window
/// `[today, today+1, ..., today+days_ahead]` in `Europe/Berlin`.
pub fn rolling_service_dates(now: EpochSec, days_ahead: u32) -> Option<Vec<NaiveDate>> {
    let today = berlin_date(now)?;
    let mut dates = Vec::with_capacity(usize::try_from(days_ahead).unwrap_or(0).saturating_add(1));
    for offset in 0..=days_ahead {
        let day = today.checked_add_days(Days::new(u64::from(offset)))?;
        dates.push(day);
    }
    Some(dates)
}

/// Returns `true` when the loaded service-date window is stale relative to
/// `today_berlin` (`YYYY-MM-DD`) and should roll forward across midnight.
///
/// Returns `false` when `loaded_dates` is empty (no timetable loaded yet), and
/// `true` when `today_berlin` is missing or is no longer the first date in
/// `loaded_dates`.
pub fn needs_midnight_rollover(loaded_dates: &[String], today_berlin: &str) -> bool {
    let Some(first) = loaded_dates.first() else {
        return false;
    };
    first.as_str() != today_berlin || !loaded_dates.iter().any(|d| d == today_berlin)
}

/// Computes `(formatted_dates, min_date, max_date, days_remaining)` from the
/// loaded timetable service dates relative to `today`.
pub fn summarize_service_dates(
    service_dates: &[NaiveDate],
    today: NaiveDate,
) -> (Vec<String>, Option<String>, Option<String>, i64) {
    let mut sorted: Vec<NaiveDate> = service_dates.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let formatted: Vec<String> = sorted
        .iter()
        .map(|d| d.format("%Y-%m-%d").to_string())
        .collect();
    let min_date = sorted.first().map(|d| d.format("%Y-%m-%d").to_string());
    let max_date = sorted.last().map(|d| d.format("%Y-%m-%d").to_string());
    let days_remaining = sorted
        .last()
        .map_or(-1, |max_d| max_d.signed_duration_since(today).num_days());
    (formatted, min_date, max_date, days_remaining)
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
    let now = state.now();
    let today =
        berlin_date(now).ok_or_else(|| ApiError::Internal("clock out of range".to_string()))?;
    let dates = if source.service_dates.is_empty() {
        rolling_service_dates(now, state.config.service_days_ahead)
            .ok_or_else(|| ApiError::Internal("clock out of range".to_string()))?
    } else {
        source.service_dates.clone()
    };

    let explicit_tt = state.config.transfer_times_path.as_deref();
    let resolved_tt = resolve_transfer_times_path(explicit_tt, Some(source.gtfs_dir.as_path()));
    if let Some(tt_path) = resolved_tt {
        match parse_transfer_times_json(&tt_path) {
            Ok(cfg) => state.world.set_transfer_times(cfg),
            Err(err) if explicit_tt.is_some() => {
                return Err(ApiError::Internal(err));
            }
            Err(err) => {
                tracing::warn!(%err, "ignoring unreadable auto-discovered transfer_times.json");
            }
        }
    }

    let started = std::time::Instant::now();
    let dir = source.gtfs_dir.clone();
    let requested_dates = dates.clone();
    let db_rail_only = state.config.db_rail_only;
    let rail_only = state.config.rail_only;
    let single_gtfs_feed = state.config.single_gtfs_feed;
    let loaded = tokio::task::spawn_blocking(move || {
        let first = dates.first().copied().unwrap_or(NaiveDate::MIN);
        let mut opts = IngestOptions::for_date(first)
            .with_db_rail_only(db_rail_only)
            .with_rail_only(rail_only);
        opts.allow_single_feed_override = single_gtfs_feed;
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
    let effective_dates = if tt.service_dates().is_empty() {
        requested_dates.as_slice()
    } else {
        tt.service_dates()
    };
    let (loaded_dates, min_date, max_date, days_remaining) =
        summarize_service_dates(effective_dates, today);
    let transfer_times_hubs = state.world.transfer_times_hubs();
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
        service_dates: loaded_dates.clone(),
        transfer_times_hubs,
        bad_rows,
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    };
    let generation = state.world.install_timetable(tt);
    state.world.record_static_gtfs_loaded(
        now.get(),
        loaded_dates,
        min_date,
        max_date,
        days_remaining,
    );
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn rolling_service_dates_respects_berlin_timezone_and_days_ahead() {
        // 2026-12-22T23:30:00Z is 2026-12-23T00:30:00+01:00 in Europe/Berlin.
        let instant = DateTime::parse_from_rfc3339("2026-12-22T23:30:00Z")
            .unwrap()
            .timestamp();
        let now = EpochSec::new(instant);
        assert_eq!(
            rolling_service_dates(now, 0).unwrap(),
            vec![NaiveDate::from_ymd_opt(2026, 12, 23).unwrap()]
        );
        assert_eq!(
            rolling_service_dates(now, 2).unwrap(),
            vec![
                NaiveDate::from_ymd_opt(2026, 12, 23).unwrap(),
                NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(),
                NaiveDate::from_ymd_opt(2026, 12, 25).unwrap(),
            ]
        );
    }

    #[test]
    fn needs_midnight_rollover_handles_empty_current_and_stale_windows() {
        assert!(!needs_midnight_rollover(&[], "2026-12-22"));
        let window = vec![
            "2026-12-22".to_string(),
            "2026-12-23".to_string(),
            "2026-12-24".to_string(),
        ];
        assert!(!needs_midnight_rollover(&window, "2026-12-22"));
        assert!(needs_midnight_rollover(&window, "2026-12-23"));
        assert!(needs_midnight_rollover(&window, "2026-12-21"));
        assert!(needs_midnight_rollover(&window, "2026-12-25"));
    }

    #[test]
    fn summarize_service_dates_sorts_dedups_and_computes_days_remaining() {
        let today = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        assert_eq!(
            summarize_service_dates(&[], today),
            (vec![], None, None, -1)
        );
        let dates = vec![
            NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(),
            NaiveDate::from_ymd_opt(2026, 12, 22).unwrap(),
            NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(),
        ];
        let (fmt, min_d, max_d, rem) = summarize_service_dates(&dates, today);
        assert_eq!(fmt, vec!["2026-12-22", "2026-12-24"]);
        assert_eq!(min_d.as_deref(), Some("2026-12-22"));
        assert_eq!(max_d.as_deref(), Some("2026-12-24"));
        assert_eq!(rem, 2);
        let expired = vec![NaiveDate::from_ymd_opt(2026, 12, 20).unwrap()];
        assert_eq!(summarize_service_dates(&expired, today).3, -2);
    }
}
