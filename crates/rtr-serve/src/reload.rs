//! Static timetable (re)load: `fv_free` + `rv_free` -> `Arc<Timetable>`.
//!
//! Runs on `spawn_blocking` (never on the routing pool) under a single-flight
//! gate. The swap is atomic w.r.t. request snapshots ([`crate::World`]).

use std::path::Path;
use std::sync::Arc;

use chrono::{DateTime, Days, NaiveDate};
use chrono_tz::Europe::Berlin;
use rtr_core::EpochSec;
use rtr_ingest::{HorizonOptions, IngestOptions, TemplateHorizon, ingest_gtfs_pair_from_dir};
use rtr_routing::{PlatformLayoutIndex, PlatformLayoutsConfig};
use serde::Serialize;

use crate::audit::AuditEvent;
use crate::config::{
    ServeConfig, TransferTimesConfig, parse_hub_islands_json, parse_platform_layouts_json,
    parse_transfer_times_json, resolve_platform_layouts_path, resolve_transfer_times_path,
};
use crate::error::ApiError;
use crate::state::AppState;
use crate::world::PlatformLayoutsExtras;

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

/// Horizon-aware midnight rollover check supporting optional previous-day
/// overnight carry-over trips (`today - 1 day`).
///
/// Returns `false` when `loaded_dates` is empty. Otherwise requires:
/// - `loaded_dates` contains `today_berlin`,
/// - `loaded_dates.first()` is `today_berlin` or `today_berlin - 1 day`, and
/// - `loaded_dates.last()` reaches at least `today_berlin + days_ahead`.
pub fn needs_midnight_rollover_with_horizon(
    loaded_dates: &[String],
    today_berlin: &str,
    days_ahead: u32,
) -> bool {
    let Some(first) = loaded_dates.first() else {
        return false;
    };
    let Ok(today) = NaiveDate::parse_from_str(today_berlin, "%Y-%m-%d") else {
        return needs_midnight_rollover(loaded_dates, today_berlin);
    };
    let yesterday_str = today.pred_opt().map(|d| d.format("%Y-%m-%d").to_string());
    let expected_max_str = today
        .checked_add_days(Days::new(u64::from(days_ahead)))
        .map(|d| d.format("%Y-%m-%d").to_string());
    let first_ok =
        first.as_str() == today_berlin || yesterday_str.as_deref() == Some(first.as_str());
    let has_today = loaded_dates.iter().any(|d| d == today_berlin);
    let has_horizon = expected_max_str
        .as_deref()
        .is_none_or(|exp| loaded_dates.last().is_some_and(|l| l.as_str() >= exp));
    !(first_ok && has_today && has_horizon)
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

fn find_existing_file(file_name: &str, candidates: &[Option<&Path>]) -> Option<std::path::PathBuf> {
    candidates.iter().flatten().find_map(|dir| {
        let p = dir.join(file_name);
        p.is_file().then_some(p)
    })
}

fn read_transfer_times_config(
    config: &ServeConfig,
    fallback_dir: Option<&Path>,
) -> Result<Option<TransferTimesConfig>, ApiError> {
    let explicit_tt = config.transfer_times_path.as_deref();
    let resolved_tt = resolve_transfer_times_path(explicit_tt, config.data_dir.as_deref())
        .or_else(|| resolve_transfer_times_path(None, fallback_dir));
    let Some(tt_path) = resolved_tt else {
        return Ok(None);
    };
    match parse_transfer_times_json(&tt_path) {
        Ok(cfg) => Ok(Some(cfg)),
        Err(err) if explicit_tt.is_some() => Err(ApiError::Internal(err)),
        Err(err) => {
            tracing::warn!(%err, "ignoring unreadable auto-discovered transfer_times.json");
            Ok(None)
        }
    }
}

fn read_platform_layouts_with_extras(
    config: &ServeConfig,
    fallback_dir: Option<&Path>,
) -> Result<Option<(PlatformLayoutsConfig, PlatformLayoutsExtras)>, ApiError> {
    let explicit_pl = config.platform_layouts_path.as_deref();
    let resolved_pl = resolve_platform_layouts_path(explicit_pl, config.data_dir.as_deref())
        .or_else(|| fallback_dir.and_then(|d| resolve_platform_layouts_path(None, Some(d))));
    let Some(pl_path) = resolved_pl else {
        return Ok(None);
    };
    let cfg = match parse_platform_layouts_json(&pl_path) {
        Ok(cfg) => cfg,
        Err(err) if explicit_pl.is_some() => {
            return Err(ApiError::Internal(err));
        }
        Err(err) => {
            tracing::warn!(%err, path = %pl_path.display(), "ignoring unreadable auto-discovered platform_layouts.json");
            return Ok(None);
        }
    };

    let search_dirs = [config.data_dir.as_deref(), pl_path.parent(), fallback_dir];
    let mut extras = PlatformLayoutsExtras::default();
    if let Some(hp_path) = find_existing_file("hub_platforms.json", &search_dirs) {
        match std::fs::read_to_string(&hp_path) {
            Ok(raw) => {
                match PlatformLayoutIndex::parse_hub_platforms_p_swap(&raw) {
                    Ok(p_swap) => extras.p_swap_by_hub_cat = Some(p_swap),
                    Err(err) => {
                        tracing::warn!(%err, path = %hp_path.display(), "failed to parse hub_platforms p_swap")
                    }
                }
                match parse_hub_islands_json(&raw) {
                    Ok(islands) => extras.hub_islands = Some(islands),
                    Err(err) => {
                        tracing::warn!(%err, path = %hp_path.display(), "failed to parse hub_platforms hub_islands")
                    }
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, path = %hp_path.display(), "unreadable hub_platforms.json");
            }
        }
    }
    if let Some(cb_path) = find_existing_file("cross_border_stations.json", &search_dirs) {
        match std::fs::read_to_string(&cb_path) {
            Ok(raw) => match PlatformLayoutIndex::parse_kopfbahnhof_keys(&raw) {
                Ok(keys) => extras.kopfbahnhof_keys = Some(keys),
                Err(err) => {
                    tracing::warn!(%err, path = %cb_path.display(), "failed to parse kopfbahnhof_keys")
                }
            },
            Err(err) => {
                tracing::warn!(error = %err, path = %cb_path.display(), "unreadable cross_border_stations.json");
            }
        }
    }

    Ok(Some((cfg, extras)))
}

/// Loads and validates `platform_layouts.json` (plus optional `hub_platforms.json`
/// `p_swap_by_hub_cat` / `hub_islands` and `cross_border_stations.json`
/// `kopfbahnhof_keys`) into `state.world`.
///
/// Returns `Err` when an explicit `platform_layouts_path` fails validation/read,
/// and logs a warning while ignoring an unreadable auto-discovered file.
pub fn load_platform_layouts_for_state(
    state: &AppState,
    fallback_dir: Option<&Path>,
) -> Result<(), ApiError> {
    if let Some((cfg, extras)) = read_platform_layouts_with_extras(&state.config, fallback_dir)? {
        state.world.set_platform_layouts_with_extras(cfg, extras);
    }
    Ok(())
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
    let is_rolling = source.service_dates.is_empty();
    let dates = if is_rolling {
        rolling_service_dates(now, state.config.service_days_ahead)
            .ok_or_else(|| ApiError::Internal("clock out of range".to_string()))?
    } else {
        source.service_dates.clone()
    };
    let overnight_carryover_date = if is_rolling {
        dates.first().and_then(|d| d.pred_opt())
    } else {
        None
    };

    // Parse & validate sidecar configs up front so a bad explicit file rejects
    // before ingest and a failed ingest leaves `state.world` untouched.
    let pending_transfer_times =
        read_transfer_times_config(&state.config, Some(source.gtfs_dir.as_path()))?;
    let pending_platform_layouts =
        read_platform_layouts_with_extras(&state.config, Some(source.gtfs_dir.as_path()))?;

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
        opts.overnight_carryover_date = overnight_carryover_date;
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
    let effective_dates = if !tt.primary_service_dates().is_empty() {
        tt.primary_service_dates()
    } else if !tt.service_dates().is_empty() {
        tt.service_dates()
    } else {
        requested_dates.as_slice()
    };
    let (loaded_dates, min_date, max_date, days_remaining) =
        summarize_service_dates(effective_dates, today);
    let horizon_config_changed =
        pending_transfer_times.is_some() || pending_platform_layouts.is_some();
    if let Some(cfg) = pending_transfer_times {
        state.world.set_transfer_times(cfg);
    }
    if let Some((cfg, extras)) = pending_platform_layouts {
        state.world.set_platform_layouts_with_extras(cfg, extras);
    }
    if horizon_config_changed && let Some(h) = state.world.horizon() {
        h.invalidate_cache();
    }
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
    if state.config.future_gtfs_path.is_some() || state.config.enable_template_horizon {
        spawn_horizon_load(Arc::clone(state));
    }
    Ok(ReloadReport {
        timetable_generation: generation,
        ..out
    })
}

fn path_stamp(path: &Path) -> Option<(std::path::PathBuf, u64, u64, u32)> {
    let meta = std::fs::metadata(path).ok()?;
    let (mtime_secs, mtime_nanos) = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or((0, 0), |d| (d.as_secs(), d.subsec_nanos()));
    let len = if meta.is_file() {
        meta.len()
    } else {
        // For directories, sum sizes & max mtime of immediate zip/file entries.
        let mut total = 0u64;
        let mut max_mt = (mtime_secs, mtime_nanos);
        if let Ok(rd) = std::fs::read_dir(path) {
            for entry in rd.filter_map(Result::ok) {
                if let Ok(m) = entry.metadata()
                    && m.is_file()
                {
                    total = total.saturating_add(m.len());
                    if let Ok(mt) = m.modified()
                        && let Ok(d) = mt.duration_since(std::time::UNIX_EPOCH)
                    {
                        let cand = (d.as_secs(), d.subsec_nanos());
                        if cand > max_mt {
                            max_mt = cand;
                        }
                    }
                }
            }
        }
        return Some((path.to_path_buf(), total, max_mt.0, max_mt.1));
    };
    Some((path.to_path_buf(), len, mtime_secs, mtime_nanos))
}

/// Loads the compact [`TemplateHorizon`] in a background `spawn_blocking` task
/// and installs it atomically into `state.world` without blocking `/readyz`.
pub fn spawn_horizon_load(state: Arc<AppState>) {
    let future_path = state.config.future_gtfs_path.clone();
    let (path, same_namespace, source_label) = match future_path {
        Some(p) => {
            let label = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("future_gtfs")
                .to_string();
            let same_ns = state
                .reload_source
                .as_ref()
                .is_some_and(|s| s.gtfs_dir == p);
            (p, same_ns, label)
        }
        None => {
            let Some(ref src) = state.reload_source else {
                return;
            };
            (src.gtfs_dir.clone(), true, "primary".to_string())
        }
    };
    let stamp = path_stamp(&path);
    if stamp.is_some() && state.world.horizon().is_some() && state.world.horizon_stamp() == stamp {
        tracing::debug!(path = %path.display(), "template horizon unchanged; skipping reload");
        return;
    }
    if !state.world.try_begin_horizon_load() {
        state.world.request_horizon_reload_pending();
        tracing::debug!(path = %path.display(), "template horizon load already in flight; marked pending");
        return;
    }
    let _ = state.world.take_horizon_reload_pending();
    let max_cached_days = state.config.horizon_cache_days;
    let db_rail_only = state.config.db_rail_only;
    // Always keep the compact template horizon rail-only unless explicitly disabled
    // on non-unified feeds; rail is ~5% of DELFI and keeps RSS well under 6 GB.
    let rail_only = state.config.rail_only || !same_namespace;
    let single_feed = state.config.single_gtfs_feed || !same_namespace;

    tokio::spawn(async move {
        struct Guard {
            state: Arc<AppState>,
            active: bool,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                if self.active {
                    self.state.world.finish_horizon_load();
                }
            }
        }
        let mut guard = Guard {
            state: Arc::clone(&state),
            active: true,
        };
        let started = std::time::Instant::now();
        let label_log = source_label.clone();
        let path_log = path.clone();
        let res = tokio::task::spawn_blocking(move || {
            let hopts = HorizonOptions {
                allow_single_feed_override: single_feed,
                db_rail_only,
                rail_only,
                ..HorizonOptions::default()
            };
            TemplateHorizon::from_path(&path, &hopts)
        })
        .await;
        match res {
            Ok(Ok((horizon, _rep))) => {
                let bounds = horizon.date_bounds();
                let trip_templates = horizon.template_trip_count();
                let stop_times = horizon.template_stop_time_count();
                let stops = horizon.stop_count();
                let h_gen = state.world.next_horizon_generation();
                let store = Arc::new(crate::horizon::HorizonStore::new(
                    Arc::new(horizon),
                    source_label,
                    same_namespace,
                    h_gen,
                    max_cached_days,
                ));
                state.world.set_horizon_stamp(stamp);
                state.world.set_horizon(store);
                state.notify_world_updated();
                tracing::info!(
                    source = %label_log,
                    path = %path_log.display(),
                    same_namespace,
                    template_trips = trip_templates,
                    template_stop_times = stop_times,
                    stops,
                    date_min = ?bounds.map(|(a, _)| a.format("%Y-%m-%d").to_string()),
                    date_max = ?bounds.map(|(_, b)| b.format("%Y-%m-%d").to_string()),
                    elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                    "template horizon loaded"
                );
            }
            Ok(Err(err)) => {
                tracing::error!(
                    source = %label_log,
                    path = %path_log.display(),
                    %err,
                    "failed to load template horizon; future dates remain unavailable"
                );
            }
            Err(join_err) => {
                tracing::error!(
                    source = %label_log,
                    error = %join_err,
                    "template horizon loader task panicked"
                );
            }
        }
        guard.active = false;
        state.world.finish_horizon_load();
        if state.world.take_horizon_reload_pending() {
            spawn_horizon_load(state);
        }
    });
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
    fn needs_midnight_rollover_with_horizon_handles_overnight_carryover() {
        assert!(!needs_midnight_rollover_with_horizon(&[], "2026-12-22", 2));
        let with_carry = vec![
            "2026-12-21".to_string(),
            "2026-12-22".to_string(),
            "2026-12-23".to_string(),
            "2026-12-24".to_string(),
        ];
        // Fresh window including previous-day overnight carryover trips.
        assert!(!needs_midnight_rollover_with_horizon(
            &with_carry,
            "2026-12-22",
            2
        ));
        // Next midnight: horizon no longer covers today+2 (2026-12-25) and first is 2 days old.
        assert!(needs_midnight_rollover_with_horizon(
            &with_carry,
            "2026-12-23",
            2
        ));
        // Without carryover trips (no overnight trains), Dec 22->23 still rolls over.
        let no_carry = vec![
            "2026-12-22".to_string(),
            "2026-12-23".to_string(),
            "2026-12-24".to_string(),
        ];
        assert!(!needs_midnight_rollover_with_horizon(
            &no_carry,
            "2026-12-22",
            2
        ));
        assert!(needs_midnight_rollover_with_horizon(
            &no_carry,
            "2026-12-23",
            2
        ));
        // Two-day-old carryover trips must trigger rollover even if horizon is met.
        let stale_first = vec![
            "2026-12-21".to_string(),
            "2026-12-22".to_string(),
            "2026-12-23".to_string(),
            "2026-12-24".to_string(),
            "2026-12-25".to_string(),
        ];
        assert!(needs_midnight_rollover_with_horizon(
            &stale_first,
            "2026-12-23",
            2
        ));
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
