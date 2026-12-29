//! Admin handlers (`/admin/status`, `/admin/reload`, `/admin/audit-stats`).
//!
//! Mounted **only** on the admin listener (`--admin-bind` / `ADMIN_BIND`,
//! default `127.0.0.1:8081`); the public router never serves `/admin/*`, and
//! the admin router never serves `/api/*`.

use std::fmt::Write as _;
use std::sync::Arc;

use axum::Json;
use axum::extract::{Request, State};
use axum::http::header;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde::Serialize;

use crate::audit::AuditStats;
use crate::error::ApiError;
use crate::readiness::{Assessment, assess};
use crate::refresh::RefreshStats;
use crate::reload::{ReloadReport, reload_timetable};
use crate::shadow::ShadowStats;
use crate::state::{AppState, ModelReloadReport, RouteCountersSnapshot};
use crate::world::{RtSourcesObservabilitySnapshot, RuntimeObservabilitySnapshot};

/// Optional bearer-token gate (`Authorization: Bearer <token>`).
pub async fn require_admin(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    if let Some(expected) = state.config.admin_token.as_deref() {
        let ok = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .is_some_and(|got| constant_time_eq(got.as_bytes(), expected.as_bytes()));
        if !ok {
            return ApiError::Unauthorized.into_response();
        }
    }
    next.run(req).await
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let da = rtr_core::sha256_bytes(a);
    let db = rtr_core::sha256_bytes(b);
    da.iter()
        .zip(db.iter())
        .fold(0u8, |acc, (x, y)| acc | (x ^ y))
        == 0
}

#[derive(Serialize)]
pub struct StatusBody {
    pub version: &'static str,
    pub role: String,
    pub spa_enabled: bool,
    pub allow_no_forecast: bool,
    pub require_rt: bool,
    pub routing_threads: usize,
    pub max_concurrent_routes: usize,
    pub route_permits_available: usize,
    pub reload_configured: bool,
    pub model_reload_configured: bool,
    pub service_days_ahead: u32,
    pub db_rail_only: bool,
    pub transfer_times_configured: bool,
    pub calendar_json_configured: bool,
    pub rt_fallback_configured: bool,
    pub rt_merge_mode: String,
    pub rt_openboards_enabled: bool,
    pub rt_siri_configured: bool,
    pub rt_sources: RtSourcesObservabilitySnapshot,
    pub inference_failed: bool,
    pub calib_wal_offset: u64,
    pub uptime_sec: i64,
    pub assessment: Assessment,
    pub observability: RuntimeObservabilitySnapshot,
    pub skipped_stop_events: u64,
    pub trips_with_skipped_stops: u64,
    pub routes: RouteCountersSnapshot,
    pub refresh: RefreshStats,
    pub shadow: ShadowStats,
    pub audit: AuditStats,
}

/// `GET /admin/status`.
pub async fn status(State(state): State<Arc<AppState>>) -> Json<StatusBody> {
    let now = state.now();
    let overlay_counts = state.world.overlay_counts();
    let spa_enabled = state
        .config
        .web_dist
        .as_ref()
        .is_some_and(|d| d.join("index.html").is_file());
    let assessment = assess(&state, now);
    let observability = state.world.observability_snapshot(now);
    Json(StatusBody {
        version: env!("CARGO_PKG_VERSION"),
        role: state.config.role.clone(),
        spa_enabled,
        allow_no_forecast: state.config.allow_no_forecast,
        require_rt: state.config.require_rt,
        routing_threads: state.pool.num_threads(),
        max_concurrent_routes: state.config.max_concurrent_routes,
        route_permits_available: state.route_gate.available_permits(),
        reload_configured: state.reload_source.is_some(),
        model_reload_configured: state.model_reloader().is_some(),
        service_days_ahead: state.config.service_days_ahead,
        db_rail_only: state.config.db_rail_only,
        transfer_times_configured: state.config.transfer_times_path.is_some()
            || observability.transfer_times_loaded_hubs > 0,
        calendar_json_configured: state.config.calendar_json_path.is_some(),
        rt_fallback_configured: state.config.rt_fallback_url.is_some(),
        rt_merge_mode: state.world.rt_merge_mode().as_str().to_string(),
        rt_openboards_enabled: state.world.rt_openboards_enabled(),
        rt_siri_configured: state.world.rt_siri_configured(),
        rt_sources: state.world.rt_sources_snapshot(),
        inference_failed: observability.inference_failed,
        calib_wal_offset: state.world.calib_wal_offset(),
        uptime_sec: now.get().saturating_sub(state.started_at.get()),
        assessment,
        observability,
        skipped_stop_events: overlay_counts.skipped_stop_events,
        trips_with_skipped_stops: overlay_counts.trips_with_skipped_stops,
        routes: state.route_counters(),
        refresh: state.refresh.stats(),
        shadow: state.shadow.stats(),
        audit: state.audit.stats(),
    })
}

/// `POST /admin/reload` — single-flight GTFS reload (`409` if one is running).
pub async fn reload(State(state): State<Arc<AppState>>) -> Result<Json<ReloadReport>, ApiError> {
    reload_timetable(&state).await.map(Json)
}

/// `GET /admin/audit-stats`.
pub async fn audit_stats(State(state): State<Arc<AppState>>) -> Json<AuditStats> {
    Json(state.audit.stats())
}

/// `POST /admin/reload-model` — invokes optional [`crate::ModelReloader`].
/// Returns `501 Not Implemented` when no model loader is wired (e.g. edge build).
pub async fn reload_model(
    State(state): State<Arc<AppState>>,
) -> Result<Json<ModelReloadReport>, ApiError> {
    let Some(reloader) = state.model_reloader() else {
        return Err(ApiError::NotImplemented(
            "model reloader not configured".to_string(),
        ));
    };
    let report = tokio::task::spawn_blocking(move || reloader.reload())
        .await
        .map_err(|e| ApiError::Internal(format!("model reload task failed: {e}")))?
        .map_err(ApiError::Internal)?;
    Ok(Json(report))
}

#[derive(Serialize)]
pub struct ShadowTransitionBody {
    pub promoted: bool,
    pub rolled_back: bool,
    pub shadow: ShadowStats,
}

/// `POST /admin/shadow-promote` — promotes the current challenger to champion,
/// pinning the previous champion as `N-1`.
pub async fn shadow_promote(
    State(state): State<Arc<AppState>>,
) -> Result<Json<ShadowTransitionBody>, ApiError> {
    if !state.shadow.promote_challenger() {
        return Err(ApiError::Conflict(
            "no challenger forecast installed".to_string(),
        ));
    }
    Ok(Json(ShadowTransitionBody {
        promoted: true,
        rolled_back: false,
        shadow: state.shadow.stats(),
    }))
}

/// `POST /admin/shadow-rollback` — restores the pinned `N-1` champion.
pub async fn shadow_rollback(
    State(state): State<Arc<AppState>>,
) -> Result<Json<ShadowTransitionBody>, ApiError> {
    if !state.shadow.rollback() {
        return Err(ApiError::Conflict(
            "no previous (N-1) champion forecast pinned".to_string(),
        ));
    }
    Ok(Json(ShadowTransitionBody {
        promoted: false,
        rolled_back: true,
        shadow: state.shadow.stats(),
    }))
}

/// `GET /metrics` — Prometheus text exposition (`0.0.4`, pure safe Rust).
pub async fn metrics(State(state): State<Arc<AppState>>) -> Response {
    let body = render_prometheus_metrics(&state);
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

fn push_metric(
    out: &mut String,
    name: &str,
    kind: &str,
    help: &str,
    value: impl std::fmt::Display,
) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} {kind}");
    let _ = writeln!(out, "{name} {value}");
}

fn push_opt_metric(out: &mut String, name: &str, kind: &str, help: &str, value: Option<f64>) {
    if let Some(v) = value.filter(|x| x.is_finite()) {
        push_metric(out, name, kind, help, v);
    }
}

/// Renders all serving metrics in Prometheus exposition format `0.0.4`.
pub fn render_prometheus_metrics(state: &AppState) -> String {
    let now = state.now();
    let overlay_counts = state.world.overlay_counts();
    let assessment = assess(state, now);
    let obs = state.world.observability_snapshot(now);
    let routes = state.route_counters();
    let route_duration = state.route_duration_snapshot();
    let route_permits_available = state.route_gate.available_permits();
    let route_in_flight = state
        .config
        .max_concurrent_routes
        .max(1)
        .saturating_sub(route_permits_available);
    let sse_clients_active = state
        .config
        .max_sse_clients
        .max(1)
        .saturating_sub(state.sse_gate.available_permits());
    let route_requests_total = routes
        .served
        .saturating_add(routes.rejected)
        .saturating_add(routes.overloaded);
    let refresh = state.refresh.stats();
    let audit = state.audit.stats();
    let last_entity_change_ts = assessment
        .health
        .feeds
        .iter()
        .map(|f| f.last_entity_change_ts.get())
        .max()
        .unwrap_or(0);
    let forecast_age_sec = assessment.forecast.age_sec.unwrap_or(-1);

    let mut out = String::with_capacity(2048);
    push_metric(
        &mut out,
        "rtr_route_requests_total",
        "counter",
        "Total /api/route requests handled (served + rejected + overloaded).",
        route_requests_total,
    );
    push_metric(
        &mut out,
        "rtr_route_rejected_total",
        "counter",
        "Total /api/route requests rejected with 4xx/5xx (excluding overload).",
        routes.rejected,
    );
    push_metric(
        &mut out,
        "rtr_route_overloaded_total",
        "counter",
        "Total /api/route requests shed with 503 overload.",
        routes.overloaded,
    );
    push_metric(
        &mut out,
        "rtr_route_in_flight",
        "gauge",
        "Current number of /api/route requests executing or waiting inside the route gate.",
        route_in_flight,
    );
    push_metric(
        &mut out,
        "rtr_route_permits_available",
        "gauge",
        "Available concurrency permits in the /api/route semaphore gate.",
        route_permits_available,
    );
    push_metric(
        &mut out,
        "rtr_sse_clients_active",
        "gauge",
        "Current number of active /api/events SSE client streams.",
        sse_clients_active,
    );
    push_metric(
        &mut out,
        "rtr_sse_rejected_total",
        "counter",
        "Total /api/events SSE connection attempts shed with 503.",
        routes.sse_rejected,
    );
    let _ = writeln!(
        out,
        "# HELP rtr_route_duration_seconds Latency distribution of served /api/route requests in seconds."
    );
    let _ = writeln!(out, "# TYPE rtr_route_duration_seconds histogram");
    for (bound_ms, cum) in crate::state::ROUTE_DURATION_BUCKETS_MS
        .iter()
        .zip(route_duration.cumulative_buckets.iter())
    {
        let le_label = match bound_ms {
            10 => "0.01",
            25 => "0.025",
            50 => "0.05",
            100 => "0.1",
            250 => "0.25",
            500 => "0.5",
            1000 => "1",
            2500 => "2.5",
            5000 => "5",
            _ => continue,
        };
        let _ = writeln!(
            out,
            "rtr_route_duration_seconds_bucket{{le=\"{le_label}\"}} {cum}"
        );
    }
    let _ = writeln!(
        out,
        "rtr_route_duration_seconds_bucket{{le=\"+Inf\"}} {}",
        route_duration.count
    );
    let _ = writeln!(
        out,
        "rtr_route_duration_seconds_sum {}",
        route_duration.sum_sec
    );
    let _ = writeln!(
        out,
        "rtr_route_duration_seconds_count {}",
        route_duration.count
    );
    push_metric(
        &mut out,
        "rtr_active_delayed_trips",
        "gauge",
        "Trips with at least one unpassed stop delayed > 0s.",
        assessment.health.active_delayed_trips,
    );
    push_metric(
        &mut out,
        "rtr_cumulative_delayed_trips",
        "counter",
        "Cumulative delayed trips observed in the current process/service day.",
        assessment.health.cumulative_delayed_today,
    );
    push_metric(
        &mut out,
        "rtr_rt_entity_count",
        "gauge",
        "Total GTFS-RT entities in the current overlay snapshot.",
        assessment.rt.entity_count,
    );
    push_metric(
        &mut out,
        "rtr_rt_matched_trips",
        "gauge",
        "Trips matched between GTFS-RT and the static timetable.",
        assessment.rt.matched_trips,
    );
    push_metric(
        &mut out,
        "rtr_skipped_stop_events",
        "gauge",
        "Stop-level GTFS-RT SKIPPED events across non-cancelled trips in the current overlay snapshot.",
        overlay_counts.skipped_stop_events,
    );
    push_metric(
        &mut out,
        "rtr_trips_with_skipped_stops",
        "gauge",
        "Non-cancelled trips with at least one stop-level GTFS-RT SKIPPED event in the current overlay snapshot.",
        overlay_counts.trips_with_skipped_stops,
    );
    push_metric(
        &mut out,
        "rtr_rt_last_entity_change_ts",
        "gauge",
        "Latest Unix timestamp when any RT feed payload hash changed (0 if none).",
        last_entity_change_ts,
    );
    push_metric(
        &mut out,
        "rtr_rt_failures_total",
        "counter",
        "Total failed RT refresh attempts.",
        refresh.failures,
    );
    push_metric(
        &mut out,
        "rtr_timetable_generation",
        "gauge",
        "Generation id of the active Timetable snapshot.",
        assessment.generations.timetable,
    );
    push_metric(
        &mut out,
        "rtr_overlay_generation",
        "gauge",
        "Generation id of the active served RtOverlay snapshot.",
        assessment.generations.overlay,
    );
    push_metric(
        &mut out,
        "rtr_forecast_generation",
        "gauge",
        "Generation id of the active champion ForecastSnapshot.",
        assessment.forecast.generation,
    );
    push_metric(
        &mut out,
        "rtr_snapshot_busy_total",
        "counter",
        "Total World::snapshot() attempts that returned Busy after exhausting spin budget.",
        state.world.snapshot_busy_total(),
    );
    push_metric(
        &mut out,
        "rtr_forecast_age_sec",
        "gauge",
        "Age in seconds of the active champion forecast (-1 if unknown).",
        forecast_age_sec,
    );
    push_metric(
        &mut out,
        "rtr_calib_wal_offset",
        "gauge",
        "Current byte offset of the causal calibration WAL (0 if disabled).",
        state.world.calib_wal_offset(),
    );
    push_metric(
        &mut out,
        "rtr_audit_dropped_total",
        "counter",
        "Total audit events dropped due to bounded queue saturation.",
        audit.dropped,
    );
    push_metric(
        &mut out,
        "rtr_audit_written_total",
        "counter",
        "Total audit events durably written to the JSONL sink.",
        audit.written,
    );
    push_metric(
        &mut out,
        "rtr_ready",
        "gauge",
        "1 when /readyz is healthy (ready), 0 otherwise.",
        u8::from(assessment.ready && !state.is_draining()),
    );
    push_metric(
        &mut out,
        "rtr_inference_failed",
        "gauge",
        "1 when live forecast inference failed independently of model checksum verification.",
        u8::from(obs.inference_failed),
    );
    push_metric(
        &mut out,
        "rtr_static_gtfs_age_sec",
        "gauge",
        "Age in seconds since the static GTFS timetable was loaded (-1 if unknown).",
        obs.static_gtfs_age_sec.unwrap_or(-1),
    );
    push_metric(
        &mut out,
        "rtr_static_gtfs_days_remaining",
        "gauge",
        "Days remaining until the loaded static GTFS max service date (-1 if unknown).",
        obs.static_gtfs_days_remaining,
    );
    push_metric(
        &mut out,
        "rtr_transfer_times_hubs",
        "gauge",
        "Number of hub entries loaded from transfer_times.json.",
        obs.transfer_times_loaded_hubs,
    );
    push_opt_metric(
        &mut out,
        "rtr_rt_unmatched_ratio",
        "gauge",
        "Fraction of RT entities unmatched to static timetable trips.",
        obs.rt_unmatched_ratio,
    );
    push_opt_metric(
        &mut out,
        "rtr_calib_offset_min",
        "gauge",
        "Current live delay calibration offset in minutes.",
        obs.calib_offset_min,
    );
    push_metric(
        &mut out,
        "rtr_calib_sample_count",
        "gauge",
        "Sample count backing the live calibration offset.",
        obs.calib_sample_count,
    );
    push_opt_metric(
        &mut out,
        "rtr_calib_cancel_offset_logit",
        "gauge",
        "Current live cancellation calibration logit offset.",
        obs.calib_cancel_offset_logit,
    );
    push_opt_metric(
        &mut out,
        "rtr_live_mae_min",
        "gauge",
        "Rolling live arrival delay MAE in minutes.",
        obs.live_mae_min,
    );
    push_opt_metric(
        &mut out,
        "rtr_live_brier_gt15",
        "gauge",
        "Rolling live Brier score for delay > 15 min probability.",
        obs.live_brier_gt15,
    );
    push_opt_metric(
        &mut out,
        "rtr_live_brier_cancel",
        "gauge",
        "Rolling live Brier score for cancellation probability.",
        obs.live_brier_cancel,
    );
    push_opt_metric(
        &mut out,
        "rtr_live_q90_cov",
        "gauge",
        "Rolling live empirical coverage of the q90 delay forecast.",
        obs.live_q90_cov,
    );
    push_metric(
        &mut out,
        "rtr_live_scored_n",
        "gauge",
        "Number of live forecasts scored in the rolling accuracy window.",
        obs.live_scored_n,
    );
    push_opt_metric(
        &mut out,
        "rtr_feature_imputed_ratio",
        "gauge",
        "Fraction of live model input features falling back to imputation.",
        obs.feature_imputed_ratio,
    );
    push_opt_metric(
        &mut out,
        "rtr_owner_unk_ratio",
        "gauge",
        "Fraction of live trips with unknown operator/owner attribution.",
        obs.owner_unk_ratio,
    );
    let rt_sources = state.world.rt_sources_snapshot();
    push_metric(
        &mut out,
        "rtr_openboards_requests_total",
        "counter",
        "Total DB OpenBoards HTTP requests issued.",
        rt_sources.openboards_requests,
    );
    push_metric(
        &mut out,
        "rtr_openboards_errors_total",
        "counter",
        "Total DB OpenBoards HTTP or decode errors.",
        rt_sources.openboards_errors,
    );
    push_metric(
        &mut out,
        "rtr_openboards_429_total",
        "counter",
        "Total DB OpenBoards HTTP 429 rate-limit responses.",
        rt_sources.openboards_429s,
    );
    push_metric(
        &mut out,
        "rtr_openboards_truncations_total",
        "counter",
        "Total DB OpenBoards transport-type responses truncated at the per-type cap.",
        rt_sources.openboards_truncations,
    );
    push_metric(
        &mut out,
        "rtr_openboards_circuit_open",
        "gauge",
        "1 when the DB OpenBoards circuit breaker is open, 0 otherwise.",
        u8::from(rt_sources.openboards_circuit_open),
    );
    push_metric(
        &mut out,
        "rtr_openboards_matched_trips",
        "gauge",
        "Trips matched from DB OpenBoards to the static timetable.",
        rt_sources.openboards_matched_trips,
    );
    push_metric(
        &mut out,
        "rtr_openboards_platform_swaps",
        "gauge",
        "Active platform swaps observed from DB OpenBoards.",
        rt_sources.openboards_platform_swaps,
    );
    push_metric(
        &mut out,
        "rtr_openboards_cancels",
        "gauge",
        "Cancelled trips/stops observed from DB OpenBoards.",
        rt_sources.openboards_cancels,
    );
    push_metric(
        &mut out,
        "rtr_openboards_poll_duration_ms",
        "gauge",
        "Duration in milliseconds of the last DB OpenBoards poll sweep.",
        rt_sources.openboards_poll_duration_ms,
    );
    push_metric(
        &mut out,
        "rtr_openboards_last_success_ts",
        "gauge",
        "Unix timestamp of the last successful DB OpenBoards poll (0 if none).",
        rt_sources.openboards_last_success_ts,
    );
    push_metric(
        &mut out,
        "rtr_siri_requests_total",
        "counter",
        "Total SIRI-ET HTTP requests issued.",
        rt_sources.siri_requests,
    );
    push_metric(
        &mut out,
        "rtr_siri_errors_total",
        "counter",
        "Total SIRI-ET HTTP or decode errors.",
        rt_sources.siri_errors,
    );
    push_metric(
        &mut out,
        "rtr_siri_degraded",
        "gauge",
        "1 when the SIRI-ET lane is degraded/unreachable/stale, 0 otherwise.",
        u8::from(rt_sources.siri_degraded),
    );
    push_metric(
        &mut out,
        "rtr_siri_matched_trips",
        "gauge",
        "Trips matched from SIRI-ET to the static timetable.",
        rt_sources.siri_matched_trips,
    );
    push_metric(
        &mut out,
        "rtr_siri_last_success_ts",
        "gauge",
        "Unix timestamp of the last successful SIRI-ET poll (0 if none).",
        rt_sources.siri_last_success_ts,
    );
    push_metric(
        &mut out,
        "rtr_rt_fallback_active",
        "gauge",
        "1 when serving fell back from primary OpenBoards RT to open RT sources, 0 otherwise.",
        u8::from(assessment.rt.fallback_active),
    );
    push_metric(
        &mut out,
        "rtr_rt_commercial_gated_active",
        "gauge",
        "1 when the served RT overlay contains commercial-gated data, 0 otherwise.",
        u8::from(assessment.rt.commercial_gated_active),
    );
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn constant_time_eq_compares_sha256_digests() {
        assert!(constant_time_eq(b"secret-token", b"secret-token"));
        assert!(!constant_time_eq(b"secret-token", b"secret-tokeN"));
        assert!(!constant_time_eq(b"short", b"much-longer-secret-token"));
        assert!(constant_time_eq(b"", b""));
    }

    #[test]
    fn prometheus_metrics_include_openboards_siri_and_rt_mode_series() {
        use crate::audit::AuditBus;
        use crate::config::ServeConfig;
        use rtr_core::{Clock, EpochSec};

        struct TestClock(i64);
        impl Clock for TestClock {
            fn now_epoch_sec(&self) -> EpochSec {
                EpochSec::new(self.0)
            }
        }

        let clock: Arc<dyn Clock> = Arc::new(TestClock(2000));
        let (audit, _rx) = AuditBus::new(16, Arc::clone(&clock));
        let state = AppState::new(ServeConfig::default(), clock, audit, None).unwrap();
        state.world.record_openboards_request();
        state.world.record_openboards_error();
        state.world.record_openboards_429();
        state.world.record_openboards_truncation();
        state.world.set_openboards_circuit_open(true);
        state.world.set_openboards_stats(42, 7, 3, 1250, 1990);
        state.world.record_siri_request();
        state.world.record_siri_error();
        state.world.set_siri_degraded(true);
        state.world.set_siri_stats(19, 1980);

        let rendered = render_prometheus_metrics(&state);
        for expected in [
            "rtr_openboards_requests_total 1",
            "rtr_openboards_errors_total 1",
            "rtr_openboards_429_total 1",
            "rtr_openboards_truncations_total 1",
            "rtr_openboards_circuit_open 1",
            "rtr_openboards_matched_trips 42",
            "rtr_openboards_platform_swaps 7",
            "rtr_openboards_cancels 3",
            "rtr_openboards_poll_duration_ms 1250",
            "rtr_openboards_last_success_ts 1990",
            "rtr_siri_requests_total 1",
            "rtr_siri_errors_total 1",
            "rtr_siri_degraded 1",
            "rtr_siri_matched_trips 19",
            "rtr_siri_last_success_ts 1980",
            "rtr_rt_fallback_active 0",
            "rtr_rt_commercial_gated_active 0",
        ] {
            assert!(
                rendered.contains(expected),
                "missing metric line `{expected}` in:\n{rendered}"
            );
        }
    }

    #[test]
    fn prometheus_metrics_include_capacity_generation_and_monotonic_histogram() {
        use crate::audit::AuditBus;
        use crate::config::ServeConfig;
        use rtr_core::{Clock, EpochSec};
        use std::time::Duration;

        struct TestClock(i64);
        impl Clock for TestClock {
            fn now_epoch_sec(&self) -> EpochSec {
                EpochSec::new(self.0)
            }
        }

        let clock: Arc<dyn Clock> = Arc::new(TestClock(2000));
        let (audit, _rx) = AuditBus::new(16, Arc::clone(&clock));
        let cfg = ServeConfig {
            max_concurrent_routes: 0, // tests .max(1) clamp matching semaphore
            max_sse_clients: 0,
            ..ServeConfig::default()
        };
        let state = AppState::new(cfg, clock, audit, None).unwrap();

        let _route_permit = state.route_gate.try_acquire().unwrap();
        let _sse_permit = state.sse_gate.try_acquire().unwrap();
        state
            .counters
            .sse_rejected
            .fetch_add(3, std::sync::atomic::Ordering::Relaxed);
        state
            .counters
            .observe_route_duration(Duration::from_micros(10_000)); // le="0.01"
        state
            .counters
            .observe_route_duration(Duration::from_micros(10_001)); // le="0.025"
        state
            .counters
            .observe_route_duration(Duration::from_millis(6_000)); // +Inf only

        let rendered = render_prometheus_metrics(&state);
        for expected in [
            "rtr_route_in_flight 1",
            "rtr_route_permits_available 0",
            "rtr_sse_clients_active 1",
            "rtr_sse_rejected_total 3",
            "rtr_timetable_generation 0",
            "rtr_overlay_generation 0",
            "rtr_snapshot_busy_total 0",
            "rtr_route_duration_seconds_bucket{le=\"0.01\"} 1",
            "rtr_route_duration_seconds_bucket{le=\"0.025\"} 2",
            "rtr_route_duration_seconds_bucket{le=\"5\"} 2",
            "rtr_route_duration_seconds_bucket{le=\"+Inf\"} 3",
            "rtr_route_duration_seconds_count 3",
        ] {
            assert!(
                rendered.contains(expected),
                "missing metric line `{expected}` in:\n{rendered}"
            );
        }

        let snap = state.route_duration_snapshot();
        for pair in snap.cumulative_buckets.windows(2) {
            if let [a, b] = *pair {
                assert!(a <= b, "buckets not monotonic: {snap:?}");
            }
        }
        assert_eq!(snap.count, 3);
        assert!(snap.sum_sec > 6.0);

        state.set_draining();
        let drained = render_prometheus_metrics(&state);
        assert!(drained.contains("rtr_ready 0"));
    }
}
