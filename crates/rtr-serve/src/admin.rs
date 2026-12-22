//! Admin handlers (`/admin/status`, `/admin/reload`, `/admin/audit-stats`).
//!
//! Mounted **only** on the admin listener (`--admin-bind` / `ADMIN_BIND`,
//! default `127.0.0.1:8081`); the public router never serves `/admin/*`, and
//! the admin router never serves `/api/*`.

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
use crate::state::{AppState, RouteCountersSnapshot};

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
    pub uptime_sec: i64,
    pub assessment: Assessment,
    pub routes: RouteCountersSnapshot,
    pub refresh: RefreshStats,
    pub shadow: ShadowStats,
    pub audit: AuditStats,
}

/// `GET /admin/status`.
pub async fn status(State(state): State<Arc<AppState>>) -> Json<StatusBody> {
    let now = state.now();
    let spa_enabled = state
        .config
        .web_dist
        .as_ref()
        .is_some_and(|d| d.join("index.html").is_file());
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
        uptime_sec: now.get().saturating_sub(state.started_at.get()),
        assessment: assess(&state, now),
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
}
