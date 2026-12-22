//! Public HTTP handlers (`/livez`, `/readyz`, `/api/*`).
//!
//! Handlers never index/slice untrusted input (`clippy::indexing_slicing` is
//! denied crate-wide), never `unwrap`, and never block the async executor:
//! routing runs on the dedicated [`rtr_routing::RoutingPool`] via
//! `spawn_blocking` behind a bounded semaphore gate.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use axum::Json;
use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::{HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use rtr_core::{DegradedReason, HealthSnapshot, QueryRequest};
use rtr_routing::{ForecastAvailability, RouteResponse, TimetableRtView, route_query_in_pool};
use rtr_timetable::station_search::search_hubs;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::audit::AuditEvent;
use crate::error::ApiError;
use crate::manifest::{REPLAY_MANIFEST_HEADER, StampedManifest, stamp};
use crate::query::{RouteParams, build_query_request, guard_request};
use crate::readiness::{Assessment, ForecastStatus, RtStatus, assess, assess_for_snapshot};
use crate::shadow::ShadowJob;
use crate::state::AppState;
use crate::world::{Generations, SnapshotError, WorldSnapshot};

pub type Shared = State<Arc<AppState>>;

/// `GET /livez` — 200 while the process is alive.
pub async fn livez() -> Json<serde_json::Value> {
    Json(json!({"status": "alive"}))
}

#[derive(Serialize)]
struct ReadyBody {
    #[serde(flatten)]
    assessment: Assessment,
    mode: &'static str,
}

/// `GET /readyz` — 503 with explicit `degraded_reason` when not ready.
pub async fn readyz(State(state): Shared) -> Response {
    let a = assess(&state, state.now());
    state.note_readiness(a.ready, a.degraded_reason);
    let status = if a.ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    let mode = if a.degraded_flags.contains(&"no_forecast_allowed") {
        "no_forecast_allowed"
    } else {
        "full"
    };
    (
        status,
        [(header::CACHE_CONTROL, "no-store")],
        Json(ReadyBody {
            assessment: a,
            mode,
        }),
    )
        .into_response()
}

#[derive(Serialize)]
struct TimetableInfo {
    loaded: bool,
    stops: usize,
    clusters: usize,
    trips: usize,
    feeds: Vec<(String, String)>,
}

#[derive(Serialize)]
struct HealthBody {
    #[serde(flatten)]
    snapshot: HealthSnapshot,
    ready: bool,
    degraded: bool,
    degraded_flags: Vec<&'static str>,
    generations: Generations,
    forecast: ForecastStatus,
    rt: RtStatus,
    timetable: TimetableInfo,
}

/// `GET /api/health` — [`HealthSnapshot`] plus generation ids and flags.
pub async fn health(State(state): Shared) -> Response {
    let now = state.now();
    let a = assess(&state, now);
    state.note_readiness(a.ready, a.degraded_reason);
    let timetable = match state.world.timetable() {
        Some(tt) => TimetableInfo {
            loaded: true,
            stops: tt.n_stops(),
            clusters: tt.clusters().len(),
            trips: tt.n_trips(),
            feeds: tt
                .feeds()
                .iter()
                .map(|f| (f.id.to_string(), f.content_sha256.clone()))
                .collect(),
        },
        None => TimetableInfo {
            loaded: false,
            stops: 0,
            clusters: 0,
            trips: 0,
            feeds: Vec::new(),
        },
    };
    (
        [(header::CACHE_CONTROL, "no-store")],
        Json(HealthBody {
            snapshot: a.health,
            ready: a.ready,
            degraded: a.degraded,
            degraded_flags: a.degraded_flags,
            generations: a.generations,
            forecast: a.forecast,
            rt: a.rt,
            timetable,
        }),
    )
        .into_response()
}

#[derive(Debug, Deserialize)]
pub struct StationParams {
    #[serde(default)]
    q: String,
    limit: Option<usize>,
}

/// `GET /api/stations?q=&limit=` — hub autocomplete (`station_search`).
pub async fn stations(
    State(state): Shared,
    Query(params): Query<StationParams>,
) -> Result<Response, ApiError> {
    let tt = state
        .world
        .timetable()
        .ok_or_else(|| ApiError::Unavailable("timetable not loaded".to_string()))?;
    let limit = params.limit.unwrap_or(12).clamp(1, 50);
    let hits = search_hubs(&tt, &params.q, limit);
    Ok(([(header::CACHE_CONTROL, "public, max-age=300")], Json(hits)).into_response())
}

#[derive(Serialize)]
struct RouteApiResponse<'a> {
    #[serde(flatten)]
    route: &'a RouteResponse,
    degraded: bool,
    degraded_reason: DegradedReason,
    degraded_flags: Vec<&'static str>,
    alternatives_included: bool,
    generations: Generations,
    replay_manifest: &'a StampedManifest,
}

fn snapshot_or_err(state: &AppState) -> Result<WorldSnapshot, ApiError> {
    state.world.snapshot().map_err(|e| match e {
        SnapshotError::Unloaded => ApiError::Unavailable("timetable not loaded".to_string()),
        SnapshotError::Busy => ApiError::Unavailable("timetable swap in progress".to_string()),
    })
}

/// `POST /api/route` — body is a typed [`QueryRequest`] (strict; `400` on any
/// decode or validation failure).
pub async fn route_post(State(state): Shared, body: Bytes) -> Response {
    let outcome = async {
        let snapshot = snapshot_or_err(&state)?;
        let req: QueryRequest = serde_json::from_slice(&body)
            .map_err(|e| ApiError::BadRequest(format!("invalid QueryRequest JSON: {e}")))?;
        execute_route(&state, snapshot, req).await
    }
    .await;
    finish(&state, outcome)
}

/// `GET /api/route?from=&to=&...` — adapter mapped into [`QueryRequest`].
pub async fn route_get(State(state): Shared, Query(params): Query<RouteParams>) -> Response {
    let outcome = async {
        let snapshot = snapshot_or_err(&state)?;
        let req = build_query_request(&snapshot.timetable, &params, state.now())?;
        execute_route(&state, snapshot, req).await
    }
    .await;
    finish(&state, outcome)
}

fn finish(state: &AppState, outcome: Result<Response, ApiError>) -> Response {
    match outcome {
        Ok(resp) => resp,
        Err(err) => {
            if matches!(err, ApiError::Overloaded) {
                state.counters.overloaded.fetch_add(1, Ordering::Relaxed);
            } else {
                state.counters.rejected.fetch_add(1, Ordering::Relaxed);
            }
            state.audit.emit(AuditEvent::RouteRejected {
                status: err.status().as_u16(),
                reason: err.to_string(),
            });
            err.into_response()
        }
    }
}

/// Keeps only the single best itinerary when `include_alternatives = false`.
fn trim_to_best(resp: &mut RouteResponse) {
    let keep = resp.best_tradeoff_id.clone().or_else(|| {
        resp.itineraries
            .iter()
            .min_by_key(|i| (i.arr_sched, i.dep_sched))
            .map(|i| i.id.clone())
    });
    if let Some(id) = keep {
        resp.itineraries.retain(|i| i.id == id);
    }
}

async fn execute_route(
    state: &Arc<AppState>,
    snapshot: WorldSnapshot,
    req: QueryRequest,
) -> Result<Response, ApiError> {
    guard_request(&req)?;
    if snapshot.timetable.cluster_idx(&req.origin).is_none() {
        return Err(ApiError::NotFound(format!(
            "unknown origin cluster {}",
            req.origin
        )));
    }
    if snapshot.timetable.cluster_idx(&req.destination).is_none() {
        return Err(ApiError::NotFound(format!(
            "unknown destination cluster {}",
            req.destination
        )));
    }

    // Backpressure: never queue unboundedly behind the routing pool.
    let permit = Arc::clone(&state.route_gate)
        .try_acquire_owned()
        .map_err(|_| ApiError::Overloaded)?;
    let now = state.now();
    let started = Instant::now();

    let job_state = Arc::clone(state);
    let job_snapshot = snapshot.clone();
    let job_req = req.clone();
    let route = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let view = TimetableRtView::new(&job_snapshot.timetable, &job_snapshot.overlay);
        route_query_in_pool(
            &job_state.pool,
            &view,
            &*job_snapshot.forecast,
            &job_req,
            now,
            &job_state.routing_config,
        )
    })
    .await
    .map_err(|e| ApiError::Internal(format!("routing task failed: {e}")))??;

    // Shadow challenger sees the *full* champion result and the same snapshot,
    // and is skipped when the route gate is saturated so it never contends with
    // live traffic.
    let champion_response = Arc::new(route);
    if state.route_gate.available_permits() > 0 {
        state.shadow.spawn_comparison(ShadowJob {
            snapshot: snapshot.clone(),
            request: req.clone(),
            now,
            champion_response: Arc::clone(&champion_response),
            pool: Arc::clone(&state.pool),
            routing: Arc::clone(&state.routing_config),
            audit: state.audit.clone(),
        });
    } else {
        state.shadow.record_skipped_busy();
    }

    let mut route = (*champion_response).clone();
    if !req.include_alternatives {
        trim_to_best(&mut route);
    }

    let manifest = stamp(state, &snapshot, now, route.rng_record.replay_stamp())?;
    let a = assess_for_snapshot(state, Some(&snapshot), now);
    let route_degraded = !route.forecast_availability.is_available();
    let mut flags = a.degraded_flags;
    if matches!(route.forecast_availability, ForecastAvailability::Missing)
        && !flags.contains(&"no_forecast_allowed")
    {
        flags.push("forecast_missing");
    }
    let body = RouteApiResponse {
        route: &route,
        degraded: route_degraded || a.degraded,
        degraded_reason: a.degraded_reason,
        degraded_flags: flags,
        alternatives_included: req.include_alternatives,
        generations: snapshot.generations,
        replay_manifest: &manifest,
    };
    let header_value = HeaderValue::from_str(&manifest.stamp_sha256)
        .map_err(|e| ApiError::Internal(e.to_string()))?;

    state.counters.served.fetch_add(1, Ordering::Relaxed);
    state.audit.emit(AuditEvent::RouteServed {
        origin: route.origin.clone(),
        destination: route.destination.clone(),
        mode: format!("{:?}", route.mode).to_ascii_lowercase(),
        risk: format!("{:?}", route.risk_profile).to_ascii_lowercase(),
        n_itineraries: route.itineraries.len(),
        forecast_availability: match route.forecast_availability {
            ForecastAvailability::Available => "available".to_string(),
            ForecastAvailability::Missing => "missing".to_string(),
            ForecastAvailability::Degraded(r) => format!("degraded:{r:?}").to_ascii_lowercase(),
        },
        degraded: body.degraded,
        latency_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        manifest_sha256: manifest.stamp_sha256.clone(),
        generations: snapshot.generations,
    });

    let mut resp = (StatusCode::OK, Json(&body)).into_response();
    resp.headers_mut().insert(
        HeaderName::from_static(REPLAY_MANIFEST_HEADER),
        header_value,
    );
    Ok(resp)
}

/// Fallback for unknown `/api/*` paths (never serves the SPA index).
pub async fn api_not_found() -> Response {
    ApiError::NotFound("unknown API endpoint".to_string()).into_response()
}

/// Fallback when no SPA is configured.
pub async fn no_spa() -> Response {
    ApiError::NotFound("not found (no web dist configured)".to_string()).into_response()
}
