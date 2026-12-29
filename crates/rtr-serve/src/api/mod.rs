//! Public HTTP handlers (`/livez`, `/readyz`, `/api/*`).
//!
//! Handlers never index/slice untrusted input (`clippy::indexing_slicing` is
//! denied crate-wide), never `unwrap`, and never block the async executor:
//! routing runs on the dedicated [`rtr_routing::RoutingPool`] via
//! `spawn_blocking` behind a bounded semaphore gate.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use axum::Json;
use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use chrono::NaiveDate;
use rtr_core::dto::SimAdjustment;
use rtr_core::{
    AgencyId, ClusterEpoch, ClusterId, DegradedReason, EpochSec, FeedHealth, JourneyUidKey,
    JourneyUidV2, OperatorUid, QueryRequest, RealtimeState, RiskProfile, RtEpoch, SchedEpoch,
    StopId, TicketMode, TransitRunKey, TripId, WalkPace,
};
use rtr_ingest::{parse_tz, service_day_anchor_utc};
use rtr_routing::{
    BoardingPositionSuggestion, BoardingScoringContext, CompiledHubTransfers, ForecastAvailability,
    ForecastSource, LegBoardingAdvice, NoopFormationProvider, OverlayExtraRoutes,
    ResilientItinerary, RouteResponse, TimetableRtView, UserHubWalks,
    compute_backward_corridor_bound, compute_backward_corridor_bound_with_static,
    compute_itinerary_boarding_advice, compute_route_delay_bounds,
    discover_candidates_with_corridor, score_candidates_with_advices,
};
#[cfg(test)]
use rtr_timetable::TripRt;
use rtr_timetable::station_search::{StationSuggestion, search_hubs};
use rtr_timetable::{RtOverlay, StopEventRt, Timetable, TripIdx};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::audit::AuditEvent;
use crate::error::ApiError;
use crate::forecast::{
    AnchoredForecastSource, FutureForecastCache, anchor_forecast_to_live_delay,
    build_anchored_forecast, resolve_live_anchor_step, stop_live_delay_min,
};
use crate::manifest::{REPLAY_MANIFEST_HEADER, StampedManifest, stamp};
use crate::query::{RouteParams, build_query_request, guard_request, parse_hub_walks};
use crate::readiness::{Assessment, ForecastStatus, RtStatus, assess, assess_for_snapshot};
use crate::reload::berlin_date;
use crate::shadow::{
    MAX_PRE_MC_CANDIDATES, ShadowJob, prune_candidates_pre_mc, prune_candidates_pre_mc_to_cap,
};
use crate::state::{AppState, FutureForecastScorer, FutureTripTarget};
use crate::world::{Generations, SnapshotError, WorldSnapshot};

pub type Shared = State<Arc<AppState>>;

/// `GET /livez` — 200 while the process is alive.
pub async fn livez() -> Json<serde_json::Value> {
    Json(json!({"status": "alive"}))
}

#[derive(Debug, Default, Deserialize)]
pub struct ReadyzParams {
    pub mode: Option<String>,
}

#[derive(Serialize)]
struct ReadyBody {
    ready: bool,
    degraded: bool,
    degraded_reason: &'static str,
    degraded_flags: Vec<&'static str>,
    inference_failed: bool,
    far_tier_ready: bool,
    forecast_warming: bool,
    timetable_loaded: bool,
    forecast: ForecastStatus,
    rt: RtStatus,
    generations: Generations,
    mode: &'static str,
    draining: bool,
}

/// `GET /readyz` — 503 with explicit `degraded_reason` when not ready.
///
/// Accepts optional `?mode=strict|traffic` (default `strict`, backward compatible).
/// In `traffic` mode, `ready` tracks `timetable_loaded` (while keeping truthful
/// `degraded`, `degraded_reason`, and `degraded_flags`). When the process is
/// draining, `/readyz` always returns `503` with `draining: true`.
pub async fn readyz(
    State(state): Shared,
    Query(params): Query<ReadyzParams>,
) -> Result<Response, ApiError> {
    let traffic_mode = match params.mode.as_deref().map(str::trim) {
        None | Some("") => false,
        Some(raw) if raw.eq_ignore_ascii_case("strict") => false,
        Some(raw) if raw.eq_ignore_ascii_case("traffic") => true,
        Some(raw) => {
            return Err(ApiError::BadRequest(format!(
                "invalid mode {raw:?}: expected strict or traffic"
            )));
        }
    };
    let a = assess(&state, state.now());
    // Always track the strict assessment so alternating ?mode=strict/traffic probes never flap health_rev.
    state.note_readiness(a.ready, a.degraded_reason);
    let mode = if a.degraded_flags.contains(&"no_forecast_allowed") {
        "no_forecast_allowed"
    } else {
        "full"
    };
    let far_tier_ready = state.world.far_tier_ready();
    let forecast_warming = !far_tier_ready;
    let draining = state.is_draining();
    let (ready, degraded, degraded_reason, degraded_flags) = if draining {
        let mut flags = a.degraded_flags;
        if !flags.contains(&"draining") {
            flags.push("draining");
        }
        (false, true, "draining", flags)
    } else if traffic_mode {
        (
            a.timetable_loaded,
            a.degraded,
            a.degraded_reason_str(),
            a.degraded_flags,
        )
    } else {
        (
            a.ready,
            a.degraded,
            a.degraded_reason_str(),
            a.degraded_flags,
        )
    };
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    Ok((
        status,
        [(header::CACHE_CONTROL, "no-store")],
        Json(ReadyBody {
            ready,
            degraded,
            degraded_reason,
            degraded_flags,
            inference_failed: a.inference_failed,
            far_tier_ready,
            forecast_warming,
            timetable_loaded: a.timetable_loaded,
            forecast: a.forecast,
            rt: a.rt,
            generations: a.generations,
            mode,
            draining,
        }),
    )
        .into_response())
}

#[derive(Serialize)]
struct LiveOverlayBody {
    date_str: String,
    feed_timestamp: i64,
    total_entities: u64,
    matched_trips: u64,
    delayed_trips: u64,
    canceled_trips: u64,
    last_refresh_source: &'static str,
    simulated_trip_ids: Vec<String>,
}

pub(crate) fn live_refresh_source_label(
    active_sources: &[String],
    matched_trips: u64,
) -> &'static str {
    if matched_trips == 0 {
        return "none";
    }
    let has_ob = active_sources.iter().any(|s| s == "openboards");
    let has_siri = active_sources
        .iter()
        .any(|s| s == "siri" || s == "siri-hasaname");
    let has_gtfs = active_sources.iter().any(|s| s == "gtfs-rt");
    match (has_ob, has_siri, has_gtfs) {
        (true, true, true) => "live:openboards+siri+gtfs-rt",
        (true, true, false) => "live:openboards+siri",
        (true, false, true) => "live:openboards+gtfs-rt",
        (true, false, false) => "live:openboards",
        (false, true, true) => "live:siri+gtfs-rt",
        (false, true, false) => "live:siri-hasaname",
        (false, false, true) => "live:gtfs-rt",
        (false, false, false) => "live:gtfs-rt",
    }
}

fn build_live_overlay(
    a: &Assessment,
    cancelled_trips: u64,
    date_str: String,
    source: &'static str,
) -> LiveOverlayBody {
    LiveOverlayBody {
        date_str,
        feed_timestamp: a.rt.snapshot_ts.map_or(0, EpochSec::get),
        total_entities: a.rt.entity_count,
        matched_trips: a.rt.matched_trips,
        delayed_trips: a.health.active_delayed_trips,
        canceled_trips: cancelled_trips,
        last_refresh_source: source,
        simulated_trip_ids: Vec::new(),
    }
}

#[derive(Serialize)]
struct TimetableInfo {
    loaded: bool,
    stops: usize,
    clusters: usize,
    trips: usize,
    feeds: Vec<(String, String)>,
}

fn norm_etag(s: &str) -> &str {
    let t = s.trim();
    t.strip_prefix("W/")
        .or_else(|| t.strip_prefix("w/"))
        .unwrap_or(t)
}

/// Checks whether an HTTP `If-None-Match` header matches `etag` (handles weak
/// tags, comma-separated tag lists, and `*`).
fn if_none_match_matches(headers: &HeaderMap, etag: &str) -> bool {
    let target = norm_etag(etag);
    headers
        .get_all(header::IF_NONE_MATCH)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .any(|cand| {
            let c = cand.trim();
            c == "*" || norm_etag(c) == target
        })
}

fn not_modified_response(etag: &str) -> Response {
    let mut resp = StatusCode::NOT_MODIFIED.into_response();
    let h = resp.headers_mut();
    h.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("private, no-cache"),
    );
    if let Ok(val) = HeaderValue::from_str(etag) {
        h.insert(header::ETAG, val);
    }
    resp
}

fn feed_str(hasher: &mut Sha256, s: &str) {
    hasher.update((s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}

fn route_query_hash(req: &QueryRequest, hub_walks: &[(String, u32)], date: &str) -> String {
    let mut hasher = Sha256::new();
    feed_str(&mut hasher, &req.origin.canonical_key());
    feed_str(&mut hasher, &req.destination.canonical_key());
    feed_str(&mut hasher, date);
    hasher.update(req.min_dep.get().to_le_bytes());
    hasher.update(req.max_dep.get().to_le_bytes());
    feed_str(&mut hasher, &format!("{:?}", req.mode));
    feed_str(&mut hasher, &format!("{:?}", req.walk_pace));
    feed_str(&mut hasher, &format!("{:?}", req.risk));
    hasher.update(req.theta.to_bits().to_le_bytes());
    if let Some(m) = req.miss_penalty_min {
        hasher.update([1u8]);
        hasher.update(m.to_bits().to_le_bytes());
    } else {
        hasher.update([0u8]);
    }
    if let Some(d) = req.deadline_min {
        hasher.update([1u8]);
        hasher.update(d.to_le_bytes());
    } else {
        hasher.update([0u8]);
    }
    hasher.update([req.max_transfers, u8::from(req.include_alternatives)]);
    if let Some(lim) = req.limit {
        hasher.update([1u8]);
        hasher.update((lim as u64).to_le_bytes());
    } else {
        hasher.update([0u8]);
    }
    let mut sorted_walks = hub_walks.to_vec();
    sorted_walks.sort();
    for (k, v) in sorted_walks {
        feed_str(&mut hasher, &k);
        hasher.update(v.to_le_bytes());
    }
    let hex = hex::encode(hasher.finalize());
    hex.chars().take(16).collect()
}

#[derive(Serialize)]
struct HealthBody {
    active_delayed_trips: u64,
    cumulative_delayed_today: u64,
    degraded_reason: &'static str,
    feeds: Vec<FeedHealth>,
    ready: bool,
    degraded: bool,
    degraded_flags: Vec<&'static str>,
    inference_failed: bool,
    forecast_warming: bool,
    boot_id: String,
    build_sha: &'static str,
    berlin_date: String,
    calib_wal_offset: u64,
    health_rev: u64,
    rt_changed_ts: i64,
    sources: crate::world::LiveSourcesSnapshot,
    refresh_in_flight: bool,
    last_refresh_seq: u64,
    last_refresh_outcome: &'static str,
    generations: Generations,
    forecast: ForecastStatus,
    rt: RtStatus,
    timetable: TimetableInfo,
    /// Legacy SPA fields (`HealthResponse`).
    status: &'static str,
    default_date: String,
    loaded_service_dates: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    service_date_min: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    service_date_max: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    horizon_source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    horizon_date_min: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    horizon_date_max: Option<String>,
    horizon_template_trips: usize,
    stations: usize,
    trips: usize,
    connections: usize,
    model_events: usize,
    live: LiveOverlayBody,
}

/// `GET /api/health` — [`rtr_core::HealthSnapshot`] plus generation ids and flags.
pub async fn health(State(state): Shared) -> Response {
    let now = state.now();
    let a = assess(&state, now);
    state.note_readiness(a.ready, a.degraded_reason);
    let degraded_reason = a.degraded_reason_str();
    let default_date = berlin_date(now)
        .map(|d| d.format("%Y-%m-%d").to_string())
        .unwrap_or_default();
    let lifecycle = state.refresh.lifecycle();
    let sources = state.build_sources_snapshot(now);
    let forecast_warming = !state.world.far_tier_ready();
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
    let (loaded_service_dates, mut service_date_min, mut service_date_max) = {
        let dates = state.world.loaded_service_dates();
        let (min_d, max_d) = state.world.static_gtfs_date_bounds();
        if !dates.is_empty() || min_d.is_some() || max_d.is_some() {
            (dates, min_d, max_d)
        } else if let Some(tt) = state.world.timetable() {
            let src = if !tt.primary_service_dates().is_empty() {
                tt.primary_service_dates()
            } else {
                tt.service_dates()
            };
            let mut formatted: Vec<String> = src
                .iter()
                .map(|d| d.format("%Y-%m-%d").to_string())
                .collect();
            formatted.sort();
            formatted.dedup();
            let min_f = formatted.first().cloned();
            let max_f = formatted.last().cloned();
            (formatted, min_f, max_f)
        } else {
            (Vec::new(), None, None)
        }
    };
    let (horizon_source, horizon_date_min, horizon_date_max, horizon_template_trips) =
        match state.world.horizon() {
            Some(h) => {
                let (h_min, h_max) = h.date_bounds_iso();
                if let Some(ref hm) = h_min {
                    service_date_min = Some(match service_date_min {
                        Some(cur) if cur.as_str() <= hm.as_str() => cur,
                        _ => hm.clone(),
                    });
                }
                if let Some(ref hx) = h_max {
                    service_date_max = Some(match service_date_max {
                        Some(cur) if cur.as_str() >= hx.as_str() => cur,
                        _ => hx.clone(),
                    });
                }
                (
                    Some(h.source_label().to_string()),
                    h_min,
                    h_max,
                    h.template_trip_count(),
                )
            }
            None => (None, None, None, 0),
        };
    let status = if a.ready { "ok" } else { "degraded" };
    let stations = timetable.clusters;
    let trips = timetable.trips;
    let live_source = live_refresh_source_label(&a.rt.active_sources, a.rt.matched_trips);
    let live = build_live_overlay(
        &a,
        state.world.overlay_cancelled_trips(),
        default_date.clone(),
        live_source,
    );
    (
        [(header::CACHE_CONTROL, "no-store")],
        Json(HealthBody {
            active_delayed_trips: a.health.active_delayed_trips,
            cumulative_delayed_today: a.health.cumulative_delayed_today,
            degraded_reason,
            feeds: a.health.feeds,
            ready: a.ready,
            degraded: a.degraded,
            degraded_flags: a.degraded_flags,
            inference_failed: a.inference_failed,
            forecast_warming,
            boot_id: state.world.boot_id().to_string(),
            build_sha: env!("RTR_BUILD_SHA"),
            berlin_date: default_date.clone(),
            calib_wal_offset: state.world.calib_wal_offset(),
            health_rev: state.world.health_rev(),
            rt_changed_ts: state.world.rt_changed_ts(),
            sources,
            refresh_in_flight: lifecycle.in_flight,
            last_refresh_seq: lifecycle.last_refresh_seq,
            last_refresh_outcome: lifecycle.last_refresh_outcome,
            generations: a.generations,
            forecast: a.forecast,
            rt: a.rt,
            timetable,
            status,
            default_date,
            loaded_service_dates,
            service_date_min,
            service_date_max,
            horizon_source,
            horizon_date_min,
            horizon_date_max,
            horizon_template_trips,
            stations,
            trips,
            connections: 0,
            model_events: 0,
            live,
        }),
    )
        .into_response()
}

#[derive(Serialize)]
struct StationResponseItem {
    #[serde(flatten)]
    suggestion: StationSuggestion,
    /// Legacy SPA alias (`cluster_id` canonical key).
    id: String,
    /// Legacy SPA alias (`anchor_stop_id`).
    gtfs_id: String,
    /// Legacy SPA alias (`departure_count`).
    daily_departures: u32,
    /// Legacy SPA alias (`served_stop_count`).
    sub_hub_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    lat: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lon: Option<f64>,
}

/// `GET /api/stations?q=&limit=` — hub autocomplete (`station_search`),
/// including legacy SPA aliases alongside canonical `StationSuggestion` fields.
pub async fn stations(
    State(state): Shared,
    Query(pairs): Query<Vec<(String, String)>>,
) -> Result<Response, ApiError> {
    let mut q = String::new();
    let mut limit_raw: Option<String> = None;
    for (k, v) in pairs {
        match k.as_str() {
            "q" => q = v,
            "limit" => limit_raw = Some(v),
            _ => {}
        }
    }
    let limit = match limit_raw.as_deref().map(str::trim) {
        None | Some("") => 12,
        Some(raw) => raw.parse::<usize>().map_err(|_| {
            ApiError::BadRequest(format!(
                "invalid limit {raw:?}: expected a non-negative integer"
            ))
        })?,
    }
    .clamp(1, 50);
    let snapshot = snapshot_or_err(&state)?;
    let suggestions = match state.world.station_index() {
        Some(idx) => idx.search(&q, limit),
        None => search_hubs(&snapshot.timetable, &q, limit),
    };
    let hits: Vec<StationResponseItem> = suggestions
        .into_iter()
        .map(|s| {
            let id = s.cluster_id.canonical_key();
            let gtfs_id = s.anchor_stop_id.to_string();
            let daily_departures = s.departure_count;
            let sub_hub_count = s.served_stop_count;
            let (lat, lon) = snapshot
                .timetable
                .cluster_idx(&s.cluster_id)
                .and_then(|ci| snapshot.timetable.cluster(ci))
                .filter(|cl| cl.lat.is_finite() && cl.lon.is_finite())
                .map_or((None, None), |cl| (Some(cl.lat), Some(cl.lon)));
            StationResponseItem {
                suggestion: s,
                id,
                gtfs_id,
                daily_departures,
                sub_hub_count,
                lat,
                lon,
            }
        })
        .collect();
    Ok(([(header::CACHE_CONTROL, "public, max-age=300")], Json(hits)).into_response())
}

#[derive(Serialize)]
struct RtRefreshBody {
    status: &'static str,
    triggered: bool,
    already_pending: bool,
    refresh_seq: u64,
    generations: Generations,
    feed_timestamp: i64,
    total_entities: u64,
    matched_trips: u64,
    delayed_trips: u64,
    canceled_trips: u64,
    skipped_stop_events: u64,
    trips_with_skipped_stops: u64,
    last_refresh_source: &'static str,
    simulated_trip_ids: Vec<String>,
    refresh: crate::refresh::RefreshStats,
}

/// `POST /api/rt/refresh` — triggers a coalesced single-flight RT refresh and
/// returns `202 Accepted` with the current overlay status and `refresh_seq`.
pub async fn rt_refresh(State(state): Shared) -> Response {
    let (refresh_seq, already_pending) = state.refresh.trigger_with_seq();
    state.emit_world_event();
    let now = state.now();
    let a = assess(&state, now);
    let counts = state.world.overlay_counts();
    let canceled_trips = counts.cancelled_trips;
    let skipped_stop_events = counts.skipped_stop_events;
    let trips_with_skipped_stops = counts.trips_with_skipped_stops;
    let body = RtRefreshBody {
        status: "accepted",
        triggered: true,
        already_pending,
        refresh_seq,
        generations: a.generations,
        feed_timestamp: a.rt.snapshot_ts.map_or(0, rtr_core::EpochSec::get),
        total_entities: a.rt.entity_count,
        matched_trips: a.rt.matched_trips,
        delayed_trips: a.health.active_delayed_trips,
        canceled_trips,
        skipped_stop_events,
        trips_with_skipped_stops,
        last_refresh_source: "rt_refresh_trigger",
        simulated_trip_ids: Vec::new(),
        refresh: state.refresh.stats(),
    };
    (
        StatusCode::ACCEPTED,
        [(header::CACHE_CONTROL, "no-store")],
        Json(body),
    )
        .into_response()
}

#[derive(Debug, Deserialize)]
pub struct TripParams {
    #[serde(alias = "id")]
    pub trip_id: Option<String>,
    pub journey_uid: Option<String>,
    pub date: Option<String>,
    pub from_id: Option<String>,
    pub to_id: Option<String>,
}

#[derive(Serialize)]
struct TripStopInfo {
    seq: u32,
    station_id: String,
    station_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    lat: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lon: Option<f64>,
    track: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    track_changed: bool,
    arr_min: i64,
    dep_min: i64,
    arr_sched: i64,
    dep_sched: i64,
    expected_delay_min: Option<f64>,
    expected_arr_delay_min: Option<f64>,
    expected_dep_delay_min: Option<f64>,
    live_delay_min: Option<f64>,
    live_arr_delay_min: Option<f64>,
    live_dep_delay_min: Option<f64>,
    live_canceled: bool,
    has_forecast: bool,
    is_bottleneck_hub: bool,
    avg_added_delay: f64,
    segment: &'static str,
}

#[derive(Serialize)]
struct TripTrajectoryResponse {
    trip_id: String,
    journey_uid: Option<String>,
    service_date: String,
    route_short: String,
    train_cat: String,
    origin_name: String,
    terminus_name: String,
    total_stops: usize,
    live_canceled: bool,
    generations: Generations,
    trip_data_hash: String,
    live_updated_ts: i64,
    stops: Vec<TripStopInfo>,
}

mod display_names;
mod nearby;
#[cfg(test)]
mod proptests;
mod truncation;

pub use display_names::format_train_label;
pub use nearby::{departures, stations_nearby};

use display_names::{
    canonical_route_short_key, clean_platform_label, dedup_exact_doubled_prefix,
    effective_train_label, resolve_display_stop_name,
};
#[cfg(test)]
use display_names::{dedup_doubled_prefix, resolve_route_short, strip_baked_track_suffix};
use truncation::truncate_keeping_primary_canceled;

/// Returns `true` when transferring `prev -> next` is only feasible because `next`
/// runs late (`next.sched_dep < prev.sched_arr` with `next` available and departing
/// later than scheduled). Delegates to [`rtr_routing::is_delayed_earlier_catch_pair`].
#[inline]
fn is_delayed_earlier_catch_pair(
    prev: &rtr_routing::LegSummary,
    next: &rtr_routing::LegSummary,
) -> bool {
    rtr_routing::is_delayed_earlier_catch_pair(
        prev.sched_arr,
        next.sched_dep,
        next.rt_dep,
        next.rt_state,
    )
}

fn compute_trip_juid(tt: &Timetable, trip_idx: TripIdx) -> Option<JourneyUidV2> {
    let trip = tt.trip(trip_idx)?;
    let line = tt.line(trip.line)?;
    let feed = tt.feed(trip.feed)?;
    let op = line.operator_uid.clone().or_else(|| {
        AgencyId::new("UNKNOWN")
            .ok()
            .and_then(|ag| OperatorUid::from_parts(&feed.id, &ag).ok())
            .or_else(|| OperatorUid::parse("gtfs:UNKNOWN").ok())
    })?;
    let stops = tt.stops_of_trip(trip_idx);
    let fallback_cluster = || {
        StopId::new("unknown")
            .map(|s| ClusterId::new(ClusterEpoch(0), s))
            .ok()
    };
    let origin_cluster = stops
        .first()
        .and_then(|&s| tt.cluster_id_of(s).cloned())
        .or_else(fallback_cluster);
    let dest_cluster = stops
        .last()
        .and_then(|&s| tt.cluster_id_of(s).cloned())
        .or_else(fallback_cluster);
    let service_date = trip.service_date.format("%Y-%m-%d").to_string();
    let disambig = trip.gtfs_id.as_str();
    if let (Some(oc), Some(dc)) = (origin_cluster, dest_cluster) {
        let key = JourneyUidKey {
            operator_uid: op.clone(),
            service_class: line.service_class.clone(),
            line_token: line.short_name.clone(),
            origin_cluster: oc,
            dest_cluster: dc,
            service_date: service_date.clone(),
            disambig: disambig.to_string(),
        };
        if let Ok(uid) = JourneyUidV2::compute(&key) {
            return Some(uid);
        }
    }
    let raw_hash = rtr_core::sha256_hex(
        format!(
            "{op}|{}|{}|{service_date}|{disambig}",
            line.service_class, line.short_name
        )
        .as_bytes(),
    );
    let prefix = raw_hash.get(0..16).unwrap_or("0000000000000000");
    JourneyUidV2::parse(&format!("jv2_{prefix}")).ok()
}

fn find_trip(
    tt: &Timetable,
    trip_juids: &[Option<JourneyUidV2>],
    trips_by_juid: &HashMap<JourneyUidV2, Vec<TripIdx>>,
    trip_id_raw: Option<&str>,
    juid_raw: Option<&str>,
    date: Option<NaiveDate>,
) -> Option<(TripIdx, Option<JourneyUidV2>)> {
    if let Some(raw) = trip_id_raw
        && let Ok(tid) = TripId::new(raw)
    {
        let found = match date {
            Some(d) => tt.trip_idx(&tid, d).or_else(|| {
                tt.trip_instances(&tid)
                    .iter()
                    .copied()
                    .filter_map(|tidx| {
                        let sdate = tt.trip(tidx)?.service_date;
                        Some(((sdate - d).num_days().unsigned_abs(), sdate, tidx))
                    })
                    .min_by_key(|&(dist, sdate, tidx)| (dist, sdate, tidx.0))
                    .map(|(_, _, tidx)| tidx)
            }),
            None => tt.trip_instances(&tid).first().copied(),
        };
        if let Some(tidx) = found {
            let juid = trip_juids
                .get(tidx.idx())
                .cloned()
                .flatten()
                .or_else(|| compute_trip_juid(tt, tidx));
            return Some((tidx, juid));
        }
    }
    let wanted_juid = juid_raw
        .or_else(|| trip_id_raw.filter(|s| s.starts_with("jv2_")))
        .and_then(|s| JourneyUidV2::parse(s).ok());
    if let Some(ref target) = wanted_juid
        && let Some(matches) = trips_by_juid.get(target)
    {
        let picked = match date {
            Some(d) => matches
                .iter()
                .copied()
                .find(|&tidx| tt.trip(tidx).is_some_and(|t| t.service_date == d)),
            None => matches.first().copied(),
        };
        if let Some(tidx) = picked {
            return Some((tidx, Some(target.clone())));
        }
    }
    None
}

fn match_stop_filter(tt: &Timetable, stop_idx: rtr_timetable::StopIdx, needle: &str) -> bool {
    let Some(stop) = tt.stop(stop_idx) else {
        return false;
    };
    if stop.id.as_str() == needle {
        return true;
    }
    tt.cluster_id_of(stop_idx)
        .is_some_and(|c| c.canonical_key() == needle || c.anchor_id().as_str() == needle)
}

/// `GET /api/trip?trip_id=&journey_uid=&date=&from_id=&to_id=` — returns the
/// real timetable + `RtOverlay` stop-time trajectory for a trip or journey id.
///
/// Emits a per-trip weak `ETag` based solely on this trip's stop/overlay/forecast
/// data hash so unrelated RT changes return `304 Not Modified`.
pub async fn trip(
    State(state): Shared,
    headers: HeaderMap,
    Query(params): Query<TripParams>,
) -> Result<Response, ApiError> {
    let trip_id_raw = params
        .trip_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let juid_raw = params
        .journey_uid
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if trip_id_raw.is_none() && juid_raw.is_none() {
        return Err(ApiError::BadRequest(
            "missing required parameter `trip_id` or `journey_uid`".to_string(),
        ));
    }
    let parsed_date = match params.date.as_deref().map(str::trim) {
        None | Some("") => None,
        Some(raw) => Some(NaiveDate::parse_from_str(raw, "%Y-%m-%d").map_err(|_| {
            ApiError::BadRequest(format!("invalid date {raw:?}: expected YYYY-MM-DD"))
        })?),
    };
    let mut snapshot = snapshot_or_err(&state)?;
    let now = state.now();
    let horizon_opt = state.world.horizon();
    let date_in_horizon_only = parsed_date.is_some_and(|d| {
        let p_dates = snapshot.timetable.primary_service_dates();
        !p_dates.is_empty()
            && !p_dates.contains(&d)
            && horizon_opt.as_ref().is_some_and(|h| h.covers_date(d))
    });
    let primary_hit = if date_in_horizon_only {
        // Avoid primary's nearest-date fallback shadowing a future DELFI trip on
        // colliding numeric trip_ids; only accept an exact primary service_date hit.
        let d = parsed_date;
        trip_id_raw
            .and_then(|raw| TripId::new(raw).ok())
            .and_then(|tid| d.and_then(|dv| snapshot.timetable.trip_idx(&tid, dv)))
            .map(|tidx| {
                let juid = snapshot
                    .trip_juids
                    .get(tidx.idx())
                    .cloned()
                    .flatten()
                    .or_else(|| compute_trip_juid(&snapshot.timetable, tidx));
                (tidx, juid)
            })
    } else {
        find_trip(
            &snapshot.timetable,
            &snapshot.trip_juids,
            &snapshot.trips_by_juid,
            trip_id_raw,
            juid_raw,
            parsed_date,
        )
    };
    let mut horizon_day: Option<Arc<crate::horizon::CachedHorizonDay>> = None;
    let mut is_horizon = false;
    let found = if let Some(hit) = primary_hit {
        Some(hit)
    } else if let Some(horizon) = horizon_opt {
        if let Some((day, h_snap, tidx, juid)) = horizon.find_trip_in_cached_with_day(
            trip_id_raw,
            juid_raw,
            parsed_date,
            now,
            Some(&snapshot.forecast),
        ) {
            snapshot = h_snap;
            horizon_day = Some(day);
            is_horizon = true;
            Some((tidx, juid))
        } else if let Some(d) = parsed_date.filter(|&d| horizon.covers_date(d)) {
            let state_for_horizon = Arc::clone(&state);
            let tid_owned = trip_id_raw.map(str::to_string);
            let juid_owned = juid_raw.map(str::to_string);
            let h_clone = Arc::clone(&horizon);
            let loaded = tokio::task::spawn_blocking(move || {
                let (tt_cfg, pl, expected_epoch) = state_for_horizon
                    .world
                    .horizon_configs_for(&h_clone)
                    .map_err(map_snapshot_err)?;
                h_clone.get_or_materialize_at_epoch(
                    d,
                    false,
                    tt_cfg.as_deref(),
                    pl.as_ref(),
                    Some(expected_epoch),
                )
            })
            .await
            .map_err(|e| ApiError::Internal(format!("horizon trip task failed: {e}")))??;
            let h_snap = horizon.snapshot_for_day(&loaded, now, Some(&snapshot.forecast));
            let hit = find_trip(
                &h_snap.timetable,
                &h_snap.trip_juids,
                &h_snap.trips_by_juid,
                tid_owned.as_deref(),
                juid_owned.as_deref(),
                Some(d),
            );
            if hit.is_some() {
                snapshot = h_snap;
                horizon_day = Some(loaded);
                is_horizon = true;
            }
            hit
        } else {
            None
        }
    } else {
        None
    };
    let (trip_idx, juid) = found.ok_or_else(|| {
        ApiError::NotFound(format!(
            "unknown trip {:?}",
            trip_id_raw.or(juid_raw).unwrap_or("")
        ))
    })?;
    let allow_primary_beyond_horizon = state.world.far_tier_ready();
    let future_overrides = if let Some(ref uid) = juid
        && snapshot.forecast.meta().availability == rtr_routing::ForecastAvailability::Available
        && (is_horizon || allow_primary_beyond_horizon)
        && let Some(scorer) = state.future_forecast_scorer()
    {
        let job_snapshot = snapshot.clone();
        let job_state = Arc::clone(&state);
        let job_day = horizon_day.clone();
        let job_uid = uid.clone();
        let cache_tt_epoch = if is_horizon { 0 } else { state.world.epoch() };
        let horizon_sec = state.config.forecast_horizon_sec;
        tokio::task::spawn_blocking(move || {
            let cache_ref = match job_day.as_deref() {
                Some(day) => &day.future_forecasts,
                None => job_state.world.future_forecasts(),
            };
            let lock_ref = match job_day.as_deref() {
                Some(day) => &day.future_score_lock,
                None => job_state.world.future_score_lock(),
            };
            collect_trip_future_overrides(
                &job_snapshot.timetable,
                &job_snapshot.trip_juids,
                &job_snapshot.overlay,
                trip_idx,
                &job_uid,
                &*job_snapshot.forecast,
                &*scorer,
                cache_ref,
                lock_ref,
                cache_tt_epoch,
                is_horizon,
                now,
                horizon_sec,
            )
        })
        .await
        .map_err(|e| ApiError::Internal(format!("future trip forecast task failed: {e}")))?
    } else {
        HashMap::new()
    };
    let tt = &snapshot.timetable;
    let trip = tt
        .trip(trip_idx)
        .ok_or_else(|| ApiError::NotFound("trip not found".to_string()))?;
    let line = tt.line(trip.line);
    let stop_idxs = tt.stops_of_trip(trip_idx);
    let stop_times = tt.stop_times_of_trip(trip_idx);
    let trip_rt = snapshot.overlay.trip_rt(trip_idx);
    let trip_canceled = trip_rt.is_some_and(|tr| tr.state.is_unavailable());

    let from_id = params
        .from_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let to_id = params
        .to_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let board_pos = from_id
        .and_then(|f| stop_idxs.iter().position(|&s| match_stop_filter(tt, s, f)))
        .unwrap_or(0);
    let alight_pos = to_id
        .and_then(|t| stop_idxs.iter().rposition(|&s| match_stop_filter(tt, s, t)))
        .unwrap_or_else(|| stop_idxs.len().saturating_sub(1));
    let (seg_start, seg_end) = if board_pos <= alight_pos {
        (board_pos, alight_pos)
    } else {
        (0, stop_idxs.len().saturating_sub(1))
    };

    let mut stops_out = Vec::with_capacity(stop_idxs.len());
    let mut last_live_delay: Option<f64> = None;
    let mut last_live_pos: Option<usize> = None;
    for (pos, (&stop_idx, st)) in stop_idxs.iter().zip(stop_times.iter()).enumerate() {
        let Some(stop) = tt.stop(stop_idx) else {
            continue;
        };
        let tz = tt
            .stop_tz(stop_idx)
            .and_then(|id| parse_tz(id).ok())
            .unwrap_or(chrono_tz::UTC);
        let day_anchor = service_day_anchor_utc(trip.service_date, tz).ok_or_else(|| {
            ApiError::Internal(format!(
                "no valid local midnight for date {} in timezone {tz}",
                trip.service_date
            ))
        })?;
        let arr_sched = st.arr.get();
        let dep_sched = st.dep.get();
        let arr_min = (arr_sched - day_anchor).div_euclid(60);
        let dep_min = (dep_sched - day_anchor).div_euclid(60);

        let arr_delay_sec = snapshot.overlay.arr_delay_sec(trip_idx, pos);
        let dep_delay_sec = snapshot.overlay.dep_delay_sec(trip_idx, pos);
        let live_arr_delay_min = arr_delay_sec.map(|s| f64::from(s) / 60.0);
        let live_dep_delay_min = dep_delay_sec.map(|s| f64::from(s) / 60.0);
        let live_delay_min = stop_live_delay_min(pos, live_arr_delay_min, live_dep_delay_min);
        let stop_canceled = snapshot.overlay.is_unavailable(trip_idx, pos);
        if stop_canceled {
            last_live_delay = None;
            last_live_pos = None;
        }
        let (anchor_d, anchor_run_min) = if stop_canceled {
            (None, 0.0)
        } else {
            match resolve_live_anchor_step(
                stop_times,
                arr_sched,
                live_delay_min,
                last_live_delay,
                last_live_pos,
            ) {
                Some((d, run)) => (Some(d), run),
                None => (None, 0.0),
            }
        };
        if !stop_canceled && let Some(dm) = live_delay_min {
            last_live_delay = Some(dm);
            last_live_pos = Some(pos);
        }

        let fc = juid.as_ref().and_then(|uid| {
            snapshot
                .forecast
                .event_forecast(uid, st.seq)
                .or_else(|| future_overrides.get(&(uid.clone(), st.seq)))
        });
        let anchored_fc = fc.and_then(|f| {
            anchor_forecast_to_live_delay(f, anchor_d, anchor_run_min, stop_canceled)
        });
        let eff_fc = anchored_fc.as_ref().or(fc);
        let has_forecast = eff_fc.is_some();
        let fc_exp = eff_fc.map(|f| f.expected_delay_min);
        let expected_arr_delay_min = fc_exp.or(live_arr_delay_min);
        let expected_dep_delay_min = fc_exp.or(live_dep_delay_min);
        let expected_delay_min = fc_exp.or(live_delay_min);

        let pos_u32 = u32::try_from(pos).unwrap_or(u32::MAX);
        let ev_track_changed = snapshot.overlay.stop_event(trip_idx, pos).track_changed;
        let live_tr = if pos + 1 < stop_idxs.len() {
            snapshot.overlay.live_dep_track_at(trip_idx, pos_u32)
        } else {
            snapshot.overlay.live_arr_track_at(trip_idx, pos_u32)
        };
        let track = clean_platform_label(live_tr).or_else(|| {
            (!ev_track_changed)
                .then(|| clean_platform_label(stop.platform_code.as_deref()))
                .flatten()
        });
        let segment = if pos < seg_start {
            "upstream"
        } else if pos > seg_end {
            "onward"
        } else {
            "ridden"
        };
        stops_out.push(TripStopInfo {
            seq: st.seq,
            station_id: stop.id.to_string(),
            station_name: resolve_display_stop_name(tt, Some(stop_idx), &stop.name),
            lat: stop.lat.is_finite().then_some(stop.lat),
            lon: stop.lon.is_finite().then_some(stop.lon),
            track_changed: ev_track_changed && track.is_some(),
            track,
            arr_min,
            dep_min,
            arr_sched,
            dep_sched,
            expected_delay_min,
            expected_arr_delay_min,
            expected_dep_delay_min,
            live_delay_min,
            live_arr_delay_min,
            live_dep_delay_min,
            live_canceled: stop_canceled,
            has_forecast,
            is_bottleneck_hub: false,
            avg_added_delay: 0.0,
            segment,
        });
    }

    let origin_name = stops_out
        .first()
        .map(|s| s.station_name.clone())
        .unwrap_or_default();
    let terminus_name = stops_out
        .last()
        .map(|s| s.station_name.clone())
        .unwrap_or_else(|| trip.headsign.clone());
    let is_ld = line.is_some_and(|l| l.is_long_distance);
    let line_short = line.map(|l| l.short_name.as_str()).unwrap_or("");
    let train_cat = line.map(|l| l.service_class.clone()).unwrap_or_default();
    let route_short = effective_train_label(
        tt,
        Some(&snapshot.overlay),
        trip_idx,
        line_short,
        &train_cat,
        is_ld,
    );
    let total_stops = stops_out.len();
    let live_updated_ts = trip_rt.and_then(|tr| tr.update_ts).map_or(0, EpochSec::get);
    let trip_data_hash = {
        let mut hasher = Sha256::new();
        hasher.update(snapshot.generations.timetable.to_le_bytes());
        hasher.update(trip_idx.0.to_le_bytes());
        hasher.update(trip.service_date.to_string().as_bytes());
        hasher.update([u8::from(trip_canceled)]);
        hasher.update(live_updated_ts.to_le_bytes());
        hasher.update(route_short.as_bytes());
        hasher.update((seg_start as u64).to_le_bytes());
        hasher.update((seg_end as u64).to_le_bytes());
        let hash_rounded_sec = |h: &mut Sha256, v: f64| {
            let rounded = (v * 60.0).round();
            let norm = if rounded == 0.0 { 0.0f64 } else { rounded };
            h.update(norm.to_bits().to_le_bytes());
        };
        for s in &stops_out {
            hasher.update(s.seq.to_le_bytes());
            hasher.update(s.arr_min.to_le_bytes());
            hasher.update(s.dep_min.to_le_bytes());
            hasher.update(s.segment.as_bytes());
            hasher.update([
                u8::from(s.live_canceled),
                u8::from(s.track_changed),
                u8::from(s.has_forecast),
                u8::from(s.is_bottleneck_hub),
            ]);
            hash_rounded_sec(&mut hasher, s.avg_added_delay);
            if let Some(t) = &s.track {
                hasher.update(t.as_bytes());
            }
            hasher.update([0xff]);
            for opt_f in [
                s.expected_delay_min,
                s.expected_arr_delay_min,
                s.expected_dep_delay_min,
                s.live_delay_min,
                s.live_arr_delay_min,
                s.live_dep_delay_min,
            ] {
                match opt_f {
                    Some(v) => {
                        hasher.update([1u8]);
                        hash_rounded_sec(&mut hasher, v);
                    }
                    None => hasher.update([0u8]),
                }
            }
        }
        let hex = hex::encode(hasher.finalize());
        hex.chars().take(16).collect::<String>()
    };
    let trip_id_hash = {
        let mut h = Sha256::new();
        h.update(trip.id.to_string().as_bytes());
        hex::encode(h.finalize())
            .chars()
            .take(12)
            .collect::<String>()
    };
    let etag = format!(
        "W/\"trip-{}-{trip_id_hash}-{trip_data_hash}\"",
        state.world.boot_id(),
    );
    if if_none_match_matches(&headers, &etag) {
        return Ok(not_modified_response(&etag));
    }
    let body = TripTrajectoryResponse {
        trip_id: trip.id.to_string(),
        journey_uid: juid.map(|u| u.to_string()),
        service_date: trip.service_date.format("%Y-%m-%d").to_string(),
        route_short,
        train_cat,
        origin_name,
        terminus_name,
        total_stops,
        live_canceled: trip_canceled,
        generations: snapshot.generations,
        trip_data_hash,
        live_updated_ts,
        stops: stops_out,
    };
    let mut resp = (StatusCode::OK, Json(body)).into_response();
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("private, no-cache"),
    );
    if let Ok(val) = HeaderValue::from_str(&etag) {
        resp.headers_mut().insert(header::ETAG, val);
    }
    Ok(resp)
}

#[derive(Debug, Deserialize)]
pub struct BottlenecksParams {
    pub limit: Option<usize>,
    pub min_events: Option<u64>,
    pub auto_threshold: Option<bool>,
}

const AUTO_BOTTLENECK_THRESHOLDS: [u64; 5] = [2000, 200, 50, 10, 1];

#[derive(Serialize)]
struct BottlenecksEnvelope {
    generations: Generations,
    feed_ts: i64,
    min_events_used: Option<u64>,
    rows: Vec<BottleneckRow>,
}

#[derive(Serialize)]
struct BottleneckRow {
    station_key: String,
    name: String,
    n_events: u64,
    avg_delay: f64,
    avg_added_delay: f64,
    p_gt5: f64,
    p_gt15: f64,
    cancel_rate: f64,
    rho: f64,
}

#[derive(Clone, Default)]
struct StationAgg {
    n_events: u64,
    n_delayed_obs: u64,
    delay_sum_min: f64,
    added_delay_sum_min: f64,
    n_gt5: u64,
    n_gt15: u64,
    n_canceled: u64,
}

/// `GET /api/bottlenecks?limit=&min_events=&auto_threshold=` — computes live
/// top-delayed stations directly from the current `Timetable` + `RtOverlay`
/// snapshot, memoized per `(tt_gen, overlay_gen, limit, min_events_or_auto)`.
/// Historical spillover correlation (`rho`) is honestly `0.0` (no fake history).
///
/// When `auto_threshold=true`, picks the first non-empty threshold from
/// `[2000, 200, 50, 10, 1]` server-side and returns the envelope
/// `{ generations, feed_ts, min_events_used, rows }`. Legacy callers omitting
/// `auto_threshold` receive the bare JSON array `rows`.
pub async fn bottlenecks(
    State(state): Shared,
    headers: HeaderMap,
    Query(params): Query<BottlenecksParams>,
) -> Result<Response, ApiError> {
    let snapshot = snapshot_or_err(&state)?;
    let limit = params.limit.unwrap_or(50).clamp(1, 200);
    let auto = params.auto_threshold.unwrap_or(false);
    let cache_key = crate::world::BottlenecksCacheKey {
        tt_gen: snapshot.generations.timetable,
        overlay_gen: snapshot.generations.overlay,
        limit,
        min_events: if auto {
            None
        } else {
            Some(params.min_events.unwrap_or(1))
        },
    };
    if let Some((cached_json, cached_etag)) = state.world.get_bottlenecks_cached(&cache_key) {
        if if_none_match_matches(&headers, &cached_etag) {
            return Ok(not_modified_response(&cached_etag));
        }
        let mut resp = Response::new(axum::body::Body::from(cached_json.as_ref().to_owned()));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        resp.headers_mut().insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("private, no-cache"),
        );
        if let Ok(val) = HeaderValue::from_str(&cached_etag) {
            resp.headers_mut().insert(header::ETAG, val);
        }
        return Ok(resp);
    }

    let min_events_param = params.min_events;
    let boot_id = state.world.boot_id().to_string();
    let (json_str, etag) =
        tokio::task::spawn_blocking(move || -> Result<(String, String), ApiError> {
            let tt = &snapshot.timetable;
            let overlay = &snapshot.overlay;

            let mut aggs: Vec<StationAgg> = vec![StationAgg::default(); tt.clusters().len()];
            for (&trip_idx, tr) in &overlay.trips {
                let stops = tt.stops_of_trip(trip_idx);
                let trip_canceled = tr.state.is_unavailable();
                let mut prev_delay_min: Option<f64> = None;
                for (pos, &stop_idx) in stops.iter().enumerate() {
                    let Some(cidx) = tt.cluster_of(stop_idx) else {
                        continue;
                    };
                    let ev_unavailable = trip_canceled || overlay.is_unavailable(trip_idx, pos);
                    let delay_sec = if ev_unavailable {
                        None
                    } else {
                        overlay
                            .dep_delay_sec(trip_idx, pos)
                            .or_else(|| overlay.arr_delay_sec(trip_idx, pos))
                    };
                    if !ev_unavailable && delay_sec.is_none() {
                        continue;
                    }
                    let Some(agg) = aggs.get_mut(cidx.idx()) else {
                        continue;
                    };
                    agg.n_events = agg.n_events.saturating_add(1);
                    if ev_unavailable {
                        agg.n_canceled = agg.n_canceled.saturating_add(1);
                        prev_delay_min = None;
                    } else if let Some(d_sec) = delay_sec {
                        let d_min = f64::from(d_sec) / 60.0;
                        agg.n_delayed_obs = agg.n_delayed_obs.saturating_add(1);
                        agg.delay_sum_min += d_min.max(0.0);
                        if d_min > 5.0 {
                            agg.n_gt5 = agg.n_gt5.saturating_add(1);
                        }
                        if d_min > 15.0 {
                            agg.n_gt15 = agg.n_gt15.saturating_add(1);
                        }
                        let added = prev_delay_min.map_or(0.0, |p| (d_min - p).max(0.0));
                        agg.added_delay_sum_min += added;
                        prev_delay_min = Some(d_min);
                    }
                }
            }

            let (chosen_min_events, min_events_filter) = if auto {
                let picked = AUTO_BOTTLENECK_THRESHOLDS
                    .into_iter()
                    .find(|&thr| aggs.iter().any(|a| a.n_events >= thr));
                (picked, picked.unwrap_or(u64::MAX))
            } else {
                let m = min_events_param.unwrap_or(1);
                (Some(m), m)
            };

            let mut rows: Vec<BottleneckRow> = aggs
                .into_iter()
                .enumerate()
                .filter(|(_, a)| a.n_events >= min_events_filter)
                .filter_map(|(ci, a)| {
                    let cl = tt.cluster(rtr_timetable::ClusterIdx(ci as u32))?;
                    let n_total = a.n_events.max(1) as f64;
                    let n_obs = a.n_delayed_obs.max(1) as f64;
                    Some(BottleneckRow {
                        station_key: cl.id.canonical_key(),
                        name: cl.name.clone(),
                        n_events: a.n_events,
                        avg_delay: if a.n_delayed_obs > 0 {
                            a.delay_sum_min / n_obs
                        } else {
                            0.0
                        },
                        avg_added_delay: if a.n_delayed_obs > 0 {
                            a.added_delay_sum_min / n_obs
                        } else {
                            0.0
                        },
                        p_gt5: a.n_gt5 as f64 / n_total,
                        p_gt15: a.n_gt15 as f64 / n_total,
                        cancel_rate: a.n_canceled as f64 / n_total,
                        rho: 0.0,
                    })
                })
                .collect();
            rows.sort_by(|a, b| {
                b.avg_added_delay
                    .total_cmp(&a.avg_added_delay)
                    .then_with(|| b.avg_delay.total_cmp(&a.avg_delay))
                    .then_with(|| b.n_events.cmp(&a.n_events))
                    .then_with(|| a.name.cmp(&b.name))
            });
            rows.truncate(limit);

            let mode_tag = if auto {
                "auto".to_string()
            } else {
                min_events_filter.to_string()
            };
            let etag = format!(
                "W/\"bn-{boot_id}-{}-{}-{limit}-{mode_tag}\"",
                snapshot.generations.timetable, snapshot.generations.overlay,
            );
            let json_str = if auto {
                let env = BottlenecksEnvelope {
                    generations: snapshot.generations,
                    feed_ts: overlay.snapshot_ts.map_or(0, EpochSec::get),
                    min_events_used: chosen_min_events,
                    rows,
                };
                serde_json::to_string(&env).map_err(|e| ApiError::Internal(e.to_string()))?
            } else {
                serde_json::to_string(&rows).map_err(|e| ApiError::Internal(e.to_string()))?
            };
            Ok((json_str, etag))
        })
        .await
        .map_err(|e| ApiError::Internal(format!("bottlenecks task failed: {e}")))??;
    let json_arc: Arc<str> = Arc::from(json_str.as_str());
    let etag_arc: Arc<str> = Arc::from(etag.as_str());
    state
        .world
        .put_bottlenecks_cached(cache_key, json_arc, etag_arc);

    if if_none_match_matches(&headers, &etag) {
        return Ok(not_modified_response(&etag));
    }
    let mut resp = Response::new(axum::body::Body::from(json_str));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("private, no-cache"),
    );
    if let Ok(val) = HeaderValue::from_str(&etag) {
        resp.headers_mut().insert(header::ETAG, val);
    }
    Ok(resp)
}

const DELAY_BIN_LABELS: [&str; rtr_routing::NUM_DELAY_BINS] = [
    "≤0.5m", "0.5-1.5m", "1.5-2.5m", "2.5-3.5m", "3.5-5m", "5-7m", "7-10m", "10-15m", "15-20m",
    "20-30m", "30-45m", "45-60m", "60-90m", "90-120m", "120-180m",
];

fn finite_opt(v: Option<f64>) -> Option<f64> {
    v.filter(|x| x.is_finite())
}

fn origin_date_and_anchor(
    tt: &Timetable,
    origin: &ClusterId,
    ref_epoch_sec: i64,
    requested_date: Option<NaiveDate>,
) -> Result<(String, i64), ApiError> {
    use chrono::TimeZone;
    let tz = tt
        .cluster_idx(origin)
        .and_then(|c| tt.cluster(c))
        .and_then(|c| tt.stop_tz(c.anchor))
        .and_then(|id| parse_tz(id).ok())
        .unwrap_or(chrono_tz::UTC);
    // An explicit `date=` pins the service-day anchor, so a window that runs past local
    // midnight (`min_dep=25:30`, up to 29:59) keeps `*_min` relative to that service day
    // instead of silently re-anchoring on the calendar day of `min_dep`. This lets paging
    // clients continue after midnight with consistent `dep_min` values.
    let date = match requested_date {
        Some(d) => d,
        None => chrono::DateTime::from_timestamp(ref_epoch_sec, 0)
            .map(|dt| tz.from_utc_datetime(&dt.naive_utc()).date_naive())
            .or_else(|| berlin_date(EpochSec::new(ref_epoch_sec)))
            .ok_or_else(|| {
                ApiError::Internal(format!(
                    "reference epoch {ref_epoch_sec} out of range for date resolution"
                ))
            })?,
    };
    let day_anchor = service_day_anchor_utc(date, tz).ok_or_else(|| {
        ApiError::Internal(format!(
            "no valid local midnight for date {date} in timezone {tz}"
        ))
    })?;
    Ok((date.format("%Y-%m-%d").to_string(), day_anchor))
}

/// HTTP view of a transit leg.
///
/// SPA-facing `*_min` fields (`dep_min`, `arr_min`, `scheduled_dep_min`,
/// `scheduled_arr_min`) are origin-local service-day minutes, while
/// `sched_dep`/`sched_arr`/`rt_dep`/`rt_arr` remain UTC Unix epochs.
#[derive(Serialize)]
struct LegApiView {
    // Existing v2 LegSummary fields.
    trip_idx: u32,
    line_name: String,
    service_class: String,
    is_long_distance: bool,
    from_stop: String,
    from_name: String,
    to_stop: String,
    to_name: String,
    sched_dep: SchedEpoch,
    sched_arr: SchedEpoch,
    rt_dep: Option<RtEpoch>,
    rt_arr: Option<RtEpoch>,
    dep_delay_sec: Option<i32>,
    arr_delay_sec: Option<i32>,
    rt_state: RealtimeState,
    track_changed: bool,
    is_stay_seated_from_prev: bool,
    transfer_walk_before_sec: u32,
    has_forecast: bool,
    p_cancel: Option<f64>,
    p_delay_gt5: Option<f64>,
    p_delay_gt15: Option<f64>,
    expected_delay_min: Option<f64>,
    // Additive SPA-compat fields.
    trip_id: String,
    raw_trip_id: String,
    route_short: String,
    train_cat: String,
    from_id: String,
    to_id: String,
    terminus_name: Option<String>,
    dep_track: Option<String>,
    arr_track: Option<String>,
    #[serde(default)]
    dep_track_changed: bool,
    #[serde(default)]
    arr_track_changed: bool,
    dep_min: i64,
    arr_min: i64,
    scheduled_dep_min: i64,
    scheduled_arr_min: i64,
    live_delay_min: Option<f64>,
    live_dep_delay_min: Option<f64>,
    live_arr_delay_min: Option<f64>,
    live_upstream_delay_min: Option<f64>,
    live_upstream_station: Option<String>,
    live_canceled: bool,
    is_ml_forecast: bool,
    /// Why this leg has no ML forecast (`None` when it has one): `completed` (already ran —
    /// outside the live inference window and no longer retained), `beyond_horizon` (alights
    /// later than the inference lookahead), `not_covered` (inside the window but not inferred,
    /// e.g. batch cap / first cycle after a restart) or `model_unavailable`.
    #[serde(skip_serializing_if = "Option::is_none")]
    forecast_reason: Option<&'static str>,
    is_telemetry_missing: bool,
    expected_dep_delay_min: Option<f64>,
    expected_arr_delay_min: Option<f64>,
    arr_delay_pmf: Vec<f32>,
    to_bottleneck_added_delay: f64,
    to_station_rho: f64,
    is_bottleneck_hub: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    boarding_suggestion: Option<BoardingPositionSuggestion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    portion_warning: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    is_delayed_earlier_catch: bool,
}

/// HTTP view of itinerary Monte Carlo metrics.
///
/// SPA-facing `*_arr_min` fields (`expected_arr_min`, `p90_arr_min`,
/// `cvar90_arr_min`) are origin-local service-day minutes.
#[derive(Serialize)]
struct MetricsApiView {
    // Existing v2 ItineraryMetrics fields.
    has_forecast: bool,
    expected_arr_min: Option<f64>,
    expected_duration_min: Option<f64>,
    p10_duration_min: Option<f64>,
    p50_duration_min: Option<f64>,
    p80_duration_min: Option<f64>,
    p90_duration_min: Option<f64>,
    p95_duration_min: Option<f64>,
    cvar90_duration_min: Option<f64>,
    entropic_score_min: Option<f64>,
    prob_no_missed_transfer: Option<f64>,
    prob_origin_cancel: Option<f64>,
    prob_on_time_10m: Option<f64>,
    prob_on_time_15m: Option<f64>,
    prob_zugbindung_lifted_20m: Option<f64>,
    prob_fahrgastrechte_60m: Option<f64>,
    // Additive SPA-compat fields (honestly null/empty when has_forecast == false).
    p90_arr_min: Option<f64>,
    cvar90_arr_min: Option<f64>,
    delta_vs_fastest_min: Option<f64>,
    prob_within_fastest_20m: Option<f64>,
    prob_arrive_by_deadline: Option<f64>,
    is_pareto_optimal: bool,
    is_fsd_dominated: bool,
    fsd_dominated_by: Option<String>,
    arrival_peaks: Vec<serde_json::Value>,
}

#[derive(Serialize)]
struct FallbackLegApiView {
    trip_id: String,
    from_id: String,
    to_id: String,
    route_short: String,
    from_name: String,
    to_name: String,
    dep_min: i64,
    arr_min: i64,
    live_dep_delay_min: Option<f64>,
    live_arr_delay_min: Option<f64>,
}

#[derive(Serialize)]
struct FallbackOptionApiView {
    trigger_label: String,
    next_trip_id: String,
    next_route_short: String,
    next_dep_min: i64,
    next_live_dep_delay_min: Option<f64>,
    next_eff_dep_min: f64,
    wait_added_min: f64,
    scheduled_final_arr_min: i64,
    expected_final_arr_min: f64,
    /// Expected fallback arrival minus the *on-plan* arrival (live-adjusted when known), i.e.
    /// how much later than Plan A the fallback is expected to arrive. Signed.
    expected_added_delay_min: f64,
    /// Scheduled fallback arrival minus the scheduled Plan A arrival (whole service-day
    /// minutes): the single "+Nm later" number the SPA shows everywhere. Signed.
    later_than_plan_min: i64,
    /// `P(this fallback is used | you reach this transfer)`; with the Plan A catch probability
    /// the siblings of one transfer sum to 1 (up to cancellations).
    trigger_prob: f64,
    /// `trigger_prob` × `P(reaching this transfer on plan)`; overall probability of the
    /// scenario across the whole itinerary.
    joint_prob: f64,
    min_trigger_delay_min: i64,
    max_trigger_delay_min: i64,
    catch_prob: f64,
    expected_trigger_arr_min: f64,
    missed_route_short: String,
    missed_dep_min: i64,
    walk_min: i64,
    fallback_legs: Vec<FallbackLegApiView>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    is_delayed_earlier_catch: bool,
    /// Explicit origin of this backup option (`"transfer"` or `"origin_cancel"`).
    fallback_kind: &'static str,
    /// True when synthesized outside the top-N primary candidate list.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    is_synthesized: bool,
    #[serde(skip)]
    source_it_id: Option<String>,
    /// Precomputed arrival distribution for synthesized hub fallbacks outside
    /// the top-N primary itinerary list (keeps `source_it_id: None` to avoid
    /// ID collisions while reconciling CVaR90/tail risk identically).
    #[serde(skip)]
    synth_dist: Option<FallbackArrDist>,
}

/// Computes the transfer gap (in minutes) the Monte Carlo actually plans with when either:
/// - the outgoing train has an announced live departure delay (door-closing haircut + 15%
///   recovery discount via `credited_live_dep_delay_min`), or
/// - the incoming train has an early live arrival (`rt_arr < sched_arr`) paired with a
///   non-negative forecast (`prev_has_non_neg_forecast`), where MC samples
///   `delay_min >= 0` relative to `sched_arr`.
///
/// Returns `None` when neither adjustment applies or the rounded value matches `eff_buf`.
pub fn compute_credited_buffer_min(
    prev_sched_arr: i64,
    prev_rt_arr: Option<i64>,
    prev_has_non_neg_forecast: bool,
    next_sched_dep: i64,
    next_rt_dep: Option<i64>,
    next_dep_delay_sec: Option<i32>,
    eff_buf: i64,
) -> Option<i64> {
    let early_arr_clamped =
        prev_has_non_neg_forecast && prev_rt_arr.is_some_and(|r| r < prev_sched_arr);
    if next_dep_delay_sec.is_none() && !early_arr_clamped {
        return None;
    }
    let arr_eff_model = if prev_has_non_neg_forecast {
        prev_rt_arr.map_or(prev_sched_arr, |r| r.max(prev_sched_arr))
    } else {
        prev_rt_arr.unwrap_or(prev_sched_arr)
    };
    let dep_eff_model = match next_dep_delay_sec {
        Some(dep_delay_sec) => {
            let credited_dep_min = rtr_routing::credited_live_dep_delay_min(
                (f64::from(dep_delay_sec) / 60.0).round() as i32,
            );
            next_sched_dep as f64 + credited_dep_min * 60.0
        }
        None => next_rt_dep.unwrap_or(next_sched_dep) as f64,
    };
    let gap_sec = dep_eff_model - arr_eff_model as f64;
    // Never let clamping an early outgoing train from `-1m` to `0m` report a credited buffer
    // larger than `effective_buffer_min`.
    let credited = ((gap_sec / 60.0).round() as i64).min(eff_buf);
    (credited != eff_buf).then_some(credited)
}

#[derive(Serialize)]
struct TransferNodeApiView {
    station_id: String,
    station_name: String,
    from_station_id: String,
    from_station_name: String,
    to_station_id: String,
    to_station_name: String,
    scheduled_buffer_min: i64,
    effective_buffer_min: Option<i64>,
    /// Gap the Monte Carlo actually plans with when either:
    /// - the outgoing train has an announced live departure delay (only partly credited:
    ///   1-minute door-closing haircut plus a 15% recovery discount), or
    /// - the incoming train has an early live arrival (`rt_arr < sched_arr`) paired with a
    ///   non-negative forecast (`pmf15` without an early-shifted MoLN head), where the model
    ///   clamps arrival delay at `0` (`sched_arr`).
    ///
    /// Omitted when it rounds to `effective_buffer_min` (or neither adjustment applies).
    #[serde(skip_serializing_if = "Option::is_none")]
    credited_buffer_min: Option<i64>,
    min_transfer_min: i64,
    default_walk_min: i64,
    floor_walk_min: Option<i64>,
    max_catch_delay_min: i64,
    catch_prob: Option<f64>,
    /// `true` when this transfer's walk comes from the request's `hub_walks` override.
    is_user_override: bool,
    /// Stable key for `hub_walks=<override_key>=<minutes>` (normalized hub key for
    /// `transfer_times.json` hubs, else the cluster anchor stop id); `None` for transfers
    /// that leave the cluster (an override cannot apply there).
    #[serde(skip_serializing_if = "Option::is_none")]
    override_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    boarding_suggestion: Option<BoardingPositionSuggestion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    guided_catch_prob: Option<f64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    is_delayed_earlier_catch: bool,
    fallbacks: Vec<FallbackOptionApiView>,
}

/// HTTP view of a scored itinerary combining canonical v2 fields and SPA aliases.
///
/// `*_min` fields (`dep_min`, `arr_min`, `scheduled_*_min`, `effective_*_min`,
/// and `metrics.*_arr_min`) are origin-local service-day minutes for the SPA,
/// while `dep_sched`/`arr_sched`/`dep_rt`/`arr_rt` (and leg `sched_*`/`rt_*`)
/// remain UTC Unix epochs.
#[derive(Serialize)]
struct ItineraryApiView {
    // Existing v2 ResilientItinerary fields.
    id: String,
    dep_sched: SchedEpoch,
    arr_sched: SchedEpoch,
    dep_rt: Option<RtEpoch>,
    arr_rt: Option<RtEpoch>,
    dep_min: i64,
    arr_min: i64,
    scheduled_duration_min: f64,
    origin_access_sec: u32,
    dest_access_sec: u32,
    transfers: u8,
    from_static_pass: bool,
    transit_keys: Vec<TransitRunKey>,
    legs: Vec<LegApiView>,
    metrics: MetricsApiView,
    risk_upper_bound: i64,
    // Additive SPA-compat fields.
    scheduled_dep_min: i64,
    scheduled_arr_min: i64,
    scheduled_wait_min: f64,
    has_delayed_earlier_catch: bool,
    effective_dep_min: Option<f64>,
    effective_arr_min: Option<f64>,
    effective_duration_min: Option<f64>,
    transfer_nodes: Vec<TransferNodeApiView>,
    origin_cancel_fallbacks: Vec<FallbackOptionApiView>,
    bottleneck_warnings: Vec<String>,
    is_canceled: bool,
    canceled_reason: Option<&'static str>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    canceled_source: Option<&'static str>,
    score: Option<f64>,
    /// Truthful availability of ML forecasts for this itinerary: `full`, `partial` (some legs
    /// uncovered), `completed` (every leg already ran), `in_progress` (running but uncovered),
    /// `beyond_horizon` (too early — see `forecast_opens_in_min`), `not_covered`,
    /// `model_unavailable`.
    forecast_status: &'static str,
    /// Minutes until the first leg enters the forecast horizon (`beyond_horizon` only).
    #[serde(skip_serializing_if = "Option::is_none")]
    forecast_opens_in_min: Option<i64>,
    /// Server-computed cascade scenarios for Connection Detail timelines.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    cascade_scenarios: Vec<crate::planner_views::CascadeScenarioView>,
}

#[derive(Serialize)]
struct RouteApiResponse<'a> {
    // Existing v2 RouteResponse fields.
    origin: &'a str,
    destination: &'a str,
    mode: TicketMode,
    walk_pace: WalkPace,
    risk_profile: RiskProfile,
    theta: f32,
    forecast_availability: &'a ForecastAvailability,
    forecast_warming: bool,
    rng_record: &'a rtr_routing::RngSeedRecord,
    itineraries: Vec<ItineraryApiView>,
    best_tradeoff_id: Option<String>,
    best_reliable_id: Option<String>,
    best_mean_id: Option<String>,
    best_cvar90_id: Option<String>,
    best_p90_id: Option<String>,
    truncated: bool,
    total_candidates: usize,
    // Existing v2 envelope fields.
    degraded: bool,
    degraded_reason: DegradedReason,
    degraded_flags: Vec<&'static str>,
    alternatives_included: bool,
    generations: Generations,
    replay_manifest: &'a StampedManifest,
    // Additive SPA-compat fields.
    origin_name: String,
    dest_name: String,
    date: String,
    miss_penalty_min: f64,
    walk_offset_min: f64,
    /// Applied per-request transfer-walk overrides: `override_key -> minutes`.
    active_hub_walks: BTreeMap<String, f64>,
    deadline_min: Option<i64>,
    fastest_expected_duration_min: Option<f64>,
    target_duration_bound_min: Option<f64>,
    subgraph_trips: usize,
    subgraph_connections: usize,
    query_ms: u64,
    delay_bin_upper: &'static [f64],
    delay_bin_labels: &'static [&'static str],
    /// Server-side order-independent Fastest Connections witness map (`itin_id -> witness`).
    #[serde(default)]
    pruned_by: BTreeMap<String, crate::planner_views::PrunedWitnessView>,
    live: LiveOverlayBody,
}

fn pmf_prob_in_range(pmf15: &[f32], min_d_min: i64, max_d_min: i64) -> f64 {
    if pmf15.len() < rtr_routing::NUM_DELAY_BINS || max_d_min < min_d_min {
        return 0.0;
    }
    let total: f64 = pmf15
        .iter()
        .take(rtr_routing::NUM_DELAY_BINS)
        .map(|&v| {
            if v.is_finite() {
                f64::from(v.max(0.0))
            } else {
                0.0
            }
        })
        .sum();
    if total <= 1e-12 {
        return 0.0;
    }
    let q_lo = (min_d_min as f64 - 0.5).max(0.0);
    let q_hi = max_d_min as f64 + 0.5;
    let last_idx = rtr_routing::NUM_DELAY_BINS - 1;
    let mut mass = 0.0f64;
    for (i, &(lo, hi)) in rtr_routing::DELAY_BIN_BOUNDS_MIN.iter().enumerate() {
        let Some(&raw_p) = pmf15.get(i) else {
            continue;
        };
        if !raw_p.is_finite() || raw_p <= 0.0 {
            continue;
        }
        let width = (hi - lo).max(1e-9);
        let eff_q_hi = if i == last_idx && max_d_min >= 180 {
            hi
        } else {
            q_hi
        };
        let ov = (eff_q_hi.min(hi) - q_lo.max(lo)).max(0.0);
        if ov > 0.0 {
            mass += (f64::from(raw_p) / total) * (ov / width).clamp(0.0, 1.0);
        }
    }
    mass.clamp(0.0, 1.0)
}

struct LegTrackInfo {
    dep_track: Option<String>,
    arr_track: Option<String>,
    dep_track_changed: bool,
    arr_track_changed: bool,
    upstream_delay_min: Option<f64>,
    upstream_station: Option<String>,
}

fn lookup_leg_tracks_and_upstream(
    tt: &Timetable,
    overlay: &RtOverlay,
    trip_idx: TripIdx,
    board_seq: u32,
    alight_seq: u32,
    need_upstream: bool,
) -> LegTrackInfo {
    let stops = tt.stops_of_trip(trip_idx);
    let stop_times = tt.stop_times_of_trip(trip_idx);
    let mut board_pos: Option<usize> = None;
    let mut alight_pos: Option<usize> = None;
    for (pos, st) in stop_times.iter().enumerate() {
        if st.seq == board_seq && board_pos.is_none() {
            board_pos = Some(pos);
        }
        if st.seq == alight_seq && board_pos.is_some_and(|bp| pos > bp) {
            alight_pos = Some(pos);
        }
    }
    let track_at = |pos_opt: Option<usize>, is_dep: bool| -> (Option<String>, bool) {
        let Some(pos) = pos_opt else {
            return (None, false);
        };
        let Some(&stop_idx) = stops.get(pos) else {
            return (None, false);
        };
        let Some(stop) = tt.stop(stop_idx) else {
            return (None, false);
        };
        let Ok(pos_u32) = u32::try_from(pos) else {
            return (None, false);
        };
        let ev_track_changed = overlay.stop_event(trip_idx, pos).track_changed;
        let live_tr = if is_dep {
            overlay.live_dep_track_at(trip_idx, pos_u32)
        } else {
            overlay.live_arr_track_at(trip_idx, pos_u32)
        };
        let track = clean_platform_label(live_tr).or_else(|| {
            (!ev_track_changed)
                .then(|| clean_platform_label(stop.platform_code.as_deref()))
                .flatten()
        });
        let changed = ev_track_changed && track.is_some();
        (track, changed)
    };
    let (dep_track, dep_track_changed) = track_at(board_pos, true);
    let (arr_track, arr_track_changed) = track_at(alight_pos, false);
    let (upstream_delay_min, upstream_station) = if need_upstream {
        let limit = board_pos.unwrap_or(0);
        let mut found = (None, None);
        for pos in (0..limit).rev() {
            let d_sec = overlay
                .dep_delay_sec(trip_idx, pos)
                .or_else(|| overlay.arr_delay_sec(trip_idx, pos));
            if let Some(sec) = d_sec {
                let st_name = stops.get(pos).and_then(|&s| {
                    tt.stop(s)
                        .map(|st| resolve_display_stop_name(tt, Some(s), &st.name))
                });
                found = (Some(f64::from(sec) / 60.0), st_name);
                break;
            }
        }
        found
    } else {
        (None, None)
    };
    LegTrackInfo {
        dep_track,
        arr_track,
        dep_track_changed,
        arr_track_changed,
        upstream_delay_min,
        upstream_station,
    }
}

fn trip_id_string(tt: &Timetable, it: &ResilientItinerary, li: usize, trip_idx: u32) -> String {
    tt.trip(TripIdx(trip_idx))
        .map(|t| t.id.to_string())
        .or_else(|| it.transit_keys.get(li).map(|k| k.journey_uid().to_string()))
        .unwrap_or_else(|| trip_idx.to_string())
}

fn build_fallback_legs(
    tt: &Timetable,
    overlay: Option<&RtOverlay>,
    alt: &ResilientItinerary,
    start_leg_idx: usize,
    day_anchor: i64,
) -> Vec<FallbackLegApiView> {
    alt.legs
        .iter()
        .enumerate()
        .skip(start_leg_idx)
        .map(|(li, lg)| {
            let from_name = resolve_display_stop_name(
                tt,
                Some(rtr_timetable::StopIdx(lg.board_stop_idx)),
                &lg.from_name,
            );
            let to_name = resolve_display_stop_name(
                tt,
                Some(rtr_timetable::StopIdx(lg.alight_stop_idx)),
                &lg.to_name,
            );
            let route_short = effective_train_label(
                tt,
                overlay,
                TripIdx(lg.trip_idx),
                &lg.line_name,
                &lg.service_class,
                lg.is_long_distance,
            );
            FallbackLegApiView {
                trip_id: trip_id_string(tt, alt, li, lg.trip_idx),
                from_id: lg.from_stop.clone(),
                to_id: lg.to_stop.clone(),
                route_short,
                from_name,
                to_name,
                dep_min: (lg.sched_dep.get() - day_anchor).div_euclid(60),
                arr_min: (lg.sched_arr.get() - day_anchor).div_euclid(60),
                live_dep_delay_min: lg.dep_delay_sec.map(|s| f64::from(s) / 60.0),
                live_arr_delay_min: lg.arr_delay_sec.map(|s| f64::from(s) / 60.0),
            }
        })
        .collect()
}

/// Arrival (service-day minutes) if everything runs on plan: live-adjusted when the RT
/// overlay already moved the itinerary, else scheduled. This is the single reference every
/// "fallback arrives N minutes later" number is measured against.
fn plan_arrival_min(it: &ResilientItinerary, day_anchor: i64) -> f64 {
    let arr_eff = it.arr_rt.map_or(it.arr_sched.get(), RtEpoch::get);
    (arr_eff - day_anchor) as f64 / 60.0
}

/// Wall-clock context used to explain *why* a leg/itinerary has no ML forecast.
#[derive(Debug, Clone, Copy)]
struct ForecastCtx {
    now_sec: i64,
    /// Live inference lookahead: later stop events are never inferred.
    horizon_sec: i64,
    /// `route.forecast_availability.is_available()`.
    model_available: bool,
    /// True while the initial far-tier inference pass is still running after boot.
    forecast_warming: bool,
}

fn leg_forecast_reason(l: &rtr_routing::LegSummary, ctx: ForecastCtx) -> Option<&'static str> {
    if l.has_forecast {
        return None;
    }
    if !ctx.model_available {
        return Some("model_unavailable");
    }
    let arr = l.rt_arr.map_or(l.sched_arr.get(), RtEpoch::get);
    Some(if arr <= ctx.now_sec {
        "completed"
    } else if arr > ctx.now_sec.saturating_add(ctx.horizon_sec) {
        "beyond_horizon"
    } else if ctx.forecast_warming {
        "warming"
    } else {
        "not_covered"
    })
}

/// `(forecast_status, forecast_opens_in_min)` for an itinerary (see
/// [`ItineraryApiView::forecast_status`]).
fn itinerary_forecast_status(
    it: &ResilientItinerary,
    ctx: ForecastCtx,
) -> (&'static str, Option<i64>) {
    if it.metrics.has_forecast {
        return ("full", None);
    }
    let n_legs = it.legs.len();
    let with_fc = it.legs.iter().filter(|l| l.has_forecast).count();
    if n_legs > 0 && with_fc == n_legs {
        return ("full", None);
    }
    if with_fc > 0 {
        return ("partial", None);
    }
    if !ctx.model_available {
        return ("model_unavailable", None);
    }
    let arr_eff = it.arr_rt.map_or(it.arr_sched.get(), RtEpoch::get);
    let dep_eff = it.dep_rt.map_or(it.dep_sched.get(), RtEpoch::get);
    if arr_eff <= ctx.now_sec {
        return ("completed", None);
    }
    // The first leg alights first: once it is inside the horizon, inference can cover it.
    let first_alight = it.legs.first().map_or(arr_eff, |l| {
        l.rt_arr.map_or(l.sched_arr.get(), RtEpoch::get)
    });
    let opens_at = first_alight.saturating_sub(ctx.horizon_sec);
    if opens_at > ctx.now_sec {
        let mins = (opens_at - ctx.now_sec + 59).div_euclid(60);
        return ("beyond_horizon", Some(mins));
    }
    if dep_eff <= ctx.now_sec {
        ("in_progress", None)
    } else if ctx.forecast_warming {
        ("warming", None)
    } else {
        ("not_covered", None)
    }
}

/// Hard cap on unique un-scored trips inferred on-demand per `/api/route` request.
const MAX_FUTURE_SCORE_TRIPS_PER_REQ: usize = 256;

/// Populates per-query schedule-only ML overrides for a single `/api/trip` request
/// outside the rolling near/far live passes, reusing the per-day [`FutureForecastCache`]
/// with single-flight locking via `score_lock`.
#[allow(clippy::too_many_arguments)]
fn collect_trip_future_overrides(
    tt: &Arc<Timetable>,
    trip_juids: &[Option<JourneyUidV2>],
    overlay: &RtOverlay,
    trip_idx: TripIdx,
    juid: &JourneyUidV2,
    base: &dyn ForecastSource,
    scorer: &dyn FutureForecastScorer,
    cache: &std::sync::Mutex<FutureForecastCache>,
    score_lock: &std::sync::Mutex<()>,
    cache_tt_epoch: u64,
    is_horizon: bool,
    now: EpochSec,
    horizon_sec: i64,
) -> HashMap<(JourneyUidV2, u32), rtr_routing::StopEventForecast> {
    let mut overrides = HashMap::new();
    if base.meta().availability != rtr_routing::ForecastAvailability::Available {
        return overrides;
    }
    let Some(bundle_sha) = scorer.bundle_sha256() else {
        return overrides;
    };
    let stop_times = tt.stop_times_of_trip(trip_idx);
    if stop_times.is_empty() {
        return overrides;
    }
    let horizon_cutoff = now.get().saturating_add(horizon_sec);
    let mut needed_keys: Vec<(JourneyUidV2, u32)> = Vec::new();
    let mut first_pos: Option<usize> = None;
    let mut last_pos: usize = 0;

    {
        let cache_guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (pos, st) in stop_times.iter().enumerate() {
            if overlay.is_unavailable(trip_idx, pos) {
                continue;
            }
            if !is_horizon {
                let arr_eff = overlay
                    .arr_delay_sec(trip_idx, pos)
                    .map_or(st.arr.get(), |d| st.arr.get().saturating_add(i64::from(d)));
                if arr_eff <= horizon_cutoff {
                    continue;
                }
            }
            if base.event_forecast(juid, st.seq).is_some() {
                continue;
            }
            let key = (juid.clone(), st.seq);
            if let Some(hit) = cache_guard.lookup(Some(bundle_sha.as_str()), cache_tt_epoch, &key) {
                overrides.insert(key, hit);
                continue;
            }
            first_pos = Some(first_pos.map_or(pos, |p| p.min(pos)));
            last_pos = last_pos.max(pos);
            needed_keys.push(key);
        }
    }

    if needed_keys.is_empty() {
        return overrides;
    }

    let _flight = score_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(active_sha) = scorer.bundle_sha256() else {
        return overrides;
    };
    let mut still_missing: Vec<(JourneyUidV2, u32)> = Vec::new();
    {
        let cache_guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for key in needed_keys {
            if let Some(hit) = cache_guard.lookup(Some(active_sha.as_str()), cache_tt_epoch, &key) {
                overrides.insert(key, hit);
            } else {
                still_missing.push(key);
            }
        }
    }
    if still_missing.is_empty() {
        return overrides;
    }

    let targets = [FutureTripTarget {
        trip_idx,
        first_pos: first_pos.unwrap_or(0),
        last_pos,
    }];
    match scorer.score_future_trips(tt, trip_juids, &targets, now) {
        Ok(Some((_meta, scored))) => {
            for key in still_missing {
                if let Some(fc) = scored.get(&key) {
                    overrides.insert(key, fc.clone());
                }
            }
            let mut guard = cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.insert_batch(Some(active_sha.as_str()), cache_tt_epoch, scored);
        }
        Ok(None) => {}
        Err(err) => {
            tracing::warn!(error = %err, trip = trip_idx.0, "on-demand future trip ML scoring failed");
        }
    }
    overrides
}

/// Populates per-query schedule-only ML overrides for candidate legs outside the
/// rolling near/far live passes (either on a future [`HorizonStore`] day or on a
/// primary timetable day beyond `forecast_horizon_sec` when `allow_primary_beyond_horizon`
/// is true). Never masks `model_unavailable`, `warming`, `completed`, `in_progress`,
/// or `not_covered`. Uses fast-path cache lookup and single-flight `score_lock` on misses.
#[allow(clippy::too_many_arguments)]
fn collect_future_forecast_overrides(
    tt: &Arc<Timetable>,
    trip_juids: &[Option<JourneyUidV2>],
    cands: &[rtr_routing::CandidateItinerary],
    base: &dyn ForecastSource,
    scorer: Option<&dyn FutureForecastScorer>,
    cache: Option<&std::sync::Mutex<FutureForecastCache>>,
    score_lock: Option<&std::sync::Mutex<()>>,
    cache_tt_epoch: u64,
    is_horizon: bool,
    allow_primary_beyond_horizon: bool,
    now: EpochSec,
    horizon_sec: i64,
) -> HashMap<(JourneyUidV2, u32), rtr_routing::StopEventForecast> {
    let mut overrides = HashMap::new();
    let Some(scorer) = scorer else {
        return overrides;
    };
    if base.meta().availability != rtr_routing::ForecastAvailability::Available {
        return overrides;
    }
    if !is_horizon && !allow_primary_beyond_horizon {
        return overrides;
    }
    let Some(bundle_sha) = scorer.bundle_sha256() else {
        return overrides;
    };

    let horizon_cutoff = now.get().saturating_add(horizon_sec);
    let mut seen_keys: HashSet<(JourneyUidV2, u32)> = HashSet::new();
    let mut needed_entries: Vec<((JourneyUidV2, u32), u32, usize, usize)> = Vec::new();
    let mut has_missing_trip = false;

    {
        let cache_guard =
            cache.map(|c| c.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        for cand in cands {
            for leg in &cand.legs {
                if leg.rt_state.is_unavailable() {
                    continue;
                }
                if !is_horizon {
                    let arr_eff = leg.rt_arr.map_or(leg.sched_arr.get(), RtEpoch::get);
                    if arr_eff <= horizon_cutoff {
                        continue;
                    }
                }
                let uid = leg.run_key.journey_uid();
                let mut leg_missing_keys: Vec<(JourneyUidV2, u32)> = Vec::new();
                for seq in [leg.board_seq, leg.alight_seq] {
                    let key = (uid.clone(), seq);
                    if !seen_keys.insert(key.clone()) {
                        continue;
                    }
                    if base.event_forecast(uid, seq).is_some() {
                        continue;
                    }
                    if let Some(hit) = cache_guard
                        .as_ref()
                        .and_then(|c| c.lookup(Some(bundle_sha.as_str()), cache_tt_epoch, &key))
                    {
                        overrides.insert(key, hit);
                        continue;
                    }
                    leg_missing_keys.push(key);
                }
                if leg_missing_keys.is_empty() {
                    continue;
                }
                let tidx = TripIdx(leg.trip_idx);
                let stop_times = tt.stop_times_of_trip(tidx);
                let first_pos = leg
                    .board_pos
                    .map(|p| p as usize)
                    .or_else(|| stop_times.iter().position(|st| st.seq == leg.board_seq))
                    .unwrap_or(0);
                let last_pos = leg
                    .alight_pos
                    .map(|p| p as usize)
                    .or_else(|| stop_times.iter().position(|st| st.seq == leg.alight_seq))
                    .unwrap_or(first_pos);
                let (lo, hi) = (first_pos.min(last_pos), first_pos.max(last_pos));
                for key in leg_missing_keys {
                    needed_entries.push((key, leg.trip_idx, lo, hi));
                }
                has_missing_trip = true;
            }
        }
    }

    if !has_missing_trip {
        return overrides;
    }

    let _flight = score_lock.map(|m| m.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
    let Some(active_sha) = scorer.bundle_sha256() else {
        return overrides;
    };
    let mut still_needed_keys: Vec<(JourneyUidV2, u32)> = Vec::new();
    let mut missing_by_trip: HashMap<u32, (usize, usize)> = HashMap::new();
    {
        let cache_guard =
            cache.map(|c| c.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        for (key, trip_idx, lo, hi) in needed_entries {
            if let Some(hit) = cache_guard
                .as_ref()
                .and_then(|c| c.lookup(Some(active_sha.as_str()), cache_tt_epoch, &key))
            {
                overrides.insert(key, hit);
                continue;
            }
            still_needed_keys.push(key);
            if let Some(bounds) = missing_by_trip.get_mut(&trip_idx) {
                bounds.0 = bounds.0.min(lo);
                bounds.1 = bounds.1.max(hi);
            } else if missing_by_trip.len() < MAX_FUTURE_SCORE_TRIPS_PER_REQ {
                missing_by_trip.insert(trip_idx, (lo, hi));
            }
        }
    }

    if missing_by_trip.is_empty() {
        return overrides;
    }

    let mut targets: Vec<FutureTripTarget> = missing_by_trip
        .into_iter()
        .map(|(trip_idx, (first_pos, last_pos))| FutureTripTarget {
            trip_idx: TripIdx(trip_idx),
            first_pos,
            last_pos,
        })
        .collect();
    targets.sort_unstable_by_key(|t| t.trip_idx.0);

    match scorer.score_future_trips(tt, trip_juids, &targets, now) {
        Ok(Some((_meta, scored))) => {
            for key in still_needed_keys {
                if let Some(fc) = scored.get(&key) {
                    overrides.insert(key, fc.clone());
                }
            }
            if let Some(cache) = cache {
                let mut guard = cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.insert_batch(Some(active_sha.as_str()), cache_tt_epoch, scored);
            }
        }
        Ok(None) => {}
        Err(err) => {
            tracing::warn!(error = %err, trips = targets.len(), "on-demand future ML scoring failed");
        }
    }
    overrides
}

/// Ensures `prob_no_missed_transfer + prob_origin_cancel + sum(joint_prob) <= 1.0`
/// across transfer fallback nodes.
///
/// `reach_prob` multiplies per-transfer catch probabilities independently, while
/// `prob_no_missed_transfer` comes from the correlated Student-`t` copula MC, so on
/// positively correlated multi-transfer itineraries the raw `ti >= 1` joint sum can
/// slightly exceed `1 - on_plan - origin_cancel - sum(T0)`. Scaling `ti >= 1` (and `T0`
/// only when small-sample MC noise causes `origin_cancel + T0 > 1 - on_plan`) keeps
/// `catch_prob + sum(trigger_prob) == 1` intact at every transfer node.
fn cap_fallback_joint_probs(
    transfer_nodes: &mut [TransferNodeApiView],
    prob_no_missed_transfer: Option<f64>,
    prob_origin_cancel: Option<f64>,
) {
    let Some(on_plan) = finite_opt(prob_no_missed_transfer) else {
        return;
    };
    let on_plan = on_plan.clamp(0.0, 1.0);
    let orig_cancel = finite_opt(prob_origin_cancel)
        .unwrap_or(0.0)
        .clamp(0.0, 1.0);
    let t0_cap = (1.0 - on_plan - orig_cancel).max(0.0);

    let Some((first, rest)) = transfer_nodes.split_first_mut() else {
        return;
    };
    let t0_sum: f64 = first.fallbacks.iter().map(|f| f.joint_prob.max(0.0)).sum();
    if t0_sum > t0_cap && t0_sum > 1e-12 {
        let s0 = (t0_cap / t0_sum).clamp(0.0, 1.0);
        for f in &mut first.fallbacks {
            f.joint_prob = f.joint_prob.max(0.0) * s0;
        }
    }
    let t0_used: f64 = first.fallbacks.iter().map(|f| f.joint_prob.max(0.0)).sum();
    let later_cap = (1.0 - on_plan - orig_cancel - t0_used).max(0.0);
    let later_sum: f64 = rest
        .iter()
        .flat_map(|tn| tn.fallbacks.iter())
        .map(|f| f.joint_prob.max(0.0))
        .sum();
    if later_sum > later_cap && later_sum > 1e-12 {
        let s_later = (later_cap / later_sum).clamp(0.0, 1.0);
        for tn in rest {
            for f in &mut tn.fallbacks {
                f.joint_prob = f.joint_prob.max(0.0) * s_later;
            }
        }
    }
}

/// Re-distributes `miss` (the Monte Carlo probability of missing a transfer) over the
/// fallback options in proportion to their delay-PMF mass; when the PMF carries no mass the
/// next-catchable (first) option takes it all. Afterwards `probs` sums to `miss` (or to 0 when
/// there is no fallback at all).
fn rescale_to_miss_mass(probs: &mut [f64], miss: f64) {
    let total: f64 = probs.iter().map(|p| p.max(0.0)).sum();
    for (i, p) in probs.iter_mut().enumerate() {
        *p = if total > 1e-9 {
            miss * p.max(0.0) / total
        } else if i == 0 {
            miss
        } else {
            0.0
        };
    }
}

/// Onward catch probability of the sub-journey that starts on leg `li` of `alt`
/// (product of its remaining transfers); `1.0` when it has none or no forecast.
fn onward_catch_prob(alt: &ResilientItinerary, li: usize) -> f64 {
    if alt.legs.len().saturating_sub(li) <= 1 {
        1.0
    } else if alt.metrics.has_forecast && !alt.metrics.transfer_catch_probs.is_empty() {
        alt.metrics
            .transfer_catch_probs
            .iter()
            .skip(li)
            .fold(1.0f64, |acc, &p| acc * p.clamp(0.0, 1.0))
    } else {
        1.0
    }
}

fn it_expected_final_arr_sec_forecast(it: &ResilientItinerary) -> Option<f64> {
    if it.metrics.has_forecast
        && let Some(dur) = finite_opt(it.metrics.expected_duration_min)
    {
        let base_dep = if it.has_delayed_earlier_catch() {
            it.dep_rt.map_or(it.dep_sched.get(), RtEpoch::get)
        } else {
            it.dep_sched.get()
        };
        return Some(base_dep as f64 + dur * 60.0);
    }
    None
}

fn it_expected_final_arr_min(it: &ResilientItinerary, day_anchor: i64) -> f64 {
    if let Some(exp_sec) = it_expected_final_arr_sec_forecast(it) {
        return (exp_sec - day_anchor as f64) / 60.0;
    }
    let arr_eff = it.arr_rt.map_or(it.arr_sched.get(), RtEpoch::get);
    (arr_eff - day_anchor) as f64 / 60.0
}

/// `(eff_dep_utc, trip_idx, itin_idx, leg_idx)`.
type ClusterLegIndex = HashMap<rtr_timetable::ClusterIdx, Vec<(i64, u32, usize, usize)>>;

/// Per-transfer-cluster supplemental timetable-backed fallback itineraries
/// discovered outside the 40-capped origin `route.itineraries` slice.
type HubFallbackMap = HashMap<rtr_timetable::ClusterIdx, Vec<ResilientItinerary>>;

const HUB_FALLBACK_WINDOW_SEC: i64 = 180 * 60;
const HUB_FALLBACK_MAX_SPAN_SEC: i64 = 240 * 60;
const HUB_FALLBACK_LOOKBACK_SEC: i64 = 15 * 60;
const HUB_FALLBACK_MAX_CANDS_PER_HUB: usize = 16;
const HUB_FALLBACK_MAX_LABELS_PER_BAG: usize = 16;
const HUB_FALLBACK_MAX_TRANSFER_WAIT_SEC: i64 = 3600;
const HUB_FALLBACK_FIRST_GAP_SEC: i64 = 45 * 60;
const HUB_FALLBACK_STEP_GAP_SEC: i64 = 65 * 60;

fn build_cluster_index(tt: &Timetable, route: &RouteResponse) -> ClusterLegIndex {
    // Pre-index non-canceled legs by boarding cluster sorted by eff_dep (RT if reported,
    // else sched_dep) so delayed earlier trains departing later are eligible fallback backups.
    let mut cluster_index: ClusterLegIndex = HashMap::new();
    for (alt_idx, alt) in route.itineraries.iter().enumerate() {
        if alt.legs.iter().any(|l| l.rt_state.is_unavailable()) {
            continue;
        }
        for (li, al) in alt.legs.iter().enumerate() {
            if let Some(cl) = tt.cluster_of(rtr_timetable::StopIdx(al.board_stop_idx)) {
                let eff_dep = al.rt_dep.map_or(al.sched_dep.get(), RtEpoch::get);
                cluster_index
                    .entry(cl)
                    .or_default()
                    .push((eff_dep, al.trip_idx, alt_idx, li));
            }
        }
    }
    for list in cluster_index.values_mut() {
        list.sort_unstable_by_key(|&(dep, _, alt_idx, li)| (dep, alt_idx, li));
    }
    cluster_index
}

struct FallbackCand<'a> {
    eff_dep: i64,
    eff_arr: i64,
    li: usize,
    alt: &'a ResilientItinerary,
    is_synth: bool,
    route_key: String,
    route_label: String,
    viable: bool,
}

fn fallback_cand_exp_arr_rank(alt: &ResilientItinerary) -> (bool, i64) {
    match it_expected_final_arr_sec_forecast(alt) {
        Some(exp_sec) if exp_sec.is_finite() => (false, exp_sec.round() as i64),
        _ => (true, alt.arr_rt.map_or(alt.arr_sched.get(), RtEpoch::get)),
    }
}

fn fallback_cand_rank<'b>(
    c: &'b FallbackCand<'_>,
) -> (bool, bool, usize, i64, bool, bool, i64, &'b str, &'b str) {
    let onward_legs = c.alt.legs.len().saturating_sub(c.li);
    let has_space = c.route_label.contains(' ');
    // When two candidates share identical onward legs and effective arrival
    // (e.g. `S3 -> 7m -> ICE 1073 -> RE14a` vs `S2 -> 29m -> ICE 1073 -> RE14a`),
    // prefer forecast-backed candidates and then the lower expected arrival so
    // upstream miss mass from before `li` does not contaminate this fallback's
    // forecast via lexicographic `alt.id` tie-breaking.
    let (no_forecast, exp_arr_rank) = fallback_cand_exp_arr_rank(c.alt);
    (
        !c.viable,
        c.is_synth,
        onward_legs,
        c.eff_arr,
        !has_space,
        no_forecast,
        exp_arr_rank,
        c.route_label.as_str(),
        c.alt.id.as_str(),
    )
}

/// Two-pass deduplication for transfer and origin-cancel fallback candidates:
/// 1) `(eff_dep_whole_min, canonical_route_short_key)` collapses cross-feed aliases
///    (e.g. `"IC87"` vs `"IC 87"`) even when onward legs differ slightly.
/// 2) `(eff_dep_whole_min, eff_arr_whole_min)` collapses cross-label aliases at the
///    exact same departure and arrival minute (e.g. `"RE14a@929"` vs `"RE14b@929"`).
///
/// Returns candidates sorted ascending by `(eff_dep, eff_arr)`.
fn dedup_fallback_cands<'a>(
    cands: impl IntoIterator<Item = FallbackCand<'a>>,
) -> Vec<FallbackCand<'a>> {
    let mut by_route: HashMap<(i64, String), FallbackCand<'a>> = HashMap::new();
    for c in cands {
        let key = (c.eff_dep.div_euclid(60), c.route_key.clone());
        match by_route.get_mut(&key) {
            Some(existing) => {
                if fallback_cand_rank(&c) < fallback_cand_rank(existing) {
                    *existing = c;
                }
            }
            None => {
                by_route.insert(key, c);
            }
        }
    }
    let mut by_dep_arr: HashMap<(i64, i64), FallbackCand<'a>> =
        HashMap::with_capacity(by_route.len());
    for c in by_route.into_values() {
        let key = (c.eff_dep.div_euclid(60), c.eff_arr.div_euclid(60));
        match by_dep_arr.get_mut(&key) {
            Some(existing) => {
                if fallback_cand_rank(&c) < fallback_cand_rank(existing) {
                    *existing = c;
                }
            }
            None => {
                by_dep_arr.insert(key, c);
            }
        }
    }
    let mut out: Vec<FallbackCand<'a>> = by_dep_arr.into_values().collect();
    out.sort_by_key(|c| (c.eff_dep, c.eff_arr, c.is_synth));
    out
}

/// Returns `true` when `cluster_index` fallbacks miss near-term onward service
/// (empty, `< 3` options, earliest departs `> 45m` after missed train, or any
/// consecutive departure gap `> 65m`).
fn needs_timetable_fallback_supplement(next_eff_dep_sec: i64, pruned_dep_secs: &[i64]) -> bool {
    if pruned_dep_secs.len() < 3 {
        return true;
    }
    if let Some(&first_dep) = pruned_dep_secs.first()
        && first_dep > next_eff_dep_sec.saturating_add(HUB_FALLBACK_FIRST_GAP_SEC)
    {
        return true;
    }
    for w in pruned_dep_secs.windows(2) {
        if let (Some(&d0), Some(&d1)) = (w.first(), w.get(1))
            && d1.saturating_sub(d0) > HUB_FALLBACK_STEP_GAP_SEC
        {
            return true;
        }
    }
    false
}

/// Converts a timetable-discovered onward `CandidateItinerary` into a lightweight
/// `ResilientItinerary` with forecast/RT-backed `expected_duration_min` (anchored to
/// `dep_sched` to match `it_expected_final_arr_min`) and per-transfer catch probabilities.
fn candidate_to_fallback_itinerary<F: ForecastSource>(
    cand: &rtr_routing::CandidateItinerary,
    forecast: &F,
    hub_idx: rtr_timetable::ClusterIdx,
    seq: usize,
) -> Option<ResilientItinerary> {
    if cand.legs.is_empty() || cand.legs.iter().any(|l| l.rt_state.is_unavailable()) {
        return None;
    }
    let first = cand.legs.first()?;
    let last = cand.legs.last()?;
    let mut legs = Vec::with_capacity(cand.legs.len());
    let mut transfer_catch_probs = Vec::with_capacity(cand.legs.len().saturating_sub(1));
    let mut prob_runs = 1.0f64;
    let mut any_fc = false;
    let mut prev_leg_info: Option<(&rtr_routing::CandidateTransitLeg, Option<[f32; 15]>, bool)> =
        None;
    for l in &cand.legs {
        let fc = forecast.event_forecast(l.run_key.journey_uid(), l.alight_seq);
        let has_fc = fc.is_some();
        any_fc |= has_fc;
        let (p_cancel, p_gt5, p_gt15, exp_delay, pmf) = match fc {
            Some(f) => {
                let pc = finite_opt(Some(f.p_cancel)).unwrap_or(0.0).clamp(0.0, 1.0);
                prob_runs *= 1.0 - pc;
                (
                    Some(pc),
                    Some(finite_opt(Some(f.p_gt5)).unwrap_or(0.0).clamp(0.0, 1.0)),
                    Some(finite_opt(Some(f.p_gt15)).unwrap_or(0.0).clamp(0.0, 1.0)),
                    finite_opt(Some(f.expected_delay_min)),
                    Some(f.pmf15),
                )
            }
            None => (None, None, None, None, None),
        };
        if let Some((prev, prev_pmf, prev_has_fc)) = prev_leg_info {
            let walk_sec = if l.is_stay_seated_from_prev {
                0
            } else {
                i64::from(l.transfer_walk_before_sec)
            };
            let next_eff_dep = l.rt_dep.map_or(l.sched_dep.get(), RtEpoch::get);
            let prev_eff_arr = prev.rt_arr.map_or(prev.sched_arr.get(), RtEpoch::get);
            let catch = if l.is_stay_seated_from_prev {
                1.0
            } else if prev_has_fc && let Some(ref p) = prev_pmf {
                let slack_min =
                    ((next_eff_dep - prev.sched_arr.get() - walk_sec) as f64 / 60.0).floor() as i64;
                if slack_min < 0 {
                    0.0
                } else {
                    pmf_prob_in_range(p, 0, slack_min)
                }
            } else if next_eff_dep - prev_eff_arr >= walk_sec {
                1.0
            } else {
                0.0
            };
            transfer_catch_probs.push(catch.clamp(0.0, 1.0));
        }
        legs.push(rtr_routing::LegSummary {
            trip_idx: l.trip_idx,
            line_name: dedup_exact_doubled_prefix(&l.line_name),
            service_class: l.service_class.clone(),
            is_long_distance: l.is_long_distance,
            from_stop: l.board_stop.to_string(),
            to_stop: l.alight_stop.to_string(),
            from_name: l.board_stop_name.clone(),
            to_name: l.alight_stop_name.clone(),
            board_stop_idx: l.board_stop_idx,
            alight_stop_idx: l.alight_stop_idx,
            board_seq: l.board_seq,
            alight_seq: l.alight_seq,
            sched_dep: l.sched_dep,
            sched_arr: l.sched_arr,
            rt_dep: l.rt_dep,
            rt_arr: l.rt_arr,
            dep_delay_sec: l.dep_delay_sec,
            arr_delay_sec: l.arr_delay_sec,
            rt_state: l.rt_state,
            track_changed: l.track_changed,
            is_stay_seated_from_prev: l.is_stay_seated_from_prev,
            transfer_walk_before_sec: l.transfer_walk_before_sec,
            base_transfer_walk_before_sec: l.base_transfer_walk_before_sec,
            is_user_override: l.is_user_override,
            default_transfer_walk_before_sec: l.default_transfer_walk_before_sec,
            has_forecast: has_fc,
            p_cancel,
            p_delay_gt5: p_gt5,
            p_delay_gt15: p_gt15,
            expected_delay_min: exp_delay,
        });
        prev_leg_info = Some((l, pmf, has_fc));
    }
    let has_delayed_catch = cand.arr_sched.get() < cand.dep_sched.get()
        || cand.legs.windows(2).any(|w| match (w.first(), w.get(1)) {
            (Some(prev), Some(next)) => rtr_routing::is_delayed_earlier_catch_pair(
                prev.sched_arr,
                next.sched_dep,
                next.rt_dep,
                next.rt_state,
            ),
            _ => false,
        });
    let base_dep_sec = if has_delayed_catch {
        cand.dep_rt.map_or(cand.dep_sched.get(), RtEpoch::get)
    } else {
        cand.dep_sched.get()
    };
    let last_eff_arr = cand.arr_rt.map_or(cand.arr_sched.get(), RtEpoch::get);
    let last_fc = forecast.event_forecast(last.run_key.journey_uid(), last.alight_seq);
    let live_delay_floor_min = ((last_eff_arr - last.sched_arr.get()) as f64 / 60.0 - 1.0).max(0.0);
    let base_sched_dur_min = ((last.sched_arr.get() - base_dep_sec) as f64 / 60.0).max(0.0);
    let (
        exp_arr_sec,
        p10_duration_min,
        p50_duration_min,
        p80_duration_min,
        p90_duration_min,
        p95_duration_min,
        cvar90_duration_min,
        prob_fahrgastrechte_60m,
    ) = match last_fc {
        Some(f) => {
            let exp_d = finite_opt(Some(f.expected_delay_min)).unwrap_or(0.0);
            let exp_arr = (last.sched_arr.get() as f64 + exp_d.max(0.0) * 60.0)
                .max(last_eff_arr as f64 - 60.0);
            let pmf_p10 = {
                let total: f64 = f.pmf15.iter().map(|&p| f64::from(p).max(0.0)).sum();
                if total > 1e-9 {
                    let target = 0.10 * total;
                    let mut acc = 0.0;
                    let mut found = None;
                    for (&p, &(lo, hi)) in
                        f.pmf15.iter().zip(rtr_routing::DELAY_BIN_BOUNDS_MIN.iter())
                    {
                        let w = f64::from(p).max(0.0);
                        if acc + w >= target && w > 1e-12 {
                            let frac = ((target - acc) / w).clamp(0.0, 1.0);
                            found = Some(lo + frac * (hi - lo));
                            break;
                        }
                        acc += w;
                    }
                    found.unwrap_or(0.0)
                } else {
                    0.0
                }
            };
            let q_floor = live_delay_floor_min;
            let p10_d = pmf_p10.max(q_floor);
            let p50_d = finite_opt(Some(f.p50_delay_min))
                .unwrap_or(exp_d)
                .max(p10_d);
            let p80_d = finite_opt(Some(f.p80_delay_min))
                .unwrap_or(p50_d)
                .max(p50_d);
            let p90_d = finite_opt(Some(f.p90_delay_min))
                .unwrap_or(p80_d)
                .max(p80_d);
            let p95_d = finite_opt(Some(f.p95_delay_min))
                .unwrap_or(p90_d)
                .max(p90_d);
            let cvar90_d = finite_opt(Some(f.cvar90_delay_min))
                .unwrap_or(p95_d)
                .max(p90_d);
            let fgr60 = if q_floor >= 60.0 {
                1.0
            } else {
                pmf_prob_in_range(&f.pmf15, 60, i64::MAX).clamp(0.0, 1.0)
            };
            (
                exp_arr,
                Some((base_sched_dur_min + p10_d).max(0.0)),
                Some((base_sched_dur_min + p50_d).max(0.0)),
                Some((base_sched_dur_min + p80_d).max(0.0)),
                Some((base_sched_dur_min + p90_d).max(0.0)),
                Some((base_sched_dur_min + p95_d).max(0.0)),
                Some((base_sched_dur_min + cvar90_d).max(0.0)),
                Some(fgr60),
            )
        }
        None => (
            last_eff_arr as f64,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ),
    };
    let expected_duration_min = ((exp_arr_sec - base_dep_sec as f64) / 60.0).max(0.0);
    let catch_prod = transfer_catch_probs
        .iter()
        .fold(1.0f64, |acc, &p| acc * p.clamp(0.0, 1.0));
    let prob_on_plan = (prob_runs * catch_prod).clamp(0.0, 1.0);
    Some(ResilientItinerary {
        id: format!("fb_{}_{}_{}", hub_idx.0, seq, first.trip_idx),
        dep_sched: cand.dep_sched,
        arr_sched: cand.arr_sched,
        dep_rt: cand.dep_rt,
        arr_rt: cand.arr_rt,
        dep_min: cand.dep_sched.get().div_euclid(60),
        arr_min: cand.arr_sched.get().div_euclid(60),
        scheduled_duration_min: ((cand.arr_sched.get() - cand.dep_sched.get()) as f64 / 60.0)
            .max(0.0),
        origin_access_sec: cand.origin_access_sec,
        dest_access_sec: cand.dest_access_sec,
        transfers: cand.transfers,
        transit_keys: cand.transit_keys.clone(),
        legs,
        from_static_pass: cand.from_static_pass,
        metrics: rtr_routing::ItineraryMetrics {
            has_forecast: any_fc,
            expected_duration_min: Some(expected_duration_min),
            p10_duration_min,
            p50_duration_min,
            p80_duration_min,
            p90_duration_min,
            p95_duration_min,
            cvar90_duration_min,
            prob_fahrgastrechte_60m,
            prob_no_missed_transfer: Some(prob_on_plan),
            prob_origin_cancel: first
                .run_key
                .journey_uid()
                .as_str()
                .is_empty()
                .then_some(0.0)
                .or_else(|| {
                    forecast
                        .event_forecast(first.run_key.journey_uid(), first.alight_seq)
                        .and_then(|f| finite_opt(Some(f.p_cancel)))
                }),
            transfer_catch_probs,
            ..rtr_routing::ItineraryMetrics::default()
        },
        risk_upper_bound: cand.risk_upper_bound,
    })
}

/// Groups sorted `(dep_sec, gap_score)` requests at a single transfer hub into
/// compact non-starving query windows `(win_min, win_max, max_gap_sec)` each
/// spanning at most `HUB_FALLBACK_MAX_SPAN_SEC` so late-day transfers (e.g.
/// `18:01` / `20:00` after a morning transfer) are never truncated off.
fn pack_hub_fallback_windows(deps_and_gaps: &[(i64, i64)]) -> Vec<(i64, i64, i64)> {
    if deps_and_gaps.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<(i64, i64)> = deps_and_gaps.to_vec();
    sorted.sort_unstable_by_key(|&(dep, _)| dep);
    let mut windows: Vec<(i64, i64, i64)> = Vec::new();
    let max_group_dep_span = HUB_FALLBACK_MAX_SPAN_SEC.saturating_sub(HUB_FALLBACK_WINDOW_SEC);
    for (dep, gap) in sorted {
        let win_min = dep.saturating_sub(HUB_FALLBACK_LOOKBACK_SEC);
        let win_max = dep.saturating_add(HUB_FALLBACK_WINDOW_SEC);
        match windows.last_mut() {
            Some(cur)
                if dep.saturating_sub(cur.0.saturating_add(HUB_FALLBACK_LOOKBACK_SEC))
                    <= max_group_dep_span =>
            {
                cur.1 = cur
                    .1
                    .max(win_max)
                    .min(cur.0.saturating_add(HUB_FALLBACK_MAX_SPAN_SEC));
                cur.2 = cur.2.max(gap);
            }
            _ => {
                windows.push((win_min, win_max, gap));
            }
        }
    }
    windows
}

/// Discovers supplemental timetable-backed onward itineraries for transfer hubs
/// where the 40-capped origin `route.itineraries` slice leaves empty slots or big gaps.
/// Reuses the precomputed destination `corridor` and caps unique hub sub-queries to
/// [`MAX_HUB_FALLBACK_QUERIES`] for bounded latency.
#[allow(clippy::too_many_arguments)]
fn collect_timetable_hub_fallbacks<T: rtr_routing::TimetableView + Sync, F: ForecastSource>(
    tt: &Timetable,
    overlay: Option<&RtOverlay>,
    view: &T,
    forecast: &F,
    req: &QueryRequest,
    raptor_cfg: &rtr_routing::RaptorConfig,
    corridor: Option<&rtr_routing::BackwardCorridorBound>,
    route: &RouteResponse,
    keep_id: Option<&str>,
    _pool: Option<&rtr_routing::RoutingPool>,
) -> HubFallbackMap {
    let cluster_index = build_cluster_index(tt, route);
    // Track `(cluster_id, Vec<(dep_sec, gap_score)>)` per needing hub.
    let mut needs: HashMap<rtr_timetable::ClusterIdx, (ClusterId, Vec<(i64, i64)>)> =
        HashMap::new();
    for it in &route.itineraries {
        if let Some(kid) = keep_id
            && it.id != kid
        {
            continue;
        }
        if it.legs.len() < 2 || it.legs.iter().any(|l| l.rt_state.is_unavailable()) {
            continue;
        }
        for pair in it.legs.windows(2) {
            let (Some(prev), Some(next)) = (pair.first(), pair.get(1)) else {
                continue;
            };
            let Some(t_cluster) = tt
                .cluster_of(rtr_timetable::StopIdx(next.board_stop_idx))
                .or_else(|| tt.cluster_of(rtr_timetable::StopIdx(prev.alight_stop_idx)))
            else {
                continue;
            };
            let Some(t_cl_id) = tt.cluster(t_cluster).map(|c| c.id.clone()) else {
                continue;
            };
            if t_cl_id == req.destination {
                continue;
            }
            let next_eff_dep_sec = next.rt_dep.map_or(next.sched_dep.get(), RtEpoch::get);
            let next_eff_dep_whole_min = next_eff_dep_sec.div_euclid(60);
            let it_eff_arr_whole_min = it
                .arr_rt
                .map_or(it.arr_sched.get(), RtEpoch::get)
                .div_euclid(60);
            let missed_route_short = effective_train_label(
                tt,
                overlay,
                TripIdx(next.trip_idx),
                &next.line_name,
                &next.service_class,
                next.is_long_distance,
            );
            let missed_route_key = canonical_route_short_key(&missed_route_short);
            let mut existing_cands = Vec::new();
            if let Some(sorted_legs) = cluster_index.get(&t_cluster) {
                let start = sorted_legs.partition_point(|&(dep, _, _, _)| dep <= next_eff_dep_sec);
                for &(al_eff_dep, trip_idx, alt_idx, li) in sorted_legs.iter().skip(start) {
                    if trip_idx == next.trip_idx {
                        continue;
                    }
                    let Some(alt) = route.itineraries.get(alt_idx) else {
                        continue;
                    };
                    if alt.id == it.id {
                        continue;
                    }
                    let Some(al) = alt.legs.get(li) else {
                        continue;
                    };
                    let al_label = effective_train_label(
                        tt,
                        overlay,
                        TripIdx(al.trip_idx),
                        &al.line_name,
                        &al.service_class,
                        al.is_long_distance,
                    );
                    let al_key = canonical_route_short_key(&al_label);
                    let al_dep_whole_min = al_eff_dep.div_euclid(60);
                    let eff_arr = alt.arr_rt.map_or(alt.arr_sched.get(), RtEpoch::get);
                    let al_arr_whole_min = eff_arr.div_euclid(60);
                    if al_dep_whole_min == next_eff_dep_whole_min
                        && (al_key == missed_route_key || al_arr_whole_min == it_eff_arr_whole_min)
                    {
                        continue;
                    }
                    existing_cands.push(FallbackCand {
                        eff_dep: al_eff_dep,
                        eff_arr,
                        li,
                        alt,
                        is_synth: false,
                        route_key: al_key,
                        route_label: al_label,
                        viable: onward_catch_prob(alt, li) >= 0.05,
                    });
                }
            }
            existing_cands.retain(|c| !fallback_has_broken_live_transfer(c.alt, c.li));
            let deduped = dedup_fallback_cands(existing_cands);
            let keep_idxs = prune_fallback_cand_indices(&deduped);
            let pruned_deps: Vec<i64> = keep_idxs
                .into_iter()
                .filter_map(|i| deduped.get(i).map(|c| c.eff_dep))
                .collect();
            if !needs_timetable_fallback_supplement(next_eff_dep_sec, &pruned_deps) {
                continue;
            }
            let gap_score = match pruned_deps.first() {
                None => i64::MAX / 2,
                Some(&first_dep) => {
                    let mut best = first_dep.saturating_sub(next_eff_dep_sec);
                    for w in pruned_deps.windows(2) {
                        if let (Some(&d0), Some(&d1)) = (w.first(), w.get(1)) {
                            best = best.max(d1.saturating_sub(d0));
                        }
                    }
                    best
                }
            };
            needs
                .entry(t_cluster)
                .and_modify(|entry| {
                    entry.1.push((next_eff_dep_sec, gap_score));
                })
                .or_insert_with(|| (t_cl_id, vec![(next_eff_dep_sec, gap_score)]));
        }
    }
    if needs.is_empty() {
        return HubFallbackMap::new();
    }
    let mut ranked: Vec<(rtr_timetable::ClusterIdx, ClusterId, i64, i64, i64, usize)> = Vec::new();
    for (idx, (cid, items)) in needs {
        let hits = items.len();
        for (win_min, win_max, gap) in pack_hub_fallback_windows(&items) {
            ranked.push((idx, cid.clone(), win_min, win_max, gap, hits));
        }
    }
    ranked.sort_by_key(|&(idx, _, win_min, _, gap, hits)| {
        (
            std::cmp::Reverse(hits >= 2),
            std::cmp::Reverse(gap),
            win_min,
            idx.0,
        )
    });
    // Single reverse suffix recourse sweep covers all needing hub windows without
    // the old 12-query truncation cliff or nested rayon forward RAPTOR contention.
    const MAX_SUFFIX_RECOURSE_WINDOWS: usize = 64;
    ranked.truncate(MAX_SUFFIX_RECOURSE_WINDOWS);

    let suffix_cfg = rtr_routing::SuffixRecourseConfig {
        max_transfers: req.max_transfers.min(1),
        max_transfer_wait_sec: raptor_cfg
            .max_transfer_wait_sec
            .map_or(HUB_FALLBACK_MAX_TRANSFER_WAIT_SEC, |w| {
                w.min(HUB_FALLBACK_MAX_TRANSFER_WAIT_SEC)
            }),
        max_frontier_per_stop: HUB_FALLBACK_MAX_LABELS_PER_BAG,
        max_cands_per_hub: HUB_FALLBACK_MAX_CANDS_PER_HUB,
        mode: req.mode,
        walk_pace: req.walk_pace,
    };
    let windows: Vec<rtr_routing::HubRecourseWindow> = ranked
        .iter()
        .map(
            |(_, hub_id, win_min, win_max, _, _)| rtr_routing::HubRecourseWindow {
                hub_cluster: hub_id.clone(),
                win_min_sec: *win_min,
                win_max_sec: (*win_max).max(*win_min),
            },
        )
        .collect();
    let mut batch_cands = rtr_routing::compute_hub_suffix_recourse(
        view,
        &req.destination,
        &windows,
        &suffix_cfg,
        corridor,
    );
    // Escalate to 2-transfer suffix recourse only for hub windows that had no
    // direct or 1-transfer backup, avoiding Germany-wide Round-2 fan-out on
    // busy hubs like Frankfurt/Mannheim/Berlin/Hamburg.
    if req.max_transfers >= 2 {
        let missing_indices: Vec<usize> = batch_cands
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.is_empty().then_some(i))
            .collect();
        if !missing_indices.is_empty() {
            let retry_windows: Vec<rtr_routing::HubRecourseWindow> = missing_indices
                .iter()
                .filter_map(|&i| windows.get(i).cloned())
                .collect();
            let mut retry_cfg = suffix_cfg;
            retry_cfg.max_transfers = 2;
            let retry_cands = rtr_routing::compute_hub_suffix_recourse(
                view,
                &req.destination,
                &retry_windows,
                &retry_cfg,
                corridor,
            );
            for (orig_i, cands) in missing_indices.into_iter().zip(retry_cands) {
                if let Some(slot) = batch_cands.get_mut(orig_i) {
                    *slot = cands;
                }
            }
        }
    }

    let mut out = HubFallbackMap::new();
    for (win_idx, ((hub_idx, _, _, _, _, _), cands)) in
        ranked.into_iter().zip(batch_cands).enumerate()
    {
        let mut synth: Vec<ResilientItinerary> = Vec::with_capacity(cands.len());
        let mut seen_dep_arr: HashMap<(i64, i64), usize> = HashMap::new();
        for (seq, cand) in cands.iter().enumerate() {
            let unique_seq = win_idx.saturating_mul(10_000).saturating_add(seq);
            let Some(it) = candidate_to_fallback_itinerary(cand, forecast, hub_idx, unique_seq)
            else {
                continue;
            };
            let dep_m = it
                .dep_rt
                .map_or(it.dep_sched.get(), RtEpoch::get)
                .div_euclid(60);
            let arr_m = it
                .arr_rt
                .map_or(it.arr_sched.get(), RtEpoch::get)
                .div_euclid(60);
            match seen_dep_arr.get(&(dep_m, arr_m)).copied() {
                Some(idx) => {
                    let replace = synth.get(idx).is_some_and(|ex| {
                        let new_viable = onward_catch_prob(&it, 0) >= 0.05;
                        let ex_viable = onward_catch_prob(ex, 0) >= 0.05;
                        (!new_viable, it.legs.len(), it.id.as_str())
                            < (!ex_viable, ex.legs.len(), ex.id.as_str())
                    });
                    if replace && let Some(slot) = synth.get_mut(idx) {
                        *slot = it;
                    }
                }
                None => {
                    seen_dep_arr.insert((dep_m, arr_m), synth.len());
                    synth.push(it);
                }
            }
        }
        if synth.is_empty() {
            continue;
        }
        synth.sort_by_key(|it| {
            let d = it.dep_rt.map_or(it.dep_sched.get(), RtEpoch::get);
            let a = it.arr_rt.map_or(it.arr_sched.get(), RtEpoch::get);
            (d, a)
        });
        synth.truncate(HUB_FALLBACK_MAX_CANDS_PER_HUB);
        let merged = out.entry(hub_idx).or_default();
        let mut merged_seen: HashSet<(i64, i64)> = merged
            .iter()
            .map(|it| {
                (
                    it.dep_rt
                        .map_or(it.dep_sched.get(), RtEpoch::get)
                        .div_euclid(60),
                    it.arr_rt
                        .map_or(it.arr_sched.get(), RtEpoch::get)
                        .div_euclid(60),
                )
            })
            .collect();
        for it in synth {
            let key = (
                it.dep_rt
                    .map_or(it.dep_sched.get(), RtEpoch::get)
                    .div_euclid(60),
                it.arr_rt
                    .map_or(it.arr_sched.get(), RtEpoch::get)
                    .div_euclid(60),
            );
            if merged_seen.insert(key) {
                merged.push(it);
            }
        }
        merged.sort_by_key(|it| {
            let d = it.dep_rt.map_or(it.dep_sched.get(), RtEpoch::get);
            let a = it.arr_rt.map_or(it.arr_sched.get(), RtEpoch::get);
            (d, a)
        });
    }
    out
}

/// Drops strictly arrival-dominated fallback options before `truncate(3)`.
///
/// Expects `items` sorted ascending by effective departure (`(eff_dep, eff_arr)`),
/// where each tuple is `(eff_dep_min, eff_arr_min, viable)`. Walking backwards from
/// latest departure to earliest, an earlier option is pruned **only** when its
/// arrival is strictly later (`>`) than the best arrival seen among *viable*
/// later-departing options:
/// - Prunes `ICE 43` (08:37->11:46) & `ECE 85` (08:46->11:46) behind `ICE 47` (08:56->11:10).
/// - Prunes `IC 87` (11:14->12:46) behind `MEX14` (11:29->12:10).
/// - Preserves same-wave arrivals (`ICE 47` 08:56->11:10 AND `ICE 42` 09:33->11:10).
/// - Never lets a doomed/likely-canceled later option prune a viable earlier option.
fn prune_dominated_fallback_indices(items: &[(i64, i64, bool)]) -> Vec<usize> {
    let mut keep = vec![false; items.len()];
    let mut best_viable_later_arr: Option<i64> = None;
    for (idx, &(_, arr, viable)) in items.iter().enumerate().rev() {
        let dominated = best_viable_later_arr.is_some_and(|best| arr > best);
        if !dominated {
            if let Some(slot) = keep.get_mut(idx) {
                *slot = true;
            }
            if viable {
                best_viable_later_arr = Some(best_viable_later_arr.map_or(arr, |b| b.min(arr)));
            }
        }
    }
    keep.into_iter()
        .enumerate()
        .filter_map(|(i, k)| k.then_some(i))
        .collect()
}

fn has_onward_transfer_forecast(alt: &ResilientItinerary, li: usize) -> bool {
    let n = alt.legs.len();
    if n.saturating_sub(li) <= 1 {
        return true;
    }
    alt.metrics.has_forecast
        && alt.metrics.transfer_catch_probs.len() >= n.saturating_sub(1)
        && alt
            .legs
            .iter()
            .skip(li)
            .take(n.saturating_sub(li + 1))
            .all(|l| l.has_forecast)
}

fn first_leg_cancel_prob(alt: &ResilientItinerary, li: usize) -> f64 {
    alt.legs
        .get(li)
        .filter(|l| l.has_forecast)
        .and_then(|l| finite_opt(l.p_cancel))
        .unwrap_or(0.0)
        .clamp(0.0, 1.0)
}

/// Runs strict arrival dominance via [`prune_dominated_fallback_indices`] and
/// additionally drops any earlier-departing fallback that boards the exact same
/// final physical trip (`last().trip_idx`) as a viable later-departing option
/// arriving no later with either fewer legs (e.g. direct `ECE 88` at Buchloe
/// beating `RE72 -> Memmingen -> ECE 88`) or equal legs, forecast-backed onward
/// transfers (never letting an unforecasted default `1.0` drop a forecasted
/// option), non-worse feeder cancel probability, and `>=` onward catch
/// probability (e.g. `RB74 -> Buchloe -> ECE 88` beating
/// `RE70 -> München Hbf -> ECE 88`).
fn prune_fallback_cand_indices(deduped: &[FallbackCand<'_>]) -> Vec<usize> {
    let prune_keys: Vec<(i64, i64, bool)> = deduped
        .iter()
        .map(|c| (c.eff_dep.div_euclid(60), c.eff_arr.div_euclid(60), c.viable))
        .collect();
    let keep = prune_dominated_fallback_indices(&prune_keys);
    let metas: Vec<(Option<u32>, usize, f64, bool, f64)> = keep
        .iter()
        .map(|&i| match deduped.get(i) {
            Some(c) => (
                c.alt.legs.last().map(|l| l.trip_idx),
                c.alt.legs.len().saturating_sub(c.li),
                onward_catch_prob(c.alt, c.li),
                has_onward_transfer_forecast(c.alt, c.li),
                first_leg_cancel_prob(c.alt, c.li),
            ),
            None => (None, usize::MAX, 0.0, false, 1.0),
        })
        .collect();
    keep.iter()
        .enumerate()
        .filter_map(|(pos, &idx)| {
            let (Some(a), Some(&(Some(a_final), a_legs, a_cp, _a_fc, a_canc))) =
                (deduped.get(idx), metas.get(pos))
            else {
                return Some(idx);
            };
            let a_arr_m = a.eff_arr.div_euclid(60);
            let dominated_same_trip = keep.iter().enumerate().any(|(bpos, &bidx)| {
                if bpos == pos {
                    return false;
                }
                let (Some(b), Some(&(Some(b_final), b_legs, b_cp, b_fc, b_canc))) =
                    (deduped.get(bidx), metas.get(bpos))
                else {
                    return false;
                };
                b.viable
                    && b_final == a_final
                    && b.eff_dep > a.eff_dep
                    && b.eff_arr.div_euclid(60) <= a_arr_m
                    && (b_legs < a_legs
                        || (b_legs == a_legs
                            && b_fc
                            && b_canc <= a_canc + 0.05
                            && b_cp + 1e-6 >= a_cp))
            });
            (!dominated_same_trip).then_some(idx)
        })
        .collect()
}

/// Maximum internal layover (seconds) allowed inside an onward fallback chain
/// before it is considered an absurd overnight detour when normal backups exist.
const MAX_FALLBACK_INTERNAL_WAIT_SEC: i64 = 180 * 60;

fn fallback_max_internal_wait_sec(alt: &ResilientItinerary, li: usize) -> i64 {
    let mut max_wait = 0i64;
    let mut prev_arr: Option<i64> = None;
    for leg in alt.legs.iter().skip(li) {
        if let Some(pa) = prev_arr {
            let next_dep = leg.rt_dep.map_or(leg.sched_dep.get(), RtEpoch::get);
            max_wait = max_wait.max(next_dep.saturating_sub(pa));
        }
        prev_arr = Some(leg.rt_arr.map_or(leg.sched_arr.get(), RtEpoch::get));
    }
    max_wait
}

/// Returns `true` when an onward fallback chain contains an internal transfer
/// that is already infeasible under live RT times (e.g. a static-pass candidate
/// like `ICE 691 (+61m) -> RE14b` with effective wait `-43m`).
fn fallback_has_broken_live_transfer(alt: &ResilientItinerary, li: usize) -> bool {
    let mut prev_eff_arr: Option<i64> = None;
    for leg in alt.legs.iter().skip(li) {
        if let Some(pa) = prev_eff_arr {
            let next_eff_dep = leg.rt_dep.map_or(leg.sched_dep.get(), RtEpoch::get);
            if next_eff_dep < pa {
                return true;
            }
        }
        prev_eff_arr = Some(leg.rt_arr.map_or(leg.sched_arr.get(), RtEpoch::get));
    }
    false
}

/// Returns `true` when an onward fallback chain starts on a *different* trip
/// than `prev_trip_idx` and later transfers *back* onto `prev_trip_idx` (e.g.
/// leaving `ICE 28` at Berlin Südkreuz for `ICE 12` to Erfurt only to re-board
/// the exact same `ICE 28`). Direct stay-on-board fallbacks where the first leg
/// IS `prev_trip_idx` return `false`.
fn fallback_reboards_incoming_trip(
    alt: &ResilientItinerary,
    li: usize,
    prev_trip_idx: u32,
) -> bool {
    alt.legs
        .get(li)
        .is_some_and(|first| first.trip_idx != prev_trip_idx)
        && alt
            .legs
            .iter()
            .skip(li.saturating_add(1))
            .any(|lg| lg.trip_idx == prev_trip_idx)
}

/// Returns `true` when an onward fallback chain starting at `alt.legs[li]`
/// loops back to the itinerary's `origin_cluster` (after transferring away from
/// it), returns to the transfer hub `t_cluster` itself (including intermediate
/// stops, e.g. `Fulda -> Frankfurt Süd -> ICE 672 -> Fulda -> Hannover` or
/// `Kassel -> Frankfurt West -> NJ 60470 -> Kassel -> Hannover`), or contains an
/// internal self-loop across legs (e.g.
/// `Würzburg -> Hanau -> Frankfurt Süd -> Hanau -> Hannover`).
fn fallback_revisits_origin_or_transfer_cluster(
    tt: &Timetable,
    alt: &ResilientItinerary,
    li: usize,
    origin_cluster: Option<rtr_timetable::ClusterIdx>,
    t_cluster: rtr_timetable::ClusterIdx,
) -> bool {
    let dest_cluster = alt
        .legs
        .last()
        .and_then(|l| tt.cluster_of(rtr_timetable::StopIdx(l.alight_stop_idx)));
    let check_origin = origin_cluster.filter(|&oc| oc != t_cluster && Some(oc) != dest_cluster);
    let mut prior_clusters: HashSet<rtr_timetable::ClusterIdx> = HashSet::new();
    let mut prev_alight_cl: Option<rtr_timetable::ClusterIdx> = None;

    for (offset, lg) in alt.legs.iter().skip(li).enumerate() {
        let board_cl = tt.cluster_of(rtr_timetable::StopIdx(lg.board_stop_idx));
        let alight_cl = tt.cluster_of(rtr_timetable::StopIdx(lg.alight_stop_idx));
        if alight_cl == Some(t_cluster) || (check_origin.is_some() && alight_cl == check_origin) {
            return true;
        }
        if offset > 0
            && (board_cl == Some(t_cluster) || (check_origin.is_some() && board_cl == check_origin))
        {
            return true;
        }

        // Collect the ordered cluster sequence traversed by this leg (using
        // intermediate stop_times when available, else endpoints only).
        let tidx = rtr_timetable::TripIdx(lg.trip_idx);
        let stops = tt.stops_of_trip(tidx);
        let times = tt.stop_times_of_trip(tidx);
        let mut leg_clusters: Vec<rtr_timetable::ClusterIdx> = Vec::new();
        for (&sidx, st) in stops.iter().zip(times.iter()) {
            if st.seq >= lg.board_seq
                && st.seq <= lg.alight_seq
                && let Some(cl) = tt.cluster_of(sidx)
                && leg_clusters.last() != Some(&cl)
            {
                leg_clusters.push(cl);
            }
        }
        // Only trust trip stop_times when their endpoints actually match this
        // leg's board/alight clusters; otherwise fall back to leg endpoints.
        let stops_match =
            leg_clusters.first().copied() == board_cl && leg_clusters.last().copied() == alight_cl;
        if !stops_match || leg_clusters.is_empty() {
            leg_clusters.clear();
            if let Some(bc) = board_cl {
                leg_clusters.push(bc);
            }
            if let Some(ac) = alight_cl
                && leg_clusters.last() != Some(&ac)
            {
                leg_clusters.push(ac);
            }
        }

        // Check every stop after leaving the initial boarding cluster of this leg
        // (and after the transfer hub on offset > 0) against `t_cluster`,
        // `check_origin`, and earlier legs' clusters.
        let mut left_board = false;
        let first_cl = leg_clusters.first().copied();
        for &cl in &leg_clusters {
            if Some(cl) != first_cl {
                left_board = true;
            }
            if offset == 0 && !left_board {
                continue;
            }
            if cl == t_cluster || check_origin == Some(cl) {
                return true;
            }
            if offset > 0 {
                // Allow transferring within `prev_alight_cl` / `first_cl` right
                // at the boundary, but reject revisiting any earlier cluster.
                let is_boundary = !left_board && prev_alight_cl == Some(cl);
                if !is_boundary && prior_clusters.contains(&cl) {
                    return true;
                }
            }
        }
        // Record clusters visited strictly before this leg's final alight cluster
        // (and include the alight cluster too for subsequent legs after leaving it).
        for cl in leg_clusters {
            prior_clusters.insert(cl);
        }
        prev_alight_cl = alight_cl;
    }
    false
}

#[inline]
fn credited_dep_min_for_leg(al: &rtr_routing::LegSummary, day_anchor: i64) -> f64 {
    match al.dep_delay_sec {
        Some(s) => {
            (al.sched_dep.get() - day_anchor) as f64 / 60.0
                + rtr_routing::credited_live_dep_delay_min((f64::from(s) / 60.0).round() as i32)
        }
        None => (al.rt_dep.map_or(al.sched_dep.get(), RtEpoch::get) - day_anchor) as f64 / 60.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_transfer_fallbacks(
    tt: &Timetable,
    overlay: Option<&RtOverlay>,
    route: &RouteResponse,
    cluster_index: &ClusterLegIndex,
    hub_fallbacks: Option<&HubFallbackMap>,
    it: &ResilientItinerary,
    prev: &rtr_routing::LegSummary,
    next: &rtr_routing::LegSummary,
    prev_pmf15: &[f32],
    prev_has_fc: bool,
    min_transfer_min: i64,
    max_catch_delay_min: i64,
    day_anchor: i64,
    catch_prob_here: Option<f64>,
    reach_prob: f64,
) -> Vec<FallbackOptionApiView> {
    let transfer_cluster = tt
        .cluster_of(rtr_timetable::StopIdx(next.board_stop_idx))
        .or_else(|| tt.cluster_of(rtr_timetable::StopIdx(prev.alight_stop_idx)));
    let Some(t_cluster) = transfer_cluster else {
        return Vec::new();
    };
    let synth_slice = hub_fallbacks
        .and_then(|m| m.get(&t_cluster))
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let sorted_legs = cluster_index.get(&t_cluster);
    if sorted_legs.is_none() && synth_slice.is_empty() {
        return Vec::new();
    }
    let next_eff_dep_sec = next.rt_dep.map_or(next.sched_dep.get(), RtEpoch::get);
    let next_eff_dep_whole_min = next_eff_dep_sec.div_euclid(60);
    let it_eff_arr_whole_min = it
        .arr_rt
        .map_or(it.arr_sched.get(), RtEpoch::get)
        .div_euclid(60);
    let missed_route_short = effective_train_label(
        tt,
        overlay,
        TripIdx(next.trip_idx),
        &next.line_name,
        &next.service_class,
        next.is_long_distance,
    );
    let missed_route_key = canonical_route_short_key(&missed_route_short);
    let mut raw_cands: Vec<FallbackCand<'_>> = Vec::new();
    if let Some(legs) = sorted_legs {
        let start = legs.partition_point(|&(dep, _, _, _)| dep <= next_eff_dep_sec);
        for &(al_eff_dep, trip_idx, alt_idx, li) in legs.iter().skip(start) {
            if trip_idx == next.trip_idx {
                continue;
            }
            let Some(alt) = route.itineraries.get(alt_idx) else {
                continue;
            };
            if alt.id == it.id {
                continue;
            }
            let Some(al) = alt.legs.get(li) else {
                continue;
            };
            let al_label = effective_train_label(
                tt,
                overlay,
                TripIdx(al.trip_idx),
                &al.line_name,
                &al.service_class,
                al.is_long_distance,
            );
            let al_key = canonical_route_short_key(&al_label);
            let al_dep_whole_min = al_eff_dep.div_euclid(60);
            let eff_arr = alt.arr_rt.map_or(alt.arr_sched.get(), RtEpoch::get);
            let al_arr_whole_min = eff_arr.div_euclid(60);
            // Never offer a cross-feed or cross-label alias of the missed train for itself.
            if al_dep_whole_min == next_eff_dep_whole_min
                && (al_key == missed_route_key || al_arr_whole_min == it_eff_arr_whole_min)
            {
                continue;
            }
            raw_cands.push(FallbackCand {
                eff_dep: al_eff_dep,
                eff_arr,
                li,
                alt,
                is_synth: false,
                route_key: al_key,
                route_label: al_label,
                viable: onward_catch_prob(alt, li) >= 0.05,
            });
        }
    }
    for alt in synth_slice {
        let Some(al) = alt.legs.first() else {
            continue;
        };
        if al.trip_idx == next.trip_idx {
            continue;
        }
        let al_eff_dep = al.rt_dep.map_or(al.sched_dep.get(), RtEpoch::get);
        if al_eff_dep <= next_eff_dep_sec {
            continue;
        }
        let al_label = effective_train_label(
            tt,
            overlay,
            TripIdx(al.trip_idx),
            &al.line_name,
            &al.service_class,
            al.is_long_distance,
        );
        let al_key = canonical_route_short_key(&al_label);
        let al_dep_whole_min = al_eff_dep.div_euclid(60);
        let eff_arr = alt.arr_rt.map_or(alt.arr_sched.get(), RtEpoch::get);
        let al_arr_whole_min = eff_arr.div_euclid(60);
        if al_dep_whole_min == next_eff_dep_whole_min
            && (al_key == missed_route_key || al_arr_whole_min == it_eff_arr_whole_min)
        {
            continue;
        }
        raw_cands.push(FallbackCand {
            eff_dep: al_eff_dep,
            eff_arr,
            li: 0,
            alt,
            is_synth: true,
            route_key: al_key,
            route_label: al_label,
            viable: onward_catch_prob(alt, 0) >= 0.05,
        });
    }
    // Unconditionally drop chains with a physically impossible negative live
    // inter-leg transfer (e.g. static-pass `ICE 691 (+61m) -> RE14b` = `-43m`)
    // *before* dedup so they never evict a viable sibling or receive probability mass.
    raw_cands.retain(|c| !fallback_has_broken_live_transfer(c.alt, c.li));
    let prev_eff_arr_min =
        (prev.rt_arr.map_or(prev.sched_arr.get(), RtEpoch::get) - day_anchor).div_euclid(60);
    let first_miss_cursor = (max_catch_delay_min + 1).max(0);
    // Drop fallback legs whose credited departure (same haircut as primary
    // Monte Carlo in `meat.rs`) is already unreachable once the primary leg
    // arrives live: delayed legs must satisfy `reach >= first_miss_cursor`,
    // while on-time/early legs must still be reachable at
    // `prev_eff_arr_min + min_transfer_min` (`reach >= 0`) so already-missed
    // live transfers (e.g. ICE 9591 +31m at Südkreuz) never dump 100% miss
    // mass onto earlier-departing RE/FEX trains.
    raw_cands.retain(|c| {
        let Some(al) = c.alt.legs.get(c.li) else {
            return false;
        };
        let reach = (credited_dep_min_for_leg(al, day_anchor).floor() as i64)
            - min_transfer_min
            - prev_eff_arr_min;
        if al.dep_delay_sec.is_some_and(|s| s > 0) {
            reach >= first_miss_cursor
        } else {
            reach >= 0
        }
    });
    let mut deduped = dedup_fallback_cands(raw_cands);
    let origin_cluster = it
        .legs
        .first()
        .and_then(|f| tt.cluster_of(rtr_timetable::StopIdx(f.board_stop_idx)));
    let has_non_loop = deduped.iter().any(|c| {
        !fallback_revisits_origin_or_transfer_cluster(tt, c.alt, c.li, origin_cluster, t_cluster)
    });
    if has_non_loop {
        deduped.retain(|c| {
            !fallback_revisits_origin_or_transfer_cluster(
                tt,
                c.alt,
                c.li,
                origin_cluster,
                t_cluster,
            )
        });
    }
    let has_non_reboard = deduped
        .iter()
        .any(|c| !fallback_reboards_incoming_trip(c.alt, c.li, prev.trip_idx));
    if has_non_reboard {
        deduped.retain(|c| !fallback_reboards_incoming_trip(c.alt, c.li, prev.trip_idx));
    }
    // Never pick an absurd overnight layover (e.g. 560m Basel layover via Halle(Saale))
    // as a fallback when reasonable onward connections exist.
    let has_reasonable_wait = deduped
        .iter()
        .any(|c| fallback_max_internal_wait_sec(c.alt, c.li) <= MAX_FALLBACK_INTERNAL_WAIT_SEC);
    if has_reasonable_wait {
        deduped.retain(|c| {
            fallback_max_internal_wait_sec(c.alt, c.li) <= MAX_FALLBACK_INTERNAL_WAIT_SEC
        });
    }
    let keep_idxs = prune_fallback_cand_indices(&deduped);
    let mut cands: Vec<(usize, &ResilientItinerary, bool)> = keep_idxs
        .into_iter()
        .filter_map(|i| deduped.get(i).map(|c| (c.li, c.alt, c.is_synth)))
        .collect();
    cands.truncate(3);
    // Keep trigger windows monotonic in credited departure order even when a delayed
    // train's raw `rt_dep` sits after an on-time train in `[credited_dep, rt_dep)`.
    cands.sort_by(|&(li_a, alt_a, _), &(li_b, alt_b, _)| {
        let ca = alt_a
            .legs
            .get(li_a)
            .map_or(f64::INFINITY, |al| credited_dep_min_for_leg(al, day_anchor));
        let cb = alt_b
            .legs
            .get(li_b)
            .map_or(f64::INFINITY, |al| credited_dep_min_for_leg(al, day_anchor));
        ca.total_cmp(&cb)
    });

    let next_sched_dep_min = (next.sched_dep.get() - day_anchor).div_euclid(60);
    let next_eff_dep_min = (next_eff_dep_sec - day_anchor) as f64 / 60.0;
    let plan_arr_min = plan_arrival_min(it, day_anchor);
    let plan_sched_arr_min = if it.has_delayed_earlier_catch() {
        plan_arr_min.round() as i64
    } else {
        (it.arr_sched.get() - day_anchor).div_euclid(60)
    };

    let mut out = Vec::with_capacity(cands.len());
    let mut cursor_min = first_miss_cursor;
    for (fi, (li, alt, is_synth)) in cands.iter().enumerate() {
        let Some(al) = alt.legs.get(*li) else {
            continue;
        };
        let is_last = fi + 1 == cands.len();
        let al_dep_min = (al.sched_dep.get() - day_anchor).div_euclid(60);
        let al_eff_dep_min =
            (al.rt_dep.map_or(al.sched_dep.get(), RtEpoch::get) - day_anchor) as f64 / 60.0;
        let al_credited_dep_min = credited_dep_min_for_leg(al, day_anchor);
        let max_trigger_delay_min = if is_last {
            999.max(cursor_min)
        } else {
            let reach = (al_credited_dep_min.floor() as i64) - min_transfer_min - prev_eff_arr_min;
            reach.max(cursor_min)
        };
        let trigger_prob = if prev_has_fc {
            pmf_prob_in_range(prev_pmf15, cursor_min, max_trigger_delay_min)
        } else {
            0.0
        };
        let trigger_label = if is_last || max_trigger_delay_min >= 200 {
            format!("If ≥+{cursor_min}m late")
        } else {
            format!("If +{cursor_min}..{max_trigger_delay_min}m late")
        };
        let catch_prob = onward_catch_prob(alt, *li);
        let exp_final_arr = it_expected_final_arr_min(alt, day_anchor);
        let sched_final_arr_min = (alt.arr_sched.get() - day_anchor).div_euclid(60);
        out.push(FallbackOptionApiView {
            trigger_label,
            next_trip_id: trip_id_string(tt, alt, *li, al.trip_idx),
            next_route_short: effective_train_label(
                tt,
                overlay,
                TripIdx(al.trip_idx),
                &al.line_name,
                &al.service_class,
                al.is_long_distance,
            ),
            next_dep_min: al_dep_min,
            next_live_dep_delay_min: al.dep_delay_sec.map(|s| f64::from(s) / 60.0),
            next_eff_dep_min: al_eff_dep_min,
            wait_added_min: (al_eff_dep_min - next_eff_dep_min).max(0.0),
            scheduled_final_arr_min: sched_final_arr_min,
            expected_final_arr_min: exp_final_arr,
            expected_added_delay_min: exp_final_arr - plan_arr_min,
            later_than_plan_min: sched_final_arr_min - plan_sched_arr_min,
            trigger_prob,
            joint_prob: trigger_prob,
            min_trigger_delay_min: cursor_min,
            max_trigger_delay_min,
            catch_prob,
            expected_trigger_arr_min: (prev_eff_arr_min + cursor_min) as f64,
            missed_route_short: missed_route_short.clone(),
            missed_dep_min: next_sched_dep_min,
            walk_min: min_transfer_min,
            fallback_legs: build_fallback_legs(tt, overlay, alt, *li, day_anchor),
            is_delayed_earlier_catch: is_delayed_earlier_catch_pair(prev, al),
            fallback_kind: "transfer",
            is_synthesized: *is_synth,
            source_it_id: (!is_synth).then(|| alt.id.clone()),
            synth_dist: is_synth
                .then(|| {
                    fallback_arr_dist_from_itinerary(alt, day_anchor, sched_final_arr_min as f64)
                })
                .flatten(),
        });
        cursor_min = max_trigger_delay_min.saturating_add(1);
    }
    // The delay PMF only says *how late* the incoming train is; the Monte Carlo catch
    // probability additionally accounts for stochastic walking time, so "missed" mass can
    // exceed what the PMF ranges alone cover. Re-distribute the MC miss mass over the
    // fallbacks in proportion to their PMF mass so that, per transfer,
    //   catch_prob + Σ trigger_prob ≈ 1,
    // and scale by the probability of reaching this transfer on plan for the overall share.
    if let Some(c) = catch_prob_here.filter(|c| c.is_finite()) {
        let mut probs: Vec<f64> = out.iter().map(|f| f.trigger_prob).collect();
        rescale_to_miss_mass(&mut probs, (1.0 - c).clamp(0.0, 1.0));
        for (f, p) in out.iter_mut().zip(probs) {
            f.trigger_prob = p;
        }
    }
    let reach = reach_prob.clamp(0.0, 1.0);
    for f in &mut out {
        f.joint_prob = f.trigger_prob * reach;
    }
    out
}

fn build_origin_cancel_fallbacks(
    tt: &Timetable,
    overlay: Option<&RtOverlay>,
    route: &RouteResponse,
    it: &ResilientItinerary,
    day_anchor: i64,
) -> Vec<FallbackOptionApiView> {
    let Some(first) = it.legs.first() else {
        return Vec::new();
    };
    let it_eff_dep_sec = first.rt_dep.map_or(it.dep_sched.get(), RtEpoch::get);
    let it_eff_dep_whole_min = it_eff_dep_sec.div_euclid(60);
    let it_eff_arr_whole_min = it
        .arr_rt
        .map_or(it.arr_sched.get(), RtEpoch::get)
        .div_euclid(60);
    let missed_route_short = effective_train_label(
        tt,
        overlay,
        TripIdx(first.trip_idx),
        &first.line_name,
        &first.service_class,
        first.is_long_distance,
    );
    let missed_route_key = canonical_route_short_key(&missed_route_short);
    let mut raw_cands: Vec<FallbackCand<'_>> = Vec::new();
    for alt in &route.itineraries {
        if alt.id == it.id || alt.legs.iter().any(|l| l.rt_state.is_unavailable()) {
            continue;
        }
        let Some(alt_first) = alt.legs.first() else {
            continue;
        };
        let alt_eff_dep_sec = alt_first.rt_dep.map_or(alt.dep_sched.get(), RtEpoch::get);
        if alt_first.trip_idx == first.trip_idx || alt_eff_dep_sec <= it_eff_dep_sec {
            continue;
        }
        let af_label = effective_train_label(
            tt,
            overlay,
            TripIdx(alt_first.trip_idx),
            &alt_first.line_name,
            &alt_first.service_class,
            alt_first.is_long_distance,
        );
        let af_key = canonical_route_short_key(&af_label);
        let af_dep_whole_min = alt_eff_dep_sec.div_euclid(60);
        let eff_arr = alt.arr_rt.map_or(alt.arr_sched.get(), RtEpoch::get);
        let af_arr_whole_min = eff_arr.div_euclid(60);
        if af_dep_whole_min == it_eff_dep_whole_min
            && (af_key == missed_route_key || af_arr_whole_min == it_eff_arr_whole_min)
        {
            continue;
        }
        let af_cancel = if alt_first.has_forecast {
            finite_opt(alt_first.p_cancel).unwrap_or(0.0)
        } else {
            0.0
        };
        let viable = af_cancel < 0.50 && onward_catch_prob(alt, 0) >= 0.05;
        raw_cands.push(FallbackCand {
            eff_dep: alt_eff_dep_sec,
            eff_arr,
            li: 0,
            alt,
            is_synth: false,
            route_key: af_key,
            route_label: af_label,
            viable,
        });
    }
    raw_cands.retain(|c| !fallback_has_broken_live_transfer(c.alt, c.li));
    let deduped = dedup_fallback_cands(raw_cands);
    let keep_idxs = prune_fallback_cand_indices(&deduped);
    let mut cands: Vec<&ResilientItinerary> = keep_idxs
        .into_iter()
        .filter_map(|i| deduped.get(i).map(|c| c.alt))
        .collect();
    cands.truncate(3);

    let first_eff_dep_min = (it_eff_dep_sec - day_anchor) as f64 / 60.0;
    let first_sched_dep_min = (first.sched_dep.get() - day_anchor).div_euclid(60);
    let plan_arr_min = plan_arrival_min(it, day_anchor);
    let plan_sched_arr_min = if it.has_delayed_earlier_catch() {
        plan_arr_min.round() as i64
    } else {
        (it.arr_sched.get() - day_anchor).div_euclid(60)
    };
    let raw_p_cancel = if it.metrics.has_forecast {
        finite_opt(it.metrics.prob_origin_cancel).or_else(|| {
            if first.has_forecast {
                finite_opt(first.p_cancel)
            } else {
                None
            }
        })
    } else if first.has_forecast {
        finite_opt(first.p_cancel)
    } else {
        None
    }
    .unwrap_or(0.0)
    .clamp(0.0, 1.0);
    // Guarantee `on_plan + sum(origin_cancel_fallbacks.joint_prob) <= 1.0` and
    // partition the cancel mass across backup trains via sequential survival
    // (traveler takes the first backup that runs; if it cancels, spills to the next).
    let oc_cap = match finite_opt(it.metrics.prob_no_missed_transfer) {
        Some(on_plan) => raw_p_cancel.min((1.0 - on_plan.clamp(0.0, 1.0)).max(0.0)),
        None => raw_p_cancel,
    };

    let mut remaining = oc_cap;
    let mut out = Vec::with_capacity(cands.len());
    for alt in cands {
        let Some(af) = alt.legs.first() else {
            continue;
        };
        let alt_cancel = if af.has_forecast {
            finite_opt(af.p_cancel).unwrap_or(0.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let share = (remaining * (1.0 - alt_cancel)).clamp(0.0, remaining);
        remaining = (remaining - share).max(0.0);

        let af_dep_min = (af.sched_dep.get() - day_anchor).div_euclid(60);
        let af_eff_dep_min =
            (af.rt_dep.map_or(af.sched_dep.get(), RtEpoch::get) - day_anchor) as f64 / 60.0;
        let exp_final_arr = it_expected_final_arr_min(alt, day_anchor);
        let sched_final_arr_min = (alt.arr_sched.get() - day_anchor).div_euclid(60);
        let catch_prob = if alt.metrics.has_forecast {
            finite_opt(alt.metrics.prob_no_missed_transfer).unwrap_or(1.0)
        } else {
            1.0
        };
        out.push(FallbackOptionApiView {
            trigger_label: format!("If {missed_route_short} canceled"),
            next_trip_id: trip_id_string(tt, alt, 0, af.trip_idx),
            next_route_short: effective_train_label(
                tt,
                overlay,
                TripIdx(af.trip_idx),
                &af.line_name,
                &af.service_class,
                af.is_long_distance,
            ),
            next_dep_min: af_dep_min,
            next_live_dep_delay_min: af.dep_delay_sec.map(|s| f64::from(s) / 60.0),
            next_eff_dep_min: af_eff_dep_min,
            wait_added_min: (af_eff_dep_min - first_eff_dep_min).max(0.0),
            scheduled_final_arr_min: sched_final_arr_min,
            expected_final_arr_min: exp_final_arr,
            expected_added_delay_min: exp_final_arr - plan_arr_min,
            later_than_plan_min: sched_final_arr_min - plan_sched_arr_min,
            trigger_prob: share,
            joint_prob: share,
            min_trigger_delay_min: 0,
            max_trigger_delay_min: 0,
            catch_prob,
            expected_trigger_arr_min: first_sched_dep_min as f64,
            missed_route_short: missed_route_short.clone(),
            missed_dep_min: first_sched_dep_min,
            walk_min: 0,
            fallback_legs: build_fallback_legs(tt, overlay, alt, 0, day_anchor),
            is_delayed_earlier_catch: false,
            fallback_kind: "origin_cancel",
            is_synthesized: false,
            source_it_id: Some(alt.id.clone()),
            synth_dist: None,
        });
    }
    out
}

/// Computes weighted quantile over sorted `(value, weight)` atoms with total weight `~1.0`.
fn weighted_quantile(atoms: &[(f64, f64)], q: f64) -> f64 {
    let total: f64 = atoms.iter().map(|(_, w)| *w).sum();
    if total <= 1e-12 {
        return atoms.first().map_or(0.0, |(v, _)| *v);
    }
    let target = (q.clamp(0.0, 1.0) * total).clamp(0.0, total);
    let mut acc = 0.0;
    for &(v, w) in atoms {
        acc += w;
        if acc + 1e-12 >= target {
            return v;
        }
    }
    atoms.last().map_or(0.0, |(v, _)| *v)
}

/// Computes weighted CVaR at tail fraction `alpha` (e.g. `0.90` -> mean of worst 10%).
fn weighted_cvar(atoms: &[(f64, f64)], alpha: f64) -> f64 {
    let total: f64 = atoms.iter().map(|(_, w)| *w).sum();
    if total <= 1e-12 {
        return atoms.first().map_or(0.0, |(v, _)| *v);
    }
    let tail_mass = ((1.0 - alpha.clamp(0.0, 0.9999)) * total).max(1e-12);
    let cutoff = total - tail_mass;
    let mut acc = 0.0;
    let mut tail_sum = 0.0;
    let mut tail_w = 0.0;
    for &(v, w) in atoms {
        let next = acc + w;
        if next > cutoff {
            let take = (next - cutoff.max(acc)).max(0.0);
            tail_sum += v * take;
            tail_w += take;
        }
        acc = next;
    }
    if tail_w > 1e-12 {
        tail_sum / tail_w
    } else {
        atoms.last().map_or(0.0, |(v, _)| *v)
    }
}

/// Empirical arrival-minute distribution of a fallback itinerary, used so a
/// parent itinerary that falls back to `alt` inherits `alt`'s full variance,
/// downstream miss tail (`p90`/`p95`/`cvar90`), EU >=60m risk, and deadline miss
/// probability instead of collapsing to a single point-mass arrival.
#[derive(Clone)]
struct FallbackArrDist {
    arr_atoms: Vec<(f64, f64)>,
    expected_arr_min: f64,
    arr_sched_min: f64,
    prob_fahrgastrechte_60m: f64,
    prob_arrive_by_deadline: Option<f64>,
}

#[allow(clippy::too_many_arguments)]
fn residual_duration_atoms_from_quantiles(
    has_forecast: bool,
    p10: Option<f64>,
    p50: Option<f64>,
    p80: Option<f64>,
    p90: Option<f64>,
    p95: Option<f64>,
    cvar90: Option<f64>,
    fallback_dur: f64,
) -> Vec<(f64, f64)> {
    if !has_forecast {
        return vec![(fallback_dur.max(0.0), 1.0)];
    }
    let prev_p10 = p10.unwrap_or(fallback_dur).max(0.0);
    let prev_p50 = p50.unwrap_or(prev_p10).max(prev_p10);
    let prev_p80 = p80.unwrap_or(prev_p50).max(prev_p50);
    let prev_p90 = p90.unwrap_or(prev_p80).max(prev_p80);
    let prev_p95 = p95.unwrap_or(prev_p90).max(prev_p90);
    let prev_cvar90 = cvar90.unwrap_or(prev_p95).max(prev_p90);
    if prev_cvar90 >= prev_p95 {
        let tail_hi = (2.0 * prev_cvar90 - prev_p95).max(prev_cvar90);
        vec![
            (prev_p10, 0.20),
            (prev_p50, 0.30),
            (prev_p80, 0.30),
            (prev_p90, 0.10),
            (prev_p95, 0.05),
            (tail_hi, 0.05),
        ]
    } else {
        let span = (prev_p95 - prev_p90).max(1e-9);
        let w_hi = ((prev_cvar90 - prev_p90) / span).clamp(0.0, 1.0) * 0.10;
        let w_p90 = 0.10 - w_hi;
        vec![
            (prev_p10, 0.20),
            (prev_p50, 0.30),
            (prev_p80, 0.30),
            (prev_p90, 0.10 + w_p90),
            (prev_p95, w_hi),
        ]
    }
}

fn build_residual_duration_atoms(metrics: &MetricsApiView, fallback_dur: f64) -> Vec<(f64, f64)> {
    residual_duration_atoms_from_quantiles(
        metrics.has_forecast,
        metrics.p10_duration_min,
        metrics.p50_duration_min,
        metrics.p80_duration_min,
        metrics.p90_duration_min,
        metrics.p95_duration_min,
        metrics.cvar90_duration_min,
        fallback_dur,
    )
}

fn fallback_arr_dist_from_itinerary(
    alt: &ResilientItinerary,
    day_anchor: i64,
    sched_final_arr_min: f64,
) -> Option<FallbackArrDist> {
    let exp_arr = it_expected_final_arr_min(alt, day_anchor);
    if !exp_arr.is_finite() {
        return None;
    }
    let last_arr_delay_min = (exp_arr - sched_final_arr_min).max(0.0);
    let base_dep_sec = if alt.has_delayed_earlier_catch() {
        alt.dep_rt.map_or(alt.dep_sched.get(), RtEpoch::get)
    } else {
        alt.dep_sched.get()
    };
    let dep = (base_dep_sec - day_anchor) as f64 / 60.0;
    let fallback_dur = (exp_arr - dep).max(0.0);
    let arr_atoms: Vec<(f64, f64)> = residual_duration_atoms_from_quantiles(
        alt.metrics.has_forecast,
        finite_opt(alt.metrics.p10_duration_min),
        finite_opt(alt.metrics.p50_duration_min),
        finite_opt(alt.metrics.p80_duration_min),
        finite_opt(alt.metrics.p90_duration_min),
        finite_opt(alt.metrics.p95_duration_min),
        finite_opt(alt.metrics.cvar90_duration_min),
        fallback_dur,
    )
    .into_iter()
    .filter(|(_, w)| *w > 1e-12)
    .map(|(d, w)| (dep + d, w))
    .collect();
    let prob_fahrgastrechte_60m = if alt.metrics.has_forecast {
        finite_opt(alt.metrics.prob_fahrgastrechte_60m)
    } else {
        None
    }
    .unwrap_or(if last_arr_delay_min >= 60.0 { 1.0 } else { 0.0 })
    .clamp(0.0, 1.0);
    Some(FallbackArrDist {
        arr_atoms,
        expected_arr_min: exp_arr,
        arr_sched_min: sched_final_arr_min,
        prob_fahrgastrechte_60m,
        prob_arrive_by_deadline: finite_opt(alt.metrics.prob_arrive_by_deadline),
    })
}

fn fallback_arr_dist_from_view(it: &ItineraryApiView, plan_sched_arr_min: f64) -> FallbackArrDist {
    let dep = if it.has_delayed_earlier_catch {
        it.effective_dep_min.unwrap_or(it.scheduled_dep_min as f64)
    } else {
        it.scheduled_dep_min as f64
    };
    let fallback_arr = it
        .effective_arr_min
        .or(it.metrics.expected_arr_min)
        .unwrap_or(plan_sched_arr_min);
    let fallback_dur = (fallback_arr - dep).max(0.0);
    let dur_atoms = build_residual_duration_atoms(&it.metrics, fallback_dur);
    let arr_atoms: Vec<(f64, f64)> = dur_atoms
        .into_iter()
        .filter(|(_, w)| *w > 1e-12)
        .map(|(d, w)| (dep + d, w))
        .collect();
    let expected_arr_min = finite_opt(it.metrics.expected_arr_min).unwrap_or(fallback_arr);
    FallbackArrDist {
        arr_atoms,
        expected_arr_min,
        arr_sched_min: plan_sched_arr_min,
        prob_fahrgastrechte_60m: finite_opt(it.metrics.prob_fahrgastrechte_60m)
            .unwrap_or(0.0)
            .clamp(0.0, 1.0),
        prob_arrive_by_deadline: finite_opt(it.metrics.prob_arrive_by_deadline)
            .map(|p| p.clamp(0.0, 1.0)),
    }
}

/// Reconciles physical arrival/duration metrics with real capped fallback trains so
/// expected arrival, quantiles, CVaR90, EU passenger-rights (>=60m), and deadline
/// probabilities reflect actual fallback arrivals (including each fallback's full
/// downstream distribution when present in `fb_dists`, or conditioned suffix
/// distribution in `cond_dists` when a transfer fallback joins `source_it_id`
/// mid-journey at `start_leg > 0`) rather than collapsing to `sched + miss_penalty`
/// or a single point-mass arrival.
#[allow(clippy::too_many_arguments)]
fn reconcile_metrics_with_fallbacks(
    metrics: &mut MetricsApiView,
    transfer_nodes: &mut [TransferNodeApiView],
    origin_cancel_fallbacks: &mut [FallbackOptionApiView],
    dep_min_local_f64: f64,
    plan_sched_arr_min: f64,
    deadline_min: Option<f64>,
    theta: f64,
    fb_dists: &HashMap<String, FallbackArrDist>,
    cond_dists: &HashMap<(usize, usize), FallbackArrDist>,
) {
    if !metrics.has_forecast {
        return;
    }
    let mut fb_atoms: Vec<(f64, f64)> = Vec::new();
    let mut fb_sum = 0.0f64;
    let mut fb_zugb20_mass = 0.0f64;
    let mut fb_fgr60_mass = 0.0f64;
    let mut fb_miss_dl_mass = 0.0f64;
    let mut apply_fb = |fb: &mut FallbackOptionApiView, cond_opt: Option<&FallbackArrDist>| {
        let dist_opt = cond_opt
            .or_else(|| fb.source_it_id.as_deref().and_then(|id| fb_dists.get(id)))
            .or(fb.synth_dist.as_ref());
        if let Some(dist) = dist_opt
            && dist.expected_arr_min.is_finite()
        {
            fb.expected_final_arr_min = dist.expected_arr_min;
            fb.expected_added_delay_min = dist.expected_arr_min - plan_sched_arr_min;
        }
        if fb.joint_prob <= 1e-9 || !fb.joint_prob.is_finite() {
            return;
        }
        if !fb.expected_final_arr_min.is_finite() {
            return;
        }
        let jp = fb.joint_prob.clamp(0.0, 1.0);
        fb_sum += jp;
        if let Some(dist) = dist_opt
            && !dist.arr_atoms.is_empty()
        {
            let mut atom_zugb20 = 0.0f64;
            let mut atom_fgr60 = 0.0f64;
            let mut atom_miss_dl = 0.0f64;
            for &(arr_min, w) in &dist.arr_atoms {
                let dur = (arr_min - dep_min_local_f64).max(0.0);
                fb_atoms.push((dur, jp * w));
                if arr_min - plan_sched_arr_min >= 20.0 - 1e-6 {
                    atom_zugb20 += w;
                }
                if arr_min - plan_sched_arr_min >= 60.0 - 1e-6 {
                    atom_fgr60 += w;
                }
                if let Some(dl) = deadline_min
                    && arr_min > dl + 1e-6
                {
                    atom_miss_dl += w;
                }
            }
            let alt_fgr60 = if dist.arr_sched_min >= plan_sched_arr_min - 1e-6 {
                dist.prob_fahrgastrechte_60m
            } else {
                0.0
            };
            fb_zugb20_mass += jp * atom_zugb20.max(alt_fgr60).clamp(0.0, 1.0);
            fb_fgr60_mass += jp * atom_fgr60.max(alt_fgr60).clamp(0.0, 1.0);
            if deadline_min.is_some() {
                let alt_miss_dl = dist
                    .prob_arrive_by_deadline
                    .map_or(0.0, |p| (1.0 - p).clamp(0.0, 1.0));
                fb_miss_dl_mass += jp * atom_miss_dl.max(alt_miss_dl).clamp(0.0, 1.0);
            }
        } else {
            let dur = (fb.expected_final_arr_min - dep_min_local_f64).max(0.0);
            fb_atoms.push((dur, jp));
            if fb.expected_final_arr_min - plan_sched_arr_min >= 20.0 - 1e-6 {
                fb_zugb20_mass += jp;
            }
            if fb.expected_final_arr_min - plan_sched_arr_min >= 60.0 - 1e-6 {
                fb_fgr60_mass += jp;
            }
            if let Some(dl) = deadline_min
                && fb.expected_final_arr_min > dl + 1e-6
            {
                fb_miss_dl_mass += jp;
            }
        }
    };
    for (ti, tn) in transfer_nodes.iter_mut().enumerate() {
        for (fi, fb) in tn.fallbacks.iter_mut().enumerate() {
            apply_fb(fb, cond_dists.get(&(ti, fi)));
        }
    }
    for fb in origin_cancel_fallbacks.iter_mut() {
        apply_fb(fb, None);
    }
    if fb_sum <= 1e-6 {
        return;
    }
    // Always enforce EU >=60m and Zugbindung >=20m lower bounds (with >=20m >= >=60m)
    // and deadline upper bound when real fallbacks exist.
    if let Some(fgr) = metrics.prob_fahrgastrechte_60m.as_mut() {
        *fgr = (*fgr).max(fb_fgr60_mass).clamp(0.0, 1.0);
    }
    if let Some(zugb) = metrics.prob_zugbindung_lifted_20m.as_mut() {
        let fgr_lb = metrics.prob_fahrgastrechte_60m.unwrap_or(0.0);
        *zugb = (*zugb).max(fb_zugb20_mass).max(fgr_lb).clamp(0.0, 1.0);
    }
    if deadline_min.is_some()
        && let Some(p_dl) = metrics.prob_arrive_by_deadline.as_mut()
    {
        *p_dl = (*p_dl)
            .min((1.0 - fb_miss_dl_mass).max(0.0))
            .clamp(0.0, 1.0);
    }
    if fb_sum < 0.01 {
        return;
    }

    let Some(mc_exp) = metrics.expected_duration_min else {
        return;
    };
    let on_plan_dur = (plan_sched_arr_min - dep_min_local_f64).max(0.0);
    let rem_mass = (1.0 - fb_sum).max(0.0);
    let fb_mean = fb_atoms.iter().map(|(v, w)| v * w).sum::<f64>() / fb_sum.max(1e-12);
    let floor_dur = if rem_mass > 1e-9
        && finite_opt(metrics.prob_no_missed_transfer).is_some_and(|p| p <= 0.01)
        && fb_sum >= 0.50
    {
        // When a plan is virtually guaranteed to miss (`on_plan <= 0.01`) and real
        // fallbacks cover >= 50%, residual uncovered mass represents missed/canceled
        // outcomes — floor it at the fallback's tail (`cvar90`) so raw `meat.rs`
        // placeholder durations can never make the broken plan undercut its own fallback
        // on either mean OR CVaR90.
        let mut fb_sorted = fb_atoms.clone();
        fb_sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
        weighted_cvar(&fb_sorted, 0.90).max(fb_mean)
    } else {
        0.0
    };
    let mut atoms: Vec<(f64, f64)> = Vec::with_capacity(fb_atoms.len() + 6);
    atoms.extend(fb_atoms);
    if rem_mass > 1e-9 {
        let res_atoms = build_residual_duration_atoms(metrics, mc_exp.max(on_plan_dur));
        for (q_dur, w) in res_atoms {
            if w > 1e-12 {
                atoms.push((q_dur.max(floor_dur).max(0.0), rem_mass * w));
            }
        }
    }
    atoms.sort_by(|a, b| a.0.total_cmp(&b.0));

    let total_w: f64 = atoms.iter().map(|(_, w)| *w).sum();
    if total_w <= 1e-12 {
        return;
    }
    let mix_mean = atoms.iter().map(|(v, w)| v * w).sum::<f64>() / total_w;
    let p10 = weighted_quantile(&atoms, 0.10);
    let p50 = weighted_quantile(&atoms, 0.50).max(p10);
    let p80 = weighted_quantile(&atoms, 0.80).max(p50);
    let p90 = weighted_quantile(&atoms, 0.90).max(p80);
    let p95 = weighted_quantile(&atoms, 0.95).max(p90);
    let cvar90 = weighted_cvar(&atoms, 0.90).max(p90);

    // Numerically stable entropic risk measure preserving Jensen's inequality (entropic >= mean).
    let mix_entropic = if theta > 1e-9 {
        let max_v = atoms
            .iter()
            .map(|(v, _)| *v)
            .fold(f64::NEG_INFINITY, f64::max);
        let lse = atoms
            .iter()
            .map(|(v, w)| (w / total_w) * (theta * (v - max_v)).exp())
            .sum::<f64>()
            .max(1e-300)
            .ln();
        (max_v + lse / theta).max(mix_mean)
    } else {
        mix_mean
    };

    metrics.expected_duration_min = Some(mix_mean);
    metrics.expected_arr_min = Some(dep_min_local_f64 + mix_mean);
    metrics.p10_duration_min = Some(p10);
    metrics.p50_duration_min = Some(p50);
    metrics.p80_duration_min = Some(p80);
    metrics.p90_duration_min = Some(p90);
    metrics.p95_duration_min = Some(p95);
    metrics.cvar90_duration_min = Some(cvar90);
    metrics.p90_arr_min = Some(dep_min_local_f64 + p90);
    metrics.cvar90_arr_min = Some(dep_min_local_f64 + cvar90);
    metrics.entropic_score_min = Some(
        metrics
            .entropic_score_min
            .map_or(mix_entropic, |prev| prev.max(mix_entropic).max(mix_mean)),
    );
}

/// Computes the arrival distribution of `src` conditioned on boarding leg
/// `start_leg` (`start_leg > 0`), dropping all upstream transfer miss risk from
/// legs `0..start_leg` while keeping onward transfer fallbacks (`>= start_leg`)
/// and the final leg's delay PMF.
fn conditioned_suffix_arr_dist(
    src: &ItineraryApiView,
    src_idx: usize,
    start_leg: usize,
    deadline_min: Option<f64>,
    dist_map: &HashMap<String, FallbackArrDist>,
    cond_cache: &HashMap<(usize, usize, usize), FallbackArrDist>,
) -> Option<FallbackArrDist> {
    if src.is_canceled || !src.metrics.has_forecast || start_leg == 0 || start_leg >= src.legs.len()
    {
        return None;
    }
    let last = src.legs.last()?;
    if !last.has_forecast {
        return None;
    }
    let mut arr_atoms: Vec<(f64, f64)> = Vec::new();
    let mut reach = 1.0f64;
    for (ti, tn) in src.transfer_nodes.iter().enumerate().skip(start_leg) {
        let cp = tn.catch_prob.filter(|c| c.is_finite())?.clamp(0.0, 1.0);
        let miss_mass = reach * (1.0 - cp);
        if miss_mass > 1e-12 {
            // Prefer `trigger_prob` (already conditional on reaching `tn`) so an
            // upstream `catch_prob == 0.0` in `0..start_leg` — which zeroes out
            // `joint_prob` — does not break suffix conditioning.
            let mut pos_fbs: Vec<(usize, &FallbackOptionApiView, f64)> = tn
                .fallbacks
                .iter()
                .enumerate()
                .filter_map(|(fi, on_fb)| {
                    (on_fb.trigger_prob.is_finite()
                        && on_fb.trigger_prob > 1e-12
                        && on_fb.expected_final_arr_min.is_finite())
                    .then_some((fi, on_fb, on_fb.trigger_prob))
                })
                .collect();
            if pos_fbs.is_empty() {
                pos_fbs = tn
                    .fallbacks
                    .iter()
                    .enumerate()
                    .filter_map(|(fi, on_fb)| {
                        (on_fb.joint_prob.is_finite()
                            && on_fb.joint_prob > 1e-12
                            && on_fb.expected_final_arr_min.is_finite())
                        .then_some((fi, on_fb, on_fb.joint_prob))
                    })
                    .collect();
            }
            let sum_jp: f64 = pos_fbs.iter().map(|(_, _, p)| *p).sum();
            if sum_jp <= 1e-12 {
                return None;
            }
            for (fi, on_fb, p) in pos_fbs {
                let w = miss_mass * (p / sum_jp);
                let on_dist = cond_cache
                    .get(&(src_idx, ti, fi))
                    .or_else(|| {
                        on_fb
                            .source_it_id
                            .as_deref()
                            .and_then(|id| dist_map.get(id))
                    })
                    .or(on_fb.synth_dist.as_ref());
                if let Some(d) = on_dist
                    && !d.arr_atoms.is_empty()
                {
                    let d_sum: f64 = d.arr_atoms.iter().map(|(_, dw)| *dw).sum();
                    if d_sum > 1e-12 {
                        for &(am, dw) in &d.arr_atoms {
                            arr_atoms.push((am, w * (dw / d_sum)));
                        }
                        continue;
                    }
                }
                arr_atoms.push((on_fb.expected_final_arr_min, w));
            }
        }
        reach *= cp;
    }
    let arr_sched_min = last.scheduled_arr_min as f64;
    if reach > 1e-12 {
        let pmf_sum: f64 = if last.arr_delay_pmf.len() >= rtr_routing::NUM_DELAY_BINS {
            last.arr_delay_pmf
                .iter()
                .take(rtr_routing::NUM_DELAY_BINS)
                .map(|&p| {
                    if p.is_finite() {
                        f64::from(p).max(0.0)
                    } else {
                        0.0
                    }
                })
                .sum()
        } else {
            0.0
        };
        if pmf_sum > 1e-12 {
            for (idx, (&p, &(lo, hi))) in last
                .arr_delay_pmf
                .iter()
                .zip(rtr_routing::DELAY_BIN_BOUNDS_MIN.iter())
                .enumerate()
            {
                let pf = if p.is_finite() {
                    f64::from(p).max(0.0)
                } else {
                    0.0
                };
                if pf <= 0.0 {
                    continue;
                }
                let mid = if idx == 0 { 0.0 } else { 0.5 * (lo + hi) };
                arr_atoms.push((arr_sched_min + mid, reach * (pf / pmf_sum)));
            }
        } else {
            let exp_d = finite_opt(last.expected_arr_delay_min)
                .or_else(|| finite_opt(last.live_arr_delay_min))
                .unwrap_or(0.0);
            arr_atoms.push((arr_sched_min + exp_d, reach));
        }
    }
    let total_w: f64 = arr_atoms.iter().map(|(_, w)| *w).sum();
    if total_w <= 1e-12 {
        return None;
    }
    for (_, w) in &mut arr_atoms {
        *w /= total_w;
    }
    let expected_arr_min: f64 = arr_atoms.iter().map(|(a, w)| a * w).sum();
    if !expected_arr_min.is_finite() {
        return None;
    }
    let prob_fahrgastrechte_60m: f64 = arr_atoms
        .iter()
        .filter(|(a, _)| *a - arr_sched_min >= 60.0 - 1e-6)
        .map(|(_, w)| *w)
        .sum::<f64>()
        .clamp(0.0, 1.0);
    let prob_arrive_by_deadline = deadline_min.map(|dl| {
        arr_atoms
            .iter()
            .filter(|(a, _)| *a <= dl + 1e-6)
            .map(|(_, w)| *w)
            .sum::<f64>()
            .clamp(0.0, 1.0)
    });
    Some(FallbackArrDist {
        arr_atoms,
        expected_arr_min,
        arr_sched_min,
        prob_fahrgastrechte_60m,
        prob_arrive_by_deadline,
    })
}

/// Reconciles all itinerary views in dependency post-order over `source_it_id`
/// fallback edges (breaking ties with later-departing/arriving alternatives first)
/// so chained fallbacks (e.g. `IC 55 -> ICE 42 -> IC 87`, even at equal `(dep, arr)`)
/// propagate full downstream delay distributions and miss tails upstream.
fn reconcile_all_views_topologically(
    views: &mut [ItineraryApiView],
    plan_sched_arr_mins: &[f64],
    deadline_min: Option<f64>,
    theta: f64,
) {
    let n = views.len();
    let mut dist_map: HashMap<String, FallbackArrDist> = HashMap::with_capacity(n);
    let mut idx_by_id: HashMap<String, usize> = HashMap::with_capacity(n);
    for (i, (v, &sched_arr)) in views.iter().zip(plan_sched_arr_mins.iter()).enumerate() {
        idx_by_id.insert(v.id.clone(), i);
        if !v.is_canceled {
            dist_map.insert(v.id.clone(), fallback_arr_dist_from_view(v, sched_arr));
        }
    }
    let deps: Vec<Vec<usize>> = views
        .iter()
        .map(|v| {
            v.transfer_nodes
                .iter()
                .flat_map(|tn| tn.fallbacks.iter())
                .chain(v.origin_cancel_fallbacks.iter())
                .filter_map(|fb| fb.source_it_id.as_deref())
                .filter_map(|id| idx_by_id.get(id).copied())
                .collect()
        })
        .collect();
    let mut seeds: Vec<usize> = (0..n).collect();
    seeds.sort_by_key(|&i| {
        views
            .get(i)
            .map_or((std::cmp::Reverse(0), std::cmp::Reverse(0)), |v| {
                (
                    std::cmp::Reverse(v.dep_sched.get()),
                    std::cmp::Reverse(v.arr_sched.get()),
                )
            })
    });
    // Iterative cycle-safe post-order DFS: `0 = unvisited, 1 = expanded, 2 = done`.
    let mut state = vec![0u8; n];
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut stack: Vec<(usize, bool)> = Vec::new();
    for seed in seeds {
        if state.get(seed).copied().unwrap_or(2) != 0 {
            continue;
        }
        stack.push((seed, false));
        while let Some((node, ready)) = stack.pop() {
            if ready {
                if let Some(s) = state.get_mut(node) {
                    *s = 2;
                }
                order.push(node);
                continue;
            }
            if state.get(node).copied().unwrap_or(2) != 0 {
                continue;
            }
            if let Some(s) = state.get_mut(node) {
                *s = 1;
            }
            stack.push((node, true));
            if let Some(children) = deps.get(node) {
                for &child in children {
                    if state.get(child).copied().unwrap_or(2) == 0 {
                        stack.push((child, false));
                    }
                }
            }
        }
    }
    let mut cond_cache: HashMap<(usize, usize, usize), FallbackArrDist> = HashMap::new();
    for i in order {
        let Some(&plan_sched_arr_min) = plan_sched_arr_mins.get(i) else {
            continue;
        };
        let mut cond_overrides: HashMap<(usize, usize), FallbackArrDist> = HashMap::new();
        if let Some(v) = views.get(i) {
            for (ti, tn) in v.transfer_nodes.iter().enumerate() {
                for (fi, fb) in tn.fallbacks.iter().enumerate() {
                    let Some(src_id) = fb.source_it_id.as_deref() else {
                        continue;
                    };
                    let Some(&src_idx) = idx_by_id.get(src_id) else {
                        continue;
                    };
                    let Some(src_v) = views.get(src_idx) else {
                        continue;
                    };
                    let Some(start_leg) = src_v.legs.len().checked_sub(fb.fallback_legs.len())
                    else {
                        continue;
                    };
                    if start_leg == 0 || fb.fallback_legs.is_empty() {
                        continue;
                    }
                    let matches_leg = src_v.legs.get(start_leg).is_some_and(|l| {
                        fb.fallback_legs.first().is_some_and(|fl| {
                            l.trip_id == fl.trip_id && l.scheduled_dep_min == fl.dep_min
                        })
                    });
                    if !matches_leg {
                        continue;
                    }
                    if let Some(cond_d) = conditioned_suffix_arr_dist(
                        src_v,
                        src_idx,
                        start_leg,
                        deadline_min,
                        &dist_map,
                        &cond_cache,
                    ) {
                        cond_cache.insert((i, ti, fi), cond_d.clone());
                        cond_overrides.insert((ti, fi), cond_d);
                    }
                }
            }
        }
        let Some(v) = views.get_mut(i) else {
            continue;
        };
        let dep_min_local_f64 = if v.has_delayed_earlier_catch {
            v.effective_dep_min.unwrap_or(v.scheduled_dep_min as f64)
        } else {
            v.scheduled_dep_min as f64
        };
        reconcile_metrics_with_fallbacks(
            &mut v.metrics,
            &mut v.transfer_nodes,
            &mut v.origin_cancel_fallbacks,
            dep_min_local_f64,
            plan_sched_arr_min,
            deadline_min,
            theta,
            &dist_map,
            &cond_overrides,
        );
        if !v.is_canceled {
            v.score = v.metrics.entropic_score_min;
            dist_map.insert(
                v.id.clone(),
                fallback_arr_dist_from_view(v, plan_sched_arr_min),
            );
        }
    }
    for v in views.iter_mut() {
        prune_dominated_origin_cancel_post_reconcile(&mut v.origin_cancel_fallbacks);
    }
}

/// True for non-rail modes so parallel road/water services sharing a station
/// cluster and rounded departure/arrival minute are never collapsed with rail.
fn is_non_rail_service_class(sc: &str) -> bool {
    matches!(
        sc.trim().to_ascii_uppercase().as_str(),
        "BUS" | "TRAM" | "STR" | "U" | "SUBWAY" | "METRO" | "FERRY" | "SHIP" | "TAXI" | "SEV"
    )
}

/// Extracts the leading numeric/base platform identifier (e.g. `"6 A-C"` -> `"6"`,
/// `"6b"` -> `"6"`, `"Bus"` -> `"BUS"`) so coupled wing halves or sector-annotated
/// tracks match while distinct physical tracks (`"6"` vs `"7"`) do not collapse.
fn normalize_track_base(raw: &str) -> String {
    let trimmed = raw.trim();
    let digit_end = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    if digit_end > 0 {
        return trimmed.get(..digit_end).unwrap_or(trimmed).to_string();
    }
    trimmed.to_uppercase()
}

fn legs_physically_conflict(a: &LegApiView, b: &LegApiView) -> bool {
    if is_non_rail_service_class(&a.service_class) != is_non_rail_service_class(&b.service_class) {
        return true;
    }
    if let (Some(ta), Some(tb)) = (a.dep_track.as_deref(), b.dep_track.as_deref()) {
        let ba = normalize_track_base(ta);
        let bb = normalize_track_base(tb);
        if !ba.is_empty() && !bb.is_empty() && ba != bb {
            return true;
        }
    }
    if let (Some(ta), Some(tb)) = (a.arr_track.as_deref(), b.arr_track.as_deref()) {
        let ba = normalize_track_base(ta);
        let bb = normalize_track_base(tb);
        if !ba.is_empty() && !bb.is_empty() && ba != bb {
            return true;
        }
    }
    false
}

fn itineraries_physically_conflict(a: &ItineraryApiView, b: &ItineraryApiView) -> bool {
    a.legs.len() != b.legs.len()
        || a.legs
            .iter()
            .zip(b.legs.iter())
            .any(|(la, lb)| legs_physically_conflict(la, lb))
}

/// Collapses display-duplicate itineraries that share identical
/// `(from_name, to_name, scheduled_dep_min, scheduled_arr_min)` across every
/// leg and the same `is_canceled` flag — e.g. coupled wing halves
/// (`ICE 856`/`ICE 846` `ICE 10` Braunschweig->Hannover), cross-border
/// `S`/`IC` duplicates (`Schaffhausen->Zürich HB`), and `FV 90`/`RJX`
/// (`Salzburg->Wien`). Whole-minute times tolerate cross-feed second rounding.
/// Never collapses rail with non-rail or conflicting physical track bases, and
/// never drops any `best_*` winner or `touches_sim` (`What-if`) itinerary.
fn dedup_physical_schedule_aliases<W, S>(
    views: &mut Vec<ItineraryApiView>,
    is_winner: W,
    touches_sim: S,
) where
    W: Fn(&str) -> bool,
    S: Fn(&ItineraryApiView) -> bool,
{
    if views.len() <= 1 {
        return;
    }
    type PhysLegKey = (String, String, i64, i64);
    type PhysKey = (bool, Vec<PhysLegKey>);
    fn rank_of(it: &ItineraryApiView) -> (bool, usize, std::cmp::Reverse<usize>, i64, &str) {
        let opaque_fv_count = it
            .legs
            .iter()
            .filter(|l| l.route_short.starts_with("FV "))
            .count();
        let richness = it
            .legs
            .iter()
            .map(|l| {
                usize::from(l.dep_track.is_some())
                    + usize::from(l.arr_track.is_some())
                    + usize::from(l.dep_delay_sec.is_some() || l.arr_delay_sec.is_some())
            })
            .sum::<usize>();
        let exp_arr_key = it
            .metrics
            .expected_arr_min
            .filter(|v| v.is_finite())
            .map_or(i64::MAX, |v| (v * 100.0).round() as i64);
        (
            !it.metrics.has_forecast,
            opaque_fv_count,
            std::cmp::Reverse(richness),
            exp_arr_key,
            it.id.as_str(),
        )
    }
    let is_protected = |it: &ItineraryApiView| is_winner(&it.id) || touches_sim(it);
    let mut groups: HashMap<PhysKey, Vec<usize>> = HashMap::with_capacity(views.len());
    let mut keep = vec![false; views.len()];
    for (idx, it) in views.iter().enumerate() {
        if it.legs.is_empty() {
            if let Some(k) = keep.get_mut(idx) {
                *k = true;
            }
            continue;
        }
        let key: PhysKey = (
            it.is_canceled,
            it.legs
                .iter()
                .map(|l| {
                    (
                        l.from_name.trim().to_lowercase(),
                        l.to_name.trim().to_lowercase(),
                        l.scheduled_dep_min,
                        l.scheduled_arr_min,
                    )
                })
                .collect(),
        );
        let bucket = groups.entry(key).or_default();
        let it_prot = is_protected(it);
        if it_prot {
            // Drop any compatible non-protected alias already kept; keep all
            // protected itineraries (both winners and What-if simulated trips).
            bucket.retain(|&prev_idx| {
                let Some(prev) = views.get(prev_idx) else {
                    return false;
                };
                if !is_protected(prev) && !itineraries_physically_conflict(prev, it) {
                    if let Some(pk) = keep.get_mut(prev_idx) {
                        *pk = false;
                    }
                    return false;
                }
                true
            });
            bucket.push(idx);
            if let Some(nk) = keep.get_mut(idx) {
                *nk = true;
            }
            continue;
        }
        // Non-protected candidate: drop if a compatible protected entry exists;
        // otherwise collapse against any compatible non-protected entry.
        let mut suppressed_by_protected = false;
        let mut matched_unprotected_slot: Option<usize> = None;
        for (slot, &prev_idx) in bucket.iter().enumerate() {
            let Some(prev) = views.get(prev_idx) else {
                continue;
            };
            if itineraries_physically_conflict(prev, it) {
                continue;
            }
            if is_protected(prev) {
                suppressed_by_protected = true;
                break;
            }
            matched_unprotected_slot.get_or_insert(slot);
        }
        if suppressed_by_protected {
            continue;
        }
        if let Some(slot) = matched_unprotected_slot {
            if let Some(prev_idx_ref) = bucket.get_mut(slot) {
                let prev_idx = *prev_idx_ref;
                let replace = views
                    .get(prev_idx)
                    .is_some_and(|prev| rank_of(it) < rank_of(prev));
                if replace {
                    if let Some(pk) = keep.get_mut(prev_idx) {
                        *pk = false;
                    }
                    *prev_idx_ref = idx;
                    if let Some(nk) = keep.get_mut(idx) {
                        *nk = true;
                    }
                }
            }
        } else {
            bucket.push(idx);
            if let Some(nk) = keep.get_mut(idx) {
                *nk = true;
            }
        }
    }
    let mut i = 0usize;
    views.retain(|_| {
        let k = keep.get(i).copied().unwrap_or(false);
        i = i.saturating_add(1);
        k
    });
}

/// Drops earlier `origin_cancel_fallbacks` strictly dominated after topological
/// reconciliation by a later-departing viable option with lower `expected_final_arr_min`
/// (by `> 0.5m` to ignore Monte Carlo noise) and equal-or-better `catch_prob`.
/// Transfers any dropped probability mass onto the dominating later option so total
/// cancel share stays conserved.
fn prune_dominated_origin_cancel_post_reconcile(fbs: &mut Vec<FallbackOptionApiView>) {
    let n = fbs.len();
    if n <= 1 {
        return;
    }
    let mut keep = vec![false; n];
    let mut kept_later: Vec<usize> = Vec::with_capacity(n);
    let mut drop_to: Vec<(usize, usize)> = Vec::new();
    for i in (0..n).rev() {
        let Some(cur) = fbs.get(i) else {
            continue;
        };
        let mut best_dom: Option<(usize, f64)> = None;
        if cur.expected_final_arr_min.is_finite() {
            for &j in &kept_later {
                let Some(later) = fbs.get(j) else {
                    continue;
                };
                if later.next_eff_dep_min >= cur.next_eff_dep_min - 1e-6
                    && later.expected_final_arr_min.is_finite()
                    && later.catch_prob >= 0.05
                    && later.expected_final_arr_min + 0.5 < cur.expected_final_arr_min
                    && later.catch_prob + 1e-6 >= cur.catch_prob
                    && best_dom.is_none_or(|(_, exp)| later.expected_final_arr_min < exp)
                {
                    best_dom = Some((j, later.expected_final_arr_min));
                }
            }
        }
        if let Some((dom_j, _)) = best_dom {
            drop_to.push((i, dom_j));
        } else {
            if let Some(k) = keep.get_mut(i) {
                *k = true;
            }
            kept_later.push(i);
        }
    }
    if drop_to.is_empty() {
        return;
    }
    for (src_i, dst_j) in drop_to {
        let (src_jp, src_tp) = match fbs.get(src_i) {
            Some(s) => (s.joint_prob.max(0.0), s.trigger_prob.max(0.0)),
            None => continue,
        };
        if let Some(dst) = fbs.get_mut(dst_j) {
            dst.joint_prob = (dst.joint_prob + src_jp).clamp(0.0, 1.0);
            dst.trigger_prob = (dst.trigger_prob + src_tp).clamp(0.0, 1.0);
        }
    }
    let mut idx = 0usize;
    fbs.retain(|_| {
        let k = keep.get(idx).copied().unwrap_or(false);
        idx = idx.saturating_add(1);
        k
    });
}

/// Marks the non-dominated Pareto frontier across viable forecasted itineraries
/// minimizing `(expected_duration_min, cvar90_duration_min, -prob_no_missed_transfer)`.
fn mark_pareto_optimal(itineraries: &mut [ItineraryApiView]) {
    let eps = 1e-6;
    let pts: Vec<Option<(f64, f64, f64)>> = itineraries
        .iter()
        .map(|it| {
            if it.is_canceled || !it.metrics.has_forecast {
                return None;
            }
            let exp = finite_opt(it.metrics.expected_duration_min)?;
            let cvar = finite_opt(it.metrics.cvar90_duration_min).unwrap_or(exp);
            let on_plan = finite_opt(it.metrics.prob_no_missed_transfer).unwrap_or(0.0);
            Some((exp, cvar, -on_plan))
        })
        .collect();
    for (i, it) in itineraries.iter_mut().enumerate() {
        let Some(&(ei, ci, ri)) = pts.get(i).and_then(Option::as_ref) else {
            it.metrics.is_pareto_optimal = false;
            continue;
        };
        let dominated = pts.iter().enumerate().any(|(j, other)| {
            if i == j {
                return false;
            }
            let Some((ej, cj, rj)) = *other else {
                return false;
            };
            let le_all = ej <= ei + eps && cj <= ci + eps && rj <= ri + eps;
            let lt_one = ej < ei - eps || cj < ci - eps || rj < ri - eps;
            le_all && lt_one
        });
        it.metrics.is_pareto_optimal = !dominated;
    }
}

struct ApiWinners {
    tradeoff: Option<String>,
    reliable: Option<String>,
    mean: Option<String>,
    cvar90: Option<String>,
    p90: Option<String>,
}

/// Recomputes `best_*_id` winners from the post-reconciliation `ItineraryApiView`
/// slice so headline badges always agree with fallback-adjusted metrics and
/// `is_pareto_optimal` (excluding canceled itineraries whenever any viable exists).
/// When `has_deadline` is true, all five winners apply the same deadline tier
/// (`p_dl >= 0.5` -> `0`, `p_dl > 0.0` -> `1`, else `2`) before ranking;
/// `best_reliable_id` ranks by `prob_on_time_15m` (`>= 0.99` top tier, fastest first),
/// and all five winners demote unviable transfer itineraries
/// (`transfers > 0 && prob_no_missed_transfer < 0.05`) and (when `pruned_by` is supplied)
/// pruned itineraries behind visible viable ones.
fn pick_api_winners(itineraries: &[ItineraryApiView], has_deadline: bool) -> ApiWinners {
    pick_api_winners_with_pruned(itineraries, has_deadline, None)
}

/// Recomputes pruning and `best_*` winners on the full pre-truncation pool so
/// a dominated detour (e.g. a 3-tx +35m trip with slightly higher inflated-schedule
/// `prob_on_time_15m`) never evicts its faster witness during `limit` truncation.
fn truncate_with_pruned_winners(
    kept: &mut Vec<ItineraryApiView>,
    effective_limit: usize,
    fallback_best_tradeoff: Option<&str>,
    deadline_min: Option<i32>,
    touches_sim: impl Fn(&ItineraryApiView) -> bool,
) {
    let has_deadline = deadline_min.is_some();
    let pre_trunc_init = pick_api_winners(kept, has_deadline);
    let pre_trunc_tradeoff = pre_trunc_init
        .tradeoff
        .as_deref()
        .or(fallback_best_tradeoff);
    let pre_trunc_pruned = compute_pruned_by(kept, pre_trunc_tradeoff, deadline_min.map(f64::from));
    let pre_trunc_winners =
        pick_api_winners_with_pruned(kept, has_deadline, Some(&pre_trunc_pruned));
    let is_trunc_winner = |id: &str| {
        pre_trunc_winners.tradeoff.as_deref() == Some(id)
            || pre_trunc_winners.reliable.as_deref() == Some(id)
            || pre_trunc_winners.mean.as_deref() == Some(id)
            || pre_trunc_winners.cvar90.as_deref() == Some(id)
            || pre_trunc_winners.p90.as_deref() == Some(id)
    };
    truncate_keeping_primary_canceled(kept, effective_limit, is_trunc_winner, touches_sim);
}

fn pick_api_winners_with_pruned(
    itineraries: &[ItineraryApiView],
    has_deadline: bool,
    pruned_by: Option<&BTreeMap<String, crate::planner_views::PrunedWitnessView>>,
) -> ApiWinners {
    let dl_tier_of = |it: &ItineraryApiView| -> u8 {
        if !has_deadline {
            return 0;
        }
        let p_dl = finite_opt(it.metrics.prob_arrive_by_deadline).unwrap_or(0.0);
        if p_dl >= 0.5 {
            0
        } else if p_dl > 0.0 {
            1
        } else {
            2
        }
    };
    let is_unviable_transfer = |it: &ItineraryApiView| -> bool {
        it.transfers > 0 && finite_opt(it.metrics.prob_no_missed_transfer).is_some_and(|p| p < 0.05)
    };
    let is_pruned = |it: &ItineraryApiView| -> bool {
        pruned_by.is_some_and(|pb| pb.contains_key(it.id.as_str()))
    };
    let pick_min = |key: &dyn Fn(&ItineraryApiView) -> Option<f64>| -> Option<String> {
        itineraries
            .iter()
            .filter_map(|it| {
                key(it).map(|v| {
                    (
                        it.is_canceled,
                        dl_tier_of(it),
                        is_unviable_transfer(it),
                        is_pruned(it),
                        v,
                        it.id.as_str(),
                    )
                })
            })
            .min_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
                    .then_with(|| a.3.cmp(&b.3))
                    .then_with(|| a.4.total_cmp(&b.4))
                    .then_with(|| a.5.cmp(b.5))
            })
            .map(|(_, _, _, _, _, id)| id.to_string())
    };
    let best_tradeoff_id = pick_min(&|it| {
        it.metrics
            .has_forecast
            .then_some(it.metrics.entropic_score_min)
            .flatten()
            .filter(|v| v.is_finite())
    });
    let best_mean_id = pick_min(&|it| {
        it.metrics
            .has_forecast
            .then_some(it.metrics.expected_duration_min)
            .flatten()
            .filter(|v| v.is_finite())
    });
    let best_cvar90_id = pick_min(&|it| {
        it.metrics
            .has_forecast
            .then_some(it.metrics.cvar90_duration_min)
            .flatten()
            .filter(|v| v.is_finite())
    });
    let best_p90_id = pick_min(&|it| {
        it.metrics
            .has_forecast
            .then_some(it.metrics.p90_duration_min)
            .flatten()
            .filter(|v| v.is_finite())
    });
    let best_reliable_id = itineraries
        .iter()
        .filter_map(|it| {
            if !it.metrics.has_forecast {
                return None;
            }
            let p = finite_opt(it.metrics.prob_on_time_15m)?;
            let dur =
                finite_opt(it.metrics.expected_duration_min).unwrap_or(it.scheduled_duration_min);
            let dl_tier = dl_tier_of(it);
            let is_top_tier = p >= 0.99;
            Some((
                it.is_canceled,
                dl_tier,
                is_unviable_transfer(it),
                is_pruned(it),
                !is_top_tier,
                is_top_tier,
                p,
                dur,
                it.id.as_str(),
            ))
        })
        .min_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| a.4.cmp(&b.4))
                .then_with(|| {
                    if a.5 {
                        a.7.total_cmp(&b.7).then_with(|| b.6.total_cmp(&a.6))
                    } else {
                        b.6.total_cmp(&a.6).then_with(|| a.7.total_cmp(&b.7))
                    }
                })
                .then_with(|| a.8.cmp(b.8))
        })
        .map(|(_, _, _, _, _, _, _, _, id)| id.to_string());
    ApiWinners {
        tradeoff: best_tradeoff_id,
        reliable: best_reliable_id,
        mean: best_mean_id,
        cvar90: best_cvar90_id,
        p90: best_p90_id,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct AliasLegKey {
    route_key: String,
    service_class: String,
    from_stop: String,
    to_stop: String,
    sched_dep: i64,
    sched_arr: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct AliasItineraryKey {
    dep_sched: i64,
    arr_sched: i64,
    legs: Vec<AliasLegKey>,
}

/// Defense-in-depth deduplication for display-identical alias itineraries whose labels
/// differ only by whitespace/casing (e.g. `"IC 87"` vs `"IC87"`).
///
/// Upstream `raptor.rs::display_signature` is now canonical for both whitespace/casing
/// and live `train_number_override` (via `TimetableView::display_train_label`); this
/// pass remains so `build_itinerary_views` stays idempotent for display-stop-name
/// aliasing and pre-built `ResilientItinerary` inputs.
fn deduplicate_alias_itinerary_views(views: Vec<ItineraryApiView>) -> Vec<ItineraryApiView> {
    if views.len() <= 1 {
        return views;
    }
    fn rank(v: &ItineraryApiView) -> (bool, bool, bool, bool, i64, u32, u8, i64, bool, &str) {
        let has_active_rt = v.legs.iter().any(leg_has_active_live_rt);
        let eff_arr_sec = v.arr_rt.map_or(v.arr_sched.get(), RtEpoch::get);
        let total_walk: u32 = v.legs.iter().map(|l| l.transfer_walk_before_sec).sum();
        let has_spaced_label = v.legs.iter().any(|l| l.route_short.contains(' '));
        (
            v.is_canceled,
            v.from_static_pass,
            !v.metrics.has_forecast,
            !has_active_rt,
            eff_arr_sec,
            total_walk,
            v.transfers,
            v.risk_upper_bound,
            !has_spaced_label,
            v.id.as_str(),
        )
    }
    let mut best_by_key: HashMap<AliasItineraryKey, usize> = HashMap::with_capacity(views.len());
    let mut keep = vec![true; views.len()];
    for (i, v) in views.iter().enumerate() {
        if v.legs.is_empty() {
            continue;
        }
        let key = AliasItineraryKey {
            dep_sched: v.dep_sched.get(),
            arr_sched: v.arr_sched.get(),
            legs: v
                .legs
                .iter()
                .map(|l| AliasLegKey {
                    route_key: canonical_route_short_key(&l.route_short),
                    service_class: l.service_class.trim().to_ascii_uppercase(),
                    from_stop: l.from_stop.clone(),
                    to_stop: l.to_stop.clone(),
                    sched_dep: l.sched_dep.get(),
                    sched_arr: l.sched_arr.get(),
                })
                .collect(),
        };
        match best_by_key.get_mut(&key) {
            None => {
                best_by_key.insert(key, i);
            }
            Some(best_idx) => {
                let replace = views
                    .get(*best_idx)
                    .is_some_and(|existing| rank(v) < rank(existing));
                if replace {
                    if let Some(k) = keep.get_mut(*best_idx) {
                        *k = false;
                    }
                    *best_idx = i;
                } else if let Some(k) = keep.get_mut(i) {
                    *k = false;
                }
            }
        }
    }
    views
        .into_iter()
        .enumerate()
        .filter_map(|(i, v)| keep.get(i).copied().unwrap_or(false).then_some(v))
        .collect()
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn build_itinerary_views(
    tt: &Timetable,
    overlay: &RtOverlay,
    forecast: &dyn ForecastSource,
    hub_transfers: Option<&CompiledHubTransfers>,
    route: &RouteResponse,
    boarding_by_itin: &HashMap<String, Vec<LegBoardingAdvice>>,
    keep_id: Option<&str>,
    day_anchor: i64,
    fastest_exp_dur: Option<f64>,
    deadline_min: Option<f64>,
    fctx: ForecastCtx,
) -> Vec<ItineraryApiView> {
    build_itinerary_views_with_hub_fallbacks(
        tt,
        overlay,
        forecast,
        hub_transfers,
        route,
        boarding_by_itin,
        None,
        keep_id,
        day_anchor,
        fastest_exp_dur,
        deadline_min,
        fctx,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_itinerary_views_with_hub_fallbacks(
    tt: &Timetable,
    overlay: &RtOverlay,
    forecast: &dyn ForecastSource,
    hub_transfers: Option<&CompiledHubTransfers>,
    route: &RouteResponse,
    boarding_by_itin: &HashMap<String, Vec<LegBoardingAdvice>>,
    hub_fallbacks: Option<&HubFallbackMap>,
    keep_id: Option<&str>,
    day_anchor: i64,
    fastest_exp_dur: Option<f64>,
    deadline_min: Option<f64>,
    fctx: ForecastCtx,
) -> Vec<ItineraryApiView> {
    let cluster_index = build_cluster_index(tt, route);

    let mut pairs: Vec<(ItineraryApiView, f64)> = route
        .itineraries
        .iter()
        .filter(|it| keep_id.is_none_or(|k| it.id == k))
        .map(|it| {
            let dep_min_local = (it.dep_sched.get() - day_anchor).div_euclid(60);
            let arr_min_local = (it.arr_sched.get() - day_anchor).div_euclid(60);
            let dep_min_local_f64 = if it.has_delayed_earlier_catch() {
                (it.dep_rt.map_or(it.dep_sched.get(), RtEpoch::get) - day_anchor) as f64 / 60.0
            } else {
                (it.dep_sched.get() - day_anchor) as f64 / 60.0
            };
            let (effective_dep_min, effective_arr_min, effective_duration_min) =
                if it.dep_rt.is_some() || it.arr_rt.is_some() {
                    let dep_eff = it.dep_rt.map_or(it.dep_sched.get(), RtEpoch::get);
                    let arr_eff = it.arr_rt.map_or(it.arr_sched.get(), RtEpoch::get);
                    let d_min = (dep_eff - day_anchor) as f64 / 60.0;
                    let a_min = (arr_eff - day_anchor) as f64 / 60.0;
                    (Some(d_min), Some(a_min), Some((a_min - d_min).max(0.0)))
                } else {
                    (None, None, None)
                };

            let mut leg_pmfs: Vec<Vec<f32>> = Vec::with_capacity(it.legs.len());
            let mut leg_has_non_neg_forecast: Vec<bool> = Vec::with_capacity(it.legs.len());
            for (li, l) in it.legs.iter().enumerate() {
                if !l.has_forecast {
                    leg_pmfs.push(Vec::new());
                    leg_has_non_neg_forecast.push(false);
                    continue;
                }
                let fc = it
                    .transit_keys
                    .get(li)
                    .and_then(|k| forecast.event_forecast(k.journey_uid(), l.alight_seq));
                leg_pmfs.push(fc.map(|f| f.pmf15.to_vec()).unwrap_or_default());
                leg_has_non_neg_forecast
                    .push(fc.is_some_and(|f| f.moln.is_none_or(|m| m.shift_min >= 0.0)));
            }

            let advices = boarding_by_itin
                .get(&it.id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);

            let mut scheduled_wait_min = 0.0f64;
            let mut transfer_nodes = Vec::with_capacity(it.legs.len().saturating_sub(1));
            // Probability of arriving at the next transfer still on plan: origin train ran and
            // every earlier transfer was caught. Turns per-transfer fallback shares into
            // itinerary-wide scenario probabilities (see `build_transfer_fallbacks`).
            let leg_runs_prob = |l: &rtr_routing::LegSummary| -> f64 {
                if l.has_forecast {
                    1.0 - finite_opt(l.p_cancel).unwrap_or(0.0).clamp(0.0, 1.0)
                } else {
                    1.0
                }
            };
            let mut reach_prob = it.legs.first().map_or(1.0, leg_runs_prob);
            for (ti, pair) in it.legs.windows(2).enumerate() {
                let (Some(prev), Some(next)) = (pair.first(), pair.get(1)) else {
                    continue;
                };
                let wait_min =
                    ((next.sched_dep.get() - prev.sched_arr.get()) as f64 / 60.0).max(0.0);
                scheduled_wait_min += wait_min;
                let scheduled_buffer_min = wait_min.round() as i64;
                let effective_buffer_min = if prev.rt_arr.is_some() || next.rt_dep.is_some() {
                    let arr_eff = prev.rt_arr.map_or(prev.sched_arr.get(), RtEpoch::get);
                    let dep_eff = next.rt_dep.map_or(next.sched_dep.get(), RtEpoch::get);
                    Some(((dep_eff - arr_eff) as f64 / 60.0).round() as i64)
                } else {
                    None
                };
                let raw_walk_sec = if next.base_transfer_walk_before_sec > 0 {
                    next.base_transfer_walk_before_sec
                } else {
                    next.transfer_walk_before_sec
                };
                let is_user_override = next.is_user_override && !next.is_stay_seated_from_prev;
                let default_walk_min = if is_user_override {
                    (f64::from(next.default_transfer_walk_before_sec) / 60.0).round() as i64
                } else {
                    (f64::from(raw_walk_sec) / 60.0).round() as i64
                };
                let scaled_walk_sec = if next.is_stay_seated_from_prev || raw_walk_sec == 0 {
                    0
                } else {
                    rtr_routing::scale_intermediate_transfer_sec(raw_walk_sec, route.walk_pace, 1.0)
                };
                let min_transfer_min = (f64::from(scaled_walk_sec) / 60.0).round() as i64;
                let floor_walk_min = if next.is_stay_seated_from_prev {
                    None
                } else {
                    hub_transfers.and_then(|ht| {
                        let (_, floor_sec) = ht.resolve_same_cluster(
                            tt,
                            rtr_timetable::StopIdx(prev.alight_stop_idx),
                            rtr_timetable::StopIdx(next.board_stop_idx),
                        )?;
                        Some((f64::from(floor_sec) / 60.0).round() as i64)
                    })
                }
                // A deliberate user walk below the hub floor lowers the reported floor.
                .map(|f| {
                    if is_user_override {
                        f.min(min_transfer_min)
                    } else {
                        f
                    }
                });
                let override_key = if next.is_stay_seated_from_prev {
                    None
                } else {
                    match (
                        tt.cluster_of(rtr_timetable::StopIdx(prev.alight_stop_idx)),
                        tt.cluster_of(rtr_timetable::StopIdx(next.board_stop_idx)),
                    ) {
                        (Some(a), Some(b)) if a == b => {
                            rtr_routing::override_key_for_cluster(tt, hub_transfers, a)
                        }
                        (Some(a), Some(b)) => {
                            let same_hub = hub_transfers.is_some_and(|ht| {
                                matches!(
                                    (ht.hub_key_of(a), ht.hub_key_of(b)),
                                    (Some(ka), Some(kb)) if ka == kb
                                )
                            });
                            if same_hub {
                                let oa =
                                    rtr_routing::override_key_for_cluster(tt, hub_transfers, a);
                                let ob =
                                    rtr_routing::override_key_for_cluster(tt, hub_transfers, b);
                                oa.filter(|k| ob.as_ref() == Some(k))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                };
                let prev_has_non_neg_forecast =
                    leg_has_non_neg_forecast.get(ti).copied().unwrap_or(false);
                let credited_buffer_min = compute_credited_buffer_min(
                    prev.sched_arr.get(),
                    prev.rt_arr.map(RtEpoch::get),
                    prev_has_non_neg_forecast,
                    next.sched_dep.get(),
                    next.rt_dep.map(RtEpoch::get),
                    next.dep_delay_sec,
                    effective_buffer_min.unwrap_or(scheduled_buffer_min),
                );
                // Slack the model grants before a missed transfer: uses the credited (not the
                // announced) departure delay so it agrees with `catch_prob`. Keep the raw
                // signed slack for `build_transfer_fallbacks` so already-missed transfers
                // (`credited_buffer < min_transfer_min`) report `min_trigger_delay_min = 0`
                // and include the `[0, 1]` PMF bin instead of jumping to `If +1..`.
                let raw_max_catch_delay_min = credited_buffer_min
                    .or(effective_buffer_min)
                    .unwrap_or(scheduled_buffer_min)
                    - min_transfer_min;
                let max_catch_delay_min = raw_max_catch_delay_min.max(0);
                let catch_prob = if it.metrics.has_forecast {
                    it.metrics
                        .transfer_catch_probs
                        .get(ti)
                        .copied()
                        .and_then(|p| finite_opt(Some(p)))
                        .or_else(|| {
                            (it.transfers == 1)
                                .then(|| finite_opt(it.metrics.prob_no_missed_transfer))
                                .flatten()
                        })
                } else {
                    None
                };
                let tn_boarding_suggestion = if next.is_stay_seated_from_prev
                    || prev.rt_state.is_unavailable()
                    || next.rt_state.is_unavailable()
                {
                    None
                } else {
                    advices.get(ti).and_then(|a| a.boarding_suggestion.clone())
                };
                let guided_catch_prob = if it.metrics.has_forecast
                    && !is_user_override
                    && tn_boarding_suggestion.is_some()
                {
                    it.metrics
                        .guided_transfer_catch_probs
                        .get(ti)
                        .copied()
                        .flatten()
                        .and_then(|p| finite_opt(Some(p)))
                } else {
                    None
                };
                let prev_pmf = leg_pmfs.get(ti).map(Vec::as_slice).unwrap_or(&[]);
                let fallbacks = build_transfer_fallbacks(
                    tt,
                    Some(overlay),
                    route,
                    &cluster_index,
                    hub_fallbacks,
                    it,
                    prev,
                    next,
                    prev_pmf,
                    prev.has_forecast,
                    min_transfer_min,
                    raw_max_catch_delay_min,
                    day_anchor,
                    catch_prob,
                    reach_prob,
                );
                reach_prob *= catch_prob.unwrap_or(1.0).clamp(0.0, 1.0) * leg_runs_prob(next);
                let prev_to_name = resolve_display_stop_name(
                    tt,
                    Some(rtr_timetable::StopIdx(prev.alight_stop_idx)),
                    &prev.to_name,
                );
                let next_from_name = resolve_display_stop_name(
                    tt,
                    Some(rtr_timetable::StopIdx(next.board_stop_idx)),
                    &next.from_name,
                );
                transfer_nodes.push(TransferNodeApiView {
                    station_id: prev.to_stop.clone(),
                    station_name: prev_to_name.clone(),
                    from_station_id: prev.to_stop.clone(),
                    from_station_name: prev_to_name,
                    to_station_id: next.from_stop.clone(),
                    to_station_name: next_from_name,
                    scheduled_buffer_min,
                    effective_buffer_min,
                    credited_buffer_min,
                    min_transfer_min,
                    default_walk_min,
                    floor_walk_min,
                    max_catch_delay_min,
                    catch_prob,
                    is_user_override,
                    override_key,
                    boarding_suggestion: tn_boarding_suggestion,
                    guided_catch_prob,
                    is_delayed_earlier_catch: is_delayed_earlier_catch_pair(prev, next),
                    fallbacks,
                });
            }
            if it.metrics.has_forecast {
                cap_fallback_joint_probs(
                    &mut transfer_nodes,
                    it.metrics.prob_no_missed_transfer,
                    it.metrics.prob_origin_cancel,
                );
            }

            let legs = it
                .legs
                .iter()
                .enumerate()
                .map(|(li, l)| {
                    let trip_meta = tt.trip(TripIdx(l.trip_idx));
                    let trip_id = trip_id_string(tt, it, li, l.trip_idx);
                    let raw_trip_id = trip_meta
                        .map(|t| t.gtfs_id.to_string())
                        .unwrap_or_else(|| trip_id.clone());
                    let from_name = resolve_display_stop_name(
                        tt,
                        Some(rtr_timetable::StopIdx(l.board_stop_idx)),
                        &l.from_name,
                    );
                    let to_name = resolve_display_stop_name(
                        tt,
                        Some(rtr_timetable::StopIdx(l.alight_stop_idx)),
                        &l.to_name,
                    );
                    let terminus_name = trip_meta.and_then(|t| {
                        tt.stops_of_trip(TripIdx(l.trip_idx))
                            .last()
                            .and_then(|&s| {
                                tt.stop(s)
                                    .map(|st| resolve_display_stop_name(tt, Some(s), &st.name))
                            })
                            .or_else(|| (!t.headsign.is_empty()).then(|| t.headsign.clone()))
                    });
                    let leg_dep_min = (l.sched_dep.get() - day_anchor).div_euclid(60);
                    let leg_arr_min = (l.sched_arr.get() - day_anchor).div_euclid(60);
                    let live_dep_delay_min = l.dep_delay_sec.map(|s| f64::from(s) / 60.0);
                    let live_arr_delay_min = l.arr_delay_sec.map(|s| f64::from(s) / 60.0);
                    let live_delay_min = live_arr_delay_min.or(live_dep_delay_min);
                    let live_canceled = l.rt_state.is_unavailable();
                    let need_upstream = live_dep_delay_min.is_none()
                        && live_arr_delay_min.is_none()
                        && !live_canceled;
                    let LegTrackInfo {
                        dep_track,
                        arr_track,
                        dep_track_changed,
                        arr_track_changed,
                        upstream_delay_min: live_upstream_delay_min,
                        upstream_station: live_upstream_station,
                    } = lookup_leg_tracks_and_upstream(
                        tt,
                        overlay,
                        TripIdx(l.trip_idx),
                        l.board_seq,
                        l.alight_seq,
                        need_upstream,
                    );
                    let is_telemetry_missing = live_dep_delay_min.is_none()
                        && live_arr_delay_min.is_none()
                        && live_upstream_delay_min.is_none()
                        && !live_canceled;
                    let expected_arr_delay_min =
                        finite_opt(l.expected_delay_min).or(live_arr_delay_min);
                    let arr_delay_pmf = leg_pmfs.get(li).cloned().unwrap_or_default();
                    let advice = advices.get(li);
                    let boarding_suggestion = if live_canceled {
                        None
                    } else {
                        advice.and_then(|a| a.boarding_suggestion.clone())
                    };
                    let portion_warning = if live_canceled {
                        None
                    } else {
                        advice.and_then(|a| a.portion_warning.clone())
                    };
                    let leg_rt_state = if l.rt_state.is_unavailable()
                        || matches!(
                            l.rt_state,
                            RealtimeState::Added
                                | RealtimeState::Duplicated
                                | RealtimeState::TrackChanged
                        ) {
                        l.rt_state
                    } else {
                        match (l.dep_delay_sec, l.arr_delay_sec) {
                            (Some(d), Some(a)) if d > 0 || a > 0 => {
                                RealtimeState::Delayed(d.max(a))
                            }
                            (Some(d), None) if d > 0 => RealtimeState::Delayed(d),
                            (None, Some(a)) if a > 0 => RealtimeState::Delayed(a),
                            (Some(d), Some(a)) if d < 0 || a < 0 => RealtimeState::Early(d.min(a)),
                            (Some(d), None) if d < 0 => RealtimeState::Early(d),
                            (None, Some(a)) if a < 0 => RealtimeState::Early(a),
                            (Some(_), _) | (_, Some(_)) => RealtimeState::Scheduled,
                            (None, None) => l.rt_state,
                        }
                    };
                    LegApiView {
                        trip_idx: l.trip_idx,
                        line_name: dedup_exact_doubled_prefix(&l.line_name),
                        service_class: l.service_class.clone(),
                        is_long_distance: l.is_long_distance,
                        from_stop: l.from_stop.clone(),
                        from_name,
                        to_stop: l.to_stop.clone(),
                        to_name,
                        sched_dep: l.sched_dep,
                        sched_arr: l.sched_arr,
                        rt_dep: l.rt_dep,
                        rt_arr: l.rt_arr,
                        dep_delay_sec: l.dep_delay_sec,
                        arr_delay_sec: l.arr_delay_sec,
                        rt_state: leg_rt_state,
                        track_changed: l.track_changed,
                        is_stay_seated_from_prev: l.is_stay_seated_from_prev,
                        transfer_walk_before_sec: l.transfer_walk_before_sec,
                        has_forecast: l.has_forecast,
                        p_cancel: if l.has_forecast {
                            finite_opt(l.p_cancel)
                        } else {
                            None
                        },
                        p_delay_gt5: if l.has_forecast {
                            finite_opt(l.p_delay_gt5)
                        } else {
                            None
                        },
                        p_delay_gt15: if l.has_forecast {
                            finite_opt(l.p_delay_gt15)
                        } else {
                            None
                        },
                        expected_delay_min: if l.has_forecast {
                            finite_opt(l.expected_delay_min)
                        } else {
                            None
                        },
                        trip_id,
                        raw_trip_id,
                        route_short: effective_train_label(
                            tt,
                            Some(overlay),
                            TripIdx(l.trip_idx),
                            &l.line_name,
                            &l.service_class,
                            l.is_long_distance,
                        ),
                        train_cat: l.service_class.clone(),
                        from_id: l.from_stop.clone(),
                        to_id: l.to_stop.clone(),
                        terminus_name,
                        dep_track,
                        arr_track,
                        dep_track_changed,
                        arr_track_changed,
                        dep_min: leg_dep_min,
                        arr_min: leg_arr_min,
                        scheduled_dep_min: leg_dep_min,
                        scheduled_arr_min: leg_arr_min,
                        live_delay_min,
                        live_dep_delay_min,
                        live_arr_delay_min,
                        live_upstream_delay_min,
                        live_upstream_station,
                        live_canceled,
                        is_ml_forecast: l.has_forecast,
                        forecast_reason: leg_forecast_reason(l, fctx),
                        is_telemetry_missing,
                        expected_dep_delay_min: live_dep_delay_min,
                        expected_arr_delay_min,
                        arr_delay_pmf,
                        to_bottleneck_added_delay: 0.0,
                        to_station_rho: 0.0,
                        is_bottleneck_hub: false,
                        boarding_suggestion,
                        portion_warning,
                        is_delayed_earlier_catch: li > 0
                            && it
                                .legs
                                .get(li - 1)
                                .is_some_and(|prev| is_delayed_earlier_catch_pair(prev, l)),
                    }
                })
                .collect();

            let origin_cancel_fallbacks =
                build_origin_cancel_fallbacks(tt, Some(overlay), route, it, day_anchor);

            let has_fc = it.metrics.has_forecast;
            let fc_opt = |v: Option<f64>| if has_fc { finite_opt(v) } else { None };
            let expected_duration_min = fc_opt(it.metrics.expected_duration_min);
            let p90_duration_min = fc_opt(it.metrics.p90_duration_min);
            let cvar90_duration_min = fc_opt(it.metrics.cvar90_duration_min);
            let entropic_score_min = fc_opt(it.metrics.entropic_score_min);
            let expected_arr_min = expected_duration_min.map(|d| dep_min_local_f64 + d);
            let p90_arr_min = p90_duration_min.map(|d| dep_min_local_f64 + d);
            let cvar90_arr_min = cvar90_duration_min.map(|d| dep_min_local_f64 + d);
            let delta_vs_fastest_min = expected_duration_min
                .zip(fastest_exp_dur)
                .map(|(d, f)| (d - f).max(0.0));
            let metrics = MetricsApiView {
                has_forecast: has_fc,
                expected_arr_min,
                expected_duration_min,
                p10_duration_min: fc_opt(it.metrics.p10_duration_min),
                p50_duration_min: fc_opt(it.metrics.p50_duration_min),
                p80_duration_min: fc_opt(it.metrics.p80_duration_min),
                p90_duration_min,
                p95_duration_min: fc_opt(it.metrics.p95_duration_min),
                cvar90_duration_min,
                entropic_score_min,
                prob_no_missed_transfer: fc_opt(it.metrics.prob_no_missed_transfer),
                prob_origin_cancel: fc_opt(it.metrics.prob_origin_cancel),
                prob_on_time_10m: fc_opt(it.metrics.prob_on_time_10m),
                prob_on_time_15m: fc_opt(it.metrics.prob_on_time_15m),
                prob_zugbindung_lifted_20m: fc_opt(it.metrics.prob_zugbindung_lifted_20m),
                prob_fahrgastrechte_60m: fc_opt(it.metrics.prob_fahrgastrechte_60m),
                p90_arr_min,
                cvar90_arr_min,
                delta_vs_fastest_min,
                prob_within_fastest_20m: None,
                prob_arrive_by_deadline: fc_opt(it.metrics.prob_arrive_by_deadline),
                is_pareto_optimal: false,
                is_fsd_dominated: false,
                fsd_dominated_by: None,
                arrival_peaks: Vec::new(),
            };
            let plan_sched_arr_min = plan_arrival_min(it, day_anchor);
            let is_canceled = it.legs.iter().any(|l| l.rt_state.is_unavailable());
            let canceled_reason = is_canceled.then_some("Canceled or skipped in live feed");
            let canceled_source = is_canceled.then_some("live_feed");
            let (forecast_status, forecast_opens_in_min) = itinerary_forecast_status(it, fctx);
            let score = if is_canceled {
                None
            } else {
                metrics.entropic_score_min
            };
            (
                ItineraryApiView {
                    id: it.id.clone(),
                    dep_sched: it.dep_sched,
                    arr_sched: it.arr_sched,
                    dep_rt: it.dep_rt,
                    arr_rt: it.arr_rt,
                    dep_min: dep_min_local,
                    arr_min: arr_min_local,
                    scheduled_duration_min: it.scheduled_duration_min,
                    origin_access_sec: it.origin_access_sec,
                    dest_access_sec: it.dest_access_sec,
                    transfers: it.transfers,
                    from_static_pass: it.from_static_pass,
                    transit_keys: it.transit_keys.clone(),
                    legs,
                    metrics,
                    risk_upper_bound: it.risk_upper_bound,
                    scheduled_dep_min: dep_min_local,
                    scheduled_arr_min: arr_min_local,
                    scheduled_wait_min,
                    has_delayed_earlier_catch: it.has_delayed_earlier_catch(),
                    effective_dep_min,
                    effective_arr_min,
                    effective_duration_min,
                    transfer_nodes,
                    origin_cancel_fallbacks,
                    bottleneck_warnings: Vec::new(),
                    is_canceled,
                    canceled_reason,
                    canceled_source,
                    score,
                    forecast_status,
                    forecast_opens_in_min,
                    cascade_scenarios: Vec::new(),
                },
                plan_sched_arr_min,
            )
        })
        .collect();
    let (mut views, plan_sched_arr_mins): (Vec<ItineraryApiView>, Vec<f64>) =
        pairs.drain(..).unzip();
    reconcile_all_views_topologically(
        &mut views,
        &plan_sched_arr_mins,
        deadline_min,
        f64::from(route.theta.max(0.0)),
    );
    let mut views = deduplicate_alias_itinerary_views(views);
    for v in &mut views {
        v.cascade_scenarios = build_cascade_scenarios_for_view(v);
    }
    views
}

fn build_cascade_scenarios_for_view(
    v: &ItineraryApiView,
) -> Vec<crate::planner_views::CascadeScenarioView> {
    let eff_dep = v.effective_dep_min.unwrap_or(v.scheduled_dep_min as f64);
    let eff_arr = v.effective_arr_min.unwrap_or(v.scheduled_arr_min as f64);
    let eff_dur = v
        .effective_duration_min
        .unwrap_or((eff_arr - eff_dep).max(1.0));
    let conv_fb = |fb: &FallbackOptionApiView| crate::planner_views::CascadeFallbackInput {
        next_trip_id: fb.next_trip_id.clone(),
        next_route_short: fb.next_route_short.clone(),
        next_dep_min: fb.next_dep_min,
        next_eff_dep_min: fb.next_eff_dep_min,
        missed_route_short: fb.missed_route_short.clone(),
        missed_dep_min: fb.missed_dep_min,
        scheduled_final_arr_min: fb.scheduled_final_arr_min,
        expected_final_arr_min: fb.expected_final_arr_min,
        later_than_plan_min: fb.later_than_plan_min,
        trigger_prob: fb.trigger_prob,
        joint_prob: fb.joint_prob,
        min_trigger_delay_min: fb.min_trigger_delay_min,
        max_trigger_delay_min: fb.max_trigger_delay_min,
        expected_trigger_arr_min: fb.expected_trigger_arr_min,
        trigger_label: fb.trigger_label.clone(),
        is_delayed_earlier_catch: fb.is_delayed_earlier_catch,
        fallback_legs: fb
            .fallback_legs
            .iter()
            .map(|fl| crate::planner_views::CascadeFallbackLegInput {
                trip_id: fl.trip_id.clone(),
                dep_min: fl.dep_min,
                arr_min: fl.arr_min,
                route_short: fl.route_short.clone(),
                live_dep_delay_min: fl.live_dep_delay_min,
                live_arr_delay_min: fl.live_arr_delay_min,
            })
            .collect(),
    };
    let input = crate::planner_views::CascadeItineraryInput {
        transfers: v.transfers,
        scheduled_arr_min: v.scheduled_arr_min,
        eff_dep_min: eff_dep,
        eff_arr_min: eff_arr,
        eff_dur_min: eff_dur,
        expected_arr_min: v.metrics.expected_arr_min,
        has_delayed_earlier_catch: v.has_delayed_earlier_catch,
        has_forecast: v.metrics.has_forecast,
        forecast_status: v.forecast_status.to_string(),
        prob_no_missed_transfer: v.metrics.prob_no_missed_transfer,
        legs: v
            .legs
            .iter()
            .map(|lg| crate::planner_views::CascadeLegInput {
                trip_id: lg.trip_id.clone(),
                route_short: lg.route_short.clone(),
                eff_dep_min: lg.dep_min as f64 + lg.live_dep_delay_min.unwrap_or(0.0),
                eff_arr_min: lg.arr_min as f64 + lg.live_arr_delay_min.unwrap_or(0.0),
                live_canceled: lg.live_canceled,
                has_db_arr_delay: lg.live_arr_delay_min.is_some(),
                p_cancel: lg.p_cancel,
            })
            .collect(),
        transfer_nodes: v
            .transfer_nodes
            .iter()
            .map(|tn| crate::planner_views::CascadeTransferInput {
                station_name: tn.station_name.clone(),
                scheduled_buffer_min: tn.scheduled_buffer_min,
                effective_buffer_min: tn.effective_buffer_min,
                min_transfer_min: tn.min_transfer_min,
                catch_prob: tn.catch_prob,
                fallbacks: tn.fallbacks.iter().map(conv_fb).collect(),
            })
            .collect(),
        origin_cancel_fallbacks: v.origin_cancel_fallbacks.iter().map(conv_fb).collect(),
    };
    crate::planner_views::build_cascade_scenarios(&input)
}

fn compute_pruned_by(
    views: &[ItineraryApiView],
    best_tradeoff_id: Option<&str>,
    deadline_min: Option<f64>,
) -> BTreeMap<String, crate::planner_views::PrunedWitnessView> {
    let inputs: Vec<crate::planner_views::PruneCandidateInput> = views
        .iter()
        .map(|v| {
            let eff_arr = v.effective_arr_min.unwrap_or(v.scheduled_arr_min as f64);
            let eff_dep = v.effective_dep_min.unwrap_or(v.scheduled_dep_min as f64);
            crate::planner_views::PruneCandidateInput {
                id: v.id.clone(),
                dep_min: v.dep_min,
                scheduled_arr_min: v.scheduled_arr_min,
                eff_arr_min: eff_arr,
                eff_dur_min: v
                    .effective_duration_min
                    .unwrap_or((eff_arr - eff_dep).max(1.0)),
                transfers: v.transfers,
                is_canceled: v.is_canceled,
                has_delayed_earlier_catch: v.has_delayed_earlier_catch,
                prob_no_missed_transfer: v.metrics.prob_no_missed_transfer,
                prob_arrive_by_deadline: v.metrics.prob_arrive_by_deadline,
                expected_arr_min: v.metrics.expected_arr_min,
                cvar90_arr_min: v.metrics.cvar90_arr_min,
                expected_duration_min: v.metrics.expected_duration_min,
                legs: v
                    .legs
                    .iter()
                    .map(|l| crate::planner_views::PruneLegInput {
                        trip_id: l.trip_id.clone(),
                        live_canceled: l.live_canceled,
                        p_cancel: l.p_cancel,
                        live_delay_min: l.live_delay_min,
                        expected_arr_delay_min: l.expected_arr_delay_min,
                    })
                    .collect(),
                transfer_nodes: v
                    .transfer_nodes
                    .iter()
                    .map(|tn| crate::planner_views::PruneTransferInput {
                        effective_buffer_min: tn.effective_buffer_min,
                        scheduled_buffer_min: tn.scheduled_buffer_min,
                        floor_walk_min: tn.floor_walk_min,
                        min_transfer_min: tn.min_transfer_min,
                        catch_prob: tn.catch_prob,
                        top_fallback_trip_id: tn
                            .fallbacks
                            .iter()
                            .filter(|fb| fb.joint_prob > 0.0 || fb.trigger_prob > 0.0)
                            .max_by(|x, y| {
                                x.joint_prob
                                    .total_cmp(&y.joint_prob)
                                    .then_with(|| x.trigger_prob.total_cmp(&y.trigger_prob))
                            })
                            .map(|fb| fb.next_trip_id.clone()),
                    })
                    .collect(),
            }
        })
        .collect();
    crate::planner_views::prune_slower_connections(&inputs, best_tradeoff_id, deadline_min)
}

/// Returns `true` only when a leg carries a genuinely active live RT observation
/// (non-zero delay/early shift, shifted `rt_* != sched_*`, cancellation/skip, or
/// track change). Stray `0/0` `Scheduled` entries on future service dates return
/// `false` so global today stats never leak onto tomorrow's query.
fn leg_has_active_live_rt(l: &LegApiView) -> bool {
    l.track_changed
        || l.dep_delay_sec.is_some_and(|d| d != 0)
        || l.arr_delay_sec.is_some_and(|d| d != 0)
        || l.rt_dep.is_some_and(|r| r.get() != l.sched_dep.get())
        || l.rt_arr.is_some_and(|r| r.get() != l.sched_arr.get())
        || matches!(l.rt_state, rtr_core::RealtimeState::Delayed(d) if d != 0)
        || matches!(l.rt_state, rtr_core::RealtimeState::Early(d) if d != 0)
        || matches!(
            l.rt_state,
            rtr_core::RealtimeState::Cancelled
                | rtr_core::RealtimeState::Skipped
                | rtr_core::RealtimeState::TrackChanged
        )
}

/// Counts `(matched_trips, delayed_trips, canceled_trips)` strictly for
/// `target_date` from `overlay.trips`, ignoring stray `0/0` `Scheduled` entries
/// so future-date `live` summaries never leak today's global feed totals.
fn count_overlay_trips_for_date(
    tt: &Timetable,
    overlay: &RtOverlay,
    target_date: NaiveDate,
) -> (u64, u64, u64) {
    let mut matched = 0u64;
    let mut delayed = 0u64;
    let mut canceled = 0u64;
    for (&trip_idx, tr) in &overlay.trips {
        if tt
            .trip(trip_idx)
            .is_none_or(|t| t.service_date != target_date)
        {
            continue;
        }
        let is_canceled = tr.state.is_unavailable();
        let is_delayed = !is_canceled
            && (tr.trip_delay_sec.is_some_and(|d| d > 0)
                || tr.stop_events.iter().any(|e| {
                    !e.is_unavailable()
                        && (e.dep_delay_sec.is_some_and(|d| d > 0)
                            || e.arr_delay_sec.is_some_and(|d| d > 0))
                }));
        let has_active_obs = is_canceled
            || is_delayed
            || tr.trip_delay_sec.is_some_and(|d| d != 0)
            || tr.stop_events.iter().any(|e| {
                e.track_changed
                    || e.is_unavailable()
                    || e.dep_delay_sec.is_some_and(|d| d != 0)
                    || e.arr_delay_sec.is_some_and(|d| d != 0)
            });
        if has_active_obs {
            matched = matched.saturating_add(1);
        }
        if is_delayed {
            delayed = delayed.saturating_add(1);
        }
        if is_canceled {
            canceled = canceled.saturating_add(1);
        }
    }
    (matched, delayed, canceled)
}

/// Scopes `live` summary counts to `q_date` whenever the queried service date
/// is not Berlin `today`, preventing today's global feed totals from leaking
/// onto past or future dates (including empty `n=0` queries).
fn apply_non_today_live_scoping(
    live: &mut LiveOverlayBody,
    tt: &Timetable,
    overlay: &RtOverlay,
    today: Option<NaiveDate>,
    date_str: &str,
    any_leg_has_live_rt: bool,
) {
    let non_today_query_date = today
        .zip(NaiveDate::parse_from_str(date_str, "%Y-%m-%d").ok())
        .and_then(|(t, q_date)| (q_date != t).then_some(q_date));
    if let Some(q_date) = non_today_query_date {
        if !any_leg_has_live_rt && live.simulated_trip_ids.is_empty() {
            live.last_refresh_source = "none";
            live.matched_trips = 0;
            live.delayed_trips = 0;
            live.canceled_trips = 0;
        } else {
            let (d_matched, d_delayed, d_canceled) =
                count_overlay_trips_for_date(tt, overlay, q_date);
            live.matched_trips = d_matched;
            live.delayed_trips = d_delayed;
            live.canceled_trips = d_canceled;
            if d_matched == 0 && live.simulated_trip_ids.is_empty() {
                live.last_refresh_source = "none";
            }
        }
    }
}

fn map_snapshot_err(e: SnapshotError) -> ApiError {
    match e {
        SnapshotError::Unloaded => ApiError::Unavailable("timetable not loaded".to_string()),
        SnapshotError::Busy => ApiError::Unavailable("timetable swap in progress".to_string()),
    }
}

pub(crate) fn snapshot_or_err(state: &AppState) -> Result<WorldSnapshot, ApiError> {
    state.world.snapshot().map_err(map_snapshot_err)
}

/// `POST /api/route` — body is a typed [`QueryRequest`] (strict; `400` on any
/// decode or validation failure).
pub async fn route_post(State(state): Shared, headers: HeaderMap, body: Bytes) -> Response {
    let outcome = async {
        let snapshot = snapshot_or_err(&state)?;
        let req: QueryRequest = serde_json::from_slice(&body)
            .map_err(|e| ApiError::BadRequest(format!("invalid QueryRequest JSON: {e}")))?;
        execute_route(&state, snapshot, req, Vec::new(), None, &headers, false).await
    }
    .await;
    finish(&state, outcome)
}

/// `GET /api/route?from=&to=&...` — adapter mapped into [`QueryRequest`].
pub async fn route_get(
    State(state): Shared,
    headers: HeaderMap,
    Query(pairs): Query<Vec<(String, String)>>,
) -> Response {
    let outcome = async {
        let params = RouteParams::from_pairs(&pairs);
        let snapshot = snapshot_or_err(&state)?;
        let req = build_query_request(&snapshot.timetable, &params, state.now())?;
        let hub_walks = parse_hub_walks(params.hub_walks.as_deref())?;
        // `build_query_request` already validated the format of `date`.
        let requested_date = params
            .date
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .and_then(|raw| NaiveDate::parse_from_str(raw, "%Y-%m-%d").ok());
        execute_route(
            &state,
            snapshot,
            req,
            hub_walks,
            requested_date,
            &headers,
            true,
        )
        .await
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

struct SimulatedRt {
    overlay: Arc<RtOverlay>,
    extra_routes: Arc<OverlayExtraRoutes>,
    route_max_pos_delay: Arc<Vec<i32>>,
    route_max_neg_delay: Arc<Vec<i32>>,
    cancelled_trips: u64,
    simulated_trip_ids: Vec<String>,
    simulated_trip_idxs: HashSet<u32>,
    simulated_juids: HashSet<String>,
}

fn build_simulated_rt(
    snapshot: &WorldSnapshot,
    sims: &[SimAdjustment],
    now: EpochSec,
) -> SimulatedRt {
    let mut overlay = (*snapshot.overlay).clone();
    let tt = &snapshot.timetable;
    let mut simulated_trip_ids = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut simulated_trip_idxs = HashSet::new();
    let mut simulated_juids = HashSet::new();
    let mut simulated_added_rt_ids = HashSet::new();

    for adj in sims {
        let mut matched_tidxs: Vec<TripIdx> = TripId::new(&adj.trip_id)
            .ok()
            .map(|tid| tt.trip_instances(&tid).to_vec())
            .unwrap_or_default();
        if matched_tidxs.is_empty()
            && let Ok(juid) = JourneyUidV2::parse(&adj.trip_id)
            && let Some(list) = snapshot.trips_by_juid.get(&juid)
        {
            matched_tidxs.extend_from_slice(list);
            simulated_juids.insert(juid.to_string());
        }

        let mut matched_added = false;
        for added in &mut overlay.added_trips {
            if added.rt_trip_id.as_str() == adj.trip_id {
                matched_added = true;
                simulated_added_rt_ids.insert(added.rt_trip_id.as_str().to_string());
                if adj.cancel {
                    added.state = RealtimeState::Cancelled;
                    for ev in &mut added.rt_events {
                        *ev = StopEventRt {
                            arr_delay_sec: None,
                            dep_delay_sec: None,
                            state: RealtimeState::Cancelled,
                            track_changed: ev.track_changed,
                            uncertainty_sec: None,
                        };
                    }
                } else {
                    let delay_sec = adj.delay_min.unwrap_or(0) * 60;
                    let state = if delay_sec > 0 {
                        RealtimeState::Delayed(delay_sec)
                    } else if delay_sec < 0 {
                        RealtimeState::Early(delay_sec)
                    } else {
                        RealtimeState::Scheduled
                    };
                    added.state = state;
                    for ev in &mut added.rt_events {
                        if !ev.is_unavailable() {
                            ev.arr_delay_sec = Some(delay_sec);
                            ev.dep_delay_sec = Some(delay_sec);
                            ev.state = state;
                        }
                    }
                }
            }
        }

        if matched_tidxs.is_empty() && !matched_added {
            continue;
        }
        if seen_ids.insert(adj.trip_id.clone()) {
            simulated_trip_ids.push(adj.trip_id.clone());
        }

        for tidx in matched_tidxs {
            simulated_trip_idxs.insert(tidx.0);
            let existing = overlay.trip_rt(tidx).cloned();
            let (
                track_overrides,
                platform_ifopt_overrides,
                coupling_hints,
                vehicle_sequence_available,
                train_number_override,
            ) = match existing.as_ref() {
                Some(tr) => (
                    tr.track_overrides.clone(),
                    tr.platform_ifopt_overrides.clone(),
                    tr.coupling_hints.clone(),
                    tr.vehicle_sequence_available,
                    tr.train_number_override.clone(),
                ),
                None => (Vec::new(), Vec::new(), Vec::new(), None, None),
            };
            let base_ov = existing.clone().unwrap_or(rtr_timetable::TripRt::NO_DATA);
            if adj.cancel {
                overlay.set_trip(
                    tidx,
                    rtr_timetable::TripRt {
                        trip_delay_sec: None,
                        state: RealtimeState::Cancelled,
                        stop_events: Vec::new(),
                        update_ts: Some(now),
                        track_overrides,
                        platform_ifopt_overrides,
                        coupling_hints,
                        vehicle_sequence_available,
                        train_number_override,
                        ..base_ov
                    },
                );
            } else {
                let delay_sec = adj.delay_min.unwrap_or(0) * 60;
                let state = if delay_sec > 0 {
                    RealtimeState::Delayed(delay_sec)
                } else if delay_sec < 0 {
                    RealtimeState::Early(delay_sec)
                } else {
                    RealtimeState::Scheduled
                };
                let stop_events = match existing {
                    Some(tr) if tr.stop_events.iter().any(|ev| ev.is_unavailable()) => tr
                        .stop_events
                        .into_iter()
                        .map(|ev| {
                            if ev.is_unavailable() {
                                ev
                            } else {
                                StopEventRt {
                                    arr_delay_sec: Some(delay_sec),
                                    dep_delay_sec: Some(delay_sec),
                                    state,
                                    track_changed: ev.track_changed,
                                    uncertainty_sec: ev.uncertainty_sec,
                                }
                            }
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                overlay.set_trip(
                    tidx,
                    rtr_timetable::TripRt {
                        trip_delay_sec: Some(delay_sec),
                        state,
                        stop_events,
                        update_ts: Some(now),
                        track_overrides,
                        platform_ifopt_overrides,
                        coupling_hints,
                        vehicle_sequence_available,
                        train_number_override,
                        ..base_ov
                    },
                );
            }
        }
    }

    overlay.rebuild_fast_index(tt.n_trips());
    let extra_routes = OverlayExtraRoutes::build(tt, &overlay);
    if !simulated_added_rt_ids.is_empty() {
        let base_t = tt.n_trips() as u32;
        for (ei, &raw_idx) in extra_routes.extra_trip_indices.iter().enumerate() {
            if overlay
                .added_trips
                .get(raw_idx)
                .is_some_and(|a| simulated_added_rt_ids.contains(a.rt_trip_id.as_str()))
            {
                simulated_trip_idxs.insert(base_t.saturating_add(ei as u32));
            }
        }
    }
    let (route_max_pos_delay, route_max_neg_delay) = compute_route_delay_bounds(tt, &overlay);
    let cancelled_trips = overlay.count_cancelled();
    SimulatedRt {
        overlay: Arc::new(overlay),
        extra_routes: Arc::new(extra_routes),
        route_max_pos_delay: Arc::new(route_max_pos_delay),
        route_max_neg_delay: Arc::new(route_max_neg_delay),
        cancelled_trips,
        simulated_trip_ids,
        simulated_trip_idxs,
        simulated_juids,
    }
}

/// Truncates `kept` to `effective_limit` while allowing up to `effective_limit / 4`
/// (gated to `effective_limit >= 10` so tight caps like `limit=5` never drop
/// viable options) earliest primary live-canceled representatives — the single
/// best per `(scheduled_dep_min, scheduled_arr_min)` slot (fewest transfers,
/// shortest scheduled duration, then `id`) — to compete normally on arrival
async fn execute_route(
    state: &Arc<AppState>,
    snapshot: WorldSnapshot,
    req: QueryRequest,
    requested_hub_walks: Vec<(String, u32)>,
    requested_date: Option<NaiveDate>,
    req_headers: &HeaderMap,
    allow_etag: bool,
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
    let (mut date, mut day_anchor) = origin_date_and_anchor(
        &snapshot.timetable,
        &req.origin,
        req.min_dep.get(),
        requested_date,
    )?;
    let target_date = requested_date.or_else(|| NaiveDate::parse_from_str(&date, "%Y-%m-%d").ok());
    let primary_dates = snapshot.timetable.primary_service_dates();
    let in_primary =
        primary_dates.is_empty() || target_date.is_some_and(|d| primary_dates.contains(&d));
    let horizon_candidate = if !in_primary {
        target_date.and_then(|d| {
            state
                .world
                .horizon()
                .filter(|h| h.covers_date(d))
                .map(|h| (h, d))
        })
    } else {
        None
    };
    let is_horizon = horizon_candidate.is_some();
    let forecast_warming = if is_horizon {
        false
    } else {
        !state.world.far_tier_ready()
    };
    let future_scorer = state.future_forecast_scorer();
    let future_bundle_tag = future_scorer
        .as_deref()
        .and_then(FutureForecastScorer::bundle_sha256)
        .map_or_else(
            || "none".to_string(),
            |sha| sha.chars().take(12).collect::<String>(),
        );
    let route_etag = if allow_etag && req.sim.is_empty() {
        let qh = route_query_hash(&req, &requested_hub_walks, &date);
        let etag = if let Some((ref h, _)) = horizon_candidate {
            use rtr_routing::ForecastSource;
            let fc_avail = u8::from(
                snapshot.forecast.meta().availability
                    == rtr_routing::ForecastAvailability::Available,
            );
            format!(
                "W/\"{}-h{}-f{}-{fc_avail}-{future_bundle_tag}-{qh}\"",
                state.world.boot_id(),
                h.generation(),
                snapshot.generations.forecast,
            )
        } else {
            format!(
                "W/\"{}-{}-{}-{}-{}-{}-{future_bundle_tag}-{qh}\"",
                state.world.boot_id(),
                snapshot.generations.timetable,
                snapshot.generations.overlay,
                snapshot.generations.forecast,
                state.world.calib_wal_offset(),
                u8::from(forecast_warming),
            )
        };
        if if_none_match_matches(req_headers, &etag) {
            return Ok(not_modified_response(&etag));
        }
        Some(etag)
    } else {
        None
    };

    // Backpressure: never queue unboundedly behind the routing pool.
    let permit = Arc::clone(&state.route_gate)
        .try_acquire_owned()
        .map_err(|_| ApiError::Overloaded)?;
    let now = state.now();
    let started = Instant::now();

    let (snapshot, req, permit, horizon_day) = if let Some((horizon, h_date)) = horizon_candidate {
        let include_next_day = req.max_dep.get() >= day_anchor.saturating_add(86_400);
        let state_for_horizon = Arc::clone(state);
        let primary_tt = Arc::clone(&snapshot.timetable);
        let base_fc = Arc::clone(&snapshot.forecast);
        let orig_req = req;
        let h_clone = Arc::clone(&horizon);
        let (h_snap, h_req, permit, day) = tokio::task::spawn_blocking(move || {
            let (tt_cfg, pl, expected_epoch) = state_for_horizon
                .world
                .horizon_configs_for(&h_clone)
                .map_err(map_snapshot_err)?;
            let day = h_clone.get_or_materialize_at_epoch(
                h_date,
                include_next_day,
                tt_cfg.as_deref(),
                pl.as_ref(),
                Some(expected_epoch),
            )?;
            let h_origin = crate::horizon::resolve_cluster_on_horizon(
                &primary_tt,
                &orig_req.origin,
                &day.timetable,
            )
            .ok_or_else(|| {
                ApiError::NotFound(format!(
                    "origin cluster {} not found in future timetable for {}",
                    orig_req.origin, h_date
                ))
            })?;
            let h_dest = crate::horizon::resolve_cluster_on_horizon(
                &primary_tt,
                &orig_req.destination,
                &day.timetable,
            )
            .ok_or_else(|| {
                ApiError::NotFound(format!(
                    "destination cluster {} not found in future timetable for {}",
                    orig_req.destination, h_date
                ))
            })?;
            let mut mapped_req = orig_req;
            mapped_req.origin = h_origin;
            mapped_req.destination = h_dest;
            Ok::<_, ApiError>((
                h_clone.snapshot_for_day(&day, now, Some(&base_fc)),
                mapped_req,
                permit,
                day,
            ))
        })
        .await
        .map_err(|e| ApiError::Internal(format!("horizon task failed: {e}")))??;
        let (hd, ha) = origin_date_and_anchor(
            &h_snap.timetable,
            &h_req.origin,
            h_req.min_dep.get(),
            requested_date,
        )?;
        date = hd;
        day_anchor = ha;
        (h_snap, h_req, permit, Some(day))
    } else {
        (snapshot, req, permit, None)
    };

    // Per-request overlay of user transfer-walk overrides (`hub_walks`) resolved onto
    // clusters; empty for the common case. Never stored on shared state.
    let user_walks = Arc::new(UserHubWalks::resolve(
        &snapshot.timetable,
        snapshot.hub_transfers.as_deref(),
        &requested_hub_walks,
    ));
    let has_user_walks = !user_walks.is_empty();
    let job_user_walks = Arc::clone(&user_walks);

    const MAX_API_ITINERARIES: usize = 40;
    let effective_limit = req.limit.unwrap_or(MAX_API_ITINERARIES);
    let has_sim = !req.sim.is_empty();

    struct PhaseTimings {
        corridor_ms: f64,
        discover_ms: f64,
        prune_ms: f64,
        mc_ms: f64,
        hub_fallback_ms: f64,
        n_raw: usize,
        n_pruned: usize,
    }

    let job_state = Arc::clone(state);
    let job_snapshot = snapshot.clone();
    let job_req = req.clone();
    let job_future_scorer = future_scorer;
    let job_horizon_day = horizon_day;
    let job_primary_epoch = if is_horizon { 0 } else { state.world.epoch() };
    let (
        route,
        boarding_by_itin,
        phase_timings,
        anchored_overrides,
        hub_fallbacks,
        effective_overlay,
        sim_cancelled,
        simulated_trip_ids,
    ) = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let sim_rt = if has_sim {
            Some(build_simulated_rt(&job_snapshot, &job_req.sim, now))
        } else {
            None
        };
        let (
            job_overlay,
            job_extra,
            job_pos,
            job_neg,
            sim_cancelled,
            simulated_trip_ids,
            job_sim_trip_idxs,
            job_sim_juids,
        ) = match sim_rt {
            Some(s) => (
                s.overlay,
                s.extra_routes,
                s.route_max_pos_delay,
                s.route_max_neg_delay,
                Some(s.cancelled_trips),
                s.simulated_trip_ids,
                s.simulated_trip_idxs,
                s.simulated_juids,
            ),
            None => (
                Arc::clone(&job_snapshot.overlay),
                Arc::clone(&job_snapshot.extra_routes),
                Arc::clone(&job_snapshot.route_max_pos_delay),
                Arc::clone(&job_snapshot.route_max_neg_delay),
                None,
                Vec::new(),
                HashSet::new(),
                HashSet::new(),
            ),
        };
        let t_corr = Instant::now();
        let view = TimetableRtView::new_cached(
            &job_snapshot.timetable,
            &job_overlay,
            &job_snapshot.coupling_index,
            &job_extra,
            &job_pos,
            &job_neg,
        )
        .with_hub_transfers(job_snapshot.hub_transfers.as_deref())
        .with_user_hub_walks(has_user_walks.then_some(&*job_user_walks))
        .with_platform_layouts(job_snapshot.platform_layouts.as_deref())
        .with_trip_juids(Some(&job_snapshot.trip_juids));
        let dest_key = job_req.destination.canonical_key();
        let bypass_corridor_cache = has_user_walks || has_sim;
        let corridor = if job_state.routing_config.raptor.enable_corridor_pruning {
            // Requests WITH user walk overrides or stateless `sim` bypass `CorridorCache`
            // entirely (neither read nor written): the cache key is `(destination, mode)`.
            let cached = if bypass_corridor_cache {
                None
            } else {
                job_snapshot.corridor_cache.get(&dest_key, job_req.mode)
            };
            if let Some(cached) = cached {
                Some(cached)
            } else {
                let built = match job_snapshot.static_corridors.for_mode(job_req.mode) {
                    Some(static_g) if !has_sim => {
                        Arc::new(compute_backward_corridor_bound_with_static(
                            &view,
                            &static_g,
                            &job_req.destination,
                            job_state.routing_config.raptor.corridor_config,
                        ))
                    }
                    _ => Arc::new(compute_backward_corridor_bound(
                        &view,
                        &job_req.destination,
                        job_req.mode,
                        job_state.routing_config.raptor.corridor_config,
                    )),
                };
                if !bypass_corridor_cache {
                    job_snapshot
                        .corridor_cache
                        .insert(dest_key, job_req.mode, Arc::clone(&built));
                }
                Some(built)
            }
        } else {
            None
        };
        let corridor_ms = t_corr.elapsed().as_secs_f64() * 1e3;
        let mut routing_cfg = (*job_state.routing_config).clone();
        if job_req.deadline_min.is_some() {
            routing_cfg.day_anchor = Some(EpochSec::new(day_anchor));
        }
        let forecast = Arc::clone(&job_snapshot.forecast);
        let noop_formation = NoopFormationProvider;
        let boarding_ctx = job_snapshot.platform_layouts.as_deref().map(|pl| {
            BoardingScoringContext::new(&view, pl, &noop_formation)
                .with_hub_transfers(job_snapshot.hub_transfers.as_deref())
        });
        let (cands, advices_per_cand, discover_ms, prune_ms, n_raw, n_pruned) =
            job_state.pool.install(|| -> Result<_, ApiError> {
                let t_disc = Instant::now();
                let mut cands = discover_candidates_with_corridor(
                    &view,
                    &*forecast,
                    &job_req,
                    &routing_cfg.raptor,
                    corridor.as_deref(),
                )?;
                let discover_ms = t_disc.elapsed().as_secs_f64() * 1e3;
                let n_raw = cands.len();
                let t_prune = Instant::now();
                let pre_mc_cap = MAX_PRE_MC_CANDIDATES.max(effective_limit);
                let has_resolved_sim = !job_sim_trip_idxs.is_empty() || !job_sim_juids.is_empty();
                if pre_mc_cap <= MAX_PRE_MC_CANDIDATES && !has_resolved_sim {
                    prune_candidates_pre_mc(&mut cands);
                } else {
                    prune_candidates_pre_mc_to_cap(
                        &mut cands,
                        pre_mc_cap,
                        &job_sim_trip_idxs,
                        &job_sim_juids,
                    );
                }
                let prune_ms = t_prune.elapsed().as_secs_f64() * 1e3;
                let n_pruned = cands.len();
                let advices_per_cand: Vec<Vec<LegBoardingAdvice>> = match boarding_ctx.as_ref() {
                    Some(bctx) => cands
                        .iter()
                        .map(|cand| {
                            compute_itinerary_boarding_advice(bctx, &cand.legs, job_req.walk_pace)
                        })
                        .collect(),
                    None => Vec::new(),
                };
                Ok((
                    cands,
                    advices_per_cand,
                    discover_ms,
                    prune_ms,
                    n_raw,
                    n_pruned,
                ))
            })?;
        // Run on-demand future ML scoring outside `job_state.pool.install(...)` so
        // blocking on `RtrmEngine`'s dedicated rayon pool never ties up a routing worker.
        let t_mc = Instant::now();
        let future_cache_ref = match job_horizon_day.as_deref() {
            Some(day) => Some(&day.future_forecasts),
            None => Some(job_state.world.future_forecasts()),
        };
        let future_lock_ref = match job_horizon_day.as_deref() {
            Some(day) => Some(&day.future_score_lock),
            None => Some(job_state.world.future_score_lock()),
        };
        let mut combined_overrides = collect_future_forecast_overrides(
            &job_snapshot.timetable,
            &job_snapshot.trip_juids,
            &cands,
            &*forecast,
            job_future_scorer.as_deref(),
            future_cache_ref,
            future_lock_ref,
            job_primary_epoch,
            is_horizon,
            !forecast_warming,
            now,
            job_state.config.forecast_horizon_sec,
        );
        let anchored = if !combined_overrides.is_empty() {
            let with_future =
                AnchoredForecastSource::from_overrides(&*forecast, combined_overrides);
            let live_ov = build_anchored_forecast(
                &job_snapshot.timetable,
                &job_overlay,
                &cands,
                &with_future,
            )
            .map(AnchoredForecastSource::into_overrides);
            combined_overrides = with_future.into_overrides();
            if let Some(ov) = live_ov {
                combined_overrides.extend(ov);
            }
            Some(AnchoredForecastSource::from_overrides(
                &*forecast,
                combined_overrides,
            ))
        } else {
            build_anchored_forecast(&job_snapshot.timetable, &job_overlay, &cands, &*forecast)
        };
        let (resp, boarding_by_itin) = job_state.pool.install(|| {
            let precomputed_advices =
                (!advices_per_cand.is_empty()).then_some(advices_per_cand.as_slice());
            let resp = match anchored {
                Some(ref a) => score_candidates_with_advices(
                    cands,
                    a,
                    &job_req,
                    now,
                    &routing_cfg,
                    boarding_ctx.as_ref(),
                    precomputed_advices,
                ),
                None => score_candidates_with_advices(
                    cands,
                    &*forecast,
                    &job_req,
                    now,
                    &routing_cfg,
                    boarding_ctx.as_ref(),
                    precomputed_advices,
                ),
            };
            let boarding_by_itin: HashMap<String, Vec<LegBoardingAdvice>> = resp
                .itineraries
                .iter()
                .zip(advices_per_cand)
                .map(|(it, adv)| (it.id.clone(), adv))
                .collect();
            (resp, boarding_by_itin)
        });
        let mc_ms = t_mc.elapsed().as_secs_f64() * 1e3;
        // Run hub fallback sub-queries outside `job_state.pool.install(...)` so
        // `pool.map_parallel` never nests inside an active pool worker.
        let resp_keep_id = if job_req.include_alternatives {
            None
        } else {
            resp.best_tradeoff_id
                .as_deref()
                .or_else(|| resp.itineraries.first().map(|i| i.id.as_str()))
        };
        let t_hub = Instant::now();
        let hub_fallbacks = match anchored {
            Some(ref a) => collect_timetable_hub_fallbacks(
                &job_snapshot.timetable,
                Some(&job_overlay),
                &view,
                a,
                &job_req,
                &routing_cfg.raptor,
                corridor.as_deref(),
                &resp,
                resp_keep_id,
                Some(job_state.pool.as_ref()),
            ),
            None => collect_timetable_hub_fallbacks(
                &job_snapshot.timetable,
                Some(&job_overlay),
                &view,
                &*forecast,
                &job_req,
                &routing_cfg.raptor,
                corridor.as_deref(),
                &resp,
                resp_keep_id,
                Some(job_state.pool.as_ref()),
            ),
        };
        let hub_fallback_ms = t_hub.elapsed().as_secs_f64() * 1e3;
        Ok::<_, ApiError>((
            resp,
            boarding_by_itin,
            PhaseTimings {
                corridor_ms,
                discover_ms,
                prune_ms,
                mc_ms,
                hub_fallback_ms,
                n_raw,
                n_pruned,
            },
            anchored.map(AnchoredForecastSource::into_overrides),
            hub_fallbacks,
            job_overlay,
            sim_cancelled,
            simulated_trip_ids,
        ))
    })
    .await
    .map_err(|e| ApiError::Internal(format!("routing task failed: {e}")))??;

    // Shadow challenger sees the same pre-MC pruned candidate cap and snapshot,
    // and is skipped when the route gate is saturated so it never contends with
    // live traffic.
    let champion_response = Arc::new(route);
    if has_user_walks || has_sim || is_horizon || effective_limit > MAX_PRE_MC_CANDIDATES {
        // The shadow challenger replays default-policy routing against the shared overlay,
        // corridor cache, and 64-candidate cap; per-request overrides/simulations/expanded
        // limits are not comparable, so skip (not "busy").
    } else if state.route_gate.available_permits() > 0 {
        state.shadow.spawn_comparison(ShadowJob {
            snapshot: snapshot.clone(),
            request: req.clone(),
            now,
            champion_response: Arc::clone(&champion_response),
            routing: Arc::clone(&state.routing_config),
            audit: state.audit.clone(),
        });
    } else {
        state.shadow.record_skipped_busy();
    }

    let route = champion_response;
    let keep_id: Option<String> = if req.include_alternatives {
        None
    } else {
        route.best_tradeoff_id.clone().or_else(|| {
            route
                .itineraries
                .iter()
                .min_by_key(|i| (i.arr_sched, i.dep_sched))
                .map(|i| i.id.clone())
        })
    };

    let manifest = stamp(state, &snapshot, now, route.rng_record.replay_stamp())?;
    let a = assess_for_snapshot(state, Some(&snapshot), now);
    let route_degraded = !route.forecast_availability.is_available();
    let live_source = live_refresh_source_label(&a.rt.active_sources, a.rt.matched_trips);
    let live_cancelled = sim_cancelled.unwrap_or(snapshot.cancelled_trips);
    let mut live = build_live_overlay(&a, live_cancelled, date.clone(), live_source);
    if !simulated_trip_ids.is_empty() {
        live.simulated_trip_ids = simulated_trip_ids;
    }
    let mut flags = a.degraded_flags;
    if matches!(route.forecast_availability, ForecastAvailability::Missing)
        && !flags.contains(&"no_forecast_allowed")
    {
        flags.push("forecast_missing");
    }
    let origin_name = snapshot
        .timetable
        .cluster_idx(&req.origin)
        .and_then(|c| snapshot.timetable.cluster(c))
        .map(|c| resolve_display_stop_name(&snapshot.timetable, Some(c.anchor), &c.name))
        .unwrap_or_else(|| route.origin.clone());
    let dest_name = snapshot
        .timetable
        .cluster_idx(&req.destination)
        .and_then(|c| snapshot.timetable.cluster(c))
        .map(|c| resolve_display_stop_name(&snapshot.timetable, Some(c.anchor), &c.name))
        .unwrap_or_else(|| route.destination.clone());
    let fastest_expected_duration_min = route
        .itineraries
        .iter()
        .filter(|it| {
            it.metrics.has_forecast && !it.legs.iter().any(|l| l.rt_state.is_unavailable())
        })
        .filter_map(|it| finite_opt(it.metrics.expected_duration_min))
        .min_by(f64::total_cmp)
        .or_else(|| {
            route
                .itineraries
                .iter()
                .filter(|it| it.metrics.has_forecast)
                .filter_map(|it| finite_opt(it.metrics.expected_duration_min))
                .min_by(f64::total_cmp)
        });
    let view_anchored = anchored_overrides
        .map(|ov| AnchoredForecastSource::from_overrides(&*snapshot.forecast, ov));
    let view_forecast: &dyn ForecastSource = match &view_anchored {
        Some(a) => a,
        None => &*snapshot.forecast,
    };
    let mut itineraries = build_itinerary_views_with_hub_fallbacks(
        &snapshot.timetable,
        &effective_overlay,
        view_forecast,
        snapshot.hub_transfers.as_deref(),
        &route,
        &boarding_by_itin,
        Some(&hub_fallbacks),
        keep_id.as_deref(),
        day_anchor,
        fastest_expected_duration_min,
        req.deadline_min.map(f64::from),
        ForecastCtx {
            now_sec: now.get(),
            horizon_sec: state.config.forecast_horizon_sec,
            model_available: !route_degraded,
            forecast_warming,
        },
    );
    // Keep public /api/route payloads fast and focused: drop extreme detours
    // (> 2.5x fastest + 45 min) and cap to `effective_limit` (default 40) while
    // always retaining viable non-canceled itineraries, simulated trips (`What-if`),
    // and `best_*` winners ahead of non-simulated canceled rows.
    let sim_set: HashSet<&str> = live.simulated_trip_ids.iter().map(String::as_str).collect();
    let touches_sim = |it: &ItineraryApiView| -> bool {
        if sim_set.is_empty() {
            return false;
        }
        it.legs.iter().enumerate().any(|(li, l)| {
            sim_set.contains(l.trip_id.as_str())
                || sim_set.contains(l.raw_trip_id.as_str())
                || it
                    .transit_keys
                    .get(li)
                    .is_some_and(|k| sim_set.contains(k.journey_uid().as_str()))
        })
    };
    let is_winner = |id: &str| {
        route.best_tradeoff_id.as_deref() == Some(id)
            || route.best_reliable_id.as_deref() == Some(id)
            || route.best_mean_id.as_deref() == Some(id)
            || route.best_cvar90_id.as_deref() == Some(id)
            || route.best_p90_id.as_deref() == Some(id)
    };
    if req.include_alternatives {
        dedup_physical_schedule_aliases(&mut itineraries, is_winner, touches_sim);
    }
    let mut detour_dropped = 0usize;
    let mut api_truncated = false;
    if req.include_alternatives && itineraries.len() > effective_limit {
        let before_detour = itineraries.len();
        let min_dur = itineraries
            .iter()
            .filter(|i| !i.is_canceled)
            .map(|i| i.scheduled_duration_min)
            .min_by(f64::total_cmp)
            .or_else(|| {
                itineraries
                    .iter()
                    .map(|i| i.scheduled_duration_min)
                    .min_by(f64::total_cmp)
            })
            .unwrap_or(0.0);
        let max_detour = min_dur * 2.5 + 45.0;
        let mut kept: Vec<ItineraryApiView> = itineraries
            .into_iter()
            .filter(|i| {
                is_winner(&i.id) || touches_sim(i) || i.scheduled_duration_min <= max_detour
            })
            .collect();
        detour_dropped = before_detour.saturating_sub(kept.len());
        if kept.len() > effective_limit {
            api_truncated = true;
            truncate_with_pruned_winners(
                &mut kept,
                effective_limit,
                route.best_tradeoff_id.as_deref(),
                req.deadline_min,
                touches_sim,
            );
        }
        itineraries = kept;
    }
    itineraries.sort_by(|a, b| {
        a.scheduled_dep_min
            .cmp(&b.scheduled_dep_min)
            .then_with(|| a.is_canceled.cmp(&b.is_canceled))
            .then_with(|| a.scheduled_arr_min.cmp(&b.scheduled_arr_min))
            .then_with(|| a.id.cmp(&b.id))
    });
    let fastest_expected_duration_min = itineraries
        .iter()
        .filter(|it| it.metrics.has_forecast && !it.is_canceled)
        .filter_map(|it| finite_opt(it.metrics.expected_duration_min))
        .min_by(f64::total_cmp)
        .or(fastest_expected_duration_min);
    let target_duration_bound_min = fastest_expected_duration_min.map(|d| d + 20.0);
    if let Some(fastest) = fastest_expected_duration_min {
        for it in &mut itineraries {
            if it.metrics.has_forecast
                && let Some(d) = finite_opt(it.metrics.expected_duration_min)
            {
                it.metrics.delta_vs_fastest_min = Some((d - fastest).max(0.0));
            }
        }
    }
    mark_pareto_optimal(&mut itineraries);
    let any_leg_has_live_rt = itineraries
        .iter()
        .any(|it| it.legs.iter().any(leg_has_active_live_rt));
    apply_non_today_live_scoping(
        &mut live,
        &snapshot.timetable,
        &effective_overlay,
        berlin_date(now),
        &date,
        any_leg_has_live_rt,
    );
    let total_candidates = if req.include_alternatives {
        phase_timings
            .n_raw
            .saturating_sub(detour_dropped)
            .max(itineraries.len())
    } else {
        phase_timings.n_raw
    };
    let truncated =
        req.include_alternatives && (api_truncated || phase_timings.n_raw > phase_timings.n_pruned);

    let kept_ids: HashSet<&str> = itineraries.iter().map(|i| i.id.as_str()).collect();
    let single_kept = if !req.include_alternatives && itineraries.len() == 1 {
        itineraries.first().map(|i| i.id.clone())
    } else {
        None
    };
    let initial_winners = pick_api_winners(&itineraries, req.deadline_min.is_some());
    let reconcile_winner =
        |recomp: Option<String>,
         orig: &Option<String>,
         pruned: Option<&BTreeMap<String, crate::planner_views::PrunedWitnessView>>|
         -> Option<String> {
            recomp.or_else(|| match orig {
                Some(id)
                    if kept_ids.contains(id.as_str())
                        && !pruned.is_some_and(|pb| pb.contains_key(id.as_str())) =>
                {
                    Some(id.clone())
                }
                Some(_) => single_kept.clone(),
                None => None,
            })
        };
    let best_tradeoff_id = if let Some(ref k) = single_kept {
        if route.best_tradeoff_id.is_some()
            || itineraries.first().is_some_and(|i| i.metrics.has_forecast)
        {
            Some(k.clone())
        } else {
            None
        }
    } else {
        reconcile_winner(initial_winners.tradeoff, &route.best_tradeoff_id, None)
    };
    let pruned_by = compute_pruned_by(
        &itineraries,
        best_tradeoff_id.as_deref(),
        req.deadline_min.map(f64::from),
    );
    let visible_winners =
        pick_api_winners_with_pruned(&itineraries, req.deadline_min.is_some(), Some(&pruned_by));
    let best_reliable_id = reconcile_winner(
        visible_winners.reliable,
        &route.best_reliable_id,
        Some(&pruned_by),
    );
    let best_mean_id =
        reconcile_winner(visible_winners.mean, &route.best_mean_id, Some(&pruned_by));
    let best_cvar90_id = reconcile_winner(
        visible_winners.cvar90,
        &route.best_cvar90_id,
        Some(&pruned_by),
    );
    let best_p90_id = reconcile_winner(visible_winners.p90, &route.best_p90_id, Some(&pruned_by));

    let miss_penalty_min = req
        .miss_penalty_min
        .or(state.routing_config.miss_penalty_min)
        .unwrap_or_else(|| f64::from(route.risk_profile.default_miss_penalty_min()));
    let walk_offset_min = match route.walk_pace {
        WalkPace::Fast => -2.0,
        WalkPace::Normal => 0.0,
        WalkPace::Relaxed3 => 3.0,
        WalkPace::Relaxed5 => 5.0,
    };
    let active_hub_walks: BTreeMap<String, f64> = user_walks
        .applied()
        .iter()
        .map(|(k, &sec)| (k.clone(), f64::from(sec) / 60.0))
        .collect();
    let query_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let body = RouteApiResponse {
        origin: &route.origin,
        destination: &route.destination,
        mode: route.mode,
        walk_pace: route.walk_pace,
        risk_profile: route.risk_profile,
        theta: route.theta,
        forecast_availability: &route.forecast_availability,
        forecast_warming,
        rng_record: &route.rng_record,
        itineraries,
        best_tradeoff_id,
        best_reliable_id,
        best_mean_id,
        best_cvar90_id,
        best_p90_id,
        truncated,
        total_candidates,
        degraded: route_degraded || a.degraded,
        degraded_reason: a.degraded_reason,
        degraded_flags: flags,
        alternatives_included: req.include_alternatives,
        generations: snapshot.generations,
        replay_manifest: &manifest,
        origin_name,
        dest_name,
        date,
        miss_penalty_min,
        walk_offset_min,
        active_hub_walks,
        deadline_min: req.deadline_min.map(i64::from),
        fastest_expected_duration_min,
        target_duration_bound_min,
        subgraph_trips: snapshot.timetable.n_trips(),
        subgraph_connections: 0,
        query_ms,
        delay_bin_upper: &rtr_routing::DELAY_BIN_UPPER_MIN,
        delay_bin_labels: &DELAY_BIN_LABELS,
        pruned_by,
        live,
    };
    let header_value = HeaderValue::from_str(&manifest.stamp_sha256)
        .map_err(|e| ApiError::Internal(e.to_string()))?;

    state.counters.served.fetch_add(1, Ordering::Relaxed);
    state.counters.observe_route_duration(started.elapsed());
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

    let total_ms = started.elapsed().as_secs_f64() * 1e3;
    let server_timing = format!(
        "corridor;dur={:.2}, discover;dur={:.2}, prune;dur={:.2};desc=\"{}->{}\", mc;dur={:.2}, hub_fallback;dur={:.2}, total;dur={:.2}",
        phase_timings.corridor_ms,
        phase_timings.discover_ms,
        phase_timings.prune_ms,
        phase_timings.n_raw,
        phase_timings.n_pruned,
        phase_timings.mc_ms,
        phase_timings.hub_fallback_ms,
        total_ms,
    );
    let mut resp = (StatusCode::OK, Json(&body)).into_response();
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("private, no-cache"),
    );
    if let Some(etag) = route_etag.as_deref()
        && let Ok(val) = HeaderValue::from_str(etag)
    {
        resp.headers_mut().insert(header::ETAG, val);
    }
    resp.headers_mut().insert(
        HeaderName::from_static(REPLAY_MANIFEST_HEADER),
        header_value,
    );
    if let Ok(st_val) = HeaderValue::from_str(&server_timing) {
        resp.headers_mut()
            .insert(HeaderName::from_static("server-timing"), st_val);
    }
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use rtr_core::{FeedId, LevelTag, OpenLicense, TzId};
    use rtr_routing::CandidateItinerary;
    use rtr_timetable::{LocationKind, RawStop, TimetableBuilder, TransferPolicy};

    #[test]
    fn format_train_label_handles_delfi_digits_and_named_routes() {
        assert_eq!(format_train_label("000695", "ICE"), "ICE 695");
        assert_eq!(format_train_label("ICE1651", "ICE"), "ICE 1651");
        assert_eq!(format_train_label("038377", "S"), "S 38377");
        assert_eq!(format_train_label("001080", "IC"), "IC 1080");
        assert_eq!(format_train_label("0000", "RE"), "RE 0");
        assert_eq!(format_train_label(" 00042 ", " RB "), "RB 42");
        assert_eq!(format_train_label("FLX30", "FLX"), "FLX30");
        assert_eq!(format_train_label("ICE 11", "ICE"), "ICE 11");
        assert_eq!(format_train_label("000695", ""), "000695");
        assert_eq!(format_train_label("", "ICE"), "");
    }

    #[test]
    fn rescale_to_miss_mass_makes_fallback_shares_sum_to_miss_probability() {
        // PMF ranges only cover 44% but the MC says 86% of trials miss (stochastic walk time):
        // the shares keep their ratio and now sum to the MC miss probability.
        let mut p = [0.40, 0.04, 0.0];
        rescale_to_miss_mass(&mut p, 0.86);
        assert!((p.iter().sum::<f64>() - 0.86).abs() < 1e-12);
        assert!((p[0] / p[1] - 10.0).abs() < 1e-9);

        // No PMF mass at all: the next-catchable fallback takes the whole miss mass.
        let mut p = [0.0, 0.0, 0.0];
        rescale_to_miss_mass(&mut p, 0.3);
        assert_eq!(p, [0.3, 0.0, 0.0]);

        // Catch probability 100%: nothing is attributed to any fallback.
        let mut p = [0.2, 0.1];
        rescale_to_miss_mass(&mut p, 0.0);
        assert_eq!(p, [0.0, 0.0]);

        // No fallback options: nothing to scale (and no panic).
        let mut p: [f64; 0] = [];
        rescale_to_miss_mass(&mut p, 0.5);
    }

    #[test]
    fn resolve_display_stop_name_qualifies_bare_hauptbahnhof() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "h".to_string(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mk =
            |b: &mut TimetableBuilder, id: &str, name: &str, parent: Option<&str>, lat: f64| {
                b.add_stop(RawStop {
                    feed,
                    id: StopId::new(id).unwrap(),
                    name: name.to_string(),
                    lat,
                    lon: 9.18,
                    kind: if parent.is_none() {
                        LocationKind::Station
                    } else {
                        LocationKind::Platform
                    },
                    parent_id: parent.map(|p| StopId::new(p).unwrap()),
                    tz: tz.clone(),
                    level: if name.contains("tief") {
                        LevelTag::Tief
                    } else {
                        LevelTag::Surface
                    },
                    platform_code: None,
                    global_ref: None,
                })
                .unwrap();
            };
        // Stuttgart cluster (de:08111:6115 triggers refine_generic_cluster_names -> "Stuttgart Hauptbahnhof")
        mk(&mut b, "de:08111:6115", "Hauptbahnhof", None, 48.7847);
        mk(
            &mut b,
            "de:08111:6118",
            "Hauptbahnhof (tief)",
            Some("de:08111:6115"),
            48.7847,
        );
        mk(
            &mut b,
            "de:08111:6119",
            "Hauptbahnhof (oben)",
            Some("de:08111:6115"),
            48.7847,
        );
        // Generic cluster with no city fallback stays bare
        mk(&mut b, "gen_1", "Hauptbahnhof", None, 50.0);
        // Kiel Hbf cluster where an anchor/child carries bare "Hauptbahnhof A1"
        mk(&mut b, "3dyb", "Hauptbahnhof A1", None, 54.315);
        mk(&mut b, "3dyb_p1", "Kiel Hbf", Some("3dyb"), 54.315);
        // Normal named stop stays untouched
        mk(&mut b, "koeln_1", "Köln Hbf", None, 50.9429);

        let line = b
            .add_line(rtr_timetable::RawLine {
                feed,
                id: rtr_core::RouteId::new("RE7").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "RE 7".into(),
                long_name: "RE 7".into(),
                route_type: 106,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        let kiel_p2 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("3dyb_p2").unwrap(),
                name: "Kiel Hbf".into(),
                lat: 54.315,
                lon: 9.18,
                kind: LocationKind::Platform,
                parent_id: Some(StopId::new("3dyb").unwrap()),
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let hh_dest = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("hh_dest").unwrap(),
                name: "Hamburg Hbf".into(),
                lat: 53.553,
                lon: 10.007,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        b.add_trip(rtr_timetable::RawTrip {
            feed,
            line_key: line,
            id: rtr_core::TripId::new("T_KIEL").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(),
            short_name: "RE 7".into(),
            headsign: String::new(),
            block_id: None,
            direction_id: Some(0),
            stop_times: vec![
                (
                    kiel_p2,
                    rtr_timetable::StopTime {
                        arr: SchedEpoch::from_utc(1_000),
                        dep: SchedEpoch::from_utc(1_000),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    hh_dest,
                    rtr_timetable::StopTime {
                        arr: SchedEpoch::from_utc(4_600),
                        dep: SchedEpoch::from_utc(4_600),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });

        let tt = b.build().unwrap();
        let s_surf = tt.stop_idx_str("de:08111:6115").unwrap();
        let s_tief = tt.stop_idx_str("de:08111:6118").unwrap();
        let s_oben = tt.stop_idx_str("de:08111:6119").unwrap();
        let generic_stop = tt.stop_idx_str("gen_1").unwrap();
        let kiel_a1 = tt.stop_idx_str("3dyb").unwrap();
        let koeln = tt.stop_idx_str("koeln_1").unwrap();

        let cluster_name = tt
            .cluster_of(s_surf)
            .and_then(|c| tt.cluster(c))
            .unwrap()
            .name
            .clone();
        assert_eq!(
            resolve_display_stop_name(&tt, Some(s_surf), "Hauptbahnhof"),
            cluster_name
        );
        assert_eq!(
            resolve_display_stop_name(&tt, Some(s_tief), "Hauptbahnhof (tief)"),
            format!("{cluster_name} (tief)")
        );
        assert_eq!(
            resolve_display_stop_name(&tt, Some(s_oben), "Hauptbahnhof (oben)"),
            format!("{cluster_name} (oben)")
        );
        assert_eq!(
            resolve_display_stop_name(&tt, Some(generic_stop), "Hauptbahnhof"),
            "Hauptbahnhof"
        );
        assert_eq!(
            resolve_display_stop_name(&tt, Some(koeln), "Köln Hbf"),
            "Köln Hbf"
        );
        // Bare bay-suffixed "Hauptbahnhof A1" refines cluster name & stop display name to "Kiel Hbf".
        assert_eq!(
            tt.cluster_of(kiel_a1)
                .and_then(|c| tt.cluster(c))
                .unwrap()
                .name,
            "Kiel Hbf"
        );
        assert_eq!(
            resolve_display_stop_name(&tt, Some(kiel_a1), "Hauptbahnhof A1"),
            "Kiel Hbf"
        );
        assert_eq!(
            resolve_display_stop_name(&tt, Some(kiel_a1), "Hbf B2"),
            "Kiel Hbf"
        );
        assert_eq!(
            resolve_display_stop_name(&tt, Some(s_tief), "Hauptbahnhof (tief) A1"),
            "Stuttgart Hauptbahnhof (tief)"
        );
        assert_eq!(
            resolve_display_stop_name(&tt, Some(kiel_a1), "Kiel Hauptbahnhof"),
            "Kiel Hauptbahnhof"
        );
        // Strips baked-in track suffixes while preserving level qualifiers and non-track names.
        assert_eq!(
            resolve_display_stop_name(&tt, Some(s_tief), "Hauptbahnhof (tief) Gl. 102"),
            "Stuttgart Hauptbahnhof (tief)"
        );
        // Inverted "Hauptbahnhof, <City>" / "Bahnhof, <City>" names and junk operator/forecourt names.
        for (input, expected) in [
            ("Hauptbahnhof, Düsseldorf", "Düsseldorf Hbf"),
            ("Hbf, Düsseldorf", "Düsseldorf Hbf"),
            ("Hauptbahnhof (tief), Düsseldorf", "Düsseldorf Hbf (tief)"),
            ("Hauptbahnhof (oben), Stuttgart", "Stuttgart Hbf (oben)"),
            ("Bahnhof, Borkheide", "Borkheide Bf"),
            ("Bahnhof, Gransee", "Gransee Bf"),
            ("Bahnhof, Teltow", "Teltow Bf"),
            ("Bahnhof, Elsterwerda", "Elsterwerda Bf"),
            ("Bahnhof, Ludwigsfelde", "Ludwigsfelde Bf"),
            ("Bf, Potsdam", "Potsdam Bf"),
        ] {
            assert_eq!(
                resolve_display_stop_name(&tt, None, input),
                expected,
                "inverted input={input:?}"
            );
        }
        // Negative guards: non-inverted, multi-comma, empty city, or street names stay untouched.
        for untouched in [
            "Düsseldorf, Hauptbahnhof",
            "Mainz, Hauptbahnhof",
            "Bahnhofstraße, Berlin",
            "Bahnhof,",
            "Hauptbahnhof, A, B",
            "S+U Berlin Hauptbahnhof",
            "Berlin Hbf (tief)",
        ] {
            assert_eq!(
                resolve_display_stop_name(&tt, None, untouched),
                untouched,
                "should not rewrite {untouched:?}"
            );
        }
        // Junk operator/English/forecourt names defer to clean enclosing cluster display name.
        assert_eq!(
            resolve_display_stop_name(&tt, Some(koeln), "Köln Central Station (FlixTrain)"),
            "Köln Hbf"
        );
        assert_eq!(
            resolve_display_stop_name(&tt, Some(koeln), "MG Hbf /Europaplatz"),
            "Köln Hbf"
        );
        for (input, expected) in [
            (
                "Berlin Zoologischer Garten Gl. 2",
                "Berlin Zoologischer Garten",
            ),
            ("Berlin Wannsee Gl. 6", "Berlin Wannsee"),
            ("Potsdam Hbf Gl. 4", "Potsdam Hbf"),
            ("Berlin Hbf (tief) Gl. 2/3", "Berlin Hbf (tief)"),
            ("Berlin Ostbahnhof Gl. 6", "Berlin Ostbahnhof"),
            ("Berlin Hbf Gl. 12", "Berlin Hbf"),
            ("Berlin Südkreuz Gl. 7", "Berlin Südkreuz"),
            ("Brandenburg Hbf Gl. 3", "Brandenburg Hbf"),
            ("München Hbf Gl.27-36", "München Hbf"),
            ("München Hbf Gl.5-10", "München Hbf"),
            ("Köln Messe/Deutz Gl.11-12", "Köln Messe/Deutz"),
            ("Berlin Hbf (tief) Gl.2/3", "Berlin Hbf (tief)"),
            ("Köln Hbf Gleis 1-2", "Köln Hbf"),
            ("Köln Hbf Gleis4", "Köln Hbf"),
            ("Köln Hbf gl. 5a", "Köln Hbf"),
            ("Köln Hbf Gl 5", "Köln Hbf"),
            ("Köln Hbf Gl5", "Köln Hbf"),
            ("Mönchengladbach Hbf", "Mönchengladbach Hbf"),
            ("Glienicke", "Glienicke"),
            ("Glaube 2", "Glaube 2"),
            ("Berlin Hbf Gl. Ost", "Berlin Hbf Gl. Ost"),
            ("Berlin Hbf Gl.Ost", "Berlin Hbf Gl.Ost"),
            ("Gl. 2", "Gl. 2"),
            ("Gl.2", "Gl.2"),
        ] {
            assert_eq!(strip_baked_track_suffix(input), expected, "input={input:?}");
        }
    }

    #[test]
    fn live_refresh_source_label_covers_all_combinations() {
        let s = |vals: &[&str]| vals.iter().map(|v| (*v).to_string()).collect::<Vec<_>>();
        assert_eq!(
            live_refresh_source_label(&s(&["openboards", "siri", "gtfs-rt"]), 0),
            "none"
        );
        assert_eq!(
            live_refresh_source_label(&s(&["openboards", "siri", "gtfs-rt"]), 5),
            "live:openboards+siri+gtfs-rt"
        );
        assert_eq!(
            live_refresh_source_label(&s(&["openboards", "siri"]), 5),
            "live:openboards+siri"
        );
        assert_eq!(
            live_refresh_source_label(&s(&["openboards", "gtfs-rt"]), 5),
            "live:openboards+gtfs-rt"
        );
        assert_eq!(
            live_refresh_source_label(&s(&["openboards"]), 5),
            "live:openboards"
        );
        assert_eq!(
            live_refresh_source_label(&s(&["siri", "gtfs-rt"]), 5),
            "live:siri+gtfs-rt"
        );
        assert_eq!(
            live_refresh_source_label(&s(&["siri"]), 5),
            "live:siri-hasaname"
        );
        assert_eq!(
            live_refresh_source_label(&s(&["gtfs-rt"]), 5),
            "live:gtfs-rt"
        );
        assert_eq!(live_refresh_source_label(&s(&[]), 5), "live:gtfs-rt");
    }

    #[test]
    fn resolve_route_short_and_platform_and_pmf_helpers() {
        assert_eq!(resolve_route_short(false, "S3", "038331", "S"), "S3");
        assert_eq!(resolve_route_short(false, "MEX14", "017631", "RE"), "MEX14");
        assert_eq!(resolve_route_short(true, "ICE", "000591", "ICE"), "ICE 591");
        assert_eq!(resolve_route_short(true, "FLX", "FLX30", "FLX"), "FLX30");

        assert_eq!(clean_platform_label(Some("4")), Some("4".to_string()));
        assert_eq!(clean_platform_label(Some("  ")), None);
        assert_eq!(clean_platform_label(Some("de:07334:35001:4:2")), None);
        assert_eq!(clean_platform_label(Some("DE:07334:35001:4:2")), None);
        assert_eq!(clean_platform_label(None), None);

        let mut pmf = [0.0f32; 15];
        pmf[0] = 0.25; // (0.0, 0.5]
        pmf[3] = 0.35; // (2.5, 3.5]
        pmf[6] = 0.25; // (7.0, 10.0]
        pmf[14] = 0.15; // (120.0, 180.0]
        assert!((pmf_prob_in_range(&pmf, -10, -5)).abs() < 1e-6);
        assert!((pmf_prob_in_range(&pmf, 0, 0) - 0.25).abs() < 1e-6);
        assert!((pmf_prob_in_range(&pmf, 3, 3) - 0.35).abs() < 1e-6);
        assert!((pmf_prob_in_range(&pmf, 7, 999) - 0.40).abs() < 1e-6);
        assert!((pmf_prob_in_range(&pmf, 181, 999)).abs() < 1e-6);
        assert!((pmf_prob_in_range(&pmf, 7, 180) - 0.40).abs() < 1e-6);
        assert!((pmf_prob_in_range(&pmf, 0, 999) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn b_fc1_partially_elapsed_itinerary_with_forecast_metrics_reports_full_status() {
        use rtr_routing::{ItineraryMetrics, LegSummary};

        let mk_leg = |arr_sec: i64, has_fc: bool| LegSummary {
            trip_idx: 0,
            line_name: "ICE 1".to_string(),
            service_class: "ICE".to_string(),
            is_long_distance: true,
            from_stop: "a".to_string(),
            from_name: "A".to_string(),
            to_stop: "b".to_string(),
            to_name: "B".to_string(),
            sched_dep: SchedEpoch::from_utc(arr_sec - 1800),
            sched_arr: SchedEpoch::from_utc(arr_sec),
            rt_dep: None,
            rt_arr: None,
            dep_delay_sec: None,
            arr_delay_sec: None,
            rt_state: RealtimeState::Scheduled,
            track_changed: false,
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: 0,
            base_transfer_walk_before_sec: 0,
            is_user_override: false,
            default_transfer_walk_before_sec: 0,
            board_seq: 1,
            alight_seq: 2,
            board_stop_idx: 0,
            alight_stop_idx: 1,
            has_forecast: has_fc,
            p_cancel: has_fc.then_some(0.01),
            p_delay_gt5: has_fc.then_some(0.1),
            p_delay_gt15: has_fc.then_some(0.02),
            expected_delay_min: has_fc.then_some(1.5),
        };
        let now_sec = 20_000;
        let ctx = ForecastCtx {
            now_sec,
            horizon_sec: 36 * 3600,
            model_available: true,
            forecast_warming: false,
        };

        // Past leg without forecast + future leg with forecast + metrics.has_forecast=true => "full".
        let it_full = ResilientItinerary {
            id: "it_partial_elapsed".to_string(),
            dep_sched: SchedEpoch::from_utc(17_000),
            arr_sched: SchedEpoch::from_utc(25_000),
            dep_rt: None,
            arr_rt: None,
            dep_min: 17_000 / 60,
            arr_min: 25_000 / 60,
            scheduled_duration_min: 8000.0 / 60.0,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            from_static_pass: false,
            transit_keys: Vec::new(),
            legs: vec![mk_leg(19_000, false), mk_leg(25_000, true)],
            metrics: ItineraryMetrics {
                has_forecast: true,
                ..ItineraryMetrics::default()
            },
            risk_upper_bound: 0,
        };
        assert_eq!(itinerary_forecast_status(&it_full, ctx), ("full", None));
        assert_eq!(
            leg_forecast_reason(it_full.legs.first().unwrap(), ctx),
            Some("completed")
        );
        assert_eq!(leg_forecast_reason(it_full.legs.get(1).unwrap(), ctx), None);

        // When metrics.has_forecast=false (uncovered future leg), status remains "partial".
        let mut it_partial = it_full;
        it_partial.metrics.has_forecast = false;
        assert_eq!(
            itinerary_forecast_status(&it_partial, ctx),
            ("partial", None)
        );
    }

    #[test]
    fn cap_fallback_joint_probs_keeps_correlated_multi_transfer_sum_bounded() {
        let mk_fb = |trigger_prob: f64, joint_prob: f64| FallbackOptionApiView {
            trigger_label: "If late".to_string(),
            next_trip_id: "t".to_string(),
            next_route_short: "ICE".to_string(),
            next_dep_min: 0,
            next_live_dep_delay_min: None,
            next_eff_dep_min: 0.0,
            wait_added_min: 10.0,
            scheduled_final_arr_min: 100,
            expected_final_arr_min: 100.0,
            expected_added_delay_min: 10.0,
            later_than_plan_min: 10,
            trigger_prob,
            joint_prob,
            min_trigger_delay_min: 1,
            max_trigger_delay_min: 999,
            catch_prob: 1.0,
            expected_trigger_arr_min: 10.0,
            missed_route_short: "ICE".to_string(),
            missed_dep_min: 10,
            walk_min: 5,
            fallback_legs: Vec::new(),
            is_delayed_earlier_catch: false,
            fallback_kind: "transfer",
            is_synthesized: false,
            source_it_id: None,
            synth_dist: None,
        };
        let mk_node = |catch: f64, trig: f64, joint: f64| TransferNodeApiView {
            station_id: "s".to_string(),
            station_name: "S".to_string(),
            from_station_id: "s".to_string(),
            from_station_name: "S".to_string(),
            to_station_id: "s".to_string(),
            to_station_name: "S".to_string(),
            scheduled_buffer_min: 5,
            effective_buffer_min: None,
            credited_buffer_min: None,
            min_transfer_min: 5,
            default_walk_min: 5,
            floor_walk_min: None,
            max_catch_delay_min: 0,
            catch_prob: Some(catch),
            is_user_override: false,
            override_key: None,
            boarding_suggestion: None,
            guided_catch_prob: None,
            is_delayed_earlier_catch: false,
            fallbacks: vec![
                mk_fb(trig * 0.7, joint * 0.7),
                mk_fb(trig * 0.3, joint * 0.3),
            ],
        };

        // Correlated multi-transfer numbers (`0.203` on_plan vs independent `0.2983 * 0.5552`,
        // `0.001` orig_cancel): raw sum is 0.203 + 0.001 + 0.7010 + 0.1325 = 1.0375 > 1.0.
        let t0_trig = 1.0 - 0.2983;
        let t0_joint_raw = 0.999 * t0_trig;
        let t1_trig = 1.0 - 0.5552;
        let t1_joint_raw = 0.999 * 0.2983 * t1_trig;
        let mut nodes = vec![
            mk_node(0.2983, t0_trig, t0_joint_raw),
            mk_node(0.5552, t1_trig, t1_joint_raw),
        ];

        cap_fallback_joint_probs(&mut nodes, Some(0.203), Some(0.001));

        let t0_joint_sum: f64 = nodes
            .first()
            .unwrap()
            .fallbacks
            .iter()
            .map(|f| f.joint_prob)
            .sum();
        let t1_joint_sum: f64 = nodes
            .get(1)
            .unwrap()
            .fallbacks
            .iter()
            .map(|f| f.joint_prob)
            .sum();
        let total = 0.203 + 0.001 + t0_joint_sum + t1_joint_sum;
        assert!(
            total <= 1.0 + 1e-6,
            "sum exceeded 1.0: total={total} (t0={t0_joint_sum}, t1={t1_joint_sum})"
        );
        // T0 joint_prob stays exact, and catch + sum(trigger) == 1 at both T0 and T1.
        assert!((t0_joint_sum - t0_joint_raw).abs() < 1e-12);
        let t0_trig_sum: f64 = nodes
            .first()
            .unwrap()
            .fallbacks
            .iter()
            .map(|f| f.trigger_prob)
            .sum();
        let t1_trig_sum: f64 = nodes
            .get(1)
            .unwrap()
            .fallbacks
            .iter()
            .map(|f| f.trigger_prob)
            .sum();
        assert!((0.2983 + t0_trig_sum - 1.0).abs() < 1e-12);
        assert!((0.5552 + t1_trig_sum - 1.0).abs() < 1e-12);
        assert!(
            nodes
                .iter()
                .flat_map(|n| &n.fallbacks)
                .all(|f| f.joint_prob >= 0.0)
        );
    }

    #[test]
    fn track_lookup_surfaces_live_override_and_suppresses_stale_static_on_track_change() {
        use chrono::NaiveDate;
        use rtr_core::{
            AgencyId, ClusterEpoch, FeedId, LevelTag, OpenLicense, OperatorUid, RealtimeState,
            RouteId, SchedEpoch, StopId, TripId, TzId,
        };
        use rtr_timetable::{
            LocationKind, RawLine, RawStop, RawTrip, RtOverlay, StopEventRt, StopTime,
            TimetableBuilder, TransferPolicy, TripIdx, TripRt,
        };

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "ab".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s_a = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08111:6115:1:4").unwrap(),
                name: "Stuttgart Hbf".into(),
                lat: 48.784,
                lon: 9.1816,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("4".into()),
                global_ref: None,
            })
            .unwrap();
        let s_b = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("de:08111:6000:1:2").unwrap(),
                name: "Esslingen".into(),
                lat: 48.742,
                lon: 9.3,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: Some("2".into()),
                global_ref: None,
            })
            .unwrap();
        let op = OperatorUid::from_parts(
            &FeedId::new("delfi").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("R1").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                operator_uid: Some(op),
                agency_name: None,
                short_name: "RE 1".into(),
                long_name: "RE 1".into(),
                route_type: 106,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let tid = TripId::new("T1").unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: tid.clone(),
            service_date: date,
            short_name: "RE 1".into(),
            headsign: "Esslingen".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    s_a,
                    StopTime {
                        arr: SchedEpoch::from_utc(1_000),
                        dep: SchedEpoch::from_utc(1_000),
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    s_b,
                    StopTime {
                        arr: SchedEpoch::from_utc(2_000),
                        dep: SchedEpoch::from_utc(2_000),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let tidx: TripIdx = tt.trip_idx(&tid, date).unwrap();

        let mut ov = RtOverlay::default();
        ov.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::TrackChanged,
                stop_events: vec![
                    StopEventRt {
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        state: RealtimeState::TrackChanged,
                        track_changed: true,
                        uncertainty_sec: None,
                    },
                    StopEventRt {
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        state: RealtimeState::TrackChanged,
                        track_changed: true,
                        uncertainty_sec: None,
                    },
                ],
                update_ts: None,
                // Position 0 has resolved clean track "7"; position 1 has track_changed=true
                // with an IFOPT-only override that cleans to None.
                track_overrides: vec![(0, "7".to_string()), (1, "de:08111:6000:1:9".to_string())],
                ..TripRt::NO_DATA
            },
        );
        let info = lookup_leg_tracks_and_upstream(&tt, &ov, tidx, 1, 2, false);
        assert_eq!(info.dep_track.as_deref(), Some("7"));
        assert!(info.dep_track_changed);
        assert_eq!(
            info.arr_track, None,
            "track_changed=true with unresolvable track must not fall back to stale static '2' or leak 'de:...'"
        );
        assert!(!info.arr_track_changed);

        // When only dep stop changed platform and arr stop stayed on scheduled track "2",
        // only dep_track_changed is true.
        ov.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::TrackChanged,
                stop_events: vec![
                    StopEventRt {
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        state: RealtimeState::TrackChanged,
                        track_changed: true,
                        uncertainty_sec: None,
                    },
                    StopEventRt {
                        arr_delay_sec: None,
                        dep_delay_sec: None,
                        state: RealtimeState::Scheduled,
                        track_changed: false,
                        uncertainty_sec: None,
                    },
                ],
                update_ts: None,
                track_overrides: vec![(0, "7".to_string())],
                ..TripRt::NO_DATA
            },
        );
        let dep_only = lookup_leg_tracks_and_upstream(&tt, &ov, tidx, 1, 2, false);
        assert_eq!(dep_only.dep_track.as_deref(), Some("7"));
        assert!(dep_only.dep_track_changed);
        assert_eq!(dep_only.arr_track.as_deref(), Some("2"));
        assert!(!dep_only.arr_track_changed);
    }

    #[test]
    fn build_itinerary_views_serializes_has_delayed_earlier_catch_true() {
        use chrono::NaiveDate;
        use rtr_core::{
            AgencyId, ClusterEpoch, FeedId, LevelTag, OpenLicense, OperatorUid, RiskProfile,
            RouteId, StopId, TicketMode, TripId, TzId, WalkPace,
        };
        use rtr_routing::{
            ForecastAvailability, ItineraryMetrics, LegSummary, NoForecastSource, RngSeedRecord,
            RouteResponse,
        };
        use rtr_timetable::{LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder};

        let mut b =
            TimetableBuilder::new(ClusterEpoch(1), rtr_timetable::TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "ab".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let s_a = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("han").unwrap(),
                name: "Hannover".into(),
                lat: 52.37,
                lon: 9.74,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s_b = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("goe").unwrap(),
                name: "Goettingen".into(),
                lat: 51.53,
                lon: 9.91,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s_c = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("ks").unwrap(),
                name: "Kassel".into(),
                lat: 51.31,
                lon: 9.45,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let op = OperatorUid::from_parts(
            &FeedId::new("delfi").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("R1").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                operator_uid: Some(op),
                agency_name: None,
                short_name: "ICE 22".into(),
                long_name: "ICE 22".into(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("T_NJ").unwrap(),
            service_date: date,
            short_name: "NJ".into(),
            headsign: "Goettingen".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    s_a,
                    StopTime {
                        arr: SchedEpoch::from_utc(0),
                        dep: SchedEpoch::from_utc(0),
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    s_b,
                    StopTime {
                        arr: SchedEpoch::from_utc(39 * 60),
                        dep: SchedEpoch::from_utc(39 * 60),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("T_ICE22").unwrap(),
            service_date: date,
            short_name: "ICE 22".into(),
            headsign: "Kassel".into(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    s_b,
                    StopTime {
                        arr: SchedEpoch::from_utc(-25 * 60),
                        dep: SchedEpoch::from_utc(-25 * 60),
                        seq: 1,
                        pickup: true,
                        drop_off: false,
                    },
                ),
                (
                    s_c,
                    StopTime {
                        arr: SchedEpoch::from_utc(-6 * 60),
                        dep: SchedEpoch::from_utc(-6 * 60),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let ov = RtOverlay::default();
        let it = ResilientItinerary {
            id: "it_late_catch".to_string(),
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(-6 * 60),
            dep_rt: None,
            arr_rt: Some(RtEpoch::from_utc(66 * 60)),
            dep_min: 0,
            arr_min: -6,
            scheduled_duration_min: 66.0,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            from_static_pass: false,
            transit_keys: Vec::new(),
            legs: vec![
                LegSummary {
                    trip_idx: 0,
                    line_name: "NJ".to_string(),
                    service_class: "NJ".to_string(),
                    is_long_distance: true,
                    from_stop: "han".to_string(),
                    from_name: "Hannover".to_string(),
                    to_stop: "goe".to_string(),
                    to_name: "Goettingen".to_string(),
                    sched_dep: SchedEpoch::from_utc(0),
                    sched_arr: SchedEpoch::from_utc(39 * 60),
                    rt_dep: None,
                    rt_arr: None,
                    dep_delay_sec: None,
                    arr_delay_sec: None,
                    rt_state: RealtimeState::NoData,
                    track_changed: false,
                    is_stay_seated_from_prev: false,
                    transfer_walk_before_sec: 0,
                    base_transfer_walk_before_sec: 0,
                    is_user_override: false,
                    default_transfer_walk_before_sec: 0,
                    board_seq: 1,
                    alight_seq: 2,
                    board_stop_idx: 0,
                    alight_stop_idx: 1,
                    has_forecast: false,
                    p_cancel: None,
                    p_delay_gt5: None,
                    p_delay_gt15: None,
                    expected_delay_min: None,
                },
                LegSummary {
                    trip_idx: 1,
                    line_name: "ICE 22".to_string(),
                    service_class: "ICE".to_string(),
                    is_long_distance: true,
                    from_stop: "goe".to_string(),
                    from_name: "Goettingen".to_string(),
                    to_stop: "ks".to_string(),
                    to_name: "Kassel".to_string(),
                    sched_dep: SchedEpoch::from_utc(-25 * 60),
                    sched_arr: SchedEpoch::from_utc(-6 * 60),
                    rt_dep: Some(RtEpoch::from_utc(49 * 60)),
                    rt_arr: Some(RtEpoch::from_utc(66 * 60)),
                    dep_delay_sec: Some(4440),
                    arr_delay_sec: Some(4320),
                    rt_state: RealtimeState::Delayed(4320),
                    track_changed: false,
                    is_stay_seated_from_prev: false,
                    transfer_walk_before_sec: 84,
                    base_transfer_walk_before_sec: 84,
                    is_user_override: false,
                    default_transfer_walk_before_sec: 0,
                    board_seq: 1,
                    alight_seq: 2,
                    board_stop_idx: 1,
                    alight_stop_idx: 2,
                    has_forecast: false,
                    p_cancel: None,
                    p_delay_gt5: None,
                    p_delay_gt15: None,
                    expected_delay_min: None,
                },
            ],
            metrics: ItineraryMetrics::default(),
            risk_upper_bound: 0,
        };
        let route = RouteResponse {
            origin: "han".to_string(),
            destination: "ks".to_string(),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            risk_profile: RiskProfile::Balanced,
            theta: 0.025,
            forecast_availability: ForecastAvailability::Missing,
            rng_record: RngSeedRecord::new(0, 16),
            itineraries: vec![it],
            best_tradeoff_id: None,
            best_reliable_id: None,
            best_mean_id: None,
            best_cvar90_id: None,
            best_p90_id: None,
        };
        let empty_boarding = HashMap::new();
        let views = build_itinerary_views(
            &tt,
            &ov,
            &NoForecastSource,
            None,
            &route,
            &empty_boarding,
            None,
            0,
            None,
            None,
            ForecastCtx {
                now_sec: 0,
                horizon_sec: 36 * 3600,
                model_available: false,
                forecast_warming: false,
            },
        );
        assert_eq!(views.len(), 1);
        let j = serde_json::to_value(views.first().unwrap()).unwrap();
        assert_eq!(
            j.get("has_delayed_earlier_catch")
                .and_then(serde_json::Value::as_bool),
            Some(true)
        );
        assert_eq!(
            j.get("scheduled_duration_min")
                .and_then(serde_json::Value::as_f64),
            Some(66.0)
        );
        assert_eq!(
            j.get("effective_duration_min")
                .and_then(serde_json::Value::as_f64),
            Some(66.0)
        );
    }

    #[test]
    fn reconcile_metrics_pareto_and_canonical_delay_bins() {
        // Canonical delay bin bounds match rtr_routing::forecast.
        assert_eq!(DELAY_BIN_LABELS.len(), rtr_routing::NUM_DELAY_BINS);
        let mut pmf = [0.0f32; rtr_routing::NUM_DELAY_BINS];
        pmf[0] = 0.25; // (0.0, 0.5]
        pmf[1] = 0.25; // (0.5, 1.5]
        pmf[14] = 0.50; // (120.0, 180.0]
        assert!((pmf_prob_in_range(&pmf, 0, 0) - 0.25).abs() < 1e-6);
        assert!((pmf_prob_in_range(&pmf, 1, 1) - 0.25).abs() < 1e-6);
        assert!((pmf_prob_in_range(&pmf, 120, 999) - 0.50).abs() < 1e-6);

        // Dominant 95% fallback +86m later lifts expected, cvar90, and fgr60.
        let mut m = MetricsApiView {
            has_forecast: true,
            expected_arr_min: Some(333.0),
            expected_duration_min: Some(333.0),
            p10_duration_min: Some(317.0),
            p50_duration_min: Some(332.0),
            p80_duration_min: Some(335.0),
            p90_duration_min: Some(337.0),
            p95_duration_min: Some(338.0),
            cvar90_duration_min: Some(338.0),
            entropic_score_min: Some(334.0),
            prob_no_missed_transfer: Some(0.04),
            prob_origin_cancel: Some(0.01),
            prob_on_time_10m: Some(0.04),
            prob_on_time_15m: Some(0.04),
            prob_zugbindung_lifted_20m: Some(0.0),
            prob_fahrgastrechte_60m: Some(0.0),
            p90_arr_min: Some(337.0),
            cvar90_arr_min: Some(338.0),
            delta_vs_fastest_min: None,
            prob_within_fastest_20m: None,
            prob_arrive_by_deadline: Some(1.0),
            is_pareto_optimal: false,
            is_fsd_dominated: false,
            fsd_dominated_by: None,
            arrival_peaks: Vec::new(),
        };
        let fb = FallbackOptionApiView {
            trigger_label: "If >=+1m late".to_string(),
            next_trip_id: "ice11".to_string(),
            next_route_short: "ICE 11".to_string(),
            next_dep_min: 205,
            next_live_dep_delay_min: None,
            next_eff_dep_min: 205.0,
            wait_added_min: 86.0,
            scheduled_final_arr_min: 403,
            expected_final_arr_min: 404.0,
            expected_added_delay_min: 87.0,
            later_than_plan_min: 86,
            trigger_prob: 0.96,
            joint_prob: 0.95,
            min_trigger_delay_min: 1,
            max_trigger_delay_min: 999,
            catch_prob: 1.0,
            expected_trigger_arr_min: 200.0,
            missed_route_short: "RE 1".to_string(),
            missed_dep_min: 119,
            walk_min: 12,
            fallback_legs: Vec::new(),
            is_delayed_earlier_catch: false,
            fallback_kind: "transfer",
            is_synthesized: false,
            source_it_id: None,
            synth_dist: None,
        };
        reconcile_metrics_with_fallbacks(
            &mut m,
            &mut [],
            &mut [fb],
            0.0,
            317.0,
            Some(380.0),
            0.025,
            &HashMap::new(),
            &HashMap::new(),
        );
        assert!(m.expected_duration_min.unwrap() > 395.0);
        assert!(m.cvar90_duration_min.unwrap() >= m.p90_duration_min.unwrap());
        assert!(m.entropic_score_min.unwrap() >= m.expected_duration_min.unwrap());
        assert!(m.prob_fahrgastrechte_60m.unwrap() >= 0.95);
        assert!(m.prob_arrive_by_deadline.unwrap() <= 0.05 + 1e-9);
        assert!(m.p10_duration_min.unwrap() <= m.p50_duration_min.unwrap());
        assert!(m.p50_duration_min.unwrap() <= m.p80_duration_min.unwrap());
        assert!(m.p80_duration_min.unwrap() <= m.p90_duration_min.unwrap());
        assert!(m.p90_duration_min.unwrap() <= m.p95_duration_min.unwrap());

        // mark_pareto_optimal marks non-dominated rows true and strictly dominated rows false.
        let mk_view = |id: &str, exp: f64, cvar: f64, on_plan: f64| ItineraryApiView {
            id: id.to_string(),
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc((exp * 60.0) as i64),
            dep_rt: None,
            arr_rt: None,
            dep_min: 0,
            arr_min: exp as i64,
            scheduled_duration_min: exp,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 0,
            from_static_pass: false,
            transit_keys: Vec::new(),
            legs: Vec::new(),
            metrics: MetricsApiView {
                has_forecast: true,
                expected_arr_min: Some(exp),
                expected_duration_min: Some(exp),
                p10_duration_min: Some(exp),
                p50_duration_min: Some(exp),
                p80_duration_min: Some(exp),
                p90_duration_min: Some(cvar),
                p95_duration_min: Some(cvar),
                cvar90_duration_min: Some(cvar),
                entropic_score_min: Some(exp),
                prob_no_missed_transfer: Some(on_plan),
                prob_origin_cancel: Some(0.0),
                prob_on_time_10m: Some(on_plan),
                prob_on_time_15m: Some(on_plan),
                prob_zugbindung_lifted_20m: Some(0.0),
                prob_fahrgastrechte_60m: Some(0.0),
                p90_arr_min: Some(cvar),
                cvar90_arr_min: Some(cvar),
                delta_vs_fastest_min: None,
                prob_within_fastest_20m: None,
                prob_arrive_by_deadline: None,
                is_pareto_optimal: false,
                is_fsd_dominated: false,
                fsd_dominated_by: None,
                arrival_peaks: Vec::new(),
            },
            risk_upper_bound: 0,
            scheduled_dep_min: 0,
            scheduled_arr_min: exp as i64,
            scheduled_wait_min: 0.0,
            has_delayed_earlier_catch: false,
            effective_dep_min: Some(0.0),
            effective_arr_min: Some(exp),
            effective_duration_min: Some(exp),
            transfer_nodes: Vec::new(),
            origin_cancel_fallbacks: Vec::new(),
            bottleneck_warnings: Vec::new(),
            is_canceled: false,
            canceled_reason: None,
            canceled_source: None,
            score: Some(exp),
            forecast_status: "full",
            forecast_opens_in_min: None,
            cascade_scenarios: Vec::new(),
        };
        let mut views = vec![
            mk_view("fast_risky", 100.0, 140.0, 0.80),
            mk_view("dominated", 120.0, 150.0, 0.75),
            mk_view("safe_slower", 115.0, 118.0, 0.99),
        ];
        mark_pareto_optimal(&mut views);
        let flags: Vec<bool> = views.iter().map(|v| v.metrics.is_pareto_optimal).collect();
        assert_eq!(flags, vec![true, false, true]);

        // Small 2% fallback at 120m must NOT crash a real heavy on-plan CVaR90 tail (110m).
        let mut heavy = MetricsApiView {
            has_forecast: true,
            expected_arr_min: Some(60.0),
            expected_duration_min: Some(60.0),
            p10_duration_min: Some(50.0),
            p50_duration_min: Some(58.0),
            p80_duration_min: Some(70.0),
            p90_duration_min: Some(80.0),
            p95_duration_min: Some(90.0),
            cvar90_duration_min: Some(110.0),
            entropic_score_min: Some(64.0),
            prob_no_missed_transfer: Some(0.98),
            prob_origin_cancel: Some(0.02),
            prob_on_time_10m: Some(0.90),
            prob_on_time_15m: Some(0.95),
            prob_zugbindung_lifted_20m: Some(0.0),
            prob_fahrgastrechte_60m: Some(0.02),
            p90_arr_min: Some(80.0),
            cvar90_arr_min: Some(110.0),
            delta_vs_fastest_min: None,
            prob_within_fastest_20m: None,
            prob_arrive_by_deadline: Some(1.0),
            is_pareto_optimal: false,
            is_fsd_dominated: false,
            fsd_dominated_by: None,
            arrival_peaks: Vec::new(),
        };
        let tiny_fb = FallbackOptionApiView {
            trigger_label: "If canceled".to_string(),
            next_trip_id: "b1".to_string(),
            next_route_short: "ICE 2".to_string(),
            next_dep_min: 15,
            next_live_dep_delay_min: None,
            next_eff_dep_min: 15.0,
            wait_added_min: 15.0,
            scheduled_final_arr_min: 120,
            expected_final_arr_min: 120.0,
            expected_added_delay_min: 60.0,
            later_than_plan_min: 60,
            trigger_prob: 0.02,
            joint_prob: 0.02,
            min_trigger_delay_min: 0,
            max_trigger_delay_min: 0,
            catch_prob: 1.0,
            expected_trigger_arr_min: 0.0,
            missed_route_short: "ICE 1".to_string(),
            missed_dep_min: 0,
            walk_min: 0,
            fallback_legs: Vec::new(),
            is_delayed_earlier_catch: false,
            fallback_kind: "transfer",
            is_synthesized: false,
            source_it_id: None,
            synth_dist: None,
        };
        reconcile_metrics_with_fallbacks(
            &mut heavy,
            &mut [],
            &mut [tiny_fb],
            0.0,
            60.0,
            None,
            0.025,
            &HashMap::new(),
            &HashMap::new(),
        );
        assert!(
            heavy.cvar90_duration_min.unwrap() >= 110.0,
            "2% fallback crashed cvar90 to {:?}",
            heavy.cvar90_duration_min
        );

        // Post-reconciliation winner selection: late dominant fallback loses best_tradeoff_id
        // and best_mean_id to the viable alternative.
        let mut late_reconciled = mk_view("late_fb", 333.0, 338.0, 0.04);
        late_reconciled.metrics.entropic_score_min = Some(334.0);
        late_reconciled.metrics.prob_arrive_by_deadline = Some(1.0);
        let fb_late = FallbackOptionApiView {
            trigger_label: "If >=+1m late".to_string(),
            next_trip_id: "ice11".to_string(),
            next_route_short: "ICE 11".to_string(),
            next_dep_min: 205,
            next_live_dep_delay_min: None,
            next_eff_dep_min: 205.0,
            wait_added_min: 86.0,
            scheduled_final_arr_min: 403,
            expected_final_arr_min: 404.0,
            expected_added_delay_min: 87.0,
            later_than_plan_min: 86,
            trigger_prob: 0.96,
            joint_prob: 0.95,
            min_trigger_delay_min: 1,
            max_trigger_delay_min: 999,
            catch_prob: 1.0,
            expected_trigger_arr_min: 200.0,
            missed_route_short: "RE 1".to_string(),
            missed_dep_min: 119,
            walk_min: 12,
            fallback_legs: Vec::new(),
            is_delayed_earlier_catch: false,
            fallback_kind: "transfer",
            is_synthesized: false,
            source_it_id: None,
            synth_dist: None,
        };
        reconcile_metrics_with_fallbacks(
            &mut late_reconciled.metrics,
            &mut [],
            &mut [fb_late],
            0.0,
            317.0,
            Some(380.0),
            0.025,
            &HashMap::new(),
            &HashMap::new(),
        );
        let viable_alt = mk_view("viable_alt", 360.0, 370.0, 0.99);
        let mut viable_alt = viable_alt;
        viable_alt.metrics.prob_arrive_by_deadline = Some(1.0);
        let pool = vec![late_reconciled, viable_alt];
        let w = pick_api_winners(&pool, true);
        assert_eq!(w.tradeoff.as_deref(), Some("viable_alt"));
        assert_eq!(w.reliable.as_deref(), Some("viable_alt"));
        assert_eq!(w.mean.as_deref(), Some("viable_alt"));
        assert_eq!(w.cvar90.as_deref(), Some("viable_alt"));
        assert_eq!(w.p90.as_deref(), Some("viable_alt"));
    }

    #[test]
    fn fallback_tail_propagation_prevents_0pct_from_beating_93pct_alt() {
        let mk_it = |id: &str,
                     dep_min: i64,
                     arr_min: i64,
                     exp_arr: f64,
                     p10: f64,
                     p50: f64,
                     p80: f64,
                     p90: f64,
                     p95: f64,
                     cvar90: f64,
                     on_plan: f64,
                     fgr60: f64| ItineraryApiView {
            id: id.to_string(),
            dep_sched: SchedEpoch::from_utc(dep_min * 60),
            arr_sched: SchedEpoch::from_utc(arr_min * 60),
            dep_rt: None,
            arr_rt: None,
            dep_min,
            arr_min,
            scheduled_duration_min: (arr_min - dep_min) as f64,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 3,
            from_static_pass: false,
            transit_keys: Vec::new(),
            legs: Vec::new(),
            metrics: MetricsApiView {
                has_forecast: true,
                expected_arr_min: Some(exp_arr),
                expected_duration_min: Some(exp_arr - dep_min as f64),
                p10_duration_min: Some(p10 - dep_min as f64),
                p50_duration_min: Some(p50 - dep_min as f64),
                p80_duration_min: Some(p80 - dep_min as f64),
                p90_duration_min: Some(p90 - dep_min as f64),
                p95_duration_min: Some(p95 - dep_min as f64),
                cvar90_duration_min: Some(cvar90 - dep_min as f64),
                entropic_score_min: Some(exp_arr - dep_min as f64 + 2.0),
                prob_no_missed_transfer: Some(on_plan),
                prob_origin_cancel: Some(0.0),
                prob_on_time_10m: Some(on_plan),
                prob_on_time_15m: Some(on_plan),
                prob_zugbindung_lifted_20m: Some(fgr60),
                prob_fahrgastrechte_60m: Some(fgr60),
                p90_arr_min: Some(p90),
                cvar90_arr_min: Some(cvar90),
                delta_vs_fastest_min: None,
                prob_within_fastest_20m: None,
                prob_arrive_by_deadline: None,
                is_pareto_optimal: false,
                is_fsd_dominated: false,
                fsd_dominated_by: None,
                arrival_peaks: Vec::new(),
            },
            risk_upper_bound: 0,
            scheduled_dep_min: dep_min,
            scheduled_arr_min: arr_min,
            scheduled_wait_min: 0.0,
            has_delayed_earlier_catch: false,
            effective_dep_min: Some(dep_min as f64),
            effective_arr_min: Some(arr_min as f64),
            effective_duration_min: Some((arr_min - dep_min) as f64),
            transfer_nodes: Vec::new(),
            origin_cancel_fallbacks: Vec::new(),
            bottleneck_warnings: Vec::new(),
            is_canceled: false,
            canceled_reason: None,
            canceled_source: None,
            score: Some(exp_arr - dep_min as f64 + 2.0),
            forecast_status: "full",
            forecast_opens_in_min: None,
            cascade_scenarios: Vec::new(),
        };

        // Repro #421:
        // - it_ice42 (08:45 -> 11:10, 92.5% on plan) has a real 7.2% downstream IC 87 fallback
        //   at Stuttgart arriving 771.1 (+101.1m), giving reconciled exp~679.7, p90~690.5, cvar90~739.8.
        let mut it_ice42 = mk_it(
            "it_ice42", 525, 670, 672.6, 670.0, 672.0, 675.0, 690.5, 700.0, 710.0, 0.925, 0.0,
        );
        it_ice42.transfer_nodes.push(TransferNodeApiView {
            station_id: "str".to_string(),
            station_name: "Stuttgart Hbf".to_string(),
            from_station_id: "str".to_string(),
            from_station_name: "Stuttgart Hbf".to_string(),
            to_station_id: "str".to_string(),
            to_station_name: "Stuttgart Hbf".to_string(),
            scheduled_buffer_min: 18,
            effective_buffer_min: Some(18),
            credited_buffer_min: Some(18),
            min_transfer_min: 5,
            default_walk_min: 5,
            floor_walk_min: None,
            max_catch_delay_min: 13,
            catch_prob: Some(0.927),
            guided_catch_prob: None,
            is_delayed_earlier_catch: false,
            is_user_override: false,
            override_key: Some("str".to_string()),
            boarding_suggestion: None,
            fallbacks: vec![FallbackOptionApiView {
                trigger_label: "If >=+14m late".to_string(),
                next_trip_id: "ic87".to_string(),
                next_route_short: "IC 87".to_string(),
                next_dep_min: 674,
                next_live_dep_delay_min: None,
                next_eff_dep_min: 674.0,
                wait_added_min: 45.0,
                scheduled_final_arr_min: 766,
                expected_final_arr_min: 771.1,
                expected_added_delay_min: 101.1,
                later_than_plan_min: 96,
                trigger_prob: 0.073,
                joint_prob: 0.072,
                min_trigger_delay_min: 14,
                max_trigger_delay_min: 999,
                catch_prob: 0.913,
                expected_trigger_arr_min: 625.0,
                missed_route_short: "MEX14".to_string(),
                missed_dep_min: 629,
                walk_min: 5,
                fallback_legs: Vec::new(),
                is_delayed_earlier_catch: false,
                fallback_kind: "transfer",
                is_synthesized: false,
                source_it_id: None,
                synth_dist: None,
            }],
        });

        // - it_ic55 (08:45 -> 11:10, 0% on plan) misses IC 55 at Mannheim and falls back 97.9%
        //   to it_ice42 (whose raw pre-reconciliation mean was only 672.6!).
        let mut it_ic55 = mk_it(
            "it_ic55", 525, 670, 674.0, 670.0, 672.0, 674.0, 678.0, 682.0, 685.7, 0.0, 0.021,
        );
        it_ic55.transfer_nodes.push(TransferNodeApiView {
            station_id: "ma".to_string(),
            station_name: "Mannheim Hbf".to_string(),
            from_station_id: "ma".to_string(),
            from_station_name: "Mannheim Hbf".to_string(),
            to_station_id: "ma".to_string(),
            to_station_name: "Mannheim Hbf".to_string(),
            scheduled_buffer_min: 1,
            effective_buffer_min: Some(5),
            credited_buffer_min: Some(5),
            min_transfer_min: 5,
            default_walk_min: 5,
            floor_walk_min: None,
            max_catch_delay_min: 0,
            catch_prob: Some(0.0),
            guided_catch_prob: None,
            is_delayed_earlier_catch: false,
            is_user_override: false,
            override_key: Some("ma".to_string()),
            boarding_suggestion: None,
            fallbacks: vec![FallbackOptionApiView {
                trigger_label: "If >=+1m late".to_string(),
                next_trip_id: "l3wb".to_string(),
                next_route_short: "ICE 42".to_string(),
                next_dep_min: 573,
                next_live_dep_delay_min: None,
                next_eff_dep_min: 573.0,
                wait_added_min: 11.0,
                scheduled_final_arr_min: 670,
                expected_final_arr_min: 672.6, // stale pre-reconciliation raw mean
                expected_added_delay_min: 2.6,
                later_than_plan_min: 0,
                trigger_prob: 0.979,
                joint_prob: 0.979,
                min_trigger_delay_min: 1,
                max_trigger_delay_min: 999,
                catch_prob: 0.925,
                expected_trigger_arr_min: 562.0,
                missed_route_short: "IC 55".to_string(),
                missed_dep_min: 562,
                walk_min: 5,
                fallback_legs: Vec::new(),
                is_delayed_earlier_catch: false,
                fallback_kind: "transfer",
                is_synthesized: false,
                source_it_id: Some("it_ice42".to_string()),
                synth_dist: None,
            }],
        });

        let mut views = vec![it_ic55, it_ice42];
        reconcile_all_views_topologically(&mut views, &[670.0, 670.0], None, 0.025);
        mark_pareto_optimal(&mut views);

        let ic55 = views.first().unwrap();
        let ice42 = views.get(1).unwrap();
        let fb_ice42_exp = ic55
            .transfer_nodes
            .first()
            .unwrap()
            .fallbacks
            .first()
            .unwrap()
            .expected_final_arr_min;
        assert!(
            (fb_ice42_exp - ice42.metrics.expected_arr_min.unwrap()).abs() < 1e-6,
            "fallback expected_final_arr_min ({fb_ice42_exp}) must reflect reconciled alt ({:?})",
            ice42.metrics.expected_arr_min
        );
        assert!(
            ic55.metrics.p90_duration_min.unwrap() > ic55.metrics.p10_duration_min.unwrap() + 5.0,
            "0% fallback must not collapse p10..p90 into a point mass: p10={:?}, p90={:?}",
            ic55.metrics.p10_duration_min,
            ic55.metrics.p90_duration_min
        );
        assert!(
            ic55.metrics.prob_fahrgastrechte_60m.unwrap() >= 0.065,
            "0% fallback must inherit ICE 42's >=60m Stuttgart miss risk, got {:?}",
            ic55.metrics.prob_fahrgastrechte_60m
        );
        assert!(
            ic55.metrics.expected_arr_min.unwrap() >= ice42.metrics.expected_arr_min.unwrap() - 0.5,
            "0% fallback exp_arr ({:?}) must not undercut its 97.9% ICE 42 target ({:?})",
            ic55.metrics.expected_arr_min,
            ice42.metrics.expected_arr_min
        );
        assert!(
            ice42.metrics.is_pareto_optimal,
            "real 92.5% ICE 42 must stay Pareto optimal"
        );
        assert!(
            !ic55.metrics.is_pareto_optimal,
            "broken 0% IC 55 falling back to ICE 42 must NOT be Pareto optimal"
        );
    }

    #[test]
    fn origin_cancel_fallbacks_never_exceed_one_hundred_percent() {
        use rtr_core::{
            ClusterEpoch, FeedId, LevelTag, OpenLicense, RouteId, StopId, TripId, TzId,
        };
        use rtr_routing::ItineraryMetrics;
        use rtr_timetable::builder::{RawLine, RawStop, RawTrip, TimetableBuilder};
        use rtr_timetable::model::TransferPolicy;
        use rtr_timetable::{LocationKind, StopTime};

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let a = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("ber").unwrap(),
                name: "Berlin Hbf".to_string(),
                lat: 52.52,
                lon: 13.37,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let c = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("lej").unwrap(),
                name: "Leipzig Hbf".to_string(),
                lat: 51.34,
                lon: 12.38,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        for (i, dep) in [0i64, 600, 1200, 1800].into_iter().enumerate() {
            let line = b
                .add_line(RawLine {
                    feed,
                    id: RouteId::new(format!("r{i}")).unwrap(),
                    agency: None,
                    agency_name: None,
                    operator_uid: None,
                    short_name: format!("ICE {i}"),
                    long_name: format!("ICE {i}"),
                    route_type: 101,
                    service_class: "ICE".into(),
                    is_long_distance: true,
                })
                .unwrap();
            b.add_trip(RawTrip {
                feed,
                line_key: line,
                id: TripId::new(format!("t{i}")).unwrap(),
                service_date: NaiveDate::from_ymd_opt(2026, 12, 23).unwrap(),
                short_name: format!("ICE {i}"),
                headsign: String::new(),
                block_id: None,
                direction_id: Some(0),
                stop_times: vec![
                    (
                        a,
                        StopTime {
                            arr: SchedEpoch::from_utc(dep),
                            dep: SchedEpoch::from_utc(dep),
                            seq: 1,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                    (
                        c,
                        StopTime {
                            arr: SchedEpoch::from_utc(dep + 3600),
                            dep: SchedEpoch::from_utc(dep + 3600),
                            seq: 2,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                ],
            });
        }
        let tt = b.build().unwrap();
        let mk_it =
            |id: &str, trip_idx: u32, dep: i64, on_plan: f64, p_cancel: f64| ResilientItinerary {
                id: id.to_string(),
                dep_sched: SchedEpoch::from_utc(dep),
                arr_sched: SchedEpoch::from_utc(dep + 3600),
                dep_rt: None,
                arr_rt: None,
                dep_min: dep / 60,
                arr_min: (dep + 3600) / 60,
                scheduled_duration_min: 60.0,
                origin_access_sec: 0,
                dest_access_sec: 0,
                transfers: 0,
                from_static_pass: false,
                transit_keys: Vec::new(),
                legs: vec![rtr_routing::LegSummary {
                    trip_idx,
                    line_name: format!("ICE {trip_idx}"),
                    service_class: "ICE".to_string(),
                    is_long_distance: true,
                    from_stop: "ber".to_string(),
                    from_name: "Berlin Hbf".to_string(),
                    to_stop: "lej".to_string(),
                    to_name: "Leipzig Hbf".to_string(),
                    sched_dep: SchedEpoch::from_utc(dep),
                    sched_arr: SchedEpoch::from_utc(dep + 3600),
                    rt_dep: None,
                    rt_arr: None,
                    dep_delay_sec: None,
                    arr_delay_sec: None,
                    rt_state: RealtimeState::NoData,
                    track_changed: false,
                    is_stay_seated_from_prev: false,
                    transfer_walk_before_sec: 0,
                    base_transfer_walk_before_sec: 0,
                    is_user_override: false,
                    default_transfer_walk_before_sec: 0,
                    board_seq: 1,
                    alight_seq: 2,
                    board_stop_idx: 0,
                    alight_stop_idx: 1,
                    has_forecast: true,
                    p_cancel: Some(p_cancel),
                    p_delay_gt5: Some(0.0),
                    p_delay_gt15: Some(0.0),
                    expected_delay_min: Some(0.0),
                }],
                metrics: ItineraryMetrics {
                    has_forecast: true,
                    prob_no_missed_transfer: Some(on_plan),
                    prob_origin_cancel: Some(p_cancel),
                    ..ItineraryMetrics::default()
                },
                risk_upper_bound: 0,
            };
        let target = mk_it("target", 0, 0, 0.94, 0.06);
        let route = RouteResponse {
            origin: "e1:ber".to_string(),
            destination: "e1:lej".to_string(),
            mode: rtr_core::TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            risk_profile: rtr_core::RiskProfile::Balanced,
            theta: 0.025,
            forecast_availability: ForecastAvailability::Available,
            rng_record: rtr_routing::RngSeedRecord::new(1, 16),
            itineraries: vec![
                target.clone(),
                mk_it("b1", 1, 600, 0.95, 0.0556),
                mk_it("b2", 2, 1200, 0.95, 0.0556),
                mk_it("b3", 3, 1800, 0.95, 0.0556),
            ],
            best_tradeoff_id: None,
            best_reliable_id: None,
            best_mean_id: None,
            best_cvar90_id: None,
            best_p90_id: None,
        };
        let ocf = build_origin_cancel_fallbacks(&tt, None, &route, &target, 0);
        assert_eq!(ocf.len(), 3);
        let sum_jp: f64 = ocf.iter().map(|f| f.joint_prob).sum();
        assert!(sum_jp <= 0.06 + 1e-9, "sum_jp={sum_jp} exceeded p_cancel");
        assert!(
            0.94 + sum_jp <= 1.0 + 1e-9,
            "on_plan + sum_jp={} exceeded 1.0",
            0.94 + sum_jp
        );
    }

    #[test]
    fn leg_has_active_live_rt_ignores_zero_scheduled_future_entries() {
        let mk_leg = |rt_dep: Option<RtEpoch>,
                      rt_arr: Option<RtEpoch>,
                      dep_delay_sec: Option<i32>,
                      arr_delay_sec: Option<i32>,
                      rt_state: RealtimeState,
                      track_changed: bool| LegApiView {
            trip_idx: 0,
            line_name: "ICE 1".to_string(),
            service_class: "ICE".to_string(),
            is_long_distance: true,
            from_stop: "a".to_string(),
            from_name: "A".to_string(),
            to_stop: "b".to_string(),
            to_name: "B".to_string(),
            sched_dep: SchedEpoch::from_utc(1_000),
            sched_arr: SchedEpoch::from_utc(4_600),
            rt_dep,
            rt_arr,
            dep_delay_sec,
            arr_delay_sec,
            rt_state,
            track_changed,
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: 0,
            has_forecast: false,
            p_cancel: None,
            p_delay_gt5: None,
            p_delay_gt15: None,
            expected_delay_min: None,
            trip_id: "t1".to_string(),
            raw_trip_id: "t1".to_string(),
            route_short: "ICE 1".to_string(),
            train_cat: "ICE".to_string(),
            from_id: "a".to_string(),
            to_id: "b".to_string(),
            terminus_name: None,
            dep_track: None,
            arr_track: None,
            dep_track_changed: false,
            arr_track_changed: false,
            dep_min: 0,
            arr_min: 60,
            scheduled_dep_min: 0,
            scheduled_arr_min: 60,
            live_delay_min: dep_delay_sec.map(|s| f64::from(s) / 60.0),
            live_dep_delay_min: dep_delay_sec.map(|s| f64::from(s) / 60.0),
            live_arr_delay_min: arr_delay_sec.map(|s| f64::from(s) / 60.0),
            live_upstream_delay_min: None,
            live_upstream_station: None,
            live_canceled: rt_state.is_unavailable(),
            is_ml_forecast: false,
            forecast_reason: None,
            is_telemetry_missing: false,
            expected_dep_delay_min: None,
            expected_arr_delay_min: None,
            arr_delay_pmf: Vec::new(),
            to_bottleneck_added_delay: 0.0,
            to_station_rho: 0.0,
            is_bottleneck_hub: false,
            boarding_suggestion: None,
            portion_warning: None,
            is_delayed_earlier_catch: false,
        };

        // Stray 0/0 scheduled RT entries must NOT trigger live summary leak on future dates.
        let scheduled_leg = mk_leg(
            Some(RtEpoch::from_utc(1_000)),
            Some(RtEpoch::from_utc(4_600)),
            Some(0),
            Some(0),
            RealtimeState::Scheduled,
            false,
        );
        let json = serde_json::to_value(&scheduled_leg).unwrap();
        assert_eq!(
            json.get("dep_track_changed"),
            Some(&serde_json::Value::Bool(false))
        );
        assert_eq!(
            json.get("arr_track_changed"),
            Some(&serde_json::Value::Bool(false))
        );
        assert!(!leg_has_active_live_rt(&scheduled_leg));
        assert!(!leg_has_active_live_rt(&mk_leg(
            None,
            None,
            None,
            None,
            RealtimeState::NoData,
            false,
        )));
        assert!(!leg_has_active_live_rt(&mk_leg(
            Some(RtEpoch::from_utc(1_000)),
            None,
            Some(0),
            None,
            RealtimeState::Delayed(0),
            false,
        )));
        assert!(!leg_has_active_live_rt(&mk_leg(
            Some(RtEpoch::from_utc(1_000)),
            None,
            Some(0),
            None,
            RealtimeState::Early(0),
            false,
        )));

        // Genuinely active live observations MUST keep live summary visible.
        assert!(leg_has_active_live_rt(&mk_leg(
            Some(RtEpoch::from_utc(1_180)),
            Some(RtEpoch::from_utc(4_600)),
            Some(180),
            Some(0),
            RealtimeState::Delayed(180),
            false,
        )));
        assert!(leg_has_active_live_rt(&mk_leg(
            Some(RtEpoch::from_utc(1_000)),
            Some(RtEpoch::from_utc(4_480)),
            Some(0),
            Some(-120),
            RealtimeState::Early(-120),
            false,
        )));
        assert!(leg_has_active_live_rt(&mk_leg(
            Some(RtEpoch::from_utc(1_060)),
            None,
            None,
            None,
            RealtimeState::Scheduled,
            false,
        )));
        assert!(leg_has_active_live_rt(&mk_leg(
            None,
            None,
            None,
            None,
            RealtimeState::Cancelled,
            false,
        )));
        assert!(leg_has_active_live_rt(&mk_leg(
            None,
            None,
            None,
            None,
            RealtimeState::Skipped,
            false,
        )));
        assert!(leg_has_active_live_rt(&mk_leg(
            None,
            None,
            None,
            None,
            RealtimeState::Scheduled,
            true,
        )));
        assert!(leg_has_active_live_rt(&mk_leg(
            None,
            None,
            None,
            None,
            RealtimeState::TrackChanged,
            false,
        )));
    }

    #[test]
    fn best_reliable_id_honors_deadline_and_excludes_canceled() {
        let mk_view = |id: &str, dur: f64, p_on_time: f64, p_dl: Option<f64>, is_canceled: bool| {
            ItineraryApiView {
                id: id.to_string(),
                dep_sched: SchedEpoch::from_utc(0),
                arr_sched: SchedEpoch::from_utc((dur * 60.0) as i64),
                dep_rt: None,
                arr_rt: None,
                dep_min: 0,
                arr_min: dur as i64,
                scheduled_duration_min: dur,
                origin_access_sec: 0,
                dest_access_sec: 0,
                transfers: 0,
                from_static_pass: false,
                transit_keys: Vec::new(),
                legs: Vec::new(),
                metrics: MetricsApiView {
                    has_forecast: true,
                    expected_arr_min: Some(dur),
                    expected_duration_min: Some(dur),
                    p10_duration_min: Some(dur),
                    p50_duration_min: Some(dur),
                    p80_duration_min: Some(dur),
                    p90_duration_min: Some(dur),
                    p95_duration_min: Some(dur),
                    cvar90_duration_min: Some(dur),
                    entropic_score_min: Some(dur),
                    prob_no_missed_transfer: Some(p_on_time),
                    prob_origin_cancel: Some(0.0),
                    prob_on_time_10m: Some(p_on_time),
                    prob_on_time_15m: Some(p_on_time),
                    prob_zugbindung_lifted_20m: Some(0.0),
                    prob_fahrgastrechte_60m: Some(0.0),
                    p90_arr_min: Some(dur),
                    cvar90_arr_min: Some(dur),
                    delta_vs_fastest_min: Some(0.0),
                    prob_within_fastest_20m: None,
                    prob_arrive_by_deadline: p_dl,
                    is_pareto_optimal: false,
                    is_fsd_dominated: false,
                    fsd_dominated_by: None,
                    arrival_peaks: Vec::new(),
                },
                risk_upper_bound: 0,
                scheduled_dep_min: 0,
                scheduled_arr_min: dur as i64,
                scheduled_wait_min: 0.0,
                has_delayed_earlier_catch: false,
                effective_dep_min: None,
                effective_arr_min: None,
                effective_duration_min: None,
                transfer_nodes: Vec::new(),
                origin_cancel_fallbacks: Vec::new(),
                bottleneck_warnings: Vec::new(),
                is_canceled,
                canceled_reason: is_canceled.then_some("Canceled"),
                canceled_source: is_canceled.then_some("live_feed"),
                score: (!is_canceled).then_some(dur),
                forecast_status: "full",
                forecast_opens_in_min: None,
                cascade_scenarios: Vec::new(),
            }
        };

        // Mirrors FRA->MUC 2026-12-23 deadline=05:50:
        // 06:03 misses deadline (p_dl=0.0) with higher p_on_time_15m=0.998;
        // 05:17 meets deadline (p_dl=0.997) with p_on_time_15m=0.97.
        let pool = vec![
            mk_view("canceled_fast", 200.0, 1.0, Some(1.0), true),
            mk_view("arr_0603", 300.0, 0.998, Some(0.0), false),
            mk_view("arr_0517", 340.0, 0.970, Some(0.997), false),
        ];
        assert_eq!(pool.first().unwrap().score, None);

        let with_dl = pick_api_winners(&pool, true);
        assert_eq!(with_dl.reliable.as_deref(), Some("arr_0517"));
        assert_eq!(with_dl.tradeoff.as_deref(), Some("arr_0517"));
        assert_eq!(with_dl.mean.as_deref(), Some("arr_0517"));
        assert_eq!(with_dl.p90.as_deref(), Some("arr_0517"));
        assert_eq!(with_dl.cvar90.as_deref(), Some("arr_0517"));

        let no_dl = pick_api_winners(&pool, false);
        assert_eq!(no_dl.reliable.as_deref(), Some("arr_0603"));
        assert_eq!(no_dl.tradeoff.as_deref(), Some("arr_0603"));
        assert_eq!(no_dl.mean.as_deref(), Some("arr_0603"));
        assert_eq!(no_dl.p90.as_deref(), Some("arr_0603"));
        assert_eq!(no_dl.cvar90.as_deref(), Some("arr_0603"));

        // When no viable candidate hits p_dl >= 0.5, all winners prefer p_dl > 0.0 over p_dl == 0.0.
        let partial_pool = vec![
            mk_view("arr_late", 300.0, 0.998, Some(0.0), false),
            mk_view("arr_maybe", 360.0, 0.920, Some(0.25), false),
        ];
        let pw = pick_api_winners(&partial_pool, true);
        assert_eq!(pw.reliable.as_deref(), Some("arr_maybe"));
        assert_eq!(pw.tradeoff.as_deref(), Some("arr_maybe"));
        assert_eq!(pw.mean.as_deref(), Some("arr_maybe"));
        assert_eq!(pw.p90.as_deref(), Some("arr_maybe"));
        assert_eq!(pw.cvar90.as_deref(), Some("arr_maybe"));

        // A 0% guaranteed-miss multi-transfer itinerary whose entropic score looks fast
        // via fallback must not beat a viable >=5% option for best_tradeoff_id.
        let mk_doomed = |id: &str, dur: f64, p_ok: f64, ent: f64| {
            let mut v = mk_view(id, dur, 0.90, None, false);
            v.transfers = 2;
            v.metrics.prob_no_missed_transfer = Some(p_ok);
            v.metrics.entropic_score_min = Some(ent);
            v
        };
        let mut viable = mk_view("viable_89pct", 414.7, 0.89, None, false);
        viable.transfers = 2;
        viable.metrics.prob_no_missed_transfer = Some(0.89);
        viable.metrics.entropic_score_min = Some(432.0);
        let vw = pick_api_winners(
            &[mk_doomed("doomed_0pct", 384.9, 0.0, 403.8), viable],
            false,
        );
        assert_eq!(vw.tradeoff.as_deref(), Some("viable_89pct"));
        assert_eq!(vw.mean.as_deref(), Some("viable_89pct"));
        assert_eq!(vw.cvar90.as_deref(), Some("viable_89pct"));
        assert_eq!(vw.p90.as_deref(), Some("viable_89pct"));
        assert_eq!(vw.reliable.as_deref(), Some("viable_89pct"));

        // When a metric winner is pruned, all five winners prefer visible viable rows.
        let mk_pruned_fast = || {
            let mut v = mk_view("pruned_fast", 300.0, 0.995, None, false);
            v.transfers = 1;
            v.metrics.prob_no_missed_transfer = Some(0.95);
            v
        };
        let mut visible_slower = mk_view("visible_slower", 320.0, 0.985, None, false);
        visible_slower.transfers = 1;
        visible_slower.metrics.prob_no_missed_transfer = Some(0.98);
        let mut pb = BTreeMap::new();
        pb.insert(
            "pruned_fast".to_string(),
            crate::planner_views::PrunedWitnessView {
                witness_id: "visible_slower".to_string(),
                reason: crate::planner_views::PruneReason::Overtaken,
            },
        );
        let pw_vis =
            pick_api_winners_with_pruned(&[mk_pruned_fast(), visible_slower], false, Some(&pb));
        assert_eq!(pw_vis.tradeoff.as_deref(), Some("visible_slower"));
        assert_eq!(pw_vis.mean.as_deref(), Some("visible_slower"));
        assert_eq!(pw_vis.cvar90.as_deref(), Some("visible_slower"));
        assert_eq!(pw_vis.p90.as_deref(), Some("visible_slower"));
        assert_eq!(pw_vis.reliable.as_deref(), Some("visible_slower"));

        // Fallback: if every candidate is pruned, still pick the best among them instead of None.
        let pw_only_pruned = pick_api_winners_with_pruned(&[mk_pruned_fast()], false, Some(&pb));
        assert_eq!(pw_only_pruned.reliable.as_deref(), Some("pruned_fast"));

        // Direct (transfers == 0) and unforecasted prob_no_missed_transfer (None) remain viable.
        let mut direct_low = mk_doomed("direct_low", 350.0, 0.0, 350.0);
        direct_low.transfers = 0;
        let mut unfc_prob = mk_doomed("unfc_prob", 360.0, 0.0, 360.0);
        unfc_prob.metrics.prob_no_missed_transfer = None;
        let mk_viable_slow = || {
            let mut v = mk_view("viable_slow", 420.0, 0.90, None, false);
            v.transfers = 1;
            v.metrics.prob_no_missed_transfer = Some(0.90);
            v
        };
        assert_eq!(
            pick_api_winners(&[direct_low, mk_viable_slow()], false)
                .cvar90
                .as_deref(),
            Some("direct_low")
        );
        assert_eq!(
            pick_api_winners(&[unfc_prob, mk_viable_slow()], false)
                .cvar90
                .as_deref(),
            Some("unfc_prob")
        );

        // When only unviable (<5%) multi-transfer options exist, still pick the best among them.
        let ow = pick_api_winners(
            &[
                mk_doomed("doomed_0pct", 384.9, 0.0, 403.8),
                mk_doomed("doomed_2pct", 420.0, 0.02, 440.0),
            ],
            false,
        );
        assert_eq!(ow.tradeoff.as_deref(), Some("doomed_0pct"));
    }

    #[test]
    fn forecast_warming_reports_warming_instead_of_not_covered() {
        let mk_leg = |arr_sec: i64| rtr_routing::LegSummary {
            trip_idx: 0,
            line_name: "ICE 1".to_string(),
            service_class: "ICE".to_string(),
            is_long_distance: true,
            from_stop: "a".to_string(),
            from_name: "A".to_string(),
            to_stop: "b".to_string(),
            to_name: "B".to_string(),
            sched_dep: SchedEpoch::from_utc(arr_sec - 3600),
            sched_arr: SchedEpoch::from_utc(arr_sec),
            rt_dep: None,
            rt_arr: None,
            dep_delay_sec: None,
            arr_delay_sec: None,
            rt_state: RealtimeState::NoData,
            track_changed: false,
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: 0,
            base_transfer_walk_before_sec: 0,
            is_user_override: false,
            default_transfer_walk_before_sec: 0,
            board_seq: 1,
            alight_seq: 2,
            board_stop_idx: 0,
            alight_stop_idx: 1,
            has_forecast: false,
            p_cancel: None,
            p_delay_gt5: None,
            p_delay_gt15: None,
            expected_delay_min: None,
        };
        let mk_it = |arr_sec: i64| ResilientItinerary {
            id: "it_warm".to_string(),
            dep_sched: SchedEpoch::from_utc(arr_sec - 3600),
            arr_sched: SchedEpoch::from_utc(arr_sec),
            dep_rt: None,
            arr_rt: None,
            dep_min: 0,
            arr_min: 60,
            scheduled_duration_min: 60.0,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 0,
            from_static_pass: false,
            transit_keys: Vec::new(),
            legs: vec![mk_leg(arr_sec)],
            metrics: rtr_routing::ItineraryMetrics::default(),
            risk_upper_bound: 0,
        };

        let warming = ForecastCtx {
            now_sec: 1_000,
            horizon_sec: 36 * 3600,
            model_available: true,
            forecast_warming: true,
        };
        let ready = ForecastCtx {
            forecast_warming: false,
            ..warming
        };

        let in_horizon = mk_it(1_000 + 18 * 3600);
        assert_eq!(
            leg_forecast_reason(in_horizon.legs.first().unwrap(), warming),
            Some("warming")
        );
        assert_eq!(
            itinerary_forecast_status(&in_horizon, warming),
            ("warming", None)
        );
        assert_eq!(
            leg_forecast_reason(in_horizon.legs.first().unwrap(), ready),
            Some("not_covered")
        );
        assert_eq!(
            itinerary_forecast_status(&in_horizon, ready),
            ("not_covered", None)
        );

        let far = mk_it(1_000 + 40 * 3600);
        assert_eq!(
            leg_forecast_reason(far.legs.first().unwrap(), warming),
            Some("beyond_horizon")
        );
        assert_eq!(itinerary_forecast_status(&far, warming).0, "beyond_horizon");

        let done = mk_it(500);
        assert_eq!(
            leg_forecast_reason(done.legs.first().unwrap(), warming),
            Some("completed")
        );
        assert_eq!(
            itinerary_forecast_status(&done, warming),
            ("completed", None)
        );
    }

    #[test]
    fn count_overlay_trips_for_date_scopes_future_date_and_ignores_zero_scheduled() {
        use rtr_core::{
            ClusterEpoch, FeedId, LevelTag, OpenLicense, RouteId, StopId, TripId, TzId,
        };
        use rtr_timetable::{
            LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
        };

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let a = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("s1").unwrap(),
                name: "Saarbrücken Hbf".into(),
                lat: 49.24,
                lon: 6.99,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let c = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("s2").unwrap(),
                name: "Würzburg Hbf".into(),
                lat: 49.80,
                lon: 9.93,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: RouteId::new("r1").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "ICE 1".into(),
                long_name: "ICE 1".into(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let today = NaiveDate::from_ymd_opt(2026, 12, 23).unwrap();
        let tomorrow = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        for (id, date, dep) in [
            ("t_today_del1", today, 1_000),
            ("t_today_del2", today, 2_000),
            ("t_today_can", today, 3_000),
            ("wdc8", tomorrow, 86_400 + 1_000),
            ("r5d2", tomorrow, 86_400 + 2_000),
        ] {
            b.add_trip(RawTrip {
                feed,
                line_key: line,
                id: TripId::new(id).unwrap(),
                service_date: date,
                short_name: "ICE 1".into(),
                headsign: String::new(),
                block_id: None,
                direction_id: Some(0),
                stop_times: vec![
                    (
                        a,
                        StopTime {
                            arr: SchedEpoch::from_utc(dep),
                            dep: SchedEpoch::from_utc(dep),
                            seq: 1,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                    (
                        c,
                        StopTime {
                            arr: SchedEpoch::from_utc(dep + 3_600),
                            dep: SchedEpoch::from_utc(dep + 3_600),
                            seq: 2,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                ],
            });
        }
        let tt = b.build().unwrap();
        let mut ov = RtOverlay::default();
        let set_delay = |ov: &mut RtOverlay, id: &str, d: NaiveDate, sec: i32| {
            let tidx = tt.trip_idx(&TripId::new(id).unwrap(), d).unwrap();
            ov.set_trip(
                tidx,
                TripRt {
                    trip_delay_sec: Some(sec),
                    state: if sec > 0 {
                        RealtimeState::Delayed(sec)
                    } else {
                        RealtimeState::Scheduled
                    },
                    stop_events: Vec::new(),
                    update_ts: None,
                    track_overrides: Vec::new(),
                    ..TripRt::NO_DATA
                },
            );
        };
        set_delay(&mut ov, "t_today_del1", today, 300);
        set_delay(&mut ov, "t_today_del2", today, 600);
        let can_idx = tt
            .trip_idx(&TripId::new("t_today_can").unwrap(), today)
            .unwrap();
        ov.set_trip(
            can_idx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Cancelled,
                stop_events: Vec::new(),
                update_ts: None,
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        // Tomorrow: wdc8 delayed +10m, r5d2 stray 0/0 scheduled entry.
        set_delay(&mut ov, "wdc8", tomorrow, 600);
        set_delay(&mut ov, "r5d2", tomorrow, 0);

        assert_eq!(count_overlay_trips_for_date(&tt, &ov, today), (3, 2, 1));
        assert_eq!(count_overlay_trips_for_date(&tt, &ov, tomorrow), (1, 1, 0));

        // Simulate post-midnight rollover where `today` is now 2026-12-24 and a past
        // query (`2026-12-23`) or empty past date (`2026-12-22`) is requested.
        let mk_global_live = |date_str: &str| LiveOverlayBody {
            date_str: date_str.to_string(),
            feed_timestamp: 100_000,
            total_entities: 5_000,
            matched_trips: 1_964,
            delayed_trips: 408,
            canceled_trips: 1,
            last_refresh_source: "live:openboards+siri+gtfs-rt",
            simulated_trip_ids: Vec::new(),
        };

        // Empty past date (2026-12-22, no active legs) must NOT leak today's global counts.
        let mut past_empty = mk_global_live("2026-12-22");
        apply_non_today_live_scoping(
            &mut past_empty,
            &tt,
            &ov,
            Some(tomorrow),
            "2026-12-22",
            false,
        );
        assert_eq!(past_empty.matched_trips, 0);
        assert_eq!(past_empty.delayed_trips, 0);
        assert_eq!(past_empty.canceled_trips, 0);
        assert_eq!(past_empty.last_refresh_source, "none");

        // Past date with active overnight trips scopes strictly to that past date's counts.
        let mut past_active = mk_global_live("2026-12-23");
        apply_non_today_live_scoping(
            &mut past_active,
            &tt,
            &ov,
            Some(tomorrow),
            "2026-12-23",
            true,
        );
        assert_eq!(past_active.matched_trips, 3);
        assert_eq!(past_active.delayed_trips, 2);
        assert_eq!(past_active.canceled_trips, 1);
        assert_eq!(
            past_active.last_refresh_source,
            "live:openboards+siri+gtfs-rt"
        );

        // Today (2026-12-24) keeps global live counts intact.
        let mut today_live = mk_global_live("2026-12-24");
        apply_non_today_live_scoping(
            &mut today_live,
            &tt,
            &ov,
            Some(tomorrow),
            "2026-12-24",
            true,
        );
        assert_eq!(today_live.matched_trips, 1_964);
        assert_eq!(today_live.delayed_trips, 408);
        assert_eq!(today_live.canceled_trips, 1);
        assert_eq!(
            today_live.last_refresh_source,
            "live:openboards+siri+gtfs-rt"
        );
    }

    #[test]
    fn stale_ml_live_jump_guard_anchors_13lmk_and_preserves_mild_recovery() {
        use rtr_core::{FactorVec, JourneyUidV2, LegKind, OpenLicense};
        use rtr_routing::{
            CandidateTransitLeg, ForecastSnapshotMeta, InMemoryForecastSource, NUM_DELAY_BINS,
            StopEventForecast,
        };
        use rtr_timetable::{LocationKind, RawLine, RawTrip, TimetableBuilder, TransferPolicy};

        // 1. Reproduce MEX12 13lmk Heilbronn Hbf: live_dep=38m, live_arr=30m, 10m from Lauffen,
        //    stale RV forecast exp=1.43m, pmf=[0, 0.689, 0.182, 0.074, ...].
        let mut stale_pmf = [0.0f32; NUM_DELAY_BINS];
        stale_pmf[1] = 0.689;
        stale_pmf[2] = 0.182;
        stale_pmf[3] = 0.074;
        stale_pmf[4] = 0.028;
        stale_pmf[5] = 0.015;
        stale_pmf[6] = 0.0077;
        stale_pmf[8] = 0.0043;
        let stale_fc = StopEventForecast::from_factor_vec_with_stats(
            0.01,
            0.027,
            0.0043,
            1.432,
            1.2,
            1.9,
            2.6,
            3.9,
            5.2,
            stale_pmf,
            None,
            FactorVec([0.0; FactorVec::DIM]),
        );

        let anchored = anchor_forecast_to_live_delay(&stale_fc, Some(30.0), 10.0, false)
            .expect("stale 1.43m forecast must anchor against +30m live delay on 10m run");
        // floor = 30.0 - 0.20 * 10.0 = 28.0m (bin 9: [20, 30])
        assert_eq!(anchored.pmf15[0], 0.0);
        for &p in anchored.pmf15.iter().take(9) {
            assert_eq!(p, 0.0);
        }
        let sum: f64 = anchored.pmf15.iter().map(|&v| f64::from(v)).sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
        assert!(
            anchored.expected_delay_min >= 28.0 && anchored.expected_delay_min <= 30.0,
            "expected={}",
            anchored.expected_delay_min
        );
        assert!((anchored.p_gt5 - 1.0).abs() < 1e-5);
        assert!((anchored.p_gt15 - 1.0).abs() < 1e-5);
        assert!(anchored.p50_delay_min <= anchored.p80_delay_min);
        assert!(anchored.p80_delay_min <= anchored.p90_delay_min);
        assert!(anchored.p90_delay_min <= anchored.p95_delay_min);
        assert!(anchored.p95_delay_min <= anchored.cvar90_delay_min);
        assert_eq!(anchored.p_cancel, stale_fc.p_cancel);

        // 2. Overshoot prevention: live_arr=31m on 5m run (floor=30m, bin 10 [30,45] mid=37.5m).
        let no_over = anchor_forecast_to_live_delay(&stale_fc, Some(31.0), 5.0, false)
            .expect("stale 1.43m must anchor against +31m");
        assert!(
            no_over.expected_delay_min >= 30.0 && no_over.expected_delay_min <= 31.0,
            "expected overshoot: {}",
            no_over.expected_delay_min
        );

        // 3. Negative guards: legitimate mild recovery (live=15m, run=60m, fc=10m -> floor=3m),
        //    canceled stop, live < 10m, and None.
        let mut mild_pmf = [0.0f32; NUM_DELAY_BINS];
        mild_pmf[6] = 0.6;
        mild_pmf[7] = 0.4;
        let mild_fc = StopEventForecast::from_factor_vec_with_stats(
            0.01,
            1.0,
            0.0,
            10.0,
            9.5,
            11.0,
            12.0,
            13.5,
            14.2,
            mild_pmf,
            None,
            FactorVec([0.0; FactorVec::DIM]),
        );
        assert!(anchor_forecast_to_live_delay(&mild_fc, Some(15.0), 60.0, false).is_none());
        assert!(anchor_forecast_to_live_delay(&stale_fc, Some(30.0), 10.0, true).is_none());
        assert!(anchor_forecast_to_live_delay(&stale_fc, Some(9.9), 10.0, false).is_none());
        assert!(anchor_forecast_to_live_delay(&stale_fc, None, 10.0, false).is_none());

        // 4. End-to-end AnchoredForecastSource + compute_live_anchor_run_min consistency.
        let now = 1_798_082_506i64;
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                rtr_core::FeedId::new("rv").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "ab".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mk_stop = |id: &str, name: &str, lat: f64, lon: f64| rtr_timetable::RawStop {
            feed,
            id: StopId::new(id).unwrap(),
            name: name.into(),
            lat,
            lon,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        };
        let s0 = b
            .add_stop(mk_stop("S0", "Stuttgart Hbf", 48.784, 9.182))
            .unwrap();
        let s1 = b
            .add_stop(mk_stop("S1", "Lauffen(Neckar)", 49.077, 9.153))
            .unwrap();
        let s2 = b
            .add_stop(mk_stop("S2", "Heilbronn Hbf", 49.142, 9.208))
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: rtr_core::RouteId::new("MEX12").unwrap(),
                agency: Some(AgencyId::new("SWEG").unwrap()),
                agency_name: Some("SWEG".into()),
                operator_uid: None,
                short_name: "MEX12".into(),
                long_name: "MEX12".into(),
                route_type: 109,
                service_class: "MEX".into(),
                is_long_distance: false,
            })
            .unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("13lmk").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(),
            short_name: "MEX12".into(),
            headsign: "Heilbronn Hbf".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    s0,
                    rtr_timetable::StopTime {
                        arr: SchedEpoch::from_utc(now - 600),
                        dep: SchedEpoch::from_utc(now - 300),
                        seq: 10,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s1,
                    rtr_timetable::StopTime {
                        arr: SchedEpoch::from_utc(now + 1200),
                        dep: SchedEpoch::from_utc(now + 1260),
                        seq: 16,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s2,
                    rtr_timetable::StopTime {
                        arr: SchedEpoch::from_utc(now + 1860), // 10m after Lauffen dep
                        dep: SchedEpoch::from_utc(now + 1860),
                        seq: 18,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let tidx = TripIdx(0);
        let mut ov = RtOverlay::empty();
        ov.set_trip(
            tidx,
            TripRt {
                trip_delay_sec: None,
                state: RealtimeState::Delayed(30 * 60),
                stop_events: vec![
                    StopEventRt {
                        arr_delay_sec: Some(37 * 60),
                        dep_delay_sec: Some(33 * 60),
                        state: RealtimeState::Delayed(37 * 60),
                        track_changed: false,
                        uncertainty_sec: None,
                    },
                    StopEventRt {
                        arr_delay_sec: Some(30 * 60),
                        dep_delay_sec: Some(30 * 60),
                        state: RealtimeState::Delayed(30 * 60),
                        track_changed: false,
                        uncertainty_sec: None,
                    },
                    StopEventRt {
                        arr_delay_sec: Some(30 * 60),
                        dep_delay_sec: None,
                        state: RealtimeState::Delayed(30 * 60),
                        track_changed: false,
                        uncertainty_sec: None,
                    },
                ],
                update_ts: Some(EpochSec::new(now)),
                track_overrides: Vec::new(),
                ..TripRt::NO_DATA
            },
        );
        let juid = JourneyUidV2::parse("jv2_bebf610852e8b32d").unwrap();
        let op = OperatorUid::parse("rv:SWEG").unwrap();
        let run_key = TransitRunKey::try_new(
            LegKind::Transit,
            op,
            juid.clone(),
            StopId::new("S0").unwrap(),
            StopId::new("S2").unwrap(),
            SchedEpoch::from_utc(now - 300),
        )
        .unwrap();
        let mut base = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(now - 60)),
            bundle_sha256: None,
            copula_nu: rtr_core::StudentNu::GAUSSIAN_SENTINEL,
        });
        base.insert(juid.clone(), 18, stale_fc.clone());
        let cand = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(now - 300),
            arr_sched: SchedEpoch::from_utc(now + 1860),
            dep_rt: Some(RtEpoch::from_utc(now - 300 + 33 * 60)),
            arr_rt: Some(RtEpoch::from_utc(now + 1860 + 30 * 60)),
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 0,
            transit_keys: vec![run_key.clone()],
            legs: vec![CandidateTransitLeg {
                trip_idx: 0,
                line_name: "MEX12".into(),
                service_class: "MEX".into(),
                is_long_distance: false,
                board_stop_idx: 0,
                alight_stop_idx: 2,
                board_stop: StopId::new("S0").unwrap(),
                alight_stop: StopId::new("S2").unwrap(),
                board_stop_name: "Stuttgart Hbf".into(),
                alight_stop_name: "Heilbronn Hbf".into(),
                board_seq: 10,
                alight_seq: 18,
                sched_dep: SchedEpoch::from_utc(now - 300),
                sched_arr: SchedEpoch::from_utc(now + 1860),
                rt_dep: Some(RtEpoch::from_utc(now - 300 + 33 * 60)),
                rt_arr: Some(RtEpoch::from_utc(now + 1860 + 30 * 60)),
                dep_delay_sec: Some(33 * 60),
                arr_delay_sec: Some(30 * 60),
                rt_state: RealtimeState::Delayed(30 * 60),
                track_changed: false,
                is_stay_seated_from_prev: false,
                transfer_walk_before_sec: 0,
                base_transfer_walk_before_sec: 0,
                is_user_override: false,
                default_transfer_walk_before_sec: 0,
                transfer_is_same_platform: false,
                transfer_is_same_island: false,
                transfer_distance_m: None,
                board_pos: None,
                alight_pos: None,
                run_key,
            }],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        let wrapped = build_anchored_forecast(&tt, &ov, &[cand], &base)
            .expect("must produce AnchoredForecastSource for stale 13lmk");
        let served = wrapped.event_forecast(&juid, 18).unwrap();
        assert!(served.expected_delay_min >= 28.0 && served.expected_delay_min <= 30.0);
        // Base ForecastSource remains 100% unmodified.
        assert!((base.event_forecast(&juid, 18).unwrap().expected_delay_min - 1.432).abs() < 1e-6);
    }

    #[test]
    fn fallback_filter_prunes_strictly_slower_earlier_options_and_keeps_same_wave_and_doomed_guards()
     {
        // 1. Direct unit check on @Mannheim (ICE 43, ECE 85, ICE 47, ICE 42):
        //    prunes ICE 43 (08:37->11:46) and ECE 85 (08:46->11:46), keeps BOTH
        //    same-wave arrivals ICE 47 (08:56->11:10) and ICE 42 (09:33->11:10).
        let mannheim = [
            (517, 706, true), // ICE 43
            (526, 706, true), // ECE 85
            (536, 670, true), // ICE 47
            (573, 670, true), // ICE 42
        ];
        assert_eq!(prune_dominated_fallback_indices(&mannheim), vec![2, 3]);

        // 2. Direct unit check on @Stuttgart (MEX14 10:29->11:10, IC 87 11:14->12:46, MEX14 11:29->12:10):
        //    prunes IC 87, keeps both MEX14 services.
        let stuttgart = [
            (629, 670, true), // MEX14 10:29
            (674, 766, true), // IC 87 11:14
            (689, 730, true), // MEX14 11:29
        ];
        assert_eq!(prune_dominated_fallback_indices(&stuttgart), vec![0, 2]);

        // 3. Doomed/high-cancel later option must NEVER prune a viable earlier option.
        let doomed_later = [
            (517, 706, true),  // viable ICE 43
            (536, 670, false), // doomed faster option (onward_catch_prob < 0.05 / p_cancel >= 0.50)
        ];
        assert_eq!(prune_dominated_fallback_indices(&doomed_later), vec![0, 1]);

        // 4. End-to-end build_transfer_fallbacks & build_origin_cancel_fallbacks verification.
        use rtr_core::OpenLicense;
        use rtr_routing::{ItineraryMetrics, RngSeedRecord};
        use rtr_timetable::{
            LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
        };

        let anchor = 1_798_066_800i64; // 2026-12-24 00:00
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                rtr_core::FeedId::new("fv").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "ab".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mk_stop = |id: &str, name: &str, lat: f64, lon: f64| RawStop {
            feed,
            id: StopId::new(id).unwrap(),
            name: name.into(),
            lat,
            lon,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        };
        let s0 = b
            .add_stop(mk_stop("MA", "Mannheim Hbf", 49.479, 8.469))
            .unwrap();
        let s1 = b.add_stop(mk_stop("BO", "Bondorf", 48.523, 8.831)).unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: rtr_core::RouteId::new("ICE").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                agency_name: Some("DB Fernverkehr".into()),
                operator_uid: None,
                short_name: "ICE".into(),
                long_name: "ICE".into(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("t0").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(),
            short_name: "ICE".into(),
            headsign: "Bondorf".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    s0,
                    StopTime {
                        arr: SchedEpoch::from_utc(anchor + 506 * 60),
                        dep: SchedEpoch::from_utc(anchor + 513 * 60),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(anchor + 670 * 60),
                        dep: SchedEpoch::from_utc(anchor + 670 * 60),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let mk_leg = |trip_idx: u32,
                      line: &str,
                      dep_m: i64,
                      arr_m: i64,
                      p_cancel: f64|
         -> rtr_routing::LegSummary {
            rtr_routing::LegSummary {
                trip_idx,
                line_name: line.into(),
                service_class: line.into(),
                is_long_distance: true,
                from_stop: "MA".to_string(),
                to_stop: "BO".to_string(),
                from_name: "Mannheim Hbf".into(),
                to_name: "Bondorf".into(),
                board_stop_idx: 0,
                alight_stop_idx: 1,
                board_seq: 1,
                alight_seq: 2,
                sched_dep: SchedEpoch::from_utc(anchor + dep_m * 60),
                sched_arr: SchedEpoch::from_utc(anchor + arr_m * 60),
                rt_dep: None,
                rt_arr: None,
                dep_delay_sec: None,
                arr_delay_sec: None,
                rt_state: RealtimeState::Scheduled,
                track_changed: false,
                is_stay_seated_from_prev: false,
                transfer_walk_before_sec: 0,
                base_transfer_walk_before_sec: 0,
                is_user_override: false,
                default_transfer_walk_before_sec: 0,
                has_forecast: true,
                p_cancel: Some(p_cancel),
                p_delay_gt5: Some(0.0),
                p_delay_gt15: Some(0.0),
                expected_delay_min: Some(0.0),
            }
        };
        let mk_alt = |id: &str,
                      trip_idx: u32,
                      line: &str,
                      dep_m: i64,
                      arr_m: i64,
                      p_cancel: f64,
                      onward_catch: Option<f64>|
         -> ResilientItinerary {
            let legs = vec![mk_leg(trip_idx, line, dep_m, arr_m, p_cancel)];
            let catch = onward_catch.map(|c| vec![c]).unwrap_or_default();
            ResilientItinerary {
                id: id.into(),
                dep_sched: SchedEpoch::from_utc(anchor + dep_m * 60),
                arr_sched: SchedEpoch::from_utc(anchor + arr_m * 60),
                dep_rt: None,
                arr_rt: None,
                dep_min: dep_m,
                arr_min: arr_m,
                scheduled_duration_min: (arr_m - dep_m) as f64,
                origin_access_sec: 0,
                dest_access_sec: 0,
                transfers: 0,
                transit_keys: Vec::new(),
                legs,
                from_static_pass: false,
                metrics: ItineraryMetrics {
                    has_forecast: true,
                    expected_duration_min: Some((arr_m - dep_m) as f64),
                    p10_duration_min: Some((arr_m - dep_m) as f64),
                    p50_duration_min: Some((arr_m - dep_m) as f64),
                    p80_duration_min: Some((arr_m - dep_m) as f64),
                    p90_duration_min: Some((arr_m - dep_m) as f64),
                    p95_duration_min: Some((arr_m - dep_m) as f64),
                    cvar90_duration_min: Some((arr_m - dep_m) as f64),
                    entropic_score_min: Some((arr_m - dep_m) as f64),
                    prob_no_missed_transfer: onward_catch.or(Some(1.0)),
                    prob_origin_cancel: Some(p_cancel),
                    prob_on_time_10m: Some(1.0),
                    prob_on_time_15m: Some(1.0),
                    prob_zugbindung_lifted_20m: Some(0.0),
                    prob_fahrgastrechte_60m: Some(0.0),
                    prob_arrive_by_deadline: None,
                    transfer_catch_probs: catch,
                    ..ItineraryMetrics::default()
                },
                risk_upper_bound: 0,
            }
        };
        let plan_prev = mk_leg(100, "S3", 491, 506, 0.0);
        let plan_next = mk_leg(101, "IC55", 513, 670, 0.0);
        let mut plan = mk_alt("plan", 100, "S3", 491, 670, 0.0, Some(0.5));
        plan.legs = vec![plan_prev.clone(), plan_next.clone()];
        plan.transfers = 1;

        let route = RouteResponse {
            origin: "Schifferstadt".into(),
            destination: "Bondorf".into(),
            mode: TicketMode::Flex,
            risk_profile: RiskProfile::Balanced,
            walk_pace: WalkPace::Fast,
            theta: 0.05,
            forecast_availability: ForecastAvailability::Available,
            rng_record: RngSeedRecord::new(1, 1000),
            itineraries: vec![
                plan.clone(),
                mk_alt("ice43", 201, "ICE 43", 517, 706, 0.01, None),
                mk_alt("ece85", 202, "ECE 85", 526, 706, 0.01, None),
                mk_alt("ice47", 203, "ICE 47", 536, 670, 0.01, None),
                mk_alt("ice42", 204, "ICE 42", 573, 670, 0.01, None),
            ],
            best_mean_id: None,
            best_cvar90_id: None,
            best_p90_id: None,
            best_reliable_id: None,
            best_tradeoff_id: None,
        };
        let mut cidx: ClusterLegIndex = HashMap::new();
        for (alt_idx, alt) in route.itineraries.iter().enumerate() {
            for (li, al) in alt.legs.iter().enumerate() {
                if let Some(cl) = tt.cluster_of(rtr_timetable::StopIdx(al.board_stop_idx)) {
                    cidx.entry(cl).or_default().push((
                        al.sched_dep.get(),
                        al.trip_idx,
                        alt_idx,
                        li,
                    ));
                }
            }
        }
        for list in cidx.values_mut() {
            list.sort_unstable_by_key(|&(dep, _, alt_idx, li)| (dep, alt_idx, li));
        }
        let mut pmf = [0.0f32; rtr_routing::NUM_DELAY_BINS];
        pmf[8] = 1.0; // [15, 20] -> misses IC55
        let tx_fbs = build_transfer_fallbacks(
            &tt,
            None,
            &route,
            &cidx,
            None,
            &plan,
            &plan_prev,
            &plan_next,
            &pmf,
            true,
            5,
            2,
            anchor,
            Some(0.0),
            1.0,
        );
        let tx_ids: Vec<&str> = tx_fbs
            .iter()
            .filter_map(|f| f.source_it_id.as_deref())
            .collect();
        assert_eq!(tx_ids, vec!["ice47", "ice42"]);

        // Delayed-earlier-catch fallback whose *credited* departure (same 1m + 15% haircut as
        // `meat.rs`) is already unreachable once the primary transfer is missed must be dropped
        // instead of claiming phantom earlier arrivals (e.g. S1 10:35 -> ICE 1173 10:00 +43m).
        let mut dc_prev = plan_prev.clone();
        dc_prev.sched_arr = SchedEpoch::from_utc(anchor + 635 * 60);
        dc_prev.rt_arr = Some(RtEpoch::from_utc(anchor + 635 * 60));
        let mut dc_next = plan_next.clone();
        dc_next.sched_dep = SchedEpoch::from_utc(anchor + 637 * 60);
        dc_next.rt_dep = Some(RtEpoch::from_utc(anchor + 637 * 60));
        let mut dc_plan = plan.clone();
        dc_plan.legs = vec![dc_prev.clone(), dc_next.clone()];
        let mut ice1173 = mk_alt("ice1173_ghost", 310, "ICE 1173", 600, 730, 0.0, None);
        if let Some(lg) = ice1173.legs.first_mut() {
            lg.sched_dep = SchedEpoch::from_utc(anchor + 600 * 60);
            lg.rt_dep = Some(RtEpoch::from_utc(anchor + 643 * 60));
            lg.dep_delay_sec = Some(43 * 60);
            lg.rt_state = RealtimeState::Delayed(43 * 60);
        }
        let ice915 = mk_alt("ice915_real", 311, "ICE 915", 656, 790, 0.0, None);
        let mut dc_route = route.clone();
        dc_route.itineraries = vec![dc_plan.clone(), ice1173, ice915];
        let mut dc_cidx: ClusterLegIndex = HashMap::new();
        for (ai, alt) in dc_route.itineraries.iter().enumerate() {
            for (li, lg) in alt.legs.iter().enumerate() {
                if let Some(cl) = tt.cluster_of(rtr_timetable::StopIdx(lg.board_stop_idx)) {
                    let eff = lg.rt_dep.map_or(lg.sched_dep.get(), RtEpoch::get);
                    dc_cidx
                        .entry(cl)
                        .or_default()
                        .push((eff, lg.trip_idx, ai, li));
                }
            }
        }
        for list in dc_cidx.values_mut() {
            list.sort_unstable_by_key(|&(dep, _, alt_idx, li)| (dep, alt_idx, li));
        }
        let dc_fbs = build_transfer_fallbacks(
            &tt,
            None,
            &dc_route,
            &dc_cidx,
            None,
            &dc_plan,
            &dc_prev,
            &dc_next,
            &pmf,
            true,
            2,
            0,
            anchor,
            Some(0.15),
            1.0,
        );
        let dc_ids: Vec<&str> = dc_fbs
            .iter()
            .filter_map(|f| f.source_it_id.as_deref())
            .collect();
        assert_eq!(dc_ids, vec!["ice915_real"]);

        // Non-delayed-earlier-catch delayed leg (10:36 +2m -> credited 10:36.85, reach=-1 < 1)
        // must also be dropped, and surviving interleaved trains sort by credited dep monotonically.
        let mut short_delayed = mk_alt("short_delayed", 312, "IC 901", 636, 760, 0.0, None);
        if let Some(lg) = short_delayed.legs.first_mut() {
            lg.sched_dep = SchedEpoch::from_utc(anchor + 636 * 60);
            lg.rt_dep = Some(RtEpoch::from_utc(anchor + 638 * 60));
            lg.dep_delay_sec = Some(2 * 60);
            lg.rt_state = RealtimeState::Delayed(2 * 60);
        }
        let mut inter_a = mk_alt("delay_a", 313, "ICE 701", 635, 775, 0.0, None);
        if let Some(lg) = inter_a.legs.first_mut() {
            lg.sched_dep = SchedEpoch::from_utc(anchor + 635 * 60);
            lg.rt_dep = Some(RtEpoch::from_utc(anchor + 650 * 60));
            lg.dep_delay_sec = Some(15 * 60);
            lg.rt_state = RealtimeState::Delayed(15 * 60);
        }
        let inter_b = mk_alt("ontime_b", 314, "ICE 702", 649, 770, 0.0, None);
        let inter_c = mk_alt("ontime_c", 315, "ICE 703", 660, 780, 0.0, None);
        dc_route.itineraries = vec![dc_plan.clone(), short_delayed, inter_b, inter_a, inter_c];
        dc_cidx.clear();
        for (ai, alt) in dc_route.itineraries.iter().enumerate() {
            for (li, lg) in alt.legs.iter().enumerate() {
                if let Some(cl) = tt.cluster_of(rtr_timetable::StopIdx(lg.board_stop_idx)) {
                    let eff = lg.rt_dep.map_or(lg.sched_dep.get(), RtEpoch::get);
                    dc_cidx
                        .entry(cl)
                        .or_default()
                        .push((eff, lg.trip_idx, ai, li));
                }
            }
        }
        for list in dc_cidx.values_mut() {
            list.sort_unstable_by_key(|&(dep, _, alt_idx, li)| (dep, alt_idx, li));
        }
        let inter_fbs = build_transfer_fallbacks(
            &tt,
            None,
            &dc_route,
            &dc_cidx,
            None,
            &dc_plan,
            &dc_prev,
            &dc_next,
            &pmf,
            true,
            2,
            0,
            anchor,
            Some(0.15),
            1.0,
        );
        let inter_ids: Vec<&str> = inter_fbs
            .iter()
            .filter_map(|f| f.source_it_id.as_deref())
            .collect();
        assert_eq!(inter_ids, vec!["delay_a", "ontime_b", "ontime_c"]);
        assert_eq!(inter_fbs.first().map(|f| f.max_trigger_delay_min), Some(9));
        assert_eq!(inter_fbs.get(1).map(|f| f.min_trigger_delay_min), Some(10));
        assert_eq!(inter_fbs.get(1).map(|f| f.max_trigger_delay_min), Some(12));

        // Live-delayed incoming leg uses `prev_eff_arr_min` (10:45), not `prev_sched_arr_min` (10:35).
        let mut late_prev = dc_prev.clone();
        late_prev.sched_arr = SchedEpoch::from_utc(anchor + 635 * 60);
        late_prev.rt_arr = Some(RtEpoch::from_utc(anchor + 645 * 60));
        let mut late_next = dc_next.clone();
        late_next.sched_dep = SchedEpoch::from_utc(anchor + 650 * 60);
        late_next.rt_dep = Some(RtEpoch::from_utc(anchor + 650 * 60));
        let mut late_plan = dc_plan.clone();
        late_plan.legs = vec![late_prev.clone(), late_next.clone()];
        let mut ghost_late = mk_alt("ghost_late", 316, "ICE 801", 620, 760, 0.0, None);
        if let Some(lg) = ghost_late.legs.first_mut() {
            lg.sched_dep = SchedEpoch::from_utc(anchor + 620 * 60);
            lg.rt_dep = Some(RtEpoch::from_utc(anchor + 652 * 60));
            lg.dep_delay_sec = Some(32 * 60);
            lg.rt_state = RealtimeState::Delayed(32 * 60);
        }
        let real_late = mk_alt("real_late", 317, "ICE 802", 670, 795, 0.0, None);
        dc_route.itineraries = vec![late_plan.clone(), ghost_late, real_late];
        dc_cidx.clear();
        for (ai, alt) in dc_route.itineraries.iter().enumerate() {
            for (li, lg) in alt.legs.iter().enumerate() {
                if let Some(cl) = tt.cluster_of(rtr_timetable::StopIdx(lg.board_stop_idx)) {
                    let eff = lg.rt_dep.map_or(lg.sched_dep.get(), RtEpoch::get);
                    dc_cidx
                        .entry(cl)
                        .or_default()
                        .push((eff, lg.trip_idx, ai, li));
                }
            }
        }
        for list in dc_cidx.values_mut() {
            list.sort_unstable_by_key(|&(dep, _, alt_idx, li)| (dep, alt_idx, li));
        }
        let late_fbs = build_transfer_fallbacks(
            &tt,
            None,
            &dc_route,
            &dc_cidx,
            None,
            &late_plan,
            &late_prev,
            &late_next,
            &pmf,
            true,
            2,
            3,
            anchor,
            Some(0.5),
            1.0,
        );
        let late_ids: Vec<&str> = late_fbs
            .iter()
            .filter_map(|f| f.source_it_id.as_deref())
            .collect();
        assert_eq!(late_ids, vec!["real_late"]);
        assert_eq!(
            late_fbs.first().map(|f| f.expected_trigger_arr_min),
            Some(649.0)
        );

        // Already-missed live transfer (e.g. ICE 9591 +31m arriving 1158 vs S41 1130, walk 5m):
        // on-time trains departing before `prev_eff_arr_min + min_transfer_min` (1163) must be
        // dropped so miss mass never lands on time-traveling fallbacks (RE20 1132 / FEX 1140 / RE8 1146).
        let mut tt_prev = dc_prev.clone();
        tt_prev.sched_arr = SchedEpoch::from_utc(anchor + 1127 * 60);
        tt_prev.rt_arr = Some(RtEpoch::from_utc(anchor + 1158 * 60));
        let mut tt_next = dc_next.clone();
        tt_next.sched_dep = SchedEpoch::from_utc(anchor + 1130 * 60);
        tt_next.rt_dep = None;
        let mut tt_plan = dc_plan.clone();
        tt_plan.legs = vec![tt_prev.clone(), tt_next.clone()];
        let re20_past = mk_alt("re20_past", 320, "RE20", 1132, 1139, 0.0, None);
        let fex_past = mk_alt("fex_past", 321, "FEX", 1140, 1148, 0.0, None);
        let re8_past = mk_alt("re8_past", 322, "RE8", 1146, 1153, 0.0, None);
        let re3_reach = mk_alt("re3_reach", 323, "RE3", 1164, 1171, 0.0, None);
        let mut tt_route = dc_route.clone();
        tt_route.itineraries = vec![tt_plan.clone(), re20_past, fex_past, re8_past, re3_reach];
        let mut tt_cidx = dc_cidx.clone();
        tt_cidx.clear();
        for (ai, alt) in tt_route.itineraries.iter().enumerate() {
            for (li, lg) in alt.legs.iter().enumerate() {
                if let Some(cl) = tt.cluster_of(rtr_timetable::StopIdx(lg.board_stop_idx)) {
                    let eff = lg.rt_dep.map_or(lg.sched_dep.get(), RtEpoch::get);
                    tt_cidx
                        .entry(cl)
                        .or_default()
                        .push((eff, lg.trip_idx, ai, li));
                }
            }
        }
        for list in tt_cidx.values_mut() {
            list.sort_unstable_by_key(|&(dep, _, alt_idx, li)| (dep, alt_idx, li));
        }
        // Raw slack is (1130 - 1158) - 5 = -33: already missed even at +0m.
        let tt_fbs = build_transfer_fallbacks(
            &tt,
            None,
            &tt_route,
            &tt_cidx,
            None,
            &tt_plan,
            &tt_prev,
            &tt_next,
            &pmf,
            true,
            5,
            -33,
            anchor,
            Some(0.0),
            1.0,
        );
        let tt_ids: Vec<&str> = tt_fbs
            .iter()
            .filter_map(|f| f.source_it_id.as_deref())
            .collect();
        assert_eq!(tt_ids, vec!["re3_reach"]);
        let tt_fb0 = tt_fbs.first().unwrap();
        assert_eq!(tt_fb0.min_trigger_delay_min, 0);
        assert_eq!(tt_fb0.trigger_label, "If ≥+0m late");

        // Already-missed transfer with two fallbacks (`raw_max_catch_delay_min = -2`):
        // the first trigger must start at 0 (`If +0..Xm late`) and retain the `[0, 1]` PMF bin.
        let mut am_prev = dc_prev.clone();
        am_prev.sched_arr = SchedEpoch::from_utc(anchor + 1127 * 60);
        am_prev.rt_arr = Some(RtEpoch::from_utc(anchor + 1130 * 60));
        let mut am_next = dc_next.clone();
        am_next.sched_dep = SchedEpoch::from_utc(anchor + 1133 * 60); // eff_buf=3, min_tx=5 => raw=-2
        am_next.rt_dep = None;
        let mut am_plan = dc_plan.clone();
        am_plan.legs = vec![am_prev.clone(), am_next.clone()];
        let am_fb1 = mk_alt("am_fb1", 324, "RE10", 1140, 1180, 0.0, None); // reach=1140-5-1130=5
        let am_fb2 = mk_alt("am_fb2", 325, "RE11", 1170, 1210, 0.0, None); // reach=1170-5-1130=35
        let mut am_route = dc_route.clone();
        am_route.itineraries = vec![am_plan.clone(), am_fb1, am_fb2];
        let mut am_cidx = dc_cidx.clone();
        am_cidx.clear();
        for (ai, alt) in am_route.itineraries.iter().enumerate() {
            for (li, lg) in alt.legs.iter().enumerate() {
                if let Some(cl) = tt.cluster_of(rtr_timetable::StopIdx(lg.board_stop_idx)) {
                    let eff = lg.rt_dep.map_or(lg.sched_dep.get(), RtEpoch::get);
                    am_cidx
                        .entry(cl)
                        .or_default()
                        .push((eff, lg.trip_idx, ai, li));
                }
            }
        }
        for list in am_cidx.values_mut() {
            list.sort_unstable_by_key(|&(dep, _, alt_idx, li)| (dep, alt_idx, li));
        }
        let mut am_pmf = [0.0f32; rtr_routing::NUM_DELAY_BINS];
        am_pmf[0] = 0.4; // [0, 1) bin — must NOT be dropped
        am_pmf[8] = 0.6; // [15, 20) bin
        let am_fbs = build_transfer_fallbacks(
            &tt,
            None,
            &am_route,
            &am_cidx,
            None,
            &am_plan,
            &am_prev,
            &am_next,
            &am_pmf,
            true,
            5,
            -2,
            anchor,
            Some(0.0),
            1.0,
        );
        assert_eq!(am_fbs.len(), 2);
        let am_fb0 = am_fbs.first().unwrap();
        let am_fb1_res = am_fbs.get(1).unwrap();
        assert_eq!(am_fb0.min_trigger_delay_min, 0);
        assert_eq!(am_fb0.max_trigger_delay_min, 5);
        assert_eq!(am_fb0.trigger_label, "If +0..5m late");
        assert!(
            (am_fb0.trigger_prob - 0.4).abs() < 1e-3,
            "expected [0,1) PMF bin mass 0.4, got {}",
            am_fb0.trigger_prob
        );
        assert_eq!(am_fb1_res.min_trigger_delay_min, 6);
        assert!((am_fb1_res.trigger_prob - 0.6).abs() < 1e-3);

        // Origin-cancel backups: same pruning + high-cancel later option does not prune ICE 43.
        let mut oc_route = route.clone();
        oc_route.itineraries = vec![
            mk_alt("orig", 300, "S3", 491, 670, 0.6, None),
            mk_alt("ice43", 301, "ICE 43", 517, 706, 0.01, None),
            mk_alt("ice47_bad", 302, "ICE 47", 536, 670, 0.80, None), // high cancel -> must NOT prune ICE 43!
        ];
        let oc_fbs = build_origin_cancel_fallbacks(
            &tt,
            None,
            &oc_route,
            oc_route.itineraries.first().unwrap(),
            anchor,
        );
        let oc_ids: Vec<&str> = oc_fbs
            .iter()
            .filter_map(|f| f.source_it_id.as_deref())
            .collect();
        assert_eq!(oc_ids, vec!["ice43", "ice47_bad"]);

        oc_route.itineraries = vec![
            mk_alt("orig", 300, "S3", 491, 670, 0.6, None),
            mk_alt("ice43", 301, "ICE 43", 517, 706, 0.01, None),
            mk_alt("ice47", 302, "ICE 47", 536, 670, 0.01, None),
            mk_alt("ice42", 303, "ICE 42", 573, 670, 0.01, None),
        ];
        let oc_fbs2 = build_origin_cancel_fallbacks(
            &tt,
            None,
            &oc_route,
            oc_route.itineraries.first().unwrap(),
            anchor,
        );
        let oc_ids2: Vec<&str> = oc_fbs2
            .iter()
            .filter_map(|f| f.source_it_id.as_deref())
            .collect();
        assert_eq!(oc_ids2, vec!["ice47", "ice42"]);
    }

    #[test]
    fn late_catch_api_fields_eff_dep_fallbacks_and_ic87_dedup() {
        use rtr_core::OpenLicense;
        use rtr_routing::{ItineraryMetrics, RngSeedRecord};
        use rtr_timetable::{
            LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
        };

        let anchor = 1_798_066_800i64; // 2026-12-24 00:00
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                rtr_core::FeedId::new("fv").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "cd".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mk_stop = |id: &str, name: &str, lat: f64, lon: f64| RawStop {
            feed,
            id: StopId::new(id).unwrap(),
            name: name.into(),
            lat,
            lon,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        };
        let s0 = b
            .add_stop(mk_stop("ST", "Stuttgart Hbf", 48.784, 9.182))
            .unwrap();
        let s1 = b.add_stop(mk_stop("BO", "Bondorf", 48.523, 8.831)).unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: rtr_core::RouteId::new("IC87").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                agency_name: Some("DB".into()),
                operator_uid: None,
                short_name: "IC 87".into(),
                long_name: "IC 87".into(),
                route_type: 101,
                service_class: "IC".into(),
                is_long_distance: true,
            })
            .unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("t0").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(),
            short_name: "IC 87".into(),
            headsign: "Bondorf".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    s0,
                    StopTime {
                        arr: SchedEpoch::from_utc(anchor + 600 * 60),
                        dep: SchedEpoch::from_utc(anchor + 600 * 60),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(anchor + 660 * 60),
                        dep: SchedEpoch::from_utc(anchor + 660 * 60),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let mk_leg = |trip_idx: u32,
                      line: &str,
                      cat: &str,
                      dep_m: i64,
                      arr_m: i64,
                      dep_delay_m: Option<i64>|
         -> rtr_routing::LegSummary {
            rtr_routing::LegSummary {
                trip_idx,
                line_name: line.into(),
                service_class: cat.into(),
                is_long_distance: true,
                from_stop: "ST".to_string(),
                to_stop: "BO".to_string(),
                from_name: "Stuttgart Hbf".into(),
                to_name: "Bondorf".into(),
                board_stop_idx: 0,
                alight_stop_idx: 1,
                board_seq: 1,
                alight_seq: 2,
                sched_dep: SchedEpoch::from_utc(anchor + dep_m * 60),
                sched_arr: SchedEpoch::from_utc(anchor + arr_m * 60),
                rt_dep: dep_delay_m.map(|d| RtEpoch::from_utc(anchor + (dep_m + d) * 60)),
                rt_arr: dep_delay_m.map(|d| RtEpoch::from_utc(anchor + (arr_m + d) * 60)),
                dep_delay_sec: dep_delay_m.map(|d| (d * 60) as i32),
                arr_delay_sec: dep_delay_m.map(|d| (d * 60) as i32),
                rt_state: match dep_delay_m {
                    Some(d) if d > 0 => RealtimeState::Delayed((d * 60) as i32),
                    _ => RealtimeState::Scheduled,
                },
                track_changed: false,
                is_stay_seated_from_prev: false,
                transfer_walk_before_sec: 0,
                base_transfer_walk_before_sec: 0,
                is_user_override: false,
                default_transfer_walk_before_sec: 0,
                has_forecast: true,
                p_cancel: Some(0.01),
                p_delay_gt5: Some(0.0),
                p_delay_gt15: Some(0.0),
                expected_delay_min: Some(0.0),
            }
        };
        let mk_alt = |id: &str, legs: Vec<rtr_routing::LegSummary>| -> ResilientItinerary {
            let first = legs.first().unwrap();
            let last = legs.last().unwrap();
            let dep_sched = first.sched_dep;
            let arr_sched = last.sched_arr;
            let dep_rt = first.rt_dep;
            let arr_rt = last.rt_arr;
            let exp_dur = ((arr_rt.map_or(arr_sched.get(), RtEpoch::get)
                - dep_rt.map_or(dep_sched.get(), RtEpoch::get))
                / 60)
                .max(0) as f64;
            ResilientItinerary {
                id: id.into(),
                dep_sched,
                arr_sched,
                dep_rt,
                arr_rt,
                dep_min: (dep_sched.get() - anchor) / 60,
                arr_min: (arr_sched.get() - anchor) / 60,
                scheduled_duration_min: ((arr_sched.get() - dep_sched.get()) / 60) as f64,
                origin_access_sec: 0,
                dest_access_sec: 0,
                transfers: legs.len().saturating_sub(1) as u8,
                transit_keys: Vec::new(),
                legs,
                from_static_pass: false,
                metrics: ItineraryMetrics {
                    has_forecast: true,
                    expected_duration_min: Some(exp_dur),
                    prob_no_missed_transfer: Some(0.5),
                    prob_origin_cancel: Some(0.01),
                    transfer_catch_probs: vec![0.5; 1],
                    ..ItineraryMetrics::default()
                },
                risk_upper_bound: 0,
            }
        };

        // Plan catches a delayed earlier onward train:
        // prev arrives 10:10 (610); next scheduled 10:00 (600) -> +20m -> eff_dep 10:20 (620),
        // arr_sched 10:40 (640) -> +20m -> eff_arr 11:00 (660).
        let plan_prev = mk_leg(100, "S1", "S", 580, 610, None);
        let plan_next = mk_leg(101, "RE1", "RE", 600, 640, Some(20));
        let plan = mk_alt("plan", vec![plan_prev.clone(), plan_next.clone()]);

        // Backup 1: delayed earlier train (595 < 600, +35m -> eff_dep 630 > 620!).
        // Must be indexed/found by eff_dep AND flagged is_delayed_earlier_catch = true!
        let delayed_backup = mk_alt(
            "delayed_fb",
            vec![mk_leg(201, "RE2", "RE", 595, 635, Some(35))], // eff_dep=630, eff_arr=670
        );
        // Backup 2 & 3: cross-feed alias "IC87" vs "IC 87" at the exact same effective departure (660),
        // must dedup into a single bucket!
        let ic87_a = mk_alt(
            "ic87_nospace",
            vec![mk_leg(202, "IC87", "IC", 660, 720, None)],
        );
        let ic87_b = mk_alt(
            "ic87_space",
            vec![mk_leg(203, "IC 87", "IC", 660, 725, None)],
        );

        let route = RouteResponse {
            origin: "Stuttgart Hbf".into(),
            destination: "Bondorf".into(),
            mode: TicketMode::Flex,
            risk_profile: RiskProfile::Balanced,
            walk_pace: WalkPace::Normal,
            theta: 0.05,
            forecast_availability: ForecastAvailability::Available,
            rng_record: RngSeedRecord::new(1, 1000),
            itineraries: vec![plan, delayed_backup, ic87_a, ic87_b],
            best_mean_id: None,
            best_cvar90_id: None,
            best_p90_id: None,
            best_reliable_id: None,
            best_tradeoff_id: None,
        };
        assert_eq!(canonical_route_short_key("IC87"), "IC87");
        assert_eq!(canonical_route_short_key("IC 87"), "IC87");
        assert_eq!(canonical_route_short_key(" ic  87 "), "IC87");

        let boarding_empty = HashMap::new();
        let views = build_itinerary_views(
            &tt,
            &RtOverlay::empty(),
            &rtr_routing::NoForecastSource,
            None,
            &route,
            &boarding_empty,
            None,
            anchor,
            None,
            None,
            ForecastCtx {
                now_sec: anchor + 500 * 60,
                horizon_sec: 3600,
                model_available: true,
                forecast_warming: false,
            },
        );
        let plan_v = views.iter().find(|v| v.id == "plan").unwrap();
        assert!(plan_v.has_delayed_earlier_catch);
        assert!(!plan_v.legs.first().unwrap().is_delayed_earlier_catch);
        assert!(plan_v.legs.get(1).unwrap().is_delayed_earlier_catch);
        let tn0 = plan_v.transfer_nodes.first().unwrap();
        assert!(tn0.is_delayed_earlier_catch);

        let fb_ids: Vec<&str> = tn0
            .fallbacks
            .iter()
            .filter_map(|f| f.source_it_id.as_deref())
            .collect();
        // delayed_fb (eff_dep=630 > 620) MUST be included; IC87 / IC 87 must dedup to the faster 720 one!
        assert_eq!(fb_ids, vec!["delayed_fb", "ic87_nospace"]);
        let dfb = tn0.fallbacks.first().unwrap();
        assert!(dfb.is_delayed_earlier_catch);
        // later_than_plan_min uses plan_arrival_min (eff_arr = 660), NOT raw arr_sched (640):
        // dfb.scheduled_final_arr_min (635) - 660 = -25 (not 635 - 640 = -5).
        assert_eq!(dfb.later_than_plan_min, 635 - 660);

        // JSON serialization includes is_delayed_earlier_catch: true on all 3 structs.
        let j = serde_json::to_value(plan_v).unwrap();
        assert_eq!(
            j.pointer("/legs/1/is_delayed_earlier_catch"),
            Some(&serde_json::Value::Bool(true))
        );
        assert_eq!(
            j.pointer("/transfer_nodes/0/is_delayed_earlier_catch"),
            Some(&serde_json::Value::Bool(true))
        );
        assert_eq!(
            j.pointer("/transfer_nodes/0/fallbacks/0/is_delayed_earlier_catch"),
            Some(&serde_json::Value::Bool(true))
        );

        // Cross-feed alias of the *missed* train must never be offered as a fallback for itself.
        let mut self_alias_route = route.clone();
        self_alias_route.itineraries = vec![
            mk_alt("orig_ic", vec![mk_leg(300, "IC 87", "IC", 660, 720, None)]),
            mk_alt("alias_ic", vec![mk_leg(301, "IC87", "IC", 660, 720, None)]),
            mk_alt("later_ic", vec![mk_leg(302, "IC 87", "IC", 720, 780, None)]),
        ];
        let oc_fbs = build_origin_cancel_fallbacks(
            &tt,
            None,
            &self_alias_route,
            self_alias_route.itineraries.first().unwrap(),
            anchor,
        );
        let oc_ids: Vec<&str> = oc_fbs
            .iter()
            .filter_map(|f| f.source_it_id.as_deref())
            .collect();
        assert_eq!(oc_ids, vec!["later_ic"]);
    }

    #[test]
    fn ic87_alias_itin_dedup_and_post_reconcile_oc_dominance() {
        use rtr_core::OpenLicense;
        use rtr_routing::{ItineraryMetrics, RngSeedRecord};
        use rtr_timetable::{
            LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
        };

        // 1) Itinerary-level IC87 vs IC 87 cross-feed alias dedup via build_itinerary_views.
        let anchor = 1_798_066_800i64;
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                rtr_core::FeedId::new("fv").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "ef".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mk_stop = |id: &str, name: &str, lat: f64, lon: f64| RawStop {
            feed,
            id: StopId::new(id).unwrap(),
            name: name.into(),
            lat,
            lon,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        };
        let s0 = b
            .add_stop(mk_stop("ST", "Stuttgart Hbf", 48.784, 9.182))
            .unwrap();
        let s1 = b.add_stop(mk_stop("BO", "Bondorf", 48.523, 8.831)).unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: rtr_core::RouteId::new("IC87").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                agency_name: Some("DB".into()),
                operator_uid: None,
                short_name: "IC 87".into(),
                long_name: "IC 87".into(),
                route_type: 101,
                service_class: "IC".into(),
                is_long_distance: true,
            })
            .unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("t0").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(),
            short_name: "IC 87".into(),
            headsign: "Bondorf".into(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    s0,
                    StopTime {
                        arr: SchedEpoch::from_utc(anchor + 975 * 60),
                        dep: SchedEpoch::from_utc(anchor + 975 * 60),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s1,
                    StopTime {
                        arr: SchedEpoch::from_utc(anchor + 1123 * 60),
                        dep: SchedEpoch::from_utc(anchor + 1123 * 60),
                        seq: 2,
                        pickup: false,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let mk_leg = |trip_idx: u32,
                      label: &str,
                      cat: &str,
                      from: &str,
                      to: &str,
                      dep_m: i64,
                      arr_m: i64,
                      dep_delay_m: Option<i64>|
         -> rtr_routing::LegSummary {
            rtr_routing::LegSummary {
                trip_idx,
                line_name: label.into(),
                service_class: cat.into(),
                is_long_distance: cat == "IC",
                from_stop: from.into(),
                to_stop: to.into(),
                from_name: from.into(),
                to_name: to.into(),
                board_stop_idx: 0,
                alight_stop_idx: 1,
                board_seq: 1,
                alight_seq: 2,
                sched_dep: SchedEpoch::from_utc(anchor + dep_m * 60),
                sched_arr: SchedEpoch::from_utc(anchor + arr_m * 60),
                rt_dep: dep_delay_m.map(|d| RtEpoch::from_utc(anchor + (dep_m + d) * 60)),
                rt_arr: dep_delay_m.map(|d| RtEpoch::from_utc(anchor + (arr_m + d) * 60)),
                dep_delay_sec: dep_delay_m.map(|d| (d * 60) as i32),
                arr_delay_sec: dep_delay_m.map(|d| (d * 60) as i32),
                rt_state: match dep_delay_m {
                    Some(d) if d > 0 => RealtimeState::Delayed((d * 60) as i32),
                    _ => RealtimeState::Scheduled,
                },
                track_changed: false,
                is_stay_seated_from_prev: false,
                transfer_walk_before_sec: 0,
                base_transfer_walk_before_sec: 0,
                is_user_override: false,
                default_transfer_walk_before_sec: 0,
                has_forecast: true,
                p_cancel: Some(0.01),
                p_delay_gt5: Some(0.0),
                p_delay_gt15: Some(0.0),
                expected_delay_min: Some(0.0),
            }
        };
        let mk_it = |id: &str, legs: Vec<rtr_routing::LegSummary>| -> ResilientItinerary {
            let first = legs.first().unwrap();
            let last = legs.last().unwrap();
            let dep_sched = first.sched_dep;
            let arr_sched = last.sched_arr;
            let dep_rt = first.rt_dep;
            let arr_rt = last.rt_arr;
            let exp_dur = ((arr_rt.map_or(arr_sched.get(), RtEpoch::get)
                - dep_rt.map_or(dep_sched.get(), RtEpoch::get))
                / 60)
                .max(0) as f64;
            ResilientItinerary {
                id: id.into(),
                dep_sched,
                arr_sched,
                dep_rt,
                arr_rt,
                dep_min: (dep_sched.get() - anchor) / 60,
                arr_min: (arr_sched.get() - anchor) / 60,
                scheduled_duration_min: ((arr_sched.get() - dep_sched.get()) / 60) as f64,
                origin_access_sec: 0,
                dest_access_sec: 0,
                transfers: legs.len().saturating_sub(1) as u8,
                transit_keys: Vec::new(),
                legs,
                from_static_pass: false,
                metrics: ItineraryMetrics {
                    has_forecast: true,
                    expected_duration_min: Some(exp_dur),
                    prob_no_missed_transfer: Some(0.9),
                    prob_origin_cancel: Some(0.01),
                    ..ItineraryMetrics::default()
                },
                risk_upper_bound: 0,
            }
        };

        // Tie on RT/forecast: prefers spaced "IC 87" over "IC87".
        let it_nospace = mk_it(
            "it_nospace",
            vec![
                mk_leg(10, "RE2", "RE", "964k", "ak7f", 975, 998, None),
                mk_leg(11, "IC87", "IC", "5o99", "7dul", 1005, 1123, None),
            ],
        );
        let it_spaced = mk_it(
            "it_spaced",
            vec![
                mk_leg(10, "RE2", "RE", "964k", "ak7f", 975, 998, None),
                mk_leg(12, "IC 87", "IC", "5o99", "7dul", 1005, 1123, None),
            ],
        );
        // Active live RT on "IC87" beats un-annotated "IC 87".
        let it_rt_nospace = mk_it(
            "it_rt_nospace",
            vec![
                mk_leg(20, "RB42", "RB", "c33r", "e47c", 976, 1032, None),
                mk_leg(21, "IC87", "IC", "57ri", "7dul", 1039, 1123, Some(2)),
            ],
        );
        let it_nort_spaced = mk_it(
            "it_nort_spaced",
            vec![
                mk_leg(20, "RB42", "RB", "c33r", "e47c", 976, 1032, None),
                mk_leg(22, "IC 87", "IC", "57ri", "7dul", 1039, 1123, None),
            ],
        );
        // Distinct arrival minute stays intact.
        let it_distinct_arr = mk_it(
            "it_distinct_arr",
            vec![
                mk_leg(20, "RB42", "RB", "c33r", "e47c", 976, 1032, None),
                mk_leg(23, "IC 87", "IC", "57ri", "7dul", 1039, 1128, None),
            ],
        );

        let route = RouteResponse {
            origin: "Stuttgart Hbf".into(),
            destination: "Bondorf".into(),
            mode: TicketMode::Flex,
            risk_profile: RiskProfile::Balanced,
            walk_pace: WalkPace::Normal,
            theta: 0.05,
            forecast_availability: ForecastAvailability::Available,
            rng_record: RngSeedRecord::new(1, 1000),
            itineraries: vec![
                it_nospace,
                it_spaced,
                it_rt_nospace,
                it_nort_spaced,
                it_distinct_arr,
            ],
            best_mean_id: None,
            best_cvar90_id: None,
            best_p90_id: None,
            best_reliable_id: None,
            best_tradeoff_id: None,
        };
        let boarding_empty = HashMap::new();
        let views = build_itinerary_views(
            &tt,
            &RtOverlay::empty(),
            &rtr_routing::NoForecastSource,
            None,
            &route,
            &boarding_empty,
            None,
            anchor,
            None,
            None,
            ForecastCtx {
                now_sec: anchor + 900 * 60,
                horizon_sec: 3600,
                model_available: true,
                forecast_warming: false,
            },
        );
        let ids: Vec<&str> = views.iter().map(|v| v.id.as_str()).collect();
        // `format_display_train_label` now canonicalizes `"IC87"` -> `"IC 87"` upstream,
        // so `it_nospace` and `it_spaced` tie on spaced label and both render `"IC 87"`;
        // deterministic id tie-break keeps `it_nospace`, while active RT keeps `it_rt_nospace`.
        assert_eq!(ids, vec!["it_nospace", "it_rt_nospace", "it_distinct_arr"]);
        assert_eq!(
            views
                .first()
                .and_then(|v| v.legs.get(1))
                .map(|l| l.route_short.as_str()),
            Some("IC 87")
        );
        assert_eq!(
            views
                .get(1)
                .and_then(|v| v.legs.get(1))
                .map(|l| l.route_short.as_str()),
            Some("IC 87")
        );

        // 2) Post-reconciliation origin_cancel expected-arrival dominance + mass conservation.
        let mk_fb = |route: &str,
                     eff_dep: f64,
                     exp_arr: f64,
                     catch: f64,
                     jp: f64,
                     id: &str|
         -> FallbackOptionApiView {
            FallbackOptionApiView {
                trigger_label: "If canceled".into(),
                next_trip_id: id.into(),
                next_route_short: route.into(),
                next_dep_min: eff_dep as i64,
                next_live_dep_delay_min: None,
                next_eff_dep_min: eff_dep,
                wait_added_min: 10.0,
                scheduled_final_arr_min: 1120,
                expected_final_arr_min: exp_arr,
                expected_added_delay_min: 10.0,
                later_than_plan_min: 10,
                trigger_prob: jp,
                joint_prob: jp,
                min_trigger_delay_min: 0,
                max_trigger_delay_min: 0,
                catch_prob: catch,
                expected_trigger_arr_min: eff_dep,
                missed_route_short: "ICE".into(),
                missed_dep_min: 840,
                walk_min: 0,
                fallback_legs: Vec::new(),
                is_delayed_earlier_catch: false,
                fallback_kind: "transfer",
                is_synthesized: false,
                source_it_id: Some(id.into()),
                synth_dist: None,
            }
        };

        // RE50 (1126.51) is strictly dominated by later viable RE1 (1123.68): RE50 dropped, jp transferred.
        let mut fbs = vec![
            mk_fb("RE50", 858.0, 1126.51, 0.99, 0.002, "re50"),
            mk_fb("RE1", 880.0, 1123.68, 0.99, 0.001, "re1"),
        ];
        prune_dominated_origin_cancel_post_reconcile(&mut fbs);
        assert_eq!(fbs.len(), 1);
        let survivor = fbs.first().unwrap();
        assert_eq!(survivor.next_route_short, "RE1");
        assert!((survivor.joint_prob - 0.003).abs() < 1e-9);
        assert!((survivor.trigger_prob - 0.003).abs() < 1e-9);

        // Negative guards: doomed later, lower catch_prob later, and <=0.5m MC noise keep both.
        let mut doomed = vec![
            mk_fb("RE50", 858.0, 1126.51, 0.99, 0.002, "re50"),
            mk_fb("RE1", 880.0, 1120.00, 0.02, 0.001, "re1"),
        ];
        prune_dominated_origin_cancel_post_reconcile(&mut doomed);
        assert_eq!(doomed.len(), 2);

        let mut less_reliable = vec![
            mk_fb("RE50", 858.0, 1126.51, 0.99, 0.002, "re50"),
            mk_fb("RE1", 880.0, 1120.00, 0.80, 0.001, "re1"),
        ];
        prune_dominated_origin_cancel_post_reconcile(&mut less_reliable);
        assert_eq!(less_reliable.len(), 2);

        let mut noise = vec![
            mk_fb("RE50", 858.0, 1126.51, 0.99, 0.002, "re50"),
            mk_fb("RE1", 880.0, 1126.20, 0.99, 0.001, "re1"),
        ];
        prune_dominated_origin_cancel_post_reconcile(&mut noise);
        assert_eq!(noise.len(), 2);

        // 3) reconcile_metrics_with_fallbacks refreshes zero-mass origin_cancel exp_arr from fb_dists.
        let mut metrics = MetricsApiView {
            has_forecast: true,
            expected_arr_min: Some(900.0),
            expected_duration_min: Some(100.0),
            p10_duration_min: None,
            p50_duration_min: None,
            p80_duration_min: None,
            p90_duration_min: None,
            p95_duration_min: None,
            cvar90_duration_min: None,
            entropic_score_min: None,
            prob_no_missed_transfer: Some(0.9),
            prob_origin_cancel: Some(0.01),
            prob_on_time_10m: None,
            prob_on_time_15m: None,
            prob_zugbindung_lifted_20m: None,
            prob_fahrgastrechte_60m: None,
            p90_arr_min: None,
            cvar90_arr_min: None,
            delta_vs_fastest_min: None,
            prob_within_fastest_20m: None,
            prob_arrive_by_deadline: None,
            is_pareto_optimal: false,
            is_fsd_dominated: false,
            fsd_dominated_by: None,
            arrival_peaks: Vec::new(),
        };
        let mut oc_zero = vec![mk_fb("RE50", 858.0, 1120.0, 0.99, 0.0, "re50")];
        let mut fb_dists = HashMap::new();
        fb_dists.insert(
            "re50".to_string(),
            FallbackArrDist {
                expected_arr_min: 1126.51,
                arr_sched_min: 1120.0,
                arr_atoms: vec![(1126.51, 1.0)],
                prob_fahrgastrechte_60m: 0.0,
                prob_arrive_by_deadline: None,
            },
        );
        reconcile_metrics_with_fallbacks(
            &mut metrics,
            &mut [],
            &mut oc_zero,
            800.0,
            1110.0,
            None,
            0.05,
            &fb_dists,
            &HashMap::new(),
        );
        assert!((oc_zero.first().unwrap().expected_final_arr_min - 1126.51).abs() < 1e-6);
    }

    #[test]
    fn timetable_backed_fallbacks_recover_hourly_trains_and_dedup_re14ab() {
        use rtr_core::OpenLicense;
        use rtr_routing::{ItineraryMetrics, RngSeedRecord, StopEventForecast};
        use rtr_timetable::{
            LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
        };

        // 1) Trigger conditions for timetable supplement.
        assert!(needs_timetable_fallback_supplement(600, &[]));
        assert!(needs_timetable_fallback_supplement(600, &[900, 1200]));
        assert!(needs_timetable_fallback_supplement(
            600,
            &[600 + 50 * 60, 600 + 70 * 60, 600 + 90 * 60]
        ));
        assert!(needs_timetable_fallback_supplement(
            600,
            &[600 + 15 * 60, 600 + 90 * 60, 600 + 120 * 60]
        ));
        assert!(!needs_timetable_fallback_supplement(
            600,
            &[600 + 15 * 60, 600 + 45 * 60, 600 + 75 * 60]
        ));

        // Dense morning + late-day transfer at same hub split into 2 non-starving windows!
        let packed =
            pack_hub_fallback_windows(&[(600 * 60, 100), (645 * 60, 120), (1081 * 60, 300)]);
        assert_eq!(packed.len(), 2);
        assert_eq!(packed.first().copied(), Some((585 * 60, 825 * 60, 120)));
        assert_eq!(packed.get(1).copied(), Some((1066 * 60, 1261 * 60, 300)));

        // 2) Build timetable: Origin (MA) -> Hub (ST) -> Dest (BO).
        // Origin route response only contains the plan (RE14a@12:29) and a +3h train
        // (MEX14@15:29), simulating the 40-capped slice dropping 13:29 & 14:29.
        // Plus duplicate RE14a / RE14b at the exact same (dep=15:29, arr=16:29)!
        let anchor = 1_798_066_800i64; // 2026-12-24 00:00
        let svc_date = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                rtr_core::FeedId::new("rv").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "12".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mk_stop = |id: &str, name: &str, lat: f64, lon: f64| RawStop {
            feed,
            id: StopId::new(id).unwrap(),
            name: name.into(),
            lat,
            lon,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        };
        let ma = b
            .add_stop(mk_stop("MA", "Mannheim Hbf", 49.479, 8.469))
            .unwrap();
        let st = b
            .add_stop(mk_stop("ST", "Stuttgart Hbf", 48.784, 9.182))
            .unwrap();
        let bo = b.add_stop(mk_stop("BO", "Bondorf", 48.523, 8.831)).unwrap();
        let mk_line = |b: &mut TimetableBuilder, id: &str, name: &str, cat: &str| {
            b.add_line(RawLine {
                feed,
                id: rtr_core::RouteId::new(id).unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                agency_name: Some("DB".into()),
                operator_uid: None,
                short_name: name.into(),
                long_name: name.into(),
                route_type: 109,
                service_class: cat.into(),
                is_long_distance: false,
            })
            .unwrap()
        };
        let l_ic = mk_line(&mut b, "IC1", "IC 1", "IC");
        let l_re14a = mk_line(&mut b, "RE14a", "RE14a", "RE");
        let l_re14b = mk_line(&mut b, "RE14b", "RE14b", "RE");
        let l_mex14 = mk_line(&mut b, "MEX14", "MEX14", "MEX");
        let add_leg_trip = |b: &mut TimetableBuilder,
                            line,
                            tid: &str,
                            name: &str,
                            s0,
                            s1,
                            dep_m: i64,
                            arr_m: i64| {
            b.add_trip(RawTrip {
                feed,
                line_key: line,
                id: TripId::new(tid).unwrap(),
                service_date: svc_date,
                short_name: name.into(),
                headsign: "Bondorf".into(),
                direction_id: Some(0),
                block_id: None,
                stop_times: vec![
                    (
                        s0,
                        StopTime {
                            arr: SchedEpoch::from_utc(anchor + dep_m * 60),
                            dep: SchedEpoch::from_utc(anchor + dep_m * 60),
                            seq: 1,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                    (
                        s1,
                        StopTime {
                            arr: SchedEpoch::from_utc(anchor + arr_m * 60),
                            dep: SchedEpoch::from_utc(anchor + arr_m * 60),
                            seq: 2,
                            pickup: false,
                            drop_off: true,
                        },
                    ),
                ],
            });
        };
        // Plan: MA->ST 11:40-12:20 (700-740), ST->BO 12:29-13:29 (749-809).
        add_leg_trip(&mut b, l_ic, "ic_plan", "IC 1", ma, st, 700, 740);
        add_leg_trip(&mut b, l_re14a, "re14a_1229", "RE14a", st, bo, 749, 809);
        // Hourly backups missing from route.itineraries: 13:29 (809-869), 14:29 (869-929).
        add_leg_trip(&mut b, l_mex14, "mex14_1329", "MEX14", st, bo, 809, 869);
        add_leg_trip(&mut b, l_mex14, "mex14_1429", "MEX14", st, bo, 869, 929);
        // Duplicate pair at 15:29 (929-989) inside route.itineraries!
        add_leg_trip(&mut b, l_re14a, "re14a_1529", "RE14a", st, bo, 929, 989);
        add_leg_trip(&mut b, l_re14b, "re14b_1529", "RE14b", st, bo, 929, 989);
        let tt = b.build().unwrap();

        let st_cl_idx = tt.cluster_of(rtr_timetable::StopIdx(1)).unwrap();
        let bo_cl_idx = tt.cluster_of(rtr_timetable::StopIdx(2)).unwrap();
        let bo_cl_id = tt.cluster(bo_cl_idx).unwrap().id.clone();

        let mk_leg = |trip_idx: u32,
                      label: &str,
                      cat: &str,
                      from: &str,
                      to: &str,
                      b_idx: u32,
                      a_idx: u32,
                      dep_m: i64,
                      arr_m: i64,
                      dep_delay_m: Option<i64>|
         -> rtr_routing::LegSummary {
            rtr_routing::LegSummary {
                trip_idx,
                line_name: label.into(),
                service_class: cat.into(),
                is_long_distance: cat == "IC",
                from_stop: from.into(),
                to_stop: to.into(),
                from_name: from.into(),
                to_name: to.into(),
                board_stop_idx: b_idx,
                alight_stop_idx: a_idx,
                board_seq: 1,
                alight_seq: 2,
                sched_dep: SchedEpoch::from_utc(anchor + dep_m * 60),
                sched_arr: SchedEpoch::from_utc(anchor + arr_m * 60),
                rt_dep: dep_delay_m.map(|d| RtEpoch::from_utc(anchor + (dep_m + d) * 60)),
                rt_arr: dep_delay_m.map(|d| RtEpoch::from_utc(anchor + (arr_m + d) * 60)),
                dep_delay_sec: dep_delay_m.map(|d| (d * 60) as i32),
                arr_delay_sec: dep_delay_m.map(|d| (d * 60) as i32),
                rt_state: match dep_delay_m {
                    Some(d) if d > 0 => RealtimeState::Delayed((d * 60) as i32),
                    _ => RealtimeState::Scheduled,
                },
                track_changed: false,
                is_stay_seated_from_prev: false,
                transfer_walk_before_sec: 0,
                base_transfer_walk_before_sec: 0,
                is_user_override: false,
                default_transfer_walk_before_sec: 0,
                has_forecast: true,
                p_cancel: Some(0.01),
                p_delay_gt5: Some(0.1),
                p_delay_gt15: Some(0.05),
                expected_delay_min: Some(2.0),
            }
        };
        let mk_it = |id: &str, legs: Vec<rtr_routing::LegSummary>| -> ResilientItinerary {
            let first = legs.first().unwrap();
            let last = legs.last().unwrap();
            let dep_sched = first.sched_dep;
            let arr_sched = last.sched_arr;
            let dep_rt = first.rt_dep;
            let arr_rt = last.rt_arr;
            let exp_dur = ((arr_rt.map_or(arr_sched.get(), RtEpoch::get)
                - dep_rt.map_or(dep_sched.get(), RtEpoch::get))
                / 60)
                .max(0) as f64;
            ResilientItinerary {
                id: id.into(),
                dep_sched,
                arr_sched,
                dep_rt,
                arr_rt,
                dep_min: (dep_sched.get() - anchor) / 60,
                arr_min: (arr_sched.get() - anchor) / 60,
                scheduled_duration_min: ((arr_sched.get() - dep_sched.get()) / 60) as f64,
                origin_access_sec: 0,
                dest_access_sec: 0,
                transfers: legs.len().saturating_sub(1) as u8,
                transit_keys: Vec::new(),
                legs,
                from_static_pass: false,
                metrics: ItineraryMetrics {
                    has_forecast: true,
                    expected_duration_min: Some(exp_dur),
                    prob_no_missed_transfer: Some(0.8),
                    prob_origin_cancel: Some(0.01),
                    transfer_catch_probs: vec![0.8; 1],
                    ..ItineraryMetrics::default()
                },
                risk_upper_bound: 0,
            }
        };

        let plan = mk_it(
            "plan",
            vec![
                mk_leg(0, "IC 1", "IC", "MA", "ST", 0, 1, 700, 740, None),
                mk_leg(1, "RE14a", "RE", "ST", "BO", 1, 2, 749, 809, None),
            ],
        );
        // Only the +3h RE14a/RE14b duplicate pair is in route.itineraries!
        let dup_a = mk_it(
            "dup_a",
            vec![mk_leg(4, "RE14a", "RE", "ST", "BO", 1, 2, 929, 989, None)],
        );
        let dup_b = mk_it(
            "dup_b",
            vec![mk_leg(5, "RE14b", "RE", "ST", "BO", 1, 2, 929, 989, None)],
        );
        let route = RouteResponse {
            origin: "Mannheim Hbf".into(),
            destination: "Bondorf".into(),
            mode: TicketMode::Flex,
            risk_profile: RiskProfile::Balanced,
            walk_pace: WalkPace::Normal,
            theta: 0.05,
            forecast_availability: ForecastAvailability::Available,
            rng_record: RngSeedRecord::new(1, 1000),
            itineraries: vec![plan, dup_a, dup_b],
            best_mean_id: None,
            best_cvar90_id: None,
            best_p90_id: None,
            best_reliable_id: None,
            best_tradeoff_id: None,
        };

        // (b) RE14a vs RE14b at same (dep=929, arr=989) deduplicates to 1 slot WITHOUT hub supplement.
        let boarding_empty = HashMap::new();
        let views_no_hub = build_itinerary_views(
            &tt,
            &RtOverlay::empty(),
            &rtr_routing::NoForecastSource,
            None,
            &route,
            &boarding_empty,
            None,
            anchor,
            None,
            None,
            ForecastCtx {
                now_sec: anchor + 600 * 60,
                horizon_sec: 3600,
                model_available: true,
                forecast_warming: false,
            },
        );
        let plan_no_hub = views_no_hub.iter().find(|v| v.id == "plan").unwrap();
        let fbs_no_hub = &plan_no_hub.transfer_nodes.first().unwrap().fallbacks;
        assert_eq!(fbs_no_hub.len(), 1);
        assert_eq!(fbs_no_hub.first().unwrap().next_route_short, "RE14a");
        assert_eq!(fbs_no_hub.first().unwrap().next_dep_min, 929);

        // Origin-cancel fallback dedup also collapses RE14a vs RE14b at (929, 989).
        let oc_fbs = build_origin_cancel_fallbacks(
            &tt,
            None,
            &route,
            route.itineraries.first().unwrap(),
            anchor,
        );
        let oc_re14: Vec<&str> = oc_fbs
            .iter()
            .filter(|f| f.next_dep_min == 929)
            .map(|f| f.next_route_short.as_str())
            .collect();
        assert_eq!(oc_re14, vec!["RE14a"]);

        // (a) Timetable-backed hub fallback recovers hourly 13:29 & 14:29 MEX14 trains!
        let overlay = RtOverlay::empty();
        let view = TimetableRtView::new(&tt, &overlay);
        let req = QueryRequest {
            origin: tt
                .cluster(tt.cluster_of(rtr_timetable::StopIdx(0)).unwrap())
                .unwrap()
                .id
                .clone(),
            destination: bo_cl_id,
            min_dep: SchedEpoch::from_utc(anchor + 690 * 60),
            max_dep: SchedEpoch::from_utc(anchor + 960 * 60),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 2,
            risk: RiskProfile::Balanced,
            theta: 0.05,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        let hub_fbs = collect_timetable_hub_fallbacks(
            &tt,
            Some(&overlay),
            &view,
            &rtr_routing::NoForecastSource,
            &req,
            &rtr_routing::RaptorConfig::default(),
            None,
            &route,
            None,
            None,
        );
        assert!(hub_fbs.contains_key(&st_cl_idx));
        let views_with_hub = build_itinerary_views_with_hub_fallbacks(
            &tt,
            &overlay,
            &rtr_routing::NoForecastSource,
            None,
            &route,
            &boarding_empty,
            Some(&hub_fbs),
            None,
            anchor,
            None,
            None,
            ForecastCtx {
                now_sec: anchor + 600 * 60,
                horizon_sec: 3600,
                model_available: true,
                forecast_warming: false,
            },
        );
        let plan_with_hub = views_with_hub.iter().find(|v| v.id == "plan").unwrap();
        let fb_deps: Vec<(i64, &str)> = plan_with_hub
            .transfer_nodes
            .first()
            .unwrap()
            .fallbacks
            .iter()
            .map(|f| (f.next_dep_min, f.next_route_short.as_str()))
            .collect();
        // Hourly 13:29 (809) & 14:29 (869) MEX14 recovered + deduplicated 15:29 (929) RE14a!
        assert_eq!(
            fb_deps,
            vec![(809, "MEX14"), (869, "MEX14"), (929, "RE14a")]
        );
        // Synthesized fallbacks have source_it_id == None so topological pass won't collide.
        assert!(
            plan_with_hub
                .transfer_nodes
                .first()
                .unwrap()
                .fallbacks
                .first()
                .unwrap()
                .source_it_id
                .is_none()
        );

        // (c) Dominance pruning still holds on merged candidates (earlier slower train dropped).
        assert_eq!(
            prune_dominated_fallback_indices(&[(809, 900, true), (820, 869, true)]),
            vec![1]
        );

        // (e) candidate_to_fallback_itinerary anchors expected_duration_min to dep_sched so
        // it_expected_final_arr_min returns last_sched_arr + last_fc.expected_delay_min
        // even when leg 0 is delayed live (+10m).
        let delayed_leg = rtr_routing::CandidateTransitLeg {
            trip_idx: 2,
            line_name: "MEX14".into(),
            service_class: "MEX".into(),
            is_long_distance: false,
            board_stop_idx: 1,
            alight_stop_idx: 2,
            board_stop: StopId::new("ST").unwrap(),
            alight_stop: StopId::new("BO").unwrap(),
            board_stop_name: "Stuttgart Hbf".into(),
            alight_stop_name: "Bondorf".into(),
            board_seq: 1,
            alight_seq: 2,
            sched_dep: SchedEpoch::from_utc(anchor + 809 * 60),
            sched_arr: SchedEpoch::from_utc(anchor + 869 * 60),
            rt_dep: Some(RtEpoch::from_utc(anchor + 819 * 60)),
            rt_arr: Some(RtEpoch::from_utc(anchor + 879 * 60)),
            dep_delay_sec: Some(600),
            arr_delay_sec: Some(600),
            rt_state: RealtimeState::Delayed(600),
            track_changed: false,
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: 0,
            base_transfer_walk_before_sec: 0,
            is_user_override: false,
            default_transfer_walk_before_sec: 0,
            transfer_is_same_platform: false,
            transfer_is_same_island: false,
            transfer_distance_m: None,
            board_pos: None,
            alight_pos: None,
            run_key: rtr_core::TransitRunKey::try_new(
                rtr_core::LegKind::Transit,
                rtr_core::OperatorUid::parse("rv:DB").unwrap(),
                JourneyUidV2::parse("jv2_0000000000000001").unwrap(),
                StopId::new("ST").unwrap(),
                StopId::new("BO").unwrap(),
                SchedEpoch::from_utc(anchor + 809 * 60),
            )
            .unwrap(),
        };
        let delayed_cand = rtr_routing::CandidateItinerary {
            dep_sched: delayed_leg.sched_dep,
            arr_sched: delayed_leg.sched_arr,
            dep_rt: delayed_leg.rt_dep,
            arr_rt: delayed_leg.rt_arr,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 0,
            transit_keys: vec![delayed_leg.run_key.clone()],
            legs: vec![delayed_leg],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        struct OneFc(JourneyUidV2, StopEventForecast);
        impl ForecastSource for OneFc {
            fn meta(&self) -> rtr_routing::ForecastSnapshotMeta {
                rtr_routing::ForecastSnapshotMeta {
                    availability: ForecastAvailability::Available,
                    generated_at: None,
                    bundle_sha256: None,
                    copula_nu: rtr_core::StudentNu::GAUSSIAN_SENTINEL,
                }
            }
            fn event_forecast(&self, juid: &JourneyUidV2, seq: u32) -> Option<&StopEventForecast> {
                (juid == &self.0 && seq == 2).then_some(&self.1)
            }
        }
        let juid = JourneyUidV2::parse("jv2_0000000000000001").unwrap();
        let fc = StopEventForecast {
            p_cancel: 0.02,
            p_gt5: 0.8,
            p_gt15: 0.1,
            expected_delay_min: 12.5,
            p50_delay_min: 12.0,
            p80_delay_min: 15.0,
            p90_delay_min: 18.0,
            p95_delay_min: 20.0,
            cvar90_delay_min: 21.0,
            pmf15: [0.0; 15],
            moln: None,
            factor_vec: rtr_core::FactorVec::default(),
            idio_sd: 0.0,
        };
        let synth_it =
            candidate_to_fallback_itinerary(&delayed_cand, &OneFc(juid, fc), st_cl_idx, 0).unwrap();
        // last_sched_arr (869) + expected_delay_min (12.5) = 881.5!
        assert!((it_expected_final_arr_min(&synth_it, anchor) - 881.5).abs() < 1e-6);
    }

    #[test]
    fn effective_train_label_prefers_live_override_for_ld_and_keeps_regional_line() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "55".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let s0 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("8000244").unwrap(),
                name: "Mannheim Hbf".into(),
                lat: 49.4793,
                lon: 8.4689,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s1 = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("8000261").unwrap(),
                name: "München Hbf".into(),
                lat: 48.1402,
                lon: 11.5583,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let l_ice = b
            .add_line(rtr_timetable::RawLine {
                feed,
                id: rtr_core::RouteId::new("ice11").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "ICE 11".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let l_s3 = b
            .add_line(rtr_timetable::RawLine {
                feed,
                id: rtr_core::RouteId::new("s3").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "S3".into(),
                long_name: String::new(),
                route_type: 109,
                service_class: "S".into(),
                is_long_distance: false,
            })
            .unwrap();
        let base = 1_798_104_780_i64;
        for (id, lk, off) in [("t_ice11", l_ice, 0), ("t_s3", l_s3, 600)] {
            b.add_trip(rtr_timetable::RawTrip {
                feed,
                line_key: lk,
                id: TripId::new(id).unwrap(),
                service_date: d,
                short_name: String::new(),
                headsign: String::new(),
                direction_id: None,
                block_id: None,
                stop_times: vec![
                    (
                        s0,
                        rtr_timetable::StopTime {
                            arr: SchedEpoch::from_utc(base + off),
                            dep: SchedEpoch::from_utc(base + off),
                            seq: 0,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                    (
                        s1,
                        rtr_timetable::StopTime {
                            arr: SchedEpoch::from_utc(base + off + 3600),
                            dep: SchedEpoch::from_utc(base + off + 3600),
                            seq: 1,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                ],
            });
        }
        let tt = b.build().unwrap();
        let t_ice = tt.trip_idx(&TripId::new("t_ice11").unwrap(), d).unwrap();
        let t_s3 = tt.trip_idx(&TripId::new("t_s3").unwrap(), d).unwrap();
        let mut ov = RtOverlay::empty();
        ov.set_trip(
            t_ice,
            TripRt {
                state: RealtimeState::Scheduled,
                train_number_override: Some("593".into()),
                ..TripRt::NO_DATA
            },
        );
        ov.set_trip(
            t_s3,
            TripRt {
                state: RealtimeState::Scheduled,
                train_number_override: Some("38331".into()),
                ..TripRt::NO_DATA
            },
        );
        assert_eq!(
            effective_train_label(&tt, Some(&ov), t_ice, "ICE 11", "ICE", true),
            "ICE 593"
        );
        assert_eq!(
            effective_train_label(&tt, None, t_ice, "ICE 11", "ICE", true),
            "ICE 11"
        );
        assert_eq!(
            effective_train_label(&tt, Some(&ov), t_s3, "S3", "S", false),
            "S3"
        );

        let anchor = base - 3600;
        let mk_leg =
            |tidx: TripIdx, line: &str, cls: &str, is_ld: bool, dep: i64| rtr_routing::LegSummary {
                trip_idx: tidx.0,
                line_name: line.into(),
                service_class: cls.into(),
                is_long_distance: is_ld,
                from_stop: "8000244".into(),
                from_name: "Mannheim Hbf".into(),
                to_stop: "8000261".into(),
                to_name: "München Hbf".into(),
                board_stop_idx: s0,
                alight_stop_idx: s1,
                board_seq: 0,
                alight_seq: 1,
                sched_dep: SchedEpoch::from_utc(dep),
                sched_arr: SchedEpoch::from_utc(dep + 3600),
                rt_dep: None,
                rt_arr: None,
                dep_delay_sec: None,
                arr_delay_sec: None,
                rt_state: RealtimeState::Scheduled,
                track_changed: false,
                is_stay_seated_from_prev: false,
                transfer_walk_before_sec: 0,
                base_transfer_walk_before_sec: 0,
                is_user_override: false,
                default_transfer_walk_before_sec: 0,
                has_forecast: false,
                p_cancel: None,
                p_delay_gt5: None,
                p_delay_gt15: None,
                expected_delay_min: None,
            };
        let mk_it = |id: &str, leg: rtr_routing::LegSummary| {
            let dep_sched = leg.sched_dep;
            let arr_sched = leg.sched_arr;
            ResilientItinerary {
                id: id.into(),
                dep_sched,
                arr_sched,
                dep_rt: None,
                arr_rt: None,
                dep_min: (dep_sched.get() - anchor) / 60,
                arr_min: (arr_sched.get() - anchor) / 60,
                scheduled_duration_min: 60.0,
                origin_access_sec: 0,
                dest_access_sec: 0,
                transfers: 0,
                transit_keys: Vec::new(),
                legs: vec![leg],
                from_static_pass: false,
                metrics: rtr_routing::ItineraryMetrics::default(),
                risk_upper_bound: 0,
            }
        };
        let it_s3 = mk_it("orig_s3", mk_leg(t_s3, "S3", "S", false, base - 600));
        let it_ice = mk_it("alt_ice", mk_leg(t_ice, "ICE 11", "ICE", true, base));
        let route = RouteResponse {
            origin: "8000244".into(),
            destination: "8000261".into(),
            mode: TicketMode::Flex,
            risk_profile: RiskProfile::Balanced,
            walk_pace: WalkPace::Normal,
            theta: 0.05,
            forecast_availability: ForecastAvailability::Available,
            rng_record: rtr_routing::RngSeedRecord::new(1, 1000),
            itineraries: vec![it_s3.clone(), it_ice],
            best_mean_id: None,
            best_cvar90_id: None,
            best_p90_id: None,
            best_reliable_id: None,
            best_tradeoff_id: None,
        };
        let oc_fbs = build_origin_cancel_fallbacks(&tt, Some(&ov), &route, &it_s3, anchor);
        assert_eq!(oc_fbs.len(), 1);
        assert_eq!(oc_fbs.first().unwrap().missed_route_short, "S3");
        assert_eq!(oc_fbs.first().unwrap().next_route_short, "ICE 593");
        assert_eq!(
            oc_fbs
                .first()
                .unwrap()
                .fallback_legs
                .first()
                .unwrap()
                .route_short,
            "ICE 593"
        );
    }

    #[test]
    fn truncate_keeps_primary_fastest_canceled_and_deprioritizes_duplicates() {
        let mk_view = |id: &str,
                       dep_min: i64,
                       arr_min: i64,
                       transfers: u8,
                       dur_min: f64,
                       is_canceled: bool| ItineraryApiView {
            id: id.to_string(),
            dep_sched: SchedEpoch::from_utc(dep_min * 60),
            arr_sched: SchedEpoch::from_utc(arr_min * 60),
            dep_rt: None,
            arr_rt: None,
            dep_min,
            arr_min,
            scheduled_duration_min: dur_min,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers,
            from_static_pass: false,
            transit_keys: Vec::new(),
            legs: Vec::new(),
            metrics: MetricsApiView {
                has_forecast: false,
                expected_arr_min: None,
                expected_duration_min: None,
                p10_duration_min: None,
                p50_duration_min: None,
                p80_duration_min: None,
                p90_duration_min: None,
                p95_duration_min: None,
                cvar90_duration_min: None,
                entropic_score_min: None,
                prob_no_missed_transfer: None,
                prob_origin_cancel: None,
                prob_on_time_10m: None,
                prob_on_time_15m: None,
                prob_zugbindung_lifted_20m: None,
                prob_fahrgastrechte_60m: None,
                p90_arr_min: None,
                cvar90_arr_min: None,
                delta_vs_fastest_min: None,
                prob_within_fastest_20m: None,
                prob_arrive_by_deadline: None,
                is_pareto_optimal: false,
                is_fsd_dominated: false,
                fsd_dominated_by: None,
                arrival_peaks: Vec::new(),
            },
            risk_upper_bound: 0,
            scheduled_dep_min: dep_min,
            scheduled_arr_min: arr_min,
            scheduled_wait_min: 0.0,
            has_delayed_earlier_catch: false,
            effective_dep_min: None,
            effective_arr_min: None,
            effective_duration_min: None,
            transfer_nodes: Vec::new(),
            origin_cancel_fallbacks: Vec::new(),
            bottleneck_warnings: Vec::new(),
            is_canceled,
            canceled_reason: is_canceled.then_some("cancelled"),
            canceled_source: is_canceled.then_some("live_feed"),
            score: None,
            forecast_status: "not_covered",
            forecast_opens_in_min: None,
            cascade_scenarios: Vec::new(),
        };

        // 41 viable itineraries arriving later than the canceled 10:11 -> 12:22 connection.
        let mut kept: Vec<ItineraryApiView> = (0..41)
            .map(|i| {
                mk_view(
                    &format!("viable_{i:02}"),
                    620 + i,
                    750 + i,
                    2,
                    130.0 + i as f64,
                    false,
                )
            })
            .collect();
        // Primary fastest canceled (10:11 -> 12:22, 2 transfers) + 2 duplicate canceled variants.
        kept.push(mk_view("canc_dup_3tx", 611, 742, 3, 131.0, true));
        kept.push(mk_view("canc_primary", 611, 742, 2, 131.0, true));
        kept.push(mk_view("canc_z_dup_tie", 611, 742, 2, 131.0, true));

        truncate_keeping_primary_canceled(&mut kept, 40, |_| false, |_| false);

        assert_eq!(kept.len(), 40);
        let canceled_ids: Vec<&str> = kept
            .iter()
            .filter(|it| it.is_canceled)
            .map(|it| it.id.as_str())
            .collect();
        assert_eq!(
            canceled_ids,
            vec!["canc_primary"],
            "expected exactly the single best canceled 10:11->12:22 representative inside limit=40"
        );
        assert!(kept.iter().any(|it| it.id == "viable_00"));
        assert!(!kept.iter().any(|it| it.id == "viable_40"));

        // Storm cap: with 12 distinct early canceled slots at limit=40, keep at most 40 / 4 = 10.
        let mut storm: Vec<ItineraryApiView> = (0..41)
            .map(|i| mk_view(&format!("viable_{i:02}"), 700 + i, 830 + i, 2, 130.0, false))
            .collect();
        for c in 0..12 {
            storm.push(mk_view(
                &format!("canc_{c:02}"),
                600 + c,
                720 + c,
                2,
                120.0,
                true,
            ));
        }
        truncate_keeping_primary_canceled(&mut storm, 40, |_| false, |_| false);
        assert_eq!(storm.len(), 40);
        assert_eq!(storm.iter().filter(|it| it.is_canceled).count(), 10);
        assert!(storm.iter().any(|it| it.id == "canc_00"));
        assert!(!storm.iter().any(|it| it.id == "canc_10"));

        // Pass 154 SCH->BON reproducer: when truncation runs at limit=40, a dominated
        // 3-tx detour with slightly higher inflated-schedule prob_on_time_15m must NOT
        // win best_reliable_id and evict its faster 2-tx witness.
        let mut pool: Vec<ItineraryApiView> = (0..39)
            .map(|i| {
                let mut it = mk_view(&format!("early_{i:02}"), 600 + i, 720 + i, 2, 120.0, false);
                it.metrics.has_forecast = true;
                it.metrics.expected_arr_min = Some((725 + i) as f64);
                it.metrics.cvar90_arr_min = Some((735 + i) as f64);
                it.metrics.expected_duration_min = Some(125.0);
                it.metrics.cvar90_duration_min = Some(135.0);
                it.metrics.p90_duration_min = Some(132.0);
                it.metrics.entropic_score_min = Some(128.0);
                it.metrics.prob_no_missed_transfer = Some(0.80);
                it.metrics.prob_on_time_15m = Some(0.80);
                it
            })
            .collect();
        let mut fast_2tx = mk_view("it_dcc5c0e31e80", 911, 1090, 2, 179.0, false);
        fast_2tx.metrics.has_forecast = true;
        fast_2tx.metrics.expected_arr_min = Some(1091.7);
        fast_2tx.metrics.cvar90_arr_min = Some(1098.9);
        fast_2tx.metrics.expected_duration_min = Some(180.7);
        fast_2tx.metrics.cvar90_duration_min = Some(187.9);
        fast_2tx.metrics.p90_duration_min = Some(185.0);
        fast_2tx.metrics.entropic_score_min = Some(182.0);
        fast_2tx.metrics.prob_no_missed_transfer = Some(0.962);
        fast_2tx.metrics.prob_on_time_15m = Some(0.955);
        pool.push(fast_2tx);

        let mut slow_3tx = mk_view("it_05cfd38e9dc5", 911, 1126, 3, 215.0, false);
        slow_3tx.metrics.has_forecast = true;
        slow_3tx.metrics.expected_arr_min = Some(1126.7);
        slow_3tx.metrics.cvar90_arr_min = Some(1132.3);
        slow_3tx.metrics.expected_duration_min = Some(215.7);
        slow_3tx.metrics.cvar90_duration_min = Some(221.3);
        slow_3tx.metrics.p90_duration_min = Some(217.2);
        slow_3tx.metrics.entropic_score_min = Some(216.0);
        slow_3tx.metrics.prob_no_missed_transfer = Some(0.963);
        slow_3tx.metrics.prob_on_time_15m = Some(0.963);
        pool.push(slow_3tx);

        truncate_with_pruned_winners(&mut pool, 40, Some("early_00"), None, |_| false);
        assert_eq!(pool.len(), 40);
        assert!(
            pool.iter().any(|it| it.id == "it_dcc5c0e31e80"),
            "expected faster 2-tx witness to survive limit=40 truncation"
        );
        assert!(
            !pool.iter().any(|it| it.id == "it_05cfd38e9dc5"),
            "expected pruned 3-tx detour not to evict its faster witness"
        );

        // Tight cap (limit=5): canceled rows must not displace viable options.
        let mut tight: Vec<ItineraryApiView> = (0..5)
            .map(|i| mk_view(&format!("ok_{i}"), 620 + i, 740 + i, 1, 120.0, false))
            .collect();
        tight.push(mk_view("canc_fast", 600, 700, 1, 100.0, true));
        truncate_keeping_primary_canceled(&mut tight, 5, |_| false, |_| false);
        assert_eq!(tight.len(), 5);
        assert!(tight.iter().all(|it| !it.is_canceled));
    }

    #[test]
    fn transfer_fallbacks_drop_origin_backtrack_loops_when_direct_exists() {
        use rtr_core::OpenLicense;
        use rtr_routing::{ItineraryMetrics, RngSeedRecord};
        use rtr_timetable::{
            LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
        };

        let anchor = 1_798_066_800i64;
        let svc_date = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                rtr_core::FeedId::new("rv").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "34".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mk_stop = |id: &str, name: &str, lat: f64, lon: f64| RawStop {
            feed,
            id: StopId::new(id).unwrap(),
            name: name.into(),
            lat,
            lon,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        };
        let fra_hbf = b
            .add_stop(mk_stop("FRA", "Frankfurt(Main)Hbf", 50.107, 8.663))
            .unwrap();
        let fra_sued = b
            .add_stop(mk_stop("FSD", "Frankfurt(Main)Süd", 50.099, 8.686))
            .unwrap();
        let langen = b
            .add_stop(mk_stop("LAN", "Langen(Hess)", 49.993, 8.657))
            .unwrap();
        let hanau = b
            .add_stop(mk_stop("HAN", "Hanau Hbf", 50.121, 8.929))
            .unwrap();
        let nue = b
            .add_stop(mk_stop("NUE", "Nürnberg Hbf", 49.445, 11.082))
            .unwrap();
        let l_s6 = b
            .add_line(RawLine {
                feed,
                id: rtr_core::RouteId::new("S6").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                agency_name: Some("DB".into()),
                operator_uid: None,
                short_name: "S6".into(),
                long_name: "S6".into(),
                route_type: 109,
                service_class: "S".into(),
                is_long_distance: false,
            })
            .unwrap();
        for (idx, (s0, s1, dep_m, arr_m)) in [
            (fra_hbf, fra_sued, 617, 627),
            (fra_sued, nue, 620, 806),
            (fra_sued, langen, 733, 747),
            (langen, fra_hbf, 758, 767),
            (fra_hbf, nue, 739, 870),
            (fra_sued, hanau, 738, 760),
            (hanau, nue, 765, 870),
        ]
        .into_iter()
        .enumerate()
        {
            b.add_trip(RawTrip {
                feed,
                line_key: l_s6,
                id: TripId::new(format!("t{idx}")).unwrap(),
                service_date: svc_date,
                short_name: "S6".into(),
                headsign: "Nürnberg".into(),
                direction_id: Some(0),
                block_id: None,
                stop_times: vec![
                    (
                        s0,
                        StopTime {
                            arr: SchedEpoch::from_utc(anchor + dep_m * 60),
                            dep: SchedEpoch::from_utc(anchor + dep_m * 60),
                            seq: 1,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                    (
                        s1,
                        StopTime {
                            arr: SchedEpoch::from_utc(anchor + arr_m * 60),
                            dep: SchedEpoch::from_utc(anchor + arr_m * 60),
                            seq: 2,
                            pickup: false,
                            drop_off: true,
                        },
                    ),
                ],
            });
        }
        let tt = b.build().unwrap();
        let mk_leg = |trip_idx: u32,
                      label: &str,
                      cat: &str,
                      from: &str,
                      to: &str,
                      b_idx: u32,
                      a_idx: u32,
                      dep_m: i64,
                      arr_m: i64|
         -> rtr_routing::LegSummary {
            rtr_routing::LegSummary {
                trip_idx,
                line_name: label.into(),
                service_class: cat.into(),
                is_long_distance: cat == "ICE",
                from_stop: from.into(),
                to_stop: to.into(),
                from_name: from.into(),
                to_name: to.into(),
                board_stop_idx: b_idx,
                alight_stop_idx: a_idx,
                board_seq: 1,
                alight_seq: 2,
                sched_dep: SchedEpoch::from_utc(anchor + dep_m * 60),
                sched_arr: SchedEpoch::from_utc(anchor + arr_m * 60),
                rt_dep: None,
                rt_arr: None,
                dep_delay_sec: None,
                arr_delay_sec: None,
                rt_state: RealtimeState::Scheduled,
                track_changed: false,
                is_stay_seated_from_prev: false,
                transfer_walk_before_sec: 0,
                base_transfer_walk_before_sec: 0,
                is_user_override: false,
                default_transfer_walk_before_sec: 0,
                has_forecast: true,
                p_cancel: Some(0.01),
                p_delay_gt5: Some(0.0),
                p_delay_gt15: Some(0.0),
                expected_delay_min: Some(0.0),
            }
        };
        let mk_it = |id: &str, legs: Vec<rtr_routing::LegSummary>| -> ResilientItinerary {
            let first = legs.first().unwrap();
            let last = legs.last().unwrap();
            let dep_sched = first.sched_dep;
            let arr_sched = last.sched_arr;
            ResilientItinerary {
                id: id.into(),
                dep_sched,
                arr_sched,
                dep_rt: None,
                arr_rt: None,
                dep_min: (dep_sched.get() - anchor) / 60,
                arr_min: (arr_sched.get() - anchor) / 60,
                scheduled_duration_min: ((arr_sched.get() - dep_sched.get()) / 60) as f64,
                origin_access_sec: 0,
                dest_access_sec: 0,
                transfers: legs.len().saturating_sub(1) as u8,
                transit_keys: Vec::new(),
                legs,
                from_static_pass: false,
                metrics: ItineraryMetrics {
                    has_forecast: true,
                    expected_duration_min: Some(((arr_sched.get() - dep_sched.get()) / 60) as f64),
                    prob_no_missed_transfer: Some(0.9),
                    prob_origin_cancel: Some(0.01),
                    transfer_catch_probs: vec![0.9; 2],
                    ..ItineraryMetrics::default()
                },
                risk_upper_bound: 0,
            }
        };

        let plan = mk_it(
            "plan",
            vec![
                mk_leg(0, "S6", "S", "FRA", "FSD", 0, 1, 617, 627),
                mk_leg(1, "ICE 992", "ICE", "FSD", "NUE", 1, 4, 620, 806),
            ],
        );
        // Backtracking loop: FSD -> Langen -> FRA (origin_cluster!) -> NUE.
        let loop_fb = mk_it(
            "loop_fb",
            vec![
                mk_leg(2, "S6", "S", "FSD", "LAN", 1, 2, 733, 747),
                mk_leg(3, "RB68", "RB", "LAN", "FRA", 2, 0, 758, 767),
                mk_leg(4, "ICE 27", "ICE", "FRA", "NUE", 0, 4, 772, 870),
            ],
        );
        // Clean onward backup: FSD -> Hanau -> NUE (never revisits FRA).
        let clean_fb = mk_it(
            "clean_fb",
            vec![
                mk_leg(5, "S6", "S", "FSD", "HAN", 1, 3, 738, 760),
                mk_leg(6, "ICE 27", "ICE", "HAN", "NUE", 3, 4, 765, 870),
            ],
        );
        let route = RouteResponse {
            origin: "Frankfurt(Main)Hbf".into(),
            destination: "Nürnberg Hbf".into(),
            mode: TicketMode::Flex,
            risk_profile: RiskProfile::Balanced,
            walk_pace: WalkPace::Normal,
            theta: 0.05,
            forecast_availability: ForecastAvailability::Available,
            rng_record: RngSeedRecord::new(1, 1000),
            itineraries: vec![plan.clone(), loop_fb.clone(), clean_fb],
            best_mean_id: None,
            best_cvar90_id: None,
            best_p90_id: None,
            best_reliable_id: None,
            best_tradeoff_id: None,
        };
        let boarding_empty = HashMap::new();
        let views = build_itinerary_views(
            &tt,
            &RtOverlay::empty(),
            &rtr_routing::NoForecastSource,
            None,
            &route,
            &boarding_empty,
            None,
            anchor,
            None,
            None,
            ForecastCtx {
                now_sec: anchor + 500 * 60,
                horizon_sec: 3600,
                model_available: true,
                forecast_warming: false,
            },
        );
        let pv = views.iter().find(|v| v.id == "plan").unwrap();
        let fb_ids: Vec<&str> = pv
            .transfer_nodes
            .first()
            .unwrap()
            .fallbacks
            .iter()
            .filter_map(|f| f.source_it_id.as_deref())
            .collect();
        assert_eq!(fb_ids, vec!["clean_fb"]);

        // Safety guard: when ONLY a looping fallback exists, keep it rather than returning empty.
        let mut loop_only = route;
        loop_only.itineraries = vec![plan, loop_fb];
        let views_only = build_itinerary_views(
            &tt,
            &RtOverlay::empty(),
            &rtr_routing::NoForecastSource,
            None,
            &loop_only,
            &boarding_empty,
            None,
            anchor,
            None,
            None,
            ForecastCtx {
                now_sec: anchor + 500 * 60,
                horizon_sec: 3600,
                model_available: true,
                forecast_warming: false,
            },
        );
        let pv_only = views_only.iter().find(|v| v.id == "plan").unwrap();
        let fb_only_ids: Vec<&str> = pv_only
            .transfer_nodes
            .first()
            .unwrap()
            .fallbacks
            .iter()
            .filter_map(|f| f.source_it_id.as_deref())
            .collect();
        assert_eq!(fb_only_ids, vec!["loop_fb"]);
    }

    #[test]
    fn collect_hub_fallbacks_uses_effective_train_label_and_skips_static_sweep() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "66".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let s_orig = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("8000244").unwrap(),
                name: "Mannheim Hbf".into(),
                lat: 49.4793,
                lon: 8.4689,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s_hub = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("8000096").unwrap(),
                name: "Stuttgart Hbf".into(),
                lat: 48.7841,
                lon: 9.1816,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let s_dest = b
            .add_stop(RawStop {
                feed,
                id: StopId::new("8000261").unwrap(),
                name: "München Hbf".into(),
                lat: 48.1402,
                lon: 11.5583,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let l_reg = b
            .add_line(rtr_timetable::RawLine {
                feed,
                id: rtr_core::RouteId::new("re1").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "RE 1".into(),
                long_name: String::new(),
                route_type: 109,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        let l_ice = b
            .add_line(rtr_timetable::RawLine {
                feed,
                id: rtr_core::RouteId::new("ice11").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "ICE 11".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let tz_id = TzId::new("Europe/Berlin").unwrap();
        let base = service_day_anchor_utc(d, parse_tz(&tz_id).unwrap()).unwrap();
        b.add_trip(rtr_timetable::RawTrip {
            feed,
            id: TripId::new("t_re1").unwrap(),
            line_key: l_reg,
            service_date: d,
            short_name: String::new(),
            headsign: String::new(),
            direction_id: Some(0),
            block_id: None,
            stop_times: vec![
                (
                    s_orig,
                    rtr_timetable::StopTime {
                        arr: SchedEpoch::from_utc(base + 600 * 60),
                        dep: SchedEpoch::from_utc(base + 600 * 60),
                        seq: 0,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    s_hub,
                    rtr_timetable::StopTime {
                        arr: SchedEpoch::from_utc(base + 640 * 60),
                        dep: SchedEpoch::from_utc(base + 640 * 60),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        let add_ld = |b: &mut TimetableBuilder, tid: &str, dep_s: i64, arr_s: i64| {
            b.add_trip(rtr_timetable::RawTrip {
                feed,
                id: TripId::new(tid).unwrap(),
                line_key: l_ice,
                service_date: d,
                short_name: String::new(),
                headsign: String::new(),
                direction_id: Some(0),
                block_id: None,
                stop_times: vec![
                    (
                        s_hub,
                        rtr_timetable::StopTime {
                            arr: SchedEpoch::from_utc(base + dep_s),
                            dep: SchedEpoch::from_utc(base + dep_s),
                            seq: 0,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                    (
                        s_dest,
                        rtr_timetable::StopTime {
                            arr: SchedEpoch::from_utc(base + arr_s),
                            dep: SchedEpoch::from_utc(base + arr_s),
                            seq: 1,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                ],
            });
        };
        add_ld(&mut b, "t_593", 650 * 60, 770 * 60);
        add_ld(&mut b, "t_693", 650 * 60 + 30, 790 * 60);
        add_ld(&mut b, "t_793", 710 * 60, 830 * 60);
        let tt = b.build().unwrap();
        let t_feed = tt.trip_idx(&TripId::new("t_re1").unwrap(), d).unwrap();
        let t_missed = tt.trip_idx(&TripId::new("t_593").unwrap(), d).unwrap();
        let t_alt_same_min = tt.trip_idx(&TripId::new("t_693").unwrap(), d).unwrap();
        let t_later = tt.trip_idx(&TripId::new("t_793").unwrap(), d).unwrap();
        let mut ov = RtOverlay::empty();
        ov.set_trip(
            t_missed,
            TripRt {
                state: RealtimeState::Scheduled,
                train_number_override: Some("593".into()),
                ..TripRt::NO_DATA
            },
        );
        ov.set_trip(
            t_alt_same_min,
            TripRt {
                state: RealtimeState::Scheduled,
                train_number_override: Some("693".into()),
                ..TripRt::NO_DATA
            },
        );
        ov.set_trip(
            t_later,
            TripRt {
                state: RealtimeState::Scheduled,
                train_number_override: Some("793".into()),
                ..TripRt::NO_DATA
            },
        );
        // Verify effective_train_label resolves distinct LD numbers for same raw "ICE 11".
        assert_eq!(
            effective_train_label(&tt, Some(&ov), t_missed, "ICE 11", "ICE", true),
            "ICE 593"
        );
        assert_eq!(
            effective_train_label(&tt, Some(&ov), t_alt_same_min, "ICE 11", "ICE", true),
            "ICE 693"
        );

        let view = TimetableRtView::new(&tt, &ov);
        let s_orig_idx = rtr_timetable::StopIdx(s_orig);
        let s_hub_idx = rtr_timetable::StopIdx(s_hub);
        let s_dest_idx = rtr_timetable::StopIdx(s_dest);
        let orig_cl = tt
            .cluster(tt.cluster_of(s_orig_idx).unwrap())
            .unwrap()
            .id
            .clone();
        let hub_cl_idx = tt.cluster_of(s_hub_idx).unwrap();
        let dest_cl = tt
            .cluster(tt.cluster_of(s_dest_idx).unwrap())
            .unwrap()
            .id
            .clone();
        let mk_leg = |tidx: TripIdx,
                      line: &str,
                      cls: &str,
                      is_ld: bool,
                      bs: rtr_timetable::StopIdx,
                      as_: rtr_timetable::StopIdx,
                      dep_m: i64,
                      arr_m: i64| rtr_routing::LegSummary {
            trip_idx: tidx.0,
            line_name: line.into(),
            service_class: cls.into(),
            is_long_distance: is_ld,
            from_stop: "s0".into(),
            from_name: "From".into(),
            to_stop: "s1".into(),
            to_name: "To".into(),
            board_stop_idx: bs.0,
            alight_stop_idx: as_.0,
            board_seq: 0,
            alight_seq: 1,
            sched_dep: SchedEpoch::from_utc(base + dep_m * 60),
            sched_arr: SchedEpoch::from_utc(base + arr_m * 60),
            rt_dep: None,
            rt_arr: None,
            dep_delay_sec: None,
            arr_delay_sec: None,
            rt_state: RealtimeState::Scheduled,
            track_changed: false,
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: 0,
            base_transfer_walk_before_sec: 0,
            is_user_override: false,
            default_transfer_walk_before_sec: 0,
            has_forecast: false,
            p_cancel: None,
            p_delay_gt5: None,
            p_delay_gt15: None,
            expected_delay_min: None,
        };
        let mk_it = |id: &str, legs: Vec<rtr_routing::LegSummary>| {
            let dep = legs.first().unwrap().sched_dep;
            let arr = legs.last().unwrap().sched_arr;
            ResilientItinerary {
                id: id.into(),
                dep_sched: dep,
                arr_sched: arr,
                dep_rt: None,
                arr_rt: None,
                dep_min: dep.get().div_euclid(60),
                arr_min: arr.get().div_euclid(60),
                scheduled_duration_min: ((arr.get() - dep.get()) as f64 / 60.0).max(0.0),
                origin_access_sec: 0,
                dest_access_sec: 0,
                transfers: legs.len().saturating_sub(1) as u8,
                from_static_pass: false,
                transit_keys: Vec::new(),
                legs,
                metrics: rtr_routing::ItineraryMetrics::default(),
                risk_upper_bound: 0,
            }
        };
        let plan = mk_it(
            "plan",
            vec![
                mk_leg(t_feed, "RE 1", "RE", false, s_orig_idx, s_hub_idx, 600, 640),
                mk_leg(
                    t_missed, "ICE 11", "ICE", true, s_hub_idx, s_dest_idx, 650, 770,
                ),
            ],
        );
        // Same whole dep minute (650, +30s), same raw line_name ("ICE 11"), different live override ("693")
        // and different arr (790). With effective_train_label it stays distinct as "ICE 693".
        let mut alt_leg = mk_leg(
            t_alt_same_min,
            "ICE 11",
            "ICE",
            true,
            s_hub_idx,
            s_dest_idx,
            650,
            790,
        );
        alt_leg.sched_dep = SchedEpoch::from_utc(base + 650 * 60 + 30);
        let alt = mk_it("alt_693", vec![alt_leg]);
        let route = RouteResponse {
            origin: "Mannheim Hbf".into(),
            destination: "München Hbf".into(),
            mode: TicketMode::Flex,
            risk_profile: RiskProfile::Balanced,
            walk_pace: WalkPace::Normal,
            theta: 0.05,
            forecast_availability: ForecastAvailability::Available,
            rng_record: rtr_routing::RngSeedRecord::new(1, 1000),
            itineraries: vec![plan, alt],
            best_mean_id: None,
            best_cvar90_id: None,
            best_p90_id: None,
            best_reliable_id: None,
            best_tradeoff_id: None,
        };
        let req = QueryRequest {
            origin: orig_cl,
            destination: dest_cl,
            min_dep: SchedEpoch::from_utc(base + 580 * 60),
            max_dep: SchedEpoch::from_utc(base + 620 * 60),
            mode: TicketMode::Flex,
            walk_pace: WalkPace::Normal,
            max_transfers: 2,
            risk: RiskProfile::Balanced,
            theta: 0.05,
            include_alternatives: true,
            miss_penalty_min: None,
            deadline_min: None,
            limit: None,
            sim: Vec::new(),
        };
        // Only t_later (dep 710) is supplemental; collect_timetable_hub_fallbacks must run
        // cleanly with `static_k_sweep_scales = vec![]` and surface it via `build_itinerary_views_with_hub_fallbacks`
        // with live label "ICE 793" (matching LegView.route_short).
        let hub_fbs = collect_timetable_hub_fallbacks(
            &tt,
            Some(&ov),
            &view,
            &rtr_routing::NoForecastSource,
            &req,
            &rtr_routing::RaptorConfig::default(),
            None,
            &route,
            None,
            None,
        );
        assert!(hub_fbs.contains_key(&hub_cl_idx));
        let views = build_itinerary_views_with_hub_fallbacks(
            &tt,
            &ov,
            &rtr_routing::NoForecastSource,
            None,
            &route,
            &HashMap::new(),
            Some(&hub_fbs),
            None,
            base,
            None,
            None,
            ForecastCtx {
                now_sec: base + 580 * 60,
                horizon_sec: 3600,
                model_available: true,
                forecast_warming: false,
            },
        );
        let pv = views.iter().find(|v| v.id == "plan").unwrap();
        let fb_labels: Vec<&str> = pv
            .transfer_nodes
            .first()
            .unwrap()
            .fallbacks
            .iter()
            .map(|f| f.next_route_short.as_str())
            .collect();
        assert_eq!(fb_labels, vec!["ICE 693", "ICE 793"]);
    }

    #[test]
    fn synthesized_fallback_propagates_tail_quantiles_and_fgr60_floor() {
        use rtr_routing::rtr_core::LegKind;
        use rtr_routing::{
            CandidateTransitLeg, ForecastAvailability, ForecastSnapshotMeta,
            InMemoryForecastSource, NUM_DELAY_BINS, StopEventForecast,
        };
        let base = 1_798_000_000i64;
        let op = OperatorUid::from_parts(
            &FeedId::new("fv_free").unwrap(),
            &AgencyId::new("DB").unwrap(),
        )
        .unwrap();
        let juid = JourneyUidV2::compute(&JourneyUidKey {
            operator_uid: op.clone(),
            service_class: "ICE".into(),
            line_token: "ICE 77".into(),
            origin_cluster: ClusterId::new(ClusterEpoch(1), StopId::new("hub").unwrap()),
            dest_cluster: ClusterId::new(ClusterEpoch(1), StopId::new("dst").unwrap()),
            service_date: "2026-12-24".into(),
            disambig: "fb77".into(),
        })
        .unwrap();
        let rk = TransitRunKey::try_new(
            LegKind::Transit,
            op,
            juid.clone(),
            StopId::new("hub").unwrap(),
            StopId::new("dst").unwrap(),
            SchedEpoch::from_utc(base + 60 * 60),
        )
        .unwrap();
        let leg = CandidateTransitLeg {
            trip_idx: 7,
            line_name: "ICE 77".into(),
            service_class: "ICE".into(),
            is_long_distance: true,
            board_stop: StopId::new("hub").unwrap(),
            alight_stop: StopId::new("dst").unwrap(),
            board_stop_name: "Hub".into(),
            alight_stop_name: "Dst".into(),
            board_stop_idx: 0,
            alight_stop_idx: 1,
            board_seq: 1,
            alight_seq: 2,
            sched_dep: SchedEpoch::from_utc(base + 60 * 60),
            sched_arr: SchedEpoch::from_utc(base + 120 * 60),
            rt_dep: None,
            rt_arr: None,
            dep_delay_sec: None,
            arr_delay_sec: None,
            rt_state: RealtimeState::NoData,
            track_changed: false,
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: 0,
            base_transfer_walk_before_sec: 0,
            is_user_override: false,
            default_transfer_walk_before_sec: 0,
            transfer_is_same_platform: false,
            transfer_is_same_island: false,
            transfer_distance_m: None,
            board_pos: None,
            alight_pos: None,
            run_key: rk.clone(),
        };
        let cand = CandidateItinerary {
            dep_sched: SchedEpoch::from_utc(base + 60 * 60),
            arr_sched: SchedEpoch::from_utc(base + 120 * 60),
            dep_rt: None,
            arr_rt: None,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 0,
            transit_keys: vec![rk],
            legs: vec![leg],
            from_static_pass: false,
            risk_upper_bound: 0,
            k_sweep_scale_bps: 10_000,
        };
        let mut pmf = [0.0f32; NUM_DELAY_BINS];
        pmf[0] = 0.70;
        pmf[11] = 0.10; // 45-60m
        pmf[12] = 0.20; // 60-90m
        let mut fc_src = InMemoryForecastSource::new(ForecastSnapshotMeta {
            availability: ForecastAvailability::Available,
            generated_at: Some(EpochSec::new(base)),
            bundle_sha256: None,
            copula_nu: rtr_routing::rtr_core::StudentNu::GAUSSIAN_SENTINEL,
        });
        fc_src.insert(
            juid,
            2,
            StopEventForecast::from_factor_vec_with_stats(
                0.0,
                0.30,
                0.30,
                18.0,
                2.0,
                30.0,
                65.0,
                80.0,
                95.0,
                pmf,
                None,
                rtr_routing::rtr_core::FactorVec::zero(),
            ),
        );
        let synth =
            candidate_to_fallback_itinerary(&cand, &fc_src, rtr_timetable::ClusterIdx(0), 0)
                .expect("synthesized fallback");
        // Quantiles must be populated from the real forecast, not left None.
        assert_eq!(synth.metrics.p95_duration_min, Some(140.0));
        assert_eq!(synth.metrics.cvar90_duration_min, Some(155.0));
        let dist = fallback_arr_dist_from_itinerary(&synth, base, 120.0).expect("synth_dist");
        assert!(dist.arr_atoms.len() >= 5, "must keep real tail atoms");
        assert!(dist.prob_fahrgastrechte_60m >= 0.19);
        // Reconciling a doomed parent plan against this synthesized fallback must lift
        // CVaR90 well above the fallback mean and enforce the EU >=60m lower bound.
        let mut m = MetricsApiView {
            has_forecast: true,
            expected_arr_min: Some(130.0),
            expected_duration_min: Some(130.0),
            p10_duration_min: Some(130.0),
            p50_duration_min: Some(130.0),
            p80_duration_min: Some(130.0),
            p90_duration_min: Some(130.0),
            p95_duration_min: Some(130.0),
            cvar90_duration_min: Some(130.0),
            entropic_score_min: Some(130.0),
            prob_no_missed_transfer: Some(0.0),
            prob_origin_cancel: Some(0.0),
            prob_on_time_10m: Some(0.0),
            prob_on_time_15m: Some(0.0),
            prob_zugbindung_lifted_20m: Some(0.0),
            prob_fahrgastrechte_60m: Some(0.0),
            p90_arr_min: Some(130.0),
            cvar90_arr_min: Some(130.0),
            delta_vs_fastest_min: None,
            prob_within_fastest_20m: None,
            prob_arrive_by_deadline: Some(0.90),
            is_pareto_optimal: false,
            is_fsd_dominated: false,
            fsd_dominated_by: None,
            arrival_peaks: Vec::new(),
        };
        let mut nodes = vec![TransferNodeApiView {
            station_id: "hub".into(),
            station_name: "Hub".into(),
            from_station_id: "hub".into(),
            from_station_name: "Hub".into(),
            to_station_id: "hub".into(),
            to_station_name: "Hub".into(),
            scheduled_buffer_min: 5,
            effective_buffer_min: Some(0),
            credited_buffer_min: None,
            min_transfer_min: 5,
            default_walk_min: 5,
            floor_walk_min: None,
            max_catch_delay_min: 0,
            catch_prob: Some(0.0),
            is_user_override: false,
            override_key: None,
            boarding_suggestion: None,
            guided_catch_prob: None,
            is_delayed_earlier_catch: false,
            fallbacks: vec![FallbackOptionApiView {
                trigger_label: "If >=0m late".into(),
                next_trip_id: "fb77".into(),
                next_route_short: "ICE 77".into(),
                next_dep_min: 60,
                next_live_dep_delay_min: None,
                next_eff_dep_min: 60.0,
                wait_added_min: 30.0,
                scheduled_final_arr_min: 120,
                expected_final_arr_min: 138.0,
                expected_added_delay_min: 38.0,
                later_than_plan_min: 20,
                trigger_prob: 1.0,
                joint_prob: 1.0,
                min_trigger_delay_min: 0,
                max_trigger_delay_min: 999,
                catch_prob: 1.0,
                expected_trigger_arr_min: 30.0,
                missed_route_short: "ICE 11".into(),
                missed_dep_min: 35,
                walk_min: 5,
                fallback_legs: Vec::new(),
                is_delayed_earlier_catch: false,
                fallback_kind: "transfer",
                is_synthesized: true,
                source_it_id: None,
                synth_dist: Some(dist),
            }],
        }];
        reconcile_metrics_with_fallbacks(
            &mut m,
            &mut nodes,
            &mut [],
            0.0,
            100.0,
            Some(150.0),
            0.05,
            &HashMap::new(),
            &HashMap::new(),
        );
        assert!(
            m.cvar90_duration_min.unwrap() > 190.0,
            "CVaR90 must inherit synth fallback tail (>190m), got {:?}",
            m.cvar90_duration_min
        );
        assert!(
            m.prob_fahrgastrechte_60m.unwrap() >= 0.20,
            "EU >=60m floor must reflect synth fallback mass, got {:?}",
            m.prob_fahrgastrechte_60m
        );
        assert!(
            m.prob_zugbindung_lifted_20m.unwrap() >= m.prob_fahrgastrechte_60m.unwrap(),
            "Zugbindung >=20m must stay >= EU >=60m after fallback blending, got {:?} vs {:?}",
            m.prob_zugbindung_lifted_20m,
            m.prob_fahrgastrechte_60m
        );
        assert!(
            m.prob_arrive_by_deadline.unwrap() <= 0.80 + 1e-6,
            "deadline prob must be capped by synth tail exceeding 150m (p90/p95/tail_hi = 0.20), got {:?}",
            m.prob_arrive_by_deadline
        );
    }

    #[test]
    fn stop_live_delay_min_prefers_departure_at_trip_origin() {
        assert_eq!(stop_live_delay_min(0, Some(-0.2), Some(0.0)), Some(0.0));
        assert_eq!(stop_live_delay_min(0, Some(21.0), Some(0.0)), Some(0.0));
        assert_eq!(stop_live_delay_min(0, Some(21.0), None), Some(21.0));
        assert_eq!(stop_live_delay_min(1, Some(-0.2), Some(3.0)), Some(-0.2));
        assert_eq!(stop_live_delay_min(1, None, Some(3.0)), Some(3.0));
        assert_eq!(stop_live_delay_min(0, None, None), None);
    }

    #[test]
    fn reconcile_metrics_lifts_zugbindung_20m_from_mid_delay_fallback_without_fgr60() {
        let mut m = MetricsApiView {
            has_forecast: true,
            expected_arr_min: Some(100.0),
            expected_duration_min: Some(100.0),
            p10_duration_min: Some(100.0),
            p50_duration_min: Some(100.0),
            p80_duration_min: Some(100.0),
            p90_duration_min: Some(100.0),
            p95_duration_min: Some(100.0),
            cvar90_duration_min: Some(100.0),
            entropic_score_min: Some(100.0),
            prob_no_missed_transfer: Some(0.4),
            prob_origin_cancel: Some(0.0),
            prob_on_time_10m: Some(0.4),
            prob_on_time_15m: Some(0.4),
            prob_zugbindung_lifted_20m: Some(0.05),
            prob_fahrgastrechte_60m: Some(0.02),
            p90_arr_min: Some(100.0),
            cvar90_arr_min: Some(100.0),
            delta_vs_fastest_min: None,
            prob_within_fastest_20m: None,
            prob_arrive_by_deadline: None,
            is_pareto_optimal: false,
            is_fsd_dominated: false,
            fsd_dominated_by: None,
            arrival_peaks: Vec::new(),
        };
        let mk_fb = |id: &str, jp: f64, expected_arr: f64, synth_dist: Option<FallbackArrDist>| {
            FallbackOptionApiView {
                trigger_label: "If >=5m late".into(),
                next_trip_id: id.into(),
                next_route_short: "RE 1".into(),
                next_dep_min: 60,
                next_live_dep_delay_min: None,
                next_eff_dep_min: 60.0,
                wait_added_min: 35.0,
                scheduled_final_arr_min: 135,
                expected_final_arr_min: expected_arr,
                expected_added_delay_min: expected_arr - 100.0,
                later_than_plan_min: 35,
                trigger_prob: jp,
                joint_prob: jp,
                min_trigger_delay_min: 5,
                max_trigger_delay_min: 999,
                catch_prob: 1.0,
                expected_trigger_arr_min: 30.0,
                missed_route_short: "ICE 11".into(),
                missed_dep_min: 25,
                walk_min: 5,
                fallback_legs: Vec::new(),
                is_delayed_earlier_catch: false,
                fallback_kind: "transfer",
                is_synthesized: false,
                source_it_id: None,
                synth_dist,
            }
        };
        let atom_dist = FallbackArrDist {
            arr_sched_min: 135.0,
            expected_arr_min: 135.0,
            prob_fahrgastrechte_60m: 0.0,
            prob_arrive_by_deadline: None,
            arr_atoms: vec![(135.0, 1.0)],
        };
        let mut nodes = vec![TransferNodeApiView {
            station_id: "hub".into(),
            station_name: "Hub".into(),
            from_station_id: "hub".into(),
            from_station_name: "Hub".into(),
            to_station_id: "hub".into(),
            to_station_name: "Hub".into(),
            scheduled_buffer_min: 5,
            effective_buffer_min: Some(5),
            credited_buffer_min: None,
            min_transfer_min: 5,
            default_walk_min: 5,
            floor_walk_min: None,
            max_catch_delay_min: 0,
            catch_prob: Some(0.4),
            is_user_override: false,
            override_key: None,
            boarding_suggestion: None,
            guided_catch_prob: None,
            is_delayed_earlier_catch: false,
            fallbacks: vec![
                mk_fb("fb_atoms", 0.30, 135.0, Some(atom_dist)),
                mk_fb("fb_scalar", 0.25, 135.0, None),
            ],
        }];
        reconcile_metrics_with_fallbacks(
            &mut m,
            &mut nodes,
            &mut [],
            0.0,
            100.0,
            None,
            0.05,
            &HashMap::new(),
            &HashMap::new(),
        );
        assert!(
            (m.prob_zugbindung_lifted_20m.unwrap() - 0.55).abs() < 1e-6,
            "20..59m fallbacks must lift zugb20 to 0.55 (0.30 atom + 0.25 scalar), got {:?}",
            m.prob_zugbindung_lifted_20m
        );
        assert!(
            (m.prob_fahrgastrechte_60m.unwrap() - 0.02).abs() < 1e-6,
            "20..59m fallbacks must NOT lift fgr60 above 0.02, got {:?}",
            m.prob_fahrgastrechte_60m
        );
    }

    #[test]
    fn fallback_max_internal_wait_detects_overnight_layover_without_alloc() {
        let mk = |dep: i64, arr: i64| rtr_routing::LegSummary {
            trip_idx: 1,
            line_name: "ICE 100".into(),
            service_class: "ICE".into(),
            is_long_distance: true,
            from_stop: "a".into(),
            from_name: "A".into(),
            to_stop: "b".into(),
            to_name: "B".into(),
            sched_dep: SchedEpoch::from_utc(dep),
            sched_arr: SchedEpoch::from_utc(arr),
            rt_dep: None,
            rt_arr: None,
            dep_delay_sec: None,
            arr_delay_sec: None,
            rt_state: rtr_core::RealtimeState::Scheduled,
            track_changed: false,
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: 0,
            base_transfer_walk_before_sec: 0,
            is_user_override: false,
            default_transfer_walk_before_sec: 0,
            board_seq: 1,
            alight_seq: 2,
            board_stop_idx: 0,
            alight_stop_idx: 1,
            has_forecast: false,
            p_cancel: None,
            p_delay_gt5: None,
            p_delay_gt15: None,
            expected_delay_min: None,
        };
        let overnight = ResilientItinerary {
            id: "it_209155a6c5f4".into(),
            dep_sched: SchedEpoch::from_utc(0),
            arr_sched: SchedEpoch::from_utc(50_000),
            dep_rt: None,
            arr_rt: None,
            dep_min: 0,
            arr_min: 833,
            scheduled_duration_min: 833.0,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: vec![],
            legs: vec![mk(0, 10_000), mk(10_000 + 560 * 60, 50_000)],
            from_static_pass: false,
            metrics: rtr_routing::ItineraryMetrics::default(),
            risk_upper_bound: 0,
        };
        assert_eq!(fallback_max_internal_wait_sec(&overnight, 0), 560 * 60);
        assert!(fallback_max_internal_wait_sec(&overnight, 0) > MAX_FALLBACK_INTERNAL_WAIT_SEC);
        assert_eq!(fallback_max_internal_wait_sec(&overnight, 1), 0);
    }

    #[test]
    fn dedup_fallback_cands_prefers_lower_expected_arrival_over_lex_id() {
        let mk_alt = |id: &str, dep_min: i64, exp_dur_min: f64| ResilientItinerary {
            id: id.into(),
            dep_sched: SchedEpoch::from_utc(dep_min * 60),
            arr_sched: SchedEpoch::from_utc(790 * 60),
            dep_rt: None,
            arr_rt: None,
            dep_min,
            arr_min: 790,
            scheduled_duration_min: (790 - dep_min) as f64,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 2,
            transit_keys: vec![],
            legs: vec![],
            from_static_pass: false,
            metrics: rtr_routing::ItineraryMetrics {
                has_forecast: true,
                expected_duration_min: Some(exp_dur_min),
                ..rtr_routing::ItineraryMetrics::default()
            },
            risk_upper_bound: 0,
        };
        // it_066daf752ab5 sorts before it_ed2686f05061 lexicographically, but has
        // higher expected arrival (833.4m vs 792.7m) due to tight upstream transfer.
        let tight = mk_alt("it_066daf752ab5", 671, 162.4);
        let clean = mk_alt("it_ed2686f05061", 645, 147.7);
        let cands = vec![
            FallbackCand {
                eff_dep: 693 * 60,
                eff_arr: 790 * 60,
                li: 0,
                alt: &tight,
                is_synth: false,
                route_key: "ICE1073".into(),
                route_label: "ICE 1073".into(),
                viable: true,
            },
            FallbackCand {
                eff_dep: 693 * 60,
                eff_arr: 790 * 60,
                li: 0,
                alt: &clean,
                is_synth: false,
                route_key: "ICE1073".into(),
                route_label: "ICE 1073".into(),
                viable: true,
            },
        ];
        let deduped = dedup_fallback_cands(cands);
        assert_eq!(deduped.len(), 1);
        assert_eq!(
            deduped.first().map(|c| c.alt.id.as_str()),
            Some("it_ed2686f05061")
        );

        // Forecast-backed candidate beats forecast-less candidate even with higher exp_arr.
        let mut no_fc = mk_alt("it_000000000001", 645, 0.0);
        no_fc.metrics.has_forecast = false;
        no_fc.metrics.expected_duration_min = None;
        let deduped_fc = dedup_fallback_cands(vec![
            FallbackCand {
                eff_dep: 693 * 60,
                eff_arr: 790 * 60,
                li: 0,
                alt: &no_fc,
                is_synth: false,
                route_key: "ICE1073".into(),
                route_label: "ICE 1073".into(),
                viable: true,
            },
            FallbackCand {
                eff_dep: 693 * 60,
                eff_arr: 790 * 60,
                li: 0,
                alt: &tight,
                is_synth: false,
                route_key: "ICE1073".into(),
                route_label: "ICE 1073".into(),
                viable: true,
            },
        ]);
        assert_eq!(deduped_fc.len(), 1);
        assert_eq!(
            deduped_fc.first().map(|c| c.alt.id.as_str()),
            Some("it_066daf752ab5")
        );
    }

    #[test]
    fn dedup_physical_schedule_aliases_collapses_wing_and_fv_dups_keeping_winner() {
        let mk_leg =
            |from: &str, to: &str, dep: i64, arr: i64, rs: &str, trk: Option<&str>| LegApiView {
                trip_idx: 0,
                trip_id: "t".into(),
                raw_trip_id: "t".into(),
                line_name: rs.into(),
                route_short: rs.into(),
                train_cat: "ICE".into(),
                service_class: "ICE".into(),
                is_long_distance: true,
                from_id: "a".into(),
                to_id: "b".into(),
                from_stop: "a".into(),
                from_name: from.into(),
                to_stop: "b".into(),
                to_name: to.into(),
                sched_dep: SchedEpoch::from_utc(dep * 60),
                sched_arr: SchedEpoch::from_utc(arr * 60),
                rt_dep: None,
                rt_arr: None,
                dep_delay_sec: None,
                arr_delay_sec: None,
                live_delay_min: None,
                live_dep_delay_min: None,
                live_arr_delay_min: None,
                dep_min: dep,
                arr_min: arr,
                scheduled_dep_min: dep,
                scheduled_arr_min: arr,
                rt_state: RealtimeState::Scheduled,
                live_canceled: false,
                track_changed: false,
                dep_track_changed: false,
                arr_track_changed: false,
                dep_track: trk.map(str::to_string),
                arr_track: None,
                is_stay_seated_from_prev: false,
                transfer_walk_before_sec: 0,
                has_forecast: true,
                is_ml_forecast: true,
                is_telemetry_missing: false,
                p_cancel: None,
                p_delay_gt5: None,
                p_delay_gt15: None,
                expected_delay_min: None,
                expected_dep_delay_min: None,
                expected_arr_delay_min: None,
                live_upstream_delay_min: None,
                live_upstream_station: None,
                to_station_rho: 0.0,
                is_bottleneck_hub: false,
                to_bottleneck_added_delay: 0.0,
                arr_delay_pmf: Vec::new(),
                terminus_name: Some(to.into()),
                forecast_reason: None,
                is_delayed_earlier_catch: false,
                boarding_suggestion: None,
                portion_warning: None,
            };
        let mk_view = |id: &str, leg: LegApiView, exp_arr: f64| ItineraryApiView {
            id: id.into(),
            dep_sched: leg.sched_dep,
            arr_sched: leg.sched_arr,
            dep_rt: None,
            arr_rt: None,
            dep_min: leg.dep_min,
            arr_min: leg.arr_min,
            scheduled_dep_min: leg.scheduled_dep_min,
            scheduled_arr_min: leg.scheduled_arr_min,
            scheduled_duration_min: (leg.scheduled_arr_min - leg.scheduled_dep_min) as f64,
            effective_dep_min: None,
            effective_arr_min: None,
            effective_duration_min: None,
            has_delayed_earlier_catch: false,
            scheduled_wait_min: 0.0,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 0,
            transit_keys: Vec::new(),
            legs: vec![leg],
            from_static_pass: false,
            is_canceled: false,
            canceled_reason: None,
            canceled_source: None,
            metrics: MetricsApiView {
                has_forecast: true,
                expected_arr_min: Some(exp_arr),
                expected_duration_min: None,
                p10_duration_min: None,
                p50_duration_min: None,
                p80_duration_min: None,
                p90_duration_min: None,
                p95_duration_min: None,
                cvar90_duration_min: None,
                entropic_score_min: None,
                prob_no_missed_transfer: None,
                prob_origin_cancel: None,
                prob_on_time_10m: None,
                prob_on_time_15m: None,
                prob_zugbindung_lifted_20m: None,
                prob_fahrgastrechte_60m: None,
                p90_arr_min: None,
                cvar90_arr_min: None,
                delta_vs_fastest_min: None,
                prob_within_fastest_20m: None,
                prob_arrive_by_deadline: None,
                is_pareto_optimal: false,
                is_fsd_dominated: false,
                fsd_dominated_by: None,
                arrival_peaks: Vec::new(),
            },
            risk_upper_bound: 0,
            score: None,
            forecast_status: "full",
            forecast_opens_in_min: None,
            transfer_nodes: Vec::new(),
            origin_cancel_fallbacks: Vec::new(),
            cascade_scenarios: Vec::new(),
            bottleneck_warnings: Vec::new(),
        };
        // Wing pair: ICE 856 (winner) vs ICE 846 (non-winner) vs simulated ICE 846.
        // Distinct tracks and non-rail modes must not collapse.
        let mut bus_leg = mk_leg("Salzburg Hbf", "Wien Hbf", 1147, 1292, "SEV 1", Some("2"));
        bus_leg.service_class = "SEV".into();
        let mut views = vec![
            mk_view(
                "it_wing_a",
                mk_leg(
                    "Braunschweig Hbf",
                    "Hannover Hbf",
                    1010,
                    1048,
                    "ICE 856",
                    Some("6"),
                ),
                1050.0,
            ),
            mk_view(
                "it_wing_b",
                mk_leg(
                    "Braunschweig Hbf",
                    "Hannover Hbf",
                    1010,
                    1048,
                    "ICE 846",
                    Some("6 A-C"),
                ),
                1049.0,
            ),
            mk_view(
                "it_wing_sim",
                mk_leg(
                    "Braunschweig Hbf",
                    "Hannover Hbf",
                    1010,
                    1048,
                    "ICE 846",
                    Some("6"),
                ),
                1065.0,
            ),
            mk_view(
                "it_diff_track",
                mk_leg(
                    "Braunschweig Hbf",
                    "Hannover Hbf",
                    1010,
                    1048,
                    "ICE 999",
                    Some("7"),
                ),
                1050.0,
            ),
            // Opaque FV 90 vs RJX 69 (RJX preferred!), plus parallel SEV bus (kept!).
            mk_view(
                "it_fv90",
                mk_leg("Salzburg Hbf", "Wien Hbf", 1147, 1292, "FV 90", None),
                1295.0,
            ),
            mk_view(
                "it_rjx",
                mk_leg("Salzburg Hbf", "Wien Hbf", 1147, 1292, "RJX", Some("2")),
                1295.0,
            ),
            mk_view("it_sev", bus_leg, 1300.0),
        ];
        dedup_physical_schedule_aliases(
            &mut views,
            |id| id == "it_wing_a",
            |it| it.id == "it_wing_sim",
        );
        let ids: Vec<&str> = views.iter().map(|v| v.id.as_str()).collect();
        assert_eq!(
            ids,
            vec![
                "it_wing_a",
                "it_wing_sim",
                "it_diff_track",
                "it_rjx",
                "it_sev"
            ]
        );
    }

    #[test]
    fn prune_fallback_cand_indices_drops_worse_same_final_trip_earlier_option() {
        let mk_leg = |trip_idx: u32, rs: &str, dep: i64, arr: i64| rtr_routing::LegSummary {
            trip_idx,
            line_name: rs.into(),
            service_class: "RE".into(),
            is_long_distance: false,
            from_stop: "a".into(),
            to_stop: "b".into(),
            from_name: "A".into(),
            to_name: "B".into(),
            board_stop_idx: 0,
            alight_stop_idx: 1,
            board_seq: 0,
            alight_seq: 1,
            sched_dep: SchedEpoch::from_utc(dep * 60),
            sched_arr: SchedEpoch::from_utc(arr * 60),
            rt_dep: None,
            rt_arr: None,
            dep_delay_sec: None,
            arr_delay_sec: None,
            rt_state: RealtimeState::Scheduled,
            track_changed: false,
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: 0,
            base_transfer_walk_before_sec: 0,
            is_user_override: false,
            default_transfer_walk_before_sec: 0,
            has_forecast: true,
            p_cancel: Some(0.0),
            p_delay_gt5: None,
            p_delay_gt15: None,
            expected_delay_min: None,
        };
        let mk_it = |id: &str, legs: Vec<rtr_routing::LegSummary>, probs: Vec<f64>| {
            let dep = legs.first().map_or(0, |l| l.sched_dep.get());
            let arr = legs.last().map_or(0, |l| l.sched_arr.get());
            let transfers = legs.len().saturating_sub(1) as u8;
            ResilientItinerary {
                id: id.into(),
                dep_sched: SchedEpoch::from_utc(dep),
                arr_sched: SchedEpoch::from_utc(arr),
                dep_rt: None,
                arr_rt: None,
                dep_min: dep.div_euclid(60),
                arr_min: arr.div_euclid(60),
                scheduled_duration_min: (arr - dep) as f64 / 60.0,
                origin_access_sec: 0,
                dest_access_sec: 0,
                transfers,
                transit_keys: Vec::new(),
                legs,
                from_static_pass: false,
                metrics: rtr_routing::ItineraryMetrics {
                    has_forecast: true,
                    transfer_catch_probs: probs,
                    ..rtr_routing::ItineraryMetrics::default()
                },
                risk_upper_bound: 0,
            }
        };
        let it_re70 = mk_it(
            "it_re70",
            vec![
                mk_leg(70, "RE70", 973, 1002),
                mk_leg(88, "ECE 88", 1012, 1130),
            ],
            vec![0.80],
        );
        let it_rb74 = mk_it(
            "it_rb74",
            vec![
                mk_leg(74, "RB74", 1028, 1044),
                mk_leg(88, "ECE 88", 1056, 1130),
            ],
            vec![0.94],
        );
        let it_ece88 = mk_it("it_ece88", vec![mk_leg(88, "ECE 88", 1056, 1130)], vec![]);
        let it_distinct = mk_it("it_ice42", vec![mk_leg(42, "ICE 42", 1060, 1130)], vec![]);
        let cands = vec![
            FallbackCand {
                eff_dep: 973 * 60,
                eff_arr: 1130 * 60,
                li: 0,
                alt: &it_re70,
                is_synth: false,
                route_key: "RE70".into(),
                route_label: "RE70".into(),
                viable: true,
            },
            FallbackCand {
                eff_dep: 1028 * 60,
                eff_arr: 1130 * 60,
                li: 0,
                alt: &it_rb74,
                is_synth: true,
                route_key: "RB74".into(),
                route_label: "RB74".into(),
                viable: true,
            },
            FallbackCand {
                eff_dep: 1056 * 60,
                eff_arr: 1130 * 60,
                li: 0,
                alt: &it_ece88,
                is_synth: false,
                route_key: "ECE88".into(),
                route_label: "ECE 88".into(),
                viable: true,
            },
            FallbackCand {
                eff_dep: 1060 * 60,
                eff_arr: 1130 * 60,
                li: 0,
                alt: &it_distinct,
                is_synth: false,
                route_key: "ICE42".into(),
                route_label: "ICE 42".into(),
                viable: true,
            },
        ];
        assert_eq!(prune_fallback_cand_indices(&cands), vec![2, 3]);
        let cands_no_direct = vec![
            FallbackCand {
                eff_dep: 973 * 60,
                eff_arr: 1130 * 60,
                li: 0,
                alt: &it_re70,
                is_synth: false,
                route_key: "RE70".into(),
                route_label: "RE70".into(),
                viable: true,
            },
            FallbackCand {
                eff_dep: 1028 * 60,
                eff_arr: 1130 * 60,
                li: 0,
                alt: &it_rb74,
                is_synth: true,
                route_key: "RB74".into(),
                route_label: "RB74".into(),
                viable: true,
            },
        ];
        assert_eq!(prune_fallback_cand_indices(&cands_no_direct), vec![1]);
        // Unforecasted equal-leg later option (onward_catch_prob == 1.0 default) must NOT drop forecasted earlier option.
        let mut it_rb74_nofc = mk_it(
            "it_rb74_nofc",
            vec![
                mk_leg(74, "RB74", 1028, 1044),
                mk_leg(88, "ECE 88", 1056, 1130),
            ],
            vec![],
        );
        it_rb74_nofc.metrics.has_forecast = false;
        let cands_nofc = vec![
            FallbackCand {
                eff_dep: 973 * 60,
                eff_arr: 1130 * 60,
                li: 0,
                alt: &it_re70,
                is_synth: false,
                route_key: "RE70".into(),
                route_label: "RE70".into(),
                viable: true,
            },
            FallbackCand {
                eff_dep: 1028 * 60,
                eff_arr: 1130 * 60,
                li: 0,
                alt: &it_rb74_nofc,
                is_synth: true,
                route_key: "RB74".into(),
                route_label: "RB74".into(),
                viable: true,
            },
        ];
        assert_eq!(prune_fallback_cand_indices(&cands_nofc), vec![0, 1]);
        // Non-viable later direct option must NOT drop viable earlier option.
        let cands_doomed_direct = vec![
            FallbackCand {
                eff_dep: 973 * 60,
                eff_arr: 1130 * 60,
                li: 0,
                alt: &it_re70,
                is_synth: false,
                route_key: "RE70".into(),
                route_label: "RE70".into(),
                viable: true,
            },
            FallbackCand {
                eff_dep: 1056 * 60,
                eff_arr: 1130 * 60,
                li: 0,
                alt: &it_ece88,
                is_synth: false,
                route_key: "ECE88".into(),
                route_label: "ECE 88".into(),
                viable: false,
            },
        ];
        assert_eq!(
            prune_fallback_cand_indices(&cands_doomed_direct),
            vec![0, 1]
        );
        // Equal-leg lower catch probability later option must NOT drop safer earlier option.
        let it_rb74_risky = mk_it(
            "it_rb74_risky",
            vec![
                mk_leg(74, "RB74", 1028, 1044),
                mk_leg(88, "ECE 88", 1056, 1130),
            ],
            vec![0.50],
        );
        let cands_risky = vec![
            FallbackCand {
                eff_dep: 973 * 60,
                eff_arr: 1130 * 60,
                li: 0,
                alt: &it_re70,
                is_synth: false,
                route_key: "RE70".into(),
                route_label: "RE70".into(),
                viable: true,
            },
            FallbackCand {
                eff_dep: 1028 * 60,
                eff_arr: 1130 * 60,
                li: 0,
                alt: &it_rb74_risky,
                is_synth: true,
                route_key: "RB74".into(),
                route_label: "RB74".into(),
                viable: true,
            },
        ];
        assert_eq!(prune_fallback_cand_indices(&cands_risky), vec![0, 1]);
        // Higher feeder cancel risk later option must NOT drop clean earlier option.
        let mut risky_leg = mk_leg(74, "RB74", 1028, 1044);
        risky_leg.p_cancel = Some(0.30);
        let it_rb74_canc = mk_it(
            "it_rb74_canc",
            vec![risky_leg, mk_leg(88, "ECE 88", 1056, 1130)],
            vec![0.95],
        );
        let cands_canc = vec![
            FallbackCand {
                eff_dep: 973 * 60,
                eff_arr: 1130 * 60,
                li: 0,
                alt: &it_re70,
                is_synth: false,
                route_key: "RE70".into(),
                route_label: "RE70".into(),
                viable: true,
            },
            FallbackCand {
                eff_dep: 1028 * 60,
                eff_arr: 1130 * 60,
                li: 0,
                alt: &it_rb74_canc,
                is_synth: true,
                route_key: "RB74".into(),
                route_label: "RB74".into(),
                viable: true,
            },
        ];
        assert_eq!(prune_fallback_cand_indices(&cands_canc), vec![0, 1]);
        // Later arrival minute on same trip must NOT drop earlier option.
        let cands_later_arr = vec![
            FallbackCand {
                eff_dep: 973 * 60,
                eff_arr: 1130 * 60,
                li: 0,
                alt: &it_re70,
                is_synth: false,
                route_key: "RE70".into(),
                route_label: "RE70".into(),
                viable: true,
            },
            FallbackCand {
                eff_dep: 1028 * 60,
                eff_arr: 1132 * 60,
                li: 0,
                alt: &it_rb74,
                is_synth: true,
                route_key: "RB74".into(),
                route_label: "RB74".into(),
                viable: true,
            },
        ];
        assert_eq!(prune_fallback_cand_indices(&cands_later_arr), vec![0, 1]);
    }

    #[test]
    fn dedup_prefix_helpers_preserve_distinct_names() {
        assert_eq!(dedup_exact_doubled_prefix("IC IC"), "IC");
        assert_eq!(dedup_exact_doubled_prefix("EC EC"), "EC");
        assert_eq!(dedup_exact_doubled_prefix("ICE ICE 11"), "ICE 11");
        assert_eq!(dedup_exact_doubled_prefix("S Shuttle"), "S Shuttle");
        assert_eq!(dedup_exact_doubled_prefix("RE Regio"), "RE Regio");
        assert_eq!(dedup_exact_doubled_prefix("EC ECM"), "EC ECM");
        assert_eq!(dedup_doubled_prefix("EC ECM"), "ECM");
        assert_eq!(dedup_doubled_prefix("WS"), "WS");
    }

    #[test]
    fn conditioned_suffix_arr_dist_drops_upstream_miss_mass() {
        let mk_leg = |trip_id: &str, dep: i64, arr: i64| LegApiView {
            trip_idx: 0,
            trip_id: trip_id.into(),
            raw_trip_id: trip_id.into(),
            line_name: trip_id.into(),
            route_short: trip_id.into(),
            train_cat: "ICE".into(),
            service_class: "ICE".into(),
            is_long_distance: true,
            from_id: "a".into(),
            to_id: "b".into(),
            from_stop: "a".into(),
            from_name: "A".into(),
            to_stop: "b".into(),
            to_name: "B".into(),
            sched_dep: SchedEpoch::from_utc(dep * 60),
            sched_arr: SchedEpoch::from_utc(arr * 60),
            rt_dep: None,
            rt_arr: None,
            dep_delay_sec: None,
            arr_delay_sec: None,
            live_delay_min: None,
            live_dep_delay_min: None,
            live_arr_delay_min: None,
            dep_min: dep,
            arr_min: arr,
            scheduled_dep_min: dep,
            scheduled_arr_min: arr,
            rt_state: RealtimeState::Scheduled,
            live_canceled: false,
            track_changed: false,
            dep_track_changed: false,
            arr_track_changed: false,
            dep_track: None,
            arr_track: None,
            is_stay_seated_from_prev: false,
            transfer_walk_before_sec: 0,
            has_forecast: true,
            is_ml_forecast: true,
            is_telemetry_missing: false,
            p_cancel: Some(0.0),
            p_delay_gt5: None,
            p_delay_gt15: None,
            expected_delay_min: Some(0.0),
            expected_dep_delay_min: Some(0.0),
            expected_arr_delay_min: Some(0.0),
            live_upstream_delay_min: None,
            live_upstream_station: None,
            to_station_rho: 0.0,
            is_bottleneck_hub: false,
            to_bottleneck_added_delay: 0.0,
            arr_delay_pmf: Vec::new(),
            terminus_name: Some("B".into()),
            forecast_reason: None,
            is_delayed_earlier_catch: false,
            boarding_suggestion: None,
            portion_warning: None,
        };
        let mk_fb = |src_id: &str, exp_arr: f64, jp: f64, flegs: Vec<FallbackLegApiView>| {
            FallbackOptionApiView {
                trigger_label: "miss".into(),
                next_trip_id: "fb".into(),
                next_route_short: "ICE".into(),
                next_dep_min: 693,
                next_live_dep_delay_min: None,
                next_eff_dep_min: 693.0,
                wait_added_min: 0.0,
                scheduled_final_arr_min: 790,
                expected_final_arr_min: exp_arr,
                expected_added_delay_min: 0.0,
                later_than_plan_min: 0,
                trigger_prob: jp,
                joint_prob: jp,
                min_trigger_delay_min: 1,
                max_trigger_delay_min: 10,
                catch_prob: 1.0,
                expected_trigger_arr_min: 690.0,
                missed_route_short: "ICE".into(),
                missed_dep_min: 693,
                walk_min: 5,
                fallback_legs: flegs,
                is_delayed_earlier_catch: false,
                fallback_kind: "transfer",
                is_synthesized: false,
                source_it_id: Some(src_id.into()),
                synth_dist: None,
            }
        };
        let mk_tn = |cp: f64, fbs: Vec<FallbackOptionApiView>| TransferNodeApiView {
            station_id: "s".into(),
            station_name: "S".into(),
            from_station_id: "s".into(),
            from_station_name: "S".into(),
            to_station_id: "s".into(),
            to_station_name: "S".into(),
            scheduled_buffer_min: 7,
            effective_buffer_min: Some(7),
            credited_buffer_min: None,
            is_delayed_earlier_catch: false,
            min_transfer_min: 5,
            default_walk_min: 5,
            floor_walk_min: Some(5),
            max_catch_delay_min: 2,
            catch_prob: Some(cp),
            is_user_override: false,
            override_key: Some("s->s".into()),
            boarding_suggestion: None,
            guided_catch_prob: None,
            fallbacks: fbs,
        };
        let mk_metrics = |exp_arr: f64, ok_p: f64| MetricsApiView {
            has_forecast: true,
            expected_arr_min: Some(exp_arr),
            expected_duration_min: Some(exp_arr - 671.0),
            p10_duration_min: None,
            p50_duration_min: None,
            p80_duration_min: None,
            p90_duration_min: None,
            p95_duration_min: None,
            cvar90_duration_min: None,
            entropic_score_min: None,
            prob_no_missed_transfer: Some(ok_p),
            prob_origin_cancel: Some(0.0),
            prob_on_time_10m: None,
            prob_on_time_15m: None,
            prob_zugbindung_lifted_20m: None,
            prob_fahrgastrechte_60m: None,
            p90_arr_min: None,
            cvar90_arr_min: None,
            delta_vs_fastest_min: None,
            prob_within_fastest_20m: None,
            prob_arrive_by_deadline: None,
            is_pareto_optimal: false,
            is_fsd_dominated: false,
            fsd_dominated_by: None,
            arrival_peaks: Vec::new(),
        };
        // it_tight: S3 (671->686) -> 7m risky transfer (cp=0.20, miss->900) -> ICE 1073 (693->790).
        // Whole-itinerary expected arrival is ~878m, but conditioned on boarding ICE 1073
        // (start_leg=1) expected arrival MUST be 790.0m.
        let it_tight = ItineraryApiView {
            id: "it_tight".into(),
            dep_sched: SchedEpoch::from_utc(671 * 60),
            arr_sched: SchedEpoch::from_utc(790 * 60),
            dep_rt: None,
            arr_rt: None,
            dep_min: 671,
            arr_min: 790,
            scheduled_dep_min: 671,
            scheduled_arr_min: 790,
            scheduled_duration_min: 119.0,
            effective_dep_min: None,
            effective_arr_min: None,
            effective_duration_min: None,
            has_delayed_earlier_catch: false,
            scheduled_wait_min: 0.0,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: Vec::new(),
            legs: vec![mk_leg("s3", 671, 686), mk_leg("ice1073", 693, 790)],
            from_static_pass: false,
            is_canceled: false,
            canceled_reason: None,
            canceled_source: None,
            metrics: mk_metrics(878.0, 0.20),
            risk_upper_bound: 0,
            score: None,
            forecast_status: "full",
            forecast_opens_in_min: None,
            transfer_nodes: vec![mk_tn(0.20, vec![mk_fb("other", 900.0, 0.80, vec![])])],
            origin_cancel_fallbacks: Vec::new(),
            cascade_scenarios: Vec::new(),
            bottleneck_warnings: Vec::new(),
        };
        let it_main = ItineraryApiView {
            id: "it_main".into(),
            dep_sched: SchedEpoch::from_utc(645 * 60),
            arr_sched: SchedEpoch::from_utc(750 * 60),
            dep_rt: None,
            arr_rt: None,
            dep_min: 645,
            arr_min: 750,
            scheduled_dep_min: 645,
            scheduled_arr_min: 750,
            scheduled_duration_min: 105.0,
            effective_dep_min: None,
            effective_arr_min: None,
            effective_duration_min: None,
            has_delayed_earlier_catch: false,
            scheduled_wait_min: 0.0,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 1,
            transit_keys: Vec::new(),
            legs: vec![mk_leg("s2", 645, 680), mk_leg("ice100", 687, 750)],
            from_static_pass: false,
            is_canceled: false,
            canceled_reason: None,
            canceled_source: None,
            metrics: mk_metrics(750.0, 0.90),
            risk_upper_bound: 0,
            score: None,
            forecast_status: "full",
            forecast_opens_in_min: None,
            transfer_nodes: vec![mk_tn(
                0.90,
                vec![mk_fb(
                    "it_tight",
                    790.0,
                    0.10,
                    vec![FallbackLegApiView {
                        trip_id: "ice1073".into(),
                        from_id: "a".into(),
                        to_id: "b".into(),
                        route_short: "ICE 1073".into(),
                        from_name: "A".into(),
                        to_name: "B".into(),
                        dep_min: 693,
                        arr_min: 790,
                        live_dep_delay_min: None,
                        live_arr_delay_min: None,
                    }],
                )],
            )],
            origin_cancel_fallbacks: Vec::new(),
            cascade_scenarios: Vec::new(),
            bottleneck_warnings: Vec::new(),
        };
        let mut views = vec![it_tight, it_main];
        reconcile_all_views_topologically(&mut views, &[790.0, 750.0], None, 0.05);
        let fb = views
            .get(1)
            .and_then(|v| v.transfer_nodes.first())
            .and_then(|t| t.fallbacks.first())
            .expect("main fallback present");
        assert!(
            (fb.expected_final_arr_min - 790.0).abs() < 1e-6,
            "expected 790.0 without upstream S3 miss contamination, got {}",
            fb.expected_final_arr_min
        );

        // 3-leg source where upstream transfer (k=0) has catch_prob=0.0 so onward
        // transfer (k=1) has joint_prob=0.0 but trigger_prob=1.0; plus non-empty
        // final-leg arr_delay_pmf (50% on-time bin 0, 50% first bin with lo >= 10).
        let mut last_leg = mk_leg("re14a", 750, 790);
        let mut pmf = vec![0.0f32; rtr_routing::NUM_DELAY_BINS];
        if let Some(b0) = pmf.get_mut(0) {
            *b0 = 0.5;
        }
        // Find the first bin with lo >= 10 (e.g. (10,15) -> mid=12.5).
        let delay_bin = rtr_routing::DELAY_BIN_BOUNDS_MIN
            .iter()
            .position(|&(lo, _)| lo >= 10.0)
            .unwrap_or(1);
        let delay_mid = rtr_routing::DELAY_BIN_BOUNDS_MIN
            .get(delay_bin)
            .map_or(0.0, |&(lo, hi)| 0.5 * (lo + hi));
        if let Some(bd) = pmf.get_mut(delay_bin) {
            *bd = 0.5;
        }
        last_leg.arr_delay_pmf = pmf;
        let mut onward_fb = mk_fb("late_alt", 860.0, 0.0, vec![]);
        onward_fb.trigger_prob = 1.0;
        let src_3leg = ItineraryApiView {
            id: "it_3leg".into(),
            dep_sched: SchedEpoch::from_utc(600 * 60),
            arr_sched: SchedEpoch::from_utc(790 * 60),
            dep_rt: None,
            arr_rt: None,
            dep_min: 600,
            arr_min: 790,
            scheduled_dep_min: 600,
            scheduled_arr_min: 790,
            scheduled_duration_min: 190.0,
            effective_dep_min: None,
            effective_arr_min: None,
            effective_duration_min: None,
            has_delayed_earlier_catch: false,
            scheduled_wait_min: 0.0,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: 2,
            transit_keys: Vec::new(),
            legs: vec![
                mk_leg("s3", 600, 620),
                mk_leg("ice1073", 693, 740),
                last_leg,
            ],
            from_static_pass: false,
            is_canceled: false,
            canceled_reason: None,
            canceled_source: None,
            metrics: mk_metrics(920.0, 0.0),
            risk_upper_bound: 0,
            score: None,
            forecast_status: "full",
            forecast_opens_in_min: None,
            transfer_nodes: vec![
                mk_tn(0.0, vec![mk_fb("other", 920.0, 1.0, vec![])]),
                mk_tn(0.80, vec![onward_fb]),
            ],
            origin_cancel_fallbacks: Vec::new(),
            cascade_scenarios: Vec::new(),
            bottleneck_warnings: Vec::new(),
        };
        // Expected suffix arr = 0.80 * (0.5*790 + 0.5*(790+delay_mid)) + 0.20 * 860
        let want_exp = 0.80 * (790.0 + 0.5 * delay_mid) + 0.20 * 860.0;
        let cond = conditioned_suffix_arr_dist(
            &src_3leg,
            0,
            1,
            Some(800.0),
            &HashMap::new(),
            &HashMap::new(),
        )
        .expect("conditioned suffix dist");
        assert!(
            (cond.expected_arr_min - want_exp).abs() < 1e-6,
            "want {want_exp}, got {}",
            cond.expected_arr_min
        );
        // fgr60: only the 0.20 miss branch (860 - 790 = 70 >= 60).
        assert!((cond.prob_fahrgastrechte_60m - 0.20).abs() < 1e-6);
        // deadline 800: only the 0.80 * 0.5 = 0.40 on-time bin (assuming delay_mid > 10).
        assert!((cond.prob_arrive_by_deadline.unwrap_or(-1.0) - 0.40).abs() < 1e-6);

        // NaN catch_prob returns None instead of silently dropping remaining mass.
        let mut nan_src = src_3leg;
        if let Some(tn1) = nan_src.transfer_nodes.get_mut(1) {
            tn1.catch_prob = Some(f64::NAN);
        }
        assert!(
            conditioned_suffix_arr_dist(&nan_src, 0, 1, None, &HashMap::new(), &HashMap::new())
                .is_none()
        );
    }

    #[test]
    fn fallback_revisits_detects_intermediate_and_internal_self_loops() {
        use rtr_core::OpenLicense;
        use rtr_timetable::{
            LocationKind, RawLine, RawStop, RawTrip, StopTime, TimetableBuilder, TransferPolicy,
        };

        let anchor = 1_798_066_800i64;
        let svc_date = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                rtr_core::FeedId::new("fv").unwrap(),
                OpenLicense::CcBySa4,
                None,
                "12".repeat(32),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mk_stop = |id: &str, name: &str, lat: f64, lon: f64| RawStop {
            feed,
            id: StopId::new(id).unwrap(),
            name: name.into(),
            lat,
            lon,
            kind: LocationKind::Platform,
            parent_id: None,
            tz: tz.clone(),
            level: LevelTag::Surface,
            platform_code: None,
            global_ref: None,
        };
        let fra = b
            .add_stop(mk_stop("FRA", "Frankfurt(Main)Hbf", 50.107, 8.663))
            .unwrap();
        let fsd = b
            .add_stop(mk_stop("FSD", "Frankfurt(Main)Süd", 50.099, 8.686))
            .unwrap();
        let han = b
            .add_stop(mk_stop("HAN", "Hanau Hbf", 50.121, 8.929))
            .unwrap();
        let ful = b.add_stop(mk_stop("FUL", "Fulda", 50.554, 9.683)).unwrap();
        let wur = b
            .add_stop(mk_stop("WUR", "Würzburg Hbf", 49.801, 9.936))
            .unwrap();
        let kas = b
            .add_stop(mk_stop("KAS", "Kassel-Wilhelmshöhe", 51.313, 9.446))
            .unwrap();
        let haj = b
            .add_stop(mk_stop("HAJ", "Hannover Hbf", 52.377, 9.741))
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed,
                id: rtr_core::RouteId::new("ICE").unwrap(),
                agency: Some(AgencyId::new("DB").unwrap()),
                agency_name: Some("DB".into()),
                operator_uid: None,
                short_name: "ICE".into(),
                long_name: "ICE".into(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let add_trip = |b: &mut TimetableBuilder, id: &str, stops: &[u32]| {
            let stop_times: Vec<(u32, StopTime)> = stops
                .iter()
                .enumerate()
                .map(|(i, &s)| {
                    let t = anchor + (i as i64) * 1800;
                    (
                        s,
                        StopTime {
                            arr: SchedEpoch::from_utc(t),
                            dep: SchedEpoch::from_utc(t),
                            seq: i as u32,
                            pickup: true,
                            drop_off: true,
                        },
                    )
                })
                .collect();
            b.add_trip(RawTrip {
                feed,
                line_key: line,
                id: TripId::new(id).unwrap(),
                service_date: svc_date,
                short_name: id.into(),
                headsign: "Hannover".into(),
                direction_id: Some(0),
                block_id: None,
                stop_times,
            });
        };
        add_trip(&mut b, "re50", &[ful, fsd]);
        add_trip(&mut b, "ice672", &[fsd, han, ful, haj]);
        add_trip(&mut b, "re54", &[wur, han, fsd]);
        add_trip(&mut b, "norm0", &[ful, kas]);
        add_trip(&mut b, "norm1", &[kas, haj]);
        let tt = b.build().unwrap();
        let find_trip = |name: &str| -> u32 {
            (0..tt.n_trips())
                .find(|&i| {
                    tt.trip(rtr_timetable::TripIdx(i as u32))
                        .is_some_and(|t| t.short_name == name)
                })
                .expect("trip found") as u32
        };
        let t_re50 = find_trip("re50");
        let t_ice672 = find_trip("ice672");
        let t_re54 = find_trip("re54");
        let t_norm0 = find_trip("norm0");
        let t_norm1 = find_trip("norm1");

        let mk_leg =
            |tidx: u32, board: u32, alight: u32, bseq: u32, aseq: u32| rtr_routing::LegSummary {
                trip_idx: tidx,
                line_name: "ICE".into(),
                service_class: "ICE".into(),
                is_long_distance: true,
                from_stop: "a".into(),
                to_stop: "b".into(),
                from_name: "A".into(),
                to_name: "B".into(),
                board_stop_idx: board,
                alight_stop_idx: alight,
                board_seq: bseq,
                alight_seq: aseq,
                sched_dep: SchedEpoch::from_utc(anchor),
                sched_arr: SchedEpoch::from_utc(anchor + 1800),
                rt_dep: None,
                rt_arr: None,
                dep_delay_sec: None,
                arr_delay_sec: None,
                rt_state: RealtimeState::Scheduled,
                track_changed: false,
                is_stay_seated_from_prev: false,
                transfer_walk_before_sec: 0,
                base_transfer_walk_before_sec: 0,
                is_user_override: false,
                default_transfer_walk_before_sec: 0,
                has_forecast: false,
                p_cancel: None,
                p_delay_gt5: None,
                p_delay_gt15: None,
                expected_delay_min: None,
            };
        let mk_it = |legs: Vec<rtr_routing::LegSummary>| ResilientItinerary {
            id: "it".into(),
            dep_sched: SchedEpoch::from_utc(anchor),
            arr_sched: SchedEpoch::from_utc(anchor + 7200),
            dep_rt: None,
            arr_rt: None,
            dep_min: 0,
            arr_min: 120,
            scheduled_duration_min: 120.0,
            origin_access_sec: 0,
            dest_access_sec: 0,
            transfers: legs.len().saturating_sub(1) as u8,
            transit_keys: Vec::new(),
            legs,
            from_static_pass: false,
            metrics: rtr_routing::ItineraryMetrics::default(),
            risk_upper_bound: 0,
        };
        let fra_cl = tt.cluster_of(rtr_timetable::StopIdx(fra));
        let ful_cl = tt.cluster_of(rtr_timetable::StopIdx(ful)).unwrap();
        let wur_cl = tt.cluster_of(rtr_timetable::StopIdx(wur)).unwrap();

        // 1) Fulda -> Frankfurt Süd -> ICE 672 -> [Fulda] -> Hannover: intermediate stop hits t_cluster.
        let ful_loop = mk_it(vec![
            mk_leg(t_re50, ful, fsd, 0, 1),
            mk_leg(t_ice672, fsd, haj, 0, 3),
        ]);
        assert!(fallback_revisits_origin_or_transfer_cluster(
            &tt, &ful_loop, 0, fra_cl, ful_cl
        ));

        // 2) Würzburg -> [Hanau] -> Frankfurt Süd -> [Hanau] -> Hannover: internal self-loop.
        let wur_loop = mk_it(vec![
            mk_leg(t_re54, wur, fsd, 0, 2),
            mk_leg(t_ice672, fsd, haj, 0, 3),
        ]);
        assert!(fallback_revisits_origin_or_transfer_cluster(
            &tt, &wur_loop, 0, fra_cl, wur_cl
        ));

        // 3) Fulda -> Kassel -> Hannover: normal onward fallback allowed.
        let normal = mk_it(vec![
            mk_leg(t_norm0, ful, kas, 0, 1),
            mk_leg(t_norm1, kas, haj, 0, 1),
        ]);
        assert!(!fallback_revisits_origin_or_transfer_cluster(
            &tt, &normal, 0, fra_cl, ful_cl
        ));

        // 4) Incoming trip overtake/re-board (ICE 28 -> ICE 12 -> ICE 28) rejected;
        //    direct stay-on-board (ICE 28 ...) and unrelated fallbacks kept.
        let reboard = mk_it(vec![
            mk_leg(t_ice672, fsd, kas, 0, 1),
            mk_leg(t_re50, kas, haj, 0, 1),
        ]);
        assert!(fallback_reboards_incoming_trip(&reboard, 0, t_re50));
        assert!(!fallback_reboards_incoming_trip(&reboard, 0, t_ice672));
        assert!(!fallback_reboards_incoming_trip(&normal, 0, t_re50));
        let reboard_mid = mk_it(vec![
            mk_leg(t_norm0, ful, fsd, 0, 1),
            mk_leg(t_ice672, fsd, kas, 0, 1),
            mk_leg(t_re50, kas, haj, 0, 1),
        ]);
        assert!(fallback_reboards_incoming_trip(&reboard_mid, 1, t_re50));
        assert!(!fallback_reboards_incoming_trip(&reboard_mid, 2, t_re50));
        assert!(!fallback_reboards_incoming_trip(&reboard_mid, 5, t_re50));

        // 5) Broken negative live inter-leg transfer (e.g. ICE 691 +61m -> RE14b = -43m)
        //    is rejected while scheduled-valid and positive-live transfers remain allowed.
        let mut broken_leg0 = mk_leg(t_ice672, fsd, kas, 0, 1);
        broken_leg0.sched_arr = SchedEpoch::from_utc(anchor + 1800);
        broken_leg0.rt_arr = Some(RtEpoch::from_utc(anchor + 1800 + 61 * 60));
        let mut next_leg1 = mk_leg(t_norm1, kas, haj, 0, 1);
        next_leg1.sched_dep = SchedEpoch::from_utc(anchor + 1800 + 18 * 60);
        let broken_live = mk_it(vec![broken_leg0.clone(), next_leg1.clone()]);
        assert!(fallback_has_broken_live_transfer(&broken_live, 0));
        assert!(!fallback_has_broken_live_transfer(&broken_live, 1));
        next_leg1.rt_dep = Some(RtEpoch::from_utc(anchor + 1800 + 65 * 60));
        let feasible_live = mk_it(vec![broken_leg0, next_leg1]);
        assert!(!fallback_has_broken_live_transfer(&feasible_live, 0));
    }

    #[test]
    fn credited_buffer_clamps_early_incoming_arrival_for_non_negative_forecasts() {
        let base = 1_798_352_160_i64; // NJ 420 sched_arr 07:16
        let next_dep = base + 6 * 60; // ICE 527 sched_dep 07:22 (sched_buf=6m, walk=8m)
        let nj_rt_arr = base - 13 * 60; // 07:03 (-13m early => eff_buf=19m)

        // 1) NJ 420 -13m early with non-negative pmf15 forecast: MC uses sched_arr (6m gap, -2m buffer).
        assert_eq!(
            compute_credited_buffer_min(
                base,
                Some(nj_rt_arr),
                true,
                next_dep,
                Some(next_dep),
                Some(0),
                19,
            ),
            Some(6)
        );
        // Same when next_dep_delay_sec is absent.
        assert_eq!(
            compute_credited_buffer_min(base, Some(nj_rt_arr), true, next_dep, None, None, 19),
            Some(6)
        );
        // 2) Early-capable MoLN forecast (`shift_min < 0`) or missing forecast keeps raw early rt_arr.
        assert_eq!(
            compute_credited_buffer_min(
                base,
                Some(nj_rt_arr),
                false,
                next_dep,
                Some(next_dep),
                Some(0),
                19,
            ),
            None
        );
        // 3) Late outgoing train still applies door-closing haircut + 15% discount.
        assert_eq!(
            compute_credited_buffer_min(
                base,
                Some(base),
                true,
                next_dep,
                Some(next_dep + 10 * 60),
                Some(600),
                16,
            ),
            Some(14)
        );
        // 4) Early -1m outgoing train never reports credited buffer larger than eff_buf.
        assert_eq!(
            compute_credited_buffer_min(
                base,
                Some(base),
                true,
                next_dep,
                Some(next_dep - 60),
                Some(-60),
                5,
            ),
            None
        );
    }
}
