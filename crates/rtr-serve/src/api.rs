//! Public HTTP handlers (`/livez`, `/readyz`, `/api/*`).
//!
//! Handlers never index/slice untrusted input (`clippy::indexing_slicing` is
//! denied crate-wide), never `unwrap`, and never block the async executor:
//! routing runs on the dedicated [`rtr_routing::RoutingPool`] via
//! `spawn_blocking` behind a bounded semaphore gate.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use axum::Json;
use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::{HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use chrono::NaiveDate;
use rtr_core::{
    AgencyId, ClusterEpoch, ClusterId, DegradedReason, FeedHealth, JourneyUidKey, JourneyUidV2,
    OperatorUid, QueryRequest, StopId, TripId,
};
use rtr_ingest::{parse_tz, service_day_anchor_utc};
use rtr_routing::{
    ForecastAvailability, ForecastSource, RouteResponse, TimetableRtView, route_query_in_pool,
};
use rtr_timetable::station_search::{StationSuggestion, search_hubs};
use rtr_timetable::{Timetable, TripIdx};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::audit::AuditEvent;
use crate::error::ApiError;
use crate::manifest::{REPLAY_MANIFEST_HEADER, StampedManifest, stamp};
use crate::query::{RouteParams, build_query_request, guard_request};
use crate::readiness::{ForecastStatus, RtStatus, assess, assess_for_snapshot};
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
    ready: bool,
    degraded: bool,
    degraded_reason: &'static str,
    degraded_flags: Vec<&'static str>,
    inference_failed: bool,
    timetable_loaded: bool,
    forecast: ForecastStatus,
    rt: RtStatus,
    generations: Generations,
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
    let degraded_reason = a.degraded_reason_str();
    (
        status,
        [(header::CACHE_CONTROL, "no-store")],
        Json(ReadyBody {
            ready: a.ready,
            degraded: a.degraded,
            degraded_reason,
            degraded_flags: a.degraded_flags,
            inference_failed: a.inference_failed,
            timetable_loaded: a.timetable_loaded,
            forecast: a.forecast,
            rt: a.rt,
            generations: a.generations,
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
    active_delayed_trips: u64,
    cumulative_delayed_today: u64,
    degraded_reason: &'static str,
    feeds: Vec<FeedHealth>,
    ready: bool,
    degraded: bool,
    degraded_flags: Vec<&'static str>,
    inference_failed: bool,
    generations: Generations,
    forecast: ForecastStatus,
    rt: RtStatus,
    timetable: TimetableInfo,
}

/// `GET /api/health` — [`rtr_core::HealthSnapshot`] plus generation ids and flags.
pub async fn health(State(state): Shared) -> Response {
    let now = state.now();
    let a = assess(&state, now);
    state.note_readiness(a.ready, a.degraded_reason);
    let degraded_reason = a.degraded_reason_str();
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
            active_delayed_trips: a.health.active_delayed_trips,
            cumulative_delayed_today: a.health.cumulative_delayed_today,
            degraded_reason,
            feeds: a.health.feeds,
            ready: a.ready,
            degraded: a.degraded,
            degraded_flags: a.degraded_flags,
            inference_failed: a.inference_failed,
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
}

/// `GET /api/stations?q=&limit=` — hub autocomplete (`station_search`),
/// including legacy SPA aliases alongside canonical `StationSuggestion` fields.
pub async fn stations(
    State(state): Shared,
    Query(params): Query<StationParams>,
) -> Result<Response, ApiError> {
    let tt = state
        .world
        .timetable()
        .ok_or_else(|| ApiError::Unavailable("timetable not loaded".to_string()))?;
    let limit = params.limit.unwrap_or(12).clamp(1, 50);
    let hits: Vec<StationResponseItem> = search_hubs(&tt, &params.q, limit)
        .into_iter()
        .map(|s| {
            let id = s.cluster_id.canonical_key();
            let gtfs_id = s.anchor_stop_id.to_string();
            let daily_departures = s.departure_count;
            let sub_hub_count = s.served_stop_count;
            StationResponseItem {
                suggestion: s,
                id,
                gtfs_id,
                daily_departures,
                sub_hub_count,
            }
        })
        .collect();
    Ok(([(header::CACHE_CONTROL, "public, max-age=300")], Json(hits)).into_response())
}

#[derive(Serialize)]
struct RtRefreshBody {
    status: &'static str,
    triggered: bool,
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
/// returns `202 Accepted` with the current overlay status.
pub async fn rt_refresh(State(state): Shared) -> Response {
    state.refresh.trigger();
    let now = state.now();
    let a = assess(&state, now);
    let overlay = state.world.overlay();
    let canceled_trips = overlay.count_cancelled();
    let skipped_stop_events = overlay.count_skipped_stop_events();
    let trips_with_skipped_stops = overlay.count_trips_with_skipped_stops();
    let body = RtRefreshBody {
        status: "accepted",
        triggered: true,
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
    track: Option<String>,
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
    stops: Vec<TripStopInfo>,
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
    trip_id_raw: Option<&str>,
    juid_raw: Option<&str>,
    date: Option<NaiveDate>,
) -> Option<(TripIdx, Option<JourneyUidV2>)> {
    if let Some(raw) = trip_id_raw
        && let Ok(tid) = TripId::new(raw)
    {
        let found = match date {
            Some(d) => tt.trip_idx(&tid, d),
            None => tt.trip_instances(&tid).first().copied(),
        };
        if let Some(tidx) = found {
            let juid = compute_trip_juid(tt, tidx);
            return Some((tidx, juid));
        }
    }
    let wanted_juid = juid_raw
        .or_else(|| trip_id_raw.filter(|s| s.starts_with("jv2_")))
        .and_then(|s| JourneyUidV2::parse(s).ok());
    if let Some(ref target) = wanted_juid {
        for i in 0..tt.n_trips() {
            let Ok(idx_u32) = u32::try_from(i) else {
                break;
            };
            let tidx = TripIdx(idx_u32);
            if let Some(d) = date
                && tt.trip(tidx).is_some_and(|t| t.service_date != d)
            {
                continue;
            }
            if let Some(uid) = compute_trip_juid(tt, tidx)
                && &uid == target
            {
                return Some((tidx, Some(uid)));
            }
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
pub async fn trip(
    State(state): Shared,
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
    let snapshot = snapshot_or_err(&state)?;
    let tt = &snapshot.timetable;
    let (trip_idx, juid) = find_trip(tt, trip_id_raw, juid_raw, parsed_date).ok_or_else(|| {
        ApiError::NotFound(format!(
            "unknown trip {:?}",
            trip_id_raw.or(juid_raw).unwrap_or("")
        ))
    })?;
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
    for (pos, (&stop_idx, st)) in stop_idxs.iter().zip(stop_times.iter()).enumerate() {
        let Some(stop) = tt.stop(stop_idx) else {
            continue;
        };
        let tz = tt
            .stop_tz(stop_idx)
            .and_then(|id| parse_tz(id).ok())
            .unwrap_or(chrono_tz::UTC);
        let day_anchor = service_day_anchor_utc(trip.service_date, tz).unwrap_or(0);
        let arr_sched = st.arr.get();
        let dep_sched = st.dep.get();
        let arr_min = (arr_sched - day_anchor).div_euclid(60);
        let dep_min = (dep_sched - day_anchor).div_euclid(60);

        let arr_delay_sec = snapshot.overlay.arr_delay_sec(trip_idx, pos);
        let dep_delay_sec = snapshot.overlay.dep_delay_sec(trip_idx, pos);
        let live_arr_delay_min = arr_delay_sec.map(|s| f64::from(s) / 60.0);
        let live_dep_delay_min = dep_delay_sec.map(|s| f64::from(s) / 60.0);
        let live_delay_min = live_arr_delay_min.or(live_dep_delay_min);
        let stop_canceled = snapshot.overlay.is_unavailable(trip_idx, pos);

        let fc = juid
            .as_ref()
            .and_then(|uid| snapshot.forecast.event_forecast(uid, st.seq));
        let has_forecast = fc.is_some();
        let fc_exp = fc.map(|f| f.expected_delay_min);
        let expected_arr_delay_min = fc_exp.or(live_arr_delay_min);
        let expected_dep_delay_min = fc_exp.or(live_dep_delay_min);
        let expected_delay_min = fc_exp.or(live_delay_min);

        let pos_u32 = u32::try_from(pos).unwrap_or(u32::MAX);
        let track = snapshot
            .overlay
            .live_track_at(trip_idx, pos_u32)
            .map(ToOwned::to_owned)
            .or_else(|| stop.platform_code.clone());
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
            station_name: stop.name.clone(),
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
    let route_short = if !trip.short_name.is_empty() {
        trip.short_name.clone()
    } else {
        line.map(|l| l.short_name.clone()).unwrap_or_default()
    };
    let train_cat = line.map(|l| l.service_class.clone()).unwrap_or_default();
    let total_stops = stops_out.len();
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
        stops: stops_out,
    };
    Ok(([(header::CACHE_CONTROL, "no-store")], Json(body)).into_response())
}

#[derive(Debug, Deserialize)]
pub struct BottlenecksParams {
    pub limit: Option<usize>,
    pub min_events: Option<u64>,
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

#[derive(Default)]
struct StationAgg {
    name: String,
    n_events: u64,
    n_delayed_obs: u64,
    delay_sum_min: f64,
    added_delay_sum_min: f64,
    n_gt5: u64,
    n_gt15: u64,
    n_canceled: u64,
}

/// `GET /api/bottlenecks?limit=&min_events=` — computes live top-delayed
/// stations directly from the current `Timetable` + `RtOverlay` snapshot.
/// Historical spillover correlation (`rho`) is honestly `0.0` (no fake history).
pub async fn bottlenecks(
    State(state): Shared,
    Query(params): Query<BottlenecksParams>,
) -> Result<Response, ApiError> {
    let snapshot = snapshot_or_err(&state)?;
    let limit = params.limit.unwrap_or(50).clamp(1, 200);
    let min_events = params.min_events.unwrap_or(1);
    let tt = &snapshot.timetable;
    let overlay = &snapshot.overlay;

    let mut aggs: HashMap<String, StationAgg> = HashMap::new();
    for (&trip_idx, tr) in &overlay.trips {
        let stops = tt.stops_of_trip(trip_idx);
        let trip_canceled = tr.state.is_unavailable();
        let mut prev_delay_min: Option<f64> = None;
        for (pos, &stop_idx) in stops.iter().enumerate() {
            let Some(cluster) = tt.cluster_of(stop_idx).and_then(|c| tt.cluster(c)) else {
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
            let key = cluster.id.canonical_key();
            let agg = aggs.entry(key).or_insert_with(|| StationAgg {
                name: cluster.name.clone(),
                ..StationAgg::default()
            });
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

    let mut rows: Vec<BottleneckRow> = aggs
        .into_iter()
        .filter(|(_, a)| a.n_events >= min_events)
        .map(|(station_key, a)| {
            let n_total = a.n_events.max(1) as f64;
            let n_obs = a.n_delayed_obs.max(1) as f64;
            BottleneckRow {
                station_key,
                name: a.name,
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
            }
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
    Ok(([(header::CACHE_CONTROL, "no-store")], Json(rows)).into_response())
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
