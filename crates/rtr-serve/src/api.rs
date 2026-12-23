//! Public HTTP handlers (`/livez`, `/readyz`, `/api/*`).
//!
//! Handlers never index/slice untrusted input (`clippy::indexing_slicing` is
//! denied crate-wide), never `unwrap`, and never block the async executor:
//! routing runs on the dedicated [`rtr_routing::RoutingPool`] via
//! `spawn_blocking` behind a bounded semaphore gate.

use std::collections::{BTreeMap, HashMap};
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
    AgencyId, ClusterEpoch, ClusterId, DegradedReason, EpochSec, FeedHealth, JourneyUidKey,
    JourneyUidV2, OperatorUid, QueryRequest, RealtimeState, RiskProfile, RtEpoch, SchedEpoch,
    StopId, TicketMode, TransitRunKey, TripId, WalkPace,
};
use rtr_ingest::{parse_tz, service_day_anchor_utc};
use rtr_routing::{
    CompiledHubTransfers, ForecastAvailability, ForecastSource, ResilientItinerary, RouteResponse,
    TimetableRtView, UserHubWalks, compute_backward_corridor_bound,
    compute_backward_corridor_bound_with_static, discover_candidates_with_corridor,
    score_candidates,
};
use rtr_timetable::station_search::{StationSuggestion, search_hubs};
use rtr_timetable::{RtOverlay, Timetable, TripIdx};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::audit::AuditEvent;
use crate::error::ApiError;
use crate::manifest::{REPLAY_MANIFEST_HEADER, StampedManifest, stamp};
use crate::query::{RouteParams, build_query_request, guard_request, parse_hub_walks};
use crate::readiness::{Assessment, ForecastStatus, RtStatus, assess, assess_for_snapshot};
use crate::reload::berlin_date;
use crate::shadow::{ShadowJob, prune_candidates_pre_mc};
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
    /// Legacy SPA fields (`HealthResponse`).
    status: &'static str,
    default_date: String,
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
    let status = if a.ready { "ok" } else { "degraded" };
    let stations = timetable.clusters;
    let trips = timetable.trips;
    let live_source = if a.rt.matched_trips > 0 {
        "live:gtfs-rt"
    } else {
        "none"
    };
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
            generations: a.generations,
            forecast: a.forecast,
            rt: a.rt,
            timetable,
            status,
            default_date,
            stations,
            trips,
            connections: 0,
            model_events: 0,
            live,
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
    let limit = params.limit.unwrap_or(12).clamp(1, 50);
    let suggestions = match state.world.station_index() {
        Some(idx) => idx.search(&params.q, limit),
        None => {
            let tt = state
                .world
                .timetable()
                .ok_or_else(|| ApiError::Unavailable("timetable not loaded".to_string()))?;
            search_hubs(&tt, &params.q, limit)
        }
    };
    let hits: Vec<StationResponseItem> = suggestions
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

fn format_train_label(raw_short: &str, train_cat: &str) -> String {
    let raw = raw_short.trim();
    let cat = train_cat.trim();
    if !raw.is_empty() && !cat.is_empty() && raw.bytes().all(|b| b.is_ascii_digit()) {
        let trimmed = raw.trim_start_matches('0');
        let num = if trimmed.is_empty() { "0" } else { trimmed };
        format!("{cat} {num}")
    } else {
        raw.to_string()
    }
}

fn resolve_route_short(
    is_long_distance: bool,
    line_short: &str,
    trip_short: &str,
    train_cat: &str,
) -> String {
    let raw = if !is_long_distance && !line_short.is_empty() {
        line_short
    } else if !trip_short.is_empty() {
        trip_short
    } else {
        line_short
    };
    format_train_label(raw, train_cat)
}

fn clean_platform_label(raw: Option<&str>) -> Option<String> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    // DELFI occasionally emits raw IFOPT identifiers (e.g. "de:07334:35001:4:2")
    // in platform_code; suppress them so the UI never displays "Gl. de:...".
    if s.len() >= 3
        && s.get(0..3).is_some_and(|p| p.eq_ignore_ascii_case("de:"))
        && s.matches(':').count() >= 2
    {
        return None;
    }
    Some(s.to_string())
}

fn generic_hauptbahnhof_level_suffix(name: &str) -> Option<&'static str> {
    let trimmed = name.trim();
    if trimmed.eq_ignore_ascii_case("Hauptbahnhof") {
        Some("")
    } else if trimmed.eq_ignore_ascii_case("Hauptbahnhof (tief)") {
        Some(" (tief)")
    } else if trimmed.eq_ignore_ascii_case("Hauptbahnhof (oben)") {
        Some(" (oben)")
    } else {
        None
    }
}

fn is_bare_generic_stop_name(name: &str) -> bool {
    generic_hauptbahnhof_level_suffix(name).is_some()
}

fn resolve_display_stop_name(
    tt: &Timetable,
    stop_idx: Option<rtr_timetable::StopIdx>,
    raw_name: &str,
) -> String {
    let Some(suffix) = generic_hauptbahnhof_level_suffix(raw_name) else {
        return raw_name.to_string();
    };
    let Some(cluster_name) = stop_idx
        .and_then(|s| tt.cluster_of(s))
        .and_then(|c| tt.cluster(c))
        .map(|c| c.name.trim())
        .filter(|cn| !cn.is_empty() && !is_bare_generic_stop_name(cn))
    else {
        return raw_name.to_string();
    };
    if suffix.is_empty() {
        cluster_name.to_string()
    } else {
        let lower_cluster = cluster_name.to_ascii_lowercase();
        let needle = suffix.trim().to_ascii_lowercase();
        let word = needle.trim_matches(|c| c == '(' || c == ')');
        if lower_cluster.contains(&needle)
            || lower_cluster
                .split(|c: char| !c.is_alphanumeric())
                .any(|tok| tok == word)
        {
            cluster_name.to_string()
        } else {
            format!("{cluster_name}{suffix}")
        }
    }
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
    let (trip_idx, juid) = find_trip(
        tt,
        &snapshot.trip_juids,
        &snapshot.trips_by_juid,
        trip_id_raw,
        juid_raw,
        parsed_date,
    )
    .ok_or_else(|| {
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
        let track = clean_platform_label(snapshot.overlay.live_track_at(trip_idx, pos_u32))
            .or_else(|| clean_platform_label(stop.platform_code.as_deref()));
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
    let route_short = resolve_route_short(is_ld, line_short, &trip.short_name, &train_cat);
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

    let mut rows: Vec<BottleneckRow> = aggs
        .into_iter()
        .enumerate()
        .filter(|(_, a)| a.n_events >= min_events)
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
    Ok(([(header::CACHE_CONTROL, "no-store")], Json(rows)).into_response())
}

const DELAY_BIN_UPPER: [i32; 15] = [0, 1, 2, 4, 6, 9, 13, 18, 25, 35, 50, 70, 95, 130, 10_000];
const DELAY_BIN_LABELS: [&str; 15] = [
    "≤0m", "1m", "2m", "3-4m", "5-6m", "7-9m", "10-13m", "14-18m", "19-25m", "26-35m", "36-50m",
    "51-70m", "71-95m", "96-130m", ">130m",
];

fn finite_opt(v: Option<f64>) -> Option<f64> {
    v.filter(|x| x.is_finite())
}

fn origin_date_and_anchor(
    tt: &Timetable,
    origin: &ClusterId,
    ref_epoch_sec: i64,
) -> Result<(String, i64), ApiError> {
    use chrono::TimeZone;
    let tz = tt
        .cluster_idx(origin)
        .and_then(|c| tt.cluster(c))
        .and_then(|c| tt.stop_tz(c.anchor))
        .and_then(|id| parse_tz(id).ok())
        .unwrap_or(chrono_tz::UTC);
    let date = chrono::DateTime::from_timestamp(ref_epoch_sec, 0)
        .map(|dt| tz.from_utc_datetime(&dt.naive_utc()).date_naive())
        .or_else(|| berlin_date(EpochSec::new(ref_epoch_sec)))
        .ok_or_else(|| {
            ApiError::Internal(format!(
                "reference epoch {ref_epoch_sec} out of range for date resolution"
            ))
        })?;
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
    is_telemetry_missing: bool,
    expected_dep_delay_min: Option<f64>,
    expected_arr_delay_min: Option<f64>,
    arr_delay_pmf: Vec<f32>,
    to_bottleneck_added_delay: f64,
    to_station_rho: f64,
    is_bottleneck_hub: bool,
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
    expected_added_delay_min: f64,
    trigger_prob: f64,
    joint_prob: f64,
    min_trigger_delay_min: i64,
    max_trigger_delay_min: i64,
    catch_prob: f64,
    expected_trigger_arr_min: f64,
    missed_route_short: String,
    missed_dep_min: i64,
    walk_min: i64,
    fallback_legs: Vec<FallbackLegApiView>,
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
    score: Option<f64>,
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
    rng_record: &'a rtr_routing::RngSeedRecord,
    itineraries: Vec<ItineraryApiView>,
    best_tradeoff_id: &'a Option<String>,
    best_reliable_id: &'a Option<String>,
    best_mean_id: &'a Option<String>,
    best_cvar90_id: &'a Option<String>,
    best_p90_id: &'a Option<String>,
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
    delay_bin_upper: &'static [i32],
    delay_bin_labels: &'static [&'static str],
    live: LiveOverlayBody,
}

fn pmf_prob_in_range(pmf15: &[f32], min_d_min: i64, max_d_min: i64) -> f64 {
    if pmf15.len() < DELAY_BIN_UPPER.len() || max_d_min < min_d_min {
        return 0.0;
    }
    let total: f64 = pmf15
        .iter()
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
    let mut mass = 0.0f64;
    for (i, &upper_i32) in DELAY_BIN_UPPER.iter().enumerate() {
        let Some(&raw_p) = pmf15.get(i) else {
            continue;
        };
        if !raw_p.is_finite() || raw_p <= 0.0 {
            continue;
        }
        let p = f64::from(raw_p) / total;
        let hi = i64::from(upper_i32);
        let frac = if i == 0 {
            if min_d_min <= 0 && max_d_min >= 0 {
                1.0
            } else {
                0.0
            }
        } else if i + 1 == DELAY_BIN_UPPER.len() {
            if min_d_min <= 131 && max_d_min >= 131 {
                1.0
            } else {
                0.0
            }
        } else {
            let prev_hi = DELAY_BIN_UPPER.get(i - 1).copied().map_or(0, i64::from);
            let lo = prev_hi + 1;
            let ov_lo = lo.max(min_d_min);
            let ov_hi = hi.min(max_d_min);
            if ov_hi >= ov_lo {
                let width = (hi - lo + 1).max(1) as f64;
                ((ov_hi - ov_lo + 1) as f64 / width).clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        mass += p * frac;
    }
    mass.clamp(0.0, 1.0)
}

fn lookup_leg_tracks_and_upstream(
    tt: &Timetable,
    overlay: &RtOverlay,
    trip_idx: TripIdx,
    board_seq: u32,
    alight_seq: u32,
    need_upstream: bool,
) -> (Option<String>, Option<String>, Option<f64>, Option<String>) {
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
    let track_at = |pos_opt: Option<usize>| -> Option<String> {
        let pos = pos_opt?;
        let stop_idx = *stops.get(pos)?;
        let stop = tt.stop(stop_idx)?;
        let pos_u32 = u32::try_from(pos).ok()?;
        clean_platform_label(overlay.live_track_at(trip_idx, pos_u32))
            .or_else(|| clean_platform_label(stop.platform_code.as_deref()))
    };
    let dep_track = track_at(board_pos);
    let arr_track = track_at(alight_pos);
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
    (dep_track, arr_track, upstream_delay_min, upstream_station)
}

fn trip_id_string(tt: &Timetable, it: &ResilientItinerary, li: usize, trip_idx: u32) -> String {
    tt.trip(TripIdx(trip_idx))
        .map(|t| t.id.to_string())
        .or_else(|| it.transit_keys.get(li).map(|k| k.journey_uid().to_string()))
        .unwrap_or_else(|| trip_idx.to_string())
}

fn build_fallback_legs(
    tt: &Timetable,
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
            FallbackLegApiView {
                trip_id: trip_id_string(tt, alt, li, lg.trip_idx),
                from_id: lg.from_stop.clone(),
                to_id: lg.to_stop.clone(),
                route_short: format_train_label(&lg.line_name, &lg.service_class),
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

fn it_expected_final_arr_min(it: &ResilientItinerary, day_anchor: i64) -> f64 {
    if it.metrics.has_forecast
        && let Some(dur) = finite_opt(it.metrics.expected_duration_min)
    {
        return (it.dep_sched.get() - day_anchor) as f64 / 60.0 + dur;
    }
    let arr_eff = it.arr_rt.map_or(it.arr_sched.get(), RtEpoch::get);
    (arr_eff - day_anchor) as f64 / 60.0
}

/// `(sched_dep_utc, trip_idx, itin_idx, leg_idx)`.
type ClusterLegIndex = HashMap<rtr_timetable::ClusterIdx, Vec<(i64, u32, usize, usize)>>;

#[allow(clippy::too_many_arguments)]
fn build_transfer_fallbacks(
    tt: &Timetable,
    route: &RouteResponse,
    cluster_index: &ClusterLegIndex,
    it: &ResilientItinerary,
    prev: &rtr_routing::LegSummary,
    next: &rtr_routing::LegSummary,
    prev_pmf15: &[f32],
    prev_has_fc: bool,
    min_transfer_min: i64,
    max_catch_delay_min: i64,
    day_anchor: i64,
) -> Vec<FallbackOptionApiView> {
    let transfer_cluster = tt
        .cluster_of(rtr_timetable::StopIdx(next.board_stop_idx))
        .or_else(|| tt.cluster_of(rtr_timetable::StopIdx(prev.alight_stop_idx)));
    let Some(t_cluster) = transfer_cluster else {
        return Vec::new();
    };
    let Some(sorted_legs) = cluster_index.get(&t_cluster) else {
        return Vec::new();
    };
    let start = sorted_legs.partition_point(|&(dep, _, _, _)| dep <= next.sched_dep.get());
    let mut best_by_trip: HashMap<u32, (usize, &ResilientItinerary)> = HashMap::new();
    for &(_, trip_idx, alt_idx, li) in sorted_legs.iter().skip(start) {
        if trip_idx == next.trip_idx {
            continue;
        }
        let Some(alt) = route.itineraries.get(alt_idx) else {
            continue;
        };
        if alt.id == it.id {
            continue;
        }
        match best_by_trip.get_mut(&trip_idx) {
            Some(existing) => {
                if alt.arr_sched < existing.1.arr_sched {
                    *existing = (li, alt);
                }
            }
            None => {
                best_by_trip.insert(trip_idx, (li, alt));
            }
        }
    }
    let mut cands: Vec<(i64, i64, usize, &ResilientItinerary)> = best_by_trip
        .into_values()
        .filter_map(|(li, alt)| {
            let al = alt.legs.get(li)?;
            Some((al.sched_dep.get(), alt.arr_sched.get(), li, alt))
        })
        .collect();
    cands.sort_by_key(|&(dep, arr, _, _)| (dep, arr));
    cands.truncate(3);

    let prev_sched_arr_min = (prev.sched_arr.get() - day_anchor).div_euclid(60);
    let next_sched_dep_min = (next.sched_dep.get() - day_anchor).div_euclid(60);
    let next_eff_dep_min =
        (next.rt_dep.map_or(next.sched_dep.get(), RtEpoch::get) - day_anchor) as f64 / 60.0;
    let missed_route_short = format_train_label(&next.line_name, &next.service_class);
    let base_exp_final_arr = it_expected_final_arr_min(it, day_anchor);

    let mut out = Vec::with_capacity(cands.len());
    let mut cursor_min = (max_catch_delay_min + 1).max(0);
    for (fi, (_, _, li, alt)) in cands.iter().enumerate() {
        let Some(al) = alt.legs.get(*li) else {
            continue;
        };
        let is_last = fi + 1 == cands.len();
        let al_dep_min = (al.sched_dep.get() - day_anchor).div_euclid(60);
        let al_eff_dep_min =
            (al.rt_dep.map_or(al.sched_dep.get(), RtEpoch::get) - day_anchor) as f64 / 60.0;
        let max_trigger_delay_min = if is_last {
            999.max(cursor_min)
        } else {
            let reach = (al_eff_dep_min.floor() as i64) - min_transfer_min - prev_sched_arr_min;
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
        let catch_prob = if alt.legs.len().saturating_sub(*li) <= 1 {
            1.0
        } else if alt.metrics.has_forecast && !alt.metrics.transfer_catch_probs.is_empty() {
            alt.metrics
                .transfer_catch_probs
                .iter()
                .skip(*li)
                .fold(1.0f64, |acc, &p| acc * p.clamp(0.0, 1.0))
        } else {
            1.0
        };
        let exp_final_arr = it_expected_final_arr_min(alt, day_anchor);
        out.push(FallbackOptionApiView {
            trigger_label,
            next_trip_id: trip_id_string(tt, alt, *li, al.trip_idx),
            next_route_short: format_train_label(&al.line_name, &al.service_class),
            next_dep_min: al_dep_min,
            next_live_dep_delay_min: al.dep_delay_sec.map(|s| f64::from(s) / 60.0),
            next_eff_dep_min: al_eff_dep_min,
            wait_added_min: (al_eff_dep_min - next_eff_dep_min).max(0.0),
            scheduled_final_arr_min: (alt.arr_sched.get() - day_anchor).div_euclid(60),
            expected_final_arr_min: exp_final_arr,
            expected_added_delay_min: (exp_final_arr - base_exp_final_arr).max(0.0),
            trigger_prob,
            joint_prob: trigger_prob,
            min_trigger_delay_min: cursor_min,
            max_trigger_delay_min,
            catch_prob,
            expected_trigger_arr_min: (prev_sched_arr_min + cursor_min) as f64,
            missed_route_short: missed_route_short.clone(),
            missed_dep_min: next_sched_dep_min,
            walk_min: min_transfer_min,
            fallback_legs: build_fallback_legs(tt, alt, *li, day_anchor),
        });
        cursor_min = max_trigger_delay_min.saturating_add(1);
    }
    out
}

fn build_origin_cancel_fallbacks(
    tt: &Timetable,
    route: &RouteResponse,
    it: &ResilientItinerary,
    day_anchor: i64,
) -> Vec<FallbackOptionApiView> {
    let Some(first) = it.legs.first() else {
        return Vec::new();
    };
    let mut best_by_trip: HashMap<u32, &ResilientItinerary> = HashMap::new();
    for alt in &route.itineraries {
        if alt.id == it.id || alt.legs.iter().any(|l| l.rt_state.is_unavailable()) {
            continue;
        }
        let Some(alt_first) = alt.legs.first() else {
            continue;
        };
        if alt_first.trip_idx == first.trip_idx || alt.dep_sched <= it.dep_sched {
            continue;
        }
        match best_by_trip.get_mut(&alt_first.trip_idx) {
            Some(existing) => {
                if alt.arr_sched < existing.arr_sched {
                    *existing = alt;
                }
            }
            None => {
                best_by_trip.insert(alt_first.trip_idx, alt);
            }
        }
    }
    let mut cands: Vec<&ResilientItinerary> = best_by_trip.into_values().collect();
    cands.sort_by_key(|alt| (alt.dep_sched.get(), alt.arr_sched.get()));
    cands.truncate(3);

    let first_eff_dep_min =
        (first.rt_dep.map_or(first.sched_dep.get(), RtEpoch::get) - day_anchor) as f64 / 60.0;
    let first_sched_dep_min = (first.sched_dep.get() - day_anchor).div_euclid(60);
    let missed_route_short = format_train_label(&first.line_name, &first.service_class);
    let base_exp_final_arr = it_expected_final_arr_min(it, day_anchor);
    let p_cancel = if first.has_forecast {
        finite_opt(first.p_cancel).unwrap_or(0.0).clamp(0.0, 1.0)
    } else {
        0.0
    };

    cands
        .into_iter()
        .filter_map(|alt| {
            let af = alt.legs.first()?;
            let af_dep_min = (af.sched_dep.get() - day_anchor).div_euclid(60);
            let af_eff_dep_min =
                (af.rt_dep.map_or(af.sched_dep.get(), RtEpoch::get) - day_anchor) as f64 / 60.0;
            let exp_final_arr = it_expected_final_arr_min(alt, day_anchor);
            let catch_prob = if alt.metrics.has_forecast {
                finite_opt(alt.metrics.prob_no_missed_transfer).unwrap_or(1.0)
            } else {
                1.0
            };
            Some(FallbackOptionApiView {
                trigger_label: format!("If {missed_route_short} canceled"),
                next_trip_id: trip_id_string(tt, alt, 0, af.trip_idx),
                next_route_short: format_train_label(&af.line_name, &af.service_class),
                next_dep_min: af_dep_min,
                next_live_dep_delay_min: af.dep_delay_sec.map(|s| f64::from(s) / 60.0),
                next_eff_dep_min: af_eff_dep_min,
                wait_added_min: (af_eff_dep_min - first_eff_dep_min).max(0.0),
                scheduled_final_arr_min: (alt.arr_sched.get() - day_anchor).div_euclid(60),
                expected_final_arr_min: exp_final_arr,
                expected_added_delay_min: (exp_final_arr - base_exp_final_arr).max(0.0),
                trigger_prob: p_cancel,
                joint_prob: p_cancel,
                min_trigger_delay_min: 0,
                max_trigger_delay_min: 0,
                catch_prob,
                expected_trigger_arr_min: first_sched_dep_min as f64,
                missed_route_short: missed_route_short.clone(),
                missed_dep_min: first_sched_dep_min,
                walk_min: 0,
                fallback_legs: build_fallback_legs(tt, alt, 0, day_anchor),
            })
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn build_itinerary_views(
    tt: &Timetable,
    overlay: &RtOverlay,
    forecast: &dyn ForecastSource,
    hub_transfers: Option<&CompiledHubTransfers>,
    route: &RouteResponse,
    keep_id: Option<&str>,
    day_anchor: i64,
    fastest_exp_dur: Option<f64>,
) -> Vec<ItineraryApiView> {
    // Pre-index non-canceled legs by boarding cluster sorted by sched_dep so
    // fallback lookups run in O(log N) instead of O(I^2 * L^2).
    let mut cluster_index: ClusterLegIndex = HashMap::new();
    for (alt_idx, alt) in route.itineraries.iter().enumerate() {
        if alt.legs.iter().any(|l| l.rt_state.is_unavailable()) {
            continue;
        }
        for (li, al) in alt.legs.iter().enumerate() {
            if let Some(cl) = tt.cluster_of(rtr_timetable::StopIdx(al.board_stop_idx)) {
                cluster_index.entry(cl).or_default().push((
                    al.sched_dep.get(),
                    al.trip_idx,
                    alt_idx,
                    li,
                ));
            }
        }
    }
    for list in cluster_index.values_mut() {
        list.sort_unstable_by_key(|&(dep, _, alt_idx, li)| (dep, alt_idx, li));
    }

    route
        .itineraries
        .iter()
        .filter(|it| keep_id.is_none_or(|k| it.id == k))
        .map(|it| {
            let dep_min_local = (it.dep_sched.get() - day_anchor).div_euclid(60);
            let arr_min_local = (it.arr_sched.get() - day_anchor).div_euclid(60);
            let dep_min_local_f64 = (it.dep_sched.get() - day_anchor) as f64 / 60.0;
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

            let leg_pmfs: Vec<Vec<f32>> = it
                .legs
                .iter()
                .enumerate()
                .map(|(li, l)| {
                    if !l.has_forecast {
                        return Vec::new();
                    }
                    it.transit_keys
                        .get(li)
                        .and_then(|k| forecast.event_forecast(k.journey_uid(), l.alight_seq))
                        .map(|fc| fc.pmf15.to_vec())
                        .unwrap_or_default()
                })
                .collect();

            let mut scheduled_wait_min = 0.0f64;
            let mut transfer_nodes = Vec::with_capacity(it.legs.len().saturating_sub(1));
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
                        _ => None,
                    }
                };
                let max_catch_delay_min = (effective_buffer_min.unwrap_or(scheduled_buffer_min)
                    - min_transfer_min)
                    .max(0);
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
                let prev_pmf = leg_pmfs.get(ti).map(Vec::as_slice).unwrap_or(&[]);
                let fallbacks = build_transfer_fallbacks(
                    tt,
                    route,
                    &cluster_index,
                    it,
                    prev,
                    next,
                    prev_pmf,
                    prev.has_forecast,
                    min_transfer_min,
                    max_catch_delay_min,
                    day_anchor,
                );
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
                    min_transfer_min,
                    default_walk_min,
                    floor_walk_min,
                    max_catch_delay_min,
                    catch_prob,
                    is_user_override,
                    override_key,
                    fallbacks,
                });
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
                    let (dep_track, arr_track, live_upstream_delay_min, live_upstream_station) =
                        lookup_leg_tracks_and_upstream(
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
                    LegApiView {
                        trip_idx: l.trip_idx,
                        line_name: l.line_name.clone(),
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
                        rt_state: l.rt_state,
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
                        route_short: format_train_label(&l.line_name, &l.service_class),
                        train_cat: l.service_class.clone(),
                        from_id: l.from_stop.clone(),
                        to_id: l.to_stop.clone(),
                        terminus_name,
                        dep_track,
                        arr_track,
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
                        is_telemetry_missing,
                        expected_dep_delay_min: live_dep_delay_min,
                        expected_arr_delay_min,
                        arr_delay_pmf,
                        to_bottleneck_added_delay: 0.0,
                        to_station_rho: 0.0,
                        is_bottleneck_hub: false,
                    }
                })
                .collect();

            let origin_cancel_fallbacks = build_origin_cancel_fallbacks(tt, route, it, day_anchor);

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
                prob_arrive_by_deadline: None,
                is_pareto_optimal: false,
                is_fsd_dominated: false,
                fsd_dominated_by: None,
                arrival_peaks: Vec::new(),
            };

            let is_canceled = it.legs.iter().any(|l| l.rt_state.is_unavailable());
            let canceled_reason = is_canceled.then_some("Canceled or skipped in live feed");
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
                has_delayed_earlier_catch: false,
                effective_dep_min,
                effective_arr_min,
                effective_duration_min,
                transfer_nodes,
                origin_cancel_fallbacks,
                bottleneck_warnings: Vec::new(),
                is_canceled,
                canceled_reason,
                score: entropic_score_min,
            }
        })
        .collect()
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
        execute_route(&state, snapshot, req, Vec::new()).await
    }
    .await;
    finish(&state, outcome)
}

/// `GET /api/route?from=&to=&...` — adapter mapped into [`QueryRequest`].
pub async fn route_get(State(state): Shared, Query(params): Query<RouteParams>) -> Response {
    let outcome = async {
        let snapshot = snapshot_or_err(&state)?;
        let req = build_query_request(&snapshot.timetable, &params, state.now())?;
        let hub_walks = parse_hub_walks(params.hub_walks.as_deref())?;
        execute_route(&state, snapshot, req, hub_walks).await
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

async fn execute_route(
    state: &Arc<AppState>,
    snapshot: WorldSnapshot,
    req: QueryRequest,
    requested_hub_walks: Vec<(String, u32)>,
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

    // Per-request overlay of user transfer-walk overrides (`hub_walks`) resolved onto
    // clusters; empty for the common case. Never stored on shared state.
    let user_walks = Arc::new(UserHubWalks::resolve(
        &snapshot.timetable,
        snapshot.hub_transfers.as_deref(),
        &requested_hub_walks,
    ));
    let has_user_walks = !user_walks.is_empty();
    let job_user_walks = Arc::clone(&user_walks);

    let job_state = Arc::clone(state);
    let job_snapshot = snapshot.clone();
    let job_req = req.clone();
    let (route, phase_timings) = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let t_corr = Instant::now();
        let view = TimetableRtView::new_cached(
            &job_snapshot.timetable,
            &job_snapshot.overlay,
            &job_snapshot.coupling_index,
            &job_snapshot.extra_routes,
            &job_snapshot.route_max_pos_delay,
            &job_snapshot.route_max_neg_delay,
        )
        .with_hub_transfers(job_snapshot.hub_transfers.as_deref())
        .with_user_hub_walks(has_user_walks.then_some(&*job_user_walks))
        .with_trip_juids(Some(&job_snapshot.trip_juids));
        let dest_key = job_req.destination.canonical_key();
        let corridor = if job_state.routing_config.raptor.enable_corridor_pruning {
            // Requests WITH user walk overrides bypass `CorridorCache` entirely (neither read
            // nor written): the cache key is `(destination, mode)` and a bound built with
            // override-aware footpaths must never be served to override-free requests.
            let cached = if has_user_walks {
                None
            } else {
                job_snapshot.corridor_cache.get(&dest_key, job_req.mode)
            };
            if let Some(cached) = cached {
                Some(cached)
            } else {
                let built = match job_snapshot.static_corridors.for_mode(job_req.mode) {
                    Some(static_g) => Arc::new(compute_backward_corridor_bound_with_static(
                        &view,
                        &static_g,
                        &job_req.destination,
                        job_state.routing_config.raptor.corridor_config,
                    )),
                    None => Arc::new(compute_backward_corridor_bound(
                        &view,
                        &job_req.destination,
                        job_req.mode,
                        job_state.routing_config.raptor.corridor_config,
                    )),
                };
                if !has_user_walks {
                    job_snapshot
                        .corridor_cache
                        .insert(dest_key, job_req.mode, Arc::clone(&built));
                }
                Some(built)
            }
        } else {
            None
        };
        struct PhaseTimings {
            corridor_ms: f64,
            discover_ms: f64,
            prune_ms: f64,
            mc_ms: f64,
            n_raw: usize,
            n_pruned: usize,
        }
        let corridor_ms = t_corr.elapsed().as_secs_f64() * 1e3;
        let routing_cfg = Arc::clone(&job_state.routing_config);
        let forecast = Arc::clone(&job_snapshot.forecast);
        job_state
            .pool
            .install(|| -> Result<(RouteResponse, PhaseTimings), ApiError> {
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
                prune_candidates_pre_mc(&mut cands);
                let prune_ms = t_prune.elapsed().as_secs_f64() * 1e3;
                let n_pruned = cands.len();
                let t_mc = Instant::now();
                let resp = score_candidates(cands, &*forecast, &job_req, now, &routing_cfg);
                let mc_ms = t_mc.elapsed().as_secs_f64() * 1e3;
                Ok((
                    resp,
                    PhaseTimings {
                        corridor_ms,
                        discover_ms,
                        prune_ms,
                        mc_ms,
                        n_raw,
                        n_pruned,
                    },
                ))
            })
    })
    .await
    .map_err(|e| ApiError::Internal(format!("routing task failed: {e}")))??;

    // Shadow challenger sees the same pre-MC pruned candidate cap and snapshot,
    // and is skipped when the route gate is saturated so it never contends with
    // live traffic.
    let champion_response = Arc::new(route);
    if has_user_walks {
        // The shadow challenger replays default-policy routing against the shared corridor
        // cache; per-request user overrides are not comparable, so skip (not "busy").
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
    let (date, day_anchor) =
        origin_date_and_anchor(&snapshot.timetable, &req.origin, req.min_dep.get())?;
    let live_source = if a.rt.matched_trips > 0 {
        "live:gtfs-rt"
    } else {
        "none"
    };
    let live = build_live_overlay(&a, snapshot.cancelled_trips, date.clone(), live_source);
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
        .map(|c| c.name.clone())
        .unwrap_or_else(|| route.origin.clone());
    let dest_name = snapshot
        .timetable
        .cluster_idx(&req.destination)
        .and_then(|c| snapshot.timetable.cluster(c))
        .map(|c| c.name.clone())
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
    let target_duration_bound_min = fastest_expected_duration_min.map(|d| d + 20.0);
    let mut itineraries = build_itinerary_views(
        &snapshot.timetable,
        &snapshot.overlay,
        &*snapshot.forecast,
        snapshot.hub_transfers.as_deref(),
        &route,
        keep_id.as_deref(),
        day_anchor,
        fastest_expected_duration_min,
    );
    // Keep public /api/route payloads fast and focused: drop extreme detours
    // (> 2.5x fastest + 45 min) and cap to MAX_API_ITINERARIES (40) while always
    // retaining every `best_*` winner.
    const MAX_API_ITINERARIES: usize = 40;
    if req.include_alternatives && itineraries.len() > MAX_API_ITINERARIES {
        let min_dur = itineraries
            .iter()
            .filter(|i| !i.is_canceled)
            .map(|i| i.scheduled_duration_min)
            .min_by(f64::total_cmp)
            .unwrap_or(0.0);
        let max_detour = min_dur * 2.5 + 45.0;
        let is_winner = |id: &str| {
            route.best_tradeoff_id.as_deref() == Some(id)
                || route.best_reliable_id.as_deref() == Some(id)
                || route.best_mean_id.as_deref() == Some(id)
                || route.best_cvar90_id.as_deref() == Some(id)
                || route.best_p90_id.as_deref() == Some(id)
        };
        let mut kept: Vec<ItineraryApiView> = itineraries
            .into_iter()
            .filter(|i| is_winner(&i.id) || i.scheduled_duration_min <= max_detour)
            .collect();
        kept.sort_by(|a, b| {
            let aw = is_winner(&a.id);
            let bw = is_winner(&b.id);
            bw.cmp(&aw)
                .then_with(|| a.scheduled_arr_min.cmp(&b.scheduled_arr_min))
                .then_with(|| a.transfers.cmp(&b.transfers))
                .then_with(|| {
                    a.scheduled_duration_min
                        .total_cmp(&b.scheduled_duration_min)
                })
                .then_with(|| a.id.cmp(&b.id))
        });
        kept.truncate(MAX_API_ITINERARIES);
        kept.sort_by(|a, b| {
            a.scheduled_dep_min
                .cmp(&b.scheduled_dep_min)
                .then_with(|| a.scheduled_arr_min.cmp(&b.scheduled_arr_min))
                .then_with(|| a.id.cmp(&b.id))
        });
        itineraries = kept;
    }
    let miss_penalty_min = state
        .routing_config
        .miss_penalty_min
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
        rng_record: &route.rng_record,
        itineraries,
        best_tradeoff_id: &route.best_tradeoff_id,
        best_reliable_id: &route.best_reliable_id,
        best_mean_id: &route.best_mean_id,
        best_cvar90_id: &route.best_cvar90_id,
        best_p90_id: &route.best_p90_id,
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
        deadline_min: None,
        fastest_expected_duration_min,
        target_duration_bound_min,
        subgraph_trips: snapshot.timetable.n_trips(),
        subgraph_connections: 0,
        query_ms,
        delay_bin_upper: &DELAY_BIN_UPPER,
        delay_bin_labels: &DELAY_BIN_LABELS,
        live,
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

    let total_ms = started.elapsed().as_secs_f64() * 1e3;
    let server_timing = format!(
        "corridor;dur={:.2}, discover;dur={:.2}, prune;dur={:.2};desc=\"{}->{}\", mc;dur={:.2}, total;dur={:.2}",
        phase_timings.corridor_ms,
        phase_timings.discover_ms,
        phase_timings.prune_ms,
        phase_timings.n_raw,
        phase_timings.n_pruned,
        phase_timings.mc_ms,
        total_ms,
    );
    let mut resp = (StatusCode::OK, Json(&body)).into_response();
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
    use rtr_timetable::{LocationKind, RawStop, TimetableBuilder, TransferPolicy};

    #[test]
    fn format_train_label_handles_delfi_digits_and_named_routes() {
        assert_eq!(format_train_label("000695", "ICE"), "ICE 695");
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
        // Normal named stop stays untouched
        mk(&mut b, "koeln_1", "Köln Hbf", None, 50.9429);

        let tt = b.build().unwrap();
        let s_surf = tt.stop_idx_str("de:08111:6115").unwrap();
        let s_tief = tt.stop_idx_str("de:08111:6118").unwrap();
        let s_oben = tt.stop_idx_str("de:08111:6119").unwrap();
        let generic_stop = tt.stop_idx_str("gen_1").unwrap();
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
        pmf[0] = 0.25; // <=0m
        pmf[3] = 0.35; // 3-4m
        pmf[6] = 0.25; // 10-13m
        pmf[14] = 0.15; // >130m
        assert!((pmf_prob_in_range(&pmf, -10, -5)).abs() < 1e-6);
        assert!((pmf_prob_in_range(&pmf, 0, 0) - 0.25).abs() < 1e-6);
        assert!((pmf_prob_in_range(&pmf, 3, 4) - 0.35).abs() < 1e-6);
        assert!((pmf_prob_in_range(&pmf, 10, 999) - 0.40).abs() < 1e-6);
        assert!((pmf_prob_in_range(&pmf, 141, 200)).abs() < 1e-6);
        assert!((pmf_prob_in_range(&pmf, 201, 999)).abs() < 1e-6);
        assert!((pmf_prob_in_range(&pmf, 10, 140) - 0.40).abs() < 1e-6);
        assert!((pmf_prob_in_range(&pmf, 0, 999) - 1.0).abs() < 1e-6);
    }
}
