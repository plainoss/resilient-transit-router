//! Nearby station discovery (`GET /api/stations/nearby`) and bounded
//! station departure board (`GET /api/departures`) for mobile GPS workflows.
//!
//! Privacy & licensing:
//! - Never log or persist caller `lat`/`lon` coordinates (not even in error messages).
//! - Reads only the served `Timetable` + `RtOverlay` snapshot; never writes to
//!   WAL, archive, or ML state.

use std::collections::HashMap;

use axum::Json;
use axum::extract::{Query, State};
use axum::http::header;
use axum::response::{IntoResponse, Response};
use rtr_timetable::station_search::resolve_query_stops;
use rtr_timetable::{StopIdx, TripIdx, haversine_m};
use serde::Serialize;

use super::display_names::{
    clean_platform_label, effective_train_label, resolve_display_stop_name,
};
use super::{Shared, snapshot_or_err};
use crate::error::ApiError;
use crate::world::Generations;

#[derive(Serialize)]
struct NearbyStationItem {
    id: String,
    anchor_stop_id: String,
    name: String,
    lat: f64,
    lon: f64,
    distance_m: f64,
    departure_count: u32,
}

#[derive(Serialize)]
struct DepartureItem {
    trip_id: String,
    route_short: String,
    train_cat: String,
    terminus_name: String,
    stop_id: String,
    stop_name: String,
    stop_seq: u32,
    dep_sched: i64,
    dep_rt: Option<i64>,
    dep_delay_min: Option<f64>,
    track: Option<String>,
    track_changed: bool,
    live_canceled: bool,
    next_stop_id: Option<String>,
    next_stop_name: Option<String>,
    next_stop_lat: Option<f64>,
    next_stop_lon: Option<f64>,
    next_arr_sched: Option<i64>,
}

#[derive(Serialize)]
struct DeparturesResponse {
    station_id: String,
    station_name: String,
    lat: Option<f64>,
    lon: Option<f64>,
    from_ts: i64,
    window_min: i64,
    generations: Generations,
    departures: Vec<DepartureItem>,
}

fn parse_required_coord(
    raw: Option<&str>,
    name: &str,
    min: f64,
    max: f64,
) -> Result<f64, ApiError> {
    let trimmed = raw
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::BadRequest(format!("missing required parameter `{name}`")))?;
    let val = trimmed.parse::<f64>().map_err(|_| {
        ApiError::BadRequest(format!(
            "invalid `{name}`: expected finite number in {min}..={max}"
        ))
    })?;
    if !val.is_finite() || val < min || val > max {
        return Err(ApiError::BadRequest(format!(
            "invalid `{name}`: expected finite number in {min}..={max}"
        )));
    }
    Ok(val)
}

/// `GET /api/stations/nearby?lat=&lon=&radius_m=&limit=` — returns nearby
/// served hub clusters sorted by straight-line WGS84 distance.
pub async fn stations_nearby(
    State(state): Shared,
    Query(pairs): Query<Vec<(String, String)>>,
) -> Result<Response, ApiError> {
    let mut lat_raw: Option<String> = None;
    let mut lon_raw: Option<String> = None;
    let mut radius_raw: Option<String> = None;
    let mut limit_raw: Option<String> = None;
    for (k, v) in pairs {
        match k.as_str() {
            "lat" => lat_raw = Some(v),
            "lon" => lon_raw = Some(v),
            "radius_m" => radius_raw = Some(v),
            "limit" => limit_raw = Some(v),
            _ => {}
        }
    }

    let lat = parse_required_coord(lat_raw.as_deref(), "lat", -90.0, 90.0)?;
    let lon = parse_required_coord(lon_raw.as_deref(), "lon", -180.0, 180.0)?;

    let radius_m = match radius_raw.as_deref().map(str::trim) {
        None | Some("") => 5_000.0,
        Some(raw) => {
            let val = raw.parse::<f64>().map_err(|_| {
                ApiError::BadRequest(format!(
                    "invalid radius_m {raw:?}: expected a non-negative finite number"
                ))
            })?;
            if !val.is_finite() || val < 0.0 {
                return Err(ApiError::BadRequest(format!(
                    "invalid radius_m {raw:?}: expected a non-negative finite number"
                )));
            }
            val
        }
    }
    .clamp(100.0, 50_000.0);

    let limit = match limit_raw.as_deref().map(str::trim) {
        None | Some("") => 10,
        Some(raw) => raw.parse::<usize>().map_err(|_| {
            ApiError::BadRequest(format!(
                "invalid limit {raw:?}: expected a non-negative integer"
            ))
        })?,
    }
    .clamp(1, 50);

    let snapshot = snapshot_or_err(&state)?;
    let hits = tokio::task::spawn_blocking(move || {
        let tt = &snapshot.timetable;
        let mut hits: Vec<NearbyStationItem> = Vec::new();
        for cl in tt.clusters() {
            if !cl.lat.is_finite() || !cl.lon.is_finite() {
                continue;
            }
            let dist = haversine_m(lat, lon, cl.lat, cl.lon);
            if !dist.is_finite() || dist > radius_m {
                continue;
            }
            let mut departure_count = 0u32;
            for &s in &cl.members {
                for rs in tt.routes_at_stop(s) {
                    if let Some(r) = tt.route(rs.route) {
                        departure_count = departure_count.saturating_add(r.n_trips);
                    }
                }
            }
            if departure_count == 0 {
                continue;
            }
            let anchor_stop_id = tt
                .stop(cl.anchor)
                .map(|s| s.id.to_string())
                .unwrap_or_else(|| cl.id.anchor_id().to_string());
            hits.push(NearbyStationItem {
                id: cl.id.canonical_key(),
                anchor_stop_id,
                name: cl.name.clone(),
                lat: cl.lat,
                lon: cl.lon,
                distance_m: dist,
                departure_count,
            });
        }

        hits.sort_by(|a, b| {
            a.distance_m
                .total_cmp(&b.distance_m)
                .then_with(|| b.departure_count.cmp(&a.departure_count))
                .then_with(|| a.id.cmp(&b.id))
        });
        hits.truncate(limit);
        hits
    })
    .await
    .map_err(|_| ApiError::Internal("nearby stations task failed".to_string()))?;

    Ok(([(header::CACHE_CONTROL, "private, no-cache")], Json(hits)).into_response())
}

struct SelectedDeparture {
    stop_idx: StopIdx,
    pos: usize,
    pos_u32: u32,
    eff_dep: i64,
    dep_sched: i64,
    dep_rt: Option<i64>,
    dep_delay_min: Option<f64>,
    seq: u32,
}

/// `GET /api/departures?station=&from_ts=&window_min=&limit=` — bounded
/// read-only station departure board for Mode B GPS train matching.
pub async fn departures(
    State(state): Shared,
    Query(pairs): Query<Vec<(String, String)>>,
) -> Result<Response, ApiError> {
    let mut station_raw: Option<String> = None;
    let mut id_raw: Option<String> = None;
    let mut from_ts_raw: Option<String> = None;
    let mut window_min_raw: Option<String> = None;
    let mut limit_raw: Option<String> = None;
    for (k, v) in pairs {
        match k.as_str() {
            "station" => station_raw = Some(v),
            "id" => id_raw = Some(v),
            "from_ts" => from_ts_raw = Some(v),
            "window_min" => window_min_raw = Some(v),
            "limit" => limit_raw = Some(v),
            _ => {}
        }
    }

    let station = station_raw
        .as_deref()
        .or(id_raw.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::BadRequest("missing required parameter `station`".to_string()))?;

    let from_ts = match from_ts_raw.as_deref().map(str::trim) {
        None | Some("") => state.now().get(),
        Some(raw) => raw.parse::<i64>().map_err(|_| {
            ApiError::BadRequest(format!(
                "invalid from_ts {raw:?}: expected UTC epoch seconds"
            ))
        })?,
    };

    let window_min = match window_min_raw.as_deref().map(str::trim) {
        None | Some("") => 90,
        Some(raw) => {
            let val = raw.parse::<i64>().map_err(|_| {
                ApiError::BadRequest(format!(
                    "invalid window_min {raw:?}: expected a non-negative integer"
                ))
            })?;
            if val < 0 {
                return Err(ApiError::BadRequest(format!(
                    "invalid window_min {raw:?}: expected a non-negative integer"
                )));
            }
            val
        }
    }
    .clamp(5, 360);

    let limit = match limit_raw.as_deref().map(str::trim) {
        None | Some("") => 30,
        Some(raw) => raw.parse::<usize>().map_err(|_| {
            ApiError::BadRequest(format!(
                "invalid limit {raw:?}: expected a non-negative integer"
            ))
        })?,
    }
    .clamp(1, 100);

    let station = station.to_string();
    let snapshot = snapshot_or_err(&state)?;
    let body = tokio::task::spawn_blocking(move || -> Result<DeparturesResponse, ApiError> {
        let tt = &snapshot.timetable;
        let overlay = &snapshot.overlay;

        let resolved = resolve_query_stops(tt, &station)
            .ok_or_else(|| ApiError::NotFound(format!("unknown station {station:?}")))?;
        let cluster = tt
            .cluster(resolved.cluster)
            .ok_or_else(|| ApiError::NotFound(format!("unknown station {station:?}")))?;

        let window_end_ts = from_ts.saturating_add(window_min.saturating_mul(60));
        let mut by_trip: HashMap<TripIdx, SelectedDeparture> = HashMap::new();

        // Match DeparturesResponse.station_id (the canonical cluster): when the user did not
        // request an explicit level qualifier (e.g. "(tief)"), expand non-anchor child platform
        // stop IDs (like transfer_nodes[].station_id = "79zt") to every served stop in the cluster.
        let target_stops: Vec<rtr_timetable::StopIdx> = if resolved.level_filtered {
            resolved.stops
        } else {
            tt.cluster_served_stops(resolved.cluster).collect()
        };
        for stop_idx in target_stops {
            for (trip_idx, pos_u32) in tt.trips_serving_stop(stop_idx) {
                let pos = pos_u32 as usize;
                let stops = tt.stops_of_trip(trip_idx);
                let stop_times = tt.stop_times_of_trip(trip_idx);
                let Some(st) = stop_times.get(pos) else {
                    continue;
                };
                let Some(next_pos) = pos.checked_add(1) else {
                    continue;
                };
                if !st.pickup || next_pos >= stops.len() {
                    continue;
                }
                let dep_sched = st.dep.get();
                let dep_delay_sec = overlay.dep_delay_sec(trip_idx, pos);
                let dep_rt = dep_delay_sec.map(|d| dep_sched + i64::from(d));
                let dep_delay_min = dep_delay_sec.map(|d| f64::from(d) / 60.0);
                let eff_dep = dep_rt.unwrap_or(dep_sched);
                if eff_dep < from_ts || eff_dep > window_end_ts {
                    continue;
                }
                let candidate = SelectedDeparture {
                    stop_idx,
                    pos,
                    pos_u32,
                    eff_dep,
                    dep_sched,
                    dep_rt,
                    dep_delay_min,
                    seq: st.seq,
                };
                match by_trip.get_mut(&trip_idx) {
                    Some(existing) if existing.pos <= pos => {}
                    Some(existing) => {
                        *existing = candidate;
                    }
                    None => {
                        by_trip.insert(trip_idx, candidate);
                    }
                }
            }
        }

        let mut ranked: Vec<(i64, DepartureItem)> = Vec::with_capacity(by_trip.len());
        for (trip_idx, sel) in by_trip {
            let Some(trip) = tt.trip(trip_idx) else {
                continue;
            };
            let Some(stop) = tt.stop(sel.stop_idx) else {
                continue;
            };
            let stops = tt.stops_of_trip(trip_idx);
            let stop_times = tt.stop_times_of_trip(trip_idx);
            let next_pos = sel.pos.saturating_add(1);
            let next_stop_idx = stops.get(next_pos).copied();
            let next_stop = next_stop_idx.and_then(|sidx| tt.stop(sidx));
            let next_st = stop_times.get(next_pos);

            let line = tt.line(trip.line);
            let is_ld = line.is_some_and(|l| l.is_long_distance);
            let line_short = line.map(|l| l.short_name.as_str()).unwrap_or("");
            let train_cat = line.map(|l| l.service_class.clone()).unwrap_or_default();
            let route_short =
                effective_train_label(tt, Some(overlay), trip_idx, line_short, &train_cat, is_ld);

            let terminus_name = stops
                .last()
                .and_then(|&last_idx| {
                    tt.stop(last_idx)
                        .map(|s| resolve_display_stop_name(tt, Some(last_idx), &s.name))
                })
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| trip.headsign.clone());

            let ev_track_changed = overlay.stop_event(trip_idx, sel.pos).track_changed;
            let track = clean_platform_label(overlay.live_dep_track_at(trip_idx, sel.pos_u32))
                .or_else(|| {
                    (!ev_track_changed)
                        .then(|| clean_platform_label(stop.platform_code.as_deref()))
                        .flatten()
                });
            let track_changed = ev_track_changed && track.is_some();

            let live_canceled = overlay.is_dep_skipped(trip_idx, sel.pos);

            let item = DepartureItem {
                trip_id: trip.id.to_string(),
                route_short,
                train_cat,
                terminus_name,
                stop_id: stop.id.to_string(),
                stop_name: resolve_display_stop_name(tt, Some(sel.stop_idx), &stop.name),
                stop_seq: sel.seq,
                dep_sched: sel.dep_sched,
                dep_rt: sel.dep_rt,
                dep_delay_min: sel.dep_delay_min,
                track,
                track_changed,
                live_canceled,
                next_stop_id: next_stop.map(|s| s.id.to_string()),
                next_stop_name: next_stop_idx.and_then(|sidx| {
                    next_stop.map(|s| resolve_display_stop_name(tt, Some(sidx), &s.name))
                }),
                next_stop_lat: next_stop.and_then(|s| s.lat.is_finite().then_some(s.lat)),
                next_stop_lon: next_stop.and_then(|s| s.lon.is_finite().then_some(s.lon)),
                next_arr_sched: next_st.map(|nst| nst.arr.get()),
            };
            ranked.push((sel.eff_dep, item));
        }

        ranked.sort_by(|(eff_a, a), (eff_b, b)| {
            eff_a
                .cmp(eff_b)
                .then_with(|| a.dep_sched.cmp(&b.dep_sched))
                .then_with(|| a.trip_id.cmp(&b.trip_id))
        });
        ranked.truncate(limit);

        let departures: Vec<DepartureItem> = ranked.into_iter().map(|(_, item)| item).collect();
        Ok(DeparturesResponse {
            station_id: cluster.id.canonical_key(),
            station_name: cluster.name.clone(),
            lat: cluster.lat.is_finite().then_some(cluster.lat),
            lon: cluster.lon.is_finite().then_some(cluster.lon),
            from_ts,
            window_min,
            generations: snapshot.generations,
            departures,
        })
    })
    .await
    .map_err(|_| ApiError::Internal("departures task failed".to_string()))??;

    Ok(([(header::CACHE_CONTROL, "private, no-cache")], Json(body)).into_response())
}
