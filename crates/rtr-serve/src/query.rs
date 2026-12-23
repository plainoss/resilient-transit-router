//! `GET /api/route` query-param adapter mapped into the typed
//! [`rtr_core::QueryRequest`] (plus shared request guards used by `POST`).
//!
//! Query parameters (all strings, parsed here for precise `400`s):
//! `from`, `to` (canonical `e<epoch>:<anchor>` cluster id, stop id, or hub
//! name), `date` (`YYYY-MM-DD`, origin-local), `min_dep` / `max_dep`
//! (`HH:MM` origin-local, `00..=29` hours, or UTC epoch seconds), `mode`
//! (`flex|regional|sparpreis`), `walk_pace`, `max_transfers`, `risk`
//! (`balanced|mean|p90`), `theta`, `alternatives` (`include_alternatives`),
//! `hub_walks` (per-request transfer-walk overrides, see [`parse_hub_walks`]).

use chrono::NaiveDate;
use rtr_core::dto::{
    MAX_DEADLINE_MIN, MAX_MISS_PENALTY_MIN, MAX_ROUTE_LIMIT, MAX_SIM_ADJUSTMENTS, SimAdjustment,
};
use rtr_core::{
    ClusterEpoch, ClusterId, QueryRequest, RiskProfile, SchedEpoch, StopId, TicketMode, TzId,
    WalkPace,
};
use rtr_ingest::{parse_tz, service_day_anchor_utc};
use rtr_timetable::Timetable;
use rtr_timetable::station_search::resolve_query_stops;
use serde::Deserialize;

use rtr_routing::{USER_HUB_WALK_MAX_MINUTES, USER_HUB_WALK_MIN_MINUTES};

use crate::config::{MAX_ROUTE_WINDOW_SEC, MAX_TRANSFERS_CAP};
use crate::error::ApiError;
use crate::reload::berlin_date;

/// Raw `GET /api/route` parameters (accepting legacy SPA query aliases without
/// weakening strict [`QueryRequest`] validation).
#[derive(Debug, Default, Deserialize)]
pub struct RouteParams {
    #[serde(alias = "origin")]
    pub from: Option<String>,
    #[serde(alias = "destination")]
    pub to: Option<String>,
    pub date: Option<String>,
    pub min_dep: Option<String>,
    pub max_dep: Option<String>,
    pub mode: Option<String>,
    pub walk_pace: Option<String>,
    pub max_transfers: Option<String>,
    #[serde(alias = "risk_profile")]
    pub risk: Option<String>,
    pub theta: Option<String>,
    #[serde(alias = "include_alternatives")]
    pub alternatives: Option<String>,
    /// Optional MC missed-transfer penalty in minutes (`0.0..=240.0`).
    pub miss_penalty: Option<String>,
    /// Per-request user transfer-walk overrides: `key=minutes[,key=minutes...]` (see
    /// [`parse_hub_walks`]); keys are the `override_key` of `transfer_nodes`.
    pub hub_walks: Option<String>,
    /// Stateless per-request what-if disruptions: `<trip_id>:<delay_min|cancel>`
    /// (comma-separated or repeated query parameter).
    pub sim: Option<String>,
    /// Optional arrival deadline (`HH:MM` 00..=29 in origin-local time, or UTC epoch seconds).
    pub deadline: Option<String>,
    /// Legacy walk-offset alias (minutes) used when `walk_pace` is omitted.
    pub walk_offset: Option<String>,
    /// Optional itinerary cap (`1..=200`, default `40`).
    pub limit: Option<String>,
}

impl RouteParams {
    /// Builds [`RouteParams`] from raw `(key, value)` query pairs while merging
    /// repeated `sim` and `hub_walks` parameters with commas.
    pub fn from_pairs(pairs: &[(String, String)]) -> Self {
        let mut out = Self::default();
        let mut sim_parts: Vec<&str> = Vec::new();
        let mut hub_parts: Vec<&str> = Vec::new();
        for (k, v) in pairs {
            match k.as_str() {
                "from" | "origin" => out.from = Some(v.clone()),
                "to" | "destination" => out.to = Some(v.clone()),
                "date" => out.date = Some(v.clone()),
                "min_dep" => out.min_dep = Some(v.clone()),
                "max_dep" => out.max_dep = Some(v.clone()),
                "mode" => out.mode = Some(v.clone()),
                "walk_pace" => out.walk_pace = Some(v.clone()),
                "max_transfers" => out.max_transfers = Some(v.clone()),
                "risk" | "risk_profile" => out.risk = Some(v.clone()),
                "theta" => out.theta = Some(v.clone()),
                "alternatives" | "include_alternatives" => out.alternatives = Some(v.clone()),
                "miss_penalty" => out.miss_penalty = Some(v.clone()),
                "hub_walks" => {
                    let t = v.trim();
                    if !t.is_empty() {
                        hub_parts.push(t);
                    }
                }
                "sim" => {
                    let t = v.trim();
                    if !t.is_empty() {
                        sim_parts.push(t);
                    }
                }
                "deadline" => out.deadline = Some(v.clone()),
                "walk_offset" => out.walk_offset = Some(v.clone()),
                "limit" => out.limit = Some(v.clone()),
                _ => {}
            }
        }
        if !hub_parts.is_empty() {
            out.hub_walks = Some(hub_parts.join(","));
        }
        if !sim_parts.is_empty() {
            out.sim = Some(sim_parts.join(","));
        }
        out
    }
}

fn required<'a>(name: &str, value: &'a Option<String>) -> Result<&'a str, ApiError> {
    match value.as_deref().map(str::trim) {
        Some(v) if !v.is_empty() => Ok(v),
        _ => Err(ApiError::BadRequest(format!(
            "missing required parameter `{name}`"
        ))),
    }
}

fn parse_bool(name: &str, raw: &str) -> Result<bool, ApiError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(ApiError::BadRequest(format!(
            "`{name}` must be a boolean (true/false), got {raw:?}"
        ))),
    }
}

/// Resolves a user-facing place string into an existing cluster id.
pub fn resolve_cluster(tt: &Timetable, raw: &str, which: &str) -> Result<ClusterId, ApiError> {
    let raw = raw.trim();
    if let Some((epoch_part, anchor)) = raw.split_once(':') {
        let epoch = epoch_part
            .strip_prefix('e')
            .and_then(|n| n.parse::<u32>().ok());
        if let (Some(epoch), Ok(anchor)) = (epoch, StopId::new(anchor)) {
            let cid = ClusterId::new(ClusterEpoch(epoch), anchor);
            if tt.cluster_idx(&cid).is_some() {
                return Ok(cid);
            }
        }
    }
    resolve_query_stops(tt, raw)
        .and_then(|r| tt.cluster(r.cluster).map(|c| c.id.clone()))
        .ok_or_else(|| ApiError::NotFound(format!("unknown `{which}` station {raw:?}")))
}

fn parse_clock_to_offset(raw: &str) -> Result<i64, ApiError> {
    let bad = || {
        ApiError::BadRequest(format!(
            "invalid time {raw:?}: expected HH:MM (00..=29 hours) or UTC epoch seconds"
        ))
    };
    let (h, m) = raw.split_once(':').ok_or_else(bad)?;
    let h: i64 = h.trim().parse().map_err(|_| bad())?;
    let m: i64 = m.trim().parse().map_err(|_| bad())?;
    if !(0..=29).contains(&h) || !(0..=59).contains(&m) {
        return Err(bad());
    }
    Ok(h * 3600 + m * 60)
}

fn parse_instant(raw: &str, day_anchor: i64) -> Result<i64, ApiError> {
    let raw = raw.trim();
    if raw.len() >= 9 && raw.bytes().all(|b| b.is_ascii_digit()) {
        return raw
            .parse::<i64>()
            .map_err(|_| ApiError::BadRequest(format!("invalid epoch seconds {raw:?}")));
    }
    Ok(day_anchor + parse_clock_to_offset(raw)?)
}

/// Builds a typed [`QueryRequest`] from `GET` parameters.
pub fn build_query_request(
    tt: &Timetable,
    params: &RouteParams,
    now: rtr_core::EpochSec,
) -> Result<QueryRequest, ApiError> {
    let origin = resolve_cluster(tt, required("from", &params.from)?, "from")?;
    let destination = resolve_cluster(tt, required("to", &params.to)?, "to")?;

    let mode = match params.mode.as_deref().map(str::trim) {
        None | Some("") => TicketMode::Flex,
        Some(raw) => serde_json::from_value::<TicketMode>(serde_json::Value::String(
            raw.to_ascii_lowercase(),
        ))
        .map_err(|_| {
            ApiError::BadRequest(format!(
                "invalid mode {raw:?}: expected flex|regional|sparpreis"
            ))
        })?,
    };
    let walk_pace = match params.walk_pace.as_deref().map(str::trim) {
        None | Some("") => match params.walk_offset.as_deref().map(str::trim) {
            None | Some("") => WalkPace::Normal,
            Some(raw) => {
                let off: f64 = raw.parse().map_err(|_| {
                    ApiError::BadRequest(format!("invalid walk_offset {raw:?}: expected a number"))
                })?;
                if !off.is_finite() {
                    return Err(ApiError::BadRequest(format!(
                        "invalid walk_offset {raw:?}: must be finite"
                    )));
                }
                if off <= -1.0 {
                    WalkPace::Fast
                } else if off >= 5.0 {
                    WalkPace::Relaxed5
                } else if off > 0.0 {
                    WalkPace::Relaxed3
                } else {
                    WalkPace::Normal
                }
            }
        },
        Some(raw) => WalkPace::parse_str(raw).ok_or_else(|| {
            ApiError::BadRequest(format!(
                "invalid walk_pace {raw:?}: expected fast|normal|relaxed3|relaxed5"
            ))
        })?,
    };
    let risk = match params.risk.as_deref().map(str::trim) {
        None | Some("") => RiskProfile::Balanced,
        Some(raw) => serde_json::from_value::<RiskProfile>(serde_json::Value::String(
            raw.to_ascii_lowercase(),
        ))
        .map_err(|_| {
            ApiError::BadRequest(format!("invalid risk {raw:?}: expected balanced|mean|p90"))
        })?,
    };
    let theta = match params.theta.as_deref().map(str::trim) {
        None | Some("") => risk.default_theta(),
        Some(raw) => raw
            .parse::<f32>()
            .map_err(|_| ApiError::BadRequest(format!("invalid theta {raw:?}")))?,
    };
    let max_transfers = match params.max_transfers.as_deref().map(str::trim) {
        None | Some("") => 5,
        Some(raw) => raw
            .parse::<u8>()
            .map_err(|_| ApiError::BadRequest(format!("invalid max_transfers {raw:?}")))?,
    };
    let include_alternatives = match params.alternatives.as_deref() {
        None => true,
        Some(raw) => parse_bool("alternatives", raw)?,
    };
    let miss_penalty_min = match params.miss_penalty.as_deref().map(str::trim) {
        None | Some("") => None,
        Some(raw) => {
            let val = raw.parse::<f64>().map_err(|_| {
                ApiError::BadRequest(format!(
                    "invalid miss_penalty {raw:?}: expected a finite number in 0..={MAX_MISS_PENALTY_MIN}"
                ))
            })?;
            if !val.is_finite() || !(0.0..=MAX_MISS_PENALTY_MIN).contains(&val) {
                return Err(ApiError::BadRequest(format!(
                    "invalid miss_penalty {raw:?}: must be finite and in 0..={MAX_MISS_PENALTY_MIN}"
                )));
            }
            Some(val)
        }
    };
    let limit = match params.limit.as_deref().map(str::trim) {
        None | Some("") => None,
        Some(raw) => {
            let val = raw.parse::<usize>().map_err(|_| {
                ApiError::BadRequest(format!(
                    "invalid limit {raw:?}: expected integer in 1..={MAX_ROUTE_LIMIT}"
                ))
            })?;
            if !(1..=MAX_ROUTE_LIMIT).contains(&val) {
                return Err(ApiError::BadRequest(format!(
                    "limit must be in 1..={MAX_ROUTE_LIMIT}, got {val}"
                )));
            }
            Some(val)
        }
    };
    let sim = parse_sim(params.sim.as_deref())?;

    // Time window resolved in the origin's timezone (never hard-coded Berlin).
    let tz_id: Option<TzId> = tt
        .cluster_idx(&origin)
        .and_then(|c| tt.cluster(c))
        .and_then(|c| tt.stop_tz(c.anchor))
        .cloned();
    let tz = match tz_id {
        Some(id) => parse_tz(&id).map_err(|e| ApiError::Internal(e.to_string()))?,
        None => chrono_tz::UTC,
    };
    let date = match params.date.as_deref().map(str::trim) {
        None | Some("") => None,
        Some(raw) => Some(NaiveDate::parse_from_str(raw, "%Y-%m-%d").map_err(|_| {
            ApiError::BadRequest(format!("invalid date {raw:?}: expected YYYY-MM-DD"))
        })?),
    };
    let anchor_date = match date {
        Some(d) => d,
        None => {
            use chrono::TimeZone;
            chrono::DateTime::from_timestamp(now.get(), 0)
                .map(|dt| tz.from_utc_datetime(&dt.naive_utc()).date_naive())
                .or_else(|| berlin_date(now))
                .ok_or_else(|| ApiError::Internal("clock out of range".to_string()))?
        }
    };
    let day_anchor = service_day_anchor_utc(anchor_date, tz)
        .ok_or_else(|| ApiError::BadRequest("date has no valid local midnight".to_string()))?;

    let min_dep_raw = params
        .min_dep
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let min_dep = match min_dep_raw {
        None => {
            if date.is_some() {
                day_anchor
            } else {
                now.get()
            }
        }
        Some(raw) => parse_instant(raw, day_anchor)?,
    };
    let max_dep = match params
        .max_dep
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        None => {
            let span = if date.is_some() && min_dep_raw.is_none() {
                24 * 3600
            } else {
                3 * 3600
            };
            min_dep.saturating_add(span)
        }
        Some(raw) => parse_instant(raw, day_anchor)?,
    };

    let deadline_min = match params.deadline.as_deref().map(str::trim) {
        None | Some("") => None,
        Some(raw) => {
            let mut dl_epoch = parse_instant(raw, day_anchor)?;
            // Roll overnight clock deadlines (e.g. `deadline=05:50` with `min_dep=21:00`)
            // forward to the next service day (+24h) when not already specified as epoch
            // seconds or `24..=29:MM`.
            let is_epoch = raw.len() >= 9 && raw.bytes().all(|b| b.is_ascii_digit());
            if !is_epoch
                && dl_epoch < min_dep
                && let Some((h, _)) = raw.split_once(':')
                && h.trim().parse::<i64>().is_ok_and(|hh| hh < 24)
            {
                dl_epoch = dl_epoch.saturating_add(86_400);
            }
            let offset_sec = dl_epoch.saturating_sub(day_anchor);
            let mins = offset_sec.div_euclid(60);
            if !(0..=i64::from(MAX_DEADLINE_MIN)).contains(&mins) {
                return Err(ApiError::BadRequest(format!(
                    "deadline {raw:?} resolves outside 0..={MAX_DEADLINE_MIN} service-day minutes"
                )));
            }
            Some(mins as i32)
        }
    };

    let req = QueryRequest {
        origin,
        destination,
        min_dep: SchedEpoch::from_utc(min_dep),
        max_dep: SchedEpoch::from_utc(max_dep),
        mode,
        walk_pace,
        max_transfers,
        risk,
        theta,
        include_alternatives,
        miss_penalty_min,
        deadline_min,
        limit,
        sim,
    };
    guard_request(&req)?;
    Ok(req)
}

/// Parses comma-separated `sim=<trip_id>:<delay_min|cancel>` entries.
pub fn parse_sim(raw: Option<&str>) -> Result<Vec<SimAdjustment>, ApiError> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for entry in raw.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        if out.len() >= MAX_SIM_ADJUSTMENTS {
            return Err(ApiError::BadRequest(format!(
                "sim accepts at most {MAX_SIM_ADJUSTMENTS} entries"
            )));
        }
        let adj =
            SimAdjustment::parse_str(entry).map_err(|e| ApiError::BadRequest(e.to_string()))?;
        out.push(adj);
    }
    Ok(out)
}

/// Maximum number of `key=minutes` entries accepted in one `hub_walks` parameter.
pub const MAX_HUB_WALK_ENTRIES: usize = 32;

/// Parses `hub_walks=<key>=<minutes>,<key2>=<minutes>` into `(key, base_seconds)` pairs.
///
/// * whitespace around keys, values, and commas is tolerated; empty entries are skipped;
/// * entries without `=` or with an empty key are malformed and **ignored**;
/// * a value that is not a finite non-negative number (`abc`, `-3`, `NaN`) is clearly
///   invalid and yields `400`;
/// * valid minutes are clamped to `[1, 60]` (so `0` becomes 1 min and `500` becomes 60 min);
/// * more than [`MAX_HUB_WALK_ENTRIES`] entries yields `400`.
///
/// The key may itself contain `=`; the LAST `=` separates key from minutes.
pub fn parse_hub_walks(raw: Option<&str>) -> Result<Vec<(String, u32)>, ApiError> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    let mut seen = 0usize;
    for entry in raw.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        seen += 1;
        if seen > MAX_HUB_WALK_ENTRIES {
            return Err(ApiError::BadRequest(format!(
                "hub_walks accepts at most {MAX_HUB_WALK_ENTRIES} entries"
            )));
        }
        let Some((key, value)) = entry.rsplit_once('=') else {
            continue;
        };
        let (key, value) = (key.trim(), value.trim());
        if key.is_empty() {
            continue;
        }
        let minutes: f64 = value.parse().map_err(|_| {
            ApiError::BadRequest(format!(
                "invalid hub_walks minutes {value:?} for key {key:?}: expected a number"
            ))
        })?;
        if !minutes.is_finite() || minutes < 0.0 {
            return Err(ApiError::BadRequest(format!(
                "invalid hub_walks minutes {value:?} for key {key:?}: must be a finite number >= 0"
            )));
        }
        let minutes = minutes.clamp(
            f64::from(USER_HUB_WALK_MIN_MINUTES),
            f64::from(USER_HUB_WALK_MAX_MINUTES),
        );
        out.push((key.to_string(), (minutes * 60.0).round() as u32));
    }
    Ok(out)
}

/// Serve-level guards shared by `GET` and `POST` (beyond
/// [`QueryRequest::validate`]).
pub fn guard_request(req: &QueryRequest) -> Result<(), ApiError> {
    req.validate()?;
    if req.max_transfers > MAX_TRANSFERS_CAP {
        return Err(ApiError::BadRequest(format!(
            "max_transfers must be <= {MAX_TRANSFERS_CAP}, got {}",
            req.max_transfers
        )));
    }
    let span = req.max_dep.get().saturating_sub(req.min_dep.get());
    if span > MAX_ROUTE_WINDOW_SEC {
        return Err(ApiError::BadRequest(format!(
            "departure window must be <= {MAX_ROUTE_WINDOW_SEC}s, got {span}s"
        )));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn hub_walks_parse_tolerates_whitespace_and_ignores_malformed_pairs() {
        assert!(parse_hub_walks(None).unwrap().is_empty());
        assert!(parse_hub_walks(Some("  ")).unwrap().is_empty());
        let got = parse_hub_walks(Some(
            " mannheim hbf = 3 , ,stuttgart hbf=12.5, no_equals, =4, de:08222:1:1:2=7 ",
        ))
        .unwrap();
        assert_eq!(
            got,
            vec![
                ("mannheim hbf".to_string(), 180),
                ("stuttgart hbf".to_string(), 750),
                ("de:08222:1:1:2".to_string(), 420),
            ]
        );
    }

    #[test]
    fn hub_walks_parse_clamps_range_and_rejects_clearly_invalid_numbers() {
        let got = parse_hub_walks(Some("a=0,b=500,c=1")).unwrap();
        assert_eq!(
            got,
            vec![
                ("a".to_string(), 60),
                ("b".to_string(), 3600),
                ("c".to_string(), 60)
            ]
        );
        for bad in ["a=abc", "a=-3", "a=NaN", "a=inf", "a="] {
            assert!(
                matches!(parse_hub_walks(Some(bad)), Err(ApiError::BadRequest(_))),
                "{bad} must be a 400"
            );
        }
        let many = (0..=MAX_HUB_WALK_ENTRIES)
            .map(|i| format!("k{i}=3"))
            .collect::<Vec<_>>()
            .join(",");
        assert!(matches!(
            parse_hub_walks(Some(&many)),
            Err(ApiError::BadRequest(_))
        ));
    }

    #[test]
    fn overnight_deadline_rolls_forward_when_before_min_dep() {
        use rtr_core::{
            ClusterEpoch, FeedId, LevelTag, OpenLicense, RouteId, SchedEpoch, StopId, TripId, TzId,
        };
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
                id: StopId::new("fra").unwrap(),
                name: "Frankfurt (Main) Hbf".to_string(),
                lat: 50.107,
                lon: 8.663,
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
                id: StopId::new("muc").unwrap(),
                name: "München Hbf".to_string(),
                lat: 48.140,
                lon: 11.558,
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
                id: RouteId::new("ICE91").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "ICE 91".into(),
                long_name: "ICE 91".into(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        b.add_trip(RawTrip {
            feed,
            line_key: line,
            id: TripId::new("t1").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 23).unwrap(),
            short_name: "ICE 91".into(),
            headsign: String::new(),
            block_id: None,
            direction_id: Some(0),
            stop_times: vec![
                (
                    a,
                    StopTime {
                        arr: SchedEpoch::from_utc(1_798_056_000),
                        dep: SchedEpoch::from_utc(1_798_056_000),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    c,
                    StopTime {
                        arr: SchedEpoch::from_utc(1_798_088_400),
                        dep: SchedEpoch::from_utc(1_798_088_400),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        let params = RouteParams {
            from: Some("Frankfurt (Main) Hbf".to_string()),
            to: Some("München Hbf".to_string()),
            date: Some("2026-12-23".to_string()),
            min_dep: Some("21:00".to_string()),
            max_dep: Some("23:59".to_string()),
            deadline: Some("05:50".to_string()),
            ..RouteParams::default()
        };
        let req =
            build_query_request(&tt, &params, rtr_core::EpochSec::new(1_798_056_000)).unwrap();
        assert_eq!(req.deadline_min, Some(29 * 60 + 50));
    }
}
