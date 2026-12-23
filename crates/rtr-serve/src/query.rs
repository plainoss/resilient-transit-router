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
    /// Legacy SPA parameter accepted for compatibility (not yet modeled in v2 routing).
    pub miss_penalty: Option<String>,
    /// Per-request user transfer-walk overrides: `key=minutes[,key=minutes...]` (see
    /// [`parse_hub_walks`]); keys are the `override_key` of `transfer_nodes`.
    pub hub_walks: Option<String>,
    /// Legacy SPA parameter accepted for compatibility.
    pub sim: Option<String>,
    /// Legacy SPA parameter accepted for compatibility.
    pub deadline: Option<String>,
    /// Legacy SPA parameter accepted for compatibility.
    pub walk_offset: Option<String>,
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
        None | Some("") => WalkPace::Normal,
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
    };
    guard_request(&req)?;
    Ok(req)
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
}
