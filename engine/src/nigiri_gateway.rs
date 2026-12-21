//! Opt-in HTTP client for `services/nigiri-gateway`.
//!
//! When `RTR_NIGIRI_GATEWAY_URL` is unset (the default), callers MUST bypass
//! this module completely so the legacy `meat.rs` routing path remains 100%
//! unchanged. When set, `api_route` calls `POST {url}/route` with a bounded
//! timeout, maps returned `journey_uid` v2 legs onto the loaded
//! `ArcSwap<RtrpSnapshot>`, and falls back cleanly to `meat.rs` on any error.

use crate::meat::{LegInfo, QueryParams, QueryResult, ResilientItinerary};
use crate::montecarlo::McMetrics;
use crate::rtrp::{RtrpEventRecord, RtrpSnapshot, RTRP_NUM_BINS};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::OnceLock;
use std::time::Duration;

pub const ENV_GATEWAY_URL: &str = "RTR_NIGIRI_GATEWAY_URL";
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(2);
pub const JOURNEY_UID_TIME_TOLERANCE_SEC: i64 = 120;
pub const MAX_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

static CACHED_GATEWAY_URL: OnceLock<Option<String>> = OnceLock::new();

/// Validates and normalizes an optional gateway URL string:
/// - scheme must be strictly `http` or `https`
/// - host must be non-empty
/// - rejects userinfo (`@`), query (`?`), fragment (`#`), and whitespace/control chars
/// - strips trailing `/`
pub fn parse_gateway_url(raw: Option<&str>) -> Option<String> {
    let trimmed = raw?.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return None;
    }
    let rest = if let Some(r) = trimmed.strip_prefix("http://") {
        r
    } else if let Some(r) = trimmed.strip_prefix("https://") {
        r
    } else {
        return None;
    };
    if trimmed.contains('?')
        || trimmed.contains('#')
        || trimmed.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return None;
    }
    let authority = rest.split('/').next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    Some(trimmed.to_string())
}

/// Reads and caches `RTR_NIGIRI_GATEWAY_URL` once at first access.
/// Returns `None` when unset, empty, or invalid.
pub fn gateway_url_from_env() -> Option<String> {
    CACHED_GATEWAY_URL
        .get_or_init(|| {
            let val = std::env::var(ENV_GATEWAY_URL).ok();
            parse_gateway_url(val.as_deref())
        })
        .clone()
}

/// Overflow-safe numeric `±tolerance_sec` check for `journey_uid` v2 matching.
#[inline]
pub fn within_journey_uid_tolerance(a_epoch_sec: i64, b_epoch_sec: i64, tolerance_sec: i64) -> bool {
    if tolerance_sec < 0 {
        return false;
    }
    a_epoch_sec.abs_diff(b_epoch_sec) <= (tolerance_sec as u64)
}

/// Validates that a `v2:` `journey_uid` carries the expected `operator_uid`
/// namespace prefix (`v2:<operator_uid>:<hash>`).
#[inline]
pub fn journey_uid_matches_operator(operator_uid: &str, journey_uid: &str) -> bool {
    if journey_uid.is_empty() {
        return false;
    }
    if let Some(rest) = journey_uid.strip_prefix("v2:") {
        if operator_uid.is_empty() {
            return false;
        }
        return rest
            .strip_prefix(operator_uid)
            .is_some_and(|after| after.starts_with(':') && after.len() > 1);
    }
    false
}

#[derive(Debug, Clone, Serialize)]
pub struct GatewayRouteRequest {
    pub from: String,
    pub to: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub date: Option<String>,
    pub dep_epoch_sec: i64,
    pub window_min: i32,
    pub max_transfers: u8,
    pub include_static_pass: bool,
    pub include_leg_alternatives: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub use_meat_dp: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tz_offset_min: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub walk_pace: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GatewayCandidateLeg {
    #[serde(default)]
    pub operator_uid: String,
    #[serde(default)]
    pub journey_uid: String,
    #[serde(default)]
    pub rtrp_match_status: String,
    #[serde(default)]
    pub route_short: String,
    #[serde(default)]
    pub train_cat: String,
    #[serde(default)]
    pub is_long_distance: bool,
    #[serde(default)]
    pub is_footpath: bool,
    #[serde(default)]
    pub is_canceled: bool,
    #[serde(default)]
    pub is_partial_cancel: bool,
    #[serde(default)]
    pub from_static_pass: bool,
    #[serde(default)]
    pub from_id: String,
    #[serde(default)]
    pub from_name: String,
    #[serde(default)]
    pub to_id: String,
    #[serde(default)]
    pub to_name: String,
    /// Inclusive boarding stop index on the run.
    #[serde(default)]
    pub stop_enter: u16,
    /// Inclusive alighting stop index on the run (normalized from nigiri's exclusive `stop_range_.to_`).
    #[serde(default)]
    pub stop_exit: u16,
    #[serde(default)]
    pub dep_track: Option<String>,
    #[serde(default)]
    pub arr_track: Option<String>,
    #[serde(default)]
    pub sched_dep_epoch_sec: i64,
    #[serde(default)]
    pub sched_arr_epoch_sec: i64,
    #[serde(default)]
    pub rt_dep_epoch_sec: i64,
    #[serde(default)]
    pub rt_arr_epoch_sec: i64,
    #[serde(default)]
    pub dep_min: i32,
    #[serde(default)]
    pub arr_min: i32,
    #[serde(default)]
    pub live_dep_delay_min: Option<i32>,
    #[serde(default)]
    pub live_arr_delay_min: Option<i32>,
    #[serde(default)]
    pub sub_min_dep_delay_sec: Option<i32>,
    #[serde(default)]
    pub sub_min_arr_delay_sec: Option<i32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GatewayCandidateJourney {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub source_profile: String,
    #[serde(default)]
    pub from_static_pass: bool,
    #[serde(default)]
    pub is_direct_alt: bool,
    #[serde(default)]
    pub has_canceled_leg: bool,
    #[serde(default)]
    pub transfers: u8,
    #[serde(default)]
    pub dep_epoch_sec: i64,
    #[serde(default)]
    pub arr_epoch_sec: i64,
    #[serde(default)]
    pub dep_min: i32,
    #[serde(default)]
    pub arr_min: i32,
    #[serde(default)]
    pub duration_min: i32,
    #[serde(default)]
    pub matched_profiles: Vec<String>,
    #[serde(default)]
    pub meat_expected_arr_epoch_sec: Option<f64>,
    #[serde(default)]
    pub meat_p_catch_min: Option<f64>,
    #[serde(default)]
    pub meat_slack_sec: Option<f64>,
    #[serde(default)]
    pub meat_override_applied: bool,
    #[serde(default)]
    pub meat_subminute_applied: bool,
    #[serde(default)]
    pub legs: Vec<GatewayCandidateLeg>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GatewayRouteResponse {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub error: String,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub from: String,
    #[serde(default)]
    pub to: String,
    #[serde(default)]
    pub query_ms: f64,
    #[serde(default)]
    pub raw_candidates: usize,
    #[serde(default)]
    pub deduped_candidates: usize,
    #[serde(default)]
    pub static_pass_added: usize,
    #[serde(default)]
    pub leg_alt_added: usize,
    #[serde(default)]
    pub meat_dp_enabled: bool,
    #[serde(default)]
    pub meat_dp_applied: bool,
    #[serde(default)]
    pub meat_override_count: usize,
    #[serde(default)]
    pub meat_overrides_applied: usize,
    #[serde(default)]
    pub meat_subminute_events_used: usize,
    #[serde(default)]
    pub profiles_run: Vec<String>,
    #[serde(default)]
    pub candidates: Vec<GatewayCandidateJourney>,
    #[serde(default)]
    pub leg_alternatives: Vec<GatewayCandidateLeg>,
}

#[derive(Debug)]
pub enum GatewayError {
    Serialize(String),
    Transport(String),
    HttpStatus(u16, String),
    Deserialize(String),
    BackendError(String),
}

impl fmt::Display for GatewayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GatewayError::Serialize(e) => write!(f, "gateway request serialize error: {e}"),
            GatewayError::Transport(e) => write!(f, "gateway transport error: {e}"),
            GatewayError::HttpStatus(code, body) => {
                write!(f, "gateway returned HTTP {code}: {body}")
            }
            GatewayError::Deserialize(e) => write!(f, "gateway response parse error: {e}"),
            GatewayError::BackendError(e) => write!(f, "gateway backend error: {e}"),
        }
    }
}

impl std::error::Error for GatewayError {}

/// Calls `POST {base_url}/route` with a bounded timeout.
pub async fn fetch_gateway_routes(
    client: &reqwest::Client,
    base_url: &str,
    req: &GatewayRouteRequest,
    timeout: Duration,
) -> Result<GatewayRouteResponse, GatewayError> {
    let url = format!("{}/route", base_url.trim_end_matches('/'));
    let payload = serde_json::to_vec(req).map_err(|e| GatewayError::Serialize(e.to_string()))?;

    let mut resp = client
        .post(&url)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .timeout(timeout)
        .body(payload)
        .send()
        .await
        .map_err(|e| GatewayError::Transport(e.to_string()))?;

    let status = resp.status();
    if let Some(cl) = resp.content_length() {
        if cl > MAX_RESPONSE_BYTES as u64 {
            return Err(GatewayError::Transport(format!(
                "gateway response exceeds {MAX_RESPONSE_BYTES} byte limit (content-length={cl})"
            )));
        }
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| GatewayError::Transport(e.to_string()))?
    {
        if bytes.len() + chunk.len() > MAX_RESPONSE_BYTES {
            return Err(GatewayError::Transport(format!(
                "gateway response exceeds {MAX_RESPONSE_BYTES} byte limit"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }

    if !status.is_success() {
        let preview = String::from_utf8_lossy(&bytes);
        let snippet: String = preview.chars().take(200).collect();
        return Err(GatewayError::HttpStatus(status.as_u16(), snippet));
    }

    let parsed: GatewayRouteResponse =
        serde_json::from_slice(&bytes).map_err(|e| GatewayError::Deserialize(e.to_string()))?;
    if !parsed.ok {
        return Err(GatewayError::BackendError(parsed.error));
    }
    Ok(parsed)
}

#[derive(Debug, Clone)]
pub struct MappedLeg<'a> {
    pub leg: &'a GatewayCandidateLeg,
    pub rtrp_match_status: &'static str,
    pub dep_event: Option<&'a RtrpEventRecord>,
    pub arr_event: Option<&'a RtrpEventRecord>,
    pub eff_live_dep_delay_min: Option<i32>,
    pub eff_live_arr_delay_min: Option<i32>,
    pub expected_arr_delay_min: f64,
    pub p_delay_gt5: f64,
    pub p_delay_gt15: f64,
    pub p_cancel: f64,
    pub is_canceled: bool,
    pub is_telemetry_missing: bool,
    pub arr_delay_pmf: Vec<f32>,
}

/// Maps a single gateway `journey_uid` v2 leg onto `RtrpSnapshot`.
/// Strictly keyed by `(operator_uid, journey_uid)` — NEVER falls back to raw
/// GTFS `trip_id`. When a loaded `RtrpSnapshot` uses only legacy non-`v2:` keys
/// (e.g. `trip.internal_id`), explicitly reports `"key_schema_pending_jv2"` so
/// zero silent false aliases can occur.
pub fn map_leg_to_rtrp<'a>(
    leg: &'a GatewayCandidateLeg,
    rtrp: Option<&'a RtrpSnapshot>,
) -> MappedLeg<'a> {
    let mut dep_event = None;
    let mut arr_event = None;
    let mut status: &'static str = "unmatched";

    if !leg.is_footpath && journey_uid_matches_operator(&leg.operator_uid, &leg.journey_uid) {
        if let Some(snap) = rtrp {
            if !snap.is_empty() && !snap.has_v2_journey_uid_keys() {
                status = "key_schema_pending_jv2";
            } else {
                dep_event = snap.get_departure_event(&leg.journey_uid, leg.stop_enter);
                arr_event = snap.get_arrival_event(&leg.journey_uid, leg.stop_exit);
                if dep_event.is_some() || arr_event.is_some() {
                    status = "matched";
                }
            }
        }
    }

    let eff_live_dep_delay_min = dep_event
        .and_then(|e| e.d_obs())
        .or(leg.live_dep_delay_min);
    let eff_live_arr_delay_min = arr_event
        .and_then(|e| e.d_obs())
        .or(leg.live_arr_delay_min);

    let mut expected_arr_delay_min = eff_live_arr_delay_min.unwrap_or(0).max(0) as f64;
    let mut p_delay_gt5 = 0.0;
    let mut p_delay_gt15 = 0.0;
    let mut p_cancel: f64 = if leg.is_canceled { 1.0 } else { 0.0 };
    let mut is_canceled = leg.is_canceled || leg.is_partial_cancel;
    let mut is_telemetry_missing = false;
    let mut arr_delay_pmf = vec![0.0f32; RTRP_NUM_BINS];

    if let (Some(snap), Some(ev)) = (rtrp, arr_event) {
        let pmf = ev.pmf_f64();
        let mut exp = 0.0;
        let mut gt5 = 0.0;
        let mut gt15 = 0.0;
        for b in 0..RTRP_NUM_BINS {
            let p = pmf[b];
            let c = snap.bin_centers[b] as f64;
            arr_delay_pmf[b] = p as f32;
            exp += p * c;
            if c > 5.0 {
                gt5 += p;
            }
            if c > 15.0 {
                gt15 += p;
            }
        }
        expected_arr_delay_min = exp;
        p_delay_gt5 = gt5.clamp(0.0, 1.0);
        p_delay_gt15 = gt15.clamp(0.0, 1.0);
        p_cancel = p_cancel.max(ev.effective_p_cancel());
        is_canceled = is_canceled || ev.is_canceled();
        is_telemetry_missing = ev.is_telemetry_missing();
    } else if let Some(ev) = dep_event {
        p_cancel = p_cancel.max(ev.effective_p_cancel());
        is_canceled = is_canceled || ev.is_canceled();
        is_telemetry_missing = ev.is_telemetry_missing();
    }

    MappedLeg {
        leg,
        rtrp_match_status: status,
        dep_event,
        arr_event,
        eff_live_dep_delay_min,
        eff_live_arr_delay_min,
        expected_arr_delay_min,
        p_delay_gt5,
        p_delay_gt15,
        p_cancel,
        is_canceled,
        is_telemetry_missing,
        arr_delay_pmf,
    }
}

/// Converts a `MappedLeg` into the legacy `LegInfo` DTO used by API responses.
pub fn mapped_leg_to_leg_info(m: &MappedLeg<'_>) -> LegInfo {
    let leg = m.leg;
    let stop_count = leg.stop_exit.saturating_sub(leg.stop_enter) as usize;
    LegInfo {
        trip_id: leg.journey_uid.clone(),
        raw_trip_id: String::new(),
        route_short: leg.route_short.clone(),
        train_cat: leg.train_cat.clone(),
        is_long_distance: leg.is_long_distance,
        from_id: leg.from_id.clone(),
        from_name: if leg.from_name.is_empty() {
            leg.from_id.clone()
        } else {
            leg.from_name.clone()
        },
        to_id: leg.to_id.clone(),
        to_name: if leg.to_name.is_empty() {
            leg.to_id.clone()
        } else {
            leg.to_name.clone()
        },
        terminus_name: leg.to_name.clone(),
        intermediate_stops_count: stop_count.saturating_sub(1),
        total_stops: stop_count + 1,
        dep_track: leg.dep_track.clone(),
        arr_track: leg.arr_track.clone(),
        dep_min: leg.dep_min,
        arr_min: leg.arr_min,
        live_delay_min: m.eff_live_arr_delay_min,
        live_dep_delay_min: m.eff_live_dep_delay_min,
        live_dep_sigma_min: None,
        live_upstream_delay_min: None,
        live_upstream_station: None,
        is_ml_forecast: m.rtrp_match_status == "matched",
        is_telemetry_missing: m.is_telemetry_missing,
        live_canceled: m.is_canceled,
        is_delayed_earlier_catch: false,
        expected_dep_delay_min: m.eff_live_dep_delay_min.unwrap_or(0).max(0) as f64,
        expected_arr_delay_min: m.expected_arr_delay_min,
        p_delay_gt5: m.p_delay_gt5,
        p_delay_gt15: m.p_delay_gt15,
        p_cancel: m.p_cancel,
        arr_delay_pmf: m.arr_delay_pmf.clone(),
        to_bottleneck_added_delay: 0.0,
        to_station_rho: 0.0,
        is_bottleneck_hub: false,
    }
}

/// Maps a `GatewayRouteResponse` onto `QueryResult`, binding every non-footpath
/// leg to `RtrpSnapshot` via `journey_uid` v2.
/// Returns `(QueryResult, matched_legs, match_mode)` where `match_mode` is
/// `"jv2"`, `"key_schema_pending_jv2"`, or `"none"`.
#[allow(clippy::too_many_arguments)]
pub fn map_gateway_response_to_query_result(
    resp: &GatewayRouteResponse,
    rtrp: Option<&RtrpSnapshot>,
    delay_bin_upper: Vec<i32>,
    delay_bin_labels: Vec<String>,
    origin_name: &str,
    dest_name: &str,
    date: &str,
    params: &QueryParams,
) -> (QueryResult, usize, &'static str) {
    let mut matched_legs = 0usize;
    let mut saw_pending_schema = false;
    let mut itineraries = Vec::with_capacity(resp.candidates.len());

    for (idx, cand) in resp.candidates.iter().enumerate() {
        let mut legs_out = Vec::with_capacity(cand.legs.len());
        let mut any_canceled = cand.has_canceled_leg;
        let mut last_exp_delay = 0.0;
        let mut wait_min = 0i32;

        for (li, leg) in cand.legs.iter().enumerate() {
            let mapped = map_leg_to_rtrp(leg, rtrp);
            if mapped.rtrp_match_status == "matched" {
                matched_legs += 1;
            } else if mapped.rtrp_match_status == "key_schema_pending_jv2" {
                saw_pending_schema = true;
            }
            if mapped.is_canceled {
                any_canceled = true;
            }
            last_exp_delay = mapped.expected_arr_delay_min;
            if li > 0 {
                wait_min += (leg.dep_min - cand.legs[li - 1].arr_min).max(0);
            }
            legs_out.push(mapped_leg_to_leg_info(&mapped));
        }

        let meat_added_delay_min = cand
            .meat_expected_arr_epoch_sec
            .map(|ea| ((ea - cand.arr_epoch_sec as f64) / 60.0).max(0.0));
        let exp_arr_min = cand.arr_min as f64 + meat_added_delay_min.unwrap_or(last_exp_delay);
        let eff_dep_delay = legs_out
            .first()
            .and_then(|l| l.live_dep_delay_min)
            .unwrap_or(0);
        let eff_arr_delay = legs_out
            .last()
            .and_then(|l| l.live_delay_min)
            .unwrap_or(0);
        let eff_dep_min = cand.dep_min + eff_dep_delay;
        let eff_arr_min = cand.arr_min + eff_arr_delay;
        let sched_dur = if cand.duration_min > 0 {
            cand.duration_min
        } else {
            (cand.arr_min - cand.dep_min).max(0)
        };
        let exp_dur = (exp_arr_min - cand.dep_min as f64).max(0.0);
        let p_catch = cand.meat_p_catch_min.unwrap_or(1.0).clamp(0.0, 1.0);
        let prob_deadline = params
            .deadline_min
            .map(|dl| if exp_arr_min <= dl as f64 { p_catch } else { 0.0 });
        let cancel_pen = if any_canceled { 120.0 } else { 0.0 };
        let score = exp_arr_min + cancel_pen + (1.0 - p_catch) * params.miss_penalty_min;

        let metrics = McMetrics {
            expected_arr_min: exp_arr_min,
            expected_duration_min: exp_dur,
            p10_duration_min: exp_dur,
            p50_duration_min: exp_dur,
            p80_duration_min: exp_dur + 5.0,
            p90_duration_min: exp_dur + 10.0,
            p95_duration_min: exp_dur + 15.0,
            p90_arr_min: exp_arr_min + 10.0,
            cvar90_duration_min: exp_dur + 12.0,
            cvar90_arr_min: exp_arr_min + 12.0,
            entropic_score_min: score,
            prob_no_missed_transfer: p_catch,
            prob_arrive_by_deadline: prob_deadline,
            ..Default::default()
        };

        let id = if cand.id.is_empty() {
            format!("ng_{idx}")
        } else {
            cand.id.clone()
        };

        itineraries.push(ResilientItinerary {
            id,
            dep_min: cand.dep_min,
            scheduled_arr_min: cand.arr_min,
            scheduled_duration_min: sched_dur,
            scheduled_wait_min: wait_min,
            has_delayed_earlier_catch: false,
            effective_dep_min: eff_dep_min,
            effective_arr_min: eff_arr_min,
            effective_duration_min: (eff_arr_min - eff_dep_min).max(0),
            effective_wait_min: wait_min,
            transfers: cand.transfers as usize,
            legs: legs_out,
            transfer_nodes: Vec::new(),
            origin_cancel_fallbacks: Vec::new(),
            bottleneck_warnings: Vec::new(),
            is_canceled: any_canceled,
            canceled_reason: if any_canceled {
                Some("gateway/rtrp canceled leg".to_string())
            } else {
                None
            },
            metrics,
            score,
            internal_leg_dists: Vec::new(),
            internal_leg_meta: Vec::new(),
            internal_dur_samples: Vec::new(),
        });
    }

    let fastest_exp = itineraries
        .iter()
        .map(|it| it.metrics.expected_duration_min)
        .fold(f64::INFINITY, f64::min);
    let fastest_exp = if fastest_exp.is_finite() {
        fastest_exp
    } else {
        0.0
    };
    for it in &mut itineraries {
        it.metrics.delta_vs_fastest_min = (it.metrics.expected_duration_min - fastest_exp).max(0.0);
    }

    let best_tradeoff_id = itineraries
        .iter()
        .min_by(|a, b| a.score.total_cmp(&b.score))
        .map(|i| i.id.clone());
    let best_mean_id = itineraries
        .iter()
        .min_by(|a, b| a.metrics.expected_arr_min.total_cmp(&b.metrics.expected_arr_min))
        .map(|i| i.id.clone());
    let best_reliable_id = itineraries
        .iter()
        .max_by(|a, b| {
            a.metrics
                .prob_no_missed_transfer
                .total_cmp(&b.metrics.prob_no_missed_transfer)
        })
        .map(|i| i.id.clone());

    let result = QueryResult {
        origin_name: origin_name.to_string(),
        dest_name: dest_name.to_string(),
        date: date.to_string(),
        mode: params.mode,
        risk_profile: params.risk_profile,
        theta: params.theta,
        miss_penalty_min: params.miss_penalty_min,
        walk_offset_min: params.walk_offset_min,
        walk_pace: params.walk_pace,
        active_hub_walks: params.hub_walks.clone(),
        deadline_min: params.deadline_min,
        fastest_expected_duration_min: fastest_exp,
        target_duration_bound_min: fastest_exp + 20.0,
        subgraph_trips: resp.deduped_candidates,
        subgraph_connections: resp.raw_candidates,
        query_ms: resp.query_ms,
        delay_bin_upper,
        delay_bin_labels,
        itineraries,
        best_tradeoff_id: best_tradeoff_id.clone(),
        best_reliable_id,
        best_mean_id: best_mean_id.clone(),
        best_cvar90_id: best_tradeoff_id,
        best_p90_id: best_mean_id,
    };

    let match_mode = if saw_pending_schema && matched_legs == 0 {
        "key_schema_pending_jv2"
    } else if rtrp.is_some_and(|s| !s.is_empty() && s.has_v2_journey_uid_keys()) {
        "jv2"
    } else {
        "none"
    };

    (result, matched_legs, match_mode)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meat::{RiskProfile, TicketMode, WalkPace};
    use crate::rtrp::{quantize_pmf_q16, FLAG_ARRIVAL, FLAG_CANCELED, FLAG_DEPARTURE, FLAG_HAS_D_OBS, RTRP_RANK_R};
    use std::collections::HashMap;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn sample_params() -> QueryParams {
        QueryParams {
            origin_idx: 0,
            dest_idx: 1,
            origin_nodes: vec![0],
            dest_nodes: vec![1],
            origin_label: Some("Frankfurt (Main) Hbf".to_string()),
            dest_label: Some("München Hbf".to_string()),
            max_transfers: 4,
            mode: TicketMode::Flex,
            deadline_min: Some(820),
            risk_profile: RiskProfile::Balanced,
            theta: 0.025,
            miss_penalty_min: 10.0,
            walk_offset_min: 0,
            walk_pace: WalkPace::Normal,
            hub_walks: HashMap::new(),
            min_dep_min: 480,
            max_dep_min: 600,
        }
    }

    fn minimal_bins() -> (Vec<i32>, Vec<String>) {
        (
            vec![0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 45, 60, 90, 120, 180],
            vec![
                "0", "1", "2", "3", "5", "8", "10", "15", "20", "30", "45", "60", "90", "120", "180",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
        )
    }

    #[test]
    fn disabled_by_default_and_url_normalization() {
        assert_eq!(parse_gateway_url(None), None);
        assert_eq!(parse_gateway_url(Some("")), None);
        assert_eq!(parse_gateway_url(Some("   ")), None);
        assert_eq!(
            parse_gateway_url(Some(" http://127.0.0.1:8090/// ")),
            Some("http://127.0.0.1:8090".to_string())
        );
        assert_eq!(
            parse_gateway_url(Some("https://gateway.internal:8443/")),
            Some("https://gateway.internal:8443".to_string())
        );
        // Reject non-http(s), userinfo, query, fragment, missing host, embedded whitespace.
        assert_eq!(parse_gateway_url(Some("ftp://127.0.0.1:8090")), None);
        assert_eq!(parse_gateway_url(Some("http://user:pass@127.0.0.1:8090")), None);
        assert_eq!(parse_gateway_url(Some("http://127.0.0.1:8090?foo=bar")), None);
        assert_eq!(parse_gateway_url(Some("http://127.0.0.1:8090#frag")), None);
        assert_eq!(parse_gateway_url(Some("http:///route")), None);
        assert_eq!(parse_gateway_url(Some("http://bad host:8090")), None);
    }

    #[test]
    fn journey_uid_v2_namespace_and_tolerance() {
        assert!(journey_uid_matches_operator("DE:DB", "v2:DE:DB:0123456789abcdef"));
        assert!(!journey_uid_matches_operator("DE:FLX", "v2:DE:DB:0123456789abcdef"));
        assert!(!journey_uid_matches_operator("DE:DB", "raw_trip_123"));
        assert!(!journey_uid_matches_operator("", "v2:DE:DB:0123456789abcdef"));

        assert!(within_journey_uid_tolerance(1_766_311_259, 1_766_311_259 + 120, JOURNEY_UID_TIME_TOLERANCE_SEC));
        assert!(within_journey_uid_tolerance(1_766_311_259, 1_766_311_259 - 120, JOURNEY_UID_TIME_TOLERANCE_SEC));
        assert!(!within_journey_uid_tolerance(1_766_311_259, 1_766_311_259 + 121, JOURNEY_UID_TIME_TOLERANCE_SEC));
        // Extreme epoch difference must not overflow.
        assert!(!within_journey_uid_tolerance(i64::MIN, i64::MAX, JOURNEY_UID_TIME_TOLERANCE_SEC));
    }

    #[test]
    fn deserialize_phase_a_and_phase_b_dto() {
        let json = r#"{
            "ok": true,
            "error": "",
            "backend": "nigiri-6606beada78f",
            "from": "8000105",
            "to": "8000261",
            "query_ms": 3.5,
            "raw_candidates": 4,
            "deduped_candidates": 2,
            "meat_dp_enabled": true,
            "meat_dp_applied": true,
            "meat_override_count": 2,
            "meat_overrides_applied": 1,
            "meat_subminute_events_used": 1,
            "profiles_run": ["default", "min8"],
            "candidates": [{
                "id": "j_0",
                "source_profile": "default",
                "transfers": 0,
                "dep_epoch_sec": 1766311500,
                "arr_epoch_sec": 1766323500,
                "dep_min": 605,
                "arr_min": 805,
                "duration_min": 200,
                "meat_expected_arr_epoch_sec": 1766323680.5,
                "meat_p_catch_min": 0.94,
                "meat_slack_sec": 42.5,
                "meat_override_applied": true,
                "meat_subminute_applied": true,
                "legs": [{
                    "operator_uid": "DE:DB",
                    "journey_uid": "v2:DE:DB:deadbeefcafebabe",
                    "route_short": "ICE 512",
                    "train_cat": "ICE",
                    "is_long_distance": true,
                    "from_id": "8000105",
                    "from_name": "Frankfurt (Main) Hbf",
                    "to_id": "8000261",
                    "to_name": "München Hbf",
                    "stop_enter": 0,
                    "stop_exit": 5,
                    "dep_min": 605,
                    "arr_min": 805,
                    "live_dep_delay_min": 1,
                    "live_arr_delay_min": 2,
                    "sub_min_dep_delay_sec": 45,
                    "sub_min_arr_delay_sec": 95
                }]
            }],
            "leg_alternatives": []
        }"#;
        let parsed: GatewayRouteResponse = serde_json::from_str(json).expect("deserialize");
        assert!(parsed.ok);
        assert!(parsed.meat_dp_enabled && parsed.meat_dp_applied);
        assert_eq!(parsed.candidates.len(), 1);
        assert_eq!(parsed.candidates[0].legs[0].journey_uid, "v2:DE:DB:deadbeefcafebabe");
        assert_eq!(parsed.candidates[0].legs[0].sub_min_arr_delay_sec, Some(95));
        assert_eq!(parsed.candidates[0].meat_p_catch_min, Some(0.94));
    }

    #[test]
    fn map_leg_to_rtrp_uses_journey_uid_v2_only() {
        let mut pmf = [0.0f64; RTRP_NUM_BINS];
        pmf[0] = 0.25;
        pmf[5] = 0.50; // ~8m bin
        pmf[8] = 0.25; // ~20m bin
        let dep_ev = RtrpEventRecord {
            stop_seq: 0,
            flags: FLAG_DEPARTURE | FLAG_HAS_D_OBS,
            p_cancel: 0.05,
            pmf_q16: quantize_pmf_q16(&pmf),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: 3,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let arr_ev = RtrpEventRecord {
            stop_seq: 5,
            flags: FLAG_ARRIVAL | FLAG_HAS_D_OBS,
            p_cancel: 0.12,
            pmf_q16: quantize_pmf_q16(&pmf),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: 4,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let cancel_ev = RtrpEventRecord {
            stop_seq: 2,
            flags: FLAG_ARRIVAL | FLAG_CANCELED,
            p_cancel: 1.0,
            pmf_q16: quantize_pmf_q16(&pmf),
            factor_loadings_q8: [0; RTRP_RANK_R],
            d_obs_min: 0,
            overtake_wait_lb_min: 0,
            umlauf_wait_lb_min: 0,
        };
        let bytes = RtrpSnapshot::encode(
            1_766_311_000,
            1_766_325_000,
            &[
                ("v2:DE:DB:deadbeefcafebabe", &[dep_ev.clone(), arr_ev]),
                ("v2:DE:DB:000000000000cace", &[cancel_ev]),
            ],
        )
        .expect("encode rtrp");
        let snap = RtrpSnapshot::from_bytes(&bytes).expect("decode rtrp");

        let leg = GatewayCandidateLeg {
            operator_uid: "DE:DB".to_string(),
            journey_uid: "v2:DE:DB:deadbeefcafebabe".to_string(),
            route_short: "ICE 512".to_string(),
            train_cat: "ICE".to_string(),
            from_id: "8000105".to_string(),
            to_id: "8000261".to_string(),
            stop_enter: 0,
            stop_exit: 5,
            dep_min: 605,
            arr_min: 805,
            live_dep_delay_min: Some(1),
            live_arr_delay_min: Some(1),
            ..Default::default()
        };
        let mapped = map_leg_to_rtrp(&leg, Some(&snap));
        assert_eq!(mapped.rtrp_match_status, "matched");
        assert_eq!(mapped.eff_live_dep_delay_min, Some(3));
        assert_eq!(mapped.eff_live_arr_delay_min, Some(4));
        assert!((mapped.p_cancel - 0.12).abs() < 1e-6);
        assert!(mapped.p_delay_gt5 > 0.5);
        assert!(mapped.expected_arr_delay_min > 5.0);

        // Inclusive stop_exit check: stop_enter=0..=5 -> 6 total stops, 4 intermediate.
        let leg_info = mapped_leg_to_leg_info(&mapped);
        assert_eq!(leg_info.total_stops, 6);
        assert_eq!(leg_info.intermediate_stops_count, 4);

        // Wrong operator_uid must NOT match even with same hash string.
        let wrong_op = GatewayCandidateLeg {
            operator_uid: "DE:FLX".to_string(),
            ..leg.clone()
        };
        assert_eq!(map_leg_to_rtrp(&wrong_op, Some(&snap)).rtrp_match_status, "unmatched");

        // Canceled event propagates cleanly.
        let canceled_leg = GatewayCandidateLeg {
            operator_uid: "DE:DB".to_string(),
            journey_uid: "v2:DE:DB:000000000000cace".to_string(),
            stop_enter: 0,
            stop_exit: 2,
            ..leg
        };
        let mapped_c = map_leg_to_rtrp(&canceled_leg, Some(&snap));
        assert_eq!(mapped_c.rtrp_match_status, "matched");
        assert!(mapped_c.is_canceled);
        assert!((mapped_c.p_cancel - 1.0).abs() < 1e-6);

        // Legacy non-v2 RtrpSnapshot (keyed by internal_id like "fv:ICE512") must
        // report key_schema_pending_jv2 instead of silently aliasing raw trip_ids.
        let legacy_bytes = RtrpSnapshot::encode(
            1_766_311_000,
            1_766_325_000,
            &[("fv:ICE512", &[dep_ev])],
        )
        .expect("encode legacy rtrp");
        let legacy_snap = RtrpSnapshot::from_bytes(&legacy_bytes).expect("decode legacy rtrp");
        assert!(!legacy_snap.has_v2_journey_uid_keys());
        let leg_legacy = map_leg_to_rtrp(&canceled_leg, Some(&legacy_snap));
        assert_eq!(leg_legacy.rtrp_match_status, "key_schema_pending_jv2");
    }

    #[test]
    fn map_response_to_query_result_sets_metrics_and_best_ids() {
        let (bin_upper, bin_labels) = minimal_bins();
        let params = sample_params();
        let resp = GatewayRouteResponse {
            ok: true,
            error: String::new(),
            backend: "nigiri-6606beada78f".to_string(),
            from: "8000105".to_string(),
            to: "8000261".to_string(),
            query_ms: 4.2,
            raw_candidates: 3,
            deduped_candidates: 2,
            candidates: vec![
                GatewayCandidateJourney {
                    id: "j_fast".to_string(),
                    dep_epoch_sec: 1000,
                    arr_epoch_sec: 7000,
                    dep_min: 600,
                    arr_min: 700,
                    duration_min: 100,
                    meat_expected_arr_epoch_sec: Some(7180.0),
                    meat_p_catch_min: Some(0.95),
                    legs: vec![GatewayCandidateLeg {
                        operator_uid: "DE:DB".to_string(),
                        journey_uid: "v2:DE:DB:aaaa".to_string(),
                        dep_min: 600,
                        arr_min: 700,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
                GatewayCandidateJourney {
                    id: "j_slow".to_string(),
                    dep_epoch_sec: 1000,
                    arr_epoch_sec: 8800,
                    dep_min: 600,
                    arr_min: 730,
                    duration_min: 130,
                    legs: vec![GatewayCandidateLeg {
                        operator_uid: "DE:DB".to_string(),
                        journey_uid: "v2:DE:DB:bbbb".to_string(),
                        dep_min: 600,
                        arr_min: 730,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let (qr, matched, match_mode) = map_gateway_response_to_query_result(
            &resp,
            None,
            bin_upper,
            bin_labels,
            "Frankfurt (Main) Hbf",
            "München Hbf",
            "2026-12-21",
            &params,
        );
        assert_eq!(matched, 0);
        assert_eq!(match_mode, "none");
        assert_eq!(qr.itineraries.len(), 2);
        assert_eq!(qr.best_mean_id.as_deref(), Some("j_fast"));
        assert!((qr.itineraries[0].metrics.expected_arr_min - 703.0).abs() < 1e-6);
        assert_eq!(qr.itineraries[0].metrics.prob_arrive_by_deadline, Some(0.95));
    }

    #[tokio::test]
    async fn fetch_gateway_routes_mock_ok_and_error_fallback() {
        let client = reqwest::Client::builder().no_proxy().build().expect("client");
        let req = GatewayRouteRequest {
            from: "8000105".to_string(),
            to: "8000261".to_string(),
            date: Some("2026-12-21".to_string()),
            dep_epoch_sec: 1_766_311_200,
            window_min: 120,
            max_transfers: 4,
            include_static_pass: true,
            include_leg_alternatives: true,
            use_meat_dp: None,
            tz_offset_min: Some(60),
            mode: None,
            walk_pace: None,
        };

        // 1. Mock 200 OK server
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let mut buf = vec![0u8; 4096];
            let n = sock.read(&mut buf).await.expect("read");
            let req_text = String::from_utf8_lossy(&buf[..n]);
            assert!(req_text.starts_with("POST /route "));
            let body = r#"{"ok":true,"error":"","backend":"mock","from":"8000105","to":"8000261","query_ms":1.2,"raw_candidates":1,"deduped_candidates":1,"candidates":[]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.expect("write");
        });
        let ok_res = fetch_gateway_routes(
            &client,
            &format!("http://{addr}"),
            &req,
            DEFAULT_TIMEOUT,
        )
        .await
        .expect("mock ok");
        srv.await.expect("server join");
        assert!(ok_res.ok);
        assert_eq!(ok_res.backend, "mock");

        // 2. Mock 503 error server -> clean Err for fallback
        let listener_err = TcpListener::bind("127.0.0.1:0").await.expect("bind err");
        let addr_err = listener_err.local_addr().expect("addr err");
        let srv_err = tokio::spawn(async move {
            let (mut sock, _) = listener_err.accept().await.expect("accept");
            let mut buf = vec![0u8; 2048];
            let _ = sock.read(&mut buf).await;
            let body = r#"{"ok":false,"error":"timetable not loaded"}"#;
            let resp = format!(
                "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.expect("write");
        });
        let err_res = fetch_gateway_routes(
            &client,
            &format!("http://{addr_err}"),
            &req,
            DEFAULT_TIMEOUT,
        )
        .await;
        srv_err.await.expect("server join");
        assert!(matches!(err_res, Err(GatewayError::HttpStatus(503, _))));

        // 3. Oversized Content-Length (> 8 MiB) rejected cleanly
        let listener_big = TcpListener::bind("127.0.0.1:0").await.expect("bind big");
        let addr_big = listener_big.local_addr().expect("big addr");
        let srv_big = tokio::spawn(async move {
            let (mut sock, _) = listener_big.accept().await.expect("accept");
            let mut buf = vec![0u8; 2048];
            let _ = sock.read(&mut buf).await;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                MAX_RESPONSE_BYTES + 1
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        });
        let big_res = fetch_gateway_routes(
            &client,
            &format!("http://{addr_big}"),
            &req,
            DEFAULT_TIMEOUT,
        )
        .await;
        srv_big.await.expect("server join");
        assert!(matches!(big_res, Err(GatewayError::Transport(_))));

        // 4. Unreachable port -> clean Transport Err within timeout
        let closed_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind closed");
        let closed_addr = closed_listener.local_addr().expect("closed addr");
        drop(closed_listener);
        let unreach = fetch_gateway_routes(
            &client,
            &format!("http://{closed_addr}"),
            &req,
            Duration::from_millis(500),
        )
        .await;
        assert!(matches!(unreach, Err(GatewayError::Transport(_))));
    }
}

impl Default for GatewayCandidateLeg {
    fn default() -> Self {
        Self {
            operator_uid: String::new(),
            journey_uid: String::new(),
            rtrp_match_status: String::new(),
            route_short: String::new(),
            train_cat: String::new(),
            is_long_distance: false,
            is_footpath: false,
            is_canceled: false,
            is_partial_cancel: false,
            from_static_pass: false,
            from_id: String::new(),
            from_name: String::new(),
            to_id: String::new(),
            to_name: String::new(),
            stop_enter: 0,
            stop_exit: 0,
            dep_track: None,
            arr_track: None,
            sched_dep_epoch_sec: 0,
            sched_arr_epoch_sec: 0,
            rt_dep_epoch_sec: 0,
            rt_arr_epoch_sec: 0,
            dep_min: 0,
            arr_min: 0,
            live_dep_delay_min: None,
            live_arr_delay_min: None,
            sub_min_dep_delay_sec: None,
            sub_min_arr_delay_sec: None,
        }
    }
}

impl Default for GatewayCandidateJourney {
    fn default() -> Self {
        Self {
            id: String::new(),
            source_profile: String::new(),
            from_static_pass: false,
            is_direct_alt: false,
            has_canceled_leg: false,
            transfers: 0,
            dep_epoch_sec: 0,
            arr_epoch_sec: 0,
            dep_min: 0,
            arr_min: 0,
            duration_min: 0,
            matched_profiles: Vec::new(),
            meat_expected_arr_epoch_sec: None,
            meat_p_catch_min: None,
            meat_slack_sec: None,
            meat_override_applied: false,
            meat_subminute_applied: false,
            legs: Vec::new(),
        }
    }
}

impl Default for GatewayRouteResponse {
    fn default() -> Self {
        Self {
            ok: false,
            error: String::new(),
            backend: String::new(),
            from: String::new(),
            to: String::new(),
            query_ms: 0.0,
            raw_candidates: 0,
            deduped_candidates: 0,
            static_pass_added: 0,
            leg_alt_added: 0,
            meat_dp_enabled: false,
            meat_dp_applied: false,
            meat_override_count: 0,
            meat_overrides_applied: 0,
            meat_subminute_events_used: 0,
            profiles_run: Vec::new(),
            candidates: Vec::new(),
            leg_alternatives: Vec::new(),
        }
    }
}
